//! Normalize scalar numeric method twins to ordinary HIR operators and stores.
//!
//! A twin is a method spelling of an existing operator, not a separately typed implementation.
//! The `expr` dispatcher probes lowered method calls before ordinary call checking, using the
//! active reader pack, shared intrinsic registry, and checker-local receiver type. Tensor,
//! vector, and matrix methods stay on their own call paths. Arithmetic typing and store policy
//! belong to `ops`, `integer_range`, and `store`; the public reverse-name functions expose
//! canonical Latin names for the Faber re-emitter, not receiver admission or localization.
//!
//! HIR, types, symbols, and checker allocators must belong to the same analysis. Rewrites retain
//! the call's outer `HirId`/span and allocate fresh identities for introduced nodes and locals.
//! In-place twins become assignments, wrapped in a block when non-duplicable place components
//! need temporaries. `intern_place_temporaries` reserves their names before checking borrows the
//! interner read-only. Rewritten outer IDs accumulate in `numeric_twin_ids` for transfer to
//! `HirPresentation`; re-emission needs this provenance as well as a recognized operator shape.
//!
//! A declined probe leaves the outer call form intact for ordinary call checking, but may already
//! have checked and rewritten its receiver or appended diagnostics. `twin_probed_receiver` lets
//! the dispatcher reuse that result instead of repeating a non-idempotent check. A rewrite still
//! requires operand and store checking; the dispatcher changes a non-error in-place result to
//! `vacuum`. There is no rollback on diagnostics. Name reservation mutates the interner; checking
//! mutates HIR, type facts, and checker state, with no file I/O or process execution.

use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirLocal, HirStatement,
    HirStatementKind, HirUnOp,
    visit::{HirVisitor, walk_expr},
};
use radix_intrinsics::{IntrinsicId, IntrinsicReceiver, lookup_method_for_type};
use radix_types::Type;

use super::TypeChecker;

/// Internal spelling for one component's temporary within a single rewritten place.
/// Ordinals restart for each place; fresh definition identities, not names, distinguish locals.
fn place_temporary_name(ordinal: usize) -> String {
    format!("__place{ordinal}")
}

/// Maximum temporary count for any syntactic method-call receiver in the visited module.
/// This is an upper bound: receiver family, method name, and mutability are not checked here.
struct PlaceWidth(usize);

impl HirVisitor for PlaceWidth {
    /// Count candidate receivers without pruning nested calls, which may need their own names.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::MethodCall(receiver, ..) = &expr.kind
            && is_place_chain(receiver)
        {
            self.0 = self.0.max(impure_parts(receiver));
        }
        walk_expr(self, expr);
    }
}

/// Reserve place-temporary and axis-reduction coordinate names before read-only checking.
///
/// `hir` and `interner` must be the pair that will reach typecheck. The visitor reserves as many
/// `__placeN` symbols as the widest candidate place needs, not a count summed over all calls:
/// separate rewrites reuse spellings but allocate distinct `DefId`s. Even with no candidate
/// places, the fixed axis-reduction coordinate names are interned for the neighboring rewrite.
/// Existing interned spellings are reused. No HIR changes or source diagnostics are produced.
/// Keep the width scan, purity predicate, and hoisting traversal aligned: checking cannot intern
/// an additional temporary name after this mutable-interner boundary.
pub(crate) fn intern_place_temporaries(
    hir: &radix_hir::HirModule,
    interner: &mut radix_lexer::Interner,
) {
    let mut width = PlaceWidth(0);
    width.visit_program(hir);
    for ordinal in 0..width.0 {
        interner.intern(&place_temporary_name(ordinal));
    }
    // Axis reductions share the read-only interner restriction, so reserve their fixed
    // coordinate vocabulary at the same mutable-interner boundary.
    for name in super::reduction::AXIS_REDUCTION_COORDINATES {
        interner.intern(name);
    }
}

/// Operator shape selected by canonical spelling and receiver/argument admission.
/// In-place variants describe stores; their observable result is `vacuum`, not the stored value.
#[derive(Clone, Copy)]
enum Twin {
    /// `x.added(y)` is `x + y`.
    Binary(HirBinOp),
    /// `x.negated()` is `-x`.
    Unary(HirUnOp),
    /// `x.add(y)` is `x ← x + y`.
    InPlaceBinary(HirBinOp),
    /// `x.negate()` is `x ← -x`.
    InPlaceUnary(HirUnOp),
}

/// Value-producing binary spellings, including comparisons that have no in-place twin.
/// The same rows drive recognition and reverse-name lookup to keep the two directions aligned.
const BINARY_TWINS: [(IntrinsicId, HirBinOp); 10] = [
    (IntrinsicId::Added, HirBinOp::Add),
    (IntrinsicId::Subtracted, HirBinOp::Sub),
    (IntrinsicId::Multiplied, HirBinOp::Mul),
    (IntrinsicId::BitAnd, HirBinOp::BitAnd),
    (IntrinsicId::BitOr, HirBinOp::BitOr),
    (IntrinsicId::Flipped, HirBinOp::BitXor),
    (IntrinsicId::Less, HirBinOp::Lt),
    (IntrinsicId::Greater, HirBinOp::Gt),
    (IntrinsicId::AtMost, HirBinOp::LtEq),
    (IntrinsicId::AtLeast, HirBinOp::GtEq),
];

/// Canonical value-producing negation/complement spellings and their operator equivalents.
const UNARY_TWINS: [(IntrinsicId, HirUnOp); 2] = [
    (IntrinsicId::Negated, HirUnOp::Neg),
    (IntrinsicId::Complemented, HirUnOp::BitNot),
];

/// Canonical one-argument mutators, represented as read/operate/store sequences.
/// Modular-word subtraction overrides this default interpretation in `numeric_twin_of`.
const IN_PLACE_BINARY_TWINS: [(IntrinsicId, HirBinOp); 6] = [
    (IntrinsicId::Add, HirBinOp::Add),
    (IntrinsicId::Subtract, HirBinOp::Sub),
    (IntrinsicId::Multiply, HirBinOp::Mul),
    (IntrinsicId::BitAndAssign, HirBinOp::BitAnd),
    (IntrinsicId::BitOrAssign, HirBinOp::BitOr),
    (IntrinsicId::Flip, HirBinOp::BitXor),
];

/// Canonical zero-argument mutators, represented as unary read/operate/store sequences.
const IN_PLACE_UNARY_TWINS: [(IntrinsicId, HirUnOp); 2] = [
    (IntrinsicId::Negate, HirUnOp::Neg),
    (IntrinsicId::Complement, HirUnOp::BitNot),
];

/// Return the canonical value-producing method name corresponding to `x op y`.
///
/// Returns a borrowed static Latin spelling, or `None` when `op` has no binary-twin row.
/// Arithmetic, bitwise, shift, and ordering rows are covered; equality and logical operators
/// have no row here. This is a pure table lookup: it does not check a receiver or select a locale.
///
/// Faber re-emission must first establish numeric-twin provenance from the presentation sidecar
/// and a matching normalized shape. The result is a canonical equivalent, not necessarily the
/// original method name: modular-word `subtrahe` also normalizes to `Sub`, which maps to
/// `subtracta` here.
#[must_use]
pub fn binary_twin_name(op: HirBinOp) -> Option<&'static str> {
    BINARY_TWINS
        .iter()
        .find_map(|(name, twin_op)| (*twin_op == op).then_some(name.canonical_key()))
}

/// Return the canonical value-producing method name corresponding to `op x`.
///
/// Returns a borrowed static Latin spelling, or `None` for operators outside the unary-twin
/// table. It neither checks a receiver nor localizes the name. Re-emission must also establish
/// that the node is recorded as an authored numeric twin in its presentation sidecar.
#[must_use]
pub fn unary_twin_name(op: HirUnOp) -> Option<&'static str> {
    UNARY_TWINS
        .iter()
        .find_map(|(name, twin_op)| (*twin_op == op).then_some(name.canonical_key()))
}

/// Return the canonical mutating method name corresponding to `x ← x op y`.
///
/// Returns a borrowed static Latin spelling, or `None` when `op` has no in-place binary row;
/// comparisons, for example, have value twins but no mutating twin. This is a receiver-independent
/// table lookup with no localization or diagnostics, not proof that the named method is a mutator
/// for every type: modular-word `subtrahe` is treated as a value twin during recognition.
///
/// Restoring a call also requires numeric-twin provenance and the matching normalized assignment
/// or temporary-block shape. An ordinary store must not become a method merely because its
/// operator appears in this table.
#[must_use]
pub fn in_place_binary_twin_name(op: HirBinOp) -> Option<&'static str> {
    IN_PLACE_BINARY_TWINS
        .iter()
        .find_map(|(name, twin_op)| (*twin_op == op).then_some(name.canonical_key()))
}

/// Return the canonical mutating method name corresponding to `x ← op x`.
///
/// Returns a borrowed static Latin spelling, or `None` when no in-place unary row exists.
/// No receiver or locale policy is applied. Restoring a call also requires recorded numeric-twin
/// provenance and the matching normalized store shape; ordinary assignments must stay assignments.
#[must_use]
pub fn in_place_unary_twin_name(op: HirUnOp) -> Option<&'static str> {
    IN_PLACE_UNARY_TWINS
        .iter()
        .find_map(|(name, twin_op)| (*twin_op == op).then_some(name.canonical_key()))
}

/// Match a canonical spelling and value-argument count, excluding the receiver.
/// `None` means an unknown spelling or wrong arity; the ordinary call checker owns diagnostics.
/// Binary forms require one argument and unary forms none, which makes later extraction safe.
fn twin_of(canonical: &str, arity: usize) -> Option<Twin> {
    let canonical = IntrinsicId::from_canonical_key(canonical)?;
    let binary = |op| (arity == 1).then_some(op);
    let unary = |op| (arity == 0).then_some(op);
    if let Some((_, op)) = BINARY_TWINS.iter().find(|(name, _)| *name == canonical) {
        return binary(*op).map(Twin::Binary);
    }
    if let Some((_, op)) = UNARY_TWINS.iter().find(|(name, _)| *name == canonical) {
        return unary(*op).map(Twin::Unary);
    }
    IN_PLACE_BINARY_TWINS
        .iter()
        .find(|(name, _)| *name == canonical)
        .and_then(|(_, op)| binary(*op).map(Twin::InPlaceBinary))
        .or_else(|| {
            IN_PLACE_UNARY_TWINS
                .iter()
                .find(|(name, _)| *name == canonical)
                .and_then(|(_, op)| unary(*op).map(Twin::InPlaceUnary))
        })
}

/// Operations whose numeric twins must stay with intrinsic diagnostics on float receivers.
fn is_bitwise(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor | HirBinOp::Shl | HirBinOp::Shr
    )
}

/// Syntactic whitelist accepted for duplication by this place rewrite.
///
/// Paths/literals and recursive field, dereference, index, unary, or binary expressions qualify;
/// calls and all other forms do not. This is a syntactic duplication policy, not a general effect
/// analysis or an lvalue/bounds proof: an admitted index still receives ordinary access checking.
/// Indices use the same predicate as bases. Keep `renumber` recursive over every admitted form so
/// duplication cannot reuse descendant IDs.
fn is_pure_place(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(_) | HirExpressionKind::Literal(_) => true,
        HirExpressionKind::Field(inner, _)
        | HirExpressionKind::Deref(inner)
        | HirExpressionKind::Unary(_, inner) => is_pure_place(inner),
        HirExpressionKind::Index(base, index) => is_pure_place(base) && is_pure_place(index),
        HirExpressionKind::Binary(_, lhs, rhs) => is_pure_place(lhs) && is_pure_place(rhs),
        _ => false,
    }
}

/// Count temporaries required by `hoist_place_effects` for one receiver.
///
/// Recurse through place-shaped bases; each non-place base outside the duplication whitelist
/// counts once, as does each such index. Non-place roots count zero because they cannot be
/// in-place destinations. Keep this count aligned with hoisting so pre-interned names suffice.
fn impure_parts(place: &HirExpression) -> usize {
    let base_parts = |base: &HirExpression| {
        if is_place_chain(base) {
            impure_parts(base)
        } else {
            usize::from(!is_pure_place(base))
        }
    };
    match &place.kind {
        HirExpressionKind::Field(base, _) | HirExpressionKind::Deref(base) => base_parts(base),
        HirExpressionKind::Index(base, index) => {
            base_parts(base) + usize::from(!is_pure_place(index))
        }
        _ => 0,
    }
}

/// Whether the outer node has a candidate store shape: path, field, dereference, or index.
/// This does not recursively prove addressability, mutability, visibility, or type correctness;
/// ordinary lvalue checking must still establish those facts after rewriting.
fn is_place_chain(expr: &HirExpression) -> bool {
    matches!(
        expr.kind,
        HirExpressionKind::Path(_)
            | HirExpressionKind::Field(..)
            | HirExpressionKind::Deref(_)
            | HirExpressionKind::Index(..)
    )
}

impl TypeChecker<'_> {
    /// Resolve a reader-pack surface through numeric rows, then float-specific rows.
    ///
    /// A non-Latin pack returns `None` for an undeclared surface spelling. With no pack or a
    /// Latin pack the input is returned unchanged, even if unknown; `twin_of` filters it next.
    /// This resolves vocabulary only, not whether the receiver supports the resulting method.
    fn canonical_twin_name(&self, surface: &str) -> Option<String> {
        match self.config.locale_pack {
            Some(pack) if pack.metadata.id != "la" => pack
                .intrinsic_canonical(IntrinsicReceiver::Numeric, surface)
                .or_else(|| pack.intrinsic_canonical(IntrinsicReceiver::Float, surface))
                .map(str::to_owned),
            _ => Some(surface.to_owned()),
        }
    }

    /// Rewrite an admitted twin before normal expression typing, preserving the outer ID/span.
    ///
    /// Returns `true` only for a rewritten in-place twin, whose result the caller must treat as
    /// `vacuum`. `false` can mean either a rewritten value twin or a declined probe; it is not
    /// a general "changed" flag. Declined outer calls remain method calls, although receiver
    /// checking may have mutated children, recorded a cached type, or appended diagnostics.
    ///
    /// Uses checker-owned ID counters and pre-interned place names for introduced nodes/locals.
    /// New operator/store nodes still need ordinary checking, and the outer ID is recorded for
    /// presentation regardless of whether those subsequent checks succeed. Introduced expressions
    /// start with `ty: None`; existing receiver/argument nodes keep their current annotations until
    /// the dispatcher checks the normalized form.
    ///
    /// # Panics
    ///
    /// Synthetic IDs must fit the counters seeded by `check_program`. Exhaustion can panic with
    /// overflow checks enabled; malformed arena handles can panic during receiver checking.
    pub(super) fn desugar_numeric_twin(&mut self, expr: &mut HirExpression) -> bool {
        let Some(twin) = self.numeric_twin_of(expr) else {
            return false;
        };
        let span = expr.span;
        let kind = std::mem::replace(&mut expr.kind, HirExpressionKind::Empty);
        let HirExpressionKind::MethodCall(mut receiver, _, _, mut args, _) = kind else {
            // `numeric_twin_of` only accepts method calls; restore and decline.
            expr.kind = kind;
            return false;
        };
        // The probe established exact arity before the call kind was moved out; only binary
        // variants consume this argument. Only its expression survives: call-site markers and
        // the argument's separate span are discarded along with the method-call wrapper.
        let mut argument = || Box::new(args.remove(0).expr);
        expr.kind = match twin {
            Twin::Binary(op) => HirExpressionKind::Binary(op, receiver, argument()),
            Twin::Unary(op) => HirExpressionKind::Unary(op, receiver),
            Twin::InPlaceBinary(op) => {
                let mut hoisted = Vec::new();
                self.hoist_place_effects(&mut receiver, &mut hoisted);
                let read = Box::new(self.clone_place(&receiver));
                let value = self.synthesized(HirExpressionKind::Binary(op, read, argument()), span);
                self.store_after(hoisted, receiver, value, span)
            }
            Twin::InPlaceUnary(op) => {
                let mut hoisted = Vec::new();
                self.hoist_place_effects(&mut receiver, &mut hoisted);
                let read = Box::new(self.clone_place(&receiver));
                let value = self.synthesized(HirExpressionKind::Unary(op, read), span);
                self.store_after(hoisted, receiver, value, span)
            }
        };
        let in_place = matches!(twin, Twin::InPlaceBinary(_) | Twin::InPlaceUnary(_));
        // The rewrite keeps the call's node id in every spelling: a value
        // twin is the operator node itself, a bare in-place twin is the
        // `Assign`, and an effect-hoisted one is the wrapping `Block`. All
        // are recorded so Faber re-emission restores the authored spelling.
        self.presentation.numeric_twin_ids.push(expr.id);
        in_place
    }

    /// Build a bare assignment or a block of pinned-place locals followed by that assignment.
    ///
    /// `hoisted` must already be in evaluation order, and `place`/`value` must refer to its
    /// fresh bindings. An empty list avoids an unnecessary scope/block; otherwise the assignment
    /// is an expression statement and the block has no tail. The dispatcher applies the same
    /// in-place result policy to either shape; a bare assignment is otherwise typed as its slot.
    /// The caller retains the outer call identity while this helper allocates identities for any
    /// new statement/assignment nodes.
    fn store_after(
        &mut self,
        hoisted: Vec<HirStatement>,
        place: Box<HirExpression>,
        value: HirExpression,
        span: radix_lexer::Span,
    ) -> HirExpressionKind {
        let assign = HirExpressionKind::Assign(place, Box::new(value));
        if hoisted.is_empty() {
            return assign;
        }
        let assign = self.synthesized(assign, span);
        let mut statements = hoisted;
        statements.push(HirStatement {
            id: self.fresh_hir_id(),
            kind: HirStatementKind::Expr(assign),
            span,
        });
        HirExpressionKind::Block(HirBlock::simple(statements, None, span))
    }

    /// Replace non-duplicable place components with reads of synthesized locals.
    ///
    /// Appends initializers in base-before-index order, descending through place-shaped bases.
    /// Only components outside `is_pure_place` are pinned; this is not an arbitrary expression
    /// walker. The result can be cloned for the operator read without duplicating calls when
    /// the original receiver is reused for the store. HIR checking occurs after construction.
    fn hoist_place_effects(&mut self, place: &mut HirExpression, hoisted: &mut Vec<HirStatement>) {
        match &mut place.kind {
            HirExpressionKind::Field(base, _) | HirExpressionKind::Deref(base) => {
                self.hoist_place_base(base, hoisted);
            }
            HirExpressionKind::Index(base, index) => {
                self.hoist_place_base(base, hoisted);
                if !is_pure_place(index) {
                    self.hoist_into_local(index, false, hoisted);
                }
            }
            _ => {}
        }
    }

    /// Preserve a place chain's structure, pinning only its non-place effectful bases.
    /// Such bases need mutable temporaries because the eventual store may target their contents;
    /// index temporaries, by contrast, are only read and are immutable.
    fn hoist_place_base(&mut self, base: &mut HirExpression, hoisted: &mut Vec<HirStatement>) {
        if is_place_chain(base) {
            self.hoist_place_effects(base, hoisted);
        } else if !is_pure_place(base) {
            self.hoist_into_local(base, true, hoisted);
        }
    }

    /// Move a component into an untyped local initializer and replace it with a fresh path.
    ///
    /// `hoisted.len()` selects the next spelling reserved by `intern_place_temporaries`;
    /// definition identities are allocated independently so reused spellings do not alias.
    /// Missing interner/name lookup falls back to `Symbol(0)` rather than diagnosing here:
    /// production setup must reserve names in the matching interner. That fallback is an ordinary
    /// symbol value, not a guaranteed anonymous-name sentinel. The local type is `None` for later
    /// initializer inference, and all inserted nodes retain the component's span.
    fn hoist_into_local(
        &mut self,
        expr: &mut HirExpression,
        mutable: bool,
        hoisted: &mut Vec<HirStatement>,
    ) {
        let name = self
            .interner
            .and_then(|interner| interner.lookup(&place_temporary_name(hoisted.len())))
            .unwrap_or(radix_lexer::Symbol(0));
        let def_id = DefId(self.ids.next_synthetic_def);
        self.ids.next_synthetic_def += 1;
        let span = expr.span;
        let read = self.synthesized(HirExpressionKind::Path(def_id), span);
        let init = std::mem::replace(expr, read);
        hoisted.push(HirStatement {
            id: self.fresh_hir_id(),
            kind: HirStatementKind::Local(HirLocal {
                def_id,
                name,
                ty: None,
                init: Some(init),
                mutable,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
                is_await: false,
            }),
            span,
        });
    }

    /// Probe twin spelling, arity, receiver family, and basic in-place eligibility.
    ///
    /// `None` declines normalization, leaving ordinary call checking responsible for diagnostics.
    /// Explicit type arguments, conversions, named/spread arguments, missing symbol information,
    /// and wrong spelling/arity decline before receiver checking. Argument access/axis markers
    /// are not examined here; normalization retains only each argument expression. Once a spelling
    /// matches, the receiver is checked and its type cached even if a later family/mutability check
    /// declines. Any increase in diagnostic count, including warnings, declines the rewrite.
    /// Other refusals here do not add diagnostics themselves. A returned twin still requires
    /// operand typing and full destination/store validation.
    fn numeric_twin_of(&mut self, expr: &mut HirExpression) -> Option<Twin> {
        let HirExpressionKind::MethodCall(receiver, name, type_args, args, conversion) =
            &mut expr.kind
        else {
            return None;
        };
        if !type_args.is_empty()
            || conversion.is_some()
            || args.iter().any(|arg| arg.spread || arg.name.is_some())
        {
            return None;
        }
        let surface = self.interner?.resolve(*name).to_owned();
        let canonical = self.canonical_twin_name(&surface)?;
        let mut twin = twin_of(&canonical, args.len())?;

        let errors_before = self.errors.len();
        let receiver_ty = self.check_expr(receiver);
        // The receiver is checked exactly once, whether the probe declines or
        // the twin is rewritten (see `twin_probed_receiver`).
        self.expr_handoff.twin_probed_receiver = Some((receiver.id, receiver_ty));
        if self.errors.len() != errors_before {
            return None;
        }
        let carrier = self.value_carrier_type(receiver_ty);
        let (_, payload) = self.types.peel_access_marker(carrier);
        let receiver_type = self.types.get(payload).clone();
        let modular = matches!(receiver_type, Type::ModularWord(_));
        // On a modular word `subtrahe` is the value-returning wrapping
        // twin of `subtracta`, not the in-place mutation.
        if modular && IntrinsicId::from_canonical_key(&canonical) == Some(IntrinsicId::Subtract) {
            twin = Twin::Binary(HirBinOp::Sub);
        }
        // Use the registry's served receiver family, not a numeric-looking spelling: lists and
        // dense containers share some twin names but retain their own intrinsic semantics.
        let served = lookup_method_for_type(&receiver_type, &canonical, args.len())
            .is_some_and(|entry| matches!(entry.receiver, IntrinsicReceiver::Numeric));
        if !served {
            return None;
        }
        // Bitwise twins on floats and in-place twins on immutable bindings or
        // ref views keep the intrinsic checker's own diagnostics.
        if matches!(twin, Twin::Binary(op) | Twin::InPlaceBinary(op) if is_bitwise(op))
            && self.is_float(receiver_ty)
        {
            return None;
        }
        if matches!(
            twin,
            Twin::Unary(HirUnOp::BitNot) | Twin::InPlaceUnary(HirUnOp::BitNot)
        ) && self.is_float(receiver_ty)
        {
            return None;
        }
        if matches!(twin, Twin::InPlaceBinary(_) | Twin::InPlaceUnary(_)) {
            if self.expr_is_ref_view(receiver)
                || (matches!(receiver.kind, HirExpressionKind::Path(_))
                    && !self.path_binding_is_mutable(receiver))
            {
                return None;
            }
            // A call or other value is no place to store into; the intrinsic
            // checker reports it.
            if !is_place_chain(receiver) {
                return None;
            }
        }
        Some(twin)
    }

    /// Construct an untyped expression with a fresh checker-allocated identity and given span.
    ///
    /// `kind` must already own its children; their identities are not changed. `ty: None` means
    /// this introduced node still needs expression checking, not that an error was diagnosed.
    /// The caller must seed the counter beyond existing module IDs and leave room to increment it;
    /// this helper neither detects collisions nor converts overflow into a diagnostic.
    pub(super) fn synthesized(
        &mut self,
        kind: HirExpressionKind,
        span: radix_lexer::Span,
    ) -> HirExpression {
        HirExpression {
            id: self.fresh_hir_id(),
            kind,
            ty: None,
            span,
        }
    }

    /// Copy a pinned/duplicable place for the operator read, preserving symbols, types, and spans.
    ///
    /// Requires the restricted place/index expression shapes recognized by `is_pure_place` after
    /// hoisting. `renumber` gives every expression in those shapes a fresh HIR identity so read
    /// and store nodes do not share annotation/presentation keys. It is not a general HIR clone.
    /// New IDs do not clear copied `ty` values; these are still facts from the same type arena,
    /// and the ordinary normalized-expression check remains responsible for the resulting nodes.
    fn clone_place(&mut self, place: &HirExpression) -> HirExpression {
        let mut copy = place.clone();
        self.renumber(&mut copy);
        copy
    }

    /// Refresh identities through the restricted pure-place grammar, not arbitrary HIR children.
    /// Hoisting must remove calls/other impure forms first; extending the duplication whitelist
    /// requires extending this traversal too, or cloned descendants would reuse identities.
    fn renumber(&mut self, expr: &mut HirExpression) {
        expr.id = self.fresh_hir_id();
        match &mut expr.kind {
            HirExpressionKind::Field(inner, _)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::Unary(_, inner) => self.renumber(inner),
            HirExpressionKind::Index(lhs, rhs) | HirExpressionKind::Binary(_, lhs, rhs) => {
                self.renumber(lhs);
                self.renumber(rhs);
            }
            _ => {}
        }
    }
}
