//! Single-scalar text evidence, interval-helper contracts, and comparison operand adaptation.
//!
//! This module recognizes literal and structural evidence for one Unicode scalar, carries that
//! evidence through `BindingInfo::scalar_text`, and validates text bounds passed to the named
//! interval helpers. `item.rs` marks helper bound parameters; `call.rs` arms a one-shot closure
//! flag, consumed by `aggregate.rs`; `stmt.rs` propagates initializer evidence into bindings.
//! Recognition is spelling-based, not proof that a callee is a particular library definition.
//!
//! Inputs are checked HIR and types, bindings, and literal symbols from the same analysis.
//! Missing interner or binding information generally means no proof. These checks do not prove
//! slice bounds or successful evaluation: `sectio` evidence recognizes a unit span structurally.
//! Comparison adaptation can recheck literals and mutate HIR, inference, and type tables.
//! Bound validation and comparison adaptation can append structured errors; literal/binding
//! evidence queries do not diagnose. There is no file I/O or process execution.
//!
//! `ops.rs` owns ordering admission and handles same-family whole-text ordering before trying
//! `scalar_ordered_text_bin`. This module's scalar path includes `littera` and one-capacity
//! ASCII, but it does not admit mixed `textus`/ASCII ordering. Conversion and general call
//! compatibility remain in `littera_conversio.rs`, `convert.rs`, and `call.rs`.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirLiteral};

/// Literal-recognition spellings for interval helpers, in Latin and English.
///
/// These names enable parameter evidence and call-bound validation without checking the
/// callee's definition identity; the signature/type checks at each consumer still apply.
const SCALAR_INTERVAL_METHODS: &[&str] = &[
    "retenta",
    "expurgata",
    "retenta_iudicio",
    "expurgata_iudicio",
    "keep_if",
    "keep_between",
    "drop_if",
    "drop_between",
];
/// Zero-based positions of the low and high bounds in the helper's value-argument list.
/// Position zero is the text being filtered; these are not receiver-excluded method indices.
const INTERVAL_BOUND_PARAM_INDICES: [usize; 2] = [1, 2];

impl TypeChecker<'_> {
    /// Recognize an interval-helper spelling without resolving a symbol or normalizing locale.
    ///
    /// Accepts only the exact Latin and English names in the local table. This name-only test
    /// does not establish a callee's identity or signature and does not mutate checker state.
    pub fn is_interval_bound_helper_name(name: &str) -> bool {
        SCALAR_INTERVAL_METHODS.contains(&name)
    }

    /// The symbol form of [`Self::is_interval_bound_helper_name`], for a
    /// method name that is still interned. Answers `false` when no interner
    /// is available, since nothing can be proven about the spelling then. With an interner,
    /// `method_name` must be one of its symbols; this query does not arm the closure flag.
    pub fn marks_scalar_predicate_context(&self, method_name: Symbol) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        SCALAR_INTERVAL_METHODS.contains(&interner.resolve(method_name))
    }

    /// Run `body` with the one-shot scalar-predicate closure flag armed for
    /// `method`, always restoring the enclosing value on exit so a non-closure
    /// argument cannot leak the armed flag into a later unrelated closure.
    pub fn with_chorda_scalar_closure_context<T>(
        &mut self,
        method: Symbol,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let armed = self.marks_scalar_predicate_context(method);
        self.with_chorda_scalar_closure_param(armed, body)
    }

    /// Decide whether a function parameter receives the helper's single-scalar text evidence.
    ///
    /// `param_idx` is zero-based, including the filtered text at position zero. Only positions
    /// one and two of a recognized function name qualify, and `param_ty` must resolve to
    /// unbounded `textus` or its nullable form in this arena. Returns false for bounded text and other carriers.
    /// `item.rs` stores a true result on the parameter binding for use in the function body.
    pub fn interval_bound_param_is_scalar_text(
        &self,
        func_name: &str,
        param_idx: usize,
        param_ty: TypeId,
    ) -> bool {
        Self::is_interval_bound_helper_name(func_name)
            && INTERVAL_BOUND_PARAM_INDICES.contains(&param_idx)
            && self.is_interval_bound_text(param_ty)
    }

    fn is_interval_bound_text(&self, ty: TypeId) -> bool {
        let ty = self.resolve_inferred_type(ty);
        self.is_text(self.types.nullable_inner(ty).unwrap_or(ty))
    }

    /// Return the resolver's interned spelling for an analysis-local definition as owned text.
    ///
    /// Returns `None` when the definition has no resolver symbol or no interner is available.
    /// This is a diagnostic display name, not a qualified or locale-normalized lookup key.
    pub fn function_display_name(&self, def_id: radix_hir::DefId) -> Option<String> {
        let symbol = self.resolver.get_symbol(def_id)?;
        self.interner
            .map(|interner| interner.resolve(symbol.name).to_owned())
    }

    /// Validate scalar-text evidence for present bounds of an already-checked helper call.
    ///
    /// `method_name`, `sig`, and `args` must use this analysis's symbols and types. Runs only
    /// for a recognized spelling whose signature's second parameter is unbounded `textus` or nullable `textus`;
    /// that parameter gates validation of both argument positions one and two. The third
    /// parameter's type is not independently inspected. Missing arguments are skipped because
    /// ordinary call checking owns arity and defaults; no interner means no validation.
    ///
    /// # Diagnostics
    ///
    /// Appends `interval_bound_single_scalar` for each present bound without evidence, including
    /// error-typed arguments. Does not rewrite arguments, supply defaults, or return success.
    pub fn validate_interval_bound_call_args(
        &mut self,
        method_name: radix_lexer::Symbol,
        sig: &crate::FuncSig,
        args: &[radix_hir::HirCallArg],
    ) {
        let Some(interner) = self.interner else {
            return;
        };
        if !Self::is_interval_bound_helper_name(interner.resolve(method_name)) {
            return;
        }
        let Some(second_param) = sig.params.get(1) else {
            return;
        };
        if !self.is_interval_bound_text(second_param.ty) {
            return;
        }
        for idx in INTERVAL_BOUND_PARAM_INDICES {
            let Some(arg) = args.get(idx) else {
                continue;
            };
            // Path expression nodes retain their slot type; the visible binding carries
            // the branch-local null refinement and is invalidated on assignment.
            let binding_is_none = match &arg.expr.kind {
                HirExpressionKind::Path(def_id) => {
                    self.lookup_binding(*def_id).is_some_and(|info| {
                        matches!(
                            self.types.get(self.resolve_inferred_type(info.ty)),
                            Type::Primitive(Primitive::None)
                        )
                    })
                }
                _ => false,
            };
            let is_none = binding_is_none
                || arg.expr.ty.is_some_and(|ty| {
                    matches!(
                        self.types.get(self.resolve_inferred_type(ty)),
                        Type::Primitive(Primitive::None)
                    )
                })
                || matches!(arg.expr.kind, HirExpressionKind::Literal(HirLiteral::Nil));
            if !is_none && !self.is_provably_single_scalar_text(&arg.expr) {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::IntervalBoundSingleScalar,
                    arg.expr.span,
                );
            }
        }
    }

    /// Recognize evidence that an expression produces one Unicode scalar if it evaluates.
    ///
    /// Accepts decoded one-character ASCII/text literals, visible path bindings carrying the
    /// `scalar_text` fact, and a two-argument method named exactly `sectio` with a unit span.
    /// `expr` and its symbols/types must belong to this analysis. The method case checks neither
    /// receiver type nor bounds and does not require an analyzed result type, so callers must
    /// establish ordinary expression validity separately. No general constant folding is done.
    ///
    /// Error-typed expressions, absent required metadata, and all other shapes return false.
    /// This helper emits no diagnostic; callers decide whether lack of proof is an error.
    /// Path recognition trusts the stored binding bit without inspecting assignment history;
    /// it does not independently establish that the cached evidence is still valid.
    pub fn is_provably_single_scalar_text(&mut self, expr: &HirExpression) -> bool {
        if expr
            .ty
            .is_some_and(|ty| self.resolve_inferred_type(ty) == self.error_type)
        {
            return false;
        }
        let expr = Self::peel_store_wrappers(expr);
        if let Some(ty) = self.value_type(expr).or(expr.ty) {
            let resolved = self.resolve_inferred_type(ty);
            let (_, bare) = self.types.peel_access_marker(resolved);
            if let Type::BoundedString { capacity } | Type::BoundedAscii { capacity } =
                self.types.get(bare)
            {
                let cap = self.resolve_index(*capacity);
                if matches!(self.types.get_index(cap), IndexExpr::Literal(1)) {
                    return true;
                }
            }
        }
        match &expr.kind {
            HirExpressionKind::Literal(lit) => self.literal_is_single_scalar_text(lit),
            HirExpressionKind::Path(def_id) => self
                .lookup_binding(*def_id)
                .is_some_and(|info| info.scalar_text),
            HirExpressionKind::MethodCall(_, name, _, args, _) if args.len() == 2 => {
                self.interner.is_some_and(|interner| {
                    radix_intrinsics::IntrinsicId::from_canonical_key(interner.resolve(*name))
                        == Some(radix_intrinsics::IntrinsicId::Slice)
                }) && Self::is_unit_sectio_span(&args[0].expr, &args[1].expr)
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                body.statements.is_empty()
                    && body
                        .expr
                        .as_deref()
                        .is_some_and(|inner| self.is_provably_single_scalar_text(inner))
                    && self.is_provably_single_scalar_text(default)
            }
            _ => false,
        }
    }

    /// Literal case of the single-scalar proof: decode the payload and count
    /// its characters. Non-text literals answer `false`.
    fn literal_is_single_scalar_text(&mut self, lit: &HirLiteral) -> bool {
        match lit {
            HirLiteral::Ascii(sym) => self.ascii_literal_payload_is_single_scalar(*sym),
            HirLiteral::String(sym) => self.text_literal_payload_is_single_scalar(*sym),
            _ => false,
        }
    }

    /// An `ascii` literal is single-scalar when its decoded payload holds
    /// exactly one character; an undecodable payload is not.
    fn ascii_literal_payload_is_single_scalar(&mut self, sym: Symbol) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        let raw = interner.resolve(sym);
        radix_lexer::ascii_literal::decode_ascii_literal(raw)
            .is_ok_and(|decoded| decoded.chars().count() == 1)
    }

    /// A `textus` literal is single-scalar when its decoded payload holds
    /// exactly one character.
    fn text_literal_payload_is_single_scalar(&mut self, sym: Symbol) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        radix_lexer::string_literal::decode_textus_literal(interner.resolve(sym))
            .chars()
            .count()
            == 1
    }

    /// Recognize the structural unit span `p, p + 1` or two integer literals one apart.
    ///
    /// Path equality uses `DefId`, not spelling; addition must have that exact operand order.
    /// Checked literal addition rejects overflow. This does not validate nonnegative indices,
    /// receiver length, or slice success, and other equivalent arithmetic is not recognized.
    fn is_unit_sectio_span(start: &HirExpression, end: &HirExpression) -> bool {
        match (&start.kind, &end.kind) {
            (
                HirExpressionKind::Path(start_id),
                HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs),
            ) if Self::paths_same(*start_id, lhs) => {
                matches!(&rhs.kind, HirExpressionKind::Literal(HirLiteral::Int(1)))
            }
            (
                HirExpressionKind::Literal(HirLiteral::Int(a)),
                HirExpressionKind::Literal(HirLiteral::Int(b)),
            ) => a.checked_add(1) == Some(*b),
            _ => false,
        }
    }

    /// Whether `rhs` is a path to the same definition as `left`.
    fn paths_same(left: DefId, rhs: &HirExpression) -> bool {
        matches!(&rhs.kind, HirExpressionKind::Path(right) if *right == left)
    }

    /// Recognize unbounded `textus`, `string[1]`, unbounded ASCII, or `ascii[1]`.
    ///
    /// The ID must belong to this arena. This is a consumer-specific classification for source
    /// and scalar-order checks, not all text carriers: wider bounded `textus`/`ascii` return
    /// false. It does not prove an expression has one scalar.
    pub fn is_text_family(&self, ty: TypeId) -> bool {
        self.is_text(ty)
            || self.is_string_one(ty)
            || self.is_ascii(ty)
            || self.is_bounded_ascii_one(ty)
    }

    /// Recognize candidates for scalar ordering: one-capacity ASCII, bare ASCII, or `string[1]`.
    ///
    /// `ty` must belong to this arena. Bare ASCII alone is not single-scalar evidence; the
    /// expression-sensitive `char_order_operand_ok` check still applies. This classification
    /// is separate from the whole-text ordering path in `ops.rs`.
    pub fn is_char_order_type(&self, ty: TypeId) -> bool {
        self.is_bounded_ascii_one(ty) || self.is_ascii(ty) || self.is_string_one(ty)
    }

    /// Check comparison operands with peer-directed literal typing, returning both type IDs.
    ///
    /// Checks the left operand first, then adapts a right literal to a bits peer
    /// before ordinary checking. A right-hand peer can trigger a corresponding left-literal
    /// recheck.
    ///
    /// With `decimal_constants`, constant expressions beside a decimal peer may join its
    /// decimal family; ordering enables this, while equality passes false. Operands, IDs, and
    /// symbols must belong to this analysis. Checking can rewrite HIR and extend inference/type
    /// state, and child errors are appended normally. The returned pair is not proof that the
    /// comparison operator itself admits those types; `ops.rs` performs that check.
    pub fn check_littera_operands(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        decimal_constants: bool,
    ) -> (TypeId, TypeId) {
        let lhs_ty = self.check_comparison_operand(lhs);
        let lhs_peer = self
            .absence_aware_field_predicate_inner(lhs, lhs_ty)
            .unwrap_or(lhs_ty);
        let rhs_ty = if let Some(ty) = self.bits_peer_literal(rhs, lhs_peer) {
            ty
        } else if let Some(ty) = decimal_constants
            .then(|| self.check_constant_beside_decimal(rhs, lhs_peer))
            .flatten()
        {
            ty
        } else if let Some(ty) = decimal_constants
            .then(|| self.check_literal_beside_aggregate(rhs, lhs_peer))
            .flatten()
        {
            ty
        } else if let Some(ty) = self.check_literal_beside_numeric_param(rhs, lhs_peer) {
            ty
        } else if let Some(ty) = self.check_float_literal_beside_plain_float(rhs, lhs_peer) {
            ty
        } else if let Some(ty) = self.check_literal_beside_text_peer(rhs, lhs_peer) {
            ty
        } else {
            self.check_comparison_operand(rhs)
        };
        let rhs_peer = self
            .absence_aware_field_predicate_inner(rhs, rhs_ty)
            .unwrap_or(rhs_ty);
        if let Some(ty) = self.bits_peer_literal(lhs, rhs_peer) {
            return (ty, rhs_ty);
        }
        let lhs_ty = decimal_constants
            .then(|| self.check_constant_beside_decimal(lhs, rhs_peer))
            .flatten()
            .unwrap_or(lhs_ty);
        let lhs_ty = decimal_constants
            .then(|| self.check_literal_beside_aggregate(lhs, rhs_peer))
            .flatten()
            .unwrap_or(lhs_ty);
        let lhs_ty = self
            .check_literal_beside_numeric_param(lhs, rhs_peer)
            .unwrap_or(lhs_ty);
        let lhs_ty = self
            .check_float_literal_beside_plain_float(lhs, rhs_peer)
            .unwrap_or(lhs_ty);
        let lhs_ty = self
            .check_literal_beside_text_peer(lhs, rhs_peer)
            .unwrap_or(lhs_ty);
        (lhs_ty, rhs_ty)
    }

    /// Adapt a string or ASCII literal to an unbounded `string` or `ascii` comparison peer so
    /// 1-scalar literals (`"*"`, `'x'`) compare cleanly under exact equality (`≡`/`≢`) against
    /// unbounded variables of the same family.
    fn check_literal_beside_text_peer(
        &mut self,
        expr: &mut HirExpression,
        peer_ty: TypeId,
    ) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(peer_ty);
        let (_, payload) = self.types.peel_access_marker(resolved);
        let payload = self.resolve_inferred_type(payload);
        match (&expr.kind, self.types.get(payload)) {
            (
                HirExpressionKind::Literal(HirLiteral::String(_)),
                Type::Primitive(Primitive::String),
            )
            | (
                HirExpressionKind::Literal(HirLiteral::Ascii(_)),
                Type::Primitive(Primitive::Ascii),
            ) => Some(self.check_expr_with_expected(expr, Some(payload))),
            _ => None,
        }
    }

    /// `BoundedAscii` with a literal capacity of exactly one.
    pub fn is_bounded_ascii_one(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::BoundedAscii { capacity } => {
                matches!(self.types.get_index(*capacity), IndexExpr::Literal(1))
            }
            _ => false,
        }
    }

    /// Admit one operand to the scalar-order path, not to general text ordering.
    ///
    /// One-capacity bounded ASCII and `string[1]` pass by type. Bare ASCII passes for nonliterals;
    /// a literal of that type needs single-scalar evidence. False leaves caller policy in charge.
    fn char_order_operand_ok(&mut self, expr: &HirExpression, ty: TypeId) -> bool {
        if self.is_bounded_ascii_one(ty) || self.is_string_one(ty) {
            return true;
        }
        if self.is_ascii(ty) {
            // This scalar path needs evidence; whole-ASCII ordering is handled elsewhere.
            if matches!(&expr.kind, HirExpressionKind::Literal(_)) {
                return self.is_provably_single_scalar_text(expr);
            }
            return true;
        }
        false
    }

    /// Try the scalar-text ordering path for checked operands and their arena-local types.
    ///
    /// Returns true for a char-order pair whose expression checks pass, or for a same-text-family
    /// pair with single-scalar evidence on both sides. Returns false, without a diagnostic, for
    /// mixed `textus`/ASCII, unsupported carriers, or missing evidence; `ops.rs` then tries other
    /// ordering rules. Whole-text ordering is handled earlier there, not rejected by this helper.
    ///
    /// After the proof checks, unresolved inference operands are unified with `textus`. Any
    /// resulting type failure uses `scalar_text_operands_required` at `span` or an operand span;
    /// that recovery path still returns true to avoid an additional numeric-ordering diagnostic.
    /// A true result is therefore a handled-path indication, not an error-free analysis token.
    pub fn scalar_ordered_text_bin(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        let lhs_is_string = self.is_string_one(lhs_ty);
        let rhs_is_string = self.is_string_one(rhs_ty);
        if self.is_char_order_type(lhs_ty)
            && self.is_char_order_type(rhs_ty)
            && lhs_is_string == rhs_is_string
            && self.char_order_operand_ok(lhs, lhs_ty)
            && self.char_order_operand_ok(rhs, rhs_ty)
        {
            return true;
        }
        let lhs_is_infer = self.is_infer(self.resolve_inferred_type(lhs_ty));
        let rhs_is_infer = self.is_infer(self.resolve_inferred_type(rhs_ty));
        if !(self.is_text_family(lhs_ty) || lhs_is_infer)
            || !(self.is_text_family(rhs_ty) || rhs_is_infer)
        {
            return false;
        }
        // An unresolved scalar-evidenced operand is provisionally treated as textus. Do not
        // admit an inferred value against ASCII while it is still unknown; it will be unified
        // with textus below, so its family must match the textus side here as well.
        if (self.is_text(lhs_ty) || self.is_string_one(lhs_ty) || lhs_is_infer)
            != (self.is_text(rhs_ty) || self.is_string_one(rhs_ty) || rhs_is_infer)
        {
            return false;
        }
        if !self.is_provably_single_scalar_text(lhs) || !self.is_provably_single_scalar_text(rhs) {
            return false;
        }
        if lhs_is_infer {
            let text = self.text_type();
            self.unify_assign_issue(
                lhs_ty,
                text,
                lhs.span,
                radix_diagnostics::DiagnosticId::SemanticScalarTextOperandsRequired,
            );
        }
        if rhs_is_infer {
            let text = self.text_type();
            self.unify_assign_issue(
                rhs_ty,
                text,
                rhs.span,
                radix_diagnostics::DiagnosticId::SemanticScalarTextOperandsRequired,
            );
        }
        if !self.is_text_family(lhs_ty) || !self.is_text_family(rhs_ty) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticScalarTextOperandsRequired011,
                span,
            );
        }
        true
    }
}
