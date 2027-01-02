//! Acquisition policy at typed storage boundaries in HIR typechecking.
//!
//! Declarations, assignments, arguments, returns, fields, and elements call these helpers with
//! a destination `TypeId` and `StoreSite`. All types, names, spans, and HIR identities must come
//! from the checker's matching analysis. `check_store_expr` supplies an expected type and a
//! one-node pending-store marker consumed by `expr.rs`; `check_store_by_type` synthesizes first,
//! preserving union members; `coerce_store` handles a value already checked. A mere expected
//! type used to shape an operand is not, by itself, a storage boundary.
//!
//! Constants can be resolved here before ordinary typing. A constant outside a trapping slot,
//! or outside any integer slot marked compile-time, is diagnosed. Runtime stores may instead
//! introduce `Conversio { implicit: Some(site), .. }` for numeric narrowing, exact arithmetic
//! landing in word/decimal/trapping-float cells, and selected native-import scalar conversions.
//! Compatible indexed containers use their element's narrowing rule with one outer conversion.
//! Optional-to-plain refusals protect against silent unwraps; general mismatch checking remains
//! in expression/caller unification. A union with several candidate numeric members provides
//! no unique implicit target. Open inference slots bind instead of acting as declared cells.
//!
//! These helpers may intern types, update inference and the `word_ring` side table, replace
//! constant HIR, and allocate synthetic expression IDs seeded by `check_program`. An implicit
//! store preserves the old node as its source and allocates a fresh outer ID. Returned types
//! describe the store-facing result, which need not equal the child's recorded type. Named
//! diagnostics accumulate and some refusals recover as the slot type; no return value alone
//! proves acceptance. `ops.rs` and `integer_range.rs` own arithmetic typing and exact ranges;
//! `expr.rs` applies the closing store check, and downstream HIR/MIR consumers lower its node.
//! Source snippets for traps are sliced from already supplied text; this module performs no
//! file/process I/O or runtime conversion.

// Named issues raised here. Diagnostics are identified by `code` + `issue`;
// their message text lives in the locale packs.

use super::ops::IntFamily;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_types::numeric_range::IntRange;

/// Return the only value-producing statement of a stateless comptime body.
fn single_comptime_return(expr: &HirExpression) -> Option<&HirExpression> {
    let HirExpressionKind::Comptime(inner) = &expr.kind else {
        return None;
    };
    let HirExpressionKind::Block(block) = &inner.kind else {
        return None;
    };
    let [
        radix_hir::HirStatement {
            kind: radix_hir::HirStatementKind::Return(Some(value)),
            ..
        },
    ] = block.statements.as_slice()
    else {
        return None;
    };
    block.expr.is_none().then_some(value)
}

/// One store position as the checker sees it: the syntactic kind of slot a
/// value lands in, plus the facts a trap message or diagnostic needs. Built
/// incrementally with the `named`/`optional_slot`/`inferred_from`/
/// `compile_time` builders. This checker-only record does not prove assignability or perform
/// a store; `hir_store_site` exports only the diagnostic/runtime provenance needed by HIR.
#[derive(Clone, Copy)]
pub(super) struct StoreSite {
    /// The syntactic position: declaration, assignment, call argument,
    /// return, field, element, and so on. Used by store checks and retained in HIR for trap
    /// attribution; compile-time and optionality decisions use the separate flags below.
    pub(super) kind: HirStoreKind,
    /// Name of the receiving binding, field or parameter in the checker's interner.
    /// `None` denotes an unnamed site; it does not mean a missing binding lookup.
    pub(super) slot: Option<Symbol>,
    /// Span of the expression from which a receiving slot's type was inferred.
    /// `None` means no inference-origin span was supplied; it is independent of `slot`.
    pub(super) inferred_from: Option<radix_lexer::Span>,
    /// The store is in a compile-time position; this does not prove the value is constant.
    pub(super) compile_time: bool,
    /// The receiving slot is a `sponte` parameter or field: it is an optional
    /// target, so an optional value stored into it is not an unwrap.
    pub(super) optional_slot: bool,
    /// The destination is a declaration `_` type hole (`let _ x ← ...` /
    /// `mut _ x ← ...`). Unbound generic call-site witnesses never set this
    /// flag so `T` binds the full type, policy included (Ruling 51).
    pub(super) hole_decl: bool,
    /// The declaration `_` hole is mutable (`mut _`): acquiring a policy-typed
    /// integer value is refused with `inferred_mut_policy_value`.
    pub(super) mutable_hole: bool,
    /// Optional site-specific mismatch diagnostic replacing the generic expression mismatch.
    pub(super) mismatch_issue: Option<radix_diagnostics::DiagnosticId>,
    /// Whether compatible point stores may use Ruling 4 classification and runtime
    /// membership obligations. Disabled for domain-intrinsic queries (`S.ordinal`, `S.indices`).
    pub(super) allow_checked_point_store: bool,
}

impl StoreSite {
    /// Construct an unnamed site of `kind`, without an inference origin or policy flags.
    /// Callers must attach optionality and compile-time posture explicitly when applicable.
    pub(super) fn new(kind: HirStoreKind) -> Self {
        Self {
            kind,
            slot: None,
            inferred_from: None,
            compile_time: false,
            optional_slot: false,
            hole_decl: false,
            mutable_hole: false,
            mismatch_issue: None,
            allow_checked_point_store: true,
        }
    }

    /// Attach the receiving binding, field or parameter name, for messages.
    pub(super) fn named(mut self, slot: Symbol) -> Self {
        self.slot = Some(slot);
        self
    }

    /// Set whether the destination is a `sponte` parameter or field accepting absence.
    /// `false` clears the flag; the slot's type and kind are not changed.
    pub(super) fn optional_slot(mut self, optional: bool) -> Self {
        self.optional_slot = optional;
        self
    }

    /// Mark a declaration `_` type hole, recording whether the binding is `mut`.
    pub(super) fn hole_decl(mut self, mutable: bool) -> Self {
        self.hole_decl = true;
        self.mutable_hole = mutable;
        self
    }

    /// Attach the span of the expression an inferred (`_`) slot's type came
    /// from, so a later trap can quote it. `None` clears any previously attached span;
    /// extracting source text is deferred until `hir_store_site`.
    pub(super) fn inferred_from(mut self, from: Option<radix_lexer::Span>) -> Self {
        self.inferred_from = from;
        self
    }

    /// Mark a compile-time store position.
    pub(super) fn compile_time(mut self) -> Self {
        self.compile_time = true;
        self
    }
    /// Mark an authored construction `=` field.
    pub(super) fn construction_fact(mut self) -> Self {
        self.compile_time = true;
        self
    }

    /// Override the fallback mismatch diagnostic emitted if the stored value is incompatible.
    pub(super) fn with_mismatch_issue(mut self, issue: radix_diagnostics::DiagnosticId) -> Self {
        self.mismatch_issue = Some(issue);
        self
    }

    /// Control whether compatible point stores may use Ruling 4 classification.
    pub(super) fn allow_checked_point_store(mut self, allow: bool) -> Self {
        self.allow_checked_point_store = allow;
        self
    }
}

/// Construct an argument site, named only when written `name: value`.
///
/// `None` is a positional argument, not the absence of an argument. This helper sets no
/// optional-slot flag; call checking attaches that from the chosen parameter's contract.
pub(super) fn argument_site(name: Option<Symbol>) -> StoreSite {
    let site = StoreSite::new(HirStoreKind::Argument);
    match name {
        Some(name) => site.named(name),
        None => site,
    }
}

/// An integer slot: policy family, declared width and optional narrowed bounds.
#[derive(Clone, Copy)]
pub(super) struct IntSlot {
    /// Policy family of the slot: plain (trapping), `wrapping`, or
    /// `saturating`. Integer slots are never a named float policy.
    pub(super) family: IntFamily,
    /// Declared bit width of the carrier.
    width: NumericWidth,
    /// Explicit `lo‥hi` bounds when the slot is a constant-ranged cell
    /// (`policy<W, lo‥hi>`). `None` means the slot accepts the full range of `width`.
    ranged_bounds: Option<IntRange>,
    /// Whether the type is a ranged cell (`policy<W, lo‥hi>`), even if its bounds happen
    /// to equal the carrier's full range. Ranged wrapping cells cannot use word-ring marking.
    pub(super) ranged: bool,
    /// Inclusive symbolic ends when the range names size witnesses. The `ranged_bounds`
    /// above stays `None`; a witness slot accepts no constant at
    /// compile time and every store into it is checked against these ends at run
    /// time, except a store whose source already inhabits the same witness.
    pub(super) witness: Option<(radix_types::IndexId, radix_types::IndexId)>,
}

impl IntSlot {
    /// Whether the exact value lies inside the slot's range.
    fn holds(self, value: i128) -> bool {
        if let Some((lo, hi)) = self.ranged_bounds {
            return lo <= value && value <= hi;
        }
        if let Some((lo, hi)) = self.width.integer_range() {
            return lo <= value && value <= hi;
        }
        self.width
            .contains_magnus(&radix_types::Magnus::from_i128(value))
    }

    /// Whether an arbitrary-precision exact value lies inside the slot's range.
    fn holds_magnus(self, value: &radix_types::Magnus) -> bool {
        if let Some((lo, hi)) = self.ranged_bounds {
            return value.to_i128().is_some_and(|v| lo <= v && v <= hi);
        }
        self.width.contains_magnus(value)
    }

    /// Exact static value interval of this slot across all `1..=65535` widths.
    fn exact_range(self) -> Option<radix_types::numeric_range::ExactRange> {
        if let Some(bounds) = self.ranged_bounds {
            return Some(radix_types::numeric_range::ExactRange::from_int_range(
                bounds,
            ));
        }
        radix_types::numeric_range::ExactRange::from_width(self.width)
    }

    /// Whether every value representable by `self` lies inside `dst`'s static bounds.
    fn subset_of(self, dst: Self) -> bool {
        let (Some(src_range), Some(dst_range)) = (self.exact_range(), dst.exact_range()) else {
            return false;
        };
        src_range.lo >= dst_range.lo && src_range.hi <= dst_range.hi
    }

    /// Spelling used in diagnostics, `u8`, `i128`, `signed[200]`, or `saturating<u8>`.
    fn spelling(self) -> String {
        let width = self.width.faber_marker().into_owned();
        if let Some((lo, hi)) = self.ranged_bounds {
            let word = match self.family {
                IntFamily::Modular => "wrapping",
                IntFamily::Saturating => "saturating",
                IntFamily::Plain
                | IntFamily::Policy(_)
                | IntFamily::FloatParam(_)
                | IntFamily::IntegerParam(..)
                | IntFamily::DecimalParam(_) => "trapping",
            };
            return format!("{word}<{width}, {lo} … {hi}>");
        }
        match self.family {
            IntFamily::Plain => width,
            IntFamily::Modular => format!("wrapping<{width}>"),
            IntFamily::Saturating => format!("saturating<{width}>"),
            IntFamily::Policy(policy) => format!("{}<{width}>", policy.word()),
            IntFamily::FloatParam(_) | IntFamily::IntegerParam(..) | IntFamily::DecimalParam(_) => {
                width
            }
        }
    }
}

impl TypeChecker<'_> {
    /// Refuse an unmarked binding or assignment of an explicit value from a named place.
    /// The source has already been checked; do not visit it again.
    pub(super) fn reject_explicit_named_store(
        &mut self,
        expr: &HirExpression,
        value_ty: TypeId,
        slot_ty: Option<TypeId>,
    ) {
        self.reject_explicit_named_construction_field(
            expr,
            value_ty,
            slot_ty,
            radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker,
        );
    }

    /// Refuse an unmarked explicit value taken from a named place at a
    /// construction field. This is the same shared acquisition policy as the
    /// bind and assignment refusals, named with the construction-field issue
    /// the borrow pass uses for aggregate and ascribed constructions. The
    /// source has already been checked; do not visit it again.
    pub(super) fn reject_explicit_named_construction_field(
        &mut self,
        expr: &HirExpression,
        value_ty: TypeId,
        slot_ty: Option<TypeId>,
        issue: radix_diagnostics::DiagnosticId,
    ) {
        let value_ty = self.resolve_inferred_type(value_ty);
        let marked = slot_ty
            .map(|ty| self.resolve_inferred_type(ty))
            .is_some_and(|ty| {
                self.types.is_ref_view(ty)
                    || self.types.is_own_view(ty)
                    || self.types.is_copy_view(ty)
            });
        if !self.types.is_explicit_value_through_option(value_ty) || marked {
            return;
        }
        fn root(checker: &TypeChecker<'_>, expr: &HirExpression) -> Option<DefId> {
            // A none-only path cannot supply the bounded value, including when
            // it appears as a branch tail rather than a coalesce operand.
            if checker.presentation.none_only_paths.contains(&expr.id)
                || expr.ty.is_some_and(|ty| {
                    checker.types.equals(
                        checker.resolve_inferred_type(ty),
                        checker.types.primitive(Primitive::None),
                    )
                })
            {
                return None;
            }
            match &expr.kind {
                HirExpressionKind::Path(def) => Some(*def),
                HirExpressionKind::Field(base, _)
                | HirExpressionKind::Index(base, _)
                | HirExpressionKind::Deref(base) => root(checker, base),
                HirExpressionKind::NonNull(base, kind)
                    if !matches!(kind, radix_hir::HirNonNullKind::Call(_)) =>
                {
                    root(checker, base)
                }
                HirExpressionKind::OptionalChain(base, kind)
                    if !matches!(kind, radix_hir::HirOptionalChainKind::Call(_)) =>
                {
                    root(checker, base)
                }
                HirExpressionKind::Ascribe { source, .. } => root(checker, source),
                HirExpressionKind::Block(_)
                | HirExpressionKind::If { .. }
                | HirExpressionKind::Match { .. }
                | HirExpressionKind::PolicyDispatch { .. } => radix_hir::tails::branch_tails(expr)
                    .into_iter()
                    .find_map(|tail| root(checker, tail)),
                HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right) => {
                    root(checker, left).or_else(|| root(checker, right))
                }
                // Only intrinsic reads of existing elements preserve a named source;
                // ordinary calls and removal methods produce fresh values.
                HirExpressionKind::MethodCall(base, method, _, _, _) => {
                    let name = radix_intrinsics::IntrinsicId::from_canonical_key(
                        checker.interner?.resolve(*method),
                    );
                    let ty = checker.resolve_inferred_type(base.ty?);
                    let (_, ty) = checker.types.peel_access_marker(ty);
                    let read = match checker.types.get(ty) {
                        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => {
                            matches!(
                                name,
                                Some(
                                    radix_intrinsics::IntrinsicId::Get
                                        | radix_intrinsics::IntrinsicId::At
                                        | radix_intrinsics::IntrinsicId::First
                                        | radix_intrinsics::IntrinsicId::Last
                                        | radix_intrinsics::IntrinsicId::FindMatching
                                )
                            )
                        }
                        Type::Map(..) | Type::Ledger(..) => matches!(
                            name,
                            Some(
                                radix_intrinsics::IntrinsicId::Get
                                    | radix_intrinsics::IntrinsicId::At
                            )
                        ),
                        _ => false,
                    };
                    read.then(|| root(checker, base)).flatten()
                }
                _ => None,
            }
        }
        let Some(def) = root(self, expr) else { return };
        let name = self
            .binding_names
            .get(&def)
            .copied()
            .or_else(|| self.resolver.get_symbol(def).map(|symbol| symbol.name));
        let name = name
            .and_then(|name| self.interner.map(|i| i.resolve(name).to_owned()))
            .unwrap_or_else(|| "<value>".to_owned());
        let mut args = vec![("name", name)];
        if issue == radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace {
            args.push(("site", "field".to_owned()));
        }
        self.error_id_with_args(
            SemanticErrorKind::BoundedBufferCapture,
            issue,
            expr.span,
            &args,
        );
    }

    /// Reject an optional value (`T ∪ none`) stored into a declared cell that
    /// cannot hold `none`. The assignability relation unwraps
    /// `Option(T)` into `T` silently; a store into a plain cell is where that
    /// unwrap would trap far from the source of the optional, so it is a named
    /// error here. Returns `true` when it reported, so the caller skips the
    /// ordinary assignment unification. An open slot, a slot accepting `nihil`, or an
    /// incompatible payload returns `false` so ordinary inference/mismatch checking can run.
    /// This probe handles the outer `Option` form, not every nullable union representation.
    /// A flow-narrowed read, a `vel` result, and an `x!` unwrap already have the payload
    /// type and do not trigger this refusal.
    pub(super) fn reject_optional_into_plain_cell(
        &mut self,
        value_ty: TypeId,
        slot_ty: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        let peel = |checker: &Self, ty: TypeId| {
            let ty = checker.peel_nominal_aliases(ty);
            let ty = checker.types.peel_access_marker(ty).1;
            checker.peel_nominal_aliases(ty)
        };
        let value = peel(self, value_ty);
        let slot = peel(self, slot_ty);
        let Type::Option(inner) = self.types.get(value) else {
            return false;
        };
        let inner = *inner;
        let nihil = self.types.primitive(Primitive::None);
        if self.is_infer(slot)
            || self.infer_union_var_of(slot).is_some()
            || self.types.is_assignable(nihil, slot)
            || !self.types.is_assignable(inner, slot)
        {
            return false;
        }
        let found = self.format_type_for_diagnostic(value_ty);
        let expected = self.format_type_for_diagnostic(slot_ty);
        self.error_id_with_args(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::OptionalIntoPlainCell,
            span,
            &[("found", found), ("expected", expected)],
        );
        true
    }

    /// Check `expr` against a slot as a store: the slot's type is the expected
    /// type, and the value is narrowed, reduced or clamped at the slot under
    /// the slot's policy.
    ///
    /// The site is parked in `pending_store` for the duration of the
    /// expression check, so exactly the stored node — not its operands — is
    /// seen as landing in a slot when `check_expr_with_expected` applies its
    /// closing store rules. Constants are resolved before that, at compile
    /// time. A still-open slot (`_` or an unbound generic witness) binds instead
    /// of narrowing, except that an assignment uses the ordinary pending-store
    /// path. Once a generic witness `T` is bound to a concrete type, it acts as
    /// a declared store (Ruling 51). Inferred declarations (`let _`) drop integer
    /// store policy and keep decimal, trapping-float, or capped-integer store nodes.
    ///
    /// Call before checking `expr`: expression checking is not generally idempotent. There
    /// must be no outer pending site to preserve; the declared-slot path consumes then clears
    /// `pending_store`, rather than stacking it. Diagnostics and rewrites are retained on
    /// failure, and the returned store-facing type can differ from `expr.ty`.
    pub(super) fn check_store_expr(
        &mut self,
        expr: &mut HirExpression,
        slot_ty: TypeId,
        site: StoreSite,
    ) -> TypeId {
        if let Some(ty) = self.check_field_conversion_assign(expr, slot_ty) {
            return ty;
        }
        // A slot that is still an unresolved inference variable is an unbound
        // generic witness or an open `_`, not a declared type: it binds instead
        // of narrowing. Once a generic `T` has been bound (for instance by an
        // earlier argument), `is_declared_slot` is true and later arguments act
        // as stores into that bound type (Ruling 51).
        let open_slot = !self.is_declared_slot(slot_ty);
        if open_slot && site.kind != HirStoreKind::Assignment {
            if self.is_infer(slot_ty) && site.hole_decl {
                return self.check_inferred_decl_hole(expr, slot_ty, site);
            }
            // Arithmetic over a decimal or trapping-float cell in an unbound
            // generic slot keeps its rounding/cell store node; integer
            // arithmetic over a word keeps its range-rule plain type.
            if self.is_infer(slot_ty)
                && matches!(
                    expr.kind,
                    HirExpressionKind::Binary(..) | HirExpressionKind::Unary(..)
                )
            {
                let ty = self.check_expr(expr);
                let ty = self.word_inferred_slot(expr, ty, site);
                return self.unify_expected(ty, slot_ty, expr.span);
            }
            let ty = self.check_expr_with_expected(expr, Some(slot_ty));
            // A conditional, `discerne` or block that yields exact decimal
            // arithmetic rounds at the inferred `d64` slot too.
            if self.is_infer(slot_ty) && self.is_decimal_arithmetic(expr, ty) {
                return self.wrap_implicit_store(expr, ty, ty, site);
            }
            if self.is_infer(slot_ty) {
                return self.capped_inferred_slot(expr, ty, site);
            }
            return ty;
        }
        if let Some(ty) = self.constant_store(expr, slot_ty, site) {
            return ty;
        }
        if let Some(ty) = self.constant_float_store(expr, slot_ty, site) {
            return ty;
        }
        self.store_state.pending = Some(site);
        let ty = self.check_expr_with_expected(expr, Some(slot_ty));
        self.store_state.pending = None;
        ty
    }

    /// Check the initializer of an inferred declaration (`let _ x ← expr` or
    /// `mut _ x ← expr`).
    ///
    /// Synthesizes `expr` once without prematurely binding `slot_ty`, applies
    /// decimal / trapping-float / capped-integer inferred-slot store nodes,
    /// strips non-Plain integer store policy on `let _` (and rejects it with
    /// `SEM011:inferred_mut_policy_value` on `mut _`), and binds `slot_ty`.
    fn check_inferred_decl_hole(
        &mut self,
        expr: &mut HirExpression,
        slot_ty: TypeId,
        site: StoreSite,
    ) -> TypeId {
        let ty = self.check_expr(expr);
        let ty = self.word_inferred_slot(expr, ty, site);
        let ty = self.strip_inferred_policy_int(expr, ty, site.mutable_hole, site);
        let ty = if site.mutable_hole {
            self.widen_mutable_inferred_scalar_literal(expr, ty)
        } else {
            ty
        };
        if self.is_bottom(ty) {
            // This declaration has no other source of type evidence. Unlike
            // a call argument, the initializer alone defines its inferred type.
            self.unify_invariant_issue(
                ty,
                slot_ty,
                expr.span,
                radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
            )
        } else {
            self.unify_expected(ty, slot_ty, expr.span)
        }
    }

    /// Strip a non-Plain integer store policy (`saturating<W>`, `wrapping<W>`,
    /// or a ranged cell of either policy) to its plain integer width `W`,
    /// interning the plain type in the checker's table so it never falls back
    /// to the policy type. Returns `None` for plain integers (including
    /// trapping ranged cells) and all non-integer types.
    pub(super) fn plain_int_strip(&mut self, ty: TypeId) -> Option<TypeId> {
        let (_, slot) = self.store_int_slot(ty)?;
        matches!(slot.family, IntFamily::Saturating | IntFamily::Modular)
            .then(|| self.types.sized_numeric(Primitive::Int, slot.width))
    }

    /// Apply Ruling 51's inferred-binding rule to a synthesized initializer
    /// type: `mut _` from a policy-typed integer reports
    /// `SEM011:inferred_mut_policy_value`, and the binding lands at the plain
    /// width via an implicit store node. Plain and non-integer types return
    /// unchanged.
    pub(super) fn strip_inferred_policy_int(
        &mut self,
        expr: &mut HirExpression,
        ty: TypeId,
        mutable: bool,
        site: StoreSite,
    ) -> TypeId {
        let Some(plain) = self.plain_int_strip(ty) else {
            return ty;
        };
        if mutable {
            let found = self.format_type_for_diagnostic(ty);
            self.error_id_with_args(
                SemanticErrorKind::OperandTypesInvalid,
                radix_diagnostics::DiagnosticId::InferredMutPolicyValue,
                expr.span,
                &[("found", found)],
            );
        }
        self.wrap_implicit_store(expr, ty, plain, site)
    }

    /// Type-check a conversion-directed construction field initializer
    /// (`field ↤ expr [via ...] [⊥ ...]`) by filling the placeholder target
    /// with the resolved destination field type and routing through `check_conversion`.
    pub(super) fn check_field_conversion_assign(
        &mut self,
        expr: &mut HirExpression,
        slot_ty: TypeId,
    ) -> Option<TypeId> {
        if !self.field_conversion_assigns.contains(&expr.id) {
            return None;
        }
        let span = expr.span;
        let HirExpressionKind::Conversion {
            source,
            target,
            params,
            recovery,
            route,
            ..
        } = &mut expr.kind
        else {
            return None;
        };
        let target_resolved = self.resolve_inferred_type(slot_ty);
        if target_resolved == self.error_type {
            self.check_expr(source);
            if let Some(fallback) = recovery.as_deref_mut() {
                self.check_expr(fallback);
            }
            expr.ty = Some(self.error_type);
            return Some(self.error_type);
        }
        if self.destination_type_has_inference_hole(target_resolved) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ConversionAssignInferenceHoleDestination,
                span,
            );
            self.check_expr(source);
            if let Some(fallback) = recovery.as_deref_mut() {
                self.check_expr(fallback);
            }
            expr.ty = Some(self.error_type);
            return Some(self.error_type);
        }
        *target = HirConversionTarget::Type(slot_ty);
        let result_ty = self.check_conversion_with_id(
            expr.id,
            source,
            target,
            params,
            recovery.as_deref_mut(),
            route,
            false,
            span,
        );
        expr.ty = Some(result_ty);
        Some(result_ty)
    }

    /// Check `expr` on its own type, then apply the store rule: a constant is
    /// checked at compile time, and a narrower integer slot gets an implicit
    /// store node. Unlike `check_store_expr`, the slot is never handed to
    /// the expression as an expected type, so the expression keeps its own type
    /// (a thrown or yielded member of a union slot stays the member). Any other
    /// mismatch is left to the caller's assignment check. An open slot is not bound by this
    /// method: it only synthesizes the expression. For a declared slot, optional refusal
    /// returns the slot type after diagnosing; widening into `inf` and native-import scalar
    /// acquisition are also handled before returning an unchanged synthesized type.
    pub(super) fn check_store_by_type(
        &mut self,
        expr: &mut HirExpression,
        slot_ty: TypeId,
        site: StoreSite,
    ) -> TypeId {
        if let Some(ty) = self.check_field_conversion_assign(expr, slot_ty) {
            return ty;
        }
        if self.is_declared_slot(slot_ty) {
            if let Some(ty) = self.constant_store(expr, slot_ty, site) {
                return ty;
            }
            if let Some(ty) = self.constant_float_store(expr, slot_ty, site) {
                return ty;
            }
            let ty = self.check_expr(expr);
            // A thrown, yielded or element-stored optional does not unwrap
            // silently into a plain cell: the same named refusal as a
            // declaration store.
            if self.reject_optional_into_plain_cell(ty, slot_ty, expr.span) {
                return slot_ty;
            }
            if let Some(widened) = self.widen_into_rational(expr, ty, slot_ty) {
                return widened;
            }
            if let Some(widened) = self.widen_into_inf(expr, ty, slot_ty) {
                return widened;
            }
            if let Some(target) = self.optional_reduction_store_target(expr, ty, slot_ty) {
                return self.wrap_implicit_store(expr, ty, target, site);
            }
            if let Some(landed) = self.optional_int_policy_store(ty, slot_ty) {
                return landed;
            }
            if let Some(target) = self.implicit_store_target(expr, ty, slot_ty, site.kind) {
                return self.wrap_implicit_store(expr, ty, target, site);
            }
            if let Some(landed) = self.import_store_door(expr, ty, slot_ty, site) {
                return landed;
            }
            if let Some(landed) = self.check_point_store(expr, ty, slot_ty, site) {
                return landed;
            }
            return ty;
        }
        self.check_expr(expr)
    }

    /// Apply numeric/import acquisition to an already-checked value, then fall back to unification.
    ///
    /// `ty` is the expression's synthesized type and `slot_ty` its destination in this table.
    /// A selected implicit target rewrites the expression and returns that target; a handled
    /// optional-int policy store or import case can return the destination without a node.
    /// Otherwise `unify_expected` decides compatibility and recovery. This does not recheck
    /// constants or optional-to-plain acquisition: callers own compile-time constant handling
    /// and the optional refusal.
    pub(super) fn coerce_store(
        &mut self,
        expr: &mut HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
        site: StoreSite,
    ) -> TypeId {
        // The comptime body returns at the declared type; keep the site visible to evaluation.
        if matches!(expr.kind, HirExpressionKind::Comptime(_))
            && self.trapping_float_slot(slot_ty).is_some()
        {
            return self.unify_expected(ty, slot_ty, expr.span);
        }
        if let Some(target) = self.optional_reduction_store_target(expr, ty, slot_ty) {
            self.wrap_implicit_store(expr, ty, target, site)
        } else if let Some(landed) = self.optional_int_policy_store(ty, slot_ty) {
            landed
        } else if let Some(target) = self.implicit_store_target(expr, ty, slot_ty, site.kind) {
            self.wrap_implicit_store(expr, ty, target, site)
        } else if let Some(landed) = self.import_store_door(expr, ty, slot_ty, site) {
            landed
        } else if let Some(landed) = self.check_point_store(expr, ty, slot_ty, site) {
            landed
        } else if let Some(landed) = self.coerce_callable_discipline(expr, ty, slot_ty) {
            landed
        } else if let Some(issue) = site.mismatch_issue {
            self.unify_assign_issue(ty, slot_ty, expr.span, issue)
        } else {
            self.unify_expected(ty, slot_ty, expr.span)
        }
    }

    /// Recover statically known (possibly partial) axis coordinates for a point
    /// expression: a `PointConstruct`, a constant-ordinal `Space[i]` lookup, or an
    /// immutable binding initialized from one.
    pub(super) fn known_point_coords(
        &self,
        expr: &HirExpression,
    ) -> Option<Vec<Option<radix_types::SpaceAxisValue>>> {
        let mut current = expr;
        loop {
            match &current.kind {
                HirExpressionKind::Ascribe { source, .. }
                | HirExpressionKind::Conversion {
                    implicit: Some(_),
                    source,
                    ..
                } => current = source,
                HirExpressionKind::Widen { operand, .. } => current = operand,
                HirExpressionKind::Block(block) if block.statements.is_empty() => {
                    current = block.expr.as_deref()?;
                }
                _ => break,
            }
        }
        match &current.kind {
            HirExpressionKind::PointConstruct { .. } => {
                self.flow.point_expr_coords.get(&current.id).cloned()
            }
            HirExpressionKind::Path(def_id) => self.flow.point_coords.get(def_id).cloned(),
            HirExpressionKind::Field(object, name) => {
                let obj_ty = self.resolve_inferred_type(object.ty?);
                let (_, obj_ty) = self.types.peel_access_marker(obj_ty);
                let Type::Point(outer_space) = self.types.get(obj_ty).clone() else {
                    return None;
                };
                let outer_spec = self
                    .types
                    .resolve_space_ref_domain_readonly(&outer_space)
                    .ok()??;
                let axis = outer_spec.axis(*name)?;
                let outer_coords = self.known_point_coords(object)?;
                let coord = outer_coords.get(axis.order as usize)?.as_ref()?;
                let radix_types::SpaceAxisValue::Point(inner) = coord else {
                    return None;
                };
                Some(inner.coordinates.iter().cloned().map(Some).collect())
            }
            HirExpressionKind::Index(object, index) => {
                let obj_ty = self.resolve_inferred_type(object.ty?);
                let Type::Space(space_def) = self.types.get(obj_ty) else {
                    return None;
                };
                if self.types.space_mapping(*space_def).is_some() {
                    return None;
                }
                let ord = super::integer_range::const_int_value(index)?;
                let ord = u128::try_from(ord).ok()?;
                let domain = self.types.space_domain(*space_def)?;
                let dense = domain
                    .member_ordinal_to_dense_position(radix_types::MemberOrdinal(ord), self.types)
                    .ok()?;
                let decoded = domain.decode_dense_position(dense, self.types).ok()?;
                Some(decoded.coordinates.into_iter().map(Some).collect())
            }
            _ => None,
        }
    }

    fn extract_point_store_spaces(
        &self,
        ty: TypeId,
        slot_ty: TypeId,
    ) -> Option<(radix_types::SpaceRef, radix_types::SpaceRef, TypeId)> {
        let src_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(ty));
        let dst_resolved = self.peel_nominal_aliases(self.resolve_inferred_type(slot_ty));
        let (_, src_payload) = self.types.peel_access_marker(src_resolved);
        let (_, dst_payload) = self.types.peel_access_marker(dst_resolved);
        let src_payload = self.peel_nominal_aliases(self.resolve_inferred_type(src_payload));
        let dst_payload = self.peel_nominal_aliases(self.resolve_inferred_type(dst_payload));
        let dst_inner = self
            .types
            .nullable_inner(dst_payload)
            .map(|inner| self.peel_nominal_aliases(self.resolve_inferred_type(inner)))
            .unwrap_or(dst_payload);
        let (Type::Point(src_space), Type::Point(dst_space)) = (
            self.types.get(src_payload).clone(),
            self.types.get(dst_inner).clone(),
        ) else {
            return None;
        };
        Some((src_space, dst_space, dst_inner))
    }

    /// Return whether `ty` and `slot_ty` are compatible point types that the
    /// enclosing store site will classify under Ruling 4.
    pub(super) fn is_compatible_point_store_candidate(&self, ty: TypeId, slot_ty: TypeId) -> bool {
        if self.store_state.disallow_checked_point_store {
            return false;
        }
        let Some((src_space, dst_space, _)) = self.extract_point_store_spaces(ty, slot_ty) else {
            return false;
        };
        self.types.space_ref_subset(&src_space, &dst_space) == Some(true)
            || self.types.space_refs_compatible(&src_space, &dst_space)
    }

    /// Apply Ruling 4 individual point-store classification at a value-store site.
    ///
    /// Returns `None` for non-point stores, disabled sites (e.g. domain intrinsics),
    /// already-proven subsets (handled by ordinary assignability with zero obligation),
    /// and incompatible origins (handled by the existing mismatch error).
    fn check_point_store(
        &mut self,
        expr: &HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
        site: StoreSite,
    ) -> Option<TypeId> {
        if !site.allow_checked_point_store || self.store_state.disallow_checked_point_store {
            return None;
        }
        let (src_space, dst_space, dst_ty) = self.extract_point_store_spaces(ty, slot_ty)?;
        if self.types.space_ref_subset(&src_space, &dst_space) == Some(true) {
            return None;
        }
        if !self.types.space_refs_compatible(&src_space, &dst_space) {
            return None;
        }
        let dst_label = || match self.types.resolve_space_ref_domain_readonly(&dst_space) {
            Ok(Some(domain)) => self.space_def_display_name(domain.space_def_id),
            _ => self.format_type_for_diagnostic(slot_ty),
        };
        if let Some(coords) = self.known_point_coords(expr) {
            match self
                .types
                .check_space_point_membership_static(&dst_space, &coords)
            {
                Some(true) => return Some(slot_ty),
                Some(false) => {
                    self.error_id_with_args(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::SpacePointExcludedByPredicate,
                        expr.span,
                        &[("spatium", dst_label())],
                    );
                    return Some(self.error_type);
                }
                None => {}
            }
        }
        match self.types.classify_point_store(&src_space, &dst_space) {
            radix_types::PointStoreCompatibility::ProvenFit => Some(slot_ty),
            radix_types::PointStoreCompatibility::ProvenViolation => {
                self.error_id_with_args(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::SpacePointExcludedByPredicate,
                    expr.span,
                    &[("spatium", dst_label())],
                );
                Some(self.error_type)
            }
            radix_types::PointStoreCompatibility::UnresolvedCompatible => {
                self.shape_obligations.point_membership_checks.insert(
                    expr.id,
                    radix_hir::shape_obligations::PointStoreObligation {
                        destination: dst_space,
                        destination_ty: dst_ty,
                        span: expr.span,
                    },
                );
                Some(slot_ty)
            }
            radix_types::PointStoreCompatibility::Incompatible => None,
        }
    }

    /// Preserve an optional extremum's exact accumulator until the selected value
    /// reaches its concrete integer store. Empty reductions perform no conversion.
    ///
    /// The landing is a source assignment, so every target accepts it. A target
    /// that cannot lower the checked narrow refuses later with its own classified
    /// code; it must not report an expression type mismatch for this shape.
    fn optional_reduction_store_target(
        &self,
        expr: &HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
    ) -> Option<TypeId> {
        if self.is_infer(slot_ty)
            || !matches!(expr.kind, HirExpressionKind::Reduction {
                op: radix_hir::HirReductionOp::Min | radix_hir::HirReductionOp::Max,
                ref source, ref lockstep, ..
            } if matches!(source.kind, HirExpressionKind::Range { .. })
                || lockstep.iter().any(|extra| matches!(extra.source.kind, HirExpressionKind::Range { .. })))
        {
            return None;
        }
        let source = self.resolve_inferred_type(ty);
        let target = self.resolve_inferred_type(slot_ty);
        let (Type::Option(src), Type::Option(dst)) =
            (self.types.get(source), self.types.get(target))
        else {
            return None;
        };
        matches!(
            (self.types.get(*src), self.types.get(*dst)),
            (
                Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(128)),
                Type::Primitive(Primitive::Int | Primitive::Signed)
            )
        )
        .then_some(target)
    }

    /// Admit an unlabeled closure or same-module `fn` whose settled `{is_pure, is_static}`
    /// flags may satisfy an expected function type, recording a deferred discipline check.
    ///
    /// Local bindings (including unannotated `mut` bindings), parameters, and imported
    /// functions are excluded so plain function values never silently coerce to `pure`/`static`.
    /// `capture` and `readonly` remain explicit-only and are never inferred here.
    pub(super) fn coerce_callable_discipline(
        &mut self,
        expr: &HirExpression,
        ty: TypeId,
        expected: TypeId,
    ) -> Option<TypeId> {
        let key = match &expr.kind {
            HirExpressionKind::Closure(..) => {
                crate::passes::callable_discipline::CallableKey::Closure(expr.id)
            }
            HirExpressionKind::Path(def_id)
                if self.callables.local_body_functions.contains(def_id) =>
            {
                crate::passes::callable_discipline::CallableKey::Function(*def_id)
            }
            _ => return None,
        };
        let peel = |checker: &Self, id: TypeId| {
            let id = checker.resolve_inferred_type(id);
            let id = checker.types.peel_access_marker(id).1;
            checker.peel_nominal_aliases(id)
        };
        let src_sig = match self.types.get(peel(self, ty)) {
            Type::Func(sig) => sig,
            _ => return None,
        };
        let dst_ty = peel(self, expected);
        let dst_func_ty = match self.types.get(dst_ty) {
            Type::Func(_) => dst_ty,
            Type::Option(_) | Type::Union(_) => {
                self.single_slot_member(dst_ty, |t| matches!(t, Type::Func(_)))?
            }
            _ => return None,
        };
        let dst_sig = match self.types.get(peel(self, dst_func_ty)) {
            Type::Func(sig) => sig,
            _ => return None,
        };
        let require_pure = !src_sig.is_pure && dst_sig.is_pure;
        let require_static = !src_sig.is_static && dst_sig.is_static;
        if !(require_pure || require_static) {
            return None;
        }
        if (src_sig.is_capturing && !dst_sig.is_capturing)
            || (!src_sig.is_readonly && dst_sig.is_readonly)
            || src_sig.is_async != dst_sig.is_async
            || src_sig.is_generator != dst_sig.is_generator
            || src_sig.params.len() != dst_sig.params.len()
        {
            return None;
        }
        let mut promoted = src_sig.clone();
        promoted.is_pure |= dst_sig.is_pure;
        promoted.is_static |= dst_sig.is_static;
        let promoted_ty = self.types.function(promoted);
        let errors_before = self.errors.len();
        let unified = self.unify_expected(promoted_ty, expected, expr.span);
        if self.errors.len() == errors_before
            && self.resolve_inferred_type(unified) != self.error_type
        {
            self.callables.callable_coercions.push(
                crate::passes::callable_discipline::CallableCoercionObligation {
                    key,
                    require_pure,
                    require_static,
                    span: expr.span,
                    issue: radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
                },
            );
        }
        Some(unified)
    }

    /// Node-free store of an optional bounded-integer value (`saturating<u8> ∪ none`)
    /// into a same-width optional bounded-integer cell (`u8 ∪ none`) whose range
    /// already contains every source value (Ruling 51).
    ///
    /// Both sides must be `Type::Option` over a concrete integer slot of equal bit
    /// width (non-option unions carrying other payload members such as `u8 ∪ string`
    /// decline). A witness-ranged destination admits only the same witness; a static
    /// destination requires `src.range ⊆ dst.range`. Anything else declines so
    /// ordinary unification refuses it rather than dropping a runtime check or
    /// silently retyping a wider carrier.
    pub(super) fn optional_int_policy_store(&self, ty: TypeId, slot_ty: TypeId) -> Option<TypeId> {
        let peel = |mut id: TypeId| {
            loop {
                id = self.resolve_inferred_type(id);
                id = self.types.peel_access_marker(id).1;
                match self.types.get(id) {
                    Type::Alias(_, inner) => id = *inner,
                    _ => return id,
                }
            }
        };
        let (Type::Option(src_inner), Type::Option(dst_inner)) =
            (self.types.get(peel(ty)), self.types.get(peel(slot_ty)))
        else {
            return None;
        };
        let (src_int_ty, src) = self.store_int_slot(*src_inner)?;
        let (dst_int_ty, dst) = self.store_int_slot(*dst_inner)?;
        if src.width != dst.width || self.types.equals(src_int_ty, dst_int_ty) {
            return None;
        }
        let fits = match (self.types.witness_ranged_parts(src_int_ty), dst.witness) {
            (_, None) => src.subset_of(dst),
            (Some((_, _, src_lo, src_hi)), Some((dst_lo, dst_hi))) => {
                self.types.index_equals(src_lo, dst_lo) && self.types.index_equals(src_hi, dst_hi)
            }
            (None, Some(_)) => false,
        };
        fits.then_some(slot_ty)
    }

    /// The scalar door for target-native imports: an `ignotum`
    /// value observed at a scalar cell converts with implicit syntax but forced
    /// semantics, so the store wraps an implicit node carrying the coercion the
    /// consumer lowers for the target. The gate here is analysis-wide: `trusted_imports`
    /// must be nonempty and the value must type as `ignotum`; this helper does not inspect
    /// the expression's own import provenance. Integer, float, text and bool scalar slots
    /// get nodes. The nullable-scalar branch returns the destination without a node; an
    /// aggregate is diagnosed by name. `None` leaves ordinary unification responsible.
    fn import_store_door(
        &mut self,
        expr: &mut HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
        site: StoreSite,
    ) -> Option<TypeId> {
        if self.imports.trusted_imports.is_empty() || !self.is_declared_slot(slot_ty) {
            return None;
        }
        let peel = |checker: &Self, ty: TypeId| {
            let ty = checker.peel_nominal_aliases(ty);
            let ty = checker.types.peel_access_marker(ty).1;
            checker.peel_nominal_aliases(ty)
        };
        let value = peel(self, ty);
        if !matches!(self.types.get(value), Type::Primitive(Primitive::Unknown)) {
            return None;
        }
        let slot = peel(self, slot_ty);
        if let Some((int_ty, _)) = self.store_int_slot(slot) {
            return Some(self.wrap_implicit_store(expr, ty, int_ty, site));
        }
        if self
            .numeric_shape(slot)
            .is_some_and(|s| s.prim == Primitive::Float)
        {
            return Some(self.wrap_implicit_store(expr, ty, slot, site));
        }
        if matches!(self.types.get(slot), Type::Primitive(Primitive::String)) {
            return Some(self.wrap_implicit_store(expr, ty, slot, site));
        }
        if matches!(self.types.get(slot), Type::Primitive(Primitive::Bool)) {
            return Some(self.wrap_implicit_store(expr, ty, slot, site));
        }
        // A `T ∪ none` cell: the foreign null bridges verbatim, so the store
        // lands no coercion node. The emitted coercion itself raises at run
        // time when a null reaches the non-nullable scalar cell.
        if self.bridges_nullable_scalar_slot(slot) {
            return Some(slot_ty);
        }
        // An aggregate cell has no scalar conversion: a foreign value may only
        // land there through an authored `↦` conversion, so the store is
        // refused by name instead of by the ordinary unification.
        if self.is_aggregate_slot(slot) {
            let found = self.format_type_for_diagnostic(ty);
            let expected = self.format_type_for_diagnostic(slot_ty);
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ImportConversionRequired,
                expr.span,
                &[("found", found), ("expected", expected)],
            );
            return Some(slot_ty);
        }
        None
    }

    /// Whether `slot` is an aggregate cell, either directly or as the single
    /// non-`nihil` member of a `T ∪ none` cell. Only an authored `↦`
    /// conversion transfers trust into one of these.
    fn is_aggregate_slot(&self, slot: TypeId) -> bool {
        let peel = |ty: TypeId| {
            let ty = self.peel_nominal_aliases(ty);
            let ty = self.types.peel_access_marker(ty).1;
            self.peel_nominal_aliases(ty)
        };
        let members: Vec<TypeId> = match self.types.get(slot) {
            Type::Union(members) => members.clone(),
            Type::Option(inner) => vec![*inner],
            _ => vec![slot],
        };
        let mut aggregates = members
            .into_iter()
            .map(peel)
            .filter(|member| !matches!(self.types.get(*member), Type::Primitive(Primitive::None)));
        let Some(only) = aggregates.next() else {
            return false;
        };
        if aggregates.next().is_some() {
            return false;
        }
        matches!(
            self.types.get(only),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::Set(_)
                | Type::Map(..)
                | Type::Tensor(..)
                | Type::Vector(..)
                | Type::Matrix(..)
                | Type::Sparse(..)
                | Type::Tuple(_)
        )
    }

    /// Recognize an option or union with exactly one non-`nihil` member admitted as a scalar.
    ///
    /// This excludes aggregates but does not require a union to contain an explicit `nihil`
    /// member. The caller uses `true` to accept the destination without a conversion node;
    /// it is a type-shape predicate, not a runtime null check.
    fn bridges_nullable_scalar_slot(&self, slot: TypeId) -> bool {
        let peel = |ty: TypeId| {
            let ty = self.peel_nominal_aliases(ty);
            let ty = self.types.peel_access_marker(ty).1;
            self.peel_nominal_aliases(ty)
        };
        let members: Vec<TypeId> = match self.types.get(slot) {
            Type::Union(members) => members.clone(),
            Type::Option(inner) => vec![*inner],
            _ => return false,
        };
        let mut scalars = members
            .into_iter()
            .map(peel)
            .filter(|member| !matches!(self.types.get(*member), Type::Primitive(Primitive::None)));
        let Some(only) = scalars.next() else {
            return false;
        };
        if scalars.next().is_some() {
            return false;
        }
        self.store_int_slot(only).is_some()
            || self
                .numeric_shape(only)
                .is_some_and(|s| s.prim == Primitive::Float)
            || matches!(
                self.types.get(only),
                Type::Primitive(Primitive::String | Primitive::Bool)
            )
    }

    /// The implicit store node a value of type `ty` needs to land in `slot_ty`,
    /// trying each store rule in order: a bound-generic integer gate (Ruling 51),
    /// an integer narrowing, the 64-bit cap, a `wrapping`/`saturating` word, a
    /// `trapping` float cell, or a computed decimal. `None` keeps the ordinary
    /// assignment unification.
    fn implicit_store_target(
        &self,
        expr: &HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
        site_kind: HirStoreKind,
    ) -> Option<TypeId> {
        // A generic inference variable already bound to an integer type acts as
        // a declared store, but narrowing a wider runtime integer (or `inf`) into
        // a bound `T` stays refused (Ruling 51): admit only
        //   (a) a source whose range fits (or matching witness),
        //   (b) the same width/range with a different policy.
        // Compile-time constants are handled earlier by `constant_store`.
        // Reassignments into an inferred local (`mut _ x ← ...; x ← n`) carry
        // `HirStoreKind::Assignment` on the local's solved `Infer` type and keep
        // ordinary checked narrowing.
        if site_kind != HirStoreKind::Assignment
            && self.is_infer(slot_ty)
            && self.is_declared_slot(slot_ty)
            && let Some((dst_ty, dst)) = self.store_int_target(slot_ty)
        {
            let (src_ty, src) = self.store_int_slot(ty)?;
            let same_witness = match (self.types.witness_ranged_parts(src_ty), dst.witness) {
                (Some((_, _, src_lo, src_hi)), Some((dst_lo, dst_hi))) => {
                    self.types.index_equals(src_lo, dst_lo)
                        && self.types.index_equals(src_hi, dst_hi)
                }
                _ => false,
            };
            let range_fits = if dst.witness.is_some() {
                same_witness
            } else {
                src.subset_of(dst)
            };
            if !range_fits {
                return None;
            }
            if self.types.is_assignable(src_ty, dst_ty) {
                return self.capped_store_target(expr, ty, slot_ty);
            }
            return Some(dst_ty);
        }
        self.store_narrowing_target(ty, slot_ty)
            .or_else(|| self.integer_param_store_target(expr, ty, slot_ty))
            .or_else(|| self.capped_store_target(expr, ty, slot_ty))
            .or_else(|| self.word_store_target(ty, slot_ty))
            .or_else(|| self.cross_policy_float_store_target(ty, slot_ty))
            .or_else(|| self.trapping_float_store_target(expr, ty, slot_ty))
            .or_else(|| {
                // A solved generic witness is not a declared narrowing destination.
                // Assignments to inferred locals remain ordinary stores.
                if site_kind != HirStoreKind::Assignment && self.is_infer(slot_ty) {
                    None
                } else {
                    self.f64_to_f32_store_target(ty, slot_ty)
                }
            })
            .or_else(|| self.decimal_store_target(expr, ty, slot_ty))
    }

    /// Binary float cells exchange equal-width or losslessly widened values through the destination store.
    fn cross_policy_float_store_target(&self, ty: TypeId, slot_ty: TypeId) -> Option<TypeId> {
        let src = self.numeric_shape(self.resolve_inferred_type(ty))?;
        let dst = self.numeric_shape(self.resolve_inferred_type(slot_ty))?;
        let (Some(from), Some(to)) = (src.width, dst.width) else {
            return None;
        };
        if src.prim != Primitive::Float
            || dst.prim != Primitive::Float
            || !NumericWidth::is_widening_assignable(from, to)
        {
            return None;
        }
        if self.trapping_cell(ty).is_none() && self.trapping_cell(slot_ty).is_none() {
            return None;
        }
        (!self.types.equals(
            self.resolve_inferred_type(ty),
            self.resolve_inferred_type(slot_ty),
        ))
        .then_some(slot_ty)
    }

    /// A plain f64 value rounds when stored in a plain f32 cell.
    fn f64_to_f32_store_target(&self, ty: TypeId, slot_ty: TypeId) -> Option<TypeId> {
        let src = self.numeric_shape(self.resolve_inferred_type(ty))?;
        let dst = self.numeric_shape(self.resolve_inferred_type(slot_ty))?;
        (src.prim == Primitive::Float
            && src.family == IntFamily::Plain
            && src.width == Some(NumericWidth::F64)
            && dst.prim == Primitive::Float
            && dst.family == IntFamily::Plain
            && dst.width == Some(NumericWidth::F32))
        .then_some(slot_ty)
    }

    /// Finds the first `wrapping` or `saturating` word leaf in an arithmetic or
    /// bitwise expression. `None` means no origin was found, not a type error.
    /// This records an origin for existing inference and comparison checks; it
    /// does not determine the policy of an explicitly declared destination.
    pub(super) fn word_origin(&self, expr: &HirExpression) -> Option<TypeId> {
        if let Some((word, slot)) = expr.ty.and_then(|ty| self.store_int_slot(ty))
            && matches!(slot.family, IntFamily::Saturating | IntFamily::Modular)
        {
            // A ranged cell computes as its width: the word is the plain
            // `saturating<W>` or `wrapping<W>` it refines, whatever the range.
            return Some(self.types.ranged_int_base_existing(word));
        }
        match &expr.kind {
            HirExpressionKind::Binary(
                radix_hir::HirBinOp::Add
                | radix_hir::HirBinOp::Sub
                | radix_hir::HirBinOp::Mul
                | radix_hir::HirBinOp::Div
                | radix_hir::HirBinOp::Mod
                | radix_hir::HirBinOp::BitAnd
                | radix_hir::HirBinOp::BitOr
                | radix_hir::HirBinOp::BitXor,
                lhs,
                rhs,
            ) => self.word_origin(lhs).or_else(|| self.word_origin(rhs)),
            // A shift count never gives the result its word.
            HirExpressionKind::Binary(
                radix_hir::HirBinOp::Shl | radix_hir::HirBinOp::Shr,
                lhs,
                _,
            ) => self.word_origin(lhs),
            HirExpressionKind::Unary(
                radix_hir::HirUnOp::Neg | radix_hir::HirUnOp::BitNot,
                operand,
            ) => self.word_origin(operand),
            // A `summa` over a collection of words sums exactly like the
            // width (`sum_result_type`); the element word is what the store
            // reduces or clamps the total back into.
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if args.is_empty() && self.is_sum_method(*name) =>
            {
                let element = self.collection_element_type(receiver.ty?)?;
                let (word, slot) = self.store_int_slot(element)?;
                matches!(slot.family, IntFamily::Saturating | IntFamily::Modular)
                    .then(|| self.types.ranged_int_base_existing(word))
            }
            HirExpressionKind::MethodCall(receiver, ..)
                if expr.ty.and_then(|ty| self.store_int_slot(ty)).is_some() =>
            {
                self.word_origin(receiver)
            }
            HirExpressionKind::CallDefault { body, .. }
                if expr.ty.and_then(|ty| self.store_int_slot(ty)).is_some() =>
            {
                body.expr.as_deref().and_then(|tail| self.word_origin(tail))
            }
            _ => None,
        }
    }

    /// Whether `name` is the canonical (post-typecheck) `summa` method symbol.
    fn is_sum_method(&self, name: Symbol) -> bool {
        self.interner.is_some_and(|interner| {
            radix_intrinsics::IntrinsicId::from_canonical_key(interner.resolve(name))
                == Some(radix_intrinsics::IntrinsicId::Sum)
        })
    }

    /// Element type of an array or tensor-family collection type.
    fn collection_element_type(&self, ty: TypeId) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(self.types.peel_access_marker(resolved).1) {
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Tensor(inner, _)
            | Type::Sparse(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _) => Some(*inner),
            _ => None,
        }
    }

    /// Both operands come from the same word (a leaf or exact arithmetic over
    /// it), so a comparison joins them by value.
    pub(super) fn word_pair(&self, lhs: &HirExpression, rhs: &HirExpression) -> bool {
        matches!(
            (self.word_origin(lhs), self.word_origin(rhs)),
            (Some(a), Some(b)) if a == b
        )
    }

    /// Whether `expr` (of type `ty`) is decimal arithmetic: its value is
    /// computed exactly by the decimal model, so a slot must round and
    /// range-check it.
    fn is_decimal_arithmetic(&self, expr: &HirExpression, ty: TypeId) -> bool {
        self.decimal_slot_type(ty).is_some() && self.carries_exact_decimal(expr)
    }

    /// Whether `expr` can evaluate to an unrounded decimal intermediate:
    /// decimal `+ - * / ÷ %` and unary `-`, an extremum (`minimus`, `maximus`) with
    /// one such operand, `sqrt` or `abs` over one, or a conditional, `discerne` or
    /// block that yields one from any branch. `÷` over decimal
    /// operands is `/` in decimal arithmetic, so its store rounds like one; an
    /// integer `÷` is float-typed and never reaches this gate.
    fn carries_exact_decimal(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Binary(
                radix_hir::HirBinOp::Add
                | radix_hir::HirBinOp::Sub
                | radix_hir::HirBinOp::Mul
                | radix_hir::HirBinOp::Div
                | radix_hir::HirBinOp::TrueDiv
                | radix_hir::HirBinOp::Mod,
                ..,
            )
            | HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, _) => true,
            // `minimus` / `maximus` select one exact operand without rounding it, so the
            // selected value is an unrounded intermediate when either operand is one.
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if args.len() == 1 && self.is_extremum_method(*name) =>
            {
                self.carries_exact_decimal(receiver) || self.carries_exact_decimal(&args[0].expr)
            }
            // `sqrt` computes at the receiver's scale and `abs` preserves it;
            // neither rounds an exact receiver into a decimal slot.
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if args.is_empty() && self.is_exact_decimal_unary_method(*name) =>
            {
                self.carries_exact_decimal(receiver)
            }
            _ => radix_hir::tails::branch_tails(expr)
                .into_iter()
                .any(|tail| self.carries_exact_decimal(tail)),
        }
    }

    /// Whether `name` is the canonical (post-typecheck) `minimus` or `maximus` method symbol.
    fn is_extremum_method(&self, name: Symbol) -> bool {
        self.interner.is_some_and(|interner| {
            matches!(
                radix_intrinsics::IntrinsicId::from_canonical_key(interner.resolve(name)),
                Some(
                    radix_intrinsics::IntrinsicId::Minimum | radix_intrinsics::IntrinsicId::Maximum
                )
            )
        })
    }

    /// Whether `name` is a canonical unary method preserving an exact decimal tail.
    fn is_exact_decimal_unary_method(&self, name: Symbol) -> bool {
        self.interner.is_some_and(|interner| {
            matches!(
                radix_intrinsics::IntrinsicId::from_canonical_key(interner.resolve(name)),
                Some(radix_intrinsics::IntrinsicId::Sqrt | radix_intrinsics::IntrinsicId::Abs)
            )
        })
    }

    /// The `d64` type of a concrete slot type (aliases and access markers
    /// peeled), or of the single decimal member of an optional or union.
    fn decimal_slot_type(&self, ty: TypeId) -> Option<TypeId> {
        let direct = |ty: TypeId| {
            let mut ty = self.resolve_inferred_type(ty);
            ty = self.types.peel_access_marker(ty).1;
            while let Type::Alias(_, inner) = self.types.get(ty) {
                ty = self.resolve_inferred_type(*inner);
            }
            (matches!(self.types.get(ty), Type::Primitive(Primitive::Decimal))
                || matches!(
                    self.types.get(ty),
                    Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
                )
                || self.is_decimal_param_type(ty))
            .then_some(ty)
        };
        if let Some(found) = direct(ty) {
            return Some(found);
        }
        let resolved = self.resolve_inferred_type(ty);
        let members: Vec<TypeId> = match self.types.get(self.types.peel_access_marker(resolved).1) {
            Type::Union(members) => members.clone(),
            Type::Option(inner) => vec![*inner],
            _ => return None,
        };
        let mut numeric = members.into_iter().filter_map(direct);
        let only = numeric.next()?;
        numeric.next().is_none().then_some(only)
    }

    /// The `d64` slot a computed decimal lands in: the slot rounds the
    /// exact value half-even to scale 8 and traps outside the carrier range.
    fn decimal_store_target(
        &self,
        expr: &HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
    ) -> Option<TypeId> {
        if !self.is_decimal_arithmetic(expr, ty) {
            return None;
        }
        self.decimal_slot_type(slot_ty)
    }

    /// Mark operators eligible for word arithmetic under a `wrapping<W>` acquisition.
    ///
    /// Modular reduction commutes with addition, subtraction, multiplication, left shift
    /// at a fixed count, bitwise operators, negation, and complement, so those trees may
    /// retain word arithmetic.
    /// Division, remainder, right shift, and shift counts can observe bits lost by early
    /// reduction and are not traversed as ring values.
    /// Marks use HIR IDs; call before expression rewrites change those identities. Only an
    /// unranged modular destination gets marks; all other targets leave the table unchanged.
    pub(super) fn mark_word_ring(&mut self, expr: &HirExpression, slot_ty: TypeId) {
        let Some((word, slot)) = self.store_int_target(slot_ty) else {
            return;
        };
        // A ranged slot need not span a power of two, and carrier-width reduction need
        // not equal reduction into its declared interval. Keep all ranged slots exact.
        if slot.family == IntFamily::Modular && !slot.ranged {
            self.mark_word_ring_node(expr, word);
        }
    }

    /// Recursion of `mark_word_ring`: record `expr`'s first operand and
    /// foldable constant expressions against `word` while walking only the operators whose
    /// per-step reduction is unobservable. `Shl` walks only its value operand;
    /// shift counts remain exact. A right shift marks only its value operand,
    /// never descending into it, so the shift can stay in the ring only when
    /// that operand is already the word. Division and remainder stop traversal
    /// entirely, so their value intermediates are not marked by this walk.
    fn mark_word_ring_node(&mut self, expr: &HirExpression, word: TypeId) {
        use radix_hir::{HirBinOp, HirUnOp};
        // A compound constant must be discoverable by constant_joins_word_ring,
        // not just its constituent leaves.
        if super::integer_range::is_const_int(expr) {
            self.store_state.word_ring.insert(expr.id, word);
        }
        match &expr.kind {
            HirExpressionKind::Binary(op, lhs, rhs) => match op {
                HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::BitAnd
                | HirBinOp::BitOr
                | HirBinOp::BitXor => {
                    self.store_state.word_ring.insert(lhs.id, word);
                    self.mark_word_ring_node(lhs, word);
                    self.mark_word_ring_node(rhs, word);
                }
                HirBinOp::Shl => {
                    self.store_state.word_ring.insert(lhs.id, word);
                    self.mark_word_ring_node(lhs, word);
                }
                HirBinOp::Shr if self.body.posture.is_device_function() => {
                    // A kernel right shift may observe bits an earlier
                    // reduction dropped, so its value tree stays exact.
                    // Marking only its value node lets the shift itself stay
                    // in the destination ring when that value is already the
                    // word; host arithmetic keeps its exact-intermediate cap.
                    self.store_state.word_ring.insert(lhs.id, word);
                }
                _ => {}
            },
            HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::BitNot, operand) => {
                self.store_state.word_ring.insert(operand.id, word);
                self.mark_word_ring_node(operand, word);
            }
            _ => {}
        }
    }

    /// Whether `expr`, a written integer constant, is an operand of a ring
    /// operator of a `wrapping<W>` store beside a `peer` of that word and fits
    /// it: it then takes the word. Constants with an intermediate outside the
    /// word stay exact as well, so checking them cannot overflow prematurely.
    pub(super) fn constant_joins_word_ring(&self, expr: &HirExpression, peer: TypeId) -> bool {
        let Some(&word) = self.store_state.word_ring.get(&expr.id) else {
            return false;
        };
        fn safe_intermediates(expr: &HirExpression, slot: IntSlot) -> bool {
            if !super::integer_range::const_int_value(expr).is_some_and(|value| slot.holds(value)) {
                return false;
            }
            match &expr.kind {
                HirExpressionKind::Binary(_, lhs, rhs) => {
                    safe_intermediates(lhs, slot) && safe_intermediates(rhs, slot)
                }
                HirExpressionKind::Unary(_, operand) => safe_intermediates(operand, slot),
                _ => true,
            }
        }
        self.types.equals(self.resolve_inferred_type(peer), word)
            && self
                .store_int_slot(word)
                .is_some_and(|(_, slot)| safe_intermediates(expr, slot))
    }

    /// Select the destination ring for host arithmetic over two nonconstant,
    /// concrete integer values. Constants retain the separate fit rules and
    /// device expressions retain their kernel-specific admission checks.
    pub(super) fn dynamic_arithmetic_word(
        &self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        if self.body.posture.is_device_function()
            || super::integer_range::is_const_int(lhs)
            || super::integer_range::is_const_int(rhs)
            || super::integer_range::const_int_value_resolved(
                lhs,
                &self.const_values.const_int_values,
            )
            .is_some()
            || super::integer_range::const_int_value_resolved(
                rhs,
                &self.const_values.const_int_values,
            )
            .is_some()
        {
            return None;
        }
        for ty in [lhs_ty, rhs_ty] {
            let shape = self.integer_shape(self.resolve_inferred_type(ty))?;
            if shape.is_decimal() {
                return None;
            }
            shape.width?;
        }
        self.store_state.word_ring.get(&lhs.id).copied()
    }

    /// Whether the operator whose first operand is `first` is a ring operator
    /// of a `wrapping<W>` store and every operand is an integer value — an
    /// integer slot type, an unbounded `inf`, or an inference hole: it is then
    /// kept out of exact range typing and typed by value, and the destination's
    /// ring reduces each step. A written constant still joins only when it fits
    /// the word (`constant_joins_word_ring`).
    pub(super) fn in_word_ring(&self, first: &HirExpression, operand_tys: &[TypeId]) -> bool {
        if !self.store_state.word_ring.contains_key(&first.id) {
            return false;
        }
        operand_tys.iter().all(|&ty| {
            let resolved = self.resolve_inferred_type(ty);
            self.is_infer(resolved)
                || self.is_inf_type(resolved)
                || self.store_int_slot(resolved).is_some()
        })
    }

    /// The destination word of a ring shift whose value is already that
    /// word. The count stays exact at its own width — the exact sum of two
    /// word operands can exceed the word — so it need not match the word, and
    /// the shifted result reduces in the word like every other ring operator.
    /// A kernel right shift's value can observe bits that reduction dropped,
    /// so it is a ring shift only when its value operand is already the
    /// destination word: the mark walk never descends through a right shift,
    /// so a wider operand tree stays exact. Host arithmetic keeps the exact
    /// intermediate cap and never uses a right-shift ring.
    pub(super) fn word_ring_shift(
        &self,
        op: radix_hir::HirBinOp,
        first: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let right_shift = op == radix_hir::HirBinOp::Shr;
        if op != radix_hir::HirBinOp::Shl
            && !(right_shift && self.body.posture.is_device_function())
        {
            return None;
        }
        let &word = self.store_state.word_ring.get(&first.id)?;
        if !self.types.equals(self.resolve_inferred_type(lhs_ty), word) {
            return None;
        }
        let count = self.resolve_inferred_type(rhs_ty);
        self.store_int_slot(count).is_some().then_some(word)
    }

    /// The `wrapping` or `saturating` slot an integer value lands in: a
    /// different integer type is reduced or clamped into the destination slot,
    /// whatever policy the source carried.
    fn word_store_target(&self, ty: TypeId, slot_ty: TypeId) -> Option<TypeId> {
        self.store_int_slot(ty)?;
        let (dst_ty, dst) = self.store_int_target(slot_ty)?;
        (matches!(dst.family, IntFamily::Saturating | IntFamily::Modular)
            && !self.types.equals(self.resolve_inferred_type(ty), dst_ty))
        .then_some(dst_ty)
    }

    /// Apply inferred-slot store rules to an unannotated or `_` slot's initializer.
    ///
    /// Decimal intermediates acquire a rounding node; trapping-float arithmetic returns to its
    /// cell; integer arithmetic over a policy word keeps its range-rule plain type without
    /// re-acquiring the origin word (Ruling 51); plain capped `i64` arithmetic still gets a
    /// range check. Otherwise the initializer keeps its own type.
    /// Call after synthesis with `ty` from the same expression; a selected policy rewrites HIR.
    pub(super) fn word_inferred_slot(
        &mut self,
        init: &mut HirExpression,
        ty: TypeId,
        site: StoreSite,
    ) -> TypeId {
        // A decimal computed exactly lands in the inferred `d64` slot rounded
        // at the store: the slot's type is the expression's type.
        if self.is_decimal_arithmetic(init, ty) {
            return self.wrap_implicit_store(init, ty, ty, site);
        }
        // Float arithmetic and float-method calls over policy cells are value
        // computations: an inferred slot keeps the cell so the declaration is
        // the store that checks it. Integer arithmetic over a policy word keeps
        // its range-rule plain type (Ruling 51).
        let is_arithmetic = matches!(
            init.kind,
            HirExpressionKind::Binary(..)
                | HirExpressionKind::Unary(..)
                | HirExpressionKind::MethodCall(..)
        );
        match self.trapping_float_origin(init) {
            // Arithmetic over a `trapping` float is a bare float until it
            // is stored; an inferred slot keeps the cell, so the
            // declaration is the store that checks it.
            Some(cell) if is_arithmetic && self.is_plain_float(ty) => {
                self.wrap_implicit_store(init, ty, cell, site)
            }
            _ => self.capped_inferred_slot(init, ty, site),
        }
    }

    /// The policy float cell whose arithmetic `expr` is, if any: the
    /// first `trapping<W>` or ranged float operand of a `+ - * / % ÷` / unary `-` tree,
    /// or of a float method call on such a cell (`.maximum`, `.sqrt`, … compute as on
    /// the bare width). A ranged operand maps to its plain base cell (`ranged_float_base_existing`)
    /// so operands of different ranges within the same policy and width mix freely.
    /// Such an expression is a number, not a slot, so its type is the bare float `W`
    /// and its value may be non-finite or out of range; the cell is what a store checks
    /// or clamps it against — no operation itself traps.
    pub(super) fn trapping_float_origin(&self, expr: &HirExpression) -> Option<TypeId> {
        if let Some(cell) = expr.ty.and_then(|ty| self.trapping_cell(ty)) {
            return Some(self.types.ranged_float_base_existing(cell));
        }
        match &expr.kind {
            HirExpressionKind::Binary(
                radix_hir::HirBinOp::Add
                | radix_hir::HirBinOp::Sub
                | radix_hir::HirBinOp::Mul
                | radix_hir::HirBinOp::Div
                | radix_hir::HirBinOp::Mod
                | radix_hir::HirBinOp::TrueDiv,
                lhs,
                rhs,
            ) => self
                .trapping_float_origin(lhs)
                .or_else(|| self.trapping_float_origin(rhs)),
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) => {
                self.trapping_float_origin(operand)
            }
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                self.trapping_float_origin(receiver).or_else(|| {
                    args.iter()
                        .find_map(|arg| self.trapping_float_origin(&arg.expr))
                })
            }
            _ => None,
        }
    }

    /// The checked float cell a type is (`trapping<W>` or `saturating<W>`, or any
    /// ranged float cell of either policy), aliases and access markers peeled.
    fn trapping_cell(&self, ty: TypeId) -> Option<TypeId> {
        let mut ty = self.resolve_inferred_type(ty);
        ty = self.types.peel_access_marker(ty).1;
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = self.resolve_inferred_type(*inner);
        }
        matches!(
            self.types.get(ty),
            Type::PolicyFloat(
                radix_types::FloatPolicy::Trapping | radix_types::FloatPolicy::Saturating,
                _
            ) | Type::RangedFloat { .. }
        )
        .then_some(ty)
    }

    /// Whether `ty` is a bare float (no policy cell): the type of arithmetic
    /// over a `trapping` operand.
    fn is_plain_float(&self, ty: TypeId) -> bool {
        self.numeric_shape(self.resolve_inferred_type(ty))
            .is_some_and(|shape| shape.prim == Primitive::Float && shape.family == IntFamily::Plain)
    }

    /// The checked float slot a store lands in: the slot itself, or the single
    /// numeric member of an optional or union (as for an integer slot).
    fn trapping_float_slot(&self, slot_ty: TypeId) -> Option<TypeId> {
        if let Some(cell) = self.trapping_cell(slot_ty) {
            return Some(cell);
        }
        let resolved = self.resolve_inferred_type(slot_ty);
        let members: Vec<TypeId> = match self.types.get(self.types.peel_access_marker(resolved).1) {
            Type::Union(members) => members.clone(),
            Type::Option(inner) => vec![*inner],
            _ => return None,
        };
        let mut numeric = members.into_iter().filter(|member| {
            self.numeric_shape(self.resolve_inferred_type(*member))
                .is_some()
        });
        let only = numeric.next()?;
        if numeric.next().is_some() {
            return None;
        }
        self.trapping_cell(only)
    }

    /// The checked float slot a stored float lands in:
    /// - For a ranged float slot (`trapping` or `saturating`): every store into a ranged float
    ///   cell — literals, constant expressions, arithmetic from a cell of the same base
    ///   policy/width, and values from the same or another range / unranged cell of the same base —
    ///   gets an implicit store node. Only an authored `↦` or `↤` conversion already targeting that
    ///   exact ranged float skips an extra wrapper.
    /// - For an unranged `trapping<W>` or `saturating<W>` slot: arithmetic over a cell of the
    ///   same width gets that cell's store check; untyped float constants that violate or clamp
    ///   under the cell's policy (`∞`, `-∞`, `NaN`, or format-forbidden literals such as `0.0` in
    ///   unsigned exponent-only floats) also get an implicit store node; an in-domain cell leaf
    ///   stored into its own cell needs no node.
    fn trapping_float_store_target(
        &self,
        expr: &HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
    ) -> Option<TypeId> {
        let target = self.trapping_float_slot(slot_ty)?;
        // Deferred constants need a store node so the post-comptime check can
        // validate their value before narrowing it to the destination width.
        if self.deferred_float_store_expr(expr)
            && self.const_float_exact(expr).is_none()
            && self.is_plain_float(ty)
            && self.numeric_shape(ty).and_then(|s| s.width) == Some(NumericWidth::F64)
            && self.numeric_shape(target).and_then(|s| s.width) == Some(NumericWidth::F32)
        {
            return Some(target);
        }
        let target_base = self.types.ranged_float_base_existing(target);
        if self.types.ranged_float_parts(target).is_some() {
            let ty_resolved = self.resolve_inferred_type(ty);
            let (_, ty_peeled) = self.types.peel_access_marker(ty_resolved);
            if Self::is_untyped_float_constant(expr) {
                let same_width = self.numeric_shape(ty_peeled).map(|s| s.width)
                    == self.numeric_shape(target).map(|s| s.width);
                return same_width.then_some(target);
            }
            if matches!(
                expr.kind,
                HirExpressionKind::Conversion { implicit: None, .. }
                    | HirExpressionKind::ConversionAssign { .. }
            ) && self.types.equals(ty_peeled, target)
            {
                return None;
            }
            let ty_base = self.types.ranged_float_base_existing(ty_peeled);
            if self.types.equals(ty_base, target_base) {
                return Some(target);
            }
            if self.is_plain_float(ty) {
                if let Some((radix_types::FloatPolicy::Saturating, ..)) =
                    self.types.ranged_float_parts(target)
                    && self.numeric_shape(ty).map(|shape| shape.width)
                        == self.numeric_shape(target).map(|shape| shape.width)
                {
                    return Some(target);
                }
                let origin = self.trapping_float_origin(expr)?;
                return self.types.equals(origin, target_base).then_some(target);
            }
            return None;
        }
        // WHY: a non-finite or format-forbidden literal (`∞`, `-∞`, `NaN`, or `0.0` in
        // unsigned exponent-only formats) adopts the cell's type during literal checking
        // rather than typing as a plain float, so it must still acquire an implicit store
        // node to enforce the cell's runtime trap or finite clamp.
        if self
            .trapping_cell(ty)
            .is_some_and(|src| self.types.equals(src, target))
            && self.carries_unchecked_policy_float_constant(expr, target)
        {
            return Some(target);
        }
        if !self.is_plain_float(ty) {
            return None;
        }
        // A plain float of the cell's width lands unchecked in an unranged
        // `saturating<W>` slot: the store clamp and NaN trap are the policy.
        let target_plain = self
            .types
            .peel_access_marker(self.resolve_inferred_type(target))
            .1;
        if matches!(
            self.types.get(target_plain),
            Type::PolicyFloat(radix_types::FloatPolicy::Saturating, _)
        ) && self.numeric_shape(ty).map(|shape| shape.width)
            == self.numeric_shape(target).map(|shape| shape.width)
        {
            return Some(target);
        }
        // Arithmetic over written constants alone (`-(1.5 + 2.5)`) is typed
        // at the slot's width and has no cell of its own: the slot is its
        // cell, and the store checks the folded value.
        let origin = self.trapping_float_origin(expr).or_else(|| {
            (Self::is_untyped_float_constant(expr)
                && !super::ops::is_numeric_literal(expr)
                && self
                    .numeric_shape(self.resolve_inferred_type(ty))
                    .map(|s| s.width)
                    == self.numeric_shape(target).map(|s| s.width))
            .then_some(target)
        })?;
        self.types.equals(origin, target).then_some(target)
    }

    // Preserve a store for pure constant expressions whose value is not yet known.
    // The post-comptime checker follows aliases and decides whether they actually
    // depend on an evaluated binding; ordinary runtime paths must not qualify.
    fn deferred_float_store_expr(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(def) => {
                self.const_values.deferred_comptime.contains(def)
                    || self.const_values.consts.contains_key(def)
                    || self.const_values.compile_time_locals.contains(def)
            }
            HirExpressionKind::Literal(_) => true,
            HirExpressionKind::Unary(_, operand)
            | HirExpressionKind::Widen { operand, .. }
            | HirExpressionKind::Conversion {
                source: operand, ..
            } => self.deferred_float_store_expr(operand),
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.deferred_float_store_expr(lhs) && self.deferred_float_store_expr(rhs)
            }
            _ => false,
        }
    }

    /// Whether `expr` (or any branch, coalesce, or ascription tail supplying its
    /// value) is an untyped float constant whose value requires a runtime
    /// `PolicyFloat` store check or clamp.
    fn carries_unchecked_policy_float_constant(
        &self,
        expr: &HirExpression,
        target: TypeId,
    ) -> bool {
        if Self::is_untyped_float_constant(expr) {
            return self
                .const_float_for_slot(expr, target)
                .is_some_and(|value| self.policy_float_constant_needs_store(target, value));
        }
        match &expr.kind {
            HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right) => {
                self.carries_unchecked_policy_float_constant(left, target)
                    || self.carries_unchecked_policy_float_constant(right, target)
            }
            HirExpressionKind::Ascribe { source, .. } => {
                self.carries_unchecked_policy_float_constant(source, target)
            }
            _ => radix_hir::tails::branch_tails(expr)
                .into_iter()
                .any(|tail| self.carries_unchecked_policy_float_constant(tail, target)),
        }
    }

    /// Whether storing constant `value` into an unranged `PolicyFloat` cell
    /// requires a runtime store check or clamp (`trapping` failure, `saturating`
    /// NaN trap, or `saturating` clamping past bare width rounding).
    fn policy_float_constant_needs_store(&self, target: TypeId, value: f64) -> bool {
        let Some(cell) = self.trapping_cell(target) else {
            return false;
        };
        let Type::PolicyFloat(policy, width) = self.types.get(cell) else {
            return false;
        };
        let Some(fmt) = width.float_format() else {
            return !value.is_finite();
        };
        match policy {
            radix_types::FloatPolicy::Trapping => fmt.trapping_store_fails(value),
            radix_types::FloatPolicy::Saturating => {
                value.is_nan()
                    || value.is_infinite()
                    || fmt.finite_saturating_round_f64(value).to_bits()
                        != fmt.round_f64(value).to_bits()
            }
        }
    }

    /// The expected type handed to the operand of a unary `-` whose own
    /// expected type is a `trapping<W>` cell. A written constant keeps the
    /// cell (it adopts it); constant arithmetic is hinted the bare
    /// `W` it will have; any other operand is a value of its own type, so the
    /// cell is no hint for it.
    pub(super) fn unary_float_cell_expected(
        &mut self,
        operand: &HirExpression,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let Some(cell) = expected.and_then(|ty| self.trapping_cell(ty)) else {
            return expected;
        };
        if super::ops::is_numeric_literal(operand) {
            return expected;
        }
        if !Self::is_untyped_float_constant(operand) {
            return None;
        }
        let width = match self.types.get(cell) {
            Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } => *width,
            _ => return expected,
        };
        Some(self.bare_float_type(width))
    }

    /// The bare (policy-less) float type of `width`: the default float for
    /// `f64`, else the sized numeric. This is the type arithmetic over a
    /// `trapping<W>` cell has before a store checks it.
    pub(super) fn bare_float_type(&mut self, width: NumericWidth) -> TypeId {
        if width == NumericWidth::F64 {
            self.float_type()
        } else {
            self.types.sized_numeric(Primitive::Float, width)
        }
    }

    /// Both operands of a float operator agree on the `trapping` cell: an
    /// operand that is `trapping` arithmetic (a bare float of the cell's
    /// width) never meets a bare float variable or another cell. An untyped
    /// constant joins either side. Reports and returns `false` otherwise.
    pub(super) fn trapping_float_operands_agree(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        span: radix_lexer::Span,
    ) -> bool {
        let bare = |checker: &Self, expr: &HirExpression| {
            expr.ty.is_some_and(|ty| checker.is_plain_float(ty))
                && !Self::is_untyped_float_constant(expr)
        };
        let agree = match (
            self.trapping_float_origin(lhs),
            self.trapping_float_origin(rhs),
        ) {
            (Some(a), Some(b)) => self.types.equals(a, b),
            (Some(_), None) => !bare(self, rhs),
            (None, Some(_)) => !bare(self, lhs),
            (None, None) => true,
        };
        if !agree {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::PolicyFloatFamilyMismatch,
                span,
            );
        }
        agree
    }

    /// The type of arithmetic whose operands both come from one `trapping<W>`
    /// cell (agreement is checked by `trapping_float_operands_agree`):
    /// the bare float `W`, whichever operand is the leaf cell and whichever is
    /// already bare arithmetic over it or an untyped float constant tree of the
    /// same width. `None` when neither operand has a cell.
    pub(super) fn trapping_float_join(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> Option<TypeId> {
        let same_float_width = |expr: &HirExpression, width: NumericWidth| {
            Self::is_untyped_float_constant(expr)
                && expr
                    .ty
                    .and_then(|ty| self.numeric_shape(self.resolve_inferred_type(ty)))
                    .is_some_and(|shape| {
                        shape.prim == Primitive::Float && shape.width == Some(width)
                    })
        };
        let cell_width = |cell: TypeId| match self.types.get(cell) {
            Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } => Some(*width),
            _ => None,
        };
        let width = match (
            self.trapping_float_origin(lhs),
            self.trapping_float_origin(rhs),
        ) {
            (Some(cell), Some(_)) => cell_width(cell)?,
            (Some(cell), None) => {
                let width = cell_width(cell)?;
                same_float_width(rhs, width).then_some(width)?
            }
            (None, Some(cell)) => {
                let width = cell_width(cell)?;
                same_float_width(lhs, width).then_some(width)?
            }
            (None, None) => return None,
        };
        Some(self.bare_float_type(width))
    }

    /// A written numeric constant, or arithmetic over written constants: it
    /// takes the type of whatever it stands beside.
    fn is_untyped_float_constant(expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Binary(
                radix_hir::HirBinOp::Add
                | radix_hir::HirBinOp::Sub
                | radix_hir::HirBinOp::Mul
                | radix_hir::HirBinOp::Div
                | radix_hir::HirBinOp::Mod
                | radix_hir::HirBinOp::TrueDiv,
                lhs,
                rhs,
            ) => Self::is_untyped_float_constant(lhs) && Self::is_untyped_float_constant(rhs),
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) => {
                Self::is_untyped_float_constant(operand)
            }
            _ => super::ops::is_numeric_literal(expr),
        }
    }

    /// An inferred slot takes an `i64`-typed value at the 64-bit cap as `i64`,
    /// so the declaration is the store that checks it.
    fn capped_inferred_slot(
        &mut self,
        init: &mut HirExpression,
        ty: TypeId,
        site: StoreSite,
    ) -> TypeId {
        match self.capped_store_target(init, ty, ty) {
            Some(target) => self.wrap_implicit_store(init, ty, target, site),
            None => ty,
        }
    }

    /// A plain-integer expression whose static interval overflows its own carrier width
    /// (for example at the 65535-bit static cap): the types agree but the value may not
    /// fit, so the store still needs its check. `None` when the expression is proven to fit.
    fn capped_store_target(
        &self,
        expr: &HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
    ) -> Option<TypeId> {
        let (_, src) = self.store_int_slot(ty)?;
        let (dst_ty, dst) = self.store_int_target(slot_ty)?;
        (src.family == IntFamily::Plain
            && dst.family == IntFamily::Plain
            && src.width == dst.width
            && !src.ranged
            && !dst.ranged
            && self.exceeds_width(expr, ty, src.width))
        .then_some(dst_ty)
    }

    /// The `signed I` / `unsigned U` slot a computed value of that same parameter lands in.
    ///
    /// WHY: generic bodies type `I op I` as `I`, but the value is exact math in the ether
    /// (Ruling 51); only the store applies `I`'s width. Arithmetic, unary and constant
    /// sources therefore take an implicit store node here, which becomes the concrete
    /// width's checked narrowing once the body is specialized. A plain read of an `I`
    /// value already fits and stays node-free.
    fn integer_param_store_target(
        &self,
        expr: &HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
    ) -> Option<TypeId> {
        let slot = self
            .types
            .peel_access_marker(self.resolve_inferred_type(slot_ty))
            .1;
        if !self.is_integer_param_type(slot) {
            return None;
        }
        // A value built only from dimension reads (`at [j]`, `size N`) and constants is
        // exact math over `0 ‥ E`, not a concrete width: it lands in `I` / `U` through the
        // checked store, so `let U p ← j - 1` traps only if `j` is zero.
        if self.is_integer(ty) && self.is_dimension_expr(expr) {
            return Some(slot);
        }
        if !self.types.equals(self.resolve_inferred_type(ty), slot) {
            return None;
        }
        let computed = integer_range::is_const_int(expr)
            || matches!(
                expr.kind,
                HirExpressionKind::Binary(..) | HirExpressionKind::Unary(..)
            );
        computed.then_some(slot)
    }

    /// Whether the resolved slot has neither an outer inference hole nor an infer-union hole.
    /// Nested holes do not make this predicate false; this is not a fully-concrete-type proof.
    pub(super) fn is_declared_slot(&self, slot_ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(slot_ty);
        !self.is_infer(resolved) && self.infer_union_var_of(resolved).is_none()
    }

    /// Integer shape of a concrete slot type (aliases and access markers
    /// peeled); `None` for floats, decimals, holes and non-numerics.
    pub(super) fn store_int_slot(&self, ty: TypeId) -> Option<(TypeId, IntSlot)> {
        let mut ty = self.resolve_inferred_type(ty);
        ty = self.types.peel_access_marker(ty).1;
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = self.resolve_inferred_type(*inner);
        }
        let shape = self.numeric_shape(ty)?;
        if shape.prim != Primitive::Int {
            return None;
        }
        // Deliberate: the unbounded `inf` has no range, so it is not a checked
        // integer slot. A store into it is total (nothing to fit); a store
        // out of it is the checked narrowing of
        // `store_narrowing_target`, which answers it before this lookup.
        let width = shape.width?;
        if !width.is_fixed_int() {
            return None;
        }
        let ranged_parts = self.types.ranged_int_parts(ty);
        let witness_parts = self.types.witness_ranged_parts(ty);
        let ranged_bounds = ranged_parts.map(|(_, _, lo, hi)| (lo, hi));
        Some((
            ty,
            IntSlot {
                family: shape.family,
                width,
                ranged_bounds,
                ranged: ranged_parts.is_some() || witness_parts.is_some(),
                witness: witness_parts.map(|(_, _, lo, hi)| (lo, hi)),
            },
        ))
    }

    /// The integer type a store into `slot_ty` is checked against: the slot
    /// itself, or the single numeric member of a union or optional slot. A
    /// union with several numeric members has none, so it takes no implicit
    /// narrowing.
    fn store_int_target(&self, slot_ty: TypeId) -> Option<(TypeId, IntSlot)> {
        if let Some(found) = self.store_int_slot(slot_ty) {
            return Some(found);
        }
        let resolved = self.resolve_inferred_type(slot_ty);
        let members: Vec<TypeId> = match self.types.get(self.types.peel_access_marker(resolved).1) {
            Type::Union(members) => members.clone(),
            Type::Option(inner) => vec![*inner],
            _ => return None,
        };
        let mut numeric = members.into_iter().filter_map(|m| self.store_int_slot(m));
        let only = numeric.next()?;
        numeric.next().is_none().then_some(only)
    }

    /// The type a narrowing store lands in, when a value of type `ty` needs an
    /// implicit store node to reach `slot_ty`. `None` leaves general assignment checking to
    /// the caller; it does not prove the value fits. Any integer source is admitted: the
    /// destination decides, and the node applies the destination's trap, wrap or clamp; an
    /// equal source and destination stays node-free. Indexed containers must match kind and
    /// shape before their elements can narrow.
    pub(super) fn store_narrowing_target(&self, ty: TypeId, slot_ty: TypeId) -> Option<TypeId> {
        if self.is_inf_type(ty) {
            // An `inf` value takes the implicit checked narrowing into any
            // bounded integer slot, whatever its policy: the node applies the
            // destination's trap, wrap or clamp. An `inf` slot is total
            // (no node).
            let (dst_ty, _) = self.store_int_target(slot_ty)?;
            return Some(dst_ty);
        }
        if let Some(container) = self.indexed_container_narrowing_target(ty, slot_ty) {
            return Some(container);
        }
        // A bounded integer into an `inf` slot: `store_int_target` passes
        // `inf` slots over (they have no range to check), so the word lands
        // through the total `inf` destination instead of being refused as
        // unassignable.
        if let Some(slot) = self.store_inf_target(slot_ty)
            && self.store_int_slot(ty).is_some()
            && !self.types.is_assignable(ty, slot)
        {
            return Some(slot);
        }
        let (src_ty, _) = self.store_int_slot(ty)?;
        let (dst_ty, dst) = self.store_int_target(slot_ty)?;
        let slot_ty = self
            .types
            .peel_access_marker(self.resolve_inferred_type(slot_ty))
            .1;
        // A witness-ended cell checks its run-time range at every store
        // except a copy whose source already inhabits the same witness: those
        // ends are the source's own invariant, and the copy cannot leave
        // them. A different witness, or a plain value, is checked. Ends
        // compare by their index terms, not their arena ids: each annotation
        // interns its own `Literal`/`Param` indices for the same written
        // witness.
        let same_witness = match (self.types.witness_ranged_parts(src_ty), dst.witness) {
            (Some((_, _, src_lo, src_hi)), Some((dst_lo, dst_hi))) => {
                self.types.index_equals(src_lo, dst_lo) && self.types.index_equals(src_hi, dst_hi)
            }
            _ => false,
        };
        if (dst.family != IntFamily::Plain && !self.types.equals(src_ty, slot_ty))
            || (dst.witness.is_some() && !same_witness)
            || !self.types.is_assignable(src_ty, slot_ty)
        {
            return Some(dst_ty);
        }
        None
    }

    /// The `inf` destination a bounded integer store can take: a direct `inf`
    /// slot, or a union or optional whose single numeric member is `inf`.
    /// `store_int_target` deliberately passes `inf` slots over (they have no
    /// range), so this is their counterpart; `None` keeps the ordinary
    /// assignment rules.
    fn store_inf_target(&self, slot_ty: TypeId) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(slot_ty);
        let peeled = self.types.peel_access_marker(resolved).1;
        if self.is_inf_type(peeled) {
            return Some(peeled);
        }
        let members: Vec<TypeId> = match self.types.get(peeled) {
            Type::Union(members) => members.clone(),
            Type::Option(inner) => vec![*inner],
            _ => return None,
        };
        let mut infs = members.into_iter().filter(|m| self.is_inf_type(*m));
        let only = infs.next()?;
        infs.next().is_none().then_some(only)
    }

    /// The indexed-container twin of the scalar narrowing rule: a value of the
    /// same container kind and shape takes its element's scalar store rule,
    /// with the whole value wrapped once against the slot container. Different
    /// kinds or shapes, float elements, and widening or equal elements keep the
    /// ordinary assignment unification (`None`).
    fn indexed_container_narrowing_target(&self, ty: TypeId, slot_ty: TypeId) -> Option<TypeId> {
        let ty = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty))
            .1;
        let slot_ty = self
            .types
            .peel_access_marker(self.resolve_inferred_type(slot_ty))
            .1;
        let (from_elem, to_elem) = match (self.types.get(ty), self.types.get(slot_ty)) {
            (Type::Tensor(from, from_shape), Type::Tensor(to, to_shape))
            | (Type::Vector(from, from_shape), Type::Vector(to, to_shape))
            | (Type::Matrix(from, from_shape), Type::Matrix(to, to_shape))
            | (Type::Sparse(from, from_shape), Type::Sparse(to, to_shape))
                if self.types.index_equals(*from_shape, *to_shape) =>
            {
                (*from, *to)
            }
            _ => return None,
        };
        if self.types.is_assignable(ty, slot_ty) {
            return None;
        }
        self.store_narrowing_target(from_elem, to_elem)?;
        Some(slot_ty)
    }

    /// Compile-time half of the store rule for a constant in an integer slot.
    ///
    /// Exact folding follows explicit compile-time integer facts, but not ordinary immutable
    /// locals. Named leaves come from the i128 fact cache; intermediate arithmetic is exact.
    /// `None` declines to the ordinary path: no exact value/unique integer target, a fitting
    /// constant not needing a fold, or a big literal whose literal checker owns the refusal.
    /// `Some` means this store was handled, not necessarily accepted: it may carry a diagnostic,
    /// an implicit node, or a folded literal typed as the slot. Compile-time `=` facts
    /// must fit; runtime stores apply the destination policy.
    fn constant_store(
        &mut self,
        expr: &mut HirExpression,
        slot_ty: TypeId,
        site: StoreSite,
    ) -> Option<TypeId> {
        let exact = super::integer_range::const_int_exact_named(self, expr)?;
        let (slot_int_ty, slot) = self.store_int_target(slot_ty)?;
        // A witness range's ends are run-time values, so no constant proves it
        // fits here: keep the store as a checked runtime node.
        if slot.witness.is_some() {
            let ty = self.check_const_operand(expr);
            return Some(self.wrap_implicit_store(expr, ty, slot_int_ty, site));
        }
        let big_literal =
            |e: &HirExpression| matches!(e.kind, HirExpressionKind::Literal(HirLiteral::BigInt(_)));
        let literal_shaped = big_literal(expr)
            || matches!(
                &expr.kind,
                HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) if big_literal(inner)
            );
        if literal_shaped && !slot.width.is_wide_int() && !site.compile_time {
            // A (negated) literal beyond `u64` fits no <=64-bit bounded
            // slot; the literal rule reports it (`number_literal_out_of_range`).
            return None;
        }
        let preserve_authored = self.config.preserves_authored_hir()
            || (site.compile_time
                && site.kind == HirStoreKind::Declaration
                && !slot.width.is_wide_int());
        if slot.holds_magnus(&exact) {
            if slot.family != IntFamily::Plain && preserve_authored {
                if Self::is_bare_slot_literal(expr, slot) {
                    return None;
                }
                let ty = self.check_const_operand(expr);
                return Some(self.wrap_implicit_store(expr, ty, slot_int_ty, site));
            }
            // Typed named operands must be checked before replacing their expression.
            if slot.family != IntFamily::Plain
                && super::integer_range::const_int_exact(expr).is_none()
            {
                self.check_const_operand(expr);
            }
            return self.fold_word_slot_constant(expr, &exact, slot_int_ty, slot);
        }
        if slot.family == IntFamily::Plain || site.compile_time {
            self.check_const_operand(expr);
            self.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
                    SemanticErrorKind::TypeMismatch,
                    expr.span,
                )
                .with_arg("value", exact.to_string())
                .with_arg("slot", slot.spelling()),
            );
            expr.ty = Some(slot_int_ty);
            return Some(slot_int_ty);
        }
        // Runtime policy stores may fold constants outside the evaluator's carrier.
        if !preserve_authored
            && !exact
                .to_i128()
                .is_some_and(|v| radix_types::numeric_range::fits_container((v, v)))
        {
            if super::integer_range::const_int_exact(expr).is_none() {
                self.check_const_operand(expr);
            }
            let applied = Self::apply_slot_policy(&exact, slot);
            return self.rewrite_as_slot_literal(expr, &applied, slot_int_ty);
        }
        // It is checked as a plain `int` and wrapped.
        let ty = self.check_const_operand(expr);
        Some(self.wrap_implicit_store(expr, ty, slot_int_ty, site))
    }

    /// Compile-time half of the store rule for a constant in a `trapping` or
    /// `saturating` binary float slot, including runtime stores of constants.
    ///
    /// An `=` fact must be in the declared domain. Runtime stores reject invalid
    /// trapping values and NaN, and saturating stores clamp out-of-range values.
    fn constant_float_store(
        &mut self,
        expr: &mut HirExpression,
        slot_ty: TypeId,
        site: StoreSite,
    ) -> Option<TypeId> {
        let slot_float_ty = self.trapping_float_slot(slot_ty)?;
        let value = if site.compile_time {
            self.const_float_exact(expr)
                .or_else(|| self.const_float_for_slot(expr, slot_float_ty))?
        } else {
            self.const_float_for_slot(expr, slot_float_ty)?
        };
        let verdict = crate::passes::statics::float_store_verdict(
            self.types,
            slot_float_ty,
            value,
            site.compile_time,
        )?;
        match verdict {
            Err(slot_spelling) => {
                // Diagnose the store, not the narrow literal, for an overflow.
                let bare_ty = self.float_type();
                self.check_expr_with_expected(expr, Some(bare_ty));
                self.errors.push(crate::passes::statics::float_store_error(
                    value,
                    slot_spelling,
                    expr.span,
                ));
                expr.ty = Some(slot_float_ty);
                Some(slot_float_ty)
            }
            Ok(folded) => {
                // A comptime site must remain the whole initializer for the
                // evaluator. Its return store applies the destination policy;
                // wrapping the site would hide it from comptime discovery.
                if matches!(expr.kind, HirExpressionKind::Comptime(_)) {
                    return None;
                }
                let fold_field_default = site.compile_time
                    && site.kind == HirStoreKind::Field
                    && !self.config.preserves_authored_hir();
                if fold_field_default {
                    return Some(self.rewrite_as_float_slot_literal(expr, folded, slot_float_ty));
                }
                if value.is_infinite() || folded.to_bits() != value.to_bits() {
                    // Check saturating overflow operands against the wide `f64`
                    // carrier so narrow slots (`f32`/`f16`/`bf16`) do not reject
                    // finite overflow literals with `float_constant_out_of_range`
                    // before the implicit store clamps them.
                    let wide_ty = self.float_type();
                    let ty = self.check_expr_with_expected(expr, Some(wide_ty));
                    return Some(self.wrap_implicit_store(expr, ty, slot_float_ty, site));
                }
                None
            }
        }
    }

    /// Evaluate a float constant expression tree directly at `slot_ty`'s
    /// float width using exact rational arithmetic when finite, falling back to
    /// `const_float_exact` for non-finite values, overflow, or missing interner.
    fn const_float_for_slot(&self, expr: &HirExpression, slot_ty: TypeId) -> Option<f64> {
        if let Some(interner) = self.interner
            && let Some(width) = self
                .numeric_shape(self.resolve_inferred_type(slot_ty))
                .and_then(|shape| shape.width)
                .filter(|width| width.is_float())
            && let Some(rounded) = crate::passes::float_literal_fold::exact_rounded_for_width(
                single_comptime_return(expr).unwrap_or(expr),
                width,
                interner,
                single_comptime_return(expr).is_some(),
                &|leaf| self.const_float_exact(leaf),
            )
        {
            return Some(rounded);
        }
        self.const_float_exact(expr)
    }

    /// Evaluate an integer constant tree without converting its intermediate operations
    /// to floating point. The outer option distinguishes a non-integer expression
    /// from an integer operation that could not be folded (such as division by zero).
    fn const_integer_for_float(&self, expr: &HirExpression) -> Option<Option<radix_types::Magnus>> {
        use crate::file_interface::InterfaceConstValue;
        use radix_hir::{HirBinOp, HirUnOp};
        use radix_types::Magnus;
        let imported = |value: &InterfaceConstValue| match value {
            InterfaceConstValue::Int(value) => Some(Some(Magnus::from_i128(*value))),
            _ => None,
        };
        match &expr.kind {
            HirExpressionKind::Comptime(_) => {
                self.const_integer_for_float(single_comptime_return(expr)?)
            }
            HirExpressionKind::Literal(HirLiteral::IntText { value, .. }) => {
                Some(Some(Magnus::from_u64(*value)))
            }
            HirExpressionKind::Path(id) => {
                let is_constant = self.const_values.module_const_ints.contains(id)
                    || self.const_values.compile_time_locals.contains(id);
                self.const_values
                    .float_store_int_values
                    .get(id)
                    .map(|v| Some(Magnus::from_i128(*v)))
                    .or_else(|| {
                        self.const_values
                            .const_int_values
                            .get(id)
                            .filter(|_| is_constant)
                            .map(|v| Some(Magnus::from_i128(*v)))
                    })
                    .or_else(|| imported(self.resolver.selective_constant_value(*id)?))
            }
            HirExpressionKind::Field(object, member) => {
                let HirExpressionKind::Path(def) = object.kind else {
                    return None;
                };
                let namespace = self.resolver.get_symbol(def)?;
                if namespace.kind != crate::SymbolKind::Module
                    || self
                        .resolver
                        .namespace_member_rejection_issue(namespace.name, *member)
                        .is_some()
                {
                    return None;
                }
                imported(
                    self.resolver
                        .namespace_file_const_value_canonical(namespace.name, *member)?,
                )
            }
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                Some(self.const_integer_for_float(inner)?.map(|v| -v))
            }
            HirExpressionKind::Unary(HirUnOp::BitNot, inner) => {
                Some(self.const_integer_for_float(inner)?.map(|v| v.bit_not()))
            }
            HirExpressionKind::Binary(op, lhs, rhs)
                if matches!(
                    op,
                    HirBinOp::Add
                        | HirBinOp::Sub
                        | HirBinOp::Mul
                        | HirBinOp::Div
                        | HirBinOp::Mod
                        | HirBinOp::BitAnd
                        | HirBinOp::BitOr
                        | HirBinOp::BitXor
                        | HirBinOp::Shl
                        | HirBinOp::Shr
                ) =>
            {
                let lhs = self.const_integer_for_float(lhs)?;
                let rhs = self.const_integer_for_float(rhs)?;
                Some(
                    lhs.zip(rhs)
                        .and_then(|(a, b)| super::integer_range::fold_const_binary(*op, &a, &b)),
                )
            }
            _ => super::integer_range::const_int_exact(expr).map(Some),
        }
    }

    /// Resolve and apply the declared integer cell policy for float-store facts.
    pub(super) fn float_store_integer_value(
        &self,
        ty: Option<TypeId>,
        expr: &HirExpression,
    ) -> Option<i128> {
        let value = self.const_integer_for_float(expr)??;
        self.stored_const_int(ty, value.to_i128()?)
    }

    /// Evaluate a constant float expression tree to an `f64` carrier for
    /// compile-time policy checking (`trapping`/`saturating` floats).
    pub(super) fn const_float_exact(&self, expr: &HirExpression) -> Option<f64> {
        if let Some(value) = self.const_integer_for_float(expr) {
            return value.map(|v| v.to_f64());
        }
        match &expr.kind {
            // A single-return comptime body has no control flow or local state to
            // execute. Leave all other bodies to the comptime evaluator.
            HirExpressionKind::Comptime(_) => {
                let value = single_comptime_return(expr)?;
                // Arithmetic may execute at a narrower operand width inside the
                // body; the f64 carrier below cannot model that intermediate
                // rounding. Only direct scalar reads (and their negation) are
                // safe to propagate before comptime execution.
                let atom = match &value.kind {
                    HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => inner.as_ref(),
                    _ => value,
                };
                if !matches!(
                    atom.kind,
                    HirExpressionKind::Literal(_) | HirExpressionKind::Path(_)
                ) {
                    return None;
                }
                self.const_float_exact(value)
            }
            HirExpressionKind::Literal(
                HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. },
            ) => Some(*v),
            HirExpressionKind::Path(id) => self
                .const_values
                .const_float_values
                .get(id)
                .copied()
                .or_else(|| match self.resolver.selective_constant_value(*id)? {
                    crate::file_interface::InterfaceConstValue::Float(value) => Some(*value),
                    _ => None,
                }),
            HirExpressionKind::Field(object, member) => {
                let HirExpressionKind::Path(def) = object.kind else {
                    return None;
                };
                if let Some(namespace) = self.resolver.get_symbol(def)
                    && namespace.kind == crate::SymbolKind::Module
                    && self
                        .resolver
                        .namespace_member_rejection_issue(namespace.name, *member)
                        .is_none()
                {
                    return match self
                        .resolver
                        .namespace_file_const_value_canonical(namespace.name, *member)?
                    {
                        crate::file_interface::InterfaceConstValue::Float(value) => Some(*value),
                        _ => None,
                    };
                }
                let width = self.resolver.width_marker(def)?;
                let name = self.interner?.resolve(*member);
                match radix_types::numeric_width::width_constant(width, name)? {
                    radix_types::numeric_width::WidthConstant::FloatBits(bits) => {
                        Some(f64::from_bits(bits))
                    }
                    _ => None,
                }
            }

            HirExpressionKind::Literal(
                HirLiteral::Int(value) | HirLiteral::IntText { value, .. },
            ) => Some(*value as f64),
            HirExpressionKind::Literal(HirLiteral::BigInt(value)) => value.parse().ok(),
            HirExpressionKind::Literal(HirLiteral::Infinity) => Some(f64::INFINITY),
            HirExpressionKind::Literal(HirLiteral::NaN) => Some(f64::NAN),
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
                Some(-self.const_float_exact(inner)?)
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                // Integer-only division and other integer arithmetic do not use float semantics.
                if super::integer_range::const_int_exact(expr).is_some() {
                    return None;
                }
                let a = self.const_float_exact(lhs)?;
                let b = self.const_float_exact(rhs)?;
                match op {
                    radix_hir::HirBinOp::Add => Some(a + b),
                    radix_hir::HirBinOp::Sub => Some(a - b),
                    radix_hir::HirBinOp::Mul => Some(a * b),
                    radix_hir::HirBinOp::Div | radix_hir::HirBinOp::TrueDiv => Some(a / b),
                    radix_hir::HirBinOp::Mod
                        if a.is_nan() || b.is_nan() || a.is_infinite() || b == 0.0 =>
                    {
                        // These inputs produce NaN at every float width. Finite
                        // remainders need operand-width rounding before folding.
                        Some(f64::NAN)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Resolve the value held by a constant float cell after its store policy.
    pub(super) fn stored_const_float(
        &self,
        ty: Option<TypeId>,
        expr: &HirExpression,
    ) -> Option<f64> {
        let ty = self.resolve_inferred_type(ty?);
        let shape = self.numeric_shape(ty)?;
        if shape.prim != Primitive::Float {
            return None;
        }
        let value = self.const_float_for_slot(expr, ty)?;
        if let Some(result) =
            crate::passes::statics::apply_float_store_policy(self.types, ty, value)
        {
            return result.ok();
        }
        Some(shape.width?.float_format()?.round_f64(value))
    }

    /// Replace a constant float expression by the literal of `value`, typed as `slot_ty`.
    fn rewrite_as_float_slot_literal(
        &mut self,
        expr: &mut HirExpression,
        value: f64,
        slot_ty: TypeId,
    ) -> TypeId {
        let span = expr.span;
        expr.kind = if value.is_nan() {
            HirExpressionKind::Literal(HirLiteral::NaN)
        } else if value.is_infinite() {
            if value.is_sign_negative() {
                HirExpressionKind::Unary(
                    radix_hir::HirUnOp::Neg,
                    Box::new(HirExpression {
                        id: self.fresh_hir_id(),
                        kind: HirExpressionKind::Literal(HirLiteral::Infinity),
                        ty: Some(slot_ty),
                        span,
                    }),
                )
            } else {
                HirExpressionKind::Literal(HirLiteral::Infinity)
            }
        } else if value.is_sign_negative() {
            HirExpressionKind::Unary(
                radix_hir::HirUnOp::Neg,
                Box::new(HirExpression {
                    id: self.fresh_hir_id(),
                    kind: HirExpressionKind::Literal(HirLiteral::Float(-value)),
                    ty: Some(slot_ty),
                    span,
                }),
            )
        } else {
            HirExpressionKind::Literal(HirLiteral::Float(value))
        };
        expr.ty = Some(slot_ty);
        slot_ty
    }

    /// Apply a word slot's inclusive range policy to an arbitrary-precision constant.
    ///
    /// Call only with a bounded wrapping or saturating slot from `store_int_target`.
    /// Saturation clamps to either endpoint; wrapping reduces modulo the carrier width
    /// or explicit range length, so negative values and wide widths work cleanly.
    fn apply_slot_policy(value: &radix_types::Magnus, slot: IntSlot) -> radix_types::Magnus {
        use radix_types::Magnus;
        if let Some((lo, hi)) = slot.ranged_bounds {
            let (lo_m, hi_m) = (Magnus::from_i128(lo), Magnus::from_i128(hi));
            if slot.family == IntFamily::Saturating {
                return value.clone().clamp(lo_m, hi_m);
            }
            let span = Magnus::from_i128(hi - lo + 1);
            let offset = (value - &lo_m).mod_floor(&span).unwrap_or_default();
            return &lo_m + &offset;
        }
        if slot.family == IntFamily::Saturating {
            slot.width
                .clamp_magnus(value)
                .unwrap_or_else(|| value.clone())
        } else {
            slot.width
                .wrap_magnus(value)
                .unwrap_or_else(|| value.clone())
        }
    }

    /// A constant-only expression that fits a `wrapping` or `saturating` slot
    /// is computed exactly first; the slot then takes the value.
    /// It is folded to the literal of that value, typed as the slot. A bare
    /// literal, a negated literal whose magnitude fits the slot, and any other
    /// slot follow the ordinary path. A negated literal whose magnitude does
    /// not fit but whose value does (`-2⁶³` in `saturating<i64>`) is folded:
    /// the value is exact and the magnitude alone is not the slot's.
    fn is_bare_slot_literal(expr: &HirExpression, slot: IntSlot) -> bool {
        match &expr.kind {
            HirExpressionKind::Literal(_) => true,
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
                HirExpressionKind::Literal(HirLiteral::Int(magnitude)) => {
                    slot.holds_magnus(&radix_types::Magnus::from_u64(*magnitude))
                }
                HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => digits
                    .parse::<radix_types::Magnus>()
                    .is_ok_and(|magnitude| slot.holds_magnus(&magnitude)),
                HirExpressionKind::Literal(_) => true,
                _ => false,
            },
            _ => false,
        }
    }

    fn fold_word_slot_constant(
        &mut self,
        expr: &mut HirExpression,
        value: &radix_types::Magnus,
        slot_ty: TypeId,
        slot: IntSlot,
    ) -> Option<TypeId> {
        if slot.family == IntFamily::Plain || Self::is_bare_slot_literal(expr, slot) {
            return None;
        }
        self.rewrite_as_slot_literal(expr, value, slot_ty)
    }

    /// Replace a constant expression by the literal of `value`, typed as the slot.
    ///
    /// Magnitudes within `u64` emit `HirLiteral::Int`; larger magnitudes emit
    /// `HirLiteral::BigInt`. On success the outer ID and span survive, while
    /// a negative value receives a fresh inner literal ID.
    fn rewrite_as_slot_literal(
        &mut self,
        expr: &mut HirExpression,
        value: &radix_types::Magnus,
        slot_ty: TypeId,
    ) -> Option<TypeId> {
        let negative = value.is_negative();
        let abs = value.abs();
        let literal = if let Some(magnitude) = abs.to_u64() {
            HirLiteral::Int(magnitude)
        } else {
            HirLiteral::BigInt(abs.to_string().into_boxed_str())
        };
        let span = expr.span;
        let kind = HirExpressionKind::Literal(literal);
        expr.kind = if negative {
            HirExpressionKind::Unary(
                radix_hir::HirUnOp::Neg,
                Box::new(HirExpression {
                    id: self.fresh_hir_id(),
                    kind,
                    ty: Some(slot_ty),
                    span,
                }),
            )
        } else {
            kind
        };
        expr.ty = Some(slot_ty);
        Some(slot_ty)
    }

    /// The HIR record of a store position, quoting the inferring expression
    /// when the analysis has the source text, so a trap at the store can name
    /// the expression the slot's type came from. No source, no origin, or an invalid byte
    /// slice yields `inferred_text: None`, while retaining the origin span. Available text is
    /// whitespace-normalized and limited to 80 characters including an ellipsis. Checker-only
    /// compile-time/optional flags are not copied into the HIR provenance record.
    pub(super) fn hir_store_site(&self, site: StoreSite) -> HirStoreSite {
        let inferred_text = site.inferred_from.and_then(|from| {
            let text = self
                .config
                .source_text
                .as_deref()?
                .get(from.start as usize..from.end as usize)?;
            let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
            let text = if text.chars().count() > 80 {
                format!("{}…", text.chars().take(79).collect::<String>())
            } else {
                text
            };
            Some(text.into_boxed_str())
        });
        HirStoreSite {
            kind: site.kind,
            slot: site.slot,
            inferred_from: site.inferred_from,
            inferred_text,
        }
    }

    /// Replace `expr` by an implicit store node targeting `target`.
    ///
    /// The original expression becomes the node's source (keeping its id and
    /// span), the node itself gets a fresh id and the target type, and the
    /// site is lowered into the `HirStoreSite` the emitted trap carries.
    /// Returns `target`. The source expression's own type is resolved first,
    /// so the node stores its current resolved type rather than the supplied hole ID when
    /// that hole has a substitution. This is not full canonicalization: unresolved/nested holes
    /// still depend on finalization. The caller must supply an already-checked source, a target
    /// from this table, and seeded synthetic-ID space; this helper does not validate conversion
    /// legality. Parameters/recovery/route are empty because this is an implicit acquisition,
    /// not an authored conversion. It emits no diagnostic by itself.
    pub(super) fn wrap_implicit_store(
        &mut self,
        expr: &mut HirExpression,
        source_ty: TypeId,
        target: TypeId,
        site: StoreSite,
    ) -> TypeId {
        let source = HirExpression {
            id: expr.id,
            kind: std::mem::replace(&mut expr.kind, HirExpressionKind::Error),
            ty: Some(self.resolve_inferred_type(source_ty)),
            span: expr.span,
        };
        expr.id = self.fresh_hir_id();
        expr.kind = HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(self.hir_store_site(site)),
        };
        expr.ty = Some(target);
        target
    }
}
