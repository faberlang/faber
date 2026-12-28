//! HIR interval construction, membership admission, and helper-backed range operations.
//!
//! `expr.rs` delegates `Intervallum` children here; `ops.rs`, `convert.rs`, `access.rs`,
//! and `range.rs` consume bound/stride queries. HIR, definition IDs, and type/index IDs
//! must come from the same analysis and arenas; outer alias/substitution chains must
//! terminate. Bound admission uses `is_intervallum_bound_type`; integer endpoint joins
//! live in `integer_range.rs`, while declaration-time stride lowering lives in `resolve`.
//!
//! Construction returns an arena-local `Intervallum(bound, step_index)` type. Endpoint
//! values, inclusivity, and any explicit step expression remain in HIR, not in that type.
//! An omitted stride uses the canonical literal-one index. Outside a direct-consumer
//! context, an explicit stored stride requires a positive `Int` literal and a bound
//! accepted by `resolve::is_integer_intervallum_bound`. Direct consumers keep their step
//! expression for lowering while the type carries the default stride instead.
//!
//! Checking annotates children, constrains inference, interns types/indices, and appends
//! structured diagnostics while continuing traversal. A recovery interval can accompany
//! errors, so its presence alone does not prove validity. Queries may path-compress
//! inference substitutions; none of these routines reads files or launches processes.
//! No endpoint-order or dynamic step-positivity proof is made here. `finalize.rs` resolves
//! remaining type facts; `radix-mir-lower` owns execution-shaped range lowering.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use crate::{Primitive, Type, is_intervallum_bound_type};

impl TypeChecker<'_> {
    /// Check the interval before classifying its written step with MIR's
    /// constant evaluator. Direct walks use this fact to select entry traps.
    pub(super) fn check_range_expr(
        &mut self,
        start: &mut HirExpression,
        end: &mut HirExpression,
        step: &mut Option<Box<HirExpression>>,
        step_fact: &mut radix_hir::HirRangeStepFact,
        implied_start: bool,
        kind: radix_hir::HirRangeKind,
        expected: Option<TypeId>,
        span: radix_lexer::Span,
    ) -> TypeId {
        let ty = self.check_intervallum_expr(start, end, step, implied_start, kind, expected, span);
        *step_fact = match step.as_deref() {
            None => radix_hir::HirRangeStepFact::Absent,
            Some(expr) => match crate::passes::const_int_value(expr) {
                Some(value) if value > 0 => radix_hir::HirRangeStepFact::KnownPositive,
                Some(_) => radix_hir::HirRangeStepFact::KnownNonpositive,
                None => radix_hir::HirRangeStepFact::Unknown,
            },
        };
        ty
    }

    /// Check an expression at a site that consumes an inline interval's step.
    ///
    /// A root `Intervallum` enables `allow_intervallum_step` for the duration of
    /// expression checking; other roots delegate without changing that flag.
    /// Range loops and bracket windows use this to keep a dynamic step in HIR
    /// rather than require it in the stored type. Children of the root are checked
    /// as stored values; a non-interval root preserves the active context. The
    /// previous flag is restored on normal return. Child type annotations, inference changes, and diagnostics are retained;
    /// the caller must not treat the returned default-stride type as the actual step.
    pub fn check_expr_allowing_direct_intervallum_step(
        &mut self,
        expr: &mut HirExpression,
    ) -> TypeId {
        if !matches!(expr.kind, HirExpressionKind::Range { .. }) {
            return self.check_expr(expr);
        }

        self.with_intervallum_direct_step(|tc| tc.check_expr(expr))
    }

    /// Check an expression at a direct walk source (a loop head, a lockstep
    /// source or a range reduction source) whose consumer traps `RangeStep` at
    /// entry: dynamic steps are admitted like any direct consumer, and a
    /// literal nonpositive step is deferred to that entry trap instead of the
    /// static nonpositive rejection, whether or not the start is implied. A
    /// non-range root delegates without changing the active mode.
    pub fn check_expr_as_direct_walk_source(&mut self, expr: &mut HirExpression) -> TypeId {
        if !matches!(expr.kind, HirExpressionKind::Range { .. }) {
            return self.check_expr(expr);
        }

        self.with_intervallum_walk_source(|tc| tc.check_expr(expr))
    }

    /// Check an expression at a direct `itera` range-loop head where both dynamic
    /// steps and the unbounded `∞` endpoint are admitted.
    pub fn check_expr_allowing_unbounded_intervallum(
        &mut self,
        expr: &mut HirExpression,
    ) -> TypeId {
        if !matches!(expr.kind, HirExpressionKind::Range { .. }) {
            return self.check_expr(expr);
        }

        self.with_intervallum_unbounded_loop_head(|tc| tc.check_expr(expr))
    }

    /// Check an unbounded interval expression, rejecting a `-∞` loop end.
    fn check_unbounded_intervallum_expr(
        &mut self,
        start: &mut HirExpression,
        end: &mut HirExpression,
        step: &mut Option<Box<HirExpression>>,
        kind: radix_hir::HirRangeKind,
        span: radix_lexer::Span,
        allowed: bool,
    ) -> TypeId {
        if !allowed {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::UnboundedRangeOutsideLoop,
                span,
            );
        }
        if matches!(kind, radix_hir::HirRangeKind::Inclusive) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::UnboundedRangeInclusiveRefused,
                span,
            );
        }
        if allowed
            && radix_hir::unbounded_range_direction(end)
                == Some(radix_hir::HirUnboundedRangeDirection::Descending)
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::UnboundedRangeDescendingEndRetired,
                span,
            );
        }

        let start_ty = self.check_expr(start);
        let resolved_start = self.resolve_inferred_type(start_ty);
        let bound = if resolved_start == self.error_type {
            self.error_type
        } else if self.is_infer(resolved_start) {
            let number = self.number_type();
            self.unify_assign_issue(
                start_ty,
                number,
                start.span,
                radix_diagnostics::DiagnosticId::SemanticIntervalBoundRequired,
            );
            number
        } else if crate::passes::resolve::is_integer_intervallum_bound(self.types, resolved_start)
            || self.is_integer_param_type(resolved_start)
        {
            resolved_start
        } else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticIntervalBoundRequired011,
                start.span,
            );
            self.error_type
        };

        if let Some(step_expr) = step {
            let step_ty = self.check_expr(step_expr);
            let resolved_step = self.resolve_inferred_type(step_ty);
            if self.is_infer(resolved_step) {
                let number = self.number_type();
                self.unify_assign_issue(
                    step_ty,
                    number,
                    step_expr.span,
                    radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric,
                );
            } else if resolved_step != self.error_type
                && !self.is_integer_step_carrier(resolved_step)
                && !self.is_integer_param_type(resolved_step)
            {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric011,
                    step_expr.span,
                );
            }
            // A direct unbounded loop head defers a literal nonpositive step to
            // its `RangeStep` entry trap; a stored root keeps the static rejection.
            if !allowed && constant_step_is_not_positive(step_expr) {
                self.error_id(
                    SemanticErrorKind::OperandTypesInvalid,
                    radix_diagnostics::DiagnosticId::RangeStepNotPositive,
                    step_expr.span,
                );
            }
        }

        if bound == self.error_type {
            return self.error_type;
        }
        // Stamp the integer carrier onto the syntactic `±∞` endpoint so every HIR
        // node carries a resolved type id.
        end.ty = Some(bound);
        if let HirExpressionKind::Unary(_, inner) = &mut end.kind {
            inner.ty = Some(bound);
        }
        self.types.intervallum(bound)
    }

    /// Check interval children and synthesize an interval type in this arena.
    ///
    /// `step == None` denotes the implicit unit stride. An unresolved bound or
    /// step defaults toward `numerus`; bounds must satisfy the shared interval
    /// predicate, and an explicit step must be a whole-number integer carrier
    /// (`is_integer_step_carrier`, which excludes decimal widths such as `d64`).
    /// Literal nonpositive steps are diagnosed except where the consuming walk
    /// defers them to its `RangeStep` entry trap (a direct walk source) or an
    /// implied-zero direct range validates at runtime.
    /// Integer endpoints first use the range join; other pairs, including two integer
    /// constants that both fold into `i128`, require exact type equality. A concrete
    /// integer range expectation checks each endpoint as a store into its bound type,
    /// retaining checked narrowing for arithmetic. Stored steps
    /// additionally pass `stored_intervallum_step`; direct-consumer steps do not enter
    /// type identity.
    /// The caller supplies children and spans from this analysis; no ordering or
    /// containment relationship between endpoint values is required or established.
    ///
    /// Diagnostics do not necessarily produce `error_type`: invalid children or
    /// a rejected stored step can leave an interval recovery type. The enclosing
    /// expression checker installs the returned type on the parent HIR node. Child
    /// checking may rewrite HIR, but this helper does not consume the optional step.
    pub fn check_intervallum_expr(
        &mut self,
        start: &mut HirExpression,
        end: &mut HirExpression,
        step: &mut Option<Box<HirExpression>>,
        implied_start: bool,
        kind: radix_hir::HirRangeKind,
        expected: Option<TypeId>,
        span: radix_lexer::Span,
    ) -> TypeId {
        let root_mode = self.intervallum_mode.enter_stored();
        let result = self.check_intervallum_expr_root(
            start,
            end,
            step,
            implied_start,
            kind,
            expected,
            span,
            root_mode,
        );
        self.intervallum_mode.restore(root_mode);
        result
    }

    fn check_intervallum_expr_root(
        &mut self,
        start: &mut HirExpression,
        end: &mut HirExpression,
        step: &mut Option<Box<HirExpression>>,
        implied_start: bool,
        kind: radix_hir::HirRangeKind,
        expected: Option<TypeId>,
        span: radix_lexer::Span,
        root_mode: IntervallumMode,
    ) -> TypeId {
        let allow_unbounded = matches!(root_mode, IntervallumMode::DirectUnboundedLoopHead);
        if radix_hir::unbounded_range_direction(end).is_some() {
            return self.check_unbounded_intervallum_expr(
                start,
                end,
                step,
                kind,
                span,
                allow_unbounded,
            );
        }
        // A concrete integer range slot is also a store for each endpoint. In
        // particular, widened arithmetic must be checked before constructing
        // the range rather than narrowed by changing its inferred type.
        let expected_bound = expected.and_then(|ty| {
            let mut ty = self.resolve_inferred_type(ty);
            while let Type::Alias(_, inner) = self.types.get(ty) {
                ty = self.resolve_inferred_type(*inner);
            }
            match self.types.get(ty) {
                Type::Range(bound, _) if self.store_int_slot(*bound).is_some() => Some(*bound),
                _ => None,
            }
        });
        let (mut start_ty, mut end_ty) = if let Some(bound) = expected_bound {
            let site = super::store::StoreSite::new(radix_hir::HirStoreKind::Element);
            (
                self.check_store_expr(start, bound, site),
                self.check_store_expr(end, bound, site),
            )
        } else {
            (self.check_expr(start), self.check_expr(end))
        };
        // A constant endpoint beside a `signed I` / `unsigned U` endpoint adopts the
        // parameter (`0 ‥ n`), as a constant beside any integer peer does.
        if self.is_integer_param_type(end_ty)
            && let Some(ty) = self.check_literal_beside_numeric_param(start, end_ty)
        {
            start_ty = ty;
        } else if self.is_integer_param_type(start_ty)
            && let Some(ty) = self.check_literal_beside_numeric_param(end, start_ty)
        {
            end_ty = ty;
        }
        if let Some(step_expr) = step {
            let step_ty = self.check_expr(step_expr);
            if self.is_infer(self.resolve_inferred_type(step_ty)) {
                let number = self.number_type();
                self.unify_assign_issue(
                    step_ty,
                    number,
                    step_expr.span,
                    radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric,
                );
            }
            let resolved_step = self.resolve_inferred_type(step_ty);
            if resolved_step != self.error_type
                && !self.is_infer(resolved_step)
                && !self.is_integer_step_carrier(resolved_step)
                && !self.is_integer_param_type(resolved_step)
            {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric011,
                    step_expr.span,
                );
            }
            if !root_mode.defers_nonpositive_step_to_entry(implied_start)
                && constant_step_is_not_positive(step_expr)
            {
                self.error_id(
                    SemanticErrorKind::OperandTypesInvalid,
                    radix_diagnostics::DiagnosticId::RangeStepNotPositive,
                    step_expr.span,
                );
            }
        }

        // Child checking is complete. Root type construction and joins must see
        // the original direct-consumer permissions, not the children's mode.
        self.intervallum_mode.restore(root_mode);
        // Admit and constrain both endpoints before joining: a range estimate is
        // not permission to accept an otherwise unsupported bound representation.
        self.require_intervallum_bound(start_ty, start.span);
        self.require_intervallum_bound(end_ty, end.span);
        let joined = self.join_intervallum_bounds((start, start_ty), (end, end_ty), span);
        let bound = if let Some(joined) = joined {
            joined
        } else {
            self.exact_equality_types(start_ty, end_ty, span);
            self.resolve_inferred_type(start_ty)
        };
        if bound == self.error_type {
            return self.error_type;
        }
        if let Some(step) = self.stored_intervallum_step(step.as_deref(), bound) {
            return self.types.intervallum_with_step(bound, step);
        }
        // A rejected stored step has already diagnosed. Retaining a unit-stride
        // recovery type lets surrounding expressions report independent errors.
        self.types.intervallum(bound)
    }

    /// Encode a stored stride, or leave the interval on its default stride.
    ///
    /// Only a positive `Int` literal whose resolved bound passes
    /// `resolve::is_integer_intervallum_bound` produces `Some`. That predicate accepts
    /// bare/sized `numerus` representations without inspecting the numeric width here.
    /// The result is an `IndexId` interned in this checker's type table; an explicit
    /// one later canonicalizes to the same type as an omitted step. `None` means no
    /// explicit step, an active direct-consumer context owns the step expression, or
    /// the step was rejected with `intervallum_value_step_unsupported`. The
    /// caller still constructs an unstepped recovery type after that diagnostic;
    /// it must not treat `None` alone as evidence of a valid unit-stride value.
    /// This check does not fold constant expressions or inspect named constants.
    fn stored_intervallum_step(
        &mut self,
        step: Option<&HirExpression>,
        bound: TypeId,
    ) -> Option<radix_types::IndexId> {
        use radix_hir::HirLiteral;
        // Dynamic stride expressions cannot be interned as literal type indices.
        // A direct consumer reads the HIR step even when it happens to be literal.
        if self.intervallum_mode.allows_direct_step() {
            return None;
        }
        let step = step?;
        let resolved_bound = self.resolve_inferred_type(bound);
        let stride = match &step.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value))
                if *value > 0
                    && crate::passes::resolve::is_integer_intervallum_bound(
                        self.types,
                        resolved_bound,
                    ) =>
            {
                Some(*value)
            }
            _ => None,
        };
        if let Some(stride) = stride {
            return Some(
                self.types
                    .intern_index(radix_types::IndexExpr::Literal(stride)),
            );
        }
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IntervalValueStepUnsupported,
            step.span,
        );
        None
    }

    /// Require a bound accepted by `is_intervallum_bound_type`.
    ///
    /// Accepts bare/sized `numerus` and `instans` representations according to that
    /// predicate; sized `numerus` widths are not filtered here. Follows inference
    /// substitutions and aliases, constrains an unresolved inference variable
    /// to `numerus`, and diagnoses unsupported concrete types at `span`. An
    /// existing error type is ignored to avoid cascading errors. Access markers
    /// are not peeled, and this does not revalidate an interval's stored stride.
    pub fn require_intervallum_bound(&mut self, ty: TypeId, span: radix_lexer::Span) {
        let resolved = self.resolve_inferred_type(ty);
        if resolved == self.error_type {
            return;
        }
        if self.is_infer(resolved) {
            let number = self.number_type();
            self.unify_assign_issue(
                ty,
                number,
                span,
                radix_diagnostics::DiagnosticId::SemanticIntervalBoundRequired,
            );
            return;
        }
        if !is_intervallum_bound_type(self.types, resolved) && !self.is_integer_param_type(resolved)
        {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticIntervalBoundRequired011,
                span,
            );
        }
    }

    /// Return the bound of an interval after following substitutions and aliases.
    ///
    /// `None` means the resolved outer type is not an interval, including an
    /// unresolved inference variable or an error type. No diagnostic is emitted;
    /// access markers are not peeled here, and the bound itself is not resolved.
    /// The returned ID belongs to this checker's type table and carries no proof
    /// that endpoint admission or construction completed without diagnostics.
    pub fn intervallum_bound_type(&self, ty: TypeId) -> Option<TypeId> {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Range(bound, _) => Some(*bound),
            _ => None,
        }
    }

    /// Return the resolved interval ID, preserving its bound and stride.
    ///
    /// Follows substitutions and aliases but does not peel access markers.
    /// `None` is a nondiagnostic miss, including unresolved and error types. Success
    /// returns an ID from this arena, not a fresh type or a validity certificate.
    pub fn intervallum_type_id(&self, ty: TypeId) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(ty);
        matches!(self.types.get(resolved), Type::Range(..)).then_some(resolved)
    }

    /// Test whether the resolved interval's stride index is literally one.
    ///
    /// Follows type substitutions and aliases, but does not solve symbolic stride
    /// expressions. Non-intervals and nonliteral strides return `false` without
    /// diagnostics; this is a representation test, not arithmetic equivalence.
    /// An omitted stride and an explicit literal one both satisfy it. A dynamic
    /// direct-consumer step exists only in HIR and cannot be recovered by this query.
    pub fn intervallum_step_is_one(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::Range(_, step) => matches!(
                self.types.get_index(*step),
                radix_types::IndexExpr::Literal(1)
            ),
            _ => false,
        }
    }

    /// Test the bare `numerus` bound required by helper-backed interval operations.
    ///
    /// Follows substitutions and aliases. Sized numerics and instant types return
    /// `false` without diagnostics, even when they are valid interval bounds. The
    /// caller passes the bound itself, not `Intervallum(bound, step)`. Access markers
    /// are not peeled and the method does not constrain an unknown bound.
    pub fn is_intervallum_runtime_number_bound(&mut self, bound: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(bound)),
            Type::Primitive(Primitive::Int | Primitive::Signed)
        )
    }

    /// Admit `longitudo` only for a bare-`numerus` interval bound.
    ///
    /// Returns `false` and emits `intervallum_longitudo_bound` for any other
    /// bound. Callers pass the bound, not the enclosing interval type; this is
    /// stricter than general interval construction because of the helper boundary.
    /// This tests representation only, not whether a length fits at runtime, and
    /// does not inspect or change an interval's stride.
    pub fn check_intervallum_longitudo_bound(
        &mut self,
        bound: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        if self.is_intervallum_runtime_number_bound(bound) {
            return true;
        }
        self.invalid_operand_types(
            radix_diagnostics::DiagnosticId::IntervalLongitudoBound,
            span,
        );
        false
    }

    /// Validate a value against a known interval bound without computing a result.
    ///
    /// Membership dispatch has already established the right operand's interval
    /// type and supplies its `bound`. The left operand must be an admitted interval
    /// bound type after peeling its access marker (or an inference variable) and is
    /// carrier assignment-unified with `bound`
    /// at `lhs_span`. No stride or dynamic containment test is performed. Both IDs
    /// belong to this checker's arena; an invalid left representation emits
    /// `range_operand_must_be_numeric`, while a failed assignment join emits
    /// `range_operand_type_mismatch`. Inference changes and diagnostics are retained.
    /// Unlike `require_intervallum_bound`, this has no separate error-type early return.
    pub fn check_range_membership_operand(
        &mut self,
        lhs_ty: TypeId,
        bound: TypeId,
        lhs_span: radix_lexer::Span,
    ) {
        let carrier = self
            .types
            .peel_access_marker(self.resolve_inferred_type(lhs_ty))
            .1;
        let resolved_lhs = self.resolve_inferred_type(carrier);
        if !self.is_infer(resolved_lhs) && !is_intervallum_bound_type(self.types, resolved_lhs) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::RangeOperandMustBeNumeric,
                lhs_span,
            );
        } else {
            self.unify_carrier_assign(
                lhs_ty,
                bound,
                lhs_span,
                radix_diagnostics::DiagnosticId::RangeOperandTypeMismatch,
            );
        }
    }
}

/// Recognize literal zero, nonpositive floats, and negated numeric literals.
///
/// This is deliberately a syntactic rejection check, not constant evaluation:
/// compound expressions, `BigInt` literals, and named constants return `false`.
/// Direct float literals use their parsed `f64` value, so NaN returns `false` there.
/// Any directly negated `Int`/float literal matches, without inspecting its value.
/// The caller checks numeric typing separately; this predicate alone does not
/// establish a positive or finite stride.
fn constant_step_is_not_positive(step: &HirExpression) -> bool {
    use radix_hir::{HirLiteral, HirUnOp};
    match &step.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => *value == 0,
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => *value <= 0.0,
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => matches!(
            &inner.kind,
            HirExpressionKind::Literal(
                HirLiteral::Int(_)
                    | HirLiteral::Infinity
                    | HirLiteral::Float(_)
                    | HirLiteral::FloatText { .. }
            )
        ),
        _ => false,
    }
}
