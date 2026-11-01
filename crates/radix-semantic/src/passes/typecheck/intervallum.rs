//! Typechecking of interval construction, membership, and helper-backed range operations.
//!
//! `expr` delegates `Intervallum` endpoint and step expressions here; `ops`, `convert`,
//! `access`, and `range` use the resulting bound and stride queries. All HIR and type IDs
//! must belong to the checker's resolver and type arena. Bound admission uses the shared
//! `is_intervallum_bound_type` predicate; integer endpoint joins live in `integer_range`.
//!
//! Checking annotates child expressions, solves inference variables, interns interval and
//! stride types, and appends diagnostics without stopping traversal. A returned interval
//! type can therefore accompany errors: only the enclosing typecheck result establishes
//! validity. Stored strides must be positive integer literals with integer bounds;
//! direct consumers may instead retain a step expression in HIR for lowering.
//!
//! These routines perform no file or process I/O. `finalize` resolves remaining type facts;
//! `radix-mir-lower` owns execution-shaped range lowering, not this module.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use crate::{Primitive, Type, is_intervallum_bound_type};
const ISSUE_RANGE_STEP_MUST_BE_NUMERIC: &str = "range_step_must_be_numeric";
const ISSUE_RANGE_STEP_NOT_POSITIVE: &str = "range_step_not_positive";
const ISSUE_INTERVALLUM_VALUE_STEP_UNSUPPORTED: &str = "intervallum_value_step_unsupported";
const ISSUE_INTERVALLUM_BOUND_REQUIRED: &str = "intervallum_bound_required";
const ISSUE_INTERVALLUM_TARGET_NOT_RANGE: &str = "intervallum_target_not_range";
const ISSUE_INTERVALLUM_LONGITUDO_BOUND: &str = "intervallum_longitudo_bound";
const ISSUE_INTRA_REQUIRES_INTERVALLUM_RANGE: &str = "intra_requires_intervallum_range";
const ISSUE_RANGE_OPERAND_TYPE_MISMATCH: &str = "range_operand_type_mismatch";
const ISSUE_RANGE_OPERAND_MUST_BE_NUMERIC: &str = "range_operand_must_be_numeric";

impl TypeChecker<'_> {
    /// Check an expression at a site that consumes an inline interval's step.
    ///
    /// A root `Intervallum` enables `allow_intervallum_step` for the duration of
    /// expression checking; other roots delegate without changing that flag.
    /// Range loops and bracket windows use this to keep a dynamic step in HIR
    /// rather than require it in the stored type. The previous flag is restored
    /// on normal return. Child type annotations and diagnostics are retained.
    pub fn check_expr_allowing_direct_intervallum_step(
        &mut self,
        expr: &mut HirExpression,
    ) -> TypeId {
        if !matches!(expr.kind, HirExpressionKind::Intervallum { .. }) {
            return self.check_expr(expr);
        }

        let prev = self.allow_intervallum_step;
        self.allow_intervallum_step = true;
        let ty = self.check_expr(expr);
        self.allow_intervallum_step = prev;
        ty
    }

    /// Check interval children and synthesize an interval type in this arena.
    ///
    /// `step == None` denotes the implicit unit stride. An unresolved bound or
    /// step defaults toward `numerus`; bounds must satisfy the shared interval
    /// predicate, and an explicit step must be numeric. Syntactically constant
    /// nonpositive steps are diagnosed without attempting constant evaluation.
    /// Integer endpoints first use the range join; other pairs require exact
    /// equality. Stored steps additionally pass `stored_intervallum_step`.
    ///
    /// Diagnostics do not necessarily produce `error_type`: invalid children or
    /// a rejected stored step can leave an interval recovery type. The enclosing
    /// expression checker installs the returned type on the parent HIR node.
    pub fn check_intervallum_expr(
        &mut self,
        start: &mut HirExpression,
        end: &mut HirExpression,
        step: &mut Option<Box<HirExpression>>,
        span: radix_lexer::Span,
    ) -> TypeId {
        let start_ty = self.check_expr(start);
        let end_ty = self.check_expr(end);
        if let Some(step_expr) = step {
            let step_ty = self.check_expr(step_expr);
            if self.is_infer(self.resolve_inferred_type(step_ty)) {
                let numerus = self.numerus_type();
                self.unify_assign_issue(
                    step_ty,
                    numerus,
                    step_expr.span,
                    ISSUE_RANGE_STEP_MUST_BE_NUMERIC,
                );
            }
            if !self.is_numeric(step_ty) {
                self.invalid_operand_types(ISSUE_RANGE_STEP_MUST_BE_NUMERIC, step_expr.span);
            }
            if constant_step_is_not_positive(step_expr) {
                self.error_issue(
                    SemanticErrorKind::OperandTypesInvalid,
                    ISSUE_RANGE_STEP_NOT_POSITIVE,
                    step_expr.span,
                );
            }
        }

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
        self.types.intervallum(bound)
    }

    /// Encode a stored stride, or leave the interval on its default stride.
    ///
    /// Only a positive integer literal over integer bounds produces `Some`.
    /// `None` means no explicit step, a direct consumer owns the step expression,
    /// or the step was rejected with `intervallum_value_step_unsupported`. The
    /// caller still constructs an unstepped recovery type after that diagnostic;
    /// it must not treat `None` alone as evidence of a valid unit-stride value.
    /// This check does not fold constant expressions or inspect named constants.
    fn stored_intervallum_step(
        &mut self,
        step: Option<&HirExpression>,
        bound: TypeId,
    ) -> Option<radix_types::IndexId> {
        use radix_hir::HirLiteral;
        if self.allow_intervallum_step {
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
        self.error_issue(
            SemanticErrorKind::TypeMismatch,
            ISSUE_INTERVALLUM_VALUE_STEP_UNSUPPORTED,
            step.span,
        );
        None
    }

    /// Require a bound accepted by `is_intervallum_bound_type`.
    ///
    /// Accepts bare/sized `numerus` and `instans` types. Follows inference
    /// substitutions and aliases, constrains an unresolved inference variable
    /// to `numerus`, and diagnoses unsupported concrete types at `span`. An
    /// existing error type is ignored to avoid cascading errors.
    pub fn require_intervallum_bound(&mut self, ty: TypeId, span: radix_lexer::Span) {
        let resolved = self.resolve_inferred_type(ty);
        if resolved == self.error_type {
            return;
        }
        if self.is_infer(resolved) {
            let numerus = self.numerus_type();
            self.unify_assign_issue(ty, numerus, span, ISSUE_INTERVALLUM_BOUND_REQUIRED);
            return;
        }
        if !is_intervallum_bound_type(self.types, resolved) {
            self.invalid_operand_types(ISSUE_INTERVALLUM_BOUND_REQUIRED, span);
        }
    }

    /// Return the bound of an interval after following substitutions and aliases.
    ///
    /// `None` means the resolved outer type is not an interval, including an
    /// unresolved inference variable or an error type. No diagnostic is emitted;
    /// access markers are not peeled here, and the bound itself is not resolved.
    pub fn intervallum_bound_type(&self, ty: TypeId) -> Option<TypeId> {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Intervallum(bound, _) => Some(*bound),
            _ => None,
        }
    }

    /// Return the resolved interval ID, preserving its bound and stride.
    ///
    /// Follows substitutions and aliases but does not peel access markers.
    /// `None` is a nondiagnostic miss, including unresolved and error types.
    pub fn intervallum_type_id(&self, ty: TypeId) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(ty);
        matches!(self.types.get(resolved), Type::Intervallum(..)).then_some(resolved)
    }

    /// Test whether the resolved interval's stride index is literally one.
    ///
    /// Follows type substitutions and aliases, but does not solve symbolic stride
    /// expressions. Non-intervals and nonliteral strides return `false` without
    /// diagnostics; this is a representation test, not arithmetic equivalence.
    pub fn intervallum_step_is_one(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::Intervallum(_, step) => matches!(
                self.types.get_index(*step),
                radix_types::IndexExpr::Literal(1)
            ),
            _ => false,
        }
    }

    /// Require an interval conversion target and return its resolved ID.
    ///
    /// Returns `None` without a new issue for unresolved inference or error types.
    /// Other non-intervals also return `None`, but append the invalid-conversion
    /// issue `intervallum_target_not_range`. This does not infer an interval for
    /// an unknown target or validate its bound and stride afresh.
    pub fn resolve_intervallum_type(
        &mut self,
        ty: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if let Some(id) = self.intervallum_type_id(ty) {
            return Some(id);
        }
        if matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::Infer(_) | Type::Error
        ) {
            return None;
        }
        self.invalid_conversion(ISSUE_INTERVALLUM_TARGET_NOT_RANGE, span);
        None
    }

    /// Test the bare `numerus` bound required by helper-backed interval operations.
    ///
    /// Follows substitutions and aliases. Sized numerics and instant types return
    /// `false` without diagnostics, even when they are valid interval bounds.
    pub fn is_intervallum_runtime_numerus_bound(&mut self, bound: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(bound)),
            Type::Primitive(Primitive::Numerus)
        )
    }

    /// Admit `longitudo` only for a bare-`numerus` interval bound.
    ///
    /// Returns `false` and emits `intervallum_longitudo_bound` for any other
    /// bound. Callers pass the bound, not the enclosing interval type; this is
    /// stricter than general interval construction because of the helper boundary.
    pub fn check_intervallum_longitudo_bound(
        &mut self,
        bound: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        if self.is_intervallum_runtime_numerus_bound(bound) {
            return true;
        }
        self.invalid_operand_types(ISSUE_INTERVALLUM_LONGITUDO_BOUND, span);
        false
    }

    /// Validate membership of a value in an interval without computing a result.
    ///
    /// `rhs_ty` must resolve to an interval; otherwise the diagnostic uses
    /// `rhs_span` and checking stops here. The left operand must be an admitted
    /// interval bound type (or an inference variable) and is assignment-unified
    /// with the interval's bound at `lhs_span`. `ops` uses this for `intra` and
    /// range membership. No stride or dynamic containment test is performed.
    pub fn check_intra_operand(
        &mut self,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        lhs_span: radix_lexer::Span,
        rhs_span: radix_lexer::Span,
    ) {
        let Some(bound) = self.intervallum_bound_type(rhs_ty) else {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_INTRA_REQUIRES_INTERVALLUM_RANGE,
                rhs_span,
            );
            return;
        };

        let resolved_lhs = self.resolve_inferred_type(lhs_ty);
        if !self.is_infer(resolved_lhs) && !is_intervallum_bound_type(self.types, resolved_lhs) {
            self.invalid_operand_types(ISSUE_RANGE_OPERAND_MUST_BE_NUMERIC, lhs_span);
        } else {
            self.unify_assign_issue(lhs_ty, bound, lhs_span, ISSUE_RANGE_OPERAND_TYPE_MISMATCH);
        }
    }
}

/// Recognize literal zero, nonpositive floats, and negated numeric literals.
///
/// This is deliberately a syntactic rejection check, not constant evaluation:
/// expressions and named constants return `false`. The caller checks numeric
/// typing separately; this predicate alone does not establish a positive stride.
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
                HirLiteral::Int(_) | HirLiteral::Float(_) | HirLiteral::FloatText { .. }
            )
        ),
        _ => false,
    }
}
