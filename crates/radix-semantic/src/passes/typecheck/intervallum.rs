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
/// Issue key for a nonnumeric explicit step or failed numeric step inference.
const ISSUE_RANGE_STEP_MUST_BE_NUMERIC: &str = "range_step_must_be_numeric";
/// Issue key for a syntactically recognized nonpositive step.
const ISSUE_RANGE_STEP_NOT_POSITIVE: &str = "range_step_not_positive";
/// Issue key when an explicit step cannot be encoded in a stored interval type.
const ISSUE_INTERVALLUM_VALUE_STEP_UNSUPPORTED: &str = "intervallum_value_step_unsupported";
/// Issue key for an endpoint outside the shared interval-bound representations.
const ISSUE_INTERVALLUM_BOUND_REQUIRED: &str = "intervallum_bound_required";
/// Issue key for a length query outside the helper's bare-`numerus` boundary.
const ISSUE_INTERVALLUM_LONGITUDO_BOUND: &str = "intervallum_longitudo_bound";
/// Issue key for membership assignment-unification failure against the bound.
const ISSUE_RANGE_OPERAND_TYPE_MISMATCH: &str = "range_operand_type_mismatch";
/// Issue key for a membership operand outside the interval-bound representations.
const ISSUE_RANGE_OPERAND_MUST_BE_NUMERIC: &str = "range_operand_must_be_numeric";
/// Issue key for an unbounded `±∞` range appearing outside a direct `itera` loop head.
const ISSUE_UNBOUNDED_RANGE_OUTSIDE_LOOP: &str = "unbounded_range_outside_loop";
/// Issue key for an inclusive (`…`) range paired with an unbounded `±∞` endpoint.
const ISSUE_UNBOUNDED_RANGE_INCLUSIVE_REFUSED: &str = "unbounded_range_inclusive_refused";

impl TypeChecker<'_> {
    /// Check an expression at a site that consumes an inline interval's step.
    ///
    /// A root `Intervallum` enables `allow_intervallum_step` for the duration of
    /// expression checking; other roots delegate without changing that flag.
    /// Range loops and bracket windows use this to keep a dynamic step in HIR
    /// rather than require it in the stored type. The flag applies throughout that
    /// recursive check, not just to the root's stride; a non-interval root preserves
    /// whatever context is already active. The previous flag is restored on normal
    /// return. Child type annotations, inference changes, and diagnostics are retained;
    /// the caller must not treat the returned default-stride type as the actual step.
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

    /// Check an expression at a direct `itera` range-loop head where both dynamic
    /// steps and unbounded `±∞` endpoints are admitted.
    pub fn check_expr_allowing_unbounded_intervallum(
        &mut self,
        expr: &mut HirExpression,
    ) -> TypeId {
        if !matches!(expr.kind, HirExpressionKind::Intervallum { .. }) {
            return self.check_expr(expr);
        }

        let prev_step = self.allow_intervallum_step;
        let prev_unbounded = self.allow_unbounded_intervallum;
        self.allow_intervallum_step = true;
        self.allow_unbounded_intervallum = true;
        let ty = self.check_expr(expr);
        self.allow_intervallum_step = prev_step;
        self.allow_unbounded_intervallum = prev_unbounded;
        ty
    }

    /// Check an unbounded `start ‥ ±∞ [per step]` interval expression.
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
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_UNBOUNDED_RANGE_OUTSIDE_LOOP,
                span,
            );
        }
        if matches!(kind, radix_hir::HirRangeKind::Inclusive) {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_UNBOUNDED_RANGE_INCLUSIVE_REFUSED,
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
                ISSUE_INTERVALLUM_BOUND_REQUIRED,
            );
            number
        } else if crate::passes::resolve::is_integer_intervallum_bound(self.types, resolved_start)
            || self.is_integer_param_type(resolved_start)
        {
            resolved_start
        } else {
            self.invalid_operand_types(ISSUE_INTERVALLUM_BOUND_REQUIRED, start.span);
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
                    ISSUE_RANGE_STEP_MUST_BE_NUMERIC,
                );
            } else if resolved_step != self.error_type
                && !self.is_integer(resolved_step)
                && !self.is_integer_param_type(resolved_step)
            {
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

        self.allow_unbounded_intervallum = allowed;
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
    /// predicate, and an explicit step must be numeric. Literal nonpositive steps
    /// are diagnosed except for direct implied ranges, which validate at runtime.
    /// Integer endpoints first use the range join; other pairs, including two integer
    /// constants that both fold into `i128`, require exact type equality. Stored steps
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
        span: radix_lexer::Span,
    ) -> TypeId {
        // Consume root loop-head admission immediately so nested intervals in
        // `start`, `end`, or `step` of either finite or unbounded loop heads
        // are checked as ordinary runtime range values.
        let allow_unbounded = std::mem::take(&mut self.allow_unbounded_intervallum);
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
        let mut start_ty = self.check_expr(start);
        let mut end_ty = self.check_expr(end);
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
                    ISSUE_RANGE_STEP_MUST_BE_NUMERIC,
                );
            }
            if !self.is_numeric(step_ty) {
                self.invalid_operand_types(ISSUE_RANGE_STEP_MUST_BE_NUMERIC, step_expr.span);
            }
            if !(implied_start && self.allow_intervallum_step)
                && constant_step_is_not_positive(step_expr)
            {
                self.error_issue(
                    SemanticErrorKind::OperandTypesInvalid,
                    ISSUE_RANGE_STEP_NOT_POSITIVE,
                    step_expr.span,
                );
            }
        }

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
            self.unify_assign_issue(ty, number, span, ISSUE_INTERVALLUM_BOUND_REQUIRED);
            return;
        }
        if !is_intervallum_bound_type(self.types, resolved) && !self.is_integer_param_type(resolved)
        {
            self.invalid_operand_types(ISSUE_INTERVALLUM_BOUND_REQUIRED, span);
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
            Type::Intervallum(bound, _) => Some(*bound),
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
        matches!(self.types.get(resolved), Type::Intervallum(..)).then_some(resolved)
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
            Type::Intervallum(_, step) => matches!(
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
            Type::Primitive(Primitive::Numerus)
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
        self.invalid_operand_types(ISSUE_INTERVALLUM_LONGITUDO_BOUND, span);
        false
    }

    /// Validate a value against a known interval bound without computing a result.
    ///
    /// Membership dispatch has already established the right operand's interval
    /// type and supplies its `bound`. The left operand must be an admitted interval
    /// bound type (or an inference variable) and is assignment-unified with `bound`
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
