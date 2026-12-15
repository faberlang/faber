//! Elementwise list arithmetic, comparison, and logic, plus lifted-result element adoption.
//!
//! `ops.rs` checks operands and calls these rules before scalar fallback. Tensor/register
//! lifting lives in `tensor_lift.rs`; queue/stack glyph pairing lives in
//! `queue_stack_lift.rs`. This module also rejects fuzzy comparisons on other collection
//! kinds after their specialized handlers decline. It constructs semantic result types,
//! not runtime loops or collection-length checks.
//!
//! Type/index IDs and HIR operands must come from the checker's analysis. List discovery
//! resolves inference and follows `Type::Alias`, accepting only `Array` and `BoundedArray`:
//! ranged lists and outer access markers are not recognized by that helper. A missing
//! capacity means unbounded, never an unknown live length. Two unequal literal capacities
//! are rejected; otherwise a list pair currently retains the left capacity without
//! equating symbolic bounds. Scalar broadcasts retain the sole list's capacity.
//!
//! Typed list pairs require matching numeric primitive, width, and overflow family;
//! list/scalar arithmetic uses the shared element join and preserves operand order.
//! `÷` delegates result selection to scalar true division and rejects decimal elements.
//! `*`, `/`, and `%` between lists are refused here; `⊙`/`⊘` have their own pair rule.
//! Numeric comparisons produce boolean lists, and boolean logic checks both operands.
//! Fuzzy `≈`/`≉` on numeric lists are explicitly unsupported.
//!
//! Operator helpers return `None` when their rule does not apply, including nonnumeric
//! lists for comparison; handled rejections return `Some(error_type)` and append named
//! diagnostics. Checking may bind inference and intern result types, with no rollback
//! after errors. The enclosing binary checker can adopt an expected numeric element for
//! a fresh result, but this is not general container covariance. No files or processes
//! are touched. Later HIR consumers and MIR lowering must independently admit the form;
//! a semantic result type is not proof of target or runtime support.

use super::tensor_lift::approx_glyph;
use super::{
    HirBinOp, HirExpression, IndexExpr, Type, TypeChecker, TypeId, list_operator_spelling,
};
use crate::passes::typecheck::integer_range::const_int_value;

/// Result of pairing list capacities: diagnosed mismatch, unbounded left, or retained bound.
enum ListPairCapacity {
    Mismatch,
    Unbounded,
    Bounded(radix_types::IndexId),
}

#[derive(Clone, Copy)]
/// An ordinary or bounded list operand; a ranged list is not classified here.
/// Both IDs refer to the checker's arenas, and capacity is not the live element count.
struct ListArithmeticShape {
    /// The element type the scalar rule operates on.
    element: TypeId,
    /// The literal-or-symbolic bound, or `None` for an unbounded list.
    capacity: Option<radix_types::IndexId>,
}

impl TypeChecker<'_> {
    /// Choose the element-level context for a numeric constant beside an aggregate.
    ///
    /// Complex values contribute their component, ranged integers their carrier width,
    /// and numeric lists their resolved element; otherwise `scalar_peer_type` tries a
    /// tensor/register element and finally returns the original `ty`. A peer's range
    /// constrains that peer, not an unrelated literal in the arithmetic expression.
    /// The binary
    /// operand checker uses this before checking a literal, not to convert a checked value.
    pub(in crate::passes::typecheck) fn arith_peer_type(&mut self, ty: TypeId) -> TypeId {
        if let Some(component) = self.complex_component_of(ty) {
            return self.resolve_inferred_type(component);
        }
        let resolved = self.numeric_expected_type(self.resolve_inferred_type(ty));
        if let Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. } =
            *self.types.get(resolved)
        {
            return self.types.sized_numeric(crate::Primitive::Int, width);
        }
        match self.list_arithmetic_shape(ty) {
            Some(shape) if self.is_numeric_list_element(shape.element) => {
                self.resolve_inferred_type(shape.element)
            }
            _ => self.scalar_peer_type(ty),
        }
    }

    /// Adopt an expected numeric element for a freshly computed binary result.
    ///
    /// `ops.rs::check_binary` calls this after operator selection, not for reads of named
    /// containers. The caller must preserve that distinction: fresh element stores can
    /// accept an assignable numeric representation without making containers covariant.
    /// The outer kind must match; bounded lists, tensors, vectors, and matrices also need
    /// arena-equal capacity/shape indices. Expected aliases/access markers are peeled.
    /// `expected == None` returns the original result. Otherwise failed eligibility or
    /// already-equal elements retain its resolved type. This interns an adopted type but
    /// does not rewrite operand HIR, constrain shape holes, insert conversions, or emit
    /// diagnostics.
    pub(in crate::passes::typecheck) fn adopt_expected_lift_element(
        &mut self,
        result: TypeId,
        expected: Option<TypeId>,
    ) -> TypeId {
        let Some(expected) = expected else {
            return result;
        };
        let result = self.resolve_inferred_type(result);
        let expected = self.peel_nominal_aliases(expected);
        let expected = self.types.peel_access_marker(expected).1;
        let expected = self.peel_nominal_aliases(expected);
        let adopted = match (
            self.types.get(result).clone(),
            self.types.get(expected).clone(),
        ) {
            (Type::Array(from), Type::Array(to)) => self
                .lift_element_fits(from, to)
                .then(|| self.types.array(to)),
            (
                Type::BoundedArray {
                    element: from,
                    capacity: from_cap,
                },
                Type::BoundedArray {
                    element: to,
                    capacity: to_cap,
                },
            ) if self.types.index_equals(from_cap, to_cap) => self
                .lift_element_fits(from, to)
                .then(|| self.types.bounded_array(to, to_cap)),
            (Type::Tensor(from, from_shape), Type::Tensor(to, to_shape))
                if self.types.index_equals(from_shape, to_shape) =>
            {
                self.lift_element_fits(from, to)
                    .then(|| self.types.tensor_with_shape(to, to_shape))
            }
            (Type::Vector(from, from_shape), Type::Vector(to, to_shape))
                if self.types.index_equals(from_shape, to_shape) =>
            {
                self.lift_element_fits(from, to)
                    .then(|| self.types.vector_with_width(to, to_shape))
            }
            (Type::Matrix(from, from_shape), Type::Matrix(to, to_shape))
                if self.types.index_equals(from_shape, to_shape) =>
            {
                self.lift_element_fits(from, to)
                    .then(|| self.types.matrix_with_shape(to, to_shape))
            }
            _ => None,
        };
        adopted.unwrap_or(result)
    }

    /// Permit adoption only for different numeric types accepted by scalar assignment.
    /// Resolves substitutions but does not bind them or report a failed fit.
    fn lift_element_fits(&self, from: TypeId, to: TypeId) -> bool {
        let from = self.resolve_inferred_type(from);
        let to = self.resolve_inferred_type(to);
        !self.types.equals(from, to)
            && self.numeric_shape(from).is_some()
            && self.numeric_shape(to).is_some()
            && self.types.is_assignable(from, to)
    }

    /// Check the elementwise list arithmetic law for `+ - * / % ÷`.
    ///
    /// `None` means neither operand is a `lista`, so the scalar/tensor caller
    /// continues with its existing arithmetic rule. `Some` means a list pair
    /// or list/scalar broadcast was handled, including a deliberate error.
    /// Operands must already have been checked, with literal context supplied by
    /// `arith_peer_type`; this helper uses their constant values but does not recheck HIR.
    /// Capacity refusal precedes element selection for list pairs. Invalid handled forms
    /// append diagnostics and return `Some(error_type)`, not a scalar fallback.
    pub(in crate::passes::typecheck) fn check_list_arithmetic_bin(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let lhs_list = self.list_arithmetic_shape(lhs_ty);
        let rhs_list = self.list_arithmetic_shape(rhs_ty);
        if lhs_list.is_none() && rhs_list.is_none() {
            return None;
        }
        let span = lhs.span;
        let operator = list_operator_spelling(op);
        let law_error = |checker: &mut Self| {
            checker.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::NumericListOperatorLaw,
                span,
                &[("operator", operator.to_owned())],
            );
            checker.error_type
        };

        let (result_element, result_capacity) = match (lhs_list, rhs_list) {
            (Some(left), Some(right)) => {
                match op {
                    HirBinOp::Mul => {
                        self.invalid_operand_types(
                            radix_diagnostics::DiagnosticId::ListMultiplyRequiresGlyph,
                            span,
                        );
                        return Some(self.error_type);
                    }
                    HirBinOp::Div => {
                        self.invalid_operand_types(
                            radix_diagnostics::DiagnosticId::ListDivideRequiresGlyph,
                            span,
                        );
                        return Some(self.error_type);
                    }
                    HirBinOp::Mod => {
                        self.invalid_operand_types_with_args(
                            radix_diagnostics::DiagnosticId::ListScalarRequired,
                            span,
                            &[("operator", operator.to_owned())],
                        );
                        return Some(self.error_type);
                    }
                    _ => {}
                }
                let capacity = match self.list_pair_capacity(left, right, span, op) {
                    ListPairCapacity::Mismatch => return Some(self.error_type),
                    ListPairCapacity::Unbounded => None,
                    ListPairCapacity::Bounded(capacity) => Some(capacity),
                };
                let Some(element) =
                    self.list_pair_element(op, lhs, rhs, left.element, right.element, span)
                else {
                    return Some(law_error(self));
                };
                if self.is_error(element) {
                    return Some(self.error_type);
                }
                (element, capacity)
            }
            (Some(list), None) | (None, Some(list)) => {
                let list_first = lhs_list.is_some();
                let scalar_ty = if list_first { rhs_ty } else { lhs_ty };
                if !self.is_numeric_list_element(list.element) || !self.is_numeric_scalar(scalar_ty)
                {
                    return Some(law_error(self));
                }
                let element = self.list_scalar_element(
                    op,
                    (lhs, lhs_ty),
                    (rhs, rhs_ty),
                    list.element,
                    list_first,
                );
                if self.is_error(element) {
                    return Some(self.error_type);
                }
                if op == HirBinOp::TrueDiv
                    && self.list_decimal_true_div(list.element, scalar_ty, span)
                {
                    return Some(self.error_type);
                }
                (element, list.capacity)
            }
            (None, None) => return None,
        };
        Some(self.list_result(result_element, result_capacity))
    }

    /// Lift ordering or promoted-exact equality over numeric lists to a boolean list.
    ///
    /// Two lists pair by position; a scalar on either side broadcasts in source order.
    /// `None` means no recognized list or a nonnumeric list delegated to the caller's
    /// whole-value comparison/refusal rule.
    ///
    /// Call only for ordering, promoted-exact equality, or fuzzy equality. Fuzzy numeric
    /// lists are rejected before capacity pairing; nonnumeric lists delegate, except
    /// that bit-element ordering is explicitly rejected. Numeric element errors or newly
    /// emitted scalar-comparison diagnostics return `Some(error_type)`. Capacity follows
    /// the left-biased `list_pair_capacity` rule rather than proving equal live lengths.
    pub(in crate::passes::typecheck) fn check_list_compare(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let left = self.list_arithmetic_shape(lhs_ty);
        let right = self.list_arithmetic_shape(rhs_ty);
        if left.is_none() && right.is_none() {
            return None;
        }
        // `≅ ≇` on lists always compare two lists element-by-element and return `bool`.
        if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq) {
            let (Some(left), Some(right)) = (left, right) else {
                return None;
            };
            if self.is_error(left.element) || self.is_error(right.element) {
                return Some(self.error_type);
            }
            if self
                .check_list_compare(op, left.element, right.element, span)
                .is_none()
            {
                if self.is_instans(left.element) && self.is_instans(right.element) {
                    self.instans_join(left.element, right.element, span);
                } else if !(self.is_cord_text(left.element) && self.is_cord_text(right.element)) {
                    self.numeric_value_equality_types(left.element, right.element, span);
                }
            }
            self.types.intern(Type::Option(left.element));
            self.types.intern(Type::Option(right.element));
            return Some(self.bool_type());
        }
        let ordering = matches!(
            op,
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
        );
        let lists = [left, right];
        if ordering
            && lists
                .iter()
                .flatten()
                .any(|shape| self.bits_key_of(shape.element).is_some())
        {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::ListBitsWholeEqualityOnly,
                span,
            );
            return Some(self.error_type);
        }
        let numeric = |checker: &Self, element: TypeId| {
            let resolved = checker.resolve_inferred_type(element);
            checker.numeric_shape(resolved).is_some()
        };
        if lists
            .iter()
            .flatten()
            .any(|shape| !numeric(self, shape.element))
        {
            return None;
        }
        // `≈ ≉` over a numeric list fail closed like the tensor form: the
        // tolerance semantics for aggregates is not settled, so check time
        // refuses the pair rather than guessing a semantics.
        if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
            self.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::TensorApproxComparisonDeferred,
                span,
                &[
                    ("op", approx_glyph(op).to_owned()),
                    ("kind", "list".to_owned()),
                ],
            );
            return Some(self.error_type);
        }
        let (l_elem, r_elem, capacity) = match (left, right) {
            (Some(left), Some(right)) => {
                let capacity = match self.list_pair_capacity(left, right, span, op) {
                    ListPairCapacity::Mismatch => return Some(self.error_type),
                    ListPairCapacity::Unbounded => None,
                    ListPairCapacity::Bounded(capacity) => Some(capacity),
                };
                (left.element, right.element, capacity)
            }
            (Some(list), None) => (list.element, rhs_ty, list.capacity),
            (None, Some(list)) => (lhs_ty, list.element, list.capacity),
            (None, None) => return None,
        };
        if self.is_error(l_elem) || self.is_error(r_elem) {
            return Some(self.error_type);
        }
        let before = self.errors.len();
        if ordering {
            self.numeric_ordering_bin(l_elem, r_elem, span);
        } else {
            self.numeric_value_equality_types(l_elem, r_elem, span);
        }
        if self.errors.len() != before {
            return Some(self.error_type);
        }
        let bivalens = self.bool_type();
        Some(self.list_result(bivalens, capacity))
    }

    /// Check `⊙`/`⊘` for two recognized lists and retain their common numeric shape.
    /// `None` means at least one operand is not an ordinary/bounded list.
    ///
    /// Call only for `Hadamard`/`HadamardDiv` with checked types. Matching numeric shape
    /// means primitive, width, and overflow family agree; aliases/ranges need not have
    /// equal type IDs. The result keeps the left element and paired left capacity.
    /// Capacity, numeric-element, and shape refusals return `Some(error_type)` with a
    /// diagnostic.
    pub(in crate::passes::typecheck) fn check_list_hadamard(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let (left, right) = (
            self.list_arithmetic_shape(lhs_ty)?,
            self.list_arithmetic_shape(rhs_ty)?,
        );
        let capacity = match self.list_pair_capacity(left, right, span, op) {
            ListPairCapacity::Mismatch => return Some(self.error_type),
            ListPairCapacity::Unbounded => None,
            ListPairCapacity::Bounded(capacity) => Some(capacity),
        };
        if !self.is_numeric_list_element(left.element)
            || !self.is_numeric_list_element(right.element)
        {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOpNumericElementRequired,
                span,
            );
            return Some(self.error_type);
        }
        if !self.numeric_shapes_match(left.element, right.element) {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphElementTypeMismatch,
                span,
            );
            return Some(self.error_type);
        }
        Some(self.list_result(left.element, capacity))
    }

    /// Unary `-` over a numeric list retains element type and capacity.
    /// `None` means no recognized list; nonnumeric elements report at the operand and
    /// return `Some(error_type)`. No range widening or runtime negation happens here.
    pub(in crate::passes::typecheck) fn check_list_neg(
        &mut self,
        operand: &HirExpression,
        operand_ty: TypeId,
    ) -> Option<TypeId> {
        let shape = self.list_arithmetic_shape(operand_ty)?;
        if !self.is_numeric_list_element(shape.element) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticNumericOperandRequired011,
                operand.span,
            );
            return Some(self.error_type);
        }
        Some(self.list_result(shape.element, shape.capacity))
    }

    /// `non` over a `lista<bivalens>` negates each element. `None` means the
    /// operand is not a list.
    pub(in crate::passes::typecheck) fn check_list_not(
        &mut self,
        operand: &HirExpression,
        operand_ty: TypeId,
    ) -> Option<TypeId> {
        let shape = self.list_arithmetic_shape(operand_ty)?;
        if !self.list_bool_element(
            shape.element,
            operand.span,
            radix_diagnostics::DiagnosticId::SemanticBooleanOperandRequired,
            radix_diagnostics::DiagnosticId::SemanticBooleanOperandRequired011,
        ) {
            return Some(self.error_type);
        }
        let bivalens = self.bool_type();
        Some(self.list_result(bivalens, shape.capacity))
    }

    /// `et` / `aut` over `lista<bivalens>` pair per element, a list against a
    /// scalar bool in either order broadcasts; both sides are always
    /// evaluated. `None` means neither operand is a list.
    pub(in crate::passes::typecheck) fn check_list_logic(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let left = self.list_arithmetic_shape(lhs_ty);
        let right = self.list_arithmetic_shape(rhs_ty);
        if left.is_none() && right.is_none() {
            return None;
        }
        let span = lhs.span;
        let (capacity, scalar_ty) = match (left, right) {
            (Some(left), Some(right)) => {
                let capacity = match self.list_pair_capacity(left, right, span, op) {
                    ListPairCapacity::Mismatch => return Some(self.error_type),
                    ListPairCapacity::Unbounded => None,
                    ListPairCapacity::Bounded(capacity) => Some(capacity),
                };
                (capacity, None)
            }
            (Some(list), None) => (list.capacity, Some(rhs_ty)),
            (None, Some(list)) => (list.capacity, Some(lhs_ty)),
            (None, None) => return None,
        };
        let mut admitted = true;
        for shape in [left, right].into_iter().flatten() {
            admitted &= self.list_bool_element(
                shape.element,
                span,
                radix_diagnostics::DiagnosticId::SemanticBooleanOperandsRequired,
                radix_diagnostics::DiagnosticId::SemanticBooleanOperandsRequired011,
            );
        }
        if let Some(scalar_ty) = scalar_ty {
            admitted &= self.list_bool_element(
                scalar_ty,
                span,
                radix_diagnostics::DiagnosticId::SemanticBooleanOperandsRequired,
                radix_diagnostics::DiagnosticId::SemanticBooleanOperandsRequired011,
            );
        }
        if !admitted {
            return Some(self.error_type);
        }
        let bivalens = self.bool_type();
        Some(self.list_result(bivalens, capacity))
    }

    /// Check a boolean element or bind a monomorphic inference slot to boolean.
    /// An existing error returns `false` without another diagnostic. Other concrete
    /// non-booleans report `operand_issue` and return `false`; the inference arm returns `true`
    /// after requesting unification with `unify_issue`, leaving any resulting diagnostics in the checker.
    fn list_bool_element(
        &mut self,
        ty: TypeId,
        span: radix_lexer::Span,
        unify_issue: radix_diagnostics::DiagnosticId,
        operand_issue: radix_diagnostics::DiagnosticId,
    ) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        if self.is_error(resolved) {
            return false;
        }
        if self.is_infer(resolved) {
            let bivalens = self.bool_type();
            self.unify_assign_issue(ty, bivalens, span, unify_issue);
            return true;
        }
        if self.is_bool(ty) {
            return true;
        }
        self.invalid_operand_types(operand_issue, span);
        false
    }

    /// Reject fuzzy equality on a remaining list, set, map, queue, stack, or ledger.
    /// `None` means neither operand is a collection recognized by this fallback.
    ///
    /// Call only for `FuzzyEq`/`FuzzyNotEq` after the numeric list/tensor/register paths
    /// decline. The first recognized collection supplies the diagnostic kind. A handled
    /// pair always returns `Some(error_type)`; no comparison or result container is built.
    pub(in crate::passes::typecheck) fn check_approx_aggregate(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let kind = [lhs_ty, rhs_ty]
            .into_iter()
            .find_map(|ty| self.approx_aggregate_kind(ty))?;
        self.invalid_operand_types_with_args(
            radix_diagnostics::DiagnosticId::ApproxRequiresNumericOperands,
            span,
            &[
                ("op", approx_glyph(op).to_owned()),
                ("kind", kind.to_owned()),
            ],
        );
        Some(self.error_type)
    }

    /// The kind name of an aggregate that `≈ ≉` refuses by name (list, queue,
    /// stack, set, map, ledger), looking through aliases; `None` for any
    /// other type.
    fn approx_aggregate_kind(&mut self, ty: TypeId) -> Option<&'static str> {
        let resolved = self.value_carrier_type(ty);
        let (_, payload) = self.types.peel_access_marker(resolved);
        match self.types.get(payload).clone() {
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => Some("list"),
            Type::Queue(_) | Type::BoundedQueue { .. } => Some("queue"),
            Type::Stack(_) | Type::BoundedStack { .. } => Some("stack"),
            Type::Set(_) => Some("set"),
            Type::Map(..) => Some("map"),
            Type::Ledger(..) => Some("ledger"),
            Type::Alias(_, target) => self.approx_aggregate_kind(target),
            _ => None,
        }
    }

    /// The element and capacity of a `lista` operand (`Type::Array` or
    /// `Type::BoundedArray`), looking through inferred types and aliases.
    /// `None` for any other type, so non-list operands keep their own rules.
    fn list_arithmetic_shape(&mut self, ty: TypeId) -> Option<ListArithmeticShape> {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved).clone() {
            Type::Array(element) => Some(ListArithmeticShape {
                element,
                capacity: None,
            }),
            Type::BoundedArray { element, capacity } => Some(ListArithmeticShape {
                element,
                capacity: Some(capacity),
            }),
            Type::Alias(_, target) => self.list_arithmetic_shape(target),
            _ => None,
        }
    }

    /// The element type of a `lista` operand, `None` for any other type.
    pub(super) fn list_element_type(&mut self, ty: TypeId) -> Option<TypeId> {
        self.list_arithmetic_shape(ty).map(|shape| shape.element)
    }

    /// Return the bound of a recognized bounded list.
    /// `None` conflates an unbounded list and a non-list; use `list_element_type` first
    /// when that distinction matters. Does not resolve the returned index.
    pub(super) fn list_capacity(&mut self, ty: TypeId) -> Option<radix_types::IndexId> {
        self.list_arithmetic_shape(ty)
            .and_then(|shape| shape.capacity)
    }

    /// Whether `ty` is a numeric scalar type (the element rule a lifted list
    /// operator applies).
    fn is_numeric_list_element(&self, ty: TypeId) -> bool {
        self.numeric_shape(ty).is_some()
    }

    /// Intern an ordinary result list, bounded exactly when `capacity` is `Some`.
    /// `None` means unbounded, not unknown; no length or capacity check occurs here and
    /// a ranged-list result is never constructed.
    fn list_result(&mut self, element: TypeId, capacity: Option<radix_types::IndexId>) -> TypeId {
        match capacity {
            Some(capacity) => self.types.bounded_array(element, capacity),
            None => self.types.array(element),
        }
    }

    /// Validate known literal capacity agreement and return the left capacity.
    /// A bounded right operand never supplies a missing left bound. Non-literal bounds
    /// are neither unified nor compared for conflict, and live lengths are not inspected.
    fn list_pair_capacity(
        &mut self,
        left: ListArithmeticShape,
        right: ListArithmeticShape,
        span: radix_lexer::Span,
        op: HirBinOp,
    ) -> ListPairCapacity {
        // Capacity is a type-level bound, not a length. Only two resolved literals can
        // trigger this diagnostic; symbolic agreement and runtime lengths are not proved.
        if let (Some(left_capacity), Some(right_capacity)) = (left.capacity, right.capacity) {
            let left_capacity = self.resolve_index(left_capacity);
            let right_capacity = self.resolve_index(right_capacity);
            if let (IndexExpr::Literal(left_n), IndexExpr::Literal(right_n)) = (
                self.types.get_index(left_capacity).clone(),
                self.types.get_index(right_capacity).clone(),
            ) && !self.types.index_equals(left_capacity, right_capacity)
            {
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::ListCapacityMismatch,
                    span,
                    &[
                        ("operator", list_operator_spelling(op).to_owned()),
                        ("lhs", left_n.to_string()),
                        ("rhs", right_n.to_string()),
                    ],
                );
                return ListPairCapacity::Mismatch;
            }
        }
        match left.capacity {
            Some(capacity) => ListPairCapacity::Bounded(capacity),
            None => ListPairCapacity::Unbounded,
        }
    }

    /// Select a typed-list pair element after numeric-shape agreement.
    ///
    /// `None` asks the arithmetic caller to report its list-law diagnostic. Other operators
    /// keep the left element unchanged; `÷` uses scalar true division and returns
    /// `Some(error_type)` after a decimal refusal. This is not the tensor range rule.
    fn list_pair_element(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        left: TypeId,
        right: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_numeric_list_element(left)
            || !self.is_numeric_list_element(right)
            || !self.numeric_shapes_match(left, right)
        {
            return None;
        }
        if op != HirBinOp::TrueDiv {
            return Some(left);
        }
        if self.list_decimal_true_div(left, right, span) {
            return Some(self.error_type);
        }
        Some(self.true_division_type(lhs, rhs, left, right, span))
    }

    /// The element of a list against a scalar: the scalar elementwise join of
    /// the list element and the scalar (a constant joins by value, an untyped
    /// literal has already adopted the element type); `÷` takes the scalar
    /// true-division width.
    fn list_scalar_element(
        &mut self,
        op: HirBinOp,
        (lhs, lhs_ty): (&HirExpression, TypeId),
        (rhs, rhs_ty): (&HirExpression, TypeId),
        element: TypeId,
        list_first: bool,
    ) -> TypeId {
        let span = lhs.span;
        let element = self.resolve_inferred_type(element);
        let (left, right) = if list_first {
            ((element, None), (rhs_ty, const_int_value(rhs)))
        } else {
            ((lhs_ty, const_int_value(lhs)), (element, None))
        };
        if op == HirBinOp::TrueDiv {
            return self.true_division_type(lhs, rhs, left.0, right.0, span);
        }
        self.lift_join_element(left, right, span)
    }

    /// `÷` over a decimal element is rejected: the runner's true division
    /// converts carriers to floats and would drop the scale.
    fn list_decimal_true_div(
        &mut self,
        left: TypeId,
        right: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        let decimal = |checker: &Self, ty: TypeId| {
            checker
                .numeric_shape(checker.resolve_inferred_type(ty))
                .is_some_and(super::NumericShape::is_decimal)
        };
        if decimal(self, left) || decimal(self, right) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::ListDecimalElementUnsupported,
                span,
            );
            return true;
        }
        false
    }
}
