//! Whole-value aggregate equality, register comparisons, and condition-mask classification.
//!
//! `ops.rs` reaches these rules through `tensor_lift.rs`; list comparisons live in
//! `list_lift.rs`, and scalar equality and ordering remain in `ops.rs`. `control.rs` uses
//! the mask queries to distinguish an elementwise select from a scalar condition. This
//! module classifies tensors, sparse tensors, registers, and ordinary/bounded lists; it
//! does not execute comparisons or reductions.
//!
//! Operands have already been checked. Type and index IDs must belong to the checker's
//! arenas, and expression spans supply diagnostic locations. Tensor/register discovery
//! expands value carriers and peels access markers; list discovery uses the narrower
//! classifier in `list_lift.rs`. Shape and element checks can bind inference variables,
//! intern result types, and append diagnostics. There is no file I/O or process execution.
//!
//! Whole-value tensor equality rejects known rank/literal-extent conflicts, but leaves
//! unresolved shape differences to value comparison. Sparse tensors and lists bypass that
//! static shape test. Matching register pairs fall back to exact-type equality after the
//! shape test. Numeric register comparisons produce a same-frame boolean register;
//! boolean register logic uses that frame too. A mask classification is structural, not
//! proof that its elements are boolean: the select checker validates those separately.
//!
//! `None` from an operator helper delegates to the caller's remaining rules; `Some` owns
//! the decision, including rejection. Whole-value equality normally recovers as
//! `bivalens`, except that erroneous elements propagate `error_type`. Register numeric
//! admission and shape failures return `error_type`; boolean inference can instead leave
//! diagnostics alongside a boolean register result. Diagnostics remain fatal to analysis
//! even when a recovery type is usable. The typed HIR continues through semantic
//! finalization to HIR consumers or MIR lowering; target support is not established here.

use super::tensor_lift::{LiftSide, RegisterKind, RegisterOperand};
use super::{
    BOOLEAN_OPERAND_REQUIRED, BOOLEAN_OPERANDS_REQUIRED, HirBinOp, HirExpression,
    NUMERIC_OPERANDS_REQUIRED, Type, TypeChecker, TypeId, integer_range, is_numeric_literal,
};
use crate::{IndexConstraint, IndexId};
use radix_types::IndexExpr;

/// Diagnostic issue for whole-value equality between an aggregate and a numeric/bool scalar.
/// Non-scalar peers and null tests are left to ordinary equality checking.
pub(in crate::passes::typecheck) const ISSUE_AGGREGATE_EQUALITY_SCALAR_OPERAND: &str =
    "aggregate_equality_scalar_operand";
/// `a ≡ b` over aggregates whose shapes (part of the type) differ.
pub(in crate::passes::typecheck) const ISSUE_AGGREGATE_EQUALITY_SHAPE_MISMATCH: &str =
    "aggregate_equality_shape_mismatch";
/// `if mask { … }`: a bool aggregate is not a truth value.
pub(in crate::passes::typecheck) const ISSUE_AGGREGATE_MASK_NOT_TRUTH_VALUE: &str =
    "aggregate_mask_not_truth_value";

/// Aggregate families recognized by equality and mask policy, not a backend capability list.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AggregateKind {
    /// A tensor: whole-value equality gives one boolean; numeric glyphs can lift to masks.
    Tensor,
    /// A register `vector<T, N>`: lifted glyphs give `vector<bivalens, N>`.
    Vector,
    /// A register `matrix<T, S>`: lifted glyphs give `matrix<bivalens, S>`.
    Matrix,
    /// A sparse tensor: exempt from static shape conflicts in whole-value equality.
    /// Fuzzy-comparison rejection also recognizes this kind; numeric lifting is elsewhere.
    Sparsa,
    /// An ordinary or bounded list; same-kind pairs keep the ordinary equality rule.
    List,
}

impl AggregateKind {
    /// Stable kind argument for named operand diagnostics, independent of reader spelling.
    fn name(self) -> &'static str {
        match self {
            Self::Tensor => "tensor",
            Self::Vector => "vector",
            Self::Matrix => "matrix",
            Self::Sparsa => "sparsa",
            Self::List => "list",
        }
    }
}

/// Comparison operand metadata in the checker's type/index arenas.
/// Extent describes the type, not necessarily a statically known live shape.
struct AggregateOperand {
    /// Which aggregate the operand is; every rule below dispatches on it.
    kind: AggregateKind,
    /// The element type the scalar glyph rule sees.
    elem: TypeId,
    /// The shape of a tensor or matrix, the width of a vector, the capacity
    /// of a list (the unspecified shape when unbounded) or the mathematical
    /// shape of a sparsa.
    extent: IndexId,
}

impl TypeChecker<'_> {
    /// Classify a tensor, sparse tensor, register, or ordinary/bounded list.
    ///
    /// Tensor/sparse/register discovery uses value carriers and access-marker peeling;
    /// list fallback uses `list_arithmetic_shape` and its narrower alias/inference rules.
    /// `None` leaves non-aggregate operands to the scalar rule. Carrier expansion can
    /// intern types; no operand expression is checked here.
    fn aggregate_operand(&mut self, ty: TypeId) -> Option<AggregateOperand> {
        if let LiftSide::Tensor { elem, shape } = self.lift_side(ty) {
            return Some(AggregateOperand {
                kind: AggregateKind::Tensor,
                elem,
                extent: shape,
            });
        }
        if let Some((elem, extent)) = self.sparsa_operand(ty) {
            return Some(AggregateOperand {
                kind: AggregateKind::Sparsa,
                elem,
                extent,
            });
        }
        let Some(register) = self.register_operand(ty) else {
            return self.list_operand(ty);
        };
        Some(AggregateOperand {
            kind: match register.kind {
                RegisterKind::Vector => AggregateKind::Vector,
                RegisterKind::Matrix => AggregateKind::Matrix,
            },
            elem: register.elem,
            extent: register.extent,
        })
    }

    /// A `lista<T>` / `lista<T, magnitudo N>` operand: its element and capacity (an
    /// unbounded list has the unspecified shape).
    fn list_operand(&mut self, ty: TypeId) -> Option<AggregateOperand> {
        let elem = self.list_element_type(ty)?;
        let extent = self.list_capacity(ty);
        let extent = match extent {
            Some(capacity) => capacity,
            None => self.types.unspecified_shape(),
        };
        Some(AggregateOperand {
            kind: AggregateKind::List,
            elem,
            extent,
        })
    }

    /// The element type of a tensor, vector or matrix operand beside a scalar literal.
    ///
    /// Lists and sparse tensors return `None`: their comparison rules do not broadcast
    /// one scalar over every element, so they must not shape the literal's type. This
    /// query interns carriers through `aggregate_operand` but checks no expression.
    pub(in crate::passes::typecheck) fn scalar_peer_element(
        &mut self,
        ty: TypeId,
    ) -> Option<TypeId> {
        let aggregate = self.aggregate_operand(ty)?;
        matches!(
            aggregate.kind,
            AggregateKind::Tensor | AggregateKind::Vector | AggregateKind::Matrix
        )
        .then_some(aggregate.elem)
    }

    /// The name of the aggregate kind (`tensor`, `vector`, `matrix`, `list`)
    /// of `ty`; `None` for a scalar or a `sparsa`.
    pub(super) fn glyph_aggregate_kind(&mut self, ty: TypeId) -> Option<&'static str> {
        self.aggregate_operand(ty)
            .filter(|aggregate| aggregate.kind != AggregateKind::Sparsa)
            .map(|aggregate| aggregate.kind.name())
    }

    /// Diagnostic kind of the first recognized operand, including `sparsa` and `list`.
    /// Returns the sentinel `"tensor"` if neither is recognized; callers normally reach
    /// this helper only after establishing an aggregate operand.
    pub(super) fn aggregate_kind_of_pair(
        &mut self,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> &'static str {
        [lhs_ty, rhs_ty]
            .into_iter()
            .find_map(|ty| self.aggregate_operand(ty))
            .map_or("tensor", |aggregate| aggregate.kind.name())
    }

    /// Whether `ty` is a `lista` of bool: a mask that is not a truth value.
    pub(in crate::passes::typecheck) fn is_bool_list_mask(&mut self, ty: TypeId) -> bool {
        self.list_operand(ty)
            .is_some_and(|aggregate| self.is_bool(aggregate.elem))
    }

    /// The resolved element and mathematical shape of a sparse tensor value carrier.
    /// `None` means another carrier. Equality deliberately skips static shape conflicts
    /// for this kind; this query neither compares shapes nor executes that equality.
    fn sparsa_operand(&mut self, ty: TypeId) -> Option<(TypeId, IndexId)> {
        let resolved = self.value_carrier_type(ty);
        let (_, payload) = self.types.peel_access_marker(resolved);
        match self.types.get(payload).clone() {
            Type::Sparse(elem, shape) => Some((self.resolve_inferred_type(elem), shape)),
            _ => None,
        }
    }

    /// Whether `ty` is a `sparsa`: `≈ ≉` over one is refused at check time
    /// with the same deferral diagnostic as the tensor form, because the
    /// tolerance semantics for aggregates is not settled.
    pub(super) fn is_sparsa_operand(&mut self, ty: TypeId) -> bool {
        self.sparsa_operand(ty).is_some()
    }

    /// Check whole-value equality when at least one operand is a recognized aggregate.
    ///
    /// Call only for whole-value equality variants after checking both expressions.
    /// `None` retains ordinary equality: neither aggregate, different aggregate kinds,
    /// accepted non-tensor pairs, or a peer not classified as a numeric/bool scalar
    /// (including `nihil`). Handled pairs return a boolean recovery type after diagnostics,
    /// except that erroneous elements return `error_type`. Uses the left expression's span
    /// even when the right operand is the aggregate; `rhs` is also used to detect literals.
    pub(super) fn check_aggregate_equality(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let span = lhs.span;
        let (left, right) = (
            self.aggregate_operand(lhs_ty),
            self.aggregate_operand(rhs_ty),
        );
        match (left, right) {
            (None, None) => None,
            (Some(left), Some(right)) => {
                if left.kind != right.kind {
                    return None;
                }
                self.check_aggregate_equality_pair(&left, &right, (lhs_ty, rhs_ty), span)
            }
            (Some(aggregate), None) => self.reject_scalar_equality(&aggregate, rhs, rhs_ty, span),
            (None, Some(aggregate)) => self.reject_scalar_equality(&aggregate, lhs, lhs_ty, span),
        }
    }

    /// Inspect two operands already known to have one aggregate kind.
    ///
    /// A tensor pair checks known shape conflicts, attempts shape unification, then
    /// checks exact element equality. Failed unification alone is not diagnosed here:
    /// unresolved extents remain a value-comparison question. Other kinds return `None`
    /// after the applicable shape test, preserving the caller's exact-type rule. Existing
    /// element errors propagate; new equality refusals recover as `bivalens`.
    fn check_aggregate_equality_pair(
        &mut self,
        left: &AggregateOperand,
        right: &AggregateOperand,
        (lhs_ty, rhs_ty): (TypeId, TypeId),
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if self.is_error(left.elem) || self.is_error(right.elem) {
            return Some(self.error_type);
        }
        // A shape that is part of the type and differs is a type question; a
        // shape known only at run time is a value question (`falsum`). A
        // sparsa compares as its mathematical tensor, so its shapes never
        // conflict statically.
        if !matches!(left.kind, AggregateKind::Sparsa | AggregateKind::List)
            && self.static_shape_conflict(left.extent, right.extent)
        {
            let args = [
                ("kind", left.kind.name().to_owned()),
                ("left", self.format_type_for_diagnostic(lhs_ty)),
                ("right", self.format_type_for_diagnostic(rhs_ty)),
            ];
            self.invalid_operand_types_with_args(
                ISSUE_AGGREGATE_EQUALITY_SHAPE_MISMATCH,
                span,
                &args,
            );
            return Some(self.bool_type());
        }
        // Only a tensor pair continues here; a vector or matrix pair keeps the
        // exact-type rule, and a sparsa or list pair compares as itself.
        if left.kind != AggregateKind::Tensor {
            return None;
        }
        // Bind inference holes the two shapes agree on; a pair that cannot
        // unify (distinct run-time extents) is compared at run time.
        self.solve_index_constraints(&[IndexConstraint::Equal(left.extent, right.extent)]);
        // A comparison is a `bivalens` even when its elements are rejected, so
        // the error does not cascade into the surrounding expression.
        self.exact_equality_types(left.elem, right.elem, span);
        Some(self.bool_type())
    }

    /// Whether projected shapes prove a rank or literal-axis mismatch.
    /// A whole-shape hole/parameter/unspecified term prevents the test. Within known
    /// ranks, non-literal axes are ignored rather than required to unify here.
    fn static_shape_conflict(&mut self, left: IndexId, right: IndexId) -> bool {
        let (Some(left), Some(right)) = (self.shape_dims(left), self.shape_dims(right)) else {
            return false;
        };
        if left.len() != right.len() {
            return true;
        }
        left.iter()
            .zip(&right)
            .any(|(l, r)| matches!((l, r), (Some(l), Some(r)) if l != r))
    }

    /// Project resolved shape syntax to optional literal extents.
    ///
    /// Outer `None` means a whole-shape hole, unspecified shape, or parameter. A tuple
    /// contributes its axes; any other term is treated as one axis. Inner `None` means
    /// that axis is not literal. An empty tuple yields a known zero-axis shape.
    fn shape_dims(&mut self, shape: IndexId) -> Option<Vec<Option<u64>>> {
        let shape = self.resolve_index(shape);
        let resolved_axes = match self.types.get_index(shape).clone() {
            IndexExpr::Tuple(resolved_axes) => resolved_axes,
            IndexExpr::Infer(_) | IndexExpr::Unspecified | IndexExpr::Param(_) => return None,
            _ => vec![shape],
        };
        let mut dims = Vec::with_capacity(resolved_axes.len());
        for axis in resolved_axes {
            let axis = self.resolve_index(axis);
            dims.push(match self.types.get_index(axis) {
                IndexExpr::Literal(value) => Some(*value),
                _ => None,
            });
        }
        Some(dims)
    }

    /// An aggregate against a numeric or bool scalar under `≡ ≢`: never the
    /// same value; the help points at `≅`. Any other peer (`nihil`, an
    /// optional) keeps its own rule.
    fn reject_scalar_equality(
        &mut self,
        aggregate: &AggregateOperand,
        scalar: &HirExpression,
        scalar_ty: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(scalar_ty);
        if resolved == self.error_type {
            return None;
        }
        // A literal may still be an open inference hole, so it is recognized
        // from the expression, not from its type.
        let literal = is_numeric_literal(scalar) || integer_range::is_const_int(scalar);
        let scalar_like =
            literal || self.numeric_shape(resolved).is_some() || self.is_bool(resolved);
        if !scalar_like {
            return None;
        }
        self.invalid_operand_types_with_args(
            ISSUE_AGGREGATE_EQUALITY_SCALAR_OPERAND,
            span,
            &[("kind", aggregate.kind.name().to_owned())],
        );
        Some(self.bool_type())
    }

    /// Pair same-kind registers or one register with a non-tensor/non-register peer.
    ///
    /// Returns `(register, peer_register, other_type)`. The first register is the left
    /// one when both exist. `peer_register == None` means scalar-style broadcast;
    /// `other_type` is that scalar's original type, or the original left type for a pair
    /// (unused by paired callers). `None` delegates mixed register kinds or other shapes.
    /// `LiftSide::Scalar` is only a structural fallback, not numeric/bool admission.
    fn register_lift_pairing(
        &mut self,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<(RegisterOperand, Option<RegisterOperand>, TypeId)> {
        let (left, right) = (self.register_operand(lhs_ty), self.register_operand(rhs_ty));
        match (left, right) {
            (Some(left), Some(right)) if left.kind == right.kind => {
                Some((left, Some(right), lhs_ty))
            }
            (Some(register), None) if matches!(self.lift_side(rhs_ty), LiftSide::Scalar(_)) => {
                Some((register, None, rhs_ty))
            }
            (None, Some(register)) if matches!(self.lift_side(lhs_ty), LiftSide::Scalar(_)) => {
                Some((register, None, lhs_ty))
            }
            _ => None,
        }
    }

    /// Lift `< > ≼ ≽ ≅ ≇` over a register/scalar or same-kind register pair.
    ///
    /// Call after operand checking and only for those operators. Strictly constrain peer
    /// extents and admit numeric, non-decimal register elements before invoking the
    /// scalar ordering/value-equality rule in source order. The result is a boolean
    /// register of the same kind/extent. `None` delegates an unpaired carrier; admission,
    /// shape, or new scalar-comparison diagnostics return `Some(error_type)`. Inference
    /// may be bound even when the operation is rejected.
    pub(super) fn check_register_lift_compare(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let span = lhs.span;
        let (register, peer, other_ty) = self.register_lift_pairing(lhs_ty, rhs_ty)?;
        let is_equality = matches!(
            op,
            HirBinOp::ApproxEq | HirBinOp::ApproxNotEq | HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq
        );
        if is_equality && peer.is_none() {
            return self.check_aggregate_equality(lhs, rhs, lhs_ty, rhs_ty);
        }
        // Keep source operand order for the element rule so a mismatch
        // diagnostic names the operands as the author wrote them.
        let register_first = self.register_operand(lhs_ty).is_some();
        if !self.register_element_admitted(&register, span) {
            return Some(self.error_type);
        }
        let other_elem = if let Some(peer) = &peer {
            if !self.register_element_admitted(peer, span) {
                return Some(self.error_type);
            }
            let before = self.errors.len();
            self.constrain_index_equal(register.extent, peer.extent, span);
            if self.errors.len() != before {
                return Some(self.error_type);
            }
            peer.elem
        } else {
            if self.is_error(other_ty) {
                return Some(self.error_type);
            }
            let resolved = self.resolve_inferred_type(other_ty);
            if !self.is_infer(resolved) && self.numeric_shape(resolved).is_none() {
                self.invalid_operand_types(NUMERIC_OPERANDS_REQUIRED, span);
                return Some(self.error_type);
            }
            other_ty
        };
        let (l_elem, r_elem) = if register_first {
            (register.elem, other_elem)
        } else {
            (other_elem, register.elem)
        };
        let before = self.errors.len();
        match op {
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
                self.numeric_ordering_bin(l_elem, r_elem, span);
            }
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyEq
            | HirBinOp::FuzzyNotEq => {
                self.numeric_value_equality_types(l_elem, r_elem, span);
            }
            _ => return None,
        }
        if self.errors.len() != before {
            return Some(self.error_type);
        }
        let bivalens = self.bool_type();
        if is_equality {
            Some(bivalens)
        } else {
            Some(self.register_result(&register, bivalens))
        }
    }

    /// `non` over a bool register, retaining kind and extent.
    /// `None` means no register; a non-bool element reports at the operand and returns
    /// `Some(error_type)`. This does not infer an unknown element as boolean.
    pub(super) fn check_register_lift_not(
        &mut self,
        operand: &HirExpression,
        operand_ty: TypeId,
    ) -> Option<TypeId> {
        let register = self.register_operand(operand_ty)?;
        if !self.is_bool(register.elem) {
            self.invalid_operand_types(BOOLEAN_OPERAND_REQUIRED, operand.span);
            return Some(self.error_type);
        }
        let bivalens = self.bool_type();
        Some(self.register_result(&register, bivalens))
    }

    /// Type elementwise `et`/`aut` for checked register/scalar or register/register pairs.
    ///
    /// Register elements must already be boolean; a scalar hole can bind to boolean.
    /// Paired registers need equal extents. `None` delegates an unpaired carrier; concrete
    /// boolean/shape refusals yield `Some(error_type)` with a diagnostic. A scalar
    /// unification diagnostic can coexist with a retained boolean register result.
    /// This helper does not introduce scalar short-circuit control flow.
    pub(super) fn check_register_lift_logic(
        &mut self,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let span = lhs.span;
        let (register, peer, other_ty) = self.register_lift_pairing(lhs_ty, rhs_ty)?;
        let bivalens = self.bool_type();
        if !self.is_bool(register.elem) {
            self.invalid_operand_types(BOOLEAN_OPERANDS_REQUIRED, span);
            return Some(self.error_type);
        }
        if let Some(peer) = &peer {
            if !self.is_bool(peer.elem) {
                self.invalid_operand_types(BOOLEAN_OPERANDS_REQUIRED, span);
                return Some(self.error_type);
            }
            let before = self.errors.len();
            self.constrain_index_equal(register.extent, peer.extent, span);
            if self.errors.len() != before {
                return Some(self.error_type);
            }
        } else {
            let resolved = self.resolve_inferred_type(other_ty);
            if self.is_infer(resolved) {
                self.unify_assign_issue(other_ty, bivalens, span, BOOLEAN_OPERANDS_REQUIRED);
            } else if !self.is_bool(other_ty) {
                self.invalid_operand_types(BOOLEAN_OPERANDS_REQUIRED, span);
                return Some(self.error_type);
            }
        }
        Some(self.register_result(&register, bivalens))
    }

    /// Whether `ty` has a tensor/vector/matrix frame eligible for select checking.
    ///
    /// This does not require boolean elements; `check_tensor_select` enforces that later.
    /// Sparse tensors and lists are excluded. A boolean list is diagnosed as a non-scalar
    /// truth value rather than being routed into select checking.
    pub(in crate::passes::typecheck) fn is_aggregate_mask_type(&mut self, ty: TypeId) -> bool {
        self.aggregate_operand(ty).is_some_and(|aggregate| {
            !matches!(aggregate.kind, AggregateKind::Sparsa | AggregateKind::List)
        })
    }

    /// Append the non-scalar-truth-value diagnostic for a recognized boolean aggregate.
    /// A non-aggregate or non-boolean element instead uses `condition_must_be_bivalens`.
    /// Uses the caller's span and a kind argument for the reduction-oriented diagnostic;
    /// does not insert a reduction, coerce the value, or restrict checking to select masks.
    pub(in crate::passes::typecheck) fn report_mask_not_truth_value(
        &mut self,
        ty: TypeId,
        span: radix_lexer::Span,
    ) {
        let Some(aggregate) = self.aggregate_operand(ty) else {
            self.invalid_operand_types("condition_must_be_bivalens", span);
            return;
        };
        if !self.is_bool(aggregate.elem) {
            self.invalid_operand_types("condition_must_be_bivalens", span);
            return;
        }
        self.invalid_operand_types_with_args(
            ISSUE_AGGREGATE_MASK_NOT_TRUTH_VALUE,
            span,
            &[("kind", aggregate.kind.name().to_owned())],
        );
    }
}
