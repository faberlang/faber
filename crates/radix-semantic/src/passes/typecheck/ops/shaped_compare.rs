//! Fused whole-aggregate ordered comparisons (`⊏`, `⊑`, `⊐`, `⊒` and `below`,
//! `beloweq`, `above`, `aboveeq`) over numeric `tensor`, `vector`, and `matrix`.
//!
//! Both syntactic forms share one admission rule and lower into the single
//! `HirExpressionKind::ShapedCompare` node returning scalar `bool` without
//! materializing an intermediate boolean mask buffer.
//!
//! Operands must be either:
//! - two shaped aggregates of the same family (`tensor`, `vector`, or `matrix`)
//!   with equal shapes and identical numeric element types, or
//! - one numeric shaped aggregate and one scalar matching its element type
//!   (both directions for glyphs; receiver-shaped + scalar argument for methods).
//!
//! Non-shaped operands (sets, ranges, lists, strings, scalar pairs), cross-family
//! pairs, non-numeric elements, shape mismatches, and element-type mismatches all
//! report structured `SEM011` diagnostics carrying `op`.

use super::is_numeric_literal;
use crate::passes::typecheck::TypeChecker;
use crate::{IndexConstraint, IndexId, Primitive, Type, TypeId};
use radix_hir::{HirCallArg, HirExpression};
use radix_lexer::Span;
use radix_types::shaped_compare::{
    ShapedCompare, ShapedCompareBroadcast, ShapedCompareOp, ShapedCompareOperands,
    ShapedCompareType, ShapedFamily,
};

/// Neither operand is a shaped aggregate (`tensor`, `vector`, or `matrix`).
pub(in crate::passes::typecheck) const ISSUE_SHAPED_COMPARE_REQUIRES_SHAPED: &str =
    "shaped_compare_requires_shaped";
/// Operands come from incompatible aggregate families (for example `tensor` vs `vector` or `list`).
pub(in crate::passes::typecheck) const ISSUE_SHAPED_COMPARE_FAMILY_MISMATCH: &str =
    "shaped_compare_family_mismatch";
/// Shaped operand element type or broadcast scalar is not an admitted numeric type.
pub(in crate::passes::typecheck) const ISSUE_SHAPED_COMPARE_NUMERIC_ELEMENT_REQUIRED: &str =
    "shaped_compare_numeric_element_required";
/// Same-family shaped operands do not have equal shapes.
pub(in crate::passes::typecheck) const ISSUE_SHAPED_COMPARE_SHAPE_MISMATCH: &str =
    "shaped_compare_shape_mismatch";
/// Numeric operand element types (or shaped element vs broadcast scalar) do not match.
pub(in crate::passes::typecheck) const ISSUE_SHAPED_COMPARE_ELEMENT_TYPE_MISMATCH: &str =
    "shaped_compare_element_type_mismatch";

/// Prepared `HirExpressionKind::ShapedCompare` payload for rewriting a checked
/// `.below` / `.beloweq` / `.above` / `.aboveeq` method call in place.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShapedCompareRewrite {
    pub(crate) op: ShapedCompareOp,
    pub(crate) ty: ShapedCompareType,
    pub(crate) broadcast: ShapedCompareBroadcast,
}

/// Canonical glyph spelling for a shaped-comparison predicate.
#[must_use]
pub(crate) const fn shaped_compare_glyph(op: ShapedCompareOp) -> &'static str {
    match op {
        ShapedCompareOp::Below => "⊏",
        ShapedCompareOp::BelowEq => "⊑",
        ShapedCompareOp::Above => "⊐",
        ShapedCompareOp::AboveEq => "⊒",
    }
}

/// Structural classification of one shaped-comparison operand.
enum ShapedCompareSide {
    Shaped {
        family: ShapedFamily,
        elem: TypeId,
        shape: IndexId,
    },
    NonShapedAggregate,
    Scalar(TypeId),
}

impl TypeChecker<'_> {
    /// Typecheck a `HirExpressionKind::ShapedCompare` node (glyph form `a ⊏ b`
    /// or a re-checked normalized node) and write its resolved metadata and
    /// broadcast classification back in place.
    pub(in crate::passes::typecheck) fn check_shaped_compare_expr(
        &mut self,
        compare: &mut ShapedCompare<Box<HirExpression>>,
        span: Span,
    ) -> TypeId {
        let op = compare.op;
        let op_label = shaped_compare_glyph(op);
        let (lhs_ty, rhs_ty) = {
            let (left, right) = compare.operands.both_mut();
            self.check_shaped_compare_operand_pair(left, right)
        };
        let Some(plan) = self.validate_shaped_compare_pair(op, op_label, lhs_ty, rhs_ty, span)
        else {
            return self.error_type;
        };
        compare.ty = plan.ty;
        if compare.broadcast() != plan.broadcast {
            let dummy = Box::new(HirExpression {
                id: radix_hir::HirId(0),
                kind: radix_hir::HirExpressionKind::Error,
                span,
                ty: None,
            });
            let dummy_right = Box::new(HirExpression {
                id: radix_hir::HirId(0),
                kind: radix_hir::HirExpressionKind::Error,
                span,
                ty: None,
            });
            let (left, right) = std::mem::replace(
                &mut compare.operands,
                ShapedCompareOperands::Shapes {
                    left: dummy,
                    right: dummy_right,
                },
            )
            .into_pair();
            compare.operands = match plan.broadcast {
                ShapedCompareBroadcast::Shapes => ShapedCompareOperands::Shapes { left, right },
                ShapedCompareBroadcast::ShapeScalar => {
                    ShapedCompareOperands::ShapeScalar { left, right }
                }
                ShapedCompareBroadcast::ScalarShape => {
                    ShapedCompareOperands::ScalarShape { left, right }
                }
            };
        }
        self.bool_type()
    }

    /// Typecheck `.below(x)` / `.beloweq(x)` / `.above(x)` / `.aboveeq(x)` on a
    /// `tensor`, `vector`, or `matrix` receiver. On success, stages the in-place
    /// rewrite to `HirExpressionKind::ShapedCompare` on `expr_handoff`.
    pub(in crate::passes::typecheck) fn check_shaped_compare_method(
        &mut self,
        op: ShapedCompareOp,
        receiver_ty: TypeId,
        args: &mut [HirCallArg],
        span: Span,
    ) -> TypeId {
        let [arg] = args else {
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        };
        let rhs_ty = self
            .check_literal_beside_aggregate(&mut arg.expr, receiver_ty)
            .unwrap_or_else(|| self.check_expr(&mut arg.expr));
        let Some(plan) =
            self.validate_shaped_compare_pair(op, op.name(), receiver_ty, rhs_ty, span)
        else {
            return self.error_type;
        };
        self.expr_handoff.pending_shaped_compare = Some(plan);
        self.bool_type()
    }

    /// Typecheck the two operands of a glyph shaped comparison, propagating the
    /// shaped peer's element type to a written numeric literal on either side.
    fn check_shaped_compare_operand_pair(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> (TypeId, TypeId) {
        if is_numeric_literal(lhs) && !is_numeric_literal(rhs) {
            let rhs_ty = self.check_expr(rhs);
            let lhs_ty = self
                .check_literal_beside_aggregate(lhs, rhs_ty)
                .unwrap_or_else(|| self.check_expr(lhs));
            (lhs_ty, rhs_ty)
        } else {
            let lhs_ty = self.check_expr(lhs);
            let rhs_ty = self
                .check_literal_beside_aggregate(rhs, lhs_ty)
                .unwrap_or_else(|| self.check_expr(rhs));
            let lhs_ty = self
                .check_literal_beside_aggregate(lhs, rhs_ty)
                .unwrap_or(lhs_ty);
            (lhs_ty, rhs_ty)
        }
    }

    /// Validate a checked operand pair against the ruled square-comparison law.
    fn validate_shaped_compare_pair(
        &mut self,
        op: ShapedCompareOp,
        op_label: &'static str,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: Span,
    ) -> Option<ShapedCompareRewrite> {
        if self.is_error(lhs_ty) || self.is_error(rhs_ty) {
            return None;
        }
        let left_side = self.classify_shaped_compare_side(lhs_ty);
        let right_side = self.classify_shaped_compare_side(rhs_ty);
        match (left_side, right_side) {
            (
                ShapedCompareSide::Shaped {
                    family: left_family,
                    elem: left_elem,
                    shape: left_shape,
                },
                ShapedCompareSide::Shaped {
                    family: right_family,
                    elem: right_elem,
                    shape: right_shape,
                },
            ) => self.validate_shaped_compare_shapes(
                op,
                op_label,
                (left_family, left_elem, left_shape),
                (right_family, right_elem, right_shape),
                span,
            ),
            (
                ShapedCompareSide::Shaped {
                    family,
                    elem,
                    shape,
                },
                ShapedCompareSide::Scalar(scalar_ty),
            ) => self.validate_shaped_compare_scalar_broadcast(
                op,
                op_label,
                (family, elem, shape),
                scalar_ty,
                ShapedCompareBroadcast::ShapeScalar,
                span,
            ),
            (
                ShapedCompareSide::Scalar(scalar_ty),
                ShapedCompareSide::Shaped {
                    family,
                    elem,
                    shape,
                },
            ) => self.validate_shaped_compare_scalar_broadcast(
                op,
                op_label,
                (family, elem, shape),
                scalar_ty,
                ShapedCompareBroadcast::ScalarShape,
                span,
            ),
            (ShapedCompareSide::Shaped { .. }, ShapedCompareSide::NonShapedAggregate)
            | (ShapedCompareSide::NonShapedAggregate, ShapedCompareSide::Shaped { .. }) => {
                self.shaped_compare_error(op_label, ISSUE_SHAPED_COMPARE_FAMILY_MISMATCH, span);
                None
            }
            (
                ShapedCompareSide::NonShapedAggregate | ShapedCompareSide::Scalar(_),
                ShapedCompareSide::NonShapedAggregate | ShapedCompareSide::Scalar(_),
            ) => {
                self.shaped_compare_error(op_label, ISSUE_SHAPED_COMPARE_REQUIRES_SHAPED, span);
                None
            }
        }
    }

    fn validate_shaped_compare_shapes(
        &mut self,
        op: ShapedCompareOp,
        op_label: &'static str,
        left: (ShapedFamily, TypeId, IndexId),
        right: (ShapedFamily, TypeId, IndexId),
        span: Span,
    ) -> Option<ShapedCompareRewrite> {
        let (left_family, left_elem, left_shape) = left;
        let (right_family, right_elem, right_shape) = right;
        if left_family != right_family {
            self.shaped_compare_error(op_label, ISSUE_SHAPED_COMPARE_FAMILY_MISMATCH, span);
            return None;
        }
        let left_elem = self.peel_shaped_compare_element(left_elem);
        let right_elem = self.peel_shaped_compare_element(right_elem);
        if self.is_error(left_elem) || self.is_error(right_elem) {
            return None;
        }
        let (left_elem, right_elem) = self.unify_inferred_element_pair(left_elem, right_elem, span);
        if !self.is_shaped_compare_numeric_element(left_elem)
            || !self.is_shaped_compare_numeric_element(right_elem)
        {
            self.shaped_compare_error(
                op_label,
                ISSUE_SHAPED_COMPARE_NUMERIC_ELEMENT_REQUIRED,
                span,
            );
            return None;
        }
        if !self.types.equals(left_elem, right_elem) {
            self.shaped_compare_error(op_label, ISSUE_SHAPED_COMPARE_ELEMENT_TYPE_MISMATCH, span);
            return None;
        }
        if !self.solve_index_constraints(&[IndexConstraint::Equal(left_shape, right_shape)]) {
            self.shaped_compare_error(op_label, ISSUE_SHAPED_COMPARE_SHAPE_MISMATCH, span);
            return None;
        }
        Some(ShapedCompareRewrite {
            op,
            ty: ShapedCompareType {
                family: left_family,
                element: left_elem,
                shape: left_shape,
            },
            broadcast: ShapedCompareBroadcast::Shapes,
        })
    }

    fn validate_shaped_compare_scalar_broadcast(
        &mut self,
        op: ShapedCompareOp,
        op_label: &'static str,
        shaped: (ShapedFamily, TypeId, IndexId),
        scalar_ty: TypeId,
        broadcast: ShapedCompareBroadcast,
        span: Span,
    ) -> Option<ShapedCompareRewrite> {
        let (family, elem, shape) = shaped;
        let elem = self.peel_shaped_compare_element(elem);
        let scalar = self.peel_shaped_compare_element(scalar_ty);
        if self.is_error(elem) || self.is_error(scalar) {
            return None;
        }
        let (elem, scalar) = self.unify_inferred_element_pair(elem, scalar, span);
        if !self.is_shaped_compare_numeric_element(elem)
            || !self.is_shaped_compare_numeric_element(scalar)
        {
            self.shaped_compare_error(
                op_label,
                ISSUE_SHAPED_COMPARE_NUMERIC_ELEMENT_REQUIRED,
                span,
            );
            return None;
        }
        if !self.types.equals(elem, scalar) {
            self.shaped_compare_error(op_label, ISSUE_SHAPED_COMPARE_ELEMENT_TYPE_MISMATCH, span);
            return None;
        }
        Some(ShapedCompareRewrite {
            op,
            ty: ShapedCompareType {
                family,
                element: elem,
                shape,
            },
            broadcast,
        })
    }

    fn unify_inferred_element_pair(
        &mut self,
        left: TypeId,
        right: TypeId,
        span: Span,
    ) -> (TypeId, TypeId) {
        if self.is_infer(left) && !self.is_infer(right) {
            self.unify_assign_issue(
                left,
                right,
                span,
                ISSUE_SHAPED_COMPARE_ELEMENT_TYPE_MISMATCH,
            );
            return (self.peel_shaped_compare_element(left), right);
        }
        if self.is_infer(right) && !self.is_infer(left) {
            self.unify_assign_issue(
                right,
                left,
                span,
                ISSUE_SHAPED_COMPARE_ELEMENT_TYPE_MISMATCH,
            );
            return (left, self.peel_shaped_compare_element(right));
        }
        (left, right)
    }

    fn classify_shaped_compare_side(&mut self, ty: TypeId) -> ShapedCompareSide {
        let resolved = self.value_carrier_type(ty);
        let (_, payload) = self.types.peel_access_marker(resolved);
        match self.types.get(payload).clone() {
            Type::Tensor(elem, shape) => ShapedCompareSide::Shaped {
                family: ShapedFamily::Tensor,
                elem: self.resolve_inferred_type(elem),
                shape,
            },
            Type::Vector(elem, width) => ShapedCompareSide::Shaped {
                family: ShapedFamily::Vector,
                elem: self.resolve_inferred_type(elem),
                shape: width,
            },
            Type::Matrix(elem, shape) => ShapedCompareSide::Shaped {
                family: ShapedFamily::Matrix,
                elem: self.resolve_inferred_type(elem),
                shape,
            },
            Type::Array(..)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Set(_)
            | Type::Range(..)
            | Type::Map(..)
            | Type::Ledger(..)
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Sparse(..)
            | Type::Words { .. }
            | Type::Pages { .. }
            | Type::Tuple(_)
            | Type::Record(_)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Union(_)
            | Type::Func(_)
            | Type::Promise(_)
            | Type::PromiseFailable(..)
            | Type::Cursor(_)
            | Type::AsyncCursor(..) => ShapedCompareSide::NonShapedAggregate,
            _ => ShapedCompareSide::Scalar(payload),
        }
    }

    fn peel_shaped_compare_element(&mut self, ty: TypeId) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        let (_, mut id) = self.types.peel_access_marker(resolved);
        while let Type::Alias(_, target) = self.types.get(id) {
            id = self.resolve_inferred_type(*target);
            id = self.types.peel_access_marker(id).1;
        }
        id
    }

    /// Numeric element admission matching the MIR shaped-compare validator
    /// contract (fixed integers, binary floats, modular/saturating words, and
    /// generic numeric parameters; excludes `bool`, `string`, `d64`, `inf`,
    /// `complex`, and non-numeric types).
    fn is_shaped_compare_numeric_element(&self, ty: TypeId) -> bool {
        match self.types.get(ty) {
            Type::SizedNumeric(_, width) if width.is_unbounded() || width.is_decimal() => false,
            Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
            )
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_) => true,
            Type::Param(_) => self.is_float_param_type(ty) || self.is_integer_param_type(ty),
            _ => false,
        }
    }

    fn shaped_compare_error(&mut self, op_label: &'static str, issue: &'static str, span: Span) {
        self.invalid_operand_types_with_args(issue, span, &[("op", op_label.to_owned())]);
    }
}

#[cfg(test)]
#[path = "shaped_compare_test.rs"]
mod shaped_compare_tests;
