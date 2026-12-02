//! Fused `all`-reduction MIR lowering for aggregate `≅` / `≇` and `≈` / `≉` (#5694).
//!
//! Every equality operator returns one scalar `bool`. Same-type `tensor` `≅`/`≇`
//! continues to use `MirLiftOp::WholeEq`/`WholeNotEq`, and same-type non-decimal
//! `list` `≅`/`≇` uses `MirBinOp::Eq`/`NotEq`. Cross-type `tensor`/`list`, all
//! `vector`/`matrix` `≅`/`≇`, and all `tensor`/`vector`/`matrix` `≈`/`≉` lower
//! here with zero intermediate mask allocation.

mod list;
mod register;
mod scalar;
mod tensor;

use super::*;

impl FunctionBuilder<'_> {
    /// Returns `None` when this operator/operand pair is not an aggregate equality
    /// handled here; returns `Some(opt)` when it applies (`Some(None)` = lowering
    /// failure that must not fall back to scalar/fuzzy lowering).
    pub(super) fn lower_aggregate_value_equality(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<Option<MirOperand>> {
        let is_fuzzy = matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq);
        let negated = matches!(op, HirBinOp::ApproxNotEq | HirBinOp::FuzzyNotEq);
        let span = expr.span;
        let (lhs_ty, rhs_ty) = (lhs.ty?, rhs.ty?);
        let (l_norm, r_norm) = (self.normalized_type(lhs_ty).clone(), self.normalized_type(rhs_ty).clone());
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));

        let equal = match (l_norm, r_norm) {
            (Type::Vector(l_elem, l_w), Type::Vector(r_elem, _)) => {
                let IndexExpr::Literal(lanes) = self.types.get_index(l_w) else {
                    return Some(None);
                };
                let Ok(lanes) = u8::try_from(*lanes) else {
                    return Some(None);
                };
                self.lower_vector_whole_eq(
                    is_fuzzy,
                    (lhs, l_elem, MirType::semantic(lhs_ty)),
                    (rhs, r_elem, MirType::semantic(rhs_ty)),
                    lanes,
                    bool_ty,
                    span,
                )
            }
            (Type::Matrix(l_elem, l_shape), Type::Matrix(r_elem, _)) => {
                let Some((rows, cols)) = self.matrix_literal_dims(l_shape) else {
                    return Some(None);
                };
                self.lower_matrix_whole_eq(
                    is_fuzzy,
                    (lhs, l_elem, MirType::semantic(lhs_ty)),
                    (rhs, r_elem, MirType::semantic(rhs_ty)),
                    (rows, cols),
                    bool_ty,
                    span,
                )
            }
            (Type::Tensor(l_elem, l_shape), Type::Tensor(r_elem, _)) => {
                self.lower_tensor_whole_approx_eq(is_fuzzy, (lhs, l_elem, l_shape), (rhs, r_elem), bool_ty, span)
            }
            (
                Type::Array(l_elem) | Type::BoundedArray { element: l_elem, .. },
                Type::Array(r_elem) | Type::BoundedArray { element: r_elem, .. },
            ) if !is_fuzzy => {
                let same_non_dec = self.types.equals(l_elem, r_elem)
                    && !matches!(self.normalized_type(l_elem), Type::Primitive(Primitive::Decimal))
                    && !matches!(
                        self.normalized_type(l_elem),
                        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
                    )
                    && !self.is_cord_text_type(l_elem);
                if same_non_dec {
                    return None;
                }
                self.lower_list_whole_approx_eq((lhs, l_elem), (rhs, r_elem), bool_ty, span)
            }
            _ => return None,
        };

        let Some(equal) = equal else {
            return Some(None);
        };
        if negated {
            Some(Some(self.assign_temp(
                MirValueKind::Unary { op: MirUnOp::Not, operand: equal },
                bool_ty,
                span,
            )))
        } else {
            Some(Some(equal))
        }
    }

    pub(super) fn is_cord_text_type(&self, ty: TypeId) -> bool {
        matches!(
            self.normalized_type(ty),
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        )
    }

    fn matrix_literal_dims(&self, shape: IndexId) -> Option<(u8, u8)> {
        let IndexExpr::Tuple(items) = self.types.get_index(shape) else {
            return None;
        };
        let [r_id, c_id] = items.as_slice() else {
            return None;
        };
        let (IndexExpr::Literal(r), IndexExpr::Literal(c)) = (self.types.get_index(*r_id), self.types.get_index(*c_id))
        else {
            return None;
        };
        Some((u8::try_from(*r).ok()?, u8::try_from(*c).ok()?))
    }
}
