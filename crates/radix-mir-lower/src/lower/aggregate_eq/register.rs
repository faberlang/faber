//! Register (`vector` and `matrix`) whole-value equality lowering (#5694).

use super::super::*;

impl FunctionBuilder<'_> {
    pub(super) fn lower_vector_whole_eq(
        &mut self,
        is_fuzzy: bool,
        (lhs, l_elem, l_vec_ty): (&HirExpression, TypeId, MirType),
        (rhs, r_elem, r_vec_ty): (&HirExpression, TypeId, MirType),
        lanes: u8,
        bool_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let l_val = self.lower_expr_value(lhs)?;
        let r_val = self.lower_expr_value(rhs)?;
        let l_place = MirPlace::temp(self.push_temp(l_vec_ty, span));
        let r_place = MirPlace::temp(self.push_temp(r_vec_ty, span));
        self.assign(l_place.clone(), l_val, l_vec_ty, span);
        self.assign(r_place.clone(), r_val, r_vec_ty, span);

        let mut acc = MirOperand::Constant(MirConstant::Bool(true));
        for lane in 0..lanes {
            let mut lp = l_place.clone();
            lp.projections.push(MirProjection::VectorLane(lane));
            let mut rp = r_place.clone();
            rp.projections.push(MirProjection::VectorLane(lane));
            let eq = self.lower_scalar_value_eq(
                is_fuzzy,
                (MirOperand::Place(lp), l_elem),
                (MirOperand::Place(rp), r_elem),
                bool_ty,
                span,
            )?;
            acc = if lane == 0 {
                eq
            } else {
                self.binary_temp(MirBinOp::And, acc, eq, bool_ty, span)
            };
        }
        Some(acc)
    }

    pub(super) fn lower_matrix_whole_eq(
        &mut self,
        is_fuzzy: bool,
        (lhs, l_elem, l_mat_ty): (&HirExpression, TypeId, MirType),
        (rhs, r_elem, r_mat_ty): (&HirExpression, TypeId, MirType),
        (rows, cols): (u8, u8),
        bool_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let l_val = self.lower_expr_value(lhs)?;
        let r_val = self.lower_expr_value(rhs)?;
        let l_place = MirPlace::temp(self.push_temp(l_mat_ty, span));
        let r_place = MirPlace::temp(self.push_temp(r_mat_ty, span));
        self.assign(l_place.clone(), l_val, l_mat_ty, span);
        self.assign(r_place.clone(), r_val, r_mat_ty, span);

        let mut acc = MirOperand::Constant(MirConstant::Bool(true));
        let mut first = true;
        for row in 0..rows {
            for col in 0..cols {
                let mut lp = l_place.clone();
                lp.projections
                    .push(MirProjection::MatrixCell { row, column: col });
                let mut rp = r_place.clone();
                rp.projections
                    .push(MirProjection::MatrixCell { row, column: col });
                let eq = self.lower_scalar_value_eq(
                    is_fuzzy,
                    (MirOperand::Place(lp), l_elem),
                    (MirOperand::Place(rp), r_elem),
                    bool_ty,
                    span,
                )?;
                acc = if first {
                    first = false;
                    eq
                } else {
                    self.binary_temp(MirBinOp::And, acc, eq, bool_ty, span)
                };
            }
        }
        Some(acc)
    }
}
