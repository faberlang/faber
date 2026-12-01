//! List whole-value equality lowering (#5694).

use super::super::*;

impl FunctionBuilder<'_> {
    pub(super) fn lower_list_whole_approx_eq(
        &mut self,
        (lhs, l_elem): (&HirExpression, TypeId),
        (rhs, r_elem): (&HirExpression, TypeId),
        bool_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let l_val = self.lower_expr_value(lhs)?;
        let r_val = self.lower_expr_value(rhs)?;
        self.lower_list_items_eq(false, (l_val, l_elem), (r_val, r_elem), bool_ty, span)
    }

    pub(super) fn lower_list_items_eq(
        &mut self,
        is_fuzzy: bool,
        (l_val, l_elem): (MirOperand, TypeId),
        (r_val, r_elem): (MirOperand, TypeId),
        bool_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let len_l = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![l_val.clone()],
            int_ty,
            span,
        );
        let len_r = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![r_val.clone()],
            int_ty,
            span,
        );
        let lens_eq = self.binary_temp(MirBinOp::Eq, len_l.clone(), len_r, bool_ty, span);

        let result = MirPlace::temp(self.push_temp(bool_ty, span));
        self.assign(result.clone(), MirOperand::Constant(MirConstant::Bool(false)), bool_ty, span);
        let loop_entry = self.fresh_block(span);
        let exit_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: lens_eq, then_block: loop_entry, else_block: exit_block },
            span,
        );

        self.switch_to(loop_entry);
        self.assign(result.clone(), MirOperand::Constant(MirConstant::Bool(true)), bool_ty, span);
        let idx = MirPlace::temp(self.push_temp(int_ty, span));
        self.assign(idx.clone(), MirOperand::Constant(MirConstant::Int(0)), int_ty, span);
        let header = self.fresh_block(span);
        let body = self.fresh_block(span);
        let next_iter = self.fresh_block(span);
        let mismatch = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(header), span);

        self.switch_to(header);
        let cond = self.binary_temp(MirBinOp::Lt, MirOperand::Place(idx.clone()), len_l, bool_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: cond, then_block: body, else_block: exit_block },
            span,
        );

        self.switch_to(body);
        let l_item = self.read_list_item(l_val, l_elem, MirOperand::Place(idx.clone()), span)?;
        let r_item = self.read_list_item(r_val, r_elem, MirOperand::Place(idx.clone()), span)?;
        let elem_eq = self.lower_scalar_value_eq(is_fuzzy, (l_item, l_elem), (r_item, r_elem), bool_ty, span)?;
        self.terminate_current(
            MirTerminatorKind::Branch { condition: elem_eq, then_block: next_iter, else_block: mismatch },
            span,
        );

        self.switch_to(mismatch);
        self.assign(result.clone(), MirOperand::Constant(MirConstant::Bool(false)), bool_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(exit_block), span);

        self.switch_to(next_iter);
        let inc = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(idx.clone()),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(idx, inc, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(header), span);

        self.switch_to(exit_block);
        Some(MirOperand::Place(result))
    }

    pub(super) fn read_list_item(
        &mut self,
        list: MirOperand,
        elem_ty: TypeId,
        index: MirOperand,
        span: Span,
    ) -> Option<MirOperand> {
        let opt_ty = self
            .types
            .find_equal(&Type::Option(elem_ty))
            .map(MirType::semantic)?;
        let opt_val = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Index),
            vec![list, index],
            opt_ty,
            span,
        );
        Some(self.assign_temp(
            MirValueKind::Option(MirOptionOp::Unwrap { value: opt_val, mode: MirOptionUnwrapMode::Assume }),
            MirType::semantic(elem_ty),
            span,
        ))
    }
}
