//! Tensor whole-value equality lowering (static-rank & dynamic-rank odometer, zero mask allocation) (#5694).

use super::super::*;

impl FunctionBuilder<'_> {
    pub(super) fn lower_tensor_whole_approx_eq(
        &mut self,
        is_fuzzy: bool,
        (lhs, l_elem, l_shape): (&HirExpression, TypeId, IndexId),
        (rhs, r_elem): (&HirExpression, TypeId),
        bool_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let l_val = self.lower_expr_value(lhs)?;
        let r_val = self.lower_expr_value(rhs)?;
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let int_list_ty = self
            .types
            .find_array(int_ty.semantic_id())
            .map(MirType::semantic)?;

        let l_shape_list = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorShape),
            vec![l_val.clone()],
            int_list_ty,
            span,
        );
        let r_shape_list = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorShape),
            vec![r_val.clone()],
            int_list_ty,
            span,
        );
        let shapes_eq = self.binary_temp(MirBinOp::Eq, l_shape_list.clone(), r_shape_list, bool_ty, span);

        let result = MirPlace::temp(self.push_temp(bool_ty, span));
        self.assign(result.clone(), MirOperand::Constant(MirConstant::Bool(false)), bool_ty, span);
        let body_start = self.fresh_block(span);
        let exit_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: shapes_eq, then_block: body_start, else_block: exit_block },
            span,
        );

        self.switch_to(body_start);
        self.assign(result.clone(), MirOperand::Constant(MirConstant::Bool(true)), bool_ty, span);

        let rank = match self.types.get_index(l_shape) {
            IndexExpr::Tuple(items) => Some(items.len()),
            _ => None,
        };
        if let Some(rank) = rank
            && rank > 0
        {
            self.lower_static_rank_tensor_eq(
                is_fuzzy,
                (l_val, l_elem),
                (r_val, r_elem),
                l_shape_list,
                rank,
                int_ty,
                int_list_ty,
                bool_ty,
                &result,
                exit_block,
                span,
            )?;
        } else {
            self.lower_dynamic_rank_tensor_eq(
                is_fuzzy,
                (l_val, l_elem),
                (r_val, r_elem),
                l_shape_list,
                int_ty,
                int_list_ty,
                bool_ty,
                &result,
                exit_block,
                span,
            )?;
        }

        self.switch_to(exit_block);
        Some(MirOperand::Place(result))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_static_rank_tensor_eq(
        &mut self,
        is_fuzzy: bool,
        (l_val, l_elem): (MirOperand, TypeId),
        (r_val, r_elem): (MirOperand, TypeId),
        l_shape_list: MirOperand,
        rank: usize,
        int_ty: MirType,
        int_list_ty: MirType,
        bool_ty: MirType,
        result: &MirPlace,
        exit_block: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let mut bounds = Vec::with_capacity(rank);
        for axis in 0..rank {
            let bound = self.read_list_item(
                l_shape_list.clone(),
                int_ty.semantic_id(),
                MirOperand::Constant(MirConstant::Int(i64::try_from(axis).ok()?)),
                span,
            )?;
            bounds.push(bound);
        }
        let mut idxs = Vec::with_capacity(rank);
        let mut headers = Vec::with_capacity(rank);
        let mut steps = Vec::with_capacity(rank);
        for _ in 0..rank {
            let idx = MirPlace::temp(self.push_temp(int_ty, span));
            self.assign(idx.clone(), MirOperand::Constant(MirConstant::Int(0)), int_ty, span);
            idxs.push(idx);
            headers.push(self.fresh_block(span));
            steps.push(self.fresh_block(span));
        }
        let inner_body = self.fresh_block(span);
        let mismatch = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(headers[0]), span);

        for axis in 0..rank {
            self.switch_to(headers[axis]);
            let cond = self.binary_temp(
                MirBinOp::Lt,
                MirOperand::Place(idxs[axis].clone()),
                bounds[axis].clone(),
                bool_ty,
                span,
            );
            let next_level = if axis + 1 < rank { headers[axis + 1] } else { inner_body };
            let done_level = if axis == 0 { exit_block } else { steps[axis - 1] };
            self.terminate_current(
                MirTerminatorKind::Branch { condition: cond, then_block: next_level, else_block: done_level },
                span,
            );
        }

        self.switch_to(inner_body);
        let coord_items: Vec<MirAggregateItem> = idxs
            .iter()
            .map(|p| MirAggregateItem::Operand(MirOperand::Place(p.clone())))
            .collect();
        let coords = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(coord_items),
            int_list_ty,
            span,
        );
        let l_opt = self.read_tensor_cell(l_val, l_elem, coords.clone(), span)?;
        let r_opt = self.read_tensor_cell(r_val, r_elem, coords, span)?;
        let elem_eq = self.lower_scalar_value_eq(is_fuzzy, (l_opt, l_elem), (r_opt, r_elem), bool_ty, span)?;
        self.terminate_current(
            MirTerminatorKind::Branch { condition: elem_eq, then_block: steps[rank - 1], else_block: mismatch },
            span,
        );

        self.switch_to(mismatch);
        self.assign(result.clone(), MirOperand::Constant(MirConstant::Bool(false)), bool_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(exit_block), span);

        for axis in (0..rank).rev() {
            self.switch_to(steps[axis]);
            if axis + 1 < rank {
                self.assign(idxs[axis + 1].clone(), MirOperand::Constant(MirConstant::Int(0)), int_ty, span);
            }
            let inc = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(idxs[axis].clone()),
                MirOperand::Constant(MirConstant::Int(1)),
                int_ty,
                span,
            );
            self.assign(idxs[axis].clone(), inc, int_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(headers[axis]), span);
        }
        Some(())
    }

    /// Iterate a 0-rank or dynamic-rank tensor with an in-place odometer over one
    /// rank-sized coordinate buffer (`MirCollectionOp::TensorGet` takes `list<int>`),
    /// avoiding any O(N) tensor/mask allocation.
    #[allow(clippy::too_many_arguments)]
    fn lower_dynamic_rank_tensor_eq(
        &mut self,
        is_fuzzy: bool,
        (l_val, l_elem): (MirOperand, TypeId),
        (r_val, r_elem): (MirOperand, TypeId),
        l_shape_list: MirOperand,
        int_ty: MirType,
        int_list_ty: MirType,
        bool_ty: MirType,
        result: &MirPlace,
        exit_block: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let void_ty = MirType::semantic(self.types.primitive(Primitive::Void));
        let rank_val = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![l_shape_list.clone()],
            int_ty,
            span,
        );
        let coords = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(Vec::new()),
            int_list_ty,
            span,
        );
        let init_idx = MirPlace::temp(self.push_temp(int_ty, span));
        self.assign(init_idx.clone(), MirOperand::Constant(MirConstant::Int(0)), int_ty, span);
        let init_hdr = self.fresh_block(span);
        let init_body = self.fresh_block(span);
        let loop_start = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(init_hdr), span);

        self.switch_to(init_hdr);
        let init_cond = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(init_idx.clone()),
            rank_val.clone(),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: init_cond, then_block: init_body, else_block: loop_start },
            span,
        );

        self.switch_to(init_body);
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![coords.clone(), MirOperand::Constant(MirConstant::Int(0))],
            void_ty,
            span,
        );
        let init_inc = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(init_idx.clone()),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(init_idx, init_inc, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(init_hdr), span);

        // Guard empty dimensions before reading any cell; if rank == 0, still read the single scalar cell.
        self.switch_to(loop_start);
        let elem_body = self.fresh_block(span);
        let mismatch = self.fresh_block(span);
        let odom_init = self.fresh_block(span);
        let odom_hdr = self.fresh_block(span);
        let odom_step = self.fresh_block(span);
        let odom_carry = self.fresh_block(span);
        let empty_chk_idx = MirPlace::temp(self.push_temp(int_ty, span));
        self.assign(empty_chk_idx.clone(), MirOperand::Constant(MirConstant::Int(0)), int_ty, span);
        let empty_hdr = self.fresh_block(span);
        let empty_body = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(empty_hdr), span);

        self.switch_to(empty_hdr);
        let empty_cond = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(empty_chk_idx.clone()),
            rank_val.clone(),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: empty_cond, then_block: empty_body, else_block: elem_body },
            span,
        );

        self.switch_to(empty_body);
        let dim = self.read_list_item(
            l_shape_list.clone(),
            int_ty.semantic_id(),
            MirOperand::Place(empty_chk_idx.clone()),
            span,
        )?;
        let dim_pos = self.binary_temp(MirBinOp::Gt, dim, MirOperand::Constant(MirConstant::Int(0)), bool_ty, span);
        let empty_next = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: dim_pos, then_block: empty_next, else_block: exit_block },
            span,
        );
        self.switch_to(empty_next);
        let empty_inc = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(empty_chk_idx.clone()),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(empty_chk_idx, empty_inc, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(empty_hdr), span);

        self.switch_to(elem_body);
        let l_opt = self.read_tensor_cell(l_val, l_elem, coords.clone(), span)?;
        let r_opt = self.read_tensor_cell(r_val, r_elem, coords.clone(), span)?;
        let elem_eq = self.lower_scalar_value_eq(is_fuzzy, (l_opt, l_elem), (r_opt, r_elem), bool_ty, span)?;
        self.terminate_current(
            MirTerminatorKind::Branch { condition: elem_eq, then_block: odom_init, else_block: mismatch },
            span,
        );

        self.switch_to(mismatch);
        self.assign(result.clone(), MirOperand::Constant(MirConstant::Bool(false)), bool_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(exit_block), span);

        self.switch_to(odom_init);
        let axis = MirPlace::temp(self.push_temp(int_ty, span));
        let last_axis =
            self.binary_temp(MirBinOp::Sub, rank_val, MirOperand::Constant(MirConstant::Int(1)), int_ty, span);
        self.assign(axis.clone(), last_axis, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(odom_hdr), span);

        self.switch_to(odom_hdr);
        let has_axis = self.binary_temp(
            MirBinOp::GtEq,
            MirOperand::Place(axis.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: has_axis, then_block: odom_step, else_block: exit_block },
            span,
        );

        self.switch_to(odom_step);
        let cur = self.read_list_item(coords.clone(), int_ty.semantic_id(), MirOperand::Place(axis.clone()), span)?;
        let next_coord = self.binary_temp(MirBinOp::Add, cur, MirOperand::Constant(MirConstant::Int(1)), int_ty, span);
        let bound = self.read_list_item(l_shape_list, int_ty.semantic_id(), MirOperand::Place(axis.clone()), span)?;
        let in_bound = self.binary_temp(MirBinOp::Lt, next_coord.clone(), bound, bool_ty, span);
        let odom_store = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: in_bound, then_block: odom_store, else_block: odom_carry },
            span,
        );

        self.switch_to(odom_store);
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Put),
            vec![coords.clone(), MirOperand::Place(axis.clone()), next_coord],
            void_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(elem_body), span);

        self.switch_to(odom_carry);
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Put),
            vec![
                coords,
                MirOperand::Place(axis.clone()),
                MirOperand::Constant(MirConstant::Int(0)),
            ],
            void_ty,
            span,
        );
        let prev_axis = self.binary_temp(
            MirBinOp::Sub,
            MirOperand::Place(axis.clone()),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(axis, prev_axis, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(odom_hdr), span);
        Some(())
    }

    fn read_tensor_cell(
        &mut self,
        tensor: MirOperand,
        elem_ty: TypeId,
        coords: MirOperand,
        span: Span,
    ) -> Option<MirOperand> {
        let opt_ty = self
            .types
            .find_equal(&Type::Option(elem_ty))
            .map(MirType::semantic)?;
        let opt_val = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![tensor, coords],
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
