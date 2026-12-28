//! Fuse an adjacent, single-use FP64 tensor read, add, and write.

use cranelift_codegen::ir::{DataFlowGraph, InstructionData, Opcode, ValueDef};

use super::{
    Decline, FunctionLower, InstBuilder, Lowered, MirBinOp, MirCollectionOp, MirConstant,
    MirIntrinsic, MirOperand, MirPlace, MirPlaceBase, MirStatement, MirStatementKind, MirType,
    MirValueKind, Rep, Value, abi, dense_kind_code, fast_store::TempUses,
};

impl FunctionLower<'_, '_> {
    pub(super) fn try_dense_f64_add(
        &mut self,
        statements: &[MirStatement],
        uses: &TempUses,
    ) -> Lowered<Option<usize>> {
        let [get, next, ..] = statements else {
            return Ok(None);
        };
        // MIR binds a source float literal to a temporary between the read and add.
        let literal = match &next.kind {
            MirStatementKind::Assign { place, value }
                if let MirValueKind::Operand(
                    operand @ MirOperand::Constant(MirConstant::Float(_)),
                ) = &value.kind =>
            {
                Some((place, value, operand))
            }
            _ => None,
        };
        let extra = usize::from(literal.is_some());
        let [add, set, ..] = &statements[1 + extra..] else {
            return Ok(None);
        };
        let MirStatementKind::RuntimeCall {
            destination: Some(loaded),
            call: read,
        } = &get.kind
        else {
            return Ok(None);
        };
        let MirStatementKind::Assign {
            place: result,
            value,
        } = &add.kind
        else {
            return Ok(None);
        };
        let MirStatementKind::RuntimeCall {
            destination: None,
            call: write,
        } = &set.kind
        else {
            return Ok(None);
        };
        let MirValueKind::Binary {
            op: MirBinOp::Add,
            lhs,
            rhs: delta,
        } = &value.kind
        else {
            return Ok(None);
        };
        let ([receiver, read_index], [target, write_index, stored]) =
            (read.args.as_slice(), write.args.as_slice())
        else {
            return Ok(None);
        };
        if read.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorGet)
            || write.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorSet)
            || receiver != target
            || !whole_slot(receiver)
            || !(whole_slot(delta) || matches!(delta, MirOperand::Constant(MirConstant::Float(_))))
            || !single_use_of(loaded, lhs, uses)
            || !single_use_of(result, stored, uses)
            || uses.value_is_read(value.id)
        {
            return Ok(None);
        }
        let (Some(read_words), Some(write_words)) = (
            self.fixed_coordinate_words(read_index),
            self.fixed_coordinate_words(write_index),
        ) else {
            return Ok(None);
        };
        // The coordinates have already been snapshotted at their respective constructs.
        // Comparing their SSA values also rejects assignments between the two captures.
        let dfg = &self.builder.func.dfg;
        if read_words.len() != write_words.len()
            || !read_words
                .iter()
                .zip(write_words)
                .all(|(&a, &b)| same_word(dfg, a, b))
        {
            return Ok(None);
        }
        let is_f64 = |ty: MirType| {
            dense_kind_code(self.state.input.types, ty.semantic_id())
                == Some(abi::device::DENSE_KIND_F64)
        };
        let delta = if let Some((place, value, operand)) = literal {
            if !single_use_of(place, delta, uses)
                || uses.value_is_read(value.id)
                || !is_f64(value.ty)
                || !is_f64(self.place_type(place)?)
            {
                return Ok(None);
            }
            operand
        } else {
            delta
        };
        let element = self.tensor_element_type(receiver)?;
        if !is_f64(MirType::semantic(element))
            || !is_f64(read.return_ty)
            || !is_f64(value.ty)
            || !is_f64(self.place_type(result)?)
            || !(matches!(delta, MirOperand::Constant(MirConstant::Float(_)))
                || self.operand_type(delta).is_ok_and(is_f64))
        {
            return Ok(None);
        }
        let words = read_words.to_vec();
        let (handle, _) = self.scalar(receiver)?;
        let (delta, rep) = self.scalar(delta)?;
        if rep != Rep::Float {
            return Err(Decline::new("dense tensor add carrier"));
        }
        let (pointer, count) = self.lower_word_array(&words)?;
        let done = self.builder.create_block();
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let updated = self
            .call_runtime(
                &abi::device::TENSOR_TRY_ADD_F64_COORDS,
                &[handle, pointer, count, delta],
            )?
            .ok_or_else(|| Decline::new("dense tensor add result"))?;
        self.builder.ins().brif(updated, done, &[], fallback, &[]);
        self.builder.switch_to_block(fallback);
        // The runtime refused without storing. Preserve the original read fault, arithmetic
        // and store behavior, including device or edge resolution and nonfinite results.
        let consumed = 3 + extra;
        for statement in &statements[..consumed] {
            self.statement(statement)?;
        }
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
        Ok(Some(consumed))
    }
}

fn whole_slot(operand: &MirOperand) -> bool {
    match operand {
        MirOperand::Temp(_) => true,
        MirOperand::Place(place) => place.projections.is_empty(),
        _ => false,
    }
}

fn single_use_of(place: &MirPlace, operand: &MirOperand, uses: &TempUses) -> bool {
    let MirPlaceBase::Temp(temp) = place.base else {
        return false;
    };
    place.projections.is_empty()
        && uses.read_count(temp) == 1
        && uses.write_count(temp) == 1
        && (matches!(operand, MirOperand::Temp(other) if *other == temp)
            || matches!(operand, MirOperand::Place(other) if other == place))
}

fn same_word(dfg: &DataFlowGraph, a: Value, b: Value) -> bool {
    dfg.resolve_aliases(a) == dfg.resolve_aliases(b)
        || int_constant(dfg, a).is_some_and(|value| int_constant(dfg, b) == Some(value))
}

fn int_constant(dfg: &DataFlowGraph, value: Value) -> Option<i64> {
    let ValueDef::Result(inst, _) = dfg.value_def(value) else {
        return None;
    };
    if let InstructionData::UnaryImm {
        opcode: Opcode::Iconst,
        imm,
    } = dfg.insts[inst]
    {
        Some(imm.bits())
    } else {
        None
    }
}

#[cfg(test)]
#[path = "dense_rmw_test.rs"]
mod dense_rmw_test;
