//! Direct single-use exact arithmetic feeding an integer store.
//!
//! Only stored scalar operands establish bounds. A wide carrier may hold an
//! intermediate outside its declared width, so it must retain ordinary lowering.

use super::{
    BlockArg, FunctionLower, InstBuilder, IntCC, Lowered, MirBinOp, MirOperand, MirPlaceBase,
    MirStatement, MirStatementKind, MirTempId, MirValueKind, NumericWidth, Primitive, Rep, Type,
    Value, fast_store::TempUses, rep_of, resolve, types,
};

pub(super) struct ExactStoreAddSub<'a> {
    pub(super) op: MirBinOp,
    pub(super) lhs: &'a MirOperand,
    pub(super) rhs: &'a MirOperand,
    pub(super) temp: MirTempId,
    pub(super) ty: super::MirType,
}

impl FunctionLower<'_, '_> {
    /// Match adjacent statements only. The caller must check the destination
    /// operation and its policy before omitting the intermediate assignment.
    pub(super) fn match_exact_store_add_sub<'a>(
        &self,
        statements: &'a [MirStatement],
        start: usize,
        uses: &TempUses,
    ) -> Option<ExactStoreAddSub<'a>> {
        let MirStatementKind::Assign { place, value } = &statements.get(start)?.kind else {
            return None;
        };
        let MirPlaceBase::Temp(temp) = place.base else {
            return None;
        };
        if !place.projections.is_empty()
            || uses.read_count(temp) != 1
            || uses.write_count(temp) != 1
            || uses.value_is_read(value.id)
            || self.place_type(place).ok()? != value.ty
            || !self.wide_stack_slots.contains_key(&Self::base_slot(place))
            || !matches!(
                rep_of(self.state.input.types, value.ty),
                Ok(Rep::WideInt(_))
            )
        {
            return None;
        }
        let MirValueKind::Binary { op, lhs, rhs } = &value.kind else {
            return None;
        };
        if !matches!(op, MirBinOp::Add | MirBinOp::Sub)
            || !self.exact_store_scalar_operand(lhs)
            || !self.exact_store_scalar_operand(rhs)
        {
            return None;
        }
        // A wide result must represent the entire mathematical interval.
        let Rep::WideInt(width) = rep_of(self.state.input.types, value.ty).ok()? else {
            return None;
        };
        let (a, b) = (
            self.exact_store_scalar_range(lhs)?,
            self.exact_store_scalar_range(rhs)?,
        );
        let (low, high) = match op {
            MirBinOp::Add => (a.0 + b.0, a.1 + b.1),
            MirBinOp::Sub => (a.0 - b.1, a.1 - b.0),
            _ => return None,
        };
        let bits = width.int_bit_width()?;
        if bits <= 64 || bits > 128 {
            return None;
        }
        if width.is_signed_int() && bits < 128 {
            let half = 1i128 << (bits - 1);
            if low < -half || high >= half {
                return None;
            }
        } else if width.is_unsigned_int() {
            if low < 0 || (bits < 127 && high >= (1i128 << bits)) {
                return None;
            }
        } else if !width.is_signed_int() {
            return None;
        }
        Some(ExactStoreAddSub {
            op: *op,
            lhs,
            rhs,
            temp,
            ty: value.ty,
        })
    }

    pub(super) fn exact_store_scalar_range(&self, operand: &MirOperand) -> Option<(i128, i128)> {
        // WHY: Forwarded fields of a scalar-replaced local integer pair hold
        // already-narrowed `i64` SSA values captured at `construct_stmt_idx`, so
        // they establish the same static bounds as unprojected scalar slots.
        let is_scalar_pair = matches!(
            operand,
            MirOperand::Place(place)
                if self
                    .scalar_pair_field_read(place)
                    .is_some_and(|(value, rep)| rep == Rep::Int && !self.is_wide(value))
        );
        if !is_scalar_pair {
            let slot = match operand {
                MirOperand::Place(place) if place.projections.is_empty() => Self::base_slot(place),
                MirOperand::Temp(temp) => super::Slot::Temp(*temp),
                _ => return None,
            };
            if self.int_carriers.is_wide_slot(slot) || self.slot(slot).ok()?.1 != Rep::Int {
                return None;
            }
        }
        let ty = self.operand_type(operand).ok()?;
        let width = match resolve(self.state.input.types, ty.semantic_id()) {
            Type::SizedNumeric(Primitive::Int, width) => *width,
            Type::Primitive(primitive) => super::bare_integer(*primitive)?.1,
            _ => return None,
        };
        let bits = width.int_bit_width()?;
        if !(1..=64).contains(&bits) {
            return None;
        }
        if width.is_signed_int() {
            let half = 1i128 << (bits - 1);
            Some((-half, half - 1))
        } else if width.is_unsigned_int() {
            Some((0, (1i128 << bits) - 1))
        } else {
            None
        }
    }

    fn exact_store_scalar_operand(&self, operand: &MirOperand) -> bool {
        self.exact_store_scalar_range(operand).is_some()
    }

    /// The proof bounds each input to 64 bits, so the exact result fits signed
    /// I128. Operand reads are pure stored slots and retain their source order.
    pub(super) fn emit_exact_store_add_sub(
        &mut self,
        expression: &ExactStoreAddSub<'_>,
    ) -> Lowered<Value> {
        let (a, _) = self.scalar_wide(expression.lhs)?;
        let a = self.widen(a);
        let (b, _) = self.scalar_wide(expression.rhs)?;
        let b = self.widen(b);
        match expression.op {
            MirBinOp::Add => Ok(self.builder.ins().iadd(a, b)),
            MirBinOp::Sub => Ok(self.builder.ins().isub(a, b)),
            _ => Err(super::Decline::new("exact store operation")),
        }
    }

    /// Fuse one exact arithmetic assignment and its immediately following
    /// trapping conversion. Failure replays the original statements, preserving
    /// the conversion's diagnostic payload and source location.
    pub(super) fn try_lower_trapping_exact_store(
        &mut self,
        statements: &[MirStatement],
        start: usize,
        uses: &TempUses,
    ) -> Lowered<Option<usize>> {
        let Some(expression) = self.match_exact_store_add_sub(statements, start, uses) else {
            return Ok(None);
        };
        let Some(statement) = statements.get(start + 1) else {
            return Ok(None);
        };
        let MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call,
        } = &statement.kind
        else {
            return Ok(None);
        };
        let super::MirIntrinsic::Convert(conversion) = &call.intrinsic else {
            return Ok(None);
        };
        if conversion.store.is_none()
            || conversion.recovery.is_some()
            || conversion.recovery_block.is_some()
            || !conversion.params.is_empty()
            || !conversion.struct_defaults.is_empty()
            || conversion.target_ty != call.return_ty
            || self.place_type(destination).ok() != Some(conversion.target_ty)
            || !destination.projections.is_empty()
            || !matches!(call.args.as_slice(), [arg] if operand_temp(arg) == Some(expression.temp))
        {
            return Ok(None);
        }
        let types = self.state.input.types;
        if conversion.source_ty != expression.ty {
            return Ok(None);
        }
        let Some(width @ (NumericWidth::I64 | NumericWidth::U64)) =
            super::trapping_int_width(resolve(types, conversion.target_ty.semantic_id()))
        else {
            return Ok(None);
        };
        let (dest_var, rep) = self.place_slot(destination)?;
        if rep != Rep::Int {
            return Ok(None);
        }

        // Full-width same-sign operands permit the target's native flags.
        let ar = self.exact_store_scalar_range(expression.lhs);
        let br = self.exact_store_scalar_range(expression.rhs);
        let signed = (i128::from(i64::MIN), i128::from(i64::MAX));
        let unsigned = (0, i128::from(u64::MAX));
        let native = (ar == br)
            && ((width == NumericWidth::I64 && ar == Some(signed))
                || (width == NumericWidth::U64 && ar == Some(unsigned)));
        let (result, overflow) = if native {
            let (a, _) = self.scalar_wide(expression.lhs)?;
            let (b, _) = self.scalar_wide(expression.rhs)?;
            let a = if self.is_wide(a) {
                self.builder.ins().ireduce(types::I64, a)
            } else {
                a
            };
            let b = if self.is_wide(b) {
                self.builder.ins().ireduce(types::I64, b)
            } else {
                b
            };
            match (expression.op, width) {
                (MirBinOp::Add, NumericWidth::I64) => self.builder.ins().sadd_overflow(a, b),
                (MirBinOp::Sub, NumericWidth::I64) => self.builder.ins().ssub_overflow(a, b),
                (MirBinOp::Add, NumericWidth::U64) => self.builder.ins().uadd_overflow(a, b),
                (MirBinOp::Sub, NumericWidth::U64) => self.builder.ins().usub_overflow(a, b),
                _ => return Err(super::Decline::new("exact store native operation")),
            }
        } else {
            let exact = self.emit_exact_store_add_sub(&expression)?;
            let low = self.builder.ins().ireduce(types::I64, exact);
            let back = if width == NumericWidth::I64 {
                self.builder.ins().sextend(types::I128, low)
            } else {
                self.builder.ins().uextend(types::I128, low)
            };
            let overflow = self.builder.ins().icmp(IntCC::NotEqual, exact, back);
            (low, overflow)
        };

        // A proven u64 return flow can keep the destination in an I128
        // carrier. Preserve that carrier even though the store checks 64 bits.
        let wide_destination = self.int_carriers.is_wide_slot(Self::base_slot(destination));
        let (result, result_ty) = if wide_destination {
            let extended = if width.is_signed_int() {
                self.builder.ins().sextend(types::I128, result)
            } else {
                self.builder.ins().uextend(types::I128, result)
            };
            (extended, types::I128)
        } else {
            (result, types::I64)
        };
        let cold = self.builder.create_block();
        self.builder.set_cold_block(cold);
        let join = self.builder.create_block();
        self.builder.append_block_param(join, result_ty);
        self.builder
            .ins()
            .brif(overflow, cold, &[], join, &[BlockArg::Value(result)]);
        self.builder.switch_to_block(cold);
        self.statement(&statements[start])?;
        self.statement(statement)?;
        let exact_result = self.builder.use_var(dest_var);
        self.builder
            .ins()
            .jump(join, &[BlockArg::Value(exact_result)]);
        self.builder.switch_to_block(join);
        let landed = self.builder.block_params(join)[0];
        self.define_slot(dest_var, landed);
        Ok(Some(start + 2))
    }
}

fn operand_temp(operand: &MirOperand) -> Option<MirTempId> {
    match operand {
        MirOperand::Temp(temp) => Some(*temp),
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Temp(temp) => Some(temp),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
#[path = "exact_store_test.rs"]
mod exact_store_test;
