//! Native arithmetic for proven scalar inputs with a single-use wide temporary.

use super::{
    FunctionLower, InstBuilder, Lowered, MemFlagsData, MirBinOp, MirOperand, MirPlace,
    MirPlaceBase, MirStatement, MirStatementKind, MirValueKind, NumericWidth, Primitive, Rep, Type,
    Value, fast_store::TempUses, rep_of, resolve, types,
};

/// The complete mathematical interval of a fixed integer of at most 64 bits.
fn scalar_range(width: NumericWidth) -> Option<(i128, i128)> {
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

/// The mathematical interval of a canonical fixed integer type of at most 64 bits.
/// Non-canonical `UnsignedBits(64)` is rejected because `scalar_wide` only zero-extends `U64`.
fn scalar_type_range(ty: &Type) -> Option<(i128, i128)> {
    match ty {
        Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(64)) => None,
        Type::SizedNumeric(Primitive::Int, width) => scalar_range(*width),
        _ => None,
    }
}

/// Prove that every possible result fits the destination's declared width.
/// The input bounds are at most 64 bits, so the intermediate bounds fit i128.
fn result_fits(op: MirBinOp, a: (i128, i128), b: (i128, i128), width: NumericWidth) -> bool {
    let Some(bits) = width.int_bit_width() else {
        return false;
    };
    if !(65..=128).contains(&bits) {
        return false;
    }
    if op == MirBinOp::Mul {
        // Two unsigned 64-bit maxima can exceed i128 while still fitting u128.
        if a.0 >= 0 && b.0 >= 0 {
            let Some(high) = (a.1 as u128).checked_mul(b.1 as u128) else {
                return false;
            };
            return if width.is_signed_int() {
                high <= (u128::MAX >> (129 - bits))
            } else {
                width.is_unsigned_int() && (bits == 128 || high < (1u128 << bits))
            };
        }
        let (Some(aa), Some(ab), Some(ba), Some(bb)) = (
            a.0.checked_mul(b.0),
            a.0.checked_mul(b.1),
            a.1.checked_mul(b.0),
            a.1.checked_mul(b.1),
        ) else {
            return false;
        };
        let low = aa.min(ab).min(ba).min(bb);
        let high = aa.max(ab).max(ba).max(bb);
        return width.is_signed_int()
            && (bits == 128 || {
                let half = 1i128 << (bits - 1);
                low >= -half && high < half
            });
    }
    let (low, high) = match op {
        MirBinOp::Add => (a.0 + b.0, a.1 + b.1),
        MirBinOp::Sub => (a.0 - b.1, a.1 - b.0),
        _ => return false,
    };
    if width.is_signed_int() {
        bits == 128 || {
            let half = 1i128 << (bits - 1);
            low >= -half && high < half
        }
    } else if width.is_unsigned_int() {
        low >= 0 && (bits >= 127 || high < (1i128 << bits))
    } else {
        false
    }
}

impl FunctionLower<'_, '_> {
    /// Accept only a local, single-use temporary with a proven fixed-width result.
    /// Escaping values retain the ordinary wide-limb representation and operations.
    pub(super) fn scalar_wide_eligible(&self, statement: &MirStatement, uses: &TempUses) -> bool {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return false;
        };
        let MirPlaceBase::Temp(temp) = place.base else {
            return false;
        };
        if !place.projections.is_empty()
            || uses.read_count(temp) != 1
            || uses.write_count(temp) != 1
            || uses.value_is_read(value.id)
        {
            return false;
        }
        let MirValueKind::Binary { op, lhs, rhs } = &value.kind else {
            return false;
        };
        let Ok(Rep::WideInt(width)) = rep_of(self.state.input.types, value.ty) else {
            return false;
        };
        if self.place_type(place).ok() != Some(value.ty)
            || !self.wide_stack_slots.contains_key(&Self::base_slot(place))
        {
            return false;
        }
        let Some(a) = self.scalar_fixed_range(lhs) else {
            return false;
        };
        let Some(b) = self.scalar_fixed_range(rhs) else {
            return false;
        };
        result_fits(*op, a, b, width)
    }

    fn scalar_fixed_range(&self, operand: &MirOperand) -> Option<(i128, i128)> {
        // A wide carrier can retain an exact intermediate beyond its semantic
        // slot width. Only ordinary stored scalar slots establish these bounds.
        let slot = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => Self::base_slot(place),
            MirOperand::Temp(temp) => super::Slot::Temp(*temp),
            _ => return None,
        };
        if self.int_carriers.is_wide_slot(slot) || self.slot(slot).ok()?.1 != Rep::Int {
            return None;
        }
        let ty = self.operand_type(operand).ok()?;
        scalar_type_range(resolve(self.state.input.types, ty.semantic_id()))
    }

    /// Compute in the native I128 carrier and write directly into the required
    /// temporary slot. The slot header and masked limbs match the wide ABI.
    pub(super) fn scalar_wide_into(
        &mut self,
        place: &MirPlace,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
        width: NumericWidth,
    ) -> Lowered<Value> {
        let (a, a_rep) = self.scalar_wide(lhs)?;
        let (b, b_rep) = self.scalar_wide(rhs)?;
        if a_rep != Rep::Int || b_rep != Rep::Int {
            return Err(super::Decline::new("scalar wide operand representation"));
        }
        let a = self.widen(a);
        let b = self.widen(b);
        let value = match op {
            MirBinOp::Add => self.builder.ins().iadd(a, b),
            MirBinOp::Sub => self.builder.ins().isub(a, b),
            MirBinOp::Mul => {
                // Multiply the two sign- or zero-extended scalar patterns modulo
                // 2^128. The range proof establishes the mathematical result fits.
                let (a_lo, a_hi) = self.split_wide(a);
                let (b_lo, b_hi) = self.split_wide(b);
                let lo = self.builder.ins().imul(a_lo, b_lo);
                let hi = self.builder.ins().umulhi(a_lo, b_lo);
                let cross_a = self.builder.ins().imul(a_hi, b_lo);
                let cross_b = self.builder.ins().imul(b_hi, a_lo);
                let hi = self.builder.ins().iadd(hi, cross_a);
                let hi = self.builder.ins().iadd(hi, cross_b);
                self.builder.ins().iconcat(lo, hi)
            }
            _ => return Err(super::Decline::new("scalar wide operation")),
        };
        let bits = width
            .int_bit_width()
            .ok_or_else(|| super::Decline::new("scalar wide width"))?;
        let out = self.wide_dest_stack_addr(place, bits);
        let flags = MemFlagsData::new();
        let bits_value = self.builder.ins().iconst(types::I16, i64::from(bits));
        let signed = self
            .builder
            .ins()
            .iconst(types::I8, i64::from(width.is_signed_int()));
        let zero = self.builder.ins().iconst(types::I8, 0);
        let count = self.builder.ins().iconst(types::I32, 2);
        self.builder.ins().store(flags, bits_value, out, 0);
        self.builder.ins().store(flags, signed, out, 2);
        self.builder.ins().store(flags, zero, out, 3);
        self.builder.ins().store(flags, count, out, 4);
        let (lo, hi) = self.split_wide(value);
        let hi = if bits < 128 {
            let mask = u64::MAX >> (128 - bits);
            let mask = self
                .builder
                .ins()
                .iconst(types::I64, i64::from_le_bytes(mask.to_le_bytes()));
            self.builder.ins().band(hi, mask)
        } else {
            hi
        };
        self.builder.ins().store(flags, lo, out, 8);
        self.builder.ins().store(flags, hi, out, 16);
        Ok(out)
    }
}

#[cfg(test)]
#[path = "scalar_wide_test.rs"]
mod scalar_wide_test;
