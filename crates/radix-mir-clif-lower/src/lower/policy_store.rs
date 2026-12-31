//! Direct stores of exact scalar sums and differences into 64-bit policy words.
//!
//! The arithmetic remains exact until the store. A modular store needs only the
//! low 64 bits, while a saturating store must compare the exact signed result
//! against the destination's mathematical bounds before narrowing.

use radix_mir_core::MirConversionFlavor;

use super::{
    FunctionLower, InstBuilder, IntCC, Lowered, MirBinOp, MirIntrinsic, MirOperand, MirPlace,
    MirPlaceBase, MirStatement, MirStatementKind, NumericWidth, Rep, Type, Value,
    fast_store::TempUses, resolve, types,
};

/// The policies have different proof obligations even when their carriers agree.
enum PolicyStore {
    Modular,
    Saturating { low: i128, high: i128 },
}

fn policy_store(ty: &Type) -> Option<PolicyStore> {
    match ty {
        Type::ModularWord(NumericWidth::I64 | NumericWidth::U64) => Some(PolicyStore::Modular),
        Type::SaturatingWord(NumericWidth::I64) => Some(PolicyStore::Saturating {
            low: i128::from(i64::MIN),
            high: i128::from(i64::MAX),
        }),
        Type::SaturatingWord(NumericWidth::U64) => Some(PolicyStore::Saturating {
            low: 0,
            high: i128::from(u64::MAX),
        }),
        _ => None,
    }
}

impl FunctionLower<'_, '_> {
    /// Fuse only an adjacent implicit store of a single-use exact add or subtract.
    /// Explicit conversions, recovery paths, ranged words and intervening operations
    /// retain their ordinary lowering.
    pub(super) fn try_lower_policy_exact_store(
        &mut self,
        statements: &[MirStatement],
        index: usize,
        uses: &TempUses,
    ) -> Lowered<Option<usize>> {
        // Let the ordinary statement path deliver any pending shape failure.
        if self.device.shape_error.is_pending() {
            return Ok(None);
        }
        let Some(expression) = self.match_exact_store_add_sub(statements, index, uses) else {
            return Ok(None);
        };
        let Some(MirStatement {
            kind:
                MirStatementKind::RuntimeCall {
                    destination: Some(destination),
                    call,
                },
            ..
        }) = statements.get(index + 1)
        else {
            return Ok(None);
        };
        let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
            return Ok(None);
        };
        let [argument] = call.args.as_slice() else {
            return Ok(None);
        };
        let same_temp = match argument {
            MirOperand::Temp(temp) => *temp == expression.temp,
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Temp(temp),
                projections,
            }) => projections.is_empty() && *temp == expression.temp,
            _ => false,
        };
        if !same_temp
            || conversion.flavor != MirConversionFlavor::Runtime
            || conversion.store.is_none()
            || conversion.recovery.is_some()
            || conversion.recovery_block.is_some()
            || !conversion.params.is_empty()
            || !conversion.struct_defaults.is_empty()
            || conversion.source_ty != expression.ty
            || call.return_ty != conversion.target_ty
            || self.place_type(destination).ok() != Some(conversion.target_ty)
            || !destination.projections.is_empty()
            || !self
                .place_slot(destination)
                .is_ok_and(|(_, rep)| rep == Rep::Int)
        {
            return Ok(None);
        }
        let Some(policy) = policy_store(resolve(
            self.state.input.types,
            conversion.target_ty.semantic_id(),
        )) else {
            return Ok(None);
        };
        // The shared matcher proves both operands have fixed scalar widths at most
        // 64 bits. Their sum or difference therefore fits in signed I128, including
        // unsigned carry and borrow. Modulo 2^64 is exactly its low word. Saturation
        // uses the full signed result, so an unsigned borrow clamps to zero.
        let stored = match policy {
            PolicyStore::Modular => {
                // Reduction modulo 2^64 is a homomorphism for addition and
                // subtraction. Taking the low word of each exact input is safe.
                let a = self.policy_operand_low(expression.lhs)?;
                let b = self.policy_operand_low(expression.rhs)?;
                match expression.op {
                    MirBinOp::Add => self.builder.ins().iadd(a, b),
                    MirBinOp::Sub => self.builder.ins().isub(a, b),
                    _ => return Err(super::Decline::new("modular store operation")),
                }
            }
            PolicyStore::Saturating { low, high } => {
                self.saturating_exact_store(&expression, low, high)?
            }
        };
        // Full-range saturating u64 slots use I128 storage so the upper half
        // remains an exact positive value. Preserve the destination's signedness
        // when writing any other wide slot as well.
        let stored = if self.int_carriers.is_wide_slot(Self::base_slot(destination)) {
            if matches!(
                resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                Type::ModularWord(NumericWidth::U64) | Type::SaturatingWord(NumericWidth::U64)
            ) {
                self.builder.ins().uextend(types::I128, stored)
            } else {
                self.builder.ins().sextend(types::I128, stored)
            }
        } else {
            stored
        };
        self.define_result(destination, Some(stored), Rep::Int)?;
        Ok(Some(index + 2))
    }

    /// Get the low bits without imposing a signed narrowing check.
    fn policy_operand_low(&mut self, operand: &MirOperand) -> Lowered<Value> {
        let (value, _) = self.scalar_wide(operand)?;
        Ok(if self.is_wide(value) {
            self.builder.ins().ireduce(types::I64, value)
        } else {
            value
        })
    }

    /// Native overflow flags implement saturation when both operands have the
    /// destination's full interval. Mixed intervals retain the exact I128 path.
    fn saturating_exact_store(
        &mut self,
        expression: &super::exact_store::ExactStoreAddSub<'_>,
        low: i128,
        high: i128,
    ) -> Lowered<Value> {
        let range = Some((low, high));
        let same_range = self.exact_store_scalar_range(expression.lhs) == range
            && self.exact_store_scalar_range(expression.rhs) == range;
        let signed = low < 0;
        if same_range {
            let a = self.policy_operand_low(expression.lhs)?;
            let b = self.policy_operand_low(expression.rhs)?;
            let (result, overflow) = match (expression.op, signed) {
                (MirBinOp::Add, true) => self.builder.ins().sadd_overflow(a, b),
                (MirBinOp::Sub, true) => self.builder.ins().ssub_overflow(a, b),
                (MirBinOp::Add, false) => self.builder.ins().uadd_overflow(a, b),
                (MirBinOp::Sub, false) => self.builder.ins().usub_overflow(a, b),
                _ => return Err(super::Decline::new("saturating store operation")),
            };
            let bound = if signed {
                let negative = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, a, 0);
                let low = self.builder.ins().iconst(types::I64, low as i64);
                let high = self.builder.ins().iconst(types::I64, high as i64);
                self.builder.ins().select(negative, low, high)
            } else if expression.op == MirBinOp::Sub {
                self.builder.ins().iconst(types::I64, 0)
            } else {
                self.builder.ins().iconst(types::I64, -1)
            };
            return Ok(self.builder.ins().select(overflow, bound, result));
        }
        let exact = self.emit_exact_store_add_sub(expression)?;
        let low = self.wide_const(low);
        let high = self.wide_const(high);
        let clamped = self.clamp_signed(exact, low, high);
        Ok(self.builder.ins().ireduce(types::I64, clamped))
    }
}

#[cfg(test)]
#[path = "policy_store_test.rs"]
mod policy_store_test;
