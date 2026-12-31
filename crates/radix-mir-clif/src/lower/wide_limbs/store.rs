//! Implicit store lowering (trapping, wrapping, saturating) involving stack-carried
//! `Rep::WideInt` values (zero arena allocation).

use super::super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirOperand, MirPlace, MirType,
    NumericWidth, Primitive, Rep, Type, Value, Variable, abi, resolve, trap_text, types,
};
use super::split_i128_consts;

impl FunctionLower<'_, '_> {
    /// Convert a stack-carried `Rep::WideInt` handle into a narrow integer slot's carrier
    /// without a store site: a null trap suffix, the runtime bounds/policy conversion, and
    /// a trapping `PARSE_STATUS` overflow check with the shared integer-overflow wording.
    ///
    /// Projected destinations use a narrow carrier regardless of the base slot's carrier.
    /// A wide local slot receives the `I128` join of the conversion's low half and `WIDE_HI`;
    /// other slots receive the low half alone. Non-integer and wide destinations decline.
    pub(in super::super) fn wide_limbs_siteless_narrow_store(
        &mut self,
        destination: &MirPlace,
        target_ty: MirType,
        handle: Value,
    ) -> Lowered<Value> {
        let resolved = resolve(self.state.input.types, target_ty.semantic_id());
        let (policy_code, dst_width, ranged) = match resolved {
            Type::Primitive(Primitive::Int | Primitive::Signed) => (0_i64, NumericWidth::I64, None),
            Type::Primitive(Primitive::Unsigned) => (0_i64, NumericWidth::U64, None),
            Type::SizedNumeric(Primitive::Int, w) => (0_i64, *w, None),
            Type::ModularWord(w) => (1_i64, *w, None),
            Type::SaturatingWord(w) => (2_i64, *w, None),
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => {
                let code = match policy {
                    radix_types::IntPolicy::Trapping => 0,
                    radix_types::IntPolicy::Wrapping => 1,
                    radix_types::IntPolicy::Saturating => 2,
                };
                (code, *width, Some((*lo, *hi)))
            }
            _ => {
                return Err(Decline::new("unsupported wide store target"));
            }
        };
        let (lo, hi) = ranged
            .or_else(|| dst_width.integer_range())
            .ok_or_else(|| Decline::new("missing narrow destination bounds"))?;
        let (lo_lo, lo_hi) = split_i128_consts(lo);
        let (hi_lo, hi_hi) = split_i128_consts(hi);
        let lo_lo_v = self.builder.ins().iconst(types::I64, lo_lo);
        let lo_hi_v = self.builder.ins().iconst(types::I64, lo_hi);
        let hi_lo_v = self.builder.ins().iconst(types::I64, hi_lo);
        let hi_hi_v = self.builder.ins().iconst(types::I64, hi_hi);
        let policy_v = self.builder.ins().iconst(types::I32, policy_code);
        let null = self.builder.ins().iconst(self.state.pointer, 0);
        let zero_len = self.builder.ins().iconst(types::I64, 0);
        let low = self
            .call_unrooted(
                &abi::WIDE_LIMBS_TO_NARROW_STORE,
                &[
                    handle, lo_lo_v, lo_hi_v, hi_lo_v, hi_hi_v, policy_v, null, zero_len,
                ],
            )?
            .ok_or_else(|| Decline::new("wide to narrow store low"))?;
        let stored = if destination.projections.is_empty()
            && self.int_carriers.is_wide_slot(Self::base_slot(destination))
        {
            let high = self
                .call_unrooted(&abi::WIDE_HI, &[])?
                .ok_or_else(|| Decline::new("wide to narrow store high"))?;
            self.builder.ins().iconcat(low, high)
        } else {
            low
        };
        if policy_code == 0 {
            let status = self
                .call_unrooted(&abi::PARSE_STATUS, &[])?
                .ok_or_else(|| Decline::new("wide to narrow store status"))?;
            let failed = self.builder.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
            self.trap_if(failed, trap_text::NUMERUS_OVERFLOW)?;
        }
        Ok(stored)
    }

    /// Lower an implicit store conversion involving `Rep::WideInt` on either side.
    #[allow(clippy::too_many_arguments)] // WHY: store site, target, carrier, slot, and optional witness bounds stay explicit
    pub(in super::super) fn wide_limbs_implicit_store(
        &mut self,
        site: &radix_hir::HirStoreSite,
        target_ty: MirType,
        value: Value,
        rep: Rep,
        variable: Variable,
        destination: &MirPlace,
        witness_bounds: Option<(&MirOperand, &MirOperand)>,
    ) -> Lowered<()> {
        let resolved = resolve(self.state.input.types, target_ty.semantic_id());
        let (policy_code, dst_width, ranged, witness_policy) = match resolved {
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
                (0_i64, NumericWidth::I64, None, None)
            }
            Type::Primitive(Primitive::Unsigned) => (0_i64, NumericWidth::U64, None, None),
            Type::SizedNumeric(Primitive::Int, w) => (0_i64, *w, None, None),
            Type::ModularWord(w) => (1_i64, *w, None, None),
            Type::SaturatingWord(w) => (2_i64, *w, None, None),
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => {
                let code = match policy {
                    radix_types::IntPolicy::Trapping => 0,
                    radix_types::IntPolicy::Wrapping => 1,
                    radix_types::IntPolicy::Saturating => 2,
                };
                (code, *width, Some((*lo, *hi)), None)
            }
            Type::WitnessRangedInt { policy, width, .. } => {
                let code = match policy {
                    radix_types::IntPolicy::Trapping => 0,
                    radix_types::IntPolicy::Wrapping => 1,
                    radix_types::IntPolicy::Saturating => 2,
                };
                (code, *width, None, Some(*policy))
            }
            _ => {
                return Err(Decline::new("unsupported wide store target"));
            }
        };
        let slot_name = site
            .slot
            .map(|slot| self.state.input.interner.resolve(slot).to_owned());
        let ty_name = if let Some(policy) = witness_policy {
            format!(
                "{}<{}, witness range>",
                policy.word(),
                dst_width.rust_type()
            )
        } else if let Some((lo, hi)) = ranged {
            format!("trapping<{}, {lo}‥{}>", dst_width.faber_marker(), hi + 1)
        } else {
            dst_width.faber_marker().into_owned()
        };
        let suffix = wide_store_trap_suffix(site, slot_name.as_deref(), &ty_name, policy_code);
        let data = self.state.string_data(suffix.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let suffix_ptr = self.builder.ins().symbol_value(self.state.pointer, global);
        let suffix_len = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
        let policy_v = self.builder.ins().iconst(types::I32, policy_code);

        if dst_width.is_wide_int() {
            if witness_policy.is_some() || ranged.is_some() {
                return Err(Decline::new("wide ranged integer store unsupported"));
            }
            let dst_bits = dst_width
                .int_bit_width()
                .ok_or_else(|| Decline::new("wide store destination width missing"))?;
            let dst_signed = dst_width.is_signed_int();
            let out = self.wide_dest_stack_addr(destination, dst_bits);
            let bits_v = self.builder.ins().iconst(types::I32, i64::from(dst_bits));
            let signed_v = self.builder.ins().iconst(types::I32, i64::from(dst_signed));
            if rep == Rep::Inf {
                self.call_unrooted(
                    &abi::WIDE_LIMBS_FROM_INF,
                    &[
                        out, value, bits_v, signed_v, policy_v, suffix_ptr, suffix_len,
                    ],
                )?;
            } else {
                let handle = self.wide_limbs_operand(value, rep, dst_bits, dst_signed, false)?;
                self.call_unrooted(
                    &abi::WIDE_LIMBS_STORE,
                    &[
                        out, handle, bits_v, signed_v, policy_v, suffix_ptr, suffix_len,
                    ],
                )?;
            }
            self.builder.def_var(variable, out);
            return Ok(());
        }

        // Narrow (<= 64-bit) destination from a `Rep::WideInt`.
        let (lo_lo_v, lo_hi_v, hi_lo_v, hi_hi_v) = if witness_policy.is_some() {
            let Some((lo_op, hi_op)) = witness_bounds else {
                return Err(Decline::new("witness-ended store without bounds"));
            };
            let (low, _) = self.scalar_wide(lo_op)?;
            let (high, _) = self.scalar_wide(hi_op)?;
            let low_wide = self.widen(low);
            let high_wide = self.widen(high);
            let (low_wide, high_wide) =
                if let Some((width_lo, width_hi)) = dst_width.integer_range() {
                    let width_lo = self.wide_const(width_lo);
                    let width_hi = self.wide_const(width_hi);
                    (
                        self.wide_pick(IntCC::SignedLessThan, low_wide, width_lo),
                        self.wide_pick(IntCC::SignedGreaterThan, high_wide, width_hi),
                    )
                } else {
                    (low_wide, high_wide)
                };
            let (lo_lo_v, lo_hi_v) = self.split_wide(low_wide);
            let (hi_lo_v, hi_hi_v) = self.split_wide(high_wide);
            (lo_lo_v, lo_hi_v, hi_lo_v, hi_hi_v)
        } else {
            let (lo, hi) = ranged
                .or_else(|| dst_width.integer_range())
                .ok_or_else(|| Decline::new("missing narrow destination bounds"))?;
            let (lo_lo, lo_hi) = split_i128_consts(lo);
            let (hi_lo, hi_hi) = split_i128_consts(hi);
            (
                self.builder.ins().iconst(types::I64, lo_lo),
                self.builder.ins().iconst(types::I64, lo_hi),
                self.builder.ins().iconst(types::I64, hi_lo),
                self.builder.ins().iconst(types::I64, hi_hi),
            )
        };
        let low = self
            .call_unrooted(
                &abi::WIDE_LIMBS_TO_NARROW_STORE,
                &[
                    value, lo_lo_v, lo_hi_v, hi_lo_v, hi_hi_v, policy_v, suffix_ptr, suffix_len,
                ],
            )?
            .ok_or_else(|| Decline::new("wide to narrow store low"))?;
        let wide_slot = self.int_carriers.is_wide_slot(Self::base_slot(destination));
        let stored = if wide_slot {
            let high = self
                .call_unrooted(&abi::WIDE_HI, &[])?
                .ok_or_else(|| Decline::new("wide to narrow store high"))?;
            self.builder.ins().iconcat(low, high)
        } else {
            low
        };
        self.builder.def_var(variable, stored);
        Ok(())
    }
}

/// Keep the store identity while identifying trapping integer stores as overflows.
fn wide_store_trap_suffix(
    site: &radix_hir::HirStoreSite,
    slot: Option<&str>,
    ty: &str,
    policy_code: i64,
) -> String {
    let mut suffix = radix_mir_core::store_trap::store_trap_suffix(site, slot, ty, false);
    if policy_code == 0 {
        suffix.push_str(" (integer overflow)");
    }
    suffix
}

#[cfg(test)]
#[path = "store_test.rs"]
mod store_test;
