//! Explicit conversion lowering (`↦`) involving stack-carried wide integers and wide bits.

use super::super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirConversion, MirOperand, MirPlace,
    NumericWidth, Primitive, Rep, Type, abi, resolve, types,
};
use super::{is_wide_type, narrow_int_target, split_i128_consts, wide_int_target};
use crate::lower::conversion_payload::label;

impl FunctionLower<'_, '_> {
    /// Lower an explicit conversion involving `Rep::WideInt` or wide `Rep::Bits` (`W > 64`).
    /// Returns `Ok(true)` if handled, `Ok(false)` to fall back to ordinary conversion lowering.
    pub(in super::super) fn try_wide_limbs_explicit_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<bool> {
        let src_ty = resolve(self.state.input.types, conversion.source_ty.semantic_id());
        let dst_ty = resolve(self.state.input.types, conversion.target_ty.semantic_id());
        let src_is_wide = is_wide_type(src_ty);
        let dst_is_wide = is_wide_type(dst_ty);
        if !src_is_wide && !dst_is_wide {
            return Ok(false);
        }

        let (value, rep) = self.scalar_wide(argument)?;
        let (variable, _slot_rep) = self.place_slot(destination)?;

        // 1. Exact-width bitcasts and widening unsigned conversions of wide patterns.
        if let (Type::Bits(w), Type::SizedNumeric(Primitive::Int, dst_w)) = (src_ty, dst_ty)
            && w.is_wide()
            && dst_w.is_wide_int()
            && (dst_w.int_bit_width() == Some(w.bits_u16())
                || (dst_w.is_unsigned_int()
                    && dst_w
                        .int_bit_width()
                        .is_some_and(|bits| bits > w.bits_u16())))
        {
            let width_bits = dst_w.int_bit_width().expect("wide integer width");
            let out = self.wide_dest_stack_addr(destination, width_bits);
            let bits = self.builder.ins().iconst(types::I32, i64::from(width_bits));
            let signed = self
                .builder
                .ins()
                .iconst(types::I32, i64::from(dst_w.is_signed_int()));
            let is_bits = self.builder.ins().iconst(types::I32, 0);
            self.call_unrooted(
                &abi::WIDE_LIMBS_REINTERPRET,
                &[out, value, bits, signed, is_bits],
            )?;
            self.builder.def_var(variable, out);
            return Ok(true);
        }
        if let (Type::SizedNumeric(Primitive::Int, src_w), Type::Bits(w)) = (src_ty, dst_ty)
            && src_w.is_wide_int()
            && w.is_wide()
        {
            let width_bits = w.bits_u16();
            let out = self.wide_dest_stack_addr(destination, width_bits);
            let bits = self.builder.ins().iconst(types::I32, i64::from(width_bits));
            let signed = self.builder.ins().iconst(types::I32, 0);
            let is_bits = self.builder.ins().iconst(types::I32, 1);
            self.call_unrooted(
                &abi::WIDE_LIMBS_REINTERPRET,
                &[out, value, bits, signed, is_bits],
            )?;
            self.builder.def_var(variable, out);
            return Ok(true);
        }
        if let (Type::Bits(sw), Type::Bits(dw)) = (src_ty, dst_ty)
            && (sw.is_wide() || dw.is_wide())
        {
            let width_bits = dw.bits_u16();
            let out = self.wide_dest_stack_addr(destination, width_bits);
            let bits = self.builder.ins().iconst(types::I32, i64::from(width_bits));
            let signed = self.builder.ins().iconst(types::I32, 0);
            let is_bits = self.builder.ins().iconst(types::I32, 1);
            self.call_unrooted(
                &abi::WIDE_LIMBS_REINTERPRET,
                &[out, value, bits, signed, is_bits],
            )?;
            self.builder.def_var(variable, out);
            return Ok(true);
        }

        // 2. Wide integer/bits to text (arena text allocation).
        if matches!(dst_ty, Type::Primitive(Primitive::String)) {
            let text = self
                .call_runtime(&abi::WIDE_LIMBS_TEXT, &[value])?
                .ok_or_else(|| Decline::new("wide text result"))?;
            self.builder.def_var(variable, text);
            return Ok(true);
        }

        // 2b. Wide integer to `bool` (nonzero test on stack slot).
        if matches!(dst_ty, Type::Primitive(Primitive::Bool)) && matches!(rep, Rep::WideInt(_)) {
            let zero_bits = super::wide_rep_bits(rep)
                .ok_or_else(|| Decline::new("wide bool operand width missing"))?;
            let zero = self.alloc_wide_stack_slot(zero_bits);
            let zero_raw = self.builder.ins().iconst(types::I64, 0);
            let bits_v = self.builder.ins().iconst(types::I32, i64::from(zero_bits));
            let signed_v = self.builder.ins().iconst(types::I32, 1);
            let is_bits_v = self.builder.ins().iconst(types::I32, 0);
            self.call_unrooted(
                &abi::WIDE_LIMBS_FROM_I64,
                &[zero, zero_raw, bits_v, signed_v, is_bits_v],
            )?;
            let order = self
                .call_unrooted(&abi::WIDE_LIMBS_CMP, &[value, zero])?
                .ok_or_else(|| Decline::new("wide bool cmp result"))?;
            let nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, order, 0);
            self.builder.def_var(variable, nonzero);
            return Ok(true);
        }

        // Box a wide integer exactly through the same arbitrary-precision carrier as inf.
        // Wide bits and policy words do not implicitly widen to value.
        if matches!(src_ty, Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int())
            && matches!(dst_ty, Type::Primitive(Primitive::Value))
        {
            let inf = self
                .call_runtime(&abi::WIDE_LIMBS_TO_INF, &[value])?
                .ok_or_else(|| Decline::new("wide to inf result"))?;
            let boxed = self
                .call_runtime(&abi::INF_BOX, &[inf])?
                .ok_or_else(|| Decline::new("wide value result"))?;
            self.builder.def_var(variable, boxed);
            return Ok(true);
        }

        // 3. Wide integer to `inf` (arena `inf` allocation).
        if matches!(
            dst_ty,
            Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
        ) {
            let inf = self
                .call_runtime(&abi::WIDE_LIMBS_TO_INF, &[value])?
                .ok_or_else(|| Decline::new("wide to inf result"))?;
            self.builder.def_var(variable, inf);
            return Ok(true);
        }

        // 4. Wide integer to float (`f32` / `f64`).
        if let Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) = dst_ty
        {
            let narrow = matches!(
                dst_ty,
                Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
            );
            let narrow_v = self.builder.ins().iconst(types::I32, i64::from(narrow));
            let out = self
                .call_unrooted(&abi::WIDE_LIMBS_TO_FLOAT, &[value, narrow_v])?
                .ok_or_else(|| Decline::new("wide to float result"))?;
            self.builder.def_var(variable, out);
            return Ok(true);
        }

        // 5. Text / Float / Int / Inf / WideInt to WideInt (with optional recovery).
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => {
                let (default, default_rep) = self.scalar(operand)?;
                Some((default, default_rep))
            }
            _ => None,
        };
        if let Some((dst_policy, dst_w)) = wide_int_target(dst_ty) {
            let dst_bits = dst_w
                .int_bit_width()
                .ok_or_else(|| Decline::new("wide conversion destination width missing"))?;
            let dst_signed = dst_w.is_signed_int();
            let out = self.wide_dest_stack_addr(destination, dst_bits);
            let bits_v = self.builder.ins().iconst(types::I32, i64::from(dst_bits));
            let signed_v = self.builder.ins().iconst(types::I32, i64::from(dst_signed));
            let failable = match rep {
                Rep::Text | Rep::Char => {
                    let radix = self.wide_radix_hint(&conversion.params);
                    let radix_v = self.builder.ins().iconst(types::I32, radix);
                    self.call_unrooted(
                        &abi::WIDE_LIMBS_PARSE,
                        &[out, value, radix_v, bits_v, signed_v],
                    )?;
                    true
                }
                Rep::Float => {
                    let mode = self.wide_rounding_hint(&conversion.params);
                    let mode_v = self.builder.ins().iconst(types::I32, mode);
                    self.call_unrooted(
                        &abi::WIDE_LIMBS_FROM_FLOAT,
                        &[out, value, mode_v, bits_v, signed_v],
                    )?;
                    true
                }
                Rep::Inf => {
                    let policy_v = self.builder.ins().iconst(types::I32, dst_policy);
                    let null = self.builder.ins().iconst(self.state.pointer, 0);
                    let zero_len = self.builder.ins().iconst(types::I64, 0);
                    self.call_unrooted(
                        &abi::WIDE_LIMBS_FROM_INF,
                        &[out, value, bits_v, signed_v, policy_v, null, zero_len],
                    )?;
                    dst_policy == 0
                }
                Rep::Bool => {
                    let widened = self.builder.ins().uextend(types::I64, value);
                    let is_bits_v = self.builder.ins().iconst(types::I32, 0);
                    self.call_unrooted(
                        &abi::WIDE_LIMBS_FROM_U64,
                        &[out, widened, bits_v, signed_v, is_bits_v],
                    )?;
                    false
                }
                Rep::Int | Rep::WideInt(_) => {
                    let handle =
                        self.wide_limbs_operand(value, rep, dst_bits, dst_signed, false)?;
                    let policy_v = self.builder.ins().iconst(types::I32, dst_policy);
                    let null = self.builder.ins().iconst(self.state.pointer, 0);
                    let zero_len = self.builder.ins().iconst(types::I64, 0);
                    self.call_unrooted(
                        &abi::WIDE_LIMBS_STORE,
                        &[out, handle, bits_v, signed_v, policy_v, null, zero_len],
                    )?;
                    dst_policy == 0
                }
                // A ruled `bN ↦ uM` (`M ≥ N`, `M > 64`) zero-extends the pattern into the
                // unsigned destination limbs and fits by construction, so the row never
                // takes the failure route. (Wider wide `bits[W]` sources stay exact-width
                // bitcasts handled above.)
                Rep::Bits(_) => {
                    let handle =
                        self.wide_limbs_operand(value, rep, dst_bits, dst_signed, false)?;
                    self.copy_wide_to_addr(out, handle, dst_bits)?;
                    false
                }
                _ => return Ok(false),
            };
            let failure = if failable {
                let status = self
                    .call_unrooted(&abi::PARSE_STATUS, &[])?
                    .ok_or_else(|| Decline::new("wide convert status"))?;
                let failed = self.builder.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
                Some((
                    failed,
                    super::super::convert::Failure::Site {
                        message: radix_runtime_contract::trap::text::NUMERUS_OVERFLOW,
                        variant: "OutOfRange",
                        from: label::INT,
                        to: label::INT,
                    },
                ))
            } else {
                None
            };
            let final_val =
                self.finish_conversion(out, failure, recovery, Rep::WideInt(dst_w), region)?;
            let stored = self.copy_wide_into_place(destination, final_val, Rep::WideInt(dst_w))?;
            self.builder.def_var(variable, stored);
            return Ok(true);
        }

        // 6. WideInt / wide `bits` to narrow (<= 64-bit) integer conversion.
        if let Some((dst_policy, dst_w)) = narrow_int_target(dst_ty)
            && match rep {
                Rep::WideInt(_) => true,
                // A ruled `bits[N] ↦ int` row (`N > 64`): the runtime narrow store checks
                // the whole source magnitude, upper limbs included, so a value above the
                // signed range takes the conversion failure route instead of wrapping.
                Rep::Bits(w) => w.is_wide(),
                _ => false,
            }
        {
            let (lo, hi) = dst_w
                .integer_range()
                .ok_or_else(|| Decline::new("narrow target range"))?;
            let (lo_lo, lo_hi) = split_i128_consts(lo);
            let (hi_lo, hi_hi) = split_i128_consts(hi);
            let lo_lo_v = self.builder.ins().iconst(types::I64, lo_lo);
            let lo_hi_v = self.builder.ins().iconst(types::I64, lo_hi);
            let hi_lo_v = self.builder.ins().iconst(types::I64, hi_lo);
            let hi_hi_v = self.builder.ins().iconst(types::I64, hi_hi);
            let policy_v = self.builder.ins().iconst(types::I32, dst_policy);
            let null = self.builder.ins().iconst(self.state.pointer, 0);
            let zero_len = self.builder.ins().iconst(types::I64, 0);
            let low = self
                .call_unrooted(
                    &abi::WIDE_LIMBS_TO_NARROW_STORE,
                    &[
                        value, lo_lo_v, lo_hi_v, hi_lo_v, hi_hi_v, policy_v, null, zero_len,
                    ],
                )?
                .ok_or_else(|| Decline::new("wide to narrow convert low"))?;
            let wide_slot = self.int_carriers.is_wide_slot(Self::base_slot(destination));
            let converted = if wide_slot {
                let high = self
                    .call_unrooted(&abi::WIDE_HI, &[])?
                    .ok_or_else(|| Decline::new("wide to narrow convert high"))?;
                self.builder.ins().iconcat(low, high)
            } else {
                low
            };
            let failure = if dst_policy == 0 {
                let status = self
                    .call_unrooted(&abi::PARSE_STATUS, &[])?
                    .ok_or_else(|| Decline::new("wide narrow convert status"))?;
                let failed = self.builder.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
                Some((
                    failed,
                    super::super::convert::Failure::Site {
                        message: radix_runtime_contract::trap::text::NUMERUS_OVERFLOW,
                        variant: "OutOfRange",
                        from: label::INT,
                        to: label::INT,
                    },
                ))
            } else {
                None
            };
            let recovery = recovery.map(|(v, r)| {
                (
                    if wide_slot && r == Rep::Int {
                        self.widen(v)
                    } else {
                        v
                    },
                    r,
                )
            });
            let final_val =
                self.finish_conversion(converted, failure, recovery, Rep::Int, region)?;
            self.builder.def_var(variable, final_val);
            return Ok(true);
        }

        Ok(false)
    }

    fn wide_radix_hint(&self, params: &[radix_lexer::Symbol]) -> i64 {
        for sym in params {
            match self.state.input.interner.resolve(*sym) {
                "bin" => return 2,
                "oct" => return 8,
                "hex" => return 16,
                _ => {}
            }
        }
        10
    }

    fn wide_rounding_hint(&self, params: &[radix_lexer::Symbol]) -> i64 {
        for sym in params {
            match self.state.input.interner.resolve(*sym) {
                "floor" => return 0,
                "ceil" => return 1,
                "half_even" => return 2,
                "trunc" => return 3,
                _ => {}
            }
        }
        3
    }
}
