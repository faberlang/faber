//! Unary, binary, bitwise, shift, and comparison lowering for stack-carried wide integers
//! and wide bits (zero arena allocation).

use super::super::{
    BitsWidth, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirBinOp, MirOperand, MirUnOp,
    NumericWidth, Rep, Value, abi, types,
};

impl FunctionLower<'_, '_> {
    /// Preserve wide operands until an int-typed remainder has been computed.
    pub(in super::super) fn wide_limbs_int_remainder(
        &mut self,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
    ) -> Lowered<(Value, Rep)> {
        let (exact, _) = self.inf_binary(MirBinOp::Mod, lhs, rhs)?;
        let out = self.alloc_wide_stack_slot(128);
        let bits = self.builder.ins().iconst(types::I32, 128);
        let signed = self.builder.ins().iconst(types::I32, 1);
        let policy = self.builder.ins().iconst(types::I32, 0);
        let null = self.builder.ins().iconst(self.state.pointer, 0);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.call_unrooted(
            &abi::WIDE_LIMBS_FROM_INF,
            &[out, exact, bits, signed, policy, null, zero],
        )?;
        let status = self
            .call_unrooted(&abi::PARSE_STATUS, &[])?
            .ok_or_else(|| Decline::new("wide arithmetic status"))?;
        let failed = self.builder.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
        self.trap_if(failed, super::super::trap_text::NUMERUS_OVERFLOW)?;
        // Remainder keeps its signed i128 carrier until the typed store.
        let low = self.builder.ins().iconst(types::I64, 0);
        let low_hi = self.builder.ins().iconst(types::I64, i64::MIN);
        let high = self.builder.ins().iconst(types::I64, -1);
        let high_hi = self.builder.ins().iconst(types::I64, i64::MAX);
        let value = self
            .call_unrooted(
                &abi::WIDE_LIMBS_TO_NARROW_STORE,
                &[out, low, low_hi, high, high_hi, policy, null, zero],
            )?
            .ok_or_else(|| Decline::new("wide arithmetic result"))?;
        let high = self
            .call_unrooted(&abi::WIDE_HI, &[])?
            .ok_or_else(|| Decline::new("wide arithmetic high"))?;
        let status = self
            .call_unrooted(&abi::PARSE_STATUS, &[])?
            .ok_or_else(|| Decline::new("wide arithmetic status"))?;
        let failed = self.builder.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
        self.trap_if(failed, super::super::trap_text::NUMERUS_OVERFLOW)?;
        Ok((self.builder.ins().iconcat(value, high), Rep::Int))
    }

    /// Lower unary `-` or `∼` when the result is `Rep::WideInt(width)`.
    pub(in super::super) fn wide_limbs_unary(
        &mut self,
        op: MirUnOp,
        operand: &MirOperand,
        width: NumericWidth,
    ) -> Lowered<(Value, Rep)> {
        let (value, rep) = self.scalar_wide(operand)?;
        let bits = width
            .int_bit_width()
            .ok_or_else(|| Decline::new("wide integer unary width missing"))?;
        let signed = width.is_signed_int();
        let handle = self.wide_limbs_operand(value, rep, bits, signed, false)?;
        let code = match op {
            MirUnOp::Neg => 0,
            MirUnOp::BitNot => 1,
            MirUnOp::Not
            | MirUnOp::IsNil
            | MirUnOp::IsNotNil
            | MirUnOp::Sqrt
            | MirUnOp::Relu
            | MirUnOp::Gelu
            | MirUnOp::Tanh
            | MirUnOp::Exp
            | MirUnOp::Log
            | MirUnOp::F16Round => {
                return Err(Decline::new("unsupported unary op on wide integer"));
            }
        };
        let out = self.alloc_wide_stack_slot(bits);
        let op_v = self.builder.ins().iconst(types::I32, code);
        let bits_v = self.builder.ins().iconst(types::I32, i64::from(bits));
        let signed_v = self.builder.ins().iconst(types::I32, i64::from(signed));
        self.call_unrooted(
            &abi::WIDE_LIMBS_UNOP,
            &[out, op_v, handle, bits_v, signed_v],
        )?;
        Ok((out, Rep::WideInt(width)))
    }

    /// Lower unary `∼` on a wide `bits[W]` (`W > 64`).
    pub(in super::super) fn wide_bits_unary(
        &mut self,
        op: MirUnOp,
        operand: &MirOperand,
        width: BitsWidth,
    ) -> Lowered<(Value, Rep)> {
        if op != MirUnOp::BitNot {
            return Err(Decline::new("unsupported unary op on wide bits"));
        }
        let (value, rep) = self.scalar_wide(operand)?;
        let bits = width.bits_u16();
        let handle = self.wide_limbs_operand(value, rep, bits, false, true)?;
        let out = self.alloc_wide_stack_slot(bits);
        let bits_v = self.builder.ins().iconst(types::I32, i64::from(bits));
        self.call_unrooted(&abi::WIDE_BITS_NOT, &[out, handle, bits_v])?;
        Ok((out, Rep::Bits(width)))
    }

    /// Lower binary arithmetic, bitwise, shift, or comparison involving `Rep::WideInt`.
    pub(in super::super) fn wide_limbs_binary(
        &mut self,
        op: MirBinOp,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
        result_rep: Rep,
    ) -> Lowered<(Value, Rep)> {
        // Float comparisons route through WIDE_LIMBS_CMP_FLOAT.
        if matches!(
            (lhs.1, rhs.1),
            (Rep::WideInt(_), Rep::Float) | (Rep::Float, Rep::WideInt(_))
        ) {
            return self.wide_limbs_float_compare(op, lhs, rhs);
        }
        // Decimal comparisons route through `inf` comparison.
        if matches!(
            (lhs.1, rhs.1),
            (Rep::WideInt(_), Rep::Dec) | (Rep::Dec, Rep::WideInt(_))
        ) {
            let lhs_inf = if matches!(lhs.1, Rep::WideInt(_)) {
                (self.inf_operand(lhs.0, lhs.1)?, Rep::Inf)
            } else {
                lhs
            };
            let rhs_inf = if matches!(rhs.1, Rep::WideInt(_)) {
                (self.inf_operand(rhs.0, rhs.1)?, Rep::Inf)
            } else {
                rhs
            };
            return self.inf_dec_compare(op, lhs_inf, rhs_inf);
        }
        let (dst_bits, dst_signed, out_width) = match result_rep {
            Rep::WideInt(w) => (
                w.int_bit_width()
                    .ok_or_else(|| Decline::new("wide integer result width missing"))?,
                w.is_signed_int(),
                w,
            ),
            _ => match (lhs.1, rhs.1) {
                (Rep::WideInt(w), _) | (_, Rep::WideInt(w)) => (
                    w.int_bit_width()
                        .ok_or_else(|| Decline::new("wide integer operand width missing"))?,
                    w.is_signed_int(),
                    w,
                ),
                _ => {
                    return Err(Decline::new(
                        "wide integer binary operation missing wide representation",
                    ));
                }
            },
        };
        let a = self.wide_limbs_operand(lhs.0, lhs.1, dst_bits, dst_signed, false)?;
        let b = self.wide_limbs_operand(rhs.0, rhs.1, dst_bits, dst_signed, false)?;
        let op_code: i64 = match op {
            MirBinOp::Eq
            | MirBinOp::NotEq
            | MirBinOp::Lt
            | MirBinOp::LtEq
            | MirBinOp::Gt
            | MirBinOp::GtEq => {
                let order = self
                    .call_unrooted(&abi::WIDE_LIMBS_CMP, &[a, b])?
                    .ok_or_else(|| Decline::new("wide limbs cmp result"))?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let cc = match op {
                    MirBinOp::Eq => IntCC::Equal,
                    MirBinOp::NotEq => IntCC::NotEqual,
                    MirBinOp::Lt => IntCC::SignedLessThan,
                    MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
                    MirBinOp::Gt => IntCC::SignedGreaterThan,
                    MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
                    MirBinOp::Add
                    | MirBinOp::Sub
                    | MirBinOp::Mul
                    | MirBinOp::Div
                    | MirBinOp::Mod
                    | MirBinOp::DivWord(_)
                    | MirBinOp::ModWord(_)
                    | MirBinOp::And
                    | MirBinOp::Or
                    | MirBinOp::Coalesce
                    | MirBinOp::BitAnd
                    | MirBinOp::BitOr
                    | MirBinOp::BitXor
                    | MirBinOp::Shl
                    | MirBinOp::Shr => return Err(Decline::new("unexpected wide comparison op")),
                };
                return Ok((self.builder.ins().icmp(cc, order, zero), Rep::Bool));
            }
            MirBinOp::Add => 0,
            MirBinOp::Sub => 1,
            MirBinOp::Mul => 2,
            MirBinOp::Div | MirBinOp::DivWord(_) => 3,
            MirBinOp::Mod | MirBinOp::ModWord(_) => 4,
            MirBinOp::BitAnd => 5,
            MirBinOp::BitOr => 6,
            MirBinOp::BitXor => 7,
            MirBinOp::Shl => 8,
            MirBinOp::Shr => 9,
            MirBinOp::And | MirBinOp::Or | MirBinOp::Coalesce => {
                return Err(Decline::new("unsupported binary op on wide integer"));
            }
        };
        let out = self.alloc_wide_stack_slot(dst_bits);
        let op_v = self.builder.ins().iconst(types::I32, op_code);
        let bits_v = self.builder.ins().iconst(types::I32, i64::from(dst_bits));
        let signed_v = self.builder.ins().iconst(types::I32, i64::from(dst_signed));
        self.call_unrooted(&abi::WIDE_LIMBS_BINOP, &[out, op_v, a, b, bits_v, signed_v])?;
        Ok((out, Rep::WideInt(out_width)))
    }

    /// Compare a `Rep::WideInt` against a `Rep::Float`.
    fn wide_limbs_float_compare(
        &mut self,
        op: MirBinOp,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
    ) -> Lowered<(Value, Rep)> {
        let (handle, float, reversed) = if matches!(lhs.1, Rep::WideInt(_)) {
            (lhs.0, rhs.0, false)
        } else {
            (rhs.0, lhs.0, true)
        };
        let order = self
            .call_unrooted(&abi::WIDE_LIMBS_CMP_FLOAT, &[handle, float])?
            .ok_or_else(|| Decline::new("wide limbs float cmp result"))?;
        let nan = self.builder.ins().icmp_imm_s(IntCC::Equal, order, 2);
        let effective_op = if reversed {
            match op {
                MirBinOp::Lt => MirBinOp::Gt,
                MirBinOp::LtEq => MirBinOp::GtEq,
                MirBinOp::Gt => MirBinOp::Lt,
                MirBinOp::GtEq => MirBinOp::LtEq,
                other => other,
            }
        } else {
            op
        };
        let zero = self.builder.ins().iconst(types::I32, 0);
        let cmp = match effective_op {
            MirBinOp::Eq => self.builder.ins().icmp(IntCC::Equal, order, zero),
            MirBinOp::NotEq => self.builder.ins().icmp(IntCC::NotEqual, order, zero),
            MirBinOp::Lt => self.builder.ins().icmp(IntCC::SignedLessThan, order, zero),
            MirBinOp::LtEq => self
                .builder
                .ins()
                .icmp(IntCC::SignedLessThanOrEqual, order, zero),
            MirBinOp::Gt => self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThan, order, zero),
            MirBinOp::GtEq => self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThanOrEqual, order, zero),
            MirBinOp::Add
            | MirBinOp::Sub
            | MirBinOp::Mul
            | MirBinOp::Div
            | MirBinOp::Mod
            | MirBinOp::DivWord(_)
            | MirBinOp::ModWord(_)
            | MirBinOp::And
            | MirBinOp::Or
            | MirBinOp::Coalesce
            | MirBinOp::BitAnd
            | MirBinOp::BitOr
            | MirBinOp::BitXor
            | MirBinOp::Shl
            | MirBinOp::Shr => return Err(Decline::new("unsupported float cmp on wide integer")),
        };
        let result = if effective_op == MirBinOp::NotEq {
            self.builder.ins().bor(nan, cmp)
        } else {
            let one = self.builder.ins().iconst(types::I8, 1);
            let not_nan = self.builder.ins().bxor(nan, one);
            self.builder.ins().band(not_nan, cmp)
        };
        Ok((result, Rep::Bool))
    }

    fn lower_wide_bits_bitwise(
        &mut self,
        code: i64,
        lhs: Value,
        rhs: (Value, Rep),
        width: BitsWidth,
        bits_v: Value,
    ) -> Lowered<(Value, Rep)> {
        let bits = width.bits_u16();
        let b = self.wide_limbs_operand(rhs.0, rhs.1, bits, false, true)?;
        let out = self.alloc_wide_stack_slot(bits);
        let op_v = self.builder.ins().iconst(types::I32, code);
        self.call_unrooted(&abi::WIDE_BITS_BINOP, &[out, op_v, lhs, b, bits_v])?;
        Ok((out, Rep::Bits(width)))
    }

    /// Lower binary bitwise, shift, or equality on wide `bits[W]` (`W > 64`).
    pub(in super::super) fn wide_bits_binary(
        &mut self,
        op: MirBinOp,
        lhs: Value,
        rhs: (Value, Rep),
        width: BitsWidth,
    ) -> Lowered<(Value, Rep)> {
        let bits = width.bits_u16();
        let bits_v = self.builder.ins().iconst(types::I32, i64::from(bits));
        match op {
            MirBinOp::BitAnd => self.lower_wide_bits_bitwise(0, lhs, rhs, width, bits_v),
            MirBinOp::BitOr => self.lower_wide_bits_bitwise(1, lhs, rhs, width, bits_v),
            MirBinOp::BitXor => self.lower_wide_bits_bitwise(2, lhs, rhs, width, bits_v),
            MirBinOp::Shl | MirBinOp::Shr => {
                let (lo, hi) = match rhs.1 {
                    Rep::Int if self.is_wide(rhs.0) => self.split_wide(rhs.0),
                    Rep::Int => {
                        let wide = self.widen(rhs.0);
                        self.split_wide(wide)
                    }
                    Rep::WideInt(_) => {
                        // Clamp shift count into i128 `[i64::MIN, i64::MAX]` (saturating) so
                        // negative stays negative and huge positive stays `>= bits`.
                        let lo_lo = self.builder.ins().iconst(types::I64, i64::MIN);
                        let lo_hi = self.builder.ins().iconst(types::I64, -1);
                        let hi_lo = self.builder.ins().iconst(types::I64, i64::MAX);
                        let hi_hi = self.builder.ins().iconst(types::I64, 0);
                        let sat = self.builder.ins().iconst(types::I32, 2);
                        let null = self.builder.ins().iconst(self.state.pointer, 0);
                        let zero_len = self.builder.ins().iconst(types::I64, 0);
                        let low = self
                            .call_unrooted(
                                &abi::WIDE_LIMBS_TO_NARROW_STORE,
                                &[rhs.0, lo_lo, lo_hi, hi_lo, hi_hi, sat, null, zero_len],
                            )?
                            .ok_or_else(|| Decline::new("wide shift count"))?;
                        let high = self
                            .call_unrooted(&abi::WIDE_HI, &[])?
                            .ok_or_else(|| Decline::new("wide shift count hi"))?;
                        (low, high)
                    }
                    _ => return Err(Decline::new("unsupported shift count for wide bits")),
                };
                let out = self.alloc_wide_stack_slot(bits);
                let op_v = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(op == MirBinOp::Shr));
                self.call_unrooted(&abi::WIDE_BITS_SHIFT, &[out, op_v, lhs, lo, hi, bits_v])?;
                Ok((out, Rep::Bits(width)))
            }
            MirBinOp::Eq
            | MirBinOp::NotEq
            | MirBinOp::Lt
            | MirBinOp::LtEq
            | MirBinOp::Gt
            | MirBinOp::GtEq => {
                let b = self.wide_limbs_operand(rhs.0, rhs.1, bits, false, true)?;
                let order = self
                    .call_unrooted(&abi::WIDE_LIMBS_CMP, &[lhs, b])?
                    .ok_or_else(|| Decline::new("wide bits cmp result"))?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let cc = match op {
                    MirBinOp::Eq => IntCC::Equal,
                    MirBinOp::NotEq => IntCC::NotEqual,
                    MirBinOp::Lt => IntCC::SignedLessThan,
                    MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
                    MirBinOp::Gt => IntCC::SignedGreaterThan,
                    MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
                    MirBinOp::Add
                    | MirBinOp::Sub
                    | MirBinOp::Mul
                    | MirBinOp::Div
                    | MirBinOp::Mod
                    | MirBinOp::DivWord(_)
                    | MirBinOp::ModWord(_)
                    | MirBinOp::And
                    | MirBinOp::Or
                    | MirBinOp::Coalesce
                    | MirBinOp::BitAnd
                    | MirBinOp::BitOr
                    | MirBinOp::BitXor
                    | MirBinOp::Shl
                    | MirBinOp::Shr => {
                        return Err(Decline::new("unexpected wide bits comparison op"));
                    }
                };
                Ok((self.builder.ins().icmp(cc, order, zero), Rep::Bool))
            }
            MirBinOp::Add
            | MirBinOp::Sub
            | MirBinOp::Mul
            | MirBinOp::Div
            | MirBinOp::Mod
            | MirBinOp::DivWord(_)
            | MirBinOp::ModWord(_)
            | MirBinOp::And
            | MirBinOp::Or
            | MirBinOp::Coalesce => Err(Decline::new("unsupported binary op on wide bits")),
        }
    }
}
