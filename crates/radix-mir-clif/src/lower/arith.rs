//! Arithmetic and comparison: unary and binary operators by carrier, checked integer
//! ops, floor division, modular-word reduction, decimal and infinite-precision operands,
//! and approximate comparison.

use super::{
    BitsWidth, Decline, FloatCC, FunctionLower, InstBuilder, IntCC, Lowered, MirBinOp, MirConstant,
    MirOperand, MirType, MirUnOp, MirValue, MirValueKind, Module, NumericWidth, Primitive,
    Reduction, Rep, TrapCode, Type, Value, abi, resolve, trap_text, types, wide,
};
use radix_runtime_contract::trap::Trap;

pub(super) fn positive_power_of_two_shift(operand: &MirOperand) -> Option<u32> {
    let MirOperand::Constant(MirConstant::Int(divisor)) = operand else {
        return None;
    };
    (*divisor > 0 && divisor.count_ones() == 1).then(|| divisor.trailing_zeros())
}

/// The positive compile-time divisor of a division or remainder operand.
pub(super) fn positive_divisor(operand: &MirOperand) -> Option<i64> {
    match operand {
        MirOperand::Constant(MirConstant::Int(value)) if *value > 0 => Some(*value),
        _ => None,
    }
}

/// Decompose a positive `divisor` into an unsigned multiply-high multiplier.
///
/// For every dividend below `2^63`, the truncating quotient is
/// `(dividend + (add ? umulhi(multiplier, dividend) : 0)) >> shift` in unsigned
/// arithmetic. `add` is set when the exact multiplier reaches `2^64`; its low
/// half is returned because CLIF immediates are 64-bit.
fn unsigned_division_magic(divisor: i64) -> (u64, u32, bool) {
    debug_assert!(divisor > 0);
    let shift = 64 - ((divisor - 1) as u64).leading_zeros();
    let numerator = 1u128 << (64 + shift);
    let magic = numerator / divisor as u128 + 1;
    (magic as u64, shift, magic > u128::from(u64::MAX))
}

/// A tensor-valued `MirUnOp` whose elementwise bridge row `TENSOR_MAP` already carries.
/// `Exp` and `Log` keep their checked codes 103 and 105; relu and gelu are the activation
/// rows 100 and 101. `Tanh` keeps code 14 for the declared-width `TensorMath` row and uses
/// 107 for the unrounded `MirUnOp` row.
fn tensor_unary_map_code(op: MirUnOp) -> Option<i64> {
    match op {
        // WHY: unlike TensorMath(Exp)'s unchecked code 3, 103 rejects non-finite results.
        MirUnOp::Exp => Some(103),
        // WHY: unlike TensorMath(Ln)'s unchecked code 4, 105 keeps the scalar log domain
        // (strictly positive cells) and rejects non-finite results.
        MirUnOp::Log => Some(105),
        MirUnOp::Relu => Some(100),
        MirUnOp::Gelu => Some(101),
        // WHY: the runner's `MirUnOp::Tanh` maps cells without a width store, unlike
        // `TensorMath(Tanh)` code 14, so it must not narrow an inexact f32 carrier.
        MirUnOp::Tanh => Some(107),
        // Map code 1 is unchecked TensorMath; MIR Sqrt uses the checked row.
        MirUnOp::Sqrt => Some(106),
        _ => None,
    }
}

impl FunctionLower<'_, '_> {
    /// Ignore a single NaN operand when selecting maximum.
    pub(super) fn rust_fmax(&mut self, a: Value, b: Value) -> Value {
        let greater = self.builder.ins().fcmp(FloatCC::GreaterThan, a, b);
        let picked = self.builder.ins().select(greater, a, b);
        let b_nan = self.builder.ins().fcmp(FloatCC::Unordered, b, b);
        self.builder.ins().select(b_nan, a, picked)
    }

    /// Three arguments select absolute tolerance; five add relative tolerance/negation. Default
    /// integer tolerances use exact runtime comparison; narrow pairs round inputs.
    pub(super) fn approximate(&mut self, args: &[MirOperand]) -> Lowered<(Option<Value>, Rep)> {
        match args {
            [left, right, tolerance] => {
                let left = self.float_operand(left)?;
                let right = self.float_operand(right)?;
                let tolerance = self.float_operand(tolerance)?;
                let difference = self.builder.ins().fsub(left, right);
                let distance = self.builder.ins().fabs(difference);
                let within = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::LessThanOrEqual, distance, tolerance);
                Ok((Some(within), Rep::Bool))
            }
            [left, right, relative, absolute, negated] => {
                let (negated, negated_rep) = self.scalar(negated)?;
                if negated_rep != Rep::Bool {
                    return Err(crate::lower::decline_not_yet!(
                        "approximate_negation_flag",
                        "approximate negation flag"
                    ));
                }
                let default_tolerance = matches!(
                    (relative, absolute),
                    (
                        MirOperand::Constant(MirConstant::Float(relative)),
                        MirOperand::Constant(MirConstant::Float(absolute)),
                    ) if (*relative - 1e-9).abs() == 0.0 && *absolute == 0.0
                );
                let (a, a_rep) = self.scalar_wide(left)?;
                let (b, b_rep) = self.scalar_wide(right)?;
                // WHY: the default-tolerance rule is one rule for every integer pair (bounded,
                // word or unbounded); an `inf` on either side joins its peer exactly through
                // the unbounded runtime test instead of rounding through a float carrier.
                let either_inf = matches!(a_rep, Rep::Inf | Rep::WideInt(_))
                    || matches!(b_rep, Rep::Inf | Rep::WideInt(_));
                let equal = if default_tolerance
                    && matches!(a_rep, Rep::Int | Rep::Inf | Rep::WideInt(_))
                    && matches!(b_rep, Rep::Int | Rep::Inf | Rep::WideInt(_))
                {
                    if either_inf {
                        let a = self.inf_operand(a, a_rep)?;
                        let b = self.inf_operand(b, b_rep)?;
                        self.call_runtime(&abi::APPROX_INF, &[a, b])?
                            .ok_or_else(|| Decline::new("approximate result"))?
                    } else if self.is_wide(a) || self.is_wide(b) {
                        let a = self.widen(a);
                        let b = self.widen(b);
                        let zero = self.wide_const(0);
                        let difference = self.builder.ins().isub(a, b);
                        let difference_negative =
                            self.builder
                                .ins()
                                .icmp(IntCC::SignedLessThan, difference, zero);
                        let negated_difference = self.builder.ins().ineg(difference);
                        let distance = self.builder.ins().select(
                            difference_negative,
                            negated_difference,
                            difference,
                        );
                        let abs_value = |this: &mut Self, value| {
                            let negative =
                                this.builder.ins().icmp(IntCC::SignedLessThan, value, zero);
                            let negated = this.builder.ins().ineg(value);
                            this.builder.ins().select(negative, negated, value)
                        };
                        let abs_a = abs_value(self, a);
                        let abs_b = abs_value(self, b);
                        // Cranelift's x86-64 backend cannot lower `smax.i128`, and its mid-end
                        // rewrites `select(icmp(sgt, a, b), a, b)` into `smax.i128`; go through
                        // `wide_pick` (`select_spectre_guard`) to avoid the rewrite.
                        let larger = self.wide_pick(IntCC::SignedLessThan, abs_a, abs_b);
                        let scaled = self.builder.ins().imul_imm_s(distance, 1_000_000_000);
                        self.builder
                            .ins()
                            .icmp(IntCC::SignedLessThanOrEqual, scaled, larger)
                    } else {
                        self.call_runtime(&abi::APPROX_INT, &[a, b])?
                            .ok_or_else(|| Decline::new("approximate result"))?
                    }
                } else {
                    let narrow = [left, right].iter().all(|operand| {
                        self.operand_type(operand).is_ok_and(|ty| {
                            matches!(
                                resolve(self.state.input.types, ty.semantic_id()),
                                Type::SizedNumeric(Primitive::Float, width)
                                    if *width != NumericWidth::F64
                            )
                        })
                    });
                    let mut a = self.float_operand(left)?;
                    let mut b = self.float_operand(right)?;
                    let mut relative = self.float_operand(relative)?;
                    let mut absolute = self.float_operand(absolute)?;
                    if narrow {
                        for value in [&mut a, &mut b, &mut relative, &mut absolute] {
                            let reduced = self.builder.ins().fdemote(types::F32, *value);
                            *value = self.builder.ins().fpromote(types::F64, reduced);
                        }
                    }
                    let magnitude_a = self.builder.ins().fabs(a);
                    let magnitude_b = self.builder.ins().fabs(b);
                    let larger = self.rust_fmax(magnitude_a, magnitude_b);
                    let scaled = self.builder.ins().fmul(relative, larger);
                    let limit = self.rust_fmax(scaled, absolute);
                    let difference = self.builder.ins().fsub(a, b);
                    let distance = self.builder.ins().fabs(difference);
                    self.builder
                        .ins()
                        .fcmp(FloatCC::LessThanOrEqual, distance, limit)
                };
                Ok((Some(self.builder.ins().bxor(equal, negated)), Rep::Bool))
            }
            _ => Err(Decline::new("approximate arity")),
        }
    }

    /// Integers become scale-8 carriers for arithmetic, whole numbers otherwise.
    pub(super) fn decimal_operand(
        &mut self,
        value: Value,
        rep: Rep,
        carrier: bool,
    ) -> Lowered<Value> {
        let value = match rep {
            Rep::Dec => return Ok(value),
            Rep::Int => self.narrow(value)?,
            Rep::Float => {
                return self
                    .call_runtime(&abi::DEC_FROM_FLOAT, &[value])?
                    .ok_or_else(|| Decline::new("decimal operand result"));
            }
            _ => return Err(Decline::new("decimal and non-decimal operands")),
        };
        let symbol = if carrier {
            &abi::DEC_STORED
        } else {
            &abi::DEC_INT
        };
        self.call_runtime(symbol, &[value])?
            .ok_or_else(|| Decline::new("decimal operand result"))
    }

    /// Keep unbounded integers or construct handles from narrow/wide integer values.
    pub(super) fn inf_operand(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        let result = match rep {
            Rep::Inf => return Ok(value),
            Rep::WideInt(_) => self.call_runtime(&abi::WIDE_LIMBS_TO_INF, &[value])?,
            Rep::Int if self.is_wide(value) => {
                let (low, high) = self.split_wide(value);
                self.call_runtime(&abi::INF_WIDE, &[low, high])?
            }
            Rep::Int => self.call_runtime(&abi::INF_INT, &[value])?,
            _ => return Err(Decline::new("inf and non-integer operands")),
        };
        result.ok_or_else(|| Decline::new("inf operand result"))
    }

    /// Use unbounded-integer runtime arithmetic/ordering.
    pub(super) fn inf_binary(
        &mut self,
        op: MirBinOp,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
    ) -> Lowered<(Value, Rep)> {
        let (a, a_pooled) = self.inf_pooled_operand(lhs.0, lhs.1)?;
        let (b, b_pooled) = self.inf_pooled_operand(rhs.0, rhs.1)?;
        let result = if matches!(op, MirBinOp::Shl | MirBinOp::Shr) {
            let direction = self
                .builder
                .ins()
                .iconst(types::I32, i64::from(op == MirBinOp::Shr));
            self.call_runtime(&abi::INF_SHIFT, &[a, b, direction])?
                .ok_or_else(|| Decline::new("inf shift result"))?
        } else {
            let arithmetic = match op {
                MirBinOp::Add => Some(0),
                MirBinOp::Sub => Some(1),
                MirBinOp::Mul => Some(2),
                MirBinOp::Div => Some(3),
                MirBinOp::Mod => Some(4),
                MirBinOp::BitAnd => Some(5),
                MirBinOp::BitOr => Some(6),
                MirBinOp::BitXor => Some(7),
                _ => None,
            };
            let Some(code) = arithmetic else {
                // A comparison reads the same materialized operands.
                let order = self.inf_order(op, a, b);
                self.release_pooled_operands(&[(a, a_pooled), (b, b_pooled)])?;
                return order;
            };
            let code = self.builder.ins().iconst(types::I32, code);
            self.call_runtime(&abi::INF_BINARY, &[a, b, code])?
                .ok_or_else(|| Decline::new("inf result"))?
        };
        // The handles the lowering materialized for this one statement are
        // fresh values read only by the call above, so their limbs are dead
        // here; the result and every stored operand stay on the root arena.
        self.release_pooled_operands(&[(a, a_pooled), (b, b_pooled)])?;
        Ok((result, Rep::Inf))
    }

    /// `inf_operand`, also reporting whether the handle was materialized here
    /// (`true`) and so is pooled and released once this statement has read it.
    fn inf_pooled_operand(&mut self, value: Value, rep: Rep) -> Lowered<(Value, bool)> {
        Ok(match rep {
            Rep::Inf => (value, false),
            _ => (self.inf_operand(value, rep)?, true),
        })
    }

    /// Release the materialized operands of the statement being lowered.
    fn release_pooled_operands(&mut self, operands: &[(Value, bool)]) -> Lowered<()> {
        for &(handle, pooled) in operands.iter().rev() {
            if pooled {
                // A release returns nothing, so only the lowering can fail.
                self.call_runtime(&abi::INF_RELEASE, &[handle])?;
            }
        }
        Ok(())
    }

    /// Two's-complement bitwise NOT (`-x - 1`) in the unbounded integer carrier.
    pub(super) fn inf_bitnot(&mut self, value: Value, rep: Rep) -> Lowered<(Value, Rep)> {
        let (handle, handle_pooled) = self.inf_pooled_operand(value, rep)?;
        let negative = self
            .call_runtime(&abi::INF_NEG, &[handle])?
            .ok_or_else(|| Decline::new("inf result"))?;
        let one_value = self.builder.ins().iconst(types::I64, 1);
        let one = self
            .call_runtime(&abi::INF_INT, &[one_value])?
            .ok_or_else(|| Decline::new("inf result"))?;
        let subtract = self.builder.ins().iconst(types::I32, 1);
        let inverted = self
            .call_runtime(&abi::INF_BINARY, &[negative, one, subtract])?
            .ok_or_else(|| Decline::new("inf result"))?;
        self.release_pooled_operands(&[(handle, handle_pooled), (negative, true), (one, true)])?;
        Ok((inverted, Rep::Inf))
    }

    /// Three-way order of two inf operands by the comparison `op`.
    fn inf_order(&mut self, op: MirBinOp, a: Value, b: Value) -> Lowered<(Value, Rep)> {
        let cc = match op {
            MirBinOp::Eq => IntCC::Equal,
            MirBinOp::NotEq => IntCC::NotEqual,
            MirBinOp::Lt => IntCC::SignedLessThan,
            MirBinOp::Gt => IntCC::SignedGreaterThan,
            MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
            MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "inf_operation",
                    format!("inf operation {op:?}")
                ));
            }
        };
        let order = self
            .call_runtime(&abi::INF_COMPARE, &[a, b])?
            .ok_or_else(|| Decline::new("inf comparison result"))?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        Ok((self.builder.ins().icmp(cc, order, zero), Rep::Bool))
    }

    /// Compare an unbounded integer and a decimal without joining either operand at `d64`.
    pub(super) fn inf_dec_compare(
        &mut self,
        op: MirBinOp,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
    ) -> Lowered<(Value, Rep)> {
        let (integer, decimal, reversed) = if lhs.1 == Rep::Inf {
            (lhs.0, rhs.0, false)
        } else {
            (rhs.0, lhs.0, true)
        };
        let mut order = self
            .call_runtime(&abi::INF_DEC_COMPARE, &[integer, decimal])?
            .ok_or_else(|| Decline::new("inf decimal comparison result"))?;
        if reversed {
            let zero = self.builder.ins().iconst(types::I32, 0);
            order = self.builder.ins().isub(zero, order);
        }
        let cc = match op {
            MirBinOp::Eq => IntCC::Equal,
            MirBinOp::NotEq => IntCC::NotEqual,
            MirBinOp::Lt => IntCC::SignedLessThan,
            MirBinOp::Gt => IntCC::SignedGreaterThan,
            MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
            MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "inf_decimal_operation",
                    "inf decimal operation"
                ));
            }
        };
        let zero = self.builder.ins().iconst(types::I32, 0);
        Ok((self.builder.ins().icmp(cc, order, zero), Rep::Bool))
    }

    /// Compare an inf and a float without rounding the integer to the float carrier.
    pub(super) fn inf_float_compare(
        &mut self,
        op: MirBinOp,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
    ) -> Lowered<(Value, Rep)> {
        let (integer, float, reversed) = if lhs.1 == Rep::Inf {
            (lhs.0, rhs.0, false)
        } else {
            (rhs.0, lhs.0, true)
        };
        let mut order = self
            .call_runtime(&abi::INF_FLOAT_COMPARE, &[integer, float])?
            .ok_or_else(|| Decline::new("inf float comparison result"))?;
        let unordered = self.builder.ins().iconst(types::I32, 2);
        if reversed {
            let zero = self.builder.ins().iconst(types::I32, 0);
            let reverse = self.builder.ins().isub(zero, order);
            let is_unordered = self.builder.ins().icmp(IntCC::Equal, order, unordered);
            order = self.builder.ins().select(is_unordered, order, reverse);
        }
        let zero = self.builder.ins().iconst(types::I32, 0);
        let minus_one = self.builder.ins().iconst(types::I32, -1);
        let plus_one = self.builder.ins().iconst(types::I32, 1);
        let result = match op {
            MirBinOp::Eq => self.builder.ins().icmp(IntCC::Equal, order, zero),
            MirBinOp::NotEq => self.builder.ins().icmp(IntCC::NotEqual, order, zero),
            MirBinOp::Lt => self.builder.ins().icmp(IntCC::Equal, order, minus_one),
            MirBinOp::Gt => self.builder.ins().icmp(IntCC::Equal, order, plus_one),
            MirBinOp::LtEq => self
                .builder
                .ins()
                .icmp(IntCC::SignedLessThanOrEqual, order, zero),
            MirBinOp::GtEq => {
                let at_least =
                    self.builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThanOrEqual, order, zero);
                let ordered = self.builder.ins().icmp(IntCC::NotEqual, order, unordered);
                self.builder.ins().band(at_least, ordered)
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "inf_float_operation",
                    "inf float operation"
                ));
            }
        };
        Ok((result, Rep::Bool))
    }

    /// Decimal arithmetic uses scale-8 integer operands, comparisons whole integers.
    pub(super) fn dec_binary(
        &mut self,
        op: MirBinOp,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
    ) -> Lowered<(Value, Rep)> {
        let arithmetic = match op {
            MirBinOp::Add => Some(0),
            MirBinOp::Sub => Some(1),
            MirBinOp::Mul => Some(2),
            MirBinOp::Div => Some(3),
            MirBinOp::Mod => Some(4),
            _ => None,
        };
        if arithmetic.is_none()
            && matches!(
                (lhs.1, rhs.1),
                (Rep::Dec, Rep::Float) | (Rep::Float, Rep::Dec)
            )
        {
            let (decimal, float, flipped) = if lhs.1 == Rep::Dec {
                (lhs.0, rhs.0, false)
            } else {
                (rhs.0, lhs.0, true)
            };
            let order = self
                .call_runtime(&abi::DEC_FLOAT_COMPARE, &[decimal, float])?
                .ok_or_else(|| Decline::new("decimal float comparison result"))?;
            let op = match (op, flipped) {
                (MirBinOp::Lt, true) => MirBinOp::Gt,
                (MirBinOp::Gt, true) => MirBinOp::Lt,
                (MirBinOp::LtEq, true) => MirBinOp::GtEq,
                (MirBinOp::GtEq, true) => MirBinOp::LtEq,
                (other, _) => other,
            };
            return self.numeric_comparison_result(op, order);
        }
        // A wide integer beside a decimal is exact beyond the `i64` carrier; compare it through
        // the unbounded runtime rather than narrowing it.
        if arithmetic.is_none()
            && ((lhs.1 == Rep::Int && self.is_wide(lhs.0))
                || (rhs.1 == Rep::Int && self.is_wide(rhs.0)))
        {
            let lhs = if lhs.1 == Rep::Int {
                (self.inf_operand(lhs.0, lhs.1)?, Rep::Inf)
            } else {
                lhs
            };
            let rhs = if rhs.1 == Rep::Int {
                (self.inf_operand(rhs.0, rhs.1)?, Rep::Inf)
            } else {
                rhs
            };
            return self.inf_dec_compare(op, lhs, rhs);
        }
        let a = self.decimal_operand(lhs.0, lhs.1, arithmetic.is_some())?;
        let b = self.decimal_operand(rhs.0, rhs.1, arithmetic.is_some())?;
        if let Some(code) = arithmetic {
            let code = self.builder.ins().iconst(types::I32, code);
            let result = self
                .call_runtime(&abi::DEC_BINARY, &[a, b, code])?
                .ok_or_else(|| Decline::new("decimal result"))?;
            return Ok((result, Rep::Dec));
        }
        let cc = match op {
            MirBinOp::Eq => IntCC::Equal,
            MirBinOp::NotEq => IntCC::NotEqual,
            MirBinOp::Lt => IntCC::SignedLessThan,
            MirBinOp::Gt => IntCC::SignedGreaterThan,
            MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
            MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "decimal_operation",
                    "decimal operation"
                ));
            }
        };
        let order = self
            .call_runtime(&abi::DEC_COMPARE, &[a, b])?
            .ok_or_else(|| Decline::new("decimal comparison result"))?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        Ok((self.builder.ins().icmp(cc, order, zero), Rep::Bool))
    }

    /// Exact runtime comparison avoids integer-to-float rounding; NaN is unequal.
    pub(super) fn int_float_compare(
        &mut self,
        op: MirBinOp,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
    ) -> Lowered<(Value, Rep)> {
        let (integer, float, flipped, symbol) = if lhs.1 == Rep::Inf {
            (
                self.inf_operand(lhs.0, lhs.1)?,
                rhs.0,
                false,
                &abi::INF_FLOAT_COMPARE,
            )
        } else if rhs.1 == Rep::Inf {
            (
                self.inf_operand(rhs.0, rhs.1)?,
                lhs.0,
                true,
                &abi::INF_FLOAT_COMPARE,
            )
        } else if lhs.1 == Rep::Int && self.is_wide(lhs.0) {
            // An exact `u64` above `i64::MAX` has no signed carrier; compare it through the
            // unbounded runtime instead of narrowing it away.
            (
                self.inf_operand(lhs.0, lhs.1)?,
                rhs.0,
                false,
                &abi::INF_FLOAT_COMPARE,
            )
        } else if rhs.1 == Rep::Int && self.is_wide(rhs.0) {
            (
                self.inf_operand(rhs.0, rhs.1)?,
                lhs.0,
                true,
                &abi::INF_FLOAT_COMPARE,
            )
        } else {
            let (integer, float, flipped) = if lhs.1 == Rep::Int {
                (self.narrow(lhs.0)?, rhs.0, false)
            } else {
                (self.narrow(rhs.0)?, lhs.0, true)
            };
            (integer, float, flipped, &abi::INT_FLOAT_COMPARE)
        };
        let op = match (op, flipped) {
            (MirBinOp::Lt, true) => MirBinOp::Gt,
            (MirBinOp::Gt, true) => MirBinOp::Lt,
            (MirBinOp::LtEq, true) => MirBinOp::GtEq,
            (MirBinOp::GtEq, true) => MirBinOp::LtEq,
            (other, _) => other,
        };
        let order = self
            .call_runtime(symbol, &[integer, float])?
            .ok_or_else(|| Decline::new("comparison result"))?;
        self.numeric_comparison_result(op, order)
    }

    /// Compare an exact runtime order; unordered (2) is unequal and orders nowhere.
    fn numeric_comparison_result(&mut self, op: MirBinOp, order: Value) -> Lowered<(Value, Rep)> {
        let at = |this: &mut Self, cc: IntCC, value: i64| {
            let value = this.builder.ins().iconst(types::I32, value);
            this.builder.ins().icmp(cc, order, value)
        };
        let result = match op {
            MirBinOp::Eq => at(self, IntCC::Equal, 0),
            MirBinOp::NotEq => at(self, IntCC::NotEqual, 0),
            MirBinOp::Lt => at(self, IntCC::Equal, -1),
            MirBinOp::Gt => at(self, IntCC::Equal, 1),
            MirBinOp::LtEq => {
                let less = at(self, IntCC::Equal, -1);
                let same = at(self, IntCC::Equal, 0);
                self.builder.ins().bor(less, same)
            }
            MirBinOp::GtEq => {
                let more = at(self, IntCC::Equal, 1);
                let same = at(self, IntCC::Equal, 0);
                self.builder.ins().bor(more, same)
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "mixed_integer_and_float_operation",
                    "mixed integer and float operation"
                ));
            }
        };
        Ok((result, Rep::Bool))
    }

    /// Mask/sign-extension for modular words; `None` means ordinary lowering.
    pub(super) fn word_reduction(&self, ty: MirType) -> Option<Reduction> {
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::ModularWord(NumericWidth::U8) => Some(Reduction::Mask(0xff)),
            Type::ModularWord(NumericWidth::U16) => Some(Reduction::Mask(0xffff)),
            Type::ModularWord(NumericWidth::U32) => Some(Reduction::Mask(0xffff_ffff)),
            Type::ModularWord(NumericWidth::I8) => Some(Reduction::Sign(8)),
            Type::ModularWord(NumericWidth::I16) => Some(Reduction::Sign(16)),
            Type::ModularWord(NumericWidth::I32) => Some(Reduction::Sign(32)),
            Type::ModularWord(NumericWidth::I64) => Some(Reduction::Sign(64)),
            Type::ModularWord(NumericWidth::U64) => Some(Reduction::Pattern64),
            Type::ModularWord(width) => {
                let (bits, signed) = radix_mir_core::non_native_int_width(*width)?;
                Some(if signed {
                    Reduction::Sign(u32::from(bits))
                } else {
                    Reduction::Mask(((1_u64 << bits) - 1) as i64)
                })
            }
            _ => None,
        }
    }

    /// Reduce an `i64` modular result; signed 64-bit reduction is identity.
    pub(super) fn reduce_word(&mut self, value: Value, reduction: Reduction) -> Value {
        match reduction {
            Reduction::Mask(mask) => {
                let mask = self.builder.ins().iconst(types::I64, mask);
                self.builder.ins().band(value, mask)
            }
            Reduction::Sign(64) | Reduction::Pattern64 => value,
            Reduction::Sign(bits) => {
                let shift = i64::from(64 - bits);
                let raised = self.builder.ins().ishl_imm_u(value, shift);
                self.builder.ins().sshr_imm_u(raised, shift)
            }
        }
    }

    /// A word operand for modular arithmetic. A `wrapping<u64>` computes on its 64-bit pattern,
    /// so an exact wider operand (a literal above `i64::MAX`, a `u64` intermediate) keeps its low
    /// 64 bits: the wrap that the store would apply, taken before the operation.
    pub(super) fn word_operand(
        &mut self,
        operand: &MirOperand,
        pattern: bool,
    ) -> Lowered<(Value, Rep)> {
        if !pattern {
            return self.scalar(operand);
        }
        let (value, rep) = self.scalar_pattern(operand)?;
        if rep == Rep::Unit {
            return Err(Decline::new("unit operand"));
        }
        if rep == Rep::Int && self.is_wide(value) {
            return Ok((self.builder.ins().ireduce(types::I64, value), rep));
        }
        Ok((value, rep))
    }

    pub(super) fn unsigned_div(&mut self, a: Value, b: Value, remainder: bool) -> Lowered<Value> {
        self.unsigned_div_with_message(a, b, remainder, trap_text::MODULUS_DIVISION_FAILED)
    }

    /// Unsigned quotient or remainder with a caller-specific zero-divisor diagnostic.
    pub(super) fn unsigned_div_with_message(
        &mut self,
        a: Value,
        b: Value,
        remainder: bool,
        zero_message: &'static str,
    ) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
        self.trap_if(is_zero, zero_message)?;
        Ok(if remainder {
            self.builder.ins().urem(a, b)
        } else {
            self.builder.ins().udiv(a, b)
        })
    }

    /// Compute then reduce modular results; `None` selects ordinary lowering.
    pub(super) fn word_value(
        &mut self,
        value: &MirValue,
        reduction: Reduction,
    ) -> Lowered<Option<(Value, Rep)>> {
        let unsigned = reduction == Reduction::Pattern64;
        let computed = match &value.kind {
            MirValueKind::Unary { op, operand } if matches!(op, MirUnOp::BitNot | MirUnOp::Neg) => {
                let (operand, rep) = self.word_operand(operand, unsigned)?;
                if rep != Rep::Int {
                    return Ok(None);
                }
                if *op == MirUnOp::BitNot {
                    self.builder.ins().bnot(operand)
                } else {
                    self.builder.ins().ineg(operand)
                }
            }
            MirValueKind::Binary { op, lhs, rhs }
                if matches!(
                    op.without_word_route(),
                    MirBinOp::Add
                        | MirBinOp::Sub
                        | MirBinOp::Mul
                        | MirBinOp::Div
                        | MirBinOp::Mod
                        | MirBinOp::BitAnd
                        | MirBinOp::BitOr
                        | MirBinOp::BitXor
                        | MirBinOp::Shl
                        | MirBinOp::Shr
                ) =>
            {
                let (a, a_rep) = self.word_operand(lhs, unsigned)?;
                let (b, b_rep) = self.word_operand(rhs, unsigned)?;
                if a_rep != Rep::Int || b_rep != Rep::Int {
                    return Ok(None);
                }
                match op.without_word_route() {
                    MirBinOp::Div | MirBinOp::Mod if unsigned => {
                        self.unsigned_div(a, b, op.without_word_route() == MirBinOp::Mod)?
                    }
                    MirBinOp::Shr if unsigned => {
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let limit = self.builder.ins().iconst(types::I64, 64);
                        let large =
                            self.builder
                                .ins()
                                .icmp(IntCC::UnsignedGreaterThanOrEqual, b, limit);
                        let moved = self.builder.ins().ushr(a, b);
                        self.builder.ins().select(large, zero, moved)
                    }
                    MirBinOp::Add => self.builder.ins().iadd(a, b),
                    MirBinOp::Sub => self.builder.ins().isub(a, b),
                    MirBinOp::Mul => self.builder.ins().imul(a, b),
                    // Divide reduced representatives first; only then reduce the result (`-128 /
                    // -1` and `i64::MIN / -1` wrap). Modular arithmetic reports the language-level
                    // word operation, rather than leaking the underlying signed numerus carrier's
                    // trap wording.
                    MirBinOp::Div | MirBinOp::Mod => self.floor_div_inner(
                        a,
                        b,
                        op.without_word_route() == MirBinOp::Mod,
                        trap_text::MODULUS_DIVISION_FAILED,
                        true,
                        positive_divisor(rhs),
                    )?,
                    MirBinOp::BitAnd => self.builder.ins().band(a, b),
                    MirBinOp::BitOr => self.builder.ins().bor(a, b),
                    MirBinOp::BitXor => self.builder.ins().bxor(a, b),
                    MirBinOp::Shl => {
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let limit = self.builder.ins().iconst(types::I64, 64);
                        let large =
                            self.builder
                                .ins()
                                .icmp(IntCC::UnsignedGreaterThanOrEqual, b, limit);
                        let moved = self.builder.ins().ishl(a, b);
                        self.builder.ins().select(large, zero, moved)
                    }
                    _ => {
                        // The interpreter clamps oversized counts to the word width, not
                        // the carrier width, even when an operand is not yet reduced.
                        let bits = match reduction {
                            Reduction::Mask(mask) => mask.count_ones(),
                            Reduction::Sign(bits) => bits,
                            Reduction::Pattern64 => 64,
                        };
                        let limit = self
                            .builder
                            .ins()
                            .iconst(types::I64, i64::from(bits.min(63)));
                        let clamped = self.builder.ins().umin(b, limit);
                        // Unsigned representatives are nonnegative, so arithmetic shift floors.
                        self.builder.ins().sshr(a, clamped)
                    }
                }
            }
            _ => return Ok(None),
        };
        Ok(Some((self.reduce_word(computed, reduction), Rep::Int)))
    }

    /// Handle/wide cases precede narrow instructions and guards.
    pub(super) fn unary(
        &mut self,
        op: MirUnOp,
        operand: &MirOperand,
        cap: bool,
    ) -> Lowered<(Value, Rep)> {
        // A none test reads an optional parameter's box, not its unwrapped value.
        let previous = self
            .optional_reads
            .enter_raw_if(matches!(op, MirUnOp::IsNil | MirUnOp::IsNotNil));
        let read = self.scalar_wide(operand);
        self.optional_reads.restore(previous);
        let (value, rep) = read?;
        if rep == Rep::Tensor
            && let Some(operation) = tensor_unary_map_code(op)
        {
            let Type::Tensor(element, _) = resolve(
                self.state.input.types,
                self.operand_type(operand)?.semantic_id(),
            ) else {
                return Err(Decline::new("tensor unary element type"));
            };
            let kind =
                super::tensor_kind_code(self.state.input.types, *element).ok_or_else(|| {
                    crate::lower::decline_not_yet!(
                        "tensor_unary_element_kind",
                        "tensor unary element kind"
                    )
                })?;
            if op == MirUnOp::Sqrt
                && !matches!(
                    kind,
                    abi::device::DENSE_KIND_F32 | abi::device::DENSE_KIND_F64
                )
            {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_unary_element_kind",
                    "tensor unary element kind"
                ));
            }
            let operation = self.builder.ins().iconst(types::I64, operation);
            let kind = self.builder.ins().iconst(types::I64, kind);
            let result = self
                .call_runtime(&abi::device::TENSOR_MAP, &[value, operation, kind])?
                .ok_or_else(|| Decline::new("tensor unary result"))?;
            return Ok((result, Rep::Tensor));
        }
        if rep == Rep::Inf && op == MirUnOp::BitNot {
            return self.inf_bitnot(value, rep);
        }
        if rep == Rep::Inf && op == MirUnOp::Neg {
            let negated = self.call_runtime(&abi::INF_NEG, &[value])?;
            return Ok((negated.ok_or_else(|| Decline::new("inf result"))?, Rep::Inf));
        }
        if rep == Rep::Dec && op == MirUnOp::Neg {
            let negated = self.call_runtime(&abi::DEC_NEG, &[value])?;
            return Ok((
                negated.ok_or_else(|| Decline::new("decimal result"))?,
                Rep::Dec,
            ));
        }
        if (cap || self.is_wide(value)) && rep == Rep::Int {
            match op {
                MirUnOp::Neg => return Ok((self.wide_negate(value)?, Rep::Int)),
                MirUnOp::BitNot => return Ok((self.wide_bit_not(value)?, Rep::Int)),
                _ => {}
            }
        }
        let value = if rep == Rep::Int {
            self.narrow(value)?
        } else {
            value
        };
        match (op, rep) {
            (MirUnOp::Neg, Rep::Int) => {
                let zero = self.builder.ins().iconst(types::I64, 0);
                Ok((self.checked_sub(zero, value)?, Rep::Int))
            }
            (MirUnOp::Neg, Rep::Float) => Ok((self.builder.ins().fneg(value), Rep::Float)),
            (MirUnOp::Not, Rep::Bool) => {
                let one = self.builder.ins().iconst(types::I8, 1);
                Ok((self.builder.ins().bxor(value, one), Rep::Bool))
            }
            (MirUnOp::IsNil | MirUnOp::IsNotNil, Rep::Opt) => {
                let zero = self.builder.ins().iconst(types::I64, 0);
                let cc = if op == MirUnOp::IsNil {
                    IntCC::Equal
                } else {
                    IntCC::NotEqual
                };
                Ok((self.builder.ins().icmp(cc, value, zero), Rep::Bool))
            }
            (MirUnOp::IsNil | MirUnOp::IsNotNil, _) => Ok((
                self.builder
                    .ins()
                    .iconst(types::I8, i64::from(op == MirUnOp::IsNotNil)),
                Rep::Bool,
            )),
            (MirUnOp::Sqrt, Rep::Float | Rep::Int) => {
                let number = if rep == Rep::Int {
                    self.builder.ins().fcvt_from_sint(types::F64, value)
                } else {
                    value
                };
                let zero = self.builder.ins().f64const(0.0);
                let valid = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::GreaterThanOrEqual, number, zero);
                let one = self.builder.ins().iconst(types::I8, 1);
                let invalid = self.builder.ins().bxor(valid, one);
                self.trap_if(invalid, trap_text::SQRT_OF_NEGATIVE_FLOAT)?;
                Ok((self.builder.ins().sqrt(number), Rep::Float))
            }
            (MirUnOp::Exp | MirUnOp::Log, Rep::Float | Rep::Int) => self.exp_log(op, value, rep),
            (MirUnOp::BitNot, Rep::Int) => Ok((self.builder.ins().bnot(value), Rep::Int)),
            (MirUnOp::BitNot, Rep::Bits(width)) => {
                let mask = self.builder.ins().iconst(types::I64, width.mask_i64());
                Ok((self.builder.ins().bxor(value, mask), Rep::Bits(width)))
            }
            (MirUnOp::BitNot, Rep::Pages) => {
                let op = self.builder.ins().iconst(types::I32, 3);
                let result = self
                    .call_runtime(&abi::PAGES_BITOP, &[op, value, value])?
                    .ok_or_else(|| Decline::new("pages bitnot result"))?;
                Ok((result, Rep::Pages))
            }
            _ => Err(crate::lower::decline_not_yet!(
                "unary_operation_on",
                format!("unary operation {op:?} on {rep:?}")
            )),
        }
    }

    /// Guard log domain and non-finite runtime results.
    pub(super) fn exp_log(&mut self, op: MirUnOp, value: Value, rep: Rep) -> Lowered<(Value, Rep)> {
        let number = if rep == Rep::Int {
            self.builder.ins().fcvt_from_sint(types::F64, value)
        } else {
            value
        };
        let logarithm = op == MirUnOp::Log;
        if logarithm {
            let zero = self.builder.ins().f64const(0.0);
            let positive = self.builder.ins().fcmp(FloatCC::GreaterThan, number, zero);
            let one = self.builder.ins().iconst(types::I8, 1);
            let invalid = self.builder.ins().bxor(positive, one);
            self.trap_if(invalid, trap_text::LOG_REQUIRES_POSITIVE_INPUT)?;
        }
        // exp and log are the same libm calls the runtime's MATH_F64 arms
        // make, so the direct imports keep the results bit-identical while
        // dropping the arena argument.
        let result = if logarithm {
            self.call_libm_unary("log", number)?
        } else {
            self.call_libm_unary("exp", number)?
        };
        let magnitude = self.builder.ins().fabs(result);
        let infinity = self.builder.ins().f64const(f64::INFINITY);
        let finite = self
            .builder
            .ins()
            .fcmp(FloatCC::LessThan, magnitude, infinity);
        let one = self.builder.ins().iconst(types::I8, 1);
        let trap = self.builder.ins().bxor(finite, one);
        self.trap_if(
            trap,
            if logarithm {
                trap_text::LOG_NON_FINITE_RESULT
            } else {
                trap_text::EXP_OVERFLOW
            },
        )?;
        Ok((result, Rep::Float))
    }

    /// Exact/handle arithmetic precedes narrowing and optional/structural/bits cases.
    pub(super) fn binary(
        &mut self,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
        result: Rep,
        cap: bool,
        narrow: bool,
    ) -> Lowered<(Value, Rep)> {
        let division_failure =
            if self.operand_word_width(lhs).is_some() || self.operand_word_width(rhs).is_some() {
                trap_text::MODULUS_DIVISION_FAILED
            } else {
                trap_text::NUMERUS_DIVISION_FAILED
            };
        // Word-origin tags retain the ordinary exact arithmetic and strength reductions.
        let word_remainder = matches!(op, MirBinOp::ModWord(_));
        let op = op.without_word_route();
        let constant_divisor = positive_divisor(rhs);
        // Two 64-bit unsigned operands have exact native `udiv`/`urem`/`umulhi`
        // lowerings without routing through the `i128` wide_arithmetic fallback.
        if !word_remainder
            && matches!(op, MirBinOp::Div | MirBinOp::Mod | MirBinOp::Mul)
            && self.u64_sized_operand(lhs)
            && self.u64_sized_operand(rhs)
            && (cap || matches!(op, MirBinOp::Div | MirBinOp::Mod))
        {
            let (a, a_rep) = self.scalar_pattern(lhs)?;
            let (b, b_rep) = self.scalar_pattern(rhs)?;
            if a_rep == Rep::Int && b_rep == Rep::Int && !self.is_wide(a) && !self.is_wide(b) {
                let value = match op {
                    MirBinOp::Div | MirBinOp::Mod => {
                        self.unsigned_div_with_message(a, b, op == MirBinOp::Mod, division_failure)?
                    }
                    MirBinOp::Mul => {
                        let hi = self.builder.ins().umulhi(a, b);
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let overflow = self.builder.ins().icmp(IntCC::NotEqual, hi, zero);
                        self.trap_if(overflow, trap_text::NUMERUS_OVERFLOW)?;
                        self.builder.ins().imul(a, b)
                    }
                    _ => unreachable!(),
                };
                return Ok((self.builder.ins().uextend(types::I128, value), Rep::Int));
            }
        }
        let (mut a, a_rep) = self.scalar_wide(lhs)?;
        let (mut b, b_rep) = self.scalar_wide(rhs)?;
        let modular_operand = [lhs, rhs].into_iter().any(|operand| {
            self.operand_type(operand)
                .is_ok_and(|ty| self.word_reduction(ty).is_some())
        });
        if matches!((a_rep, b_rep), (Rep::Inf, Rep::Dec) | (Rep::Dec, Rep::Inf))
            && matches!(
                op,
                MirBinOp::Eq
                    | MirBinOp::NotEq
                    | MirBinOp::Lt
                    | MirBinOp::Gt
                    | MirBinOp::LtEq
                    | MirBinOp::GtEq
            )
        {
            return self.inf_dec_compare(op, (a, a_rep), (b, b_rep));
        }
        if matches!(
            (a_rep, b_rep),
            (Rep::Inf, Rep::Float) | (Rep::Float, Rep::Inf)
        ) && matches!(
            op,
            MirBinOp::Eq
                | MirBinOp::NotEq
                | MirBinOp::Lt
                | MirBinOp::Gt
                | MirBinOp::LtEq
                | MirBinOp::GtEq
        ) {
            return self.inf_float_compare(op, (a, a_rep), (b, b_rep));
        }
        if (a_rep == Rep::Dec || b_rep == Rep::Dec || result == Rep::Dec)
            && op != MirBinOp::Coalesce
            && a_rep != Rep::Opt
            && b_rep != Rep::Opt
        {
            if matches!(
                op,
                MirBinOp::Eq
                    | MirBinOp::NotEq
                    | MirBinOp::Lt
                    | MirBinOp::Gt
                    | MirBinOp::LtEq
                    | MirBinOp::GtEq
            ) && (a_rep == Rep::Inf || b_rep == Rep::Inf)
            {
                return self.inf_dec_compare(op, (a, a_rep), (b, b_rep));
            }
            return self.dec_binary(op, (a, a_rep), (b, b_rep));
        }
        if a_rep == Rep::Ins && b_rep == Rep::Ins {
            return self.instant_compare(op, a, b);
        }
        if matches!(op, MirBinOp::Div | MirBinOp::Mod)
            && [lhs, rhs].into_iter().any(|operand| {
                self.operand_type(operand).is_ok_and(|ty| {
                    matches!(
                        resolve(self.state.input.types, ty.semantic_id()),
                        Type::ModularWord(_)
                    )
                })
            })
            && b_rep == Rep::Int
        {
            let zero = if self.is_wide(b) {
                self.wide_const(0)
            } else {
                self.builder.ins().iconst(types::I64, 0)
            };
            let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
            self.trap_if(is_zero, trap_text::MODULUS_DIVISION_FAILED)?;
        }
        if matches!(
            (a_rep, b_rep),
            (Rep::Int | Rep::Inf, Rep::Float) | (Rep::Float, Rep::Int | Rep::Inf)
        ) {
            return self.int_float_compare(op, (a, a_rep), (b, b_rep));
        }
        if (a_rep == Rep::Inf || b_rep == Rep::Inf || result == Rep::Inf)
            && op != MirBinOp::Coalesce
            && a_rep != Rep::Opt
            && b_rep != Rep::Opt
        {
            return self.inf_binary(op, (a, a_rep), (b, b_rep));
        }
        if result == Rep::Int
            && (matches!(a_rep, Rep::WideInt(_)) || matches!(b_rep, Rep::WideInt(_)))
            && a_rep != Rep::Opt
            && b_rep != Rep::Opt
            && op == MirBinOp::Mod
        {
            if modular_operand || word_remainder {
                let divisor = self.inf_operand(b, b_rep)?;
                let zero = self.builder.ins().iconst(types::I64, 0);
                let zero = self.inf_operand(zero, Rep::Int)?;
                let order = self
                    .call_runtime(&abi::INF_COMPARE, &[divisor, zero])?
                    .ok_or_else(|| Decline::new("wide remainder divisor"))?;
                let is_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, order, 0);
                self.trap_if(is_zero, trap_text::MODULUS_DIVISION_FAILED)?;
            }
            return self.wide_limbs_int_remainder((a, a_rep), (b, b_rep));
        }
        if (matches!(a_rep, Rep::WideInt(_))
            || matches!(b_rep, Rep::WideInt(_))
            || matches!(result, Rep::WideInt(_)))
            && op != MirBinOp::Coalesce
            && a_rep != Rep::Opt
            && b_rep != Rep::Opt
        {
            return self.wide_limbs_binary(op, (a, a_rep), (b, b_rep), result);
        }
        if let Rep::Bits(width) = a_rep
            && width.is_wide()
            && op != MirBinOp::Coalesce
            && b_rep != Rep::Opt
        {
            return self.wide_bits_binary(op, a, (b, b_rep), width);
        }
        if modular_operand
            && matches!(op, MirBinOp::Div | MirBinOp::Mod)
            && a_rep == Rep::Int
            && b_rep == Rep::Int
        {
            // Modular values are already reduced by their typed stores. Keep this operation exact;
            // only the modular result path (`word_value`) or a later wrapping store reduces it.
            // Retain the modular-origin zero-divisor diagnostic without changing nonzero operands.
            let zero = if self.is_wide(b) {
                self.wide_const(0)
            } else {
                self.builder.ins().iconst(types::I64, 0)
            };
            let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
            self.trap_if(is_zero, trap_text::MODULUS_DIVISION_FAILED)?;
            return self.int_binary(op, a, b, cap, division_failure, constant_divisor);
        }
        if matches!(
            (a_rep, b_rep),
            (Rep::Int, Rep::Float) | (Rep::Float, Rep::Int)
        ) {
            return self.int_float_compare(op, (a, a_rep), (b, b_rep));
        }
        let exact = a_rep == Rep::Int && b_rep == Rep::Int;
        if exact && op != MirBinOp::Coalesce {
            if !self.is_wide(a)
                && !self.is_wide(b)
                && let Some(shift) = positive_power_of_two_shift(rhs)
            {
                let computed = match op {
                    MirBinOp::Div => self.builder.ins().sshr_imm_u(a, i64::from(shift)),
                    MirBinOp::Mod => {
                        let mask = self.builder.ins().iconst(types::I64, (1i64 << shift) - 1);
                        self.builder.ins().band(a, mask)
                    }
                    _ => {
                        return self.int_binary(op, a, b, cap, division_failure, constant_divisor);
                    }
                };
                return Ok((computed, Rep::Int));
            }
            return self.int_binary(op, a, b, cap, division_failure, constant_divisor);
        }
        if a_rep == Rep::Int {
            a = self.narrow(a)?;
        }
        if b_rep == Rep::Int {
            b = self.narrow(b)?;
        }
        if op == MirBinOp::Coalesce {
            return self.coalesce((a, a_rep), (b, b_rep), result);
        }
        if (a_rep == Rep::Opt || b_rep == Rep::Opt) && matches!(op, MirBinOp::Eq | MirBinOp::NotEq)
        {
            let a = self.coerce(a, a_rep, Rep::Opt)?;
            let b = self.coerce(b, b_rep, Rep::Opt)?;
            let same = self
                .call_runtime(&abi::OPT_EQ, &[a, b])?
                .ok_or_else(|| Decline::new("optional equality result"))?;
            if op == MirBinOp::Eq {
                return Ok((same, Rep::Bool));
            }
            let one = self.builder.ins().iconst(types::I8, 1);
            return Ok((self.builder.ins().bxor(same, one), Rep::Bool));
        }
        if matches!(
            (a_rep, b_rep),
            (Rep::Record, Rep::Record)
                | (Rep::List, Rep::List)
                | (Rep::PackedBytes, Rep::PackedBytes)
                | (Rep::Matrix, Rep::Matrix)
                | (Rep::Tuple, Rep::Tuple)
                | (Rep::Map, Rep::Map)
        ) && matches!(op, MirBinOp::Eq | MirBinOp::NotEq)
        {
            if a_rep == Rep::Map {
                return self.map_structural_equal(op, a, b, lhs, rhs);
            }
            return self.structural_equal(op, a, b, a_rep);
        }
        if let Some(width) = [a_rep, b_rep, result]
            .into_iter()
            .find_map(|rep| match rep {
                Rep::Bits(width) => Some(width),
                _ => None,
            })
        {
            return self.bits_binary(op, (lhs, a, a_rep), (rhs, b, b_rep), width);
        }
        if a_rep != b_rep {
            return Err(Decline::new("mixed-representation operands"));
        }
        match a_rep {
            Rep::Int => self.int_binary(op, a, b, cap, division_failure, constant_divisor),
            Rep::Float => self.float_binary(op, a, b, narrow),
            Rep::Bool => self.bool_binary(op, a, b),
            Rep::Text => self.text_binary(op, a, b),
            Rep::Pages => {
                self.buffer_binary(op, a, b, &abi::PAGES_EQ, &abi::PAGES_BITOP, Rep::Pages)
            }
            Rep::Complex => match op {
                MirBinOp::Eq | MirBinOp::NotEq => {
                    let code = self
                        .builder
                        .ins()
                        .iconst(types::I32, i64::from(op == MirBinOp::NotEq));
                    let out = self
                        .call_runtime(&abi::COMPLEX_CMP, &[code, a, b])?
                        .ok_or_else(|| Decline::new("complex eq result"))?;
                    Ok((out, Rep::Bool))
                }
                MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div => {
                    // Plain complex arithmetic through the same runtime call
                    // `MirIntrinsic::Complex` uses (call.rs); the operand's declared
                    // component format selects f32 or f64 rounding.
                    let format = [lhs, rhs].into_iter().find_map(|operand| {
                        self.operand_type(operand).ok().and_then(|ty| {
                            self.state
                                .input
                                .types
                                .complex_float_format(ty.semantic_id())
                        })
                    });
                    let format =
                        format.ok_or_else(|| Decline::new("complex binary operand type"))?;
                    let code = match op {
                        MirBinOp::Add => 0,
                        MirBinOp::Sub => 1,
                        MirBinOp::Mul => 2,
                        MirBinOp::Div => 3,
                        _ => return Err(Decline::new("unexpected complex binary op")),
                    };
                    let code_val = self.builder.ins().iconst(types::I32, code);
                    let fmt = self
                        .builder
                        .ins()
                        .iconst(types::I32, Self::pack_float_format(format));
                    let out = self
                        .call_runtime(&abi::COMPLEX_BINARY, &[code_val, a, b, fmt])?
                        .ok_or_else(|| Decline::new("complex binary result"))?;
                    Ok((out, Rep::Complex))
                }
                _ => Err(crate::lower::decline_not_yet!(
                    "complex_binary_operation",
                    "binary operation on complex values"
                )),
            },
            Rep::Regex
            | Rep::Match
            | Rep::Dec
            | Rep::Inf
            | Rep::WideInt(_)
            | Rep::Ins
            | Rep::Bits(_)
            | Rep::List
            | Rep::PackedBytes
            | Rep::Matrix
            | Rep::ByteView
            | Rep::ByteRef
            | Rep::Record
            | Rep::Opt
            | Rep::Map
            | Rep::Set
            | Rep::Func
            | Rep::Tuple
            | Rep::Tensor
            | Rep::Unit => Err(Decline::new(format!(
                "operands of {a_rep:?} representation"
            ))),
        }
    }

    /// Use instant runtime ordering; arithmetic declines.
    pub(super) fn instant_compare(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
    ) -> Lowered<(Value, Rep)> {
        let cc = match op {
            MirBinOp::Eq => IntCC::Equal,
            MirBinOp::NotEq => IntCC::NotEqual,
            MirBinOp::Lt => IntCC::SignedLessThan,
            MirBinOp::Gt => IntCC::SignedGreaterThan,
            MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
            MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "instant_operation",
                    "instant operation"
                ));
            }
        };
        let order = self
            .call_runtime(&abi::INS_COMPARE, &[a, b])?
            .ok_or_else(|| Decline::new("instant comparison result"))?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        Ok((self.builder.ins().icmp(cc, order, zero), Rep::Bool))
    }

    /// Use map equality independently of ledger equality and invert for inequality.
    pub(super) fn map_structural_equal(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
        lhs: &MirOperand,
        rhs: &MirOperand,
    ) -> Lowered<(Value, Rep)> {
        let left_ty = self.operand_type(lhs)?;
        let right_ty = self.operand_type(rhs)?;
        let left_ledger = matches!(
            resolve(self.state.input.types, left_ty.semantic_id()),
            Type::Ledger(..)
        );
        let right_ledger = matches!(
            resolve(self.state.input.types, right_ty.semantic_id()),
            Type::Ledger(..)
        );
        if left_ledger != right_ledger {
            return Err(crate::lower::decline_not_yet!(
                "mixed_map_and_ledger_equality",
                "mixed map and ledger equality"
            ));
        }
        let symbol = if left_ledger {
            &abi::LEDGER_EQ
        } else {
            &abi::MAP_EQ
        };
        let same = self
            .call_runtime(symbol, &[a, b])?
            .ok_or_else(|| Decline::new("map equality result"))?;
        if op == MirBinOp::Eq {
            return Ok((same, Rep::Bool));
        }
        let one = self.builder.ins().iconst(types::I8, 1);
        Ok((self.builder.ins().bxor(same, one), Rep::Bool))
    }

    /// Recursive record/list/tuple equality; invert for inequality.
    pub(super) fn structural_equal(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
        a_rep: Rep,
    ) -> Lowered<(Value, Rep)> {
        let symbol = match a_rep {
            Rep::Record => &abi::RECORD_EQ,
            Rep::Matrix => &abi::MATRIX_EQ,
            Rep::PackedBytes => &abi::PACKED_BYTE_LIST_EQ,
            _ => &abi::LIST_EQ,
        };
        let same = self
            .call_runtime(symbol, &[a, b])?
            .ok_or_else(|| Decline::new("structural equality result"))?;
        if op == MirBinOp::Eq {
            return Ok((same, Rep::Bool));
        }
        let one = self.builder.ins().iconst(types::I8, 1);
        Ok((self.builder.ins().bxor(same, one), Rep::Bool))
    }

    /// Keep required arithmetic wide; guard narrow overflow.
    pub(super) fn int_binary(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
        cap: bool,
        division_failure: &'static str,
        constant_divisor: Option<i64>,
    ) -> Lowered<(Value, Rep)> {
        // Operand width matters: `(max + 1) % 1000` has a narrow result type but a wide dividend.
        // Exact integer division can produce `2^63` from two `i64` inputs, so even a
        // narrow-typed result must stay on the wide path until its typed store checks it.
        if wide::arithmetic(op)
            && (cap
                || self.is_wide(a)
                || self.is_wide(b)
                || matches!(op, MirBinOp::Div | MirBinOp::Mod))
        {
            return Ok((
                self.wide_arithmetic_with_message(op, a, b, division_failure, constant_divisor)?,
                Rep::Int,
            ));
        }
        let compare = |this: &mut Self, cc: IntCC| (this.wide_compare(cc, a, b), Rep::Bool);
        Ok(match op {
            MirBinOp::Add => (self.checked_add(a, b)?, Rep::Int),
            MirBinOp::Sub => (self.checked_sub(a, b)?, Rep::Int),
            MirBinOp::Mul => (self.checked_mul(a, b)?, Rep::Int),
            MirBinOp::Div => (
                self.floor_div_with_message(a, b, false, division_failure, constant_divisor)?,
                Rep::Int,
            ),
            MirBinOp::Mod => (
                self.floor_div_with_message(a, b, true, division_failure, constant_divisor)?,
                Rep::Int,
            ),
            MirBinOp::BitAnd => (self.builder.ins().band(a, b), Rep::Int),
            MirBinOp::BitOr => (self.builder.ins().bor(a, b), Rep::Int),
            MirBinOp::BitXor => (self.builder.ins().bxor(a, b), Rep::Int),
            MirBinOp::Shl => (self.int_shift_left(a, b)?, Rep::Int),
            MirBinOp::Shr => (self.int_shift_right(a, b)?, Rep::Int),
            MirBinOp::Eq => compare(self, IntCC::Equal),
            MirBinOp::NotEq => compare(self, IntCC::NotEqual),
            MirBinOp::Lt => compare(self, IntCC::SignedLessThan),
            MirBinOp::Gt => compare(self, IntCC::SignedGreaterThan),
            MirBinOp::LtEq => compare(self, IntCC::SignedLessThanOrEqual),
            MirBinOp::GtEq => compare(self, IntCC::SignedGreaterThanOrEqual),
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "integer_operation",
                    "integer operation"
                ));
            }
        })
    }

    /// Negative counts and shifts whose mathematical result exceeds i64 trap.
    pub(super) fn int_shift_left(&mut self, a: Value, count: Value) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, count, zero);
        self.trap_if(negative, trap_text::NEGATIVE_SHIFT_COUNT)?;
        let limit = self.builder.ins().iconst(types::I64, 63);
        let large = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, count, limit);
        // -1 << 63 is exactly i64::MIN, although 2^63 has no positive i64 carrier.
        let at_sign_bit = self.builder.ins().icmp(IntCC::Equal, count, limit);
        let minus_one = self.builder.ins().iconst(types::I64, -1);
        let is_minus_one = self.builder.ins().icmp(IntCC::Equal, a, minus_one);
        let min_result = self.builder.ins().band(at_sign_bit, is_minus_one);
        let one = self.builder.ins().iconst(types::I64, 1);
        let moved = self.builder.ins().ishl(one, count);
        let power = self.builder.ins().select(large, zero, moved);
        let (product, overflow) = self.builder.ins().smul_overflow(a, power);
        let nonzero = self.builder.ins().icmp(IntCC::NotEqual, a, zero);
        let exceptional = self.builder.ins().bnot(min_result);
        let too_far = self.builder.ins().band(large, nonzero);
        let too_far = self.builder.ins().band(too_far, exceptional);
        let failed = self.builder.ins().bor(overflow, too_far);
        self.overflow_guard(failed)?;
        let min = self.builder.ins().iconst(types::I64, i64::MIN);
        Ok(self.builder.ins().select(min_result, min, product))
    }

    /// Floor power-of-two division; negative counts trap, clamp to 63.
    pub(super) fn int_shift_right(&mut self, a: Value, count: Value) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, count, zero);
        self.trap_if(negative, trap_text::NEGATIVE_SHIFT_COUNT)?;
        let limit = self.builder.ins().iconst(types::I64, 63);
        let clamped = self.builder.ins().umin(count, limit);
        Ok(self.builder.ins().sshr(a, clamped))
    }

    /// Narrow arithmetic, not comparisons, rounds via binary32. Separate multiply/add instructions
    /// do not request fusion.
    pub(super) fn float_binary(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
        narrow: bool,
    ) -> Lowered<(Value, Rep)> {
        if narrow
            && matches!(
                op,
                MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div | MirBinOp::Mod
            )
        {
            let a = self.round_f32(a);
            let b = self.round_f32(b);
            let computed = match op {
                MirBinOp::Add => self.builder.ins().fadd(a, b),
                MirBinOp::Sub => self.builder.ins().fsub(a, b),
                MirBinOp::Mul => self.builder.ins().fmul(a, b),
                MirBinOp::Div => self.builder.ins().fdiv(a, b),
                _ => self.float_floor_rem(a, b)?,
            };
            return Ok((self.round_f32(computed), Rep::Float));
        }
        let compare = |this: &mut Self, cc: FloatCC| (this.builder.ins().fcmp(cc, a, b), Rep::Bool);
        Ok(match op {
            MirBinOp::Add => (self.builder.ins().fadd(a, b), Rep::Float),
            MirBinOp::Sub => (self.builder.ins().fsub(a, b), Rep::Float),
            MirBinOp::Mul => (self.builder.ins().fmul(a, b), Rep::Float),
            MirBinOp::Div => (self.builder.ins().fdiv(a, b), Rep::Float),
            MirBinOp::Mod => (self.float_floor_rem(a, b)?, Rep::Float),
            MirBinOp::Eq => compare(self, FloatCC::Equal),
            MirBinOp::NotEq => compare(self, FloatCC::NotEqual),
            MirBinOp::Lt => compare(self, FloatCC::LessThan),
            MirBinOp::Gt => compare(self, FloatCC::GreaterThan),
            MirBinOp::LtEq => compare(self, FloatCC::LessThanOrEqual),
            MirBinOp::GtEq => compare(self, FloatCC::GreaterThanOrEqual),
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "float_operation",
                    format!("float operation {op:?}")
                ));
            }
        })
    }

    /// Correct `fmod` to divisor-sign remainder, including signed zero.
    pub(super) fn float_floor_rem(&mut self, a: Value, b: Value) -> Lowered<Value> {
        let rest = self
            .call_runtime(&abi::FLOAT_REM, &[a, b])?
            .ok_or_else(|| Decline::new("float remainder result"))?;
        let zero = self.builder.ins().f64const(0.0);
        let exact = self.builder.ins().fcmp(FloatCC::Equal, rest, zero);
        let signed_zero = self.builder.ins().fcopysign(zero, b);
        let rest_negative = self.builder.ins().fcmp(FloatCC::LessThan, rest, zero);
        let divisor_negative = self.builder.ins().fcmp(FloatCC::LessThan, b, zero);
        let differ = self.builder.ins().bxor(rest_negative, divisor_negative);
        let shifted = self.builder.ins().fadd(rest, b);
        let adjusted = self.builder.ins().select(differ, shifted, rest);
        Ok(self.builder.ins().select(exact, signed_zero, adjusted))
    }

    /// Matching bits or range-checked integer literal pattern required.
    pub(super) fn bits_pattern(
        &mut self,
        operand: &MirOperand,
        value: Value,
        rep: Rep,
        width: BitsWidth,
    ) -> Lowered<Value> {
        match (rep, operand) {
            (Rep::Bits(have), _) if have == width => Ok(value),
            (Rep::Int, MirOperand::Constant(MirConstant::Int(literal))) => {
                Ok(self.builder.ins().iconst(types::I64, *literal))
            }
            (Rep::Int, MirOperand::Constant(MirConstant::UInt(literal))) => Ok(self
                .builder
                .ins()
                .iconst(types::I64, i64::from_ne_bytes(literal.to_ne_bytes()))),
            _ => Err(Decline::new("mixed-representation operands")),
        }
    }

    /// Mask/compare at width; negative shifts trap, oversized shifts yield zero.
    pub(super) fn bits_binary(
        &mut self,
        op: MirBinOp,
        lhs: (&MirOperand, Value, Rep),
        rhs: (&MirOperand, Value, Rep),
        width: BitsWidth,
    ) -> Lowered<(Value, Rep)> {
        let bits = i64::from(width.bits());
        let mask = width.mask_i64();
        let a = self.bits_pattern(lhs.0, lhs.1, lhs.2, width)?;
        if matches!(op, MirBinOp::Shl | MirBinOp::Shr) {
            if rhs.2 != Rep::Int {
                return Err(Decline::new("shift count representation"));
            }
            let count = rhs.1;
            let negative = {
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().icmp(IntCC::SignedLessThan, count, zero)
            };
            self.trap_if(negative, trap_text::NEGATIVE_SHIFT_COUNT)?;
            let limit = self.builder.ins().iconst(types::I64, bits);
            let inside = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, count, limit);
            let shifted = if op == MirBinOp::Shl {
                let moved = self.builder.ins().ishl(a, count);
                let mask = self.builder.ins().iconst(types::I64, mask);
                self.builder.ins().band(moved, mask)
            } else {
                self.builder.ins().ushr(a, count)
            };
            let zero = self.builder.ins().iconst(types::I64, 0);
            let result = self.builder.ins().select(inside, shifted, zero);
            return Ok((result, Rep::Bits(width)));
        }
        let b = self.bits_pattern(rhs.0, rhs.1, rhs.2, width)?;
        let compare = |this: &mut Self, cc: IntCC| (this.builder.ins().icmp(cc, a, b), Rep::Bool);
        Ok(match op {
            MirBinOp::BitAnd => (self.builder.ins().band(a, b), Rep::Bits(width)),
            MirBinOp::BitOr => (self.builder.ins().bor(a, b), Rep::Bits(width)),
            MirBinOp::BitXor => (self.builder.ins().bxor(a, b), Rep::Bits(width)),
            MirBinOp::Eq => compare(self, IntCC::Equal),
            MirBinOp::NotEq => compare(self, IntCC::NotEqual),
            MirBinOp::Lt => compare(self, IntCC::UnsignedLessThan),
            MirBinOp::Gt => compare(self, IntCC::UnsignedGreaterThan),
            MirBinOp::LtEq => compare(self, IntCC::UnsignedLessThanOrEqual),
            MirBinOp::GtEq => compare(self, IntCC::UnsignedGreaterThanOrEqual),
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "bits_operation",
                    "bits operation"
                ));
            }
        })
    }

    /// Multi-word / page-buffer equality and word-wise bitwise operations.
    pub(super) fn buffer_binary(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
        eq_sym: &'static abi::RuntimeSymbol,
        bitop_sym: &'static abi::RuntimeSymbol,
        result_rep: Rep,
    ) -> Lowered<(Value, Rep)> {
        match op {
            MirBinOp::Eq | MirBinOp::NotEq => {
                let eq = self
                    .call_runtime(eq_sym, &[a, b])?
                    .ok_or_else(|| Decline::new("buffer equality result"))?;
                if op == MirBinOp::NotEq {
                    let one = self.builder.ins().iconst(types::I8, 1);
                    Ok((self.builder.ins().bxor(eq, one), Rep::Bool))
                } else {
                    Ok((eq, Rep::Bool))
                }
            }
            MirBinOp::BitAnd | MirBinOp::BitOr | MirBinOp::BitXor => {
                let code = if op == MirBinOp::BitAnd {
                    0
                } else if op == MirBinOp::BitOr {
                    1
                } else {
                    2
                };
                let op_val = self.builder.ins().iconst(types::I32, code);
                let result = self
                    .call_runtime(bitop_sym, &[op_val, a, b])?
                    .ok_or_else(|| Decline::new("buffer bitop result"))?;
                Ok((result, result_rep))
            }
            _ => Err(crate::lower::decline_not_yet!(
                "pages_operation",
                "pages operation"
            )),
        }
    }

    /// Use runtime concatenation/equality/ordering; refuse operations without a text ABI.
    pub(super) fn text_binary(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
    ) -> Lowered<(Value, Rep)> {
        let equal = |this: &mut Self| -> Lowered<Value> {
            this.call_runtime(&abi::TEXT_EQ, &[a, b])?
                .ok_or_else(|| Decline::new("text equality result"))
        };
        let order = |this: &mut Self, cc: IntCC| -> Lowered<(Value, Rep)> {
            let ordering = this
                .call_runtime(&abi::TEXT_CMP, &[a, b])?
                .ok_or_else(|| Decline::new("text ordering result"))?;
            let zero = this.builder.ins().iconst(types::I64, 0);
            Ok((this.builder.ins().icmp(cc, ordering, zero), Rep::Bool))
        };
        match op {
            MirBinOp::Add => {
                let joined = self
                    .call_runtime(&abi::TEXT_CONCAT, &[a, b])?
                    .ok_or_else(|| Decline::new("text concat result"))?;
                Ok((joined, Rep::Text))
            }
            MirBinOp::Eq => Ok((equal(self)?, Rep::Bool)),
            MirBinOp::NotEq => {
                let same = equal(self)?;
                let one = self.builder.ins().iconst(types::I8, 1);
                Ok((self.builder.ins().bxor(same, one), Rep::Bool))
            }
            MirBinOp::Lt => order(self, IntCC::SignedLessThan),
            MirBinOp::Gt => order(self, IntCC::SignedGreaterThan),
            MirBinOp::LtEq => order(self, IntCC::SignedLessThanOrEqual),
            MirBinOp::GtEq => order(self, IntCC::SignedGreaterThanOrEqual),
            _ => Err(crate::lower::decline_not_yet!(
                "text_operation",
                "text operation"
            )),
        }
    }

    /// Already-evaluated operands: short-circuit CFG belongs upstream.
    pub(super) fn bool_binary(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
    ) -> Lowered<(Value, Rep)> {
        Ok(match op {
            MirBinOp::And => (self.builder.ins().band(a, b), Rep::Bool),
            MirBinOp::Or => (self.builder.ins().bor(a, b), Rep::Bool),
            MirBinOp::Eq => (self.builder.ins().icmp(IntCC::Equal, a, b), Rep::Bool),
            MirBinOp::NotEq => (self.builder.ins().icmp(IntCC::NotEqual, a, b), Rep::Bool),
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "bool_operation",
                    "bool operation"
                ));
            }
        })
    }

    /// Emit a cold trap edge for a named built-in fault, then continue in a
    /// fresh block: the line is the fault's coded `error[ERRnnn]: <text>` form.
    /// A site whose fault shares its sentence with another variant (a shift
    /// count that leaves the exact range reports the overflow text) names its
    /// [`Trap`] here instead of passing the shared sentence to [`Self::trap_if`].
    pub(super) fn trap_fault_if(&mut self, flag: Value, trap: Trap) -> Lowered<()> {
        let code = trap
            .fault_code()
            .ok_or_else(|| Decline::new("fault has no code"))?;
        let text = trap.text();
        let trap_block = self.builder.create_block();
        self.builder.set_cold_block(trap_block);
        let next = self.builder.create_block();
        self.builder.ins().brif(flag, trap_block, &[], next, &[]);
        self.builder.switch_to_block(trap_block);
        let code_pointer = self.static_text_pointer(code.as_bytes())?;
        let code_length = self.text_length(code.len());
        let message = self.static_text_pointer(text.as_bytes())?;
        let length = self.text_length(text.len());
        let reference = self.runtime_ref(&abi::TRAP_FAULT)?;
        let arena = self.abi.arena();
        self.builder.ins().call(
            reference,
            &[arena, code_pointer, code_length, message, length],
        );
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// A module-level data address holding `bytes` for the rest of the run.
    fn static_text_pointer(&mut self, bytes: &[u8]) -> Lowered<Value> {
        let data = self.state.string_data(bytes)?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        Ok(self.builder.ins().symbol_value(self.state.pointer, global))
    }

    /// The byte length of `text` as an `I64` value.
    fn text_length(&mut self, text: usize) -> Value {
        self.builder
            .ins()
            .iconst(types::I64, i64::try_from(text).unwrap_or(0))
    }

    /// Emit a cold message-reporting trap edge, then continue in a fresh block.
    pub(super) fn trap_if(&mut self, flag: Value, message: &str) -> Lowered<()> {
        let trap = self.builder.create_block();
        self.builder.set_cold_block(trap);
        let next = self.builder.create_block();
        self.builder.ins().brif(flag, trap, &[], next, &[]);
        self.builder.switch_to_block(trap);
        let data = self.state.string_data(message.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(message.len()).unwrap_or(0));
        let reference = self.runtime_ref(&abi::TRAP)?;
        let arena = self.abi.arena();
        self.builder
            .ins()
            .call(reference, &[arena, pointer, length]);
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Guard signed-add overflow before narrow storage.
    pub(super) fn checked_add(&mut self, a: Value, b: Value) -> Lowered<Value> {
        let (result, flag) = self.builder.ins().sadd_overflow(a, b);
        self.overflow_guard(flag)?;
        Ok(result)
    }

    /// Guard signed-subtract overflow before narrow storage.
    pub(super) fn checked_sub(&mut self, a: Value, b: Value) -> Lowered<Value> {
        let (result, flag) = self.builder.ins().ssub_overflow(a, b);
        self.overflow_guard(flag)?;
        Ok(result)
    }

    /// Guard signed-multiply overflow before narrow storage.
    pub(super) fn checked_mul(&mut self, a: Value, b: Value) -> Lowered<Value> {
        let (result, flag) = self.builder.ins().smul_overflow(a, b);
        self.overflow_guard(flag)?;
        Ok(result)
    }

    /// Emit the shared number-overflow trap.
    pub(super) fn overflow_guard(&mut self, flag: Value) -> Lowered<()> {
        self.trap_if(flag, trap_text::NUMERUS_OVERFLOW)
    }

    /// Perform floor division using a caller-specific zero-divisor diagnostic.
    pub(super) fn floor_div_with_message(
        &mut self,
        a: Value,
        b: Value,
        remainder: bool,
        zero_message: &'static str,
        constant_divisor: Option<i64>,
    ) -> Lowered<Value> {
        self.floor_div_inner(a, b, remainder, zero_message, false, constant_divisor)
    }

    /// Exact floor quotient or remainder of two `I64`s by a positive constant.
    ///
    /// Powers of two use an arithmetic shift or mask. Other divisors use the
    /// unsigned multiply-high multiplier on the dividend's magnitude and then
    /// restore the floor sign, so no hardware divide or zero/`-1` guard is emitted.
    pub(super) fn floor_div_positive_constant(
        &mut self,
        a: Value,
        divisor: i64,
        remainder: bool,
    ) -> Lowered<Value> {
        debug_assert!(divisor > 0);
        if divisor.count_ones() == 1 {
            let shift = divisor.trailing_zeros();
            return Ok(if remainder {
                let mask = self.builder.ins().iconst(types::I64, divisor - 1);
                self.builder.ins().band(a, mask)
            } else {
                self.builder.ins().sshr_imm_u(a, i64::from(shift))
            });
        }
        let zero = self.builder.ins().iconst(types::I64, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, a, zero);
        let negated = self.builder.ins().isub(zero, a);
        let magnitude = self.builder.ins().select(negative, negated, a);
        let (magic, shift, add) = unsigned_division_magic(divisor);
        let multiplier = self.builder.ins().iconst(types::I64, magic as i64);
        let high = self.builder.ins().umulhi(magnitude, multiplier);
        let quotient = if add {
            let adjusted = self.builder.ins().iadd(magnitude, high);
            self.builder.ins().ushr_imm_u(adjusted, i64::from(shift))
        } else {
            self.builder.ins().ushr_imm_u(high, i64::from(shift))
        };
        let divisor_value = self.builder.ins().iconst(types::I64, divisor);
        let product = self.builder.ins().imul(quotient, divisor_value);
        let rest = self.builder.ins().isub(magnitude, product);
        let nonzero = self.builder.ins().icmp(IntCC::NotEqual, rest, zero);
        if remainder {
            let corrected = self.builder.ins().isub(divisor_value, rest);
            let negative_rest = self.builder.ins().select(nonzero, corrected, zero);
            return Ok(self.builder.ins().select(negative, negative_rest, rest));
        }
        let bump = self.builder.ins().uextend(types::I64, nonzero);
        let sum = self.builder.ins().iadd(quotient, bump);
        let negative_quotient = self.builder.ins().isub(zero, sum);
        Ok(self
            .builder
            .ins()
            .select(negative, negative_quotient, quotient))
    }

    fn floor_div_inner(
        &mut self,
        a: Value,
        b: Value,
        remainder: bool,
        zero_message: &'static str,
        wrapping: bool,
        constant_divisor: Option<i64>,
    ) -> Lowered<Value> {
        if let Some(divisor) = constant_divisor {
            return self.floor_div_positive_constant(a, divisor, remainder);
        }
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
        self.trap_if(is_zero, zero_message)?;
        let minus_one = self.builder.ins().iconst(types::I64, -1);
        let is_minus_one = self.builder.ins().icmp(IntCC::Equal, b, minus_one);
        let one = self.builder.ins().iconst(types::I64, 1);
        let safe = self.builder.ins().select(is_minus_one, one, b);
        let quotient = self.builder.ins().sdiv(a, safe);
        let rest = self.builder.ins().srem(a, safe);
        let rest_nonzero = self.builder.ins().icmp(IntCC::NotEqual, rest, zero);
        let signs = self.builder.ins().bxor(rest, safe);
        let signs_differ = self.builder.ins().icmp(IntCC::SignedLessThan, signs, zero);
        let adjust = self.builder.ins().band(rest_nonzero, signs_differ);
        let adjust_wide = self.builder.ins().uextend(types::I64, adjust);
        let floored = self.builder.ins().isub(quotient, adjust_wide);
        let floored_rest = {
            let corrected = self.builder.ins().iadd(rest, safe);
            self.builder.ins().select(adjust, corrected, rest)
        };
        if remainder {
            // `INT_MIN % -1` is mathematically `0` and never overflows.
            return Ok(self.builder.ins().select(is_minus_one, zero, floored_rest));
        }
        let negated = if wrapping {
            self.builder.ins().ineg(a)
        } else {
            let (negated, flag) = self.builder.ins().ssub_overflow(zero, a);
            let guarded = self.builder.ins().band(flag, is_minus_one);
            self.trap_if(guarded, trap_text::NUMERUS_OVERFLOW)?;
            negated
        };
        Ok(self.builder.ins().select(is_minus_one, negated, floored))
    }
}

#[cfg(test)]
#[path = "arith_test.rs"]
mod arith_test;
