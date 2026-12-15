//! Scalar numeric, math, comparison, and tolerance collection-operation lowering.

use crate::abi;
use crate::lower::{
    Decline, FloatCC, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirCollectionOp,
    MirMathFunction, MirOperand, MirPlace, NumericWidth, Primitive, Rep, Type, Value,
    is_trapping_u64, resolve, types,
};

impl FunctionLower<'_, '_> {
    /// Rounded floats use trapping conversion to `i64`.
    pub(super) fn collection_floor_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let rounded = match op {
            MirCollectionOp::Floor => self.builder.ins().floor(handle),
            MirCollectionOp::Ceiling => self.builder.ins().ceil(handle),
            MirCollectionOp::Round => self.builder.ins().nearest(handle),
            _ => self.builder.ins().trunc(handle),
        };
        if let Some(place) = destination {
            let dest_ty = self.place_type(place)?;
            if matches!(
                self.state.input.types.get(dest_ty.semantic_id()),
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(Primitive::Float, _)
                    | Type::PolicyFloat(..)
                    | Type::RangedFloat { .. }
            ) {
                return self.finish_collection(destination, (Some(rounded), Rep::Float));
            }
        }
        let converted = self.builder.ins().fcvt_to_sint(types::I64, rounded);
        self.finish_collection(destination, (Some(converted), Rep::Int))
    }

    /// Select unchecked negation for a negative integer.
    pub(super) fn collection_absolute_int(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, handle, zero);
        let flipped = self.builder.ins().ineg(handle);
        let value = self.builder.ins().select(negative, flipped, handle);
        self.finish_collection(destination, (Some(value), Rep::Int))
    }

    /// Clear the sign without integer conversion.
    pub(super) fn collection_absolute_float(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let value = self.builder.ins().fabs(handle);
        self.finish_collection(destination, (Some(value), Rep::Float))
    }

    /// Negate a negative unbounded integer, leaving a nonnegative one as it is.
    pub(super) fn collection_absolute_inf(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let negative = self
            .call_runtime(&abi::INF_NEGATIVE, &[handle])?
            .ok_or_else(|| Decline::new("inf sign result"))?;
        let zero = self.builder.ins().iconst(types::I8, 0);
        let is_negative = self.builder.ins().icmp(IntCC::NotEqual, negative, zero);
        let flipped = self
            .call_runtime(&abi::INF_NEG, &[handle])?
            .ok_or_else(|| Decline::new("inf negation result"))?;
        let value = self.builder.ins().select(is_negative, flipped, handle);
        self.finish_collection(destination, (Some(value), Rep::Inf))
    }

    /// Absolute value of a wide integer through the fixed-limb runtime helper.
    pub(super) fn collection_absolute_wide(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
        width: radix_types::NumericWidth,
    ) -> Lowered<()> {
        let dest_width = destination
            .and_then(|place| self.place_type(place).ok())
            .and_then(
                |ty| match resolve(self.state.input.types, ty.semantic_id()) {
                    Type::SizedNumeric(Primitive::Int, w)
                    | Type::ModularWord(w)
                    | Type::SaturatingWord(w)
                    | Type::RangedInt { width: w, .. }
                    | Type::WitnessRangedInt { width: w, .. }
                        if w.is_wide_int() =>
                    {
                        Some(*w)
                    }
                    _ => None,
                },
            )
            .unwrap_or(width);
        let width_bits = dest_width
            .int_bit_width()
            .ok_or_else(|| Decline::new("wide scalar op width missing"))?;
        let out = self.alloc_wide_stack_slot(width_bits);
        let op = self.builder.ins().iconst(types::I32, 2);
        let bits = self.builder.ins().iconst(types::I32, i64::from(width_bits));
        let signed = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(dest_width.is_signed_int()));
        self.call_unrooted(&abi::WIDE_LIMBS_UNOP, &[out, op, handle, bits, signed])?;
        self.finish_collection(destination, (Some(out), Rep::WideInt(dest_width)))
    }

    /// Sign of a wide integer (`-1`, `0`, `1`) through the fixed-limb runtime helper.
    pub(super) fn collection_sign_wide(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
        width: radix_types::NumericWidth,
    ) -> Lowered<()> {
        let dest_width = destination
            .and_then(|place| self.place_type(place).ok())
            .and_then(
                |ty| match resolve(self.state.input.types, ty.semantic_id()) {
                    Type::SizedNumeric(Primitive::Int, w)
                    | Type::ModularWord(w)
                    | Type::SaturatingWord(w)
                    | Type::RangedInt { width: w, .. }
                    | Type::WitnessRangedInt { width: w, .. }
                        if w.is_wide_int() =>
                    {
                        Some(*w)
                    }
                    _ => None,
                },
            )
            .unwrap_or(width);
        let width_bits = dest_width
            .int_bit_width()
            .ok_or_else(|| Decline::new("wide scalar op width missing"))?;
        let out = self.alloc_wide_stack_slot(width_bits);
        let op = self.builder.ins().iconst(types::I32, 3);
        let bits = self.builder.ins().iconst(types::I32, i64::from(width_bits));
        let signed = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(dest_width.is_signed_int()));
        self.call_unrooted(&abi::WIDE_LIMBS_UNOP, &[out, op, handle, bits, signed])?;
        self.finish_collection(destination, (Some(out), Rep::WideInt(dest_width)))
    }

    /// The runtime's three-way inf order is already -1, 0 or 1.
    pub(super) fn collection_sign_inf(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let zero = self
            .call_runtime(&abi::INF_INT, &[zero])?
            .ok_or_else(|| Decline::new("inf zero result"))?;
        let order = self
            .call_runtime(&abi::INF_COMPARE, &[handle, zero])?
            .ok_or_else(|| Decline::new("inf sign result"))?;
        let order = self.builder.ins().sextend(types::I64, order);
        let sign = self
            .call_runtime(&abi::INF_INT, &[order])?
            .ok_or_else(|| Decline::new("inf signum result"))?;
        self.finish_collection(destination, (Some(sign), Rep::Inf))
    }

    /// Signed comparison flags produce -1/0/1.
    pub(super) fn collection_signum_int(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let positive = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, handle, zero);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, handle, zero);
        let positive = self.builder.ins().uextend(types::I64, positive);
        let negative = self.builder.ins().uextend(types::I64, negative);
        let value = self.builder.ins().isub(positive, negative);
        self.finish_collection(destination, (Some(value), Rep::Int))
    }

    /// Retain NaN and signed-zero sign, like `f64::signum`.
    pub(super) fn collection_signum_float(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let one = self.builder.ins().f64const(1.0);
        let signed = self.builder.ins().fcopysign(one, handle);
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, handle, handle);
        let value = self.builder.ins().select(nan, handle, signed);
        self.finish_collection(destination, (Some(value), Rep::Float))
    }

    /// Require matching carriers for integer/float min/max.
    pub(super) fn collection_minimum_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let [_, other] = args else {
            return Err(Decline::new("minimum arity"));
        };
        let (other, other_rep) = self.scalar_wide(other)?;
        let other = match (rep, other_rep) {
            (Rep::WideInt(_), Rep::WideInt(_)) => other,
            (Rep::WideInt(w), Rep::Int) => {
                let bits = w
                    .int_bit_width()
                    .ok_or_else(|| Decline::new("wide scalar operand width missing"))?;
                self.wide_limbs_operand(other, other_rep, bits, w.is_signed_int(), false)?
            }
            (a, b) if a == b => other,
            _ => return Err(Decline::new("minimum operand representation")),
        };
        let (handle, other) = if rep == Rep::Int && (self.is_wide(handle) || self.is_wide(other)) {
            (self.widen(handle), self.widen(other))
        } else {
            (handle, other)
        };
        let smallest = op == MirCollectionOp::Minimum;
        let picked = match (rep, smallest) {
            // The unbounded runtime's three-way order selects the exact operand.
            (Rep::Inf, _) => {
                let order = self
                    .call_runtime(&abi::INF_COMPARE, &[handle, other])?
                    .ok_or_else(|| Decline::new("inf order result"))?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let cc = if smallest {
                    IntCC::SignedGreaterThan
                } else {
                    IntCC::SignedLessThan
                };
                let take_other = self.builder.ins().icmp(cc, order, zero);
                self.builder.ins().select(take_other, other, handle)
            }
            (Rep::WideInt(_), _) => {
                let order = self
                    .call_runtime(&abi::WIDE_LIMBS_CMP, &[handle, other])?
                    .ok_or_else(|| Decline::new("wide order result"))?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let cc = if smallest {
                    IntCC::SignedGreaterThan
                } else {
                    IntCC::SignedLessThan
                };
                let take_other = self.builder.ins().icmp(cc, order, zero);
                self.builder.ins().select(take_other, other, handle)
            }
            // No `smin`/`smax` on `I128` in Cranelift's x86-64 backend.
            (Rep::Int, _) if self.is_wide(handle) => {
                let cc = if smallest {
                    IntCC::SignedGreaterThan
                } else {
                    IntCC::SignedLessThan
                };
                self.wide_pick(cc, handle, other)
            }
            (Rep::Int, true) => self.builder.ins().smin(handle, other),
            (Rep::Int, false) => self.builder.ins().smax(handle, other),
            (_, true) => self.builder.ins().fmin(handle, other),
            (_, false) => self.builder.ins().fmax(handle, other),
        };
        let picked = if rep == Rep::Int && self.is_wide(picked) {
            if let Some(place) = destination
                && !self.int_carriers.is_wide_slot(Self::base_slot(place))
            {
                let ty = self.place_type(place)?;
                let ty = resolve(self.state.input.types, ty.semantic_id());
                if is_trapping_u64(ty)
                    || matches!(
                        ty,
                        Type::SaturatingWord(NumericWidth::U64)
                            | Type::ModularWord(NumericWidth::U64)
                    )
                {
                    self.u64_pattern(picked)?
                } else {
                    self.narrow(picked)?
                }
            } else {
                picked
            }
        } else {
            picked
        };
        self.finish_collection(destination, (Some(picked), rep))
    }

    /// Same-carrier -1/0/1 ordering; unordered floats give zero.
    pub(super) fn collection_compare_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let [_, other] = args else {
            return Err(Decline::new("compare arity"));
        };
        let (other, other_rep) = self.scalar_wide(other)?;
        let other = match (rep, other_rep) {
            (Rep::WideInt(_), Rep::WideInt(_)) => other,
            (Rep::WideInt(w), Rep::Int) => {
                let bits = w
                    .int_bit_width()
                    .ok_or_else(|| Decline::new("wide scalar operand width missing"))?;
                self.wide_limbs_operand(other, other_rep, bits, w.is_signed_int(), false)?
            }
            (a, b) if a == b => other,
            _ => return Err(Decline::new("compare operand representation")),
        };
        let ordering = match rep {
            Rep::Text => self
                .call_runtime(&abi::TEXT_CMP, &[handle, other])?
                .ok_or_else(|| Decline::new("compare result"))?,
            Rep::WideInt(_) => {
                let order = self
                    .call_runtime(&abi::WIDE_LIMBS_CMP, &[handle, other])?
                    .ok_or_else(|| Decline::new("wide compare result"))?;
                self.builder.ins().sextend(types::I64, order)
            }
            Rep::Int => {
                let less = self.wide_compare(IntCC::SignedLessThan, handle, other);
                let more = self.wide_compare(IntCC::SignedGreaterThan, handle, other);
                let less = self.builder.ins().uextend(types::I64, less);
                let more = self.builder.ins().uextend(types::I64, more);
                self.builder.ins().isub(more, less)
            }
            _ => {
                // Collection ordering is IEEE totalOrder, not the partial ordering
                // used by scalar comparison operators. Flip the low bits of negative
                // encodings as in f64::total_cmp, then compare signed integers.
                let left = self
                    .builder
                    .ins()
                    .bitcast(types::I64, MemFlagsData::new(), handle);
                let right = self
                    .builder
                    .ins()
                    .bitcast(types::I64, MemFlagsData::new(), other);
                let left_sign = self.builder.ins().sshr_imm_u(left, 63);
                let right_sign = self.builder.ins().sshr_imm_u(right, 63);
                let left_mask = self.builder.ins().ushr_imm_u(left_sign, 1);
                let right_mask = self.builder.ins().ushr_imm_u(right_sign, 1);
                let left = self.builder.ins().bxor(left, left_mask);
                let right = self.builder.ins().bxor(right, right_mask);
                let less = self.builder.ins().icmp(IntCC::SignedLessThan, left, right);
                let more = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThan, left, right);
                let less = self.builder.ins().uextend(types::I64, less);
                let more = self.builder.ins().uextend(types::I64, more);
                self.builder.ins().isub(more, less)
            }
        };
        self.finish_collection(destination, (Some(ordering), Rep::Int))
    }

    /// Compute as float; round to destination width.
    pub(super) fn collection_scalar_math(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
        rep: Rep,
        function: MirMathFunction,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("scalar math without destination"));
        };
        let number = if rep == Rep::Int {
            self.builder.ins().fcvt_from_sint(types::F64, handle)
        } else {
            handle
        };
        let computed = match function {
            MirMathFunction::Abs => self.builder.ins().fabs(number),
            MirMathFunction::Sqrt => self.builder.ins().sqrt(number),
            MirMathFunction::Rsqrt => {
                let root = self.builder.ins().sqrt(number);
                let one = self.builder.ins().f64const(1.0);
                self.builder.ins().fdiv(one, root)
            }
            MirMathFunction::Sign => {
                let one = self.builder.ins().f64const(1.0);
                let signed = self.builder.ins().fcopysign(one, number);
                let nan = self.builder.ins().fcmp(FloatCC::Unordered, number, number);
                self.builder.ins().select(nan, number, signed)
            }
            MirMathFunction::Floor => self.builder.ins().floor(number),
            MirMathFunction::Ceiling => self.builder.ins().ceil(number),
            MirMathFunction::Round => self.builder.ins().nearest(number),
            MirMathFunction::Truncate => self.builder.ins().trunc(number),
            // The direct libm imports drop the arena argument a host
            // runtime call takes; the kernel imports the same names.
            MirMathFunction::Exp => self.call_libm_unary("exp", number)?,
            MirMathFunction::Ln => self.call_libm_unary("log", number)?,
            MirMathFunction::Log10 => self.call_libm_unary("log10", number)?,
            MirMathFunction::Sin => self.call_libm_unary("sin", number)?,
            MirMathFunction::Cos => self.call_libm_unary("cos", number)?,
            MirMathFunction::Tan => self.call_libm_unary("tan", number)?,
            MirMathFunction::Cbrt => self.call_libm_unary("cbrt", number)?,
            MirMathFunction::Asin => self.call_libm_unary("asin", number)?,
            MirMathFunction::Acos => self.call_libm_unary("acos", number)?,
            MirMathFunction::Atan => self.call_libm_unary("atan", number)?,
            MirMathFunction::Sinh => self.call_libm_unary("sinh", number)?,
            MirMathFunction::Cosh => self.call_libm_unary("cosh", number)?,
            MirMathFunction::Tanh => self.call_libm_unary("tanh", number)?,
            // asinh, acosh and atanh stay on the runtime: std computes
            // them with Rust formulas, so a libm switch would change
            // program results. exp2, log2, expm1 and log1p keep their
            // runtime codes too.
            other => {
                let code = self
                    .builder
                    .ins()
                    .iconst(types::I32, scalar_math_runtime_code(other));
                self.call_runtime(&abi::MATH_F64, &[code, number])?
                    .ok_or_else(|| Decline::new("math result"))?
            }
        };
        let rounded = self.round_narrow_float_result(destination, computed);
        self.finish_collection(Some(destination), (Some(rounded), Rep::Float))
    }

    /// Use the common destination/discard path for tolerance tests.
    pub(super) fn collection_approximate_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let result = self.approximate(args)?;
        self.finish_collection(destination, result)
    }

    /// `y.atan2(x)` through the runtime's libm call, rounded like scalar math.
    pub(super) fn collection_atan2_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        y: Value,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("atan2 without destination"));
        };
        let [_, x] = args else {
            return Err(Decline::new("atan2 arity"));
        };
        let (x, x_rep) = self.scalar(x)?;
        if x_rep != Rep::Float {
            return Err(Decline::new("atan2 operand representation"));
        }
        let computed = self
            .call_runtime(&abi::FLOAT_ATAN2, &[y, x])?
            .ok_or_else(|| Decline::new("atan2 result"))?;
        let rounded = self.round_narrow_float_result(destination, computed);
        self.finish_collection(Some(destination), (Some(rounded), Rep::Float))
    }

    /// The two-operand `hypot(y, x)` through the `__faber_clif_v1_float_hypot`
    /// runtime symbol, computed in f64 and narrowed like `atan2`.
    pub(super) fn collection_hypot_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        y: Value,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("hypot without destination"));
        };
        let [_, x] = args else {
            return Err(Decline::new("hypot arity"));
        };
        let (x, x_rep) = self.scalar(x)?;
        if x_rep != Rep::Float {
            return Err(Decline::new("hypot operand representation"));
        }
        let computed = self
            .call_runtime(&abi::FLOAT_HYPOT, &[y, x])?
            .ok_or_else(|| Decline::new("hypot result"))?;
        let rounded = self.round_narrow_float_result(destination, computed);
        self.finish_collection(Some(destination), (Some(rounded), Rep::Float))
    }

    /// Single-rounded `x.ldexp(k)` in the destination float format via
    /// `__faber_clif_v1_float_ldexp`, preserving unsigned 64-bit exponents without wrapping.
    pub(super) fn collection_ldexp_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        x: Value,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("ldexp without destination"));
        };
        let [_, k_op] = args else {
            return Err(Decline::new("ldexp arity"));
        };
        let (k_val, k_rep) = self.scalar(k_op)?;
        if k_rep != Rep::Int {
            return Err(Decline::new("ldexp exponent representation"));
        }
        let unsigned_exp = self
            .operand_type(k_op)
            .is_ok_and(|ty| is_unsigned_int_type(self.state.input.types, ty.semantic_id()));
        let format = self
            .place_type(destination)
            .ok()
            .map_or(radix_types::FloatFormat::F64, |ty| {
                float_format_of_type(self.state.input.types, ty.semantic_id())
            });
        let unsigned_flag = self
            .builder
            .ins()
            .iconst(types::I8, i64::from(unsigned_exp));
        let packed_val = self
            .builder
            .ins()
            .iconst(types::I32, pack_float_format(format));
        let computed = self
            .call_runtime(&abi::FLOAT_LDEXP, &[x, k_val, unsigned_flag, packed_val])?
            .ok_or_else(|| Decline::new("ldexp result"))?;
        self.finish_collection(Some(destination), (Some(computed), Rep::Float))
    }

    /// Exact single-rounded fused multiply-add `a.fma(b, c)` in the destination float format via
    /// `__faber_clif_v1_float_fma`, preserving fused semantics across `f64`, `f32`, `f16`, `bf16`,
    /// and parameterized `float[S, E, M]`.
    pub(super) fn collection_fma_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        a: Value,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("fma without destination"));
        };
        let [_, b_op, c_op] = args else {
            return Err(Decline::new("fma arity"));
        };
        let (b, b_rep) = self.scalar(b_op)?;
        let (c, c_rep) = self.scalar(c_op)?;
        if b_rep != Rep::Float || c_rep != Rep::Float {
            return Err(Decline::new("fma operand representation"));
        }
        let format = self
            .place_type(destination)
            .ok()
            .map_or(radix_types::FloatFormat::F64, |ty| {
                float_format_of_type(self.state.input.types, ty.semantic_id())
            });
        let packed_val = self
            .builder
            .ins()
            .iconst(types::I32, pack_float_format(format));
        let computed = self
            .call_runtime(&abi::FLOAT_FMA, &[a, b, c, packed_val])?
            .ok_or_else(|| Decline::new("fma result"))?;
        self.finish_collection(Some(destination), (Some(computed), Rep::Float))
    }

    fn round_narrow_float_result(&mut self, destination: &MirPlace, computed: Value) -> Value {
        if self.float_narrow_place(destination) == 1 {
            let narrow = self.builder.ins().fdemote(types::F32, computed);
            self.builder.ins().fpromote(types::F64, narrow)
        } else {
            computed
        }
    }
}

/// Runtime math dispatch code for unary functions that stay on `MATH_F64`.
pub(super) fn scalar_math_runtime_code(function: MirMathFunction) -> i64 {
    match function {
        MirMathFunction::Asinh => 13,
        MirMathFunction::Acosh => 14,
        MirMathFunction::Atanh => 15,
        MirMathFunction::Exp2 => 16,
        MirMathFunction::Log2 => 17,
        MirMathFunction::Expm1 => 18,
        MirMathFunction::Log1p => 19,
        _ => 5,
    }
}

/// Pack `(sign_bits, exp_bits, mant_bits)` into the `FLOAT_LDEXP` format word.
pub(super) fn pack_float_format(format: radix_types::FloatFormat) -> i64 {
    (i64::from(format.sign_bits()) << 16)
        | (i64::from(format.exp_bits()) << 8)
        | i64::from(format.mant_bits())
}

/// Whether `ty` is an unsigned fixed-width integer slot (`u1..u64`, including policy/ranged wrappers).
pub(super) fn is_unsigned_int_type(
    table: &radix_types::TypeTable,
    ty: radix_types::TypeId,
) -> bool {
    match resolve(table, ty) {
        Type::Primitive(Primitive::Unsigned) => true,
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => width.is_unsigned_int(),
        _ => false,
    }
}

/// Binary float format for a scalar float/policy/ranged type, defaulting to `f64`.
pub(super) fn float_format_of_type(
    table: &radix_types::TypeTable,
    ty: radix_types::TypeId,
) -> radix_types::FloatFormat {
    match resolve(table, ty) {
        Type::SizedNumeric(Primitive::Float, width)
        | Type::PolicyFloat(_, width)
        | Type::RangedFloat { width, .. } => width
            .float_format()
            .unwrap_or(radix_types::FloatFormat::F64),
        _ => radix_types::FloatFormat::F64,
    }
}
