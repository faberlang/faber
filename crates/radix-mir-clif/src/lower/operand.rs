//! Operand reads: projected and union reads, float narrowing and rounding, scalar
//! operands, u64 bit-pattern operands and returned values. `operand` itself lives in
//! `optional.rs`.

use super::{
    Decline, FloatCC, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirCaptureMode,
    MirOperand, MirPlace, MirPlaceBase, MirProjection, MirType, MirValue, MirValueKind,
    NumericWidth, Primitive, Rep, Slot, Type, Value, abi, rep_of, resolve, rounds_f32, trap_text,
    types,
};

impl FunctionLower<'_, '_> {
    /// Convert an unbounded integer index to the runtime's signed index carrier.
    pub(super) fn integer_index(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        match rep {
            Rep::Int => Ok(value),
            Rep::Inf => {
                let low = self.builder.ins().iconst(types::I64, i64::MIN);
                let high = self.builder.ins().iconst(types::I64, i64::MAX);
                let index = self
                    .call_runtime(&abi::INF_TO_INT, &[value, low, high])?
                    .ok_or_else(|| Decline::new("inf index result"))?;
                let status = self
                    .call_runtime(&abi::PARSE_STATUS, &[])?
                    .ok_or_else(|| Decline::new("inf index status"))?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                self.trap_if(failed, trap_text::INTEGER_INDEX_OUT_OF_RANGE)?;
                Ok(index)
            }
            Rep::WideInt(_) => {
                // Convert the completed expression, not its arithmetic operands.
                // Unsigned wide values above i64::MAX trap rather than wrap.
                let out = self.alloc_wide_stack_slot(64);
                let status = self
                    .call_unrooted(&abi::WIDE_LIMBS_INDEX, &[value, out])?
                    .ok_or_else(|| Decline::new("wide index status"))?;
                let failed = self.builder.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
                self.trap_if(failed, trap_text::INTEGER_INDEX_OUT_OF_RANGE)?;
                let index = self
                    .builder
                    .ins()
                    .load(types::I64, MemFlagsData::new(), out, 0);
                Ok(index)
            }
            other => Err(Decline::new(format!("list index representation {other:?}"))),
        }
    }

    /// Whether `operand` is a `u64` scalar index (unsigned 64-bit integer or `UInt` constant).
    pub(super) fn is_u64_index_operand(&self, operand: &MirOperand) -> bool {
        let ty = match operand {
            MirOperand::Constant(super::MirConstant::UInt(_)) => return true,
            MirOperand::Place(place) => self.place_type(place).ok(),
            MirOperand::Temp(id) => self.slots.ty(Slot::Temp(*id)),
            MirOperand::Value(id) => self.cfg.value_ty(*id),
            _ => None,
        };
        ty.is_some_and(|ty| {
            let resolved = resolve(self.state.input.types, ty.semantic_id());
            super::is_trapping_u64(resolved)
                || matches!(
                    resolved,
                    Type::RangedInt {
                        width: NumericWidth::U64,
                        ..
                    } | Type::WitnessRangedInt {
                        width: NumericWidth::U64,
                        ..
                    } | Type::ModularWord(NumericWidth::U64)
                        | Type::SaturatingWord(NumericWidth::U64)
                )
        })
    }

    /// Convert an integer index operand to the runtime's signed index carrier, clamping
    /// `u64` values above `i64::MAX` to `i64::MAX` so bounds checks report out-of-bounds
    /// instead of negative-index traps.
    pub(super) fn integer_index_for_operand(
        &mut self,
        operand: &MirOperand,
        value: Value,
        rep: Rep,
    ) -> Lowered<Value> {
        let value = self.integer_index(value, rep)?;
        if rep == Rep::Int && self.is_u64_index_operand(operand) {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let high_u64 = self.builder.ins().icmp(IntCC::SignedLessThan, value, zero);
            let max_i64 = self.builder.ins().iconst(types::I64, i64::MAX);
            return Ok(self.builder.ins().select(high_u64, max_i64, value));
        }
        Ok(value)
    }

    /// Fit typed elements, retaining bits patterns and float rounding. An element of a
    /// register-class type (a vector or matrix) is stored by copy, so a list, map, genus or
    /// tuple literal built from one vector twice never shares its lanes.
    pub(super) fn element_operand(
        &mut self,
        operand: &MirOperand,
        element: MirType,
    ) -> Lowered<(Value, Rep)> {
        let (value, rep) = self.element_operand_value(operand, element)?;
        if rep == Rep::List
            && matches!(
                resolve(self.state.input.types, element.semantic_id()),
                Type::Vector(..)
            )
        {
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_LIST);
            let copy = self
                .call_runtime(&abi::DUPLICATE, &[tag, value])?
                .ok_or_else(|| Decline::new("register value copy result"))?;
            return Ok((copy, rep));
        }
        if rep == Rep::Matrix {
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_MATRIX);
            let copy = self
                .call_runtime(&abi::DUPLICATE, &[tag, value])?
                .ok_or_else(|| Decline::new("register value copy result"))?;
            return Ok((copy, rep));
        }
        Ok((value, rep))
    }

    /// The element's carrier value, before any register-class copy.
    #[expect(
        clippy::cast_precision_loss,
        reason = "contextual integer literals round into the destination float cell"
    )]
    fn element_operand_value(
        &mut self,
        operand: &MirOperand,
        element: MirType,
    ) -> Lowered<(Value, Rep)> {
        let rep = rep_of(self.state.input.types, element)?;
        if let (Rep::Bits(_), MirOperand::Constant(constant)) = (rep, operand) {
            return Ok((self.bits_constant(constant)?, rep));
        }
        if let Rep::Bits(width) = rep {
            let (value, have) = self.scalar(operand)?;
            if have == Rep::Int {
                return Ok((self.mask_pattern(value, width), rep));
            }
            let value = self.coerce(value, have, rep)?;
            return Ok((value, rep));
        }
        // MIR may use an integer literal for a numeric default or a bounds-fault sentinel.
        // Only constants have contextual cross-family stores; named integer values still need
        // an explicit conversion, so do not broaden `coerce`.
        let contextual_float = match operand {
            MirOperand::Constant(super::MirConstant::Int(value)) => Some(*value as f64),
            MirOperand::Constant(super::MirConstant::UInt(value)) => Some(*value as f64),
            _ => None,
        };
        let resolved_element = resolve(self.state.input.types, element.semantic_id());
        let unsigned_u64 = super::is_trapping_u64(resolved_element)
            || matches!(
                resolved_element,
                Type::ModularWord(NumericWidth::U64)
                    | Type::SaturatingWord(NumericWidth::U64)
                    | Type::RangedInt {
                        width: NumericWidth::U64,
                        ..
                    }
                    | Type::WitnessRangedInt {
                        width: NumericWidth::U64,
                        ..
                    }
            );
        let wrapping_u64 = matches!(
            resolve(self.state.input.types, element.semantic_id()),
            Type::ModularWord(NumericWidth::U64)
        );
        let (value, have) = if rep == Rep::Float
            && let Some(value) = contextual_float
        {
            (self.builder.ins().f64const(value), Rep::Float)
        } else if unsigned_u64 {
            self.scalar_wide(operand)?
        } else {
            self.scalar(operand)?
        };
        let value = self.coerce(value, have, rep)?;
        if rep == Rep::Int && unsigned_u64 && self.is_wide(value) {
            if wrapping_u64 {
                return Ok((self.builder.ins().ireduce(types::I64, value), rep));
            }
            return Ok((self.u64_pattern(value)?, rep));
        }
        if rep == Rep::Float {
            let value = self.round_float_cell(value, element)?;
            return Ok((value, rep));
        }
        Ok((value, rep))
    }

    /// Decode projections; text indices/windows use text ABIs.
    pub(super) fn read_projected(&mut self, place: &MirPlace) -> Lowered<(Value, Rep)> {
        if let Some(read) = self.stepped_cursor_read(place) {
            return Ok(read);
        }
        if let Some(read) = self.scalar_pair_field_read(place) {
            return Ok(read);
        }
        if let Some(read) = self.point_scalar_field_read(place) {
            return Ok(read);
        }
        let slot = Self::base_slot(place);
        let (variable, rep) = self.slot(slot)?;
        let mut ty = self.place_type(&MirPlace {
            base: place.base.clone(),
            projections: Vec::new(),
        })?;
        let mut current = self.builder.use_var(variable);
        let mut current_rep = rep;
        for projection in &place.projections {
            if current_rep == Rep::ByteRef {
                let (MirProjection::Index(index) | MirProjection::ProvenIndex(index)) = projection
                else {
                    return Err(Decline::new("byte-list carrier projection"));
                };
                let (_, handle_var, _) = self
                    .slots
                    .pair(slot)
                    .ok_or_else(|| Decline::new("byte-list carrier projection slot"))?;
                let handle = self.builder.use_var(handle_var);
                let (index_value, index_rep) = self.scalar(index)?;
                if index_rep == Rep::Tuple {
                    return Err(Decline::new("byte-list carrier range index"));
                }
                let index = self.integer_index_for_operand(index, index_value, index_rep)?;
                current = self
                    .call_runtime(&abi::BYTE_LIST_GET, &[current, handle, index])?
                    .ok_or_else(|| Decline::new("byte-list carrier index result"))?;
                ty = self.projected_type(ty, projection)?;
                current_rep = Rep::Bits(radix_types::BitsWidth::B8);
                continue;
            }
            if let (MirProjection::Index(index) | MirProjection::ProvenIndex(index), Rep::Text) =
                (projection, current_rep)
            {
                let (index_val, index_rep) = self.scalar(index)?;
                if index_rep == Rep::Tuple {
                    current = self
                        .call_runtime(&abi::TEXT_RANGE, &[current, index_val])?
                        .ok_or_else(|| Decline::new("text window result"))?;
                    continue;
                }
                if index_rep != Rep::Int {
                    return Err(Decline::new("text index representation"));
                }
                let index = self.integer_index_for_operand(index, index_val, index_rep)?;
                current = self
                    .call_runtime(&abi::TEXT_INDEX, &[current, index])?
                    .ok_or_else(|| Decline::new("text index result"))?;
                current_rep = Rep::Text;
                continue;
            }
            if let (MirProjection::ComplexPart(part), Rep::Complex) = (projection, current_rep) {
                let sym = match part {
                    radix_mir_core::MirComplexPart::Real => &abi::COMPLEX_RE,
                    radix_mir_core::MirComplexPart::Imag => &abi::COMPLEX_IM,
                };
                current = self
                    .call_runtime(sym, &[current])?
                    .ok_or_else(|| Decline::new("complex part result"))?;
                ty = self.projected_type(ty, projection)?;
                current_rep = Rep::Float;
                continue;
            }
            if let (MirProjection::Index(index) | MirProjection::ProvenIndex(index), Rep::Pages) =
                (projection, current_rep)
            {
                let (index_val, index_rep) = self.scalar(index)?;
                if index_rep != Rep::Int {
                    return Err(Decline::new("pages index representation"));
                }
                let index = self.integer_index_for_operand(index, index_val, index_rep)?;
                let out_slot = self.alloc_wide_stack_slot(1024);
                current = self
                    .call_runtime(&abi::PAGES_GET, &[current, index, out_slot])?
                    .ok_or_else(|| Decline::new("pages index result"))?;
                current_rep = Rep::Bits(radix_types::BitsWidth::Width(1024));
                continue;
            }
            if let (
                MirProjection::Index(index) | MirProjection::ProvenIndex(index),
                Rep::Bits(width),
            ) = (projection, current_rep)
                && let Some(word_count) = width.word_count()
            {
                let (index_val, index_rep) = self.scalar(index)?;
                if index_rep != Rep::Int {
                    return Err(Decline::new("words index representation"));
                }
                let index = self.integer_index_for_operand(index, index_val, index_rep)?;
                if width.is_wide() {
                    current = self
                        .call_runtime(&abi::WIDE_BITS_GET_WORD, &[current, index])?
                        .ok_or_else(|| Decline::new("words index result"))?;
                } else {
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let limit = self.builder.ins().iconst(types::I64, i64::from(word_count));
                    let neg = self.builder.ins().icmp(IntCC::SignedLessThan, index, zero);
                    let high =
                        self.builder
                            .ins()
                            .icmp(IntCC::SignedGreaterThanOrEqual, index, limit);
                    let oob = self.builder.ins().bor(neg, high);
                    self.trap_if(oob, "words index out of bounds")?;
                    if word_count == 2 {
                        let shift = self.builder.ins().ishl_imm_u(index, 5);
                        let shifted = self.builder.ins().ushr(current, shift);
                        let mask = self.builder.ins().iconst(types::I64, 0xffff_ffff);
                        current = self.builder.ins().band(shifted, mask);
                    }
                }
                current_rep = Rep::Bits(radix_types::BitsWidth::B32);
                continue;
            }
            if let (MirProjection::Index(index) | MirProjection::ProvenIndex(index), Rep::List) =
                (projection, current_rep)
            {
                let (index, index_rep) = self.scalar(index)?;
                if index_rep == Rep::Tuple {
                    current = self
                        .call_runtime(&abi::LIST_RANGE, &[current, index])?
                        .ok_or_else(|| Decline::new("list window result"))?;
                    current_rep = Rep::List;
                    continue;
                }
            }
            if let (
                MirProjection::Index(index) | MirProjection::ProvenIndex(index),
                Rep::PackedBytes,
            ) = (projection, current_rep)
            {
                let (index, index_rep) = self.scalar(index)?;
                if index_rep == Rep::Tuple {
                    current = self
                        .call_runtime(&abi::PACKED_BYTE_LIST_RANGE, &[current, index])?
                        .ok_or_else(|| Decline::new("packed byte list window result"))?;
                    current_rep = Rep::PackedBytes;
                    continue;
                }
            }
            // A checked byte view's index reads through the view record after the static-window
            // bound: the window is shorter than the source list, so the backing list must not be
            // read directly.
            if let (
                MirProjection::Index(index) | MirProjection::ProvenIndex(index),
                Rep::ByteView,
            ) = (projection, current_rep)
            {
                let (index_val, index_rep) = self.scalar(index)?;
                if index_rep != Rep::Int {
                    return Err(Decline::new("byte view index representation"));
                }
                let index = self.integer_index_for_operand(index, index_val, index_rep)?;
                let size = super::byte_view_size(self.state.input.types, ty.semantic_id())
                    .ok_or_else(|| Decline::new("byte view static size"))?;
                let size =
                    i64::try_from(size).map_err(|_| Decline::new("byte view static size"))?;
                let limit = self.builder.ins().iconst(types::I64, size);
                let outside =
                    self.builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThanOrEqual, index, limit);
                self.trap_if(outside, trap_text::LIST_INDEX_OUT_OF_BOUNDS)?;
                current = self
                    .call_runtime(&abi::BYTE_VIEW_GET, &[current, index])?
                    .ok_or_else(|| Decline::new("byte view index result"))?;
                let element = super::convert::byte_element(self.state.input.types)
                    .ok_or_else(|| Decline::new("byte buffer element"))?;
                ty = MirType::semantic(element);
                current_rep = Rep::Bits(radix_types::BitsWidth::B8);
                continue;
            }
            let next = self.projected_type(ty, projection)?;
            let next_rep = match projection {
                // A shared capture remains a cell handle until the SharedCell projection.
                MirProjection::ClosureCapture {
                    environment,
                    source,
                } if self.capture_slot(*environment, *source)?.2 == MirCaptureMode::Shared => {
                    Rep::List
                }
                _ => rep_of(self.state.input.types, next)?,
            };
            let bits = self.read_projection_bits(projection, current, current_rep, ty)?;
            current = self.element_value(bits, next_rep);
            current_rep = next_rep;
            ty = next;
        }
        Ok((current, current_rep))
    }

    /// 1 for narrow float places; unknown/non-float types give 0.
    pub(super) fn float_narrow_place(&self, place: &MirPlace) -> i64 {
        let Ok(ty) = self.place_type(place) else {
            return 0;
        };
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. }
                if width.is_float() && *width != NumericWidth::F64 =>
            {
                1
            }
            _ => 0,
        }
    }

    /// Binary32 round trip retains `f64`; re-rounding is idempotent.
    pub(super) fn round_f32(&mut self, value: Value) -> Value {
        let narrow = self.builder.ins().fdemote(types::F32, value);
        self.builder.ins().fpromote(types::F64, narrow)
    }

    /// Round to binary32 at a store or conversion, keeping a NaN that binary32 already holds.
    ///
    /// Hardware narrowing sets the quiet bit of a signaling NaN, so a NaN whose low 29 significand
    /// bits are clear (an `f32` NaN carried as `f64`) passes through unchanged.
    pub(super) fn round_f32_keeping_nan(&mut self, value: Value) -> Value {
        let rounded = self.round_f32(value);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I64, MemFlagsData::new(), value);
        let low = self.builder.ins().band_imm_u(bits, 0x1fff_ffff);
        let low_clear = self.builder.ins().icmp_imm_u(IntCC::Equal, low, 0);
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
        let keep = self.builder.ins().band(nan, low_clear);
        self.builder.ins().select(keep, value, rounded)
    }

    /// Round only narrow semantic float cells.
    pub(super) fn round_float_cell(&mut self, value: Value, ty: MirType) -> Lowered<Value> {
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::SizedNumeric(Primitive::Float, NumericWidth::F16)
            | Type::PolicyFloat(_, NumericWidth::F16) => self.round_f16(value),
            Type::SizedNumeric(Primitive::Float, NumericWidth::BF16)
            | Type::PolicyFloat(_, NumericWidth::BF16) => Ok(self.round_bf16(value)),
            Type::SizedNumeric(Primitive::Float, NumericWidth::FloatBits(format)) => {
                self.round_param_float(value, *format)
            }
            Type::PolicyFloat(
                radix_types::FloatPolicy::Saturating,
                NumericWidth::FloatBits(format),
            ) => self.saturating_round_param_float(value, *format),
            Type::PolicyFloat(_, NumericWidth::FloatBits(format)) => {
                self.round_param_float(value, *format)
            }
            Type::RangedFloat {
                policy: radix_types::FloatPolicy::Saturating,
                width: NumericWidth::FloatBits(format),
                ..
            } => self.saturating_round_param_float(value, *format),
            Type::RangedFloat {
                width: NumericWidth::F16,
                ..
            } => self.round_f16(value),
            Type::RangedFloat {
                width: NumericWidth::BF16,
                ..
            } => Ok(self.round_bf16(value)),
            Type::RangedFloat {
                width: NumericWidth::FloatBits(format),
                ..
            } => self.round_param_float(value, *format),
            _ if rounds_f32(self.state.input.types, ty) => Ok(self.round_f32_keeping_nan(value)),
            _ => Ok(value),
        }
    }

    /// Pack `(signed, exp_bits, mant_bits)` into the CLIF runtime ABI `i32` format word.
    pub(super) fn pack_float_format(format: radix_types::FloatFormat) -> i64 {
        i64::from(
            (u32::from(format.is_signed()) << 16)
                | (u32::from(format.exp_bits()) << 8)
                | u32::from(format.mant_bits()),
        )
    }

    /// Round `value` once into `format` via the CLIF runtime helper.
    pub(super) fn round_param_float(
        &mut self,
        value: Value,
        format: radix_types::FloatFormat,
    ) -> Lowered<Value> {
        let fmt = self
            .builder
            .ins()
            .iconst(types::I32, Self::pack_float_format(format));
        self.call_runtime(&abi::PARAM_FLOAT_ROUND, &[value, fmt])?
            .ok_or_else(|| Decline::new("param float round result"))
    }

    /// Saturating-round `value` into `format` via the CLIF runtime helper.
    pub(super) fn saturating_round_param_float(
        &mut self,
        value: Value,
        format: radix_types::FloatFormat,
    ) -> Lowered<Value> {
        let fmt = self
            .builder
            .ins()
            .iconst(types::I32, Self::pack_float_format(format));
        self.call_runtime(&abi::PARAM_FLOAT_SATURATING_ROUND, &[value, fmt])?
            .ok_or_else(|| Decline::new("param float saturating round result"))
    }

    /// Convert an integer `value` (`i64` or `u64`) to `f64` with round-to-odd
    /// conditioning so a downstream rounding to `mant_bits <= 50` never
    /// double-rounds (e.g. `2^63 + 2^39 + 1` into 23-bit mantissa).
    pub(super) fn convert_int_exact_for_narrow_float(
        &mut self,
        value: Value,
        unsigned: bool,
        mant_bits: u8,
    ) -> Value {
        if mant_bits >= 52 {
            return if unsigned {
                self.builder.ins().fcvt_from_uint(types::F64, value)
            } else {
                self.builder.ins().fcvt_from_sint(types::F64, value)
            };
        }
        let zero = self.builder.ins().iconst(types::I64, 0);
        let (neg, mag) = if unsigned {
            let f = self.builder.ins().iconst(types::I8, 0);
            (f, value)
        } else {
            let neg = self.builder.ins().icmp(IntCC::SignedLessThan, value, zero);
            let negated = self.builder.ins().ineg(value);
            let mag = self.builder.ins().select(neg, negated, value);
            (neg, mag)
        };
        let lz = self.builder.ins().clz(mag);
        let cond_bits = if mant_bits == 51 { 12_i64 } else { 11_i64 };
        let needs_cond = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThan, lz, cond_bits);
        let limit = self.builder.ins().iconst(types::I64, cond_bits);
        let raw_shift = self.builder.ins().isub(limit, lz);
        let shift = self.builder.ins().select(needs_cond, raw_shift, zero);
        let one = self.builder.ins().iconst(types::I64, 1);
        let bit_at_shift = self.builder.ins().ishl(one, shift);
        let low_mask = self.builder.ins().iadd_imm_s(bit_at_shift, -1);
        let low_bits = self.builder.ins().band(mag, low_mask);
        let high_mask = self.builder.ins().bnot(low_mask);
        let cleared = self.builder.ins().band(mag, high_mask);
        let conditioned = if mant_bits == 51 {
            // Ties-to-even directly to 52 bits so `fcvt_from_uint` is exact.
            let shift_m1 = self.builder.ins().iadd_imm_s(shift, -1);
            let half = self.builder.ins().ishl(one, shift_m1);
            let gt_half = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, low_bits, half);
            let eq_half = self.builder.ins().icmp(IntCC::Equal, low_bits, half);
            let lsb_bit = self.builder.ins().band(mag, bit_at_shift);
            let lsb_odd = self.builder.ins().icmp_imm_u(IntCC::NotEqual, lsb_bit, 0);
            let tie_up = self.builder.ins().band(eq_half, lsb_odd);
            let round_up = self.builder.ins().bor(gt_half, tie_up);
            let inc = self.builder.ins().select(round_up, bit_at_shift, zero);
            self.builder.ins().iadd(cleared, inc)
        } else {
            // Round-to-odd into 53 bits: sticky bit at `shift` sits below guard bit.
            let has_low = self.builder.ins().icmp_imm_u(IntCC::NotEqual, low_bits, 0);
            let sticky = self.builder.ins().select(has_low, bit_at_shift, zero);
            self.builder.ins().bor(cleared, sticky)
        };
        let final_mag = self.builder.ins().select(needs_cond, conditioned, mag);
        let f_mag = self.builder.ins().fcvt_from_uint(types::F64, final_mag);
        let f_mag = if mant_bits == 51 {
            // Rounding `u64::MAX` up to 52 bits wraps `cleared + inc` to 0 (`2^64`).
            let wrapped = self.builder.ins().icmp_imm_u(IntCC::Equal, final_mag, 0);
            let carry_out = self.builder.ins().band(needs_cond, wrapped);
            let two_64 = self.builder.ins().f64const(18_446_744_073_709_551_616.0);
            self.builder.ins().select(carry_out, two_64, f_mag)
        } else {
            f_mag
        };
        let f_neg = self.builder.ins().fneg(f_mag);
        self.builder.ins().select(neg, f_neg, f_mag)
    }

    /// Round through the runtime's exact binary16 encoding. The binary32 carrier cannot represent
    /// binary16's smaller exponent range: masking its low thirteen significand bits alone leaves
    /// overflow finite and values below the subnormal range nonzero.
    fn round_f16(&mut self, value: Value) -> Lowered<Value> {
        let bits = self
            .call_runtime(&abi::F16_TO_BITS, &[value])?
            .ok_or_else(|| Decline::new("f16 pattern result"))?;
        self.call_runtime(&abi::F16_FROM_BITS, &[bits])?
            .ok_or_else(|| Decline::new("f16 value result"))
    }

    /// BF16 nearest-even store, matching the runner: binary32 first, then retain its high
    /// sixteen bits with a ties-to-even bias. Quiet NaNs explicitly so rounding their payload
    /// cannot carry into an infinity or lose the NaN, and preserve signed zero/infinities.
    fn round_bf16(&mut self, value: Value) -> Value {
        let narrow = self.builder.ins().fdemote(types::F32, value);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I32, MemFlagsData::new(), narrow);
        let high = self.builder.ins().ushr_imm_u(bits, 16);
        let odd = self.builder.ins().band_imm_u(high, 1);
        let increment = self.builder.ins().iadd_imm_s(odd, 0x7fff);
        let rounded = self.builder.ins().iadd(bits, increment);
        let rounded = self.builder.ins().band_imm_s(rounded, -65536);
        let quiet = self.builder.ins().bor_imm_u(bits, 0x0040_0000);
        let quiet = self.builder.ins().band_imm_s(quiet, -65536);
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, narrow, narrow);
        let stored = self.builder.ins().select(nan, quiet, rounded);
        let stored = self
            .builder
            .ins()
            .bitcast(types::F32, MemFlagsData::new(), stored);
        self.builder.ins().fpromote(types::F64, stored)
    }

    /// Keep `f64`; reduced widths round at their own format or binary32.
    pub(super) fn round_float_width(
        &mut self,
        value: Value,
        width: NumericWidth,
    ) -> Lowered<Value> {
        match width {
            NumericWidth::F64 => Ok(value),
            NumericWidth::F16 => self.round_f16(value),
            NumericWidth::BF16 => Ok(self.round_bf16(value)),
            NumericWidth::FloatBits(format) => self.round_param_float(value, format),
            _ => Ok(self.round_f32_keeping_nan(value)),
        }
    }

    /// Tolerance input: keep float or convert `i64`; else decline.
    pub(super) fn float_operand(&mut self, operand: &MirOperand) -> Lowered<Value> {
        let (value, rep) = self.scalar(operand)?;
        match rep {
            Rep::Float => Ok(value),
            Rep::Dec => {
                let wide = self.builder.ins().iconst(types::I32, 0);
                self.call_runtime(&abi::DEC_TO_FLOAT, &[value, wide])?
                    .ok_or_else(|| Decline::new("decimal approximate conversion"))
            }
            Rep::Int => Ok(self.builder.ins().fcvt_from_sint(types::F64, value)),
            // Fuzzy equality against a float converts the inf side through the runtime's
            // binary64 rounding, the same conversion `inf ↦ fractus` uses.
            Rep::Inf => {
                let code = self.builder.ins().iconst(types::I32, 0);
                self.call_runtime(&abi::INF_FLOAT, &[value, code])?
                    .ok_or_else(|| Decline::new("inf approximate conversion"))
            }
            Rep::WideInt(_) => {
                let narrow = self.builder.ins().iconst(types::I32, 0);
                self.call_runtime(&abi::WIDE_LIMBS_TO_FLOAT, &[value, narrow])?
                    .ok_or_else(|| Decline::new("wide signed approximate conversion"))
            }
            _ => Err(Decline::new("approximate operand")),
        }
    }

    /// Plain union/unknown reads can unbox proven members.
    pub(super) fn reads_union(&self, value: &MirValue) -> bool {
        let MirValueKind::Operand(operand @ MirOperand::Place(_)) = &value.kind else {
            return false;
        };
        self.operand_type(operand).is_ok_and(|ty| {
            matches!(
                resolve(self.state.input.types, ty.semantic_id()),
                Type::Union(_) | Type::Primitive(Primitive::Unknown)
            )
        })
    }

    /// Marshal a full-width unsigned result as its 64-bit pattern, matching the call ABI.
    /// The tracked-flow case also handles exact intermediates without a `u64` operand type.
    pub(super) fn returned_value(&mut self, operand: &MirOperand) -> Lowered<(Option<Value>, Rep)> {
        if self.int_carriers.returns_u64_pattern() {
            let tracked = match operand {
                MirOperand::Temp(id) => self.int_carriers.is_pattern_slot(Slot::Temp(*id)),
                MirOperand::Place(place) => {
                    self.int_carriers.is_pattern_slot(Self::base_slot(place))
                }
                _ => false,
            };
            if tracked && let (Some(value), Rep::Int) = self.operand(operand)? {
                return Ok((Some(self.u64_pattern(value)?), Rep::Int));
            }
        }
        if (super::wide::is_u64_sized(self.state.input.types, self.return_ty)
            && self.u64_sized_operand(operand))
            || (self.is_u64_saturating_type(self.return_ty) && self.u64_saturating_operand(operand))
            || (self.is_u64_ranged_type(self.return_ty) && self.u64_ranged_operand(operand))
        {
            let (value, rep) = self.scalar_wide(operand)?;
            return Ok((Some(self.u64_pattern(value)?), rep));
        }
        self.operand_narrow(operand)
    }

    /// Keep unit; narrow integer intermediates to `i64`.
    pub(super) fn operand_narrow(&mut self, operand: &MirOperand) -> Lowered<(Option<Value>, Rep)> {
        match self.operand(operand)? {
            (Some(value), Rep::Int) => Ok((Some(self.narrow(value)?), Rep::Int)),
            other => Ok(other),
        }
    }

    /// Reject unit; narrowing traps on overflow. Full-width unsigned `u64`, `wrapping<u64>`,
    /// `saturating<u64>`, and ranged `u64` keep their raw 64-bit pattern: they hold bit patterns
    /// in the `i64` carrier, not signed values.
    pub(super) fn scalar(&mut self, operand: &MirOperand) -> Lowered<(Value, Rep)> {
        let (value, rep) = self.scalar_pattern(operand)?;
        if rep == Rep::Unit {
            return Err(Decline::new("unit operand"));
        }
        if rep == Rep::Int {
            if self.u64_word_operand(operand) && self.is_wide(value) {
                return Ok((self.builder.ins().ireduce(types::I64, value), rep));
            }
            if (self.u64_sized_operand(operand)
                || self.u64_saturating_operand(operand)
                || self.u64_ranged_operand(operand))
                && self.is_wide(value)
            {
                return Ok((self.u64_pattern(value)?, rep));
            }
            return Ok((self.narrow(value)?, rep));
        }
        Ok((value, rep))
    }

    /// Reject unit but retain `i128` intermediates. A `wrapping<u64>` zero-extends as it is
    /// read, so its exact value in `[0, 2^64)` takes part in exact arithmetic, ordering,
    /// display and conversions; the slot holds the same bits in an `i64`.
    pub(super) fn scalar_wide(&mut self, operand: &MirOperand) -> Lowered<(Value, Rep)> {
        let (value, rep) = self.scalar_pattern(operand)?;
        if rep == Rep::Unit {
            return Err(Decline::new("unit operand"));
        }
        if rep == Rep::Int
            && !self.is_wide(value)
            && (self.u64_word_operand(operand)
                || self.u64_sized_operand(operand)
                || self.u64_saturating_operand(operand)
                || self.u64_ranged_operand(operand)
                || self.pattern_param_operand(operand))
        {
            return Ok((self.builder.ins().uextend(types::I128, value), rep));
        }
        Ok((value, rep))
    }

    /// Whether `ty` is statically a ranged `u64` (plain or witness).
    fn is_u64_ranged_type(&self, ty: MirType) -> bool {
        matches!(
            resolve(self.state.input.types, ty.semantic_id()),
            Type::RangedInt {
                width: NumericWidth::U64,
                ..
            } | Type::WitnessRangedInt {
                width: NumericWidth::U64,
                ..
            }
        )
    }

    /// Whether `ty` is statically a `saturating<u64>` value.
    fn is_u64_saturating_type(&self, ty: MirType) -> bool {
        matches!(
            resolve(self.state.input.types, ty.semantic_id()),
            Type::SaturatingWord(NumericWidth::U64)
        )
    }

    /// Whether the operand is statically a ranged `u64`: its `i64` carrier holds the
    /// 64-bit unsigned pattern, so an exact read zero-extends it.
    pub(super) fn u64_ranged_operand(&self, operand: &MirOperand) -> bool {
        self.operand_type(operand)
            .is_ok_and(|ty| self.is_u64_ranged_type(ty))
    }

    /// Whether the operand is statically a `saturating<u64>` value.
    pub(super) fn u64_saturating_operand(&self, operand: &MirOperand) -> bool {
        self.operand_type(operand)
            .is_ok_and(|ty| self.is_u64_saturating_type(ty))
    }

    /// Whether the operand reads a parameter that takes an exact `u64` as its pattern.
    pub(super) fn pattern_param_operand(&self, operand: &MirOperand) -> bool {
        matches!(
            operand,
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(local),
                projections,
            }) if projections.is_empty() && self.int_carriers.is_pattern_param(*local)
        )
    }

    /// The 64-bit pattern of an exact `u64` handed across a call: the value itself when it is
    /// narrow, the low half of a wide one after checking it lies in `[0, 2^64)`.
    pub(super) fn u64_pattern(&mut self, value: Value) -> Lowered<Value> {
        if !self.is_wide(value) {
            return Ok(value);
        }
        let low = self.builder.ins().ireduce(types::I64, value);
        let back = self.builder.ins().uextend(types::I128, low);
        let differs = self.builder.ins().icmp(IntCC::NotEqual, back, value);
        self.trap_if(differs, trap_text::NUMERUS_OVERFLOW)?;
        Ok(low)
    }

    /// The operand's carrier value as stored, with no extension. A unit operand has no
    /// carrier, so it yields a zero placeholder in `Rep::Unit`; a consumer that needs a real
    /// value still refuses it through [`Self::scalar`] or [`Self::scalar_wide`].
    pub(super) fn scalar_pattern(&mut self, operand: &MirOperand) -> Lowered<(Value, Rep)> {
        match self.operand(operand)? {
            (Some(value), rep) => Ok((value, rep)),
            (None, Rep::Unit) => {
                let zero = self.builder.ins().iconst(types::I64, 0);
                Ok((zero, Rep::Unit))
            }
            (None, rep) => Err(Decline::new(format!("unit operand {rep:?}"))),
        }
    }

    /// The width of a `wrapping<W>` operand, by its static type; `None` for any other operand.
    pub(super) fn operand_word_width(&self, operand: &MirOperand) -> Option<NumericWidth> {
        let ty = self.operand_type(operand).ok()?;
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::ModularWord(width) => Some(*width),
            _ => None,
        }
    }

    /// Whether the operand is statically a bare unsigned, sized `u64`, or `UInt` constant.
    pub(super) fn u64_sized_operand(&self, operand: &MirOperand) -> bool {
        if matches!(operand, MirOperand::Constant(super::MirConstant::UInt(_))) {
            return true;
        }
        self.operand_type(operand)
            .is_ok_and(|ty| super::wide::is_u64_sized(self.state.input.types, ty))
    }

    /// Whether the operand is statically a `wrapping<u64>`: an unsigned 64-bit pattern whose
    /// exact value needs a zero extension.
    pub(super) fn u64_word_operand(&self, operand: &MirOperand) -> bool {
        self.operand_word_width(operand) == Some(NumericWidth::U64)
    }

    /// Physical representation of an operand, including parameter slot overrides.
    pub(super) fn operand_rep(&self, operand: &MirOperand) -> Lowered<Rep> {
        match operand {
            MirOperand::Place(place) if place.projections.is_empty() => {
                Ok(self.place_slot(place)?.1)
            }
            MirOperand::Temp(id) => Ok(self.slot(Slot::Temp(*id))?.1),
            MirOperand::Value(id) => self
                .cfg
                .value_pair(*id)
                .map(|(_, _, rep)| rep)
                .ok_or_else(|| Decline::new("value used before definition")),
            _ => rep_of(self.state.input.types, self.operand_type(operand)?),
        }
    }

    /// Read or construct the two words of a non-owning byte-list carrier.
    /// Scalar lists and text are borrowed; they are never copied or retained here.
    pub(super) fn byte_ref_operand(&mut self, operand: &MirOperand) -> Lowered<(Value, Value)> {
        let pair = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => {
                self.slots.pair(Self::base_slot(place))
            }
            MirOperand::Temp(id) => self.slots.pair(Slot::Temp(*id)),
            _ => None,
        };
        if let Some((kind, handle, Rep::ByteRef)) = pair {
            return Ok((self.builder.use_var(kind), self.builder.use_var(handle)));
        }
        if let MirOperand::Value(id) = operand
            && let Some((Some(kind), Some(handle), Rep::ByteRef)) = self.cfg.value_pair(*id)
        {
            return Ok((kind, handle));
        }
        let (handle, rep) = self.scalar(operand)?;
        let kind = match rep {
            Rep::List => abi::BYTE_LIST_CARRIER_LIST,
            Rep::Text => abi::BYTE_LIST_CARRIER_TEXT,
            // A checked sized view is a `WINDOW` descriptor over its source's backing.
            Rep::ByteView => abi::BYTE_LIST_CARRIER_WINDOW,
            Rep::PackedBytes => abi::BYTE_LIST_CARRIER_PACKED,
            _ => return Err(Decline::new("byte-list carrier source")),
        };
        let kind = self.builder.ins().iconst(types::I64, kind);
        Ok((kind, handle))
    }

    /// Read storage/constants/prior values; unit gives `None`.
    pub(super) fn operand(&mut self, operand: &MirOperand) -> Lowered<(Option<Value>, Rep)> {
        match operand {
            MirOperand::Constant(constant) => self.constant(constant),
            MirOperand::Place(place) if !place.projections.is_empty() => {
                let (value, rep) = self.read_projected(place)?;
                Ok((Some(value), rep))
            }
            MirOperand::Place(place) => {
                let (variable, rep) = self.place_slot(place)?;
                if rep == Rep::ByteRef {
                    return Err(Decline::new("byte-list carrier in scalar operand"));
                }
                if rep == Rep::Unit {
                    return Ok((None, Rep::Unit));
                }
                let value = self.builder.use_var(variable);
                // EDGE: MIR types an optional parameter's local by its plain declared type and
                // reads it as that type once narrowed; the slot holds the box, so an ordinary
                // read unwraps it (none traps, as using none as a value does in the runner).
                // Option operations read the box itself.
                if let MirPlaceBase::Local(id) = place.base
                    && let Some(declared) = self.optional_reads.unwrap_target(id)
                {
                    let want = rep_of(self.state.input.types, declared)?;
                    let value = if rep == Rep::Opt
                        && matches!(
                            resolve(self.state.input.types, declared.semantic_id()),
                            Type::Primitive(Primitive::Json)
                        ) {
                        self.narrowed_optional_json(value)?
                    } else {
                        self.coerce(value, rep, want)?
                    };
                    return Ok((Some(value), want));
                }
                Ok((Some(value), rep))
            }
            MirOperand::Temp(id) => {
                let (variable, rep) = self.slot(Slot::Temp(*id))?;
                if rep == Rep::ByteRef {
                    return Err(Decline::new("byte-list carrier in scalar operand"));
                }
                if rep == Rep::Unit {
                    return Ok((None, Rep::Unit));
                }
                Ok((Some(self.builder.use_var(variable)), rep))
            }
            MirOperand::Value(id) => {
                if self
                    .cfg
                    .value_pair(*id)
                    .is_some_and(|(_, _, rep)| rep == Rep::ByteRef)
                {
                    return Err(Decline::new("byte-list carrier in scalar operand"));
                }
                self.cfg
                    .value(*id)
                    .ok_or_else(|| Decline::new("value used before definition"))
            }
        }
    }
}

#[cfg(test)]
#[path = "operand_test.rs"]
mod operand_test;
