//! Numeric helpers: mapped and summed arrays, extremum and arg-extremum, and
//! approximate (fuzzy) comparison.

use super::{
    MirOperand, MirType, NUMERUS_OVERFLOW, NumericWidth, Primitive, Runner, RunnerError, Span,
    Type, TypeId, Value, arg_extremum_replaces, numeric_as_f64, sum_float_values,
    uint_width_checked_add, width_checked_add,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Map with exact integer/bignum callbacks or f64 math; select the declared carrier.
    pub(super) fn map_numeric(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
        f: impl FnOnce(f64) -> f64,
        exact: impl FnOnce(i128) -> i128,
        unbounded: Option<fn(&handroll::Magnus) -> handroll::Magnus>,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "numeric collection arity"));
        };
        let value = self.eval_operand(receiver, span)?;
        // Keep arbitrary-precision abs/signum exact.
        if let (Value::Magnus(big), Some(unbounded)) = (&value, unbounded) {
            return Ok(crate::inf::from_magnus(unbounded(big)));
        }
        // The exact result may require a different carrier, e.g. abs(i64::MIN).
        if let Some(exact_value) = crate::exact_int::int_value(&value) {
            let width = self.resolve_int_width(return_ty);
            return crate::exact_int::exact_carrier(exact(exact_value), width)
                .ok_or_else(|| RunnerError::internal(span, NUMERUS_OVERFLOW));
        }
        let numeric = match value {
            Value::Float(v) => f(v),
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "numeric receiver type mismatch",
                ));
            }
        };
        // Use the declared carrier so later comparisons do not see an unexpected Float.
        match self.types.get(return_ty.semantic_id()) {
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
                if numeric.is_nan()
                    || numeric.is_infinite()
                    || numeric < -9_223_372_036_854_775_808.0
                    || numeric >= 9_223_372_036_854_775_808.0
                {
                    return Err(RunnerError::internal(span, NUMERUS_OVERFLOW));
                }
                Ok(Value::Int(numeric as i64))
            }
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => {
                Ok(Value::Float(f64::from(numeric as f32)))
            }
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
                Ok(Value::Float(numeric))
            }
            _ => Err(RunnerError::internal(
                span,
                "numeric collection result type mismatch",
            )),
        }
    }

    /// Round a float or decimal scalar according to `op` and the destination carrier.
    pub(super) fn round_scalar(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
        op: radix_types::MirCollectionOp,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "numeric collection arity"));
        };
        if self.operand_decimal_width(receiver).is_some() {
            let value = self.eval_operand(receiver, span)?;
            let whole = if let Some((s, scale_digits)) = crate::decimal::parts(&value)
                && let Some(sc) = crate::decimal::pow10(scale_digits)
            {
                match op {
                    radix_types::MirCollectionOp::Floor => s.div_euclid(sc),
                    radix_types::MirCollectionOp::Ceiling => (s + sc - 1).div_euclid(sc),
                    radix_types::MirCollectionOp::Round => {
                        let q = s / sc;
                        let r = s % sc;
                        let abs_r = r.abs();
                        let half = sc / 2;
                        if abs_r > half || (abs_r == half && q % 2 != 0) {
                            q + r.signum()
                        } else {
                            q
                        }
                    }
                    radix_types::MirCollectionOp::Truncate => s / sc,
                    _ => return Err(RunnerError::internal(span, "non-rounding decimal op")),
                }
            } else if let Some((wide, scale_digits)) = crate::decimal::wide_parts(&value) {
                let mode = match op {
                    radix_types::MirCollectionOp::Floor => 0,
                    radix_types::MirCollectionOp::Ceiling => 1,
                    radix_types::MirCollectionOp::Round => 2,
                    radix_types::MirCollectionOp::Truncate => 3,
                    _ => return Err(RunnerError::internal(span, "non-rounding decimal op")),
                };
                crate::decimal::round_wide_to_i128(&wide, scale_digits, mode)
                    .ok_or_else(|| RunnerError::internal(span, NUMERUS_OVERFLOW))?
            } else {
                return Err(RunnerError::internal(
                    span,
                    "decimal receiver type mismatch",
                ));
            };
            let return_dec_width = match self.types.get(return_ty.semantic_id()) {
                Type::Primitive(Primitive::Decimal) => Some(NumericWidth::D64),
                Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(*width),
                _ => None,
            };
            if let Some(target_width) = return_dec_width {
                let stored = crate::decimal::store_carrier_for_width(whole, 0, target_width)
                    .ok_or_else(|| RunnerError::internal(span, NUMERUS_OVERFLOW))?;
                return Ok(crate::decimal::stored_value(stored, target_width));
            }
            let res =
                i64::try_from(whole).map_err(|_| RunnerError::internal(span, NUMERUS_OVERFLOW))?;
            return Ok(Value::Int(res));
        }
        let f = match op {
            radix_types::MirCollectionOp::Floor => f64::floor,
            radix_types::MirCollectionOp::Ceiling => f64::ceil,
            radix_types::MirCollectionOp::Round => f64::round_ties_even,
            radix_types::MirCollectionOp::Truncate => f64::trunc,
            _ => return Err(RunnerError::internal(span, "non-rounding float op")),
        };
        self.map_numeric(args, span, return_ty, f, std::convert::identity, None)
    }

    /// Route extrema by result shape; scalar Inf avoids f64 promotion.
    pub(super) fn numeric_extremum(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
        op: fn(&Value, &Value, NumericWidth, Span) -> Result<Value, RunnerError>,
        take_greater: bool,
    ) -> Result<Value, RunnerError> {
        let is_array = matches!(
            self.types.get(return_ty.semantic_id()),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        );
        let is_tensor = matches!(self.types.get(return_ty.semantic_id()), Type::Tensor(_, _));
        if is_array {
            return self.array_elementwise(args, span, "lista extremum", op, return_ty);
        }
        if is_tensor {
            return self.tensor_elementwise_or_scalar(args, span, "tensor extremum", op, return_ty);
        }
        // Inf extrema must not round arbitrary-precision operands through f64.
        if self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            == Some(NumericWidth::Inf)
        {
            return self.inf_extremum(args, span, take_greater);
        }
        if self.resolve_int_width(return_ty).is_decimal() {
            let [left, right] = args else {
                return Err(RunnerError::internal(span, "numeric pair arity"));
            };
            let left = self.eval_operand(left, span)?;
            let right = self.eval_operand(right, span)?;
            let ordering = crate::decimal::compare_values(&left, &right)
                .ok_or_else(|| RunnerError::internal(span, "decimal extremum type mismatch"))?;
            let pick_left = if take_greater {
                ordering.is_gt()
            } else {
                ordering.is_lt()
            };
            return Ok(if pick_left { left } else { right });
        }
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "numeric pair arity"));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        op(&left, &right, NumericWidth::I64, span)
    }

    /// Select an original operand by exact ordering without rounding bignums.
    pub(super) fn inf_extremum(
        &mut self,
        args: &[MirOperand],
        span: Span,
        take_greater: bool,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "numeric pair arity"));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        let ordering = crate::exact_int::cmp_numeric(&left, &right)
            .ok_or_else(|| RunnerError::internal(span, "numeric pair type mismatch"))?;
        Ok(if ordering.is_ge() == take_greater {
            left
        } else {
            right
        })
    }

    /// Sum logical tensor/list cells. Integer partials stay within the shared exact-carrier range;
    /// Inf/Magnus folds use the bignum ceiling. Declared floats select f64 accumulation even when
    /// empty, ensuring float zero instead of integer zero. Word-family policy is applied by stores.
    pub(super) fn sum_numeric_array(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "collection sum arity"));
        };
        let receiver = self.eval_operand(receiver, span)?;
        let values = match receiver {
            Value::Array(cell) => cell.borrow().clone(),
            Value::ComplexList(cell) => cell.borrow().to_values(),
            Value::Tensor(cell) => self.tensor_logical_values(&cell, span)?,
            _ => return Err(RunnerError::internal(span, "sum receiver type mismatch")),
        };

        if let Some(format) = self.types.complex_float_format(return_ty.semantic_id()) {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            for value in &values {
                let Value::Complex(re, im) = value else {
                    return Err(RunnerError::internal(
                        span,
                        "complex sum element type mismatch",
                    ));
                };
                sum_re += *re;
                sum_im += *im;
            }
            let (re, im) = radix_types::complex_math::round_pair(sum_re, sum_im, format);
            return Ok(Value::Complex(re, im));
        }

        // Word-family stores apply wrapping/saturation after exact accumulation.
        if let Some(width) = self.word_family_width_of(return_ty) {
            let overflow = || RunnerError::internal(span, NUMERUS_OVERFLOW);
            let mut total: i128 = 0;
            for value in &values {
                let v = crate::exact_int::int_value(value)
                    .ok_or_else(|| RunnerError::internal(span, "word sum element type mismatch"))?;
                total = total.checked_add(v).ok_or_else(overflow)?;
                if !(crate::exact_int::EXACT_MIN..=crate::exact_int::EXACT_MAX).contains(&total) {
                    return Err(overflow());
                }
            }
            return crate::exact_int::exact_carrier(total, width).ok_or_else(overflow);
        }

        // Narrow element bounds do not constrain partial sums; only the completed result reaches a
        // store.
        let width = self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            .unwrap_or(NumericWidth::I64);
        // Bignum accumulation still enforces the runner resource ceiling.
        if (width == NumericWidth::Inf
            || width.is_wide_int()
            || values.iter().any(|v| matches!(v, Value::Magnus(_))))
            && !values.iter().any(|v| matches!(v, Value::Float(_)))
        {
            let mut total = handroll::Magnus::zero();
            for value in &values {
                let term = crate::inf::to_magnus(value)
                    .ok_or_else(|| RunnerError::internal(span, "sum element type mismatch"))?;
                total = &total + &term;
                if total.exceeds_ceiling(crate::inf::RUNNER_INF_BIT_CEILING) {
                    return Err(crate::inf::exhausted(span, "summa"));
                }
            }
            return Ok(crate::inf::from_magnus(total));
        }
        // Declared float results need float zero even when no input cell witnesses the carrier.
        let float_result = matches!(
            width,
            NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::F64
        );
        if !float_result && !values.iter().any(|v| matches!(v, Value::Float(_))) {
            let overflow = || RunnerError::internal(span, NUMERUS_OVERFLOW);
            let mut total: i128 = 0;
            for value in &values {
                let v = crate::exact_int::int_value(value)
                    .ok_or_else(|| RunnerError::internal(span, "sum element type mismatch"))?;
                total = total.checked_add(v).ok_or_else(overflow)?;
                if !(crate::exact_int::EXACT_MIN..=crate::exact_int::EXACT_MAX).contains(&total) {
                    return Err(overflow());
                }
            }
            let value = crate::exact_int::exact_carrier(total, width).ok_or_else(overflow)?;
            if matches!(width, NumericWidth::I64 | NumericWidth::U64) {
                return Ok(value);
            }
            return match value {
                Value::Int(v) => width_checked_add(v, 0, width, span).map(Value::Int),
                Value::UInt(v) => uint_width_checked_add(v, 0, width, span).map(Value::UInt),
                other => Ok(other),
            };
        }
        // Float carriers sum exactly as dyadic values, then the result store applies any declared
        // element-width rounding.
        Ok(Value::Float(sum_float_values(values, span)?))
    }

    /// Return the first winner or `Nil` if empty. Numbers beat NaN; all-NaN keeps index zero.
    pub(super) fn arg_extremum_index(
        &mut self,
        args: &[MirOperand],
        span: Span,
        want_max: bool,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(
                span,
                "collection argmax/argmin arity",
            ));
        };
        let values = match self.eval_operand(receiver, span)? {
            Value::Array(cell) => cell.borrow().clone(),
            Value::ComplexList(cell) => cell.borrow().to_values(),
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "argmax/argmin receiver type mismatch",
                ));
            }
        };
        let mut winner: Option<usize> = None;
        for (index, value) in values.iter().enumerate() {
            match winner {
                None => winner = Some(index),
                Some(best) => {
                    if arg_extremum_replaces(&values[best], value, want_max, span)? {
                        winner = Some(index);
                    }
                }
            }
        }
        Ok(match winner {
            Some(index) => Value::Int(index as i64),
            None => Value::Nil,
        })
    }

    /// Compare absolute or relative/absolute tolerances; default integer pairs use exact fuzzy
    /// equality.
    pub(super) fn approximate_fractus(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        match args {
            [receiver, other, tolerance] => {
                let receiver = numeric_as_f64(&self.eval_operand(receiver, span)?, span)?;
                let other = numeric_as_f64(&self.eval_operand(other, span)?, span)?;
                let tolerance = numeric_as_f64(&self.eval_operand(tolerance, span)?, span)?;
                Ok(Value::Bool((receiver - other).abs() <= tolerance))
            }
            [receiver, other, rel_tol, abs_tol, negated] => {
                let negated = matches!(self.eval_operand(negated, span)?, Value::Bool(true));
                // Keep integer pairs exact; decimal/float comparisons take the floating path.
                if let Some(equal) =
                    self.integer_fuzzy_equality(receiver, other, rel_tol, abs_tol, span)?
                {
                    return Ok(Value::Bool(equal != negated));
                }
                let width = self.fuzzy_comparison_width(receiver, other);
                let receiver = self.fuzzy_operand(receiver, span)?;
                let other = self.fuzzy_operand(other, span)?;
                let rel_tol = numeric_as_f64(&self.eval_operand(rel_tol, span)?, span)?;
                let abs_tol = numeric_as_f64(&self.eval_operand(abs_tol, span)?, span)?;
                let receiver = Self::fuzzy_value(receiver, width);
                let other = Self::fuzzy_value(other, width);
                let rel_tol = Self::fuzzy_value(rel_tol, width);
                let abs_tol = Self::fuzzy_value(abs_tol, width);
                let limit = (rel_tol * receiver.abs().max(other.abs())).max(abs_tol);
                let equal = (receiver - other).abs() <= limit;
                Ok(Value::Bool(if negated { !equal } else { equal }))
            }
            _ => Err(RunnerError::internal(span, "approximate comparison arity")),
        }
    }

    /// Use `crate::inf::fuzzy_equal` for integer pairs with tolerances `(1e-9, 0)` and no static
    /// decimal operand. `None` delegates other pairs/tolerances to floating comparison.
    #[expect(
        clippy::float_cmp,
        reason = "exact test for the default tolerance pair, not a closeness check"
    )]
    pub(super) fn integer_fuzzy_equality(
        &mut self,
        lhs: &MirOperand,
        rhs: &MirOperand,
        rel_tol: &MirOperand,
        abs_tol: &MirOperand,
        span: Span,
    ) -> Result<Option<bool>, RunnerError> {
        let rel = numeric_as_f64(&self.eval_operand(rel_tol, span)?, span)?;
        let abs = numeric_as_f64(&self.eval_operand(abs_tol, span)?, span)?;
        if rel != 1e-9 || abs != 0.0 {
            return Ok(None);
        }
        let left = self.eval_operand(lhs, span)?;
        let right = self.eval_operand(rhs, span)?;
        if self.operand_decimal_width(lhs).is_some() || self.operand_decimal_width(rhs).is_some() {
            return Ok(None);
        }
        Ok(crate::inf::fuzzy_equal(&left, &right))
    }

    /// Unscale declared decimals and convert Inf nearest-even for f64 fuzzy comparison.
    pub(super) fn fuzzy_operand(
        &mut self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<f64, RunnerError> {
        let value = self.eval_operand(operand, span)?;
        if let Some(big) = crate::inf::to_magnus(&value)
            && (matches!(value, Value::Magnus(_)) || self.operand_is_inf(operand))
        {
            return Ok(crate::inf::to_float(&big, NumericWidth::F64));
        }
        if let Value::Int(scaled) = value
            && let Some(scale) = self
                .operand_decimal_width(operand)
                .and_then(crate::decimal_scale_factor)
        {
            return Ok(scaled as f64 / scale as f64);
        }
        numeric_as_f64(&value, span)
    }

    /// Round through f32 unless width is F64, returning an f64 carrier.
    pub(super) fn fuzzy_value(value: f64, width: NumericWidth) -> f64 {
        if matches!(width, NumericWidth::F64) {
            value
        } else {
            f64::from(value as f32)
        }
    }

    /// Use F64 if either float is F64; F32 for narrower floats; F64 when no float type is known.
    pub(super) fn fuzzy_comparison_width(
        &self,
        lhs: &MirOperand,
        rhs: &MirOperand,
    ) -> NumericWidth {
        let mut saw_f32 = false;
        for operand in [lhs, rhs] {
            let Some(ty) = self.operand_semantic_type(operand) else {
                continue;
            };
            match self.types.get(ty) {
                Type::Primitive(Primitive::Float) => return NumericWidth::F64,
                Type::SizedNumeric(Primitive::Float, width) | Type::PolicyFloat(_, width) => {
                    if matches!(width, NumericWidth::F64) {
                        return NumericWidth::F64;
                    }
                    saw_f32 = true;
                }
                _ => {}
            }
        }
        if saw_f32 {
            NumericWidth::F32
        } else {
            NumericWidth::F64
        }
    }

    /// Get an active Place base-slot type, ignoring projections; non-places/missing metadata yield
    /// `None`.
    pub(super) fn operand_semantic_type(&self, operand: &MirOperand) -> Option<TypeId> {
        let frame = self.frames.last()?;
        let slots = &frame.slots;
        let ty = match operand {
            MirOperand::Temp(id) => slots.temp_ty(*id),
            MirOperand::Place(place) => match place.base {
                radix_mir::MirPlaceBase::Local(id) => slots.local_ty(id),
                radix_mir::MirPlaceBase::Temp(id) => slots.temp_ty(id),
            },
            MirOperand::Value(_) | MirOperand::Constant(_) => None,
        }?;
        Some(ty)
    }
}
