//! Unary and binary operators, including decimal comparison.

use super::{
    Host, MirBinOp, MirOperand, MirUnOp, Runner, RunnerError, Span, Value, add_values,
    compare_values, decimal, decimal_numeric_binop, exact_int, f16_round_f64, gelu_f64, inf,
    int_bitwise_binop, modular_word_bitnot, modular_word_bitwise_binop,
    modular_word_compare_values, modular_word_neg, modular_word_numeric_binop,
    modular_zero_divisor, numeric_binop, value, values_equal,
};

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Dispatch unary scalar operations and the supported tensor lifts. Exact integers and
    /// decimals retain their arithmetic policies; transcendental integer inputs promote to f64.
    /// Domain/carrier mismatches return runner errors. Declared float result rounding happens
    /// later in `eval_value`, not by changing the runtime float carrier here.
    #[expect(
        clippy::cast_precision_loss,
        reason = "sqrt/exp/ln promote Int/UInt operands to f64 for computation, deliberately accepting f64 mantissa precision for large integer magnitudes"
    )]
    pub(crate) fn eval_unop(
        &mut self,
        op: MirUnOp,
        operand: &MirOperand,
        result_ty: radix_mir::MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let width = self.resolve_int_width(result_ty);
        let value = self.eval_operand(operand, span)?;
        let value = if width.is_decimal() {
            self.normalize_decimal_value(value, result_ty.semantic_id(), span)?
        } else {
            value
        };
        let modular = self.modular_word_width(result_ty);
        match op {
            MirUnOp::Neg if matches!(value, Value::Dec(..) | Value::DecWide(..)) => {
                decimal::neg(&value, span)
            }
            MirUnOp::Neg => {
                if let Some(width) = modular {
                    modular_word_neg(value, width, span)
                } else {
                    match exact_int::exact_neg(&value, width, span) {
                        Some(result) => result,
                        None => match value {
                            Value::Float(v) => Ok(Value::Float(-v)),
                            _ => Err(RunnerError::internal(span, "negation type mismatch")),
                        },
                    }
                }
            }
            MirUnOp::Not => value.as_bool(span).map(|value| Value::Bool(!value)),
            MirUnOp::BitNot if let Some(bits) = self.bits_width(result_ty) => {
                value::bits_not(&value, bits, span)
            }
            MirUnOp::BitNot => {
                if let Some(width) = modular {
                    modular_word_bitnot(value, width, span)
                } else {
                    exact_int::exact_bitnot(&value, width, span).unwrap_or_else(|| {
                        Err(RunnerError::internal(
                            span,
                            "bitnot requires numerus operand",
                        ))
                    })
                }
            }
            MirUnOp::IsNil => Ok(Value::Bool(matches!(value, Value::Nil))),
            MirUnOp::IsNotNil => Ok(Value::Bool(!matches!(value, Value::Nil))),
            MirUnOp::Sqrt => match value {
                Value::Float(v) if v >= 0.0 => Ok(Value::Float(v.sqrt())),
                Value::Float(_) => Err(RunnerError::internal(span, "sqrt of negative float")),
                Value::Int(v) if v >= 0 => Ok(Value::Float((v as f64).sqrt())),
                Value::UInt(v) => Ok(Value::Float((v as f64).sqrt())),
                Value::Tensor(tensor) => self.map_tensor_unary(&tensor, span, &mut |v| match v {
                    Value::Float(f) if *f >= 0.0 => Ok(Value::Float(f.sqrt())),
                    Value::Float(_) => {
                        Err(RunnerError::internal(span, "tensor sqrt of negative float"))
                    }
                    Value::Int(i) if *i >= 0 => Ok(Value::Float((*i as f64).sqrt())),
                    Value::UInt(u) => Ok(Value::Float((*u as f64).sqrt())),
                    _ => Err(RunnerError::internal(
                        span,
                        "tensor sqrt element type mismatch",
                    )),
                }),
                _ => Err(RunnerError::internal(
                    span,
                    "sqrt requires non-negative numeric",
                )),
            },
            MirUnOp::Relu => match value {
                Value::Float(v) => Ok(Value::Float(v.max(0.0))),
                Value::Int(v) => Ok(Value::Int(v.max(0))),
                _ => Err(RunnerError::internal(span, "relu requires numeric operand")),
            },
            MirUnOp::Gelu => match value {
                Value::Float(v) => Ok(Value::Float(gelu_f64(v))),
                Value::Tensor(tensor) => self.map_tensor_unary(&tensor, span, &mut |v| match v {
                    Value::Float(f) => Ok(Value::Float(gelu_f64(*f))),
                    _ => Err(RunnerError::internal(
                        span,
                        "tensor gelu element type mismatch",
                    )),
                }),
                _ => Err(RunnerError::internal(span, "gelu requires float operand")),
            },
            MirUnOp::Tanh => match value {
                Value::Float(v) => Ok(Value::Float(v.tanh())),
                Value::Tensor(tensor) => self.map_tensor_unary(&tensor, span, &mut |v| match v {
                    Value::Float(f) => Ok(Value::Float(f.tanh())),
                    _ => Err(RunnerError::internal(
                        span,
                        "tensor tanh element type mismatch",
                    )),
                }),
                _ => Err(RunnerError::internal(span, "tanh requires float operand")),
            },
            MirUnOp::Exp => {
                let result = match value {
                    Value::Float(v) => v.exp(),
                    Value::Int(v) => (v as f64).exp(),
                    Value::UInt(v) => (v as f64).exp(),
                    Value::Tensor(tensor) => {
                        return self.map_tensor_unary(&tensor, span, &mut |v| match v {
                            Value::Float(f) => {
                                let r = f.exp();
                                if r.is_finite() {
                                    Ok(Value::Float(r))
                                } else {
                                    Err(RunnerError::internal(span, "tensor exp overflow"))
                                }
                            }
                            _ => Err(RunnerError::internal(
                                span,
                                "tensor exp element type mismatch",
                            )),
                        });
                    }
                    _ => return Err(RunnerError::internal(span, "exp requires numeric operand")),
                };
                if result.is_finite() {
                    Ok(Value::Float(result))
                } else {
                    Err(RunnerError::internal(span, "exp overflow"))
                }
            }
            MirUnOp::Log => {
                let result = match value {
                    Value::Float(v) if v > 0.0 => v.ln(),
                    Value::Int(v) if v > 0 => (v as f64).ln(),
                    Value::UInt(v) if v > 0 => (v as f64).ln(),
                    Value::Float(_) | Value::Int(_) | Value::UInt(_) => {
                        return Err(RunnerError::internal(span, "log requires positive input"));
                    }
                    _ => return Err(RunnerError::internal(span, "log requires numeric operand")),
                };
                if result.is_finite() {
                    Ok(Value::Float(result))
                } else {
                    Err(RunnerError::internal(
                        span,
                        "log produced non-finite result",
                    ))
                }
            }
            MirUnOp::F16Round => {
                // Retain only precision available in a binary16 register, then widen for the
                // runner's float carrier; tensors apply the same operation element by element.
                match value {
                    Value::Float(v) => Ok(Value::Float(f16_round_f64(v))),
                    Value::Int(v) => Ok(Value::Float(f16_round_f64(v as f64))),
                    Value::UInt(v) => Ok(Value::Float(f16_round_f64(v as f64))),
                    Value::Tensor(tensor) => {
                        self.map_tensor_unary(&tensor, span, &mut |element| match element {
                            Value::Float(v) => Ok(Value::Float(f16_round_f64(*v))),
                            _ => Err(RunnerError::internal(
                                span,
                                "tensor f16-round element type mismatch",
                            )),
                        })
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "f16-round requires numeric operand",
                    )),
                }
            }
        }
    }

    /// A computed decimal carries its own scale; a stored signed carrier uses its operand's
    /// declared decimal width. Returns `(carrier, scale digits)`, or `None` when the carrier/type
    /// pair is not recognized as decimal, not when a scale is pending.
    pub(crate) fn decimal_side(&self, operand: &MirOperand, value: &Value) -> Option<(i128, u32)> {
        match value {
            Value::Dec(carrier, scale) => Some((*carrier, *scale)),
            Value::Int(carrier) => self
                .operand_decimal_width(operand)
                .map(|_| (i128::from(*carrier), crate::decimal::STORED_SCALE)),
            _ => None,
        }
    }

    /// Arbitrary-precision decimal carrier and scale, covering `Value::DecWide` as well.
    pub(crate) fn decimal_side_wide(
        &self,
        operand: &MirOperand,
        value: &Value,
    ) -> Option<(handroll::Magnus, u32)> {
        match value {
            Value::DecWide(carrier, scale) => Some(((**carrier).clone(), *scale)),
            _ => self
                .decimal_side(operand, value)
                .map(|(carrier, scale)| (handroll::Magnus::from_i128(carrier), scale)),
        }
    }

    /// Exact comparison of a decimal with a float, an integer or another
    /// decimal. Two stored carriers compare as plain integers, so
    /// that pair returns `None` and takes the ordinary path.
    pub(crate) fn decimal_comparison(
        &self,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
        left: &Value,
        right: &Value,
    ) -> Option<bool> {
        if !matches!(
            op,
            MirBinOp::Lt
                | MirBinOp::Gt
                | MirBinOp::LtEq
                | MirBinOp::GtEq
                | MirBinOp::Eq
                | MirBinOp::NotEq
        ) {
            return None;
        }
        let as_magnus = |value: &Value| match value {
            Value::Int(v) => Some(handroll::Magnus::from_i64(*v)),
            Value::UInt(v) => Some(handroll::Magnus::from_u64(*v)),
            Value::Magnus(big) => Some((**big).clone()),
            _ => None,
        };
        let ordering =
            if matches!(left, Value::DecWide(..)) || matches!(right, Value::DecWide(..)) {
                match (
                    self.decimal_side_wide(lhs, left),
                    self.decimal_side_wide(rhs, right),
                ) {
                    (Some((la, ls)), Some((rb, rs))) => {
                        Some(decimal::compare_wide((&la, ls), (&rb, rs)))
                    }
                    (Some((la, ls)), None) => match right {
                        Value::Float(f) => decimal::compare_wide_float(&la, ls, *f),
                        other => Some(decimal::compare_wide((&la, ls), (&as_magnus(other)?, 0))),
                    },
                    (None, Some((rb, rs))) => match left {
                        Value::Float(f) => decimal::compare_wide_float(&rb, rs, *f)
                            .map(std::cmp::Ordering::reverse),
                        other => Some(decimal::compare_wide((&as_magnus(other)?, 0), (&rb, rs))),
                    },
                    (None, None) => return None,
                }
            } else {
                let as_i128 = |value: &Value| match value {
                    Value::Int(v) => Some(i128::from(*v)),
                    Value::UInt(v) => Some(i128::from(*v)),
                    _ => None,
                };
                let (l, r) = (self.decimal_side(lhs, left), self.decimal_side(rhs, right));
                match (l, r) {
                    (Some(a), Some(b)) => {
                        if !matches!(left, Value::Dec(..)) && !matches!(right, Value::Dec(..)) {
                            return None;
                        }
                        Some(decimal::compare(a, b))
                    }
                    (Some((scaled, scale)), None) => match right {
                        Value::Float(f) => {
                            exact_int::cmp_scaled_float(scaled, decimal::pow10(scale)?, *f)
                        }
                        // Do not round an arbitrary-precision integer through a float for comparison.
                        Value::Magnus(big) => Some(
                            inf::cmp_magnus_scaled(big, scaled, decimal::pow10(scale)?).reverse(),
                        ),
                        other => Some(decimal::compare((scaled, scale), (as_i128(other)?, 0))),
                    },
                    (None, Some((scaled, scale))) => match left {
                        Value::Float(f) => {
                            exact_int::cmp_scaled_float(scaled, decimal::pow10(scale)?, *f)
                                .map(std::cmp::Ordering::reverse)
                        }
                        Value::Magnus(big) => {
                            Some(inf::cmp_magnus_scaled(big, scaled, decimal::pow10(scale)?))
                        }
                        other => Some(decimal::compare((as_i128(other)?, 0), (scaled, scale))),
                    },
                    (None, None) => return None,
                }
            };
        // A NaN float compares unequal to everything and orders nowhere.
        Some(match op {
            MirBinOp::Lt => ordering.is_some_and(std::cmp::Ordering::is_lt),
            MirBinOp::Gt => ordering.is_some_and(std::cmp::Ordering::is_gt),
            MirBinOp::LtEq => ordering.is_some_and(std::cmp::Ordering::is_le),
            MirBinOp::GtEq => ordering.is_some_and(std::cmp::Ordering::is_ge),
            MirBinOp::Eq => ordering.is_some_and(std::cmp::Ordering::is_eq),
            _ => ordering.is_none_or(std::cmp::Ordering::is_ne),
        })
    }

    /// Evaluate both operands left-to-right, then dispatch by decimal, raw-bits, modular-word,
    /// or ordinary numeric policy. Operand-origin metadata preserves modular behavior when result
    /// typing lost it. Boolean/coalescing operations here are eager; source short-circuit effects
    /// must already be represented by CFG edges. Arithmetic failures return structured errors.
    pub(crate) fn eval_binop(
        &mut self,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
        result_ty: radix_mir::MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let word_route = op.word_route_width();
        let op = op.without_word_route();
        let width = self.resolve_int_width(result_ty);
        let left = self.eval_operand(lhs, span)?;
        let right = self.eval_operand(rhs, span)?;
        let (left, right) = if width.is_decimal() {
            (
                self.normalize_decimal_value(left, result_ty.semantic_id(), span)?,
                self.normalize_decimal_value(right, result_ty.semantic_id(), span)?,
            )
        } else {
            (left, right)
        };
        if let Some(compared) = self.decimal_comparison(op, lhs, rhs, &left, &right) {
            return Ok(Value::Bool(compared));
        }
        if let Some(bits) = self.bits_width(result_ty)
            && matches!(
                op,
                MirBinOp::BitAnd
                    | MirBinOp::BitOr
                    | MirBinOp::BitXor
                    | MirBinOp::Shl
                    | MirBinOp::Shr
            )
        {
            return value::bits_binop(&left, &right, op, bits, span);
        }
        let modular = self.modular_word_width(result_ty);
        // PERF: modular-origin probes feed wrapping-u64 arithmetic and the Div/Mod zero-divisor
        // check, and a modular word operand cannot appear under a float or decimal result width.
        // Skip the probes for every other operator.
        let modular_probe = matches!(
            op,
            MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div | MirBinOp::Mod
        ) && !width.is_float()
            && !width.is_decimal();
        // Range-based typing may erase a `wrapping<u64>` result type. Add, subtract, and
        // multiply remain exact until a wrapping destination store consumes the result.
        if let Some(modular) = modular {
            return match op {
                MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div | MirBinOp::Mod => {
                    modular_word_numeric_binop(left, right, op, modular, span)
                }
                MirBinOp::Eq => Ok(Value::Bool(values_equal(&left, &right))),
                MirBinOp::NotEq => Ok(Value::Bool(!values_equal(&left, &right))),
                MirBinOp::Lt | MirBinOp::Gt | MirBinOp::LtEq | MirBinOp::GtEq => {
                    modular_word_compare_values(left, right, op, span)
                }
                MirBinOp::BitAnd
                | MirBinOp::BitOr
                | MirBinOp::BitXor
                | MirBinOp::Shl
                | MirBinOp::Shr => modular_word_bitwise_binop(left, right, op, modular, span),
                _ => Err(RunnerError::internal(span, "invalid modulus operator")),
            };
        }
        // A modular-origin `/` or `%` that range-based typing gave a plain
        // integer result still traps a zero divisor as a modular failure, before
        // the checked `numerus` dispatch below reports its own division issue.
        // A nonzero divisor runs the exact integer math and reduces at the
        // store, exactly as any other wrapping intermediate does.
        let modular_origin = modular_probe && word_route.is_some();
        if let Some(error) = modular_zero_divisor(op, &right, modular_origin, span) {
            return Err(error);
        }
        match op {
            MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div | MirBinOp::Mod
                if width.is_decimal() =>
            {
                decimal_numeric_binop(left, right, op, width, span)
            }
            MirBinOp::Add => add_values(left, right, width, span),
            MirBinOp::Sub => numeric_binop(left, right, op, |a, b| a - b, width, span),
            MirBinOp::Mul => numeric_binop(left, right, op, |a, b| a * b, width, span),
            MirBinOp::Div => numeric_binop(left, right, op, |a, b| a / b, width, span),
            MirBinOp::Mod => {
                numeric_binop(left, right, op, exact_int::float_floor_rem, width, span)
            }
            MirBinOp::Eq => Ok(Value::Bool(values_equal(&left, &right))),
            MirBinOp::NotEq => Ok(Value::Bool(!values_equal(&left, &right))),
            MirBinOp::Lt | MirBinOp::Gt | MirBinOp::LtEq | MirBinOp::GtEq => {
                compare_values(left, right, op, span)
            }
            // MIR-level And/Or has already evaluated both operands above. Source short-circuit
            // effects must be expressed by Branch edges, not deferred to Rust's && or || here.
            MirBinOp::And => Ok(Value::Bool(left.as_bool(span)? && right.as_bool(span)?)),
            MirBinOp::Or => Ok(Value::Bool(left.as_bool(span)? || right.as_bool(span)?)),
            MirBinOp::Coalesce => {
                if matches!(left, Value::Nil) {
                    Ok(right)
                } else {
                    Ok(left)
                }
            }
            MirBinOp::BitAnd
            | MirBinOp::BitOr
            | MirBinOp::BitXor
            | MirBinOp::Shl
            | MirBinOp::Shr => int_bitwise_binop(left, right, op, width, span),
            MirBinOp::DivWord(_) | MirBinOp::ModWord(_) => Err(RunnerError::internal(
                span,
                "word division route was not normalized",
            )),
        }
    }
}
