//! Tensor reductions and activations: mean, rank, norm, extremum, unary math,
//! `gelu`, `relu`, softmax variants, and cross entropy.

use super::{
    DenseKind, MirBinaryMathFunction, MirMathFunction, MirOperand, MirType, NUMERUS_OVERFLOW,
    NumericWidth, Rc, RefCell, Runner, RunnerError, Span, TensorValue, Value,
    apply_binary_math_function, apply_math_function, gelu_f64, numeric_as_f64, round_float,
    row_softmax, tensor_kind, tensor_value_kind, tensor_value_typed,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Average logical cells in f64; empty input yields NaN.
    pub(super) fn tensor_mean(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor mean arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let values = self.tensor_logical_values(&tensor, span)?;
        let mut sum = 0.0;
        for value in &values {
            sum += numeric_as_f64(value, span)?;
        }
        Ok(Value::Float(sum / values.len() as f64))
    }

    /// Return dimension count, not element count.
    pub(super) fn tensor_rank(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor rank arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        Ok(Value::Int(tensor.borrow().shape.len() as i64))
    }

    /// Compute the Euclidean norm in f64. Float storage/boxed float cells return Float; U64 storage
    /// casts to `UInt`, and other integer storage casts to Int, potentially truncating the norm.
    pub(super) fn tensor_norm(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor norm arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let kind = tensor_kind(&tensor);
        let values = self.tensor_logical_values(&tensor, span)?;
        let mut sum = 0.0;
        for value in &values {
            let x = numeric_as_f64(value, span)?;
            sum += x * x;
        }
        let norm = sum.sqrt();
        if matches!(kind, Some(DenseKind::F32 | DenseKind::F64))
            || (kind.is_none() && values.iter().any(|v| matches!(v, Value::Float(_))))
        {
            return Ok(Value::Float(norm));
        }
        Ok(match kind {
            Some(DenseKind::U64) => Value::UInt(norm as u64),
            _ => Value::Int(norm as i64),
        })
    }

    /// Compare integer cells exactly and float cells in f64; empty inputs yield the
    /// supplied identity or `Nil`.
    pub(super) fn tensor_extremum(
        &mut self,
        args: &[MirOperand],
        span: Span,
        op: fn(f64, f64) -> f64,
        label: &str,
    ) -> Result<Value, RunnerError> {
        let Some(receiver) = args.first() else {
            return Err(RunnerError::internal(span, format!("tensor {label} arity")));
        };
        if args.len() > 2 {
            return Err(RunnerError::internal(span, format!("tensor {label} arity")));
        }
        let identity = if let Some(identity) = args.get(1) {
            Some(self.eval_operand(identity, span)?)
        } else {
            None
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let values = self.tensor_logical_values(&tensor, span)?;
        let mut values = values.iter();
        let Some(first) = values.next() else {
            return Ok(match identity {
                Some(identity) => identity,
                None => Value::Nil,
            });
        };
        if !matches!(first, Value::Float(_)) && crate::inf::to_magnus(first).is_none() {
            return Err(RunnerError::internal(
                span,
                "tensor numeric element type mismatch",
            ));
        }
        let mut result = first.clone();
        for value in values {
            result = match (&result, value) {
                (Value::Float(a), Value::Float(b)) => Value::Float(op(*a, *b)),
                _ => match (crate::inf::to_magnus(&result), crate::inf::to_magnus(value)) {
                    (Some(a), Some(b)) => {
                        if (label == "max" && b > a) || (label == "min" && b < a) {
                            value.clone()
                        } else {
                            result
                        }
                    }
                    _ => {
                        return Err(RunnerError::internal(
                            span,
                            "tensor numeric element type mismatch",
                        ));
                    }
                },
            };
        }
        Ok(result)
    }

    /// Map logical cells into a fresh same-shape tensor; retain backing kind only if lossless.
    ///
    /// # Errors
    ///
    /// Propagates read, mapping, and construction errors.
    pub(crate) fn map_tensor_unary(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        span: Span,
        op: &mut dyn FnMut(&Value) -> Result<Value, RunnerError>,
    ) -> Result<Value, RunnerError> {
        let shape = tensor.borrow().shape.clone();
        let values = self.tensor_logical_values(tensor, span)?;
        let data = values.iter().map(&mut *op).collect::<Result<Vec<_>, _>>()?;
        tensor_value_kind(data, tensor_kind(tensor), shape, span)
    }

    /// Negate Int/Float cells; other carriers fail. `i64::MIN` can panic with overflow checks
    /// enabled.
    pub(super) fn tensor_neg(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor neg arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        self.map_tensor_unary(&tensor, span, &mut |v| {
            Ok(match v {
                Value::Int(n) => Value::Int(-n),
                Value::Float(f) => Value::Float(-f),
                _ => {
                    return Err(RunnerError::internal(
                        span,
                        "tensor neg element type mismatch",
                    ));
                }
            })
        })
    }

    /// Map host float math, or exact integer abs, across logical cells. Float results round at the
    /// result element width; each cell then passes through the declared element's store policy.
    /// Unsupported carriers and integer overflow return errors; float domain misses yield NaN.
    pub(super) fn tensor_math(
        &mut self,
        function: MirMathFunction,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor math arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let element = self.tensor_element_type(return_ty);
        let width =
            element.and_then(|element| self.prepared.width_facts.effective(self.types, element));
        let int_width = width.unwrap_or(NumericWidth::I64);
        let float_width = width
            .filter(|width| width.is_float())
            .unwrap_or(NumericWidth::F64);
        let shape = tensor.borrow().shape.clone();
        let values = self.tensor_logical_values(&tensor, span)?;
        let mut data = Vec::with_capacity(values.len());
        for value in &values {
            let mapped = match value {
                Value::Float(number) => Value::Float(round_float(
                    apply_math_function(function, *number),
                    float_width,
                )),
                Value::Int(_) | Value::UInt(_) if function == MirMathFunction::Abs => {
                    let exact = crate::exact_int::int_value(value)
                        .ok_or_else(|| RunnerError::internal(span, "tensor abs element"))?
                        .abs();
                    crate::exact_int::exact_carrier(exact, int_width)
                        .ok_or_else(|| RunnerError::internal(span, NUMERUS_OVERFLOW))?
                }
                _ => {
                    return Err(RunnerError::internal(
                        span,
                        format!("tensor {} element type mismatch", function.name()),
                    ));
                }
            };
            data.push(match element {
                Some(element) => self.store_tensor_element(element, mapped, span)?,
                None => mapped,
            });
        }
        tensor_value_typed(self.types, data, element, shape, span)
    }

    /// Elementwise binary float lift over two equal-shape tensor operands: no
    /// broadcasting. Each element pair is host f64 math, rounded to the result
    /// element width; a domain miss yields NaN and an overflow infinity.
    pub(super) fn tensor_math2(
        &mut self,
        function: MirBinaryMathFunction,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [receiver, argument] = args else {
            return Err(RunnerError::internal(span, "tensor math2 arity"));
        };
        let left = self.tensor_arg(receiver, span)?;
        let right = self.tensor_arg(argument, span)?;
        let element = self.tensor_element_type(return_ty);
        let width =
            element.and_then(|element| self.prepared.width_facts.effective(self.types, element));
        let float_width = width
            .filter(|width| width.is_float())
            .unwrap_or(NumericWidth::F64);
        let shape = left.borrow().shape.clone();
        if right.borrow().shape != shape {
            return Err(RunnerError::internal(
                span,
                "tensor math2 operand shapes differ",
            ));
        }
        let ys = self.tensor_logical_values(&left, span)?;
        let xs = self.tensor_logical_values(&right, span)?;
        let mut data = Vec::with_capacity(ys.len());
        for (y, x) in ys.into_iter().zip(xs) {
            let (Value::Float(y), Value::Float(x)) = (y, x) else {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor {} element type mismatch", function.name()),
                ));
            };
            let mapped = Value::Float(round_float(
                apply_binary_math_function(function, y, x),
                float_width,
            ));
            data.push(match element {
                Some(element) => self.store_tensor_element(element, mapped, span)?,
                None => mapped,
            });
        }
        tensor_value_typed(self.types, data, element, shape, span)
    }

    /// Apply host f64 math, rounding to declared width; domain misses yield NaN.
    /// Decimal `sqrt` routes to exact scaled half-even decimal math instead.
    pub(super) fn scalar_math(
        &mut self,
        function: MirMathFunction,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "scalar math arity"));
        };
        if function == MirMathFunction::Sqrt && self.resolve_int_width(return_ty).is_decimal() {
            let value = self.eval_operand(receiver, span)?;
            return crate::decimal::sqrt(&value, span);
        }
        let number = match self.eval_operand(receiver, span)? {
            Value::Float(number) => number,
            Value::Int(number) => number as f64,
            Value::UInt(number) => number as f64,
            _ => {
                return Err(RunnerError::internal(
                    span,
                    format!("scalar {} receiver type mismatch", function.name()),
                ));
            }
        };
        let width = self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            .filter(|width| width.is_float())
            .unwrap_or(NumericWidth::F64);
        Ok(Value::Float(round_float(
            apply_math_function(function, number),
            width,
        )))
    }

    pub(super) fn scalar_sincos(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [x] = args else {
            return Err(RunnerError::internal(span, "sincos arity"));
        };
        let Value::Float(x) = self.eval_operand(x, span)? else {
            return Err(RunnerError::internal(span, "sincos operand type mismatch"));
        };
        let radix_types::Type::Tuple(members) = self.types.get(return_ty.semantic_id()) else {
            return Err(RunnerError::internal(span, "sincos result type mismatch"));
        };
        let [sine_ty, _] = members.as_slice() else {
            return Err(RunnerError::internal(span, "sincos result arity"));
        };
        let width = self
            .prepared
            .width_facts
            .effective(self.types, *sine_ty)
            .unwrap_or(NumericWidth::F64);
        let (sin, cos) = libm::sincos(x);
        let format = width
            .float_format()
            .unwrap_or(radix_types::FloatFormat::F64);
        Ok(Value::Tuple(vec![
            Value::Float(format.round_f64(sin)),
            Value::Float(format.round_f64(cos)),
        ]))
    }

    /// Host `atan2(y, x)` over `[y, x]`, rounded to the declared width.
    pub(super) fn scalar_atan2(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [y, x] = args else {
            return Err(RunnerError::internal(span, "atan2 arity"));
        };
        let (Value::Float(y), Value::Float(x)) =
            (self.eval_operand(y, span)?, self.eval_operand(x, span)?)
        else {
            return Err(RunnerError::internal(span, "atan2 operand type mismatch"));
        };
        let width = self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            .filter(|width| width.is_float())
            .unwrap_or(NumericWidth::F64);
        Ok(Value::Float(round_float(y.atan2(x), width)))
    }

    /// Host `hypot(y, x)` over `[y, x]`, rounded to the declared width.
    pub(super) fn scalar_hypot(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [y, x] = args else {
            return Err(RunnerError::internal(span, "hypot arity"));
        };
        let (Value::Float(y), Value::Float(x)) =
            (self.eval_operand(y, span)?, self.eval_operand(x, span)?)
        else {
            return Err(RunnerError::internal(span, "hypot operand type mismatch"));
        };
        let width = self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            .filter(|width| width.is_float())
            .unwrap_or(NumericWidth::F64);
        Ok(Value::Float(round_float(y.hypot(x), width)))
    }

    /// Exact single-rounded `x * 2^k` in the receiver's float format.
    pub(super) fn scalar_ldexp(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [x_op, k_op] = args else {
            return Err(RunnerError::internal(span, "ldexp arity"));
        };
        let Value::Float(x) = self.eval_operand(x_op, span)? else {
            return Err(RunnerError::internal(span, "ldexp receiver type mismatch"));
        };
        let k: i128 = match self.eval_operand(k_op, span)? {
            Value::Int(k) => i128::from(k),
            Value::UInt(k) => i128::from(k),
            _ => return Err(RunnerError::internal(span, "ldexp exponent type mismatch")),
        };
        let format = self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            .and_then(NumericWidth::float_format)
            .unwrap_or(radix_types::FloatFormat::F64);
        Ok(Value::Float(format.ldexp(x, k)))
    }

    /// Elementwise `x.ldexp(k)` on a float tensor with either a scalar integer
    /// exponent or an equal-shape integer tensor of exponents.
    pub(super) fn tensor_ldexp(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [receiver, exponent] = args else {
            return Err(RunnerError::internal(span, "tensor ldexp arity"));
        };
        let left = self.tensor_arg(receiver, span)?;
        let exp_val = self.eval_operand(exponent, span)?;
        let element = self.tensor_element_type(return_ty);
        let format = element
            .and_then(|element| self.prepared.width_facts.effective(self.types, element))
            .and_then(NumericWidth::float_format)
            .unwrap_or(radix_types::FloatFormat::F64);
        let shape = left.borrow().shape.clone();
        let xs = self.tensor_logical_values(&left, span)?;
        let mut data = Vec::with_capacity(xs.len());
        match exp_val {
            Value::Int(k) => {
                let k = i128::from(k);
                for x in xs {
                    let Value::Float(x) = x else {
                        return Err(RunnerError::internal(
                            span,
                            "tensor ldexp element type mismatch",
                        ));
                    };
                    let mapped = Value::Float(format.ldexp(x, k));
                    data.push(match element {
                        Some(element) => self.store_tensor_element(element, mapped, span)?,
                        None => mapped,
                    });
                }
            }
            Value::UInt(k) => {
                let k = i128::from(k);
                for x in xs {
                    let Value::Float(x) = x else {
                        return Err(RunnerError::internal(
                            span,
                            "tensor ldexp element type mismatch",
                        ));
                    };
                    let mapped = Value::Float(format.ldexp(x, k));
                    data.push(match element {
                        Some(element) => self.store_tensor_element(element, mapped, span)?,
                        None => mapped,
                    });
                }
            }
            Value::Tensor(right) => {
                if right.borrow().shape != shape {
                    return Err(RunnerError::internal(
                        span,
                        "tensor ldexp operand shapes differ",
                    ));
                }
                let ks = self.tensor_logical_values(&right, span)?;
                for (x, k_val) in xs.into_iter().zip(ks) {
                    let Value::Float(x) = x else {
                        return Err(RunnerError::internal(
                            span,
                            "tensor ldexp element type mismatch",
                        ));
                    };
                    let k = match k_val {
                        Value::Int(k) => i128::from(k),
                        Value::UInt(k) => i128::from(k),
                        _ => {
                            return Err(RunnerError::internal(
                                span,
                                "tensor ldexp exponent element type mismatch",
                            ));
                        }
                    };
                    let mapped = Value::Float(format.ldexp(x, k));
                    data.push(match element {
                        Some(element) => self.store_tensor_element(element, mapped, span)?,
                        None => mapped,
                    });
                }
            }
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "tensor ldexp exponent type mismatch",
                ));
            }
        }
        tensor_value_typed(self.types, data, element, shape, span)
    }

    /// Scalar fused multiply-add `a.fma(b, c)` with single rounding in the destination float format.
    pub(super) fn scalar_fma(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [a_op, b_op, c_op] = args else {
            return Err(RunnerError::internal(span, "fma arity"));
        };
        let (Value::Float(a), Value::Float(b), Value::Float(c)) = (
            self.eval_operand(a_op, span)?,
            self.eval_operand(b_op, span)?,
            self.eval_operand(c_op, span)?,
        ) else {
            return Err(RunnerError::internal(span, "fma operand type mismatch"));
        };
        let format = self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            .and_then(NumericWidth::float_format)
            .unwrap_or(radix_types::FloatFormat::F64);
        Ok(Value::Float(format.fma(a, b, c)))
    }

    /// Elementwise fused multiply-add `a.fma(b, c)` over three equal-shape float tensors.
    pub(super) fn tensor_fma(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [a_op, b_op, c_op] = args else {
            return Err(RunnerError::internal(span, "tensor fma arity"));
        };
        let a_tensor = self.tensor_arg(a_op, span)?;
        let b_tensor = self.tensor_arg(b_op, span)?;
        let c_tensor = self.tensor_arg(c_op, span)?;
        let shape = a_tensor.borrow().shape.clone();
        if b_tensor.borrow().shape != shape || c_tensor.borrow().shape != shape {
            return Err(RunnerError::internal(
                span,
                "tensor fma operand shapes differ",
            ));
        }
        let element = self.tensor_element_type(return_ty);
        let format = element
            .and_then(|element| self.prepared.width_facts.effective(self.types, element))
            .and_then(NumericWidth::float_format)
            .unwrap_or(radix_types::FloatFormat::F64);
        let as_vals = self.tensor_logical_values(&a_tensor, span)?;
        let bs_vals = self.tensor_logical_values(&b_tensor, span)?;
        let cs_vals = self.tensor_logical_values(&c_tensor, span)?;
        let mut data = Vec::with_capacity(as_vals.len());
        for ((a, b), c) in as_vals.into_iter().zip(bs_vals).zip(cs_vals) {
            let (Value::Float(a), Value::Float(b), Value::Float(c)) = (a, b, c) else {
                return Err(RunnerError::internal(
                    span,
                    "tensor fma element type mismatch",
                ));
            };
            let mapped = Value::Float(format.fma(a, b, c));
            data.push(match element {
                Some(element) => self.store_tensor_element(element, mapped, span)?,
                None => mapped,
            });
        }
        tensor_value_typed(self.types, data, element, shape, span)
    }

    /// Map runner GELU over Float cells; retain shape/compatible backing kind.
    pub(super) fn tensor_gelu(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor gelu arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        self.map_tensor_unary(&tensor, span, &mut |v| match v {
            Value::Float(f) => Ok(Value::Float(gelu_f64(*f))),
            _ => Err(RunnerError::internal(
                span,
                "tensor gelu element type mismatch",
            )),
        })
    }

    /// Map Int/Float cells to max with zero; reject other carriers.
    pub(super) fn tensor_relu(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor relu arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        self.map_tensor_unary(&tensor, span, &mut |v| match v {
            Value::Float(f) => Ok(Value::Float(f.max(0.0))),
            Value::Int(i) => Ok(Value::Int((*i).max(0))),
            _ => Err(RunnerError::internal(
                span,
                "tensor relu element type mismatch",
            )),
        })
    }

    /// Normalize each last-axis row; requires positive extents and rank at least one. Leading axes
    /// form batches.
    pub(super) fn tensor_softmax(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor softmax arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let shape = tensor.borrow().shape.clone();

        if shape.is_empty() {
            return Err(RunnerError::internal(
                span,
                "tensor softmax requires non-empty tensor",
            ));
        }
        if shape.contains(&0) {
            return Err(RunnerError::internal(
                span,
                "tensor softmax requires all dimensions to be positive",
            ));
        }

        let rank = shape.len();
        let last_dim = shape[rank - 1] as usize;
        let values = self.tensor_logical_values(&tensor, span)?;
        let batch = values.len() / last_dim;

        let mut out_data = Vec::with_capacity(values.len());
        for b in 0..batch {
            let base = b * last_dim;
            let row = row_softmax(&values, base, last_dim, span)?;
            out_data.extend(row.into_iter().map(Value::Float));
        }
        tensor_value_kind(out_data, tensor_kind(&tensor), shape, span)
    }

    /// Normalize each row through the diagonal of its own `[rows, cols]` matrix; later columns
    /// are zero. Ranks 3-4 are a batch of such matrices (the leading axes), each masked alone:
    /// row `r` of a matrix sees columns `0 ..= r`.
    pub(super) fn tensor_causal_masked_softmax(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(
                span,
                "tensor causal masked softmax arity",
            ));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let shape = tensor.borrow().shape.clone();
        if !(2..=4).contains(&shape.len()) {
            return Err(RunnerError::internal(
                span,
                "tensor causal masked softmax requires a rank-2 to rank-4 tensor",
            ));
        }
        if shape.iter().any(|extent| *extent <= 0) {
            return Err(RunnerError::internal(
                span,
                "tensor causal masked softmax requires positive dimensions",
            ));
        }
        let rank = shape.len();
        let (rows, cols) = (shape[rank - 2] as usize, shape[rank - 1] as usize);
        let batch: usize = shape[..rank - 2]
            .iter()
            .map(|extent| *extent as usize)
            .product();

        let values = self.tensor_logical_values(&tensor, span)?;
        let mut out_data = Vec::with_capacity(values.len());
        for matrix in 0..batch {
            for row_index in 0..rows {
                let visible = (row_index + 1).min(cols);
                let row = row_softmax(&values, (matrix * rows + row_index) * cols, visible, span)?;
                out_data.extend(row.into_iter().map(Value::Float));
                for _ in visible..cols {
                    out_data.push(Value::Float(0.0));
                }
            }
        }
        tensor_value_kind(out_data, tensor_kind(&tensor), shape, span)
    }

    /// Return `-sum(target * log_softmax(logits)) / batch` as Float. Inputs must have the
    /// same positive rank-one/two shape. A vector is one batch; a matrix has one batch per row, so
    /// normalization is by rows, not classes.
    pub(super) fn tensor_crux_entropia(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [logits, targets] = args else {
            return Err(RunnerError::internal(span, "tensor crux_entropia arity"));
        };
        let logits = self.tensor_arg(logits, span)?;
        let targets = self.tensor_arg(targets, span)?;
        let logits_shape = logits.borrow().shape.clone();
        let targets_shape = targets.borrow().shape.clone();

        let shape = &logits_shape;
        if shape.is_empty() {
            return Err(RunnerError::internal(
                span,
                "tensor crux_entropia requires non-empty tensor",
            ));
        }
        if shape.len() > 2 {
            return Err(RunnerError::internal(
                span,
                "tensor crux_entropia requires rank-1 or rank-2 tensor",
            ));
        }
        if shape.contains(&0) {
            return Err(RunnerError::internal(
                span,
                "tensor crux_entropia requires all dimensions to be positive",
            ));
        }
        if logits_shape != targets_shape {
            return Err(RunnerError::internal(
                span,
                "tensor crux_entropia shape mismatch",
            ));
        }

        let rank = shape.len();
        let last_dim = shape[rank - 1] as usize;
        let logits_values = self.tensor_logical_values(&logits, span)?;
        let target_values = self.tensor_logical_values(&targets, span)?;
        let batch = logits_values.len() / last_dim;
        let mut total_loss = 0.0_f64;
        let mut unscaled = 0.0_f64;
        for b in 0..batch {
            let base = b * last_dim;
            let row: Vec<f64> = logits_values[base..base + last_dim]
                .iter()
                .map(|value| numeric_as_f64(value, span))
                .collect::<Result<_, _>>()?;
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            // Keep small tails when the largest probability is close to one.
            let mut skipped_max = false;
            let tail = row.iter().fold(0.0_f64, |sum, value| {
                if max.is_finite() && !skipped_max && *value == max {
                    skipped_max = true;
                    sum
                } else {
                    sum + (value - max).exp()
                }
            });
            let log_sum = tail.ln_1p();
            for (i, value) in row.iter().enumerate() {
                let target = numeric_as_f64(&target_values[base + i], span)?;
                if target != 0.0 {
                    let batch = batch as f64;
                    let distance = max - value;
                    if distance.is_infinite() {
                        total_loss += target * (max / batch) - target * (value / batch)
                            + target * (log_sum / batch);
                    } else {
                        // Sum before division to retain subnormal batch means;
                        // flush before a finite unscaled sum can overflow.
                        for term in [target * distance, target * log_sum] {
                            if (unscaled + term).is_infinite() && term.is_finite() {
                                total_loss += unscaled / batch;
                                unscaled = 0.0;
                            }
                            unscaled += term;
                        }
                    }
                }
            }
        }
        // A vector is one batch; a matrix averages row losses, not class losses.
        Ok(Value::Float(total_loss + unscaled / batch as f64))
    }
}
