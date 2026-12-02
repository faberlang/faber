//! Runtime extents: shape sizes, index and extent values, parameter and field values,
//! and tensor axis extents.

use super::{Host, IndexExpr, Runner, RunnerError, RuntimeExtentId, Span, Symbol, Value};

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Resolve one shape axis (`Some`) or the total element count (`None`). A scalar shape accepts
    /// only axis zero; an empty tuple's product is one. Extent/product overflow is an error.
    pub(crate) fn runtime_shape_size(
        &self,
        shape: radix_types::IndexId,
        axis: Option<i64>,
        span: Span,
    ) -> Result<u64, RunnerError> {
        if let Some(axis) = axis {
            let IndexExpr::Tuple(dimensions) = self.types.get_index(shape) else {
                if axis == 0 {
                    return self.runtime_index_value(shape, span);
                }
                return Err(RunnerError::internal(
                    span,
                    "runtime shape-size axis is outside a scalar shape",
                ));
            };
            let axis = usize::try_from(axis)
                .map_err(|_| RunnerError::internal(span, "runtime shape-size axis is negative"))?;
            let dimension = dimensions.get(axis).copied().ok_or_else(|| {
                RunnerError::internal(span, "runtime shape-size axis is out of range")
            })?;
            return self.runtime_index_value(dimension, span);
        }

        match self.types.get_index(shape) {
            IndexExpr::Tuple(dimensions) => dimensions.iter().try_fold(1_u64, |product, dim| {
                let extent = self.runtime_index_value(*dim, span)?;
                product.checked_mul(extent).ok_or_else(|| {
                    RunnerError::internal(span, "runtime tensor element count overflow")
                })
            }),
            _ => self.runtime_index_value(shape, span),
        }
    }

    /// Evaluate a resolved scalar index expression with checked affine arithmetic and exact
    /// division. Inference/parameter placeholders, tuples, zero divisors, and nonexact results
    /// are errors rather than guessed extents.
    pub(crate) fn runtime_index_value(
        &self,
        index: radix_types::IndexId,
        span: Span,
    ) -> Result<u64, RunnerError> {
        match self.types.get_index(index) {
            IndexExpr::Literal(value) => Ok(*value),
            IndexExpr::Runtime(source) => self.runtime_extent_value(source, span),
            IndexExpr::Affine { base, offset } => {
                let base = i128::from(self.runtime_index_value(*base, span)?);
                let adjusted = base.checked_add(*offset).ok_or_else(|| {
                    RunnerError::internal(span, "runtime shape affine extent overflow")
                })?;
                u64::try_from(adjusted).map_err(|_| {
                    RunnerError::internal(
                        span,
                        "runtime shape affine extent is negative or too large",
                    )
                })
            }
            IndexExpr::Add { lhs, rhs } => {
                let left = i128::from(self.runtime_index_value(*lhs, span)?);
                let right = i128::from(self.runtime_index_value(*rhs, span)?);
                let sum = left.checked_add(right).ok_or_else(|| {
                    RunnerError::internal(span, "runtime shape additive extent overflow")
                })?;
                u64::try_from(sum).map_err(|_| {
                    RunnerError::internal(
                        span,
                        "runtime shape additive extent is negative or too large",
                    )
                })
            }
            IndexExpr::Subtract { lhs, rhs } => {
                let left = i128::from(self.runtime_index_value(*lhs, span)?);
                let right = i128::from(self.runtime_index_value(*rhs, span)?);
                let diff = left.checked_sub(right).ok_or_else(|| {
                    RunnerError::internal(span, "runtime shape subtractive extent overflow")
                })?;
                u64::try_from(diff).map_err(|_| {
                    RunnerError::internal(
                        span,
                        "runtime shape subtractive extent is negative or too large",
                    )
                })
            }
            IndexExpr::Scale { base, factor } => {
                let base = self.runtime_index_value(*base, span)?;
                base.checked_mul(*factor).ok_or_else(|| {
                    RunnerError::internal(span, "runtime shape scaled extent overflow")
                })
            }
            IndexExpr::Divide { numerator, divisor } => {
                if *divisor == 0 {
                    return Err(RunnerError::internal(
                        span,
                        "runtime shape extent divides by zero",
                    ));
                }
                let numerator = self.runtime_index_value(*numerator, span)?;
                if numerator % divisor != 0 {
                    return Err(RunnerError::internal(
                        span,
                        "runtime shape extent division is not exact",
                    ));
                }
                Ok(numerator / divisor)
            }
            IndexExpr::Param(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Infer(_)
            | IndexExpr::Unspecified => Err(RunnerError::internal(
                span,
                "runtime shape-size index remains unresolved",
            )),
            IndexExpr::Tuple(_) => Err(RunnerError::internal(
                span,
                "runtime shape-size expected one dimension, found a tuple",
            )),
        }
    }

    /// Read a runtime extent from the current function's parameter, tensor axis, or record-field
    /// tensor axis. Other provenance forms must have been rewritten by lowering and are refused.
    pub(crate) fn runtime_extent_value(
        &self,
        source: &RuntimeExtentId,
        span: Span,
    ) -> Result<u64, RunnerError> {
        match source {
            RuntimeExtentId::ScalarParameter { parameter } => {
                let value = self.function_parameter_value(*parameter, span)?;
                match value {
                    Value::UInt(value) => Ok(value),
                    Value::Int(value) => u64::try_from(value).map_err(|_| {
                        RunnerError::internal(span, "runtime scalar extent is negative")
                    }),
                    _ => Err(RunnerError::internal(
                        span,
                        "runtime scalar extent parameter is not an integer",
                    )),
                }
            }
            RuntimeExtentId::FunctionParameterAxis { parameter, axis } => {
                let value = self.function_parameter_value(*parameter, span)?;
                Self::tensor_axis_extent(value, *axis, span)
            }
            RuntimeExtentId::FunctionParameterElementAxis { parameter, axis } => {
                let value = self.function_parameter_value(*parameter, span)?;
                Self::list_first_element_axis_extent(value, *axis, span)
            }
            RuntimeExtentId::FunctionParameterFieldAxis {
                parameter,
                fields,
                axis,
            } => {
                let mut value = self.function_parameter_value(*parameter, span)?;
                for field in fields {
                    value = Self::runtime_field_value(value, *field, span)?;
                }
                Self::tensor_axis_extent(value, *axis, span)
            }
            RuntimeExtentId::ScalarBinding(_)
            | RuntimeExtentId::TensorBindingAxis { .. }
            | RuntimeExtentId::TensorBindingElementAxis { .. }
            | RuntimeExtentId::TensorFieldAxis { .. }
            | RuntimeExtentId::ScalarExpression { .. }
            | RuntimeExtentId::ExpressionAxis { .. }
            | RuntimeExtentId::ExpressionFieldAxis { .. }
            | RuntimeExtentId::CallArgumentAxis { .. }
            | RuntimeExtentId::CallArgumentElementAxis { .. }
            | RuntimeExtentId::CallArgumentFieldAxis { .. } => Err(RunnerError::internal(
                span,
                "runtime shape-size source was not lowered to a function parameter",
            )),
        }
    }

    /// Read a parameter by declaration ordinal, not local ID, following mutable caller aliases.
    /// Missing frames/parameters and uninitialized storage return internal execution errors.
    pub(crate) fn function_parameter_value(
        &self,
        parameter: u32,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let frame_index =
            self.frames.len().checked_sub(1).ok_or_else(|| {
                RunnerError::internal(span, "runtime shape-size has no active frame")
            })?;
        let frame = self.frames.get(frame_index).ok_or_else(|| {
            RunnerError::internal(span, "runtime shape-size frame is unavailable")
        })?;
        let function = self.function_by_id(frame.function, span)?;
        let parameter = usize::try_from(parameter)
            .ok()
            .and_then(|ordinal| function.params.get(ordinal))
            .ok_or_else(|| {
                RunnerError::internal(span, "runtime shape-size parameter is out of range")
            })?;
        self.read_local_at(frame_index, parameter.local, span)
    }

    /// Follow a declared runtime-shape field through record/struct/variant carriers. A missing
    /// field or non-record carrier is an error, not a zero-sized dimension.
    pub(crate) fn runtime_field_value(
        value: Value,
        field: Symbol,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let (Value::Record(fields, _) | Value::Struct(_, fields) | Value::EnumVariant(_, fields)) =
            value
        else {
            return Err(RunnerError::internal(
                span,
                "runtime shape field source is not a record",
            ));
        };
        fields
            .borrow()
            .get(&field)
            .cloned()
            .ok_or_else(|| RunnerError::internal(span, "runtime shape field source is missing"))
    }

    /// Read an axis extent of a list's first element. An empty list has no element to read, so it
    /// carries no extent; a non-list carrier is an internal error.
    pub(crate) fn list_first_element_axis_extent(
        value: Value,
        axis: u32,
        span: Span,
    ) -> Result<u64, RunnerError> {
        let Value::Array(items) = value else {
            return Err(RunnerError::internal(
                span,
                "runtime shape element-axis source is not a list",
            ));
        };
        let first = items.borrow().first().cloned().ok_or_else(|| {
            RunnerError::internal(span, "runtime shape element-axis source is an empty list")
        })?;
        Self::tensor_axis_extent(first, axis, span)
    }

    /// Read a nonnegative tensor extent as `u64`, rejecting wrong carriers or invalid axes.
    pub(crate) fn tensor_axis_extent(
        value: Value,
        axis: u32,
        span: Span,
    ) -> Result<u64, RunnerError> {
        let Value::Tensor(tensor) = value else {
            return Err(RunnerError::internal(
                span,
                "runtime shape axis source is not a tensor",
            ));
        };
        let axis = usize::try_from(axis)
            .map_err(|_| RunnerError::internal(span, "runtime shape axis does not fit usize"))?;
        let extent = tensor.borrow().shape.get(axis).copied().ok_or_else(|| {
            RunnerError::internal(span, "runtime tensor shape axis is out of range")
        })?;
        u64::try_from(extent)
            .map_err(|_| RunnerError::internal(span, "runtime tensor shape extent is negative"))
    }
}
