//! Elementwise lifts over lists and tensors, scalar broadcast, and exact
//! element arithmetic.

use super::{
    MirLiftOp, MirOperand, MirType, NumericWidth, RUNNER_BOUNDED_LISTA_LENGTH_MISMATCH,
    RUNNER_LISTA_LENGTH_MISMATCH, Runner, RunnerError, Span, Type, TypeId, Value, array_value,
    lista_label, tensor_value_typed,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Require an array of Bool slice flags.
    pub(super) fn bivalens_arg(
        &mut self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<Vec<bool>, RunnerError> {
        let value = self.eval_operand(operand, span)?;
        let Value::Array(cell) = &value else {
            return Err(RunnerError::internal(
                span,
                format!("tensor slice-nd lista argument type mismatch: {value:?}"),
            ));
        };
        cell.borrow()
            .iter()
            .map(|element| match element {
                Value::Bool(flag) => Ok(*flag),
                other => Err(RunnerError::internal(
                    span,
                    format!("tensor slice-nd lista argument type mismatch: {other:?}"),
                )),
            })
            .collect()
    }

    /// Lift across list/queue/stack cells with scalar broadcast. Live lengths must agree; bounded
    /// mismatches have a recoverable issue. `lift_element` applies the declared element store.
    pub(super) fn array_lift(
        &mut self,
        args: &[MirOperand],
        span: Span,
        op: MirLiftOp,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let label = lista_label(op);
        let operands = args
            .iter()
            .map(|arg| self.eval_operand(arg, span))
            .collect::<Result<Vec<_>, _>>()?;
        if operands.len() != op.arity() {
            return Err(RunnerError::internal(span, format!("{label} arity")));
        }
        if operands
            .iter()
            .any(|value| matches!(value, Value::ComplexList(_)))
        {
            return Err(RunnerError::internal_with_issue(
                span,
                "packed complex list elementwise operation is not implemented",
                "runner_complex_list_elementwise_unsupported",
            ));
        }
        let (element_ty, bounded) = match self.types.get(return_ty.semantic_id()) {
            Type::Array(element)
            | Type::Queue(element)
            | Type::BoundedQueue { element, .. }
            | Type::Stack(element)
            | Type::BoundedStack { element, .. } => (*element, false),
            Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => {
                (*element, true)
            }
            _ => {
                return Err(RunnerError::internal(
                    span,
                    format!("{label} result type mismatch"),
                ));
            }
        };
        // Pair live lengths, not capacities; bounded mismatches have a distinct recoverable issue.
        let mut length: Option<usize> = None;
        for operand in &operands {
            let Value::Array(cell) = operand else {
                continue;
            };
            let len = cell.borrow().len();
            if length.is_some_and(|seen| seen != len) {
                return Err(RunnerError::internal_with_issue(
                    span,
                    format!("{label} length mismatch"),
                    if bounded {
                        RUNNER_BOUNDED_LISTA_LENGTH_MISMATCH
                    } else {
                        RUNNER_LISTA_LENGTH_MISMATCH
                    },
                ));
            }
            length = Some(len);
        }
        let Some(length) = length else {
            return Err(RunnerError::internal(
                span,
                format!("{label} operand type mismatch"),
            ));
        };
        let mut values = Vec::with_capacity(length);
        for index in 0..length {
            let picked = operands
                .iter()
                .map(|operand| match operand {
                    Value::Array(cell) => cell.borrow()[index].clone(),
                    scalar => scalar.clone(),
                })
                .collect::<Vec<_>>();
            values.push(self.lift_element(op, &picked, Some(element_ty), span)?);
        }
        Ok(array_value(values))
    }

    /// Apply a width-aware binary helper to equal-length arrays or broadcast scalars. Unlike
    /// `array_lift`, this does not apply element stores; length mismatch uses the list issue.
    pub(super) fn array_elementwise(
        &mut self,
        args: &[MirOperand],
        span: Span,
        label: &'static str,
        op: fn(&Value, &Value, NumericWidth, Span) -> Result<Value, RunnerError>,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, format!("{label} arity")));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        if matches!(left, Value::ComplexList(_)) || matches!(right, Value::ComplexList(_)) {
            return Err(RunnerError::internal_with_issue(
                span,
                "packed complex list elementwise operation is not implemented",
                "runner_complex_list_elementwise_unsupported",
            ));
        }
        let element_ty = match self.types.get(return_ty.semantic_id()) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::Queue(element)
            | Type::BoundedQueue { element, .. }
            | Type::Stack(element)
            | Type::BoundedStack { element, .. } => *element,
            _ => {
                return Err(RunnerError::internal(
                    span,
                    format!("{label} result type mismatch"),
                ));
            }
        };
        let width = self
            .prepared
            .width_facts
            .effective(self.types, element_ty)
            .unwrap_or(NumericWidth::I64);
        match (&left, &right) {
            (Value::Array(left), Value::Array(right)) => {
                let left = left.borrow();
                let right = right.borrow();
                if left.len() != right.len() {
                    return Err(RunnerError::internal_with_issue(
                        span,
                        format!("{label} length mismatch"),
                        RUNNER_LISTA_LENGTH_MISMATCH,
                    ));
                }
                let values = left
                    .iter()
                    .zip(right.iter())
                    .map(|(left, right)| op(left, right, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(array_value(values))
            }
            (Value::Array(left), scalar) => {
                let left = left.borrow();
                let values = left
                    .iter()
                    .map(|left| op(left, scalar, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(array_value(values))
            }
            (scalar, Value::Array(right)) => {
                let right = right.borrow();
                let values = right
                    .iter()
                    .map(|right| op(scalar, right, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(array_value(values))
            }
            _ => Err(RunnerError::internal(
                span,
                format!("{label} operand type mismatch"),
            )),
        }
    }

    /// Delegate binary tensor/scalar arithmetic with the result element type.
    pub(super) fn tensor_elementwise_or_scalar(
        &mut self,
        args: &[MirOperand],
        span: Span,
        label: &'static str,
        op: fn(&Value, &Value, NumericWidth, Span) -> Result<Value, RunnerError>,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let element = self.tensor_element_type(return_ty);
        self.tensor_elementwise_exact(args, span, label, op, element)
    }

    /// Get a direct tensor/matrix element; no alias peeling. Other forms yield `None`.
    pub(super) fn tensor_element_type(&self, ty: MirType) -> Option<TypeId> {
        match self.types.get(ty.semantic_id()) {
            Type::Tensor(element, _) | Type::Matrix(element, _) => Some(*element),
            _ => None,
        }
    }

    /// Apply a binary helper at I64 width, then store tensor results under the optional element
    /// type. Tensor pairs require equal shapes or one leading-axis rank extension; scalar pairs
    /// return without tensor storage. Scalar broadcast on an empty tensor triggers a debug
    /// assertion.
    pub(super) fn tensor_elementwise_exact(
        &mut self,
        args: &[MirOperand],
        span: Span,
        label: &'static str,
        op: fn(&Value, &Value, NumericWidth, Span) -> Result<Value, RunnerError>,
        element: Option<TypeId>,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, format!("{label} arity")));
        };
        let left_val = self.eval_operand(left, span)?;
        let right_val = self.eval_operand(right, span)?;
        let width = NumericWidth::I64;
        match (&left_val, &right_val) {
            (Value::Tensor(l_cell), Value::Tensor(r_cell)) => {
                let left_shape = l_cell.borrow().shape.clone();
                let right_shape = r_cell.borrow().shape.clone();
                let left_data = self.tensor_logical_values(l_cell, span)?;
                let right_data = self.tensor_logical_values(r_cell, span)?;
                if left_shape != right_shape {
                    // Only one leading-axis rank extension is supported; other unequal shapes fail
                    // closed.
                    let (higher_is_left, higher_shape, lower_shape, higher_data, lower_data) =
                        if left_shape.len() >= right_shape.len() {
                            (true, &left_shape, &right_shape, &left_data, &right_data)
                        } else {
                            (false, &right_shape, &left_shape, &right_data, &left_data)
                        };
                    if higher_shape.len() != lower_shape.len() + 1
                        || lower_shape != &higher_shape[1..]
                    {
                        return Err(RunnerError::internal_with_issue(
                            span,
                            format!(
                                "{label} tensor-tensor shape pair {left_shape:?} + {right_shape:?} is neither same-shape nor a rank-extension broadcast"
                            ),
                            "runner_tensor_tensor_broadcast_unsupported",
                        ));
                    }
                    let rows: usize = usize::try_from(higher_shape[0].max(0)).map_err(|_| {
                        RunnerError::internal(span, format!("{label} broadcast row overflow"))
                    })?;
                    // Index the repeated lower-rank row without cloning it; subtraction needs
                    // original operand order.
                    if lower_data.is_empty() {
                        if !higher_data.is_empty() {
                            return Err(RunnerError::internal(
                                span,
                                format!("{label} backing-length mismatch"),
                            ));
                        }
                        return tensor_value_typed(
                            self.types,
                            Vec::new(),
                            element,
                            higher_shape.clone(),
                            span,
                        );
                    }
                    let expected = rows.saturating_mul(lower_data.len());
                    if higher_data.len() != expected {
                        return Err(RunnerError::internal(
                            span,
                            format!("{label} backing-length mismatch"),
                        ));
                    }
                    let data = (0..higher_data.len())
                        .map(|index| {
                            let lower = &lower_data[index % lower_data.len()];
                            if higher_is_left {
                                op(&higher_data[index], lower, width, span)
                            } else {
                                op(lower, &higher_data[index], width, span)
                            }
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let data = self.store_computed_cells(element, data, span)?;
                    return tensor_value_typed(
                        self.types,
                        data,
                        element,
                        higher_shape.clone(),
                        span,
                    );
                }
                // Reject unequal lengths rather than let zip silently truncate.
                if left_data.len() != right_data.len() {
                    return Err(RunnerError::internal(
                        span,
                        format!("{label} backing-length mismatch"),
                    ));
                }
                let data = left_data
                    .iter()
                    .zip(right_data.iter())
                    .map(|(a, b)| op(a, b, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                let data = self.store_computed_cells(element, data, span)?;
                tensor_value_typed(self.types, data, element, left_shape, span)
            }
            (Value::Tensor(cell), scalar) => {
                let shape = cell.borrow().shape.clone();
                let values = self.tensor_logical_values(cell, span)?;
                debug_assert!(!values.is_empty(), "{label} broadcast on empty tensor");
                let data = values
                    .iter()
                    .map(|elem| op(elem, scalar, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                let data = self.store_computed_cells(element, data, span)?;
                tensor_value_typed(self.types, data, element, shape, span)
            }
            (scalar, Value::Tensor(cell)) => {
                let shape = cell.borrow().shape.clone();
                let values = self.tensor_logical_values(cell, span)?;
                debug_assert!(!values.is_empty(), "{label} broadcast on empty tensor");
                let data = values
                    .iter()
                    .map(|elem| op(scalar, elem, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                let data = self.store_computed_cells(element, data, span)?;
                tensor_value_typed(self.types, data, element, shape, span)
            }
            _ => op(&left_val, &right_val, width, span),
        }
    }
}
