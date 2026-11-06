//! Gradient handles: create, accumulate, read, zero, and handle identity.

use super::{
    GradientStorage, MirGradientOp, MirOperand, Runner, RunnerError, Span, Value,
    accumulate_gradient_data, gradient_shape_dims, tensor_element_count, tensor_value,
};

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Dispatch runner-owned gradient storage operations without calling a native gradient ABI.
    pub(super) fn eval_gradient(
        &mut self,
        op: MirGradientOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        match op {
            MirGradientOp::Create => self.gradient_create(args, span),
            MirGradientOp::Accumulate => self.gradient_accumulate(args, span),
            MirGradientOp::Read => self.gradient_read(args, span),
            MirGradientOp::Zero => self.gradient_zero(args, span),
        }
    }

    /// Allocate float zeros from `[shape, rank, kind, ..]`; shape is a list or tensor shape and
    /// must match rank. Kind/trailing operands are not read. Count/handle overflow fails before
    /// insertion.
    pub(super) fn gradient_create(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [shape_arg, rank_arg, _kind_arg, ..] = args else {
            return Err(RunnerError::internal(span, "gradient create arity"));
        };
        let shape_value = self.eval_operand(shape_arg, span)?;
        let rank = self.eval_operand(rank_arg, span)?.as_index(span)?;
        let shape = gradient_shape_dims(&shape_value, rank, span)?;
        let count = tensor_element_count(&shape, span)?;
        let id = self.next_gradient_handle;
        self.next_gradient_handle = self
            .next_gradient_handle
            .checked_add(1)
            .ok_or_else(|| RunnerError::internal(span, "gradient handle id overflow"))?;
        self.gradient_handles.insert(
            id,
            GradientStorage {
                data: vec![Value::Float(0.0); count],
                shape,
            },
        );
        Ok(Value::GradientHandle(id))
    }

    /// Add `[handle, data, shape, rank, scale]` into storage, requiring matching shape/length. Data
    /// is a list or logical tensor; scale is unread. Earlier cell updates survive later errors.
    pub(super) fn gradient_accumulate(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [handle_arg, data_arg, shape_arg, rank_arg, _scale_arg] = args else {
            return Err(RunnerError::internal(span, "gradient accumulate arity"));
        };
        let handle = self.gradient_handle_id(handle_arg, span)?;
        let shape_value = self.eval_operand(shape_arg, span)?;
        let rank = self.eval_operand(rank_arg, span)?.as_index(span)?;
        let incoming_shape = gradient_shape_dims(&shape_value, rank, span)?;
        let incoming = self.eval_operand(data_arg, span)?;
        let stored_shape = self
            .gradient_handles
            .get(&handle)
            .ok_or_else(|| {
                RunnerError::internal(span, format!("gradient accumulate unknown handle {handle}"))
            })?
            .shape
            .clone();
        if incoming_shape != stored_shape {
            return Err(RunnerError::internal(
                span,
                format!(
                    "gradient accumulate shape mismatch {incoming_shape:?} vs stored {stored_shape:?}"
                ),
            ));
        }
        let values = match &incoming {
            Value::Tensor(tensor) => self.tensor_logical_values(tensor, span)?,
            Value::Array(items) => items.borrow().clone(),
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "gradient accumulate data is not tensor storage",
                ));
            }
        };
        let storage = self.gradient_handles.get_mut(&handle).ok_or_else(|| {
            RunnerError::internal(span, format!("gradient accumulate unknown handle {handle}"))
        })?;
        accumulate_gradient_data(&mut storage.data, &values, span)?;
        Ok(Value::Unit)
    }

    /// Return a fresh tensor snapshot; unknown gradient IDs fail.
    pub(super) fn gradient_read(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [handle_arg] = args else {
            return Err(RunnerError::internal(span, "gradient read arity"));
        };
        let handle = self.gradient_handle_id(handle_arg, span)?;
        let storage = self.gradient_handles.get(&handle).ok_or_else(|| {
            RunnerError::internal(span, format!("gradient read unknown handle {handle}"))
        })?;
        tensor_value(storage.data.clone(), storage.shape.clone(), span)
    }

    /// Reset a known gradient to float zero, preserving shape.
    pub(super) fn gradient_zero(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [handle_arg] = args else {
            return Err(RunnerError::internal(span, "gradient zero arity"));
        };
        let handle = self.gradient_handle_id(handle_arg, span)?;
        let storage = self.gradient_handles.get_mut(&handle).ok_or_else(|| {
            RunnerError::internal(span, format!("gradient zero unknown handle {handle}"))
        })?;
        for slot in &mut storage.data {
            *slot = Value::Float(0.0);
        }
        Ok(Value::Unit)
    }

    /// Require a gradient carrier; operations separately check map membership.
    pub(super) fn gradient_handle_id(
        &mut self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<u64, RunnerError> {
        match self.eval_operand(operand, span)? {
            Value::GradientHandle(id) => Ok(id),
            other => Err(RunnerError::internal(
                span,
                format!("gradient operation requires opaque handle, got {other:?}"),
            )),
        }
    }
}
