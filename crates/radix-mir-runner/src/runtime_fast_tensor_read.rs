//! Shared dense-aware tensor element reads used by the generic collection intrinsic and
//! the pre-decoded MIR fast plan. Keeping this single checked implementation prevents the
//! optimized caller from diverging on views, residency failures, or optional misses.

use super::*;

impl<H: super::super::Host + ?Sized> super::super::Runner<'_, H> {
    /// Validate already-materialized tensor coordinates as the generic
    /// intrinsic validates cells in its index list. Fused reads use this
    /// before delegating to the shared bounds/read implementation.
    pub(crate) fn validate_tensor_index_cells(
        &self,
        cells: &[Value],
        span: Span,
    ) -> Result<(), RunnerError> {
        for cell in cells {
            shape_element(cell, span, ERR_ACCIPE_INVALID_INDEX)?;
        }
        Ok(())
    }

    /// The `tensor_get` ladder over already-materialized, validated index
    /// cells: offset computation, dense fast read with residency error
    /// surfacing, view fallback, and the checked/optional miss contract.
    pub(crate) fn tensor_get_at_cells(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        cells: &[Value],
        checked: bool,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let located = {
            let borrow = tensor.borrow();
            tensor_flat_offset_cells(&borrow.shape, cells).map(|offset| {
                let dense = borrow.is_dense_row_major()
                    && borrow.logical_len().is_some_and(|count| offset < count);
                (offset, dense)
            })
        };
        let Some((offset, dense)) = located else {
            return if checked {
                Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX))
            } else {
                Ok(Value::Nil)
            };
        };
        // Dense logical offsets are already physical; avoid decomposing them into coordinates
        // again.
        let read = if dense {
            let borrow = tensor.borrow();
            match borrow.read_physical(offset) {
                Some(value) => Some(value),
                // A failed device download is an error, not an optional miss.
                None => match borrow.take_residency_error() {
                    Some(error) => return Err(error),
                    None => None,
                },
            }
        } else {
            self.tensor_read_at(tensor, offset, span)?
        };
        match read {
            Some(value) => Ok(value),
            None if checked => Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX)),
            None => Ok(Value::Nil),
        }
    }
}
