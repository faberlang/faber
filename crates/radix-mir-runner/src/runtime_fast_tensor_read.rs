//! Shared tensor-coordinate validation and element reads for both interpreter execution paths.
//!
//! `runtime.rs::tensor_get` supplies an evaluated tensor and an index list; the pre-decoded plan
//! in `lib.rs` supplies individual coordinate values. Both validate nonnegative `Value::Int` cells
//! before calling `tensor_get_at_cells`, so optional bounds misses cannot hide malformed indices.
//! Rank, bounds and row-major offset arithmetic are checked here; storage and view descriptors
//! belong to `value.rs`, and custom edge callbacks are driven by `runtime.rs::tensor_read_at`.
//!
//! Reads return the selected value, `Value::Nil` for an optional miss, or `RunnerError` for a
//! checked miss. Residency/download and custom-policy failures propagate even for optional reads.
//! Reading may synchronize device storage or execute policy MIR, but does not write tensor cells
//! or render diagnostics. Callers must release conflicting `RefCell` borrows before entry; the
//! tensor descriptor borrow is released before any reentrant view read.

use super::{
    ERR_ACCIPE_INVALID_INDEX, RunnerError, TensorValue, Value, shape_element,
    tensor_flat_offset_cells,
};
use radix_lexer::Span;
use std::cell::RefCell;
use std::rc::Rc;

impl<H: super::super::Host + ?Sized> super::super::Runner<'_, H> {
    /// Require each already-evaluated coordinate to be a nonnegative `Value::Int`.
    ///
    /// The generic intrinsic performs this check in `index_cells_arg`; fused reads use this
    /// counterpart before the shared offset/read path. An empty slice passes: this validates cells,
    /// not agreement with tensor rank or extents. No coordinate values are converted or modified.
    ///
    /// # Errors
    ///
    /// Negative integers use `ERR_ACCIPE_INVALID_INDEX`; other carriers use the shape-element
    /// type-mismatch error. Both are internal runner errors at `span`, even for optional reads.
    pub(crate) fn validate_tensor_index_cells(
        cells: &[Value],
        span: Span,
    ) -> Result<(), RunnerError> {
        for cell in cells {
            shape_element(cell, span, ERR_ACCIPE_INVALID_INDEX)?;
        }
        Ok(())
    }

    /// Read a tensor at nonnegative integer coordinates validated by the caller.
    ///
    /// `checked` selects strict bounds behavior, not coordinate-carrier validation. Rank mismatch,
    /// out-of-bounds coordinates, offset overflow or a missing backing cell return `Value::Nil`
    /// when it is false. Empty coordinates can address a rank-zero tensor. A successful element
    /// may itself be `Value::Nil`, including an unresolved shifted-view hole; this is a value,
    /// not a failed read, and remains valid when `checked` is true. Returned values follow the
    /// backing's ordinary sharing rules rather than being deep copies.
    ///
    /// # Errors
    ///
    /// Strict misses use the internal `ERR_ACCIPE_INVALID_INDEX` error. Device synchronization
    /// failures and view/custom-edge errors propagate unchanged regardless of `checked`.
    ///
    /// # Panics
    ///
    /// Conflicting mutable borrows of the tensor descriptor or its shared backing can panic.
    pub(crate) fn tensor_get_at_cells(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        cells: &[Value],
        checked: bool,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // Keep only offset/density facts across this scope: the fallback may invoke MIR that
        // reenters tensor operations and must not inherit a live descriptor borrow.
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
        // again. The layout gate does not prove backing length, so an absent cell still follows
        // the checked/optional miss contract below.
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
