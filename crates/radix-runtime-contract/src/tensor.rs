//! Radix-owned tensor operation contract: shared error-message constants and
//! shape arithmetic.
//!
//! Mirrors `faber::tensor`. This crate is the authority for the contract;
//! the runtime copy is expected to become a generated or committed artifact.
//! The constants are copied faithfully, byte for byte: they are the
//! failure text of the tensor operations, raised by whichever route executes
//! the operation — the MIR runner at compile time, generated Rust at run
//! time — so any drift changes what the same program prints depending on
//! how it was run.
//!
//! The shape helpers (`tensor_dim_non_negative`,
//! `tensor_shape_element_count`, `tensor_flat_offset`) are the one
//! shared implementation of the shape math: a dimension-sign check, a
//! checked element-count product, and a row-major flat offset for a
//! contiguous shape (the runtime's strided views build on the same shape
//! discipline). Overflow or a negative dimension is a caller-visible
//! failure, never a wrap or a panic.
//!
//! KEEP IN SYNC: `radix-hir-rust/src/runtime_contract_tensor.rs` and
//! its generated runtime copy
//! (verified by `radix-hir-rust/tests/runtime_contract_crosscheck.rs` and the
//! text-pinning tests in this file).

/// A shape dimension was negative; dimensions are counts and cannot be.
pub const ERR_NEGATIVE_DIM: &str = "tensor shape dimension must be non-negative";
/// An index was negative. Like [`ERR_NEGATIVE_DIM`], this is its own failure
/// and not the out-of-bounds one, so a wrong-sign index is reported as such.
pub const ERR_NEGATIVE_INDEX: &str = "tensor index must be non-negative";
/// A slice bound was negative.
pub const ERR_NEGATIVE_SLICE: &str = "tensor slice bounds must be non-negative";
/// A slice's end precedes its start (slices are half-open `start‥end`).
pub const ERR_INVALID_SLICE_RANGE: &str = "tensor slice end must be at least start";
/// A non-negative index outside the shape: some dimension of the coordinate
/// is past that dimension's length.
pub const ERR_INDEX_OUT_OF_BOUNDS: &str = "tensor index out of bounds";
/// The total element count (the product of the shape) does not fit the
/// count carrier.
pub const ERR_ELEMENT_COUNT_OVERFLOW: &str = "tensor element count overflow";

/// `forma` (reshape) element count mismatch: the requested shape does not
/// hold the same number of elements as the tensor (the runtime's `forma`
/// raises it; the MIR runner also uses it when the shape argument itself is
/// not a valid shape list).
pub const ERR_FORMA_RESHAPE_COUNT: &str = "tensor reshape element count mismatch";
/// `forma` may change shape only when the existing strides represent that
/// view; a layout that cannot be reinterpreted as the requested shape
/// refuses instead of copying.
pub const ERR_FORMA_LAYOUT_NOT_VIEWABLE: &str =
    "tensor reshape layout cannot be represented as a view";
/// The requested `forma` shape holds a different number of elements than the
/// tensor has (a reshape never drops or invents elements).
pub const ERR_FORMA_ELEMENT_COUNT: &str = "tensor reshape element count mismatch";
/// `accipe` (get) invalid index: the read coordinate is not a valid cell.
pub const ERR_ACCIPE_INVALID_INDEX: &str = "tensor get invalid index";
/// `ponde` (set) invalid index: the write coordinate is not a valid cell.
pub const ERR_PONDE_INVALID_INDEX: &str = "tensor set invalid index";
/// `crea` (create) invalid shape: the shape argument is not a valid shape
/// list (a negative dimension, or a count that overflows).
pub const ERR_CREA_INVALID_SHAPE: &str = "tensor create invalid shape";
/// `sectio` (slice) invalid bounds: a negative bound, an end before the
/// start, a bound outside the sliced dimension, or a non-positive step.
pub const ERR_SECTIO_INVALID_SLICE_BOUNDS: &str = "tensor slice invalid bounds";
/// A contiguous leading-axis window copy-into whose window does not lie inside its
/// base, or whose source is longer than the window.
pub const ERR_SECTIO_WINDOW_BOUNDS: &str = "tensor slice window out of bounds";
/// Operand shapes disagree where the operation requires a match: the
/// element-wise route raises it when two operands are not one shape (the
/// text names the broadcast route).
pub const ERR_BROADCAST_SHAPE: &str = "tensor broadcast shape mismatch";
/// A `forma` shape hole (an inferable dimension) could not be pinned to one
/// value from the available element count — zero or several shapes fit, so
/// the reshape refuses rather than guessing.
pub const ERR_TENSOR_SHAPE_HOLE_UNDERDETERMINED: &str =
    "tensor shape hole cannot be inferred uniquely from the available element count";
/// Edge resolution requires a pending shifted view; applying it to a tensor
/// without one is a request to resolve what is already resolved.
pub const ERR_TENSOR_EDGE_NOT_SHIFTED: &str =
    "tensor edge resolution requires an unresolved shifted view";
/// A read crossed an unresolved shifted optional element, which has no
/// value yet to read; `planata` (flatten), materialization, and scalar reads
/// raise it.
pub const ERR_TENSOR_EDGE_UNRESOLVED_READ: &str =
    "tensor flatten cannot read an unresolved shifted optional element";
/// `materialize` cannot copy unresolved shifted optional elements for the
/// same reason as [`ERR_TENSOR_EDGE_UNRESOLVED_READ`].
pub const ERR_TENSOR_MATERIALIZE_UNRESOLVED: &str =
    "tensor materialize cannot copy unresolved shifted optional elements";
/// Copying one tensor into another whose shape holds a different number of
/// elements (a copy never truncates or pads).
pub const ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH: &str = "tensor copy into shape mismatch";
/// An edge policy failed to produce a usable coordinate: a custom policy's
/// remap failed, or a custom policy was supplied where the operation does
/// not support one. A coordinate whose rank is wrong is reported separately
/// as [`ERR_TENSOR_EDGE_RANK_MISMATCH`].
pub const ERR_TENSOR_EDGE_POLICY_INVALID: &str =
    "tensor edge policy produced an invalid coordinate";
/// An edge coordinate's rank differs from the tensor's rank.
pub const ERR_TENSOR_EDGE_RANK_MISMATCH: &str =
    "tensor edge coordinate rank does not match tensor rank";
/// Edge views are read-only; a write or fill (`reple`) on one refuses
/// instead of writing through the shift.
pub const ERR_TENSOR_EDGE_READ_ONLY: &str = "tensor edge views do not support writes";
/// `coalesce` resolves only unresolved shifted optional views; anything
/// else has nothing for it to do and refuses.
pub const ERR_TENSOR_COALESCE_REQUIRES_OPTIONAL: &str =
    "tensor coalesce requires an unresolved shifted optional view";
/// `matmul` receiver rank is outside the supported window: rank 2 through
/// 4 (a plain matrix or a batched one), even though the text says rank 2.
/// The batch-prefix rule is [`ERR_MATMUL_BATCH_DIMENSION`].
pub const ERR_MATMUL_RECEIVER_RANK: &str = "tensor matmul requires rank-2 tensor receiver";
/// `matmul` argument rank is below 2 or above the receiver's rank (a
/// rank-1 argument is accepted only for a rank-2 receiver's matrix·vector
/// form, which never reaches this error).
pub const ERR_MATMUL_ARGUMENT_RANK: &str = "tensor matmul requires rank-2 tensor argument";
/// `matmul` inner dimensions disagree: the receiver's last dimension is not
/// the argument's second-to-last.
pub const ERR_MATMUL_INNER_DIMENSION: &str = "tensor matmul inner dimension mismatch";
/// Batched `matmul`: the argument's leading dimensions (its batch prefix
/// before the two matrix dimensions) must equal the receiver's.
pub const ERR_MATMUL_BATCH_DIMENSION: &str =
    "tensor matmul batch dimensions do not match receiver prefix";
/// Failed conversion to a shaped tensor; the placeholders are filled with the
/// expected and actual element counts by each target carrier.
pub const ERR_TENSOR_CONVERSION_COUNT_MISMATCH: &str =
    "tensor conversion expected {expected} elements, got {actual}";
/// A bounded list has more live elements than its target tensor can hold.
pub const ERR_TENSOR_BOUNDED_CONVERSION: &str = "bounded list to tensor conversion failed";
/// A gather id is not a valid leading-axis row.
pub const ERR_TENSOR_GATHER_INDEX_OUT_OF_RANGE: &str = "tensor gather index out of range";
/// Softmax has no values to normalize.
pub const ERR_TENSOR_SOFTMAX_EMPTY: &str = "softmax empty tensor";
/// Softmax encountered a non-finite input element.
pub const ERR_TENSOR_SOFTMAX_NONFINITE: &str = "softmax non-finite input";
/// `ReLU` received an element that is not a numeric value.
pub const ERR_TENSOR_RELU_ELEMENT_TYPE_MISMATCH: &str = "tensor relu element type mismatch";
/// `transpose` is defined for matrices only.
pub const ERR_TRANSPOSE_RANK: &str = "tensor transpose requires rank-2 tensor";
/// `permute` axis list length differs from the tensor's rank.
pub const ERR_PERMUTE_RANK: &str = "tensor permute axis count must equal tensor rank";
/// `permute` axis was negative.
pub const ERR_PERMUTE_NEGATIVE_AXIS: &str = "tensor permute axis must be non-negative";
/// `permute` axis is past the tensor's rank.
pub const ERR_PERMUTE_AXIS_OUT_OF_RANGE: &str = "tensor permute axis out of range";
/// `permute` requires a permutation: every axis exactly once. A repeated
/// axis would invent elements, a missing one would drop them.
pub const ERR_PERMUTE_DUPLICATE_AXIS: &str = "tensor permute axis must appear exactly once";
/// Checked tensor division: an input was non-finite before dividing.
pub const ERR_DIVIDE_NON_FINITE_INPUT: &str = "tensor division input must be finite";
/// Checked tensor division: the denominator was zero.
pub const ERR_DIVIDE_ZERO_DENOMINATOR: &str = "tensor division denominator must be non-zero";
/// Checked tensor division: the quotient came out non-finite (an overflow to
/// infinity for the width).
pub const ERR_DIVIDE_NON_FINITE_RESULT: &str = "tensor division result must be finite";

/// A `lista`-to-tensor conversion supplied the wrong number of flat elements.
#[must_use]
pub fn tensor_conversion_count_mismatch(expected: usize, actual: usize) -> String {
    format!("tensor conversion expected {expected} elements, got {actual}")
}

/// Whether a shape dimension is in the allowed range: zero or more. The
/// failure text for a violation is [`ERR_NEGATIVE_DIM`]. Zero is legal (an
/// empty axis), so this is a sign check, not a positivity check.
#[must_use]
pub fn tensor_dim_non_negative(value: i64) -> bool {
    value >= 0
}

/// Total element count of a shape, or `None` on overflow or a negative
/// dimension. An empty shape (rank 0) counts as one element, the scalar
/// itself; a zero dimension makes the product zero, not `None`.
#[must_use]
pub fn tensor_shape_element_count(shape: &[i64]) -> Option<usize> {
    shape.iter().try_fold(1_usize, |acc, dim| {
        let dim = usize::try_from(*dim).ok()?;
        acc.checked_mul(dim)
    })
}

/// Compute the row-major element offset of a leading-axis window and the
/// window's own element capacity: `length` rows × the row stride (the
/// product of the trailing extents). The capacity — not the room left in
/// the base behind the window — is what bounds a window copy-into source.
/// Returns `None` for an invalid shape, negative bounds, an out-of-range
/// window, or arithmetic overflow. An empty window at the end of the axis
/// is allowed.
#[must_use]
pub fn tensor_window_offset_and_capacity(
    shape: &[i64],
    start: i64,
    length: i64,
) -> Option<(usize, usize)> {
    let (&axis, tail) = shape.split_first()?;
    let axis = usize::try_from(axis).ok()?;
    let start = usize::try_from(start).ok()?;
    let length = usize::try_from(length).ok()?;
    if start > axis || length > axis - start {
        return None;
    }
    let stride = tensor_shape_element_count(tail)?;
    // The whole shape's element count fits, so the window's `length ≤ axis`
    // rows fit with room to spare; both multiplies below are checked anyway
    // so the arithmetic cannot wrap.
    axis.checked_mul(stride)?;
    let offset = start.checked_mul(stride)?;
    let capacity = length.checked_mul(stride)?;
    Some((offset, capacity))
}

/// Compute the row-major element offset of a leading-axis window. Returns
/// `None` for an invalid shape, negative bounds, an out-of-range window, or
/// arithmetic overflow. An empty window at the end of the axis is allowed.
#[must_use]
pub fn tensor_window_offset(shape: &[i64], start: i64, length: i64) -> Option<usize> {
    tensor_window_offset_and_capacity(shape, start, length).map(|(offset, _)| offset)
}

/// Row-major flat offset for `index` into a tensor of `shape`, or `None` if
/// the ranks disagree, a dimension or index is negative, or an index is out
/// of bounds (an index equal to its dimension is already out of bounds).
///
/// Row-major means the last dimension is contiguous: the offset is
/// `Σ index[i] · Π shape[j>i]`. The stride walk runs from the last axis
/// backwards so each stride is built from the dimensions already visited,
/// and every multiply and add is checked, so a hostile shape can overflow
/// into a `None`, never into a wrong offset.
#[must_use]
pub fn tensor_flat_offset(shape: &[i64], index: &[i64]) -> Option<usize> {
    if shape.len() != index.len() {
        return None;
    }
    let mut offset = 0_usize;
    let mut stride = 1_usize;
    for (dim, idx) in shape.iter().zip(index.iter()).rev() {
        let dim = usize::try_from(*dim).ok()?;
        let idx = usize::try_from(*idx).ok()?;
        if idx >= dim {
            return None;
        }
        offset = offset.checked_add(idx.checked_mul(stride)?)?;
        stride = stride.checked_mul(dim)?;
    }
    Some(offset)
}

#[cfg(test)]
#[path = "tensor_test.rs"]
mod tests;
