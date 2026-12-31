//! Read-only extraction of literal register-matrix dimensions for MIR.
//!
//! Validation, layout resolution, and the runner pass an `IndexId` from the accompanying
//! `TypeTable` and receive `(rows, columns)` as `u8`s. Only a two-element tuple of literal
//! index nodes qualifies; unlike tensor shape queries, this does not evaluate arithmetic.
//! Zero axes are retained, and target-supported sizes must be checked by the consumer.
//!
//! Unsupported shapes return `None` without diagnostics, arena mutation, or I/O. Invalid visited
//! IDs can panic. Matrix construction/projection checks live in [`crate::validate`]; physical
//! representation decisions live in [`crate::layout`], not in this syntactic shape query.

use radix_types::{IndexExpr, IndexId, TypeTable};

/// Extract exactly two literal axes, in row/column order, each in `0..=255`.
///
/// `None` means the root is not a two-element tuple, an axis is not an `IndexExpr::Literal`,
/// or an axis exceeds `u8::MAX`. A known arithmetic expression is still refused rather than
/// folded. `Some((0, n))` is possible: this query proves neither positive dimensions nor
/// target support, and does not check the tensor/matrix type that contains the index.
///
/// # Panics
/// Panics if the root or a visited axis ID is out of range in `types`. IDs must come from that
/// table's index arena; this function does not validate or remap foreign IDs.
#[must_use]
pub fn literal_matrix_shape(index_id: IndexId, types: &TypeTable) -> Option<(u8, u8)> {
    let IndexExpr::Tuple(dims) = types.get_index(index_id) else {
        return None;
    };
    let [rows, columns] = dims.as_slice() else {
        return None;
    };
    Some((
        index_literal_u8(*rows, types)?,
        index_literal_u8(*columns, types)?,
    ))
}

/// Keep register dimensions representable without truncation or implicit constant folding.
fn index_literal_u8(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    let IndexExpr::Literal(value) = types.get_index(index_id) else {
        return None;
    };
    u8::try_from(*value).ok()
}
