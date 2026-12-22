//! Extract literal matrix (rows, columns) shape from a type index.
//!
//! Backend utility for the Rust codegen intrinsic path. Takes an `IndexId` and
//! `TypeTable`; returns `Some((rows, columns))` only when the shape is fully
//! concrete.

use radix_types::{IndexExpr, IndexId, TypeTable};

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

fn index_literal_u8(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    let IndexExpr::Literal(value) = types.get_index(index_id) else {
        return None;
    };
    u8::try_from(*value).ok()
}
