//! Matrix shape syntax and literal-dimension queries for semantic analysis.
//!
//! Resolution supplies a `FiguraExpr`, resolver, and matching type table; lowering interns a
//! two-element index tuple in row/column order without solving either axis. Axis expressions use
//! `figura` lowering, so this boundary checks outer arity, not scalar axes, positive extents, or
//! target-supported sizes. `literal_matrix_shape` additionally requires literal axes that fit in
//! `u8`; it does not solve inference variables or evaluate symbolic expressions. Typechecking owns
//! operation legality and decides what to do when literal dimensions are unavailable.
//!
//! Failures return static messages without emitting diagnostics or rolling back interned terms.
//! No files or processes are used. HIR lowering in `lower::types` has a context-aware counterpart
//! that can also resolve local runtime extents; this resolver-only entry is used by
//! `passes::resolve`.

use super::index::{IndexExpr, IndexId};
use super::{Resolver, TypeTable};
use radix_syntax::FiguraExpr;

/// Diagnostic message for a bare matrix name with neither element nor shape arguments.
pub const MATRIX_INCOMPLETE_MSG: &str =
    "matrix requires element type and shape; use matrix<T, [R, C]>";
/// Diagnostic message for matrix arguments supplied without dedicated shape syntax.
pub const MATRIX_MISSING_FIGURA_MSG: &str =
    "matrix requires a two-dimensional shape; use matrix<T, [R, C]>";
/// Diagnostic message when a matrix shape's outer tuple does not have exactly two axes.
pub const MATRIX_SHAPE_TWO_DIM_MSG: &str = "matrix shape must be exactly two dimensions";

/// Intern a matrix shape as `[rows, columns]` in `types`' shared index arena.
///
/// `resolver` must describe the names in `shape` using the syntax's symbol namespace. Each axis
/// is lowered through `crate::lower_figura_expr`; symbolic and inferred terms remain symbolic and
/// inferred, while concrete arithmetic can fold to literals. Success establishes only a two-element
/// outer tuple, not valid matrix storage dimensions. The returned ID must travel with `types`.
///
/// # Errors
///
/// Returns `MATRIX_SHAPE_TWO_DIM_MSG` for a non-tuple or a tuple of the wrong length, or the
/// first axis-lowering error for invalid names, unsupported lifts, or invalid index arithmetic.
/// Terms interned before an axis fails remain in `types`; no diagnostic is emitted here.
pub fn lower_matrix_shape_expr(
    shape: &FiguraExpr,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<IndexId, &'static str> {
    let FiguraExpr::Tuple(dims) = shape else {
        return Err(MATRIX_SHAPE_TWO_DIM_MSG);
    };
    if dims.len() != 2 {
        return Err(MATRIX_SHAPE_TWO_DIM_MSG);
    }
    // Reject the outer form before interning axes, but retain row-first error/allocation order
    // once arity is known. A failure in columns does not undo a successfully interned row.
    let rows = crate::lower_figura_expr(&dims[0], resolver, types)?;
    let columns = crate::lower_figura_expr(&dims[1], resolver, types)?;
    Ok(types.intern_index(IndexExpr::Tuple(vec![rows, columns])))
}

/// Read literal `(rows, columns)` dimensions without evaluating or solving index terms.
///
/// `index_id` and its child IDs must belong to `types`. Returns `None` for a non-pair, a
/// non-literal axis, or a literal outside `0..=255`. Zero is accepted: this is a representation
/// query, not a matrix-size legality check. The arena is not mutated. An unevaluated affine or
/// division term is refused even if another helper could prove its value; `None` does not by
/// itself mean the matrix shape is invalid.
///
/// # Panics
///
/// Panics if an accessed index ID is out of bounds in `types`.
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

/// Keep this query literal-only; fitting in a byte does not establish target support.
fn index_literal_u8(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    let IndexExpr::Literal(value) = types.get_index(index_id) else {
        return None;
    };
    u8::try_from(*value).ok()
}
