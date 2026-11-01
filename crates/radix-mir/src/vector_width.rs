//! Literal vector-width resolution for MIR.
//!
//! A vector's width is a shape index in the shared type table, not a field of
//! a MIR node, so every consumer that needs a concrete width - layout, the
//! deferred-vector expander, the runner, device element planning - reads it
//! through [`literal_vector_width`] instead of re-matching the index
//! expression. Widths that are not statically known resolve to `None`, and
//! callers fail closed on their own terms (layout degrades the vector to an
//! opaque handle, the expander leaves the site deferred).

use radix_types::{IndexExpr, IndexId, TypeTable};

/// The vector width as a literal `u8`, when the shape index is statically
/// evaluable to one.
///
/// A literal, affine, or divided index is evaluated through the table;
/// a one-element tuple - a rank-one shape stored as `[n]` - resolves through
/// its single component. Everything else is not a width this helper can use:
/// parameters, runtime extents, inference holes, unspecified shapes, and
/// multi-axis tuples yield `None`. A division that is not exact, or an
/// evaluation that overflows or goes negative, yields `None` as well, as does
/// a value that does not fit `u8`.
#[must_use]
pub fn literal_vector_width(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    match types.get_index(index_id) {
        IndexExpr::Literal(_) | IndexExpr::Affine { .. } | IndexExpr::Divide { .. } => {
            index_literal_u8(index_id, types)
        }
        IndexExpr::Tuple(dims) if dims.len() == 1 => index_literal_u8(dims[0], types),
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified
        | IndexExpr::Tuple(_) => None,
    }
}

/// Evaluate one index to a `u8`; failed arithmetic and non-static leaves are
/// both `None` here.
fn index_literal_u8(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    let value = radix_types::evaluate_index_dimension(index_id, types).ok()??;
    u8::try_from(value).ok()
}
