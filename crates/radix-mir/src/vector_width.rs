//! Concrete vector-width lookup from a MIR consumer's semantic type arena.
//!
//! A `Type::Vector` stores its width as an `IndexId`, not an immediate lane count. Given
//! that index and its matching `TypeTable`, this module returns a statically evaluable
//! `u8` or `None`; it neither substitutes generic parameters nor decides which widths a
//! target supports. Visited index IDs must be in range and arithmetic edges acyclic.
//!
//! No arena nodes are changed and no diagnostics or I/O are produced. Evaluation failures
//! collapse to `None`, leaving policy to the caller: `layout.rs` uses an opaque handle,
//! `vector_expand` retains/refuses the deferred call, and the runner rejects construction
//! without a concrete width. A successful lookup alone proves neither a legal vector type
//! nor target availability.

use radix_types::{IndexExpr, IndexId, TypeTable};

/// Resolve a same-table width index to a concrete lane count representable by `u8`.
///
/// Literal, affine, and exact-division expressions use `radix_types::evaluate_index_dimension`.
/// A one-element tuple (the shape `[n]`) evaluates its single component as a scalar; nested
/// tuples are not recursively unwrapped. Zero and widths above four can return `Some`:
/// positivity and target-specific width bounds are the caller's responsibility.
///
/// `None` means the expression is symbolic, unspecified, non-scalar, outside `0..=255`, or
/// arithmetically invalid (negative/overflowing extent, zero divisor, or inexact division).
/// These causes are intentionally indistinguishable here; no diagnostic is emitted. Empty
/// and multi-axis tuples also return `None`. The root and visited children must belong to
/// `types`, with acyclic affine/division edges; malformed arena references are not converted
/// into an unresolved-width result.
///
/// # Panics
/// Panics for an out-of-bounds visited index ID. Cyclic index expressions are not detected.
#[must_use]
pub fn literal_vector_width(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    match types.get_index(index_id) {
        IndexExpr::Literal(_)
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. } => index_literal_u8(index_id, types),
        IndexExpr::Tuple(dims) if dims.len() == 1 => index_literal_u8(dims[0], types),
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified
        | IndexExpr::Tuple(_) => None,
    }
}

/// Evaluate a scalar dimension and then range-check the result for the lane-count carrier.
/// `.ok()??` deliberately merges invalid arithmetic and non-static leaves into `None`;
/// callers of this lookup choose their own refusal or layout fallback.
fn index_literal_u8(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    let value = radix_types::evaluate_index_dimension(index_id, types).ok()??;
    u8::try_from(value).ok()
}
