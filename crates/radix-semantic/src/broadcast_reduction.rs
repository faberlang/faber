//! Broadcast cotangent reduction query.
//!
//! When an elementwise tensor op broadcasts (e.g. `tensor<f32, [N]> +
//! tensor<f32, [1]>`), the forward pass stretches size-1 dimensions. The
//! backward pass must reduce the cotangent from the broadcast result shape
//! back to each operand's original shape. This module is the semantic crate's
//! spelling of that shared query.
//!
//! Ownership: the algorithm deliberately lives in `radix-types`
//! ([`radix_types::compute_cotangent_reduction_axes`]) so the semantic
//! analyses and the AIR reverse-mode differentiation pass consume one
//! implementation; this module only re-exports it, giving `radix-semantic`
//! consumers one import site beside the unifier it mirrors. The alignment
//! rule mirrors [`super::IndexUnifier::unify_broadcast`]: left-pad the
//! shorter shape with literal `1` dims, then mark every axis where the
//! operand has literal `1` and the result does not.
//!
//! Pure query: reads the type table's index arena, allocates the result
//! vector, mutates nothing, and emits no diagnostics.

use super::{IndexId, TypeTable};

/// Compute which axes need sum-reduction when reducing a broadcast result
/// cotangent back to an operand's original shape.
///
/// Thin re-export of [`radix_types::compute_cotangent_reduction_axes`], which
/// owns the algorithm; the tests beside this file pin the shared behavior
/// from the semantic side.
///
/// `operand_shape` and `result_shape` are shape terms interned in `types`.
/// Returns `None` if the shapes are not broadcast-compatible — defense in
/// depth, since the forward typecheck already guarantees compatibility before
/// any backward pass runs. Returns `Some(axes)` where `axes` is a (possibly
/// empty) list of axis indices in **operand-local** space (0-indexed from the
/// operand's own rank, not the padded alignment rank). An empty list means no
/// reduction is needed: the operand shape already equals the result shape
/// after alignment.
#[must_use]
pub fn compute_cotangent_reduction_axes(
    operand_shape: IndexId,
    result_shape: IndexId,
    types: &TypeTable,
) -> Option<Vec<usize>> {
    radix_types::compute_cotangent_reduction_axes(operand_shape, result_shape, types)
}
