//! Semantic entry point for broadcast-cotangent reduction axes.
//!
//! The algorithm belongs to [`radix_types::compute_cotangent_reduction_axes`]; this wrapper
//! exposes the same query beside semantic broadcast unification without duplicating its rules.
//! It reads two shape terms from one type table's index arena and returns operand-local axes,
//! or `None` when the dimension comparison fails. Leading rank-extension axes are not returned:
//! reverse-mode consumers must handle their reduction/removal separately.
//!
//! Inputs must use valid, acyclic arena terms. The query allocates vectors but does not mutate
//! the arena, emit diagnostics, perform I/O or execute a reduction. It is a structural comparison,
//! not forward typechecking or a general validator of a proposed result shape.

use super::{IndexId, TypeTable};

/// Return existing operand axes stretched by broadcasting and needing cotangent sum-reduction.
///
/// Delegates to [`radix_types::compute_cotangent_reduction_axes`]. Both shape IDs and all terms
/// reachable from them must belong to `types`. Tuple elements are dimensions; a non-tuple term
/// is a rank-one shape, except `IndexExpr::Unspecified`, which contributes no dimensions.
/// An empty tuple also has rank zero.
///
/// Shapes align on the right, treating missing leading dimensions as literal ones. Only a stored
/// literal `1` is recognized as expandable; other dimensions must satisfy the table's structural
/// index equality. The query neither solves symbolic constraints nor evaluates arithmetic to
/// discover a dimension equal to one. `None` means that this comparison failed, including a
/// non-one operand dimension opposite a result dimension of one. Result-rank validity is an
/// upstream obligation, not an additional check made by this wrapper.
///
/// `Some(axes)` contains ascending, zero-based indices in the operand's **unpadded** shape.
/// Leading dimensions introduced solely by padding are omitted, so an empty vector means only
/// that no existing operand axis stretched. For example, operand `[M]` and result `[N, M]`
/// yield an empty vector even though a backward pass must still remove the leading result axis.
/// Consumers must account separately for rank extension, including when returned axes are nonempty.
/// No cotangent values or reduced tensor types are constructed here.
///
/// # Panics
///
/// Panics if a visited index ID is outside the table's index arena. Compared term graphs must
/// be acyclic; malformed arenas are not converted to `None`.
#[must_use]
pub fn compute_cotangent_reduction_axes(
    operand_shape: IndexId,
    result_shape: IndexId,
    types: &TypeTable,
) -> Option<Vec<usize>> {
    radix_types::compute_cotangent_reduction_axes(operand_shape, result_shape, types)
}
