//! Scoped size identities for pre-substitution tensor axis correspondence.
//!
//! This is a building block for a future permutation producer; it does not attach
//! a correspondence to public operations or introduce an execution path.

use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_semantic_core::axis_correspondence::{
    AxisPermutation, AxisPermutationError, resolve_tensor_axis_correspondence,
};
use radix_semantic_core::{IndexExpr, IndexId, TypeId, TypeTable};

/// Resolve a size index only if its name uniquely identifies a declaration in this scope.
fn scoped_size(index: IndexId, types: &TypeTable, sizes: &FxHashMap<DefId, Symbol>) -> Option<DefId> {
    let IndexExpr::Param(name) = types.get_index(index) else {
        return None;
    };
    let mut matches = sizes
        .iter()
        .filter_map(|(&id, symbol)| (symbol == name).then_some(id));
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

/// Resolve before specialization using the declarations in each operand's own scope.
/// Missing or duplicate names do not invent an identity; resolver errors pass through.
#[allow(dead_code)] // The permutation producer is not yet connected to public syntax.
pub(super) fn resolve_scoped_tensor_axis_correspondence(
    source: TypeId,
    target: TypeId,
    types: &TypeTable,
    source_sizes: &FxHashMap<DefId, Symbol>,
    target_sizes: &FxHashMap<DefId, Symbol>,
) -> Result<AxisPermutation, AxisPermutationError> {
    resolve_tensor_axis_correspondence(
        source,
        target,
        types,
        |index| scoped_size(index, types, source_sizes),
        |index| scoped_size(index, types, target_sizes),
    )
}

/// Translate resolver failures without losing their category or source location.
/// A future producer can use this before publishing any correspondence metadata.
#[allow(dead_code)]
pub(super) fn axis_correspondence_error(error: AxisPermutationError, span: Span) -> super::MirError {
    let (issue, message) = match error {
        AxisPermutationError::InvalidPermutation => {
            ("mir_axis_correspondence_invalid_permutation", "invalid tensor axis permutation")
        }
        AxisPermutationError::InvalidAxis => {
            ("mir_axis_correspondence_invalid_axis", "tensor axis index is out of range")
        }
        AxisPermutationError::InvalidType => (
            "mir_axis_correspondence_invalid_type",
            "invalid tensor types for axis correspondence",
        ),
        AxisPermutationError::Unmatched => ("mir_axis_correspondence_unmatched", "tensor axes cannot be matched"),
        AxisPermutationError::Ambiguous { .. } => {
            ("mir_axis_correspondence_ambiguous", "tensor axis correspondence is ambiguous")
        }
    };
    super::MirError { message: message.to_owned(), issue: issue.to_owned(), span, definition_span: None }
}

#[cfg(test)]
#[path = "axis_correspondence_test.rs"]
mod tests;
