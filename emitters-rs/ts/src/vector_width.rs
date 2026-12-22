//! Literal vector-width probe (local implementation, not a re-export).
//!
//! Returns the concrete `u8` width for a single literal vector index.
//! Duplicates the semantic-layer probe pattern to avoid importing
//! `crate::semantic` into this leaf crate. Standalone function;
//! provenance: the monolith's `semantic::vector_width`.
use radix_types::{IndexExpr, IndexId};

use crate::module::TsCodegen;

/// Return the concrete u8 width of a vector shape index when it is a single literal.
#[allow(clippy::cast_possible_truncation, clippy::checked_conversions)]
pub fn literal_vector_width(codegen: &TsCodegen<'_>, index_id: IndexId) -> Option<u8> {
    match codegen.types.get_index(index_id) {
        IndexExpr::Literal(n) if *n <= u64::from(u8::MAX) => Some(*n as u8),
        _ => None,
    }
}
