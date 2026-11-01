//! Relational schema headings shared by semantic resolution and later metadata consumers.
//!
//! Resolution builds these rows in declaration order and stores definitions on the resolver;
//! HIR and schema compatibility checks carry the same model. This module owns data only,
//! not name resolution, provider admission, database DDL, methods, or runtime layout.
//!
//! Symbols require the originating interner and column types require the matching type arena.
//! Resolution diagnoses duplicate public/source names and derives `required` from
//! an outer optional type. Recovery rows can still contain duplicates or `Type::Error`, so a
//! constructed or deserialized definition is not proof of successful analysis. Consumers of a
//! valid heading expect zero-based contiguous order indices matching vector order.
//!
//! These containers perform no semantic validation or direct I/O. Subset checks are exposed
//! as `crate::schema_subset`; source-column admission is separate. See `resolve_schema_decls`
//! in `radix-semantic`'s `passes/resolve.rs` for metadata construction and recovery.

use crate::types::TypeId;
use radix_lexer::Symbol as LexSymbol;
use serde::{Deserialize, Serialize};

/// One declared column's visible identity, source mapping, type, nullability, and position.
///
/// All symbols and type IDs belong to the same analysis as the containing schema. Fields are
/// public for transport; this type does not enforce uniqueness or consistency itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaColumnDef {
    /// Schema-visible column name and the matching key used by subset checks.
    /// Valid headings have no duplicate visible names.
    pub name: LexSymbol,

    /// Provider-facing source name after resolving an authored column alias.
    /// Equals `name` when no source alias was written. Resolution diagnoses duplicate
    /// source names within one heading; subset checks do not compare this field.
    pub source: LexSymbol,

    /// Declared column type in the accompanying `TypeTable`, including optionality.
    /// Recovery after a type-lowering failure can leave `Type::Error` here; the ID alone
    /// does not certify a valid column.
    pub ty: TypeId,

    /// Whether the declared column excludes null values.
    /// Resolution sets this to `false` only for an outer `Type::Option`; it does not
    /// peel aliases for this test. Both required and optional columns must be present
    /// by public name for a subset proof: optionality is not permission to omit a column.
    pub required: bool,

    /// Zero-based declaration position, normally equal to the index in `columns`.
    /// Subset checks traverse the vector rather than sorting or validating this field.
    pub order: usize,
}

/// Named, ordered relational heading containing only the application's declared columns.
///
/// Extra columns in a source relation are not represented and do not invalidate this heading.
/// An empty vector declares no columns, not an unknown or complete source relation. The
/// metadata can travel without the resolver, but its symbols and types still need their
/// originating interner and `TypeTable`. Declaration identity is carried separately as a `DefId`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaDef {
    /// Declared name in the type namespace; not a runtime value or a standalone `DefId`.
    pub name: LexSymbol,

    /// Columns in declaration order, with unique public and source names after valid resolution.
    /// Empty is permitted by this data model; no hidden or inferred columns are supplied.
    pub columns: Vec<SchemaColumnDef>,
}

#[cfg(test)]
#[path = "schema_test.rs"]
mod tests;
