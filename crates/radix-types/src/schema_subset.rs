//! Name-based projection compatibility for relational schema metadata.
//!
//! `schema_subset(types, output, input)` checks that every declared output column exists in
//! the input and can receive its values. Matching uses public names, not source aliases or
//! order indices. Extra input columns are legal: a heading is not a complete source catalog.
//!
//! Callers supply validated headings with unique names and types/symbols from coherent arenas.
//! This module does not revalidate those facts or contact a database. It returns the first
//! failure in output vector order; the caller owns diagnostic rendering and provider admission.
//! Nullability is checked before type assignability so an optional-to-required projection has
//! its own failure identity. Assignability may populate the type table's internal query cache.
//! The schema model lives in `crate::SchemaDef`; relational plan data lives in `crate::FiltrumPlan`.

use crate::schema::{SchemaColumnDef, SchemaDef};
use crate::types::{TypeId, TypeTable};
use radix_lexer::Symbol as LexSymbol;

/// First failed output-column obligation in a schema subset check.
///
/// Symbols and type IDs refer to the caller's interner and type table, not portable names.
/// For a matched column, `expected` is the output type and `observed` is the input type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaSubsetError {
    /// No input column has the output column's public name, even if the output is optional.
    /// `column` is the missing output column's public name.
    AbsentFromInput { column: LexSymbol },

    /// The input type is not assignable to the output type under `TypeTable::is_assignable`.
    IncompatibleType {
        /// Matched output column's public name.
        column: LexSymbol,
        /// Destination type declared by the output heading.
        expected: TypeId,
        /// Source type declared by the input heading.
        observed: TypeId,
    },

    /// The output requires a non-null value but the input column is nullable.
    /// This is rejected before asking whether the column types are assignable.
    NullabilityTightened {
        /// Matched output column's public name.
        column: LexSymbol,
        /// Required destination type declared by the output heading.
        expected: TypeId,
        /// Nullable source type declared by the input heading.
        observed: TypeId,
    },
}

/// Check `O ⊆ I`: each output column exists by public name and accepts the input type.
///
/// `o` is the destination heading and `i` the source, so the type query is
/// `types.is_assignable(i_column.ty, o_column.ty)`. Nullability may only be relaxed.
/// Source mappings, schema names, and order fields are not compared. An empty output
/// succeeds for any input; input columns not requested by the output are ignored.
///
/// Both headings must already have unique public/source names, coherent nullability
/// flags, and valid IDs in `types` and the same interner. These preconditions are not
/// validated here; with duplicate input names only the first match would be considered.
/// The first error follows output vector order, which valid headings make canonical.
///
/// # Panics
///
/// Type compatibility queries can panic if a column type ID is outside `types`.
///
/// # Errors
///
/// Returns [`SchemaSubsetError::AbsentFromInput`] when an `O` column is
/// absent from `I`, [`SchemaSubsetError::IncompatibleType`] when the
/// matched column types are incompatible in the projection direction, and
/// [`SchemaSubsetError::NullabilityTightened`] when `O` requires a column
/// `I` offers only optionally.
pub fn schema_subset(
    types: &TypeTable,
    o: &SchemaDef,
    i: &SchemaDef,
) -> Result<(), SchemaSubsetError> {
    for o_col in &o.columns {
        let Some(i_col) = i.columns.iter().find(|c| c.name == o_col.name) else {
            return Err(SchemaSubsetError::AbsentFromInput { column: o_col.name });
        };
        schema_column_compatible(types, i_col, o_col)?;
    }
    Ok(())
}

/// Per-column compatibility of a matched `(I, O)` column pair (same public
/// name): nullability may only be relaxed, and every `I` value must be usable
/// as an `O` value.
fn schema_column_compatible(
    types: &TypeTable,
    i_col: &SchemaColumnDef,
    o_col: &SchemaColumnDef,
) -> Result<(), SchemaSubsetError> {
    // Assignability alone is not enough: it can admit optional unwrapping in other
    // contexts, whereas a projection must not send a nullable value to a required cell.
    if o_col.required && !i_col.required {
        return Err(SchemaSubsetError::NullabilityTightened {
            column: o_col.name,
            expected: o_col.ty,
            observed: i_col.ty,
        });
    }
    // Projection direction: the value of I's column flows into O's column.
    if !types.is_assignable(i_col.ty, o_col.ty) {
        return Err(SchemaSubsetError::IncompatibleType {
            column: o_col.name,
            expected: o_col.ty,
            observed: i_col.ty,
        });
    }
    Ok(())
}

/// Count declared metadata rows, including duplicates or recovery rows if present.
///
/// Zero means an empty heading, not an unknown source arity. No catalog lookup or
/// completeness inference participates in this count or in [`schema_subset`].
#[must_use]
pub fn schema_column_count(def: &SchemaDef) -> usize {
    def.columns.len()
}

/// Return public names declared by `i` but not `o`, preserving input vector order.
///
/// An empty result means every input name occurs in the output, not that a subset
/// check has succeeded. Types, source aliases, and nullability are not inspected.
/// Valid headings have unique names; malformed duplicate input rows are not deduplicated.
#[must_use]
pub fn extra_input_columns(o: &SchemaDef, i: &SchemaDef) -> Vec<LexSymbol> {
    i.columns
        .iter()
        .filter(|i_col| !o.columns.iter().any(|o_col| o_col.name == i_col.name))
        .map(|i_col| i_col.name)
        .collect()
}
