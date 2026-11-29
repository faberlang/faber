//! Checks for declaration metadata required by linked aggregate references.

use radix_hir::DefId;

use super::MirValidationContext;

/// A linked reference whose companion metadata is absent or inconsistent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingLinkMetadata {
    /// Definition whose metadata is missing or inconsistent.
    pub def: DefId,
    /// Context table which must contain the corresponding entry.
    pub table: &'static str,
}

/// Check explicitly referenced struct and variant definitions against link metadata.
///
/// This does not prove that the definitions were remapped, nor discover references in MIR.
/// Callers must supply references in the context's identity space. Empty field schemas and
/// orders are valid. The first missing or inconsistent companion entry is returned.
///
/// # Errors
/// Returns the referenced definition and the first missing or inconsistent table.
pub fn validate_link_aggregate_metadata(
    context: &MirValidationContext<'_>,
    structs: impl IntoIterator<Item = DefId>,
    variants: impl IntoIterator<Item = DefId>,
) -> Result<(), MissingLinkMetadata> {
    for def in structs {
        if !context.struct_fields.contains_key(&def) {
            return Err(MissingLinkMetadata {
                def,
                table: "struct_fields",
            });
        }
        if !context.struct_field_order.contains_key(&def) {
            return Err(MissingLinkMetadata {
                def,
                table: "struct_field_order",
            });
        }
    }
    for def in variants {
        let Some(parent) = context.variant_parents.get(&def) else {
            return Err(MissingLinkMetadata {
                def,
                table: "variant_parents",
            });
        };
        if !context
            .enum_variants
            .get(parent)
            .is_some_and(|variants| variants.contains(&def))
        {
            return Err(MissingLinkMetadata {
                def,
                table: "enum_variants",
            });
        }
        if !context.variant_fields.contains_key(&def) {
            return Err(MissingLinkMetadata {
                def,
                table: "variant_fields",
            });
        }
        if !context.variant_field_order.contains_key(&def) {
            return Err(MissingLinkMetadata {
                def,
                table: "variant_field_order",
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "link_test.rs"]
mod tests;
