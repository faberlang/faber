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

/// Check every nominal and aggregate identity at the package link boundary.
///
/// Structs come from body aggregate references and the linked type arena; enums come from the
/// arena; variants come from body references. Each identity must have its companion metadata in
/// the context, so a reference merged in without companion metadata is refused here rather than
/// later by a per-construct validator.
///
/// # Errors
/// Returns the referenced definition and the first missing or inconsistent table.
pub fn validate_link_metadata(
    context: &MirValidationContext<'_>,
    structs: impl IntoIterator<Item = DefId>,
    enums: impl IntoIterator<Item = DefId>,
    variants: impl IntoIterator<Item = DefId>,
) -> Result<(), MissingLinkMetadata> {
    validate_link_nominal_metadata(context, structs, enums)?;
    validate_link_aggregate_metadata(context, std::iter::empty(), variants)
}

/// Check callable definitions named by linked calls against link metadata.
///
/// A callable resolves through either a context signature or a linked body source. A definition
/// in neither table was not remapped into the merged namespace, so refuse it here rather than
/// deferring its arity and result contracts to a per-construct validator. Compiler-owned builtins
/// pass through without a companion table.
///
/// # Errors
/// Returns the callable definition and the missing `functions` table.
pub fn validate_link_function_metadata(
    context: &MirValidationContext<'_>,
    defs: impl IntoIterator<Item = DefId>,
    body_sources: impl IntoIterator<Item = DefId>,
) -> Result<(), MissingLinkMetadata> {
    let body_sources: std::collections::HashSet<DefId> = body_sources.into_iter().collect();
    for def in defs {
        if def.is_builtin() {
            continue;
        }
        if !context.functions.contains_key(&def) && !body_sources.contains(&def) {
            return Err(MissingLinkMetadata {
                def,
                table: "functions",
            });
        }
    }
    Ok(())
}

/// Check nominal definitions discovered in a linked type arena against link metadata.
///
/// Struct schemas require both a field map and a declaration order. Enum schemas require a
/// variant list, and every listed variant requires its parent, payload schema, and declaration
/// order. Callers omit interface definitions, which carry no aggregate companion table.
///
/// This is the merge-boundary completeness check for nominals reached through the type arena
/// rather than through a body aggregate reference; callers must supply identities in the
/// context's space. The first missing or inconsistent companion entry is returned.
///
/// # Errors
/// Returns the referenced definition and the first missing or inconsistent table.
pub fn validate_link_nominal_metadata(
    context: &MirValidationContext<'_>,
    structs: impl IntoIterator<Item = DefId>,
    enums: impl IntoIterator<Item = DefId>,
) -> Result<(), MissingLinkMetadata> {
    for def in structs {
        require_struct_companions(context, def)?;
    }
    for def in enums {
        let Some(variants) = context.enum_variants.get(&def) else {
            return Err(MissingLinkMetadata {
                def,
                table: "enum_variants",
            });
        };
        for variant in variants.clone() {
            if context.variant_parents.get(&variant) != Some(&def) {
                return Err(MissingLinkMetadata {
                    def: variant,
                    table: "variant_parents",
                });
            }
            require_variant_companions(context, variant)?;
        }
    }
    Ok(())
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
        require_struct_companions(context, def)?;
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
        require_variant_companions(context, def)?;
    }
    Ok(())
}

/// Require a struct's field schema and declaration order.
fn require_struct_companions(
    context: &MirValidationContext<'_>,
    def: DefId,
) -> Result<(), MissingLinkMetadata> {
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
    Ok(())
}

/// Require a variant's payload schema and declaration order.
fn require_variant_companions(
    context: &MirValidationContext<'_>,
    def: DefId,
) -> Result<(), MissingLinkMetadata> {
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
    Ok(())
}

#[cfg(test)]
#[path = "link_test.rs"]
mod tests;
