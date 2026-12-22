//! Dormant pretty-text-only Format 2 HIR encoder core.
//!
//! Format 2 uses keyed records `(tag (key value) ...)` with byte-sorted unique
//! keys and omitted declared defaults, while compact atoms and variant payloads
//! remain positional. The supported subset is deliberately narrow for the
//! compiler-only MVP spike; unsupported shapes return path-qualified errors and
//! never fall back to positional records.

mod expr;
mod hir;
mod meta;
mod record;

use handroll::sexp::Sexp;
use radix_lexer::Interner;

use crate::artifact::{FunctionFactTableWire, ShapeObligationTableWire, TensorEdgePolicyTableWire};
use crate::{
    ContractRolesWire, DisplayTokensWire, HirArtifact, HirArtifactError, KernelEligibilityWire,
    KernelRequirementsWire, ResolverSnapshot,
};

use record::{fail, validate_keyed_tree};

/// Format 2 wire format major.
pub const FORMAT2_MAJOR: u32 = 2;

/// Format 2 initial wire revision.
pub const FORMAT2_REVISION: u32 = 0;

/// Encode one analyzed HIR artifact as pretty-printed Format 2 S-expression text.
///
/// The root envelope is `(hir (format 2 0) (requires (...)) ...)` with sorted
/// keyed section records and no `(meta ...)` nodes. Only the provisional core
/// subset is supported; unsupported artifact fields, nodes, or shapes return a
/// path-qualified [`HirArtifactError`].
///
/// # Errors
/// Returns [`HirArtifactError::MalformedSnapshot`] with `kind: "format2"` for any
/// field, node, or shape outside the supported subset, and for invalid definition
/// identities or component values.
pub fn encode_format2_sexp(artifact: &HirArtifact) -> Result<String, HirArtifactError> {
    let tree = build_format2_tree(artifact)?;
    Ok(tree.to_string_pretty())
}

fn build_format2_tree(artifact: &HirArtifact) -> Result<Sexp, HirArtifactError> {
    validate_artifact_fields(artifact)?;
    let interner = Interner::from_string_table(artifact.interner.clone());
    let requires = super::canonical::compute_required_feature_tags(artifact);
    let mut sections: Vec<(&'static str, Sexp)> = vec![
        (
            "interner",
            meta::encode_interner(&artifact.interner, "hir/interner")?,
        ),
        (
            "module",
            hir::encode_module(&artifact.hir, &interner, "hir/module")?,
        ),
        (
            "source",
            meta::encode_source(&artifact.source_identity, "hir/source")?,
        ),
        (
            "type-table",
            meta::encode_type_table(
                &artifact.types,
                artifact.authored_wide_int,
                &interner,
                "hir/type-table",
            )?,
        ),
    ];
    sections.sort_unstable_by(|(left, _), (right, _)| left.as_bytes().cmp(right.as_bytes()));
    let mut items = vec![
        Sexp::Symbol("hir".into()),
        super::node(
            "format",
            [
                Sexp::Uint(u64::from(FORMAT2_MAJOR)),
                Sexp::Uint(u64::from(FORMAT2_REVISION)),
            ],
        ),
        encode_requires(&requires),
    ];
    items.extend(sections.into_iter().map(|(_, section)| section));
    let root = Sexp::List(items);
    validate_keyed_tree(&root, "hir")?;
    Ok(root)
}

fn encode_requires(tags: &[String]) -> Sexp {
    super::node(
        "requires",
        [Sexp::List(
            tags.iter().map(|tag| Sexp::Symbol(tag.clone())).collect(),
        )],
    )
}

fn resolver_is_empty(resolver: &ResolverSnapshot) -> bool {
    resolver.namespace_exports.is_empty()
        && resolver.file_interfaces.is_empty()
        && resolver.used_namespaces.is_empty()
        && resolver.imported_nominal_types.is_empty()
        && resolver.ambiguous_imported_nominal_types.is_empty()
        && resolver.conversion_rows.is_empty()
        && resolver.module_bindings.is_empty()
        && resolver.selective_shader_contract_roles.is_empty()
}

fn libraries_is_empty(libraries: &radix_hir::LibraryRegistry) -> bool {
    libraries.bindings.is_empty()
        && libraries.items.is_empty()
        && libraries.exports.is_empty()
        && libraries.reexports.is_empty()
}

fn function_facts_are_empty(facts: &FunctionFactTableWire) -> bool {
    facts.entries.is_empty() && facts.entry.is_none()
}

fn display_tokens_are_default(tokens: &DisplayTokensWire) -> bool {
    tokens.true_ == "true"
        && tokens.false_ == "false"
        && tokens.none == "none"
        && tokens.tuple == "tuple"
}

fn unsupported(field: &str, detail: &str) -> HirArtifactError {
    fail(
        &format!("hir/artifact/{field}"),
        format!("artifact field `{field}` is outside the format 2 spike subset: {detail}"),
    )
}

fn validate_artifact_fields(artifact: &HirArtifact) -> Result<(), HirArtifactError> {
    if !artifact.portable_policy.is_empty() {
        return Err(unsupported(
            "portable_policy",
            "producer policy text is not carried",
        ));
    }
    if artifact.presentation != radix_hir::HirPresentation::empty() {
        return Err(unsupported(
            "presentation",
            "presentation side tables are not carried yet",
        ));
    }
    if artifact.cli_program.is_some() {
        return Err(unsupported(
            "cli_program",
            "CLI surface metadata is not carried yet",
        ));
    }
    if !artifact.resolved_generic_calls.is_empty() {
        return Err(unsupported(
            "resolved_generic_calls",
            "checked generic call bindings are not carried yet",
        ));
    }
    if !artifact.conversion_policy_verdicts.is_empty() {
        return Err(unsupported(
            "conversion_policy_verdicts",
            "conversion policy verdicts are not carried yet",
        ));
    }
    if !artifact.radix_lanes.is_empty() {
        return Err(unsupported(
            "radix_lanes",
            "function lane assignments are not carried yet",
        ));
    }
    if !resolver_is_empty(&artifact.resolver) {
        return Err(unsupported(
            "resolver",
            "resolver snapshots are not carried yet",
        ));
    }
    if !libraries_is_empty(&artifact.libraries) {
        return Err(unsupported(
            "libraries",
            "library registries are not carried yet",
        ));
    }
    if !function_facts_are_empty(&artifact.function_facts) {
        return Err(unsupported(
            "function_facts",
            "function fact tables are not carried yet",
        ));
    }
    if !artifact.callable_discipline.is_empty() {
        return Err(unsupported(
            "callable_discipline",
            "callable discipline facts are not carried yet",
        ));
    }
    if !artifact.resolved_uses.is_empty() {
        return Err(unsupported(
            "resolved_uses",
            "resolved-use rows are not carried yet",
        ));
    }
    if artifact.analysis_stamp != 0 {
        return Err(unsupported(
            "analysis_stamp",
            "analysis stamps are not carried yet",
        ));
    }
    if !artifact.gpu_builtins.is_empty() {
        return Err(unsupported(
            "gpu_builtins",
            "GPU builtin assignments are not carried yet",
        ));
    }
    if !artifact.capability_provenance.functions.is_empty() {
        return Err(unsupported(
            "capability_provenance",
            "borrow provenance tables are not carried yet",
        ));
    }
    if !artifact.provider_units.is_empty() {
        return Err(unsupported(
            "provider_units",
            "carried provider units are not carried yet",
        ));
    }
    if !artifact.local_constant_facts.is_empty() {
        return Err(unsupported(
            "local_constant_facts",
            "local constant facts are not carried yet",
        ));
    }
    if artifact.shape_obligations != ShapeObligationTableWire::default() {
        return Err(unsupported(
            "shape_obligations",
            "shape obligation tables are not carried yet",
        ));
    }
    if artifact.contract_roles != ContractRolesWire::default() {
        return Err(unsupported(
            "contract_roles",
            "contract role tables are not carried yet",
        ));
    }
    if artifact.kernel_requirements != KernelRequirementsWire::default() {
        return Err(unsupported(
            "kernel_requirements",
            "kernel requirement tables are not carried yet",
        ));
    }
    if artifact.kernel_eligibility != KernelEligibilityWire::default() {
        return Err(unsupported(
            "kernel_eligibility",
            "kernel eligibility tables are not carried yet",
        ));
    }
    if artifact.tensor_edge_policies != TensorEdgePolicyTableWire::default() {
        return Err(unsupported(
            "tensor_edge_policies",
            "tensor edge policy tables are not carried yet",
        ));
    }
    if !display_tokens_are_default(&artifact.display_tokens) {
        return Err(unsupported(
            "display_tokens",
            "non-default display tokens are not carried yet",
        ));
    }
    if artifact.conversation_constructor.is_some() {
        return Err(unsupported(
            "conversation_constructor",
            "conversation constructors are not carried yet",
        ));
    }
    if !artifact.discard_binding_exprs.is_empty() {
        return Err(unsupported(
            "discard_binding_exprs",
            "discard binding initializer ids are not carried yet",
        ));
    }
    if artifact.deprecations != radix_hir::HirDeprecationTable::default() {
        return Err(unsupported(
            "deprecations",
            "deprecation tables are not carried yet",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;
