//! Dormant pretty-text-only Format 2 HIR encoder core.
//!
//! Format 2 uses keyed records `(tag (key value) ...)` with byte-sorted unique
//! keys and omitted declared defaults, while compact atoms and variant payloads
//! remain positional. The supported subset is deliberately narrow for the
//! compiler-only MVP spike; unsupported shapes return path-qualified errors and
//! never fall back to positional records.

mod eligibility;
mod expr;
mod facts;
mod hir;
mod meta;
mod presentation;
mod record;
mod resolver;

use radix_lexer::Interner;
use radix_sexp::sexp::Sexp;

use crate::artifact::{ShapeObligationTableWire, TensorEdgePolicyTableWire};
use crate::{ContractRolesWire, HirArtifact, HirArtifactError, KernelRequirementsWire};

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
    if let Some(section) =
        presentation::encode_presentation(&artifact.presentation, &interner, "hir/presentation")?
    {
        sections.push(("presentation", section));
    }
    if let Some(section) = resolver::encode_resolver(&artifact.resolver, "hir/resolver")? {
        sections.push(("resolver", section));
    }
    if let Some(section) = resolver::encode_resolved_generic_calls(
        &artifact.resolved_generic_calls,
        &interner,
        "hir/resolved-generic-calls",
    )? {
        sections.push(("resolved-generic-calls", section));
    }
    if let Some(section) =
        facts::encode_function_facts(&artifact.function_facts, "hir/function-facts")?
    {
        sections.push(("function-facts", section));
    }
    if let Some(section) =
        facts::encode_provenance(&artifact.capability_provenance, "hir/provenance")?
    {
        sections.push(("provenance", section));
    }
    if let Some(section) =
        facts::encode_resolved_uses(&artifact.resolved_uses, "hir/resolved-uses")?
    {
        sections.push(("resolved-uses", section));
    }
    if let Some(section) = facts::encode_gpu_builtins(&artifact.gpu_builtins, "hir/gpu-builtins")? {
        sections.push(("gpu-builtins", section));
    }
    if let Some(section) = eligibility::encode_kernel_eligibility(
        &artifact.kernel_eligibility,
        "hir/kernel-eligibility",
    )? {
        sections.push(("kernel-eligibility", section));
    }
    if let Some(section) = facts::encode_callable_discipline(
        &artifact.callable_discipline,
        &interner,
        "hir/callable-discipline",
    )? {
        sections.push(("callable-discipline", section));
    }
    if let Some(section) =
        facts::encode_display_tokens(&artifact.display_tokens, "hir/display-tokens")?
    {
        sections.push(("display-tokens", section));
    }
    if let Some(section) =
        facts::encode_analysis_stamp(artifact.analysis_stamp, "hir/analysis-stamp")?
    {
        sections.push(("analysis-stamp", section));
    }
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

fn libraries_is_empty(libraries: &radix_hir::LibraryRegistry) -> bool {
    libraries.bindings.is_empty()
        && libraries.items.is_empty()
        && libraries.exports.is_empty()
        && libraries.reexports.is_empty()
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
    if artifact.cli_program.is_some() {
        return Err(unsupported(
            "cli_program",
            "CLI surface metadata is not carried yet",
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
    if !libraries_is_empty(&artifact.libraries) {
        return Err(unsupported(
            "libraries",
            "library registries are not carried yet",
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
    if artifact.tensor_edge_policies != TensorEdgePolicyTableWire::default() {
        return Err(unsupported(
            "tensor_edge_policies",
            "tensor edge policy tables are not carried yet",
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
