//! Whole-artifact S-expression envelope: one unit as a single canonical document.
//!
//! Composes the component codecs into [`encode_sexp`] / [`decode_sexp`]: the HIR module,
//! presentation sidecar, type snapshot, interner, resolver snapshot, and every semantic side
//! table of [`crate::HirArtifact`] travel as tagged sections of one `(artifact ...)` node.
//! Decoding checks the schema version and wire-shape hash before the payload, then runs the
//! referential-integrity walk before returning an artifact. Providers carry their own arenas and decode against
//! their own tables, never the root's.

use super::*;
use crate::{
    CliCommandWire, CliDefaultWire, CliExitWire, CliModeWire, CliOperandWire, CliOptionWire,
    CliProgramWire, CliTypeWire, ConstValueWire, ConversionRowSnapshot, DeprecationWire,
    DeviceBodyChannelWire, DeviceContractWire, DeviceRoleWire, DeviceVisibilityWire,
    EligibilityContractWire, EligibilityDiagnosticWire, EligibilityProofWire,
    EligibilityReasonWire, EligibilityStatusWire, EnumVariantSnapshot, FileExportSnapshot,
    FileInterfaceSnapshot, FunctionEligibilityWire, HirArtifact, InterfaceLibraryIdentityWire,
    KernelEligibilityWire, KernelExtentConditionWire, KernelNumericPolicyWire, KernelPrimitiveWire,
    KernelRangeExprWire, KernelRequirementFailureWire, KernelRequirementWire,
    KernelRequirementsWire, KernelTargetRequirementWire, KernelTargetWire, KernelTrappingStoreWire,
    KernelValueRangeWire, KernelWidthRequirementWire, LocalConstantFactWire, NominalKind,
    ProviderCarriageEntryWire, ProviderUnitWire, RadixBackwardWire, RadixLaneEntryWire,
    RadixLaneWire, ResolvedUseKeyWire, ResolvedUseKindWire, ResolvedUseWire, SCHEMA_VERSION,
    SourceIdentity,
};
use radix_hir::{
    HirAuthoredTypeUse, HirAxisMethod, HirAxisSugar, HirBindingPresentation, HirBlock, HirBlockEnd,
    HirConvertedBinder, HirDeclPresentation, HirDestructureBinding, HirDestructurePattern,
    HirDiscardAwait, HirDiscardBinding, HirEmbed, HirEntryPresentation, HirEnumMemberPresentation,
    HirEnumPresentation, HirEnumValuePresentation, HirExprMark, HirExprPayload,
    HirExprPresentation, HirFunctionModifierBinding, HirFunctionModifierKind, HirGroupKeyCandidate,
    HirIntLiteralText, HirLabeledCoordinate, HirLoopPresentation, HirModuleEnd, HirOwnerRef,
    HirPresentation, HirRangeArgument, HirRangeBound, HirRangeCoordinate, HirReductionPrelude,
    HirRegion, HirRouteText, HirScanBinderConversion, HirSourceAnchorId, HirTemplateHoles,
    HirTestHook, HirTestHookKind, HirTrivia, HirTriviaAttachment, HirTriviaOwner,
    HirTriviaOwnerKind, HirTriviaSidecar, HirTupleLabelAccess, HirTypeForm, HirTypeFormArg,
    HirTypeFormHead, HirTypeSite, HirTypeSlot, HirVariantPath,
};
use radix_syntax::{FieldModifier, MemberVisibility, TypeFormLevel};
use radix_types::{IndexId, TypeId};

mod callable_discipline;
pub(in crate::sexp) use callable_discipline::*;
mod common;
pub(in crate::sexp) use common::*;
mod presentation_nodes;
use presentation_nodes::*;
mod presentation;
pub(in crate::sexp) use presentation::*;
mod resolver_values;
use resolver_values::*;
mod resolver;
pub(in crate::sexp) use resolver::*;
mod cli;
pub(in crate::sexp) use cli::*;
mod kernel;
pub use kernel::{KernelNeutralFactsWire, KernelWideIntermediateWire};
pub(in crate::sexp) use kernel::{
    kernel_eligibility, kernel_requirements, read_kernel_eligibility, read_kernel_requirements,
};
mod carriage;
pub(in crate::sexp) use carriage::*;
mod conversion_policy;
pub(in crate::sexp) use conversion_policy::*;

fn encode_artifact(artifact: &HirArtifact, interner: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "artifact",
        [
            node(
                "header",
                [
                    encode_u64(u64::from(artifact.schema_version)),
                    encode_u64(artifact.shape_hash),
                ],
            ),
            source_identity(&artifact.source_identity),
            node("interner", artifact.interner.iter().map(|s| text(s))),
            encode_type_table_with_provenance(
                &artifact.types,
                interner,
                artifact.authored_wide_int.map(|record| record.first),
            )?,
            encode_resolved_generic_calls(&artifact.resolved_generic_calls, interner)?,
            encode_tensor_edge_policies(&artifact.tensor_edge_policies)?,
            encode_shape_obligations(&artifact.shape_obligations)?,
            encode_provenance(&artifact.capability_provenance)?,
            kernel_requirements(&artifact.kernel_requirements)?,
            node(
                "discard-exprs",
                artifact.discard_binding_exprs.iter().map(|id| hir_id(*id)),
            ),
            encode_hir_module(&artifact.hir, interner)?,
            presentation(&artifact.presentation, interner)?,
            artifact
                .cli_program
                .as_ref()
                .map_or(Ok(Sexp::Nil), |program| Ok(cli_program(program, interner)))?,
            resolver_snapshot(&artifact.resolver, interner)?,
            encode_libraries(&artifact.libraries)?,
            encode_function_facts(&artifact.function_facts)?,
            resolved_uses(&artifact.resolved_uses)?,
            radix_lanes(&artifact.radix_lanes, interner)?,
            encode_gpu_builtins(&artifact.gpu_builtins)?,
            providers(&artifact.provider_units)?,
            encode_contract_roles(&artifact.contract_roles)?,
            kernel_eligibility(&artifact.kernel_eligibility)?,
            encode_display_tokens(&artifact.display_tokens),
            match artifact.conversation_constructor {
                None => Sexp::Nil,
                Some(def_id) => encode_def_id(def_id)?,
            },
            encode_deprecations(&artifact.deprecations, interner)?,
            node("stamp", [encode_u64(artifact.analysis_stamp)]),
            node("portable-policy", [text(&artifact.portable_policy)]),
            encode_discipline(&artifact.callable_discipline, interner)?,
            encode_conversion_policy_verdicts(&artifact.conversion_policy_verdicts),
            local_constant_facts(&artifact.local_constant_facts)?,
        ],
    ))
}

fn read_artifact(
    v: &Sexp,
    external_defs: Option<&crate::ExternalDefinitionMap>,
) -> Result<HirArtifact, HirArtifactError> {
    let (artifact, _) = read_artifact_with_kernel_facts(v, external_defs)?;
    Ok(artifact)
}

fn read_artifact_with_kernel_facts(
    v: &Sexp,
    external_defs: Option<&crate::ExternalDefinitionMap>,
) -> Result<(HirArtifact, Vec<KernelNeutralFactsWire>), HirArtifactError> {
    let (tag, args) = index_tag(v)?;
    let ("artifact", Some(first)) = (tag, args.first()) else {
        return Err(invalid("expected artifact header"));
    };
    let header = children(first, "header", 2)?;
    let schema_version = u32::try_from(decode_u64(&header[0])?).map_err(|_| {
        HirArtifactError::MalformedSnapshot {
            kind: "sexp",
            detail: "version overflow".into(),
        }
    })?;
    if schema_version != SCHEMA_VERSION {
        return Err(HirArtifactError::UnsupportedSchemaVersion {
            found: schema_version,
            expected: SCHEMA_VERSION,
        });
    }
    let shape_hash = decode_u64(&header[1])?;
    let expected = crate::wire_shape_hash();
    if shape_hash != expected {
        return Err(HirArtifactError::UnsupportedWireShape {
            found: shape_hash,
            expected,
        });
    }
    let args = children(v, "artifact", 30)?;
    let source_identity = read_source_identity(&args[1])?;
    let interner = {
        let (tag, strings) = index_tag(&args[2])?;
        if tag != "interner" {
            return Err(invalid("expected interner node"));
        }
        strings
            .iter()
            .map(read_text)
            .collect::<Result<Vec<String>, _>>()?
    };
    let mut live_interner = Interner::from_string_table(interner.clone());
    let types = decode_type_table(&args[3], &mut live_interner)?;
    let resolved_generic_calls = decode_resolved_generic_calls(&args[4], &mut live_interner)?;
    let tensor_edge_policies = decode_tensor_edge_policies(&args[5])?;
    let shape_obligations = decode_shape_obligations(&args[6])?;
    let capability_provenance = decode_provenance(&args[7])?;
    let (kernel_requirements, neutral_kernel_facts) = read_kernel_requirements(&args[8])?;
    let discard_binding_exprs = {
        let (tag, rest) = index_tag(&args[9])?;
        if tag != "discard-exprs" {
            return Err(invalid("expected discard-exprs node"));
        }
        rest.iter()
            .map(read_hir_id)
            .collect::<Result<Vec<_>, _>>()?
    };
    let tables = ModuleSideTables {
        resolved_generic_calls: &resolved_generic_calls,
        tensor_edge_policies: Some(&tensor_edge_policies),
        shape_obligations: Some(&shape_obligations),
        capability_provenance: Some(&capability_provenance),
        kernel_requirements: Some(&kernel_requirements),
        discard_binding_exprs: &discard_binding_exprs,
    };
    let hir = decode_hir_module(&args[10], &mut live_interner, &types, &tables)?;
    let presentation = read_presentation(&args[11], &mut live_interner, &types)?;
    let cli_program = if matches!(&args[12], Sexp::Nil) {
        None
    } else {
        Some(read_cli_program(&args[12], &mut live_interner)?)
    };
    let resolver = read_resolver_snapshot(&args[13], &mut live_interner, &types)?;
    let libraries = decode_libraries(&args[14])?;
    let function_facts = decode_function_facts(&args[15])?;
    let resolved_uses = read_resolved_uses(&args[16])?;
    let radix_lanes = read_radix_lanes(&args[17], &mut live_interner)?;
    let gpu_builtins = decode_gpu_builtins(&args[18])?;
    let provider_units = read_providers(&args[19])?;
    let contract_roles = decode_contract_roles(&args[20])?;
    let kernel_eligibility = read_kernel_eligibility(&args[21])?;
    let display_tokens = decode_display_tokens(&args[22])?;
    let conversation_constructor = if matches!(&args[23], Sexp::Nil) {
        None
    } else {
        Some(decode_def_id(&args[23])?)
    };
    let deprecations = decode_deprecations(&args[24], &mut live_interner)?;
    let analysis_stamp = decode_u64(&children(&args[25], "stamp", 1)?[0])?;
    let portable_policy = read_text(&children(&args[26], "portable-policy", 1)?[0])?;
    let callable_discipline = decode_discipline(&args[27], &mut live_interner)?;
    let mut artifact = HirArtifact {
        schema_version,
        shape_hash,
        source_identity,
        portable_policy,
        hir,
        presentation,
        cli_program,
        types: types.snapshot(),
        authored_wide_int: authored_wide_int_from_text(&types, &args[3]),
        resolved_generic_calls,
        conversion_policy_verdicts: decode_conversion_policy_verdicts(&args[28])?,
        radix_lanes,
        interner,
        resolver,
        libraries,
        function_facts,
        callable_discipline,
        resolved_uses,
        analysis_stamp,
        gpu_builtins,
        capability_provenance,
        provider_units,
        local_constant_facts: read_local_constant_facts(&args[29])?,
        shape_obligations,
        contract_roles,
        kernel_requirements,
        kernel_eligibility,
        tensor_edge_policies,
        display_tokens,
        conversation_constructor,
        discard_binding_exprs,
        deprecations,
    };
    // Validate all references before returning the artifact.
    let type_count = artifact.types.type_count();
    let interner_len = artifact.interner.len();
    crate::validate::validate_referential_integrity_with_kernel_facts(
        &artifact,
        type_count,
        interner_len,
        external_defs,
        &neutral_kernel_facts,
    )?;
    // A serialized step fact is not a proof; derive it again.
    crate::step_fact::normalize_range_step_facts(&mut artifact);
    Ok((artifact, neutral_kernel_facts))
}

fn build_artifact_sexp(artifact: &HirArtifact) -> Result<Sexp, HirArtifactError> {
    let interner = Interner::from_string_table(artifact.interner.clone());
    encode_artifact(artifact, &interner)
}

/// Serialize one unit snapshot as a canonical pretty-printed S-expression document.
///
/// Field order is fixed and every section is tagged; the interner section precedes the HIR so a
/// reader can resolve symbol text before interpreting the tree. The header carries the artifact's
/// schema version and wire-shape hash exactly as supplied, matching what [`decode_sexp`] checks.
/// No validation, sorting, or canonicalization is performed: successful serialization does not
/// prove the loader will accept the document.
///
/// # Errors
/// Returns [`HirArtifactError::MalformedSnapshot`] when a component codec rejects a value, for
/// example an invalid definition identity.
pub fn encode_sexp(artifact: &HirArtifact) -> Result<String, HirArtifactError> {
    Ok(build_artifact_sexp(artifact)?.to_string_pretty())
}

/// Serialize one unit snapshot as a canonical single-line compact S-expression document.
///
/// Uses the same encoded S-expression tree, interner, header, schema version, and wire-shape hash
/// as [`encode_sexp`], printed via [`radix_sexp::sexp::Sexp::to_string_compact`] without
/// pretty-print indentation or line breaks. The output has no internal newlines and no trailing
/// newline; callers writing a `.fab` section must terminate the payload with a newline.
/// No validation, sorting, or canonicalization is performed: successful serialization does not
/// prove the loader will accept the document.
///
/// # Errors
/// Returns [`HirArtifactError::MalformedSnapshot`] when a component codec rejects a value, for
/// example an invalid definition identity.
pub fn encode_sexp_compact(artifact: &HirArtifact) -> Result<String, HirArtifactError> {
    Ok(build_artifact_sexp(artifact)?.to_string_compact())
}

/// Serialize one unit snapshot as an experimental BFAB v1 binary container with a single `"hir"` section.
///
/// Uses the exact same encoded S-expression tree, interner, header, schema version, and wire-shape
/// hash as [`encode_sexp`], written directly via [`radix_sexp::bfab::encode_sexp_container`] without
/// materializing intermediate S-expression text. No validation, sorting, or canonicalization is
/// performed: successful serialization does not prove the loader will accept the document.
///
/// # Errors
/// Returns [`HirArtifactError::MalformedSnapshot`] when a component codec or BFAB framing limit
/// rejects a value.
pub fn encode_bfab(artifact: &HirArtifact) -> Result<Vec<u8>, HirArtifactError> {
    let sexp = build_artifact_sexp(artifact)?;
    radix_sexp::bfab::encode_sexp_container(&[radix_sexp::bfab::SexpSectionSpec {
        name: "hir",
        tier_schema_version: artifact.schema_version,
        include_item_index: false,
        root: &sexp,
    }])
    .map_err(|error| HirArtifactError::MalformedSnapshot {
        kind: "bfab",
        detail: error.to_string(),
    })
}

/// Decode one S-expression document into a unit snapshot and check its integrity.
///
/// The header is checked first: the schema version must equal [`SCHEMA_VERSION`] and the shape
/// hash must equal [`crate::wire_shape_hash()`]. The payload is then decoded section by section
/// and the referential-integrity walk runs before the artifact is returned; no partial snapshot
/// is returned on failure.
///
/// # Errors
/// Returns [`HirArtifactError::UnsupportedSchemaVersion`] or
/// [`HirArtifactError::UnsupportedWireShape`] for a header mismatch, and the walk's
/// [`HirArtifactError`] variants for malformed sections or dangling references.
pub fn decode_sexp(text: &str) -> Result<HirArtifact, HirArtifactError> {
    let document = parse_text(text)?;
    read_artifact(&document, None)
}

/// Decode one S-expression document and retain target-neutral kernel requirement
/// facts decoded from canonical `(facts ...)` kernel nodes.
///
/// # Errors
/// Returns [`HirArtifactError`] for header mismatches, malformed sections, or
/// referential-integrity failures.
pub fn decode_sexp_with_kernel_facts(
    text: &str,
) -> Result<(HirArtifact, Vec<KernelNeutralFactsWire>), HirArtifactError> {
    let document = parse_text(text)?;
    read_artifact_with_kernel_facts(&document, None)
}

/// Decode one S-expression document for a package-scoped unit using an explicit
/// [`crate::ExternalDefinitionMap`].
///
/// Enforces the exact same schema version, wire-shape hash, section decoding, and local-arena
/// integrity checks as [`decode_sexp`]. Only out-of-local-bounds `DefId`s explicitly recorded in
/// `external_defs` with a matching [`crate::ExternalDefKind`] are accepted. Carried provider units
/// remain validated in isolated provider-local contexts without borrowing `external_defs`.
///
/// Standalone [`decode_sexp`] remains strict and never consults external definitions.
///
/// # Errors
/// Returns [`HirArtifactError`] for header mismatches, invalid external-definition entries,
/// wrong-kind or colliding external references, malformed sections, or unrecorded dangling IDs.
pub fn decode_sexp_with_external_defs(
    text: &str,
    external_defs: &crate::ExternalDefinitionMap,
) -> Result<HirArtifact, HirArtifactError> {
    external_defs.validate()?;
    let document = parse_text(text)?;
    read_artifact(&document, Some(external_defs))
}

/// Package-scoped counterpart to [`decode_sexp_with_kernel_facts`].
///
/// # Errors
/// Returns [`HirArtifactError`] for header mismatches, invalid external-definition entries,
/// wrong-kind or colliding external references, malformed sections, or unrecorded dangling IDs.
pub fn decode_sexp_with_external_defs_and_kernel_facts(
    text: &str,
    external_defs: &crate::ExternalDefinitionMap,
) -> Result<(HirArtifact, Vec<KernelNeutralFactsWire>), HirArtifactError> {
    external_defs.validate()?;
    let document = parse_text(text)?;
    read_artifact_with_kernel_facts(&document, Some(external_defs))
}

#[cfg(test)]
#[path = "envelope/arity_test.rs"]
mod arity_tests;

#[cfg(test)]
#[path = "envelope/compact_test.rs"]
mod compact_tests;

#[cfg(test)]
#[path = "envelope/bfab_roundtrip_test.rs"]
mod bfab_roundtrip_tests;
