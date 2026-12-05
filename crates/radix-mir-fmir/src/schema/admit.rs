//! Fail-closed admission of decoded FMIR envelopes and device sections.
//!
//! The codecs call the exact outer version/tag/toolchain gates, then the default-table
//! device gate. The public table-driven entry point accepts an already deserialized
//! section and caller-owned compatibility rows; it does not check the outer image.
//! Wire semantic validators, compatibility policy, and canonical hash construction
//! live in the neighbouring `validate`, `requirements`, `distributed`, and `hash`
//! modules. This module sequences them and cross-checks artifact parent identities.
//!
//! Inputs are borrowed and unchanged. Success means these wire/integrity rules hold,
//! not that CPU MIR is validated or a device/host is available. Optional sections are
//! checked only when present; the separate runtime-binding carrier is not substituted
//! for the static executor carrier here. The first failing rule returns an
//! `FmirImageError`, with no partial output, diagnostics, files, or process launch.
//! Hash consistency does not authenticate an image's producer. Loading and execution
//! policy continue in `radix-program::mir::image` and the product device routes.

use super::device::{
    EXECUTOR_PLAN_SECTION_VERSION, FmirDeviceSection, FmirExecutorPlanSection, FmirSessionSection,
    WIRE_SESSION_SECTION_VERSION,
};
use super::distributed::FmirDistributedExecutionSection;
#[cfg(feature = "kir")]
use super::distributed::{expected_plan_for_section, wire_plan_to_plan};
#[cfg(feature = "kir")]
use super::logical_distributed_plan_hash;
use super::requirements::{
    ArtifactCompatibilityTable, default_compatibility_table, validate_artifact_combination,
    validate_compiled_in_target_in, validate_duplicate_target_features,
    validate_target_features_in,
};
use super::wire::WireDeviceProgram;
use super::{
    FmirDeviceBackend, FmirDeviceSelection, MaterializationStage, PACKAGE_MIR_ARTIFACT_VERSION,
    WIRE_DEVICE_PROGRAM_VERSION, WIRE_DISTRIBUTED_SECTION_VERSION,
    validate_wire_distributed_section, validate_wire_program, validate_wire_session_section,
};
use crate::schema::{ARTIFACT_ABI_VERSION, ARTIFACT_REFLECTION_VERSION};

/// Require the current outer artifact version; return `VersionMismatch` otherwise.
/// No older-layout compatibility path is selected.
pub(crate) fn check_version(actual: u32) -> Result<(), crate::error::FmirImageError> {
    if actual == PACKAGE_MIR_ARTIFACT_VERSION {
        Ok(())
    } else {
        Err(crate::error::FmirImageError::VersionMismatch {
            actual,
            expected: PACKAGE_MIR_ARTIFACT_VERSION,
        })
    }
}

/// Require the image tag to equal the format chosen by the decoder.
/// Comparison is exact; failure owns the found tag and returns `TargetMismatch`.
pub(crate) fn check_target(
    found: &str,
    expected: &'static str,
) -> Result<(), crate::error::FmirImageError> {
    if found == expected {
        Ok(())
    } else {
        Err(crate::error::FmirImageError::TargetMismatch {
            found: found.to_owned(),
            expected,
        })
    }
}

/// Require the recorded producer version to equal the caller's expected string.
/// This compares strings, not semantic-version ranges; mismatch returns `ToolchainMismatch`.
pub(crate) fn check_toolchain(
    found: &str,
    expected: &str,
) -> Result<(), crate::error::FmirImageError> {
    if found == expected {
        Ok(())
    } else {
        Err(crate::error::FmirImageError::ToolchainMismatch {
            found: found.to_owned(),
            expected: expected.to_owned(),
        })
    }
}

/// Recompute every content/packet digest, then verify finalized-artifact parents.
///
/// The first pass compares payload and canonical packet digests and enforces parent
/// presence by stage. The second resolves each finalized packet to compiler-input
/// siblings with the same backend spelling and target ID. Formats may differ after
/// materialization. Repeated siblings with the same packet identity are allowed;
/// distinct sibling identities are ambiguous even if one equals the declared parent.
///
/// Call after encoding, version, target, and entrypoint checks. Returns the first
/// `ArtifactDigestMismatch` or `CompilerInputProvenance`; it never rewrites a digest
/// or modifies the section. Empty artifact lists pass this check.
pub(crate) fn check_artifact_digests(
    device: &FmirDeviceSection,
) -> Result<(), crate::error::FmirImageError> {
    for artifact in &device.artifacts.artifact {
        let backend = artifact.backend.spelling();
        let computed_content = artifact.compute_content_sha256();
        if artifact.content_sha256 != computed_content {
            return Err(crate::error::FmirImageError::ArtifactDigestMismatch {
                backend,
                field: "content_sha256",
                stored: artifact.content_sha256.clone(),
                computed: computed_content,
            });
        }
        let computed_packet = artifact.compute_packet_sha256();
        if artifact.packet_sha256 != computed_packet {
            return Err(crate::error::FmirImageError::ArtifactDigestMismatch {
                backend,
                field: "packet_sha256",
                stored: artifact.packet_sha256.clone(),
                computed: computed_packet,
            });
        }
        match artifact.stage {
            MaterializationStage::FinalizedBinary => match &artifact.compiler_input_packet_sha256 {
                Some(parent) if parent.starts_with("sha256:") => {}
                _ => {
                    return Err(crate::error::FmirImageError::CompilerInputProvenance {
                        backend,
                        detail: "a finalized-binary artifact must carry its hash-bound parent compiler_input_packet_sha256 (never silently replaced)".to_owned(),
                    });
                }
            },
            MaterializationStage::CompilerInput => {
                if artifact.compiler_input_packet_sha256.is_some() {
                    return Err(crate::error::FmirImageError::CompilerInputProvenance {
                        backend,
                        detail:
                            "a compiler-input artifact must not carry a parent packet provenance"
                                .to_owned(),
                    });
                }
            }
        }
    }
    // Resolve parents only after every sibling's own digest has passed, so a
    // matching string cannot legitimize tampered compiler input. Materialization
    // may change format, but backend and target must stay in the same lineage.
    // The prefix test above is only a cheap pre-check, not provenance proof.
    for artifact in &device.artifacts.artifact {
        if artifact.stage != MaterializationStage::FinalizedBinary {
            continue;
        }
        // The per-artifact stage rule above already rejected a missing
        // parent digest; here the spelled value must name a sibling.
        let Some(parent) = artifact.compiler_input_packet_sha256.as_deref() else {
            continue;
        };
        let backend = artifact.backend.spelling();
        let mut named: Option<&str> = None;
        for input in device.artifacts.artifact.iter().filter(|input| {
            input.stage == MaterializationStage::CompilerInput
                && input.backend.spelling() == backend
                && input.target.id == artifact.target.id
        }) {
            match named {
                None => named = Some(input.packet_sha256.as_str()),
                Some(sibling) if sibling == input.packet_sha256 => {}
                Some(_) => {
                    return Err(crate::error::FmirImageError::CompilerInputProvenance {
                        backend,
                        detail: "the section names more than one compiler-input sibling for the finalized binary (ambiguous hash-bound parent)".to_owned(),
                    });
                }
            }
        }
        match named {
            Some(sibling) if parent == sibling => {}
            Some(_) => {
                return Err(crate::error::FmirImageError::CompilerInputProvenance {
                    backend,
                    detail: "the finalized binary's compiler_input_packet_sha256 does not match the packet_sha256 of the compiler-input sibling it names (hash-bound parent verified, not spelled)".to_owned(),
                });
            }
            None => {
                return Err(crate::error::FmirImageError::CompilerInputProvenance {
                    backend,
                    detail: "the finalized binary's compiler_input_packet_sha256 names no compiler-input sibling artifact in this section (hash-bound parent verified, not spelled)".to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// Require every artifact ABI to equal `ARTIFACT_ABI_VERSION`.
///
/// Returns `ArtifactAbiVersionMismatch` on the first disagreement. There is no
/// range-based compatibility, and an empty artifact list imposes no obligation.
pub(crate) fn check_artifact_abi_versions(
    device: &FmirDeviceSection,
) -> Result<(), crate::error::FmirImageError> {
    for artifact in &device.artifacts.artifact {
        if artifact.abi_version != ARTIFACT_ABI_VERSION {
            return Err(crate::error::FmirImageError::ArtifactAbiVersionMismatch {
                backend: artifact.backend.spelling(),
                actual: artifact.abi_version,
                accepted: ARTIFACT_ABI_VERSION,
            });
        }
    }
    Ok(())
}

/// Check a carried reflection version independently of its packet digest.
///
/// `None` contributes no reflection obligation. A present carrier must have exactly
/// `ARTIFACT_REFLECTION_VERSION`; otherwise return `ArtifactReflectionVersionMismatch`.
/// Hashing incorporates a supplied version but cannot establish that it is supported.
pub(crate) fn check_artifact_reflection_versions(
    device: &FmirDeviceSection,
) -> Result<(), crate::error::FmirImageError> {
    for artifact in &device.artifacts.artifact {
        if let Some(reflection) = &artifact.reflection
            && reflection.v != ARTIFACT_REFLECTION_VERSION
        {
            return Err(
                crate::error::FmirImageError::ArtifactReflectionVersionMismatch {
                    backend: artifact.backend.spelling(),
                    actual: reflection.v,
                    expected: ARTIFACT_REFLECTION_VERSION,
                },
            );
        }
    }
    Ok(())
}

/// Apply structural feature checks and table-driven known-backend rules.
///
/// Known backend variants require unique, table-known features, an admitted backend
/// target ID, and a permitted format/stage/feature combination. Unknown variants only
/// receive the duplicate-feature check: leaf-specific policy cannot be inferred for
/// an unfamiliar backend. Later selection still refuses an explicit unknown request.
/// Returns the first target/feature/combination error; empty lists pass.
pub(crate) fn check_artifact_targets(
    device: &FmirDeviceSection,
    table: &ArtifactCompatibilityTable,
) -> Result<(), crate::error::FmirImageError> {
    for artifact in &device.artifacts.artifact {
        if let FmirDeviceBackend::Unknown(_) = &artifact.backend {
            validate_duplicate_target_features(&artifact.target)?;
        } else {
            validate_target_features_in(&artifact.target, table)?;
            validate_compiled_in_target_in(&artifact.backend, &artifact.target, table)?;
            validate_artifact_combination(
                &artifact.backend,
                &artifact.format,
                artifact.stage,
                &artifact.target,
                table,
            )?;
        }
    }
    Ok(())
}

/// Require logical entrypoint names to be unique within each artifact.
///
/// Canonical hashing sorts this map but does not remove duplicates. Reject a repeated
/// `entry` with `DuplicateEntrypoint` even when its symbol differs. This does not
/// check symbol existence, nonempty names, or coverage of the device program.
pub(crate) fn check_artifact_entrypoints(
    device: &FmirDeviceSection,
) -> Result<(), crate::error::FmirImageError> {
    for artifact in &device.artifacts.artifact {
        for (index, entrypoint) in artifact.entrypoints.iter().enumerate() {
            if artifact.entrypoints[..index]
                .iter()
                .any(|seen| seen.entry == entrypoint.entry)
            {
                return Err(crate::error::FmirImageError::DuplicateEntrypoint {
                    entry: entrypoint.entry.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Require a known explicit selection to have an artifact of that backend spelling.
///
/// `Auto` needs no artifact here and leaves resolution to the execution route. An
/// explicit unknown selection returns `NonAdmittedSelectedBackend`; a known one with
/// no match returns `AbsentArtifactForSelection`. This only checks presence, not
/// host availability, stage preference, or which of several artifacts will be used.
pub(crate) fn check_selection_artifacts(
    device: &FmirDeviceSection,
) -> Result<(), crate::error::FmirImageError> {
    match &device.selection {
        FmirDeviceSelection::Metal | FmirDeviceSelection::Cuda | FmirDeviceSelection::Amd => {
            let selected = device.selection.spelling();
            let present = device
                .artifacts
                .artifact
                .iter()
                .any(|artifact| artifact.backend.spelling() == selected);
            if !present {
                return Err(crate::error::FmirImageError::AbsentArtifactForSelection {
                    selection: selected,
                });
            }
        }
        FmirDeviceSelection::Unknown(backend) => {
            return Err(crate::error::FmirImageError::NonAdmittedSelectedBackend {
                backend: backend.clone(),
            });
        }
        FmirDeviceSelection::Auto => {}
    }
    Ok(())
}

/// Check each payload's explicit encoding against its decoded byte vector.
///
/// Delegates to `FmirDeviceArtifact::validate_encoding` and wraps the first failure
/// as `ArtifactEncodingMismatch` with backend spelling and detail. No decoding,
/// normalization, or digest repair is attempted; an empty artifact list passes.
pub(crate) fn check_artifact_encodings(
    device: &FmirDeviceSection,
) -> Result<(), crate::error::FmirImageError> {
    for artifact in &device.artifacts.artifact {
        artifact.validate_encoding().map_err(|error| {
            crate::error::FmirImageError::ArtifactEncodingMismatch {
                backend: artifact.backend.spelling(),
                detail: error.to_string(),
            }
        })?;
    }
    Ok(())
}

/// Admit a static selection carrier against the device program's kernel count.
///
/// Check its independent version before entry checks, then require exactly one
/// selection per kernel. Errors are `ExecutorPlanSectionVersionMismatch` or
/// `ExecutorPlanSectionInvalid`. This does not admit the separate v2 runtime payload.
fn admit_executor_plan_section(
    section: &FmirExecutorPlanSection,
    kernel_count: usize,
) -> Result<(), crate::error::FmirImageError> {
    if section.v != EXECUTOR_PLAN_SECTION_VERSION {
        return Err(
            crate::error::FmirImageError::ExecutorPlanSectionVersionMismatch {
                actual: section.v,
                expected: EXECUTOR_PLAN_SECTION_VERSION,
            },
        );
    }
    if section.plans.len() != kernel_count {
        return Err(crate::error::FmirImageError::ExecutorPlanSectionInvalid {
            detail: format!(
                "selection count {} does not match kernel count {}",
                section.plans.len(),
                kernel_count
            ),
        });
    }
    admit_executor_plan_entries(section)?;
    Ok(())
}

/// Check ordered static selection indices and minimum field consistency.
///
/// Reject empty operation/pass/provenance facts, malformed positive bind geometry,
/// unsupported uniform types, incomplete backend requirements, zero offset strides,
/// and workspace byte counts not divisible by a nonzero alignment. Empty optional
/// vectors are allowed. These are shape checks: no library lookup, host capability
/// probe, or complete semantic comparison with each kernel is performed.
fn admit_executor_plan_entries(
    section: &FmirExecutorPlanSection,
) -> Result<(), crate::error::FmirImageError> {
    for (position, plan) in section.plans.iter().enumerate() {
        if usize::try_from(plan.kernel_index).ok() != Some(position) {
            return Err(crate::error::FmirImageError::ExecutorPlanSectionInvalid {
                detail: format!(
                    "selection index {} is not the ordered kernel index {}",
                    plan.kernel_index, position
                ),
            });
        }
        if plan.logical_signature.operation.is_empty() || plan.provenance.pass.is_empty() {
            return Err(crate::error::FmirImageError::ExecutorPlanSectionInvalid {
                detail: format!("selection {position} has incomplete signature/provenance"),
            });
        }
        if plan.primary_bind.dims.is_empty()
            || plan.primary_bind.dims.len() != plan.primary_bind.strides.len()
            || plan.primary_bind.dims.contains(&0)
            || plan.primary_bind.strides.contains(&0)
            || plan.primary_bind.grid.contains(&0)
            || plan.primary_bind.layout.is_empty()
        {
            return Err(crate::error::FmirImageError::ExecutorPlanSectionInvalid {
                detail: format!("selection {position} has an invalid primary bind"),
            });
        }
        if plan
            .logical_signature
            .inputs
            .iter()
            .chain(&plan.logical_signature.outputs)
            .any(String::is_empty)
            || plan.provenance.source_nodes.is_empty()
        {
            return Err(crate::error::FmirImageError::ExecutorPlanSectionInvalid {
                detail: format!("selection {position} has empty logical names or provenance"),
            });
        }
        for bind in &plan.binds {
            if bind.name.is_empty()
                || bind.dims.is_empty()
                || bind.dims.len() != bind.strides.len()
                || bind.dims.contains(&0)
                || bind.strides.contains(&0)
            {
                return Err(crate::error::FmirImageError::ExecutorPlanSectionInvalid {
                    detail: format!("selection {position} has an invalid bind for {}", bind.name),
                });
            }
        }
        for uniform in &plan.uniforms {
            if uniform.name.is_empty()
                || !matches!(uniform.ty.as_str(), "F32" | "F16" | "U32" | "I32")
            {
                return Err(crate::error::FmirImageError::ExecutorPlanSectionInvalid {
                    detail: format!("selection {position} has an unknown uniform type"),
                });
            }
        }
        for requirement in &plan.backend_requirements {
            if requirement.backend.is_empty() || requirement.feature.is_empty() {
                return Err(crate::error::FmirImageError::ExecutorPlanSectionInvalid {
                    detail: format!("selection {position} has an incomplete backend requirement"),
                });
            }
        }
        for offset in &plan.offsets {
            if offset.name.is_empty() || offset.strides.is_empty() || offset.strides.contains(&0) {
                return Err(crate::error::FmirImageError::ExecutorPlanSectionInvalid {
                    detail: format!(
                        "selection {position} has an invalid offset/stride row for {}",
                        offset.name
                    ),
                });
            }
        }
        if let Some(workspace) = plan.workspace
            && (workspace.alignment == 0 || workspace.bytes % u64::from(workspace.alignment) != 0)
        {
            return Err(crate::error::FmirImageError::ExecutorPlanSectionInvalid {
                detail: format!("selection {position} has an invalid workspace alignment"),
            });
        }
    }
    Ok(())
}

/// Admit an already decoded device section with caller-supplied compatibility policy.
///
/// The caller must separately check the outer image version, target, and toolchain.
/// `table` supplies the permitted known-backend target/format/stage/feature facts;
/// passing rows does not establish that a backend is compiled into the consumer.
/// Both arguments are borrowed and remain unchanged.
///
/// Checks run in this order: nested device version, device-program semantics, optional
/// static executor selections, payload encodings, artifact ABI and reflection versions,
/// targets/combinations, entrypoint uniqueness, digest and parent identity, selection
/// presence, then optional distributed and session facts. Version gates precede
/// semantic interpretation here, but schema deserialization has already happened.
///
/// Unknown-backend artifacts retain general integrity checks but skip leaf-specific
/// rules. Explicit unknown selections fail. Success is wire admission, not a proof of
/// CPU MIR validity, declared host-input correctness, backend availability, or launch
/// success; no I/O, diagnostics, or materialization occurs.
///
/// # Errors
///
/// Returns the first [`crate::error::FmirImageError`] from the checks above. Nested
/// version skew, invalid program/executor facts, payload or identity inconsistency,
/// unsupported artifact metadata, selection failure, and optional-section violations
/// remain distinct error categories. No partial admission result is returned.
pub fn admit_device_section_with_compat(
    device: &FmirDeviceSection,
    table: &ArtifactCompatibilityTable,
) -> Result<(), crate::error::FmirImageError> {
    // An accepted outer image can still contain a foreign nested device layout.
    // Refuse that version before applying this revision's semantic rules.
    if device.device_program.v != WIRE_DEVICE_PROGRAM_VERSION {
        return Err(crate::error::FmirImageError::DeviceProgramVersionMismatch {
            actual: device.device_program.v,
            expected: WIRE_DEVICE_PROGRAM_VERSION,
        });
    }
    validate_wire_program(&device.device_program.program)?;
    check_kir_records(&device.device_program)?;
    if let Some(executor_plan) = &device.executor_plan {
        admit_executor_plan_section(executor_plan, device.device_program.program.kernels.len())?;
    }
    check_artifact_encodings(device)?;
    check_artifact_abi_versions(device)?;
    check_artifact_reflection_versions(device)?;
    check_artifact_targets(device, table)?;
    check_artifact_entrypoints(device)?;
    check_artifact_digests(device)?;
    check_selection_artifacts(device)?;
    // Optional siblings have their own versions: absence needs no compatibility
    // interpretation, while presence must pass its complete admission path.
    if let Some(distributed) = &device.distributed {
        admit_distributed_section(distributed, &device.device_program.program)?;
    }
    if let Some(session) = &device.session {
        admit_session_section(session, &device.device_program.program)?;
    }
    Ok(())
}

/// Check the KIR class records a device-program section carries.
///
/// Every record set names a distinct kernel of the program by entry and
/// function; it has at least one target; each target's list is a well-formed
/// class list (`radix_kir::check_classes`: one target, the last class
/// `Always`, no other class `Always`); and no two lists share a target.
/// Record bodies are not checked here: they are the artifacts' business.
#[cfg(feature = "kir")]
fn check_kir_records(
    section: &crate::schema::FmirDeviceProgramSection,
) -> Result<(), crate::error::FmirImageError> {
    let invalid = |detail: String| crate::error::FmirImageError::WireProgramInvalid { detail };
    let mut seen = std::collections::BTreeSet::new();
    for kir in &section.kir {
        if !seen.insert(kir.entry.as_str()) {
            return Err(invalid(format!(
                "KIR class records name kernel `{}` more than once",
                kir.entry
            )));
        }
        let kernel = section
            .program
            .kernels
            .iter()
            .find(|kernel| kernel.entry == kir.entry && kernel.function == kir.function)
            .ok_or_else(|| {
                invalid(format!(
                    "KIR class records name kernel `{}` (function {}), which the program does not declare",
                    kir.entry, kir.function
                ))
            })?;
        if kir.targets.is_empty() {
            return Err(invalid(format!(
                "KIR class records of kernel `{}` name no target",
                kernel.entry
            )));
        }
        let mut targets = std::collections::BTreeSet::new();
        for list in &kir.targets {
            let classes = &list.classes;
            radix_kir::check_classes(classes).map_err(|error| {
                invalid(format!(
                    "KIR class list of kernel `{}`: {error}",
                    kernel.entry
                ))
            })?;
            // `check_classes` proved the list non-empty and single-target.
            if !targets.insert(classes[0].target.clone()) {
                return Err(invalid(format!(
                    "KIR class records of kernel `{}` list target `{}` more than once",
                    kernel.entry, classes[0].target
                )));
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "kir"))]
fn check_kir_records(
    section: &crate::schema::FmirDeviceProgramSection,
) -> Result<(), crate::error::FmirImageError> {
    if section.kir.is_empty() {
        Ok(())
    } else {
        Err(crate::error::FmirImageError::WireProgramInvalid {
            detail: "KIR class admission is unavailable".to_owned(),
        })
    }
}

/// Use the default Metal/CUDA/AMD compatibility rows for device admission.
///
/// Both codecs call this wrapper after their outer gates. It delegates all checks
/// and errors to `admit_device_section_with_compat`; it does not probe installed
/// hardware or infer which backends the consumer has enabled.
pub(crate) fn admit_device_section(
    device: &FmirDeviceSection,
) -> Result<(), crate::error::FmirImageError> {
    admit_device_section_with_compat(device, &default_compatibility_table())
}

/// Check the session version, then its delivered layout and cadence facts.
///
/// The section must refer to the matching device program. Validation checks layout
/// dimensions/dtype, mode and slot uniqueness, slot resolution, buffer lifetime versus
/// input cadence, and decode observation cadence. It checks the `FmirSessionSection`
/// layout carrier as declared, not the separate `FmirSessionSectionV2` semantic record.
/// Returns `SessionSectionVersionMismatch` or the focused `SessionSectionInvalid`.
pub(crate) fn admit_session_section(
    section: &FmirSessionSection,
    wire_program: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    // The sibling schema evolves independently; an accepted device-program
    // version is not permission to interpret an unfamiliar section version.
    if section.v != WIRE_SESSION_SECTION_VERSION {
        return Err(
            crate::error::FmirImageError::SessionSectionVersionMismatch {
                actual: section.v,
                expected: WIRE_SESSION_SECTION_VERSION,
            },
        );
    }
    validate_wire_session_section(section, wire_program)?;
    Ok(())
}

/// Admit delivered distributed facts against their matching device program.
///
/// After its independent version gate, validate wire placement and hash spelling,
/// reconstruct and validate the logical plan, compare it with deterministic derivation,
/// and finally recompute its logical-plan hash. A self-declared hash alone cannot
/// establish equivalence. Returns the first version, reconstruction/validation,
/// equivalence, or hash error; neither argument is modified and nothing is launched.
#[cfg(feature = "kir")]
pub(crate) fn admit_distributed_section(
    section: &FmirDistributedExecutionSection,
    wire_program: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    // The sibling schema evolves independently; an accepted device-program
    // version is not permission to interpret an unfamiliar section version.
    if section.v != WIRE_DISTRIBUTED_SECTION_VERSION {
        return Err(
            crate::error::FmirImageError::DistributedSectionVersionMismatch {
                actual: section.v,
                expected: WIRE_DISTRIBUTED_SECTION_VERSION,
            },
        );
    }
    validate_wire_distributed_section(section, wire_program)?;
    let delivered = wire_plan_to_plan(&section.logical_plan)?;
    delivered.validate().map_err(|error| {
        crate::error::FmirImageError::DistributedSectionInvalid {
            detail: format!("delivered logical plan fails the fail-before-launch gate: {error}"),
        }
    })?;
    equivalence_gate(section, wire_program)?;
    // Equivalence verifies the delivered plan, but the stored identity must
    // also name that plan; otherwise consumers could cache it under a stale key.
    let recomputed = logical_distributed_plan_hash(&delivered);
    if recomputed != section.logical_distributed_plan_hash {
        return Err(
            crate::error::FmirImageError::DistributedSectionHashMismatch {
                expected: section.logical_distributed_plan_hash.clone(),
                recomputed,
            },
        );
    }
    Ok(())
}

/// Compare canonical delivered-plan bytes with program/placement derivation.
///
/// Reconstruct both plans from the supplied section and matching device program; do
/// not trust `logical_distributed_plan_hash` as evidence of equivalence. A difference
/// returns `DistributedSectionEquivalenceMismatch`; reconstruction/derivation errors
/// propagate first. This check does not perform the separate stored-hash comparison.
#[cfg(feature = "kir")]
pub(crate) fn equivalence_gate(
    section: &FmirDistributedExecutionSection,
    wire_program: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    let delivered = wire_plan_to_plan(&section.logical_plan)?;
    let expected = expected_plan_for_section(section, wire_program)?;
    let delivered_bytes = radix_kir_lower::distributed::encode_logical_plan(&delivered);
    let expected_bytes = radix_kir_lower::distributed::encode_logical_plan(&expected);
    if delivered_bytes != expected_bytes {
        return Err(
            crate::error::FmirImageError::DistributedSectionEquivalenceMismatch {
                detail: format!(
                    "the delivered logical plan ({} partitions, {} operations) is not the deterministic derivation of the declared program + placement — stale or tampered; admission re-derives (program, declared placement) and compares canonical bytes with the delivered plan",
                    delivered.partitions.len(),
                    delivered.graph.operations.len(),
                ),
            },
        );
    }
    Ok(())
}

#[cfg(not(feature = "kir"))]
pub(crate) fn admit_distributed_section(
    section: &FmirDistributedExecutionSection,
    wire_program: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    if section.v != WIRE_DISTRIBUTED_SECTION_VERSION {
        return Err(
            crate::error::FmirImageError::DistributedSectionVersionMismatch {
                actual: section.v,
                expected: WIRE_DISTRIBUTED_SECTION_VERSION,
            },
        );
    }
    validate_wire_distributed_section(section, wire_program)?;
    Err(crate::error::FmirImageError::DistributedSectionInvalid {
        detail: "distributed plan admission is unavailable".to_owned(),
    })
}
