//! Host runtime-requirement recognition and device artifact compatibility.
//!
//! Two independent admission surfaces live here. The `host:*` requirement
//! allowlist names the host capabilities a package image may declare;
//! `kernel:*` requirements are recognized by the loading policy in
//! `radix-program`, which can resolve kernel module and verb identities —
//! this crate cannot. The device side is table-driven: compiled-in backends
//! declare which (backend, format, stage) combinations they admit, with the
//! allowed target id and the permitted feature ids, and admission validates
//! an artifact's declared target and features against the assembled table.
//! Unknown backends, formats, and features stay representable on the wire
//! and are rejected by a named rule instead of being guessed, remapped, or
//! silently dropped.

use crate::error::FmirImageError;
use crate::schema::{
    DeviceArtifactFormat, DeviceTargetId, FmirDeviceBackend, MaterializationStage,
};

/// Whether a runtime requirement is a known `host:*` capability.
///
/// This is the closed host surface of the format: a `host:` requirement
/// not in this list is unknown to every consumer and fails closed at load.
/// `kernel:*` requirements are validated by the `faber` loading policy,
/// which has access to the kernel module/verb manifest resolution; the
/// host surface and the typed device target-feature surface below are
/// separate admission checks.
#[must_use]
pub fn is_known_host_requirement(requirement: &str) -> bool {
    matches!(
        requirement,
        "host:argv"
            | "host:exit"
            | "host:stdout"
            | "host:stderr"
            | "host:stdin"
            | "host:fs"
            | "host:env"
            | "host:cwd"
            | "host:pid"
            | "host:random"
            | "host:process"
    )
}

/// One declarative artifact-compatibility row: a (backend, format, stage)
/// combination a compiled-in leaf admits, its allowed target id, and its
/// permitted required features. The rows are the table-driven replacement
/// for a flat feature allowlist plus a hard-coded compiled-in target
/// mapping, and the substrate for the backend/format/stage/target/feature
/// combination validation. Rows are `Copy` and const-constructible so the
/// leaf crates can export their rows as `pub const fn` data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArtifactCompatibilityRow {
    /// Backend id (the [`FmirDeviceBackend::spelling`] form, e.g. `"metal"`).
    pub backend: &'static str,
    /// Format id (the [`DeviceArtifactFormat::spelling`] form, e.g. `"msl"`).
    pub format: &'static str,
    /// Materialization stage (the [`MaterializationStage::spelling`] form).
    pub stage: &'static str,
    /// The allowed target id for this backend/format/stage row.
    pub target: &'static str,
    /// The required features permitted for this row (the typed feature ids
    /// the backend's artifacts may carry).
    pub features: &'static [&'static str],
}

/// The declarative artifact-compatibility table: the rows the caller
/// assembles from the compiled-in leaves (for example
/// `radix_mir_metal::compat::metal_compatibility_rows` and
/// `radix_mir_llvm::compat::cuda_compatibility_rows`) and passes into
/// [`admit_device_section_with_compat`](crate::schema::admit_device_section_with_compat).
/// A caller that does not assemble a leaf-owned table uses
/// [`default_compatibility_table`] instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArtifactCompatibilityTable {
    /// The assembled rows.
    pub rows: &'static [ArtifactCompatibilityRow],
}

// Keep the architecture vocabulary shared by the default decoder and the LLVM leaf.
// A selected target must be admitted by both, rather than relabeled as sm_120.
macro_rules! cuda_ptx_rows {
    ($($arch:literal),+ $(,)?) => {
        &[
            // Preserve the existing sm_120 feature row for already-produced packets.
            ArtifactCompatibilityRow { backend: "cuda", format: "ptx", stage: "compiler-input", target: "sm_120", features: &["cuda", "sm_80", "sm_120"] },
            ArtifactCompatibilityRow { backend: "cuda", format: "ptx", stage: "finalized-binary", target: "sm_120", features: &["cuda", "sm_80", "sm_120"] },
            $(
                ArtifactCompatibilityRow { backend: "cuda", format: "ptx", stage: "compiler-input", target: $arch, features: &["cuda", $arch] },
                ArtifactCompatibilityRow { backend: "cuda", format: "ptx", stage: "finalized-binary", target: $arch, features: &["cuda", $arch] },
            )+
        ]
    };
}

/// The closed PTX target vocabulary shared with the LLVM leaf. These rows declare
/// artifact identity, not hardware availability or acceptance by an installed clang.
/// Architecture-specific (`a`/`f`) targets require more than the driver's major/minor
/// capability and are deliberately not inferred here.
#[must_use]
pub const fn cuda_ptx_compatibility_rows() -> &'static [ArtifactCompatibilityRow] {
    cuda_ptx_rows!(
        "sm_50", "sm_52", "sm_53", "sm_60", "sm_61", "sm_62", "sm_70", "sm_72", "sm_75", "sm_80",
        "sm_86", "sm_87", "sm_89", "sm_90", "sm_100", "sm_101", "sm_103", "sm_110", "sm_121",
    )
}

/// The FMIR default table: Metal macos-arm64, the concrete CUDA PTX targets,
/// and AMD gfx942. Caller-assembled leaf tables use the same CUDA vocabulary,
/// so offline sm_80 and driver-selected targets survive decoding unchanged.
#[must_use]
pub fn default_compatibility_table() -> ArtifactCompatibilityTable {
    const METAL_INPUT: ArtifactCompatibilityRow = ArtifactCompatibilityRow {
        backend: "metal",
        format: "msl",
        stage: "compiler-input",
        target: "macos-arm64",
        features: &["metal", "macos-arm64"],
    };
    const CUDA: &[ArtifactCompatibilityRow] = cuda_ptx_compatibility_rows();
    const ROWS: [ArtifactCompatibilityRow; CUDA.len() + 4] = {
        let mut rows = [METAL_INPUT; CUDA.len() + 4];
        rows[1] = ArtifactCompatibilityRow {
            format: "metallib",
            stage: "finalized-binary",
            ..METAL_INPUT
        };
        let mut index = 0;
        while index < CUDA.len() {
            rows[index + 2] = CUDA[index];
            index += 1;
        }
        rows[CUDA.len() + 2] = ArtifactCompatibilityRow {
            backend: "amd",
            format: "llvm-ir",
            stage: "compiler-input",
            target: "gfx942",
            features: &["amdgpu", "cdna3", "gfx942"],
        };
        rows[CUDA.len() + 3] = ArtifactCompatibilityRow {
            format: "elf",
            stage: "finalized-binary",
            ..rows[CUDA.len() + 2]
        };
        rows
    };
    ArtifactCompatibilityTable { rows: &ROWS }
}

/// Whether a target feature id is known to the assembled compatibility
/// table: a feature is known iff some row permits it. An unknown feature is
/// representable on the packet and rejected honestly by validation — never
/// guessed.
#[must_use]
pub fn is_known_target_feature_in(table: &ArtifactCompatibilityTable, feature: &str) -> bool {
    table.rows.iter().any(|row| row.features.contains(&feature))
}

/// Whether a target feature id is known to the FMIR default table
/// ([`default_compatibility_table`]).
#[must_use]
pub fn is_known_target_feature(feature: &str) -> bool {
    is_known_target_feature_in(&default_compatibility_table(), feature)
}

/// Duplicate-only feature validation. An artifact of an unknown backend is
/// validated as far as its declared fields allow — the feature allowlist is
/// leaf-specific knowledge and does not apply (the artifact is rejected at
/// selection use instead) — but a duplicated required feature is
/// structurally invalid regardless of backend and fails closed with the
/// named rule.
///
/// # Errors
///
/// Returns [`FmirImageError::DuplicateRequiredFeature`] on the first
/// duplicate.
pub fn validate_duplicate_target_features(target: &DeviceTargetId) -> Result<(), FmirImageError> {
    for (index, feature) in target.required_features.iter().enumerate() {
        if target.required_features[..index]
            .iter()
            .any(|seen| seen == feature)
        {
            return Err(FmirImageError::DuplicateRequiredFeature {
                feature: feature.clone(),
            });
        }
    }
    Ok(())
}

/// Validate an artifact's typed target id and required features against a
/// compatibility table: every required feature must be a known feature (an
/// unknown feature fails closed with the named rule) and no required
/// feature may appear twice (a duplicate fails closed with
/// [`FmirImageError::DuplicateRequiredFeature`], independent of hashing).
///
/// # Errors
///
/// Returns [`FmirImageError::NonAdmittedTargetFeature`] on the first unknown
/// required feature and [`FmirImageError::DuplicateRequiredFeature`] on the
/// first duplicate.
pub fn validate_target_features_in(
    target: &DeviceTargetId,
    table: &ArtifactCompatibilityTable,
) -> Result<(), FmirImageError> {
    validate_duplicate_target_features(target)?;
    for feature in &target.required_features {
        if !is_known_target_feature_in(table, feature) {
            return Err(FmirImageError::NonAdmittedTargetFeature {
                feature: feature.clone(),
            });
        }
    }
    Ok(())
}

/// Validate an artifact's typed target id and required features against the
/// FMIR default table.
///
/// # Errors
///
/// Returns [`FmirImageError::NonAdmittedTargetFeature`] /
/// [`FmirImageError::DuplicateRequiredFeature`].
pub fn validate_target_features(target: &DeviceTargetId) -> Result<(), FmirImageError> {
    validate_target_features_in(target, &default_compatibility_table())
}

/// Exhaustive target validation for the compiled-in leaves: a known
/// backend's target id must be one of its rows' allowed targets. A backend
/// with no rows in the table is unknown here and is handled by the
/// unknown-backend admission path instead (representable on the wire,
/// preserved until selection).
///
/// # Errors
///
/// Returns [`FmirImageError::TargetIdMismatch`] when a compiled-in leaf
/// artifact declares a target id that is not in its backend's rows.
pub fn validate_compiled_in_target_in(
    backend: &FmirDeviceBackend,
    target: &DeviceTargetId,
    table: &ArtifactCompatibilityTable,
) -> Result<(), FmirImageError> {
    let backend_spelling = backend.spelling();
    let rows: Vec<&ArtifactCompatibilityRow> = table
        .rows
        .iter()
        .filter(|row| row.backend == backend_spelling)
        .collect();
    if rows.is_empty() {
        // Unknown backend (no rows): no compiled-in exhaustive target rule.
        return Ok(());
    }
    if rows.iter().any(|row| row.target == target.id) {
        return Ok(());
    }
    let expected = rows[0].target;
    Err(FmirImageError::TargetIdMismatch {
        backend: backend_spelling,
        target: target.id.clone(),
        expected: expected.to_owned(),
    })
}

/// Exhaustive target validation against the FMIR default table.
///
/// # Errors
///
/// Returns [`FmirImageError::TargetIdMismatch`].
pub fn validate_compiled_in_target(
    backend: &FmirDeviceBackend,
    target: &DeviceTargetId,
) -> Result<(), FmirImageError> {
    validate_compiled_in_target_in(backend, target, &default_compatibility_table())
}

/// Combination validation for the compiled-in leaves: a known backend
/// cannot carry an incompatible known format or an unrelated known feature
/// — the (backend, format, stage) triple must have a row in the table, and
/// every required feature must be permitted for that backend. Artifacts of
/// unknown backends are validated as far as their declared fields allow:
/// the format/stage/feature combination rules are leaf-specific knowledge
/// and are skipped, while the global known-feature check still applies via
/// [`validate_target_features_in`].
///
/// # Errors
///
/// Returns [`FmirImageError::IncompatibleArtifactCombination`] when the
/// backend cannot carry the declared format/stage/feature combination.
pub fn validate_artifact_combination(
    backend: &FmirDeviceBackend,
    format: &DeviceArtifactFormat,
    stage: MaterializationStage,
    target: &DeviceTargetId,
    table: &ArtifactCompatibilityTable,
) -> Result<(), FmirImageError> {
    let backend_spelling = backend.spelling();
    if matches!(backend, FmirDeviceBackend::Unknown(_)) {
        // Unknown-backend artifacts are admitted as far as their declared
        // fields allow; no leaf-specific combination knowledge applies.
        return Ok(());
    }
    let format_spelling = format.spelling();
    let stage_spelling = stage.spelling();
    let rows: Vec<&ArtifactCompatibilityRow> = table
        .rows
        .iter()
        .filter(|row| {
            row.backend == backend_spelling
                && row.format == format_spelling
                && row.stage == stage_spelling
        })
        .collect();
    if rows.is_empty() {
        return Err(FmirImageError::IncompatibleArtifactCombination {
            backend: backend_spelling.clone(),
            detail: format!(
                "backend `{backend_spelling}` cannot carry format `{format_spelling}` at stage `{stage_spelling}`"
            ),
        });
    }
    let permitted: Vec<&str> = rows
        .iter()
        .flat_map(|row| row.features.iter().copied())
        .collect();
    for feature in &target.required_features {
        if !permitted.contains(&feature.as_str()) {
            return Err(FmirImageError::IncompatibleArtifactCombination {
                backend: backend_spelling.clone(),
                detail: format!(
                    "backend `{backend_spelling}` does not permit the required feature `{feature}` for format `{format_spelling}` at stage `{stage_spelling}`"
                ),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "requirements_test.rs"]
mod cuda_build_target_tests;
