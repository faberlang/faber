//! Structured failures shared by FMIR serialization, decoding, and admission.
//!
//! Codecs and schema checks construct these values without emitting diagnostics or
//! performing I/O. `radix-program::mir::image` maps variants and fields to attributed
//! diagnostics; `Display` supplies human-readable context, not a machine-readable
//! protocol. This module does not decide admission policy or recover partial images.

use std::fmt;

/// A serialization failure or the first rule violated at an FMIR admission boundary.
///
/// Callers should match variants and their named facts instead of parsing `Display`
/// text. `Parse` also wraps serializer failures and carries library-provided text;
/// other variants distinguish version, identity, selection, and nested-section rules.
/// Constructing or displaying a value has no diagnostic, file, or process effects.
#[derive(Debug)]
pub enum FmirImageError {
    /// Compiled function provenance is absent, dangling, or inconsistent.
    FunctionMetadataInvalid { detail: String },
    /// The payload is not valid TOML (text image) or postcard (binary image)
    /// for the image schema.
    Parse(String),

    /// The outer image version differs from the one accepted by this loader.
    /// No compatibility decoder is selected.
    VersionMismatch {
        /// Version encoded in the image.
        actual: u32,
        /// Version this loader accepts.
        expected: u32,
    },

    /// The image `target` tag does not match the format it was decoded as.
    TargetMismatch {
        /// Target tag encoded in the image.
        found: String,
        /// Target tag the format requires (`fmir-text` or `fmir`).
        expected: &'static str,
    },

    /// The recorded toolchain string differs from the caller's expected string.
    /// This exact-match gate applies to images both with and without device data.
    ToolchainMismatch {
        /// Toolchain version recorded in the image.
        found: String,
        /// Toolchain version the loader expects.
        expected: String,
    },

    /// Stored content or packet identity differs from recomputation.
    /// Content covers decoded payload bytes; packet identity binds canonical metadata,
    /// the stored content digest, and any parent provenance. This is integrity checking,
    /// not authentication of the producer.
    ArtifactDigestMismatch {
        /// Backend the mismatched artifact declares.
        backend: String,
        /// The digest field at fault (`content_sha256` or `packet_sha256`).
        field: &'static str,
        /// Digest stored in the image.
        stored: String,
        /// Digest recomputed from the artifact.
        computed: String,
    },

    /// Artifact stage and parent provenance disagree.
    /// Compiler inputs must have no parent. Finalized artifacts must name a matching
    /// compiler-input sibling by packet digest, backend spelling, and target ID;
    /// missing, conflicting, or ambiguous sibling identities fail admission.
    CompilerInputProvenance {
        /// Backend of the offending artifact.
        backend: String,
        /// The provenance rule violated.
        detail: String,
    },

    /// A known-backend artifact requires a feature absent from the compatibility table.
    /// Unknown-backend artifacts receive duplicate checks but skip this allowlist.
    NonAdmittedTargetFeature {
        /// The unknown feature id.
        feature: String,
    },

    /// An artifact's target ID matches none of its backend's compatibility rows.
    /// The reported expected value names the first target in those rows.
    TargetIdMismatch {
        /// Backend of the offending artifact.
        backend: String,
        /// Target id the artifact declares.
        target: String,
        /// The compiled-in leaf's expected target id.
        expected: String,
    },

    /// An explicit known backend selection has no artifact with that backend spelling.
    /// Artifact presence is not proof of host support or executable readiness.
    AbsentArtifactForSelection {
        /// The selected backend id.
        selection: String,
    },

    /// Payload bytes and their explicit encoding declaration disagree.
    /// Text must be UTF-8 without a leading BOM; binary declarations must carry a
    /// nonempty tag, the exact decoded length, and canonical unpadded base64.
    ArtifactEncodingMismatch {
        /// Backend the mismatched artifact declares.
        backend: String,
        /// The payload-encoding rule violated.
        detail: String,
    },

    /// A backend is unavailable to the consumer reporting this error.
    ///
    /// Retained for caller diagnostic mappings. Current device-section admission does
    /// not emit it for unknown artifacts: those are preserved with structural/integrity
    /// checks. Explicit unknown selections use [`FmirImageError::NonAdmittedSelectedBackend`].
    NonAdmittedArtifactBackend {
        /// The unknown backend id.
        backend: String,
    },

    /// An artifact's `abi_version` differs from [`crate::schema::ARTIFACT_ABI_VERSION`].
    /// The artifact ABI gate is separate from outer and nested section versions.
    ArtifactAbiVersionMismatch {
        /// Backend of the offending artifact.
        backend: String,
        /// ABI/schema version the artifact declares.
        actual: u32,
        /// The accepted ABI version.
        accepted: u32,
    },

    /// Carried reflection uses a version other than [`crate::schema::ARTIFACT_REFLECTION_VERSION`].
    /// A self-consistent packet digest does not make an unsupported reflection layout
    /// acceptable; the reflection version is checked separately.
    ArtifactReflectionVersionMismatch {
        /// Backend of the offending artifact.
        backend: String,
        /// Reflection version the artifact declares.
        actual: u32,
        /// The accepted reflection version.
        expected: u32,
    },

    /// A known backend has no compatible format/stage row or requires an unrelated feature.
    /// The detail describes the incompatible combination in the supplied table.
    IncompatibleArtifactCombination {
        /// Backend of the offending artifact.
        backend: String,
        /// The violated combination, named.
        detail: String,
    },

    /// An artifact repeats a required feature string.
    /// Canonical sorting is not deduplication; admission refuses repeated set members.
    DuplicateRequiredFeature {
        /// The duplicated feature id.
        feature: String,
    },

    /// An artifact repeats a logical entrypoint identity, even if emitted symbols differ.
    /// Entrypoint uniqueness is per artifact, not global across backends.
    DuplicateEntrypoint {
        /// The duplicated entrypoint identity.
        entry: String,
    },

    /// The image explicitly selects an unknown backend.
    /// Unknown artifacts may be preserved, but an explicit unknown selection fails during
    /// section admission rather than being remapped or falling back automatically.
    NonAdmittedSelectedBackend {
        /// The selected backend id.
        backend: String,
    },

    /// The device-program section's version is unsupported.
    /// It is checked after schema deserialization but before device semantic validation,
    /// independently of the outer image version.
    DeviceProgramVersionMismatch {
        /// Version encoded in the device section.
        actual: u32,
        /// Version this loader accepts.
        expected: u32,
    },

    /// The separately versioned executor-plan section is unsupported.
    ExecutorPlanSectionVersionMismatch {
        /// Version encoded in the executor-plan section.
        actual: u32,
        /// Version this loader accepts.
        expected: u32,
    },

    /// Static executor selections have the wrong count/order or incomplete field shapes.
    /// This error does not imply that all executor facts were compared to kernel semantics.
    ExecutorPlanSectionInvalid {
        /// Focused fail-closed detail.
        detail: String,
    },

    /// Carried device-program facts fail wire validation.
    /// Examples include aliased identities, invalid generations, cyclic dependencies,
    /// illegal roots, or contradictory relation rows; detail names the failing rule.
    WireProgramInvalid {
        /// The focused rule violation.
        detail: String,
    },

    /// The distributed section's own version is unsupported.
    /// The gate precedes distributed semantic checks, not schema deserialization.
    DistributedSectionVersionMismatch {
        /// Version encoded in the distributed section.
        actual: u32,
        /// Version this loader accepts.
        expected: u32,
    },

    /// Distributed wire facts or the reconstructed logical plan fail validation.
    /// Placement must resolve against the device program and the delivered plan must pass
    /// its fail-before-launch checks. Detail identifies the failing fact.
    DistributedSectionInvalid {
        /// The focused rule violation.
        detail: String,
    },

    /// The delivered logical plan differs from deterministic program/placement derivation.
    /// Admission compares canonical plan bytes, not merely a self-declared hash.
    DistributedSectionEquivalenceMismatch {
        /// The focused stale/tampered diagnostic.
        detail: String,
    },

    /// The declared logical-plan hash differs from recomputation over the delivered plan.
    /// This check is additional to structural validation and canonical-byte equivalence.
    DistributedSectionHashMismatch {
        /// The hash stored in the section.
        expected: String,
        /// The hash recomputed from the delivered logical plan.
        recomputed: String,
    },

    /// The session section's own version is unsupported.
    /// The gate precedes session semantic checks, independently of other image versions.
    SessionSectionVersionMismatch {
        /// Version encoded in the session section.
        actual: u32,
        /// Version this loader accepts.
        expected: u32,
    },

    /// The carried session layout or schedule violates a session rule.
    /// Examples include zero KV dimensions, unsupported dtype, empty/repeated modes,
    /// unresolved/repeated slots, or cadence inconsistent with buffer lifetime or decode
    /// observation. Detail names the failing fact.
    SessionSectionInvalid {
        /// The focused rule violation.
        detail: String,
    },
}

// Keep structured facts available to diagnostic adapters; Display is only a
// readable explanation and does not assign diagnostic codes or source locations.
impl fmt::Display for FmirImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FunctionMetadataInvalid { detail } => {
                write!(f, "invalid device-function metadata: {detail}")
            }
            Self::Parse(detail) => write!(f, "{detail}"),
            Self::VersionMismatch { actual, expected } => {
                fmt_version_mismatch(f, *actual, *expected)
            }
            Self::TargetMismatch { found, expected } => fmt_target_mismatch(f, found, expected),
            Self::ToolchainMismatch { found, expected } => {
                fmt_toolchain_mismatch(f, found, expected)
            }
            Self::ArtifactDigestMismatch {
                backend,
                field,
                stored,
                computed,
            } => fmt_artifact_digest_mismatch(f, backend, field, stored, computed),
            Self::CompilerInputProvenance { backend, detail } => write!(
                f,
                "FMIR device artifact `{backend}` provenance rule violated: {detail}"
            ),
            Self::NonAdmittedTargetFeature { feature } => write!(
                f,
                "FMIR device artifact declares target feature `{feature}`, which is not known to the compiled-in leaves — representable and rejected honestly, never guessed (DDCP2-U3 typed target features)"
            ),
            Self::TargetIdMismatch {
                backend,
                target,
                expected,
            } => fmt_target_id_mismatch(f, backend, target, expected),
            Self::AbsentArtifactForSelection { selection } => fmt_absent_artifact(f, selection),
            Self::ArtifactEncodingMismatch { backend, detail } => {
                fmt_artifact_encoding_mismatch(f, backend, detail)
            }
            Self::NonAdmittedArtifactBackend { backend } => fmt_non_admitted_backend(f, backend),
            Self::ArtifactAbiVersionMismatch {
                backend,
                actual,
                accepted,
            } => fmt_artifact_abi_version_mismatch(f, backend, *actual, *accepted),
            Self::ArtifactReflectionVersionMismatch {
                backend,
                actual,
                expected,
            } => write!(
                f,
                "unsupported artifact reflection version {actual} for backend `{backend}`; expected {expected}"
            ),
            Self::IncompatibleArtifactCombination { backend, detail } => write!(
                f,
                "FMIR device artifact `{backend}` combination is incompatible: {detail} (DDCP3-U0 (d) backend/format/stage/feature combination validation)"
            ),
            Self::DuplicateRequiredFeature { feature } => {
                fmt_duplicate_required_feature(f, feature)
            }
            Self::DuplicateEntrypoint { entry } => fmt_duplicate_entrypoint(f, entry),
            Self::NonAdmittedSelectedBackend { backend } => write!(
                f,
                "FMIR device backend selection `{backend}` is unknown — selection resolution fails closed (DDCP3-U0 (f) preserve-until-selection; unknown backend artifacts are admitted at load and rejected at selection use)"
            ),
            Self::DeviceProgramVersionMismatch { actual, expected } => {
                fmt_device_program_version_mismatch(f, *actual, *expected)
            }
            Self::ExecutorPlanSectionVersionMismatch { actual, expected } => write!(
                f,
                "unsupported executor-plan section version {actual}; expected {expected}"
            ),
            Self::ExecutorPlanSectionInvalid { detail } => {
                write!(f, "invalid executor-plan section: {detail}")
            }
            Self::WireProgramInvalid { detail } => {
                write!(f, "invalid device program: {detail}")
            }
            Self::DistributedSectionVersionMismatch { actual, expected } => {
                fmt_distributed_section_version_mismatch(f, *actual, *expected)
            }
            Self::DistributedSectionInvalid { detail } => {
                write!(f, "invalid distributed section: {detail}")
            }
            Self::DistributedSectionEquivalenceMismatch { detail } => {
                write!(f, "distributed plan mismatch: {detail}")
            }
            Self::DistributedSectionHashMismatch {
                expected,
                recomputed,
            } => fmt_distributed_hash_mismatch(f, expected, recomputed),
            Self::SessionSectionVersionMismatch { actual, expected } => {
                fmt_session_section_version_mismatch(f, *actual, *expected)
            }
            Self::SessionSectionInvalid { detail } => {
                write!(f, "invalid session section: {detail}")
            }
        }
    }
}

fn fmt_version_mismatch(f: &mut fmt::Formatter<'_>, actual: u32, expected: u32) -> fmt::Result {
    write!(
        f,
        "unsupported FMIR image version {actual}; expected {expected}"
    )
}

fn fmt_target_mismatch(f: &mut fmt::Formatter<'_>, found: &str, expected: &str) -> fmt::Result {
    write!(
        f,
        "FMIR image target must be `{expected}` (found `{found}`)"
    )
}

fn fmt_toolchain_mismatch(f: &mut fmt::Formatter<'_>, found: &str, expected: &str) -> fmt::Result {
    write!(
        f,
        "unsupported FMIR image toolchain {found}; expected {expected}"
    )
}

fn fmt_artifact_digest_mismatch(
    f: &mut fmt::Formatter<'_>,
    backend: &str,
    field: &str,
    stored: &str,
    computed: &str,
) -> fmt::Result {
    write!(
        f,
        "FMIR device artifact `{backend}` {field} mismatch (stored {stored}, recomputed {computed}) — digests cover decoded bytes, never the transport spelling (contract §IdentityDomains rule 5)"
    )
}

fn fmt_target_id_mismatch(
    f: &mut fmt::Formatter<'_>,
    backend: &str,
    target: &str,
    expected: &str,
) -> fmt::Result {
    write!(
        f,
        "FMIR device artifact `{backend}` declares target id `{target}`, but the compiled-in leaf's target is `{expected}` — exhaustive compiled-in validation fails closed"
    )
}

fn fmt_absent_artifact(f: &mut fmt::Formatter<'_>, selection: &str) -> fmt::Result {
    write!(
        f,
        "FMIR device backend selection `{selection}` has no artifact of that backend — a missing artifact fails closed (DDCP2-U3 selection validation)"
    )
}

fn fmt_artifact_encoding_mismatch(
    f: &mut fmt::Formatter<'_>,
    backend: &str,
    detail: &str,
) -> fmt::Result {
    write!(
        f,
        "FMIR device artifact `{backend}` payload-encoding mismatch: {detail} (contract §Payload encoding)"
    )
}

fn fmt_non_admitted_backend(f: &mut fmt::Formatter<'_>, backend: &str) -> fmt::Result {
    write!(
        f,
        "FMIR device artifact backend `{backend}` is not a compiled-in leaf — representable on the packet and preserved-until-selection (DDCP3-U0 (f)); selection use fails closed with `NonAdmittedSelectedBackend`, never silently dropped, remapped, or fallback-laned (contract §Unknown future backends)"
    )
}

fn fmt_artifact_abi_version_mismatch(
    f: &mut fmt::Formatter<'_>,
    backend: &str,
    actual: u32,
    accepted: u32,
) -> fmt::Result {
    write!(
        f,
        "FMIR device artifact `{backend}` declares ABI version {actual}; the accepted version is {accepted} — exact-match clean break (DDCP3-U0 (c), riding `HOST_CALL_ABI_VERSION == DEVICE_RUN_PLAN_VERSION`)"
    )
}

fn fmt_duplicate_required_feature(f: &mut fmt::Formatter<'_>, feature: &str) -> fmt::Result {
    write!(
        f,
        "FMIR device artifact declares target feature `{feature}` more than once — duplicate required features fail admission (DDCP3-U0 (b) canonical set identity)"
    )
}

fn fmt_duplicate_entrypoint(f: &mut fmt::Formatter<'_>, entry: &str) -> fmt::Result {
    write!(
        f,
        "FMIR device artifact declares entrypoint `{entry}` more than once — duplicate entrypoint identities fail admission (DDCP3-U0 (b))"
    )
}

fn fmt_device_program_version_mismatch(
    f: &mut fmt::Formatter<'_>,
    actual: u32,
    expected: u32,
) -> fmt::Result {
    write!(
        f,
        "incompatible device-program wire version {actual}; this loader accepts wire version {expected} — the serialized device program was produced by a different (incompatible) radix wire revision"
    )
}

fn fmt_distributed_section_version_mismatch(
    f: &mut fmt::Formatter<'_>,
    actual: u32,
    expected: u32,
) -> fmt::Result {
    write!(
        f,
        "unsupported distributed-section version {actual}; expected {expected}"
    )
}

fn fmt_distributed_hash_mismatch(
    f: &mut fmt::Formatter<'_>,
    expected: &str,
    recomputed: &str,
) -> fmt::Result {
    write!(
        f,
        "distributed-section logical-plan hash {expected} does not match the delivered plan (recomputed {recomputed})"
    )
}

fn fmt_session_section_version_mismatch(
    f: &mut fmt::Formatter<'_>,
    actual: u32,
    expected: u32,
) -> fmt::Result {
    write!(
        f,
        "unsupported session-section version {actual}; expected {expected}"
    )
}
