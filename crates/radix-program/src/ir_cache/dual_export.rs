//! Explicit out-of-place dual-document export and stripping from compatible neutral cached HIR.
//!
//! Builds on the reversible projection primitives in [`super::projection`] and the package-unit
//! safety boundary in [`super::unit_reconstruct`]. Ordinary builds never rewrite authored source
//! files; callers invoke [`project_dual_document`] / [`export_dual_document_to_path`] explicitly
//! to emit a separate dual `.fab` document and [`strip_dual_document`] /
//! [`strip_dual_document_to_path`] to recover the byte-for-byte original bytes using retained
//! [`ReversalMetadata`].
//!
//! Every rejection fails closed before touching disk:
//!
//! - **Tier and route boundary:** Only [`ArtifactTier::Hir`] with neutral, eager, un-widened,
//!   [`ProviderCarriageMode::IncludeCarried`] carriage is supported here. [`ArtifactTier::Iface`]
//!   has no public `.fab` section marker; `air`, `mir`, `kir`, and `lir` dual exports remain
//!   explicitly unsupported on this route; in-place rewriting is always refused.
//! - **Widened, non-neutral, and wrong-carriage rejection:** Rejects `host_float_widen = true`,
//!   non-eager `init_mode`, `OmitCarried` / `NotApplicable` reduced package entries, failed or
//!   missing carried provider snapshots, and artifacts whose `portable_policy` does not match
//!   [`portable_hir_neutral_policy`] for the active session, document, and request.
//! - **Freshness and payload integrity:** Verifies optional [`PayloadDigest`] and section-marker
//!   `sha256:` payload digests, decodes via standalone [`radix_hir_fhir::decode_sexp`] and
//!   [`load_hir_sexp`] (never package-scoped relaxation), checks implicit console agreement and
//!   direct-import provability via [`portable_hir_imported_interface_digests`], recomputes the
//!   dual freshness stamp over the effective post-splice body via
//!   [`portable_hir_freshness_stamp`], and rejects stale cached stamps.
//! - **Signature safety:** Signed documents are refused by default under
//!   [`SignedInputPolicy::Refuse`] and signature carryover is unconditionally forbidden; an
//!   explicit [`SignedInputPolicy::AllowUnsignedOutOfPlaceCopy`] emits an unsigned separate copy
//!   while retaining the removed trailer bytes for exact restoration.
//! - **Atomic out-of-place writes:** File exports refuse any output path equal to or resolving to
//!   the authored source file (including symlinks and Unix hard links) and write via a staging
//!   temp file with `sync_all` + `rename` so failed exports leave no partial output on disk.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use radix_hir_fhir::{ProviderCarriageEntryWire, decode_sexp};
use radix_module::driver::{
    AnalyzeRequest, CarriedProviderUnit, ProviderUnitView, Session, SexpIrKind, SplitFrontmatter,
    peel_raw_source, portable_hir_freshness_stamp, portable_hir_imported_interface_digests,
    portable_hir_neutral_policy, portable_hir_payload_digest, split_frontmatter,
};
use radix_module::hir::artifact::load_hir_sexp;
use radix_module::hir::{HirItemKind, HirModule};
use radix_module::lexer::Interner;
use radix_module::semantic::Resolver;
use radix_module::semantic::deprecated_io::CONSOLE;

use super::digest::{PayloadDigest, Sha256Hex};
use super::identity::{ArtifactTier, HirInitMode, ProviderCarriageMode, TierPolicy, TierProfile};
use super::projection::{
    BareMarkerPolicy, CachedIrSectionSpec, CachedSectionDigest, LineEndingStyle,
    OriginalBytesRetention, ProjectionOutputMode, ProjectionRefusalReason, ReversalMetadata,
    SignedInputPolicy, SourceProjectionPlan, inspect_signature_trailer, merge_cached_sections,
    strip_cached_sections,
};

/// Schema version of the dual-document export contract.
pub const DUAL_EXPORT_SCHEMA_VERSION: u32 = 1;

const WASM_BINARY_MAGIC: &[u8] = b"\0asm";
const UTF8_BOM: &str = "\u{FEFF}";
const MAX_TEMP_ATTEMPTS: u32 = 64;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Explicit support verdict for one `(tier, command_route)` entry in
/// [`dual_export_support_matrix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualExportRouteStatus {
    /// Route is supported under neutral standalone HIR out-of-place invariants.
    Supported,
    /// Route is explicitly unsupported and must fail closed.
    Unsupported {
        /// Human-readable reason the route is not supported.
        reason: &'static str,
    },
}

/// Support report entry naming one tier and command route explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualExportTierReport {
    /// Artifact tier described by this entry (or `None` for placement-level routes like in-place).
    pub tier: Option<ArtifactTier>,
    /// Command or operation route name.
    pub command_route: &'static str,
    /// Explicit supported/unsupported status.
    pub status: DualExportRouteStatus,
}

/// Return the explicit support matrix by tier and command route for J2 dual export/strip.
#[must_use]
pub fn dual_export_support_matrix() -> Vec<DualExportTierReport> {
    vec![
        DualExportTierReport {
            tier: Some(ArtifactTier::Hir),
            command_route: "dual_export_out_of_place",
            status: DualExportRouteStatus::Supported,
        },
        DualExportTierReport {
            tier: Some(ArtifactTier::Hir),
            command_route: "dual_strip_out_of_place",
            status: DualExportRouteStatus::Supported,
        },
        DualExportTierReport {
            tier: Some(ArtifactTier::Iface),
            command_route: "dual_export_out_of_place",
            status: DualExportRouteStatus::Unsupported {
                reason: "internal local-store tier `iface` has no public `.fab` section marker",
            },
        },
        DualExportTierReport {
            tier: Some(ArtifactTier::Air),
            command_route: "dual_export_out_of_place",
            status: DualExportRouteStatus::Unsupported {
                reason: "dual export supports neutral standalone HIR only",
            },
        },
        DualExportTierReport {
            tier: Some(ArtifactTier::Mir),
            command_route: "dual_export_out_of_place",
            status: DualExportRouteStatus::Unsupported {
                reason: "dual export supports neutral standalone HIR only",
            },
        },
        DualExportTierReport {
            tier: Some(ArtifactTier::Kir),
            command_route: "dual_export_out_of_place",
            status: DualExportRouteStatus::Unsupported {
                reason: "dual export supports neutral standalone HIR only",
            },
        },
        DualExportTierReport {
            tier: Some(ArtifactTier::Lir),
            command_route: "dual_export_out_of_place",
            status: DualExportRouteStatus::Unsupported {
                reason: "dual export supports neutral standalone HIR only",
            },
        },
        DualExportTierReport {
            tier: Some(ArtifactTier::Hir),
            command_route: "dual_export_omitted_provider_reduced",
            status: DualExportRouteStatus::Unsupported {
                reason: "omitted-provider reduced package HIR lacks complete neutral carriage",
            },
        },
        DualExportTierReport {
            tier: None,
            command_route: "dual_export_in_place",
            status: DualExportRouteStatus::Unsupported {
                reason: "ordinary builds and dual export never rewrite authored source files in place",
            },
        },
    ]
}

/// Form of cached HIR payload supplied to [`project_dual_document`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachedHirPayload<'a> {
    /// Complete IR-only `.fab` document containing a `+++ sexp hir [sha256:...]` section and no
    /// authored program or test section.
    IrOnlyDocument(&'a [u8]),
    /// Raw canonical S-expression text already extracted from a cached HIR blob.
    RawHirSexp(&'a str),
}

/// One cached HIR candidate evaluated for neutral out-of-place dual-document projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachedHirCandidate<'a> {
    /// Store tier profile describing how this cached entry was materialized.
    pub profile: &'a TierProfile,
    /// Cached HIR payload bytes or raw S-expression text.
    pub payload: CachedHirPayload<'a>,
    /// Optional content digest expected over the raw supplied payload bytes.
    pub expected_payload_digest: Option<&'a PayloadDigest>,
    /// Optional freshness stamp recorded alongside this cache entry; rejected if stale against the
    /// effective post-splice authored body and current direct imports.
    pub recorded_freshness_stamp: Option<&'a Sha256Hex>,
}

/// Explicit projection options controlling retention, signed-input handling, bare headers, and
/// replacement behavior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualExportOptions {
    /// How much original-byte state to retain in [`ReversalMetadata`].
    pub retention: OriginalBytesRetention,
    /// Output placement mode (defaults to [`ProjectionOutputMode::OutOfPlace`];
    /// [`ProjectionOutputMode::InPlace`] is always refused).
    pub output_mode: ProjectionOutputMode,
    /// Signed input policy (defaults to [`SignedInputPolicy::Refuse`]).
    pub signed_input_policy: SignedInputPolicy,
    /// Legacy bare `+++` header handling (defaults to [`BareMarkerPolicy::PreserveVerbatim`]).
    pub bare_marker_policy: BareMarkerPolicy,
    /// Whether an existing `+++ sexp hir` section may be replaced when original bytes are retained.
    pub allow_replace_existing: bool,
    /// Refuse any export whose exact original bytes cannot be recovered via [`strip_dual_document`].
    pub require_exact_inverse: bool,
    /// Forbidden carryover flag; setting `true` unconditionally fails closed with
    /// [`ProjectionRefusalReason::SignatureCarryoverForbidden`].
    pub carry_existing_signature: bool,
}

impl DualExportOptions {
    /// Safe default options: out-of-place, refuse signed inputs, preserve bare headers verbatim,
    /// retain replaced section and boundary bytes, require exact inversion, disallow replacement.
    #[must_use]
    pub const fn out_of_place_default() -> Self {
        Self {
            retention: OriginalBytesRetention::ReplacedAndBoundary,
            output_mode: ProjectionOutputMode::OutOfPlace,
            signed_input_policy: SignedInputPolicy::Refuse,
            bare_marker_policy: BareMarkerPolicy::PreserveVerbatim,
            allow_replace_existing: false,
            require_exact_inverse: true,
            carry_existing_signature: false,
        }
    }

    fn to_projection_plan(&self) -> SourceProjectionPlan {
        SourceProjectionPlan {
            boundary: super::projection::DualExportBoundary::DualWithAuthoredSource,
            retention: self.retention,
            output_mode: self.output_mode,
            signed_input_policy: self.signed_input_policy,
            bare_marker_policy: self.bare_marker_policy,
            allow_replace_existing: self.allow_replace_existing,
            require_exact_inverse: self.require_exact_inverse,
        }
    }
}

impl Default for DualExportOptions {
    fn default() -> Self {
        Self::out_of_place_default()
    }
}

/// Complete input request for [`project_dual_document`].
pub struct DualExportRequest<'a> {
    /// Active compilation session (must satisfy [`portable_hir_neutral_policy`]).
    pub session: &'a Session,
    /// Current per-unit analysis request carrying resolved direct import interfaces.
    pub analyze_request: &'a AnalyzeRequest,
    /// Display or relative source name used during peeling and validation.
    pub source_name: &'a str,
    /// Exact raw bytes of the authored `.fab` source document.
    pub authored_bytes: &'a [u8],
    /// Cached HIR candidate selected for dual projection.
    pub candidate: CachedHirCandidate<'a>,
    /// Explicit projection policy options.
    pub options: DualExportOptions,
}

/// Verified output of a successful out-of-place dual-document projection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualExportOutput {
    /// Out-of-place merged dual `.fab` document bytes.
    pub merged_bytes: Vec<u8>,
    /// Freshness stamp written onto `+++ sexp hir sha256:<stamp>`, computed over the effective
    /// post-splice authored body and current direct imported interface digests.
    pub freshness_stamp: Sha256Hex,
    /// Verified neutral producer policy string matching the active session and reader pack.
    pub portable_policy: String,
    /// Reversal metadata required to recover the exact original authored bytes via
    /// [`strip_dual_document`].
    pub reversal: ReversalMetadata,
    /// True only when an explicit [`SignedInputPolicy::AllowUnsignedOutOfPlaceCopy`] request
    /// dropped an existing signature trailer from the emitted out-of-place copy.
    pub stripped_signatures_from_copy: bool,
}

/// Typed fail-closed refusal returned by dual-document export and strip operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DualExportRefusal {
    /// Underlying J1 reversible projection or signature/framing guard refused the request.
    Projection(ProjectionRefusalReason),
    /// Requested tier is not supported for dual-document export.
    UnsupportedTier {
        /// Unsupported artifact tier.
        tier: ArtifactTier,
        /// Explanation of why this tier is refused.
        reason: &'static str,
    },
    /// Cached HIR entry was widened for an external emitter (`host_float_widen = true`).
    WidenedHirRefused {
        /// Human-readable refusal detail.
        detail: String,
    },
    /// Cached HIR entry, session, frontmatter, or request did not satisfy the neutral policy.
    NonNeutralPolicy {
        /// Human-readable refusal detail.
        detail: String,
    },
    /// Cached HIR entry did not carry complete standalone neutral provider snapshots.
    WrongProviderCarriage {
        /// Expected carriage mode ([`ProviderCarriageMode::IncludeCarried`]).
        expected: ProviderCarriageMode,
        /// Observed carriage mode on the candidate profile.
        found: ProviderCarriageMode,
        /// Human-readable refusal detail.
        detail: String,
    },
    /// Carried provider map was missing a required direct import or contained a failed snapshot.
    MissingOrFailedProvider {
        /// Import path spelling (or implicit `norma:console`).
        import_path: String,
        /// Explanation of the missing or failed provider entry.
        detail: String,
    },
    /// Cached HIR document or S-expression payload could not be decoded or validated standalone.
    InvalidCachedHirPayload {
        /// Human-readable decode/validation error.
        detail: String,
    },
    /// Supplied payload bytes disagreed with `candidate.expected_payload_digest`.
    CachedPayloadDigestMismatch {
        /// Expected digest supplied by the caller.
        expected: PayloadDigest,
        /// Recomputed digest over the supplied bytes.
        actual: PayloadDigest,
    },
    /// IR-only `+++ sexp hir sha256:<hex>` marker digest disagreed with the extracted section text.
    SectionPayloadDigestMismatch {
        /// Digest declared on the IR-only marker.
        expected: String,
        /// Digest recomputed from the section content.
        actual: String,
    },
    /// Current imports cannot be proven under the portable freshness-stamp contract.
    UnprovableImports {
        /// Human-readable reason freshness could not be proved.
        detail: String,
    },
    /// Cached implicit console usage disagreed with the current import contract.
    ConsoleContractMismatch {
        /// Whether the cached HIR recorded deprecated console usage.
        cached_uses_console: bool,
        /// Whether the current import contract carries `norma:console`.
        current_has_console: bool,
    },
    /// Recorded cache freshness stamp disagreed with the recomputed post-splice freshness stamp.
    StaleCacheEntry {
        /// Freshness stamp recorded with the cache entry.
        stored: Sha256Hex,
        /// Freshness stamp recomputed from the effective post-splice body and current imports.
        expected: Sha256Hex,
    },
    /// Post-splice authored body parsed back from the merged document did not match the body used
    /// to compute the freshness stamp.
    PostSpliceBodyMismatch {
        /// Human-readable mismatch explanation.
        detail: String,
    },
    /// Refused to write output because it equals or resolves to the authored source file path.
    OutputPathMatchesSource {
        /// Authored source path.
        source_path: PathBuf,
        /// Conflicting output path.
        output_path: PathBuf,
    },
    /// Output path was empty or invalid.
    InvalidOutputPath {
        /// Rejected path value.
        path: PathBuf,
        /// Explanation of why the path is invalid.
        detail: &'static str,
    },
    /// Filesystem I/O failure while reading source or writing output atomically.
    Io {
        /// Path associated with the failed operation.
        path: PathBuf,
        /// Short operation label.
        operation: &'static str,
        /// Underlying OS error description.
        detail: String,
    },
}

impl fmt::Display for DualExportRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Projection(reason) => write!(f, "{reason}"),
            Self::UnsupportedTier { tier, reason } => {
                write!(
                    f,
                    "unsupported dual-export tier `{}`: {reason}",
                    tier.as_str()
                )
            }
            Self::WidenedHirRefused { detail } => {
                write!(f, "widened HIR refused for dual export: {detail}")
            }
            Self::NonNeutralPolicy { detail } => {
                write!(f, "non-neutral policy refused for dual export: {detail}")
            }
            Self::WrongProviderCarriage {
                expected,
                found,
                detail,
            } => write!(
                f,
                "wrong provider carriage for dual export (expected {expected:?}, found {found:?}): {detail}"
            ),
            Self::MissingOrFailedProvider {
                import_path,
                detail,
            } => write!(
                f,
                "missing or failed carried provider `{import_path}`: {detail}"
            ),
            Self::InvalidCachedHirPayload { detail } => {
                write!(f, "invalid cached HIR payload: {detail}")
            }
            Self::CachedPayloadDigestMismatch { expected, actual } => write!(
                f,
                "cached payload digest mismatch: expected `{}`, found `{}`",
                expected.sha256, actual.sha256
            ),
            Self::SectionPayloadDigestMismatch { expected, actual } => write!(
                f,
                "IR-only HIR section digest mismatch: expected `{expected}`, found `{actual}`"
            ),
            Self::UnprovableImports { detail } => {
                write!(f, "unprovable imports for dual freshness stamp: {detail}")
            }
            Self::ConsoleContractMismatch {
                cached_uses_console,
                current_has_console,
            } => write!(
                f,
                "implicit console contract mismatch (cached={cached_uses_console}, current={current_has_console})"
            ),
            Self::StaleCacheEntry { stored, expected } => write!(
                f,
                "stale cached HIR entry: stored stamp `sha256:{stored}`, expected `sha256:{expected}`"
            ),
            Self::PostSpliceBodyMismatch { detail } => {
                write!(f, "post-splice authored body mismatch: {detail}")
            }
            Self::OutputPathMatchesSource {
                source_path,
                output_path,
            } => write!(
                f,
                "refused out-of-place export: output path `{}` resolves to source path `{}`",
                output_path.display(),
                source_path.display()
            ),
            Self::InvalidOutputPath { path, detail } => {
                write!(f, "invalid output path `{}`: {detail}", path.display())
            }
            Self::Io {
                path,
                operation,
                detail,
            } => write!(
                f,
                "I/O failure during {operation} on `{}`: {detail}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for DualExportRefusal {}

impl From<ProjectionRefusalReason> for DualExportRefusal {
    fn from(value: ProjectionRefusalReason) -> Self {
        Self::Projection(value)
    }
}

/// Pure out-of-place projection from authored `.fab` bytes and a compatible neutral cached HIR
/// candidate into a freshness-stamped dual `.fab` document plus [`ReversalMetadata`].
///
/// Reuses Faber's section scanner and [`merge_cached_sections`] framing rules, computes the dual
/// freshness stamp from the effective post-splice body and current direct imported interfaces, and
/// verifies that the post-splice body matches the stamped body verbatim.
///
/// # Errors
///
/// Returns a typed [`DualExportRefusal`] when the tier/profile/carriage/policy is incompatible,
/// the input is signed (unless explicitly opted into an unsigned out-of-place copy), carryover is
/// requested, the cached HIR payload fails standalone validation or provider completeness, imports
/// are unprovable, the cached stamp is stale, or exact reversal bytes are unavailable.
pub fn project_dual_document(
    request: &DualExportRequest<'_>,
) -> Result<DualExportOutput, DualExportRefusal> {
    if request.options.output_mode == ProjectionOutputMode::InPlace {
        return Err(DualExportRefusal::Projection(
            ProjectionRefusalReason::InPlaceMutationRefused {
                detail: "dual-document export only supports out-of-place projection".to_owned(),
            },
        ));
    }
    if request.options.carry_existing_signature {
        return Err(DualExportRefusal::Projection(
            ProjectionRefusalReason::SignatureCarryoverForbidden,
        ));
    }

    validate_candidate_profile(request.candidate.profile)?;

    let source_text = validate_utf8_no_bom(request.authored_bytes)?;
    let trailer = inspect_signature_trailer(source_text)?;
    let unsigned_source = match &trailer {
        Some(info) => &source_text[..info.unsigned_prefix_range.end],
        None => source_text,
    };

    let peeled = peel_raw_source(request.source_name, unsigned_source).map_err(|error| {
        DualExportRefusal::Projection(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
            detail: error.to_string(),
            line: None,
        })
    })?;
    if !peeled.has_program {
        return Err(DualExportRefusal::Projection(
            ProjectionRefusalReason::BoundaryMismatch {
                expected: super::projection::DualExportBoundary::DualWithAuthoredSource,
                found: super::projection::DualExportBoundary::IrOnlyDocument,
            },
        ));
    }

    let expected_policy = portable_hir_neutral_policy(
        request.session,
        &peeled,
        request.analyze_request,
    )
    .ok_or_else(|| DualExportRefusal::NonNeutralPolicy {
        detail:
            "active session, document frontmatter, or request violates neutral dual-cache policy"
                .to_owned(),
    })?;

    let sexp_content = extract_and_verify_candidate_sexp(request.source_name, &request.candidate)?;
    let artifact =
        decode_sexp(sexp_content).map_err(|error| DualExportRefusal::InvalidCachedHirPayload {
            detail: error.to_string(),
        })?;

    if artifact.portable_policy.is_empty() {
        return Err(DualExportRefusal::NonNeutralPolicy {
            detail: "cached HIR artifact carries no neutral producer policy attestation".to_owned(),
        });
    }
    if artifact.portable_policy != expected_policy {
        return Err(DualExportRefusal::NonNeutralPolicy {
            detail: format!(
                "cached HIR producer policy `{}` does not match expected `{expected_policy}`",
                artifact.portable_policy
            ),
        });
    }

    check_raw_provider_failures(&artifact.provider_units)?;

    let loaded = load_hir_sexp(sexp_content).map_err(|error| {
        DualExportRefusal::InvalidCachedHirPayload {
            detail: error.to_string(),
        }
    })?;

    check_loaded_provider_completeness(
        &loaded.hir,
        &loaded.interner,
        &loaded.resolver,
        &loaded.provider_units,
    )?;

    let cached_uses_console = loaded
        .resolver
        .deprecated_io_console(&loaded.interner)
        .is_some();
    let current_has_console = request
        .analyze_request
        .contract
        .file_interfaces
        .contains_key(CONSOLE);
    if cached_uses_console != current_has_console {
        return Err(DualExportRefusal::ConsoleContractMismatch {
            cached_uses_console,
            current_has_console,
        });
    }

    let import_digests = portable_hir_imported_interface_digests(
        &loaded.hir,
        &loaded.interner,
        &request.analyze_request.contract,
    )
    .ok_or_else(|| DualExportRefusal::UnprovableImports {
        detail: "cannot compute direct imported interface digests for the current import contract"
            .to_owned(),
    })?;

    let split = split_frontmatter(unsigned_source).map_err(|error| {
        DualExportRefusal::Projection(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
            detail: error.to_string(),
            line: error.line(),
        })
    })?;
    let effective_body = compute_effective_body(unsigned_source, &split);
    let stamp_hex = portable_hir_freshness_stamp(&effective_body, &import_digests);
    let freshness_stamp =
        Sha256Hex::parse("dual_export.freshness_stamp", &stamp_hex).map_err(|error| {
            DualExportRefusal::InvalidCachedHirPayload {
                detail: error.to_string(),
            }
        })?;

    if let Some(stored) = request.candidate.recorded_freshness_stamp
        && stored != &freshness_stamp
    {
        return Err(DualExportRefusal::StaleCacheEntry {
            stored: stored.clone(),
            expected: freshness_stamp,
        });
    }

    let section_spec = CachedIrSectionSpec::new(
        ArtifactTier::Hir,
        CachedSectionDigest::DualFreshness {
            stamp: freshness_stamp.clone(),
        },
        sexp_content.to_owned(),
    );
    let plan = request.options.to_projection_plan();
    let projected = merge_cached_sections(request.authored_bytes, &[section_spec], &plan)?;

    let merged_str = validate_utf8_no_bom(&projected.merged_bytes)?;
    let merged_split = split_frontmatter(merged_str).map_err(|error| {
        DualExportRefusal::Projection(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
            detail: error.to_string(),
            line: error.line(),
        })
    })?;
    if merged_split.body != effective_body {
        return Err(DualExportRefusal::PostSpliceBodyMismatch {
            detail: "post-splice authored body differs from the body used to compute the freshness stamp"
                .to_owned(),
        });
    }

    Ok(DualExportOutput {
        merged_bytes: projected.merged_bytes,
        freshness_stamp,
        portable_policy: expected_policy,
        reversal: projected.reversal,
        stripped_signatures_from_copy: projected.stripped_signatures_from_copy,
    })
}

/// Recover the exact byte-for-byte original authored bytes from a dual `.fab` document using
/// retained [`ReversalMetadata`], delegating to [`strip_cached_sections`].
///
/// # Errors
///
/// Returns [`DualExportRefusal::Projection`] if exact recovery cannot be proven (missing reversal
/// metadata, signed document, tampered merged bytes, or unsupported schema version).
pub fn strip_dual_document(
    merged_bytes: &[u8],
    reversal: Option<&ReversalMetadata>,
) -> Result<Vec<u8>, DualExportRefusal> {
    strip_cached_sections(merged_bytes, reversal).map_err(DualExportRefusal::from)
}

/// Export a dual `.fab` document strictly out of place from `source_path` to `output_path`.
///
/// Fails closed without creating or modifying `output_path` whenever `output_path` equals or
/// resolves to `source_path` or when projection validation fails. Writes via an atomic temp file
/// + `sync_all` + `rename` inside `output_path`'s parent directory, never touching `source_path`.
///
/// # Errors
///
/// Returns [`DualExportRefusal`] on path aliasing, I/O errors, or any projection refusal.
pub fn export_dual_document_to_path(
    source_path: &Path,
    output_path: &Path,
    session: &Session,
    analyze_request: &AnalyzeRequest,
    candidate: CachedHirCandidate<'_>,
    options: DualExportOptions,
) -> Result<DualExportOutput, DualExportRefusal> {
    ensure_distinct_paths(source_path, output_path)?;
    refuse_signed_destination(output_path)?;
    let authored_bytes = fs::read(source_path).map_err(|error| DualExportRefusal::Io {
        path: source_path.to_path_buf(),
        operation: "read source document",
        detail: error.to_string(),
    })?;
    let source_name = source_path.to_string_lossy();
    let request = DualExportRequest {
        session,
        analyze_request,
        source_name: &source_name,
        authored_bytes: &authored_bytes,
        candidate,
        options,
    };
    let output = project_dual_document(&request)?;
    write_bytes_atomic(output_path, &output.merged_bytes)?;
    Ok(output)
}

/// Strip cached IR sections out of place from `dual_path` to `output_path` using retained
/// [`ReversalMetadata`].
///
/// Refuses when `output_path` equals or resolves to `dual_path` and leaves no partial output on
/// failure. Never modifies `dual_path`.
///
/// # Errors
///
/// Returns [`DualExportRefusal`] on path aliasing, I/O errors, or exact-inverse refusal.
pub fn strip_dual_document_to_path(
    dual_path: &Path,
    output_path: &Path,
    reversal: Option<&ReversalMetadata>,
) -> Result<Vec<u8>, DualExportRefusal> {
    ensure_distinct_paths(dual_path, output_path)?;
    refuse_signed_destination(output_path)?;
    let merged_bytes = fs::read(dual_path).map_err(|error| DualExportRefusal::Io {
        path: dual_path.to_path_buf(),
        operation: "read dual document",
        detail: error.to_string(),
    })?;
    let restored = strip_dual_document(&merged_bytes, reversal)?;
    write_bytes_atomic(output_path, &restored)?;
    Ok(restored)
}

fn validate_candidate_profile(profile: &TierProfile) -> Result<(), DualExportRefusal> {
    if let Err(error) = profile.validate() {
        return Err(DualExportRefusal::NonNeutralPolicy {
            detail: error.to_string(),
        });
    }
    let tier = profile.tier();
    if tier != ArtifactTier::Hir {
        let reason = if tier == ArtifactTier::Iface {
            "internal local-store tier `iface` has no public `.fab` section marker"
        } else {
            "dual export supports neutral standalone HIR only"
        };
        return Err(DualExportRefusal::UnsupportedTier { tier, reason });
    }
    let TierPolicy::Hir {
        host_float_widen,
        init_mode,
    } = profile.policy
    else {
        return Err(DualExportRefusal::UnsupportedTier {
            tier,
            reason: "tier profile policy does not match HIR",
        });
    };
    if host_float_widen {
        return Err(DualExportRefusal::WidenedHirRefused {
            detail: "cached HIR was widened for an external emitter (`host_float_widen = true`)"
                .to_owned(),
        });
    }
    if init_mode != HirInitMode::Eager {
        return Err(DualExportRefusal::NonNeutralPolicy {
            detail: format!("expected eager HIR init mode, found `{init_mode:?}`"),
        });
    }
    if profile.provider_carriage != ProviderCarriageMode::IncludeCarried {
        return Err(DualExportRefusal::WrongProviderCarriage {
            expected: ProviderCarriageMode::IncludeCarried,
            found: profile.provider_carriage,
            detail: "dual export requires complete standalone neutral provider carriage".to_owned(),
        });
    }
    Ok(())
}

fn extract_and_verify_candidate_sexp<'a>(
    source_name: &str,
    candidate: &CachedHirCandidate<'a>,
) -> Result<&'a str, DualExportRefusal> {
    match candidate.payload {
        CachedHirPayload::IrOnlyDocument(bytes) => {
            if bytes.starts_with(WASM_BINARY_MAGIC) {
                return Err(DualExportRefusal::InvalidCachedHirPayload {
                    detail: "WebAssembly binary payload is not valid cached HIR".to_owned(),
                });
            }
            if let Some(expected) = candidate.expected_payload_digest {
                let actual = PayloadDigest::compute(bytes, expected.encoding);
                if actual != *expected {
                    return Err(DualExportRefusal::CachedPayloadDigestMismatch {
                        expected: expected.clone(),
                        actual,
                    });
                }
            }
            let text = validate_utf8_no_bom(bytes)?;
            let peeled = peel_raw_source(source_name, text).map_err(|error| {
                DualExportRefusal::InvalidCachedHirPayload {
                    detail: error.to_string(),
                }
            })?;
            if peeled.has_program || peeled.test.is_some() {
                return Err(DualExportRefusal::InvalidCachedHirPayload {
                    detail: "expected an IR-only cached HIR document without authored source"
                        .to_owned(),
                });
            }
            let Some(section) = peeled
                .ir_sections()
                .into_iter()
                .find(|sec| sec.kind == SexpIrKind::Hir)
            else {
                return Err(DualExportRefusal::InvalidCachedHirPayload {
                    detail: "cached HIR document is missing a `+++ sexp hir` section".to_owned(),
                });
            };
            if let Some(expected) = section.digest {
                let actual = portable_hir_payload_digest(section.content);
                if actual != expected {
                    return Err(DualExportRefusal::SectionPayloadDigestMismatch {
                        expected: expected.to_owned(),
                        actual,
                    });
                }
            }
            Ok(section.content)
        }
        CachedHirPayload::RawHirSexp(text) => {
            if text.as_bytes().starts_with(WASM_BINARY_MAGIC) {
                return Err(DualExportRefusal::InvalidCachedHirPayload {
                    detail: "WebAssembly binary payload is not valid cached HIR".to_owned(),
                });
            }
            if let Some(expected) = candidate.expected_payload_digest {
                let actual = PayloadDigest::compute(text.as_bytes(), expected.encoding);
                if actual != *expected {
                    return Err(DualExportRefusal::CachedPayloadDigestMismatch {
                        expected: expected.clone(),
                        actual,
                    });
                }
            }
            Ok(text)
        }
    }
}

fn check_raw_provider_failures(
    providers: &std::collections::BTreeMap<String, ProviderCarriageEntryWire>,
) -> Result<(), DualExportRefusal> {
    for (import_path, entry) in providers {
        match entry {
            ProviderCarriageEntryWire::Failed { message } => {
                return Err(DualExportRefusal::MissingOrFailedProvider {
                    import_path: import_path.clone(),
                    detail: format!("carried provider failed analysis: {message}"),
                });
            }
            ProviderCarriageEntryWire::Unit(unit) => {
                check_raw_provider_failures(&unit.nested)?;
            }
        }
    }
    Ok(())
}

fn check_loaded_provider_completeness(
    hir: &HirModule,
    interner: &Interner,
    resolver: &Resolver,
    providers: &ProviderUnitView,
) -> Result<(), DualExportRefusal> {
    if resolver.deprecated_io_console(interner).is_some()
        && !matches!(providers.get(CONSOLE), Some(CarriedProviderUnit::Unit(_)))
    {
        return Err(DualExportRefusal::MissingOrFailedProvider {
            import_path: CONSOLE.to_owned(),
            detail: "missing carried Norma console provider for deprecated I/O".to_owned(),
        });
    }
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            return Err(DualExportRefusal::UnprovableImports {
                detail: "target-native import cannot be stamped for neutral dual export".to_owned(),
            });
        }
        let import_path = interner.resolve(import.path);
        match providers.get(import_path) {
            Some(CarriedProviderUnit::Unit(_)) => {}
            Some(CarriedProviderUnit::Failed { message }) => {
                return Err(DualExportRefusal::MissingOrFailedProvider {
                    import_path: import_path.to_owned(),
                    detail: format!("carried provider failed analysis: {message}"),
                });
            }
            None => {
                return Err(DualExportRefusal::MissingOrFailedProvider {
                    import_path: import_path.to_owned(),
                    detail: "missing carried provider snapshot for direct import".to_owned(),
                });
            }
        }
    }
    for (import_path, carried) in providers.iter() {
        match carried {
            CarriedProviderUnit::Failed { message } => {
                return Err(DualExportRefusal::MissingOrFailedProvider {
                    import_path: import_path.to_owned(),
                    detail: format!("carried provider failed analysis: {message}"),
                });
            }
            CarriedProviderUnit::Unit(_) => {
                if let Some(provider) = carried.lock_unit() {
                    check_loaded_provider_completeness(
                        &provider.hir,
                        &provider.interner,
                        &provider.resolver,
                        &provider.nested,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn compute_effective_body(unsigned_source: &str, split: &SplitFrontmatter<'_>) -> String {
    if split.hir_section().is_some() || unsigned_source.ends_with('\n') {
        return split.body.to_owned();
    }
    let body_end = (split.body_byte_offset as usize).saturating_add(split.body.len());
    if body_end == unsigned_source.len() {
        let eol = LineEndingStyle::detect(unsigned_source).inserted_eol();
        let mut owned = String::with_capacity(split.body.len() + eol.len());
        owned.push_str(split.body);
        owned.push_str(eol);
        owned
    } else {
        split.body.to_owned()
    }
}

fn validate_utf8_no_bom(bytes: &[u8]) -> Result<&str, DualExportRefusal> {
    let text = std::str::from_utf8(bytes).map_err(|err| {
        DualExportRefusal::Projection(ProjectionRefusalReason::InvalidUtf8 {
            valid_up_to: err.valid_up_to(),
        })
    })?;
    if text.starts_with(UTF8_BOM) {
        return Err(DualExportRefusal::Projection(
            ProjectionRefusalReason::ByteOrderMark,
        ));
    }
    Ok(text)
}

fn refuse_signed_destination(path: &Path) -> Result<(), DualExportRefusal> {
    if !path.exists() {
        return Ok(());
    }
    let existing = fs::read(path).map_err(|error| DualExportRefusal::Io {
        path: path.to_path_buf(),
        operation: "read existing output destination",
        detail: error.to_string(),
    })?;
    let text = validate_utf8_no_bom(&existing)?;
    if let Some(trailer) = inspect_signature_trailer(text)? {
        return Err(DualExportRefusal::Projection(
            ProjectionRefusalReason::SignedInputRefused {
                signature_count: trailer.markers.len(),
                unsigned_prefix_bytes: trailer.unsigned_prefix_range.len(),
                unsigned_prefix_sha256: trailer.unsigned_prefix_sha256,
            },
        ));
    }
    Ok(())
}

fn ensure_distinct_paths(source_path: &Path, output_path: &Path) -> Result<(), DualExportRefusal> {
    if output_path.as_os_str().is_empty() {
        return Err(DualExportRefusal::InvalidOutputPath {
            path: output_path.to_path_buf(),
            detail: "output path must not be empty",
        });
    }
    if source_path == output_path {
        return Err(DualExportRefusal::OutputPathMatchesSource {
            source_path: source_path.to_path_buf(),
            output_path: output_path.to_path_buf(),
        });
    }
    let source_resolved = resolve_path_for_comparison(source_path);
    let output_resolved = resolve_path_for_comparison(output_path);
    if source_resolved == output_resolved {
        return Err(DualExportRefusal::OutputPathMatchesSource {
            source_path: source_path.to_path_buf(),
            output_path: output_path.to_path_buf(),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(src_meta), Ok(out_meta)) = (fs::metadata(source_path), fs::metadata(output_path))
            && src_meta.dev() == out_meta.dev()
            && src_meta.ino() == out_meta.ino()
        {
            return Err(DualExportRefusal::OutputPathMatchesSource {
                source_path: source_path.to_path_buf(),
                output_path: output_path.to_path_buf(),
            });
        }
    }
    Ok(())
}

fn resolve_path_for_comparison(path: &Path) -> PathBuf {
    if let Ok(canonical) = fs::canonicalize(path) {
        return canonical;
    }
    if let Some(file_name) = path.file_name() {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if let Ok(canonical_parent) = fs::canonicalize(parent) {
            return canonical_parent.join(file_name);
        }
    }
    if path.is_relative()
        && let Ok(cwd) = std::env::current_dir()
    {
        return cwd.join(path);
    }
    path.to_path_buf()
}

fn write_bytes_atomic(output_path: &Path, bytes: &[u8]) -> Result<(), DualExportRefusal> {
    let parent_dir = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = output_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("dual-export.fab");
    let pid = std::process::id();

    let (tmp_path, mut tmp_file) = create_staging_file(parent_dir, file_name, pid, output_path)?;

    if let Err(error) = tmp_file.write_all(bytes).and_then(|()| tmp_file.sync_all()) {
        drop(tmp_file);
        drop(fs::remove_file(&tmp_path));
        return Err(DualExportRefusal::Io {
            path: output_path.to_path_buf(),
            operation: "write staging output file",
            detail: error.to_string(),
        });
    }
    drop(tmp_file);

    if let Err(error) = fs::rename(&tmp_path, output_path) {
        drop(fs::remove_file(&tmp_path));
        return Err(DualExportRefusal::Io {
            path: output_path.to_path_buf(),
            operation: "rename staging output file",
            detail: error.to_string(),
        });
    }

    if let Ok(dir_handle) = File::open(parent_dir) {
        drop(dir_handle.sync_all());
    }
    Ok(())
}

fn create_staging_file(
    parent_dir: &Path,
    file_name: &str,
    pid: u32,
    output_path: &Path,
) -> Result<(PathBuf, File), DualExportRefusal> {
    for _ in 0..MAX_TEMP_ATTEMPTS {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent_dir.join(format!(".{file_name}.tmp-{pid}-{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(DualExportRefusal::Io {
                    path: output_path.to_path_buf(),
                    operation: "create staging output file",
                    detail: error.to_string(),
                });
            }
        }
    }
    Err(DualExportRefusal::Io {
        path: output_path.to_path_buf(),
        operation: "create staging output file",
        detail: "exhausted unique temporary filenames".to_owned(),
    })
}

#[cfg(test)]
#[path = "dual_export_test.rs"]
mod dual_export_test;
