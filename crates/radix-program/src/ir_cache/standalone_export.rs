//! Explicit export of standalone self-contained HIR `.fab` documents from package cache state
//! (`#364`).
//!
//! Reduced package cache documents omit independently delivered local providers and cannot be
//! renamed or copied as standalone artifacts. This module explicitly rehydrates the validated
//! transitive provider closure for one requested root module without mutating, bloating, or
//! republishing into the reduced package store:
//!
//! 1. Verifies the requested route ([`StandaloneExportRoute::PackageCacheHir`]) and tier
//!    ([`ArtifactTier::Hir`]), refusing unsupported routes and internal-only tiers explicitly.
//! 2. Verifies the D2 [`LoadedPackageRecord`] admission digest, contract, completeness,
//!    derivation digest, policy digest, target, and route before opening any output file.
//! 3. Recursively reconstructs the exact transitive provider DAG via F5
//!    ([`reconstruct_package_unit`]), scoping import-path bindings strictly to each consumer's
//!    normalized `source_path` so nested same-spelling imports (such as two branches importing
//!    different `./util` modules) never alias.
//! 4. Rejects cycles, missing local or external providers, payload digest mismatches, smuggled
//!    recursive snapshots in reduced inputs, `Failed` provider carriage markers, and error
//!    diagnostics fail-closed.
//! 5. Serializes the reconstructed unit with its transitive carried providers, zeroes
//!    `analysis_stamp` for deterministic output, validates strict standalone completeness via
//!    [`radix_hir_fhir::validate_hir_artifact`] (zero external definitions), encodes canonical
//!    pretty S-expression text, and verifies strict round-trip decoding via
//!    [`radix_hir_fhir::decode_sexp`].
//! 6. Computes the IR-only `sha256:` payload digest over the exact emitted payload bytes, formats
//!    an unsigned IR-only `.fab` document, and verifies all three integrity surfaces through J1
//!    ([`inspect_integrity_surfaces`]).
//! 7. Writes atomically via a same-directory temporary file, `sync_all`, and rename in
//!    [`export_standalone_hir_to_path`], refusing to overwrite existing signed `.fab` files and
//!    leaving zero partial files on failure.
//!
//! Both entry points take immutable borrows of [`LoadedPackageRecord`] and never touch
//! [`super::GenerationStore`] or [`super::BlobStore`], so ordinary reduced package cache entries
//! never grow standalone snapshots.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use radix_hir_fhir::{decode_sexp, encode_sexp, validate_hir_artifact};
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{
    AnalyzeRequest, AnalyzedModule, CarriedProviderUnit, PackageKernelTemplateAdmissions,
    ProviderUnit, ProviderUnitView, Session, portable_hir_payload_digest,
};
use radix_module::hir::HirItemKind;
use radix_module::hir::serialize::from_analyzed;
use radix_module::semantic::deprecated_io::CONSOLE;
use radix_module::services::validate_analyzed_for_portable_hir;

use super::digest::{PayloadDigest, Sha256Hex};
use super::exact_hit::PackageRouteKind;
use super::identity::{ArtifactTier, LogicalModuleId};
use super::package_record::{LoadedPackageRecord, PersistedPackageAdmissionRecord};
use super::projection::{
    DualExportBoundary, IntegritySurfaceReport, PayloadDigestCheck, ProjectionRefusalReason,
    SignatureTrailerCheck, inspect_integrity_surfaces, inspect_signature_trailer,
};
use super::relocation::{ImportedReferenceTable, ProviderExportMap};
use super::unit_reconstruct::{
    ReconstructedUnit, UnitReconstructContext, UnitReconstructMissReason, UnitReconstructOutcome,
    reconstruct_package_unit,
};

const WASM_BINARY_MAGIC: &[u8] = b"\0asm";
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Export route evaluated for explicit standalone artifact generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StandaloneExportRoute {
    /// Explicit standalone HIR `.fab` export rehydrated from a validated package cache record.
    PackageCacheHir,
    /// Package-level MIR standalone export (explicitly unsupported).
    PackageCacheMir,
    /// Package-level AIR standalone export (explicitly unsupported).
    PackageCacheAir,
    /// Package-level LIR standalone export (explicitly unsupported).
    PackageCacheLir,
    /// Package-level KIR standalone export (explicitly unsupported).
    PackageCacheKir,
    /// Internal `iface` tier export (explicitly unsupported; no public `.fab` marker).
    PackageCacheIface,
    /// Treating a reduced package document directly as a standalone artifact (explicitly refused).
    ReducedPackageRename,
}

impl StandaloneExportRoute {
    /// Stable lowercase identifier for reports and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PackageCacheHir => "package_cache_hir",
            Self::PackageCacheMir => "package_cache_mir",
            Self::PackageCacheAir => "package_cache_air",
            Self::PackageCacheLir => "package_cache_lir",
            Self::PackageCacheKir => "package_cache_kir",
            Self::PackageCacheIface => "package_cache_iface",
            Self::ReducedPackageRename => "reduced_package_rename",
        }
    }
}

/// Precise support status reported per export route and artifact tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandaloneExportSupport {
    /// Evaluated route.
    pub route: StandaloneExportRoute,
    /// Artifact tier associated with this route, if applicable.
    pub tier: Option<ArtifactTier>,
    /// Whether this route is currently supported.
    pub supported: bool,
    /// Explicit explanation of what is supported or why the route is refused.
    pub detail: &'static str,
}

/// Report exact support status for a [`StandaloneExportRoute`].
#[must_use]
pub const fn standalone_export_support(route: StandaloneExportRoute) -> StandaloneExportSupport {
    match route {
        StandaloneExportRoute::PackageCacheHir => StandaloneExportSupport {
            route,
            tier: Some(ArtifactTier::Hir),
            supported: true,
            detail: "explicitly rehydrates validated transitive providers and emits a strict standalone IR-only HIR `.fab` document",
        },
        StandaloneExportRoute::PackageCacheMir => StandaloneExportSupport {
            route,
            tier: Some(ArtifactTier::Mir),
            supported: false,
            detail: "MIR standalone export from package cache state is unsupported",
        },
        StandaloneExportRoute::PackageCacheAir => StandaloneExportSupport {
            route,
            tier: Some(ArtifactTier::Air),
            supported: false,
            detail: "package AIR standalone export is unsupported; only single-unit standalone AIR caching is implemented",
        },
        StandaloneExportRoute::PackageCacheLir => StandaloneExportSupport {
            route,
            tier: Some(ArtifactTier::Lir),
            supported: false,
            detail: "LIR standalone export from package cache state is unsupported",
        },
        StandaloneExportRoute::PackageCacheKir => StandaloneExportSupport {
            route,
            tier: Some(ArtifactTier::Kir),
            supported: false,
            detail: "KIR standalone export from package cache state is unsupported",
        },
        StandaloneExportRoute::PackageCacheIface => StandaloneExportSupport {
            route,
            tier: Some(ArtifactTier::Iface),
            supported: false,
            detail: "internal cache tier `iface` has no public `.fab` section marker",
        },
        StandaloneExportRoute::ReducedPackageRename => StandaloneExportSupport {
            route,
            tier: Some(ArtifactTier::Hir),
            supported: false,
            detail: "reduced package documents omit independently delivered providers and cannot be renamed as standalone artifacts",
        },
    }
}

/// Resolved target for one raw `import_path` spelling inside one consumer module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum StandaloneProviderTarget {
    /// Intra-package local module stored in the same [`LoadedPackageRecord`].
    Local {
        /// Normalized package-relative source path of the provider module.
        source_path: String,
    },
    /// External provider (for example `norma:console` or an installed library unit) supplied by
    /// the caller in [`StandaloneExportRequest::external_providers`].
    External {
        /// Lookup key inside [`StandaloneExportRequest::external_providers`].
        key: String,
    },
}

/// Per-module reconstruction inputs scoped to one normalized `source_path`.
///
/// Keying `import_bindings` per owning module ensures nested same-spelling imports (such as two
/// sibling subdirectories each importing `"./util"`) resolve strictly to their own target module
/// without aliasing.
pub struct StandaloneModuleSpec<'a> {
    /// F4 relocation table for this module (`consumer_module` must match this module's identity).
    pub relocation_table: &'a ImportedReferenceTable,
    /// Per-unit analysis request carrying the current import contract.
    pub request: &'a AnalyzeRequest,
    /// Optional authored source text used for diagnostic line context and frontmatter checks.
    pub source_text: Option<&'a str>,
    /// Mapping from each required authored `import_path` spelling in this module to its exact
    /// resolved provider target.
    pub import_bindings: BTreeMap<String, StandaloneProviderTarget>,
    /// Optional caller-supplied payload digest pins keyed by raw `import_path` spelling.
    ///
    /// Every supplied pin must correspond to an entry in `import_bindings` and is verified
    /// fail-closed.
    pub expected_provider_digests: BTreeMap<String, PayloadDigest>,
}

/// Explicit request to export one self-contained standalone HIR `.fab` document from a validated
/// [`LoadedPackageRecord`].
pub struct StandaloneExportRequest<'a> {
    /// Export route (must be [`StandaloneExportRoute::PackageCacheHir`]).
    pub route: StandaloneExportRoute,
    /// Requested artifact tier (must be [`ArtifactTier::Hir`]).
    pub tier: ArtifactTier,
    /// Normalized package-relative source path of the root module to export.
    pub root_source_path: &'a str,
    /// Active compilation session (target, device mode, edition, locale, diagnostic policy).
    pub session: &'a Session,
    /// Current package kernel template admissions forwarded to target admission checks.
    pub admissions: &'a PackageKernelTemplateAdmissions,
    /// Expected whole-package derivation digest for the current request.
    pub expected_derivation_digest: &'a Sha256Hex,
    /// Expected effective policy digest for the current request.
    pub expected_policy_digest: &'a Sha256Hex,
    /// Expected package target name (for example `"wasm"`).
    pub expected_target: &'a str,
    /// Expected driver route kind (`Build` or `Emit`).
    pub expected_route: PackageRouteKind,
    /// Optional edition written into the emitted `+++ toml` header.
    pub edition: Option<&'a str>,
    /// Current provider export snapshots used by F4 relocation validation.
    pub provider_exports: &'a ProviderExportMap,
    /// External provider handles (including implicit `norma:console` when used), never mutated.
    pub external_providers: &'a ProviderUnitView,
    /// Per-module reconstruction specifications keyed by normalized package-relative `source_path`.
    pub modules: BTreeMap<String, StandaloneModuleSpec<'a>>,
}

/// Validated, self-contained standalone IR-only HIR document emitted from package cache state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandaloneExportedDocument {
    /// Normalized package-relative source path of the exported root module.
    pub source_path: String,
    /// Logical module identity of the exported root module.
    pub module_id: LogicalModuleId,
    /// Exported artifact tier (always [`ArtifactTier::Hir`]).
    pub tier: ArtifactTier,
    /// Edition written into the emitted `+++ toml` header, if any.
    pub edition: Option<String>,
    /// IR-only `sha256:` payload digest computed over the exact emitted `sexp_payload` bytes.
    pub payload_sha256: Sha256Hex,
    /// Exact canonical standalone S-expression payload (always ends with `\n`).
    pub sexp_payload: String,
    /// Exact unsigned IR-only `.fab` document bytes ready to write or transport outside the package.
    pub document_bytes: Vec<u8>,
    /// Sorted unique normalized `source_path`s of local package providers rehydrated into this
    /// export.
    pub rehydrated_local_providers: Vec<String>,
    /// Sorted unique external provider keys attached into this export.
    pub attached_external_providers: Vec<String>,
    /// J1 integrity-surface verification report for `document_bytes`.
    pub integrity_report: IntegritySurfaceReport,
}

/// Fail-closed error returned when a standalone HIR export cannot be validated and emitted safely.
#[derive(Debug)]
pub enum StandaloneExportError {
    /// Requested export route is explicitly unsupported.
    UnsupportedRoute {
        /// Rejected route.
        route: StandaloneExportRoute,
        /// Explicit explanation of why the route is refused.
        detail: &'static str,
    },
    /// Requested artifact tier is explicitly unsupported for standalone package-cache export.
    UnsupportedTier {
        /// Rejected tier.
        tier: ArtifactTier,
        /// Explicit explanation of why the tier is refused.
        detail: &'static str,
    },
    /// Request contained an invalid or contradictory specification.
    InvalidRequest {
        /// Human-readable description of the invalid field or pin.
        detail: String,
    },
    /// Stored admission record digest disagreed with the recomputed integrity digest.
    RecordDigestMismatch {
        /// Recomputed expected digest.
        expected: Sha256Hex,
        /// Stored digest found in the record.
        found: Sha256Hex,
    },
    /// Admission record failed structural contract validation.
    RecordContractInvalid {
        /// Validation error description.
        detail: String,
    },
    /// Admission record did not prove all required preflight admission checks.
    AdmissionIncomplete {
        /// Deterministic list of missing or contradictory admission checks.
        reasons: Vec<String>,
    },
    /// Persisted derivation digest did not match the requested derivation digest.
    DerivationDigestMismatch {
        /// Expected derivation digest.
        expected: Sha256Hex,
        /// Persisted derivation digest.
        found: Sha256Hex,
    },
    /// Persisted effective policy digest did not match the requested policy digest.
    PolicyDigestMismatch {
        /// Expected policy digest.
        expected: Sha256Hex,
        /// Persisted policy digest.
        found: Sha256Hex,
    },
    /// Persisted target name did not match the requested target name.
    TargetMismatch {
        /// Expected target name.
        expected: String,
        /// Persisted target name.
        found: String,
    },
    /// Persisted route kind did not match the requested route kind.
    RouteMismatch {
        /// Expected route kind.
        expected: PackageRouteKind,
        /// Persisted route kind.
        found: PackageRouteKind,
    },
    /// Requested root or local provider module was absent from the admission record.
    ModuleNotInPackage {
        /// Normalized package-relative source path.
        source_path: String,
    },
    /// Verified blob bytes for the root or a local provider module were missing.
    ModuleBlobMissing {
        /// Normalized package-relative source path.
        source_path: String,
    },
    /// Module payload bytes disagreed with the persisted or admitted digest.
    ModuleDigestMismatch {
        /// Normalized package-relative source path.
        source_path: String,
        /// Expected digest.
        expected: PayloadDigest,
        /// Recomputed digest.
        actual: PayloadDigest,
    },
    /// Required local module had no entry in [`StandaloneExportRequest::modules`].
    MissingModuleSpec {
        /// Normalized package-relative source path.
        source_path: String,
    },
    /// A pinned provider digest disagreed with the local provider blob digest.
    ProviderDigestMismatch {
        /// Importing consumer module source path.
        consumer_source_path: String,
        /// Raw authored import-path spelling.
        import_path: String,
        /// Resolved local provider source path.
        provider_source_path: String,
        /// Expected digest pin.
        expected: PayloadDigest,
        /// Actual verified provider blob digest.
        actual: PayloadDigest,
    },
    /// Caller supplied a payload digest pin for an external provider without verifiable bytes.
    UnverifiableExternalProviderDigest {
        /// Importing consumer module source path.
        consumer_source_path: String,
        /// Raw authored import-path spelling.
        import_path: String,
        /// External lookup key.
        external_key: String,
    },
    /// Required external provider handle was absent from the request.
    MissingExternalProvider {
        /// Importing consumer module source path.
        consumer_source_path: String,
        /// Raw authored import-path spelling.
        import_path: String,
        /// External lookup key.
        external_key: String,
    },
    /// Local package dependency graph contained a cycle.
    CyclicProviderDependency {
        /// Cycle path ending at the repeated normalized `source_path`.
        cycle: Vec<String>,
    },
    /// External carried provider graph contained a shared-pointer cycle.
    CyclicExternalProvider {
        /// Import-path spelling where the cycle was detected.
        import_path: String,
    },
    /// A carried provider carried a `Failed` marker or error diagnostic.
    FailedProviderCarriage {
        /// Owning module or import spelling.
        owner_source_path: String,
        /// Import-path spelling of the failed provider.
        import_path: String,
        /// Failure explanation.
        detail: String,
    },
    /// Rehydrated unit or carried provider lacked a required import or implicit console unit.
    MissingCarriedProvider {
        /// Owning module or import spelling.
        owner_source_path: String,
        /// Missing import-path spelling (or implicit `norma:console`).
        import_path: String,
    },
    /// F5 reconstruction rejected a cached unit.
    ReconstructionFailed {
        /// Normalized package-relative source path.
        source_path: String,
        /// Underlying F5 miss reason.
        reason: UnitReconstructMissReason,
    },
    /// Authored source metadata supplied for a unit failed to peel.
    SourceError {
        /// Normalized package-relative source path.
        source_path: String,
        /// Preserved source diagnostics.
        diagnostics: Vec<Diagnostic>,
    },
    /// Target admission rejected a reconstructed unit.
    TargetError {
        /// Normalized package-relative source path.
        source_path: String,
        /// Preserved target-admission diagnostics.
        diagnostics: Vec<Diagnostic>,
    },
    /// Portable HIR admission check rejected the rehydrated root unit or a carried provider.
    PortableHirInvalid {
        /// Normalized package-relative source path.
        source_path: String,
        /// Preserved diagnostics.
        diagnostics: Vec<Diagnostic>,
    },
    /// Strict standalone `validate_hir_artifact` (zero external definitions) failed.
    StrictValidationFailed {
        /// Validation failure description.
        detail: String,
    },
    /// Canonical S-expression encoding failed.
    EncodeFailed {
        /// Encoder error description.
        detail: String,
    },
    /// Strict standalone `decode_sexp` round-trip verification failed.
    RoundTripDecodeFailed {
        /// Decoder error description.
        detail: String,
    },
    /// J1 integrity-surface verification rejected the emitted standalone document.
    IntegrityVerificationFailed(ProjectionRefusalReason),
    /// Computed payload digest failed SHA-256 hex validation.
    InvalidDigest {
        /// Field name.
        field: &'static str,
        /// Validation error description.
        detail: String,
    },
    /// Refused to overwrite an existing file carrying a `+++ signature` trailer.
    SignedTargetRefused {
        /// Protected destination path.
        path: PathBuf,
        /// Number of signature markers detected on the existing file.
        signature_count: usize,
    },
    /// Atomic filesystem write failed without leaving partial output at the destination path.
    IoError {
        /// Path involved in the failed operation.
        path: PathBuf,
        /// Short operation label.
        action: &'static str,
        /// Operating-system error message.
        detail: String,
    },
}

impl fmt::Display for StandaloneExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedRoute { route, detail } => {
                write!(
                    f,
                    "unsupported standalone export route `{}`: {detail}",
                    route.as_str()
                )
            }
            Self::UnsupportedTier { tier, detail } => {
                write!(
                    f,
                    "unsupported standalone export tier `{}`: {detail}",
                    tier.as_str()
                )
            }
            Self::InvalidRequest { detail } => {
                write!(f, "invalid standalone export request: {detail}")
            }
            Self::RecordDigestMismatch { expected, found } => {
                write!(
                    f,
                    "admission record digest mismatch: expected `{expected}`, found `{found}`"
                )
            }
            Self::RecordContractInvalid { detail } => {
                write!(f, "admission record contract invalid: {detail}")
            }
            Self::AdmissionIncomplete { reasons } => {
                write!(f, "admission record incomplete: {}", reasons.join("; "))
            }
            Self::DerivationDigestMismatch { expected, found } => {
                write!(
                    f,
                    "derivation digest mismatch: expected `{expected}`, found `{found}`"
                )
            }
            Self::PolicyDigestMismatch { expected, found } => {
                write!(
                    f,
                    "policy digest mismatch: expected `{expected}`, found `{found}`"
                )
            }
            Self::TargetMismatch { expected, found } => {
                write!(f, "target mismatch: expected `{expected}`, found `{found}`")
            }
            Self::RouteMismatch { expected, found } => write!(
                f,
                "route mismatch: expected `{}`, found `{}`",
                expected.as_str(),
                found.as_str()
            ),
            Self::ModuleNotInPackage { source_path } => {
                write!(
                    f,
                    "module `{source_path}` is not present in the persisted package record"
                )
            }
            Self::ModuleBlobMissing { source_path } => {
                write!(
                    f,
                    "module `{source_path}` blob is missing from loaded package record"
                )
            }
            Self::ModuleDigestMismatch {
                source_path,
                expected,
                actual,
            } => write!(
                f,
                "module `{source_path}` digest mismatch: expected `{}`, found `{}`",
                expected.sha256, actual.sha256
            ),
            Self::MissingModuleSpec { source_path } => {
                write!(
                    f,
                    "missing standalone export specification for local module `{source_path}`"
                )
            }
            Self::ProviderDigestMismatch {
                consumer_source_path,
                import_path,
                provider_source_path,
                expected,
                actual,
            } => write!(
                f,
                "provider digest mismatch for `{consumer_source_path}` import `{import_path}` (`{provider_source_path}`): expected `{}`, found `{}`",
                expected.sha256, actual.sha256
            ),
            Self::UnverifiableExternalProviderDigest {
                consumer_source_path,
                import_path,
                external_key,
            } => write!(
                f,
                "cannot verify pinned digest for external provider `{external_key}` imported as `{import_path}` by `{consumer_source_path}`"
            ),
            Self::MissingExternalProvider {
                consumer_source_path,
                import_path,
                external_key,
            } => write!(
                f,
                "missing external provider `{external_key}` imported as `{import_path}` by `{consumer_source_path}`"
            ),
            Self::CyclicProviderDependency { cycle } => {
                write!(
                    f,
                    "cyclic local provider dependency: {}",
                    cycle.join(" -> ")
                )
            }
            Self::CyclicExternalProvider { import_path } => {
                write!(
                    f,
                    "cyclic external carried provider detected at `{import_path}`"
                )
            }
            Self::FailedProviderCarriage {
                owner_source_path,
                import_path,
                detail,
            } => write!(
                f,
                "failed provider carriage `{import_path}` required by `{owner_source_path}`: {detail}"
            ),
            Self::MissingCarriedProvider {
                owner_source_path,
                import_path,
            } => write!(
                f,
                "missing carried provider `{import_path}` required by `{owner_source_path}`"
            ),
            Self::ReconstructionFailed {
                source_path,
                reason,
            } => write!(
                f,
                "failed to reconstruct cached unit `{source_path}`: {reason}"
            ),
            Self::SourceError {
                source_path,
                diagnostics,
            } => write!(
                f,
                "source error while exporting `{source_path}` ({} diagnostic(s))",
                diagnostics.len()
            ),
            Self::TargetError {
                source_path,
                diagnostics,
            } => write!(
                f,
                "target admission error while exporting `{source_path}` ({} diagnostic(s))",
                diagnostics.len()
            ),
            Self::PortableHirInvalid {
                source_path,
                diagnostics,
            } => write!(
                f,
                "portable HIR validation failed for `{source_path}` ({} diagnostic(s))",
                diagnostics.len()
            ),
            Self::StrictValidationFailed { detail } => {
                write!(f, "strict standalone HIR validation failed: {detail}")
            }
            Self::EncodeFailed { detail } => {
                write!(f, "failed to encode standalone HIR payload: {detail}")
            }
            Self::RoundTripDecodeFailed { detail } => {
                write!(f, "standalone HIR round-trip decode check failed: {detail}")
            }
            Self::IntegrityVerificationFailed(reason) => {
                write!(f, "standalone document integrity check failed: {reason}")
            }
            Self::InvalidDigest { field, detail } => {
                write!(f, "invalid digest in `{field}`: {detail}")
            }
            Self::SignedTargetRefused {
                path,
                signature_count,
            } => write!(
                f,
                "refused to overwrite signed document `{}` ({signature_count} signature marker(s))",
                path.display()
            ),
            Self::IoError {
                path,
                action,
                detail,
            } => write!(f, "failed to {action} `{}`: {detail}", path.display()),
        }
    }
}

impl std::error::Error for StandaloneExportError {}

/// Explicitly rehydrate the validated transitive provider closure for `request.root_source_path`
/// and return a strict, self-contained IR-only HIR `.fab` document.
///
/// Never mutates `loaded_package`, any store on disk, or any authored source file.
///
/// # Errors
///
/// Returns [`StandaloneExportError`] on any unsupported route/tier, invalid or incomplete record,
/// missing/mismatched/cyclic/failed provider, reconstruction error, target admission refusal,
/// strict standalone validation failure, encoding/decoding error, or J1 integrity-surface failure.
pub fn export_standalone_hir_document(
    loaded_package: &LoadedPackageRecord,
    request: &StandaloneExportRequest<'_>,
) -> Result<StandaloneExportedDocument, StandaloneExportError> {
    validate_export_route_and_tier(request.route, request.tier)?;
    verify_package_record_header(&loaded_package.admission_record, request)?;

    let mut state = RehydrateState {
        loaded_package,
        request,
        active_stack: Vec::new(),
        active_set: BTreeSet::new(),
        memoized: BTreeMap::new(),
        rehydrated_local_providers: BTreeSet::new(),
        attached_external_providers: BTreeSet::new(),
    };
    let root_reconstructed = state.reconstruct_root(request.root_source_path)?;

    validate_analyzed_for_portable_hir(request.root_source_path, &root_reconstructed.unit)
        .map_err(|diagnostics| StandaloneExportError::PortableHirInvalid {
            source_path: request.root_source_path.to_owned(),
            diagnostics,
        })?;
    verify_analyzed_provider_tree_complete(
        request.root_source_path,
        &root_reconstructed.unit.hir,
        &root_reconstructed.unit.interner,
        &root_reconstructed.unit.resolver,
        &root_reconstructed.unit.provider_units,
    )?;

    let mut artifact = from_analyzed(&root_reconstructed.unit, "", request.root_source_path);
    // Live-process atomic counters are not content identity; zeroing keeps exported bytes stable.
    artifact.analysis_stamp = 0;

    // Strict standalone validation: ZERO external definitions permitted.
    validate_hir_artifact(&artifact).map_err(|error| {
        StandaloneExportError::StrictValidationFailed {
            detail: error.to_string(),
        }
    })?;

    let mut sexp_payload =
        encode_sexp(&artifact).map_err(|error| StandaloneExportError::EncodeFailed {
            detail: error.to_string(),
        })?;
    if !sexp_payload.ends_with('\n') {
        sexp_payload.push('\n');
    }

    // Strict standalone decode round-trip check over the exact emitted S-expression bytes.
    let _decoded = decode_sexp(&sexp_payload).map_err(|error| {
        StandaloneExportError::RoundTripDecodeFailed {
            detail: error.to_string(),
        }
    })?;

    let payload_digest_hex = portable_hir_payload_digest(&sexp_payload);
    let payload_sha256 = Sha256Hex::parse("standalone_export.payload_sha256", &payload_digest_hex)
        .map_err(|error| StandaloneExportError::InvalidDigest {
            field: "standalone_export.payload_sha256",
            detail: error.to_string(),
        })?;

    let document_text =
        format_standalone_ir_only_document(request.edition, &sexp_payload, &payload_sha256);
    let document_bytes = document_text.into_bytes();

    let integrity_report = inspect_integrity_surfaces(&document_bytes, &BTreeMap::new())
        .map_err(StandaloneExportError::IntegrityVerificationFailed)?;
    verify_emitted_integrity_report(&integrity_report, &payload_sha256)?;

    Ok(StandaloneExportedDocument {
        source_path: root_reconstructed.source_path,
        module_id: root_reconstructed.module_id,
        tier: ArtifactTier::Hir,
        edition: request
            .edition
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(ToOwned::to_owned),
        payload_sha256,
        sexp_payload,
        document_bytes,
        rehydrated_local_providers: state.rehydrated_local_providers.into_iter().collect(),
        attached_external_providers: state.attached_external_providers.into_iter().collect(),
        integrity_report,
    })
}

/// Export a standalone HIR `.fab` document and write it atomically to `output_path`.
///
/// Validates and encodes the entire standalone artifact before touching the filesystem, refuses to
/// overwrite an existing document carrying a `+++ signature` trailer, and writes via a
/// same-directory temporary file with `sync_all` + rename so failures leave zero partial output.
///
/// # Errors
///
/// Returns [`StandaloneExportError`] on any export validation error, signed-target refusal, or
/// filesystem error.
pub fn export_standalone_hir_to_path(
    loaded_package: &LoadedPackageRecord,
    request: &StandaloneExportRequest<'_>,
    output_path: &Path,
) -> Result<StandaloneExportedDocument, StandaloneExportError> {
    let exported = export_standalone_hir_document(loaded_package, request)?;
    refuse_signed_destination(output_path)?;
    write_file_atomic(output_path, &exported.document_bytes)?;
    Ok(exported)
}

fn validate_export_route_and_tier(
    route: StandaloneExportRoute,
    tier: ArtifactTier,
) -> Result<(), StandaloneExportError> {
    let support = standalone_export_support(route);
    if !support.supported {
        return Err(StandaloneExportError::UnsupportedRoute {
            route,
            detail: support.detail,
        });
    }
    match tier {
        ArtifactTier::Hir => Ok(()),
        ArtifactTier::Iface => Err(StandaloneExportError::UnsupportedTier {
            tier,
            detail: "internal cache tier `iface` has no public `.fab` section marker",
        }),
        ArtifactTier::Mir => Err(StandaloneExportError::UnsupportedTier {
            tier,
            detail: "MIR standalone export from package cache state is unsupported",
        }),
        ArtifactTier::Air => Err(StandaloneExportError::UnsupportedTier {
            tier,
            detail: "package AIR standalone export is unsupported; only single-unit standalone AIR caching is implemented",
        }),
        ArtifactTier::Lir => Err(StandaloneExportError::UnsupportedTier {
            tier,
            detail: "LIR standalone export from package cache state is unsupported",
        }),
        ArtifactTier::Kir => Err(StandaloneExportError::UnsupportedTier {
            tier,
            detail: "KIR standalone export from package cache state is unsupported",
        }),
    }
}

fn verify_package_record_header(
    record: &PersistedPackageAdmissionRecord,
    request: &StandaloneExportRequest<'_>,
) -> Result<(), StandaloneExportError> {
    let expected_record_digest = record.compute_record_digest();
    if record.record_digest != expected_record_digest {
        return Err(StandaloneExportError::RecordDigestMismatch {
            expected: expected_record_digest,
            found: record.record_digest.clone(),
        });
    }
    record
        .validate()
        .map_err(|error| StandaloneExportError::RecordContractInvalid {
            detail: error.to_string(),
        })?;
    let incomplete = record.admission.incomplete_reasons();
    if !incomplete.is_empty() {
        return Err(StandaloneExportError::AdmissionIncomplete {
            reasons: incomplete,
        });
    }
    if record.exact_key.derivation_digest != *request.expected_derivation_digest {
        return Err(StandaloneExportError::DerivationDigestMismatch {
            expected: request.expected_derivation_digest.clone(),
            found: record.exact_key.derivation_digest.clone(),
        });
    }
    if record.policy.digest != *request.expected_policy_digest {
        return Err(StandaloneExportError::PolicyDigestMismatch {
            expected: request.expected_policy_digest.clone(),
            found: record.policy.digest.clone(),
        });
    }
    if record.exact_key.policy_digest != *request.expected_policy_digest {
        return Err(StandaloneExportError::PolicyDigestMismatch {
            expected: request.expected_policy_digest.clone(),
            found: record.exact_key.policy_digest.clone(),
        });
    }
    if record.manifest_metadata.target != request.expected_target {
        return Err(StandaloneExportError::TargetMismatch {
            expected: request.expected_target.to_owned(),
            found: record.manifest_metadata.target.clone(),
        });
    }
    if record.exact_key.target != request.expected_target {
        return Err(StandaloneExportError::TargetMismatch {
            expected: request.expected_target.to_owned(),
            found: record.exact_key.target.clone(),
        });
    }
    if record.manifest_metadata.route != request.expected_route {
        return Err(StandaloneExportError::RouteMismatch {
            expected: request.expected_route,
            found: record.manifest_metadata.route,
        });
    }
    if record.exact_key.route != request.expected_route {
        return Err(StandaloneExportError::RouteMismatch {
            expected: request.expected_route,
            found: record.exact_key.route,
        });
    }
    Ok(())
}

struct RehydrateState<'a> {
    loaded_package: &'a LoadedPackageRecord,
    request: &'a StandaloneExportRequest<'a>,
    active_stack: Vec<String>,
    active_set: BTreeSet<String>,
    memoized: BTreeMap<String, (CarriedProviderUnit, PayloadDigest)>,
    rehydrated_local_providers: BTreeSet<String>,
    attached_external_providers: BTreeSet<String>,
}

impl<'a> RehydrateState<'a> {
    fn reconstruct_root(
        &mut self,
        source_path: &str,
    ) -> Result<ReconstructedUnit, StandaloneExportError> {
        let (_digest, reconstructed) = self.reconstruct_single_module(source_path, true)?;
        Ok(reconstructed)
    }

    fn reconstruct_local_provider(
        &mut self,
        source_path: &str,
    ) -> Result<(CarriedProviderUnit, PayloadDigest), StandaloneExportError> {
        if self.active_set.contains(source_path) {
            let mut cycle = Vec::new();
            if let Some(pos) = self
                .active_stack
                .iter()
                .position(|entry| entry == source_path)
            {
                cycle.extend_from_slice(&self.active_stack[pos..]);
            }
            cycle.push(source_path.to_owned());
            return Err(StandaloneExportError::CyclicProviderDependency { cycle });
        }
        if let Some(cached) = self.memoized.get(source_path) {
            return Ok(cached.clone());
        }
        let (digest, reconstructed) = self.reconstruct_single_module(source_path, false)?;
        let carried = carried_provider_from_analyzed(reconstructed.unit);
        self.memoized
            .insert(source_path.to_owned(), (carried.clone(), digest.clone()));
        Ok((carried, digest))
    }

    fn reconstruct_single_module(
        &mut self,
        source_path: &str,
        is_root: bool,
    ) -> Result<(PayloadDigest, ReconstructedUnit), StandaloneExportError> {
        let actual_digest = self.verify_local_module_digest(source_path)?;
        let Some(spec) = self.request.modules.get(source_path) else {
            return Err(StandaloneExportError::MissingModuleSpec {
                source_path: source_path.to_owned(),
            });
        };
        for pinned_path in spec.expected_provider_digests.keys() {
            if !spec.import_bindings.contains_key(pinned_path) {
                return Err(StandaloneExportError::InvalidRequest {
                    detail: format!(
                        "module `{source_path}` pinned digest for unbound import `{pinned_path}`"
                    ),
                });
            }
        }

        self.active_stack.push(source_path.to_owned());
        self.active_set.insert(source_path.to_owned());

        let result = (|| {
            let mut module_providers = ProviderUnitView::default();
            for (import_path, target) in &spec.import_bindings {
                match target {
                    StandaloneProviderTarget::Local {
                        source_path: child_path,
                    } => {
                        let (carried, child_digest) =
                            self.reconstruct_local_provider(child_path)?;
                        if let Some(expected_pin) = spec.expected_provider_digests.get(import_path)
                            && *expected_pin != child_digest
                        {
                            return Err(StandaloneExportError::ProviderDigestMismatch {
                                consumer_source_path: source_path.to_owned(),
                                import_path: import_path.clone(),
                                provider_source_path: child_path.clone(),
                                expected: expected_pin.clone(),
                                actual: child_digest,
                            });
                        }
                        self.rehydrated_local_providers.insert(child_path.clone());
                        module_providers.insert(import_path, carried);
                    }
                    StandaloneProviderTarget::External { key } => {
                        if spec.expected_provider_digests.contains_key(import_path) {
                            return Err(
                                StandaloneExportError::UnverifiableExternalProviderDigest {
                                    consumer_source_path: source_path.to_owned(),
                                    import_path: import_path.clone(),
                                    external_key: key.clone(),
                                },
                            );
                        }
                        let Some(carried) = self.request.external_providers.get(key) else {
                            return Err(StandaloneExportError::MissingExternalProvider {
                                consumer_source_path: source_path.to_owned(),
                                import_path: import_path.clone(),
                                external_key: key.clone(),
                            });
                        };
                        let mut active_ptrs = BTreeSet::new();
                        verify_external_provider_healthy(
                            source_path,
                            import_path,
                            carried,
                            &mut active_ptrs,
                        )?;
                        self.attached_external_providers.insert(key.clone());
                        module_providers.insert(import_path, carried.clone());
                    }
                }
            }

            let unit_ctx = UnitReconstructContext {
                session: self.request.session,
                request: spec.request,
                admissions: self.request.admissions,
                expected_derivation_digest: self.request.expected_derivation_digest,
                expected_policy_digest: self.request.expected_policy_digest,
                expected_target: self.request.expected_target,
                expected_route: self.request.expected_route,
                source_text: spec.source_text,
                provider_exports: self.request.provider_exports,
                current_providers: &module_providers,
            };

            let reconstructed = match reconstruct_package_unit(
                self.loaded_package,
                source_path,
                spec.relocation_table,
                &unit_ctx,
            ) {
                UnitReconstructOutcome::Reconstructed(unit) => unit,
                UnitReconstructOutcome::FallbackToSource(reason) => {
                    return Err(StandaloneExportError::ReconstructionFailed {
                        source_path: source_path.to_owned(),
                        reason,
                    });
                }
                UnitReconstructOutcome::SourceError(diagnostics) => {
                    return Err(StandaloneExportError::SourceError {
                        source_path: source_path.to_owned(),
                        diagnostics,
                    });
                }
                UnitReconstructOutcome::TargetError(diagnostics) => {
                    return Err(StandaloneExportError::TargetError {
                        source_path: source_path.to_owned(),
                        diagnostics,
                    });
                }
            };

            if !is_root {
                validate_analyzed_for_portable_hir(source_path, &reconstructed.unit).map_err(
                    |diagnostics| StandaloneExportError::PortableHirInvalid {
                        source_path: source_path.to_owned(),
                        diagnostics,
                    },
                )?;
            }

            Ok((actual_digest, reconstructed))
        })();

        self.active_stack.pop();
        self.active_set.remove(source_path);
        result
    }

    fn verify_local_module_digest(
        &self,
        source_path: &str,
    ) -> Result<PayloadDigest, StandaloneExportError> {
        let record = &self.loaded_package.admission_record;
        let Some(entry) = record
            .manifest_metadata
            .modules
            .iter()
            .find(|candidate| candidate.source == source_path)
        else {
            return Err(StandaloneExportError::ModuleNotInPackage {
                source_path: source_path.to_owned(),
            });
        };
        let Some(bytes) = self.loaded_package.module_bytes(source_path) else {
            return Err(StandaloneExportError::ModuleBlobMissing {
                source_path: source_path.to_owned(),
            });
        };
        if bytes.starts_with(WASM_BINARY_MAGIC) {
            return Err(StandaloneExportError::ReconstructionFailed {
                source_path: source_path.to_owned(),
                reason: UnitReconstructMissReason::ForbiddenPayload {
                    source_path: source_path.to_owned(),
                    detail: "WebAssembly binary payload is not valid in the IR cache".to_owned(),
                },
            });
        }
        let actual_digest = PayloadDigest::compute(bytes, entry.payload_digest.encoding);
        if actual_digest != entry.payload_digest {
            return Err(StandaloneExportError::ModuleDigestMismatch {
                source_path: source_path.to_owned(),
                expected: entry.payload_digest.clone(),
                actual: actual_digest,
            });
        }
        if let Some(emitted) = record.admission.emitted_module_digests.get(source_path) {
            if *emitted != actual_digest {
                return Err(StandaloneExportError::ModuleDigestMismatch {
                    source_path: source_path.to_owned(),
                    expected: emitted.clone(),
                    actual: actual_digest,
                });
            }
        } else {
            return Err(StandaloneExportError::AdmissionIncomplete {
                reasons: vec![format!(
                    "emitted_module_digests missing entry for `{source_path}`"
                )],
            });
        }
        Ok(actual_digest)
    }
}

fn carried_provider_from_analyzed(analysis: AnalyzedModule) -> CarriedProviderUnit {
    let AnalyzedModule {
        hir,
        types,
        interner,
        resolver,
        tensor_edge_policies,
        radix_lanes,
        kernel_eligibility,
        shape_obligations,
        mut diagnostics,
        local_constant_facts,
        provider_units,
        ..
    } = analysis;
    let _provider_summary = radix_module::cap_provider_diagnostics(&mut diagnostics);
    CarriedProviderUnit::Unit(Arc::new(Mutex::new(ProviderUnit {
        hir,
        types,
        interner,
        resolver,
        tensor_edge_policies,
        radix_lanes,
        kernel_eligibility,
        shape_obligations,
        diagnostics,
        nested: provider_units,
        local_constant_facts,
    })))
}

fn verify_external_provider_healthy(
    owner_source_path: &str,
    import_path: &str,
    carried: &CarriedProviderUnit,
    active_ptrs: &mut BTreeSet<usize>,
) -> Result<(), StandaloneExportError> {
    match carried {
        CarriedProviderUnit::Failed { message } => {
            Err(StandaloneExportError::FailedProviderCarriage {
                owner_source_path: owner_source_path.to_owned(),
                import_path: import_path.to_owned(),
                detail: message.clone(),
            })
        }
        CarriedProviderUnit::Unit(shared) => {
            let ptr = Arc::as_ptr(shared) as usize;
            if !active_ptrs.insert(ptr) {
                return Err(StandaloneExportError::CyclicExternalProvider {
                    import_path: import_path.to_owned(),
                });
            }
            let result = {
                let provider = shared.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(error_diag) = provider.diagnostics.iter().find(|diag| diag.is_error()) {
                    Err(StandaloneExportError::FailedProviderCarriage {
                        owner_source_path: owner_source_path.to_owned(),
                        import_path: import_path.to_owned(),
                        detail: error_diag.message.clone(),
                    })
                } else {
                    verify_provider_entries_complete(
                        import_path,
                        &provider.hir,
                        &provider.interner,
                        &provider.resolver,
                        &provider.nested,
                        active_ptrs,
                    )
                }
            };
            active_ptrs.remove(&ptr);
            result
        }
    }
}

fn verify_analyzed_provider_tree_complete(
    owner_source_path: &str,
    hir: &radix_module::hir::HirModule,
    interner: &radix_module::lexer::Interner,
    resolver: &radix_module::semantic::Resolver,
    providers: &ProviderUnitView,
) -> Result<(), StandaloneExportError> {
    let mut active_ptrs = BTreeSet::new();
    verify_provider_entries_complete(
        owner_source_path,
        hir,
        interner,
        resolver,
        providers,
        &mut active_ptrs,
    )
}

fn verify_provider_entries_complete(
    owner_source_path: &str,
    hir: &radix_module::hir::HirModule,
    interner: &radix_module::lexer::Interner,
    resolver: &radix_module::semantic::Resolver,
    providers: &ProviderUnitView,
    active_ptrs: &mut BTreeSet<usize>,
) -> Result<(), StandaloneExportError> {
    if resolver.deprecated_io_console(interner).is_some()
        && !matches!(providers.get(CONSOLE), Some(CarriedProviderUnit::Unit(_)))
    {
        return Err(StandaloneExportError::MissingCarriedProvider {
            owner_source_path: owner_source_path.to_owned(),
            import_path: CONSOLE.to_owned(),
        });
    }
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        let import_path = interner.resolve(import.path);
        if providers.get(import_path).is_none() {
            return Err(StandaloneExportError::MissingCarriedProvider {
                owner_source_path: owner_source_path.to_owned(),
                import_path: import_path.to_owned(),
            });
        }
    }
    for (import_path, carried) in providers.iter() {
        verify_external_provider_healthy(owner_source_path, import_path, carried, active_ptrs)?;
    }
    Ok(())
}

fn format_standalone_ir_only_document(
    edition: Option<&str>,
    payload: &str,
    payload_sha256: &Sha256Hex,
) -> String {
    let mut out = String::with_capacity(payload.len() + 128);
    out.push_str("+++ toml\nlocale = \"en\"\n");
    if let Some(edition) = edition {
        let trimmed = edition.trim();
        if !trimmed.is_empty() {
            out.push_str("edition = ");
            out.push_str(&toml::Value::String(trimmed.to_owned()).to_string());
            out.push('\n');
        }
    }
    out.push_str("\n+++ sexp hir sha256:");
    out.push_str(payload_sha256.as_str());
    out.push('\n');
    out.push_str(payload);
    out
}

fn verify_emitted_integrity_report(
    report: &IntegritySurfaceReport,
    payload_sha256: &Sha256Hex,
) -> Result<(), StandaloneExportError> {
    if report.boundary != DualExportBoundary::IrOnlyDocument {
        return Err(StandaloneExportError::StrictValidationFailed {
            detail: format!(
                "expected emitted document boundary `IrOnlyDocument`, found `{:?}`",
                report.boundary
            ),
        });
    }
    match report.ir_payload_checks.get(&ArtifactTier::Hir) {
        Some(PayloadDigestCheck::Matches { digest }) if digest == payload_sha256 => {}
        other => {
            return Err(StandaloneExportError::StrictValidationFailed {
                detail: format!(
                    "expected emitted HIR payload digest `{payload_sha256}`, found `{other:?}`"
                ),
            });
        }
    }
    if !matches!(report.signature_check, SignatureTrailerCheck::Unsigned) {
        return Err(StandaloneExportError::StrictValidationFailed {
            detail: format!(
                "expected unsigned standalone export document, found `{:?}`",
                report.signature_check
            ),
        });
    }
    Ok(())
}

fn refuse_signed_destination(path: &Path) -> Result<(), StandaloneExportError> {
    if !path.exists() {
        return Ok(());
    }
    let existing = fs::read(path).map_err(|error| StandaloneExportError::IoError {
        path: path.to_path_buf(),
        action: "read existing destination",
        detail: error.to_string(),
    })?;
    let text = std::str::from_utf8(&existing).map_err(|error| {
        StandaloneExportError::IntegrityVerificationFailed(ProjectionRefusalReason::InvalidUtf8 {
            valid_up_to: error.valid_up_to(),
        })
    })?;
    match inspect_signature_trailer(text) {
        Ok(Some(trailer)) => Err(StandaloneExportError::SignedTargetRefused {
            path: path.to_path_buf(),
            signature_count: trailer.markers.len(),
        }),
        Ok(None) => Ok(()),
        Err(reason) => Err(StandaloneExportError::IntegrityVerificationFailed(reason)),
    }
}

struct StagingGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if self.armed {
            drop(fs::remove_file(&self.path));
        }
    }
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), StandaloneExportError> {
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent).map_err(|error| StandaloneExportError::IoError {
        path: parent.to_path_buf(),
        action: "create output directory",
        detail: error.to_string(),
    })?;

    let (tmp_path, mut tmp_file) = create_staging_file(parent, path)?;
    let mut guard = StagingGuard::new(tmp_path.clone());

    tmp_file
        .write_all(bytes)
        .map_err(|error| StandaloneExportError::IoError {
            path: tmp_path.clone(),
            action: "write temporary export",
            detail: error.to_string(),
        })?;
    tmp_file
        .flush()
        .map_err(|error| StandaloneExportError::IoError {
            path: tmp_path.clone(),
            action: "flush temporary export",
            detail: error.to_string(),
        })?;
    tmp_file
        .sync_all()
        .map_err(|error| StandaloneExportError::IoError {
            path: tmp_path.clone(),
            action: "sync temporary export",
            detail: error.to_string(),
        })?;
    drop(tmp_file);

    fs::rename(&tmp_path, path).map_err(|error| StandaloneExportError::IoError {
        path: path.to_path_buf(),
        action: "atomically install standalone export",
        detail: error.to_string(),
    })?;
    guard.disarm();

    if let Ok(dir_handle) = File::open(parent) {
        drop(dir_handle.sync_all());
    }
    Ok(())
}

fn create_staging_file(
    parent: &Path,
    target: &Path,
) -> Result<(PathBuf, File), StandaloneExportError> {
    let pid = std::process::id();
    let base_name = target
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("standalone.fab");
    for _ in 0..64 {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{base_name}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(StandaloneExportError::IoError {
                    path: candidate,
                    action: "create temporary export",
                    detail: error.to_string(),
                });
            }
        }
    }
    Err(StandaloneExportError::IoError {
        path: target.to_path_buf(),
        action: "allocate temporary export filename",
        detail: "exhausted unique temporary filename attempts".to_owned(),
    })
}

#[cfg(test)]
#[path = "standalone_export_test.rs"]
mod standalone_export_test;
