//! Summary-backed frontend skipping for declaration-only dependencies (F2, #339).
//!
//! When a whole-package exact hit misses (for example after editing only the body of an ordinary
//! runtime function in a local provider), unchanged callers do not need frontend semantic analysis
//! when every safety precondition holds:
//!
//! 1. Warning-free, error-free baseline and freshly analyzed units.
//! 2. Verified non-device package: zero `@ nucleum` metadata, zero attested kernel source bodies
//!    (`DeviceSourceBodies::has_kernels() == false`), zero `KernelBody` / invalid eligibility
//!    contracts anywhere in the package (local or library).
//! 3. Ordinary declaration-only subset: zero `comptime` expressions or unfolded consts, zero
//!    generic declarations or field defaults, zero field-walk templates, zero CLI/test roots,
//!    zero unresolved nominal identities, zero unavailable metadata/arenas.
//! 4. Unchanged on-disk external inputs (`faber.toml`, `faber.lock`, `norma`, selected libraries,
//!    search roots, negative lookups, template mounts) and unchanged effective policy digest.
//! 5. Verified unchanged `SemanticInterfaceDigest` (`#334`) for every provider, verified unchanged
//!    `ResolvedImportContract` (`#335`) for every skipped caller (allowing valid frontmatter
//!    `[routes]` only when the exact alias map matches the baseline), and verified package-wide
//!    route checks (`#336` `check_package_routes_from_summaries`).
//! 6. Verified cached HIR-only `.fab` transport document (`#338` `TransportReuseEvidence`) and
//!    blob present in the pinned generation manifest.
//!
//! NOTE on `#337` (E5): On `main`, `DeviceSourceBodies::from_producer` attaches
//! `Some(DeviceSourceBodies { helpers: { ... }, kernels: {} })` and `PureStaticV1` eligibility
//! proofs to ordinary `@ public` pure scalar functions even in non-device packages. This module
//! distinguishes genuine device/kernel modules (`has_kernels`, `@ nucleum`, `KernelBody`,
//! `InvalidEligibilityContract`) from plain runtime functions inside a verified kernel-free,
//! nucleum-free package — while still leaving `DeclarationSummary`, `semantic_digest`, and
//! `package_checks` untouched and failing closed conservatively whenever any module in the
//! package carries kernels, `@ nucleum`, or non-trivial device metadata.
//!
//! Skipped modules NEVER fabricate placeholder `AnalyzedModule` values.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use radix_module::hir::visit::{HirVisitor, walk_expr};
use radix_module::hir::{HirExpression, HirExpressionKind, HirItemKind, HirModule, HirParam};
use serde::{Deserialize, Serialize};

use super::digest::hash_str_map;
use super::package_record::{PersistedModuleEntry, PersistedProviderBinding};
use super::{
    ArtifactTier, DeclarationSummary, DigestFreshness, ImportContractEligibility,
    LiveProviderRequirement, LogicalModuleId, ModuleArtifactRecord, ModuleRouteFacts,
    PackageCheckFallbackReason, PackageCheckSummary, PackageInputFingerprint, PayloadEncoding,
    PinnedGeneration, ProviderCarriageMode, ResolvedImportContract, RouteModuleOrigin,
    SemanticInterfaceDigest, Sha256Hex, StoreContractError, SummaryCallable, SummaryEligibility,
    SummaryEligibilityProof, SummaryExportKind, SummaryFieldDefault, SummaryFieldWalkTemplateState,
    SummaryPackageCheckOutcome, SummaryParam, SummaryStructField, TransportReuseEvidence,
    UnsupportedSeamReason, check_package_routes_from_summaries, compute_semantic_digest,
    hash_len_prefixed_str, validate_non_empty_field, validate_normalized_source_path,
};
use crate::route_table::RouteTable;

/// Schema version of [`FrontendSkipModuleEvidence`] and [`FrontendSkipLibraryFacts`].
pub const FRONTEND_SKIP_SCHEMA_VERSION: u32 = 1;

const FRONTEND_SKIP_MODULE_DOMAIN_V1: &[u8] = b"faber.ir-cache.frontend-skip-module.v1\0";
const FRONTEND_SKIP_LIBRARY_DOMAIN_V1: &[u8] = b"faber.ir-cache.frontend-skip-library.v1\0";
const FRONTEND_SKIP_DIGEST_ERROR_DOMAIN_V1: &[u8] =
    b"faber.ir-cache.frontend-skip-digest-error.v1\0";

/// Verified per-module frontend-skip evidence persisted alongside a [`PersistedModuleEntry`].
#[allow(clippy::struct_excessive_bools)] // WHY: each flag records an independent fail-closed eligibility gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrontendSkipModuleEvidence {
    /// Schema version ([`FRONTEND_SKIP_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// SHA-256 digest of the module's raw on-disk source bytes.
    pub source_sha256: Sha256Hex,
    /// Normalized package-relative POSIX source path.
    pub source_path: String,
    /// Portable filename encoded in `SourceIdentity.relative_path`.
    pub relative_path: String,
    /// Package module identity segments.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub module_segments: Vec<String>,
    /// Whether this module is the package entry module.
    pub is_entry: bool,
    /// Persisted declaration summary (`#333`).
    pub declaration_summary: DeclarationSummary,
    /// Verified semantic interface digest (`#334`) computed under the non-device subset rules.
    pub semantic_digest: SemanticInterfaceDigest,
    /// Persisted resolved import contract (`#335`).
    pub import_contract: ResolvedImportContract,
    /// Persisted package-check route facts (`#336`).
    pub route_facts: ModuleRouteFacts,
    /// Exact valid frontmatter `[routes]` alias map (empty when absent).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub frontmatter_routes: BTreeMap<String, String>,
    /// Whether `DeviceSourceBodies::has_kernels()` returned `true`.
    pub has_device_kernels: bool,
    /// Whether `@ nucleum` / device metadata was present (or collection failed).
    pub has_nucleum_items: bool,
    /// Whether any `HirExpressionKind::Comptime` or `is_kernel` function appeared in HIR.
    pub has_comptime: bool,
    /// Whether any generic declaration, field default, or field-walk template appeared.
    pub has_generic_or_default_decl: bool,
    /// Whether CLI program / mounted-command metadata was present.
    pub has_cli_metadata: bool,
    /// Whether the module is a `.proba` / test-section / test-function root.
    pub is_test_root: bool,
    /// Sorted public export names produced for this module.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub export_names: Vec<String>,
    /// Exact direct local import edges (`binding -> target_source_path`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub local_edges: BTreeMap<String, String>,
    /// Sorted external library provider bindings recorded in `package.json`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external_providers: Vec<PersistedProviderBinding>,
    /// Domain-separated SHA-256 digest binding every field above.
    pub evidence_digest: Sha256Hex,
}

impl FrontendSkipModuleEvidence {
    /// Construct validated evidence with a freshly computed `evidence_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field fails structural validation.
    pub fn build(mut evidence: Self) -> Result<Self, StoreContractError> {
        evidence.export_names.sort();
        evidence.export_names.dedup();
        evidence.external_providers.sort();
        evidence.evidence_digest = evidence.compute_digest()?;
        evidence.validate()?;
        Ok(evidence)
    }

    /// Validate structural invariants of all nested contracts and fields.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] for the first violated contract invariant.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != FRONTEND_SKIP_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: FRONTEND_SKIP_SCHEMA_VERSION,
            });
        }
        self.source_sha256.validate("frontend_skip.source_sha256")?;
        validate_normalized_source_path("frontend_skip.source_path", &self.source_path)?;
        validate_non_empty_field("frontend_skip.relative_path", &self.relative_path)?;
        for segment in &self.module_segments {
            validate_non_empty_field("frontend_skip.module_segments.segment", segment)?;
        }
        self.declaration_summary
            .validate()
            .map_err(|err| StoreContractError::InvalidManifest {
                detail: format!("invalid declaration_summary: {err}"),
            })?;
        self.semantic_digest
            .as_sha256()
            .validate("frontend_skip.semantic_digest")?;
        self.import_contract
            .validate()
            .map_err(|err| StoreContractError::InvalidManifest {
                detail: format!("invalid import_contract: {err}"),
            })?;
        for (alias, target) in &self.frontmatter_routes {
            validate_non_empty_field("frontend_skip.frontmatter_routes.alias", alias)?;
            validate_non_empty_field("frontend_skip.frontmatter_routes.target", target)?;
        }
        for (binding, target) in &self.local_edges {
            validate_non_empty_field("frontend_skip.local_edges.binding", binding)?;
            validate_normalized_source_path("frontend_skip.local_edges.target", target)?;
        }
        for provider in &self.external_providers {
            provider.validate()?;
        }
        self.evidence_digest
            .validate("frontend_skip.evidence_digest")?;
        Ok(())
    }

    /// Recompute the canonical domain-separated SHA-256 digest binding every field.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidEncoding`] if nested JSON serialization fails.
    pub fn compute_digest(&self) -> Result<Sha256Hex, StoreContractError> {
        let mut hasher = handroll::Sha256::new();
        hasher.update(FRONTEND_SKIP_MODULE_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, self.source_sha256.as_str());
        hash_len_prefixed_str(&mut hasher, &self.source_path);
        hash_len_prefixed_str(&mut hasher, &self.relative_path);
        hasher.update(&(self.module_segments.len() as u64).to_be_bytes());
        for segment in &self.module_segments {
            hash_len_prefixed_str(&mut hasher, segment);
        }
        hasher.update(&[
            u8::from(self.is_entry),
            u8::from(self.has_device_kernels),
            u8::from(self.has_nucleum_items),
            u8::from(self.has_comptime),
            u8::from(self.has_generic_or_default_decl),
            u8::from(self.has_cli_metadata),
            u8::from(self.is_test_root),
        ]);
        let summary_json = serde_json::to_string(&self.declaration_summary).map_err(|err| {
            StoreContractError::InvalidEncoding {
                detail: format!("failed to serialize declaration_summary for digest: {err}"),
            }
        })?;
        hash_len_prefixed_str(&mut hasher, &summary_json);
        hash_len_prefixed_str(&mut hasher, self.semantic_digest.as_str());
        hash_len_prefixed_str(&mut hasher, self.import_contract.digest.as_str());
        let route_json = serde_json::to_string(&self.route_facts).map_err(|err| {
            StoreContractError::InvalidEncoding {
                detail: format!("failed to serialize route_facts for digest: {err}"),
            }
        })?;
        hash_len_prefixed_str(&mut hasher, &route_json);
        hash_str_map(&mut hasher, &self.frontmatter_routes);
        hasher.update(&(self.export_names.len() as u64).to_be_bytes());
        for name in &self.export_names {
            hash_len_prefixed_str(&mut hasher, name);
        }
        hash_str_map(&mut hasher, &self.local_edges);
        let mut sorted_providers = self.external_providers.clone();
        sorted_providers.sort();
        hasher.update(&(sorted_providers.len() as u64).to_be_bytes());
        for provider in &sorted_providers {
            hash_len_prefixed_str(&mut hasher, &provider.binding);
            hasher.update(&[u8::from(provider.selective)]);
            hash_len_prefixed_str(&mut hasher, &provider.provider);
            hasher.update(&(provider.module.len() as u64).to_be_bytes());
            for segment in &provider.module {
                hash_len_prefixed_str(&mut hasher, segment);
            }
            hash_len_prefixed_str(&mut hasher, &provider.visibility);
        }
        Ok(Sha256Hex::from_hasher(hasher))
    }

    /// Verify that [`Self::evidence_digest`] matches the recomputed digest.
    ///
    /// # Errors
    ///
    /// Returns [`FrontendSkipMissReason::InvalidEvidence`] on encoding failure or
    /// [`FrontendSkipMissReason::EvidenceDigestMismatch`] on tampering or drift.
    pub fn verify_digest(&self) -> Result<(), FrontendSkipMissReason> {
        let expected =
            self.compute_digest()
                .map_err(|err| FrontendSkipMissReason::InvalidEvidence {
                    detail: err.to_string(),
                })?;
        if self.evidence_digest != expected {
            return Err(FrontendSkipMissReason::EvidenceDigestMismatch {
                source: self.source_path.clone(),
                expected,
                found: self.evidence_digest.clone(),
            });
        }
        Ok(())
    }

    pub(crate) fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self.compute_digest() {
            Ok(digest) => hash_len_prefixed_str(hasher, digest.as_str()),
            Err(err) => {
                // WHY: never substitute an empty string on encoding failure; use a domain-separated
                // error sentinel so callers fail closed instead of colliding digests.
                hasher.update(FRONTEND_SKIP_DIGEST_ERROR_DOMAIN_V1);
                hash_len_prefixed_str(hasher, &err.to_string());
            }
        }
        hash_len_prefixed_str(hasher, self.evidence_digest.as_str());
    }
}

/// Persisted library-level route and declaration facts needed to run
/// [`check_package_routes_from_summaries`] during frontend skipping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrontendSkipLibraryFacts {
    /// Schema version ([`FRONTEND_SKIP_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Library module route facts deduplicated by normalized interface path.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub library_modules: Vec<ModuleRouteFacts>,
    /// Library declaration summaries paired with `library_modules`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub library_summaries: Vec<DeclarationSummary>,
    /// Per-library-source kernel presence (`source_path -> has_kernels`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub library_has_device_kernels: BTreeMap<String, bool>,
    /// Per-library-source `comptime` presence (`source_path -> has_comptime`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub library_has_comptime: BTreeMap<String, bool>,
    /// Domain-separated SHA-256 digest binding every field above.
    pub facts_digest: Sha256Hex,
}

impl FrontendSkipLibraryFacts {
    /// Construct validated library facts with a freshly computed `facts_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any nested summary fails validation or digest encoding fails.
    pub fn build(
        library_modules: Vec<ModuleRouteFacts>,
        library_summaries: Vec<DeclarationSummary>,
        library_has_device_kernels: BTreeMap<String, bool>,
        library_has_comptime: BTreeMap<String, bool>,
    ) -> Result<Self, StoreContractError> {
        let mut facts = Self {
            schema_version: FRONTEND_SKIP_SCHEMA_VERSION,
            library_modules,
            library_summaries,
            library_has_device_kernels,
            library_has_comptime,
            facts_digest: Sha256Hex::of_bytes(b""),
        };
        facts.facts_digest = facts.compute_digest()?;
        facts.validate()?;
        Ok(facts)
    }

    /// Validate schema version, nested summaries, and digest format.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any invariant fails.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != FRONTEND_SKIP_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: FRONTEND_SKIP_SCHEMA_VERSION,
            });
        }
        for summary in &self.library_summaries {
            summary
                .validate()
                .map_err(|err| StoreContractError::InvalidManifest {
                    detail: format!("invalid library declaration_summary: {err}"),
                })?;
        }
        self.facts_digest.validate("frontend_skip.facts_digest")
    }

    /// Recompute the domain-separated SHA-256 digest over these library facts.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidEncoding`] if nested JSON serialization fails.
    pub fn compute_digest(&self) -> Result<Sha256Hex, StoreContractError> {
        let mut hasher = handroll::Sha256::new();
        hasher.update(FRONTEND_SKIP_LIBRARY_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        let modules_json = serde_json::to_string(&self.library_modules).map_err(|err| {
            StoreContractError::InvalidEncoding {
                detail: format!("failed to serialize library_modules for digest: {err}"),
            }
        })?;
        hash_len_prefixed_str(&mut hasher, &modules_json);
        let summaries_json = serde_json::to_string(&self.library_summaries).map_err(|err| {
            StoreContractError::InvalidEncoding {
                detail: format!("failed to serialize library_summaries for digest: {err}"),
            }
        })?;
        hash_len_prefixed_str(&mut hasher, &summaries_json);
        hasher.update(&(self.library_has_device_kernels.len() as u64).to_be_bytes());
        for (source, has_kernels) in &self.library_has_device_kernels {
            hash_len_prefixed_str(&mut hasher, source);
            hasher.update(&[u8::from(*has_kernels)]);
        }
        hasher.update(&(self.library_has_comptime.len() as u64).to_be_bytes());
        for (source, has_comptime) in &self.library_has_comptime {
            hash_len_prefixed_str(&mut hasher, source);
            hasher.update(&[u8::from(*has_comptime)]);
        }
        Ok(Sha256Hex::from_hasher(hasher))
    }

    /// Verify [`Self::facts_digest`].
    ///
    /// # Errors
    ///
    /// Returns [`FrontendSkipMissReason::InvalidEvidence`] on encoding failure or
    /// [`FrontendSkipMissReason::LibraryFactsDigestMismatch`] on tampering or drift.
    pub fn verify_digest(&self) -> Result<(), FrontendSkipMissReason> {
        let expected =
            self.compute_digest()
                .map_err(|err| FrontendSkipMissReason::InvalidEvidence {
                    detail: err.to_string(),
                })?;
        if self.facts_digest != expected {
            return Err(FrontendSkipMissReason::LibraryFactsDigestMismatch {
                expected,
                found: self.facts_digest.clone(),
            });
        }
        Ok(())
    }

    pub(crate) fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self.compute_digest() {
            Ok(digest) => hash_len_prefixed_str(hasher, digest.as_str()),
            Err(err) => {
                // WHY: never substitute an empty string on encoding failure; use a domain-separated
                // error sentinel so callers fail closed instead of colliding digests.
                hasher.update(FRONTEND_SKIP_DIGEST_ERROR_DOMAIN_V1);
                hash_len_prefixed_str(hasher, &err.to_string());
            }
        }
        hash_len_prefixed_str(hasher, self.facts_digest.as_str());
    }
}

/// Typed fail-closed reason why frontend skipping was refused for a module or package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrontendSkipMissReason {
    /// Current or baseline build emitted warnings or errors.
    WarningBearingBuild,
    /// No cached entry existed for this source path.
    NoCachedEntry {
        /// Package-relative source path.
        source: String,
    },
    /// Cached entry predates `#339` and carries no [`FrontendSkipModuleEvidence`].
    MissingEvidence {
        /// Package-relative source path.
        source: String,
    },
    /// Cached library facts were absent.
    MissingLibraryFacts,
    /// Cached evidence failed structural contract validation.
    InvalidEvidence {
        /// Validation error description.
        detail: String,
    },
    /// Cached module evidence digest disagreed with recomputed digest.
    EvidenceDigestMismatch {
        /// Package-relative source path.
        source: String,
        /// Recomputed digest.
        expected: Sha256Hex,
        /// Stored digest.
        found: Sha256Hex,
    },
    /// Cached library facts digest disagreed with recomputed digest.
    LibraryFactsDigestMismatch {
        /// Recomputed digest.
        expected: Sha256Hex,
        /// Stored digest.
        found: Sha256Hex,
    },
    /// Raw module source bytes changed compared to the baseline.
    SourceChanged {
        /// Package-relative source path.
        source: String,
    },
    /// Package module set changed (module added or removed).
    ModuleSetChanged,
    /// Non-local external package input (manifest, lock, norma, library, roots) changed.
    ExternalInputsChanged {
        /// First changed external input category.
        detail: String,
    },
    /// Effective policy digest, target, route, or encoding changed.
    PolicyMismatch,
    /// Package or module carries attested `@ nucleum` kernel source bodies.
    DeviceKernelPresent {
        /// Source path carrying kernels.
        source: String,
    },
    /// Package or module carries `@ nucleum` metadata.
    KernelMetadataPresent {
        /// Source path carrying `@ nucleum` metadata.
        source: String,
    },
    /// Module carries compile-time (`comptime` / `praefixum`) constructs.
    ComptimeConstructPresent {
        /// Source path carrying `comptime`.
        source: String,
    },
    /// Module exports generics, field defaults, or field-walk templates.
    GenericOrDefaultPresent {
        /// Source path carrying generic/default declaration.
        source: String,
    },
    /// Module carries CLI program or test-root metadata.
    CliOrTestMetadataPresent {
        /// Source path carrying CLI/test metadata.
        source: String,
    },
    /// Declaration summary reported a live-provider requirement outside the allowed non-device
    /// scalar subset.
    UnsupportedLiveRequirement {
        /// Source path reporting the requirement.
        source: String,
        /// Requirement debug label.
        detail: String,
    },
    /// Import contract reported an unsupported seam other than matched valid frontmatter routes.
    UnsupportedImportContract {
        /// Source path reporting the seam.
        source: String,
        /// Seam detail.
        detail: String,
    },
    /// Frontmatter `[routes]` alias map was invalid or differed from baseline.
    FrontmatterRoutesMismatch {
        /// Source path with mismatched frontmatter routes.
        source: String,
    },
    /// Provider's freshly computed [`SemanticInterfaceDigest`] disagreed with the baseline.
    SemanticDigestMismatch {
        /// Provider source path.
        source: String,
    },
    /// Freshly captured [`ResolvedImportContract`] disagreed with the baseline.
    ImportContractMismatch {
        /// Importer source path.
        source: String,
        /// Mismatch summary.
        detail: String,
    },
    /// Package-wide route checking required fallback.
    RouteCheckFallback {
        /// Fallback reason summary.
        detail: String,
    },
    /// Package-wide route checking emitted diagnostics.
    RouteCheckDiagnostics {
        /// Number of route diagnostics.
        count: usize,
    },
    /// Module lacks [`TransportReuseEvidence`] or mismatches active wire parameters.
    MissingTransportEvidence {
        /// Module source path.
        source: String,
    },
    /// Pinned generation manifest lacked the HIR artifact for a skipped module.
    MissingArtifact {
        /// Module source path.
        source: String,
    },
    /// Reading or verifying a skipped module's cached blob failed.
    BlobVerificationFailed {
        /// Module source path.
        source: String,
        /// Failure detail.
        detail: String,
    },
    /// A freshly analyzed caller depended on an already-skipped provider without a live
    /// `FileInterface` arena.
    FreshCallerRequiresSkippedProvider {
        /// Freshly analyzed caller source path.
        caller: String,
        /// Earlier skipped provider source path.
        provider: String,
    },
    /// On-demand lazy body reload of a demanded unchanged provider failed closed (`#344`).
    LazyReloadFailed {
        /// Demanded provider source path.
        source: String,
        /// Failure detail.
        detail: String,
    },
    /// Module local edges changed compared to baseline.
    LocalEdgesChanged {
        /// Module source path.
        source: String,
    },
    /// Module external provider bindings changed compared to baseline.
    ExternalProvidersChanged {
        /// Module source path.
        source: String,
    },
    /// Module export surface changed compared to baseline.
    ExportSurfaceChanged {
        /// Module source path.
        source: String,
    },
    /// Module segments or entry status changed compared to baseline.
    ModuleIdentityChanged {
        /// Module source path.
        source: String,
    },
    /// No module ended up skipped (all modules needed fresh analysis).
    NoModulesSkipped,
    /// Template/default dependency evidence triggered a conservative cold-path miss (`#346`, `#602`).
    TemplateDepsConservativeMiss {
        /// Structured reason forcing the cold path.
        detail: String,
    },
    /// Unexpected internal analysis state forced safe fallback.
    InvalidAnalysisOutcome {
        /// Detail string.
        detail: String,
    },
}

impl fmt::Display for FrontendSkipMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WarningBearingBuild => f.write_str("warning-bearing or error-bearing build"),
            Self::NoCachedEntry { source } => write!(f, "no cached module entry for `{source}`"),
            Self::MissingEvidence { source } => {
                write!(f, "module `{source}` lacks frontend-skip evidence")
            }
            Self::MissingLibraryFacts => f.write_str("baseline lacks frontend-skip library facts"),
            Self::InvalidEvidence { detail } => {
                write!(f, "invalid frontend-skip evidence: {detail}")
            }
            Self::EvidenceDigestMismatch {
                source,
                expected,
                found,
            } => write!(
                f,
                "frontend-skip evidence digest mismatch for `{source}`: expected `{expected}`, found `{found}`"
            ),
            Self::LibraryFactsDigestMismatch { expected, found } => write!(
                f,
                "frontend-skip library facts digest mismatch: expected `{expected}`, found `{found}`"
            ),
            Self::SourceChanged { source } => write!(f, "source changed for `{source}`"),
            Self::ModuleSetChanged => f.write_str("package module set changed"),
            Self::ExternalInputsChanged { detail } => {
                write!(f, "external package input changed: {detail}")
            }
            Self::PolicyMismatch => f.write_str("policy, route, target, or encoding mismatch"),
            Self::DeviceKernelPresent { source } => {
                write!(f, "device kernel present in `{source}`")
            }
            Self::KernelMetadataPresent { source } => {
                write!(f, "@ kernel metadata present in `{source}`")
            }
            Self::ComptimeConstructPresent { source } => {
                write!(f, "comptime construct present in `{source}`")
            }
            Self::GenericOrDefaultPresent { source } => {
                write!(
                    f,
                    "generic, field default, or field-walk template present in `{source}`"
                )
            }
            Self::CliOrTestMetadataPresent { source } => {
                write!(f, "CLI or test metadata present in `{source}`")
            }
            Self::UnsupportedLiveRequirement { source, detail } => {
                write!(f, "unsupported live requirement in `{source}`: {detail}")
            }
            Self::UnsupportedImportContract { source, detail } => {
                write!(f, "unsupported import contract in `{source}`: {detail}")
            }
            Self::FrontmatterRoutesMismatch { source } => {
                write!(f, "frontmatter routes changed or invalid in `{source}`")
            }
            Self::SemanticDigestMismatch { source } => {
                write!(f, "semantic interface digest changed for `{source}`")
            }
            Self::ImportContractMismatch { source, detail } => {
                write!(f, "import contract changed for `{source}`: {detail}")
            }
            Self::RouteCheckFallback { detail } => {
                write!(f, "package route check fell back: {detail}")
            }
            Self::RouteCheckDiagnostics { count } => {
                write!(f, "package route check emitted {count} diagnostic(s)")
            }
            Self::MissingTransportEvidence { source } => {
                write!(
                    f,
                    "module `{source}` lacks compatible transport reuse evidence"
                )
            }
            Self::MissingArtifact { source } => {
                write!(f, "pinned generation missing HIR artifact for `{source}`")
            }
            Self::BlobVerificationFailed { source, detail } => {
                write!(
                    f,
                    "cached blob verification failed for `{source}`: {detail}"
                )
            }
            Self::FreshCallerRequiresSkippedProvider { caller, provider } => write!(
                f,
                "fresh caller `{caller}` requires live interface for skipped provider `{provider}`"
            ),
            Self::LazyReloadFailed { source, detail } => write!(
                f,
                "lazy body reload failed for provider `{source}`: {detail}"
            ),
            Self::LocalEdgesChanged { source } => {
                write!(f, "direct local import edges changed for `{source}`")
            }
            Self::ExternalProvidersChanged { source } => {
                write!(f, "external providers changed for `{source}`")
            }
            Self::ExportSurfaceChanged { source } => {
                write!(f, "export surface changed for `{source}`")
            }
            Self::ModuleIdentityChanged { source } => {
                write!(f, "module segments or entry flag changed for `{source}`")
            }
            Self::NoModulesSkipped => f.write_str("no modules were eligible to skip"),
            Self::TemplateDepsConservativeMiss { detail } => {
                write!(f, "template dependency conservative miss: {detail}")
            }
            Self::InvalidAnalysisOutcome { detail } => {
                write!(f, "frontend skip aborted: {detail}")
            }
        }
    }
}

/// Verified per-module baseline entry supplied to incremental package analysis.
#[derive(Debug, Clone)]
pub struct FrontendSkipBaselineModule {
    /// Verified `#339` frontend-skip evidence.
    pub evidence: FrontendSkipModuleEvidence,
    /// Verified `#338` transport reuse evidence.
    pub transport_reuse: TransportReuseEvidence,
    /// Manifest artifact record handle for reading the cached `.fab` blob.
    pub artifact: ModuleArtifactRecord,
}

/// Verified package-level baseline backing summary-driven frontend skipping (F2, #339).
#[derive(Debug, Clone)]
pub struct FrontendSkipBaseline {
    /// Baseline input fingerprint guarding external inputs (`manifest`, `lock`, `norma`, libs).
    pub input_fingerprint: PackageInputFingerprint,
    /// Effective policy digest active for the baseline generation.
    pub policy_digest: Sha256Hex,
    /// Active transport wire encoding (`Text` or `CompactText`).
    pub encoding: PayloadEncoding,
    /// Active HIR wire schema version.
    pub hir_schema_version: u32,
    /// Active wire shape hash for legacy schema-169 artifacts.
    ///
    /// Canonical HIR `format 1` retires `wire_shape_hash` from the external wire contract;
    /// internal cache soundness remains fail-closed on `policy_digest` (which binds
    /// `producer_build_identity`) plus `hir_schema_version` and `encoding`, without requiring
    /// a non-zero external wire hash (`0` is accepted for canonical format-1 keys).
    pub wire_shape_hash: u64,
    /// Active host-float widening flag.
    pub host_float_widen: bool,
    /// Active provider carriage mode (`OmitCarried` required for F2 v1).
    pub carriage_mode: ProviderCarriageMode,
    /// Whether the target plugin declared exact-rational support.
    pub supports_rational: bool,
    /// Whether the baseline passed exact-rational rejection checks.
    pub rational_checked: bool,
    /// Per-local-source baseline entries keyed by normalized package-relative source path.
    pub modules: BTreeMap<String, FrontendSkipBaselineModule>,
    /// Verified library route facts and summaries.
    pub library_facts: FrontendSkipLibraryFacts,
    /// Optional verified G2 template/field-walk/default dependency snapshot (`#346`, `#602`).
    ///
    /// Required whenever any local module in the baseline declares generics, field defaults,
    /// parameter defaults, or a `field_walk_template`.
    pub template_deps: Option<super::template_deps::PackageTemplateDeps>,
}

impl FrontendSkipBaseline {
    /// Construct a baseline from a pinned generation's admission record after verifying digests
    /// and wire parameters.
    ///
    /// # Errors
    ///
    /// Returns [`FrontendSkipMissReason`] if the baseline lacks evidence, failed admission, has
    /// tampered digests, or disagrees with live wire parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn from_pinned_record(
        pinned: &PinnedGeneration,
        input_fingerprint: &PackageInputFingerprint,
        policy_digest: &Sha256Hex,
        encoding: PayloadEncoding,
        hir_schema_version: u32,
        wire_shape_hash: u64,
        host_float_widen: bool,
        supports_rational: bool,
        warning_free: bool,
        hir_validated: bool,
        rational_checked: bool,
        rational_supported: bool,
        entries: &[PersistedModuleEntry],
        library_facts: Option<&FrontendSkipLibraryFacts>,
    ) -> Result<Self, FrontendSkipMissReason> {
        Self::from_pinned_record_with_replay(
            pinned,
            input_fingerprint,
            policy_digest,
            encoding,
            hir_schema_version,
            wire_shape_hash,
            host_float_widen,
            supports_rational,
            warning_free,
            false,
            hir_validated,
            rational_checked,
            rational_supported,
            entries,
            library_facts,
        )
    }

    /// Like [`Self::from_pinned_record`], allowing a warning-bearing baseline only when
    /// `diagnostic_replay_verified` proves a complete, validated replay record is bound (`#600`).
    ///
    /// # Errors
    ///
    /// Returns [`FrontendSkipMissReason`] if the baseline lacks evidence, failed admission, has
    /// tampered digests, or disagrees with live wire parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn from_pinned_record_with_replay(
        pinned: &PinnedGeneration,
        input_fingerprint: &PackageInputFingerprint,
        policy_digest: &Sha256Hex,
        encoding: PayloadEncoding,
        hir_schema_version: u32,
        wire_shape_hash: u64,
        host_float_widen: bool,
        supports_rational: bool,
        warning_free: bool,
        diagnostic_replay_verified: bool,
        hir_validated: bool,
        rational_checked: bool,
        rational_supported: bool,
        entries: &[PersistedModuleEntry],
        library_facts: Option<&FrontendSkipLibraryFacts>,
    ) -> Result<Self, FrontendSkipMissReason> {
        Self::from_pinned_record_with_replay_and_template_deps(
            pinned,
            input_fingerprint,
            policy_digest,
            encoding,
            hir_schema_version,
            wire_shape_hash,
            host_float_widen,
            supports_rational,
            warning_free,
            diagnostic_replay_verified,
            hir_validated,
            rational_checked,
            rational_supported,
            entries,
            library_facts,
            None,
        )
    }

    /// Like [`Self::from_pinned_record_with_replay`], additionally admitting local modules with
    /// generic functions/types, `field_walk_template`s, struct field defaults, or parameter
    /// defaults when a verified, conservative-miss-free [`PackageTemplateDeps`] snapshot is bound
    /// (`#346`, `#602`).
    ///
    /// # Errors
    ///
    /// Returns [`FrontendSkipMissReason`] if the baseline lacks evidence, failed admission, has
    /// tampered digests, disagrees with live wire parameters, or carries conservative template
    /// misses.
    #[allow(clippy::too_many_arguments)]
    pub fn from_pinned_record_with_replay_and_template_deps(
        pinned: &PinnedGeneration,
        input_fingerprint: &PackageInputFingerprint,
        policy_digest: &Sha256Hex,
        encoding: PayloadEncoding,
        hir_schema_version: u32,
        wire_shape_hash: u64,
        host_float_widen: bool,
        supports_rational: bool,
        warning_free: bool,
        diagnostic_replay_verified: bool,
        hir_validated: bool,
        rational_checked: bool,
        rational_supported: bool,
        entries: &[PersistedModuleEntry],
        library_facts: Option<&FrontendSkipLibraryFacts>,
        template_deps: Option<super::template_deps::PackageTemplateDeps>,
    ) -> Result<Self, FrontendSkipMissReason> {
        if (!warning_free && !diagnostic_replay_verified) || !hir_validated {
            return Err(FrontendSkipMissReason::WarningBearingBuild);
        }
        if !supports_rational && (!rational_checked || rational_supported) {
            return Err(FrontendSkipMissReason::PolicyMismatch);
        }
        let Some(lib_facts) = library_facts else {
            return Err(FrontendSkipMissReason::MissingLibraryFacts);
        };
        lib_facts
            .validate()
            .map_err(|err| FrontendSkipMissReason::InvalidEvidence {
                detail: err.to_string(),
            })?;
        lib_facts.verify_digest()?;
        for (source, has_kernels) in &lib_facts.library_has_device_kernels {
            if *has_kernels {
                return Err(FrontendSkipMissReason::DeviceKernelPresent {
                    source: source.clone(),
                });
            }
        }
        for (source, has_comptime) in &lib_facts.library_has_comptime {
            if *has_comptime {
                return Err(FrontendSkipMissReason::ComptimeConstructPresent {
                    source: source.clone(),
                });
            }
        }
        let allow_template_deps = if let Some(deps) = &template_deps {
            deps.validate().map_err(|err| {
                FrontendSkipMissReason::TemplateDepsConservativeMiss {
                    detail: err.to_string(),
                }
            })?;
            if let Some(deps_policy) = &deps.policy_digest
                && deps_policy != policy_digest
            {
                return Err(FrontendSkipMissReason::PolicyMismatch);
            }
            if let Some(reason) = deps.first_miss_reason() {
                return Err(FrontendSkipMissReason::TemplateDepsConservativeMiss {
                    detail: reason.to_string(),
                });
            }
            true
        } else {
            false
        };

        for summary in &lib_facts.library_summaries {
            let Some(route_facts) = lib_facts
                .library_modules
                .iter()
                .find(|facts| facts.module == summary.module)
            else {
                return Err(FrontendSkipMissReason::InvalidEvidence {
                    detail: format!(
                        "library summary `{}` missing paired ModuleRouteFacts",
                        summary.module.canonical_label()
                    ),
                });
            };
            if route_facts.origin_kind != RouteModuleOrigin::Library {
                return Err(FrontendSkipMissReason::InvalidEvidence {
                    detail: format!(
                        "library summary `{}` paired with non-library ModuleRouteFacts",
                        summary.module.canonical_label()
                    ),
                });
            }
            let lib_key = &route_facts.source_path;
            let Some(&has_device_kernels) = lib_facts.library_has_device_kernels.get(lib_key)
            else {
                return Err(FrontendSkipMissReason::InvalidEvidence {
                    detail: format!("library `{lib_key}` missing kernel-presence flag"),
                });
            };
            let Some(&has_comptime) = lib_facts.library_has_comptime.get(lib_key) else {
                return Err(FrontendSkipMissReason::InvalidEvidence {
                    detail: format!("library `{lib_key}` missing comptime-presence flag"),
                });
            };
            if allow_template_deps {
                check_library_summary_eligible_with_template_deps(
                    summary,
                    has_device_kernels,
                    route_facts.unsupported.has_nucleum_items,
                    has_comptime,
                )?;
            } else {
                check_summary_eligible_for_non_device_skip(
                    summary,
                    has_device_kernels,
                    route_facts.unsupported.has_nucleum_items,
                    has_comptime,
                    summary_has_generic_or_default(summary),
                )?;
            }
        }

        let mut modules = BTreeMap::new();
        for entry in entries {
            let Some(evidence) = entry.frontend_skip.as_ref() else {
                return Err(FrontendSkipMissReason::MissingEvidence {
                    source: entry.source.clone(),
                });
            };
            evidence
                .validate()
                .map_err(|err| FrontendSkipMissReason::InvalidEvidence {
                    detail: err.to_string(),
                })?;
            evidence.verify_digest()?;
            if evidence.source_path != entry.source {
                return Err(FrontendSkipMissReason::InvalidEvidence {
                    detail: format!(
                        "frontend_skip source_path `{}` != entry source `{}`",
                        evidence.source_path, entry.source
                    ),
                });
            }
            if allow_template_deps {
                check_evidence_eligible_with_template_deps(evidence)?;
            } else {
                check_evidence_eligible(evidence)?;
            }
            let Some(transport_reuse) = entry.transport_reuse.as_ref() else {
                return Err(FrontendSkipMissReason::MissingTransportEvidence {
                    source: entry.source.clone(),
                });
            };
            transport_reuse
                .validate()
                .map_err(|err| FrontendSkipMissReason::InvalidEvidence {
                    detail: err.to_string(),
                })?;
            transport_reuse.verify_digest().map_err(|err| {
                FrontendSkipMissReason::InvalidEvidence {
                    detail: err.to_string(),
                }
            })?;
            let key = &transport_reuse.key;
            if key.encoding != encoding
                || key.tier != ArtifactTier::Hir
                || key.hir_schema_version != hir_schema_version
                || key.wire_shape_hash != wire_shape_hash
                || key.host_float_widen != host_float_widen
                || key.supports_rational != supports_rational
                || key.policy_digest != *policy_digest
                || key.carriage_mode != ProviderCarriageMode::OmitCarried
            {
                return Err(FrontendSkipMissReason::PolicyMismatch);
            }
            let Some(artifact) = pinned.manifest().artifacts.iter().find(|candidate| {
                candidate.module.source_path == entry.source
                    && candidate.tier == ArtifactTier::Hir
                    && candidate.payload_digest == entry.payload_digest
            }) else {
                return Err(FrontendSkipMissReason::MissingArtifact {
                    source: entry.source.clone(),
                });
            };
            modules.insert(
                entry.source.clone(),
                FrontendSkipBaselineModule {
                    evidence: evidence.clone(),
                    transport_reuse: transport_reuse.clone(),
                    artifact: artifact.clone(),
                },
            );
        }

        Ok(Self {
            input_fingerprint: input_fingerprint.clone(),
            policy_digest: policy_digest.clone(),
            encoding,
            hir_schema_version,
            wire_shape_hash,
            host_float_widen,
            carriage_mode: ProviderCarriageMode::OmitCarried,
            supports_rational,
            rational_checked,
            modules,
            library_facts: lib_facts.clone(),
            template_deps,
        })
    }
}

/// Confirm that every non-local input (`manifest`, `lock`, `package_data_files`, `templates`,
/// `search_roots`, `declared_dependencies`, `dependency_aliases`, `selected_libraries`,
/// `negative_lookups`, `norma_identity`) matches the baseline fingerprint exactly.
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason::ExternalInputsChanged`] for the first difference.
pub fn validate_external_inputs_unchanged(
    baseline: &PackageInputFingerprint,
    live: &PackageInputFingerprint,
    package_root: &std::path::Path,
) -> Result<(), FrontendSkipMissReason> {
    if baseline.package != live.package {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "package identity changed".to_owned(),
        });
    }
    if baseline.include_proba != live.include_proba {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "include_proba changed".to_owned(),
        });
    }
    if baseline.manifest_backed != live.manifest_backed
        || baseline.explicit_file_input != live.explicit_file_input
        || baseline.source_root != live.source_root
        || baseline.entry_path != live.entry_path
    {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "package layout or entry path changed".to_owned(),
        });
    }
    if baseline.manifest_file != live.manifest_file {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "faber.toml changed".to_owned(),
        });
    }
    if baseline.lock_file != live.lock_file {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "faber.lock changed".to_owned(),
        });
    }
    if baseline.package_data_files != live.package_data_files {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "package data files changed".to_owned(),
        });
    }
    if baseline.templates.len() != live.templates.len() {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "template mounts changed".to_owned(),
        });
    }
    for (name, base_mount) in &baseline.templates {
        let Some(live_mount) = live.templates.get(name) else {
            return Err(FrontendSkipMissReason::ExternalInputsChanged {
                detail: format!("template mount `{name}` removed"),
            });
        };
        if base_mount.root_path != live_mount.root_path
            || base_mount.exists != live_mount.exists
            || base_mount.files.len() != live_mount.files.len()
        {
            return Err(FrontendSkipMissReason::ExternalInputsChanged {
                detail: format!("template mount `{name}` layout changed"),
            });
        }
        for (rel, base_digest) in &base_mount.files {
            let Some(live_digest) = live_mount.files.get(rel) else {
                return Err(FrontendSkipMissReason::ExternalInputsChanged {
                    detail: format!("template mount `{name}` file `{rel}` removed"),
                });
            };
            if base_digest != live_digest {
                // Allow content edits only when the exact template file resolves inside
                // `package_root` to a tracked local package source file with matching digests.
                let pkg_root_norm = crate::paths::normalize_path(package_root);
                let tracked_match =
                    if base_mount.root_path == super::input_fingerprint::EXTERNAL_TEMPLATE_ROOT {
                        false
                    } else {
                        let full_path = crate::paths::normalize_path(
                            &pkg_root_norm.join(&base_mount.root_path).join(rel),
                        );
                        let pkg_rel = full_path.strip_prefix(&pkg_root_norm).ok().map(|p| {
                            p.components()
                                .filter_map(|c| match c {
                                    std::path::Component::Normal(part) => part.to_str(),
                                    _ => None,
                                })
                                .collect::<Vec<_>>()
                                .join("/")
                        });
                        pkg_rel.as_deref().is_some_and(|key| {
                            baseline.source_files.get(key) == Some(base_digest)
                                && live.source_files.get(key) == Some(live_digest)
                        })
                    };
                if !tracked_match {
                    return Err(FrontendSkipMissReason::ExternalInputsChanged {
                        detail: format!("template mount `{name}` external file `{rel}` changed"),
                    });
                }
            }
        }
    }
    if baseline.search_roots != live.search_roots {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "library search roots changed".to_owned(),
        });
    }
    if baseline.declared_dependencies != live.declared_dependencies
        || baseline.dependency_aliases != live.dependency_aliases
    {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "dependency declarations changed".to_owned(),
        });
    }
    if baseline.selected_libraries != live.selected_libraries {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "selected external libraries changed".to_owned(),
        });
    }
    if baseline.negative_lookups != live.negative_lookups {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "negative import lookup state changed".to_owned(),
        });
    }
    if baseline.norma_identity != live.norma_identity {
        return Err(FrontendSkipMissReason::ExternalInputsChanged {
            detail: "Norma stdlib identity changed".to_owned(),
        });
    }
    Ok(())
}

/// Walk `hir` looking for `comptime` (`praefixum`) expressions or `@ nucleum` kernel functions.
#[must_use]
pub fn has_hir_comptime_or_kernel(hir: &HirModule) -> (bool, bool) {
    struct Scan {
        has_comptime: bool,
        has_kernel: bool,
    }
    impl HirVisitor for Scan {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Comptime(_)) {
                self.has_comptime = true;
                return;
            }
            if !self.has_comptime {
                walk_expr(self, expr);
            }
        }
    }
    let mut scan = Scan {
        has_comptime: false,
        has_kernel: false,
    };
    for item in &hir.items {
        if let HirItemKind::Function(function) = &item.kind
            && function.is_kernel
        {
            scan.has_kernel = true;
        }
    }
    scan.visit_program(hir);
    (scan.has_comptime, scan.has_kernel)
}

/// Walk `hir` looking for any callable parameter carrying a default expression (`vel`).
#[must_use]
pub fn has_hir_param_defaults(hir: &HirModule) -> bool {
    struct Scan {
        has_param_default: bool,
    }
    impl HirVisitor for Scan {
        fn visit_param(&mut self, param: &HirParam) {
            if param.default.is_some() {
                self.has_param_default = true;
            }
        }
    }
    let mut scan = Scan {
        has_param_default: false,
    };
    scan.visit_program(hir);
    scan.has_param_default
}

fn param_has_default(param: &SummaryParam) -> bool {
    param.has_default || (param.optional && !param.sponte)
}

fn callable_has_generic_or_device(callable: &SummaryCallable) -> bool {
    !callable.type_params.is_empty()
        || !callable.tensor_edge_policy_requirements.is_empty()
        || callable.device.is_some()
        || callable.params.iter().any(param_has_default)
}

fn field_has_default(field: &SummaryStructField) -> bool {
    field.default_state != SummaryFieldDefault::Absent
}

/// Return `true` if any exported declaration in `summary` carries generic parameters, field
/// defaults, or a field-walk template.
#[must_use]
pub fn summary_has_generic_or_default(summary: &DeclarationSummary) -> bool {
    for export in summary.exports.values() {
        match &export.kind {
            SummaryExportKind::Function {
                callable,
                field_walk_template,
                ..
            } => {
                if callable_has_generic_or_device(callable)
                    || *field_walk_template != SummaryFieldWalkTemplateState::Absent
                {
                    return true;
                }
            }
            SummaryExportKind::TypeAlias { alias, .. } => {
                if !alias.params.is_empty() {
                    return true;
                }
            }
            SummaryExportKind::Struct { structure, .. } => {
                if !structure.params.is_empty()
                    || structure.fields.iter().any(field_has_default)
                    || structure
                        .methods
                        .iter()
                        .any(|m| callable_has_generic_or_device(&m.callable))
                {
                    return true;
                }
            }
            SummaryExportKind::Enum { nominal, .. }
            | SummaryExportKind::Interface { nominal, .. } => {
                if !nominal.params.is_empty()
                    || nominal.shared_fields.iter().any(field_has_default)
                    || nominal
                        .variants
                        .iter()
                        .any(|variant| variant.fields.iter().any(field_has_default))
                    || nominal
                        .methods
                        .iter()
                        .any(|m| callable_has_generic_or_device(&m.callable))
                {
                    return true;
                }
            }
            SummaryExportKind::Const { .. } | SummaryExportKind::Space { .. } => {
                // Exported constants and computational spaces require live provider facts outside
                // the plain runtime function subset.
                return true;
            }
        }
    }
    false
}

/// Return `true` when `requirement` is only the harmless empty-kernel producer metadata emitted
/// by `DeviceSourceBodies::from_producer` / `PureStaticV1` for ordinary scalar functions in a
/// verified kernel-free, nucleum-free package (`#337` E5 insight).
#[must_use]
const fn is_benign_non_device_requirement(requirement: &LiveProviderRequirement) -> bool {
    matches!(
        requirement,
        LiveProviderRequirement::DeviceSourceBodies
            | LiveProviderRequirement::EligibilityProofBody {
                proof: SummaryEligibilityProof::PureStaticV1,
                ..
            }
    )
}

/// Validate that `summary` falls strictly inside the warning-free, non-device, declaration-only
/// ordinary-function subset.
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason`] on any kernel, `@ nucleum`, `comptime`, generic, default,
/// or unsupported live-provider requirement.
pub fn check_summary_eligible_for_non_device_skip(
    summary: &DeclarationSummary,
    has_device_kernels: bool,
    has_nucleum_items: bool,
    has_comptime: bool,
    has_generic_or_default_decl: bool,
) -> Result<(), FrontendSkipMissReason> {
    let source = &summary.module.source_path;
    if has_device_kernels {
        return Err(FrontendSkipMissReason::DeviceKernelPresent {
            source: source.clone(),
        });
    }
    if has_nucleum_items {
        return Err(FrontendSkipMissReason::KernelMetadataPresent {
            source: source.clone(),
        });
    }
    if has_comptime {
        return Err(FrontendSkipMissReason::ComptimeConstructPresent {
            source: source.clone(),
        });
    }
    if has_generic_or_default_decl {
        return Err(FrontendSkipMissReason::GenericOrDefaultPresent {
            source: source.clone(),
        });
    }
    for reason in summary.eligibility.reasons() {
        if !is_benign_non_device_requirement(reason) {
            return Err(FrontendSkipMissReason::UnsupportedLiveRequirement {
                source: source.clone(),
                detail: format!("{reason:?}"),
            });
        }
    }
    Ok(())
}

/// Return `true` when `requirement` is a template or field-default requirement tracked by G2
/// [`PackageTemplateDeps`](super::template_deps::PackageTemplateDeps) (`#346`, `#602`).
#[must_use]
const fn is_template_deps_tracked_requirement(requirement: &LiveProviderRequirement) -> bool {
    matches!(
        requirement,
        LiveProviderRequirement::FieldWalkTemplateBody {
            has_portable_template: true,
            ..
        } | LiveProviderRequirement::FieldDefaultBody { .. }
    )
}

/// Return `true` when `requirement` is safe to retain on a verified-unchanged external library
/// module (`RouteModuleOrigin::Library`) while G2 template/default tracking is active.
///
/// WHY: External library modules (including Norma modules such as `norma:sink` and
/// `norma:console`) are never skipped locally and are pinned by `selected_libraries` and
/// `norma_identity`, which [`validate_external_inputs_unchanged`] verifies before any local module
/// is skipped. Kernel, `@ nucleum`, `comptime`, invalid-contract, and unknown requirements remain
/// strictly refused.
#[must_use]
const fn is_pinned_library_allowed_requirement(requirement: &LiveProviderRequirement) -> bool {
    is_benign_non_device_requirement(requirement)
        || is_template_deps_tracked_requirement(requirement)
        || matches!(
            requirement,
            LiveProviderRequirement::UnfoldedConstBody { .. }
        )
}

/// Validate a pinned external library module's [`DeclarationSummary`] when G2
/// [`PackageTemplateDeps`](super::template_deps::PackageTemplateDeps) tracking is active.
///
/// Admits library-declared generics, field/parameter defaults, portable `field_walk_template`s,
/// and unfolded exported constants (such as `norma:console`'s `out`/`err` sink handles) because
/// external library inputs are pinned unchanged across incremental runs. Refuses any device kernel,
/// `@ nucleum` metadata, `comptime` construct, invalid eligibility contract, non-portable
/// template, or other live requirement.
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason`] on any disallowed flag or live-provider requirement.
pub fn check_library_summary_eligible_with_template_deps(
    summary: &DeclarationSummary,
    has_device_kernels: bool,
    has_nucleum_items: bool,
    has_comptime: bool,
) -> Result<(), FrontendSkipMissReason> {
    let source = &summary.module.source_path;
    if has_device_kernels {
        return Err(FrontendSkipMissReason::DeviceKernelPresent {
            source: source.clone(),
        });
    }
    if has_nucleum_items {
        return Err(FrontendSkipMissReason::KernelMetadataPresent {
            source: source.clone(),
        });
    }
    if has_comptime {
        return Err(FrontendSkipMissReason::ComptimeConstructPresent {
            source: source.clone(),
        });
    }
    for reason in summary.eligibility.reasons() {
        if !is_pinned_library_allowed_requirement(reason) {
            return Err(FrontendSkipMissReason::UnsupportedLiveRequirement {
                source: source.clone(),
                detail: format!("{reason:?}"),
            });
        }
    }
    Ok(())
}

/// Validate that `summary` falls inside the warning-free, non-device subset, optionally admitting
/// generics, field defaults, parameter defaults, and portable `field_walk_template`s when G2
/// [`PackageTemplateDeps`](super::template_deps::PackageTemplateDeps) tracking is active.
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason`] on any kernel, `@ nucleum`, `comptime`, unavailable
/// template body, or unsupported live-provider requirement.
pub fn check_summary_eligible_with_template_deps(
    summary: &DeclarationSummary,
    has_device_kernels: bool,
    has_nucleum_items: bool,
    has_comptime: bool,
    _has_generic_or_default_decl: bool,
) -> Result<(), FrontendSkipMissReason> {
    let source = &summary.module.source_path;
    if has_device_kernels {
        return Err(FrontendSkipMissReason::DeviceKernelPresent {
            source: source.clone(),
        });
    }
    if has_nucleum_items {
        return Err(FrontendSkipMissReason::KernelMetadataPresent {
            source: source.clone(),
        });
    }
    if has_comptime {
        return Err(FrontendSkipMissReason::ComptimeConstructPresent {
            source: source.clone(),
        });
    }
    for reason in summary.eligibility.reasons() {
        if !is_benign_non_device_requirement(reason)
            && !is_template_deps_tracked_requirement(reason)
        {
            return Err(FrontendSkipMissReason::UnsupportedLiveRequirement {
                source: source.clone(),
                detail: format!("{reason:?}"),
            });
        }
    }
    Ok(())
}

/// Verify that a module's [`FrontendSkipModuleEvidence`] satisfies F2 eligibility gates while
/// admitting G2-tracked generic/default/field-walk declarations (`#346`, `#602`).
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason`] on any unsupported flag, requirement, or import seam.
pub fn check_evidence_eligible_with_template_deps(
    evidence: &FrontendSkipModuleEvidence,
) -> Result<(), FrontendSkipMissReason> {
    let source = &evidence.source_path;
    if evidence.has_cli_metadata || evidence.is_test_root {
        return Err(FrontendSkipMissReason::CliOrTestMetadataPresent {
            source: source.clone(),
        });
    }
    check_summary_eligible_with_template_deps(
        &evidence.declaration_summary,
        evidence.has_device_kernels,
        evidence.has_nucleum_items,
        evidence.has_comptime,
        evidence.has_generic_or_default_decl,
    )?;
    check_import_contract_eligible(
        source,
        &evidence.import_contract,
        &evidence.frontmatter_routes,
    )
}

/// Verify that a module's [`FrontendSkipModuleEvidence`] satisfies every F2 eligibility gate.
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason`] on any unsupported flag, requirement, or import seam.
pub fn check_evidence_eligible(
    evidence: &FrontendSkipModuleEvidence,
) -> Result<(), FrontendSkipMissReason> {
    let source = &evidence.source_path;
    if evidence.has_cli_metadata || evidence.is_test_root {
        return Err(FrontendSkipMissReason::CliOrTestMetadataPresent {
            source: source.clone(),
        });
    }
    check_summary_eligible_for_non_device_skip(
        &evidence.declaration_summary,
        evidence.has_device_kernels,
        evidence.has_nucleum_items,
        evidence.has_comptime,
        evidence.has_generic_or_default_decl,
    )?;
    check_import_contract_eligible(
        source,
        &evidence.import_contract,
        &evidence.frontmatter_routes,
    )
}

/// Verify that `contract` is either fully [`ImportContractEligibility::Supported`] or carries
/// ONLY `CustomFrontmatterRoutes` matching a validated non-error `frontmatter_routes` map.
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason`] for any other unsupported import seam.
pub fn check_import_contract_eligible(
    source: &str,
    contract: &ResolvedImportContract,
    frontmatter_routes: &BTreeMap<String, String>,
) -> Result<(), FrontendSkipMissReason> {
    match &contract.eligibility {
        ImportContractEligibility::Eligible => Ok(()),
        ImportContractEligibility::Unsupported { reasons } => {
            for reason in reasons {
                match reason {
                    UnsupportedSeamReason::CustomFrontmatterRoutes { count }
                        if !frontmatter_routes.is_empty() && frontmatter_routes.len() == *count => {
                    }
                    UnsupportedSeamReason::CustomFrontmatterRoutes { .. } => {
                        return Err(FrontendSkipMissReason::FrontmatterRoutesMismatch {
                            source: source.to_owned(),
                        });
                    }
                    other => {
                        return Err(FrontendSkipMissReason::UnsupportedImportContract {
                            source: source.to_owned(),
                            detail: format!("{other:?}"),
                        });
                    }
                }
            }
            Ok(())
        }
    }
}

/// Compute the `#334` [`SemanticInterfaceDigest`] for `summary` after proving it belongs strictly
/// to the kernel-free, nucleum-free, non-comptime, non-generic declaration-only subset.
///
/// Strips ONLY [`LiveProviderRequirement::DeviceSourceBodies`] and
/// `EligibilityProofBody { proof: PureStaticV1 }` from a local clone before calling
/// [`compute_semantic_digest`], leaving `summary` itself and every callable's `eligibility` field
/// intact (so changing a body from pure-static to impure STILL changes the digest!).
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason`] if `summary` is ineligible or digest computation returns
/// [`DigestFreshness::Unprovable`].
pub fn compute_non_device_semantic_digest(
    summary: &DeclarationSummary,
    has_device_kernels: bool,
    has_nucleum_items: bool,
    has_comptime: bool,
    has_generic_or_default_decl: bool,
) -> Result<SemanticInterfaceDigest, FrontendSkipMissReason> {
    check_summary_eligible_for_non_device_skip(
        summary,
        has_device_kernels,
        has_nucleum_items,
        has_comptime,
        has_generic_or_default_decl,
    )?;
    let sanitized = strip_benign_non_device_eligibility(summary);
    match compute_semantic_digest(&sanitized) {
        DigestFreshness::Provable(digest) => Ok(digest),
        DigestFreshness::Unprovable(reason) => {
            Err(FrontendSkipMissReason::UnsupportedLiveRequirement {
                source: summary.module.source_path.clone(),
                detail: format!("{reason:?}"),
            })
        }
    }
}

/// Like [`compute_non_device_semantic_digest`], additionally admitting G2-tracked generic/default
/// and portable `field_walk_template` declarations when [`PackageTemplateDeps`](super::template_deps::PackageTemplateDeps)
/// separately tracks their bodies, transitive helpers, and default expressions (`#346`, `#602`).
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason`] if `summary` is ineligible or digest computation returns
/// [`DigestFreshness::Unprovable`].
pub fn compute_non_device_semantic_digest_with_template_deps(
    summary: &DeclarationSummary,
    has_device_kernels: bool,
    has_nucleum_items: bool,
    has_comptime: bool,
    has_generic_or_default_decl: bool,
) -> Result<SemanticInterfaceDigest, FrontendSkipMissReason> {
    check_summary_eligible_with_template_deps(
        summary,
        has_device_kernels,
        has_nucleum_items,
        has_comptime,
        has_generic_or_default_decl,
    )?;
    let sanitized = strip_benign_or_template_deps_eligibility(summary);
    match compute_semantic_digest(&sanitized) {
        DigestFreshness::Provable(digest) => Ok(digest),
        DigestFreshness::Unprovable(reason) => {
            Err(FrontendSkipMissReason::UnsupportedLiveRequirement {
                source: summary.module.source_path.clone(),
                detail: format!("{reason:?}"),
            })
        }
    }
}

fn strip_benign_or_template_deps_eligibility(summary: &DeclarationSummary) -> DeclarationSummary {
    let mut sanitized = summary.clone();
    if let SummaryEligibility::RequiresLiveProvider { reasons } = &sanitized.eligibility
        && reasons
            .iter()
            .all(|r| is_benign_non_device_requirement(r) || is_template_deps_tracked_requirement(r))
    {
        sanitized.eligibility = SummaryEligibility::SelfContained;
    }
    sanitized
}

fn strip_benign_non_device_eligibility(summary: &DeclarationSummary) -> DeclarationSummary {
    let mut sanitized = summary.clone();
    if let SummaryEligibility::RequiresLiveProvider { reasons } = &sanitized.eligibility
        && reasons.iter().all(is_benign_non_device_requirement)
    {
        sanitized.eligibility = SummaryEligibility::SelfContained;
    }
    sanitized
}

/// Run [`check_package_routes_from_summaries`] over a verified kernel-free, nucleum-free
/// package by clearing ONLY benign empty-kernel `DeviceSourceBodies` / `PureStaticV1` markers on
/// a local copy after asserting zero real kernels or device contracts exist anywhere in the
/// package (local or library).
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason`] on any kernel, `@ nucleum`, `FallbackRequired`, or route
/// diagnostic.
pub fn check_package_routes_for_non_device_skip(
    package_check: &PackageCheckSummary,
    has_device_kernels_by_source: &BTreeMap<String, bool>,
) -> Result<RouteTable, FrontendSkipMissReason> {
    check_package_routes_for_non_device_skip_inner(
        package_check,
        has_device_kernels_by_source,
        false,
    )
}

/// Like [`check_package_routes_for_non_device_skip`], additionally admitting G2-tracked template
/// and field-default live requirements when [`PackageTemplateDeps`](super::template_deps::PackageTemplateDeps)
/// is active (`#346`, `#602`).
///
/// # Errors
///
/// Returns [`FrontendSkipMissReason`] on any kernel, `@ nucleum`, `FallbackRequired`, or route
/// diagnostic.
pub fn check_package_routes_for_non_device_skip_with_template_deps(
    package_check: &PackageCheckSummary,
    has_device_kernels_by_source: &BTreeMap<String, bool>,
) -> Result<RouteTable, FrontendSkipMissReason> {
    check_package_routes_for_non_device_skip_inner(
        package_check,
        has_device_kernels_by_source,
        true,
    )
}

fn check_package_routes_for_non_device_skip_inner(
    package_check: &PackageCheckSummary,
    has_device_kernels_by_source: &BTreeMap<String, bool>,
    allow_template_deps: bool,
) -> Result<RouteTable, FrontendSkipMissReason> {
    let req_allowed = |req: &LiveProviderRequirement| {
        is_benign_non_device_requirement(req)
            || (allow_template_deps && is_template_deps_tracked_requirement(req))
    };
    let lib_req_allowed = |req: &LiveProviderRequirement, is_pinned_library: bool| {
        if allow_template_deps && is_pinned_library {
            is_pinned_library_allowed_requirement(req)
        } else {
            req_allowed(req)
        }
    };
    let local_module_ids: BTreeSet<&LogicalModuleId> = package_check
        .local_modules
        .iter()
        .map(|facts| &facts.module)
        .collect();
    let pinned_library_ids: BTreeSet<&LogicalModuleId> = package_check
        .library_modules
        .iter()
        .filter(|facts| {
            facts.origin_kind == RouteModuleOrigin::Library
                && !local_module_ids.contains(&facts.module)
        })
        .map(|facts| &facts.module)
        .collect();
    for facts in &package_check.local_modules {
        if has_device_kernels_by_source
            .get(&facts.source_path)
            .copied()
            .unwrap_or(false)
        {
            return Err(FrontendSkipMissReason::DeviceKernelPresent {
                source: facts.source_path.clone(),
            });
        }
        if facts.unsupported.has_nucleum_items {
            return Err(FrontendSkipMissReason::KernelMetadataPresent {
                source: facts.source_path.clone(),
            });
        }
        for req in &facts.unsupported.kernel_requirements {
            if !req_allowed(req) {
                return Err(FrontendSkipMissReason::UnsupportedLiveRequirement {
                    source: facts.source_path.clone(),
                    detail: format!("{req:?}"),
                });
            }
        }
    }
    for facts in &package_check.library_modules {
        if has_device_kernels_by_source
            .get(&facts.source_path)
            .copied()
            .unwrap_or(false)
        {
            return Err(FrontendSkipMissReason::DeviceKernelPresent {
                source: facts.source_path.clone(),
            });
        }
        if facts.unsupported.has_nucleum_items {
            return Err(FrontendSkipMissReason::KernelMetadataPresent {
                source: facts.source_path.clone(),
            });
        }
        let is_pinned_library = pinned_library_ids.contains(&facts.module);
        for req in &facts.unsupported.kernel_requirements {
            if !lib_req_allowed(req, is_pinned_library) {
                return Err(FrontendSkipMissReason::UnsupportedLiveRequirement {
                    source: facts.source_path.clone(),
                    detail: format!("{req:?}"),
                });
            }
        }
    }

    let mut sanitized = package_check.clone();
    for facts in &mut sanitized.local_modules {
        if facts
            .unsupported
            .kernel_requirements
            .iter()
            .all(req_allowed)
        {
            facts.unsupported.has_device_source_bodies = false;
            facts.unsupported.kernel_requirements.clear();
        }
    }
    for facts in &mut sanitized.library_modules {
        let is_pinned_library = pinned_library_ids.contains(&facts.module);
        if facts
            .unsupported
            .kernel_requirements
            .iter()
            .all(|req| lib_req_allowed(req, is_pinned_library))
        {
            facts.unsupported.has_device_source_bodies = false;
            facts.unsupported.kernel_requirements.clear();
        }
    }
    for summary in &mut sanitized.declaration_summaries {
        let is_pinned_library = pinned_library_ids.contains(&summary.module);
        if summary
            .eligibility
            .reasons()
            .iter()
            .all(|req| lib_req_allowed(req, is_pinned_library))
        {
            summary.eligibility = SummaryEligibility::SelfContained;
        }
    }
    // Import contracts with valid matched frontmatter routes are already verified against
    // baseline before calling this function; clear only `CustomFrontmatterRoutes` on the local
    // copy so `check_package_routes_from_summaries` still checks every real route rule and every
    // other unsupported seam!
    for contract in &mut sanitized.import_contracts {
        if let ImportContractEligibility::Unsupported { reasons } = &contract.eligibility
            && reasons.iter().all(|reason| {
                matches!(
                    reason,
                    UnsupportedSeamReason::CustomFrontmatterRoutes { .. }
                )
            })
        {
            contract.eligibility = ImportContractEligibility::Eligible;
        }
    }

    match check_package_routes_from_summaries(&sanitized) {
        SummaryPackageCheckOutcome::Checked(result) if result.diagnostics.is_empty() => {
            Ok(result.route_table)
        }
        SummaryPackageCheckOutcome::Checked(result) => {
            Err(FrontendSkipMissReason::RouteCheckDiagnostics {
                count: result.diagnostics.len(),
            })
        }
        SummaryPackageCheckOutcome::FallbackRequired(reasons) => {
            let detail = reasons
                .first()
                .map_or_else(|| "unknown fallback".to_owned(), format_fallback_reason);
            Err(FrontendSkipMissReason::RouteCheckFallback { detail })
        }
    }
}

fn format_fallback_reason(reason: &PackageCheckFallbackReason) -> String {
    format!("{reason:?}")
}

/// Convenience helper: build a [`LogicalModuleId`] for a package-relative source path.
///
/// # Errors
///
/// Returns [`StoreContractError`] if `source_path` is not normalized.
pub fn logical_module_id_for_source(
    package: &super::PackageInstanceId,
    source_path: &str,
) -> Result<LogicalModuleId, StoreContractError> {
    LogicalModuleId::new(package.clone(), source_path)
}

#[cfg(test)]
#[path = "frontend_skip_test.rs"]
mod frontend_skip_test;
