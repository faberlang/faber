//! Profile-keyed caching for package-wide KIR documents (`+++ sexp kir`).
//!
//! Mixed package transport shares a single package-wide KIR document (typically `device.fab`)
//! across all host modules. This module reuses [`GenerationStore`], [`ManagedCache`],
//! [`EffectivePolicyFingerprint`], and [`DeviceDemandSnapshot`] (#347 / G3) to cache that
//! package-wide document under `ArtifactTier::Kir` and `TierPolicy::Kir { kir_profile }`.
//!
//! Keys remain intentionally profile-specific pending canonical IR work (#199); unsupported or
//! empty KIR target profiles are refused fail-closed rather than mapped to a fallback profile.
//!
//! Every derived key binds all six required dimensions:
//! 1. All kernel roots (`@ kernel` / `@ nucleum` / `do eligible` roots) and their bodies.
//! 2. Transitive caller-driven helper demands from [`DeviceDemandSnapshot`].
//! 3. Transformed/qualified kernel graph identity (synthesized clones, cross-module call rewrites,
//!    force-clone seeds, module source digests, and external provider interface digests).
//! 4. Selected built-in KIR profile (`metal`, `metal4`, `nvptx-sm80`, `amdgcn-gfx942`, `wgsl`,
//!    `cranelift`).
//! 5. Numerical and safety options (`deny_kernel_tiers` / `--safe`, `deterministic_kernels`,
//!    `device_mode`, `helper_inference`, `no_fuse`, `keep_authored_constants`, `extra_options`).
//! 6. KIR wire schema version, producer version, concrete producer build identity, and edition.
//!
//! Every cache lookup enforces four independent fail-closed gates before returning bytes:
//! 1. Exact key, `TierProfile`, `DerivationKey`, and `metadata_digest` match in a pinned
//!    [`GenerationManifest`].
//! 2. Content-addressed [`super::BlobStore`] integrity verification (byte length and SHA-256).
//! 3. Companion [`PackageKirCacheRecord`] verification (schema version, canonical JSON, digest,
//!    qualified graph, policy, device associations, and hardware-free admission facts).
//! 4. Canonical `+++ toml\n\n+++ sexp kir\n` document framing plus caller-supplied decoding and
//!    schema/target validation (for example `radix_kir::program_codec::decode_programs`).
//!
//! Any failure at any gate fails closed as a miss so callers fall back cleanly to fresh emission
//! and validation.
//!
//! **Hardware-free validation vs. GPU execution:** [`PackageKirValidationMode::HardwareFreeValidation`]
//! explicitly distinguishes syntax/schema/target-descriptor validation from actual GPU kernel
//! execution ([`PackageKirValidationMode::DeviceExecution`]). Cached entries record and enforce
//! hardware-free validation only and never claim device execution readiness.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use super::digest::{hash_digest_map, hash_str_map};
use super::{
    ArtifactTier, BlobMissReason, BlobReadOutcome, BlobStoreError, CacheDegradationReason,
    CacheOpOutcome, CommitOutcome, DEVICE_DEMAND_SCHEMA_VERSION, DerivationInputs, DerivationKey,
    DeviceCallRewriteRecord, DeviceCloneIdentity, DeviceDemandSnapshot, EffectivePolicyFingerprint,
    EntryMetadata, GenerationId, GenerationManifest, GenerationMissReason, GenerationOpenOutcome,
    GenerationStoreError, LogicalModuleId, MaintenanceError, ManagedCache, MergeConflictPolicy,
    ModuleArtifactRecord, PackageDerivationInputs, PackageInstanceId, PayloadDigest,
    PayloadEncoding, PolicyDisableReason, ProviderCarriageMode, ReuseEligibility,
    STORE_SCHEMA_VERSION, Sha256Hex, StoreContractError, StoreFaultPolicy, TierPolicy, TierProfile,
    compute_package_derivation_inputs_digest, hash_len_prefixed_str, validate_non_empty_field,
};
use radix_module::driver::Config;

/// Schema version of the package-wide KIR cache key and metadata contract.
pub const PACKAGE_KIR_CACHE_SCHEMA_VERSION: u32 = 1;

/// Default flat transport filename for the shared package-wide KIR document.
pub const PACKAGE_KIR_DEFAULT_DEVICE_DOCUMENT: &str = "device.fab";

/// Prefix for canonical [`TierPolicy::Kir::kir_profile`] slot identifiers.
pub const PACKAGE_KIR_PROFILE_PREFIX: &str = "package-kir-v1:";

/// Display name tag identifying package-wide KIR document entries in a [`GenerationManifest`].
pub const PACKAGE_KIR_DISPLAY_NAME: &str = "__faber_package_kir_v1__";

/// Display name tag identifying companion metadata entries in a [`GenerationManifest`].
pub const PACKAGE_KIR_METADATA_DISPLAY_NAME: &str = "__faber_package_kir_record_v1__";

/// Reserved source path inside the synthetic metadata package instance for metadata blobs.
pub const PACKAGE_KIR_METADATA_SOURCE_PATH: &str = "package-kir-record.json";

/// IR-only `.fab` framing header produced by `radix_kir_lower::profile::emit_document`.
pub const PACKAGE_KIR_DOCUMENT_HEADER: &str = "+++ toml\n\n+++ sexp kir\n";

/// Built-in KIR target profile names matching `radix_kir::Target::builtins()`.
///
/// Profile-specific keys stay active until canonical IR removes per-profile keying (#199).
pub const SUPPORTED_KIR_PROFILES: &[&str] = &[
    "metal",
    "metal4",
    "nvptx-sm80",
    "amdgcn-gfx942",
    "wgsl",
    "cranelift",
];

const PACKAGE_KIR_META_SOURCE_ID_PREFIX: &str = "faber-ir-cache-meta:package-kir:";
const PACKAGE_KIR_KEY_DOMAIN_V1: &[u8] = b"faber.ir-cache.package-kir.key.v1\0";
const PACKAGE_KIR_PROFILE_DOMAIN_V1: &[u8] = b"faber.ir-cache.package-kir.profile.v1\0";
const PACKAGE_KIR_GRAPH_DOMAIN_V1: &[u8] = b"faber.ir-cache.package-kir.graph.v1\0";
const PACKAGE_KIR_RECORD_DOMAIN_V1: &[u8] = b"faber.ir-cache.package-kir.record.v1\0";

/// Returns `true` if `profile` names one of the built-in supported KIR target profiles.
#[must_use]
pub fn is_supported_kir_profile(profile: &str) -> bool {
    SUPPORTED_KIR_PROFILES.contains(&profile)
}

/// Distinguishes hardware-free KIR document validation from actual GPU device execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackageKirValidationMode {
    /// Decoded and validated on the host against the KIR wire schema and target descriptor
    /// without launching any kernel on GPU hardware.
    HardwareFreeValidation,
    /// Actual execution on target device hardware (never asserted by the KIR cache).
    DeviceExecution,
}

impl PackageKirValidationMode {
    /// Canonical lowercase label used in cache keys and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HardwareFreeValidation => "hardware_free_validation",
            Self::DeviceExecution => "device_execution",
        }
    }

    /// Returns `true` only when real device hardware execution occurred.
    #[must_use]
    pub const fn executes_on_device(self) -> bool {
        matches!(self, Self::DeviceExecution)
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::HardwareFreeValidation => 1,
            Self::DeviceExecution => 2,
        }
    }
}

/// Numerical, determinism, and safety options affecting package-wide KIR output.
#[allow(clippy::struct_excessive_bools)] // WHY: each flag mirrors an independent KIR lowering input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageKirOptions {
    /// Kernel safe switch (`Config::deny_kernel_tiers` / `--safe`).
    pub deny_kernel_tiers: bool,
    /// Kernel determinism switch (`Config::deterministic_kernels` / `--deterministic`).
    pub deterministic_kernels: bool,
    /// Canonical `DeviceMode` spelling (`"explicit"` or `"eligible"`).
    pub device_mode: String,
    /// Whether verified local ordinary helpers are inferred as device-eligible
    /// (`DeviceMode::infers_local_kernel_helpers()`).
    pub helper_inference: bool,
    /// Whether operator fusion is disabled (`Config::no_fuse` / `--no-fuse`).
    pub no_fuse: bool,
    /// Whether authored constants are preserved (`Config::keep_authored_constants`).
    pub keep_authored_constants: bool,
    /// Additional sorted lowering switches not captured by dedicated fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_options: BTreeMap<String, String>,
}

impl PackageKirOptions {
    /// Capture options directly from a live driver [`Config`].
    #[must_use]
    pub fn from_config(config: &Config) -> Self {
        Self {
            deny_kernel_tiers: config.deny_kernel_tiers,
            deterministic_kernels: config.deterministic_kernels,
            device_mode: config.device_mode.as_str().to_owned(),
            helper_inference: config.device_mode.infers_local_kernel_helpers(),
            no_fuse: config.no_fuse,
            keep_authored_constants: config.keep_authored_constants,
            extra_options: BTreeMap::new(),
        }
    }

    /// Validate option invariants fail-closed.
    ///
    /// # Errors
    ///
    /// Returns [`PackageKirKeyError::InvalidField`] if `device_mode` is not `"explicit"` or
    /// `"eligible"`, or if any extra option key/value is invalid.
    pub fn validate(&self) -> Result<(), PackageKirKeyError> {
        if !matches!(self.device_mode.as_str(), "explicit" | "eligible") {
            return Err(PackageKirKeyError::InvalidField {
                field: "options.device_mode",
                detail: format!(
                    "expected `explicit` or `eligible`, found `{}`",
                    self.device_mode
                ),
            });
        }
        for (key, value) in &self.extra_options {
            validate_field_non_empty("options.extra_options.key", key)?;
            if value.contains('\0') {
                return Err(PackageKirKeyError::InvalidField {
                    field: "options.extra_options.value",
                    detail: "must not contain NUL bytes".to_owned(),
                });
            }
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&[
            u8::from(self.deny_kernel_tiers),
            u8::from(self.deterministic_kernels),
            u8::from(self.helper_inference),
            u8::from(self.no_fuse),
            u8::from(self.keep_authored_constants),
        ]);
        hash_len_prefixed_str(hasher, &self.device_mode);
        hash_str_map(hasher, &self.extra_options);
    }
}

/// Package-wide device document association metadata preserved on hits and fresh emits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageKirAssociations {
    /// Flat single-segment `.fab` filename for the shared device document (default `device.fab`).
    pub device_document: String,
    /// Host logical modules associated with this shared package-wide KIR document.
    pub associated_modules: BTreeSet<LogicalModuleId>,
}

impl PackageKirAssociations {
    /// Build associations targeting [`PACKAGE_KIR_DEFAULT_DEVICE_DOCUMENT`].
    #[must_use]
    pub fn default_device(associated_modules: BTreeSet<LogicalModuleId>) -> Self {
        Self {
            device_document: PACKAGE_KIR_DEFAULT_DEVICE_DOCUMENT.to_owned(),
            associated_modules,
        }
    }

    /// Validate flat `.fab` device filename and associated module identities.
    ///
    /// # Errors
    ///
    /// Returns [`PackageKirKeyError`] if `device_document` is not a safe flat `.fab` filename,
    /// if `associated_modules` is empty, or if any module identity is invalid.
    pub fn validate(&self, package: &PackageInstanceId) -> Result<(), PackageKirKeyError> {
        validate_flat_fab_filename("associations.device_document", &self.device_document)?;
        if self.associated_modules.is_empty() {
            return Err(PackageKirKeyError::InvalidField {
                field: "associations.associated_modules",
                detail: "must include at least one host module associated with the KIR document"
                    .to_owned(),
            });
        }
        for module in &self.associated_modules {
            module
                .validate("associations.associated_modules.source_path")
                .map_err(PackageKirKeyError::Contract)?;
            if &module.package != package {
                return Err(PackageKirKeyError::Contract(
                    StoreContractError::PackageInstanceMismatch {
                        expected: package.clone(),
                        found: module.package.clone(),
                        context: "associations.associated_modules",
                    },
                ));
            }
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.device_document);
        hasher.update(&(self.associated_modules.len() as u64).to_be_bytes());
        for module in &self.associated_modules {
            module.hash_into(hasher);
        }
    }
}

/// Qualified kernel graph identity extracted from analysis, source bytes, and G3 demand tracking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageKirKernelGraph {
    /// All device/kernel roots per module (`@ kernel` / `@ nucleum` / `do eligible` / AIR /
    /// graphics stage roots).
    pub kernel_roots: BTreeMap<LogicalModuleId, BTreeSet<String>>,
    /// Raw source SHA-256 digests for every local module contributing to the qualified graph.
    pub module_source_digests: BTreeMap<LogicalModuleId, Sha256Hex>,
    /// External/library provider interface digests keyed by canonical import key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub imported_interface_digests: BTreeMap<String, Sha256Hex>,
    /// Caller-driven device demand snapshot captured via #347 (`qualify_program_with_report`).
    pub demand_snapshot: DeviceDemandSnapshot,
}

impl PackageKirKernelGraph {
    /// Extract all kernel and explicit device roots recorded inside `demand_snapshot`.
    #[must_use]
    pub fn kernel_roots_from_snapshot(
        demand_snapshot: &DeviceDemandSnapshot,
    ) -> BTreeMap<LogicalModuleId, BTreeSet<String>> {
        let mut roots = BTreeMap::new();
        for (module, summary) in &demand_snapshot.module_summaries {
            let mut names = summary.kernel_functions.clone();
            names.extend(summary.local_device_roots.iter().cloned());
            if !names.is_empty() {
                roots.insert(module.clone(), names);
            }
        }
        roots
    }

    /// Build a kernel graph from a verified [`DeviceDemandSnapshot`] and module source digests.
    #[must_use]
    pub fn from_demand_snapshot(
        demand_snapshot: DeviceDemandSnapshot,
        module_source_digests: BTreeMap<LogicalModuleId, Sha256Hex>,
        imported_interface_digests: BTreeMap<String, Sha256Hex>,
    ) -> Self {
        let kernel_roots = Self::kernel_roots_from_snapshot(&demand_snapshot);
        Self {
            kernel_roots,
            module_source_digests,
            imported_interface_digests,
            demand_snapshot,
        }
    }

    /// Compute the domain-separated SHA-256 digest over kernel roots, source digests, imported
    /// interfaces, demand edges, synthesized clones, call rewrites, and force-clone seeds.
    #[must_use]
    pub fn qualified_graph_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(PACKAGE_KIR_GRAPH_DOMAIN_V1);
        hash_module_name_sets(&mut hasher, &self.kernel_roots);
        hasher.update(&(self.module_source_digests.len() as u64).to_be_bytes());
        for (module, digest) in &self.module_source_digests {
            module.hash_into(&mut hasher);
            hash_len_prefixed_str(&mut hasher, digest.as_str());
        }
        hash_digest_map(&mut hasher, &self.imported_interface_digests);
        hash_len_prefixed_str(&mut hasher, self.demand_snapshot.snapshot_digest.as_str());
        hash_clones_map(&mut hasher, &self.demand_snapshot.module_clones);
        hash_rewrites_map(&mut hasher, &self.demand_snapshot.call_rewrites);
        hash_module_name_sets(&mut hasher, &self.demand_snapshot.force_clone_seeds);
        Sha256Hex::from_hasher(hasher)
    }

    /// Validate kernel roots, source coverage, demand snapshot integrity, and completeness.
    ///
    /// # Errors
    ///
    /// Returns [`PackageKirKeyError`] on any missing kernel root, missing module digest, corrupt
    /// demand snapshot, schema/package mismatch, or incomplete demand evidence.
    pub fn validate(&self, package: &PackageInstanceId) -> Result<(), PackageKirKeyError> {
        if self.demand_snapshot.schema_version != DEVICE_DEMAND_SCHEMA_VERSION {
            return Err(PackageKirKeyError::InvalidDemandSnapshot {
                detail: format!(
                    "unsupported device demand schema version {} (expected {DEVICE_DEMAND_SCHEMA_VERSION})",
                    self.demand_snapshot.schema_version
                ),
            });
        }
        if !self.demand_snapshot.verify_digest() {
            return Err(PackageKirKeyError::InvalidDemandSnapshot {
                detail: "device demand snapshot digest verification failed".to_owned(),
            });
        }
        if &self.demand_snapshot.package != package {
            return Err(PackageKirKeyError::Contract(
                StoreContractError::PackageInstanceMismatch {
                    expected: package.clone(),
                    found: self.demand_snapshot.package.clone(),
                    context: "kernel_graph.demand_snapshot.package",
                },
            ));
        }
        if !self.demand_snapshot.evidence_state.is_complete() {
            return Err(PackageKirKeyError::IncompleteDemandEvidence {
                detail: format!("{:?}", self.demand_snapshot.evidence_state),
            });
        }
        if self.kernel_roots.is_empty() || self.kernel_roots.values().all(BTreeSet::is_empty) {
            return Err(PackageKirKeyError::NoKernelRoots);
        }
        for (module, roots) in &self.kernel_roots {
            module
                .validate("kernel_graph.kernel_roots.source_path")
                .map_err(PackageKirKeyError::Contract)?;
            if &module.package != package {
                return Err(PackageKirKeyError::Contract(
                    StoreContractError::PackageInstanceMismatch {
                        expected: package.clone(),
                        found: module.package.clone(),
                        context: "kernel_graph.kernel_roots",
                    },
                ));
            }
            if !self.module_source_digests.contains_key(module) {
                return Err(PackageKirKeyError::InvalidField {
                    field: "kernel_graph.module_source_digests",
                    detail: format!(
                        "missing source digest for kernel root module `{}`",
                        module.canonical_label()
                    ),
                });
            }
            for root in roots {
                validate_field_non_empty("kernel_graph.kernel_roots.name", root)?;
            }
        }
        for (module, digest) in &self.module_source_digests {
            module
                .validate("kernel_graph.module_source_digests.source_path")
                .map_err(PackageKirKeyError::Contract)?;
            if &module.package != package {
                return Err(PackageKirKeyError::Contract(
                    StoreContractError::PackageInstanceMismatch {
                        expected: package.clone(),
                        found: module.package.clone(),
                        context: "kernel_graph.module_source_digests",
                    },
                ));
            }
            digest
                .validate("kernel_graph.module_source_digests.value")
                .map_err(PackageKirKeyError::Contract)?;
        }
        for module in self.demand_snapshot.module_summaries.keys() {
            if !self.module_source_digests.contains_key(module) {
                return Err(PackageKirKeyError::InvalidField {
                    field: "kernel_graph.module_source_digests",
                    detail: format!(
                        "missing source digest for demanded module `{}`",
                        module.canonical_label()
                    ),
                });
            }
        }
        for (key, digest) in &self.imported_interface_digests {
            validate_field_non_empty("kernel_graph.imported_interface_digests.key", key)?;
            digest
                .validate("kernel_graph.imported_interface_digests.value")
                .map_err(PackageKirKeyError::Contract)?;
        }
        Ok(())
    }
}

/// Complete explicit inputs determining a profile-specific [`PackageKirCacheKey`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageKirCacheKeyInputs {
    /// Cache key contract schema version ([`PACKAGE_KIR_CACHE_SCHEMA_VERSION`]).
    pub cache_schema_version: u32,
    /// Wire schema version of the KIR collection (`radix_kir::program_codec::SCHEMA_VERSION`).
    pub kir_schema_version: u64,
    /// Owning root package instance.
    pub package: PackageInstanceId,
    /// Selected built-in KIR target profile (refuses unknown/empty profiles fail-closed).
    pub kir_profile: String,
    /// Declared compiler/producer version string.
    pub producer_version: String,
    /// Concrete producer build identity (commit hash or build digest); required for reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producer_build_identity: Option<String>,
    /// Active Faber language edition name.
    pub edition: String,
    /// Numerical, determinism, and safety options participating in KIR emission.
    pub options: PackageKirOptions,
    /// Qualified kernel graph identity (roots, demand snapshot, clones, rewrites, sources).
    pub kernel_graph: PackageKirKernelGraph,
    /// Shared device document name and associated host modules.
    pub associations: PackageKirAssociations,
    /// Validation mode (`HardwareFreeValidation` only for cached KIR artifacts).
    pub validation_mode: PackageKirValidationMode,
}

impl PackageKirCacheKeyInputs {
    /// Validate all key inputs fail-closed.
    ///
    /// # Errors
    ///
    /// Returns [`PackageKirKeyError`] for the first violated invariant.
    pub fn validate(&self) -> Result<(), PackageKirKeyError> {
        if self.cache_schema_version != PACKAGE_KIR_CACHE_SCHEMA_VERSION {
            return Err(PackageKirKeyError::UnsupportedCacheSchema {
                found: self.cache_schema_version,
                expected: PACKAGE_KIR_CACHE_SCHEMA_VERSION,
            });
        }
        if self.kir_schema_version == 0 {
            return Err(PackageKirKeyError::InvalidField {
                field: "kir_schema_version",
                detail: "must be >= 1".to_owned(),
            });
        }
        if u32::try_from(self.kir_schema_version).is_err() {
            return Err(PackageKirKeyError::InvalidField {
                field: "kir_schema_version",
                detail: "must fit within u32 for TierProfile".to_owned(),
            });
        }
        self.package
            .validate()
            .map_err(PackageKirKeyError::Contract)?;
        if !is_supported_kir_profile(&self.kir_profile) {
            return Err(PackageKirKeyError::UnsupportedKirProfile {
                profile: self.kir_profile.clone(),
            });
        }
        validate_field_non_empty("producer_version", &self.producer_version)?;
        let Some(build_id) = self.producer_build_identity.as_deref() else {
            return Err(PackageKirKeyError::UnknownProducerBuildIdentity);
        };
        if !is_known_build_identity(build_id) {
            return Err(PackageKirKeyError::UnknownProducerBuildIdentity);
        }
        if build_id.contains('\0') {
            return Err(PackageKirKeyError::InvalidField {
                field: "producer_build_identity",
                detail: "must not contain NUL bytes".to_owned(),
            });
        }
        validate_field_non_empty("edition", &self.edition)?;
        if self.validation_mode.executes_on_device() {
            return Err(PackageKirKeyError::DeviceExecutionNotCached);
        }
        self.options.validate()?;
        self.kernel_graph.validate(&self.package)?;
        self.associations.validate(&self.package)?;
        self.validate_policy_alignment()
    }

    fn validate_policy_alignment(&self) -> Result<(), PackageKirKeyError> {
        let demand_policy = &self.kernel_graph.demand_snapshot.policy;
        if demand_policy.safe != self.options.deny_kernel_tiers {
            return Err(PackageKirKeyError::PolicyMismatch {
                detail: format!(
                    "demand snapshot safe ({}) disagrees with options.deny_kernel_tiers ({})",
                    demand_policy.safe, self.options.deny_kernel_tiers
                ),
            });
        }
        if demand_policy.deterministic != self.options.deterministic_kernels {
            return Err(PackageKirKeyError::PolicyMismatch {
                detail: format!(
                    "demand snapshot deterministic ({}) disagrees with options.deterministic_kernels ({})",
                    demand_policy.deterministic, self.options.deterministic_kernels
                ),
            });
        }
        if demand_policy.device_mode != self.options.device_mode {
            return Err(PackageKirKeyError::PolicyMismatch {
                detail: format!(
                    "demand snapshot device_mode (`{}`) disagrees with options.device_mode (`{}`)",
                    demand_policy.device_mode, self.options.device_mode
                ),
            });
        }
        if demand_policy.helper_inference != self.options.helper_inference {
            return Err(PackageKirKeyError::PolicyMismatch {
                detail: format!(
                    "demand snapshot helper_inference ({}) disagrees with options.helper_inference ({})",
                    demand_policy.helper_inference, self.options.helper_inference
                ),
            });
        }
        if demand_policy.keep_authored_constants != self.options.keep_authored_constants {
            return Err(PackageKirKeyError::PolicyMismatch {
                detail: format!(
                    "demand snapshot keep_authored_constants ({}) disagrees with options.keep_authored_constants ({})",
                    demand_policy.keep_authored_constants, self.options.keep_authored_constants
                ),
            });
        }
        Ok(())
    }
}

/// Errors returned when validating or deriving a [`PackageKirCacheKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageKirKeyError {
    /// Cache key contract schema version did not match [`PACKAGE_KIR_CACHE_SCHEMA_VERSION`].
    UnsupportedCacheSchema {
        /// Version supplied in the request.
        found: u32,
        /// Expected version.
        expected: u32,
    },
    /// Selected KIR target profile was empty, unknown, or unsupported.
    UnsupportedKirProfile {
        /// Rejected profile identifier.
        profile: String,
    },
    /// Producer build identity was absent, empty, whitespace-only, or `"unknown"`.
    UnknownProducerBuildIdentity,
    /// Package had no kernel or device roots.
    NoKernelRoots,
    /// Caller attempted to cache a claim of actual GPU device execution.
    DeviceExecutionNotCached,
    /// Device demand snapshot failed schema, digest, or structural validation.
    InvalidDemandSnapshot {
        /// Human-readable validation failure detail.
        detail: String,
    },
    /// Demand snapshot evidence was incomplete and cannot prove safe reuse.
    IncompleteDemandEvidence {
        /// Human-readable explanation of incomplete demand evidence.
        detail: String,
    },
    /// Key inputs disagreed with demand snapshot or effective policy fingerprint.
    PolicyMismatch {
        /// Human-readable mismatch detail.
        detail: String,
    },
    /// Effective policy fingerprint explicitly disabled cache reuse.
    PolicyReuseDisabled(PolicyDisableReason),
    /// A required field was missing, zero, or malformed.
    InvalidField {
        /// Dotted field path of the rejected input.
        field: &'static str,
        /// Human-readable validation failure reason.
        detail: String,
    },
    /// Underlying store contract validation error.
    Contract(StoreContractError),
}

impl fmt::Display for PackageKirKeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedCacheSchema { found, expected } => write!(
                f,
                "unsupported package KIR cache schema version {found} (expected {expected})"
            ),
            Self::UnsupportedKirProfile { profile } => write!(
                f,
                "unsupported KIR target profile `{profile}` (expected one of: {})",
                SUPPORTED_KIR_PROFILES.join(", ")
            ),
            Self::UnknownProducerBuildIdentity => f.write_str(
                "package KIR cache reuse disabled: producer build identity is unknown or empty",
            ),
            Self::NoKernelRoots => {
                f.write_str("package KIR cache refused: package has no kernel or device roots")
            }
            Self::DeviceExecutionNotCached => f.write_str(
                "package KIR cache records hardware-free validation only, not GPU device execution",
            ),
            Self::InvalidDemandSnapshot { detail } => {
                write!(
                    f,
                    "invalid device demand snapshot for package KIR cache: {detail}"
                )
            }
            Self::IncompleteDemandEvidence { detail } => {
                write!(
                    f,
                    "incomplete device demand evidence for package KIR cache: {detail}"
                )
            }
            Self::PolicyMismatch { detail } => {
                write!(f, "package KIR cache policy mismatch: {detail}")
            }
            Self::PolicyReuseDisabled(reason) => {
                write!(f, "package KIR cache reuse disabled by policy: {reason}")
            }
            Self::InvalidField { field, detail } => {
                write!(f, "invalid package KIR cache key field `{field}`: {detail}")
            }
            Self::Contract(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PackageKirKeyError {}

/// Derived profile-specific package-wide KIR cache key bound to a [`TierProfile`] and [`DerivationKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageKirCacheKey {
    cache_key: Sha256Hex,
    profile_digest: Sha256Hex,
    qualified_graph_digest: Sha256Hex,
    demand_snapshot_digest: Sha256Hex,
    policy_fingerprint_digest: Sha256Hex,
    device_module: LogicalModuleId,
    tier_profile: TierProfile,
    derivation_key: DerivationKey,
    kir_profile: String,
    kir_schema_version: u64,
    package: PackageInstanceId,
    producer_version: String,
    producer_build_identity: String,
    edition: String,
}

impl PackageKirCacheKey {
    /// Validate `inputs` and `policy_fingerprint`, then derive a deterministic [`PackageKirCacheKey`].
    ///
    /// # Errors
    ///
    /// Returns [`PackageKirKeyError`] if validation fails, the profile is unsupported, demand
    /// evidence is incomplete, or `policy_fingerprint` disables reuse or disagrees with `inputs`.
    pub fn derive(
        inputs: &PackageKirCacheKeyInputs,
        policy_fingerprint: &EffectivePolicyFingerprint,
    ) -> Result<Self, PackageKirKeyError> {
        inputs.validate()?;
        let policy_digest = match policy_fingerprint.reuse_eligibility() {
            ReuseEligibility::Enabled(digest) => digest,
            ReuseEligibility::Disabled(reason) => {
                return Err(PackageKirKeyError::PolicyReuseDisabled(reason));
            }
        };
        let Some(build_identity) = inputs.producer_build_identity.clone() else {
            return Err(PackageKirKeyError::UnknownProducerBuildIdentity);
        };
        let schema_u32 = u32::try_from(inputs.kir_schema_version).map_err(|_| {
            PackageKirKeyError::InvalidField {
                field: "kir_schema_version",
                detail: "must fit within u32 for TierProfile".to_owned(),
            }
        })?;

        let profile_digest = compute_profile_digest(inputs);
        let tier_profile_id = format!(
            "{PACKAGE_KIR_PROFILE_PREFIX}{}@{}",
            inputs.kir_profile,
            profile_digest.as_str()
        );
        let tier_profile = TierProfile {
            schema_version: schema_u32,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Kir {
                kir_profile: tier_profile_id,
            },
        };
        let base_tier_profile = TierProfile {
            schema_version: schema_u32,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Kir {
                kir_profile: inputs.kir_profile.clone(),
            },
        };
        validate_effective_policy(
            inputs,
            policy_fingerprint,
            &tier_profile,
            &base_tier_profile,
        )?;

        let device_module =
            LogicalModuleId::new(inputs.package.clone(), &inputs.associations.device_document)
                .map_err(PackageKirKeyError::Contract)?;
        let qualified_graph_digest = inputs.kernel_graph.qualified_graph_digest();
        let demand_snapshot_digest = inputs.kernel_graph.demand_snapshot.snapshot_digest.clone();

        let mut semantic_options = BTreeMap::new();
        semantic_options.insert(
            "package_kir.cache_schema_version".to_owned(),
            inputs.cache_schema_version.to_string(),
        );
        semantic_options.insert(
            "package_kir.kir_schema_version".to_owned(),
            inputs.kir_schema_version.to_string(),
        );
        semantic_options.insert(
            "package_kir.kir_profile".to_owned(),
            inputs.kir_profile.clone(),
        );
        semantic_options.insert(
            "package_kir.profile_digest".to_owned(),
            profile_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "package_kir.qualified_graph_digest".to_owned(),
            qualified_graph_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "package_kir.demand_snapshot_digest".to_owned(),
            demand_snapshot_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "package_kir.policy_fingerprint_digest".to_owned(),
            policy_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "package_kir.producer_build_identity".to_owned(),
            build_identity.clone(),
        );
        semantic_options.insert(
            "package_kir.deny_kernel_tiers".to_owned(),
            inputs.options.deny_kernel_tiers.to_string(),
        );
        semantic_options.insert(
            "package_kir.deterministic_kernels".to_owned(),
            inputs.options.deterministic_kernels.to_string(),
        );
        semantic_options.insert(
            "package_kir.device_mode".to_owned(),
            inputs.options.device_mode.clone(),
        );
        semantic_options.insert(
            "package_kir.helper_inference".to_owned(),
            inputs.options.helper_inference.to_string(),
        );
        semantic_options.insert(
            "package_kir.no_fuse".to_owned(),
            inputs.options.no_fuse.to_string(),
        );
        semantic_options.insert(
            "package_kir.keep_authored_constants".to_owned(),
            inputs.options.keep_authored_constants.to_string(),
        );
        semantic_options.insert(
            "package_kir.validation_mode".to_owned(),
            inputs.validation_mode.as_str().to_owned(),
        );
        for (key, value) in &inputs.options.extra_options {
            semantic_options.insert(format!("package_kir.extra.{key}"), value.clone());
        }

        let derivation_key = DerivationKey::derive(&DerivationInputs {
            store_schema_version: STORE_SCHEMA_VERSION,
            module: device_module.clone(),
            tier: ArtifactTier::Kir,
            profile: tier_profile.clone(),
            source_digest: qualified_graph_digest.clone(),
            producer_version: inputs.producer_version.clone(),
            edition: inputs.edition.clone(),
            semantic_options,
            dependency_digests: inputs.kernel_graph.imported_interface_digests.clone(),
            upstream_derivation: None,
        })
        .map_err(PackageKirKeyError::Contract)?;

        let mut hasher = handroll::Sha256::new();
        hasher.update(PACKAGE_KIR_KEY_DOMAIN_V1);
        hasher.update(&inputs.cache_schema_version.to_be_bytes());
        hasher.update(&inputs.kir_schema_version.to_be_bytes());
        inputs.package.hash_into(&mut hasher);
        hash_len_prefixed_str(&mut hasher, &inputs.kir_profile);
        hash_len_prefixed_str(&mut hasher, &inputs.producer_version);
        hash_len_prefixed_str(&mut hasher, &build_identity);
        hash_len_prefixed_str(&mut hasher, &inputs.edition);
        inputs.options.hash_into(&mut hasher);
        hash_len_prefixed_str(&mut hasher, qualified_graph_digest.as_str());
        hash_len_prefixed_str(&mut hasher, demand_snapshot_digest.as_str());
        hash_len_prefixed_str(&mut hasher, policy_digest.as_str());
        inputs.associations.hash_into(&mut hasher);
        hasher.update(&[inputs.validation_mode.tag_byte()]);
        hash_len_prefixed_str(&mut hasher, derivation_key.as_str());
        let cache_key = Sha256Hex::from_hasher(hasher);

        Ok(Self {
            cache_key,
            profile_digest,
            qualified_graph_digest,
            demand_snapshot_digest,
            policy_fingerprint_digest: policy_digest,
            device_module,
            tier_profile,
            derivation_key,
            kir_profile: inputs.kir_profile.clone(),
            kir_schema_version: inputs.kir_schema_version,
            package: inputs.package.clone(),
            producer_version: inputs.producer_version.clone(),
            producer_build_identity: build_identity,
            edition: inputs.edition.clone(),
        })
    }

    /// Return the full domain-separated SHA-256 hex digest for this package KIR cache key.
    #[must_use]
    pub const fn digest(&self) -> &Sha256Hex {
        &self.cache_key
    }

    /// Return the combined `(kir_profile, schema, options, validation_mode)` digest.
    #[must_use]
    pub const fn profile_digest(&self) -> &Sha256Hex {
        &self.profile_digest
    }

    /// Return the qualified kernel graph digest bound into this key.
    #[must_use]
    pub const fn qualified_graph_digest(&self) -> &Sha256Hex {
        &self.qualified_graph_digest
    }

    /// Return the G3 [`DeviceDemandSnapshot`] digest bound into this key.
    #[must_use]
    pub const fn demand_snapshot_digest(&self) -> &Sha256Hex {
        &self.demand_snapshot_digest
    }

    /// Return the [`EffectivePolicyFingerprint`] digest bound into this key.
    #[must_use]
    pub const fn policy_fingerprint_digest(&self) -> &Sha256Hex {
        &self.policy_fingerprint_digest
    }

    /// Return the logical module identity representing the shared device document (`device.fab`).
    #[must_use]
    pub const fn device_module(&self) -> &LogicalModuleId {
        &self.device_module
    }

    /// Return the store [`TierProfile`] carrying `ArtifactTier::Kir` and the profile slot.
    #[must_use]
    pub const fn tier_profile(&self) -> &TierProfile {
        &self.tier_profile
    }

    /// Return the store [`DerivationKey`] bound into the [`ModuleArtifactRecord`].
    #[must_use]
    pub const fn derivation_key(&self) -> &DerivationKey {
        &self.derivation_key
    }

    /// Return the built-in KIR target profile spelling (for example `"metal"` or `"cranelift"`).
    #[must_use]
    pub fn kir_profile(&self) -> &str {
        &self.kir_profile
    }

    /// Return the KIR wire schema version bound into this key.
    #[must_use]
    pub const fn kir_schema_version(&self) -> u64 {
        self.kir_schema_version
    }

    /// Return the owning root [`PackageInstanceId`].
    #[must_use]
    pub const fn package(&self) -> &PackageInstanceId {
        &self.package
    }
}

/// Admission checks persisted with each cached package-wide KIR document.
#[allow(clippy::struct_excessive_bools)] // WHY: each boolean records an independent admission gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageKirAdmissionFacts {
    /// KIR bytes decoded and validated cleanly against the wire schema and target descriptor.
    pub kir_schema_validated: bool,
    /// Shared device document name and associated host modules were preserved and verified.
    pub device_associations_preserved: bool,
    /// G3 caller-driven demand snapshot passed schema, digest, and completeness verification.
    pub demand_snapshot_verified: bool,
    /// Whether validation ran hardware-free (always `HardwareFreeValidation` in cache).
    pub validation_mode: PackageKirValidationMode,
}

impl PackageKirAdmissionFacts {
    /// Construct complete admission facts for a hardware-free validated KIR cache entry.
    #[must_use]
    pub const fn hardware_free_complete() -> Self {
        Self {
            kir_schema_validated: true,
            device_associations_preserved: true,
            demand_snapshot_verified: true,
            validation_mode: PackageKirValidationMode::HardwareFreeValidation,
        }
    }

    /// Return `true` only when every admission gate passed and mode is hardware-free.
    #[must_use]
    pub const fn is_complete(self) -> bool {
        self.kir_schema_validated
            && self.device_associations_preserved
            && self.demand_snapshot_verified
            && !self.validation_mode.executes_on_device()
    }

    fn hash_into(self, hasher: &mut handroll::Sha256) {
        hasher.update(&[
            u8::from(self.kir_schema_validated),
            u8::from(self.device_associations_preserved),
            u8::from(self.demand_snapshot_verified),
            self.validation_mode.tag_byte(),
        ]);
    }
}

/// Companion metadata record persisted alongside each cached package-wide KIR blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageKirCacheRecord {
    /// Schema version of this metadata record ([`PACKAGE_KIR_CACHE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// KIR wire schema version used to encode the cached document.
    pub kir_schema_version: u64,
    /// Derived cache key digest matching the owning artifact record's slot.
    pub cache_key: Sha256Hex,
    /// Derivation key binding package, graph, demand, options, profile, and policy.
    pub derivation_key: DerivationKey,
    /// Built-in KIR target profile spelling.
    pub kir_profile: String,
    /// Digest of the active [`EffectivePolicyFingerprint`].
    pub policy_fingerprint_digest: Sha256Hex,
    /// Digest of the qualified kernel graph.
    pub qualified_graph_digest: Sha256Hex,
    /// Digest of the verified G3 [`DeviceDemandSnapshot`].
    pub demand_snapshot_digest: Sha256Hex,
    /// Numerical and safety options active during emission.
    pub options: PackageKirOptions,
    /// Device document name and associated host modules preserved on cache hit.
    pub associations: PackageKirAssociations,
    /// Verified payload digest and byte length of the cached KIR document blob.
    pub payload_digest: PayloadDigest,
    /// Admission checks performed during emission and validation.
    pub admission: PackageKirAdmissionFacts,
    /// Domain-separated SHA-256 digest binding every field above (excluding this field).
    pub record_digest: Sha256Hex,
}

impl PackageKirCacheRecord {
    /// Compute the deterministic SHA-256 digest covering all fields except `record_digest`.
    #[must_use]
    pub fn compute_record_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(PACKAGE_KIR_RECORD_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        hasher.update(&self.kir_schema_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, self.cache_key.as_str());
        hash_len_prefixed_str(&mut hasher, self.derivation_key.as_str());
        hash_len_prefixed_str(&mut hasher, &self.kir_profile);
        hash_len_prefixed_str(&mut hasher, self.policy_fingerprint_digest.as_str());
        hash_len_prefixed_str(&mut hasher, self.qualified_graph_digest.as_str());
        hash_len_prefixed_str(&mut hasher, self.demand_snapshot_digest.as_str());
        self.options.hash_into(&mut hasher);
        self.associations.hash_into(&mut hasher);
        hash_len_prefixed_str(&mut hasher, self.payload_digest.sha256.as_str());
        hasher.update(&self.payload_digest.byte_len.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, self.payload_digest.encoding.as_str());
        self.admission.hash_into(&mut hasher);
        Sha256Hex::from_hasher(hasher)
    }

    /// Verify schema version, profile, digest, options, and admission completeness.
    ///
    /// # Errors
    ///
    /// Returns a human-readable validation failure detail when any invariant fails.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != PACKAGE_KIR_CACHE_SCHEMA_VERSION {
            return Err(format!(
                "unsupported package KIR metadata schema version {} (expected {PACKAGE_KIR_CACHE_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        if self.kir_schema_version == 0 {
            return Err("package KIR metadata kir_schema_version must be >= 1".to_owned());
        }
        if !is_supported_kir_profile(&self.kir_profile) {
            return Err(format!(
                "unsupported KIR target profile `{}` in metadata record",
                self.kir_profile
            ));
        }
        self.cache_key
            .validate("package_kir.record.cache_key")
            .map_err(|err| err.to_string())?;
        self.derivation_key
            .validate("package_kir.record.derivation_key")
            .map_err(|err| err.to_string())?;
        self.policy_fingerprint_digest
            .validate("package_kir.record.policy_fingerprint_digest")
            .map_err(|err| err.to_string())?;
        self.qualified_graph_digest
            .validate("package_kir.record.qualified_graph_digest")
            .map_err(|err| err.to_string())?;
        self.demand_snapshot_digest
            .validate("package_kir.record.demand_snapshot_digest")
            .map_err(|err| err.to_string())?;
        self.payload_digest
            .validate("package_kir.record.payload_digest")
            .map_err(|err| err.to_string())?;
        self.options.validate().map_err(|err| err.to_string())?;
        if !self.admission.is_complete() {
            return Err(
                "package KIR metadata record has incomplete or device-execution admission facts"
                    .to_owned(),
            );
        }
        if self.record_digest != self.compute_record_digest() {
            return Err("package KIR metadata record digest verification failed".to_owned());
        }
        Ok(())
    }

    /// Encode this record as deterministic canonical JSON after validating invariants.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error string if validation or serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, String> {
        self.validate()?;
        serde_json::to_string(self).map_err(|err| err.to_string())
    }

    /// Decode and validate a canonical JSON [`PackageKirCacheRecord`].
    ///
    /// # Errors
    ///
    /// Returns a human-readable error string if decoding or validation fails.
    pub fn from_canonical_json(input: &str) -> Result<Self, String> {
        let record: Self = serde_json::from_str(input).map_err(|err| err.to_string())?;
        record.validate()?;
        Ok(record)
    }
}

/// Verified package-wide KIR document returned from a cache hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageKirCachedArtifact {
    /// Derived cache key that matched the stored record.
    pub key: PackageKirCacheKey,
    /// Generation ID pinned while verifying and reading this artifact.
    pub generation_id: GenerationId,
    /// Verified payload digest and byte length from [`super::BlobStore`].
    pub payload_digest: PayloadDigest,
    /// Preserved shared device document name and associated host modules.
    pub associations: PackageKirAssociations,
    /// Verified admission facts confirming hardware-free validation.
    pub admission: PackageKirAdmissionFacts,
    /// Revalidated package-wide KIR document bytes (`+++ toml\n\n+++ sexp kir\n...`).
    pub bytes: Vec<u8>,
}

/// Explicit reason a package-wide KIR cache lookup missed and must recompute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageKirMissReason {
    /// Operator bypass (`CacheControlMode::Bypass`) skipped the cache lookup.
    Bypassed,
    /// Store had no published generation head yet.
    NoGeneration,
    /// Cache read degraded under fail-open storage policy.
    Degraded {
        /// Storage degradation reason reported by [`ManagedCache`].
        reason: CacheDegradationReason,
    },
    /// No artifact record matched `(device_module, ArtifactTier::Kir, tier_profile)`.
    EntryNotFound,
    /// A record existed for the slot, but its `derivation_key` or metadata linkage differed.
    KeyMismatch {
        /// Expected cache key digest.
        expected: Sha256Hex,
        /// Derivation key recorded in the manifest.
        found_derivation: DerivationKey,
    },
    /// Backing KIR blob was missing, truncated, corrupted, or unsafe.
    InvalidBlob {
        /// Verification failure reported by [`super::BlobStore`].
        reason: BlobMissReason,
    },
    /// Companion metadata artifact was missing, corrupted, or failed validation.
    InvalidMetadata {
        /// Human-readable validation failure detail.
        detail: String,
    },
    /// Cached KIR bytes failed `+++ sexp kir` framing or caller-supplied decoder/schema checks.
    InvalidPayload {
        /// Human-readable validation failure detail.
        detail: String,
    },
}

impl fmt::Display for PackageKirMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bypassed => f.write_str("package KIR cache bypassed"),
            Self::NoGeneration => f.write_str("no cached package KIR generation exists"),
            Self::Degraded { reason } => write!(f, "package KIR cache degraded: {reason}"),
            Self::EntryNotFound => {
                f.write_str("no package KIR entry matched the exact qualified graph and profile")
            }
            Self::KeyMismatch {
                expected,
                found_derivation,
            } => write!(
                f,
                "package KIR key mismatch (expected `{expected}`, found derivation `{found_derivation}`)"
            ),
            Self::InvalidBlob { reason } => {
                write!(
                    f,
                    "cached package KIR blob failed integrity check: {reason}"
                )
            }
            Self::InvalidMetadata { detail } => {
                write!(f, "cached package KIR metadata failed validation: {detail}")
            }
            Self::InvalidPayload { detail } => {
                write!(
                    f,
                    "cached package KIR payload failed revalidation before use: {detail}"
                )
            }
        }
    }
}

/// Outcome of [`PackageKirCache::lookup`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageKirLookupOutcome {
    /// Verified, revalidated package-wide KIR document matched the exact key and profile.
    Hit(PackageKirCachedArtifact),
    /// Lookup failed closed; caller must recompute cleanly.
    Miss(PackageKirMissReason),
}

/// Outcome of [`PackageKirCache::publish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageKirPublishOutcome {
    /// Document and metadata were validated, published, and committed atomically.
    Published {
        /// Derived cache key for the stored payload.
        key: PackageKirCacheKey,
        /// Generation ID committed by publication.
        generation_id: GenerationId,
        /// Verified payload digest of the published KIR document bytes.
        payload_digest: PayloadDigest,
        /// Generation commit outcome (`Committed`, `Merged`, or `Unchanged`).
        commit_outcome: CommitOutcome,
    },
    /// Cache write bypassed or degraded without aborting compilation.
    Skipped {
        /// Storage degradation or bypass reason.
        reason: CacheDegradationReason,
    },
}

/// Outcome of [`PackageKirCache::lookup_or_compute`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageKirComputeOutcome {
    /// Validated cached document reused without invoking `compute`.
    CacheHit(PackageKirCachedArtifact),
    /// Cache missed (or rejected invalid bytes); `compute` ran and its output was validated.
    Recomputed {
        /// Reason the cache was not reused.
        miss_reason: PackageKirMissReason,
        /// Derived cache key for the validated output.
        key: PackageKirCacheKey,
        /// Verified payload digest of the freshly computed KIR document bytes.
        payload_digest: PayloadDigest,
        /// Preserved shared device document name and associated host modules.
        associations: PackageKirAssociations,
        /// Verified admission facts confirming hardware-free validation.
        admission: PackageKirAdmissionFacts,
        /// Freshly computed, validated KIR document bytes.
        bytes: Vec<u8>,
        /// Whether the recomputed document was persisted to the cache store.
        persisted: bool,
        /// Optional degradation reason when `persisted == false`.
        degradation: Option<CacheDegradationReason>,
    },
}

impl PackageKirComputeOutcome {
    /// Borrow the validated package-wide KIR document bytes regardless of hit or recompute.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::CacheHit(artifact) => &artifact.bytes,
            Self::Recomputed { bytes, .. } => bytes,
        }
    }

    /// Borrow the preserved shared device associations regardless of hit or recompute.
    #[must_use]
    pub const fn associations(&self) -> &PackageKirAssociations {
        match self {
            Self::CacheHit(artifact) => &artifact.associations,
            Self::Recomputed { associations, .. } => associations,
        }
    }

    /// Borrow the admission facts confirming hardware-free validation.
    #[must_use]
    pub const fn admission(&self) -> &PackageKirAdmissionFacts {
        match self {
            Self::CacheHit(artifact) => &artifact.admission,
            Self::Recomputed { admission, .. } => admission,
        }
    }

    /// Return `true` when the result came from a verified cache hit.
    #[must_use]
    pub const fn is_hit(&self) -> bool {
        matches!(self, Self::CacheHit(_))
    }

    /// Return the miss reason when the output was recomputed.
    #[must_use]
    pub const fn miss_reason(&self) -> Option<&PackageKirMissReason> {
        match self {
            Self::CacheHit(_) => None,
            Self::Recomputed { miss_reason, .. } => Some(miss_reason),
        }
    }
}

/// Errors returned by [`PackageKirCache`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageKirCacheError {
    /// Key validation failed (including unsupported profile, incomplete demand, or disabled policy).
    InvalidKey(PackageKirKeyError),
    /// Payload passed to `publish` or returned by `compute` failed framing or KIR validation.
    InvalidPayload {
        /// Human-readable validation failure detail.
        detail: String,
    },
    /// Caller's `compute` closure returned an error.
    ComputeFailed {
        /// Human-readable compute error detail.
        detail: String,
    },
    /// Store contract error building a [`GenerationManifest`].
    Contract(StoreContractError),
    /// Underlying [`ManagedCache`] maintenance or strict-mode storage error.
    Maintenance(MaintenanceError),
}

impl fmt::Display for PackageKirCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKey(error) => write!(f, "{error}"),
            Self::InvalidPayload { detail } => {
                write!(f, "package KIR payload failed validation: {detail}")
            }
            Self::ComputeFailed { detail } => {
                write!(f, "package KIR computation failed: {detail}")
            }
            Self::Contract(error) => write!(f, "{error}"),
            Self::Maintenance(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PackageKirCacheError {}

impl From<PackageKirKeyError> for PackageKirCacheError {
    fn from(error: PackageKirKeyError) -> Self {
        Self::InvalidKey(error)
    }
}

impl From<StoreContractError> for PackageKirCacheError {
    fn from(error: StoreContractError) -> Self {
        Self::Contract(error)
    }
}

impl From<MaintenanceError> for PackageKirCacheError {
    fn from(error: MaintenanceError) -> Self {
        Self::Maintenance(error)
    }
}

/// Verify the IR-only `+++ toml\n\n+++ sexp kir\n` document framing and return the KIR body.
///
/// # Errors
///
/// Returns a human-readable error string if bytes are not UTF-8, lack the exact IR-only header,
/// omit a trailing newline, contain additional sections, or carry an empty body.
pub fn extract_kir_document_section(bytes: &[u8]) -> Result<&str, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|err| format!("package KIR document is not valid UTF-8: {err}"))?;
    let Some(after_header) = text.strip_prefix(PACKAGE_KIR_DOCUMENT_HEADER) else {
        return Err(
            "package KIR document is missing `+++ toml\\n\\n+++ sexp kir\\n` header".to_owned(),
        );
    };
    let Some(body) = after_header.strip_suffix('\n') else {
        return Err("package KIR document is missing required trailing newline".to_owned());
    };
    if body.trim().is_empty() {
        return Err("package KIR document section is empty".to_owned());
    }
    if body.contains("\n+++ ") {
        return Err(
            "package KIR document must contain only a single `+++ sexp kir` section".to_owned(),
        );
    }
    Ok(body)
}

/// Fail-closed package-wide KIR cache backed by [`ManagedCache`].
#[derive(Debug, Clone)]
pub struct PackageKirCache {
    cache: ManagedCache,
}

impl PackageKirCache {
    /// Wrap a [`ManagedCache`] as a profile-specific package-wide KIR cache.
    #[must_use]
    pub const fn new(cache: ManagedCache) -> Self {
        Self { cache }
    }

    /// Borrow the underlying [`ManagedCache`].
    #[must_use]
    pub const fn managed_cache(&self) -> &ManagedCache {
        &self.cache
    }

    /// Look up and revalidate a cached package-wide KIR document for `inputs` and
    /// `policy_fingerprint`.
    ///
    /// The caller-supplied `validator` receives `(section_body, kir_profile)` after framing
    /// verification so it can run `radix_kir::program_codec::decode_programs` and assert the
    /// exact target descriptor and schema version without executing on GPU hardware.
    ///
    /// # Errors
    ///
    /// Returns [`PackageKirCacheError::InvalidKey`] if key inputs are invalid, or
    /// [`PackageKirCacheError::Maintenance`] on unrecoverable/strict-mode storage errors.
    pub fn lookup(
        &self,
        inputs: &PackageKirCacheKeyInputs,
        policy_fingerprint: &EffectivePolicyFingerprint,
        validator: impl FnOnce(&str, &str) -> Result<(), String>,
    ) -> Result<PackageKirLookupOutcome, PackageKirCacheError> {
        let key = PackageKirCacheKey::derive(inputs, policy_fingerprint)?;
        self.lookup_with_key(&key, inputs, validator)
    }

    /// Validate `payload` and atomically publish the document plus companion metadata record.
    ///
    /// # Errors
    ///
    /// Returns [`PackageKirCacheError`] if key inputs are invalid, `payload` fails framing or
    /// `validator`, or strict-mode storage fails.
    pub fn publish(
        &self,
        inputs: &PackageKirCacheKeyInputs,
        policy_fingerprint: &EffectivePolicyFingerprint,
        payload: &[u8],
        validator: impl FnOnce(&str, &str) -> Result<(), String>,
    ) -> Result<PackageKirPublishOutcome, PackageKirCacheError> {
        let key = PackageKirCacheKey::derive(inputs, policy_fingerprint)?;
        validate_payload(payload, &key.kir_profile, validator)
            .map_err(|detail| PackageKirCacheError::InvalidPayload { detail })?;
        self.publish_validated_with_key(&key, inputs, payload)
    }

    /// Look up a validated package-wide KIR entry or cleanly recompute, validate, and publish.
    ///
    /// Any miss — including truncated, corrupted, schema-mismatched, or metadata-mismatched
    /// cached entries — is rejected before use and falls back to `compute`. Fresh bytes are
    /// validated with `validator` before publication or return.
    ///
    /// # Errors
    ///
    /// Returns [`PackageKirCacheError`] if key inputs are invalid, `compute` fails, fresh output
    /// fails validation, or strict-mode storage fails.
    pub fn lookup_or_compute(
        &self,
        inputs: &PackageKirCacheKeyInputs,
        policy_fingerprint: &EffectivePolicyFingerprint,
        validator: impl Fn(&str, &str) -> Result<(), String>,
        compute: impl FnOnce() -> Result<Vec<u8>, String>,
    ) -> Result<PackageKirComputeOutcome, PackageKirCacheError> {
        let key = PackageKirCacheKey::derive(inputs, policy_fingerprint)?;
        let miss_reason = match self.lookup_with_key(&key, inputs, &validator)? {
            PackageKirLookupOutcome::Hit(artifact) => {
                return Ok(PackageKirComputeOutcome::CacheHit(artifact));
            }
            PackageKirLookupOutcome::Miss(reason) => reason,
        };

        let bytes = compute().map_err(|detail| PackageKirCacheError::ComputeFailed { detail })?;
        validate_payload(&bytes, &key.kir_profile, &validator)
            .map_err(|detail| PackageKirCacheError::InvalidPayload { detail })?;
        let payload_digest = PayloadDigest::compute(&bytes, PayloadEncoding::Text);
        let admission = PackageKirAdmissionFacts::hardware_free_complete();
        let (persisted, degradation) =
            match self.publish_validated_with_key(&key, inputs, &bytes)? {
                PackageKirPublishOutcome::Published { .. } => (true, None),
                PackageKirPublishOutcome::Skipped { reason } => (false, Some(reason)),
            };
        Ok(PackageKirComputeOutcome::Recomputed {
            miss_reason,
            key,
            payload_digest,
            associations: inputs.associations.clone(),
            admission,
            bytes,
            persisted,
            degradation,
        })
    }

    fn lookup_with_key(
        &self,
        key: &PackageKirCacheKey,
        inputs: &PackageKirCacheKeyInputs,
        validator: impl FnOnce(&str, &str) -> Result<(), String>,
    ) -> Result<PackageKirLookupOutcome, PackageKirCacheError> {
        let pinned = match self.cache.open_pinned_generation_outcome()? {
            CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed) => {
                return Ok(PackageKirLookupOutcome::Miss(
                    PackageKirMissReason::Bypassed,
                ));
            }
            CacheOpOutcome::Degraded(reason) => {
                return Ok(PackageKirLookupOutcome::Miss(
                    PackageKirMissReason::Degraded { reason },
                ));
            }
            CacheOpOutcome::Completed(GenerationOpenOutcome::Miss(
                GenerationMissReason::NoHead,
            )) => {
                return Ok(PackageKirLookupOutcome::Miss(
                    PackageKirMissReason::NoGeneration,
                ));
            }
            CacheOpOutcome::Completed(GenerationOpenOutcome::Miss(
                GenerationMissReason::InvalidBlob { reason, .. },
            )) => {
                return Ok(PackageKirLookupOutcome::Miss(
                    PackageKirMissReason::InvalidBlob { reason },
                ));
            }
            CacheOpOutcome::Completed(GenerationOpenOutcome::Miss(reason)) => {
                return Ok(PackageKirLookupOutcome::Miss(
                    PackageKirMissReason::InvalidPayload {
                        detail: reason.to_string(),
                    },
                ));
            }
            CacheOpOutcome::Completed(GenerationOpenOutcome::Pinned(pinned)) => pinned,
        };

        let Some(artifact_record) = pinned.manifest().artifacts.iter().find(|record| {
            record.module == key.device_module
                && record.tier == ArtifactTier::Kir
                && record.profile == key.tier_profile
        }) else {
            return Ok(PackageKirLookupOutcome::Miss(
                PackageKirMissReason::EntryNotFound,
            ));
        };

        if artifact_record.derivation_key != key.derivation_key {
            return Ok(PackageKirLookupOutcome::Miss(
                PackageKirMissReason::KeyMismatch {
                    expected: key.cache_key.clone(),
                    found_derivation: artifact_record.derivation_key.clone(),
                },
            ));
        }

        let Some(expected_meta_sha) = artifact_record.metadata_digest.as_ref() else {
            return Ok(PackageKirLookupOutcome::Miss(
                PackageKirMissReason::InvalidMetadata {
                    detail: "artifact record omitted companion metadata_digest".to_owned(),
                },
            ));
        };

        let meta_module = metadata_module_id(&key.package, &key.profile_digest)?;
        let Some(meta_record) = pinned.manifest().artifacts.iter().find(|record| {
            record.module == meta_module
                && record.tier == ArtifactTier::Kir
                && record.profile == key.tier_profile
        }) else {
            return Ok(PackageKirLookupOutcome::Miss(
                PackageKirMissReason::InvalidMetadata {
                    detail: "companion metadata record missing from generation manifest".to_owned(),
                },
            ));
        };

        if meta_record.derivation_key != key.derivation_key
            || &meta_record.payload_digest.sha256 != expected_meta_sha
        {
            return Ok(PackageKirLookupOutcome::Miss(
                PackageKirMissReason::InvalidMetadata {
                    detail: "companion metadata digest disagrees with artifact record".to_owned(),
                },
            ));
        }

        let meta_bytes = match pinned.read_artifact(meta_record) {
            Ok(BlobReadOutcome::Hit(bytes)) => bytes,
            Ok(BlobReadOutcome::Miss(reason)) => {
                return Ok(PackageKirLookupOutcome::Miss(
                    PackageKirMissReason::InvalidMetadata {
                        detail: format!("metadata blob failed integrity check: {reason}"),
                    },
                ));
            }
            Err(error) => match classify_read_artifact_error(
                self.cache.fault_policy(),
                "read package KIR metadata",
                error,
            ) {
                Ok(reason) => {
                    return Ok(PackageKirLookupOutcome::Miss(
                        PackageKirMissReason::Degraded { reason },
                    ));
                }
                Err(maintenance) => return Err(PackageKirCacheError::Maintenance(maintenance)),
            },
        };

        let meta_text = match std::str::from_utf8(&meta_bytes) {
            Ok(text) => text,
            Err(err) => {
                return Ok(PackageKirLookupOutcome::Miss(
                    PackageKirMissReason::InvalidMetadata {
                        detail: format!("metadata blob is not valid UTF-8: {err}"),
                    },
                ));
            }
        };
        let record = match PackageKirCacheRecord::from_canonical_json(meta_text) {
            Ok(record) => record,
            Err(detail) => {
                return Ok(PackageKirLookupOutcome::Miss(
                    PackageKirMissReason::InvalidMetadata { detail },
                ));
            }
        };

        if let Some(reason) = verify_metadata_matches_request(&record, key, inputs, artifact_record)
        {
            return Ok(PackageKirLookupOutcome::Miss(reason));
        }

        let bytes = match pinned.read_artifact(artifact_record) {
            Ok(BlobReadOutcome::Hit(bytes)) => bytes,
            Ok(BlobReadOutcome::Miss(reason)) => {
                return Ok(PackageKirLookupOutcome::Miss(
                    PackageKirMissReason::InvalidBlob { reason },
                ));
            }
            Err(error) => match classify_read_artifact_error(
                self.cache.fault_policy(),
                "read package KIR artifact",
                error,
            ) {
                Ok(reason) => {
                    return Ok(PackageKirLookupOutcome::Miss(
                        PackageKirMissReason::Degraded { reason },
                    ));
                }
                Err(maintenance) => return Err(PackageKirCacheError::Maintenance(maintenance)),
            },
        };

        if let Err(detail) = validate_payload(&bytes, &key.kir_profile, validator) {
            return Ok(PackageKirLookupOutcome::Miss(
                PackageKirMissReason::InvalidPayload { detail },
            ));
        }

        Ok(PackageKirLookupOutcome::Hit(PackageKirCachedArtifact {
            key: key.clone(),
            generation_id: pinned.generation_id().clone(),
            payload_digest: artifact_record.payload_digest.clone(),
            associations: record.associations,
            admission: record.admission,
            bytes,
        }))
    }

    fn publish_validated_with_key(
        &self,
        key: &PackageKirCacheKey,
        inputs: &PackageKirCacheKeyInputs,
        payload: &[u8],
    ) -> Result<PackageKirPublishOutcome, PackageKirCacheError> {
        let payload_digest = match self
            .cache
            .publish_blob_bytes(payload, PayloadEncoding::Text)?
        {
            CacheOpOutcome::Degraded(reason) => {
                return Ok(PackageKirPublishOutcome::Skipped { reason });
            }
            CacheOpOutcome::Completed((digest, _)) => digest,
        };

        let mut record = PackageKirCacheRecord {
            schema_version: PACKAGE_KIR_CACHE_SCHEMA_VERSION,
            kir_schema_version: key.kir_schema_version,
            cache_key: key.cache_key.clone(),
            derivation_key: key.derivation_key.clone(),
            kir_profile: key.kir_profile.clone(),
            policy_fingerprint_digest: key.policy_fingerprint_digest.clone(),
            qualified_graph_digest: key.qualified_graph_digest.clone(),
            demand_snapshot_digest: key.demand_snapshot_digest.clone(),
            options: inputs.options.clone(),
            associations: inputs.associations.clone(),
            payload_digest: payload_digest.clone(),
            admission: PackageKirAdmissionFacts::hardware_free_complete(),
            record_digest: Sha256Hex::of_bytes(b""),
        };
        record.record_digest = record.compute_record_digest();
        let meta_json = record
            .to_canonical_json()
            .map_err(|detail| PackageKirCacheError::InvalidPayload { detail })?;
        let meta_digest = match self
            .cache
            .publish_blob_bytes(meta_json.as_bytes(), PayloadEncoding::Text)?
        {
            CacheOpOutcome::Degraded(reason) => {
                return Ok(PackageKirPublishOutcome::Skipped { reason });
            }
            CacheOpOutcome::Completed((digest, _)) => digest,
        };

        let meta_module = metadata_module_id(&key.package, &key.profile_digest)?;
        let artifact_record = ModuleArtifactRecord {
            module: key.device_module.clone(),
            display_name: Some(PACKAGE_KIR_DISPLAY_NAME.to_owned()),
            tier: ArtifactTier::Kir,
            profile: key.tier_profile.clone(),
            derivation_key: key.derivation_key.clone(),
            payload_digest: payload_digest.clone(),
            metadata_digest: Some(meta_digest.sha256.clone()),
        };
        let meta_record = ModuleArtifactRecord {
            module: meta_module,
            display_name: Some(PACKAGE_KIR_METADATA_DISPLAY_NAME.to_owned()),
            tier: ArtifactTier::Kir,
            profile: key.tier_profile.clone(),
            derivation_key: key.derivation_key.clone(),
            payload_digest: meta_digest,
            metadata_digest: None,
        };

        // Keep package-level inputs tier-, module-, and profile-independent so sibling tiers,
        // modules, and KIR target profiles merge cleanly into one generation manifest when sharing
        // a store root. Individual slot staleness is enforced via per-artifact derivation keys and
        // companion metadata records.
        let derivation_inputs_digest =
            compute_package_derivation_inputs_digest(&PackageDerivationInputs {
                store_schema_version: STORE_SCHEMA_VERSION,
                package: key.package.clone(),
                producer_version: key.producer_version.clone(),
                edition: key.edition.clone(),
                manifest_digest: None,
                lockfile_digest: None,
                semantic_options: BTreeMap::new(),
                dependency_digests: BTreeMap::new(),
            })?;

        let manifest = GenerationManifest::build(
            key.package.clone(),
            EntryMetadata {
                entry_module: None,
                edition: key.edition.clone(),
                package_kind: Some("ir-cache".to_owned()),
            },
            derivation_inputs_digest,
            vec![artifact_record, meta_record],
            Vec::new(),
        )?;

        match self
            .cache
            .update_generation(&manifest, MergeConflictPolicy::PreferIncoming)?
        {
            CacheOpOutcome::Degraded(reason) => Ok(PackageKirPublishOutcome::Skipped { reason }),
            CacheOpOutcome::Completed(result) => Ok(PackageKirPublishOutcome::Published {
                key: key.clone(),
                generation_id: result.generation_id,
                payload_digest,
                commit_outcome: result.outcome,
            }),
        }
    }
}

fn validate_payload(
    payload: &[u8],
    kir_profile: &str,
    validator: impl FnOnce(&str, &str) -> Result<(), String>,
) -> Result<(), String> {
    let section = extract_kir_document_section(payload)?;
    validator(section, kir_profile)
}

fn verify_metadata_matches_request(
    record: &PackageKirCacheRecord,
    key: &PackageKirCacheKey,
    inputs: &PackageKirCacheKeyInputs,
    artifact_record: &ModuleArtifactRecord,
) -> Option<PackageKirMissReason> {
    if record.kir_schema_version != key.kir_schema_version {
        return Some(PackageKirMissReason::InvalidMetadata {
            detail: format!(
                "metadata kir_schema_version {} disagrees with expected {}",
                record.kir_schema_version, key.kir_schema_version
            ),
        });
    }
    if record.cache_key != key.cache_key {
        return Some(PackageKirMissReason::KeyMismatch {
            expected: key.cache_key.clone(),
            found_derivation: record.derivation_key.clone(),
        });
    }
    if record.derivation_key != key.derivation_key {
        return Some(PackageKirMissReason::KeyMismatch {
            expected: key.cache_key.clone(),
            found_derivation: record.derivation_key.clone(),
        });
    }
    if record.kir_profile != key.kir_profile {
        return Some(PackageKirMissReason::InvalidMetadata {
            detail: format!(
                "metadata kir_profile `{}` disagrees with expected `{}`",
                record.kir_profile, key.kir_profile
            ),
        });
    }
    if record.policy_fingerprint_digest != key.policy_fingerprint_digest {
        return Some(PackageKirMissReason::InvalidMetadata {
            detail: "metadata policy_fingerprint_digest mismatch".to_owned(),
        });
    }
    if record.qualified_graph_digest != key.qualified_graph_digest {
        return Some(PackageKirMissReason::InvalidMetadata {
            detail: "metadata qualified_graph_digest mismatch".to_owned(),
        });
    }
    if record.demand_snapshot_digest != key.demand_snapshot_digest {
        return Some(PackageKirMissReason::InvalidMetadata {
            detail: "metadata demand_snapshot_digest mismatch".to_owned(),
        });
    }
    if record.options != inputs.options {
        return Some(PackageKirMissReason::InvalidMetadata {
            detail: "metadata options mismatch".to_owned(),
        });
    }
    if record.associations != inputs.associations {
        return Some(PackageKirMissReason::InvalidMetadata {
            detail: "metadata device associations mismatch".to_owned(),
        });
    }
    if record.payload_digest != artifact_record.payload_digest {
        return Some(PackageKirMissReason::InvalidMetadata {
            detail: "metadata payload_digest disagrees with manifest artifact".to_owned(),
        });
    }
    None
}

fn validate_effective_policy(
    inputs: &PackageKirCacheKeyInputs,
    policy: &EffectivePolicyFingerprint,
    full_profile: &TierProfile,
    base_profile: &TierProfile,
) -> Result<(), PackageKirKeyError> {
    if &policy.tier_lowering.profile != full_profile
        && &policy.tier_lowering.profile != base_profile
    {
        return Err(PackageKirKeyError::PolicyMismatch {
            detail: format!(
                "effective policy tier profile {:?} does not match KIR profile `{}` schema {}",
                policy.tier_lowering.profile, inputs.kir_profile, inputs.kir_schema_version
            ),
        });
    }
    if policy.producer.compiler_version != inputs.producer_version {
        return Err(PackageKirKeyError::PolicyMismatch {
            detail: format!(
                "effective policy producer_version (`{}`) disagrees with inputs.producer_version (`{}`)",
                policy.producer.compiler_version, inputs.producer_version
            ),
        });
    }
    if policy.producer.build_identity != inputs.producer_build_identity {
        return Err(PackageKirKeyError::PolicyMismatch {
            detail: "effective policy build_identity disagrees with inputs.producer_build_identity"
                .to_owned(),
        });
    }
    if policy.source.edition != inputs.edition {
        return Err(PackageKirKeyError::PolicyMismatch {
            detail: format!(
                "effective policy edition (`{}`) disagrees with inputs.edition (`{}`)",
                policy.source.edition, inputs.edition
            ),
        });
    }
    if policy.tier_lowering.deny_kernel_tiers != inputs.options.deny_kernel_tiers {
        return Err(PackageKirKeyError::PolicyMismatch {
            detail: format!(
                "effective policy deny_kernel_tiers ({}) disagrees with options.deny_kernel_tiers ({})",
                policy.tier_lowering.deny_kernel_tiers, inputs.options.deny_kernel_tiers
            ),
        });
    }
    if policy.tier_lowering.deterministic_kernels != inputs.options.deterministic_kernels {
        return Err(PackageKirKeyError::PolicyMismatch {
            detail: format!(
                "effective policy deterministic_kernels ({}) disagrees with options.deterministic_kernels ({})",
                policy.tier_lowering.deterministic_kernels, inputs.options.deterministic_kernels
            ),
        });
    }
    if policy.tier_lowering.device_mode != inputs.options.device_mode {
        return Err(PackageKirKeyError::PolicyMismatch {
            detail: format!(
                "effective policy device_mode (`{}`) disagrees with options.device_mode (`{}`)",
                policy.tier_lowering.device_mode, inputs.options.device_mode
            ),
        });
    }
    if policy.tier_lowering.no_fuse != inputs.options.no_fuse {
        return Err(PackageKirKeyError::PolicyMismatch {
            detail: format!(
                "effective policy no_fuse ({}) disagrees with options.no_fuse ({})",
                policy.tier_lowering.no_fuse, inputs.options.no_fuse
            ),
        });
    }
    Ok(())
}

fn compute_profile_digest(inputs: &PackageKirCacheKeyInputs) -> Sha256Hex {
    let mut hasher = handroll::Sha256::new();
    hasher.update(PACKAGE_KIR_PROFILE_DOMAIN_V1);
    hasher.update(&inputs.cache_schema_version.to_be_bytes());
    hasher.update(&inputs.kir_schema_version.to_be_bytes());
    hash_len_prefixed_str(&mut hasher, &inputs.kir_profile);
    inputs.options.hash_into(&mut hasher);
    hasher.update(&[inputs.validation_mode.tag_byte()]);
    Sha256Hex::from_hasher(hasher)
}

fn metadata_module_id(
    package: &PackageInstanceId,
    profile_digest: &Sha256Hex,
) -> Result<LogicalModuleId, StoreContractError> {
    let meta_package = PackageInstanceId::new(
        package.name.clone(),
        package.version.clone(),
        format!(
            "{PACKAGE_KIR_META_SOURCE_ID_PREFIX}{}",
            profile_digest.as_str()
        ),
    )?;
    LogicalModuleId::new(meta_package, PACKAGE_KIR_METADATA_SOURCE_PATH)
}

fn classify_read_artifact_error(
    fault_policy: StoreFaultPolicy,
    operation: &'static str,
    error: GenerationStoreError,
) -> Result<CacheDegradationReason, MaintenanceError> {
    if fault_policy == StoreFaultPolicy::Strict {
        return Err(match error {
            GenerationStoreError::BlobStore(err) => MaintenanceError::BlobStore(err),
            other => MaintenanceError::GenerationStore(other),
        });
    }
    match &error {
        GenerationStoreError::Io { detail, .. }
        | GenerationStoreError::BlobStore(BlobStoreError::Io { detail, .. }) => {
            Ok(CacheDegradationReason::IoFailure {
                operation,
                detail: detail.clone(),
            })
        }
        GenerationStoreError::LockTimeout { .. }
        | GenerationStoreError::CommitRetryExhausted { .. }
        | GenerationStoreError::TempFileAllocationFailed { .. }
        | GenerationStoreError::BlobStore(BlobStoreError::TempFileAllocationFailed { .. }) => {
            Ok(CacheDegradationReason::IoFailure {
                operation,
                detail: error.to_string(),
            })
        }
        GenerationStoreError::InvalidContract(_)
        | GenerationStoreError::BlobStore(_)
        | GenerationStoreError::MissingOrCorruptBlob { .. }
        | GenerationStoreError::MergeConflict { .. }
        | GenerationStoreError::ArtifactNotInGeneration { .. }
        | GenerationStoreError::UnsafePath { .. } => Err(match error {
            GenerationStoreError::BlobStore(err) => MaintenanceError::BlobStore(err),
            other => MaintenanceError::GenerationStore(other),
        }),
    }
}

fn validate_flat_fab_filename(field: &'static str, name: &str) -> Result<(), PackageKirKeyError> {
    validate_field_non_empty(field, name)?;
    if name.contains('/') || name.contains('\\') || name == "." || name == ".." {
        return Err(PackageKirKeyError::InvalidField {
            field,
            detail: format!("expected flat single-segment `.fab` filename, found `{name}`"),
        });
    }
    if !name.ends_with(".fab") || name.len() <= 4 {
        return Err(PackageKirKeyError::InvalidField {
            field,
            detail: format!("expected non-empty `.fab` filename, found `{name}`"),
        });
    }
    Ok(())
}

fn is_known_build_identity(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("unknown")
}

fn validate_field_non_empty(field: &'static str, value: &str) -> Result<(), PackageKirKeyError> {
    validate_non_empty_field(field, value).map_err(|error| PackageKirKeyError::InvalidField {
        field,
        detail: error.to_string(),
    })
}

fn hash_module_name_sets(
    hasher: &mut handroll::Sha256,
    map: &BTreeMap<LogicalModuleId, BTreeSet<String>>,
) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (module, names) in map {
        module.hash_into(hasher);
        hasher.update(&(names.len() as u64).to_be_bytes());
        for name in names {
            hash_len_prefixed_str(hasher, name);
        }
    }
}

fn hash_clones_map(
    hasher: &mut handroll::Sha256,
    map: &BTreeMap<LogicalModuleId, Vec<DeviceCloneIdentity>>,
) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (module, clones) in map {
        module.hash_into(hasher);
        hasher.update(&(clones.len() as u64).to_be_bytes());
        for clone in clones {
            hash_len_prefixed_str(hasher, &clone.orig_name);
            hash_len_prefixed_str(hasher, &clone.clone_name);
            hasher.update(&[u8::from(clone.exported_for_importers)]);
        }
    }
}

fn hash_rewrites_map(
    hasher: &mut handroll::Sha256,
    map: &BTreeMap<LogicalModuleId, Vec<DeviceCallRewriteRecord>>,
) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (module, rewrites) in map {
        module.hash_into(hasher);
        hasher.update(&(rewrites.len() as u64).to_be_bytes());
        for rewrite in rewrites {
            hash_len_prefixed_str(hasher, &rewrite.binding);
            hash_len_prefixed_str(hasher, &rewrite.orig_export);
            hash_len_prefixed_str(hasher, &rewrite.clone_export);
        }
    }
}

#[cfg(test)]
#[path = "package_kir_test.rs"]
mod package_kir_test;
