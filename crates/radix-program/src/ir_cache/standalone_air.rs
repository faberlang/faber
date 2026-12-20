//! Profile-keyed caching for canonical transformed schema-1 AIR graphs.
//!
//! Reuses [`GenerationStore`], [`BlobStore`], [`EffectivePolicyFingerprint`], and
//! [`DerivationKey`] to cache one canonical AIR document (`faber emit --target air` and standalone
//! consumers such as `stablehlo` / `--internal-standalone-air`) under an explicit
//! [`StandaloneAirTransformProfile`] bound to [`AirMathPolicy::AuthoredExact`] and
//! [`radix_module::services::AIR_TRANSFORM_SEQUENCE`].
//!
//! Every cache operation is strictly fail-closed:
//!
//! - Package AIR routes ([`StandaloneAirRoute::Package`]) are refused without enabling package AIR
//!   or consulting the store.
//! - Legacy pre-unification projected profiles ([`AirMathPolicy::MaterializedExecutable`]) are
//!   refused by canonical AIR cache validation so consumer-projected graphs can never alias
//!   canonical authored/transformed AIR.
//! - Missing or unproven dependency evidence, unknown producer build identities, or unavailable
//!   AIR codecs bypass the cache and lower normally without publishing.
//! - Reads open a [`PinnedGeneration`], verify blob and metadata digests, verify the exact
//!   single `+++ sexp air` section framing, verify route-specific admission facts
//!   (`standalone_boundary_checked` and `has_concrete_function`), and validate the selected
//!   S-expression through [`radix_module::services::air_validation::validate`]
//!   (`decode_document_validated`). Any corruption, mismatch, incomplete admission, or invalid
//!   section is rejected and falls back cleanly to fresh lowering.
//! - Fresh emission runs the ordinary AIR pipeline and admission checks intact, and refuses to
//!   publish when fresh dependency evidence is incomplete or disagrees with the caller-supplied
//!   digest map.
//! - Companion [`StandaloneAirCacheRecord`] metadata persists alongside the AIR payload inside the
//!   same [`GenerationManifest`] so GC preserves both blobs together and hits retain canonical
//!   diagnostic identities matching fresh evaluation.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use super::{
    ArtifactTier, BlobReadOutcome, BlobStoreError, CacheControlMode, CacheDegradationReason,
    DerivationInputs, DerivationKey, EffectivePolicyFingerprint, EntryMetadata, GenerationId,
    GenerationManifest, GenerationMissReason, GenerationOpenOutcome, GenerationStore,
    GenerationStoreError, LogicalModuleId, MergeConflictPolicy, ModuleArtifactRecord,
    PackageDerivationInputs, PackageInstanceId, PayloadDigest, PayloadEncoding, PinnedGeneration,
    PolicyDisableReason, PolicyFingerprintError, ProviderCarriageMode, ReuseEligibility,
    STORE_SCHEMA_VERSION, Sha256Hex, StoreContractError, StoreFaultPolicy, TierPolicy, TierProfile,
    compute_package_derivation_inputs_digest, hash_len_prefixed_str, validate_non_empty_field,
};

/// Schema version of [`StandaloneAirCacheRecord`] and [`StandaloneAirTransformProfile`].
pub const STANDALONE_AIR_CACHE_SCHEMA_VERSION: u32 = 2;

/// Prefix for canonical [`TierPolicy::Air::transform_profile`] keys produced by this module.
pub const STANDALONE_AIR_PROFILE_PREFIX: &str = "canonical-air-v2:";

/// Reserved source path inside the synthetic metadata package instance for cache metadata blobs.
pub const STANDALONE_AIR_METADATA_SOURCE_PATH: &str = "standalone-air-record.json";

/// Display name tag identifying standalone AIR metadata records inside a [`GenerationManifest`].
pub const STANDALONE_AIR_METADATA_DISPLAY_NAME: &str = "__faber_standalone_air_record_v1__";

const STANDALONE_AIR_META_SOURCE_ID_PREFIX: &str = "faber-ir-cache-meta:standalone-air:";
const TRANSFORM_PROFILE_DOMAIN_V1: &[u8] = b"faber.ir-cache.canonical-air.profile.v2\0";
const CACHE_RECORD_DOMAIN_V1: &[u8] = b"faber.ir-cache.canonical-air.record.v2\0";

/// Requested AIR emission route evaluated for standalone caching eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandaloneAirRoute {
    /// Single-unit standalone AIR module or library emission.
    Standalone,
    /// Package-level AIR route (unsupported; stays disabled and fail-closed).
    Package,
}

/// AIR emission admission mode applied when serving or lowering a canonical AIR document.
///
/// All three modes share the exact same canonical AIR transform profile and derivation key; the
/// mode governs which admission checks must be proven before a cached entry may be served.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandaloneAirMode {
    /// Canonical portable AIR emission (`faber emit --target air`).
    /// Admits modules with host entries or zero concrete functions.
    Canonical,
    /// Closed standalone module (`emit_standalone_air_document`).
    /// Rejects host entries, non-AIR functions, and empty modules.
    StrictModule,
    /// Standalone library projection (`emit_standalone_air_library_document`).
    /// Requires at least one concrete function; still rejects host helper dependencies.
    Library,
}

impl StandaloneAirMode {
    /// Canonical lowercase label for keying and display.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Canonical => "canonical",
            Self::StrictModule => "strict_module",
            Self::Library => "library",
        }
    }
}

/// Mathematical representation policy distinguishing canonical authored/transformed AIR from
/// legacy consumer-materialized graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AirMathPolicy {
    /// Materialized machine numeric types matching legacy pre-unification standalone lowering
    /// (`keep_authored_constants = false`, no `AirType::Exact` value tagging).
    ///
    /// Refused by canonical AIR cache validation so legacy projected graphs can never alias
    /// canonical transformed AIR.
    MaterializedExecutable,
    /// Canonical authored exact mathematical expressions preserved with AD/unroll/lift transforms
    /// (`keep_authored_constants = true`, `AirType::Exact` value tagging).
    AuthoredExact,
}

impl AirMathPolicy {
    /// Canonical lowercase label for keying and display.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MaterializedExecutable => "materialized_executable",
            Self::AuthoredExact => "authored_exact",
        }
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::MaterializedExecutable => 1,
            Self::AuthoredExact => 2,
        }
    }
}

/// Explicit, versioned transform profile identifying one canonical transformed AIR graph.
#[allow(clippy::struct_excessive_bools)] // WHY: each boolean is an independent transform choice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneAirTransformProfile {
    /// Schema version of this transform profile record; must equal
    /// [`STANDALONE_AIR_CACHE_SCHEMA_VERSION`].
    pub profile_schema_version: u32,
    /// AIR codec schema version (`radix_module::services::air_validation::SCHEMA`).
    pub air_schema_version: u32,
    /// Mathematical representation policy (must be [`AirMathPolicy::AuthoredExact`]).
    pub math_policy: AirMathPolicy,
    /// Whether structural records are projected to ascending UTF-8 field-order tuples (`false`
    /// for canonical AIR; consumers project at their own boundary).
    pub record_to_tuple_projection: bool,
    /// Whether dense type-ID remapping is applied before S-expression encoding.
    pub dense_type_id_remap: bool,
    /// Whether `AirType::Exact` value tagging is applied (`true` for canonical AIR).
    pub tag_exact_values: bool,
    /// Whether AIR operator fusion is disabled (`--no-fuse`).
    pub no_fuse: bool,
    /// Whether kernel determinism constraints are active (`--deterministic`).
    pub deterministic_kernels: bool,
    /// Whether kernel tier overrides are denied (`--safe`).
    pub deny_kernel_tiers: bool,
    /// Ordered list of named compiler transforms executed for this profile.
    pub transform_sequence: Vec<String>,
    /// Optional additional transform options sorted canonically by key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_options: BTreeMap<String, String>,
}

impl StandaloneAirTransformProfile {
    /// Build the canonical transformed AIR profile for driver `config`.
    #[cfg(feature = "device")]
    #[must_use]
    pub fn for_config(config: &radix_module::driver::Config, air_schema_version: u32) -> Self {
        let transform_sequence = radix_module::services::AIR_TRANSFORM_SEQUENCE
            .iter()
            .map(|step| (*step).to_owned())
            .collect();
        Self {
            profile_schema_version: STANDALONE_AIR_CACHE_SCHEMA_VERSION,
            air_schema_version,
            math_policy: AirMathPolicy::AuthoredExact,
            record_to_tuple_projection: false,
            dense_type_id_remap: true,
            tag_exact_values: true,
            no_fuse: config.no_fuse,
            deterministic_kernels: config.deterministic_kernels,
            deny_kernel_tiers: config.deny_kernel_tiers,
            transform_sequence,
            extra_options: BTreeMap::new(),
        }
    }

    /// Build the default canonical transformed AIR profile without reading a driver config.
    #[must_use]
    pub fn canonical(air_schema_version: u32) -> Self {
        let transform_sequence = default_transform_sequence()
            .iter()
            .map(|step| (*step).to_owned())
            .collect();
        Self {
            profile_schema_version: STANDALONE_AIR_CACHE_SCHEMA_VERSION,
            air_schema_version,
            math_policy: AirMathPolicy::AuthoredExact,
            record_to_tuple_projection: false,
            dense_type_id_remap: true,
            tag_exact_values: true,
            no_fuse: false,
            deterministic_kernels: false,
            deny_kernel_tiers: false,
            transform_sequence,
            extra_options: BTreeMap::new(),
        }
    }

    /// Validate that this profile describes a coherent canonical transformed AIR graph.
    ///
    /// # Errors
    ///
    /// Returns [`StandaloneAirCacheError::InvalidProfile`] when schema version, math policy,
    /// transform flags, transform sequence, or extra options violate canonical AIR rules.
    pub fn validate(&self) -> Result<(), StandaloneAirCacheError> {
        if self.profile_schema_version != STANDALONE_AIR_CACHE_SCHEMA_VERSION {
            return Err(StandaloneAirCacheError::InvalidProfile {
                detail: format!(
                    "unsupported canonical AIR profile schema version {} (expected {STANDALONE_AIR_CACHE_SCHEMA_VERSION})",
                    self.profile_schema_version
                ),
            });
        }
        if self.air_schema_version == 0 {
            return Err(StandaloneAirCacheError::InvalidProfile {
                detail: "air_schema_version must be >= 1".to_owned(),
            });
        }
        if self.math_policy != AirMathPolicy::AuthoredExact {
            return Err(StandaloneAirCacheError::InvalidProfile {
                detail: format!(
                    "canonical AIR cache refuses math policy `{}` (expected `{}`)",
                    self.math_policy.as_str(),
                    AirMathPolicy::AuthoredExact.as_str()
                ),
            });
        }
        if !self.tag_exact_values {
            return Err(StandaloneAirCacheError::InvalidProfile {
                detail: "canonical AIR profile requires tag_exact_values = true".to_owned(),
            });
        }
        if self.record_to_tuple_projection {
            return Err(StandaloneAirCacheError::InvalidProfile {
                detail: "canonical AIR profile cannot enable record_to_tuple_projection (projection belongs to consumers)".to_owned(),
            });
        }
        if !self.dense_type_id_remap {
            return Err(StandaloneAirCacheError::InvalidProfile {
                detail: "canonical AIR profile requires dense_type_id_remap = true".to_owned(),
            });
        }
        if self.transform_sequence.is_empty() {
            return Err(StandaloneAirCacheError::InvalidProfile {
                detail: "transform_sequence must not be empty".to_owned(),
            });
        }
        for step in &self.transform_sequence {
            validate_non_empty_field("standalone_air.profile.transform_sequence", step)?;
        }
        for (key, value) in &self.extra_options {
            validate_non_empty_field("standalone_air.profile.extra_options.key", key)?;
            if value.contains('\0') {
                return Err(StandaloneAirCacheError::InvalidProfile {
                    detail: format!("extra_options value for `{key}` must not contain NUL bytes"),
                });
            }
        }
        Ok(())
    }

    /// Compute the domain-separated SHA-256 digest over every field of this transform profile.
    ///
    /// Unlike [`Self::validate`], this hashes [`AirMathPolicy::MaterializedExecutable`] as well
    /// so callers and tests can directly verify domain separation between canonical and legacy
    /// projected profiles.
    #[must_use]
    pub fn digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(TRANSFORM_PROFILE_DOMAIN_V1);
        hasher.update(&self.profile_schema_version.to_be_bytes());
        hasher.update(&self.air_schema_version.to_be_bytes());
        hasher.update(&[
            self.math_policy.tag_byte(),
            u8::from(self.record_to_tuple_projection),
            u8::from(self.dense_type_id_remap),
            u8::from(self.tag_exact_values),
            u8::from(self.no_fuse),
            u8::from(self.deterministic_kernels),
            u8::from(self.deny_kernel_tiers),
        ]);
        hasher.update(&(self.transform_sequence.len() as u64).to_be_bytes());
        for step in &self.transform_sequence {
            hash_len_prefixed_str(&mut hasher, step);
        }
        hasher.update(&(self.extra_options.len() as u64).to_be_bytes());
        for (key, value) in &self.extra_options {
            hash_len_prefixed_str(&mut hasher, key);
            hash_len_prefixed_str(&mut hasher, value);
        }
        Sha256Hex::from_hasher(hasher)
    }

    /// Compute the canonical [`TierPolicy::Air::transform_profile`] string identifier.
    ///
    /// # Errors
    ///
    /// Returns [`StandaloneAirCacheError::InvalidProfile`] if validation fails.
    pub fn profile_id(&self) -> Result<String, StandaloneAirCacheError> {
        self.validate()?;
        Ok(format!(
            "{STANDALONE_AIR_PROFILE_PREFIX}{}",
            self.digest().as_str()
        ))
    }

    /// Build the matching [`TierProfile`] for storing this projection in [`GenerationStore`].
    ///
    /// # Errors
    ///
    /// Returns [`StandaloneAirCacheError::InvalidProfile`] if validation fails.
    pub fn to_tier_profile(&self) -> Result<TierProfile, StandaloneAirCacheError> {
        let transform_profile = self.profile_id()?;
        Ok(TierProfile {
            schema_version: self.air_schema_version,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Air { transform_profile },
        })
    }
}

fn default_transform_sequence() -> &'static [&'static str] {
    &[
        "lower_air_with_origins",
        "validate_primal_air",
        "synthesize_backward_companions",
        "validate_companion_air",
        "dense_type_id_remap",
        "project_air_types",
        "project_exact_values",
        "assemble_validate_sexp_document",
    ]
}

/// Caller-supplied dependency evidence for a standalone AIR lookup/publish attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StandaloneAirDependencyEvidence {
    /// Complete map of resolved direct import keys to normalized interface SHA-256 digests.
    /// An empty map asserts the module has zero direct imports.
    Complete(BTreeMap<String, Sha256Hex>),
    /// Dependency evidence is incomplete or cannot be proven; lower normally without caching.
    Unknown {
        /// Human-readable reason dependency evidence is unavailable.
        reason: String,
    },
}

/// Owned, canonical diagnostic argument stored alongside cached standalone AIR metadata.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedDiagnosticArg {
    /// Static argument key from the diagnostic catalog.
    pub name: String,
    /// Structured argument value.
    pub value: String,
}

/// Owned byte span stored inside [`CachedDiagnosticIdentity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedDiagnosticSpan {
    /// Inclusive start byte offset.
    pub start: u32,
    /// Exclusive end byte offset.
    pub end: u32,
}

/// Owned canonical identity of a retained analysis diagnostic (independent of rendered prose).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedDiagnosticIdentity {
    /// Diagnostic severity label (`"error"`, `"warning"`, or `"info"`).
    pub severity: String,
    /// Producing compiler phase label.
    pub phase: String,
    /// Optional catalog code string (for example `"W0001"` or `"E1765"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Optional central-registry diagnostic ID string (for example `"W0001"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_id: Option<String>,
    /// Ordered structured arguments.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<CachedDiagnosticArg>,
    /// Source file label.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub file: String,
    /// Optional byte span.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span: Option<CachedDiagnosticSpan>,
    /// Optional one-based physical line number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
}

impl CachedDiagnosticIdentity {
    /// Extract canonical owned identity fields from a live compiler diagnostic.
    #[must_use]
    pub fn from_diagnostic(diagnostic: &radix_module::diagnostics::Diagnostic) -> Self {
        use radix_module::diagnostics::Severity;
        let severity = match diagnostic.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Info => "info",
        };
        Self {
            severity: severity.to_owned(),
            phase: diagnostic.phase.to_string(),
            code: diagnostic.code.map(str::to_owned),
            diagnostic_id: diagnostic.diagnostic_id.map(|id| id.to_string()),
            args: diagnostic
                .args
                .iter()
                .map(|arg| CachedDiagnosticArg {
                    name: arg.name.to_owned(),
                    value: arg.value.clone(),
                })
                .collect(),
            file: diagnostic.file.clone(),
            span: diagnostic.span.map(|span| CachedDiagnosticSpan {
                start: span.start,
                end: span.end,
            }),
            line: diagnostic.line,
        }
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.severity);
        hash_len_prefixed_str(hasher, &self.phase);
        hash_opt_str(hasher, self.code.as_deref());
        hash_opt_str(hasher, self.diagnostic_id.as_deref());
        hasher.update(&(self.args.len() as u64).to_be_bytes());
        for arg in &self.args {
            hash_len_prefixed_str(hasher, &arg.name);
            hash_len_prefixed_str(hasher, &arg.value);
        }
        hash_len_prefixed_str(hasher, &self.file);
        match self.span {
            Some(span) => {
                hasher.update(&[1]);
                hasher.update(&span.start.to_be_bytes());
                hasher.update(&span.end.to_be_bytes());
            }
            None => hasher.update(&[0]),
        }
        match self.line {
            Some(line) => {
                hasher.update(&[1]);
                hasher.update(&line.to_be_bytes());
            }
            None => hasher.update(&[0]),
        }
    }
}

/// Admission checks recorded alongside a cached canonical AIR payload.
#[allow(clippy::struct_excessive_bools)] // WHY: each boolean records an independent admission gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneAirAdmissionFacts {
    /// AIR codec was compiled in and available during emission.
    pub air_codec_available: bool,
    /// Whole-module standalone boundary check (`standalone_air::check_source`) passed and the
    /// module contains at least one concrete function.
    pub standalone_boundary_checked: bool,
    /// Encoded document contains at least one concrete function (required for `Library` and
    /// `StrictModule`).
    pub has_concrete_function: bool,
    /// Structural document validation passed before encoding.
    pub document_validated: bool,
    /// Decoded `+++ sexp air` section passed `air_validation::validate`
    /// (`decode_document_validated`).
    pub section_validated: bool,
}

impl StandaloneAirAdmissionFacts {
    /// Return `true` when base canonical AIR integrity checks are recorded.
    #[must_use]
    pub const fn is_valid_canonical(self) -> bool {
        self.air_codec_available && self.document_validated && self.section_validated
    }

    /// Return `true` when all admission checks required for `mode` are recorded.
    #[must_use]
    pub const fn is_complete_for(self, mode: StandaloneAirMode) -> bool {
        let mode_ok = match mode {
            StandaloneAirMode::Canonical => true,
            StandaloneAirMode::Library => self.has_concrete_function,
            StandaloneAirMode::StrictModule => {
                self.standalone_boundary_checked && self.has_concrete_function
            }
        };
        self.is_valid_canonical() && mode_ok
    }

    fn hash_into(self, hasher: &mut handroll::Sha256) {
        hasher.update(&[
            u8::from(self.air_codec_available),
            u8::from(self.standalone_boundary_checked),
            u8::from(self.has_concrete_function),
            u8::from(self.document_validated),
            u8::from(self.section_validated),
        ]);
    }
}

/// Companion metadata record persisted alongside each cached standalone AIR payload blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneAirCacheRecord {
    /// Schema version of this metadata record; must equal [`STANDALONE_AIR_CACHE_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// AIR codec schema version used to encode the payload.
    pub air_schema_version: u32,
    /// Derivation key binding module, source, dependencies, policy, and transform profile.
    pub derivation_key: DerivationKey,
    /// Digest of the [`EffectivePolicyFingerprint`] active during emission.
    pub policy_fingerprint_digest: Sha256Hex,
    /// SHA-256 digest of the raw source bytes.
    pub source_digest: Sha256Hex,
    /// Resolved direct dependency digests keyed by canonical import key.
    pub dependency_digests: BTreeMap<String, Sha256Hex>,
    /// Explicit transform profile used to produce this projection.
    pub transform_profile: StandaloneAirTransformProfile,
    /// Producer build identity bound to this cached artifact.
    pub producer_build_identity: String,
    /// Digest of the full `+++ sexp air` document blob.
    pub payload_digest: PayloadDigest,
    /// Proven admission checks performed during emission.
    pub admission: StandaloneAirAdmissionFacts,
    /// Canonical identities of soft diagnostics retained from analysis.
    pub diagnostics: Vec<CachedDiagnosticIdentity>,
}

impl StandaloneAirCacheRecord {
    /// Compute the domain-separated SHA-256 digest of this metadata record.
    #[must_use]
    pub fn record_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(CACHE_RECORD_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        hasher.update(&self.air_schema_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, self.derivation_key.as_str());
        hash_len_prefixed_str(&mut hasher, self.policy_fingerprint_digest.as_str());
        hash_len_prefixed_str(&mut hasher, self.source_digest.as_str());
        hasher.update(&(self.dependency_digests.len() as u64).to_be_bytes());
        for (key, digest) in &self.dependency_digests {
            hash_len_prefixed_str(&mut hasher, key);
            hash_len_prefixed_str(&mut hasher, digest.as_str());
        }
        hash_len_prefixed_str(&mut hasher, self.transform_profile.digest().as_str());
        hash_len_prefixed_str(&mut hasher, &self.producer_build_identity);
        hash_len_prefixed_str(&mut hasher, self.payload_digest.sha256.as_str());
        hasher.update(&self.payload_digest.byte_len.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, self.payload_digest.encoding.as_str());
        self.admission.hash_into(&mut hasher);
        hasher.update(&(self.diagnostics.len() as u64).to_be_bytes());
        for diagnostic in &self.diagnostics {
            diagnostic.hash_into(&mut hasher);
        }
        Sha256Hex::from_hasher(hasher)
    }

    /// Validate schema version, profile coherence, digests, and admission completeness.
    ///
    /// # Errors
    ///
    /// Returns [`StandaloneAirCacheError`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), StandaloneAirCacheError> {
        if self.schema_version != STANDALONE_AIR_CACHE_SCHEMA_VERSION {
            return Err(StandaloneAirCacheError::InvalidProfile {
                detail: format!(
                    "unsupported standalone AIR cache record schema version {} (expected {STANDALONE_AIR_CACHE_SCHEMA_VERSION})",
                    self.schema_version
                ),
            });
        }
        self.transform_profile.validate()?;
        if self.air_schema_version != self.transform_profile.air_schema_version {
            return Err(StandaloneAirCacheError::InvalidProfile {
                detail: format!(
                    "record air_schema_version {} disagrees with profile air_schema_version {}",
                    self.air_schema_version, self.transform_profile.air_schema_version
                ),
            });
        }
        self.derivation_key
            .validate("standalone_air.record.derivation_key")?;
        validate_producer_build_identity(&self.producer_build_identity)?;
        self.policy_fingerprint_digest
            .validate("standalone_air.record.policy_fingerprint_digest")?;
        self.source_digest
            .validate("standalone_air.record.source_digest")?;
        self.payload_digest
            .validate("standalone_air.record.payload_digest")?;
        for (key, digest) in &self.dependency_digests {
            validate_non_empty_field("standalone_air.record.dependency_digests.key", key)?;
            digest.validate("standalone_air.record.dependency_digests.value")?;
        }
        if !self.admission.is_valid_canonical() {
            return Err(StandaloneAirCacheError::InvalidProfile {
                detail: "canonical AIR cache record has incomplete admission facts".to_owned(),
            });
        }
        Ok(())
    }

    /// Serialize this record to canonical JSON after validating invariants.
    ///
    /// # Errors
    ///
    /// Returns [`StandaloneAirCacheError`] if validation or encoding fails.
    pub fn to_canonical_json(&self) -> Result<String, StandaloneAirCacheError> {
        self.validate()?;
        serde_json::to_string(self).map_err(|error| {
            StandaloneAirCacheError::Contract(StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })
        })
    }

    /// Deserialize and validate a canonical JSON [`StandaloneAirCacheRecord`].
    ///
    /// # Errors
    ///
    /// Returns [`StandaloneAirCacheError`] if JSON decoding or validation fails.
    pub fn from_canonical_json(input: &str) -> Result<Self, StandaloneAirCacheError> {
        let record: Self = serde_json::from_str(input).map_err(|error| {
            StandaloneAirCacheError::Contract(StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })
        })?;
        record.validate()?;
        Ok(record)
    }
}

/// Explicit reason why a standalone AIR cache lookup missed, rejected an entry, or bypassed reuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StandaloneAirMissReason {
    /// Operator bypass (`CacheControlMode::Bypass`) disabled reads and writes.
    Bypassed,
    /// Package AIR is not enabled and remains fail-closed.
    UnsupportedPackageAir,
    /// Caller supplied a legacy/unsupported mathematical policy (such as `MaterializedExecutable`).
    UnsupportedMathPolicy {
        /// Rejected mathematical policy.
        found: AirMathPolicy,
    },
    /// AIR codec support is not compiled in (`air_validation::AVAILABLE == false`).
    AirCodecUnavailable,
    /// Effective policy fingerprint explicitly disabled cache reuse.
    PolicyReuseDisabled(PolicyDisableReason),
    /// Transform profile disagrees with the active effective policy fingerprint.
    ProfilePolicyMismatch {
        /// Mismatch detail.
        detail: String,
    },
    /// Caller or analysis lacked complete dependency evidence.
    InsufficientDependencyEvidence {
        /// Reason dependency evidence was insufficient.
        reason: String,
    },
    /// Fresh analysis reported different dependency digests than the caller supplied.
    DependencyEvidenceMismatch,
    /// Store read failed under [`StoreFaultPolicy::FailOpen`].
    StoreUnavailable {
        /// Error detail.
        detail: String,
    },
    /// No complete generation exists in the store.
    GenerationMissing,
    /// Current generation does not carry this `(module, Air, profile)` slot.
    ArtifactMissing,
    /// Stored artifact derivation key differed from the current request key.
    DerivationKeyMismatch,
    /// Stored payload blob was missing or failed SHA-256 verification.
    CorruptPayload {
        /// Verification failure detail.
        detail: String,
    },
    /// Cached document framing was not exactly one standalone `+++ sexp air` section.
    InvalidSectionFraming {
        /// Framing failure detail.
        detail: String,
    },
    /// Selected AIR section failed codec decoding, schema verification, or structural validation.
    InvalidAirSection {
        /// Validation failure detail.
        detail: String,
    },
    /// Companion metadata artifact was missing, corrupt, or failed JSON decoding.
    CorruptMetadata {
        /// Failure detail.
        detail: String,
    },
    /// Companion metadata record did not match the current request key, profile, or payload digest.
    MetadataMismatch {
        /// Mismatch detail.
        detail: String,
    },
    /// Companion metadata record omitted required admission facts.
    IncompleteAdmission,
}

/// Outcome returned by [`emit_or_load_standalone_air`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StandaloneAirCacheOutcome {
    /// Served a digest-verified, section-validated artifact directly from the generation store.
    Hit {
        /// Derivation key matched on hit.
        derivation_key: DerivationKey,
        /// Generation ID pinned while reading the hit.
        generation_id: GenerationId,
    },
    /// Lowered fresh after `reason` and atomically published the validated entry.
    MissAndPublished {
        /// Derivation key published.
        derivation_key: DerivationKey,
        /// Generation ID committed by publication.
        generation_id: GenerationId,
        /// Reason the cache did not serve the request.
        reason: StandaloneAirMissReason,
    },
    /// Lowered fresh without reading/writing cache or after a fail-open degradation.
    ComputedUncached {
        /// Reason caching was bypassed, refused, or degraded.
        reason: StandaloneAirMissReason,
        /// Optional degradation classification when a fail-open store error occurred.
        degraded: Option<CacheDegradationReason>,
    },
}

/// Errors returned by standalone AIR cache validation, emission, or fail-closed store operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StandaloneAirCacheError {
    /// Store-contract validation error.
    Contract(StoreContractError),
    /// Effective policy fingerprint error.
    Policy(PolicyFingerprintError),
    /// Generation store I/O, safety, or commit error (returned only in fail-closed mode).
    Store(GenerationStoreError),
    /// Invalid or incompatible transform profile or cache metadata record.
    InvalidProfile {
        /// Human-readable validation failure reason.
        detail: String,
    },
    /// Ordinary standalone AIR analysis, admission, or lowering failed.
    EmitFailed {
        /// Formatted diagnostic lines matching `emit_standalone_air_*` errors.
        messages: Vec<String>,
    },
}

impl fmt::Display for StandaloneAirCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract(error) => write!(f, "{error}"),
            Self::Policy(error) => write!(f, "{error}"),
            Self::Store(error) => write!(f, "{error}"),
            Self::InvalidProfile { detail } => {
                write!(f, "invalid standalone AIR cache profile: {detail}")
            }
            Self::EmitFailed { messages } => write!(f, "{}", messages.join("\n")),
        }
    }
}

impl std::error::Error for StandaloneAirCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Contract(error) => Some(error),
            Self::Policy(error) => Some(error),
            Self::Store(error) => Some(error),
            Self::InvalidProfile { .. } | Self::EmitFailed { .. } => None,
        }
    }
}

impl From<StoreContractError> for StandaloneAirCacheError {
    fn from(error: StoreContractError) -> Self {
        Self::Contract(error)
    }
}

impl From<PolicyFingerprintError> for StandaloneAirCacheError {
    fn from(error: PolicyFingerprintError) -> Self {
        Self::Policy(error)
    }
}

impl From<GenerationStoreError> for StandaloneAirCacheError {
    fn from(error: GenerationStoreError) -> Self {
        Self::Store(error)
    }
}

/// Complete request describing one canonical AIR cache lookup-or-emit call.
pub struct StandaloneAirCacheRequest<'a> {
    /// Requested route; [`StandaloneAirRoute::Package`] always stays disabled and fail-closed.
    pub route: StandaloneAirRoute,
    /// Admission mode enforced on cache hits and fresh lowering (`Canonical`, `StrictModule`, or
    /// `Library`). Does not alter the canonical derivation key.
    pub mode: StandaloneAirMode,
    /// Canonical logical module identity.
    pub module: LogicalModuleId,
    /// Optional human-readable module display name (metadata only).
    pub display_name: Option<String>,
    /// Source name/path passed into the compiler frontend (used for import discovery).
    pub source_name: &'a str,
    /// Exact raw source text bytes hashed into the derivation key and passed to the compiler.
    pub raw_source: &'a str,
    /// Producer/compiler version string participating in derivation.
    pub producer_version: &'a str,
    /// Concrete producer build identity (for example git commit or build hash).
    /// Must be non-empty, not `"unknown"`, and contain no NUL bytes to enable caching.
    pub producer_build_identity: Option<&'a str>,
    /// Active Faber language edition name.
    pub edition: &'a str,
    /// Explicit transform profile governing the standalone projection.
    pub transform_profile: StandaloneAirTransformProfile,
    /// Caller-supplied direct dependency evidence.
    pub dependency_evidence: StandaloneAirDependencyEvidence,
    /// Complete effective policy fingerprint for the invocation.
    pub policy_fingerprint: &'a EffectivePolicyFingerprint,
    /// Operator cache bypass mode (`FABER_IR_CACHE_BYPASS`).
    pub control_mode: CacheControlMode,
    /// Fault-handling policy (`FailOpen` degrades to fresh lowering; `Strict` errors).
    pub fault_policy: StoreFaultPolicy,
    /// Compiler driver configuration passed verbatim on fresh lowering.
    pub config: radix_module::driver::Config,
}

/// Result returned by [`emit_or_load_standalone_air`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandaloneAirCacheResult {
    /// Full standalone `+++ sexp air\n...` document text.
    pub text: String,
    /// Validated inner S-expression payload.
    pub payload: String,
    /// AIR codec schema version.
    pub schema_version: u32,
    /// Canonical identities of soft diagnostics retained from analysis.
    pub diagnostics: Vec<CachedDiagnosticIdentity>,
    /// Hit, miss+publish, or uncached computation outcome.
    pub outcome: StandaloneAirCacheOutcome,
    /// Derivation key computed for this request, when eligible for keying.
    pub derivation_key: Option<DerivationKey>,
    /// Canonical transform profile identifier, when profile validation succeeded.
    pub profile_id: Option<String>,
}

/// Derive the canonical `(DerivationKey, TierProfile)` for a standalone AIR projection.
///
/// # Errors
///
/// Returns [`StandaloneAirCacheError`] if `transform_profile` or derivation inputs fail
/// validation.
pub fn derive_standalone_air_key(
    module: &LogicalModuleId,
    source_digest: &Sha256Hex,
    producer_version: &str,
    producer_build_identity: &str,
    edition: &str,
    transform_profile: &StandaloneAirTransformProfile,
    policy_fingerprint_digest: &Sha256Hex,
    dependency_digests: &BTreeMap<String, Sha256Hex>,
) -> Result<(DerivationKey, TierProfile), StandaloneAirCacheError> {
    validate_producer_build_identity(producer_build_identity)?;
    let tier_profile = transform_profile.to_tier_profile()?;
    let mut semantic_options = BTreeMap::new();
    semantic_options.insert(
        "air_schema_version".to_owned(),
        transform_profile.air_schema_version.to_string(),
    );
    semantic_options.insert(
        "effective_policy_digest".to_owned(),
        policy_fingerprint_digest.as_str().to_owned(),
    );
    semantic_options.insert(
        "math_policy".to_owned(),
        transform_profile.math_policy.as_str().to_owned(),
    );
    semantic_options.insert(
        "producer_build_identity".to_owned(),
        producer_build_identity.to_owned(),
    );
    semantic_options.insert(
        "transform_profile_digest".to_owned(),
        transform_profile.digest().as_str().to_owned(),
    );

    let inputs = DerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        module: module.clone(),
        tier: ArtifactTier::Air,
        profile: tier_profile.clone(),
        source_digest: source_digest.clone(),
        producer_version: producer_version.to_owned(),
        edition: edition.to_owned(),
        semantic_options,
        dependency_digests: dependency_digests.clone(),
        upstream_derivation: None,
    };
    let key = DerivationKey::derive(&inputs)?;
    Ok((key, tier_profile))
}

/// Validate a standalone `+++ sexp air` document and return its inner S-expression payload.
///
/// Rejects documents containing authored Faber source, multiple/missing IR sections, unexpected
/// schema versions, malformed S-expressions, or codec validation failures.
///
/// # Errors
///
/// Returns [`StandaloneAirMissReason::InvalidSectionFraming`] or
/// [`StandaloneAirMissReason::InvalidAirSection`] on any validation failure.
pub fn validate_standalone_air_section(
    document_text: &str,
    expected_schema_version: u32,
) -> Result<String, StandaloneAirMissReason> {
    if !radix_module::services::air_validation::AVAILABLE {
        return Err(StandaloneAirMissReason::AirCodecUnavailable);
    }
    let split = radix_module::driver::split_frontmatter(document_text).map_err(|error| {
        StandaloneAirMissReason::InvalidSectionFraming {
            detail: format!("failed to parse cached AIR document framing: {error:?}"),
        }
    })?;
    if split.has_program || !split.body.trim().is_empty() {
        return Err(StandaloneAirMissReason::InvalidSectionFraming {
            detail: "cached standalone AIR document unexpectedly contains authored Faber source"
                .to_owned(),
        });
    }
    let ir_sections = split.ir_sections();
    if ir_sections.len() != 1 {
        return Err(StandaloneAirMissReason::InvalidSectionFraming {
            detail: format!(
                "expected exactly 1 IR section in cached standalone AIR document, found {}",
                ir_sections.len()
            ),
        });
    }
    let Some(section) = split.air_section() else {
        return Err(StandaloneAirMissReason::InvalidSectionFraming {
            detail: "cached standalone AIR document is missing its `+++ sexp air` section"
                .to_owned(),
        });
    };
    let content = section.content;
    if content.trim().is_empty() {
        return Err(StandaloneAirMissReason::InvalidAirSection {
            detail: "cached `+++ sexp air` section is empty".to_owned(),
        });
    }
    let expected_schema_token = format!("(schema {expected_schema_version})");
    if !content.contains(&expected_schema_token) {
        return Err(StandaloneAirMissReason::InvalidAirSection {
            detail: format!(
                "cached AIR section does not declare expected `{expected_schema_token}`"
            ),
        });
    }
    radix_module::services::air_validation::validate(content)
        .map_err(|detail| StandaloneAirMissReason::InvalidAirSection { detail })?;
    Ok(content.to_owned())
}

/// Look up a validated standalone AIR artifact in `store` or lower, validate, and publish it.
///
/// Ordinary admission checks and diagnostics are preserved identically to
/// `radix_module::services::emit_standalone_air_document` /
/// `emit_standalone_air_library_document`.
///
/// # Errors
///
/// Returns [`StandaloneAirCacheError`] when standalone AIR emission fails, when the transform
/// profile is invalid, or when a store error occurs under [`StoreFaultPolicy::Strict`].
pub fn emit_or_load_standalone_air(
    store: &GenerationStore,
    request: &StandaloneAirCacheRequest<'_>,
) -> Result<StandaloneAirCacheResult, StandaloneAirCacheError> {
    emit_or_load_standalone_air_with_emitter(store, request, emit_fresh_standalone_air)
}

#[cfg(feature = "device")]
struct FreshStandaloneAir {
    text: String,
    payload: String,
    schema_version: u32,
    imported_interface_digests: Option<Vec<String>>,
    diagnostics: Vec<CachedDiagnosticIdentity>,
    strict_module_admitted: bool,
    library_admitted: bool,
}

#[cfg(feature = "device")]
fn emit_fresh_standalone_air(
    request: &StandaloneAirCacheRequest<'_>,
) -> Result<FreshStandaloneAir, StandaloneAirCacheError> {
    let emitted = match request.mode {
        StandaloneAirMode::Canonical => {
            radix_module::services::emit_portable_air_document_with_evidence(
                request.source_name,
                request.raw_source,
                request.config.clone(),
            )
        }
        StandaloneAirMode::StrictModule => {
            radix_module::services::emit_standalone_air_document_with_evidence(
                request.source_name,
                request.raw_source,
                request.config.clone(),
            )
        }
        StandaloneAirMode::Library => {
            radix_module::services::emit_standalone_air_library_document_with_evidence(
                request.source_name,
                request.raw_source,
                request.config.clone(),
            )
        }
    }
    .map_err(|messages| StandaloneAirCacheError::EmitFailed { messages })?;

    Ok(FreshStandaloneAir {
        text: emitted.text,
        payload: emitted.payload,
        schema_version: emitted.schema_version,
        imported_interface_digests: emitted.imported_interface_digests,
        diagnostics: emitted
            .diagnostics
            .iter()
            .map(CachedDiagnosticIdentity::from_diagnostic)
            .collect(),
        strict_module_admitted: emitted.strict_module_admitted,
        library_admitted: emitted.library_admitted,
    })
}

#[cfg(not(feature = "device"))]
struct FreshStandaloneAir {
    text: String,
    payload: String,
    schema_version: u32,
    imported_interface_digests: Option<Vec<String>>,
    diagnostics: Vec<CachedDiagnosticIdentity>,
    strict_module_admitted: bool,
    library_admitted: bool,
}

#[cfg(not(feature = "device"))]
fn emit_fresh_standalone_air(
    _request: &StandaloneAirCacheRequest<'_>,
) -> Result<FreshStandaloneAir, StandaloneAirCacheError> {
    Err(StandaloneAirCacheError::EmitFailed {
        messages: vec!["error: standalone AIR emission requires the `device` feature".to_owned()],
    })
}

fn emit_or_load_standalone_air_with_emitter<F>(
    store: &GenerationStore,
    request: &StandaloneAirCacheRequest<'_>,
    emit_fn: F,
) -> Result<StandaloneAirCacheResult, StandaloneAirCacheError>
where
    F: FnOnce(
        &StandaloneAirCacheRequest<'_>,
    ) -> Result<FreshStandaloneAir, StandaloneAirCacheError>,
{
    // Package AIR stays explicitly disabled and fail-closed.
    if request.route == StandaloneAirRoute::Package {
        return Err(StandaloneAirCacheError::EmitFailed {
            messages: vec![
                "error: package AIR caching and emission are not enabled on this route".to_owned(),
            ],
        });
    }

    // Refuse legacy projected math policies so consumer-projected graphs never alias canonical AIR.
    if request.transform_profile.math_policy != AirMathPolicy::AuthoredExact {
        return Err(StandaloneAirCacheError::InvalidProfile {
            detail: format!(
                "canonical AIR cache refuses math policy `{}` (expected `{}`)",
                request.transform_profile.math_policy.as_str(),
                AirMathPolicy::AuthoredExact.as_str()
            ),
        });
    }

    // Reject embedded NUL bytes in producer_build_identity before consulting or bypassing cache.
    if let Some(build_id) = request.producer_build_identity
        && build_id.contains('\0')
    {
        return Err(StandaloneAirCacheError::InvalidProfile {
            detail: "producer_build_identity must not contain NUL bytes".to_owned(),
        });
    }

    // Validate profile invariants before considering any cached entry.
    let profile_id = request.transform_profile.profile_id()?;
    let tier_profile = request.transform_profile.to_tier_profile()?;

    // Gate on AIR codec availability, operator bypass, policy reuse eligibility, and profile match.
    let uncached_reason = preflight_eligibility(request, &tier_profile);
    if let Some(reason) = uncached_reason {
        let fresh = emit_fn(request)?;
        return Ok(StandaloneAirCacheResult {
            text: fresh.text,
            payload: fresh.payload,
            schema_version: fresh.schema_version,
            diagnostics: fresh.diagnostics,
            outcome: StandaloneAirCacheOutcome::ComputedUncached {
                reason,
                degraded: None,
            },
            derivation_key: None,
            profile_id: Some(profile_id),
        });
    }

    let policy_digest = match request.policy_fingerprint.reuse_eligibility() {
        ReuseEligibility::Enabled(digest) => digest,
        ReuseEligibility::Disabled(disable_reason) => {
            let fresh = emit_fn(request)?;
            return Ok(StandaloneAirCacheResult {
                text: fresh.text,
                payload: fresh.payload,
                schema_version: fresh.schema_version,
                diagnostics: fresh.diagnostics,
                outcome: StandaloneAirCacheOutcome::ComputedUncached {
                    reason: StandaloneAirMissReason::PolicyReuseDisabled(disable_reason),
                    degraded: None,
                },
                derivation_key: None,
                profile_id: Some(profile_id),
            });
        }
    };

    let Some(producer_build_identity) = request
        .producer_build_identity
        .filter(|value| is_known_build_identity(value))
    else {
        let fresh = emit_fn(request)?;
        return Ok(StandaloneAirCacheResult {
            text: fresh.text,
            payload: fresh.payload,
            schema_version: fresh.schema_version,
            diagnostics: fresh.diagnostics,
            outcome: StandaloneAirCacheOutcome::ComputedUncached {
                reason: StandaloneAirMissReason::PolicyReuseDisabled(
                    PolicyDisableReason::UnknownProducerBuildIdentity,
                ),
                degraded: None,
            },
            derivation_key: None,
            profile_id: Some(profile_id),
        });
    };
    if request
        .policy_fingerprint
        .producer
        .build_identity
        .as_deref()
        != Some(producer_build_identity)
    {
        let fresh = emit_fn(request)?;
        return Ok(StandaloneAirCacheResult {
            text: fresh.text,
            payload: fresh.payload,
            schema_version: fresh.schema_version,
            diagnostics: fresh.diagnostics,
            outcome: StandaloneAirCacheOutcome::ComputedUncached {
                reason: StandaloneAirMissReason::ProfilePolicyMismatch {
                    detail: "request producer_build_identity disagrees with effective policy fingerprint".to_owned(),
                },
                degraded: None,
            },
            derivation_key: None,
            profile_id: Some(profile_id),
        });
    }

    let dependency_digests = match &request.dependency_evidence {
        StandaloneAirDependencyEvidence::Complete(digests) => digests,
        StandaloneAirDependencyEvidence::Unknown { reason } => {
            let fresh = emit_fn(request)?;
            return Ok(StandaloneAirCacheResult {
                text: fresh.text,
                payload: fresh.payload,
                schema_version: fresh.schema_version,
                diagnostics: fresh.diagnostics,
                outcome: StandaloneAirCacheOutcome::ComputedUncached {
                    reason: StandaloneAirMissReason::InsufficientDependencyEvidence {
                        reason: reason.clone(),
                    },
                    degraded: None,
                },
                derivation_key: None,
                profile_id: Some(profile_id),
            });
        }
    };

    let source_digest = Sha256Hex::of_bytes(request.raw_source.as_bytes());
    let (derivation_key, _) = derive_standalone_air_key(
        &request.module,
        &source_digest,
        request.producer_version,
        producer_build_identity,
        request.edition,
        &request.transform_profile,
        &policy_digest,
        dependency_digests,
    )?;
    let meta_module = metadata_module_id(&request.module, &request.transform_profile.digest())?;

    // Attempt reader-pinned cache lookup with full digest + metadata + AIR section validation.
    let miss_reason = match try_read_cached_standalone_air(
        store,
        &ReadCheck {
            request,
            tier_profile: &tier_profile,
            meta_module: &meta_module,
            expected_key: &derivation_key,
            expected_producer_build_identity: producer_build_identity,
            expected_policy_digest: &policy_digest,
            expected_source_digest: &source_digest,
            expected_dependencies: dependency_digests,
        },
    ) {
        Ok(ReadOutcome::Hit(result)) => return Ok(result),
        Ok(ReadOutcome::Miss(reason)) => reason,
        Err(error) => match request.fault_policy {
            StoreFaultPolicy::Strict => return Err(StandaloneAirCacheError::Store(error)),
            StoreFaultPolicy::FailOpen => {
                let fresh = emit_fn(request)?;
                return Ok(StandaloneAirCacheResult {
                    text: fresh.text,
                    payload: fresh.payload,
                    schema_version: fresh.schema_version,
                    diagnostics: fresh.diagnostics,
                    outcome: StandaloneAirCacheOutcome::ComputedUncached {
                        reason: StandaloneAirMissReason::StoreUnavailable {
                            detail: error.to_string(),
                        },
                        degraded: Some(classify_store_degradation("read_standalone_air", &error)),
                    },
                    derivation_key: Some(derivation_key),
                    profile_id: Some(profile_id),
                });
            }
        },
    };

    // Cache miss or rejected corrupt entry: run ordinary standalone AIR emission intact.
    let fresh = emit_fn(request)?;

    // Refuse to publish when fresh analysis cannot prove dependency completeness or disagrees with
    // the caller-supplied dependency digests.
    if let Some(evidence_miss) = verify_fresh_dependency_evidence(
        dependency_digests,
        fresh.imported_interface_digests.as_deref(),
    ) {
        return Ok(StandaloneAirCacheResult {
            text: fresh.text,
            payload: fresh.payload,
            schema_version: fresh.schema_version,
            diagnostics: fresh.diagnostics,
            outcome: StandaloneAirCacheOutcome::ComputedUncached {
                reason: evidence_miss,
                degraded: None,
            },
            derivation_key: Some(derivation_key),
            profile_id: Some(profile_id),
        });
    }

    // Validate the freshly emitted `+++ sexp air` section before committing it to the store.
    if let Err(validation_miss) =
        validate_standalone_air_section(&fresh.text, request.transform_profile.air_schema_version)
    {
        return Ok(StandaloneAirCacheResult {
            text: fresh.text,
            payload: fresh.payload,
            schema_version: fresh.schema_version,
            diagnostics: fresh.diagnostics,
            outcome: StandaloneAirCacheOutcome::ComputedUncached {
                reason: validation_miss,
                degraded: None,
            },
            derivation_key: Some(derivation_key),
            profile_id: Some(profile_id),
        });
    }

    match publish_standalone_air(
        store,
        request,
        &tier_profile,
        &meta_module,
        &derivation_key,
        producer_build_identity,
        &policy_digest,
        &source_digest,
        dependency_digests,
        &fresh,
    ) {
        Ok(generation_id) => Ok(StandaloneAirCacheResult {
            text: fresh.text,
            payload: fresh.payload,
            schema_version: fresh.schema_version,
            diagnostics: fresh.diagnostics,
            outcome: StandaloneAirCacheOutcome::MissAndPublished {
                derivation_key: derivation_key.clone(),
                generation_id,
                reason: miss_reason,
            },
            derivation_key: Some(derivation_key),
            profile_id: Some(profile_id),
        }),
        Err(error) => match request.fault_policy {
            StoreFaultPolicy::Strict => Err(error),
            StoreFaultPolicy::FailOpen => {
                let degraded = match &error {
                    StandaloneAirCacheError::Store(store_err) => {
                        classify_store_degradation("publish_standalone_air", store_err)
                    }
                    other => CacheDegradationReason::IoFailure {
                        operation: "publish_standalone_air",
                        detail: other.to_string(),
                    },
                };
                Ok(StandaloneAirCacheResult {
                    text: fresh.text,
                    payload: fresh.payload,
                    schema_version: fresh.schema_version,
                    diagnostics: fresh.diagnostics,
                    outcome: StandaloneAirCacheOutcome::ComputedUncached {
                        reason: StandaloneAirMissReason::StoreUnavailable {
                            detail: error.to_string(),
                        },
                        degraded: Some(degraded),
                    },
                    derivation_key: Some(derivation_key),
                    profile_id: Some(profile_id),
                })
            }
        },
    }
}

fn preflight_eligibility(
    request: &StandaloneAirCacheRequest<'_>,
    tier_profile: &TierProfile,
) -> Option<StandaloneAirMissReason> {
    if !request.control_mode.allows_read() {
        return Some(StandaloneAirMissReason::Bypassed);
    }
    if !radix_module::services::air_validation::AVAILABLE {
        return Some(StandaloneAirMissReason::AirCodecUnavailable);
    }
    if request.transform_profile.air_schema_version
        != radix_module::services::air_validation::SCHEMA
    {
        return Some(StandaloneAirMissReason::ProfilePolicyMismatch {
            detail: format!(
                "transform profile air_schema_version {} does not match codec schema {}",
                request.transform_profile.air_schema_version,
                radix_module::services::air_validation::SCHEMA
            ),
        });
    }
    if &request.policy_fingerprint.tier_lowering.profile != tier_profile {
        return Some(StandaloneAirMissReason::ProfilePolicyMismatch {
            detail: "effective policy fingerprint tier profile does not match standalone AIR transform profile".to_owned(),
        });
    }
    let tl = &request.policy_fingerprint.tier_lowering;
    if tl.no_fuse != request.transform_profile.no_fuse
        || tl.deterministic_kernels != request.transform_profile.deterministic_kernels
        || tl.deny_kernel_tiers != request.transform_profile.deny_kernel_tiers
    {
        return Some(StandaloneAirMissReason::ProfilePolicyMismatch {
            detail: "effective policy fingerprint lowering switches disagree with standalone AIR transform profile".to_owned(),
        });
    }
    if request.config.no_fuse != request.transform_profile.no_fuse
        || request.config.deterministic_kernels != request.transform_profile.deterministic_kernels
        || request.config.deny_kernel_tiers != request.transform_profile.deny_kernel_tiers
    {
        return Some(StandaloneAirMissReason::ProfilePolicyMismatch {
            detail:
                "driver config lowering switches disagree with standalone AIR transform profile"
                    .to_owned(),
        });
    }
    None
}

fn verify_fresh_dependency_evidence(
    expected_map: &BTreeMap<String, Sha256Hex>,
    actual_sorted: Option<&[String]>,
) -> Option<StandaloneAirMissReason> {
    let Some(actual) = actual_sorted else {
        return Some(StandaloneAirMissReason::InsufficientDependencyEvidence {
            reason: "analysis reported imports outside the portable contract".to_owned(),
        });
    };
    let mut expected: Vec<&str> = expected_map.values().map(Sha256Hex::as_str).collect();
    expected.sort_unstable();
    let actual_refs: Vec<&str> = actual.iter().map(String::as_str).collect();
    if expected != actual_refs {
        return Some(StandaloneAirMissReason::DependencyEvidenceMismatch);
    }
    None
}

struct ReadCheck<'a> {
    request: &'a StandaloneAirCacheRequest<'a>,
    tier_profile: &'a TierProfile,
    meta_module: &'a LogicalModuleId,
    expected_key: &'a DerivationKey,
    expected_producer_build_identity: &'a str,
    expected_policy_digest: &'a Sha256Hex,
    expected_source_digest: &'a Sha256Hex,
    expected_dependencies: &'a BTreeMap<String, Sha256Hex>,
}

enum ReadOutcome {
    Hit(StandaloneAirCacheResult),
    Miss(StandaloneAirMissReason),
}

fn try_read_cached_standalone_air(
    store: &GenerationStore,
    check: &ReadCheck<'_>,
) -> Result<ReadOutcome, GenerationStoreError> {
    let pinned = match store.open_pinned_generation_outcome()? {
        GenerationOpenOutcome::Pinned(pinned) => pinned,
        GenerationOpenOutcome::Miss(GenerationMissReason::NoHead) => {
            return Ok(ReadOutcome::Miss(
                StandaloneAirMissReason::GenerationMissing,
            ));
        }
        GenerationOpenOutcome::Miss(GenerationMissReason::InvalidBlob { reason, .. }) => {
            return Ok(ReadOutcome::Miss(StandaloneAirMissReason::CorruptPayload {
                detail: format!("generation blob verification failed: {reason:?}"),
            }));
        }
        GenerationOpenOutcome::Miss(other) => {
            return Ok(ReadOutcome::Miss(StandaloneAirMissReason::CorruptPayload {
                detail: other.to_string(),
            }));
        }
    };
    read_from_pinned_generation(&pinned, check)
}

fn read_from_pinned_generation(
    pinned: &PinnedGeneration,
    check: &ReadCheck<'_>,
) -> Result<ReadOutcome, GenerationStoreError> {
    let Some(artifact) = pinned.manifest().artifacts.iter().find(|record| {
        record.module == check.request.module
            && record.tier == ArtifactTier::Air
            && &record.profile == check.tier_profile
    }) else {
        return Ok(ReadOutcome::Miss(StandaloneAirMissReason::ArtifactMissing));
    };

    if &artifact.derivation_key != check.expected_key {
        return Ok(ReadOutcome::Miss(
            StandaloneAirMissReason::DerivationKeyMismatch,
        ));
    }

    let Some(expected_meta_sha) = &artifact.metadata_digest else {
        return Ok(ReadOutcome::Miss(
            StandaloneAirMissReason::CorruptMetadata {
                detail: "cached AIR artifact is missing metadata_digest".to_owned(),
            },
        ));
    };

    let Some(meta_artifact) = pinned.manifest().artifacts.iter().find(|record| {
        &record.module == check.meta_module
            && record.tier == ArtifactTier::Air
            && &record.profile == check.tier_profile
    }) else {
        return Ok(ReadOutcome::Miss(
            StandaloneAirMissReason::CorruptMetadata {
                detail: "companion standalone AIR metadata record is absent from manifest"
                    .to_owned(),
            },
        ));
    };

    if &meta_artifact.payload_digest.sha256 != expected_meta_sha {
        return Ok(ReadOutcome::Miss(
            StandaloneAirMissReason::MetadataMismatch {
                detail: "manifest metadata_digest does not match companion metadata artifact"
                    .to_owned(),
            },
        ));
    }

    let meta_bytes = match pinned.read_artifact(meta_artifact)? {
        BlobReadOutcome::Hit(bytes) => bytes,
        BlobReadOutcome::Miss(reason) => {
            return Ok(ReadOutcome::Miss(
                StandaloneAirMissReason::CorruptMetadata {
                    detail: format!("metadata blob unavailable: {reason:?}"),
                },
            ));
        }
    };
    let meta_json = match std::str::from_utf8(&meta_bytes) {
        Ok(text) => text,
        Err(error) => {
            return Ok(ReadOutcome::Miss(
                StandaloneAirMissReason::CorruptMetadata {
                    detail: format!("metadata blob is not valid UTF-8: {error}"),
                },
            ));
        }
    };
    let record = match StandaloneAirCacheRecord::from_canonical_json(meta_json) {
        Ok(record) => record,
        Err(error) => {
            return Ok(ReadOutcome::Miss(
                StandaloneAirMissReason::CorruptMetadata {
                    detail: error.to_string(),
                },
            ));
        }
    };

    if let Some(mismatch) = verify_metadata_record(&record, artifact, check) {
        return Ok(ReadOutcome::Miss(mismatch));
    }

    let payload_bytes = match pinned.read_artifact(artifact)? {
        BlobReadOutcome::Hit(bytes) => bytes,
        BlobReadOutcome::Miss(reason) => {
            return Ok(ReadOutcome::Miss(StandaloneAirMissReason::CorruptPayload {
                detail: format!("payload blob unavailable: {reason:?}"),
            }));
        }
    };
    let document_text = match String::from_utf8(payload_bytes) {
        Ok(text) => text,
        Err(error) => {
            return Ok(ReadOutcome::Miss(StandaloneAirMissReason::CorruptPayload {
                detail: format!("payload blob is not valid UTF-8: {error}"),
            }));
        }
    };

    let validated_payload = match validate_standalone_air_section(
        &document_text,
        check.request.transform_profile.air_schema_version,
    ) {
        Ok(payload) => payload,
        Err(reason) => return Ok(ReadOutcome::Miss(reason)),
    };

    let profile_id = match check.request.transform_profile.profile_id() {
        Ok(id) => id,
        Err(error) => {
            return Ok(ReadOutcome::Miss(
                StandaloneAirMissReason::MetadataMismatch {
                    detail: error.to_string(),
                },
            ));
        }
    };

    Ok(ReadOutcome::Hit(StandaloneAirCacheResult {
        text: document_text,
        payload: validated_payload,
        schema_version: record.air_schema_version,
        diagnostics: record.diagnostics,
        outcome: StandaloneAirCacheOutcome::Hit {
            derivation_key: check.expected_key.clone(),
            generation_id: pinned.generation_id().clone(),
        },
        derivation_key: Some(check.expected_key.clone()),
        profile_id: Some(profile_id),
    }))
}

fn verify_metadata_record(
    record: &StandaloneAirCacheRecord,
    artifact: &ModuleArtifactRecord,
    check: &ReadCheck<'_>,
) -> Option<StandaloneAirMissReason> {
    if !record.admission.is_complete_for(check.request.mode) {
        return Some(StandaloneAirMissReason::IncompleteAdmission);
    }
    if &record.derivation_key != check.expected_key {
        return Some(StandaloneAirMissReason::MetadataMismatch {
            detail: "record derivation_key mismatch".to_owned(),
        });
    }
    if record.producer_build_identity != check.expected_producer_build_identity {
        return Some(StandaloneAirMissReason::MetadataMismatch {
            detail: "record producer_build_identity mismatch".to_owned(),
        });
    }
    if &record.policy_fingerprint_digest != check.expected_policy_digest {
        return Some(StandaloneAirMissReason::MetadataMismatch {
            detail: "record policy_fingerprint_digest mismatch".to_owned(),
        });
    }
    if &record.source_digest != check.expected_source_digest {
        return Some(StandaloneAirMissReason::MetadataMismatch {
            detail: "record source_digest mismatch".to_owned(),
        });
    }
    if &record.dependency_digests != check.expected_dependencies {
        return Some(StandaloneAirMissReason::MetadataMismatch {
            detail: "record dependency_digests mismatch".to_owned(),
        });
    }
    if record.transform_profile != check.request.transform_profile {
        return Some(StandaloneAirMissReason::MetadataMismatch {
            detail: "record transform_profile mismatch".to_owned(),
        });
    }
    if record.payload_digest != artifact.payload_digest {
        return Some(StandaloneAirMissReason::MetadataMismatch {
            detail: "record payload_digest disagrees with manifest artifact".to_owned(),
        });
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn publish_standalone_air(
    store: &GenerationStore,
    request: &StandaloneAirCacheRequest<'_>,
    tier_profile: &TierProfile,
    meta_module: &LogicalModuleId,
    derivation_key: &DerivationKey,
    producer_build_identity: &str,
    policy_digest: &Sha256Hex,
    source_digest: &Sha256Hex,
    dependency_digests: &BTreeMap<String, Sha256Hex>,
    fresh: &FreshStandaloneAir,
) -> Result<GenerationId, StandaloneAirCacheError> {
    let payload_bytes = fresh.text.as_bytes();
    let (payload_digest, _payload_publish) =
        store.publish_blob_bytes(payload_bytes, PayloadEncoding::Text)?;

    let record = StandaloneAirCacheRecord {
        schema_version: STANDALONE_AIR_CACHE_SCHEMA_VERSION,
        air_schema_version: fresh.schema_version,
        derivation_key: derivation_key.clone(),
        policy_fingerprint_digest: policy_digest.clone(),
        source_digest: source_digest.clone(),
        dependency_digests: dependency_digests.clone(),
        transform_profile: request.transform_profile.clone(),
        producer_build_identity: producer_build_identity.to_owned(),
        payload_digest: payload_digest.clone(),
        admission: StandaloneAirAdmissionFacts {
            air_codec_available: radix_module::services::air_validation::AVAILABLE,
            standalone_boundary_checked: fresh.strict_module_admitted,
            has_concrete_function: fresh.library_admitted,
            document_validated: true,
            section_validated: true,
        },
        diagnostics: fresh.diagnostics.clone(),
    };
    let meta_json = record.to_canonical_json()?;
    let (meta_digest, _meta_publish) =
        store.publish_blob_bytes(meta_json.as_bytes(), PayloadEncoding::Text)?;

    let artifact_record = ModuleArtifactRecord {
        module: request.module.clone(),
        display_name: request.display_name.clone(),
        tier: ArtifactTier::Air,
        profile: tier_profile.clone(),
        derivation_key: derivation_key.clone(),
        payload_digest,
        metadata_digest: Some(meta_digest.sha256.clone()),
    };
    let meta_artifact_record = ModuleArtifactRecord {
        module: meta_module.clone(),
        display_name: Some(STANDALONE_AIR_METADATA_DISPLAY_NAME.to_owned()),
        tier: ArtifactTier::Air,
        profile: tier_profile.clone(),
        derivation_key: derivation_key.clone(),
        payload_digest: meta_digest,
        metadata_digest: None,
    };

    // Keep package-level inputs tier-, module-, and profile-independent so sibling tiers,
    // modules, and transform profiles merge cleanly into one generation manifest when sharing a
    // store root. Individual slot staleness is enforced via per-artifact derivation keys and
    // companion metadata records.
    let package_inputs = PackageDerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        package: request.module.package.clone(),
        producer_version: request.producer_version.to_owned(),
        edition: request.edition.to_owned(),
        manifest_digest: None,
        lockfile_digest: None,
        semantic_options: BTreeMap::new(),
        dependency_digests: BTreeMap::new(),
    };
    let derivation_inputs_digest = compute_package_derivation_inputs_digest(&package_inputs)?;

    let entry = EntryMetadata {
        entry_module: None,
        edition: request.edition.to_owned(),
        package_kind: Some("ir-cache".to_owned()),
    };
    let manifest = GenerationManifest::build(
        request.module.package.clone(),
        entry,
        derivation_inputs_digest,
        vec![artifact_record, meta_artifact_record],
        Vec::new(),
    )?;

    let commit = store.update_generation(&manifest, MergeConflictPolicy::PreferIncoming)?;
    Ok(commit.generation_id)
}

fn metadata_module_id(
    module: &LogicalModuleId,
    profile_digest: &Sha256Hex,
) -> Result<LogicalModuleId, StoreContractError> {
    let package = PackageInstanceId::new(
        module.package.name.clone(),
        module.package.version.clone(),
        format!(
            "{STANDALONE_AIR_META_SOURCE_ID_PREFIX}{}:{}",
            module.source_path,
            profile_digest.as_str()
        ),
    )?;
    LogicalModuleId::new(package, STANDALONE_AIR_METADATA_SOURCE_PATH)
}

fn classify_store_degradation(
    operation: &'static str,
    error: &GenerationStoreError,
) -> CacheDegradationReason {
    match error {
        GenerationStoreError::BlobStore(BlobStoreError::Io { detail, .. })
        | GenerationStoreError::Io { detail, .. } => CacheDegradationReason::IoFailure {
            operation,
            detail: detail.clone(),
        },
        other => CacheDegradationReason::IoFailure {
            operation,
            detail: other.to_string(),
        },
    }
}

fn is_known_build_identity(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("unknown")
}

fn validate_producer_build_identity(value: &str) -> Result<(), StandaloneAirCacheError> {
    if !is_known_build_identity(value) {
        return Err(StandaloneAirCacheError::InvalidProfile {
            detail: "producer_build_identity must be non-empty and not `unknown`".to_owned(),
        });
    }
    if value.contains('\0') {
        return Err(StandaloneAirCacheError::InvalidProfile {
            detail: "producer_build_identity must not contain NUL bytes".to_owned(),
        });
    }
    Ok(())
}

fn hash_opt_str(hasher: &mut handroll::Sha256, value: Option<&str>) {
    match value {
        Some(text) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(hasher, text);
        }
        None => hasher.update(&[0]),
    }
}

#[cfg(test)]
#[path = "standalone_air_test.rs"]
mod standalone_air_test;
