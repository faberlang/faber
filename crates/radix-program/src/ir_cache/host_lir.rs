//! Profile-specific host LIR cache over the local v1 IR cache store.
//!
//! Reuses a validated host LIR payload for one exact validated input, LIR wire schema,
//! lowering configuration, target identity, and effective ABI/layout profile. The current
//! `clif-host` derivation remains intentionally profile-specific pending canonical IR work.
//!
//! Whole-program package LIR transport (`package_transport = true`) is supported and
//! strictly domain-separated from single-file host LIR entries via both
//! [`DerivationKey`] and the outer cache key digest.
//!
//! Every cache lookup verifies three independent gates before exposing bytes to a caller:
//! 1. Exact key and profile match against the pinned [`GenerationManifest`] entry
//!    (`module`, `ArtifactTier::Lir`, `TierProfile`, `DerivationKey`, and `metadata_digest`).
//! 2. Content-addressed [`BlobStore`] verification (exact byte length, SHA-256 digest, and
//!    safe path checks).
//! 3. Caller-supplied representation revalidation (decoding, schema gate, and structural/ABI
//!    validation).
//!
//! Any failure at any gate fails closed as a miss so callers fall back to clean recomputation
//! instead of consuming truncated, corrupted, stale, or schema-mismatched bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use super::digest::{hash_digest_map, hash_str_map};
use super::{
    ArtifactTier, BlobMissReason, BlobReadOutcome, BlobStoreError, CacheDegradationReason,
    CacheOpOutcome, CommitOutcome, DerivationInputs, DerivationKey, EntryMetadata,
    GenerationManifest, GenerationMissReason, GenerationOpenOutcome, GenerationStoreError,
    LogicalModuleId, MaintenanceError, ManagedCache, MergeConflictPolicy, ModuleArtifactRecord,
    PackageDerivationInputs, PayloadDigest, PayloadEncoding, ProviderCarriageMode,
    STORE_SCHEMA_VERSION, Sha256Hex, StoreContractError, StoreFaultPolicy, TierPolicy, TierProfile,
    compute_package_derivation_inputs_digest, hash_len_prefixed_str, validate_non_empty_field,
};

/// Schema version of the host LIR cache key and metadata contract.
pub const HOST_LIR_CACHE_SCHEMA_VERSION: u32 = 1;

/// Current fixed host LIR target profile identifier (pending canonical LIR).
pub const HOST_LIR_PROFILE_CLIF_HOST: &str = "clif-host";

/// Default calling convention wire name matching `radix_lir::CallConv::FaberFast`.
pub const HOST_LIR_DEFAULT_CALL_CONV: &str = "fast";

/// Default layout ABI contract version for `clif-host`.
pub const HOST_LIR_DEFAULT_LAYOUT_VERSION: u32 = 1;

/// Display name tag stored on host LIR [`ModuleArtifactRecord`] entries.
pub const HOST_LIR_DISPLAY_NAME: &str = "__faber_host_lir_v1__";

const HOST_LIR_KEY_DOMAIN_V1: &[u8] = b"faber.ir-cache.host-lir.v1\0";
const HOST_LIR_ABI_DOMAIN_V1: &[u8] = b"faber.ir-cache.host-lir.abi.v1\0";
const HOST_LIR_PROFILE_DOMAIN_V1: &[u8] = b"faber.ir-cache.host-lir.profile.v1\0";
const HOST_LIR_FEATURES_DOMAIN_V1: &[u8] = b"faber.ir-cache.host-lir.features.v1\0";

/// Byte order of the effective host LIR ABI profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostLirEndian {
    /// Little-endian byte order.
    Little,
    /// Big-endian byte order.
    Big,
}

impl HostLirEndian {
    /// Canonical lowercase label used in cache keys and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Little => "little",
            Self::Big => "big",
        }
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::Little => 1,
            Self::Big => 2,
        }
    }
}

/// Effective ABI and layout profile participating in the host LIR derivation key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostLirAbiProfile {
    /// Pointer width in bytes (for example `8` on `clif-host`).
    pub ptr_bytes: u32,
    /// Target byte order.
    pub endian: HostLirEndian,
    /// Stack alignment in bytes (must be a non-zero power of two).
    pub stack_align: u32,
    /// ABI red-zone size in bytes (`0` on `clif-host`).
    pub red_zone_bytes: u32,
    /// Native SIMD vector width in bytes (`16` on `clif-host`, `0` if scalar-only).
    pub simd_bytes: u32,
    /// Maximum scalar register returns for the internal fast calling convention.
    pub max_fast_returns: usize,
    /// Wire name of the primary internal calling convention (for example `"fast"`).
    pub call_conv: String,
    /// Explicit physical aggregate layout version (`>= 1`).
    pub layout_version: u32,
    /// Sorted set of enabled target capability feature names (matching `radix_lir::Feature::name`).
    pub features: BTreeSet<String>,
}

impl HostLirAbiProfile {
    /// Default ABI and layout profile matching `radix_lir::Target::clif_host()`.
    pub fn clif_host() -> Self {
        Self {
            ptr_bytes: 8,
            endian: HostLirEndian::Little,
            stack_align: 16,
            red_zone_bytes: 0,
            simd_bytes: 16,
            max_fast_returns: 2,
            call_conv: HOST_LIR_DEFAULT_CALL_CONV.to_owned(),
            layout_version: HOST_LIR_DEFAULT_LAYOUT_VERSION,
            features: BTreeSet::from([
                "atomics".to_owned(),
                "float-32".to_owned(),
                "float-64".to_owned(),
                "fma".to_owned(),
                "func-addr".to_owned(),
                "i128-arith".to_owned(),
                "int-64".to_owned(),
                "int-div".to_owned(),
                "mul-ovf-64".to_owned(),
                "multi-return".to_owned(),
                "saturating-arith".to_owned(),
                "simd-128".to_owned(),
            ]),
        }
    }

    /// Validate all ABI and layout invariants.
    ///
    /// # Errors
    ///
    /// Returns [`HostLirCacheKeyError`] when any required field is zero, empty, contains NUL, or
    /// violates alignment invariants.
    pub fn validate(&self) -> Result<(), HostLirCacheKeyError> {
        if self.ptr_bytes == 0 {
            return Err(HostLirCacheKeyError::InvalidField {
                field: "abi.ptr_bytes",
                detail: "must be >= 1".to_owned(),
            });
        }
        if self.stack_align == 0 || !self.stack_align.is_power_of_two() {
            return Err(HostLirCacheKeyError::InvalidField {
                field: "abi.stack_align",
                detail: "must be a non-zero power of two".to_owned(),
            });
        }
        if self.layout_version == 0 {
            return Err(HostLirCacheKeyError::InvalidField {
                field: "abi.layout_version",
                detail: "must be >= 1".to_owned(),
            });
        }
        validate_field_non_empty("abi.call_conv", &self.call_conv)?;
        for feature in &self.features {
            validate_field_non_empty("abi.features", feature)?;
        }
        Ok(())
    }

    /// Compute the canonical domain-separated SHA-256 digest of the sorted feature set.
    pub fn features_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(HOST_LIR_FEATURES_DOMAIN_V1);
        hasher.update(&(self.features.len() as u64).to_be_bytes());
        for feature in &self.features {
            hash_len_prefixed_str(&mut hasher, feature);
        }
        Sha256Hex::from_hasher(hasher)
    }

    /// Compute the canonical domain-separated SHA-256 digest of this ABI/layout profile.
    pub fn digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(HOST_LIR_ABI_DOMAIN_V1);
        self.hash_into(&mut hasher);
        Sha256Hex::from_hasher(hasher)
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&self.ptr_bytes.to_be_bytes());
        hasher.update(&[self.endian.tag_byte()]);
        hasher.update(&self.stack_align.to_be_bytes());
        hasher.update(&self.red_zone_bytes.to_be_bytes());
        hasher.update(&self.simd_bytes.to_be_bytes());
        hasher.update(&(self.max_fast_returns as u64).to_be_bytes());
        hash_len_prefixed_str(hasher, &self.call_conv);
        hasher.update(&self.layout_version.to_be_bytes());
        hasher.update(&(self.features.len() as u64).to_be_bytes());
        for feature in &self.features {
            hash_len_prefixed_str(hasher, feature);
        }
    }
}

/// Lowering configuration flags that can alter host LIR output for one input and ABI profile.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostLirLoweringSettings {
    /// Mirrors `radix_lir_lower::LowerConfig::thread_arena`.
    pub thread_arena: bool,
    /// Mirrors `radix_lir_lower::LowerConfig::inline_host_rt`.
    #[serde(default)]
    pub inline_host_rt: bool,
    /// Mirrors `radix_module::mir::MirLoweringOptions::infer_kernel_helpers`.
    pub infer_kernel_helpers: bool,
    /// Additional sorted lowering switches not captured by dedicated fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_switches: BTreeMap<String, String>,
}

impl HostLirLoweringSettings {
    /// Validate additional lowering switch entries.
    ///
    /// # Errors
    ///
    /// Returns [`HostLirCacheKeyError`] if any key is empty or any key/value contains NUL.
    pub fn validate(&self) -> Result<(), HostLirCacheKeyError> {
        for (key, value) in &self.extra_switches {
            validate_field_non_empty("lowering.extra_switches.key", key)?;
            if value.contains('\0') {
                return Err(HostLirCacheKeyError::InvalidField {
                    field: "lowering.extra_switches.value",
                    detail: "must not contain NUL bytes".to_owned(),
                });
            }
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&[
            u8::from(self.thread_arena),
            u8::from(self.inline_host_rt),
            u8::from(self.infer_kernel_helpers),
        ]);
        hash_str_map(hasher, &self.extra_switches);
    }
}

/// Wire contract family tag distinguishing legacy `(schema N)` from canonical `(format N)` entries.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum HostLirWireFamily {
    /// Legacy sequential schema envelope: `(lir (schema 1) ...)`.
    #[default]
    Legacy,
    /// Canonical versioned envelope: `(lir (format 1) (requires (...)) ...)`.
    Canonical,
}

impl HostLirWireFamily {
    /// Stable lowercase spelling bound into cache keys and store metadata.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Canonical => "canonical",
        }
    }
}

/// Complete explicit inputs determining a profile-specific [`HostLirCacheKey`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostLirCacheKeyInputs {
    /// Cache key contract schema version (`HOST_LIR_CACHE_SCHEMA_VERSION`).
    pub cache_schema_version: u32,
    /// Wire contract family (`legacy` `(schema N)` vs `canonical` `(format N)`).
    #[serde(default)]
    pub wire_family: HostLirWireFamily,
    /// Wire schema or format major version of the LIR document (for example `1`).
    pub lir_schema_version: u64,
    /// Logical module identity owning this host LIR artifact.
    pub module: LogicalModuleId,
    /// SHA-256 digest of the exact validated input IR (or authored source + IR basis).
    pub input_ir_digest: Sha256Hex,
    /// Direct imported-interface digests keyed by canonical import key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub imported_interface_digests: BTreeMap<String, Sha256Hex>,
    /// Declared compiler/producer version string.
    pub producer_version: String,
    /// Concrete producer build identity (commit hash or build digest); required for reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producer_build_identity: Option<String>,
    /// Active Faber language edition name.
    pub edition: String,
    /// Profile-specific target identity (currently `"clif-host"`).
    pub target_id: String,
    /// Effective ABI and physical layout profile.
    pub abi: HostLirAbiProfile,
    /// Effective lowering settings participating in host LIR emission.
    pub lowering: HostLirLoweringSettings,
    /// Whether this entry covers whole-program linked package LIR transport.
    #[serde(default)]
    pub package_transport: bool,
}

impl HostLirCacheKeyInputs {
    /// Validate all key inputs fail-closed, rejecting unknown builds and invalid ABI profiles.
    ///
    /// # Errors
    ///
    /// Returns [`HostLirCacheKeyError`] for the first violated invariant.
    pub fn validate(&self) -> Result<(), HostLirCacheKeyError> {
        if self.cache_schema_version != HOST_LIR_CACHE_SCHEMA_VERSION {
            return Err(HostLirCacheKeyError::UnsupportedCacheSchema {
                found: self.cache_schema_version,
                expected: HOST_LIR_CACHE_SCHEMA_VERSION,
            });
        }
        if self.lir_schema_version == 0 {
            return Err(HostLirCacheKeyError::InvalidField {
                field: "lir_schema_version",
                detail: "must be >= 1".to_owned(),
            });
        }
        if u32::try_from(self.lir_schema_version).is_err() {
            return Err(HostLirCacheKeyError::InvalidField {
                field: "lir_schema_version",
                detail: "must fit within u32 for TierProfile".to_owned(),
            });
        }
        self.module
            .validate("host_lir.module.source_path")
            .map_err(HostLirCacheKeyError::Contract)?;
        self.input_ir_digest
            .validate("host_lir.input_ir_digest")
            .map_err(HostLirCacheKeyError::Contract)?;
        for (key, digest) in &self.imported_interface_digests {
            validate_field_non_empty("host_lir.imported_interface_digests.key", key)?;
            digest
                .validate("host_lir.imported_interface_digests.value")
                .map_err(HostLirCacheKeyError::Contract)?;
        }
        validate_field_non_empty("producer_version", &self.producer_version)?;
        let Some(build_id) = self.producer_build_identity.as_deref() else {
            return Err(HostLirCacheKeyError::UnknownProducerBuildIdentity);
        };
        if !is_known_build_identity(build_id) {
            return Err(HostLirCacheKeyError::UnknownProducerBuildIdentity);
        }
        if build_id.contains('\0') {
            return Err(HostLirCacheKeyError::InvalidField {
                field: "producer_build_identity",
                detail: "must not contain NUL bytes".to_owned(),
            });
        }
        validate_field_non_empty("edition", &self.edition)?;
        validate_field_non_empty("target_id", &self.target_id)?;
        self.abi.validate()?;
        self.lowering.validate()
    }
}

/// Errors returned when validating or deriving a [`HostLirCacheKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostLirCacheKeyError {
    /// Package LIR transport caching is explicitly disabled in this phase.
    PackageLirDisabled,
    /// Cache key contract schema version does not match [`HOST_LIR_CACHE_SCHEMA_VERSION`].
    UnsupportedCacheSchema {
        /// Schema version supplied in the request.
        found: u32,
        /// Schema version expected by this build.
        expected: u32,
    },
    /// Producer build identity was absent, empty, whitespace-only, or `"unknown"`.
    UnknownProducerBuildIdentity,
    /// A required host LIR key field was missing, zero, or malformed.
    InvalidField {
        /// Dotted field path of the rejected input.
        field: &'static str,
        /// Human-readable validation failure reason.
        detail: String,
    },
    /// Underlying store contract validation error.
    Contract(StoreContractError),
}

impl fmt::Display for HostLirCacheKeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PackageLirDisabled => {
                f.write_str("package LIR transport caching is disabled; only host LIR is supported")
            }
            Self::UnsupportedCacheSchema { found, expected } => write!(
                f,
                "unsupported host LIR cache schema version {found} (expected {expected})"
            ),
            Self::UnknownProducerBuildIdentity => f.write_str(
                "host LIR cache reuse disabled: producer build identity is unknown or empty",
            ),
            Self::InvalidField { field, detail } => {
                write!(f, "invalid host LIR cache key field `{field}`: {detail}")
            }
            Self::Contract(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for HostLirCacheKeyError {}

/// Derived profile-specific host LIR cache key bound to a [`TierProfile`] and [`DerivationKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostLirCacheKey {
    cache_key: Sha256Hex,
    abi_digest: Sha256Hex,
    profile_digest: Sha256Hex,
    tier_profile: TierProfile,
    derivation_key: DerivationKey,
    target_id: String,
    wire_family: HostLirWireFamily,
    lir_schema_version: u64,
    module: LogicalModuleId,
    producer_version: String,
    producer_build_identity: String,
    edition: String,
}

impl HostLirCacheKey {
    /// Validate `inputs` and derive the deterministic profile-specific [`HostLirCacheKey`].
    ///
    /// # Errors
    ///
    /// Returns [`HostLirCacheKeyError`] if validation fails, package LIR is requested, or the
    /// producer build identity is unknown.
    pub fn derive(inputs: &HostLirCacheKeyInputs) -> Result<Self, HostLirCacheKeyError> {
        inputs.validate()?;
        let Some(build_identity) = inputs.producer_build_identity.clone() else {
            return Err(HostLirCacheKeyError::UnknownProducerBuildIdentity);
        };
        let schema_u32 = u32::try_from(inputs.lir_schema_version).map_err(|_| {
            HostLirCacheKeyError::InvalidField {
                field: "lir_schema_version",
                detail: "must fit within u32 for TierProfile".to_owned(),
            }
        })?;

        let abi_digest = inputs.abi.digest();
        let features_digest = inputs.abi.features_digest();
        let profile_digest = compute_profile_digest(inputs, &abi_digest);
        let host_profile = format!("{}@{}", inputs.target_id, profile_digest.as_str());
        let tier_profile = TierProfile {
            schema_version: schema_u32,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Lir { host_profile },
        };

        let mut semantic_options = BTreeMap::new();
        semantic_options.insert(
            "host_lir.cache_schema_version".to_owned(),
            inputs.cache_schema_version.to_string(),
        );
        semantic_options.insert(
            "host_lir.wire_family".to_owned(),
            inputs.wire_family.as_str().to_owned(),
        );
        semantic_options.insert(
            "host_lir.lir_schema_version".to_owned(),
            inputs.lir_schema_version.to_string(),
        );
        semantic_options.insert("host_lir.target_id".to_owned(), inputs.target_id.clone());
        semantic_options.insert(
            "host_lir.abi_digest".to_owned(),
            abi_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "host_lir.features_digest".to_owned(),
            features_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "host_lir.ptr_bytes".to_owned(),
            inputs.abi.ptr_bytes.to_string(),
        );
        semantic_options.insert(
            "host_lir.endian".to_owned(),
            inputs.abi.endian.as_str().to_owned(),
        );
        semantic_options.insert(
            "host_lir.stack_align".to_owned(),
            inputs.abi.stack_align.to_string(),
        );
        semantic_options.insert(
            "host_lir.red_zone_bytes".to_owned(),
            inputs.abi.red_zone_bytes.to_string(),
        );
        semantic_options.insert(
            "host_lir.simd_bytes".to_owned(),
            inputs.abi.simd_bytes.to_string(),
        );
        semantic_options.insert(
            "host_lir.max_fast_returns".to_owned(),
            inputs.abi.max_fast_returns.to_string(),
        );
        semantic_options.insert(
            "host_lir.call_conv".to_owned(),
            inputs.abi.call_conv.clone(),
        );
        semantic_options.insert(
            "host_lir.layout_version".to_owned(),
            inputs.abi.layout_version.to_string(),
        );
        semantic_options.insert(
            "host_lir.thread_arena".to_owned(),
            inputs.lowering.thread_arena.to_string(),
        );
        semantic_options.insert(
            "host_lir.infer_kernel_helpers".to_owned(),
            inputs.lowering.infer_kernel_helpers.to_string(),
        );
        semantic_options.insert(
            "host_lir.package_transport".to_owned(),
            inputs.package_transport.to_string(),
        );
        semantic_options.insert(
            "host_lir.producer_build_identity".to_owned(),
            build_identity.clone(),
        );
        for (key, value) in &inputs.lowering.extra_switches {
            semantic_options.insert(format!("host_lir.switch.{key}"), value.clone());
        }

        let derivation_key = DerivationKey::derive(&DerivationInputs {
            store_schema_version: STORE_SCHEMA_VERSION,
            module: inputs.module.clone(),
            tier: ArtifactTier::Lir,
            profile: tier_profile.clone(),
            source_digest: inputs.input_ir_digest.clone(),
            producer_version: inputs.producer_version.clone(),
            edition: inputs.edition.clone(),
            semantic_options,
            dependency_digests: inputs.imported_interface_digests.clone(),
            upstream_derivation: None,
        })
        .map_err(HostLirCacheKeyError::Contract)?;

        let mut hasher = handroll::Sha256::new();
        hasher.update(HOST_LIR_KEY_DOMAIN_V1);
        hasher.update(&inputs.cache_schema_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, inputs.wire_family.as_str());
        hasher.update(&inputs.lir_schema_version.to_be_bytes());
        inputs.module.hash_into(&mut hasher);
        hash_len_prefixed_str(&mut hasher, inputs.input_ir_digest.as_str());
        hash_digest_map(&mut hasher, &inputs.imported_interface_digests);
        hash_len_prefixed_str(&mut hasher, &inputs.producer_version);
        hash_len_prefixed_str(&mut hasher, &build_identity);
        hash_len_prefixed_str(&mut hasher, &inputs.edition);
        hash_len_prefixed_str(&mut hasher, &inputs.target_id);
        inputs.abi.hash_into(&mut hasher);
        inputs.lowering.hash_into(&mut hasher);
        hasher.update(&[u8::from(inputs.package_transport)]);
        hash_len_prefixed_str(&mut hasher, derivation_key.as_str());
        let cache_key = Sha256Hex::from_hasher(hasher);

        Ok(Self {
            cache_key,
            abi_digest,
            profile_digest,
            tier_profile,
            derivation_key,
            target_id: inputs.target_id.clone(),
            wire_family: inputs.wire_family,
            lir_schema_version: inputs.lir_schema_version,
            module: inputs.module.clone(),
            producer_version: inputs.producer_version.clone(),
            producer_build_identity: build_identity,
            edition: inputs.edition.clone(),
        })
    }

    /// Return the full domain-separated SHA-256 hex digest for this host LIR cache key.
    pub const fn digest(&self) -> &Sha256Hex {
        &self.cache_key
    }

    /// Return the ABI/layout profile SHA-256 digest bound into this key.
    pub const fn abi_digest(&self) -> &Sha256Hex {
        &self.abi_digest
    }

    /// Return the combined `(target, schema, ABI, lowering)` profile digest.
    pub const fn profile_digest(&self) -> &Sha256Hex {
        &self.profile_digest
    }

    /// Return the store [`TierProfile`] carrying this key's LIR schema and host profile slot.
    pub const fn tier_profile(&self) -> &TierProfile {
        &self.tier_profile
    }

    /// Return the store [`DerivationKey`] bound into the [`ModuleArtifactRecord`].
    pub const fn derivation_key(&self) -> &DerivationKey {
        &self.derivation_key
    }

    /// Return the profile-specific target identifier (for example `"clif-host"`).
    pub fn target_id(&self) -> &str {
        &self.target_id
    }

    /// Return the LIR wire schema version bound into this key.
    /// Return the wire contract family (`legacy` vs `canonical`) bound into this key.
    pub const fn wire_family(&self) -> HostLirWireFamily {
        self.wire_family
    }

    pub const fn lir_schema_version(&self) -> u64 {
        self.lir_schema_version
    }

    /// Return the owning [`LogicalModuleId`].
    pub const fn module(&self) -> &LogicalModuleId {
        &self.module
    }
}

/// Verified host LIR bytes returned from a cache hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostLirCachedArtifact {
    /// Derived cache key that matched the stored record.
    pub key: HostLirCacheKey,
    /// Verified payload digest and byte length from [`super::BlobStore`].
    pub payload_digest: PayloadDigest,
    /// Revalidated host LIR payload bytes.
    pub bytes: Vec<u8>,
}

/// Explicit reason a host LIR cache lookup missed and must recompute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostLirMissReason {
    /// Operator bypass (`CacheControlMode::Bypass`) skipped the cache lookup.
    Bypassed,
    /// Store had no published generation head yet.
    NoGeneration,
    /// Cache read failed open due to degraded storage.
    Degraded {
        /// Storage degradation reason reported by [`ManagedCache`].
        reason: CacheDegradationReason,
    },
    /// No artifact record matched `(module, ArtifactTier::Lir, tier_profile)` in the pinned generation.
    EntryNotFound,
    /// A record existed for the slot, but its `derivation_key` or `metadata_digest` differed.
    KeyMismatch {
        /// Expected cache key digest.
        expected: Sha256Hex,
        /// Derivation key recorded in the manifest.
        found_derivation: DerivationKey,
    },
    /// Backing blob was missing, truncated, corrupted, or unsafe.
    InvalidBlob {
        /// Verification failure reported by [`super::BlobStore`].
        reason: BlobMissReason,
    },
    /// Blob bytes failed representation revalidation (decode, schema, or structural/ABI checks).
    InvalidPayload {
        /// Human-readable validation failure detail.
        detail: String,
    },
}

impl fmt::Display for HostLirMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bypassed => f.write_str("host LIR cache bypassed"),
            Self::NoGeneration => f.write_str("no cached host LIR generation exists"),
            Self::Degraded { reason } => write!(f, "host LIR cache degraded: {reason}"),
            Self::EntryNotFound => {
                f.write_str("no host LIR entry matched the exact module and profile slot")
            }
            Self::KeyMismatch {
                expected,
                found_derivation,
            } => write!(
                f,
                "host LIR key mismatch (expected `{expected}`, found derivation `{found_derivation}`)"
            ),
            Self::InvalidBlob { reason } => {
                write!(f, "cached host LIR blob failed integrity check: {reason}")
            }
            Self::InvalidPayload { detail } => {
                write!(
                    f,
                    "cached host LIR payload failed revalidation before use: {detail}"
                )
            }
        }
    }
}

/// Outcome of [`HostLirCache::lookup`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostLirLookupOutcome {
    /// Verified, revalidated host LIR payload matched the exact key and profile.
    Hit(HostLirCachedArtifact),
    /// Lookup failed closed; caller must recompute cleanly.
    Miss(HostLirMissReason),
}

/// Outcome of [`HostLirCache::publish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostLirPublishOutcome {
    /// Payload was validated, published to [`super::BlobStore`], and committed atomically.
    Published {
        /// Derived cache key for the stored payload.
        key: HostLirCacheKey,
        /// Verified payload digest of the published bytes.
        payload_digest: PayloadDigest,
        /// Generation commit outcome (`Committed`, `Merged`, or `Unchanged`).
        commit_outcome: CommitOutcome,
    },
    /// Cache write bypassed or failed open without aborting compilation.
    Skipped {
        /// Storage degradation or bypass reason.
        reason: CacheDegradationReason,
    },
}

/// Outcome of [`HostLirCache::lookup_or_compute`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostLirComputeOutcome {
    /// Validated cached payload reused without invoking `compute`.
    CacheHit(HostLirCachedArtifact),
    /// Cache missed (or rejected invalid bytes); `compute` ran and its output was validated.
    Recomputed {
        /// Reason the cache was not reused.
        miss_reason: HostLirMissReason,
        /// Derived cache key for the validated output.
        key: HostLirCacheKey,
        /// Verified payload digest of the freshly computed bytes.
        payload_digest: PayloadDigest,
        /// Freshly computed, validated payload bytes.
        bytes: Vec<u8>,
        /// Whether the recomputed payload was persisted to the cache store.
        persisted: bool,
        /// Optional degradation reason when `persisted == false`.
        degradation: Option<CacheDegradationReason>,
    },
}

impl HostLirComputeOutcome {
    /// Borrow the validated host LIR bytes regardless of hit or recompute path.
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::CacheHit(artifact) => &artifact.bytes,
            Self::Recomputed { bytes, .. } => bytes,
        }
    }

    /// Return `true` when the result came from a verified cache hit.
    pub const fn is_hit(&self) -> bool {
        matches!(self, Self::CacheHit(_))
    }

    /// Return the miss reason when the output was recomputed.
    pub const fn miss_reason(&self) -> Option<&HostLirMissReason> {
        match self {
            Self::CacheHit(_) => None,
            Self::Recomputed { miss_reason, .. } => Some(miss_reason),
        }
    }
}

/// Errors returned by [`HostLirCache`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostLirCacheError {
    /// Key validation failed (including `PackageLirDisabled` and unknown build identity).
    InvalidKey(HostLirCacheKeyError),
    /// Payload passed to `publish` or returned by `compute` failed representation validation.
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

impl fmt::Display for HostLirCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKey(error) => write!(f, "{error}"),
            Self::InvalidPayload { detail } => {
                write!(f, "host LIR payload failed validation: {detail}")
            }
            Self::ComputeFailed { detail } => write!(f, "host LIR computation failed: {detail}"),
            Self::Contract(error) => write!(f, "{error}"),
            Self::Maintenance(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for HostLirCacheError {}

impl From<HostLirCacheKeyError> for HostLirCacheError {
    fn from(error: HostLirCacheKeyError) -> Self {
        Self::InvalidKey(error)
    }
}

impl From<StoreContractError> for HostLirCacheError {
    fn from(error: StoreContractError) -> Self {
        Self::Contract(error)
    }
}

impl From<MaintenanceError> for HostLirCacheError {
    fn from(error: MaintenanceError) -> Self {
        Self::Maintenance(error)
    }
}

/// Fail-closed host LIR cache backed by [`ManagedCache`].
#[derive(Debug, Clone)]
pub struct HostLirCache {
    cache: ManagedCache,
}

impl HostLirCache {
    /// Wrap a [`ManagedCache`] as a profile-specific host LIR cache.
    pub const fn new(cache: ManagedCache) -> Self {
        Self { cache }
    }

    /// Borrow the underlying [`ManagedCache`].
    pub const fn managed_cache(&self) -> &ManagedCache {
        &self.cache
    }

    /// Look up and revalidate a cached host LIR payload for `inputs`.
    ///
    /// Returns [`HostLirLookupOutcome::Miss`] on absent entries, key/profile mismatches,
    /// truncated/corrupted blobs, or representation validation failures.
    ///
    /// # Errors
    ///
    /// Returns [`HostLirCacheError::InvalidKey`] if `inputs` fail validation (such as
    /// unknown producer build identity or invalid ABI profile), or
    /// [`HostLirCacheError::Maintenance`] on unrecoverable/strict-mode storage errors.
    pub fn lookup(
        &self,
        inputs: &HostLirCacheKeyInputs,
        validator: impl FnOnce(&[u8]) -> Result<(), String>,
    ) -> Result<HostLirLookupOutcome, HostLirCacheError> {
        let key = HostLirCacheKey::derive(inputs)?;
        self.lookup_with_key(&key, validator)
    }

    /// Validate `payload` and atomically publish it under the derived host LIR key.
    ///
    /// # Errors
    ///
    /// Returns [`HostLirCacheError`] if `inputs` are invalid, `payload` fails `validator`, or
    /// strict-mode storage fails.
    pub fn publish(
        &self,
        inputs: &HostLirCacheKeyInputs,
        payload: &[u8],
        encoding: PayloadEncoding,
        validator: impl FnOnce(&[u8]) -> Result<(), String>,
    ) -> Result<HostLirPublishOutcome, HostLirCacheError> {
        let key = HostLirCacheKey::derive(inputs)?;
        validator(payload).map_err(|detail| HostLirCacheError::InvalidPayload { detail })?;
        self.publish_validated_with_key(&key, payload, encoding)
    }

    /// Look up a validated host LIR entry or cleanly recompute, validate, and publish on miss.
    ///
    /// Any miss — including truncated, corrupted, or schema-mismatched cached bytes — is
    /// rejected before use and falls back to `compute`. Fresh output is validated with
    /// `validator` before it is persisted or returned.
    ///
    /// # Errors
    ///
    /// Returns [`HostLirCacheError`] if `inputs` are invalid (including package LIR requests),
    /// `compute` fails, freshly computed output fails `validator`, or strict-mode storage fails.
    pub fn lookup_or_compute(
        &self,
        inputs: &HostLirCacheKeyInputs,
        encoding: PayloadEncoding,
        validator: impl Fn(&[u8]) -> Result<(), String>,
        compute: impl FnOnce() -> Result<Vec<u8>, String>,
    ) -> Result<HostLirComputeOutcome, HostLirCacheError> {
        let key = HostLirCacheKey::derive(inputs)?;
        let miss_reason = match self.lookup_with_key(&key, &validator)? {
            HostLirLookupOutcome::Hit(artifact) => {
                return Ok(HostLirComputeOutcome::CacheHit(artifact));
            }
            HostLirLookupOutcome::Miss(reason) => reason,
        };

        let bytes = compute().map_err(|detail| HostLirCacheError::ComputeFailed { detail })?;
        validator(&bytes).map_err(|detail| HostLirCacheError::InvalidPayload { detail })?;
        let payload_digest = PayloadDigest::compute(&bytes, encoding);
        let (persisted, degradation) =
            match self.publish_validated_with_key(&key, &bytes, encoding)? {
                HostLirPublishOutcome::Published { .. } => (true, None),
                HostLirPublishOutcome::Skipped { reason } => (false, Some(reason)),
            };
        Ok(HostLirComputeOutcome::Recomputed {
            miss_reason,
            key,
            payload_digest,
            bytes,
            persisted,
            degradation,
        })
    }

    fn lookup_with_key(
        &self,
        key: &HostLirCacheKey,
        validator: impl FnOnce(&[u8]) -> Result<(), String>,
    ) -> Result<HostLirLookupOutcome, HostLirCacheError> {
        let pinned = match self.cache.open_pinned_generation_outcome()? {
            CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed) => {
                return Ok(HostLirLookupOutcome::Miss(HostLirMissReason::Bypassed));
            }
            CacheOpOutcome::Degraded(reason) => {
                return Ok(HostLirLookupOutcome::Miss(HostLirMissReason::Degraded {
                    reason,
                }));
            }
            CacheOpOutcome::Completed(GenerationOpenOutcome::Miss(
                GenerationMissReason::NoHead,
            )) => {
                return Ok(HostLirLookupOutcome::Miss(HostLirMissReason::NoGeneration));
            }
            CacheOpOutcome::Completed(GenerationOpenOutcome::Miss(
                GenerationMissReason::InvalidBlob { reason, .. },
            )) => {
                return Ok(HostLirLookupOutcome::Miss(HostLirMissReason::InvalidBlob {
                    reason,
                }));
            }
            CacheOpOutcome::Completed(GenerationOpenOutcome::Miss(reason)) => {
                return Ok(HostLirLookupOutcome::Miss(
                    HostLirMissReason::InvalidPayload {
                        detail: reason.to_string(),
                    },
                ));
            }
            CacheOpOutcome::Completed(GenerationOpenOutcome::Pinned(pinned)) => pinned,
        };

        let Some(record) = pinned.manifest().artifacts.iter().find(|record| {
            record.module == key.module
                && record.tier == ArtifactTier::Lir
                && record.profile == key.tier_profile
        }) else {
            return Ok(HostLirLookupOutcome::Miss(HostLirMissReason::EntryNotFound));
        };

        if record.derivation_key != key.derivation_key
            || record.metadata_digest.as_ref() != Some(&key.cache_key)
        {
            return Ok(HostLirLookupOutcome::Miss(HostLirMissReason::KeyMismatch {
                expected: key.cache_key.clone(),
                found_derivation: record.derivation_key.clone(),
            }));
        }

        let bytes = match pinned.read_artifact(record) {
            Ok(BlobReadOutcome::Hit(bytes)) => bytes,
            Ok(BlobReadOutcome::Miss(reason)) => {
                return Ok(HostLirLookupOutcome::Miss(HostLirMissReason::InvalidBlob {
                    reason,
                }));
            }
            Err(error) => match classify_read_artifact_error(
                self.cache.fault_policy(),
                "read host LIR artifact",
                error,
            ) {
                Ok(reason) => {
                    return Ok(HostLirLookupOutcome::Miss(HostLirMissReason::Degraded {
                        reason,
                    }));
                }
                Err(maintenance) => return Err(HostLirCacheError::Maintenance(maintenance)),
            },
        };

        if let Err(detail) = validator(&bytes) {
            return Ok(HostLirLookupOutcome::Miss(
                HostLirMissReason::InvalidPayload { detail },
            ));
        }

        Ok(HostLirLookupOutcome::Hit(HostLirCachedArtifact {
            key: key.clone(),
            payload_digest: record.payload_digest.clone(),
            bytes,
        }))
    }

    fn publish_validated_with_key(
        &self,
        key: &HostLirCacheKey,
        payload: &[u8],
        encoding: PayloadEncoding,
    ) -> Result<HostLirPublishOutcome, HostLirCacheError> {
        let payload_digest = match self.cache.publish_blob_bytes(payload, encoding)? {
            CacheOpOutcome::Degraded(reason) => {
                return Ok(HostLirPublishOutcome::Skipped { reason });
            }
            CacheOpOutcome::Completed((digest, _)) => digest,
        };

        // Keep package-level inputs tier-, module-, and profile-independent so sibling tiers,
        // modules, and profiles merge cleanly into one generation manifest when sharing a store
        // root. Individual slot staleness is enforced via per-artifact derivation keys.
        let derivation_inputs_digest =
            compute_package_derivation_inputs_digest(&PackageDerivationInputs {
                store_schema_version: STORE_SCHEMA_VERSION,
                package: key.module.package.clone(),
                producer_version: key.producer_version.clone(),
                edition: key.edition.clone(),
                manifest_digest: None,
                lockfile_digest: None,
                semantic_options: BTreeMap::new(),
                dependency_digests: BTreeMap::new(),
            })?;

        let record = ModuleArtifactRecord {
            module: key.module.clone(),
            display_name: Some(HOST_LIR_DISPLAY_NAME.to_owned()),
            tier: ArtifactTier::Lir,
            profile: key.tier_profile.clone(),
            derivation_key: key.derivation_key.clone(),
            payload_digest: payload_digest.clone(),
            metadata_digest: Some(key.cache_key.clone()),
        };
        let manifest = GenerationManifest::build(
            key.module.package.clone(),
            EntryMetadata {
                entry_module: None,
                edition: key.edition.clone(),
                package_kind: Some("ir-cache".to_owned()),
            },
            derivation_inputs_digest,
            vec![record],
            Vec::new(),
        )?;

        match self
            .cache
            .update_generation(&manifest, MergeConflictPolicy::PreferIncoming)?
        {
            CacheOpOutcome::Degraded(reason) => Ok(HostLirPublishOutcome::Skipped { reason }),
            CacheOpOutcome::Completed(result) => Ok(HostLirPublishOutcome::Published {
                key: key.clone(),
                payload_digest,
                commit_outcome: result.outcome,
            }),
        }
    }
}

fn compute_profile_digest(inputs: &HostLirCacheKeyInputs, abi_digest: &Sha256Hex) -> Sha256Hex {
    let mut hasher = handroll::Sha256::new();
    hasher.update(HOST_LIR_PROFILE_DOMAIN_V1);
    hasher.update(&inputs.cache_schema_version.to_be_bytes());
    hash_len_prefixed_str(&mut hasher, inputs.wire_family.as_str());
    hasher.update(&inputs.lir_schema_version.to_be_bytes());
    hash_len_prefixed_str(&mut hasher, &inputs.target_id);
    hash_len_prefixed_str(&mut hasher, abi_digest.as_str());
    inputs.lowering.hash_into(&mut hasher);
    Sha256Hex::from_hasher(hasher)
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

fn is_known_build_identity(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("unknown")
}

fn validate_field_non_empty(field: &'static str, value: &str) -> Result<(), HostLirCacheKeyError> {
    validate_non_empty_field(field, value).map_err(|error| HostLirCacheKeyError::InvalidField {
        field,
        detail: error.to_string(),
    })
}

#[cfg(test)]
#[path = "host_lir_test.rs"]
mod host_lir_test;
