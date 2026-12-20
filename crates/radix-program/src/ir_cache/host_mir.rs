//! Profile-specific plain-host local MIR cache over the local v1 IR cache store.
//!
//! Extends the schema-4 plain-host library MIR reuse path to non-generic plain host local package
//! modules whose validation context and companion metadata (symbol table, layout table, closure
//! environments, and display tokens) reconstruct completely from a self-contained schema-4
//! `+++ sexp mir` arena document.
//!
//! A fresh HIR stamp alone does not establish compatible lowering. Every derivation key binds:
//!
//! 1. Validated input (module source digest and validated HIR digest).
//! 2. Imported nominal layouts digest (ordered struct fields, types, modifiers, visibility, enum
//!    variants, shared `commune` fields, and type snapshot).
//! 3. Imported callable parameter metadata digest (sorted callee `DefId`, declaration-order
//!    optionality, transplanted parameter types / access markers, and default expressions).
//! 4. Direct imported-interface digests and resolved import bindings.
//! 5. Helper inference policy (`infer_kernel_helpers`, derived from `DeviceMode`), kernel lowering
//!    mode, `air_lanes_as_host`, `no_fuse`, and extra lowering switches.
//! 6. MIR wire schema version (schema 4) and producer/profile identity.
//!
//! Generic declarations (functions, structs, methods, enums), device/kernel units, eligible device
//! helpers, tensor-edge-policy providers, CLI programs, uncanonicalizable imported function
//! parameter metadata, AIR backward bundles, imported device interfaces, and unproven/omitted
//! sidecars fail closed as ineligible and stay cold.
//!
//! Every cache lookup enforces three independent fail-closed gates before exposing bytes:
//! 1. Exact `(module, ArtifactTier::Mir, tier_profile, derivation_key, metadata_digest)` match
//!    against the pinned [`GenerationManifest`].
//! 2. Content-addressed [`BlobStore`] verification (byte length, SHA-256 digest, safe path).
//! 3. Self-contained schema-4 MIR decode and structural validation (rejecting malformed, truncated,
//!    corrupt, wrong-schema, or symbol-table-less payloads before use).

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::digest::{hash_digest_map, hash_str_map};
use super::{
    ArtifactTier, BlobMissReason, BlobReadOutcome, BlobStoreError, CacheDegradationReason,
    CacheOpOutcome, CommitOutcome, DerivationInputs, DerivationKey, EntryMetadata,
    GenerationManifest, GenerationMissReason, GenerationOpenOutcome, GenerationStoreError,
    LogicalModuleId, MaintenanceError, ManagedCache, MergeConflictPolicy, ModuleArtifactRecord,
    PackageDerivationInputs, PackageInstanceId, PayloadDigest, PayloadEncoding, PinnedGeneration,
    ProviderCarriageMode, STORE_SCHEMA_VERSION, Sha256Hex, StoreContractError, StoreFaultPolicy,
    TierPolicy, TierProfile, compute_package_derivation_inputs_digest, hash_len_prefixed_str,
    validate_non_empty_field,
};

/// Schema version of the host MIR cache key and metadata contract.
pub const HOST_MIR_CACHE_SCHEMA_VERSION: u32 = 2;

/// Wire schema version of self-contained schema-4 MIR arena documents.
pub const HOST_MIR_WIRE_SCHEMA_VERSION: u64 = 4;

/// Default profile identifier for plain-host local MIR caching (pending canonical IR).
pub const HOST_MIR_PROFILE_PLAIN_HOST: &str = "plain-host";

/// Display name tag stored on host MIR [`ModuleArtifactRecord`] entries.
pub const HOST_MIR_DISPLAY_NAME: &str = "__faber_host_mir_v2__";

const HOST_MIR_KEY_DOMAIN_V2: &[u8] = b"faber.ir-cache.host-mir.v2\0";
const HOST_MIR_PAYLOAD_FORMAT_TAG: &str = "fbhm-v1";
const HOST_MIR_POLICY_DOMAIN_V2: &[u8] = b"faber.ir-cache.host-mir.policy.v2\0";
const HOST_MIR_IMPORTS_DOMAIN_V1: &[u8] = b"faber.ir-cache.host-mir.imports.v1\0";
#[cfg(feature = "package-mir")]
const HOST_MIR_LAYOUTS_DOMAIN_V1: &[u8] = b"faber.ir-cache.host-mir.nominal-layouts.v1\0";
#[cfg(feature = "package-mir")]
const HOST_MIR_IMPORTED_PARAMS_DOMAIN_V1: &[u8] =
    b"faber.ir-cache.host-mir.imported-function-params.v1\0";
#[cfg(feature = "package-mir")]
const HOST_MIR_HIR_DOMAIN_V1: &[u8] = b"faber.ir-cache.host-mir.validated-hir.v1\0";

/// Profile-specific lowering policy participating in the plain-host local MIR derivation key.
#[allow(clippy::struct_excessive_bools)] // WHY: each lowering flag independently changes MIR output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostMirLoweringPolicy {
    /// MIR wire schema version (must equal [`HOST_MIR_WIRE_SCHEMA_VERSION`], schema 4).
    pub mir_schema_version: u64,
    /// Whether kernels lower for a device rather than as plain host functions (must be `false`).
    pub device_kernels: bool,
    /// Whether eligible kernel helpers are inferred (`DeviceMode::infers_local_kernel_helpers()`).
    pub infer_kernel_helpers: bool,
    /// Whether AIR-lane kernel declarations lower as host-callable functions.
    pub air_lanes_as_host: bool,
    /// Whether AIR backward-bundle fusion is disabled (`--no-fuse`).
    pub no_fuse: bool,
    /// Explicit profile identity separating incompatible lowering profiles until canonical IR lands.
    pub profile_id: String,
    /// Additional sorted lowering switches not captured by dedicated fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_switches: BTreeMap<String, String>,
}

impl HostMirLoweringPolicy {
    /// Default plain-host policy matching canonical schema-4 host lowering.
    #[must_use]
    pub fn plain_host(infer_kernel_helpers: bool) -> Self {
        Self {
            mir_schema_version: HOST_MIR_WIRE_SCHEMA_VERSION,
            device_kernels: false,
            infer_kernel_helpers,
            air_lanes_as_host: false,
            no_fuse: false,
            profile_id: HOST_MIR_PROFILE_PLAIN_HOST.to_owned(),
            extra_switches: BTreeMap::new(),
        }
    }

    /// Project this policy onto [`radix_module::driver::PortableMirLoweringPolicy`].
    #[must_use]
    pub const fn to_portable_policy(&self) -> radix_module::driver::PortableMirLoweringPolicy {
        radix_module::driver::PortableMirLoweringPolicy {
            schema_version: self.mir_schema_version,
            device_kernels: self.device_kernels,
            infer_kernel_helpers: self.infer_kernel_helpers,
        }
    }

    /// Construct a plain-host policy from [`radix_module::driver::PortableMirLoweringPolicy`].
    #[must_use]
    pub fn from_portable_policy(
        profile_id: impl Into<String>,
        policy: &radix_module::driver::PortableMirLoweringPolicy,
    ) -> Self {
        Self {
            mir_schema_version: policy.schema_version,
            device_kernels: policy.device_kernels,
            infer_kernel_helpers: policy.infer_kernel_helpers,
            air_lanes_as_host: false,
            no_fuse: false,
            profile_id: profile_id.into(),
            extra_switches: BTreeMap::new(),
        }
    }

    /// Validate policy invariants, rejecting non-host modes and unsupported wire schemas.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheKeyError`] when any invariant is violated.
    pub fn validate(&self) -> Result<(), HostMirCacheKeyError> {
        if self.mir_schema_version != HOST_MIR_WIRE_SCHEMA_VERSION {
            return Err(HostMirCacheKeyError::UnsupportedMirSchema {
                found: self.mir_schema_version,
                expected: HOST_MIR_WIRE_SCHEMA_VERSION,
            });
        }
        if self.device_kernels {
            return Err(HostMirCacheKeyError::NonPlainHostPolicy {
                detail: "device_kernels = true is ineligible for plain-host MIR reuse".to_owned(),
            });
        }
        validate_field_non_empty("policy.profile_id", &self.profile_id)?;
        for (key, value) in &self.extra_switches {
            validate_field_non_empty("policy.extra_switches.key", key)?;
            if value.contains('\0') {
                return Err(HostMirCacheKeyError::InvalidField {
                    field: "policy.extra_switches.value",
                    detail: "must not contain NUL bytes".to_owned(),
                });
            }
        }
        Ok(())
    }

    /// Build the store [`TierProfile`] corresponding to this policy.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheKeyError`] when `mir_schema_version` does not fit in `u32` or policy
    /// validation fails.
    pub fn to_tier_profile(&self) -> Result<TierProfile, HostMirCacheKeyError> {
        self.validate()?;
        let schema_version = u32::try_from(self.mir_schema_version).map_err(|_| {
            HostMirCacheKeyError::InvalidField {
                field: "policy.mir_schema_version",
                detail: "must fit within u32 for TierProfile".to_owned(),
            }
        })?;
        Ok(TierProfile {
            schema_version,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Mir {
                device_kernels: self.device_kernels,
                infer_kernel_helpers: self.infer_kernel_helpers,
            },
        })
    }

    /// Compute a canonical SHA-256 digest of the lowering policy.
    #[must_use]
    pub fn digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(HOST_MIR_POLICY_DOMAIN_V2);
        self.hash_into(&mut hasher);
        Sha256Hex::from_hasher(hasher)
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&self.mir_schema_version.to_be_bytes());
        hasher.update(&[
            u8::from(self.device_kernels),
            u8::from(self.infer_kernel_helpers),
            u8::from(self.air_lanes_as_host),
            u8::from(self.no_fuse),
        ]);
        hash_len_prefixed_str(hasher, &self.profile_id);
        hash_str_map(hasher, &self.extra_switches);
    }
}

/// One resolved direct import participating in a local unit's MIR cache key.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostMirResolvedImport {
    /// Local import binding name (or synthetic rewrite key).
    pub binding: String,
    /// Canonical resolved target identity (provider/module coordinates or normalized path).
    pub target_identity: String,
    /// Digest of the resolved imported interface surface.
    pub interface_digest: Sha256Hex,
    /// Optional digest of link-time synthetic definition remaps affecting this import.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthetic_remap_digest: Option<Sha256Hex>,
}

impl HostMirResolvedImport {
    /// Validate this resolved import entry.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheKeyError`] if any required field is empty, contains NUL, or holds a
    /// malformed digest.
    pub fn validate(&self) -> Result<(), HostMirCacheKeyError> {
        validate_field_non_empty("resolved_imports.binding", &self.binding)?;
        validate_field_non_empty("resolved_imports.target_identity", &self.target_identity)?;
        self.interface_digest
            .validate("host_mir.resolved_imports.interface_digest")
            .map_err(HostMirCacheKeyError::Contract)?;
        if let Some(remap) = &self.synthetic_remap_digest {
            remap
                .validate("host_mir.resolved_imports.synthetic_remap_digest")
                .map_err(HostMirCacheKeyError::Contract)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.binding);
        hash_len_prefixed_str(hasher, &self.target_identity);
        hash_len_prefixed_str(hasher, self.interface_digest.as_str());
        match &self.synthetic_remap_digest {
            Some(digest) => {
                hasher.update(&[1]);
                hash_len_prefixed_str(hasher, digest.as_str());
            }
            None => {
                hasher.update(&[0]);
            }
        }
    }
}

/// Explicit reason a local unit is ineligible for plain-host MIR caching and must stay cold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostMirIneligibilityReason {
    /// Lowering targets device kernels rather than plain host functions.
    DeviceKernelLowering,
    /// Unit declares one or more `@ nucleum` / `@ kernel` functions.
    HasKernels,
    /// Unit contains one or more proven eligible device helpers.
    HasEligibleDeviceHelpers,
    /// Unit defines tensor-edge-policy providers omitted from schema 4.
    HasTensorEdgePolicyProviders,
    /// Unit declares a generic function, struct, method, or enum.
    HasGenericDeclaration,
    /// Unit carries a CLI program requiring entry record/dispatch rewriting.
    HasCliProgram,
    /// Unit carries imported callable parameter metadata that cannot be canonicalized.
    HasImportedFunctionParams,
    /// Unit participates in AIR backward-bundle preparation or forward imports.
    HasAirBackwardBundle,
    /// Unit imports device interfaces whose routes populate non-schema sidecars.
    HasImportedDeviceInterfaces,
    /// Unit had unused numeric host templates pruned during linking.
    HasRemovedTemplates,
    /// Lowering produced a companion sidecar not carried by schema 4.
    UnsupportedSidecar {
        /// Sidecar table name that was non-empty after lowering.
        detail: String,
    },
    /// Required cache key or provenance metadata could not be proven completely.
    UnprovenMetadata {
        /// Human-readable reason the metadata was incomplete.
        detail: String,
    },
}

impl fmt::Display for HostMirIneligibilityReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceKernelLowering => {
                f.write_str("device kernel lowering is ineligible for plain-host MIR reuse")
            }
            Self::HasKernels => {
                f.write_str("unit declares kernels ineligible for plain-host MIR reuse")
            }
            Self::HasEligibleDeviceHelpers => {
                f.write_str("unit has eligible device helpers ineligible for plain-host MIR reuse")
            }
            Self::HasTensorEdgePolicyProviders => {
                f.write_str("unit declares tensor edge policy providers omitted from schema-4 MIR")
            }
            Self::HasGenericDeclaration => {
                f.write_str("unit contains generic declarations omitted from schema-4 MIR")
            }
            Self::HasCliProgram => {
                f.write_str("unit carries a CLI program ineligible for plain-host MIR reuse")
            }
            Self::HasImportedFunctionParams => {
                f.write_str("unit has non-canonicalizable imported callable parameter metadata")
            }
            Self::HasAirBackwardBundle => {
                f.write_str("unit participates in AIR backward-bundle lowering")
            }
            Self::HasImportedDeviceInterfaces => {
                f.write_str("unit imports device interfaces with unserialized route sidecars")
            }
            Self::HasRemovedTemplates => {
                f.write_str("unit had numeric host templates pruned during linking")
            }
            Self::UnsupportedSidecar { detail } => {
                write!(
                    f,
                    "lowered unit populated unserialized MIR sidecar: {detail}"
                )
            }
            Self::UnprovenMetadata { detail } => {
                write!(f, "unit metadata could not be proven complete: {detail}")
            }
        }
    }
}

/// Fail-closed eligibility verdict for reusing a local unit's plain-host MIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostMirEligibility {
    /// Unit satisfies every plain-host schema-4 reuse requirement.
    Eligible,
    /// Unit must remain cold and lower directly from HIR.
    Ineligible(HostMirIneligibilityReason),
}

impl HostMirEligibility {
    /// Return `true` when the unit is eligible for plain-host MIR reuse.
    #[must_use]
    pub const fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible)
    }

    /// Return the ineligibility reason when cold.
    #[must_use]
    pub const fn reason(&self) -> Option<&HostMirIneligibilityReason> {
        match self {
            Self::Eligible => None,
            Self::Ineligible(reason) => Some(reason),
        }
    }
}

/// Complete explicit inputs determining a profile-specific [`HostMirCacheKey`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostMirCacheKeyInputs {
    /// Cache key contract schema version ([`HOST_MIR_CACHE_SCHEMA_VERSION`]).
    pub cache_schema_version: u32,
    /// Logical module identity owning this plain-host MIR artifact.
    pub module: LogicalModuleId,
    /// SHA-256 digest of the authored/peeled module source body.
    pub source_digest: Sha256Hex,
    /// SHA-256 digest of the validated HIR and supporting arenas.
    pub validated_hir_digest: Sha256Hex,
    /// Canonical SHA-256 digest over imported nominal layouts (fields, order, types, variants).
    pub imported_nominal_layouts_digest: Sha256Hex,
    /// Canonical SHA-256 digest over imported callable parameter metadata (order, optionality,
    /// transplanted parameter types / access markers, and default expressions).
    pub imported_function_params_digest: Sha256Hex,
    /// Direct imported-interface digests keyed by canonical import binding/target key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub imported_interface_digests: BTreeMap<String, Sha256Hex>,
    /// Resolved direct imports keyed by canonical binding key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub resolved_imports: BTreeMap<String, HostMirResolvedImport>,
    /// Declared compiler/producer version string.
    pub producer_version: String,
    /// Concrete producer build identity (commit hash or build digest); required for reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producer_build_identity: Option<String>,
    /// Active Faber language edition name.
    pub edition: String,
    /// Effective lowering policy, guard switches, schema version, and profile identity.
    pub policy: HostMirLoweringPolicy,
}

impl HostMirCacheKeyInputs {
    /// Validate all key inputs fail-closed.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheKeyError`] for the first violated invariant.
    pub fn validate(&self) -> Result<(), HostMirCacheKeyError> {
        if self.cache_schema_version != HOST_MIR_CACHE_SCHEMA_VERSION {
            return Err(HostMirCacheKeyError::UnsupportedCacheSchema {
                found: self.cache_schema_version,
                expected: HOST_MIR_CACHE_SCHEMA_VERSION,
            });
        }
        self.module
            .validate("host_mir.module.source_path")
            .map_err(HostMirCacheKeyError::Contract)?;
        self.source_digest
            .validate("host_mir.source_digest")
            .map_err(HostMirCacheKeyError::Contract)?;
        self.validated_hir_digest
            .validate("host_mir.validated_hir_digest")
            .map_err(HostMirCacheKeyError::Contract)?;
        self.imported_nominal_layouts_digest
            .validate("host_mir.imported_nominal_layouts_digest")
            .map_err(HostMirCacheKeyError::Contract)?;
        self.imported_function_params_digest
            .validate("host_mir.imported_function_params_digest")
            .map_err(HostMirCacheKeyError::Contract)?;
        for (key, digest) in &self.imported_interface_digests {
            validate_field_non_empty("host_mir.imported_interface_digests.key", key)?;
            digest
                .validate("host_mir.imported_interface_digests.value")
                .map_err(HostMirCacheKeyError::Contract)?;
        }
        for (key, resolved) in &self.resolved_imports {
            validate_field_non_empty("host_mir.resolved_imports.key", key)?;
            resolved.validate()?;
        }
        validate_field_non_empty("producer_version", &self.producer_version)?;
        let Some(build_id) = self.producer_build_identity.as_deref() else {
            return Err(HostMirCacheKeyError::UnknownProducerBuildIdentity);
        };
        if !is_known_build_identity(build_id) {
            return Err(HostMirCacheKeyError::UnknownProducerBuildIdentity);
        }
        if build_id.contains('\0') {
            return Err(HostMirCacheKeyError::InvalidField {
                field: "producer_build_identity",
                detail: "must not contain NUL bytes".to_owned(),
            });
        }
        validate_field_non_empty("edition", &self.edition)?;
        self.policy.validate()
    }
}

/// Errors returned when validating or deriving a [`HostMirCacheKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostMirCacheKeyError {
    /// Cache key contract schema version does not match [`HOST_MIR_CACHE_SCHEMA_VERSION`].
    UnsupportedCacheSchema {
        /// Schema version supplied in the request.
        found: u32,
        /// Schema version expected by this build.
        expected: u32,
    },
    /// MIR wire schema version does not match [`HOST_MIR_WIRE_SCHEMA_VERSION`] (schema 4).
    UnsupportedMirSchema {
        /// MIR wire schema version supplied in the request.
        found: u64,
        /// Expected schema version (4).
        expected: u64,
    },
    /// Policy requested non-plain-host lowering (for example `device_kernels = true`).
    NonPlainHostPolicy {
        /// Human-readable rejection detail.
        detail: String,
    },
    /// Producer build identity was absent, empty, whitespace-only, or `"unknown"`.
    UnknownProducerBuildIdentity,
    /// A required host MIR key field was missing, empty, or malformed.
    InvalidField {
        /// Dotted field path of the rejected input.
        field: &'static str,
        /// Human-readable validation failure reason.
        detail: String,
    },
    /// Underlying store contract validation error.
    Contract(StoreContractError),
}

impl fmt::Display for HostMirCacheKeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedCacheSchema { found, expected } => write!(
                f,
                "unsupported host MIR cache schema version {found} (expected {expected})"
            ),
            Self::UnsupportedMirSchema { found, expected } => write!(
                f,
                "unsupported host MIR wire schema version {found} (expected {expected})"
            ),
            Self::NonPlainHostPolicy { detail } => {
                write!(f, "non-plain-host MIR policy rejected: {detail}")
            }
            Self::UnknownProducerBuildIdentity => f.write_str(
                "host MIR cache reuse disabled: producer build identity is unknown or empty",
            ),
            Self::InvalidField { field, detail } => {
                write!(f, "invalid host MIR cache key field `{field}`: {detail}")
            }
            Self::Contract(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for HostMirCacheKeyError {}

/// Derived profile-specific host MIR cache key bound to a [`TierProfile`] and [`DerivationKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostMirCacheKey {
    cache_key: Sha256Hex,
    policy_digest: Sha256Hex,
    resolved_imports_digest: Sha256Hex,
    portable_mir_stamp: String,
    tier_profile: TierProfile,
    derivation_key: DerivationKey,
    module: LogicalModuleId,
    mir_schema_version: u64,
    profile_id: String,
    producer_version: String,
    producer_build_identity: String,
    edition: String,
}

impl HostMirCacheKey {
    /// Validate `inputs` and derive the deterministic profile-specific [`HostMirCacheKey`].
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheKeyError`] when validation fails, the schema version is unsupported,
    /// the policy is non-plain-host, or the producer build identity is unknown.
    pub fn derive(inputs: &HostMirCacheKeyInputs) -> Result<Self, HostMirCacheKeyError> {
        inputs.validate()?;
        let Some(build_identity) = inputs.producer_build_identity.clone() else {
            return Err(HostMirCacheKeyError::UnknownProducerBuildIdentity);
        };
        let tier_profile = inputs.policy.to_tier_profile()?;
        let policy_digest = inputs.policy.digest();
        let resolved_imports_digest = compute_resolved_imports_digest(&inputs.resolved_imports);

        let mut stamp_digests: Vec<String> = inputs
            .imported_interface_digests
            .iter()
            .map(|(k, v)| format!("{k}={}", v.as_str()))
            .collect();
        stamp_digests.push(format!(
            "__nominal_layouts__={}",
            inputs.imported_nominal_layouts_digest.as_str()
        ));
        stamp_digests.push(format!(
            "__imported_function_params__={}",
            inputs.imported_function_params_digest.as_str()
        ));
        let portable_mir_stamp = radix_module::driver::portable_mir_freshness_stamp(
            inputs.source_digest.as_str(),
            &stamp_digests,
            &inputs.policy.to_portable_policy(),
        );

        let mut semantic_options = BTreeMap::new();
        semantic_options.insert(
            "host_mir.cache_schema_version".to_owned(),
            inputs.cache_schema_version.to_string(),
        );
        semantic_options.insert(
            "host_mir.mir_schema_version".to_owned(),
            inputs.policy.mir_schema_version.to_string(),
        );
        semantic_options.insert(
            "host_mir.payload_format".to_owned(),
            HOST_MIR_PAYLOAD_FORMAT_TAG.to_owned(),
        );
        semantic_options.insert(
            "host_mir.profile_id".to_owned(),
            inputs.policy.profile_id.clone(),
        );
        semantic_options.insert(
            "host_mir.policy_digest".to_owned(),
            policy_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "host_mir.validated_hir_digest".to_owned(),
            inputs.validated_hir_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "host_mir.imported_nominal_layouts_digest".to_owned(),
            inputs.imported_nominal_layouts_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "host_mir.imported_function_params_digest".to_owned(),
            inputs.imported_function_params_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "host_mir.resolved_imports_digest".to_owned(),
            resolved_imports_digest.as_str().to_owned(),
        );
        semantic_options.insert(
            "host_mir.portable_mir_stamp".to_owned(),
            portable_mir_stamp.clone(),
        );
        semantic_options.insert(
            "host_mir.device_kernels".to_owned(),
            inputs.policy.device_kernels.to_string(),
        );
        semantic_options.insert(
            "host_mir.infer_kernel_helpers".to_owned(),
            inputs.policy.infer_kernel_helpers.to_string(),
        );
        semantic_options.insert(
            "host_mir.air_lanes_as_host".to_owned(),
            inputs.policy.air_lanes_as_host.to_string(),
        );
        semantic_options.insert(
            "host_mir.no_fuse".to_owned(),
            inputs.policy.no_fuse.to_string(),
        );
        semantic_options.insert(
            "host_mir.producer_build_identity".to_owned(),
            build_identity.clone(),
        );
        for (key, value) in &inputs.policy.extra_switches {
            semantic_options.insert(format!("host_mir.switch.{key}"), value.clone());
        }

        let derivation_key = DerivationKey::derive(&DerivationInputs {
            store_schema_version: STORE_SCHEMA_VERSION,
            module: inputs.module.clone(),
            tier: ArtifactTier::Mir,
            profile: tier_profile.clone(),
            source_digest: inputs.source_digest.clone(),
            producer_version: inputs.producer_version.clone(),
            edition: inputs.edition.clone(),
            semantic_options,
            dependency_digests: inputs.imported_interface_digests.clone(),
            upstream_derivation: None,
        })
        .map_err(HostMirCacheKeyError::Contract)?;

        let mut hasher = handroll::Sha256::new();
        hasher.update(HOST_MIR_KEY_DOMAIN_V2);
        hasher.update(&inputs.cache_schema_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, HOST_MIR_PAYLOAD_FORMAT_TAG);
        inputs.module.hash_into(&mut hasher);
        hash_len_prefixed_str(&mut hasher, inputs.source_digest.as_str());
        hash_len_prefixed_str(&mut hasher, inputs.validated_hir_digest.as_str());
        hash_len_prefixed_str(&mut hasher, inputs.imported_nominal_layouts_digest.as_str());
        hash_len_prefixed_str(&mut hasher, inputs.imported_function_params_digest.as_str());
        hash_digest_map(&mut hasher, &inputs.imported_interface_digests);
        hash_len_prefixed_str(&mut hasher, resolved_imports_digest.as_str());
        hash_len_prefixed_str(&mut hasher, &portable_mir_stamp);
        hash_len_prefixed_str(&mut hasher, &inputs.producer_version);
        hash_len_prefixed_str(&mut hasher, &build_identity);
        hash_len_prefixed_str(&mut hasher, &inputs.edition);
        inputs.policy.hash_into(&mut hasher);
        hash_len_prefixed_str(&mut hasher, derivation_key.as_str());
        let cache_key = Sha256Hex::from_hasher(hasher);

        Ok(Self {
            cache_key,
            policy_digest,
            resolved_imports_digest,
            portable_mir_stamp,
            tier_profile,
            derivation_key,
            module: inputs.module.clone(),
            mir_schema_version: inputs.policy.mir_schema_version,
            profile_id: inputs.policy.profile_id.clone(),
            producer_version: inputs.producer_version.clone(),
            producer_build_identity: build_identity,
            edition: inputs.edition.clone(),
        })
    }

    /// Return the full domain-separated SHA-256 hex digest for this host MIR cache key.
    #[must_use]
    pub const fn digest(&self) -> &Sha256Hex {
        &self.cache_key
    }

    /// Return the lowering policy digest bound into this key.
    #[must_use]
    pub const fn policy_digest(&self) -> &Sha256Hex {
        &self.policy_digest
    }

    /// Return the resolved imports digest bound into this key.
    #[must_use]
    pub const fn resolved_imports_digest(&self) -> &Sha256Hex {
        &self.resolved_imports_digest
    }

    /// Return the `portable_mir_freshness_stamp` aligned with this key.
    #[must_use]
    pub fn portable_mir_stamp(&self) -> &str {
        &self.portable_mir_stamp
    }

    /// Return the store [`TierProfile`] carrying this key's MIR schema and lowering flags.
    #[must_use]
    pub const fn tier_profile(&self) -> &TierProfile {
        &self.tier_profile
    }

    /// Return the store [`DerivationKey`] bound into the [`ModuleArtifactRecord`].
    #[must_use]
    pub const fn derivation_key(&self) -> &DerivationKey {
        &self.derivation_key
    }

    /// Return the owning [`LogicalModuleId`].
    #[must_use]
    pub const fn module(&self) -> &LogicalModuleId {
        &self.module
    }

    /// Return the MIR wire schema version bound into this key.
    #[must_use]
    pub const fn mir_schema_version(&self) -> u64 {
        self.mir_schema_version
    }

    /// Return the profile identity string bound into this key.
    #[must_use]
    pub fn profile_id(&self) -> &str {
        &self.profile_id
    }
}

/// Verified host MIR bytes returned from a cache hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostMirCachedArtifact {
    /// Derived cache key that matched the stored record.
    pub key: HostMirCacheKey,
    /// Verified payload digest and byte length from [`super::BlobStore`].
    pub payload_digest: PayloadDigest,
    /// Revalidated schema-4 self-contained MIR document bytes.
    pub bytes: Vec<u8>,
}

/// Explicit reason a host MIR cache lookup missed and must recompute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostMirMissReason {
    /// Unit failed plain-host reuse eligibility checks and stayed cold without consulting the store.
    Ineligible(HostMirIneligibilityReason),
    /// Operator bypass (`CacheControlMode::Bypass`) skipped the cache lookup.
    Bypassed,
    /// Store had no published generation head yet.
    NoGeneration,
    /// Cache read failed open due to degraded storage.
    Degraded {
        /// Storage degradation reason reported by [`ManagedCache`].
        reason: CacheDegradationReason,
    },
    /// No artifact record matched `(module, ArtifactTier::Mir, tier_profile)` in the pinned generation.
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
    /// Blob bytes failed schema-4 self-contained MIR decode/validation.
    InvalidPayload {
        /// Human-readable validation failure detail.
        detail: String,
    },
}

impl fmt::Display for HostMirMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ineligible(reason) => write!(f, "host MIR cache ineligible: {reason}"),
            Self::Bypassed => f.write_str("host MIR cache bypassed"),
            Self::NoGeneration => f.write_str("no cached host MIR generation exists"),
            Self::Degraded { reason } => write!(f, "host MIR cache degraded: {reason}"),
            Self::EntryNotFound => {
                f.write_str("no host MIR entry matched the exact module and profile slot")
            }
            Self::KeyMismatch {
                expected,
                found_derivation,
            } => write!(
                f,
                "host MIR key mismatch (expected `{expected}`, found derivation `{found_derivation}`)"
            ),
            Self::InvalidBlob { reason } => {
                write!(f, "cached host MIR blob failed integrity check: {reason}")
            }
            Self::InvalidPayload { detail } => {
                write!(
                    f,
                    "cached host MIR payload failed revalidation before use: {detail}"
                )
            }
        }
    }
}

/// Outcome of [`HostMirCache::lookup`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostMirLookupOutcome {
    /// Verified, revalidated host MIR payload matched the exact key and profile.
    Hit(HostMirCachedArtifact),
    /// Lookup failed closed; caller must recompute cleanly.
    Miss(HostMirMissReason),
}

/// Outcome of [`HostMirCache::lookup_decoded`].
#[derive(Debug)]
pub enum HostMirDecodedLookupOutcome<T> {
    /// Verified, single-pass decoded host MIR payload matched the exact key and profile.
    Hit {
        /// Derived cache key that matched the stored record.
        key: HostMirCacheKey,
        /// Verified payload digest and byte length from [`super::BlobStore`].
        payload_digest: PayloadDigest,
        /// Decoded and validated payload returned directly from the single decode pass.
        value: T,
    },
    /// Lookup failed closed; caller must recompute cleanly.
    Miss(HostMirMissReason),
}

/// Outcome of [`HostMirCache::publish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostMirPublishOutcome {
    /// Payload was validated, published to [`super::BlobStore`], and committed atomically.
    Published {
        /// Derived cache key for the stored payload.
        key: HostMirCacheKey,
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

/// Outcome of [`HostMirCache::lookup_or_compute`] and [`HostMirCache::lookup_or_compute_eligible`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostMirComputeOutcome {
    /// Validated cached payload reused without invoking `compute`.
    CacheHit(HostMirCachedArtifact),
    /// Cache missed, rejected invalid bytes, or skipped an ineligible unit; `compute` ran.
    Recomputed {
        /// Reason the cache was not reused.
        miss_reason: HostMirMissReason,
        /// Derived cache key when eligible; `None` when skipped as ineligible.
        key: Option<HostMirCacheKey>,
        /// Verified payload digest of the freshly computed bytes.
        payload_digest: PayloadDigest,
        /// Freshly computed payload bytes.
        bytes: Vec<u8>,
        /// Whether the recomputed payload was persisted to the cache store.
        persisted: bool,
        /// Optional degradation reason when `persisted == false` and the unit was eligible.
        degradation: Option<CacheDegradationReason>,
    },
}

impl HostMirComputeOutcome {
    /// Borrow the host MIR bytes regardless of hit or recompute path.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::CacheHit(artifact) => &artifact.bytes,
            Self::Recomputed { bytes, .. } => bytes,
        }
    }

    /// Return `true` when the result came from a verified cache hit.
    #[must_use]
    pub const fn is_hit(&self) -> bool {
        matches!(self, Self::CacheHit(_))
    }

    /// Return the miss reason when the output was recomputed.
    #[must_use]
    pub const fn miss_reason(&self) -> Option<&HostMirMissReason> {
        match self {
            Self::CacheHit(_) => None,
            Self::Recomputed { miss_reason, .. } => Some(miss_reason),
        }
    }
}

/// Errors returned by [`HostMirCache`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostMirCacheError {
    /// Key validation failed (including unsupported schema, non-plain-host policy, or unknown build).
    InvalidKey(HostMirCacheKeyError),
    /// Payload passed to `publish` or returned by `compute` failed schema-4 validation.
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

impl fmt::Display for HostMirCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKey(error) => write!(f, "{error}"),
            Self::InvalidPayload { detail } => {
                write!(f, "host MIR payload failed validation: {detail}")
            }
            Self::ComputeFailed { detail } => write!(f, "host MIR computation failed: {detail}"),
            Self::Contract(error) => write!(f, "{error}"),
            Self::Maintenance(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for HostMirCacheError {}

impl From<HostMirCacheKeyError> for HostMirCacheError {
    fn from(error: HostMirCacheKeyError) -> Self {
        Self::InvalidKey(error)
    }
}

impl From<StoreContractError> for HostMirCacheError {
    fn from(error: StoreContractError) -> Self {
        Self::Contract(error)
    }
}

impl From<MaintenanceError> for HostMirCacheError {
    fn from(error: MaintenanceError) -> Self {
        Self::Maintenance(error)
    }
}

/// Package-level configuration for opting local sibling unit lowering into [`HostMirCache`].
#[derive(Debug, Clone)]
pub struct HostMirCacheContext<'a> {
    /// Backing plain-host local MIR cache over `target/faber/ir/v1`.
    pub cache: &'a HostMirCache,
    /// Package instance owning the local sibling units.
    pub package: PackageInstanceId,
    /// Package root directory used to normalize unit source paths.
    pub package_root: PathBuf,
    /// Declared compiler/producer version string.
    pub producer_version: String,
    /// Concrete producer build identity required for reuse.
    pub producer_build_identity: String,
    /// Active Faber language edition name.
    pub edition: String,
    /// Explicit profile identifier (for example [`HOST_MIR_PROFILE_PLAIN_HOST`]).
    pub profile_id: String,
    /// Whether AIR-lane kernel declarations lower as host-callable functions.
    pub air_lanes_as_host: bool,
}

/// Outcome of [`HostMirCache::publish_prevalidated_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostMirBatchPublishOutcome {
    /// No eligible items were supplied; no blobs or generation commits were written.
    Empty,
    /// All payloads were published to [`super::BlobStore`] and committed in one generation per
    /// distinct `(package, producer_version, edition)` group.
    Published {
        /// Number of artifact records committed across the batch.
        published_count: usize,
        /// Final commit outcome(s), one per distinct package/producer/edition group.
        commit_outcomes: Vec<CommitOutcome>,
    },
    /// Cache write bypassed or failed open without aborting compilation.
    Skipped {
        /// Storage degradation or bypass reason.
        reason: CacheDegradationReason,
    },
}

/// Reusable read session pinning one generation snapshot across multiple sibling lookups.
///
/// Opens at most one metadata-first generation snapshot (one `LifetimeSharedLease` on v2 stores
/// or one reader pin on v1 stores), parses and validates the generation manifest once, and indexes
/// all [`ArtifactTier::Mir`] entries by `(LogicalModuleId, TierProfile)`.
///
/// Drop this session before publishing newly lowered units so `V2Store` two-lock rules are
/// strictly respected.
#[derive(Debug)]
pub struct HostMirLookupSession {
    fault_policy: StoreFaultPolicy,
    state: HostMirLookupSessionState,
}

#[derive(Debug)]
enum HostMirLookupSessionState {
    Open {
        pinned: PinnedGeneration,
        index: BTreeMap<(LogicalModuleId, TierProfile), usize>,
    },
    Closed(HostMirMissReason),
}

impl HostMirLookupSession {
    /// Return `true` when this session currently holds an open pinned generation snapshot.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        matches!(self.state, HostMirLookupSessionState::Open { .. })
    }

    /// Look up and revalidate a cached plain-host MIR payload for `inputs` against the session's
    /// pinned snapshot without reopening the head or manifest.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheError::InvalidKey`] if `inputs` fail validation or
    /// [`HostMirCacheError::Maintenance`] on strict-mode/unrecoverable storage errors.
    pub fn lookup(
        &self,
        inputs: &HostMirCacheKeyInputs,
        validator: impl FnOnce(&[u8]) -> Result<(), String>,
    ) -> Result<HostMirLookupOutcome, HostMirCacheError> {
        let key = HostMirCacheKey::derive(inputs)?;
        self.lookup_with_key(&key, validator)
    }

    /// Look up, verify, and decode a cached plain-host MIR payload in a single pass against the
    /// session's pinned snapshot without reopening the head or manifest.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheError::InvalidKey`] if `inputs` fail validation or
    /// [`HostMirCacheError::Maintenance`] on strict-mode/unrecoverable storage errors.
    pub fn lookup_decoded<T>(
        &self,
        inputs: &HostMirCacheKeyInputs,
        decode: impl FnOnce(&[u8]) -> Result<T, String>,
    ) -> Result<HostMirDecodedLookupOutcome<T>, HostMirCacheError> {
        let key = HostMirCacheKey::derive(inputs)?;
        match self.read_matching_artifact(&key)? {
            Ok((payload_digest, bytes)) => match decode(&bytes) {
                Ok(value) => Ok(HostMirDecodedLookupOutcome::Hit {
                    key,
                    payload_digest,
                    value,
                }),
                Err(detail) => Ok(HostMirDecodedLookupOutcome::Miss(
                    HostMirMissReason::InvalidPayload { detail },
                )),
            },
            Err(reason) => Ok(HostMirDecodedLookupOutcome::Miss(reason)),
        }
    }

    fn lookup_with_key(
        &self,
        key: &HostMirCacheKey,
        validator: impl FnOnce(&[u8]) -> Result<(), String>,
    ) -> Result<HostMirLookupOutcome, HostMirCacheError> {
        let (payload_digest, bytes) = match self.read_matching_artifact(key)? {
            Ok(pair) => pair,
            Err(reason) => return Ok(HostMirLookupOutcome::Miss(reason)),
        };

        if let Err(detail) = validator(&bytes) {
            return Ok(HostMirLookupOutcome::Miss(
                HostMirMissReason::InvalidPayload { detail },
            ));
        }

        Ok(HostMirLookupOutcome::Hit(HostMirCachedArtifact {
            key: key.clone(),
            payload_digest,
            bytes,
        }))
    }

    fn read_matching_artifact(
        &self,
        key: &HostMirCacheKey,
    ) -> Result<Result<(PayloadDigest, Vec<u8>), HostMirMissReason>, HostMirCacheError> {
        let (pinned, index) = match &self.state {
            HostMirLookupSessionState::Open { pinned, index } => (pinned, index),
            HostMirLookupSessionState::Closed(reason) => return Ok(Err(reason.clone())),
        };

        let Some(&record_idx) = index.get(&(key.module.clone(), key.tier_profile.clone())) else {
            return Ok(Err(HostMirMissReason::EntryNotFound));
        };
        let record = &pinned.manifest().artifacts[record_idx];

        if record.derivation_key != key.derivation_key
            || record.metadata_digest.as_ref() != Some(&key.cache_key)
        {
            return Ok(Err(HostMirMissReason::KeyMismatch {
                expected: key.cache_key.clone(),
                found_derivation: record.derivation_key.clone(),
            }));
        }

        let bytes = match pinned.read_artifact(record) {
            Ok(BlobReadOutcome::Hit(bytes)) => bytes,
            Ok(BlobReadOutcome::Miss(reason)) => {
                return Ok(Err(HostMirMissReason::InvalidBlob { reason }));
            }
            Err(error) => match classify_read_artifact_error(
                self.fault_policy,
                "read host MIR artifact",
                error,
            ) {
                Ok(reason) => {
                    return Ok(Err(HostMirMissReason::Degraded { reason }));
                }
                Err(maintenance) => return Err(HostMirCacheError::Maintenance(maintenance)),
            },
        };

        Ok(Ok((record.payload_digest.clone(), bytes)))
    }
}

/// Fail-closed plain-host local MIR cache backed by [`ManagedCache`].
#[derive(Debug, Clone)]
pub struct HostMirCache {
    cache: ManagedCache,
}

impl HostMirCache {
    /// Wrap a [`ManagedCache`] as a profile-specific plain-host local MIR cache.
    #[must_use]
    pub const fn new(cache: ManagedCache) -> Self {
        Self { cache }
    }

    /// Borrow the underlying [`ManagedCache`].
    #[must_use]
    pub const fn managed_cache(&self) -> &ManagedCache {
        &self.cache
    }

    /// Open a reusable metadata-first lookup session holding one pinned generation snapshot for
    /// multiple sibling lookups.
    ///
    /// Every requested blob is still verified (path safety, symlink refusal, exact byte length,
    /// and SHA-256 digest) on read. Drop the returned session before publishing new entries.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheError::Maintenance`] on strict-mode/unrecoverable storage errors.
    pub fn open_lookup_session(&self) -> Result<HostMirLookupSession, HostMirCacheError> {
        let state = match self.cache.open_pinned_generation_metadata_outcome()? {
            CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed) => {
                HostMirLookupSessionState::Closed(HostMirMissReason::Bypassed)
            }
            CacheOpOutcome::Degraded(reason) => {
                HostMirLookupSessionState::Closed(HostMirMissReason::Degraded { reason })
            }
            CacheOpOutcome::Completed(GenerationOpenOutcome::Miss(
                GenerationMissReason::NoHead,
            )) => HostMirLookupSessionState::Closed(HostMirMissReason::NoGeneration),
            CacheOpOutcome::Completed(GenerationOpenOutcome::Miss(
                GenerationMissReason::InvalidBlob { reason, .. },
            )) => HostMirLookupSessionState::Closed(HostMirMissReason::InvalidBlob { reason }),
            CacheOpOutcome::Completed(GenerationOpenOutcome::Miss(reason)) => {
                HostMirLookupSessionState::Closed(HostMirMissReason::InvalidPayload {
                    detail: reason.to_string(),
                })
            }
            CacheOpOutcome::Completed(GenerationOpenOutcome::Pinned(pinned)) => {
                let mut index = BTreeMap::new();
                for (idx, record) in pinned.manifest().artifacts.iter().enumerate() {
                    if record.tier == ArtifactTier::Mir {
                        index
                            .entry((record.module.clone(), record.profile.clone()))
                            .or_insert(idx);
                    }
                }
                HostMirLookupSessionState::Open { pinned, index }
            }
        };

        Ok(HostMirLookupSession {
            fault_policy: self.cache.fault_policy(),
            state,
        })
    }

    /// Look up and revalidate a cached plain-host MIR payload for `inputs`.
    ///
    /// Returns [`HostMirLookupOutcome::Miss`] on absent entries, key/profile mismatches,
    /// truncated/corrupted blobs, or schema-4 decode/validation failures.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheError::InvalidKey`] if `inputs` fail validation or
    /// [`HostMirCacheError::Maintenance`] on strict-mode/unrecoverable storage errors.
    pub fn lookup(
        &self,
        inputs: &HostMirCacheKeyInputs,
        validator: impl FnOnce(&[u8]) -> Result<(), String>,
    ) -> Result<HostMirLookupOutcome, HostMirCacheError> {
        let key = HostMirCacheKey::derive(inputs)?;
        self.lookup_with_key(&key, validator)
    }

    /// Look up, verify, and decode a cached plain-host MIR payload in a single pass.
    ///
    /// Returns [`HostMirDecodedLookupOutcome::Miss`] on absent entries, key/profile mismatches,
    /// truncated/corrupted blobs, or decode/validation failures without discarding or reparsing
    /// the decoded value.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheError::InvalidKey`] if `inputs` fail validation or
    /// [`HostMirCacheError::Maintenance`] on strict-mode/unrecoverable storage errors.
    pub fn lookup_decoded<T>(
        &self,
        inputs: &HostMirCacheKeyInputs,
        decode: impl FnOnce(&[u8]) -> Result<T, String>,
    ) -> Result<HostMirDecodedLookupOutcome<T>, HostMirCacheError> {
        let session = self.open_lookup_session()?;
        session.lookup_decoded(inputs, decode)
    }

    /// Validate `payload` and atomically publish it under the derived host MIR key.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheError`] if `inputs` are invalid, `payload` fails `validator`, or
    /// strict-mode storage fails.
    pub fn publish(
        &self,
        inputs: &HostMirCacheKeyInputs,
        payload: &[u8],
        encoding: PayloadEncoding,
        validator: impl FnOnce(&[u8]) -> Result<(), String>,
    ) -> Result<HostMirPublishOutcome, HostMirCacheError> {
        let key = HostMirCacheKey::derive(inputs)?;
        validator(payload).map_err(|detail| HostMirCacheError::InvalidPayload { detail })?;
        self.publish_validated_with_key(&key, payload, encoding)
    }

    /// Atomically publish an already-validated payload produced in memory from a proof token
    /// (such as [`radix_mir::ValidatedMir`]) without re-decoding its own encoded output.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheError`] if `inputs` are invalid or strict-mode storage fails.
    #[cfg(test)]
    pub(crate) fn publish_prevalidated(
        &self,
        inputs: &HostMirCacheKeyInputs,
        payload: &[u8],
        encoding: PayloadEncoding,
    ) -> Result<HostMirPublishOutcome, HostMirCacheError> {
        let key = HostMirCacheKey::derive(inputs)?;
        self.publish_validated_with_key(&key, payload, encoding)
    }

    /// Publish a batch of already-validated payloads and commit one generation per distinct
    /// `(package, producer_version, edition)` group.
    ///
    /// Callers must drop any active [`HostMirLookupSession`] before invoking this method so
    /// `V2Store` two-lock rules are strictly respected.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheError`] if any key is invalid or strict-mode storage fails.
    pub(crate) fn publish_prevalidated_batch(
        &self,
        entries: &[(HostMirCacheKeyInputs, Vec<u8>)],
        encoding: PayloadEncoding,
    ) -> Result<HostMirBatchPublishOutcome, HostMirCacheError> {
        if entries.is_empty() {
            return Ok(HostMirBatchPublishOutcome::Empty);
        }

        let mut keyed = Vec::with_capacity(entries.len());
        for (inputs, payload) in entries {
            keyed.push((HostMirCacheKey::derive(inputs)?, payload.as_slice()));
        }

        type GroupKey = (PackageInstanceId, String, String);
        let mut groups: BTreeMap<
            GroupKey,
            BTreeMap<(LogicalModuleId, TierProfile), ModuleArtifactRecord>,
        > = BTreeMap::new();
        for (key, payload) in keyed {
            let payload_digest = match self.cache.publish_blob_bytes(payload, encoding)? {
                CacheOpOutcome::Degraded(reason) => {
                    return Ok(HostMirBatchPublishOutcome::Skipped { reason });
                }
                CacheOpOutcome::Completed((digest, _)) => digest,
            };
            let record = make_host_mir_artifact_record(&key, payload_digest);
            let group_key = (
                key.module.package.clone(),
                key.producer_version.clone(),
                key.edition.clone(),
            );
            groups
                .entry(group_key)
                .or_default()
                .insert((key.module, key.tier_profile), record);
        }

        let mut published_count = 0usize;
        let mut commit_outcomes = Vec::with_capacity(groups.len());
        for ((package, producer_version, edition), records_map) in groups {
            let records: Vec<ModuleArtifactRecord> = records_map.into_values().collect();
            let count = records.len();
            let manifest = build_host_mir_manifest(package, producer_version, edition, records)?;
            match self
                .cache
                .update_generation(&manifest, MergeConflictPolicy::PreferIncoming)?
            {
                CacheOpOutcome::Degraded(reason) => {
                    return Ok(HostMirBatchPublishOutcome::Skipped { reason });
                }
                CacheOpOutcome::Completed(result) => {
                    published_count += count;
                    commit_outcomes.push(result.outcome);
                }
            }
        }

        Ok(HostMirBatchPublishOutcome::Published {
            published_count,
            commit_outcomes,
        })
    }

    /// Look up a validated host MIR entry or cleanly recompute, validate, and publish on miss.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheError`] if `inputs` are invalid, `compute` fails, freshly computed
    /// output fails `validator`, or strict-mode storage fails.
    pub fn lookup_or_compute(
        &self,
        inputs: &HostMirCacheKeyInputs,
        encoding: PayloadEncoding,
        validator: impl Fn(&[u8]) -> Result<(), String>,
        compute: impl FnOnce() -> Result<Vec<u8>, String>,
    ) -> Result<HostMirComputeOutcome, HostMirCacheError> {
        let key = HostMirCacheKey::derive(inputs)?;
        let miss_reason = match self.lookup_with_key(&key, &validator)? {
            HostMirLookupOutcome::Hit(artifact) => {
                return Ok(HostMirComputeOutcome::CacheHit(artifact));
            }
            HostMirLookupOutcome::Miss(reason) => reason,
        };

        let bytes = compute().map_err(|detail| HostMirCacheError::ComputeFailed { detail })?;
        validator(&bytes).map_err(|detail| HostMirCacheError::InvalidPayload { detail })?;
        let payload_digest = PayloadDigest::compute(&bytes, encoding);
        let (persisted, degradation) =
            match self.publish_validated_with_key(&key, &bytes, encoding)? {
                HostMirPublishOutcome::Published { .. } => (true, None),
                HostMirPublishOutcome::Skipped { reason } => (false, Some(reason)),
            };
        Ok(HostMirComputeOutcome::Recomputed {
            miss_reason,
            key: Some(key),
            payload_digest,
            bytes,
            persisted,
            degradation,
        })
    }

    /// Run [`Self::lookup_or_compute`] when `eligibility` is [`HostMirEligibility::Eligible`];
    /// otherwise bypass cache read/write and invoke `compute` directly.
    ///
    /// # Errors
    ///
    /// Returns [`HostMirCacheError`] if `eligibility` is eligible and key/validation/storage fails,
    /// or if `compute` returns an error.
    pub fn lookup_or_compute_eligible(
        &self,
        eligibility: HostMirEligibility,
        inputs: &HostMirCacheKeyInputs,
        encoding: PayloadEncoding,
        validator: impl Fn(&[u8]) -> Result<(), String>,
        compute: impl FnOnce() -> Result<Vec<u8>, String>,
    ) -> Result<HostMirComputeOutcome, HostMirCacheError> {
        if let HostMirEligibility::Ineligible(reason) = eligibility {
            let bytes = compute().map_err(|detail| HostMirCacheError::ComputeFailed { detail })?;
            let payload_digest = PayloadDigest::compute(&bytes, encoding);
            return Ok(HostMirComputeOutcome::Recomputed {
                miss_reason: HostMirMissReason::Ineligible(reason),
                key: None,
                payload_digest,
                bytes,
                persisted: false,
                degradation: None,
            });
        }
        self.lookup_or_compute(inputs, encoding, validator, compute)
    }

    fn lookup_with_key(
        &self,
        key: &HostMirCacheKey,
        validator: impl FnOnce(&[u8]) -> Result<(), String>,
    ) -> Result<HostMirLookupOutcome, HostMirCacheError> {
        let session = self.open_lookup_session()?;
        session.lookup_with_key(key, validator)
    }

    fn publish_validated_with_key(
        &self,
        key: &HostMirCacheKey,
        payload: &[u8],
        encoding: PayloadEncoding,
    ) -> Result<HostMirPublishOutcome, HostMirCacheError> {
        let payload_digest = match self.cache.publish_blob_bytes(payload, encoding)? {
            CacheOpOutcome::Degraded(reason) => {
                return Ok(HostMirPublishOutcome::Skipped { reason });
            }
            CacheOpOutcome::Completed((digest, _)) => digest,
        };

        let record = make_host_mir_artifact_record(key, payload_digest.clone());
        let manifest = build_host_mir_manifest(
            key.module.package.clone(),
            key.producer_version.clone(),
            key.edition.clone(),
            vec![record],
        )?;

        match self
            .cache
            .update_generation(&manifest, MergeConflictPolicy::PreferIncoming)?
        {
            CacheOpOutcome::Degraded(reason) => Ok(HostMirPublishOutcome::Skipped { reason }),
            CacheOpOutcome::Completed(result) => Ok(HostMirPublishOutcome::Published {
                key: key.clone(),
                payload_digest,
                commit_outcome: result.outcome,
            }),
        }
    }
}

fn make_host_mir_artifact_record(
    key: &HostMirCacheKey,
    payload_digest: PayloadDigest,
) -> ModuleArtifactRecord {
    ModuleArtifactRecord {
        module: key.module.clone(),
        display_name: Some(HOST_MIR_DISPLAY_NAME.to_owned()),
        tier: ArtifactTier::Mir,
        profile: key.tier_profile.clone(),
        derivation_key: key.derivation_key.clone(),
        payload_digest,
        metadata_digest: Some(key.cache_key.clone()),
    }
}

fn build_host_mir_manifest(
    package: PackageInstanceId,
    producer_version: String,
    edition: String,
    records: Vec<ModuleArtifactRecord>,
) -> Result<GenerationManifest, HostMirCacheError> {
    // Keep package-level inputs tier-, module-, and profile-independent so sibling tiers,
    // modules, and MIR profiles merge cleanly into one generation manifest when sharing a
    // store root. Individual slot staleness is enforced via per-artifact derivation keys.
    let derivation_inputs_digest =
        compute_package_derivation_inputs_digest(&PackageDerivationInputs {
            store_schema_version: STORE_SCHEMA_VERSION,
            package: package.clone(),
            producer_version,
            edition: edition.clone(),
            manifest_digest: None,
            lockfile_digest: None,
            semantic_options: BTreeMap::new(),
            dependency_digests: BTreeMap::new(),
        })?;
    Ok(GenerationManifest::build(
        package,
        EntryMetadata {
            entry_module: None,
            edition,
            package_kind: Some("ir-cache".to_owned()),
        },
        derivation_inputs_digest,
        records,
        Vec::new(),
    )?)
}

fn compute_resolved_imports_digest(
    resolved_imports: &BTreeMap<String, HostMirResolvedImport>,
) -> Sha256Hex {
    let mut hasher = handroll::Sha256::new();
    hasher.update(HOST_MIR_IMPORTS_DOMAIN_V1);
    hasher.update(&(resolved_imports.len() as u64).to_be_bytes());
    for (key, resolved) in resolved_imports {
        hash_len_prefixed_str(&mut hasher, key);
        resolved.hash_into(&mut hasher);
    }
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

fn validate_field_non_empty(field: &'static str, value: &str) -> Result<(), HostMirCacheKeyError> {
    validate_non_empty_field(field, value).map_err(|error| HostMirCacheKeyError::InvalidField {
        field,
        detail: error.to_string(),
    })
}

/// Validate that `bytes` represent a well-formed, self-contained schema-4 MIR document carrying
/// its embedded symbol table so validation and companion metadata reconstruct completely.
///
/// # Errors
///
/// Returns a descriptive error message when the bytes are not UTF-8, fail sexp/schema-4 decoding,
/// fail MIR validation, or omit the embedded symbol interner.
#[cfg(feature = "package-mir")]
pub fn validate_self_contained_mir_bytes(bytes: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(bytes).map_err(|error| format!("invalid UTF-8: {error}"))?;
    let validated = radix_mir::sexp::serde_codec::decode_self_contained(text)
        .map_err(|error| format!("invalid self-contained schema-4 MIR: {error}"))?;
    if validated.validation().interner.as_interner().is_none() {
        return Err("schema-4 MIR document omitted required embedded symbol table".to_owned());
    }
    Ok(())
}

/// Decode a self-contained schema-4 MIR document into a [`radix_mir_lower::lower::LoweredMirUnit`]
/// with reconstructed interner, closure environments, and display tokens.
///
/// Returns `None` on malformed, wrong-schema, invalid, or symbol-table-less documents so callers
/// fall back cleanly to ordinary HIR → MIR lowering.
#[cfg(feature = "package-mir")]
#[must_use]
pub fn reconstruct_plain_host_mir_unit(
    text: &str,
) -> Option<radix_mir_lower::lower::LoweredMirUnit<'static>> {
    let validated = radix_mir::sexp::serde_codec::decode_self_contained(text).ok()?;
    lowered_unit_from_validated(validated)
}

#[cfg(feature = "package-mir")]
pub(super) fn lowered_unit_from_validated(
    validated: radix_mir::ValidatedMir<'static>,
) -> Option<radix_mir_lower::lower::LoweredMirUnit<'static>> {
    let interner = validated.validation().interner.as_interner()?.clone();
    let mut closure_environments: Vec<_> = validated
        .validation()
        .closure_environments
        .values()
        .cloned()
        .collect();
    closure_environments.sort_by_key(|env| env.id.0);
    let display_tokens = validated
        .validation()
        .display_tokens
        .tokens
        .first()
        .map_or_else(
            radix_module::runtime_contract::display_tokens::DisplayTokens::latin,
            |tokens| radix_module::runtime_contract::display_tokens::DisplayTokens {
                true_: tokens.true_.clone(),
                false_: tokens.false_.clone(),
                none: tokens.none.clone(),
                tuple: tokens.tuple.clone(),
            },
        );
    Some(radix_mir_lower::lower::LoweredMirUnit {
        interner,
        monomorphizations: Vec::new(),
        closure_environments,
        device_function_metadata: Default::default(),
        kernel_eligibility_rejections: Vec::new(),
        generic_templates: Vec::new(),
        generic_params: Vec::new(),
        tensor_edge_policy_metadata: Default::default(),
        validated,
        companions: Default::default(),
        imported_device_routes: Default::default(),
        imported_device_registrations: Vec::new(),
        display_tokens,
    })
}

/// Check whether an analyzed local package unit is eligible for plain-host schema-4 MIR reuse.
///
/// Rejects device/kernel lowering, declared kernels, eligible device helpers, tensor-edge-policy
/// providers, generic functions/structs/methods/enums, CLI programs, imported device interfaces,
/// imported callable parameter overrides, AIR backward bundles, and pruned numeric host templates.
#[cfg(feature = "package-mir")]
#[must_use]
pub fn check_local_unit_host_mir_eligibility(
    analysis: &radix_module::driver::AnalyzedModule,
    kernel_lowering: radix_types::KernelLowering,
    has_imported_function_params: bool,
    has_air_backward_bundle: bool,
    has_removed_templates: bool,
) -> HostMirEligibility {
    use radix_module::hir::HirItemKind;

    if kernel_lowering != radix_types::KernelLowering::Host {
        return HostMirEligibility::Ineligible(HostMirIneligibilityReason::DeviceKernelLowering);
    }
    if !analysis.kernel_requirements.kernels.is_empty() {
        return HostMirEligibility::Ineligible(HostMirIneligibilityReason::HasKernels);
    }
    if !analysis.kernel_eligibility.eligible_helpers().is_empty() {
        return HostMirEligibility::Ineligible(
            HostMirIneligibilityReason::HasEligibleDeviceHelpers,
        );
    }
    if !analysis.tensor_edge_policies.provider_impls.is_empty() {
        return HostMirEligibility::Ineligible(
            HostMirIneligibilityReason::HasTensorEdgePolicyProviders,
        );
    }
    if analysis.hir.items.iter().any(|item| match &item.kind {
        HirItemKind::Function(func) => !func.type_params.is_empty(),
        HirItemKind::Struct(strukt) => {
            !strukt.type_params.is_empty()
                || strukt
                    .methods
                    .iter()
                    .any(|method| !method.func.type_params.is_empty())
        }
        HirItemKind::Enum(en) => !en.type_params.is_empty(),
        _ => false,
    }) {
        return HostMirEligibility::Ineligible(HostMirIneligibilityReason::HasGenericDeclaration);
    }
    if analysis.cli_program.is_some() {
        return HostMirEligibility::Ineligible(HostMirIneligibilityReason::HasCliProgram);
    }
    if analysis
        .package_import_identities
        .as_ref()
        .is_some_and(|identities| !identities.device_interfaces.is_empty())
    {
        return HostMirEligibility::Ineligible(
            HostMirIneligibilityReason::HasImportedDeviceInterfaces,
        );
    }
    if has_imported_function_params {
        return HostMirEligibility::Ineligible(
            HostMirIneligibilityReason::HasImportedFunctionParams,
        );
    }
    if has_air_backward_bundle {
        return HostMirEligibility::Ineligible(HostMirIneligibilityReason::HasAirBackwardBundle);
    }
    if has_removed_templates {
        return HostMirEligibility::Ineligible(HostMirIneligibilityReason::HasRemovedTemplates);
    }
    HostMirEligibility::Eligible
}

/// Post-lowering fail-closed guard checking that no sidecar omitted by schema-4 was populated.
#[cfg(feature = "package-mir")]
#[must_use]
pub fn unserializable_mir_sidecar(
    lowered: &radix_mir_lower::lower::LoweredMirUnit<'_>,
) -> Option<HostMirIneligibilityReason> {
    let check = |non_empty: bool, detail: &str| {
        non_empty.then(|| HostMirIneligibilityReason::UnsupportedSidecar {
            detail: detail.to_owned(),
        })
    };
    check(!lowered.monomorphizations.is_empty(), "monomorphizations")
        .or_else(|| {
            check(
                !lowered.device_function_metadata.is_empty(),
                "device_function_metadata",
            )
        })
        .or_else(|| {
            check(
                !lowered.kernel_eligibility_rejections.is_empty(),
                "kernel_eligibility_rejections",
            )
        })
        .or_else(|| check(!lowered.generic_templates.is_empty(), "generic_templates"))
        .or_else(|| check(!lowered.generic_params.is_empty(), "generic_params"))
        .or_else(|| {
            check(
                !lowered.tensor_edge_policy_metadata.providers.is_empty()
                    || !lowered.tensor_edge_policy_metadata.generic_limes.is_empty()
                    || !lowered.tensor_edge_policy_metadata.generic_sorts.is_empty()
                    || !lowered
                        .tensor_edge_policy_metadata
                        .generic_tensor_policies
                        .is_empty()
                    || !lowered
                        .tensor_edge_policy_metadata
                        .generic_tensor_policy_helpers
                        .is_empty(),
                "tensor_edge_policy_metadata",
            )
        })
        .or_else(|| check(!lowered.companions.is_empty(), "companions"))
        .or_else(|| {
            check(
                !lowered.imported_device_routes.is_empty(),
                "imported_device_routes",
            )
        })
        .or_else(|| {
            check(
                !lowered.imported_device_registrations.is_empty(),
                "imported_device_registrations",
            )
        })
        .or_else(|| {
            check(
                !lowered.validated.validation().carried_ranges.is_empty(),
                "carried_ranges",
            )
        })
}

/// Compute a deterministic SHA-256 digest over an analyzed unit's validated HIR, symbol table,
/// and type arena snapshot.
///
/// # Errors
///
/// Returns an error string if canonical serialization fails.
#[cfg(feature = "package-mir")]
pub fn compute_validated_hir_digest(
    analysis: &radix_module::driver::AnalyzedModule,
) -> Result<Sha256Hex, String> {
    let hir_bytes = serde_json::to_vec(&analysis.hir)
        .map_err(|error| format!("serialize validated HIR: {error}"))?;
    let types_bytes = serde_json::to_vec(&analysis.types.snapshot())
        .map_err(|error| format!("serialize type snapshot: {error}"))?;
    let mut hasher = handroll::Sha256::new();
    hasher.update(HOST_MIR_HIR_DOMAIN_V1);
    hasher.update(&(hir_bytes.len() as u64).to_be_bytes());
    hasher.update(&hir_bytes);
    hasher.update(&(types_bytes.len() as u64).to_be_bytes());
    hasher.update(&types_bytes);
    let strings = analysis.interner.strings();
    hasher.update(&(strings.len() as u64).to_be_bytes());
    for entry in strings {
        hash_len_prefixed_str(&mut hasher, entry);
    }
    Ok(Sha256Hex::from_hasher(hasher))
}

/// Compute a deterministic SHA-256 digest over all imported nominal layouts visible to `analysis`,
/// preserving declaration order of struct fields, enum variants, and shared `commune` fields.
///
/// Adding a field, reordering fields, changing a field type, or altering modifiers/visibility on an
/// imported struct or enum changes the returned digest even when the consuming module's authored
/// source is unchanged.
///
/// # Errors
///
/// Returns an error string if field type serialization fails.
#[cfg(feature = "package-mir")]
pub fn compute_imported_nominal_layouts_digest(
    analysis: &radix_module::driver::AnalyzedModule,
) -> Result<Sha256Hex, String> {
    let interner = &analysis.interner;
    let types = &analysis.types;

    let mut identity_labels: BTreeMap<u32, String> = BTreeMap::new();
    let mut identity_rows: Vec<String> = Vec::new();
    for (def_id, kind, home, name) in analysis.resolver.imported_nominal_identities() {
        let label = format!(
            "{kind:?}|{}|{}|{}|{}",
            home.provider,
            home.package.as_deref().unwrap_or(""),
            home.module_path.join("/"),
            interner.resolve(name)
        );
        identity_rows.push(format!("{label}|def={}", def_id.0));
        identity_labels.insert(def_id.0, label);
    }
    identity_rows.sort();

    let mut structs: Vec<(String, u32, _)> = analysis
        .resolver
        .imported_file_structs()
        .into_iter()
        .map(|entry| {
            let label = identity_labels
                .get(&entry.0.0)
                .cloned()
                .unwrap_or_else(|| format!("struct#{}", entry.0.0));
            (label, entry.0.0, entry)
        })
        .collect();
    structs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut enums: Vec<(String, u32, _, _, _)> = analysis
        .resolver
        .imported_file_enums()
        .into_iter()
        .map(|(def_id, ty_id, variants)| {
            let label = identity_labels
                .get(&def_id.0)
                .cloned()
                .unwrap_or_else(|| format!("enum#{}", def_id.0));
            (label, def_id.0, def_id, ty_id, variants)
        })
        .collect();
    enums.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut hasher = handroll::Sha256::new();
    hasher.update(HOST_MIR_LAYOUTS_DOMAIN_V1);

    hasher.update(&(identity_rows.len() as u64).to_be_bytes());
    for row in &identity_rows {
        hash_len_prefixed_str(&mut hasher, row);
    }

    hasher.update(&(structs.len() as u64).to_be_bytes());
    for (label, _, (_, fields, methods, type_params)) in &structs {
        hash_len_prefixed_str(&mut hasher, label);
        hasher.update(&(type_params.len() as u64).to_be_bytes());
        for param in type_params {
            hash_len_prefixed_str(&mut hasher, interner.resolve(*param));
        }
        hasher.update(&(fields.len() as u64).to_be_bytes());
        for field in fields {
            hash_len_prefixed_str(&mut hasher, interner.resolve(field.name));
            hash_type_json(&mut hasher, types.get(field.ty))?;
            hasher.update(&[u8::from(field.optional), u8::from(field.required)]);
            let modifier_bytes = serde_json::to_vec(&field.modifier)
                .map_err(|error| format!("serialize field modifier: {error}"))?;
            hasher.update(&(modifier_bytes.len() as u64).to_be_bytes());
            hasher.update(&modifier_bytes);
            let vis_bytes = serde_json::to_vec(&field.visibility)
                .map_err(|error| format!("serialize field visibility: {error}"))?;
            hasher.update(&(vis_bytes.len() as u64).to_be_bytes());
            hasher.update(&vis_bytes);
            match &field.init {
                Some(expr) => {
                    hasher.update(&[1]);
                    let init_bytes = serde_json::to_vec(expr)
                        .map_err(|error| format!("serialize field default: {error}"))?;
                    hasher.update(&(init_bytes.len() as u64).to_be_bytes());
                    hasher.update(&init_bytes);
                }
                None => hasher.update(&[0]),
            }
        }
        let mut method_names: Vec<String> = methods
            .iter()
            .map(|method| format!("{}:{}", interner.resolve(method.name), method.def_id.0))
            .collect();
        method_names.sort();
        hasher.update(&(method_names.len() as u64).to_be_bytes());
        for name in &method_names {
            hash_len_prefixed_str(&mut hasher, name);
        }
    }

    hasher.update(&(enums.len() as u64).to_be_bytes());
    for (label, _, def_id, _ty_id, variants) in &enums {
        hash_len_prefixed_str(&mut hasher, label);
        let commune = analysis.resolver.commune_fields(*def_id);
        hasher.update(&(commune.len() as u64).to_be_bytes());
        for field in commune {
            hash_len_prefixed_str(&mut hasher, interner.resolve(field.name));
            hash_type_json(&mut hasher, types.get(field.ty))?;
        }
        hasher.update(&(variants.len() as u64).to_be_bytes());
        for variant in variants {
            hash_len_prefixed_str(&mut hasher, interner.resolve(variant.name));
            hasher.update(&[u8::from(variant.payload_unresolved)]);
            hasher.update(&(variant.fields.len() as u64).to_be_bytes());
            for field in &variant.fields {
                hash_len_prefixed_str(&mut hasher, interner.resolve(field.name));
                hash_type_json(&mut hasher, types.get(field.ty))?;
                hasher.update(&[u8::from(field.optional), u8::from(field.required)]);
            }
        }
    }

    let snapshot_bytes = serde_json::to_vec(&types.snapshot())
        .map_err(|error| format!("serialize type snapshot for layouts: {error}"))?;
    hasher.update(&(snapshot_bytes.len() as u64).to_be_bytes());
    hasher.update(&snapshot_bytes);

    Ok(Sha256Hex::from_hasher(hasher))
}

/// Compute a canonical SHA-256 digest over the imported callable parameter metadata consumed when
/// lowering a local unit.
///
/// Entries are sorted by synthetic callee `DefId` while each callee's parameter slice stays in
/// declaration order. Every field read by MIR call lowering is bound: parameter count,
/// `optional`, transplanted `ty` (`TypeId`, peeled [`radix_types::AccessMarker`], payload
/// `TypeId`, and serialized [`radix_types::Type`]), and full transplanted default expression
/// ([`radix_module::hir::HirExpression`], including span and const/path references).
///
/// # Errors
///
/// Returns an error string when a parameter references a `TypeId` outside `types` or when
/// canonical serialization fails (for example, non-finite float literals in a default).
#[cfg(feature = "package-mir")]
pub fn compute_imported_function_params_digest(
    types: &radix_types::TypeTable,
    imported_function_params: &std::collections::HashMap<
        radix_types::DefId,
        Vec<radix_mir_lower::lower::ImportedCallableParam>,
    >,
) -> Result<Sha256Hex, String> {
    let mut entries: Vec<_> = imported_function_params.iter().collect();
    entries.sort_unstable_by_key(|(def_id, _)| def_id.0);

    let type_count = types.type_count();
    let mut hasher = handroll::Sha256::new();
    hasher.update(HOST_MIR_IMPORTED_PARAMS_DOMAIN_V1);
    hasher.update(&(entries.len() as u64).to_be_bytes());
    for (def_id, params) in entries {
        hasher.update(&def_id.0.to_be_bytes());
        hasher.update(&(params.len() as u64).to_be_bytes());
        for param in params {
            hasher.update(&[u8::from(param.optional)]);
            match param.ty {
                Some(ty_id) => {
                    if (ty_id.0 as usize) >= type_count {
                        return Err(format!(
                            "imported param type id {} out of bounds (type_count={type_count})",
                            ty_id.0
                        ));
                    }
                    hasher.update(&[1]);
                    hasher.update(&ty_id.0.to_be_bytes());
                    let (marker, payload) = types.peel_access_marker(ty_id);
                    let marker_tag = match marker {
                        None => 0u8,
                        Some(radix_types::AccessMarker::Ref) => 1u8,
                        Some(radix_types::AccessMarker::Mut) => 2u8,
                        Some(radix_types::AccessMarker::Own) => 3u8,
                        Some(radix_types::AccessMarker::Copy) => 4u8,
                    };
                    hasher.update(&[marker_tag]);
                    hasher.update(&payload.0.to_be_bytes());
                    hash_type_json(&mut hasher, types.get(ty_id))?;
                }
                None => hasher.update(&[0]),
            }
            match &param.default {
                Some(expr) => {
                    check_default_expr_canonical(expr)?;
                    hasher.update(&[1]);
                    let expr_bytes = serde_json::to_vec(expr).map_err(|error| {
                        format!("serialize imported param default expression: {error}")
                    })?;
                    hasher.update(&(expr_bytes.len() as u64).to_be_bytes());
                    hasher.update(&expr_bytes);
                }
                None => hasher.update(&[0]),
            }
        }
    }
    Ok(Sha256Hex::from_hasher(hasher))
}

#[cfg(feature = "package-mir")]
fn check_default_expr_canonical(expr: &radix_module::hir::HirExpression) -> Result<(), String> {
    use radix_module::hir::visit::{HirVisitor, walk_expr};
    use radix_module::hir::{HirExpression, HirExpressionKind, HirLiteral};

    struct FiniteFloatCheck {
        error: Option<&'static str>,
    }

    impl HirVisitor for FiniteFloatCheck {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.error.is_some() {
                return;
            }
            if let HirExpressionKind::Literal(
                HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
            ) = &expr.kind
                && !value.is_finite()
            {
                self.error = Some("non-finite float literal in imported param default");
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut check = FiniteFloatCheck { error: None };
    check.visit_expr(expr);
    if let Some(err) = check.error {
        return Err(err.to_owned());
    }
    Ok(())
}

#[cfg(feature = "package-mir")]
fn hash_type_json(hasher: &mut handroll::Sha256, ty: &radix_types::Type) -> Result<(), String> {
    if let radix_types::Type::Record(fields) = ty {
        let mut items: Vec<(u32, u32)> = fields.iter().map(|(k, v)| (k.0, v.0)).collect();
        items.sort_unstable();
        hasher.update(b"record\0");
        hasher.update(&(items.len() as u64).to_be_bytes());
        for (k, v) in items {
            hasher.update(&k.to_be_bytes());
            hasher.update(&v.to_be_bytes());
        }
        return Ok(());
    }
    let bytes = serde_json::to_vec(ty).map_err(|error| format!("serialize type: {error}"))?;
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(&bytes);
    Ok(())
}

#[cfg(test)]
#[path = "host_mir_test.rs"]
mod host_mir_test;
