//! Exact whole-package hit eligibility and pre-preflight / pre-publish revalidation (v1).
//!
//! Defines the fail-closed v1 reuse contract for whole Wasm package builds/emits backed by
//! reduced HIR-only documents. This route makes no interface-only cutoff decisions: reuse is
//! allowed only when every request constraint, negotiated capability fact, effective policy
//! fingerprint, and resolved on-disk input inventory matches exactly.
//!
//! Even on an exact match, [`evaluate_exact_hit`] returns
//! [`ExactHitVerdict::EligibleForPayloadVerification`] rather than trusting a payload based on its
//! input stamp alone; downstream storage layers must still verify persisted blob digests and
//! generation manifest integrity before serving cached output.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use super::digest::hash_str_map;
use super::{
    ArtifactTier, EffectivePolicyFingerprint, GenerationId, ImportTargetIdentity,
    InputCaptureContext, InputMismatchReason, InputRevalidationOutcome,
    POLICY_FINGERPRINT_SCHEMA_VERSION, PackageInputFingerprint, PackageInstanceId,
    PolicyDisableReason, ProviderCarriageMode, ReuseEligibility, STORE_SCHEMA_VERSION, Sha256Hex,
    StoreContractError, TierPolicy, hash_len_prefixed_str,
};

/// Schema version for [`ExactPackageKey`] and exact whole-package hit records.
pub const EXACT_HIT_SCHEMA_VERSION: u32 = 1;

/// Canonical target name eligible for v1 whole-package reuse.
pub const WASM_TARGET_NAME: &str = "wasm";

const CAPABILITY_DIGEST_DOMAIN_V1: &[u8] = b"faber.ir-cache.negotiated-capabilities.v1\0";
const EXACT_PACKAGE_KEY_DOMAIN_V1: &[u8] = b"faber.ir-cache.exact-package-key.v1\0";

/// Driver route kind evaluated for whole-package reuse eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackageRouteKind {
    /// Whole-package `build` route targeting a build artifact.
    Build,
    /// Whole-package `emit` route emitting the package transport.
    Emit,
    /// Any other route (for example `check`, `test`, `run`, or single-file emission).
    Other,
}

impl PackageRouteKind {
    /// Canonical lowercase label for display and hashing.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Build => "build",
            Self::Emit => "emit",
            Self::Other => "other",
        }
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::Build => 1,
            Self::Emit => 2,
            Self::Other => 3,
        }
    }

    const fn is_package_build_or_emit(self) -> bool {
        matches!(self, Self::Build | Self::Emit)
    }
}

/// One negotiated `(tier, schema_version)` requirement reported by an emitter plugin.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierSchemaSpec {
    /// Requested IR tier.
    pub tier: ArtifactTier,
    /// Exact wire schema version negotiated for `tier`.
    pub schema_version: u32,
}

impl TierSchemaSpec {
    /// Construct a [`TierSchemaSpec`].
    #[must_use]
    pub const fn new(tier: ArtifactTier, schema_version: u32) -> Self {
        Self {
            tier,
            schema_version,
        }
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&[self.tier.tag_byte()]);
        hasher.update(&self.schema_version.to_be_bytes());
    }
}

impl fmt::Display for TierSchemaSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@v{}", self.tier.as_str(), self.schema_version)
    }
}

/// Negotiated route and emitter-plugin capability facts bound to an exact whole-package entry.
#[allow(clippy::struct_excessive_bools)] // WHY: each boolean is an independent negotiated capability fact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NegotiatedCapabilities {
    /// Negotiated plugin protocol major version.
    pub protocol_version: u32,
    /// Canonical target name reported by the plugin descriptor.
    pub target: String,
    /// Exact tier and schema-version pairs requested by the plugin.
    pub requested_tiers: Vec<TierSchemaSpec>,
    /// Whether compact document encoding was negotiated.
    pub compact_encoding: bool,
    /// Whether reduced local-provider omission (`package_omit_local_providers`) was negotiated.
    pub reduced_providers: bool,
    /// Whether `package_files_v1` transport was negotiated.
    pub package_files_v1: bool,
    /// Whether the plugin supports exact rational values.
    pub supports_rational: bool,
    /// Whether host floats are widened prior to HIR serialization.
    pub host_float_widen: bool,
    /// Optional plugin compatibility/version discriminator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin_compatibility: Option<String>,
    /// Additional sorted capability facts participating in exact route equivalence.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_facts: BTreeMap<String, String>,
}

impl NegotiatedCapabilities {
    /// Compute the deterministic domain-separated SHA-256 digest over these capability facts.
    #[must_use]
    pub fn digest(&self) -> Sha256Hex {
        let mut sorted_tiers = self.requested_tiers.clone();
        sorted_tiers.sort();

        let mut hasher = handroll::Sha256::new();
        hasher.update(CAPABILITY_DIGEST_DOMAIN_V1);
        hasher.update(&self.protocol_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, &self.target);
        hasher.update(&(sorted_tiers.len() as u64).to_be_bytes());
        for spec in &sorted_tiers {
            spec.hash_into(&mut hasher);
        }
        hasher.update(&[
            u8::from(self.compact_encoding),
            u8::from(self.reduced_providers),
            u8::from(self.package_files_v1),
            u8::from(self.supports_rational),
            u8::from(self.host_float_widen),
        ]);
        hash_optional_str(&mut hasher, self.plugin_compatibility.as_deref());
        hash_str_map(&mut hasher, &self.extra_facts);
        Sha256Hex::from_hasher(hasher)
    }

    /// Return deterministic human-readable differences between `self` (cached) and `other`
    /// (requested).
    #[must_use]
    pub fn diff_reasons(&self, other: &Self) -> Vec<String> {
        let mut diffs = Vec::new();
        if self.protocol_version != other.protocol_version {
            diffs.push(format!(
                "protocol_version: cached {}, requested {}",
                self.protocol_version, other.protocol_version
            ));
        }
        if self.target != other.target {
            diffs.push(format!(
                "plugin target: cached `{}`, requested `{}`",
                self.target, other.target
            ));
        }
        let mut self_tiers = self.requested_tiers.clone();
        self_tiers.sort();
        let mut other_tiers = other.requested_tiers.clone();
        other_tiers.sort();
        if self_tiers != other_tiers {
            diffs.push(format!(
                "requested_tiers: cached [{}], requested [{}]",
                format_tier_specs(&self_tiers),
                format_tier_specs(&other_tiers)
            ));
        }
        push_bool_diff(
            &mut diffs,
            "compact_encoding",
            self.compact_encoding,
            other.compact_encoding,
        );
        push_bool_diff(
            &mut diffs,
            "reduced_providers",
            self.reduced_providers,
            other.reduced_providers,
        );
        push_bool_diff(
            &mut diffs,
            "package_files_v1",
            self.package_files_v1,
            other.package_files_v1,
        );
        push_bool_diff(
            &mut diffs,
            "supports_rational",
            self.supports_rational,
            other.supports_rational,
        );
        push_bool_diff(
            &mut diffs,
            "host_float_widen",
            self.host_float_widen,
            other.host_float_widen,
        );
        if self.plugin_compatibility != other.plugin_compatibility {
            diffs.push(format!(
                "plugin_compatibility: cached `{:?}`, requested `{:?}`",
                self.plugin_compatibility, other.plugin_compatibility
            ));
        }
        if self.extra_facts != other.extra_facts {
            diff_extra_facts(&self.extra_facts, &other.extra_facts, &mut diffs);
        }
        diffs
    }

    fn hir_schema_version(&self) -> Option<u32> {
        let mut found = None;
        for spec in &self.requested_tiers {
            if spec.tier == ArtifactTier::Hir {
                match found {
                    None => found = Some(spec.schema_version),
                    Some(existing) if existing == spec.schema_version => {}
                    Some(_) => return None,
                }
            }
        }
        found
    }

    fn has_only_hir_tier(&self) -> bool {
        !self.requested_tiers.is_empty()
            && self
                .requested_tiers
                .iter()
                .all(|spec| spec.tier == ArtifactTier::Hir)
    }
}

/// Request facts describing one invocation evaluated for v1 whole-package reuse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WholePackageReuseRequest {
    /// Explicit cache opt-in flag (`true` only when caller enabled the IR cache).
    pub cache_enabled: bool,
    /// Canonical target name (v1 requires `"wasm"`).
    pub target: String,
    /// Driver route kind (v1 requires [`PackageRouteKind::Build`] or [`PackageRouteKind::Emit`]).
    pub route: PackageRouteKind,
    /// Whether this invocation runs in whole-package mode.
    pub package_mode: bool,
    /// Requested provider carriage mode (v1 requires [`ProviderCarriageMode::OmitCarried`]).
    pub provider_carriage: ProviderCarriageMode,
    /// Negotiated route and emitter-plugin capability facts.
    pub capabilities: NegotiatedCapabilities,
}

/// Build completion summary required before publishing a prepared whole-package generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WholePackageBuildOutcome {
    /// Total error diagnostics produced during preparation/build.
    pub error_count: usize,
    /// Total warning diagnostics produced during preparation/build.
    pub warning_count: usize,
    /// Whether any untracked or unknown dependencies or reads occurred during preparation.
    pub untracked_reads_observed: bool,
    /// Optional detail describing observed untracked reads or dependencies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub untracked_reads_detail: Option<String>,
}

impl WholePackageBuildOutcome {
    /// Convenience constructor for a successful, warning-free build with no untracked reads.
    #[must_use]
    pub const fn clean() -> Self {
        Self {
            error_count: 0,
            warning_count: 0,
            untracked_reads_observed: false,
            untracked_reads_detail: None,
        }
    }
}

/// Structured, deterministic reason why an exact whole-package hit or publish was refused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum WholePackageMissReason {
    /// Caller did not explicitly opt in to the IR cache.
    CacheDisabled,
    /// Target or route is outside v1 scope (requires `wasm` whole-package `build` or `emit`).
    UnsupportedTargetOrRoute {
        /// Requested target name.
        target: String,
        /// Requested route kind.
        route: PackageRouteKind,
        /// Whether whole-package mode was active.
        package_mode: bool,
    },
    /// Requested tier set is empty or includes any non-HIR tier.
    UnsupportedTier {
        /// Requested tier/schema specifications.
        tiers: Vec<TierSchemaSpec>,
    },
    /// Provider carriage mode is not reduced (`ProviderCarriageMode::OmitCarried`).
    FullCarriageNotEligible {
        /// Carriage mode observed on the request or policy profile.
        carriage: ProviderCarriageMode,
    },
    /// Negotiated route, schema, or plugin capability facts were inconsistent or mismatched.
    CapabilityMismatch {
        /// Human-readable description of the mismatch.
        detail: String,
    },
    /// Fail-closed effective policy fingerprint disabled cache reuse.
    PolicyReuseDisabled(PolicyDisableReason),
    /// Cached and live effective policy fingerprint digests differed.
    PolicyDigestMismatch {
        /// Policy digest bound to the cached entry.
        expected: Sha256Hex,
        /// Live effective policy digest.
        found: Sha256Hex,
    },
    /// Package input inventory was incomplete, unresolved, or failed validation.
    IncompleteInputInventory {
        /// Human-readable explanation of the missing or invalid inventory fact.
        detail: String,
    },
    /// Revalidating live on-disk inventory against the cached fingerprint detected differences.
    InputInventoryMismatch(Vec<InputMismatchReason>),
    /// Revalidating on-disk state failed due to I/O, escape, limit, or contract error.
    InputRevalidationFailed {
        /// Human-readable description of the revalidation failure.
        detail: String,
    },
    /// Combined exact whole-package derivation key mismatched or failed integrity check.
    ExactKeyMismatch {
        /// Expected/cached exact derivation digest.
        expected: Sha256Hex,
        /// Recomputed/observed exact derivation digest.
        found: Sha256Hex,
    },
    /// Exact-hit record declared an unsupported schema version.
    SchemaVersionMismatch {
        /// Schema version expected by this reader ([`EXACT_HIT_SCHEMA_VERSION`]).
        expected: u32,
        /// Schema version found in the candidate key.
        found: u32,
    },
    /// Candidate generation identifier was malformed.
    InvalidGenerationId {
        /// Malformed generation identifier text.
        found: String,
    },
    /// Preparation/build produced one or more error diagnostics.
    BuildFailed {
        /// Number of error diagnostics observed.
        error_count: usize,
    },
    /// Preparation/build produced one or more warning diagnostics (not eligible in v1).
    WarningBearingBuildNotEligible {
        /// Number of warning diagnostics observed.
        warning_count: usize,
    },
    /// Preparation/build observed untracked or unknown dependencies or reads.
    UntrackedDependenciesObserved {
        /// Human-readable detail describing the untracked read or dependency.
        detail: String,
    },
    /// On-disk input inventory drifted between preparation start and pre-commit revalidation.
    InputDriftDuringPreparation(Vec<InputMismatchReason>),
    /// Effective policy fingerprint changed between preparation start and pre-commit revalidation.
    PolicyDriftDuringPreparation {
        /// Policy digest captured before preparation.
        expected: Sha256Hex,
        /// Policy digest observed before commit.
        found: Sha256Hex,
    },
}

impl fmt::Display for WholePackageMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CacheDisabled => f.write_str("IR cache is disabled for this invocation"),
            Self::UnsupportedTargetOrRoute {
                target,
                route,
                package_mode,
            } => write!(
                f,
                "unsupported v1 reuse route: target=`{target}`, route=`{}`, package_mode={package_mode} (requires wasm package build/emit)",
                route.as_str()
            ),
            Self::UnsupportedTier { tiers } => write!(
                f,
                "unsupported v1 reuse tier set [{}] (requires HIR-only)",
                format_tier_specs(tiers)
            ),
            Self::FullCarriageNotEligible { carriage } => write!(
                f,
                "provider carriage `{carriage:?}` is not eligible for v1 reuse (requires OmitCarried)"
            ),
            Self::CapabilityMismatch { detail } => {
                write!(f, "negotiated capability mismatch: {detail}")
            }
            Self::PolicyReuseDisabled(reason) => {
                write!(f, "policy fingerprint disabled reuse: {reason}")
            }
            Self::PolicyDigestMismatch { expected, found } => write!(
                f,
                "effective policy digest mismatch: expected `{expected}`, found `{found}`"
            ),
            Self::IncompleteInputInventory { detail } => {
                write!(f, "incomplete package input inventory: {detail}")
            }
            Self::InputInventoryMismatch(reasons) => {
                write!(f, "input inventory mismatch ({} change(s))", reasons.len())
            }
            Self::InputRevalidationFailed { detail } => {
                write!(f, "input inventory revalidation failed: {detail}")
            }
            Self::ExactKeyMismatch { expected, found } => write!(
                f,
                "exact whole-package key mismatch: expected `{expected}`, found `{found}`"
            ),
            Self::SchemaVersionMismatch { expected, found } => write!(
                f,
                "unsupported exact-hit schema version {found} (expected {expected})"
            ),
            Self::InvalidGenerationId { found } => {
                write!(f, "invalid candidate generation id `{found}`")
            }
            Self::BuildFailed { error_count } => {
                write!(
                    f,
                    "build failed with {error_count} error(s); refusing cache publication"
                )
            }
            Self::WarningBearingBuildNotEligible { warning_count } => write!(
                f,
                "build emitted {warning_count} warning(s); v1 only publishes warning-free builds"
            ),
            Self::UntrackedDependenciesObserved { detail } => {
                write!(f, "untracked dependencies or reads observed: {detail}")
            }
            Self::InputDriftDuringPreparation(reasons) => write!(
                f,
                "input inventory drifted during preparation ({} change(s))",
                reasons.len()
            ),
            Self::PolicyDriftDuringPreparation { expected, found } => write!(
                f,
                "effective policy drifted during preparation: initial `{expected}`, current `{found}`"
            ),
        }
    }
}

/// Deterministic eligibility verdict for a whole-package reuse request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WholePackageEligibility {
    /// Request, policy, and input inventory satisfy every v1 precondition.
    Eligible {
        /// Validated effective policy fingerprint digest.
        policy_digest: Sha256Hex,
        /// Validated complete package input fingerprint digest.
        input_digest: Sha256Hex,
        /// Deterministic digest over negotiated route and plugin capabilities.
        capabilities_digest: Sha256Hex,
    },
    /// One or more v1 reuse preconditions failed.
    Ineligible {
        /// Ordered, deterministic reasons why reuse is disabled.
        reasons: Vec<WholePackageMissReason>,
    },
}

impl WholePackageEligibility {
    /// Whether the request is eligible for exact whole-package reuse.
    #[must_use]
    pub const fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible { .. })
    }

    /// Borrow all reported miss reasons (empty when eligible).
    #[must_use]
    pub fn miss_reasons(&self) -> &[WholePackageMissReason] {
        match self {
            Self::Eligible { .. } => &[],
            Self::Ineligible { reasons } => reasons,
        }
    }
}

/// Exact whole-package derivation key binding package, route, capabilities, inputs, and policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExactPackageKey {
    /// Exact-hit contract schema version ([`EXACT_HIT_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Root package instance identity.
    pub package: PackageInstanceId,
    /// Canonical target name (`"wasm"`).
    pub target: String,
    /// Driver route kind (`Build` or `Emit`).
    pub route: PackageRouteKind,
    /// Provider carriage mode (`OmitCarried`).
    pub provider_carriage: ProviderCarriageMode,
    /// Exact negotiated capability facts bound to this key.
    pub capabilities: NegotiatedCapabilities,
    /// Canonical SHA-256 digest of `capabilities`.
    pub capabilities_digest: Sha256Hex,
    /// Complete validated [`PackageInputFingerprint::digest`].
    pub input_digest: Sha256Hex,
    /// Fail-closed validated [`EffectivePolicyFingerprint::compute_digest`] output.
    pub policy_digest: Sha256Hex,
    /// Combined domain-separated SHA-256 derivation digest over all fields above.
    pub derivation_digest: Sha256Hex,
}

impl ExactPackageKey {
    /// Recompute the combined derivation digest over this key's bound fields.
    #[must_use]
    pub fn compute_derivation_digest(&self) -> Sha256Hex {
        compute_exact_key_digest(
            self.schema_version,
            &self.package,
            &self.target,
            self.route,
            self.provider_carriage,
            &self.capabilities_digest,
            &self.input_digest,
            &self.policy_digest,
        )
    }

    /// Verify schema version, embedded digests, capabilities digest, and combined derivation digest.
    ///
    /// # Errors
    ///
    /// Returns [`WholePackageMissReason`] describing the first integrity failure.
    pub fn verify_integrity(&self) -> Result<(), WholePackageMissReason> {
        if self.schema_version != EXACT_HIT_SCHEMA_VERSION {
            return Err(WholePackageMissReason::SchemaVersionMismatch {
                expected: EXACT_HIT_SCHEMA_VERSION,
                found: self.schema_version,
            });
        }
        let expected_caps = self.capabilities.digest();
        if self.capabilities_digest != expected_caps {
            return Err(WholePackageMissReason::CapabilityMismatch {
                detail: format!(
                    "capabilities_digest mismatch: stored `{}`, expected `{expected_caps}`",
                    self.capabilities_digest
                ),
            });
        }
        let expected_key = self.compute_derivation_digest();
        if self.derivation_digest != expected_key {
            return Err(WholePackageMissReason::ExactKeyMismatch {
                expected: expected_key,
                found: self.derivation_digest.clone(),
            });
        }
        Ok(())
    }

    /// Serialize this key to deterministic canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidEncoding`] if serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, StoreContractError> {
        serde_json::to_string(self).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    /// Deserialize and validate a canonical JSON [`ExactPackageKey`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if decoding or schema validation fails.
    pub fn from_canonical_json(input: &str) -> Result<Self, StoreContractError> {
        let key: Self =
            serde_json::from_str(input).map_err(|error| StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })?;
        if key.schema_version != EXACT_HIT_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: key.schema_version,
                expected: EXACT_HIT_SCHEMA_VERSION,
            });
        }
        key.package.validate()?;
        key.capabilities_digest
            .validate("exact_key.capabilities_digest")?;
        key.input_digest.validate("exact_key.input_digest")?;
        key.policy_digest.validate("exact_key.policy_digest")?;
        key.derivation_digest
            .validate("exact_key.derivation_digest")?;
        Ok(key)
    }
}

/// Pre-preflight exact-hit evaluation verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ExactHitVerdict {
    /// Request, policy, capabilities, input inventory, and derivation key matched exactly.
    ///
    /// Persisted payload blobs and generation manifest integrity MUST still be verified by the
    /// cache store layer before serving cached output.
    EligibleForPayloadVerification {
        /// Matched exact whole-package derivation key.
        key: ExactPackageKey,
        /// Expected generation manifest ID whose persisted payloads must be verified.
        expected_generation_id: GenerationId,
    },
    /// Candidate entry cannot be reused; proceed with ordinary compilation.
    Miss(Vec<WholePackageMissReason>),
}

/// Pre-commit publication eligibility verdict after preparing a whole package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WholePackagePublishEligibility {
    /// Build succeeded cleanly without warnings, untracked reads, or mid-preparation drift.
    Eligible {
        /// Exact whole-package derivation key bound to the freshly verified inputs and policy.
        key: ExactPackageKey,
    },
    /// Publication is refused; the ordinary build result itself is unaffected.
    Refused {
        /// Deterministic reasons why publication was refused.
        reasons: Vec<WholePackageMissReason>,
    },
}

impl WholePackagePublishEligibility {
    /// Whether publication is permitted.
    #[must_use]
    pub const fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible { .. })
    }

    /// Borrow all refusal reasons (empty when eligible).
    #[must_use]
    pub fn refusal_reasons(&self) -> &[WholePackageMissReason] {
        match self {
            Self::Eligible { .. } => &[],
            Self::Refused { reasons } => reasons,
        }
    }
}

/// Evaluate whether a request, policy fingerprint, and input inventory satisfy v1 whole-package
/// reuse preconditions.
#[must_use]
pub fn evaluate_request_eligibility(
    request: &WholePackageReuseRequest,
    policy: &EffectivePolicyFingerprint,
    input_fingerprint: &PackageInputFingerprint,
) -> WholePackageEligibility {
    let mut reasons = Vec::new();
    check_request_basics(request, &mut reasons);

    let policy_digest = match policy.reuse_eligibility() {
        ReuseEligibility::Enabled(digest) => {
            check_policy_request_coherence(request, policy, &mut reasons);
            Some(digest)
        }
        ReuseEligibility::Disabled(reason) => {
            reasons.push(WholePackageMissReason::PolicyReuseDisabled(reason));
            None
        }
    };

    if let Err(detail) = check_input_inventory_completeness(input_fingerprint) {
        reasons.push(WholePackageMissReason::IncompleteInputInventory { detail });
    }

    if !reasons.is_empty() {
        return WholePackageEligibility::Ineligible { reasons };
    }

    if let Some(policy_digest) = policy_digest {
        return WholePackageEligibility::Eligible {
            policy_digest,
            input_digest: input_fingerprint.digest.clone(),
            capabilities_digest: request.capabilities.digest(),
        };
    }

    WholePackageEligibility::Ineligible { reasons }
}

/// Compute the combined [`ExactPackageKey`] for an eligible request, complete input inventory,
/// and fail-closed effective policy fingerprint.
///
/// # Errors
///
/// Returns the deterministic list of [`WholePackageMissReason`] failures if any v1 precondition
/// is not satisfied.
pub fn compute_exact_package_key(
    request: &WholePackageReuseRequest,
    input_fingerprint: &PackageInputFingerprint,
    policy: &EffectivePolicyFingerprint,
) -> Result<ExactPackageKey, Vec<WholePackageMissReason>> {
    match evaluate_request_eligibility(request, policy, input_fingerprint) {
        WholePackageEligibility::Eligible {
            policy_digest,
            input_digest,
            capabilities_digest,
        } => Ok(build_exact_package_key(
            request,
            input_fingerprint.package.clone(),
            capabilities_digest,
            input_digest,
            policy_digest,
        )),
        WholePackageEligibility::Ineligible { reasons } => Err(reasons),
    }
}

/// Evaluate whether a cached whole-package entry is eligible for payload verification before
/// preflight.
///
/// Request eligibility is checked first so disabled caches and unsupported v1 routes return
/// immediately without extra filesystem I/O.
#[must_use]
pub fn evaluate_exact_hit(
    request: &WholePackageReuseRequest,
    ctx: &InputCaptureContext<'_>,
    live_policy: &EffectivePolicyFingerprint,
    candidate_key: &ExactPackageKey,
    candidate_input: &PackageInputFingerprint,
    candidate_generation_id: &GenerationId,
) -> ExactHitVerdict {
    let mut reasons = Vec::new();
    check_request_basics(request, &mut reasons);
    if !reasons.is_empty() {
        return ExactHitVerdict::Miss(reasons);
    }

    let live_policy_digest = match live_policy.reuse_eligibility() {
        ReuseEligibility::Enabled(digest) => {
            check_policy_request_coherence(request, live_policy, &mut reasons);
            Some(digest)
        }
        ReuseEligibility::Disabled(reason) => {
            reasons.push(WholePackageMissReason::PolicyReuseDisabled(reason));
            None
        }
    };

    if let Err(err) = candidate_key.verify_integrity() {
        reasons.push(err);
    }
    if candidate_generation_id
        .validate("candidate_generation_id")
        .is_err()
    {
        reasons.push(WholePackageMissReason::InvalidGenerationId {
            found: candidate_generation_id.as_str().to_owned(),
        });
    }

    check_route_and_capabilities_match(request, candidate_key, &mut reasons);

    if let Some(live_digest) = &live_policy_digest
        && *live_digest != candidate_key.policy_digest
    {
        reasons.push(WholePackageMissReason::PolicyDigestMismatch {
            expected: candidate_key.policy_digest.clone(),
            found: live_digest.clone(),
        });
    }

    if let Err(detail) = check_input_inventory_completeness(candidate_input) {
        reasons.push(WholePackageMissReason::IncompleteInputInventory { detail });
    } else if candidate_input.digest != candidate_key.input_digest {
        reasons.push(WholePackageMissReason::ExactKeyMismatch {
            expected: candidate_key.input_digest.clone(),
            found: candidate_input.digest.clone(),
        });
    }

    // If policy itself disabled reuse, skip disk traversal since hit is already forbidden.
    let live_input = if live_policy_digest.is_some() {
        match PackageInputFingerprint::capture(ctx) {
            Ok(captured) => {
                if let Err(detail) = check_input_inventory_completeness(&captured) {
                    reasons.push(WholePackageMissReason::IncompleteInputInventory { detail });
                }
                match candidate_input.diff_against(&captured) {
                    InputRevalidationOutcome::Hit => {}
                    InputRevalidationOutcome::Miss {
                        reasons: diff_reasons,
                        ..
                    } => {
                        reasons.push(WholePackageMissReason::InputInventoryMismatch(diff_reasons));
                    }
                }
                Some(captured)
            }
            Err(error) => {
                reasons.push(WholePackageMissReason::InputRevalidationFailed {
                    detail: error.to_string(),
                });
                None
            }
        }
    } else {
        None
    };

    if let (Some(live_input), Some(live_policy_digest)) = (live_input, live_policy_digest) {
        let live_key = build_exact_package_key(
            request,
            live_input.package,
            request.capabilities.digest(),
            live_input.digest,
            live_policy_digest,
        );
        if live_key.derivation_digest != candidate_key.derivation_digest {
            reasons.push(WholePackageMissReason::ExactKeyMismatch {
                expected: candidate_key.derivation_digest.clone(),
                found: live_key.derivation_digest.clone(),
            });
        }
        if reasons.is_empty() {
            return ExactHitVerdict::EligibleForPayloadVerification {
                key: live_key,
                expected_generation_id: candidate_generation_id.clone(),
            };
        }
    }

    ExactHitVerdict::Miss(reasons)
}

/// Evaluate whether a finished build may be published to the v1 whole-package cache.
///
/// Enforces clean, warning-free completion with zero untracked reads, and revalidates both the
/// on-disk input inventory and the effective policy fingerprint against their initial snapshots
/// captured before preparation to reject mid-preparation drift.
#[must_use]
pub fn evaluate_publish_eligibility(
    request: &WholePackageReuseRequest,
    outcome: &WholePackageBuildOutcome,
    initial_input: &PackageInputFingerprint,
    initial_policy: &EffectivePolicyFingerprint,
    ctx: &InputCaptureContext<'_>,
    current_policy: &EffectivePolicyFingerprint,
) -> WholePackagePublishEligibility {
    evaluate_publish_eligibility_inner(
        request,
        outcome,
        initial_input,
        initial_policy,
        ctx,
        current_policy,
        false,
    )
}

/// Evaluate whether a finished build may be published to the v1 whole-package cache when a
/// verified [`super::DiagnosticReplayRecord`] accompanies any non-error warnings (`#600`).
///
/// Error-bearing builds, untracked reads, policy drift, and input drift remain strictly refused.
#[must_use]
pub fn evaluate_publish_eligibility_with_replay(
    request: &WholePackageReuseRequest,
    outcome: &WholePackageBuildOutcome,
    initial_input: &PackageInputFingerprint,
    initial_policy: &EffectivePolicyFingerprint,
    ctx: &InputCaptureContext<'_>,
    current_policy: &EffectivePolicyFingerprint,
    has_verified_diagnostic_replay: bool,
) -> WholePackagePublishEligibility {
    evaluate_publish_eligibility_inner(
        request,
        outcome,
        initial_input,
        initial_policy,
        ctx,
        current_policy,
        has_verified_diagnostic_replay,
    )
}

fn evaluate_publish_eligibility_inner(
    request: &WholePackageReuseRequest,
    outcome: &WholePackageBuildOutcome,
    initial_input: &PackageInputFingerprint,
    initial_policy: &EffectivePolicyFingerprint,
    ctx: &InputCaptureContext<'_>,
    current_policy: &EffectivePolicyFingerprint,
    allow_warning_bearing_replay: bool,
) -> WholePackagePublishEligibility {
    let mut reasons = Vec::new();
    check_request_basics(request, &mut reasons);

    if outcome.error_count > 0 {
        reasons.push(WholePackageMissReason::BuildFailed {
            error_count: outcome.error_count,
        });
    }
    if outcome.warning_count > 0 && !allow_warning_bearing_replay {
        reasons.push(WholePackageMissReason::WarningBearingBuildNotEligible {
            warning_count: outcome.warning_count,
        });
    }
    if outcome.untracked_reads_observed {
        let detail = outcome
            .untracked_reads_detail
            .clone()
            .unwrap_or_else(|| "untracked dependency or file read observed".to_owned());
        reasons.push(WholePackageMissReason::UntrackedDependenciesObserved { detail });
    }

    let initial_policy_digest = match initial_policy.reuse_eligibility() {
        ReuseEligibility::Enabled(digest) => Some(digest),
        ReuseEligibility::Disabled(reason) => {
            reasons.push(WholePackageMissReason::PolicyReuseDisabled(reason));
            None
        }
    };
    let current_policy_digest = match current_policy.reuse_eligibility() {
        ReuseEligibility::Enabled(digest) => {
            check_policy_request_coherence(request, current_policy, &mut reasons);
            Some(digest)
        }
        ReuseEligibility::Disabled(reason) => {
            reasons.push(WholePackageMissReason::PolicyReuseDisabled(reason));
            None
        }
    };
    if let (Some(initial), Some(current)) = (&initial_policy_digest, &current_policy_digest)
        && initial != current
    {
        reasons.push(WholePackageMissReason::PolicyDriftDuringPreparation {
            expected: initial.clone(),
            found: current.clone(),
        });
    }

    if let Err(detail) = check_input_inventory_completeness(initial_input) {
        reasons.push(WholePackageMissReason::IncompleteInputInventory { detail });
    }

    let current_input = if !request.cache_enabled
        || outcome.error_count > 0
        || (outcome.warning_count > 0 && !allow_warning_bearing_replay)
        || outcome.untracked_reads_observed
    {
        None
    } else {
        match PackageInputFingerprint::capture(ctx) {
            Ok(captured) => {
                if let Err(detail) = check_input_inventory_completeness(&captured) {
                    reasons.push(WholePackageMissReason::IncompleteInputInventory { detail });
                }
                match initial_input.diff_against(&captured) {
                    InputRevalidationOutcome::Hit => {}
                    InputRevalidationOutcome::Miss {
                        reasons: drift_reasons,
                        ..
                    } => {
                        reasons.push(WholePackageMissReason::InputDriftDuringPreparation(
                            drift_reasons,
                        ));
                    }
                }
                Some(captured)
            }
            Err(error) => {
                reasons.push(WholePackageMissReason::InputRevalidationFailed {
                    detail: error.to_string(),
                });
                None
            }
        }
    };

    if !reasons.is_empty() {
        return WholePackagePublishEligibility::Refused { reasons };
    }

    if let (Some(current_input), Some(current_policy_digest)) =
        (current_input, current_policy_digest)
    {
        let key = build_exact_package_key(
            request,
            current_input.package,
            request.capabilities.digest(),
            current_input.digest,
            current_policy_digest,
        );
        return WholePackagePublishEligibility::Eligible { key };
    }

    WholePackagePublishEligibility::Refused { reasons }
}

fn check_request_basics(
    request: &WholePackageReuseRequest,
    reasons: &mut Vec<WholePackageMissReason>,
) {
    if !request.cache_enabled {
        reasons.push(WholePackageMissReason::CacheDisabled);
        return;
    }

    if request.target != WASM_TARGET_NAME
        || !request.package_mode
        || !request.route.is_package_build_or_emit()
    {
        reasons.push(WholePackageMissReason::UnsupportedTargetOrRoute {
            target: request.target.clone(),
            route: request.route,
            package_mode: request.package_mode,
        });
    }

    if !request.capabilities.has_only_hir_tier() {
        reasons.push(WholePackageMissReason::UnsupportedTier {
            tiers: request.capabilities.requested_tiers.clone(),
        });
    } else if request.capabilities.hir_schema_version().is_none() {
        reasons.push(WholePackageMissReason::CapabilityMismatch {
            detail: "conflicting HIR schema versions in requested_tiers".to_owned(),
        });
    } else if request.capabilities.hir_schema_version() == Some(0) {
        reasons.push(WholePackageMissReason::CapabilityMismatch {
            detail: "HIR schema version must be >= 1".to_owned(),
        });
    }

    if request.provider_carriage != ProviderCarriageMode::OmitCarried {
        reasons.push(WholePackageMissReason::FullCarriageNotEligible {
            carriage: request.provider_carriage,
        });
    } else if !request.capabilities.reduced_providers {
        reasons.push(WholePackageMissReason::CapabilityMismatch {
            detail: "plugin capabilities did not negotiate reduced_providers".to_owned(),
        });
    }

    if request.capabilities.target != request.target {
        reasons.push(WholePackageMissReason::CapabilityMismatch {
            detail: format!(
                "plugin target `{}` does not match requested target `{}`",
                request.capabilities.target, request.target
            ),
        });
    }
}

fn check_policy_request_coherence(
    request: &WholePackageReuseRequest,
    policy: &EffectivePolicyFingerprint,
    reasons: &mut Vec<WholePackageMissReason>,
) {
    let profile = &policy.tier_lowering.profile;
    if profile.tier() != ArtifactTier::Hir {
        reasons.push(WholePackageMissReason::UnsupportedTier {
            tiers: vec![TierSchemaSpec::new(profile.tier(), profile.schema_version)],
        });
    }
    if profile.provider_carriage != ProviderCarriageMode::OmitCarried {
        reasons.push(WholePackageMissReason::FullCarriageNotEligible {
            carriage: profile.provider_carriage,
        });
    }
    if let Some(expected_schema) = request.capabilities.hir_schema_version()
        && profile.tier() == ArtifactTier::Hir
        && profile.schema_version != expected_schema
    {
        reasons.push(WholePackageMissReason::CapabilityMismatch {
            detail: format!(
                "policy HIR schema version {} does not match negotiated schema version {expected_schema}",
                profile.schema_version
            ),
        });
    }
    if let TierPolicy::Hir {
        host_float_widen, ..
    } = profile.policy
        && host_float_widen != request.capabilities.host_float_widen
    {
        reasons.push(WholePackageMissReason::CapabilityMismatch {
            detail: format!(
                "policy host_float_widen={host_float_widen} does not match negotiated capability host_float_widen={}",
                request.capabilities.host_float_widen
            ),
        });
    }
}

fn check_route_and_capabilities_match(
    request: &WholePackageReuseRequest,
    candidate_key: &ExactPackageKey,
    reasons: &mut Vec<WholePackageMissReason>,
) {
    if candidate_key.target != request.target || candidate_key.route != request.route {
        reasons.push(WholePackageMissReason::CapabilityMismatch {
            detail: format!(
                "route mismatch: cached ({}, {}), requested ({}, {})",
                candidate_key.target,
                candidate_key.route.as_str(),
                request.target,
                request.route.as_str()
            ),
        });
    }
    if candidate_key.provider_carriage != request.provider_carriage {
        reasons.push(WholePackageMissReason::FullCarriageNotEligible {
            carriage: candidate_key.provider_carriage,
        });
    }
    for detail in candidate_key
        .capabilities
        .diff_reasons(&request.capabilities)
    {
        reasons.push(WholePackageMissReason::CapabilityMismatch { detail });
    }
}

fn check_input_inventory_completeness(fp: &PackageInputFingerprint) -> Result<(), String> {
    fp.validate().map_err(|err| err.to_string())?;
    fp.verify_digest().map_err(|err| err.to_string())?;
    if fp.source_files.is_empty() {
        return Err("no discovered source files in package input inventory".to_owned());
    }
    for edge in &fp.resolved_imports {
        match &edge.target {
            ImportTargetIdentity::Unresolved { reason } => {
                return Err(format!(
                    "unresolved import `{}` from `{}`: {reason}",
                    edge.specifier,
                    edge.from_module.canonical_label()
                ));
            }
            ImportTargetIdentity::Library { provider, .. } => {
                if !fp.selected_libraries.contains_key(provider) {
                    return Err(format!(
                        "library import `{}` references missing selected library snapshot `{provider}`",
                        edge.specifier
                    ));
                }
            }
            ImportTargetIdentity::Template { alias, .. } => match fp.templates.get(alias) {
                Some(mount) if mount.exists => {}
                Some(_) => {
                    return Err(format!(
                        "template import `{}` references missing template mount `{alias}`",
                        edge.specifier
                    ));
                }
                None => {
                    return Err(format!(
                        "template import `{}` references unknown template mount `{alias}`",
                        edge.specifier
                    ));
                }
            },
            ImportTargetIdentity::Local { .. } => {}
        }
    }
    Ok(())
}

fn build_exact_package_key(
    request: &WholePackageReuseRequest,
    package: PackageInstanceId,
    capabilities_digest: Sha256Hex,
    input_digest: Sha256Hex,
    policy_digest: Sha256Hex,
) -> ExactPackageKey {
    let derivation_digest = compute_exact_key_digest(
        EXACT_HIT_SCHEMA_VERSION,
        &package,
        &request.target,
        request.route,
        request.provider_carriage,
        &capabilities_digest,
        &input_digest,
        &policy_digest,
    );
    ExactPackageKey {
        schema_version: EXACT_HIT_SCHEMA_VERSION,
        package,
        target: request.target.clone(),
        route: request.route,
        provider_carriage: request.provider_carriage,
        capabilities: request.capabilities.clone(),
        capabilities_digest,
        input_digest,
        policy_digest,
        derivation_digest,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_exact_key_digest(
    schema_version: u32,
    package: &PackageInstanceId,
    target: &str,
    route: PackageRouteKind,
    provider_carriage: ProviderCarriageMode,
    capabilities_digest: &Sha256Hex,
    input_digest: &Sha256Hex,
    policy_digest: &Sha256Hex,
) -> Sha256Hex {
    let mut hasher = handroll::Sha256::new();
    hasher.update(EXACT_PACKAGE_KEY_DOMAIN_V1);
    hasher.update(&schema_version.to_be_bytes());
    hasher.update(&STORE_SCHEMA_VERSION.to_be_bytes());
    hasher.update(&POLICY_FINGERPRINT_SCHEMA_VERSION.to_be_bytes());
    package.hash_into(&mut hasher);
    hash_len_prefixed_str(&mut hasher, target);
    hasher.update(&[route.tag_byte(), provider_carriage.tag_byte()]);
    hash_len_prefixed_str(&mut hasher, capabilities_digest.as_str());
    hash_len_prefixed_str(&mut hasher, input_digest.as_str());
    hash_len_prefixed_str(&mut hasher, policy_digest.as_str());
    Sha256Hex::from_hasher(hasher)
}

fn hash_optional_str(hasher: &mut handroll::Sha256, value: Option<&str>) {
    match value {
        Some(text) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(hasher, text);
        }
        None => hasher.update(&[0]),
    }
}

fn format_tier_specs(specs: &[TierSchemaSpec]) -> String {
    specs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn push_bool_diff(diffs: &mut Vec<String>, name: &str, cached: bool, requested: bool) {
    if cached != requested {
        diffs.push(format!("{name}: cached {cached}, requested {requested}"));
    }
}

fn diff_extra_facts(
    cached: &BTreeMap<String, String>,
    requested: &BTreeMap<String, String>,
    diffs: &mut Vec<String>,
) {
    let keys: BTreeSet<&str> = cached
        .keys()
        .chain(requested.keys())
        .map(String::as_str)
        .collect();
    for key in keys {
        match (cached.get(key), requested.get(key)) {
            (Some(old), Some(new)) if old != new => {
                diffs.push(format!(
                    "extra_facts[{key}]: cached `{old}`, requested `{new}`"
                ));
            }
            (Some(old), None) => {
                diffs.push(format!(
                    "extra_facts[{key}]: cached `{old}`, absent in request"
                ));
            }
            (None, Some(new)) => {
                diffs.push(format!(
                    "extra_facts[{key}]: absent in cache, requested `{new}`"
                ));
            }
            _ => {}
        }
    }
}

#[cfg(test)]
#[path = "exact_hit_test.rs"]
mod exact_hit_test;
