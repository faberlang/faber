//! Per-module transport document reuse contract after fresh package analysis (F1, #338).
//!
//! When a whole-package exact hit misses (for example after editing one local leaf or one
//! external library), fresh package analysis still runs across the package. This module keys
//! each module's serialized HIR-only `.fab` transport document on:
//!
//! 1. Selected wire encoding (`Text` / `CompactText`).
//! 2. Artifact tier (`Hir`), exact wire schema version, and wire shape hash.
//! 3. Host-float widening (`host_float_widen`), initializer mode, rational capability, and
//!    effective policy digest.
//! 4. Exact omission set (`ProviderCarriageMode::OmitCarried` vs `IncludeCarried` AND the exact
//!    sorted set of omitted top-level local provider spellings).
//! 5. Current resolved edges (local `binding -> target_source` edges and external provider
//!    coordinates).
//! 6. Exact module-own serialized wire digest AND exact retained provider payload closure digest
//!    (every embedded provider body and retained failure marker that actually gets serialized
//!    inside this module's `.fab` document, recursively).
//!
//! Reuse is strictly fail-closed:
//! - Direct interface equality never authorizes reusing embedded provider bodies.
//! - Warning-bearing builds, missing evidence, corrupted digests, schema/policy mismatches,
//!   unproven closures, missing manifest artifacts, corrupt blobs, or forbidden `\0asm` payloads
//!   all refuse reuse and force fresh encoding.
//! - `package.json` metadata is always generated freshly from the live analysis graph even when
//!   individual `module-*.fab` documents are reused from a pinned cache generation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use super::digest::hash_str_map;
use super::package_record::{PersistedModuleEntry, PersistedProviderBinding};
use super::{
    ArtifactTier, BlobMissReason, BlobReadOutcome, HirInitMode, ModuleArtifactRecord,
    PayloadDigest, PayloadEncoding, PinnedGeneration, ProviderCarriageMode, Sha256Hex,
    StoreContractError, hash_len_prefixed_str, validate_non_empty_field,
    validate_normalized_source_path,
};

/// Schema version of [`TransportReuseKey`] and [`TransportReuseEvidence`].
pub const TRANSPORT_REUSE_SCHEMA_VERSION: u32 = 1;

const TRANSPORT_REUSE_KEY_DOMAIN_V1: &[u8] = b"faber.ir-cache.transport-reuse-key.v1\0";
const WASM_BINARY_MAGIC: &[u8] = b"\0asm";

/// Complete, domain-separated derivation key for one module's serialized HIR transport document.
#[allow(clippy::struct_excessive_bools)] // WHY: mirrors independent wire-affecting policy switches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportReuseKey {
    /// Schema version ([`TRANSPORT_REUSE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Selected transport encoding (`Text` for pretty, `CompactText` for compact).
    pub encoding: PayloadEncoding,
    /// Materialized tier (v1 requires [`ArtifactTier::Hir`]).
    pub tier: ArtifactTier,
    /// Exact HIR wire schema version.
    pub hir_schema_version: u32,
    /// Exact wire shape hash (`radix_hir_fhir::wire_shape_hash()`) for legacy schema-169
    /// artifacts, or `0` for Canonical HIR `format 1` entries keyed fail-closed on
    /// `policy_digest` (`producer_build_identity`) and `hir_schema_version`.
    pub wire_shape_hash: u64,
    /// Whether host floats are widened prior to HIR serialization.
    pub host_float_widen: bool,
    /// Compile-time initializer mode active for HIR materialization.
    pub init_mode: HirInitMode,
    /// Whether the target plugin declared exact-rational support.
    pub supports_rational: bool,
    /// Effective policy fingerprint digest covering compiler, locale, edition, lint, and switches.
    pub policy_digest: Sha256Hex,
    /// Active provider carriage mode (`OmitCarried` for reduced, `IncludeCarried` for full).
    pub carriage_mode: ProviderCarriageMode,
    /// Exact sorted set of raw top-level local provider spellings omitted from this document.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub omitted_providers: BTreeSet<String>,
    /// Normalized package-relative POSIX source path of the module.
    pub source_path: String,
    /// Filename encoded in `SourceIdentity.relative_path`.
    pub relative_path: String,
    /// Sorted direct local import edges (`binding -> target_source_path`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub local_edges: BTreeMap<String, String>,
    /// Sorted external library provider bindings recorded in `package.json`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external_providers: Vec<PersistedProviderBinding>,
    /// Streaming SHA-256 digest of this module's own serialized HIR fields (excluding providers).
    pub own_unit_digest: Sha256Hex,
    /// Streaming SHA-256 digest of the exact retained provider payload closure for this document.
    pub retained_provider_closure_digest: Sha256Hex,
}

impl TransportReuseKey {
    /// Validate schema, tier, carriage, encoding, identity, path, and digest invariants.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] for the first violated contract invariant.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != TRANSPORT_REUSE_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: TRANSPORT_REUSE_SCHEMA_VERSION,
            });
        }
        if !matches!(
            self.encoding,
            PayloadEncoding::Text | PayloadEncoding::CompactText
        ) {
            return Err(StoreContractError::InvalidEncoding {
                detail: format!(
                    "transport reuse encoding must be `text` or `compact-text`, found `{}`",
                    self.encoding.as_str()
                ),
            });
        }
        if self.tier != ArtifactTier::Hir {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "transport reuse tier must be `hir`, found `{}`",
                    self.tier.as_str()
                ),
            });
        }
        if self.hir_schema_version == 0 {
            return Err(StoreContractError::InvalidSchemaVersion {
                detail: "transport reuse hir_schema_version must be >= 1".to_owned(),
            });
        }
        if !matches!(
            self.carriage_mode,
            ProviderCarriageMode::OmitCarried | ProviderCarriageMode::IncludeCarried
        ) {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "transport reuse carriage_mode must be `omit_carried` or `include_carried`, found `{:?}`",
                    self.carriage_mode
                ),
            });
        }
        if self.carriage_mode == ProviderCarriageMode::IncludeCarried
            && !self.omitted_providers.is_empty()
        {
            return Err(StoreContractError::InvalidManifest {
                detail: "full provider carriage cannot record omitted_providers".to_owned(),
            });
        }
        self.policy_digest
            .validate("transport_reuse.policy_digest")?;
        validate_normalized_source_path("transport_reuse.source_path", &self.source_path)?;
        validate_non_empty_field("transport_reuse.relative_path", &self.relative_path)?;
        for omitted in &self.omitted_providers {
            validate_non_empty_field("transport_reuse.omitted_providers.entry", omitted)?;
        }
        for (binding, target) in &self.local_edges {
            validate_non_empty_field("transport_reuse.local_edges.binding", binding)?;
            validate_normalized_source_path("transport_reuse.local_edges.target", target)?;
        }
        for provider in &self.external_providers {
            provider.validate()?;
        }
        self.own_unit_digest
            .validate("transport_reuse.own_unit_digest")?;
        self.retained_provider_closure_digest
            .validate("transport_reuse.retained_provider_closure_digest")?;
        Ok(())
    }

    /// Compute the canonical domain-separated SHA-256 digest of all key inputs.
    #[must_use]
    pub fn compute_digest(&self) -> Sha256Hex {
        let mut sorted_providers = self.external_providers.clone();
        sorted_providers.sort();

        let mut hasher = handroll::Sha256::new();
        hasher.update(TRANSPORT_REUSE_KEY_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, self.encoding.as_str());
        hasher.update(&[self.tier.tag_byte()]);
        hasher.update(&self.hir_schema_version.to_be_bytes());
        hasher.update(&self.wire_shape_hash.to_be_bytes());
        hasher.update(&[
            u8::from(self.host_float_widen),
            self.init_mode.tag_byte(),
            u8::from(self.supports_rational),
            self.carriage_mode.tag_byte(),
        ]);
        hash_len_prefixed_str(&mut hasher, self.policy_digest.as_str());
        hasher.update(&(self.omitted_providers.len() as u64).to_be_bytes());
        for omitted in &self.omitted_providers {
            hash_len_prefixed_str(&mut hasher, omitted);
        }
        hash_len_prefixed_str(&mut hasher, &self.source_path);
        hash_len_prefixed_str(&mut hasher, &self.relative_path);
        hash_str_map(&mut hasher, &self.local_edges);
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
        hash_len_prefixed_str(&mut hasher, self.own_unit_digest.as_str());
        hash_len_prefixed_str(&mut hasher, self.retained_provider_closure_digest.as_str());
        Sha256Hex::from_hasher(hasher)
    }

    /// Return every typed mismatch between `self` (cached) and `live` (freshly analyzed).
    #[must_use]
    pub fn diff_reasons(&self, live: &Self) -> Vec<TransportReuseMissReason> {
        let mut reasons = Vec::new();
        if self.schema_version != live.schema_version {
            reasons.push(TransportReuseMissReason::SchemaVersionMismatch {
                cached: self.schema_version,
                live: live.schema_version,
            });
        }
        if self.encoding != live.encoding {
            reasons.push(TransportReuseMissReason::EncodingMismatch {
                cached: self.encoding,
                live: live.encoding,
            });
        }
        if self.tier != live.tier {
            reasons.push(TransportReuseMissReason::TierMismatch {
                cached: self.tier,
                live: live.tier,
            });
        }
        if self.hir_schema_version != live.hir_schema_version {
            reasons.push(TransportReuseMissReason::HirSchemaVersionMismatch {
                cached: self.hir_schema_version,
                live: live.hir_schema_version,
            });
        }
        if self.wire_shape_hash != live.wire_shape_hash {
            reasons.push(TransportReuseMissReason::WireShapeMismatch {
                cached: self.wire_shape_hash,
                live: live.wire_shape_hash,
            });
        }
        if self.host_float_widen != live.host_float_widen {
            reasons.push(TransportReuseMissReason::WideningMismatch {
                cached: self.host_float_widen,
                live: live.host_float_widen,
            });
        }
        if self.init_mode != live.init_mode {
            reasons.push(TransportReuseMissReason::InitModeMismatch {
                cached: self.init_mode,
                live: live.init_mode,
            });
        }
        if self.supports_rational != live.supports_rational {
            reasons.push(TransportReuseMissReason::RationalCapabilityMismatch {
                cached: self.supports_rational,
                live: live.supports_rational,
            });
        }
        if self.policy_digest != live.policy_digest {
            reasons.push(TransportReuseMissReason::PolicyDigestMismatch);
        }
        if self.carriage_mode != live.carriage_mode {
            reasons.push(TransportReuseMissReason::CarriageModeMismatch {
                cached: self.carriage_mode,
                live: live.carriage_mode,
            });
        }
        if self.omitted_providers != live.omitted_providers {
            reasons.push(TransportReuseMissReason::OmissionSetMismatch);
        }
        if self.source_path != live.source_path || self.relative_path != live.relative_path {
            reasons.push(TransportReuseMissReason::SourceIdentityMismatch);
        }
        if self.local_edges != live.local_edges {
            reasons.push(TransportReuseMissReason::LocalEdgesMismatch);
        }
        let mut cached_providers = self.external_providers.clone();
        cached_providers.sort();
        let mut live_providers = live.external_providers.clone();
        live_providers.sort();
        if cached_providers != live_providers {
            reasons.push(TransportReuseMissReason::ExternalProvidersMismatch);
        }
        if self.own_unit_digest != live.own_unit_digest {
            reasons.push(TransportReuseMissReason::OwnUnitDigestMismatch);
        }
        if self.retained_provider_closure_digest != live.retained_provider_closure_digest {
            reasons.push(TransportReuseMissReason::RetainedProviderClosureMismatch);
        }
        reasons
    }
}

/// Persisted, integrity-bound transport reuse evidence attached to a [`PersistedModuleEntry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportReuseEvidence {
    /// Complete structured key proving every input that produced the cached `.fab` document.
    pub key: TransportReuseKey,
    /// Domain-separated SHA-256 digest of [`Self::key`].
    pub key_digest: Sha256Hex,
}

impl TransportReuseEvidence {
    /// Construct validated evidence with a freshly computed `key_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if `key` fails validation.
    pub fn build(key: TransportReuseKey) -> Result<Self, StoreContractError> {
        let mut normalized = key;
        normalized.external_providers.sort();
        normalized.validate()?;
        let key_digest = normalized.compute_digest();
        Ok(Self {
            key: normalized,
            key_digest,
        })
    }

    /// Validate structural invariants of [`Self::key`] and [`Self::key_digest`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field is invalid.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        self.key.validate()?;
        self.key_digest.validate("transport_reuse.key_digest")
    }

    /// Verify that [`Self::key_digest`] matches the recomputed digest of [`Self::key`].
    ///
    /// # Errors
    ///
    /// Returns [`TransportReuseMissReason::EvidenceDigestMismatch`] on tampering or drift.
    pub fn verify_digest(&self) -> Result<(), TransportReuseMissReason> {
        let expected = self.key.compute_digest();
        if self.key_digest != expected {
            return Err(TransportReuseMissReason::EvidenceDigestMismatch {
                expected,
                found: self.key_digest.clone(),
            });
        }
        Ok(())
    }

    /// Return the validated lowercase SHA-256 hex digest of [`Self::key`] when both structural
    /// invariants and `key_digest` integrity hold.
    #[must_use]
    pub fn verified_digest(&self) -> Option<&Sha256Hex> {
        if self.validate().is_err() || self.verify_digest().is_err() {
            return None;
        }
        Some(&self.key_digest)
    }

    pub(crate) fn hash_into(&self, hasher: &mut handroll::Sha256) {
        let digest = self.key.compute_digest();
        hash_len_prefixed_str(hasher, digest.as_str());
        hash_len_prefixed_str(hasher, self.key_digest.as_str());
    }
}

/// Typed reason why a cached module transport document cannot be reused after fresh analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportReuseMissReason {
    /// Current invocation emitted warnings or errors; reuse is refused fail-closed.
    WarningBearingBuild,
    /// No module entry existed for this source path in the pinned baseline generation.
    NoCachedEntry,
    /// Cached module entry predates `#338` and carries no [`TransportReuseEvidence`].
    MissingEvidence,
    /// Cached or live [`TransportReuseKey`] failed structural contract validation.
    InvalidEvidence {
        /// Validation error description.
        detail: String,
    },
    /// Cached evidence's `key_digest` disagreed with the recomputed key digest.
    EvidenceDigestMismatch {
        /// Recomputed digest.
        expected: Sha256Hex,
        /// Stored digest.
        found: Sha256Hex,
    },
    /// Reuse-key schema version differed.
    SchemaVersionMismatch {
        /// Cached schema version.
        cached: u32,
        /// Live schema version.
        live: u32,
    },
    /// Wire encoding (`text` vs `compact-text`) differed.
    EncodingMismatch {
        /// Cached encoding.
        cached: PayloadEncoding,
        /// Live encoding.
        live: PayloadEncoding,
    },
    /// Artifact tier differed.
    TierMismatch {
        /// Cached tier.
        cached: ArtifactTier,
        /// Live tier.
        live: ArtifactTier,
    },
    /// HIR wire schema version differed.
    HirSchemaVersionMismatch {
        /// Cached HIR schema version.
        cached: u32,
        /// Live HIR schema version.
        live: u32,
    },
    /// Wire shape hash differed.
    WireShapeMismatch {
        /// Cached shape hash.
        cached: u64,
        /// Live shape hash.
        live: u64,
    },
    /// `host_float_widen` differed.
    WideningMismatch {
        /// Cached setting.
        cached: bool,
        /// Live setting.
        live: bool,
    },
    /// HIR initializer mode differed.
    InitModeMismatch {
        /// Cached initializer mode.
        cached: HirInitMode,
        /// Live initializer mode.
        live: HirInitMode,
    },
    /// Negotiated `supports_rational` capability differed.
    RationalCapabilityMismatch {
        /// Cached capability.
        cached: bool,
        /// Live capability.
        live: bool,
    },
    /// Effective policy fingerprint digest differed.
    PolicyDigestMismatch,
    /// Provider carriage mode (`omit_carried` vs `include_carried`) differed.
    CarriageModeMismatch {
        /// Cached carriage mode.
        cached: ProviderCarriageMode,
        /// Live carriage mode.
        live: ProviderCarriageMode,
    },
    /// Exact set of omitted top-level local provider spellings differed.
    OmissionSetMismatch,
    /// Module source identity or encoded `relative_path` differed.
    SourceIdentityMismatch,
    /// Direct local import edges differed.
    LocalEdgesMismatch,
    /// External library provider coordinates differed.
    ExternalProvidersMismatch,
    /// Module's own serialized HIR fields changed.
    OwnUnitDigestMismatch,
    /// Retained provider payload closure changed (for example edited `extlib:badge` or edited
    /// local provider under full carriage).
    RetainedProviderClosureMismatch,
    /// Cached payload digest encoding disagreed with the live encoding.
    PayloadEncodingMismatch {
        /// Cached payload encoding.
        cached: PayloadEncoding,
        /// Live encoding.
        live: PayloadEncoding,
    },
    /// Referenced artifact was missing from the pinned generation manifest.
    ArtifactNotInGeneration {
        /// Source path missing from the manifest.
        source: String,
    },
    /// Reading or verifying the cached blob failed.
    BlobVerificationFailed {
        /// Source path of the module.
        source: String,
        /// Expected digest.
        digest: PayloadDigest,
        /// Failure reason from the blob store.
        reason: BlobMissReason,
    },
    /// Underlying store read error.
    BlobReadError {
        /// Source path of the module.
        source: String,
        /// I/O or store error description.
        detail: String,
    },
    /// Cached payload carried forbidden final plugin output magic (for example `\0asm`).
    ForbiddenPayload {
        /// Source path of the module.
        source: String,
        /// Explanation.
        detail: String,
    },
}

impl fmt::Display for TransportReuseMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WarningBearingBuild => f.write_str("warning-bearing or error-bearing build"),
            Self::NoCachedEntry => f.write_str("no cached module entry"),
            Self::MissingEvidence => f.write_str("cached module lacks transport reuse evidence"),
            Self::InvalidEvidence { detail } => write!(f, "invalid reuse evidence: {detail}"),
            Self::EvidenceDigestMismatch { expected, found } => write!(
                f,
                "reuse evidence digest mismatch: expected `{expected}`, found `{found}`"
            ),
            Self::SchemaVersionMismatch { cached, live } => write!(
                f,
                "reuse schema version mismatch: cached {cached}, live {live}"
            ),
            Self::EncodingMismatch { cached, live } => write!(
                f,
                "encoding mismatch: cached `{}`, live `{}`",
                cached.as_str(),
                live.as_str()
            ),
            Self::TierMismatch { cached, live } => write!(
                f,
                "tier mismatch: cached `{}`, live `{}`",
                cached.as_str(),
                live.as_str()
            ),
            Self::HirSchemaVersionMismatch { cached, live } => write!(
                f,
                "HIR schema version mismatch: cached {cached}, live {live}"
            ),
            Self::WireShapeMismatch { cached, live } => {
                write!(f, "wire shape mismatch: cached {cached}, live {live}")
            }
            Self::WideningMismatch { cached, live } => {
                write!(f, "host_float_widen mismatch: cached {cached}, live {live}")
            }
            Self::InitModeMismatch { cached, live } => {
                write!(f, "init_mode mismatch: cached {cached:?}, live {live:?}")
            }
            Self::RationalCapabilityMismatch { cached, live } => write!(
                f,
                "supports_rational mismatch: cached {cached}, live {live}"
            ),
            Self::PolicyDigestMismatch => f.write_str("effective policy digest mismatch"),
            Self::CarriageModeMismatch { cached, live } => write!(
                f,
                "provider carriage mismatch: cached {cached:?}, live {live:?}"
            ),
            Self::OmissionSetMismatch => f.write_str("omitted local provider set mismatch"),
            Self::SourceIdentityMismatch => f.write_str("module source identity mismatch"),
            Self::LocalEdgesMismatch => f.write_str("direct local import edges mismatch"),
            Self::ExternalProvidersMismatch => {
                f.write_str("external provider coordinates mismatch")
            }
            Self::OwnUnitDigestMismatch => f.write_str("module own serialized HIR changed"),
            Self::RetainedProviderClosureMismatch => {
                f.write_str("retained provider payload closure changed")
            }
            Self::PayloadEncodingMismatch { cached, live } => write!(
                f,
                "cached payload encoding `{}` != live `{}`",
                cached.as_str(),
                live.as_str()
            ),
            Self::ArtifactNotInGeneration { source } => {
                write!(f, "pinned generation missing HIR artifact for `{source}`")
            }
            Self::BlobVerificationFailed {
                source,
                digest,
                reason,
            } => write!(
                f,
                "module `{source}` blob `{}` failed verification: {reason}",
                digest.sha256
            ),
            Self::BlobReadError { source, detail } => {
                write!(f, "failed to read module `{source}` blob: {detail}")
            }
            Self::ForbiddenPayload { source, detail } => {
                write!(f, "module `{source}` payload refused: {detail}")
            }
        }
    }
}

/// Decision returned by [`evaluate_module_transport_reuse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportReuseVerdict {
    /// Cached blob digest is proven identical for all reuse inputs and may be read/verified.
    Hit {
        /// Expected digest of the cached `.fab` blob to read from the pinned generation.
        digest: PayloadDigest,
    },
    /// Cached entry cannot safely authorize reuse; caller must re-encode freshly.
    Miss {
        /// Non-empty deterministic list of reasons refusing reuse.
        reasons: Vec<TransportReuseMissReason>,
    },
}

/// Decide whether a single cached module document may be reused after fresh package analysis.
///
/// Always fails closed on warning-bearing builds, missing/invalid/tampered evidence, or any
/// mismatch across encoding, tier, schema, shape, widening, init mode, rational capability,
/// policy digest, carriage mode, omission set, resolved edges, own unit wire digest, or exact
/// retained provider payload closure.
#[must_use]
pub fn evaluate_module_transport_reuse(
    warning_free: bool,
    cached_entry: Option<&PersistedModuleEntry>,
    live_key: &TransportReuseKey,
) -> TransportReuseVerdict {
    if !warning_free {
        return TransportReuseVerdict::Miss {
            reasons: vec![TransportReuseMissReason::WarningBearingBuild],
        };
    }
    if let Err(error) = live_key.validate() {
        return TransportReuseVerdict::Miss {
            reasons: vec![TransportReuseMissReason::InvalidEvidence {
                detail: error.to_string(),
            }],
        };
    }
    let Some(entry) = cached_entry else {
        return TransportReuseVerdict::Miss {
            reasons: vec![TransportReuseMissReason::NoCachedEntry],
        };
    };
    let Some(evidence) = entry.transport_reuse.as_ref() else {
        return TransportReuseVerdict::Miss {
            reasons: vec![TransportReuseMissReason::MissingEvidence],
        };
    };
    if let Err(error) = evidence.validate() {
        return TransportReuseVerdict::Miss {
            reasons: vec![TransportReuseMissReason::InvalidEvidence {
                detail: error.to_string(),
            }],
        };
    }
    if let Err(mismatch) = evidence.verify_digest() {
        return TransportReuseVerdict::Miss {
            reasons: vec![mismatch],
        };
    }
    let mut reasons = evidence.key.diff_reasons(live_key);
    if entry.payload_digest.encoding != live_key.encoding {
        reasons.push(TransportReuseMissReason::PayloadEncodingMismatch {
            cached: entry.payload_digest.encoding,
            live: live_key.encoding,
        });
    }
    if reasons.is_empty() {
        TransportReuseVerdict::Hit {
            digest: entry.payload_digest.clone(),
        }
    } else {
        TransportReuseVerdict::Miss { reasons }
    }
}

/// Read and cryptographically verify one reusable module blob through a [`PinnedGeneration`].
///
/// # Errors
///
/// Returns [`TransportReuseMissReason`] if the artifact is absent from the pinned manifest,
/// fails length/SHA-256 verification, fails to read, or contains forbidden `\0asm` magic bytes.
pub fn read_reusable_module_blob(
    pinned: &PinnedGeneration,
    artifact: &ModuleArtifactRecord,
    source_path: &str,
) -> Result<Vec<u8>, TransportReuseMissReason> {
    if !pinned.manifest().artifacts.contains(artifact) {
        return Err(TransportReuseMissReason::ArtifactNotInGeneration {
            source: source_path.to_owned(),
        });
    }
    let bytes = match pinned.read_artifact(artifact) {
        Ok(BlobReadOutcome::Hit(bytes)) => bytes,
        Ok(BlobReadOutcome::Miss(reason)) => {
            return Err(TransportReuseMissReason::BlobVerificationFailed {
                source: source_path.to_owned(),
                digest: artifact.payload_digest.clone(),
                reason,
            });
        }
        Err(error) => {
            return Err(TransportReuseMissReason::BlobReadError {
                source: source_path.to_owned(),
                detail: error.to_string(),
            });
        }
    };
    if bytes.starts_with(WASM_BINARY_MAGIC) {
        return Err(TransportReuseMissReason::ForbiddenPayload {
            source: source_path.to_owned(),
            detail: "payload starts with WebAssembly binary magic `\\0asm`".to_owned(),
        });
    }
    Ok(bytes)
}

/// Compute the deterministic streaming SHA-256 digest of a module's own serialized HIR fields
/// (with `analysis_stamp` zeroed and `provider_units` omitted).
///
/// # Errors
///
/// Returns a descriptive error string if wire hashing fails or produces an invalid digest.
#[cfg(feature = "hir-fhir")]
pub fn compute_own_unit_wire_digest(
    unit: &radix_module::driver::AnalyzedModule,
    content_hash: &str,
    relative_path: &str,
) -> Result<Sha256Hex, String> {
    let hex =
        radix_module::hir::serialize::own_module_wire_digest(unit, content_hash, relative_path)?;
    Sha256Hex::parse("transport_reuse.own_unit_digest", hex).map_err(|err| err.to_string())
}

/// Compute the deterministic streaming SHA-256 digest of the exact retained provider payload
/// closure for `view` under `omitted_top_level`.
///
/// `memo` caches per-provider-unit digests keyed by `Arc::as_ptr` within one package pass so
/// shared providers are converted and hashed at most once.
///
/// # Errors
///
/// Returns a descriptive error string if wire hashing fails or produces an invalid digest.
#[cfg(feature = "hir-fhir")]
pub fn compute_retained_provider_closure_digest(
    view: &radix_module::driver::ProviderUnitView,
    omitted_top_level: Option<&BTreeSet<String>>,
    memo: &mut BTreeMap<usize, String>,
) -> Result<Sha256Hex, String> {
    let hex =
        radix_module::hir::serialize::provider_closure_wire_digest(view, omitted_top_level, memo)?;
    Sha256Hex::parse("transport_reuse.retained_provider_closure_digest", hex)
        .map_err(|err| err.to_string())
}

#[cfg(test)]
#[path = "transport_reuse_test.rs"]
mod transport_reuse_test;
