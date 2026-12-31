//! Validated package document and preflight admission persistence for the v1 IR cache store.
//!
//! Binds exact serialized HIR-only package documents, `package.json` metadata, resolved package
//! links, complete on-disk input fingerprint, effective policy summary, and proven preflight
//! admission facts into one domain-separated [`PersistedPackageAdmissionRecord`] committed
//! atomically alongside every module blob through [`GenerationStore`] and [`BlobStore`].
//!
//! Publication is strictly fail-closed:
//! - Calls [`evaluate_publish_eligibility`] immediately before writing (rechecking live on-disk
//!   input inventory and effective policy to reject drift, warnings, errors, or untracked reads).
//! - Refuses incomplete [`PreflightAdmissionFacts`] (including missing HIR validation, target
//!   admission, collision checks, or rational checks when exact rationals are unsupported).
//! - Refuses non-HIR artifacts, non-`.fab` transport document names, and WebAssembly binary
//!   magic headers (`\0asm`) so final plugin outputs are never stored here.
//! - Stores zero credentials, environment secrets, or final plugin artifacts.
//! - Publishes every module blob and the serialized admission record blob before committing the
//!   [`GenerationManifest`], so any failure before the atomic `head.json` swap leaves any prior
//!   good generation completely untouched.
//!
//! Verification through [`load_validated_package`] reads solely through a [`PinnedGeneration`],
//! keeping every referenced blob protected by the reader's active pin lease.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use super::comptime_reads::ComptimeReadManifest;
use super::device_demand::{DEVICE_DEMAND_SCHEMA_VERSION, DeviceDemandSnapshot};
use super::diagnostic_replay::DiagnosticReplayRecord;
use super::frontend_skip::{FrontendSkipLibraryFacts, FrontendSkipModuleEvidence};
use super::template_deps::PackageTemplateDeps;
use super::transport_reuse::TransportReuseEvidence;
use super::{
    ArtifactTier, BlobMissReason, BlobPublishOutcome, BlobReadOutcome, CommitResult, DerivationKey,
    EffectivePolicyFingerprint, EntryMetadata, ExactPackageKey, GenerationId, GenerationManifest,
    GenerationStore, GenerationStoreError, InputCaptureContext, LogicalModuleId,
    ModuleArtifactRecord, POLICY_FINGERPRINT_SCHEMA_VERSION, PackageInputFingerprint,
    PackageInstanceId, PackageLinkKind, PackageLinkRecord, PackageRouteKind, PayloadDigest,
    PayloadEncoding, PinnedGeneration, ProviderCarriageMode, STORE_SCHEMA_VERSION, Sha256Hex,
    StoreContractError, TierPolicy, TierProfile, WASM_TARGET_NAME, WholePackageBuildOutcome,
    WholePackageMissReason, WholePackagePublishEligibility, WholePackageReuseRequest,
    evaluate_publish_eligibility_with_replay, hash_len_prefixed_str, validate_non_empty_field,
    validate_normalized_source_path,
};

/// Schema version of [`PersistedPackageAdmissionRecord`].
pub const PACKAGE_RECORD_SCHEMA_VERSION: u32 = 1;

/// Transport `package.json` envelope version matching the emitter package contract.
pub const PACKAGE_JSON_VERSION: u32 = 1;

/// Reserved source path inside the synthetic metadata package instance for the admission record.
pub const ADMISSION_RECORD_SOURCE_PATH: &str = "package-admission-record.json";

/// Display name tag identifying the dedicated admission-record artifact in a [`GenerationManifest`].
pub const ADMISSION_RECORD_DISPLAY_NAME: &str = "__faber_package_admission_record_v1__";

/// Reserved source path inside the synthetic metadata package instance for diagnostic replay facts.
pub const DIAGNOSTIC_REPLAY_SOURCE_PATH: &str = "diagnostic-replay-record.json";

/// Display name tag identifying the dedicated diagnostic replay artifact in a [`GenerationManifest`].
pub const DIAGNOSTIC_REPLAY_DISPLAY_NAME: &str = "__faber_diagnostic_replay_record_v1__";

/// Reserved source path inside the synthetic metadata package instance for template dependency facts.
pub const TEMPLATE_DEPS_SOURCE_PATH: &str = "template-deps-record.json";

/// Display name tag identifying the dedicated template dependency artifact in a [`GenerationManifest`].
pub const TEMPLATE_DEPS_DISPLAY_NAME: &str = "__faber_template_deps_record_v1__";

/// Reserved source path inside the synthetic metadata package instance for device demand snapshots.
pub const DEVICE_DEMAND_SOURCE_PATH: &str = "device-demand-record.json";

/// Display name tag identifying the dedicated device demand snapshot artifact in a [`GenerationManifest`].
pub const DEVICE_DEMAND_DISPLAY_NAME: &str = "__faber_device_demand_record_v1__";

const ADMISSION_RECORD_SOURCE_ID_PREFIX: &str = "faber-ir-cache-meta:admission-record:";
const DIAGNOSTIC_REPLAY_SOURCE_ID_PREFIX: &str = "faber-ir-cache-meta:diagnostic-replay:";
const TEMPLATE_DEPS_SOURCE_ID_PREFIX: &str = "faber-ir-cache-meta:template-deps:";
const DEVICE_DEMAND_SOURCE_ID_PREFIX: &str = "faber-ir-cache-meta:device-demand:";
const PACKAGE_RECORD_DIGEST_DOMAIN_V1: &[u8] = b"faber.ir-cache.package-admission-record.v1\0";
const PACKAGE_DOCUMENT_EXTENSION: &str = ".fab";
const WASM_BINARY_MAGIC: &[u8] = b"\0asm";

/// External provider coordinate recorded in `package.json` for a module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedProviderBinding {
    /// Import binding spelling inside the host module.
    pub binding: String,
    /// Whether this import is selective.
    pub selective: bool,
    /// External provider package name.
    pub provider: String,
    /// Provider module path segments.
    pub module: Vec<String>,
    /// Import visibility (`"public"` or `"private"`).
    pub visibility: String,
}

impl PersistedProviderBinding {
    /// Validate provider coordinate fields against the `package.json` v1 contract.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidIdentity`] if any required field is empty, contains
    /// NUL bytes, or uses an invalid visibility label.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        validate_non_empty_field("package_record.provider.binding", &self.binding)?;
        validate_non_empty_field("package_record.provider.provider", &self.provider)?;
        if self.module.is_empty() {
            return Err(StoreContractError::InvalidIdentity {
                field: "package_record.provider.module",
                detail: "must contain at least one module segment".to_owned(),
            });
        }
        for segment in &self.module {
            validate_non_empty_field("package_record.provider.module.segment", segment)?;
        }
        if !matches!(self.visibility.as_str(), "public" | "private") {
            return Err(StoreContractError::InvalidIdentity {
                field: "package_record.provider.visibility",
                detail: format!(
                    "expected `public` or `private`, found `{}`",
                    self.visibility
                ),
            });
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.binding);
        hasher.update(&[u8::from(self.selective)]);
        hash_len_prefixed_str(hasher, &self.provider);
        hasher.update(&(self.module.len() as u64).to_be_bytes());
        for segment in &self.module {
            hash_len_prefixed_str(hasher, segment);
        }
        hash_len_prefixed_str(hasher, &self.visibility);
    }
}

/// One persisted package module mapping resolved source identity to its transport document and
/// pinned [`ModuleArtifactRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedModuleEntry {
    /// Normalized resolved package-relative source path.
    pub source: String,
    /// Module identity path segments recorded in `package.json`.
    pub segments: Vec<String>,
    /// Flat transport document filename inside the private transport directory.
    pub document: String,
    /// Exact persisted payload digest, byte length, and wire encoding.
    pub payload_digest: PayloadDigest,
    /// Module artifact template stored in the [`GenerationManifest`].
    ///
    /// `metadata_digest` is always `None` here to avoid a digest cycle; the manifest copy attaches
    /// `Some(record.record_digest)` when committed.
    pub artifact: ModuleArtifactRecord,
    /// External provider coordinates recorded for this module in `package.json`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub providers: Vec<PersistedProviderBinding>,
    /// Optional per-module transport reuse evidence binding encoding, tier, widening,
    /// omission set, resolved edges, own wire digest, and retained provider closure (`#338`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport_reuse: Option<TransportReuseEvidence>,
    /// Optional per-module frontend-skip evidence binding declaration summary, semantic digest,
    /// import contract, route facts, and source digest (`#339`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontend_skip: Option<FrontendSkipModuleEvidence>,
    /// Optional per-module linked compile-time read manifest and republished folded facts (`#345`, `#601`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comptime_reads: Option<ComptimeReadManifest>,
}

impl PersistedModuleEntry {
    /// Validate path safety, document naming, HIR-only artifact invariants, and provider metadata.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field violates package persistence invariants.
    pub fn validate(&self, owner: &PackageInstanceId) -> Result<(), StoreContractError> {
        validate_normalized_source_path("package_record.module.source", &self.source)?;
        // Root entry modules carry an empty segment vector (`[]`) in `ModuleId`; uniqueness
        // across modules is enforced by `PackageManifestMetadata::validate`.
        for segment in &self.segments {
            validate_non_empty_field("package_record.module.segments.segment", segment)?;
        }
        validate_flat_document_name(&self.document)?;
        self.payload_digest
            .validate("package_record.module.payload_digest.sha256")?;
        self.artifact.validate()?;
        if &self.artifact.module.package != owner {
            return Err(StoreContractError::PackageInstanceMismatch {
                expected: owner.clone(),
                found: self.artifact.module.package.clone(),
                context: "package_record.module.artifact",
            });
        }
        if self.artifact.module.source_path != self.source {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "module entry source `{}` does not match artifact source_path `{}`",
                    self.source, self.artifact.module.source_path
                ),
            });
        }
        if self.artifact.tier != ArtifactTier::Hir {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "module `{}` artifact tier must be `hir`, found `{}`",
                    self.source,
                    self.artifact.tier.as_str()
                ),
            });
        }
        if self.artifact.payload_digest != self.payload_digest {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "module `{}` payload_digest disagrees with artifact.payload_digest",
                    self.source
                ),
            });
        }
        if self.artifact.metadata_digest.is_some() {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "module `{}` persisted entry artifact.metadata_digest must be omitted",
                    self.source
                ),
            });
        }
        for provider in &self.providers {
            provider.validate()?;
        }
        if let Some(evidence) = &self.transport_reuse {
            evidence.validate()?;
        }
        if let Some(skip) = &self.frontend_skip {
            skip.validate()?;
        }
        if let Some(comptime) = &self.comptime_reads {
            comptime.validate()?;
            if &comptime.module.package != owner {
                return Err(StoreContractError::PackageInstanceMismatch {
                    expected: owner.clone(),
                    found: comptime.module.package.clone(),
                    context: "package_record.module.comptime_reads",
                });
            }
            if comptime.module.source_path != self.source {
                return Err(StoreContractError::InvalidManifest {
                    detail: format!(
                        "module `{}` comptime_reads source_path `{}` does not match module source",
                        self.source, comptime.module.source_path
                    ),
                });
            }
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.source);
        hasher.update(&(self.segments.len() as u64).to_be_bytes());
        for segment in &self.segments {
            hash_len_prefixed_str(hasher, segment);
        }
        hash_len_prefixed_str(hasher, &self.document);
        hash_payload_digest(hasher, &self.payload_digest);
        hash_artifact_record(hasher, &self.artifact);
        hasher.update(&(self.providers.len() as u64).to_be_bytes());
        for provider in &self.providers {
            provider.hash_into(hasher);
        }
        if let Some(evidence) = &self.transport_reuse {
            hasher.update(&[1]);
            evidence.hash_into(hasher);
        }
        if let Some(skip) = &self.frontend_skip {
            hasher.update(&[2]);
            skip.hash_into(hasher);
        }
        if let Some(comptime) = &self.comptime_reads {
            hasher.update(&[3]);
            hash_len_prefixed_str(hasher, comptime.manifest_digest.as_str());
        }
    }
}

/// Exact `package.json` metadata and resolved package edges persisted for a validated generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageManifestMetadata {
    /// Transport `package.json` version (must equal [`PACKAGE_JSON_VERSION`]).
    pub package_json_version: u32,
    /// Declared package name.
    pub package_name: String,
    /// Optional declared package kind (for example `"bin"` or `"lib"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package_kind: Option<String>,
    /// Original `faber.toml` text for manifest-backed packages, or `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_toml: Option<String>,
    /// Selected entry module's package-relative source path, or `None` for entryless libraries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<String>,
    /// Canonical target name (v1 requires `"wasm"`).
    pub target: String,
    /// Driver route kind (`Build` or `Emit`).
    pub route: PackageRouteKind,
    /// Ordered module entries, strictly sorted by `source`.
    pub modules: Vec<PersistedModuleEntry>,
    /// Resolved package links, strictly sorted by `(from_module, binding)`.
    pub links: Vec<PackageLinkRecord>,
}

impl PackageManifestMetadata {
    /// Validate package metadata, strict ordering, uniqueness, entry membership, and links.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any metadata or ordering invariant fails.
    pub fn validate(&self, owner: &PackageInstanceId) -> Result<(), StoreContractError> {
        if self.package_json_version != PACKAGE_JSON_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.package_json_version,
                expected: PACKAGE_JSON_VERSION,
            });
        }
        validate_non_empty_field("package_record.manifest.package_name", &self.package_name)?;
        if let Some(kind) = &self.package_kind {
            validate_non_empty_field("package_record.manifest.package_kind", kind)?;
        }
        if let Some(toml_text) = &self.manifest_toml
            && toml_text.contains('\0')
        {
            return Err(StoreContractError::InvalidIdentity {
                field: "package_record.manifest.manifest_toml",
                detail: "must not contain NUL bytes".to_owned(),
            });
        }
        validate_non_empty_field("package_record.manifest.target", &self.target)?;
        if self.modules.is_empty() {
            return Err(StoreContractError::InvalidManifest {
                detail: "package admission record must contain at least one module".to_owned(),
            });
        }

        let mut sources = BTreeSet::new();
        let mut documents = BTreeSet::new();
        let mut segments_set = BTreeSet::new();
        for entry in &self.modules {
            entry.validate(owner)?;
            if !sources.insert(entry.source.as_str()) {
                return Err(StoreContractError::InvalidManifest {
                    detail: format!("duplicate module source `{}`", entry.source),
                });
            }
            if !documents.insert(entry.document.as_str()) {
                return Err(StoreContractError::InvalidManifest {
                    detail: format!("duplicate transport document `{}`", entry.document),
                });
            }
            if !segments_set.insert(&entry.segments) {
                return Err(StoreContractError::InvalidManifest {
                    detail: format!("duplicate module identity segments for `{}`", entry.source),
                });
            }
        }
        for pair in self.modules.windows(2) {
            if pair[0].source.cmp(&pair[1].source) != Ordering::Less {
                return Err(StoreContractError::UnsortedArtifacts);
            }
        }
        if let Some(entry_source) = &self.entry {
            validate_normalized_source_path("package_record.manifest.entry", entry_source)?;
            if !sources.contains(entry_source.as_str()) {
                return Err(StoreContractError::InvalidManifest {
                    detail: format!("entry module `{entry_source}` is not present in modules"),
                });
            }
        }

        for link in &self.links {
            link.validate()?;
            if &link.from_module.package != owner {
                return Err(StoreContractError::PackageInstanceMismatch {
                    expected: owner.clone(),
                    found: link.from_module.package.clone(),
                    context: "package_record.manifest.links.from_module",
                });
            }
            if !sources.contains(link.from_module.source_path.as_str()) {
                return Err(StoreContractError::InvalidLink {
                    detail: format!(
                        "link origin `{}` is not present in modules",
                        link.from_module.source_path
                    ),
                });
            }
            if link.kind == PackageLinkKind::Local
                && !sources.contains(link.target_module.source_path.as_str())
            {
                return Err(StoreContractError::InvalidLink {
                    detail: format!(
                        "local link target `{}` is not present in modules",
                        link.target_module.source_path
                    ),
                });
            }
        }
        for pair in self.links.windows(2) {
            match pair[0].sort_key().cmp(&pair[1].sort_key()) {
                Ordering::Less => {}
                Ordering::Equal => {
                    return Err(StoreContractError::DuplicateLink {
                        from_module: pair[0].from_module.clone(),
                        binding: pair[0].binding.clone(),
                    });
                }
                Ordering::Greater => return Err(StoreContractError::UnsortedLinks),
            }
        }
        Ok(())
    }

    /// Reconstruct the canonical `package.json` version 1 JSON text for this package metadata.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if validation or JSON serialization fails.
    pub fn render_package_json(&self) -> Result<String, StoreContractError> {
        let mut local_imports_by_source: BTreeMap<&str, Vec<serde_json::Value>> = BTreeMap::new();
        for link in &self.links {
            if link.kind == PackageLinkKind::Local {
                local_imports_by_source
                    .entry(link.from_module.source_path.as_str())
                    .or_default()
                    .push(serde_json::json!({
                        "binding": link.binding,
                        "source": link.target_module.source_path,
                    }));
            }
        }

        let modules: Vec<serde_json::Value> = self
            .modules
            .iter()
            .map(|module| {
                let imports = local_imports_by_source
                    .remove(module.source.as_str())
                    .unwrap_or_default();
                let providers: Vec<serde_json::Value> = module
                    .providers
                    .iter()
                    .map(|provider| {
                        serde_json::json!({
                            "binding": provider.binding,
                            "selective": provider.selective,
                            "provider": provider.provider,
                            "module": provider.module,
                            "visibility": provider.visibility,
                        })
                    })
                    .collect();
                serde_json::json!({
                    "source": module.source,
                    "segments": module.segments,
                    "document": module.document,
                    "imports": imports,
                    "providers": providers,
                })
            })
            .collect();

        let metadata = serde_json::json!({
            "version": self.package_json_version,
            "manifest": self.manifest_toml,
            "entry": self.entry,
            "modules": modules,
            "device": serde_json::Value::Null,
        });
        serde_json::to_string(&metadata).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&self.package_json_version.to_be_bytes());
        hash_len_prefixed_str(hasher, &self.package_name);
        hash_optional_str(hasher, self.package_kind.as_deref());
        hash_optional_str(hasher, self.manifest_toml.as_deref());
        hash_optional_str(hasher, self.entry.as_deref());
        hash_len_prefixed_str(hasher, &self.target);
        hasher.update(&[route_tag_byte(self.route)]);
        hasher.update(&(self.modules.len() as u64).to_be_bytes());
        for module in &self.modules {
            module.hash_into(hasher);
        }
        hasher.update(&(self.links.len() as u64).to_be_bytes());
        for link in &self.links {
            hash_link_record(hasher, link);
        }
    }
}

/// Summary of the effective policy fingerprint bound to a persisted package admission record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedPolicySummary {
    /// Schema version of the source [`EffectivePolicyFingerprint`].
    pub schema_version: u32,
    /// Validated SHA-256 digest of the effective policy fingerprint.
    pub digest: Sha256Hex,
    /// Active Faber language edition name.
    pub edition: String,
    /// Exact tier profile used to materialize every persisted module document.
    pub tier_profile: TierProfile,
    /// Negotiated plugin compatibility discriminator, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin_compatibility: Option<String>,
}

impl PersistedPolicySummary {
    /// Validate schema version, digest, edition, and HIR tier profile invariants.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field is invalid.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != POLICY_FINGERPRINT_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: POLICY_FINGERPRINT_SCHEMA_VERSION,
            });
        }
        self.digest.validate("package_record.policy.digest")?;
        validate_non_empty_field("package_record.policy.edition", &self.edition)?;
        self.tier_profile.validate()?;
        if self.tier_profile.tier() != ArtifactTier::Hir {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "policy tier_profile must be `hir`, found `{}`",
                    self.tier_profile.tier().as_str()
                ),
            });
        }
        if let Some(compat) = &self.plugin_compatibility {
            validate_non_empty_field("package_record.policy.plugin_compatibility", compat)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&self.schema_version.to_be_bytes());
        hash_len_prefixed_str(hasher, self.digest.as_str());
        hash_len_prefixed_str(hasher, &self.edition);
        self.tier_profile.hash_into(hasher);
        hash_optional_str(hasher, self.plugin_compatibility.as_deref());
    }
}

/// Admission checks proven during cold package preparation.
#[allow(clippy::struct_excessive_bools)] // WHY: each boolean records an independent admission gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreflightAdmissionFacts {
    /// Whether preparation produced zero warnings.
    pub warning_free: bool,
    /// Total error diagnostics produced during preparation.
    pub error_count: u64,
    /// Total warning diagnostics produced during preparation.
    pub warning_count: u64,
    /// Whether HIR encoding and validation succeeded for every module.
    pub hir_validated: bool,
    /// Whether exact-rational rejection checks completed for this build/emit.
    pub rational_checked: bool,
    /// Whether the negotiated target plugin declared exact-rational support.
    pub rational_supported: bool,
    /// Whether target-specific admission checks passed.
    pub target_admission_passed: bool,
    /// Whether output collision checks passed.
    pub output_collision_checked: bool,
    /// Exact persisted payload digest of every emitted module, keyed by normalized `source`.
    pub emitted_module_digests: BTreeMap<String, PayloadDigest>,
}

impl PreflightAdmissionFacts {
    /// Check structural validity of admission fields and emitted module digest entries.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any source key or digest is invalid.
    pub fn validate_structure(&self) -> Result<(), StoreContractError> {
        for (source, digest) in &self.emitted_module_digests {
            validate_normalized_source_path("package_record.admission.emitted_source", source)?;
            digest.validate("package_record.admission.emitted_digest.sha256")?;
        }
        Ok(())
    }

    /// Collect every reason these admission facts are incomplete for publication or reuse.
    #[must_use]
    pub fn incomplete_reasons(&self) -> Vec<String> {
        self.incomplete_reasons_with_replay(false)
    }

    /// Collect every reason these admission facts are incomplete, allowing warning-bearing
    /// counts only when `has_verified_replay` is `true`.
    #[must_use]
    pub fn incomplete_reasons_with_replay(&self, has_verified_replay: bool) -> Vec<String> {
        let mut reasons = Vec::new();
        if self.error_count > 0 {
            reasons.push(format!(
                "preparation reported {} error(s)",
                self.error_count
            ));
        }
        if self.warning_count > 0 && !has_verified_replay {
            reasons.push(format!(
                "preparation reported {} warning(s)",
                self.warning_count
            ));
        }
        if !self.warning_free && !has_verified_replay {
            reasons.push("warning_free is false".to_owned());
        }
        if self.warning_free && self.warning_count > 0 {
            reasons.push("warning_free contradicts non-zero warning_count".to_owned());
        }
        if has_verified_replay && !self.warning_free && self.warning_count == 0 {
            reasons.push("warning_free is false with zero warning_count".to_owned());
        }
        if !self.hir_validated {
            reasons.push("hir_validated is false".to_owned());
        }
        if !self.rational_supported && !self.rational_checked {
            reasons.push("rational_checked is false while rational_supported is false".to_owned());
        }
        if !self.target_admission_passed {
            reasons.push("target_admission_passed is false".to_owned());
        }
        if !self.output_collision_checked {
            reasons.push("output_collision_checked is false".to_owned());
        }
        if self.emitted_module_digests.is_empty() {
            reasons.push("emitted_module_digests is empty".to_owned());
        }
        reasons
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&[
            u8::from(self.warning_free),
            u8::from(self.hir_validated),
            u8::from(self.rational_checked),
            u8::from(self.rational_supported),
            u8::from(self.target_admission_passed),
            u8::from(self.output_collision_checked),
        ]);
        hasher.update(&self.error_count.to_be_bytes());
        hasher.update(&self.warning_count.to_be_bytes());
        hasher.update(&(self.emitted_module_digests.len() as u64).to_be_bytes());
        for (source, digest) in &self.emitted_module_digests {
            hash_len_prefixed_str(hasher, source);
            hash_payload_digest(hasher, digest);
        }
    }
}

/// Versioned, integrity-bound package admission record persisted alongside module document blobs.
///
/// This record never stores credentials, environment secrets, or final plugin output (`.wasm`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedPackageAdmissionRecord {
    /// Schema version ([`PACKAGE_RECORD_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Exact whole-package derivation key binding inputs, policy, route, target, and capabilities.
    pub exact_key: ExactPackageKey,
    /// Complete resolved on-disk input fingerprint captured before preparation.
    pub input_fingerprint: PackageInputFingerprint,
    /// Effective policy digest and capability/schema summary.
    pub policy: PersistedPolicySummary,
    /// Exact `package.json` metadata, module entries, and resolved package links.
    pub manifest_metadata: PackageManifestMetadata,
    /// Proven preflight admission facts and per-module payload digests.
    pub admission: PreflightAdmissionFacts,
    /// Optional persisted library route facts and declaration summaries for frontend skipping (`#339`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontend_skip_library_facts: Option<FrontendSkipLibraryFacts>,
    /// Optional content-addressed digest of a persisted [`DiagnosticReplayRecord`] (`#348`, `#600`)
    /// admitting warning-bearing package hits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_replay_digest: Option<PayloadDigest>,
    /// Optional content-addressed digest of a persisted [`PackageTemplateDeps`] (`#346`, `#602`)
    /// binding imported template bodies, transitive helpers, field walks, and default expressions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_deps_digest: Option<PayloadDigest>,
    /// Optional content-addressed digest of a persisted [`DeviceDemandSnapshot`] (`#347`, `#603`)
    /// binding caller-driven device demand edges, reverse dependencies, and policy profile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_demand_digest: Option<PayloadDigest>,
    /// Domain-separated SHA-256 digest binding all fields above.
    pub record_digest: Sha256Hex,
}

impl PersistedPackageAdmissionRecord {
    /// Construct a validated [`PersistedPackageAdmissionRecord`] with a computed `record_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field fails validation.
    pub fn build(
        exact_key: ExactPackageKey,
        input_fingerprint: PackageInputFingerprint,
        policy: PersistedPolicySummary,
        manifest_metadata: PackageManifestMetadata,
        admission: PreflightAdmissionFacts,
    ) -> Result<Self, StoreContractError> {
        Self::build_with_optional_metadata(
            exact_key,
            input_fingerprint,
            policy,
            manifest_metadata,
            admission,
            None,
            None,
        )
    }

    /// Construct a validated [`PersistedPackageAdmissionRecord`] binding optional library route
    /// facts and declaration summaries for frontend skipping (`#339`).
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field fails validation.
    pub fn build_with_frontend_skip_library_facts(
        exact_key: ExactPackageKey,
        input_fingerprint: PackageInputFingerprint,
        policy: PersistedPolicySummary,
        manifest_metadata: PackageManifestMetadata,
        admission: PreflightAdmissionFacts,
        frontend_skip_library_facts: Option<FrontendSkipLibraryFacts>,
    ) -> Result<Self, StoreContractError> {
        Self::build_with_optional_metadata(
            exact_key,
            input_fingerprint,
            policy,
            manifest_metadata,
            admission,
            frontend_skip_library_facts,
            None,
        )
    }

    /// Construct a validated [`PersistedPackageAdmissionRecord`] binding optional frontend-skip
    /// library facts and an optional diagnostic replay blob digest (`#339`, `#348`, `#600`).
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field fails validation.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_optional_metadata(
        exact_key: ExactPackageKey,
        input_fingerprint: PackageInputFingerprint,
        policy: PersistedPolicySummary,
        manifest_metadata: PackageManifestMetadata,
        admission: PreflightAdmissionFacts,
        frontend_skip_library_facts: Option<FrontendSkipLibraryFacts>,
        diagnostic_replay_digest: Option<PayloadDigest>,
    ) -> Result<Self, StoreContractError> {
        Self::build_with_all_metadata(
            exact_key,
            input_fingerprint,
            policy,
            manifest_metadata,
            admission,
            frontend_skip_library_facts,
            diagnostic_replay_digest,
            None,
        )
    }

    /// Construct a validated [`PersistedPackageAdmissionRecord`] binding optional frontend-skip
    /// library facts, diagnostic replay blob digest, and template dependency blob digest
    /// (`#339`, `#346`, `#348`, `#600`, `#602`).
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field fails validation.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_all_metadata(
        exact_key: ExactPackageKey,
        input_fingerprint: PackageInputFingerprint,
        policy: PersistedPolicySummary,
        manifest_metadata: PackageManifestMetadata,
        admission: PreflightAdmissionFacts,
        frontend_skip_library_facts: Option<FrontendSkipLibraryFacts>,
        diagnostic_replay_digest: Option<PayloadDigest>,
        template_deps_digest: Option<PayloadDigest>,
    ) -> Result<Self, StoreContractError> {
        Self::build_with_all_optional_metadata(
            exact_key,
            input_fingerprint,
            policy,
            manifest_metadata,
            admission,
            frontend_skip_library_facts,
            diagnostic_replay_digest,
            template_deps_digest,
            None,
        )
    }

    /// Construct a validated [`PersistedPackageAdmissionRecord`] binding optional frontend-skip
    /// library facts, diagnostic replay blob digest, template dependency blob digest, and device
    /// demand snapshot blob digest (`#339`, `#346`, `#347`, `#348`, `#600`, `#602`, `#603`).
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field fails validation.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_all_optional_metadata(
        exact_key: ExactPackageKey,
        input_fingerprint: PackageInputFingerprint,
        policy: PersistedPolicySummary,
        manifest_metadata: PackageManifestMetadata,
        admission: PreflightAdmissionFacts,
        frontend_skip_library_facts: Option<FrontendSkipLibraryFacts>,
        diagnostic_replay_digest: Option<PayloadDigest>,
        template_deps_digest: Option<PayloadDigest>,
        device_demand_digest: Option<PayloadDigest>,
    ) -> Result<Self, StoreContractError> {
        let record_digest = compute_record_digest(
            PACKAGE_RECORD_SCHEMA_VERSION,
            &exact_key,
            &input_fingerprint,
            &policy,
            &manifest_metadata,
            &admission,
            frontend_skip_library_facts.as_ref(),
            diagnostic_replay_digest.as_ref(),
            template_deps_digest.as_ref(),
            device_demand_digest.as_ref(),
        );
        let record = Self {
            schema_version: PACKAGE_RECORD_SCHEMA_VERSION,
            exact_key,
            input_fingerprint,
            policy,
            manifest_metadata,
            admission,
            frontend_skip_library_facts,
            diagnostic_replay_digest,
            template_deps_digest,
            device_demand_digest,
            record_digest,
        };
        record.validate()?;
        Ok(record)
    }

    /// Recompute the domain-separated integrity digest over this record's bound fields.
    #[must_use]
    pub fn compute_record_digest(&self) -> Sha256Hex {
        compute_record_digest(
            self.schema_version,
            &self.exact_key,
            &self.input_fingerprint,
            &self.policy,
            &self.manifest_metadata,
            &self.admission,
            self.frontend_skip_library_facts.as_ref(),
            self.diagnostic_replay_digest.as_ref(),
            self.template_deps_digest.as_ref(),
            self.device_demand_digest.as_ref(),
        )
    }

    /// Verify that [`Self::record_digest`] matches the recomputed domain-separated digest.
    ///
    /// # Errors
    ///
    /// Returns [`PackageRecordMissReason::RecordDigestMismatch`] on tampering or corruption.
    pub fn verify_record_digest(&self) -> Result<(), PackageRecordMissReason> {
        let expected = self.compute_record_digest();
        if self.record_digest != expected {
            return Err(PackageRecordMissReason::RecordDigestMismatch {
                expected,
                found: self.record_digest.clone(),
            });
        }
        Ok(())
    }

    /// Validate schema version, nested contracts, metadata, and digest formats.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] for the first violated contract invariant.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != PACKAGE_RECORD_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: PACKAGE_RECORD_SCHEMA_VERSION,
            });
        }
        self.record_digest
            .validate("package_record.record_digest")?;
        self.exact_key.package.validate()?;
        self.exact_key
            .capabilities_digest
            .validate("package_record.exact_key.capabilities_digest")?;
        self.exact_key
            .input_digest
            .validate("package_record.exact_key.input_digest")?;
        self.exact_key
            .policy_digest
            .validate("package_record.exact_key.policy_digest")?;
        self.exact_key
            .derivation_digest
            .validate("package_record.exact_key.derivation_digest")?;
        self.input_fingerprint
            .validate()
            .map_err(|error| StoreContractError::InvalidManifest {
                detail: error.to_string(),
            })?;
        self.policy.validate()?;
        self.manifest_metadata.validate(&self.exact_key.package)?;
        self.admission.validate_structure()?;
        if let Some(lib_facts) = &self.frontend_skip_library_facts {
            lib_facts.validate()?;
        }
        if let Some(replay_digest) = &self.diagnostic_replay_digest {
            replay_digest.validate("package_record.diagnostic_replay_digest.sha256")?;
        }
        if let Some(template_deps_digest) = &self.template_deps_digest {
            template_deps_digest.validate("package_record.template_deps_digest.sha256")?;
        }
        if let Some(device_demand_digest) = &self.device_demand_digest {
            device_demand_digest.validate("package_record.device_demand_digest.sha256")?;
        }
        Ok(())
    }

    /// Serialize this record to deterministic canonical JSON after validating invariants.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if validation or serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, StoreContractError> {
        self.validate()?;
        serde_json::to_string(self).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    /// Deserialize and validate a canonical JSON [`PersistedPackageAdmissionRecord`].
    ///
    /// Schema version is checked before full struct decoding so older or future versions always
    /// report [`StoreContractError::UnsupportedSchemaVersion`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] on missing/invalid/unsupported schema version, malformed
    /// JSON, unknown fields, or failed validation.
    pub fn from_canonical_json(input: &str) -> Result<Self, StoreContractError> {
        let value = parse_versioned_record_object(input, PACKAGE_RECORD_SCHEMA_VERSION)?;
        let record: Self =
            serde_json::from_value(value).map_err(|error| StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })?;
        record.validate()?;
        Ok(record)
    }
}

/// One validated module document prepared for publication into the IR cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedModuleDocument {
    /// Normalized resolved package-relative source path.
    pub source_path: String,
    /// Module identity path segments recorded in `package.json`.
    pub segments: Vec<String>,
    /// Flat transport document name (for example `"module-0.fab"`).
    pub document_name: String,
    /// Exact serialized HIR-only document bytes.
    pub bytes: Vec<u8>,
    /// Wire encoding tag for `bytes`.
    pub encoding: PayloadEncoding,
    /// Tier profile used to materialize `bytes`.
    pub profile: TierProfile,
    /// External provider coordinates recorded for this module in `package.json`.
    pub providers: Vec<PersistedProviderBinding>,
    /// Optional per-module transport reuse evidence captured during preparation (`#338`).
    pub transport_reuse: Option<TransportReuseEvidence>,
    /// Optional per-module frontend-skip evidence captured during preparation (`#339`).
    pub frontend_skip: Option<FrontendSkipModuleEvidence>,
    /// Optional per-module linked compile-time read manifest captured during preparation (`#345`, `#601`).
    pub comptime_reads: Option<ComptimeReadManifest>,
}

/// Complete validated package preparation payload handed to [`publish_validated_package`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedPackagePublishInput {
    /// Declared package name.
    pub package_name: String,
    /// Optional declared package kind (for example `"bin"` or `"lib"`).
    pub package_kind: Option<String>,
    /// Original `faber.toml` text for manifest-backed packages, or `None`.
    pub manifest_toml: Option<String>,
    /// Selected entry module's package-relative source path, or `None` for entryless libraries.
    pub entry: Option<String>,
    /// Validated per-module documents.
    pub modules: Vec<ValidatedModuleDocument>,
    /// Resolved package links.
    pub links: Vec<PackageLinkRecord>,
    /// Proven preflight admission facts.
    pub admission: PreflightAdmissionFacts,
    /// Optional persisted library route facts and declaration summaries (`#339`).
    pub frontend_skip_library_facts: Option<FrontendSkipLibraryFacts>,
}

/// Content-addressed blob publication counts for module documents.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlobPublishStats {
    /// Blobs newly staged and published.
    pub published: usize,
    /// Identical verified blobs reused without rewriting.
    pub already_present: usize,
    /// Corrupt existing regular blob files replaced atomically.
    pub replaced_corrupt: usize,
}

impl BlobPublishStats {
    fn record(&mut self, outcome: &BlobPublishOutcome) {
        match outcome {
            BlobPublishOutcome::Published { .. } => self.published += 1,
            BlobPublishOutcome::AlreadyPresent { .. } => self.already_present += 1,
            BlobPublishOutcome::ReplacedCorrupt { .. } => self.replaced_corrupt += 1,
        }
    }
}

/// Outcome returned by [`publish_validated_package`] after atomic generation commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishPackageResult {
    /// Atomic generation commit result.
    pub commit: CommitResult,
    /// Domain-separated digest of the persisted [`PersistedPackageAdmissionRecord`].
    pub record_digest: Sha256Hex,
    /// Content-addressed digest of the serialized admission record blob.
    pub admission_blob_digest: PayloadDigest,
    /// Per-module blob publication/deduplication counts.
    pub module_blob_stats: BlobPublishStats,
    /// Publication outcome for the serialized admission record blob itself.
    pub admission_blob_outcome: BlobPublishOutcome,
}

/// Verified package record and module bytes loaded from a [`PinnedGeneration`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedPackageRecord {
    /// Pinned generation identifier.
    pub generation_id: GenerationId,
    /// Head sequence number observed when the generation was pinned.
    pub sequence: u64,
    /// Verified admission and package metadata record.
    pub admission_record: PersistedPackageAdmissionRecord,
    /// Content-addressed digest of the serialized admission record blob.
    pub admission_record_digest: PayloadDigest,
    /// Verified module document bytes keyed by normalized package-relative `source`.
    pub module_blobs: BTreeMap<String, Vec<u8>>,
}

impl LoadedPackageRecord {
    /// Borrow verified document bytes by normalized package-relative source path.
    #[must_use]
    pub fn module_bytes(&self, source: &str) -> Option<&[u8]> {
        self.module_blobs.get(source).map(Vec::as_slice)
    }

    /// Borrow verified document bytes by flat transport document name (for example `"module-0.fab"`).
    #[must_use]
    pub fn document_bytes(&self, document_name: &str) -> Option<&[u8]> {
        self.admission_record
            .manifest_metadata
            .modules
            .iter()
            .find(|entry| entry.document == document_name)
            .and_then(|entry| self.module_bytes(&entry.source))
    }

    /// Reconstruct the canonical `package.json` version 1 text for this loaded package.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if serialization fails.
    pub fn render_package_json(&self) -> Result<String, StoreContractError> {
        self.admission_record
            .manifest_metadata
            .render_package_json()
    }
}

/// Errors returned when [`publish_validated_package`] refuses or fails to persist a package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PublishPackageError {
    /// [`evaluate_publish_eligibility`] refused publication (drift, warnings, errors, policy, etc.).
    EligibilityRefused(Vec<WholePackageMissReason>),
    /// [`PreflightAdmissionFacts`] were incomplete or disagreed with the request/outcome.
    IncompleteAdmission {
        /// Deterministic list of missing or contradictory admission checks.
        reasons: Vec<String>,
    },
    /// Package metadata, module entries, profiles, or links failed validation.
    InvalidPackageMetadata {
        /// Human-readable validation failure reason.
        detail: String,
    },
    /// Document name or payload bytes looked like forbidden final plugin output (for example `.wasm`).
    ForbiddenPayload {
        /// Offending module source path.
        source: String,
        /// Explanation of why the payload was refused.
        detail: String,
    },
    /// Admission record `emitted_module_digests` did not match the supplied document bytes.
    ModuleDigestMismatch {
        /// Offending module source path.
        source: String,
        /// Digest claimed in [`PreflightAdmissionFacts`].
        expected: PayloadDigest,
        /// Digest computed from the actual module bytes.
        actual: PayloadDigest,
    },
    /// Underlying store contract error.
    Contract(StoreContractError),
    /// Underlying [`GenerationStore`] or [`BlobStore`] error.
    GenerationStore(GenerationStoreError),
}

impl From<StoreContractError> for PublishPackageError {
    fn from(error: StoreContractError) -> Self {
        Self::Contract(error)
    }
}

impl From<GenerationStoreError> for PublishPackageError {
    fn from(error: GenerationStoreError) -> Self {
        Self::GenerationStore(error)
    }
}

impl fmt::Display for PublishPackageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EligibilityRefused(reasons) => write!(
                f,
                "package cache publication refused ({} reason(s))",
                reasons.len()
            ),
            Self::IncompleteAdmission { reasons } => write!(
                f,
                "package cache admission facts incomplete: {}",
                reasons.join("; ")
            ),
            Self::InvalidPackageMetadata { detail } => {
                write!(f, "invalid package cache metadata: {detail}")
            }
            Self::ForbiddenPayload { source, detail } => {
                write!(f, "refused forbidden payload for `{source}`: {detail}")
            }
            Self::ModuleDigestMismatch {
                source,
                expected,
                actual,
            } => write!(
                f,
                "module `{source}` digest mismatch: admission claimed `{}`, actual `{}`",
                expected.sha256, actual.sha256
            ),
            Self::Contract(error) => write!(f, "package record contract error: {error}"),
            Self::GenerationStore(error) => write!(f, "generation store error: {error}"),
        }
    }
}

impl std::error::Error for PublishPackageError {}

/// Typed miss reason returned when [`load_validated_package`] cannot accept a pinned generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageRecordMissReason {
    /// Pinned generation manifest does not contain the dedicated admission record artifact.
    MissingAdmissionArtifact,
    /// Pinned generation manifest contains more than one admission record artifact.
    DuplicateAdmissionArtifact,
    /// Dedicated admission record artifact failed metadata or derivation binding checks.
    InvalidAdmissionArtifact {
        /// Explanation of the binding failure.
        detail: String,
    },
    /// Reading the admission record blob returned a [`BlobMissReason`].
    AdmissionBlobMiss(BlobMissReason),
    /// Reading the admission record blob encountered a store error.
    AdmissionBlobReadFailed {
        /// Store error description.
        detail: String,
    },
    /// Admission record bytes were not valid canonical UTF-8 JSON.
    InvalidEncoding {
        /// Decoding failure description.
        detail: String,
    },
    /// Admission record declared an unsupported schema version.
    UnsupportedSchemaVersion {
        /// Expected version ([`PACKAGE_RECORD_SCHEMA_VERSION`]).
        expected: u32,
        /// Version found in the persisted record.
        found: u32,
    },
    /// Stored `record_digest` disagreed with the recomputed domain-separated digest.
    RecordDigestMismatch {
        /// Recomputed expected digest.
        expected: Sha256Hex,
        /// Stored digest found in the record.
        found: Sha256Hex,
    },
    /// Record failed structural contract validation.
    ContractInvalid {
        /// Contract validation error description.
        detail: String,
    },
    /// Embedded [`ExactPackageKey`] failed integrity verification.
    ExactKeyInvalid(WholePackageMissReason),
    /// Embedded [`PackageInputFingerprint`] failed validation or digest verification.
    InputFingerprintInvalid {
        /// Validation error description.
        detail: String,
    },
    /// Embedded policy summary disagreed with the exact key or HIR-only v1 contract.
    PolicyMetadataMismatch {
        /// Human-readable mismatch explanation.
        detail: String,
    },
    /// Persisted admission facts were incomplete or inconsistent.
    IncompleteAdmissionFacts {
        /// Deterministic list of missing or contradictory admission checks.
        reasons: Vec<String>,
    },
    /// Admission record disagreed with the pinned [`GenerationManifest`].
    ManifestMismatch {
        /// Human-readable mismatch explanation.
        detail: String,
    },
    /// Reading a module document blob returned a [`BlobMissReason`].
    ModuleBlobMiss {
        /// Package-relative source path of the module.
        source: String,
        /// Expected payload digest.
        digest: PayloadDigest,
        /// Rejection reason reported by [`BlobStore`](super::BlobStore).
        reason: BlobMissReason,
    },
    /// Reading a module document blob encountered a store error.
    ModuleBlobReadFailed {
        /// Package-relative source path of the module.
        source: String,
        /// Store error description.
        detail: String,
    },
    /// Persisted module payload violated the no-final-output rule (for example `.wasm` magic).
    ForbiddenPayload {
        /// Package-relative source path of the module.
        source: String,
        /// Explanation of why the payload was refused.
        detail: String,
    },
}

impl fmt::Display for PackageRecordMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingAdmissionArtifact => {
                f.write_str("pinned generation is missing its package admission record artifact")
            }
            Self::DuplicateAdmissionArtifact => f.write_str(
                "pinned generation contains multiple package admission record artifacts",
            ),
            Self::InvalidAdmissionArtifact { detail } => {
                write!(f, "invalid package admission record artifact: {detail}")
            }
            Self::AdmissionBlobMiss(reason) => {
                write!(f, "admission record blob failed verification: {reason}")
            }
            Self::AdmissionBlobReadFailed { detail } => {
                write!(f, "failed to read admission record blob: {detail}")
            }
            Self::InvalidEncoding { detail } => {
                write!(f, "invalid package admission record encoding: {detail}")
            }
            Self::UnsupportedSchemaVersion { expected, found } => write!(
                f,
                "unsupported package admission record schema version {found} (expected {expected})"
            ),
            Self::RecordDigestMismatch { expected, found } => write!(
                f,
                "package admission record digest mismatch: expected `{expected}`, found `{found}`"
            ),
            Self::ContractInvalid { detail } => {
                write!(f, "package admission record contract invalid: {detail}")
            }
            Self::ExactKeyInvalid(reason) => {
                write!(f, "persisted exact package key invalid: {reason}")
            }
            Self::InputFingerprintInvalid { detail } => {
                write!(f, "persisted input fingerprint invalid: {detail}")
            }
            Self::PolicyMetadataMismatch { detail } => {
                write!(f, "persisted policy summary mismatch: {detail}")
            }
            Self::IncompleteAdmissionFacts { reasons } => write!(
                f,
                "persisted admission facts incomplete: {}",
                reasons.join("; ")
            ),
            Self::ManifestMismatch { detail } => {
                write!(
                    f,
                    "admission record disagrees with generation manifest: {detail}"
                )
            }
            Self::ModuleBlobMiss {
                source,
                digest,
                reason,
            } => write!(
                f,
                "module `{source}` blob `{}` failed verification: {reason}",
                digest.sha256
            ),
            Self::ModuleBlobReadFailed { source, detail } => {
                write!(f, "failed to read module `{source}` blob: {detail}")
            }
            Self::ForbiddenPayload { source, detail } => {
                write!(f, "module `{source}` payload refused: {detail}")
            }
        }
    }
}

/// Atomically validate, deduplicate, persist, and commit a prepared whole-package generation.
///
/// Rechecks live on-disk input inventory and policy via [`evaluate_publish_eligibility`] before
/// writing anything. On any refusal, validation failure, drift, or error before `head.json` is
/// atomically swapped, any previously published generation remains intact.
///
/// # Errors
///
/// Returns [`PublishPackageError`] if publication is refused, admission facts are incomplete,
/// metadata/payload checks fail, or blob/generation persistence fails.
#[allow(clippy::too_many_arguments)] // WHY: mirrors `evaluate_publish_eligibility` inputs directly.
pub fn publish_validated_package(
    store: &GenerationStore,
    request: &WholePackageReuseRequest,
    initial_input: &PackageInputFingerprint,
    ctx: &InputCaptureContext<'_>,
    initial_policy: &EffectivePolicyFingerprint,
    current_policy: &EffectivePolicyFingerprint,
    outcome: &WholePackageBuildOutcome,
    package_input: &ValidatedPackagePublishInput,
) -> Result<PublishPackageResult, PublishPackageError> {
    publish_validated_package_with_diagnostic_replay(
        store,
        request,
        initial_input,
        ctx,
        initial_policy,
        current_policy,
        outcome,
        package_input,
        None,
    )
}

/// Atomically validate, deduplicate, persist, and commit a prepared whole-package generation,
/// optionally persisting a verified [`DiagnosticReplayRecord`] blob alongside it so
/// warning-bearing (but error-free) builds can hit safely (`#348`, `#600`).
///
/// # Errors
///
/// Returns [`PublishPackageError`] if publication is refused, replay facts are incomplete or
/// error-bearing, admission facts are incomplete, metadata/payload checks fail, or persistence fails.
#[allow(clippy::too_many_arguments)]
pub fn publish_validated_package_with_diagnostic_replay(
    store: &GenerationStore,
    request: &WholePackageReuseRequest,
    initial_input: &PackageInputFingerprint,
    ctx: &InputCaptureContext<'_>,
    initial_policy: &EffectivePolicyFingerprint,
    current_policy: &EffectivePolicyFingerprint,
    outcome: &WholePackageBuildOutcome,
    package_input: &ValidatedPackagePublishInput,
    diagnostic_replay: Option<&DiagnosticReplayRecord>,
) -> Result<PublishPackageResult, PublishPackageError> {
    publish_validated_package_with_metadata(
        store,
        request,
        initial_input,
        ctx,
        initial_policy,
        current_policy,
        outcome,
        package_input,
        diagnostic_replay,
        None,
    )
}

/// Atomically validate, deduplicate, persist, and commit a prepared whole-package generation,
/// optionally persisting a verified [`DiagnosticReplayRecord`] (`#348`, `#600`) and/or a verified
/// [`PackageTemplateDeps`] snapshot (`#346`, `#602`) alongside it.
///
/// # Errors
///
/// Returns [`PublishPackageError`] if publication is refused, replay/template-deps validation
/// fails, admission facts are incomplete, metadata/payload checks fail, or persistence fails.
#[allow(clippy::too_many_arguments)]
pub fn publish_validated_package_with_metadata(
    store: &GenerationStore,
    request: &WholePackageReuseRequest,
    initial_input: &PackageInputFingerprint,
    ctx: &InputCaptureContext<'_>,
    initial_policy: &EffectivePolicyFingerprint,
    current_policy: &EffectivePolicyFingerprint,
    outcome: &WholePackageBuildOutcome,
    package_input: &ValidatedPackagePublishInput,
    diagnostic_replay: Option<&DiagnosticReplayRecord>,
    template_deps: Option<&PackageTemplateDeps>,
) -> Result<PublishPackageResult, PublishPackageError> {
    publish_validated_package_with_all_metadata(
        store,
        request,
        initial_input,
        ctx,
        initial_policy,
        current_policy,
        outcome,
        package_input,
        diagnostic_replay,
        template_deps,
        None,
    )
}

/// Atomically validate, deduplicate, persist, and commit a prepared whole-package generation,
/// optionally persisting verified [`DiagnosticReplayRecord`] (`#348`, `#600`),
/// [`PackageTemplateDeps`] (`#346`, `#602`), and/or [`DeviceDemandSnapshot`] (`#347`, `#603`)
/// sidecar blobs alongside it.
///
/// # Errors
///
/// Returns [`PublishPackageError`] if publication is refused, metadata/device-demand validation
/// fails, admission facts are incomplete, metadata/payload checks fail, or persistence fails.
#[allow(clippy::too_many_arguments)]
pub fn publish_validated_package_with_all_metadata(
    store: &GenerationStore,
    request: &WholePackageReuseRequest,
    initial_input: &PackageInputFingerprint,
    ctx: &InputCaptureContext<'_>,
    initial_policy: &EffectivePolicyFingerprint,
    current_policy: &EffectivePolicyFingerprint,
    outcome: &WholePackageBuildOutcome,
    package_input: &ValidatedPackagePublishInput,
    diagnostic_replay: Option<&DiagnosticReplayRecord>,
    template_deps: Option<&PackageTemplateDeps>,
    device_demand: Option<&DeviceDemandSnapshot>,
) -> Result<PublishPackageResult, PublishPackageError> {
    let has_verified_replay = diagnostic_replay.is_some();
    if let Some(replay) = diagnostic_replay {
        validate_diagnostic_replay_for_publish(replay, &package_input.admission, outcome)?;
    }

    let exact_key = match evaluate_publish_eligibility_with_replay(
        request,
        outcome,
        initial_input,
        initial_policy,
        ctx,
        current_policy,
        has_verified_replay,
    ) {
        WholePackagePublishEligibility::Eligible { key } => key,
        WholePackagePublishEligibility::Refused { reasons } => {
            return Err(PublishPackageError::EligibilityRefused(reasons));
        }
    };

    check_admission_completeness_for_publish(
        &package_input.admission,
        request,
        outcome,
        has_verified_replay,
    )?;

    let derivation_key = DerivationKey::parse(
        "package_record.derivation_key",
        exact_key.derivation_digest.as_str(),
    )?;
    let expected_profile = &current_policy.tier_lowering.profile;

    if package_input.modules.is_empty() {
        return Err(PublishPackageError::InvalidPackageMetadata {
            detail: "package must contain at least one module document".to_owned(),
        });
    }

    let mut ordered_modules: Vec<&ValidatedModuleDocument> = package_input.modules.iter().collect();
    ordered_modules.sort_by(|left, right| left.source_path.cmp(&right.source_path));

    let mut module_entries = Vec::with_capacity(ordered_modules.len());
    let mut payload_by_source: BTreeMap<String, (&[u8], PayloadDigest)> = BTreeMap::new();
    for module in ordered_modules {
        validate_normalized_source_path("package_record.module.source", &module.source_path)?;
        validate_flat_document_name(&module.document_name)?;
        check_no_wasm_magic(&module.source_path, &module.bytes).map_err(|detail| {
            PublishPackageError::ForbiddenPayload {
                source: module.source_path.clone(),
                detail,
            }
        })?;
        if module.profile != *expected_profile {
            return Err(PublishPackageError::InvalidPackageMetadata {
                detail: format!(
                    "module `{}` profile does not match current policy tier_profile",
                    module.source_path
                ),
            });
        }
        if module.profile.tier() != ArtifactTier::Hir {
            return Err(PublishPackageError::InvalidPackageMetadata {
                detail: format!(
                    "module `{}` tier must be `hir`, found `{}`",
                    module.source_path,
                    module.profile.tier().as_str()
                ),
            });
        }
        let actual_digest = PayloadDigest::compute(&module.bytes, module.encoding);
        match package_input
            .admission
            .emitted_module_digests
            .get(&module.source_path)
        {
            Some(expected_digest) if *expected_digest == actual_digest => {}
            Some(expected_digest) => {
                return Err(PublishPackageError::ModuleDigestMismatch {
                    source: module.source_path.clone(),
                    expected: expected_digest.clone(),
                    actual: actual_digest,
                });
            }
            None => {
                return Err(PublishPackageError::IncompleteAdmission {
                    reasons: vec![format!(
                        "emitted_module_digests missing entry for `{}`",
                        module.source_path
                    )],
                });
            }
        }
        if payload_by_source
            .insert(
                module.source_path.clone(),
                (module.bytes.as_slice(), actual_digest.clone()),
            )
            .is_some()
        {
            return Err(PublishPackageError::InvalidPackageMetadata {
                detail: format!("duplicate module source `{}`", module.source_path),
            });
        }

        let logical_module = LogicalModuleId::new(exact_key.package.clone(), &module.source_path)?;
        let artifact = ModuleArtifactRecord {
            module: logical_module,
            display_name: Some(module.document_name.clone()),
            tier: ArtifactTier::Hir,
            profile: module.profile.clone(),
            derivation_key: derivation_key.clone(),
            payload_digest: actual_digest.clone(),
            metadata_digest: None,
        };
        let mut providers = module.providers.clone();
        providers.sort();
        let transport_reuse = match &module.transport_reuse {
            Some(evidence) => {
                evidence.validate()?;
                Some(evidence.clone())
            }
            None => None,
        };
        let frontend_skip = match &module.frontend_skip {
            Some(skip) => {
                skip.validate()?;
                Some(skip.clone())
            }
            None => None,
        };
        let comptime_reads = match &module.comptime_reads {
            Some(manifest) => {
                manifest.verify().map_err(|detail| {
                    PublishPackageError::InvalidPackageMetadata {
                        detail: format!(
                            "invalid comptime_reads manifest for `{}`: {detail}",
                            module.source_path
                        ),
                    }
                })?;
                Some(manifest.clone())
            }
            None => None,
        };
        module_entries.push(PersistedModuleEntry {
            source: module.source_path.clone(),
            segments: module.segments.clone(),
            document: module.document_name.clone(),
            payload_digest: actual_digest,
            artifact,
            providers,
            transport_reuse,
            frontend_skip,
            comptime_reads,
        });
    }

    if package_input.admission.emitted_module_digests.len() != payload_by_source.len() {
        let extra: Vec<String> = package_input
            .admission
            .emitted_module_digests
            .keys()
            .filter(|source| !payload_by_source.contains_key(*source))
            .cloned()
            .collect();
        return Err(PublishPackageError::IncompleteAdmission {
            reasons: vec![format!(
                "emitted_module_digests contains extra unemitted module(s): {}",
                extra.join(", ")
            )],
        });
    }

    let mut links = package_input.links.clone();
    links.sort_by(|left, right| left.sort_key().cmp(&right.sort_key()));

    let manifest_metadata = PackageManifestMetadata {
        package_json_version: PACKAGE_JSON_VERSION,
        package_name: package_input.package_name.clone(),
        package_kind: package_input.package_kind.clone(),
        manifest_toml: package_input.manifest_toml.clone(),
        entry: package_input.entry.clone(),
        target: exact_key.target.clone(),
        route: exact_key.route,
        modules: module_entries,
        links,
    };
    let policy_summary = PersistedPolicySummary {
        schema_version: current_policy.schema_version,
        digest: exact_key.policy_digest.clone(),
        edition: current_policy.source.edition.clone(),
        tier_profile: current_policy.tier_lowering.profile.clone(),
        plugin_compatibility: exact_key.capabilities.plugin_compatibility.clone(),
    };
    let replay_blob = match diagnostic_replay {
        Some(replay) => {
            let json = replay.to_canonical_json()?;
            let bytes = json.into_bytes();
            let digest = PayloadDigest::compute(&bytes, PayloadEncoding::CompactText);
            Some((digest, bytes))
        }
        None => None,
    };
    let template_deps_blob = match template_deps {
        Some(deps) => {
            deps.validate()
                .map_err(|err| PublishPackageError::InvalidPackageMetadata {
                    detail: format!("invalid template deps record: {err}"),
                })?;
            if let Some(deps_policy) = &deps.policy_digest
                && *deps_policy != exact_key.policy_digest
            {
                return Err(PublishPackageError::InvalidPackageMetadata {
                    detail: "template deps policy_digest does not match exact_key.policy_digest"
                        .to_owned(),
                });
            }
            let json = deps.to_canonical_json().map_err(|err| {
                PublishPackageError::InvalidPackageMetadata {
                    detail: format!("failed to encode template deps record: {err}"),
                }
            })?;
            let bytes = json.into_bytes();
            let digest = PayloadDigest::compute(&bytes, PayloadEncoding::CompactText);
            Some((digest, bytes))
        }
        None => None,
    };
    let device_demand_blob = match device_demand {
        Some(snapshot) => {
            if snapshot.schema_version != DEVICE_DEMAND_SCHEMA_VERSION {
                return Err(PublishPackageError::InvalidPackageMetadata {
                    detail: format!(
                        "unsupported device demand schema version {} (expected {DEVICE_DEMAND_SCHEMA_VERSION})",
                        snapshot.schema_version
                    ),
                });
            }
            if !snapshot.verify_digest() {
                return Err(PublishPackageError::InvalidPackageMetadata {
                    detail: "device demand snapshot digest verification failed".to_owned(),
                });
            }
            if snapshot.package != exact_key.package {
                return Err(PublishPackageError::InvalidPackageMetadata {
                    detail: "device demand snapshot package does not match exact_key.package"
                        .to_owned(),
                });
            }
            if !snapshot.evidence_state.is_complete() {
                return Err(PublishPackageError::InvalidPackageMetadata {
                    detail: "device demand snapshot evidence is incomplete".to_owned(),
                });
            }
            if snapshot.policy.safe != current_policy.tier_lowering.deny_kernel_tiers
                || snapshot.policy.deterministic
                    != current_policy.tier_lowering.deterministic_kernels
            {
                return Err(PublishPackageError::InvalidPackageMetadata {
                    detail: "device demand snapshot policy does not match current_policy"
                        .to_owned(),
                });
            }
            let json = snapshot.to_canonical_json().map_err(|err| {
                PublishPackageError::InvalidPackageMetadata {
                    detail: format!("failed to encode device demand snapshot: {err}"),
                }
            })?;
            let bytes = json.into_bytes();
            let digest = PayloadDigest::compute(&bytes, PayloadEncoding::CompactText);
            Some((digest, bytes))
        }
        None => None,
    };
    let record = PersistedPackageAdmissionRecord::build_with_all_optional_metadata(
        exact_key.clone(),
        initial_input.clone(),
        policy_summary,
        manifest_metadata,
        package_input.admission.clone(),
        package_input.frontend_skip_library_facts.clone(),
        replay_blob.as_ref().map(|(digest, _)| digest.clone()),
        template_deps_blob
            .as_ref()
            .map(|(digest, _)| digest.clone()),
        device_demand_blob
            .as_ref()
            .map(|(digest, _)| digest.clone()),
    )?;
    if record.manifest_metadata.target != WASM_TARGET_NAME {
        return Err(PublishPackageError::InvalidPackageMetadata {
            detail: format!(
                "unsupported target `{}` (v1 requires `{WASM_TARGET_NAME}`)",
                record.manifest_metadata.target
            ),
        });
    }

    let record_json = record.to_canonical_json()?;
    let record_bytes = record_json.as_bytes();
    let admission_blob_digest = PayloadDigest::compute(record_bytes, PayloadEncoding::CompactText);

    // Publish every module blob first, then any diagnostic replay blob, then the admission record
    // blob, before committing head.
    let mut module_blob_stats = BlobPublishStats::default();
    for entry in &record.manifest_metadata.modules {
        let Some((bytes, digest)) = payload_by_source.get(&entry.source) else {
            return Err(PublishPackageError::InvalidPackageMetadata {
                detail: format!("missing payload bytes for module `{}`", entry.source),
            });
        };
        let publish_outcome = store.publish_blob(digest, bytes)?;
        module_blob_stats.record(&publish_outcome);
    }
    if let Some((replay_digest, replay_bytes)) = &replay_blob {
        store.publish_blob(replay_digest, replay_bytes)?;
    }
    if let Some((deps_digest, deps_bytes)) = &template_deps_blob {
        store.publish_blob(deps_digest, deps_bytes)?;
    }
    if let Some((demand_digest, demand_bytes)) = &device_demand_blob {
        store.publish_blob(demand_digest, demand_bytes)?;
    }
    let admission_blob_outcome = store.publish_blob(&admission_blob_digest, record_bytes)?;

    let mut manifest_artifacts: Vec<ModuleArtifactRecord> = record
        .manifest_metadata
        .modules
        .iter()
        .map(|entry| {
            let mut artifact = entry.artifact.clone();
            artifact.metadata_digest = Some(record.record_digest.clone());
            artifact
        })
        .collect();
    if let Some((replay_digest, _)) = &replay_blob {
        manifest_artifacts.push(build_diagnostic_replay_artifact_record(
            &exact_key.package,
            &derivation_key,
            replay_digest,
            &record.record_digest,
        )?);
    }
    if let Some((deps_digest, _)) = &template_deps_blob {
        manifest_artifacts.push(build_template_deps_artifact_record(
            &exact_key.package,
            &derivation_key,
            deps_digest,
            &record.record_digest,
        )?);
    }
    if let Some((demand_digest, _)) = &device_demand_blob {
        manifest_artifacts.push(build_device_demand_artifact_record(
            &exact_key.package,
            &derivation_key,
            demand_digest,
            &record.record_digest,
        )?);
    }
    manifest_artifacts.push(build_admission_artifact_record(
        &exact_key.package,
        &derivation_key,
        &admission_blob_digest,
        &record.record_digest,
    )?);

    let entry_module = match &record.manifest_metadata.entry {
        Some(source) => Some(LogicalModuleId::new(exact_key.package.clone(), source)?),
        None => None,
    };
    let entry_metadata = EntryMetadata {
        entry_module,
        edition: record.policy.edition.clone(),
        package_kind: record.manifest_metadata.package_kind.clone(),
    };
    let manifest = GenerationManifest::build(
        exact_key.package,
        entry_metadata,
        exact_key.derivation_digest,
        manifest_artifacts,
        record.manifest_metadata.links.clone(),
    )?;
    let commit = store.commit_generation(&manifest)?;

    Ok(PublishPackageResult {
        commit,
        record_digest: record.record_digest,
        admission_blob_digest,
        module_blob_stats,
        admission_blob_outcome,
    })
}

/// Verified package admission metadata loaded from a [`PinnedGeneration`] without eagerly
/// reading every module blob from disk.
///
/// Used by per-module transport reuse (`#338`) so a single corrupt or stale module blob causes
/// only that module to miss and re-encode while unaffected verified blobs remain reusable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedPackageMetadata {
    /// Pinned generation identifier.
    pub generation_id: GenerationId,
    /// Head sequence number observed when the generation was pinned.
    pub sequence: u64,
    /// Verified admission and package metadata record.
    pub admission_record: PersistedPackageAdmissionRecord,
    /// Content-addressed digest of the serialized admission record blob.
    pub admission_record_digest: PayloadDigest,
}

/// Load and cryptographically verify a [`PersistedPackageAdmissionRecord`] and its agreement
/// with the pinned [`GenerationManifest`] without reading module document blobs yet.
///
/// # Errors
///
/// Returns a typed [`PackageRecordMissReason`] if the admission record artifact or blob is
/// missing, tampered, incomplete, or disagrees with the pinned generation manifest.
pub fn load_validated_package_metadata(
    pinned: &PinnedGeneration,
) -> Result<LoadedPackageMetadata, PackageRecordMissReason> {
    let manifest = pinned.manifest();
    let admission_artifact = find_admission_artifact(manifest)?;

    let raw_record_bytes = match pinned.read_artifact(admission_artifact) {
        Ok(BlobReadOutcome::Hit(bytes)) => bytes,
        Ok(BlobReadOutcome::Miss(reason)) => {
            return Err(PackageRecordMissReason::AdmissionBlobMiss(reason));
        }
        Err(error) => {
            return Err(PackageRecordMissReason::AdmissionBlobReadFailed {
                detail: error.to_string(),
            });
        }
    };
    let raw_record_text = std::str::from_utf8(&raw_record_bytes).map_err(|error| {
        PackageRecordMissReason::InvalidEncoding {
            detail: error.to_string(),
        }
    })?;
    let record = match PersistedPackageAdmissionRecord::from_canonical_json(raw_record_text) {
        Ok(record) => record,
        Err(StoreContractError::UnsupportedSchemaVersion { found, expected }) => {
            return Err(PackageRecordMissReason::UnsupportedSchemaVersion { expected, found });
        }
        Err(error) => {
            return Err(PackageRecordMissReason::ContractInvalid {
                detail: error.to_string(),
            });
        }
    };

    record.verify_record_digest()?;
    verify_record_internal_bindings(&record)?;
    verify_admission_artifact_binding(admission_artifact, &record)?;
    verify_manifest_matches_record(manifest, &record)?;

    let mut manifest_modules: BTreeMap<&str, &ModuleArtifactRecord> = BTreeMap::new();
    let mut replay_artifact: Option<&ModuleArtifactRecord> = None;
    let mut template_deps_artifact: Option<&ModuleArtifactRecord> = None;
    let mut device_demand_artifact: Option<&ModuleArtifactRecord> = None;
    for artifact in &manifest.artifacts {
        if is_admission_artifact(artifact, &manifest.package) {
            continue;
        }
        if is_diagnostic_replay_artifact(artifact, &manifest.package) {
            if replay_artifact.is_some() {
                return Err(PackageRecordMissReason::ManifestMismatch {
                    detail: "pinned generation contains multiple diagnostic replay artifacts"
                        .to_owned(),
                });
            }
            replay_artifact = Some(artifact);
            continue;
        }
        if is_template_deps_artifact(artifact, &manifest.package) {
            if template_deps_artifact.is_some() {
                return Err(PackageRecordMissReason::ManifestMismatch {
                    detail: "pinned generation contains multiple template deps artifacts"
                        .to_owned(),
                });
            }
            template_deps_artifact = Some(artifact);
            continue;
        }
        if is_device_demand_artifact(artifact, &manifest.package) {
            if device_demand_artifact.is_some() {
                return Err(PackageRecordMissReason::ManifestMismatch {
                    detail: "pinned generation contains multiple device demand artifacts"
                        .to_owned(),
                });
            }
            device_demand_artifact = Some(artifact);
            continue;
        }
        manifest_modules.insert(artifact.module.source_path.as_str(), artifact);
    }
    match (&record.diagnostic_replay_digest, replay_artifact) {
        (Some(_), Some(_)) | (None, None) => {}
        (Some(_), None) => {
            return Err(PackageRecordMissReason::ManifestMismatch {
                detail: "pinned generation is missing its diagnostic replay artifact".to_owned(),
            });
        }
        (None, Some(_)) => {
            return Err(PackageRecordMissReason::ManifestMismatch {
                detail: "manifest contains unexpected diagnostic replay artifact".to_owned(),
            });
        }
    }
    if let Some(replay) = load_diagnostic_replay_record(pinned, &record)? {
        verify_loaded_diagnostic_replay(&replay, &record)?;
    }
    match (&record.template_deps_digest, template_deps_artifact) {
        (Some(_), Some(_)) | (None, None) => {}
        (Some(_), None) => {
            return Err(PackageRecordMissReason::ManifestMismatch {
                detail: "pinned generation is missing its template deps artifact".to_owned(),
            });
        }
        (None, Some(_)) => {
            return Err(PackageRecordMissReason::ManifestMismatch {
                detail: "manifest contains unexpected template deps artifact".to_owned(),
            });
        }
    }
    if let Some(deps) = load_template_deps_record(pinned, &record)?
        && let Some(deps_policy) = &deps.policy_digest
        && *deps_policy != record.exact_key.policy_digest
    {
        return Err(PackageRecordMissReason::PolicyMetadataMismatch {
            detail: "template deps policy_digest does not match exact_key.policy_digest".to_owned(),
        });
    }
    match (&record.device_demand_digest, device_demand_artifact) {
        (Some(_), Some(_)) | (None, None) => {}
        (Some(_), None) => {
            return Err(PackageRecordMissReason::ManifestMismatch {
                detail: "pinned generation is missing its device demand artifact".to_owned(),
            });
        }
        (None, Some(_)) => {
            return Err(PackageRecordMissReason::ManifestMismatch {
                detail: "manifest contains unexpected device demand artifact".to_owned(),
            });
        }
    }
    load_device_demand_record(pinned, &record)?;
    for entry in &record.manifest_metadata.modules {
        let Some(manifest_artifact) = manifest_modules.remove(entry.source.as_str()) else {
            return Err(PackageRecordMissReason::ManifestMismatch {
                detail: format!(
                    "manifest is missing artifact record for module `{}`",
                    entry.source
                ),
            });
        };
        verify_module_artifact_matches_entry(manifest_artifact, entry, &record)?;
        if let Some(comptime) = &entry.comptime_reads {
            comptime
                .verify()
                .map_err(|detail| PackageRecordMissReason::ManifestMismatch {
                    detail: format!(
                        "invalid persisted comptime_reads manifest for `{}`: {detail}",
                        entry.source
                    ),
                })?;
        }
    }
    if let Some((extra_source, _)) = manifest_modules.into_iter().next() {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: format!(
                "manifest contains unexpected module artifact `{extra_source}` not listed in admission record"
            ),
        });
    }

    Ok(LoadedPackageMetadata {
        generation_id: pinned.generation_id().clone(),
        sequence: pinned.sequence(),
        admission_record: record,
        admission_record_digest: admission_artifact.payload_digest.clone(),
    })
}

/// Load and cryptographically verify a [`PersistedPackageAdmissionRecord`] and all module blobs
/// from a [`PinnedGeneration`].
///
/// Never returns unverified bytes. Every module's [`PayloadDigest`] is cross-checked against the
/// admission record, `emitted_module_digests`, and pinned [`GenerationManifest`], and read strictly
/// through `pinned.read_artifact`.
///
/// # Errors
///
/// Returns a typed [`PackageRecordMissReason`] if the admission record or any module artifact is
/// missing, tampered, incomplete, mismatched, or fails blob verification.
pub fn load_validated_package(
    pinned: &PinnedGeneration,
) -> Result<LoadedPackageRecord, PackageRecordMissReason> {
    let metadata = load_validated_package_metadata(pinned)?;
    let manifest = pinned.manifest();
    let mut manifest_modules: BTreeMap<&str, &ModuleArtifactRecord> = BTreeMap::new();
    for artifact in &manifest.artifacts {
        if is_admission_artifact(artifact, &manifest.package)
            || is_diagnostic_replay_artifact(artifact, &manifest.package)
            || is_template_deps_artifact(artifact, &manifest.package)
            || is_device_demand_artifact(artifact, &manifest.package)
        {
            continue;
        }
        manifest_modules.insert(artifact.module.source_path.as_str(), artifact);
    }

    let mut module_blobs = BTreeMap::new();
    for entry in &metadata.admission_record.manifest_metadata.modules {
        let Some(manifest_artifact) = manifest_modules.remove(entry.source.as_str()) else {
            return Err(PackageRecordMissReason::ManifestMismatch {
                detail: format!(
                    "manifest is missing artifact record for module `{}`",
                    entry.source
                ),
            });
        };
        let bytes = match pinned.read_artifact(manifest_artifact) {
            Ok(BlobReadOutcome::Hit(bytes)) => bytes,
            Ok(BlobReadOutcome::Miss(reason)) => {
                return Err(PackageRecordMissReason::ModuleBlobMiss {
                    source: entry.source.clone(),
                    digest: manifest_artifact.payload_digest.clone(),
                    reason,
                });
            }
            Err(error) => {
                return Err(PackageRecordMissReason::ModuleBlobReadFailed {
                    source: entry.source.clone(),
                    detail: error.to_string(),
                });
            }
        };
        check_no_wasm_magic(&entry.source, &bytes).map_err(|detail| {
            PackageRecordMissReason::ForbiddenPayload {
                source: entry.source.clone(),
                detail,
            }
        })?;
        module_blobs.insert(entry.source.clone(), bytes);
    }

    Ok(LoadedPackageRecord {
        generation_id: metadata.generation_id,
        sequence: metadata.sequence,
        admission_record: metadata.admission_record,
        admission_record_digest: metadata.admission_record_digest,
        module_blobs,
    })
}

/// Load and cryptographically verify the persisted [`DiagnosticReplayRecord`] associated with
/// `record` from `pinned`, returning `Ok(None)` when `record.diagnostic_replay_digest` is `None`.
///
/// # Errors
///
/// Returns [`PackageRecordMissReason`] if the diagnostic replay artifact is missing, duplicated,
/// unbound, unreadable, corrupted, or fails schema/digest validation.
pub fn load_diagnostic_replay_record(
    pinned: &PinnedGeneration,
    record: &PersistedPackageAdmissionRecord,
) -> Result<Option<DiagnosticReplayRecord>, PackageRecordMissReason> {
    let Some(expected_digest) = &record.diagnostic_replay_digest else {
        return Ok(None);
    };
    let artifact = find_diagnostic_replay_artifact(pinned.manifest())?;
    if artifact.derivation_key.as_str() != record.exact_key.derivation_digest.as_str() {
        return Err(PackageRecordMissReason::InvalidAdmissionArtifact {
            detail: "diagnostic replay artifact derivation_key does not match exact_key".to_owned(),
        });
    }
    if artifact.metadata_digest.as_ref() != Some(&record.record_digest) {
        return Err(PackageRecordMissReason::InvalidAdmissionArtifact {
            detail: "diagnostic replay artifact metadata_digest does not match record_digest"
                .to_owned(),
        });
    }
    if &artifact.payload_digest != expected_digest {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: "diagnostic replay artifact payload_digest disagrees with admission record"
                .to_owned(),
        });
    }
    let raw_bytes = match pinned.read_artifact(artifact) {
        Ok(BlobReadOutcome::Hit(bytes)) => bytes,
        Ok(BlobReadOutcome::Miss(reason)) => {
            return Err(PackageRecordMissReason::AdmissionBlobMiss(reason));
        }
        Err(error) => {
            return Err(PackageRecordMissReason::AdmissionBlobReadFailed {
                detail: error.to_string(),
            });
        }
    };
    let raw_text = std::str::from_utf8(&raw_bytes).map_err(|error| {
        PackageRecordMissReason::InvalidEncoding {
            detail: format!("diagnostic replay blob is not valid UTF-8: {error}"),
        }
    })?;
    let replay = DiagnosticReplayRecord::from_canonical_json(raw_text).map_err(|error| {
        PackageRecordMissReason::ContractInvalid {
            detail: format!("invalid diagnostic replay record: {error}"),
        }
    })?;
    Ok(Some(replay))
}

/// Load and cryptographically verify the persisted [`PackageTemplateDeps`] associated with
/// `record` from `pinned`, returning `Ok(None)` when `record.template_deps_digest` is `None`.
///
/// # Errors
///
/// Returns [`PackageRecordMissReason`] if the template deps artifact is missing, duplicated,
/// unbound, unreadable, corrupted, or fails schema/digest validation.
pub fn load_template_deps_record(
    pinned: &PinnedGeneration,
    record: &PersistedPackageAdmissionRecord,
) -> Result<Option<PackageTemplateDeps>, PackageRecordMissReason> {
    let Some(expected_digest) = &record.template_deps_digest else {
        return Ok(None);
    };
    let artifact = find_template_deps_artifact(pinned.manifest())?;
    if artifact.derivation_key.as_str() != record.exact_key.derivation_digest.as_str() {
        return Err(PackageRecordMissReason::InvalidAdmissionArtifact {
            detail: "template deps artifact derivation_key does not match exact_key".to_owned(),
        });
    }
    if artifact.metadata_digest.as_ref() != Some(&record.record_digest) {
        return Err(PackageRecordMissReason::InvalidAdmissionArtifact {
            detail: "template deps artifact metadata_digest does not match record_digest"
                .to_owned(),
        });
    }
    if &artifact.payload_digest != expected_digest {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: "template deps artifact payload_digest disagrees with admission record"
                .to_owned(),
        });
    }
    let raw_bytes = match pinned.read_artifact(artifact) {
        Ok(BlobReadOutcome::Hit(bytes)) => bytes,
        Ok(BlobReadOutcome::Miss(reason)) => {
            return Err(PackageRecordMissReason::AdmissionBlobMiss(reason));
        }
        Err(error) => {
            return Err(PackageRecordMissReason::AdmissionBlobReadFailed {
                detail: error.to_string(),
            });
        }
    };
    let raw_text = std::str::from_utf8(&raw_bytes).map_err(|error| {
        PackageRecordMissReason::InvalidEncoding {
            detail: format!("template deps blob is not valid UTF-8: {error}"),
        }
    })?;
    let deps = PackageTemplateDeps::from_canonical_json(raw_text).map_err(|error| {
        PackageRecordMissReason::ContractInvalid {
            detail: format!("invalid template deps record: {error}"),
        }
    })?;
    Ok(Some(deps))
}

/// Load and cryptographically verify the persisted [`DeviceDemandSnapshot`] associated with
/// `record` from `pinned`, returning `Ok(None)` when `record.device_demand_digest` is `None`.
///
/// # Errors
///
/// Returns [`PackageRecordMissReason`] if the device demand artifact is missing, duplicated,
/// unbound, unreadable, corrupted, wrong schema version, tampered, or belongs to another package.
pub fn load_device_demand_record(
    pinned: &PinnedGeneration,
    record: &PersistedPackageAdmissionRecord,
) -> Result<Option<DeviceDemandSnapshot>, PackageRecordMissReason> {
    let Some(expected_digest) = &record.device_demand_digest else {
        return Ok(None);
    };
    let artifact = find_device_demand_artifact(pinned.manifest())?;
    if artifact.derivation_key.as_str() != record.exact_key.derivation_digest.as_str() {
        return Err(PackageRecordMissReason::InvalidAdmissionArtifact {
            detail: "device demand artifact derivation_key does not match exact_key".to_owned(),
        });
    }
    if artifact.metadata_digest.as_ref() != Some(&record.record_digest) {
        return Err(PackageRecordMissReason::InvalidAdmissionArtifact {
            detail: "device demand artifact metadata_digest does not match record_digest"
                .to_owned(),
        });
    }
    if &artifact.payload_digest != expected_digest {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: "device demand artifact payload_digest disagrees with admission record"
                .to_owned(),
        });
    }
    let raw_bytes = match pinned.read_artifact(artifact) {
        Ok(BlobReadOutcome::Hit(bytes)) => bytes,
        Ok(BlobReadOutcome::Miss(reason)) => {
            return Err(PackageRecordMissReason::AdmissionBlobMiss(reason));
        }
        Err(error) => {
            return Err(PackageRecordMissReason::AdmissionBlobReadFailed {
                detail: error.to_string(),
            });
        }
    };
    let raw_text = std::str::from_utf8(&raw_bytes).map_err(|error| {
        PackageRecordMissReason::InvalidEncoding {
            detail: format!("device demand blob is not valid UTF-8: {error}"),
        }
    })?;
    let snapshot = DeviceDemandSnapshot::from_canonical_json(raw_text).map_err(|error| {
        PackageRecordMissReason::ContractInvalid {
            detail: format!("invalid device demand snapshot: {error}"),
        }
    })?;
    if snapshot.schema_version != DEVICE_DEMAND_SCHEMA_VERSION {
        return Err(PackageRecordMissReason::UnsupportedSchemaVersion {
            expected: DEVICE_DEMAND_SCHEMA_VERSION,
            found: snapshot.schema_version,
        });
    }
    if !snapshot.verify_digest() {
        return Err(PackageRecordMissReason::ContractInvalid {
            detail: "device demand snapshot digest verification failed".to_owned(),
        });
    }
    if snapshot.package != record.exact_key.package {
        return Err(PackageRecordMissReason::ContractInvalid {
            detail: "device demand snapshot package does not match exact_key.package".to_owned(),
        });
    }
    Ok(Some(snapshot))
}

fn validate_diagnostic_replay_for_publish(
    replay: &DiagnosticReplayRecord,
    admission: &PreflightAdmissionFacts,
    outcome: &WholePackageBuildOutcome,
) -> Result<(), PublishPackageError> {
    replay.validate()?;
    let mut reasons = Vec::new();
    if !replay.suppressed_facts_complete {
        reasons.push("diagnostic replay suppressed_facts_complete is false".to_owned());
    }
    if replay.provider_failures.has_failures() {
        reasons.push("diagnostic replay records provider failure(s)".to_owned());
    }
    if replay.provider_failures.untracked_dependencies_observed {
        reasons.push("diagnostic replay records untracked dependency(ies)".to_owned());
    }
    if replay.error_count() > 0 || admission.error_count > 0 || outcome.error_count > 0 {
        reasons.push("error-bearing builds cannot publish diagnostic replay records".to_owned());
    }
    if replay.diagnostics.iter().any(|fact| fact.has_fixes) {
        reasons.push("diagnostic replay does not preserve structured fixes".to_owned());
    }
    let non_error_count = replay.warning_count() + replay.info_count();
    if non_error_count as u64 != admission.warning_count || non_error_count != outcome.warning_count
    {
        reasons.push(format!(
            "diagnostic replay non-error count ({non_error_count}) disagrees with admission ({}) / outcome ({})",
            admission.warning_count, outcome.warning_count
        ));
    }
    if admission.warning_free && non_error_count > 0 {
        reasons.push("admission warning_free contradicts non-empty replay diagnostics".to_owned());
    }
    if !admission.warning_free && non_error_count == 0 {
        reasons.push("admission warning_free is false with empty replay diagnostics".to_owned());
    }
    if !reasons.is_empty() {
        return Err(PublishPackageError::IncompleteAdmission { reasons });
    }
    Ok(())
}

fn verify_loaded_diagnostic_replay(
    replay: &DiagnosticReplayRecord,
    record: &PersistedPackageAdmissionRecord,
) -> Result<(), PackageRecordMissReason> {
    let mut reasons = Vec::new();
    if !replay.suppressed_facts_complete {
        reasons.push("diagnostic replay suppressed_facts_complete is false".to_owned());
    }
    if replay.provider_failures.has_failures() {
        reasons.push("diagnostic replay records provider failure(s)".to_owned());
    }
    if replay.provider_failures.untracked_dependencies_observed {
        reasons.push("diagnostic replay records untracked dependency(ies)".to_owned());
    }
    if replay.error_count() > 0 {
        reasons.push("diagnostic replay contains error diagnostics".to_owned());
    }
    if replay.diagnostics.iter().any(|fact| fact.has_fixes) {
        reasons.push("diagnostic replay contains unpreserved fixes".to_owned());
    }
    let non_error_count = replay.warning_count() + replay.info_count();
    if non_error_count as u64 != record.admission.warning_count {
        reasons.push(format!(
            "diagnostic replay non-error count ({non_error_count}) disagrees with admission warning_count ({})",
            record.admission.warning_count
        ));
    }
    if !reasons.is_empty() {
        return Err(PackageRecordMissReason::IncompleteAdmissionFacts { reasons });
    }
    Ok(())
}

fn check_admission_completeness_for_publish(
    admission: &PreflightAdmissionFacts,
    request: &WholePackageReuseRequest,
    outcome: &WholePackageBuildOutcome,
    has_verified_replay: bool,
) -> Result<(), PublishPackageError> {
    let mut reasons = admission.incomplete_reasons_with_replay(has_verified_replay);
    if admission.rational_supported != request.capabilities.supports_rational {
        reasons.push(format!(
            "rational_supported ({}) disagrees with request capability supports_rational ({})",
            admission.rational_supported, request.capabilities.supports_rational
        ));
    }
    if admission.error_count != outcome.error_count as u64 {
        reasons.push(format!(
            "error_count ({}) disagrees with build outcome error_count ({})",
            admission.error_count, outcome.error_count
        ));
    }
    if admission.warning_count != outcome.warning_count as u64 {
        reasons.push(format!(
            "warning_count ({}) disagrees with build outcome warning_count ({})",
            admission.warning_count, outcome.warning_count
        ));
    }
    if !reasons.is_empty() {
        return Err(PublishPackageError::IncompleteAdmission { reasons });
    }
    Ok(())
}

fn verify_record_internal_bindings(
    record: &PersistedPackageAdmissionRecord,
) -> Result<(), PackageRecordMissReason> {
    record
        .exact_key
        .verify_integrity()
        .map_err(PackageRecordMissReason::ExactKeyInvalid)?;
    record.input_fingerprint.verify_digest().map_err(|error| {
        PackageRecordMissReason::InputFingerprintInvalid {
            detail: error.to_string(),
        }
    })?;
    if record.input_fingerprint.digest != record.exact_key.input_digest {
        return Err(PackageRecordMissReason::InputFingerprintInvalid {
            detail: format!(
                "input_fingerprint digest `{}` does not match exact_key.input_digest `{}`",
                record.input_fingerprint.digest, record.exact_key.input_digest
            ),
        });
    }
    if record.input_fingerprint.package != record.exact_key.package {
        return Err(PackageRecordMissReason::InputFingerprintInvalid {
            detail: "input_fingerprint package does not match exact_key.package".to_owned(),
        });
    }
    if record.policy.digest != record.exact_key.policy_digest {
        return Err(PackageRecordMissReason::PolicyMetadataMismatch {
            detail: format!(
                "policy digest `{}` does not match exact_key.policy_digest `{}`",
                record.policy.digest, record.exact_key.policy_digest
            ),
        });
    }
    if record.policy.plugin_compatibility != record.exact_key.capabilities.plugin_compatibility {
        return Err(PackageRecordMissReason::PolicyMetadataMismatch {
            detail: "policy plugin_compatibility does not match exact_key.capabilities".to_owned(),
        });
    }
    if record.policy.tier_profile.provider_carriage != record.exact_key.provider_carriage {
        return Err(PackageRecordMissReason::PolicyMetadataMismatch {
            detail: "policy tier_profile provider_carriage does not match exact_key".to_owned(),
        });
    }
    if record.manifest_metadata.target != record.exact_key.target
        || record.manifest_metadata.route != record.exact_key.route
    {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: "manifest_metadata target/route does not match exact_key".to_owned(),
        });
    }
    let mut incomplete = record
        .admission
        .incomplete_reasons_with_replay(record.diagnostic_replay_digest.is_some());
    if record.admission.rational_supported != record.exact_key.capabilities.supports_rational {
        incomplete.push(
            "rational_supported disagrees with exact_key.capabilities.supports_rational".to_owned(),
        );
    }
    if !incomplete.is_empty() {
        return Err(PackageRecordMissReason::IncompleteAdmissionFacts {
            reasons: incomplete,
        });
    }
    if record.admission.emitted_module_digests.len() != record.manifest_metadata.modules.len() {
        return Err(PackageRecordMissReason::IncompleteAdmissionFacts {
            reasons: vec![
                "emitted_module_digests count disagrees with manifest_metadata.modules count"
                    .to_owned(),
            ],
        });
    }
    for entry in &record.manifest_metadata.modules {
        match record.admission.emitted_module_digests.get(&entry.source) {
            Some(digest) if *digest == entry.payload_digest => {}
            _ => {
                return Err(PackageRecordMissReason::IncompleteAdmissionFacts {
                    reasons: vec![format!(
                        "emitted_module_digests missing or mismatched digest for `{}`",
                        entry.source
                    )],
                });
            }
        }
    }
    Ok(())
}

fn verify_admission_artifact_binding(
    artifact: &ModuleArtifactRecord,
    record: &PersistedPackageAdmissionRecord,
) -> Result<(), PackageRecordMissReason> {
    if artifact.derivation_key.as_str() != record.exact_key.derivation_digest.as_str() {
        return Err(PackageRecordMissReason::InvalidAdmissionArtifact {
            detail: "admission artifact derivation_key does not match exact_key".to_owned(),
        });
    }
    if artifact.metadata_digest.as_ref() != Some(&record.record_digest) {
        return Err(PackageRecordMissReason::InvalidAdmissionArtifact {
            detail: "admission artifact metadata_digest does not match record_digest".to_owned(),
        });
    }
    Ok(())
}

fn verify_manifest_matches_record(
    manifest: &GenerationManifest,
    record: &PersistedPackageAdmissionRecord,
) -> Result<(), PackageRecordMissReason> {
    if manifest.package != record.exact_key.package {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: "manifest package does not match exact_key.package".to_owned(),
        });
    }
    if manifest.derivation_inputs_digest != record.exact_key.derivation_digest {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: "manifest derivation_inputs_digest does not match exact_key".to_owned(),
        });
    }
    if manifest.entry.edition != record.policy.edition {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: "manifest entry edition does not match policy.edition".to_owned(),
        });
    }
    if manifest.entry.package_kind != record.manifest_metadata.package_kind {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: "manifest entry package_kind does not match manifest_metadata".to_owned(),
        });
    }
    let manifest_entry_source = manifest
        .entry
        .entry_module
        .as_ref()
        .map(|module| module.source_path.as_str());
    if manifest_entry_source != record.manifest_metadata.entry.as_deref() {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: "manifest entry_module does not match manifest_metadata.entry".to_owned(),
        });
    }
    if manifest.links != record.manifest_metadata.links {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: "manifest links do not match manifest_metadata.links".to_owned(),
        });
    }
    Ok(())
}

fn verify_module_artifact_matches_entry(
    manifest_artifact: &ModuleArtifactRecord,
    entry: &PersistedModuleEntry,
    record: &PersistedPackageAdmissionRecord,
) -> Result<(), PackageRecordMissReason> {
    if manifest_artifact.module != entry.artifact.module
        || manifest_artifact.display_name != entry.artifact.display_name
        || manifest_artifact.tier != entry.artifact.tier
        || manifest_artifact.profile != entry.artifact.profile
        || manifest_artifact.derivation_key != entry.artifact.derivation_key
        || manifest_artifact.payload_digest != entry.payload_digest
    {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: format!(
                "manifest artifact for `{}` disagrees with admission record",
                entry.source
            ),
        });
    }
    if manifest_artifact.profile != record.policy.tier_profile {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: format!(
                "manifest artifact profile for `{}` disagrees with policy tier_profile",
                entry.source
            ),
        });
    }
    if manifest_artifact.metadata_digest.as_ref() != Some(&record.record_digest) {
        return Err(PackageRecordMissReason::ManifestMismatch {
            detail: format!(
                "manifest artifact metadata_digest for `{}` does not match record_digest",
                entry.source
            ),
        });
    }
    Ok(())
}

fn admission_record_package_id(
    owner: &PackageInstanceId,
) -> Result<PackageInstanceId, StoreContractError> {
    PackageInstanceId::new(
        owner.name.clone(),
        owner.version.clone(),
        format!("{ADMISSION_RECORD_SOURCE_ID_PREFIX}{}", owner.source_id),
    )
}

fn is_admission_artifact(artifact: &ModuleArtifactRecord, owner: &PackageInstanceId) -> bool {
    let expected_source_id = format!("{ADMISSION_RECORD_SOURCE_ID_PREFIX}{}", owner.source_id);
    artifact.module.package.name == owner.name
        && artifact.module.package.version == owner.version
        && artifact.module.package.source_id == expected_source_id
        && artifact.module.source_path == ADMISSION_RECORD_SOURCE_PATH
        && artifact.display_name.as_deref() == Some(ADMISSION_RECORD_DISPLAY_NAME)
}

fn find_admission_artifact(
    manifest: &GenerationManifest,
) -> Result<&ModuleArtifactRecord, PackageRecordMissReason> {
    let mut found: Option<&ModuleArtifactRecord> = None;
    for artifact in &manifest.artifacts {
        if is_admission_artifact(artifact, &manifest.package) {
            if found.is_some() {
                return Err(PackageRecordMissReason::DuplicateAdmissionArtifact);
            }
            found = Some(artifact);
        }
    }
    found.ok_or(PackageRecordMissReason::MissingAdmissionArtifact)
}

fn build_admission_artifact_record(
    owner: &PackageInstanceId,
    derivation_key: &DerivationKey,
    payload_digest: &PayloadDigest,
    record_digest: &Sha256Hex,
) -> Result<ModuleArtifactRecord, StoreContractError> {
    let module = LogicalModuleId::new(
        admission_record_package_id(owner)?,
        ADMISSION_RECORD_SOURCE_PATH,
    )?;
    Ok(ModuleArtifactRecord {
        module,
        display_name: Some(ADMISSION_RECORD_DISPLAY_NAME.to_owned()),
        tier: ArtifactTier::Iface,
        profile: TierProfile {
            schema_version: PACKAGE_RECORD_SCHEMA_VERSION,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Iface {
                include_locale_metadata: false,
            },
        },
        derivation_key: derivation_key.clone(),
        payload_digest: payload_digest.clone(),
        metadata_digest: Some(record_digest.clone()),
    })
}

fn validate_flat_document_name(name: &str) -> Result<(), StoreContractError> {
    if name.is_empty()
        || name.contains(['/', '\\', ':', '\0'])
        || name == "."
        || name == ".."
        || !name.ends_with(PACKAGE_DOCUMENT_EXTENSION)
    {
        return Err(StoreContractError::InvalidIdentity {
            field: "package_record.module.document",
            detail: format!(
                "transport document name `{name}` must be a flat `*{PACKAGE_DOCUMENT_EXTENSION}` filename"
            ),
        });
    }
    Ok(())
}

fn check_no_wasm_magic(source: &str, bytes: &[u8]) -> Result<(), String> {
    if bytes.starts_with(WASM_BINARY_MAGIC) {
        return Err(format!(
            "module `{source}` contains WebAssembly binary magic bytes; final plugin outputs are not stored in the IR cache"
        ));
    }
    Ok(())
}

fn diagnostic_replay_package_id(
    owner: &PackageInstanceId,
) -> Result<PackageInstanceId, StoreContractError> {
    PackageInstanceId::new(
        owner.name.clone(),
        owner.version.clone(),
        format!("{DIAGNOSTIC_REPLAY_SOURCE_ID_PREFIX}{}", owner.source_id),
    )
}

fn is_diagnostic_replay_artifact(
    artifact: &ModuleArtifactRecord,
    owner: &PackageInstanceId,
) -> bool {
    let expected_source_id = format!("{DIAGNOSTIC_REPLAY_SOURCE_ID_PREFIX}{}", owner.source_id);
    artifact.module.package.name == owner.name
        && artifact.module.package.version == owner.version
        && artifact.module.package.source_id == expected_source_id
        && artifact.module.source_path == DIAGNOSTIC_REPLAY_SOURCE_PATH
        && artifact.display_name.as_deref() == Some(DIAGNOSTIC_REPLAY_DISPLAY_NAME)
}

fn find_diagnostic_replay_artifact(
    manifest: &GenerationManifest,
) -> Result<&ModuleArtifactRecord, PackageRecordMissReason> {
    let mut found: Option<&ModuleArtifactRecord> = None;
    for artifact in &manifest.artifacts {
        if is_diagnostic_replay_artifact(artifact, &manifest.package) {
            if found.is_some() {
                return Err(PackageRecordMissReason::ManifestMismatch {
                    detail: "pinned generation contains multiple diagnostic replay artifacts"
                        .to_owned(),
                });
            }
            found = Some(artifact);
        }
    }
    found.ok_or_else(|| PackageRecordMissReason::ManifestMismatch {
        detail: "pinned generation is missing its diagnostic replay artifact".to_owned(),
    })
}

fn build_diagnostic_replay_artifact_record(
    owner: &PackageInstanceId,
    derivation_key: &DerivationKey,
    payload_digest: &PayloadDigest,
    record_digest: &Sha256Hex,
) -> Result<ModuleArtifactRecord, StoreContractError> {
    let module = LogicalModuleId::new(
        diagnostic_replay_package_id(owner)?,
        DIAGNOSTIC_REPLAY_SOURCE_PATH,
    )?;
    Ok(ModuleArtifactRecord {
        module,
        display_name: Some(DIAGNOSTIC_REPLAY_DISPLAY_NAME.to_owned()),
        tier: ArtifactTier::Iface,
        profile: TierProfile {
            schema_version: PACKAGE_RECORD_SCHEMA_VERSION,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Iface {
                include_locale_metadata: false,
            },
        },
        derivation_key: derivation_key.clone(),
        payload_digest: payload_digest.clone(),
        metadata_digest: Some(record_digest.clone()),
    })
}

fn template_deps_package_id(
    owner: &PackageInstanceId,
) -> Result<PackageInstanceId, StoreContractError> {
    PackageInstanceId::new(
        owner.name.clone(),
        owner.version.clone(),
        format!("{TEMPLATE_DEPS_SOURCE_ID_PREFIX}{}", owner.source_id),
    )
}

fn is_template_deps_artifact(artifact: &ModuleArtifactRecord, owner: &PackageInstanceId) -> bool {
    let expected_source_id = format!("{TEMPLATE_DEPS_SOURCE_ID_PREFIX}{}", owner.source_id);
    artifact.module.package.name == owner.name
        && artifact.module.package.version == owner.version
        && artifact.module.package.source_id == expected_source_id
        && artifact.module.source_path == TEMPLATE_DEPS_SOURCE_PATH
        && artifact.display_name.as_deref() == Some(TEMPLATE_DEPS_DISPLAY_NAME)
}

fn find_template_deps_artifact(
    manifest: &GenerationManifest,
) -> Result<&ModuleArtifactRecord, PackageRecordMissReason> {
    let mut found: Option<&ModuleArtifactRecord> = None;
    for artifact in &manifest.artifacts {
        if is_template_deps_artifact(artifact, &manifest.package) {
            if found.is_some() {
                return Err(PackageRecordMissReason::ManifestMismatch {
                    detail: "pinned generation contains multiple template deps artifacts"
                        .to_owned(),
                });
            }
            found = Some(artifact);
        }
    }
    found.ok_or_else(|| PackageRecordMissReason::ManifestMismatch {
        detail: "pinned generation is missing its template deps artifact".to_owned(),
    })
}

fn build_template_deps_artifact_record(
    owner: &PackageInstanceId,
    derivation_key: &DerivationKey,
    payload_digest: &PayloadDigest,
    record_digest: &Sha256Hex,
) -> Result<ModuleArtifactRecord, StoreContractError> {
    let module = LogicalModuleId::new(template_deps_package_id(owner)?, TEMPLATE_DEPS_SOURCE_PATH)?;
    Ok(ModuleArtifactRecord {
        module,
        display_name: Some(TEMPLATE_DEPS_DISPLAY_NAME.to_owned()),
        tier: ArtifactTier::Iface,
        profile: TierProfile {
            schema_version: PACKAGE_RECORD_SCHEMA_VERSION,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Iface {
                include_locale_metadata: false,
            },
        },
        derivation_key: derivation_key.clone(),
        payload_digest: payload_digest.clone(),
        metadata_digest: Some(record_digest.clone()),
    })
}

fn device_demand_package_id(
    owner: &PackageInstanceId,
) -> Result<PackageInstanceId, StoreContractError> {
    PackageInstanceId::new(
        owner.name.clone(),
        owner.version.clone(),
        format!("{DEVICE_DEMAND_SOURCE_ID_PREFIX}{}", owner.source_id),
    )
}

fn is_device_demand_artifact(artifact: &ModuleArtifactRecord, owner: &PackageInstanceId) -> bool {
    let expected_source_id = format!("{DEVICE_DEMAND_SOURCE_ID_PREFIX}{}", owner.source_id);
    artifact.module.package.name == owner.name
        && artifact.module.package.version == owner.version
        && artifact.module.package.source_id == expected_source_id
        && artifact.module.source_path == DEVICE_DEMAND_SOURCE_PATH
        && artifact.display_name.as_deref() == Some(DEVICE_DEMAND_DISPLAY_NAME)
}

fn find_device_demand_artifact(
    manifest: &GenerationManifest,
) -> Result<&ModuleArtifactRecord, PackageRecordMissReason> {
    let mut found: Option<&ModuleArtifactRecord> = None;
    for artifact in &manifest.artifacts {
        if is_device_demand_artifact(artifact, &manifest.package) {
            if found.is_some() {
                return Err(PackageRecordMissReason::ManifestMismatch {
                    detail: "pinned generation contains multiple device demand artifacts"
                        .to_owned(),
                });
            }
            found = Some(artifact);
        }
    }
    found.ok_or_else(|| PackageRecordMissReason::ManifestMismatch {
        detail: "pinned generation is missing its device demand artifact".to_owned(),
    })
}

fn build_device_demand_artifact_record(
    owner: &PackageInstanceId,
    derivation_key: &DerivationKey,
    payload_digest: &PayloadDigest,
    record_digest: &Sha256Hex,
) -> Result<ModuleArtifactRecord, StoreContractError> {
    let module = LogicalModuleId::new(device_demand_package_id(owner)?, DEVICE_DEMAND_SOURCE_PATH)?;
    Ok(ModuleArtifactRecord {
        module,
        display_name: Some(DEVICE_DEMAND_DISPLAY_NAME.to_owned()),
        tier: ArtifactTier::Iface,
        profile: TierProfile {
            schema_version: PACKAGE_RECORD_SCHEMA_VERSION,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Iface {
                include_locale_metadata: false,
            },
        },
        derivation_key: derivation_key.clone(),
        payload_digest: payload_digest.clone(),
        metadata_digest: Some(record_digest.clone()),
    })
}

#[allow(clippy::too_many_arguments)]
fn compute_record_digest(
    schema_version: u32,
    exact_key: &ExactPackageKey,
    input_fingerprint: &PackageInputFingerprint,
    policy: &PersistedPolicySummary,
    manifest_metadata: &PackageManifestMetadata,
    admission: &PreflightAdmissionFacts,
    frontend_skip_library_facts: Option<&FrontendSkipLibraryFacts>,
    diagnostic_replay_digest: Option<&PayloadDigest>,
    template_deps_digest: Option<&PayloadDigest>,
    device_demand_digest: Option<&PayloadDigest>,
) -> Sha256Hex {
    let mut hasher = handroll::Sha256::new();
    hasher.update(PACKAGE_RECORD_DIGEST_DOMAIN_V1);
    hasher.update(&schema_version.to_be_bytes());
    hasher.update(&STORE_SCHEMA_VERSION.to_be_bytes());
    hasher.update(&exact_key.schema_version.to_be_bytes());
    exact_key.package.hash_into(&mut hasher);
    hash_len_prefixed_str(&mut hasher, &exact_key.target);
    hasher.update(&[
        route_tag_byte(exact_key.route),
        exact_key.provider_carriage.tag_byte(),
    ]);
    hash_len_prefixed_str(&mut hasher, exact_key.capabilities_digest.as_str());
    hash_len_prefixed_str(&mut hasher, exact_key.input_digest.as_str());
    hash_len_prefixed_str(&mut hasher, exact_key.policy_digest.as_str());
    hash_len_prefixed_str(&mut hasher, exact_key.derivation_digest.as_str());
    hasher.update(&input_fingerprint.schema_version.to_be_bytes());
    hash_len_prefixed_str(&mut hasher, input_fingerprint.digest.as_str());
    policy.hash_into(&mut hasher);
    manifest_metadata.hash_into(&mut hasher);
    admission.hash_into(&mut hasher);
    if let Some(lib_facts) = frontend_skip_library_facts {
        hasher.update(&[1]);
        lib_facts.hash_into(&mut hasher);
    }
    if let Some(replay_digest) = diagnostic_replay_digest {
        hasher.update(&[2]);
        hash_payload_digest(&mut hasher, replay_digest);
    }
    if let Some(deps_digest) = template_deps_digest {
        hasher.update(&[3]);
        hash_payload_digest(&mut hasher, deps_digest);
    }
    if let Some(demand_digest) = device_demand_digest {
        hasher.update(&[4]);
        hash_payload_digest(&mut hasher, demand_digest);
    }
    Sha256Hex::from_hasher(hasher)
}

fn hash_payload_digest(hasher: &mut handroll::Sha256, digest: &PayloadDigest) {
    hash_len_prefixed_str(hasher, digest.sha256.as_str());
    hasher.update(&digest.byte_len.to_be_bytes());
    hash_len_prefixed_str(hasher, digest.encoding.as_str());
}

fn hash_artifact_record(hasher: &mut handroll::Sha256, artifact: &ModuleArtifactRecord) {
    artifact.module.hash_into(hasher);
    hash_optional_str(hasher, artifact.display_name.as_deref());
    hasher.update(&[artifact.tier.tag_byte()]);
    artifact.profile.hash_into(hasher);
    hash_len_prefixed_str(hasher, artifact.derivation_key.as_str());
    hash_payload_digest(hasher, &artifact.payload_digest);
    hash_optional_str(
        hasher,
        artifact.metadata_digest.as_ref().map(Sha256Hex::as_str),
    );
}

fn hash_link_record(hasher: &mut handroll::Sha256, link: &PackageLinkRecord) {
    link.from_module.hash_into(hasher);
    hash_len_prefixed_str(hasher, &link.binding);
    link.target_module.hash_into(hasher);
    let kind_tag = match link.kind {
        PackageLinkKind::Local => 1u8,
        PackageLinkKind::Library => 2u8,
    };
    hasher.update(&[kind_tag]);
}

const fn route_tag_byte(route: PackageRouteKind) -> u8 {
    match route {
        PackageRouteKind::Build => 1,
        PackageRouteKind::Emit => 2,
        PackageRouteKind::Other => 3,
    }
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

fn parse_versioned_record_object(
    input: &str,
    expected_version: u32,
) -> Result<serde_json::Value, StoreContractError> {
    let value: serde_json::Value =
        serde_json::from_str(input).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })?;
    let object = value
        .as_object()
        .ok_or_else(|| StoreContractError::InvalidEncoding {
            detail: "package admission record root must be a JSON object".to_owned(),
        })?;
    let raw_version = object
        .get("schema_version")
        .ok_or(StoreContractError::MissingSchemaVersion)?;
    let version_u64 =
        raw_version
            .as_u64()
            .ok_or_else(|| StoreContractError::InvalidSchemaVersion {
                detail: format!("expected unsigned integer, found {raw_version}"),
            })?;
    let found =
        u32::try_from(version_u64).map_err(|_| StoreContractError::InvalidSchemaVersion {
            detail: format!("schema_version {version_u64} exceeds u32::MAX"),
        })?;
    if found != expected_version {
        return Err(StoreContractError::UnsupportedSchemaVersion {
            found,
            expected: expected_version,
        });
    }
    Ok(value)
}

#[cfg(test)]
#[path = "package_record_test.rs"]
mod package_record_test;
