//! Immutable package generation manifest and per-module artifact/link records.

use std::cmp::Ordering;
use std::fmt;

use serde::{Deserialize, Serialize};

use super::{
    ArtifactTier, DerivationKey, LogicalModuleId, PackageInstanceId, PayloadDigest,
    STORE_SCHEMA_VERSION, Sha256Hex, StoreContractError, TierProfile, hash_len_prefixed_str,
    validate_non_empty_field,
};

const GENERATION_ID_DOMAIN_V1: &[u8] = b"faber.ir-cache.generation.v1\0";

/// Content-addressed identifier for an immutable [`GenerationManifest`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GenerationId(Sha256Hex);

impl GenerationId {
    /// Construct from an existing validated SHA-256 hex string.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidDigest`] if malformed.
    pub fn parse(
        field: &'static str,
        value: impl Into<String>,
    ) -> Result<Self, StoreContractError> {
        Sha256Hex::parse(field, value).map(Self)
    }

    /// Validate the underlying SHA-256 hex digest.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidDigest`] if malformed.
    pub fn validate(&self, field: &'static str) -> Result<(), StoreContractError> {
        self.0.validate(field)
    }

    /// Borrow the lowercase hex generation identifier.
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl fmt::Display for GenerationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Root/entry metadata pinned by a [`GenerationManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntryMetadata {
    /// Selected entry module, or `None` for entryless library packages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_module: Option<LogicalModuleId>,
    /// Active Faber language edition name for this package generation.
    pub edition: String,
    /// Optional declared package kind (for example `"bin"` or `"lib"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package_kind: Option<String>,
}

impl EntryMetadata {
    /// Validate entry metadata consistency against the owning `package`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if edition/kind is invalid or `entry_module` belongs to a
    /// different package instance.
    pub fn validate(&self, package: &PackageInstanceId) -> Result<(), StoreContractError> {
        validate_non_empty_field("entry.edition", &self.edition)?;
        if let Some(kind) = &self.package_kind {
            validate_non_empty_field("entry.package_kind", kind)?;
        }
        if let Some(entry_module) = &self.entry_module {
            entry_module.validate("entry.entry_module.source_path")?;
            if &entry_module.package != package {
                return Err(StoreContractError::PackageInstanceMismatch {
                    expected: package.clone(),
                    found: entry_module.package.clone(),
                    context: "entry.entry_module",
                });
            }
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match &self.entry_module {
            Some(module) => {
                hasher.update(&[1]);
                module.hash_into(hasher);
            }
            None => hasher.update(&[0]),
        }
        hash_len_prefixed_str(hasher, &self.edition);
        match &self.package_kind {
            Some(kind) => {
                hasher.update(&[1]);
                hash_len_prefixed_str(hasher, kind);
            }
            None => hasher.update(&[0]),
        }
    }
}

/// One materialized `(module, tier, profile)` artifact record inside a generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleArtifactRecord {
    /// Canonical logical module identity (package instance + normalized source path).
    pub module: LogicalModuleId,
    /// Optional human-readable module display name (metadata only, distinct from identity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// Materialized IR tier.
    pub tier: ArtifactTier,
    /// Exact tier schema, provider carriage mode, and policy profile.
    pub profile: TierProfile,
    /// Content-addressed derivation key for the inputs that produced this payload.
    pub derivation_key: DerivationKey,
    /// Digest, exact byte length, and wire encoding of the published payload blob.
    pub payload_digest: PayloadDigest,
    /// Optional SHA-256 digest of diagnostic or admission metadata accompanying the artifact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata_digest: Option<Sha256Hex>,
}

impl ModuleArtifactRecord {
    /// Exact byte length of the materialized payload blob.
    pub const fn payload_len(&self) -> u64 {
        self.payload_digest.byte_len
    }

    /// Canonical sort/uniqueness key: `(module, tier, profile)`.
    pub fn sort_key(&self) -> (&LogicalModuleId, ArtifactTier, &TierProfile) {
        (&self.module, self.tier, &self.profile)
    }

    /// Validate all fields and tier/profile coherence.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field is invalid or `tier != profile.tier()`.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        self.module.validate("artifact.module.source_path")?;
        if let Some(display_name) = &self.display_name {
            validate_non_empty_field("artifact.display_name", display_name)?;
        }
        self.profile.validate()?;
        if self.tier != self.profile.tier() {
            return Err(StoreContractError::TierProfileMismatch {
                tier: self.tier,
                profile_tier: self.profile.tier(),
            });
        }
        self.derivation_key.validate("artifact.derivation_key")?;
        self.payload_digest
            .validate("artifact.payload_digest.sha256")?;
        if let Some(metadata_digest) = &self.metadata_digest {
            metadata_digest.validate("artifact.metadata_digest")?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        self.module.hash_into(hasher);
        match &self.display_name {
            Some(name) => {
                hasher.update(&[1]);
                hash_len_prefixed_str(hasher, name);
            }
            None => hasher.update(&[0]),
        }
        hasher.update(&[self.tier.tag_byte()]);
        self.profile.hash_into(hasher);
        hash_len_prefixed_str(hasher, self.derivation_key.as_str());
        hash_len_prefixed_str(hasher, self.payload_digest.sha256.as_str());
        hasher.update(&self.payload_digest.byte_len.to_be_bytes());
        hash_len_prefixed_str(hasher, self.payload_digest.encoding.as_str());
        match &self.metadata_digest {
            Some(digest) => {
                hasher.update(&[1]);
                hash_len_prefixed_str(hasher, digest.as_str());
            }
            None => hasher.update(&[0]),
        }
    }
}

/// Ownership classification of a resolved package link.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackageLinkKind {
    /// Intra-package local import (`from_module.package == target_module.package`).
    Local,
    /// Cross-package provider import (`from_module.package != target_module.package`).
    Library,
}

impl PackageLinkKind {
    const fn tag_byte(self) -> u8 {
        match self {
            Self::Local => 1,
            Self::Library => 2,
        }
    }
}

/// One resolved import edge pinned in a [`GenerationManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageLinkRecord {
    /// Importing module identity.
    pub from_module: LogicalModuleId,
    /// Local binding alias or lookup key in `from_module`.
    pub binding: String,
    /// Resolved target module identity.
    pub target_module: LogicalModuleId,
    /// Whether this link stays inside the package instance or crosses to a provider instance.
    pub kind: PackageLinkKind,
}

impl PackageLinkRecord {
    /// Canonical sort/uniqueness key: `(from_module, binding)`.
    pub fn sort_key(&self) -> (&LogicalModuleId, &str) {
        (&self.from_module, &self.binding)
    }

    /// Validate identities, binding name, and local/library package ownership rules.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if either module identity or binding is invalid, or if the
    /// link kind disagrees with whether source and target share a package instance.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        self.from_module.validate("link.from_module.source_path")?;
        validate_non_empty_field("link.binding", &self.binding)?;
        self.target_module
            .validate("link.target_module.source_path")?;
        match self.kind {
            PackageLinkKind::Local if self.from_module.package != self.target_module.package => {
                Err(StoreContractError::InvalidLink {
                    detail: format!(
                        "local link `{}` in `{}` targets different package instance `{}`",
                        self.binding,
                        self.from_module.canonical_label(),
                        self.target_module.package.canonical_label()
                    ),
                })
            }
            PackageLinkKind::Library if self.from_module.package == self.target_module.package => {
                Err(StoreContractError::InvalidLink {
                    detail: format!(
                        "library link `{}` in `{}` targets the same package instance",
                        self.binding,
                        self.from_module.canonical_label()
                    ),
                })
            }
            PackageLinkKind::Local | PackageLinkKind::Library => Ok(()),
        }
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        self.from_module.hash_into(hasher);
        hash_len_prefixed_str(hasher, &self.binding);
        self.target_module.hash_into(hasher);
        hasher.update(&[self.kind.tag_byte()]);
    }
}

/// Immutable generation manifest pinning the exact artifact and link set for a package instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationManifest {
    /// Store schema version; must equal [`STORE_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Content-addressed generation identifier over the canonical manifest body.
    pub generation_id: GenerationId,
    /// Package instance owned by this generation.
    pub package: PackageInstanceId,
    /// Root/entry metadata for this package generation.
    pub entry: EntryMetadata,
    /// Package-level derivation inputs digest (from [`super::compute_package_derivation_inputs_digest`]).
    pub derivation_inputs_digest: Sha256Hex,
    /// Materialized module artifacts, strictly ordered by `(module, tier, profile)`.
    pub artifacts: Vec<ModuleArtifactRecord>,
    /// Resolved package links, strictly ordered by `(from_module, binding)`.
    pub links: Vec<PackageLinkRecord>,
}

impl GenerationManifest {
    /// Build a canonical [`GenerationManifest`] from potentially unsorted `artifacts` and `links`.
    ///
    /// Both lists are deterministically sorted into canonical order, duplicate slots are rejected,
    /// all invariants are validated, and [`Self::generation_id`] is computed over the resulting
    /// canonical body.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if validation fails or duplicate artifact/link slots exist.
    pub fn build(
        package: PackageInstanceId,
        entry: EntryMetadata,
        derivation_inputs_digest: Sha256Hex,
        mut artifacts: Vec<ModuleArtifactRecord>,
        mut links: Vec<PackageLinkRecord>,
    ) -> Result<Self, StoreContractError> {
        artifacts.sort_by(|left, right| left.sort_key().cmp(&right.sort_key()));
        links.sort_by(|left, right| left.sort_key().cmp(&right.sort_key()));
        let generation_id = compute_generation_id(
            STORE_SCHEMA_VERSION,
            &package,
            &entry,
            &derivation_inputs_digest,
            &artifacts,
            &links,
        );
        let manifest = Self {
            schema_version: STORE_SCHEMA_VERSION,
            generation_id,
            package,
            entry,
            derivation_inputs_digest,
            artifacts,
            links,
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Recompute the expected content-addressed [`GenerationId`] for this manifest.
    pub fn computed_generation_id(&self) -> GenerationId {
        compute_generation_id(
            self.schema_version,
            &self.package,
            &self.entry,
            &self.derivation_inputs_digest,
            &self.artifacts,
            &self.links,
        )
    }

    /// Verify that [`Self::generation_id`] matches the manifest's canonical contents.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidManifest`] if the stored ID disagrees with the
    /// recomputed digest.
    pub fn verify_generation_id(&self) -> Result<(), StoreContractError> {
        let expected = self.computed_generation_id();
        if self.generation_id != expected {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "generation_id mismatch: stored `{}`, expected `{}`",
                    self.generation_id, expected
                ),
            });
        }
        Ok(())
    }

    /// Validate schema version, package/entry coherence, digests, strict ordering, and uniqueness.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] for the first violated contract invariant.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != STORE_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: STORE_SCHEMA_VERSION,
            });
        }
        self.generation_id.validate("generation_id")?;
        self.package.validate()?;
        self.entry.validate(&self.package)?;
        self.derivation_inputs_digest
            .validate("derivation_inputs_digest")?;

        for artifact in &self.artifacts {
            artifact.validate()?;
        }
        for pair in self.artifacts.windows(2) {
            match pair[0].sort_key().cmp(&pair[1].sort_key()) {
                Ordering::Less => {}
                Ordering::Equal => {
                    return Err(StoreContractError::DuplicateArtifact {
                        module: pair[0].module.clone(),
                        tier: pair[0].tier,
                        profile_key: pair[0].profile.canonical_key()?,
                    });
                }
                Ordering::Greater => return Err(StoreContractError::UnsortedArtifacts),
            }
        }

        for link in &self.links {
            link.validate()?;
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

    /// Serialize this manifest to deterministic canonical JSON after validating invariants.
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

    /// Deserialize and validate a canonical JSON [`GenerationManifest`].
    ///
    /// Schema version is inspected before full struct decoding so future or older schema versions
    /// always produce [`StoreContractError::UnsupportedSchemaVersion`] even if their fields differ.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] on missing/invalid/unsupported schema versions, malformed
    /// JSON, unknown fields, unsorted or duplicate tables, or invalid identities/digests.
    pub fn from_canonical_json(input: &str) -> Result<Self, StoreContractError> {
        let value: serde_json::Value =
            serde_json::from_str(input).map_err(|error| StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })?;
        let object = value
            .as_object()
            .ok_or_else(|| StoreContractError::InvalidEncoding {
                detail: "manifest root must be a JSON object".to_owned(),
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
        if found != STORE_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found,
                expected: STORE_SCHEMA_VERSION,
            });
        }
        let manifest: Self =
            serde_json::from_value(value).map_err(|error| StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })?;
        manifest.validate()?;
        Ok(manifest)
    }
}

fn compute_generation_id(
    schema_version: u32,
    package: &PackageInstanceId,
    entry: &EntryMetadata,
    derivation_inputs_digest: &Sha256Hex,
    artifacts: &[ModuleArtifactRecord],
    links: &[PackageLinkRecord],
) -> GenerationId {
    let mut hasher = handroll::Sha256::new();
    hasher.update(GENERATION_ID_DOMAIN_V1);
    hasher.update(&schema_version.to_be_bytes());
    package.hash_into(&mut hasher);
    entry.hash_into(&mut hasher);
    hash_len_prefixed_str(&mut hasher, derivation_inputs_digest.as_str());
    hasher.update(&(artifacts.len() as u64).to_be_bytes());
    for artifact in artifacts {
        artifact.hash_into(&mut hasher);
    }
    hasher.update(&(links.len() as u64).to_be_bytes());
    for link in links {
        link.hash_into(&mut hasher);
    }
    GenerationId(Sha256Hex::from_hasher(hasher))
}
