//! Content-addressed payload digests and derivation keys for the v1 IR cache store.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use super::{
    ArtifactTier, LogicalModuleId, PackageInstanceId, STORE_SCHEMA_VERSION, StoreContractError,
    TierProfile, hash_len_prefixed_str, validate_non_empty_field,
};

const DERIVATION_DOMAIN_V1: &[u8] = b"faber.ir-cache.derivation.v1\0";
const PACKAGE_INPUTS_DOMAIN_V1: &[u8] = b"faber.ir-cache.package-inputs.v1\0";
const SHA256_HEX_LEN: usize = 64;

/// Validated 64-character lowercase hexadecimal SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Sha256Hex(String);

impl Sha256Hex {
    /// Compute the lowercase SHA-256 hex digest of `bytes`.
    pub fn of_bytes(bytes: &[u8]) -> Self {
        Self(handroll::sha256_hex(bytes))
    }

    /// Construct from an existing digest string after validating format.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidDigest`] if `value` is not 64 lowercase ASCII hex
    /// characters.
    pub fn parse(
        field: &'static str,
        value: impl Into<String>,
    ) -> Result<Self, StoreContractError> {
        let digest = Self(value.into());
        digest.validate(field)?;
        Ok(digest)
    }

    /// Validate that this value is 64 lowercase hexadecimal ASCII characters.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidDigest`] on mismatch.
    pub fn validate(&self, field: &'static str) -> Result<(), StoreContractError> {
        if self.0.len() == SHA256_HEX_LEN
            && self
                .0
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            Ok(())
        } else {
            Err(StoreContractError::InvalidDigest {
                field,
                found: self.0.clone(),
            })
        }
    }

    /// Borrow the lowercase hex digest text.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub(crate) fn from_hasher(hasher: handroll::Sha256) -> Self {
        Self(hasher.finalize_hex())
    }
}

impl fmt::Display for Sha256Hex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Wire encoding tag identifying how a cached payload blob is formatted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PayloadEncoding {
    /// Canonical human-readable text encoding (such as canonical S-expression text).
    Text,
    /// Whitespace-minimized canonical text encoding.
    CompactText,
    /// Binary Faber artifact encoding (`bfab`).
    Bfab,
}

impl PayloadEncoding {
    /// Canonical kebab-case encoding name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::CompactText => "compact-text",
            Self::Bfab => "bfab",
        }
    }
}

/// Content identity of a materialized payload blob, distinct from [`DerivationKey`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadDigest {
    /// Lowercase SHA-256 hex digest over the exact payload bytes.
    pub sha256: Sha256Hex,
    /// Exact byte length of the payload blob.
    pub byte_len: u64,
    /// Encoding format tag of the payload bytes.
    pub encoding: PayloadEncoding,
}

impl PayloadDigest {
    /// Compute the [`PayloadDigest`] for exact `bytes` under `encoding`.
    pub fn compute(bytes: &[u8], encoding: PayloadEncoding) -> Self {
        Self {
            sha256: Sha256Hex::of_bytes(bytes),
            byte_len: bytes.len() as u64,
            encoding,
        }
    }

    /// Validate the underlying SHA-256 hex digest.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidDigest`] if `sha256` is malformed.
    pub fn validate(&self, field: &'static str) -> Result<(), StoreContractError> {
        self.sha256.validate(field)
    }
}

/// Content-addressed digest over explicit derivation inputs, distinct from [`PayloadDigest`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DerivationKey(Sha256Hex);

impl DerivationKey {
    /// Compute a deterministic [`DerivationKey`] from explicit, validated derivation inputs.
    ///
    /// Every field is domain-separated and length-prefixed or fixed-width, and maps use
    /// `BTreeMap` iteration order so insertion order never alters the resulting digest.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if `inputs` fail schema, tier/profile, identity, or digest
    /// validation.
    pub fn derive(inputs: &DerivationInputs) -> Result<Self, StoreContractError> {
        inputs.validate()?;
        let mut hasher = handroll::Sha256::new();
        hasher.update(DERIVATION_DOMAIN_V1);
        hasher.update(&inputs.store_schema_version.to_be_bytes());
        inputs.module.hash_into(&mut hasher);
        hasher.update(&[inputs.tier.tag_byte()]);
        inputs.profile.hash_into(&mut hasher);
        hash_len_prefixed_str(&mut hasher, inputs.source_digest.as_str());
        hash_len_prefixed_str(&mut hasher, &inputs.producer_version);
        hash_len_prefixed_str(&mut hasher, &inputs.edition);
        hash_str_map(&mut hasher, &inputs.semantic_options);
        hash_digest_map(&mut hasher, &inputs.dependency_digests);
        match &inputs.upstream_derivation {
            Some(upstream) => {
                hasher.update(&[1]);
                hash_len_prefixed_str(&mut hasher, upstream.as_str());
            }
            None => hasher.update(&[0]),
        }
        Ok(Self(Sha256Hex(hasher.finalize_hex())))
    }

    /// Construct from an existing validated digest string.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidDigest`] if `value` is malformed.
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

    /// Borrow the lowercase hex derivation key string.
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl fmt::Display for DerivationKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Explicit inputs determining a module artifact's [`DerivationKey`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DerivationInputs {
    /// Store schema version (`STORE_SCHEMA_VERSION`).
    pub store_schema_version: u32,
    /// Logical module being derived.
    pub module: LogicalModuleId,
    /// Artifact tier being derived.
    pub tier: ArtifactTier,
    /// Exact tier profile (schema version, provider carriage mode, policy).
    pub profile: TierProfile,
    /// SHA-256 digest of the module's source input bytes.
    pub source_digest: Sha256Hex,
    /// Producer/compiler version string participating in derivation.
    pub producer_version: String,
    /// Active Faber language edition name.
    pub edition: String,
    /// Additional canonical semantic/lowering options not carried on [`TierProfile`].
    pub semantic_options: BTreeMap<String, String>,
    /// Resolved dependency/imported-interface digests keyed by canonical import key.
    pub dependency_digests: BTreeMap<String, Sha256Hex>,
    /// Optional upstream tier derivation key (for example MIR derived from HIR).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_derivation: Option<DerivationKey>,
}

impl DerivationInputs {
    /// Validate all schema, identity, profile, and digest invariants.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] for the first violated invariant.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.store_schema_version != STORE_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.store_schema_version,
                expected: STORE_SCHEMA_VERSION,
            });
        }
        self.module.validate("derivation.module.source_path")?;
        self.profile.validate()?;
        if self.tier != self.profile.tier() {
            return Err(StoreContractError::TierProfileMismatch {
                tier: self.tier,
                profile_tier: self.profile.tier(),
            });
        }
        self.source_digest.validate("derivation.source_digest")?;
        validate_non_empty_field("derivation.producer_version", &self.producer_version)?;
        validate_non_empty_field("derivation.edition", &self.edition)?;
        for (key, value) in &self.semantic_options {
            validate_non_empty_field("derivation.semantic_options.key", key)?;
            if value.contains('\0') {
                return Err(StoreContractError::InvalidIdentity {
                    field: "derivation.semantic_options.value",
                    detail: "must not contain NUL bytes".to_owned(),
                });
            }
        }
        for (key, digest) in &self.dependency_digests {
            validate_non_empty_field("derivation.dependency_digests.key", key)?;
            digest.validate("derivation.dependency_digests.value")?;
        }
        if let Some(upstream) = &self.upstream_derivation {
            upstream.validate("derivation.upstream_derivation")?;
        }
        Ok(())
    }
}

/// Package-level derivation inputs summarized in a generation manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageDerivationInputs {
    /// Store schema version (`STORE_SCHEMA_VERSION`).
    pub store_schema_version: u32,
    /// Package instance being built.
    pub package: PackageInstanceId,
    /// Producer/compiler version string.
    pub producer_version: String,
    /// Active Faber language edition name.
    pub edition: String,
    /// Package manifest digest (for example SHA-256 of `faber.toml` bytes), if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_digest: Option<Sha256Hex>,
    /// Lockfile digest (for example SHA-256 of `faber.lock` bytes), if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockfile_digest: Option<Sha256Hex>,
    /// Canonical package-level semantic/build options.
    pub semantic_options: BTreeMap<String, String>,
    /// Resolved dependency package digests keyed by canonical package instance label or name.
    pub dependency_digests: BTreeMap<String, Sha256Hex>,
}

/// Compute the deterministic SHA-256 digest of [`PackageDerivationInputs`].
///
/// # Errors
///
/// Returns [`StoreContractError`] if schema version, identities, or digests are invalid.
pub fn compute_package_derivation_inputs_digest(
    inputs: &PackageDerivationInputs,
) -> Result<Sha256Hex, StoreContractError> {
    if inputs.store_schema_version != STORE_SCHEMA_VERSION {
        return Err(StoreContractError::UnsupportedSchemaVersion {
            found: inputs.store_schema_version,
            expected: STORE_SCHEMA_VERSION,
        });
    }
    inputs.package.validate()?;
    validate_non_empty_field(
        "package_derivation.producer_version",
        &inputs.producer_version,
    )?;
    validate_non_empty_field("package_derivation.edition", &inputs.edition)?;
    if let Some(digest) = &inputs.manifest_digest {
        digest.validate("package_derivation.manifest_digest")?;
    }
    if let Some(digest) = &inputs.lockfile_digest {
        digest.validate("package_derivation.lockfile_digest")?;
    }
    for (key, value) in &inputs.semantic_options {
        validate_non_empty_field("package_derivation.semantic_options.key", key)?;
        if value.contains('\0') {
            return Err(StoreContractError::InvalidIdentity {
                field: "package_derivation.semantic_options.value",
                detail: "must not contain NUL bytes".to_owned(),
            });
        }
    }
    for (key, digest) in &inputs.dependency_digests {
        validate_non_empty_field("package_derivation.dependency_digests.key", key)?;
        digest.validate("package_derivation.dependency_digests.value")?;
    }

    let mut hasher = handroll::Sha256::new();
    hasher.update(PACKAGE_INPUTS_DOMAIN_V1);
    hasher.update(&inputs.store_schema_version.to_be_bytes());
    inputs.package.hash_into(&mut hasher);
    hash_len_prefixed_str(&mut hasher, &inputs.producer_version);
    hash_len_prefixed_str(&mut hasher, &inputs.edition);
    hash_optional_digest(&mut hasher, inputs.manifest_digest.as_ref());
    hash_optional_digest(&mut hasher, inputs.lockfile_digest.as_ref());
    hash_str_map(&mut hasher, &inputs.semantic_options);
    hash_digest_map(&mut hasher, &inputs.dependency_digests);
    Ok(Sha256Hex(hasher.finalize_hex()))
}

pub(crate) fn hash_optional_digest(hasher: &mut handroll::Sha256, digest: Option<&Sha256Hex>) {
    match digest {
        Some(value) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(hasher, value.as_str());
        }
        None => hasher.update(&[0]),
    }
}

pub(crate) fn hash_str_map(hasher: &mut handroll::Sha256, map: &BTreeMap<String, String>) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (key, value) in map {
        hash_len_prefixed_str(hasher, key);
        hash_len_prefixed_str(hasher, value);
    }
}

pub(crate) fn hash_digest_map(hasher: &mut handroll::Sha256, map: &BTreeMap<String, Sha256Hex>) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (key, digest) in map {
        hash_len_prefixed_str(hasher, key);
        hash_len_prefixed_str(hasher, digest.as_str());
    }
}
