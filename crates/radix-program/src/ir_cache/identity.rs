//! Package, logical module, tier, and profile identity types for the v1 IR cache store.

use serde::{Deserialize, Serialize};

use super::{StoreContractError, hash_len_prefixed_str, validate_non_empty_field};

/// Distinct identity of a resolved package instance.
///
/// `source_id` differentiates separate provider instances even when `name` and `version` match
/// (for example a built-in provider, a lock-pinned registry instance, or a local path override),
/// ensuring distinct provider instances never alias inside the store.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageInstanceId {
    /// Declared package name.
    pub name: String,
    /// Declared package version text.
    pub version: String,
    /// Explicit instance/source discriminator (for example `"root"`, `"builtin"`, or `"lock:..."`).
    pub source_id: String,
}

impl PackageInstanceId {
    /// Construct and validate a [`PackageInstanceId`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidIdentity`] if any component is empty or contains NUL.
    pub fn new(
        name: impl Into<String>,
        version: impl Into<String>,
        source_id: impl Into<String>,
    ) -> Result<Self, StoreContractError> {
        let id = Self {
            name: name.into(),
            version: version.into(),
            source_id: source_id.into(),
        };
        id.validate()?;
        Ok(id)
    }

    /// Validate that all identity components are non-empty and free of NUL bytes.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidIdentity`] when any component is invalid.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        validate_non_empty_field("package.name", &self.name)?;
        validate_non_empty_field("package.version", &self.version)?;
        validate_non_empty_field("package.source_id", &self.source_id)
    }

    /// Human-readable diagnostic label (not used as a hash framing delimiter).
    pub fn canonical_label(&self) -> String {
        format!("{}@{}#{}", self.name, self.version, self.source_id)
    }

    pub(crate) fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.name);
        hash_len_prefixed_str(hasher, &self.version);
        hash_len_prefixed_str(hasher, &self.source_id);
    }
}

/// Canonical identity of one logical module within a package instance.
///
/// Identity is scoped by `(package, source_path)` where `source_path` is a normalized,
/// forward-slash package-relative path distinct from display/module names. Same-basename modules
/// in different subdirectories (such as `src/a/util.fab` vs `src/b/util.fab`) and identically
/// pathed modules in distinct provider instances never alias.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogicalModuleId {
    /// Owning package instance.
    pub package: PackageInstanceId,
    /// Normalized resolved source path relative to the package root, using `/` separators.
    pub source_path: String,
}

impl LogicalModuleId {
    /// Construct and validate a [`LogicalModuleId`] from an already-normalized source path.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidIdentity`] or [`StoreContractError::UnnormalizedPath`]
    /// if the package instance or source path is invalid.
    pub fn new(
        package: PackageInstanceId,
        source_path: impl Into<String>,
    ) -> Result<Self, StoreContractError> {
        let id = Self {
            package,
            source_path: source_path.into(),
        };
        id.validate("module.source_path")?;
        Ok(id)
    }

    /// Construct a [`LogicalModuleId`] by normalizing a raw relative path string first.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if the package instance is invalid or `raw_path` cannot be
    /// normalized into a safe package-relative path.
    pub fn from_raw_path(
        package: PackageInstanceId,
        raw_path: &str,
    ) -> Result<Self, StoreContractError> {
        let normalized = normalize_source_path(raw_path)?;
        Self::new(package, normalized)
    }

    /// Validate package instance fields and that `source_path` is strictly normalized.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidIdentity`] or [`StoreContractError::UnnormalizedPath`].
    pub fn validate(&self, path_field: &'static str) -> Result<(), StoreContractError> {
        self.package.validate()?;
        validate_normalized_source_path(path_field, &self.source_path)
    }

    /// Human-readable diagnostic label combining package instance and source path.
    pub fn canonical_label(&self) -> String {
        format!("{}:{}", self.package.canonical_label(), self.source_path)
    }

    pub(crate) fn hash_into(&self, hasher: &mut handroll::Sha256) {
        self.package.hash_into(hasher);
        hash_len_prefixed_str(hasher, &self.source_path);
    }
}

/// Normalize a relative source path to canonical forward-slash form.
///
/// Backslashes are converted to `/`, `.` and repeated slashes are collapsed, and internal `..`
/// segments pop a preceding normal segment. Empty paths, absolute paths, NUL bytes, and `..`
/// escaping above the package root are rejected.
///
/// # Errors
///
/// Returns [`StoreContractError::UnnormalizedPath`] when `raw` cannot represent a safe,
/// non-empty package-relative path.
pub fn normalize_source_path(raw: &str) -> Result<String, StoreContractError> {
    if raw.is_empty() || raw.contains('\0') {
        return Err(StoreContractError::UnnormalizedPath {
            field: "source_path",
            path: raw.to_owned(),
        });
    }
    let slash_normalized = raw.replace('\\', "/");
    if slash_normalized.starts_with('/') {
        return Err(StoreContractError::UnnormalizedPath {
            field: "source_path",
            path: raw.to_owned(),
        });
    }
    let mut parts: Vec<&str> = Vec::new();
    for segment in slash_normalized.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(StoreContractError::UnnormalizedPath {
                        field: "source_path",
                        path: raw.to_owned(),
                    });
                }
            }
            normal => parts.push(normal),
        }
    }
    if parts.is_empty() {
        return Err(StoreContractError::UnnormalizedPath {
            field: "source_path",
            path: raw.to_owned(),
        });
    }
    Ok(parts.join("/"))
}

/// Verify that `path` is already in strict canonical forward-slash package-relative form.
///
/// Rejects empty paths, NUL bytes, backslashes, leading or trailing slashes, repeated slashes,
/// `.` segments, and `..` segments.
///
/// # Errors
///
/// Returns [`StoreContractError::UnnormalizedPath`] if `path` is not already normalized.
pub fn validate_normalized_source_path(
    field: &'static str,
    path: &str,
) -> Result<(), StoreContractError> {
    if path.is_empty()
        || path.contains('\0')
        || path.contains('\\')
        || path.starts_with('/')
        || path.ends_with('/')
    {
        return Err(StoreContractError::UnnormalizedPath {
            field,
            path: path.to_owned(),
        });
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(StoreContractError::UnnormalizedPath {
                field,
                path: path.to_owned(),
            });
        }
    }
    Ok(())
}

/// Materializable artifact tier in the local IR cache store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArtifactTier {
    /// Portable declaration/interface snapshot.
    Iface,
    /// Portable high-level IR.
    Hir,
    /// Portable mid-level IR.
    Mir,
    /// Portable algebraic/differentiation IR.
    Air,
    /// Portable low-level IR.
    Lir,
    /// Portable kernel IR.
    Kir,
}

impl ArtifactTier {
    /// Canonical lowercase tier name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Iface => "iface",
            Self::Hir => "hir",
            Self::Mir => "mir",
            Self::Air => "air",
            Self::Lir => "lir",
            Self::Kir => "kir",
        }
    }

    pub(crate) const fn tag_byte(self) -> u8 {
        match self {
            Self::Iface => 1,
            Self::Hir => 2,
            Self::Mir => 3,
            Self::Air => 4,
            Self::Lir => 5,
            Self::Kir => 6,
        }
    }
}

/// Whether an artifact payload embeds transitive carried provider units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderCarriageMode {
    /// Self-contained payload embedding carried provider units.
    IncludeCarried,
    /// Per-module payload omitting carried provider bodies; caller supplies fresh providers.
    OmitCarried,
    /// Tier does not embed carried provider units.
    NotApplicable,
}

impl ProviderCarriageMode {
    pub(crate) const fn tag_byte(self) -> u8 {
        match self {
            Self::IncludeCarried => 1,
            Self::OmitCarried => 2,
            Self::NotApplicable => 3,
        }
    }
}

/// Compile-time initializer handling mode for HIR materialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HirInitMode {
    /// Ordinary analysis evaluating initializers eagerly under the active policy.
    Eager,
    /// Imported `praefixum` initializers remain deferred for downstream evaluation.
    DeferredImportedPraefixum,
    /// Authored constant forms are preserved without folding away initializer definitions.
    KeepAuthoredConstants,
}

impl HirInitMode {
    pub(crate) const fn tag_byte(self) -> u8 {
        match self {
            Self::Eager => 1,
            Self::DeferredImportedPraefixum => 2,
            Self::KeepAuthoredConstants => 3,
        }
    }
}

/// Complete tier profile distinguishing schema version, provider carriage mode, and tier policy.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierProfile {
    /// Payload schema version within the owning tier (must be `>= 1`).
    pub schema_version: u32,
    /// Whether transitive carried provider units are embedded in this payload.
    pub provider_carriage: ProviderCarriageMode,
    /// Tier-specific lowering, transform, or target-profile discriminants.
    pub policy: TierPolicy,
}

impl TierProfile {
    /// Return the [`ArtifactTier`] implied by this profile's [`TierPolicy`].
    pub const fn tier(&self) -> ArtifactTier {
        self.policy.tier()
    }

    /// Validate schema version and tier policy fields.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidSchemaVersion`] if `schema_version == 0`, or
    /// [`StoreContractError::InvalidIdentity`] if a required profile string is empty or invalid.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version == 0 {
            return Err(StoreContractError::InvalidSchemaVersion {
                detail: "tier profile schema_version must be >= 1".to_owned(),
            });
        }
        self.policy.validate()
    }

    /// Canonical compact JSON key uniquely identifying this profile.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidEncoding`] if serialization fails.
    pub fn canonical_key(&self) -> Result<String, StoreContractError> {
        serde_json::to_string(self).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    pub(crate) fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&self.schema_version.to_be_bytes());
        hasher.update(&[self.provider_carriage.tag_byte()]);
        self.policy.hash_into(hasher);
    }
}

/// Tier-specific policy discriminants separating incompatible materializations of the same module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TierPolicy {
    /// Interface snapshot policy.
    Iface {
        /// Whether locale/reader metadata participates in the interface snapshot.
        include_locale_metadata: bool,
    },
    /// HIR policy discriminants.
    Hir {
        /// Whether host-float widening was applied for an external emitter.
        host_float_widen: bool,
        /// Initializer evaluation/retention mode.
        init_mode: HirInitMode,
    },
    /// MIR lowering policy discriminants.
    Mir {
        /// Whether kernels lower for a device rather than as plain host functions.
        device_kernels: bool,
        /// Whether eligible kernel helpers are inferred and materialized.
        infer_kernel_helpers: bool,
        /// Whether default `numerus` walks guard `i64` carrier edges.
        range_guard_i64_edges: bool,
    },
    /// AIR transform/materialization policy.
    Air {
        /// Explicit AIR transform profile identifier (for example `"canonical"`).
        transform_profile: String,
    },
    /// LIR target/host profile.
    Lir {
        /// Explicit LIR host/abstract-target identifier (for example `"clif-host"`).
        host_profile: String,
    },
    /// KIR logical or target-shaped profile.
    Kir {
        /// Explicit KIR profile identifier (for example `"logical"`).
        kir_profile: String,
    },
}

impl TierPolicy {
    /// Return the [`ArtifactTier`] owned by this policy variant.
    pub const fn tier(&self) -> ArtifactTier {
        match self {
            Self::Iface { .. } => ArtifactTier::Iface,
            Self::Hir { .. } => ArtifactTier::Hir,
            Self::Mir { .. } => ArtifactTier::Mir,
            Self::Air { .. } => ArtifactTier::Air,
            Self::Lir { .. } => ArtifactTier::Lir,
            Self::Kir { .. } => ArtifactTier::Kir,
        }
    }

    /// Validate string discriminants carried by this policy variant.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidIdentity`] if a required profile string is empty or
    /// contains NUL bytes.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        match self {
            Self::Iface { .. } | Self::Hir { .. } | Self::Mir { .. } => Ok(()),
            Self::Air { transform_profile } => {
                validate_non_empty_field("profile.policy.transform_profile", transform_profile)
            }
            Self::Lir { host_profile } => {
                validate_non_empty_field("profile.policy.host_profile", host_profile)
            }
            Self::Kir { kir_profile } => {
                validate_non_empty_field("profile.policy.kir_profile", kir_profile)
            }
        }
    }

    pub(crate) fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&[self.tier().tag_byte()]);
        match self {
            Self::Iface {
                include_locale_metadata,
            } => {
                hasher.update(&[u8::from(*include_locale_metadata)]);
            }
            Self::Hir {
                host_float_widen,
                init_mode,
            } => {
                hasher.update(&[u8::from(*host_float_widen), init_mode.tag_byte()]);
            }
            Self::Mir {
                device_kernels,
                infer_kernel_helpers,
                range_guard_i64_edges,
            } => {
                hasher.update(&[
                    u8::from(*device_kernels),
                    u8::from(*infer_kernel_helpers),
                    u8::from(*range_guard_i64_edges),
                ]);
            }
            Self::Air { transform_profile } => hash_len_prefixed_str(hasher, transform_profile),
            Self::Lir { host_profile } => hash_len_prefixed_str(hasher, host_profile),
            Self::Kir { kir_profile } => hash_len_prefixed_str(hasher, kir_profile),
        }
    }
}
