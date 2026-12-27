//! Versioned imported-reference and relocation records for the local v1 IR cache store.
//!
//! Numeric `DefId` and `TypeId` values are meaningful only inside the single arena snapshot that
//! allocated them; equal numbers in two independent arenas never imply equal definitions. This
//! module defines internal cache metadata that lets a consumer-local reference find its exact
//! target inside a current provider snapshot or across a body-only / reordered provider rebuild.
//!
//! Two binding modes are strictly distinguished:
//!
//! - [`ReferenceBindingMode::ExactSnapshot`] pins a numeric local ID to ONE immutable provider
//!   artifact snapshot digest and never matches any other snapshot or union of numeric IDs.
//! - [`ReferenceBindingMode::Relocatable`] carries a [`CanonicalTargetDescriptor`] keyed by
//!   provider package instance, logical module, declaration kind, owner path, canonical name,
//!   optional disambiguator, and expected semantic contract digest.
//!
//! Enum variants are represented explicitly (`declaration_kind = Variant`,
//! `owner_path = [enum_name]`, `canonical_name = variant_name`). Compiler-synthesized targets
//! without stable canonical identities are classified as
//! [`RelocationEligibility::RequiresFreshAnalysis`] and always fail closed during resolution.
//!
//! These records live strictly in internal `ir_cache` metadata and do not modify the public
//! `radix-hir-fhir` `SCHEMA_VERSION`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use super::declaration_summary::{
    DeclarationSummary, DeclarationSummaryError, SummaryExport, SummaryExportKind,
};
use super::{
    LogicalModuleId, PackageInstanceId, PayloadDigest, Sha256Hex, StoreContractError,
    hash_len_prefixed_str, validate_non_empty_field,
};

/// Schema version of the internal v1 imported-reference relocation table format.
pub const RELOCATION_SCHEMA_VERSION: u32 = 1;

const RELOCATION_TABLE_DOMAIN_V1: &[u8] = b"faber.ir-cache.relocation-table.v1\0";
const CONTRACT_DIGEST_DOMAIN_V1: &[u8] = b"faber.ir-cache.relocation-contract.v1\0";

/// Typed error returned while constructing, validating, encoding, or decoding relocation tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelocationError {
    /// Serialized relocation table omitted the required `schema_version` field.
    MissingSchemaVersion,
    /// Serialized relocation table carried a malformed `schema_version` value.
    InvalidSchemaVersion {
        /// Human-readable description of the malformed version value.
        detail: String,
    },
    /// Serialized relocation table carried an unsupported schema version.
    UnsupportedSchemaVersion {
        /// Schema version found in the input.
        found: u32,
        /// Schema version expected by this reader ([`RELOCATION_SCHEMA_VERSION`]).
        expected: u32,
    },
    /// Recorded table integrity digest did not match the digest recomputed over its contents.
    DigestMismatch {
        /// Digest recorded on the table.
        expected: Sha256Hex,
        /// Digest recomputed from the table payload.
        found: Sha256Hex,
    },
    /// Underlying store identity, digest, or JSON encoding validation failed.
    Contract(StoreContractError),
    /// Two records inside one table claimed the same consumer-local `(id_space, local_id)`.
    DuplicateConsumerRef {
        /// Conflicting consumer-local reference coordinate.
        consumer_ref: ConsumerRefId,
    },
    /// Table records were not strictly sorted by `(id_space, consumer_local_id)`.
    UnsortedRecords,
    /// A relocation record or provider export violated a structural invariant.
    InvalidRecord {
        /// Human-readable description of the invariant violation.
        detail: String,
    },
    /// Building provider exports from a [`DeclarationSummary`] failed validation or encoding.
    Summary(DeclarationSummaryError),
}

impl fmt::Display for RelocationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSchemaVersion => {
                f.write_str("relocation table is missing required `schema_version`")
            }
            Self::InvalidSchemaVersion { detail } => {
                write!(f, "invalid relocation table `schema_version`: {detail}")
            }
            Self::UnsupportedSchemaVersion { found, expected } => write!(
                f,
                "unsupported relocation table schema version {found} (expected {expected})"
            ),
            Self::DigestMismatch { expected, found } => write!(
                f,
                "relocation table digest mismatch: expected `{expected}`, found `{found}`"
            ),
            Self::Contract(err) => write!(f, "{err}"),
            Self::DuplicateConsumerRef { consumer_ref } => write!(
                f,
                "duplicate consumer reference `{}` in relocation table",
                consumer_ref.canonical_label()
            ),
            Self::UnsortedRecords => {
                f.write_str("relocation table records are not in canonical sorted order")
            }
            Self::InvalidRecord { detail } => write!(f, "invalid relocation record: {detail}"),
            Self::Summary(err) => write!(f, "relocation summary error: {err}"),
        }
    }
}

impl std::error::Error for RelocationError {}

impl From<StoreContractError> for RelocationError {
    fn from(value: StoreContractError) -> Self {
        Self::Contract(value)
    }
}

impl From<DeclarationSummaryError> for RelocationError {
    fn from(value: DeclarationSummaryError) -> Self {
        Self::Summary(value)
    }
}

/// Numeric arena ID space for a local reference inside a consumer or provider module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalIdSpace {
    /// Local definition table index (`DefId`).
    DefId,
    /// Local type table index (`TypeId`).
    TypeId,
}

impl LocalIdSpace {
    /// Canonical lowercase name of this ID space.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DefId => "def_id",
            Self::TypeId => "type_id",
        }
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::DefId => 1,
            Self::TypeId => 2,
        }
    }
}

/// Typed key identifying one numeric local reference within its arena ID space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsumerRefId {
    /// Arena ID space (`def_id` or `type_id`).
    pub id_space: LocalIdSpace,
    /// Raw numeric ID within `id_space`.
    pub local_id: u32,
}

impl ConsumerRefId {
    /// Construct a new [`ConsumerRefId`].
    #[must_use]
    pub const fn new(id_space: LocalIdSpace, local_id: u32) -> Self {
        Self { id_space, local_id }
    }

    /// Construct a `DefId` reference key.
    #[must_use]
    pub const fn def_id(local_id: u32) -> Self {
        Self::new(LocalIdSpace::DefId, local_id)
    }

    /// Construct a `TypeId` reference key.
    #[must_use]
    pub const fn type_id(local_id: u32) -> Self {
        Self::new(LocalIdSpace::TypeId, local_id)
    }

    /// Human-readable label for diagnostics.
    #[must_use]
    pub fn canonical_label(self) -> String {
        format!("{}:{}", self.id_space.as_str(), self.local_id)
    }
}

/// Declaration category carried by a [`CanonicalTargetDescriptor`] or [`ProviderExportEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelocationDeclKind {
    /// Exported free function or callable declaration.
    Function,
    /// Method declared on a struct, enum, or interface (`owner_path` non-empty).
    Method,
    /// Exported struct (`genus`) declaration.
    Struct,
    /// Exported enum or union (`ordo` / `discretio`) declaration.
    Enum,
    /// Variant of an enum or union (`owner_path = [enum_name]`).
    Variant,
    /// Exported interface/contract (`implendum`) declaration.
    Interface,
    /// Exported computational space (`spatium`) declaration.
    Space,
    /// Coordinate axis on a computational space (`owner_path` non-empty).
    Axis,
    /// Exported transparent type alias (`typus`).
    TypeAlias,
    /// Exported constant / `praefixum` binding.
    Const,
    /// Field on a struct, shared union section, or enum variant (`owner_path` non-empty).
    Field,
    /// Served `@ ad` route entry.
    Route,
    /// Compiler-synthesized or generated declaration.
    Synthetic,
}

impl RelocationDeclKind {
    /// Canonical lowercase label for diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Function => "function",
            Self::Method => "method",
            Self::Struct => "struct",
            Self::Enum => "enum",
            Self::Variant => "variant",
            Self::Interface => "interface",
            Self::Space => "space",
            Self::Axis => "axis",
            Self::TypeAlias => "type_alias",
            Self::Const => "const",
            Self::Field => "field",
            Self::Route => "route",
            Self::Synthetic => "synthetic",
        }
    }

    /// Returns `true` when this kind represents a member that requires a non-empty `owner_path`.
    #[must_use]
    pub const fn requires_owner_path(self) -> bool {
        matches!(
            self,
            Self::Method | Self::Variant | Self::Field | Self::Axis
        )
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::Function => 1,
            Self::Method => 2,
            Self::Struct => 3,
            Self::Enum => 4,
            Self::Variant => 5,
            Self::Interface => 6,
            Self::TypeAlias => 7,
            Self::Const => 8,
            Self::Field => 9,
            Self::Route => 10,
            Self::Synthetic => 11,
            Self::Space => 12,
            Self::Axis => 13,
        }
    }
}

/// Classification for compiler-synthesized or generated targets.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SyntheticTargetKind {
    /// Generated companion deterministically tied to a canonical owner declaration (for example
    /// `backward`, `forward_saved`, or `saves_bundle`).
    GeneratedCompanion {
        /// Stable companion role label.
        role: String,
    },
    /// Synthesized reference without a stable canonical identity across rebuilds.
    Unidentifiable {
        /// Human-readable reason no stable identity could be assigned.
        detail: String,
    },
}

impl SyntheticTargetKind {
    fn validate(&self) -> Result<(), RelocationError> {
        match self {
            Self::GeneratedCompanion { role } => {
                validate_non_empty_field("relocation.synthetic_kind.role", role)?;
                Ok(())
            }
            Self::Unidentifiable { detail } => {
                validate_non_empty_field("relocation.synthetic_kind.detail", detail)?;
                Ok(())
            }
        }
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::GeneratedCompanion { role } => {
                hasher.update(&[1]);
                hash_len_prefixed_str(hasher, role);
            }
            Self::Unidentifiable { detail } => {
                hasher.update(&[2]);
                hash_len_prefixed_str(hasher, detail);
            }
        }
    }
}

/// Typed reason a reference cannot be safely relocated and requires fresh analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelocationIneligibilityReason {
    /// Synthesized/compiler-generated target has no stable canonical identity.
    SyntheticTargetUnidentifiable,
}

/// Whether a [`CanonicalTargetDescriptor`] is eligible for relocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "status", content = "reason", rename_all = "snake_case")]
pub enum RelocationEligibility {
    /// Descriptor carries a stable canonical target identity and contract digest.
    Eligible,
    /// Descriptor must fail closed and trigger fresh analysis.
    RequiresFreshAnalysis(RelocationIneligibilityReason),
}

impl RelocationEligibility {
    /// Returns `true` only when the target is eligible for relocation.
    #[must_use]
    pub const fn is_eligible(self) -> bool {
        matches!(self, Self::Eligible)
    }
}

/// Arena-independent semantic descriptor identifying one declaration or member in a provider.
///
/// Survives provider declaration reordering and body-only rebuilds whenever the provider's
/// semantic contract digest still matches `expected_contract_digest`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalTargetDescriptor {
    /// Owning provider package instance (distinguishes identical names/versions from different sources).
    pub provider_package: PackageInstanceId,
    /// Owning provider logical module within `provider_package`.
    pub provider_module: LogicalModuleId,
    /// Declaration or member category.
    pub declaration_kind: RelocationDeclKind,
    /// Owning type/declaration path (`[]` for top-level items; `[TypeName]` for methods/fields/variants).
    pub owner_path: Vec<String>,
    /// Canonical declaration or member name (without consumer import alias).
    pub canonical_name: String,
    /// Optional disambiguator (for example overload, impl, or variant discriminator).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disambiguator: Option<String>,
    /// Expected semantic contract / signature digest of the target declaration or member.
    pub expected_contract_digest: Sha256Hex,
    /// Optional synthetic/generated target classification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthetic_kind: Option<SyntheticTargetKind>,
}

impl CanonicalTargetDescriptor {
    /// Construct a descriptor for an enum variant (`owner_path = [enum_name]`).
    #[must_use]
    pub fn enum_variant(
        provider_package: PackageInstanceId,
        provider_module: LogicalModuleId,
        enum_name: impl Into<String>,
        variant_name: impl Into<String>,
        disambiguator: Option<String>,
        expected_contract_digest: Sha256Hex,
    ) -> Self {
        Self {
            provider_package,
            provider_module,
            declaration_kind: RelocationDeclKind::Variant,
            owner_path: vec![enum_name.into()],
            canonical_name: variant_name.into(),
            disambiguator,
            expected_contract_digest,
            synthetic_kind: None,
        }
    }

    /// Construct a fail-closed descriptor for an unidentifiable synthetic/compiler-generated target.
    #[must_use]
    pub fn unidentifiable_synthetic(
        provider_package: PackageInstanceId,
        provider_module: LogicalModuleId,
        canonical_name: impl Into<String>,
        detail: impl Into<String>,
        expected_contract_digest: Sha256Hex,
    ) -> Self {
        Self {
            provider_package,
            provider_module,
            declaration_kind: RelocationDeclKind::Synthetic,
            owner_path: Vec::new(),
            canonical_name: canonical_name.into(),
            disambiguator: None,
            expected_contract_digest,
            synthetic_kind: Some(SyntheticTargetKind::Unidentifiable {
                detail: detail.into(),
            }),
        }
    }

    /// Determine whether this descriptor is eligible for relocation or must fail closed.
    #[must_use]
    pub fn eligibility(&self) -> RelocationEligibility {
        match (self.declaration_kind, self.synthetic_kind.as_ref()) {
            (
                RelocationDeclKind::Synthetic,
                None | Some(SyntheticTargetKind::Unidentifiable { .. }),
            )
            | (_, Some(SyntheticTargetKind::Unidentifiable { .. })) => {
                RelocationEligibility::RequiresFreshAnalysis(
                    RelocationIneligibilityReason::SyntheticTargetUnidentifiable,
                )
            }
            _ => RelocationEligibility::Eligible,
        }
    }

    /// Canonical export lookup key within the provider module.
    #[must_use]
    pub fn export_key(&self) -> CanonicalExportKey {
        CanonicalExportKey {
            declaration_kind: self.declaration_kind,
            owner_path: self.owner_path.clone(),
            canonical_name: self.canonical_name.clone(),
            disambiguator: self.disambiguator.clone(),
        }
    }

    /// Human-readable canonical target label (independent of consumer import alias).
    #[must_use]
    pub fn canonical_label(&self) -> String {
        let qualified = if self.owner_path.is_empty() {
            self.canonical_name.clone()
        } else {
            format!("{}::{}", self.owner_path.join("::"), self.canonical_name)
        };
        match &self.disambiguator {
            Some(disambig) => format!(
                "{}::{}:{}[{disambig}]",
                self.provider_module.canonical_label(),
                self.declaration_kind.as_str(),
                qualified
            ),
            None => format!(
                "{}::{}:{}",
                self.provider_module.canonical_label(),
                self.declaration_kind.as_str(),
                qualified
            ),
        }
    }

    /// Validate all identity, path, owner, disambiguator, and digest invariants.
    ///
    /// # Errors
    ///
    /// Returns [`RelocationError`] if any field is empty, contains NUL bytes, has an invalid
    /// digest, mismatches package instance ownership, or omits a required `owner_path`.
    pub fn validate(&self) -> Result<(), RelocationError> {
        self.provider_package.validate()?;
        self.provider_module
            .validate("relocation.provider_module.source_path")?;
        if self.provider_module.package != self.provider_package {
            return Err(RelocationError::InvalidRecord {
                detail: format!(
                    "descriptor provider_module package `{}` does not match provider_package `{}`",
                    self.provider_module.package.canonical_label(),
                    self.provider_package.canonical_label()
                ),
            });
        }
        if self.declaration_kind.requires_owner_path() && self.owner_path.is_empty() {
            return Err(RelocationError::InvalidRecord {
                detail: format!(
                    "declaration kind `{}` requires a non-empty owner_path",
                    self.declaration_kind.as_str()
                ),
            });
        }
        for segment in &self.owner_path {
            validate_non_empty_field("relocation.owner_path.segment", segment)?;
        }
        validate_non_empty_field("relocation.canonical_name", &self.canonical_name)?;
        if let Some(disambiguator) = &self.disambiguator {
            validate_non_empty_field("relocation.disambiguator", disambiguator)?;
        }
        self.expected_contract_digest
            .validate("relocation.expected_contract_digest")?;
        if let Some(synthetic_kind) = &self.synthetic_kind {
            synthetic_kind.validate()?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        self.provider_package.hash_into(hasher);
        self.provider_module.hash_into(hasher);
        hasher.update(&[self.declaration_kind.tag_byte()]);
        hasher.update(&(self.owner_path.len() as u64).to_be_bytes());
        for segment in &self.owner_path {
            hash_len_prefixed_str(hasher, segment);
        }
        hash_len_prefixed_str(hasher, &self.canonical_name);
        hash_optional_str(hasher, self.disambiguator.as_deref());
        hash_len_prefixed_str(hasher, self.expected_contract_digest.as_str());
        match &self.synthetic_kind {
            Some(kind) => {
                hasher.update(&[1]);
                kind.hash_into(hasher);
            }
            None => hasher.update(&[0]),
        }
    }
}

/// Strictly distinguished binding mode for an imported consumer reference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReferenceBindingMode {
    /// Pins a local numeric `DefId` / `TypeId` strictly to ONE immutable provider artifact snapshot.
    ///
    /// Never valid against any other snapshot digest or merged numeric ID space.
    ExactSnapshot {
        /// Owning provider package instance.
        provider_package: PackageInstanceId,
        /// Owning provider logical module inside `provider_package`.
        provider_module: LogicalModuleId,
        /// Exact content digest of the single immutable provider artifact snapshot.
        provider_artifact_digest: PayloadDigest,
        /// Provider-local numeric `DefId` / `TypeId` inside that exact snapshot.
        provider_local_id: u32,
    },
    /// Relocatable binding resolved via canonical semantic identity and expected contract digest.
    ///
    /// Survives provider declaration reordering or body-only rebuilds while contracts stay equal.
    Relocatable(CanonicalTargetDescriptor),
}

impl ReferenceBindingMode {
    /// Borrow the owning provider [`LogicalModuleId`] for this binding.
    #[must_use]
    pub const fn provider_module(&self) -> &LogicalModuleId {
        match self {
            Self::ExactSnapshot {
                provider_module, ..
            } => provider_module,
            Self::Relocatable(descriptor) => &descriptor.provider_module,
        }
    }

    /// Borrow the owning provider [`PackageInstanceId`] for this binding.
    #[must_use]
    pub const fn provider_package(&self) -> &PackageInstanceId {
        match self {
            Self::ExactSnapshot {
                provider_package, ..
            } => provider_package,
            Self::Relocatable(descriptor) => &descriptor.provider_package,
        }
    }

    /// Return relocation eligibility for this binding.
    #[must_use]
    pub fn eligibility(&self) -> RelocationEligibility {
        match self {
            Self::ExactSnapshot { .. } => RelocationEligibility::Eligible,
            Self::Relocatable(descriptor) => descriptor.eligibility(),
        }
    }

    fn validate(&self) -> Result<(), RelocationError> {
        match self {
            Self::ExactSnapshot {
                provider_package,
                provider_module,
                provider_artifact_digest,
                ..
            } => {
                provider_package.validate()?;
                provider_module.validate("relocation.exact.provider_module.source_path")?;
                if &provider_module.package != provider_package {
                    return Err(RelocationError::InvalidRecord {
                        detail: format!(
                            "exact-snapshot provider_module package `{}` does not match provider_package `{}`",
                            provider_module.package.canonical_label(),
                            provider_package.canonical_label()
                        ),
                    });
                }
                provider_artifact_digest.validate("relocation.exact.provider_artifact_digest")?;
                Ok(())
            }
            Self::Relocatable(descriptor) => descriptor.validate(),
        }
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::ExactSnapshot {
                provider_package,
                provider_module,
                provider_artifact_digest,
                provider_local_id,
            } => {
                hasher.update(&[1]);
                provider_package.hash_into(hasher);
                provider_module.hash_into(hasher);
                hash_payload_digest(hasher, provider_artifact_digest);
                hasher.update(&provider_local_id.to_be_bytes());
            }
            Self::Relocatable(descriptor) => {
                hasher.update(&[2]);
                descriptor.hash_into(hasher);
            }
        }
    }
}

/// One consumer-local imported reference record inside an [`ImportedReferenceTable`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportedReferenceRecord {
    /// Local arena ID space (`def_id` or `type_id`).
    pub id_space: LocalIdSpace,
    /// Consumer-local numeric reference ID inside `id_space`.
    pub consumer_local_id: u32,
    /// Optional local import alias spelling observed at the consumer site (informational only;
    /// never participates in canonical provider identity or equality).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import_alias: Option<String>,
    /// Exact-snapshot or relocatable binding rule for this reference.
    pub binding: ReferenceBindingMode,
}

impl ImportedReferenceRecord {
    /// Return the typed consumer-local reference key for this record.
    #[must_use]
    pub const fn consumer_ref(&self) -> ConsumerRefId {
        ConsumerRefId::new(self.id_space, self.consumer_local_id)
    }

    fn validate(&self) -> Result<(), RelocationError> {
        if let Some(alias) = &self.import_alias {
            validate_non_empty_field("relocation.import_alias", alias)?;
        }
        self.binding.validate()
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&[self.id_space.tag_byte()]);
        hasher.update(&self.consumer_local_id.to_be_bytes());
        hash_optional_str(hasher, self.import_alias.as_deref());
        self.binding.hash_into(hasher);
    }
}

/// Versioned, integrity-digested table of imported references for one consumer module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportedReferenceTable {
    /// Schema version (must equal [`RELOCATION_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Owning consumer module identity.
    pub consumer_module: LogicalModuleId,
    /// Records strictly sorted and unique by `(id_space, consumer_local_id)`.
    pub records: Vec<ImportedReferenceRecord>,
    /// Domain-separated SHA-256 integrity digest over all fields except `digest`.
    pub digest: Sha256Hex,
}

impl ImportedReferenceTable {
    /// Construct, canonically sort, validate, and digest a new [`ImportedReferenceTable`].
    ///
    /// # Errors
    ///
    /// Returns [`RelocationError`] on invalid identities/digests or duplicate consumer-local IDs.
    pub fn new(
        consumer_module: LogicalModuleId,
        mut records: Vec<ImportedReferenceRecord>,
    ) -> Result<Self, RelocationError> {
        consumer_module.validate("relocation.consumer_module.source_path")?;
        records.sort_by_key(ImportedReferenceRecord::consumer_ref);
        let mut table = Self {
            schema_version: RELOCATION_SCHEMA_VERSION,
            consumer_module,
            records,
            digest: Sha256Hex::of_bytes(b""),
        };
        table.check_records_sorted_unique_and_valid()?;
        table.digest = table.compute_digest();
        Ok(table)
    }

    /// Compute the deterministic domain-separated SHA-256 digest of this table's contents.
    #[must_use]
    pub fn compute_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(RELOCATION_TABLE_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        self.consumer_module.hash_into(&mut hasher);
        hasher.update(&(self.records.len() as u64).to_be_bytes());
        for record in &self.records {
            record.hash_into(&mut hasher);
        }
        Sha256Hex::from_hasher(hasher)
    }

    /// Validate schema version, consumer identity, record sorting/uniqueness, record fields, and
    /// integrity digest.
    ///
    /// # Errors
    ///
    /// Returns [`RelocationError`] for the first violated invariant.
    pub fn validate(&self) -> Result<(), RelocationError> {
        if self.schema_version != RELOCATION_SCHEMA_VERSION {
            return Err(RelocationError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: RELOCATION_SCHEMA_VERSION,
            });
        }
        self.consumer_module
            .validate("relocation.consumer_module.source_path")?;
        self.check_records_sorted_unique_and_valid()?;
        self.digest.validate("relocation.digest")?;
        let computed = self.compute_digest();
        if computed != self.digest {
            return Err(RelocationError::DigestMismatch {
                expected: self.digest.clone(),
                found: computed,
            });
        }
        Ok(())
    }

    /// Collect the canonical set of distinct provider modules referenced by this table,
    /// independent of consumer import aliases.
    #[must_use]
    pub fn canonical_provider_modules(&self) -> BTreeSet<LogicalModuleId> {
        self.records
            .iter()
            .map(|record| record.binding.provider_module().clone())
            .collect()
    }

    /// Serialize this relocation table to deterministic canonical JSON after validating invariants.
    ///
    /// # Errors
    ///
    /// Returns [`RelocationError`] if validation or JSON encoding fails.
    pub fn to_canonical_json(&self) -> Result<String, RelocationError> {
        self.validate()?;
        serde_json::to_string(self).map_err(|error| {
            RelocationError::Contract(StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })
        })
    }

    /// Deserialize and validate a canonical JSON [`ImportedReferenceTable`].
    ///
    /// Checks `schema_version` strictly before full struct decoding so older or future versions
    /// always report [`RelocationError::UnsupportedSchemaVersion`] even if fields differ.
    ///
    /// # Errors
    ///
    /// Returns [`RelocationError`] on missing/malformed/unsupported schema versions, unknown
    /// fields, malformed JSON, invariant violations, or digest mismatches.
    pub fn from_canonical_json(input: &str) -> Result<Self, RelocationError> {
        let value: serde_json::Value = serde_json::from_str(input).map_err(|error| {
            RelocationError::Contract(StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })
        })?;
        let object = value.as_object().ok_or_else(|| {
            RelocationError::Contract(StoreContractError::InvalidEncoding {
                detail: "relocation table root must be a JSON object".to_owned(),
            })
        })?;
        let raw_version = object
            .get("schema_version")
            .ok_or(RelocationError::MissingSchemaVersion)?;
        let version_u64 =
            raw_version
                .as_u64()
                .ok_or_else(|| RelocationError::InvalidSchemaVersion {
                    detail: format!("expected unsigned integer, found {raw_version}"),
                })?;
        let found =
            u32::try_from(version_u64).map_err(|_| RelocationError::InvalidSchemaVersion {
                detail: format!("schema_version {version_u64} exceeds u32::MAX"),
            })?;
        if found != RELOCATION_SCHEMA_VERSION {
            return Err(RelocationError::UnsupportedSchemaVersion {
                found,
                expected: RELOCATION_SCHEMA_VERSION,
            });
        }
        let table: Self = serde_json::from_value(value).map_err(|error| {
            RelocationError::Contract(StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })
        })?;
        table.validate()?;
        Ok(table)
    }

    fn check_records_sorted_unique_and_valid(&self) -> Result<(), RelocationError> {
        let mut prev: Option<ConsumerRefId> = None;
        for record in &self.records {
            let key = record.consumer_ref();
            if let Some(previous) = prev {
                if key == previous {
                    return Err(RelocationError::DuplicateConsumerRef { consumer_ref: key });
                }
                if key < previous {
                    return Err(RelocationError::UnsortedRecords);
                }
            }
            record.validate()?;
            prev = Some(key);
        }
        Ok(())
    }
}

/// Canonical export coordinate inside a single provider module (without package/module prefix).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalExportKey {
    /// Declaration or member category.
    pub declaration_kind: RelocationDeclKind,
    /// Owning declaration path (`[]` for top-level module items).
    pub owner_path: Vec<String>,
    /// Canonical declaration or member name.
    pub canonical_name: String,
    /// Optional disambiguator (for example overload/impl discriminator).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disambiguator: Option<String>,
}

impl CanonicalExportKey {
    /// Construct a top-level declaration export key.
    #[must_use]
    pub fn top_level(
        declaration_kind: RelocationDeclKind,
        canonical_name: impl Into<String>,
    ) -> Self {
        Self {
            declaration_kind,
            owner_path: Vec::new(),
            canonical_name: canonical_name.into(),
            disambiguator: None,
        }
    }

    /// Construct a member export key (method, field, or enum variant).
    #[must_use]
    pub fn member(
        declaration_kind: RelocationDeclKind,
        owner_path: Vec<String>,
        canonical_name: impl Into<String>,
    ) -> Self {
        Self {
            declaration_kind,
            owner_path,
            canonical_name: canonical_name.into(),
            disambiguator: None,
        }
    }
}

/// One exported declaration or member record supplied by a current/rebuilt provider snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderExportEntry {
    /// Declaration or member category.
    pub declaration_kind: RelocationDeclKind,
    /// Owning declaration path (`[]` for top-level items).
    pub owner_path: Vec<String>,
    /// Canonical declaration or member name.
    pub canonical_name: String,
    /// Optional disambiguator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disambiguator: Option<String>,
    /// Provider arena ID space (`def_id` or `type_id`).
    pub id_space: LocalIdSpace,
    /// Current provider-local numeric ID inside `id_space`.
    pub local_id: u32,
    /// Current semantic contract digest for this declaration or member.
    pub contract_digest: Sha256Hex,
    /// Optional synthetic target classification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthetic_kind: Option<SyntheticTargetKind>,
}

impl ProviderExportEntry {
    /// Validate this provider export entry.
    ///
    /// # Errors
    ///
    /// Returns [`RelocationError`] if any field is empty, contains NUL bytes, lacks required
    /// `owner_path`, or carries a malformed contract digest.
    pub fn validate(&self) -> Result<(), RelocationError> {
        if self.declaration_kind.requires_owner_path() && self.owner_path.is_empty() {
            return Err(RelocationError::InvalidRecord {
                detail: format!(
                    "provider export kind `{}` requires a non-empty owner_path",
                    self.declaration_kind.as_str()
                ),
            });
        }
        for segment in &self.owner_path {
            validate_non_empty_field("relocation.provider.owner_path.segment", segment)?;
        }
        validate_non_empty_field("relocation.provider.canonical_name", &self.canonical_name)?;
        if let Some(disambiguator) = &self.disambiguator {
            validate_non_empty_field("relocation.provider.disambiguator", disambiguator)?;
        }
        self.contract_digest
            .validate("relocation.provider.contract_digest")?;
        if let Some(synthetic_kind) = &self.synthetic_kind {
            synthetic_kind.validate()?;
        }
        Ok(())
    }

    fn matches_name_and_space(
        &self,
        owner_path: &[String],
        canonical_name: &str,
        disambiguator: Option<&str>,
        id_space: LocalIdSpace,
    ) -> bool {
        self.id_space == id_space
            && self.owner_path.as_slice() == owner_path
            && self.canonical_name == canonical_name
            && self.disambiguator.as_deref() == disambiguator
    }
}

/// Export index for one current/rebuilt provider module snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderModuleExports {
    /// Owning provider package instance.
    pub package: PackageInstanceId,
    /// Owning provider logical module.
    pub module: LogicalModuleId,
    /// Exact artifact snapshot digest of the loaded provider.
    pub snapshot_digest: PayloadDigest,
    /// Optional digest of the [`DeclarationSummary`] used to build this export table.
    pub summary_digest: Option<Sha256Hex>,
    /// Export entries available for relocatable resolution (retains duplicates so ambiguity fails closed).
    pub exports: Vec<ProviderExportEntry>,
    /// Provider-local numeric IDs valid inside `snapshot_digest` only.
    exact_local_ids: BTreeSet<ConsumerRefId>,
    /// Numeric local IDs within this single snapshot that collided across multiple exports.
    colliding_exact_ids: BTreeSet<ConsumerRefId>,
}

impl ProviderModuleExports {
    /// Create an empty export index for one provider module snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`RelocationError`] if identities, package ownership, or `snapshot_digest` are invalid.
    pub fn new(
        package: PackageInstanceId,
        module: LogicalModuleId,
        snapshot_digest: PayloadDigest,
    ) -> Result<Self, RelocationError> {
        package.validate()?;
        module.validate("relocation.provider.module.source_path")?;
        if module.package != package {
            return Err(RelocationError::InvalidRecord {
                detail: format!(
                    "provider module package `{}` does not match package `{}`",
                    module.package.canonical_label(),
                    package.canonical_label()
                ),
            });
        }
        snapshot_digest.validate("relocation.provider.snapshot_digest")?;
        Ok(Self {
            package,
            module,
            snapshot_digest,
            summary_digest: None,
            exports: Vec::new(),
            exact_local_ids: BTreeSet::new(),
            colliding_exact_ids: BTreeSet::new(),
        })
    }

    /// Add one relocatable export entry and register its snapshot-local numeric ID.
    ///
    /// If two distinct exports in this same snapshot claim the same `(id_space, local_id)`, that
    /// numeric ID is marked colliding so exact-snapshot lookup fails closed.
    ///
    /// # Errors
    ///
    /// Returns [`RelocationError`] if `entry` fails validation.
    pub fn insert_export(&mut self, entry: ProviderExportEntry) -> Result<(), RelocationError> {
        entry.validate()?;
        let local_key = ConsumerRefId::new(entry.id_space, entry.local_id);
        if !self.exact_local_ids.insert(local_key) {
            self.colliding_exact_ids.insert(local_key);
        }
        self.exports.push(entry);
        Ok(())
    }

    /// Register a snapshot-only numeric local ID (for non-relocatable exact-snapshot references).
    pub fn register_exact_local_id(&mut self, local_ref: ConsumerRefId) {
        self.exact_local_ids.insert(local_ref);
    }

    /// Explicitly mark a snapshot-local numeric ID as colliding so exact-snapshot lookup fails closed.
    pub fn mark_exact_local_id_colliding(&mut self, local_ref: ConsumerRefId) {
        self.exact_local_ids.insert(local_ref);
        self.colliding_exact_ids.insert(local_ref);
    }

    /// Build a [`ProviderModuleExports`] table from a validated [`DeclarationSummary`] and a
    /// map of canonical export keys to current arena-local `(id_space, local_id)` pairs.
    ///
    /// Declaration reordering changes arena-local IDs without changing the computed per-export
    /// contract digest, so relocatable references cleanly relocate to the new IDs. Any semantic
    /// change to a declaration's signature or layout changes its contract digest and triggers a
    /// deterministic [`RelocationMissReason::ContractDigestMismatch`].
    ///
    /// # Errors
    ///
    /// Returns [`RelocationError`] if summary validation, encoding, or entry validation fails.
    pub fn from_declaration_summary(
        summary: &DeclarationSummary,
        snapshot_digest: PayloadDigest,
        local_ids: &BTreeMap<CanonicalExportKey, ConsumerRefId>,
    ) -> Result<Self, RelocationError> {
        summary.validate()?;
        let mut table = Self::new(
            summary.module.package.clone(),
            summary.module.clone(),
            snapshot_digest,
        )?;
        table.summary_digest = Some(summary.digest()?);

        for export in summary.exports.values() {
            collect_export_entries(summary, export, local_ids, &mut table)?;
        }
        for route in summary.routes.values() {
            let key = CanonicalExportKey::top_level(RelocationDeclKind::Route, &route.route);
            if let Some(&local_ref) = local_ids.get(&key) {
                let digest = compute_contract_digest(&summary.module, &key, route)?;
                table.insert_export(ProviderExportEntry {
                    declaration_kind: RelocationDeclKind::Route,
                    owner_path: Vec::new(),
                    canonical_name: route.route.clone(),
                    disambiguator: None,
                    id_space: local_ref.id_space,
                    local_id: local_ref.local_id,
                    contract_digest: digest,
                    synthetic_kind: None,
                })?;
            }
        }
        Ok(table)
    }

    /// Returns `true` if `local_ref` is present in this snapshot's local ID table.
    #[must_use]
    pub fn contains_exact_local_id(&self, local_ref: ConsumerRefId) -> bool {
        self.exact_local_ids.contains(&local_ref)
    }
}

/// Collection of current/rebuilt provider module export tables keyed by
/// `(PackageInstanceId, LogicalModuleId)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProviderExportMap {
    providers: BTreeMap<(PackageInstanceId, LogicalModuleId), ProviderModuleExports>,
}

impl ProviderExportMap {
    /// Create an empty [`ProviderExportMap`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace a provider module snapshot export table.
    ///
    /// # Errors
    ///
    /// Returns [`RelocationError`] if a distinct snapshot for the same provider key already exists
    /// (call [`Self::replace_provider`] to intentionally swap in a rebuilt provider snapshot).
    pub fn insert_provider(
        &mut self,
        provider: ProviderModuleExports,
    ) -> Result<(), RelocationError> {
        let key = (provider.package.clone(), provider.module.clone());
        if self.providers.contains_key(&key) {
            return Err(RelocationError::InvalidRecord {
                detail: format!(
                    "duplicate provider entry for `{}`",
                    provider.module.canonical_label()
                ),
            });
        }
        self.providers.insert(key, provider);
        Ok(())
    }

    /// Replace any existing entry for this provider's `(PackageInstanceId, LogicalModuleId)`.
    pub fn replace_provider(&mut self, provider: ProviderModuleExports) {
        let key = (provider.package.clone(), provider.module.clone());
        self.providers.insert(key, provider);
    }

    /// Look up one provider strictly by `(PackageInstanceId, LogicalModuleId)`.
    #[must_use]
    pub fn get(
        &self,
        package: &PackageInstanceId,
        module: &LogicalModuleId,
    ) -> Option<&ProviderModuleExports> {
        self.providers.get(&(package.clone(), module.clone()))
    }

    /// Refuse an unqualified raw numeric ID lookup whenever more than one provider exports it.
    ///
    /// # Errors
    ///
    /// Returns [`RelocationMissReason::CollidingNumericIdRejected`] when two or more distinct
    /// providers carry `local_ref`, or [`RelocationMissReason::MissingTarget`] when none do.
    pub fn reject_unqualified_numeric_id(
        &self,
        expected_provider: &LogicalModuleId,
        local_ref: ConsumerRefId,
    ) -> Result<&LogicalModuleId, RelocationMissReason> {
        let matching: BTreeSet<LogicalModuleId> = self
            .providers
            .values()
            .filter(|provider| provider.contains_exact_local_id(local_ref))
            .map(|provider| provider.module.clone())
            .collect();
        if matching.len() > 1 {
            return Err(RelocationMissReason::CollidingNumericIdRejected {
                id_space: local_ref.id_space,
                numeric_id: local_ref.local_id,
                expected_provider: expected_provider.clone(),
                colliding_providers: matching,
            });
        }
        if let Some(provider) = self
            .providers
            .values()
            .find(|p| &p.module == expected_provider && p.contains_exact_local_id(local_ref))
        {
            Ok(&provider.module)
        } else {
            Err(RelocationMissReason::MissingTarget {
                provider_module: expected_provider.clone(),
                target_label: local_ref.canonical_label(),
            })
        }
    }
}

/// Fail-closed reason why one consumer-local reference could not be relocated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case", deny_unknown_fields)]
pub enum RelocationMissReason {
    /// Exact-snapshot binding targeted a different provider artifact snapshot digest.
    SnapshotDigestMismatch {
        /// Provider module checked.
        provider_module: LogicalModuleId,
        /// Snapshot digest pinned by the consumer reference.
        expected_digest: PayloadDigest,
        /// Snapshot digest currently loaded in the provider map.
        found_digest: PayloadDigest,
    },
    /// Required provider `(PackageInstanceId, LogicalModuleId)` is absent from the export map.
    MissingProvider {
        /// Missing provider package instance.
        provider_package: PackageInstanceId,
        /// Missing provider logical module.
        provider_module: LogicalModuleId,
    },
    /// Provider is present, but no matching declaration/member or snapshot local ID was found.
    MissingTarget {
        /// Provider module searched.
        provider_module: LogicalModuleId,
        /// Human-readable description of the missing target coordinate.
        target_label: String,
    },
    /// Multiple provider exports matched the canonical target key; resolution refuses to guess.
    AmbiguousTarget {
        /// Provider module searched.
        provider_module: LogicalModuleId,
        /// Canonical target label that matched multiple entries.
        target_label: String,
        /// Number of conflicting matching exports observed.
        match_count: usize,
    },
    /// Target owner/name/disambiguator matched, but its declaration kind differed.
    DeclarationKindMismatch {
        /// Provider module searched.
        provider_module: LogicalModuleId,
        /// Expected declaration kind.
        expected: RelocationDeclKind,
        /// Actual declaration kinds observed under the same owner/name/disambiguator.
        found: Vec<RelocationDeclKind>,
    },
    /// Target identity and kind matched, but the provider's semantic contract digest changed.
    ContractDigestMismatch {
        /// Provider module searched.
        provider_module: LogicalModuleId,
        /// Contract digest expected by the consumer reference.
        expected: Sha256Hex,
        /// Current contract digest exported by the provider.
        found: Sha256Hex,
    },
    /// Synthesized/compiler-generated reference lacks a stable canonical identity (fail closed).
    UnidentifiableSyntheticTarget {
        /// Provider module referenced.
        provider_module: LogicalModuleId,
        /// Canonical label of the unidentifiable synthetic target.
        target_label: String,
    },
    /// Conflicting numeric ID collision was rejected instead of guessing or aliasing.
    CollidingNumericIdRejected {
        /// Arena ID space where the collision occurred.
        id_space: LocalIdSpace,
        /// Colliding numeric local ID.
        numeric_id: u32,
        /// Expected provider module.
        expected_provider: LogicalModuleId,
        /// Distinct providers carrying the same numeric ID.
        colliding_providers: BTreeSet<LogicalModuleId>,
    },
}

/// How a [`ResolvedReference`] was verified during relocation resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolvedBindingKind {
    /// Verified against the exact immutable provider artifact snapshot digest.
    ExactSnapshot,
    /// Relocated via canonical semantic descriptor and verified expected contract digest.
    Relocated,
}

/// Verified destination for one consumer-local numeric reference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedReference {
    /// Verified provider package instance.
    pub provider_package: PackageInstanceId,
    /// Verified provider logical module.
    pub provider_module: LogicalModuleId,
    /// Arena ID space of `provider_local_id`.
    pub id_space: LocalIdSpace,
    /// Current verified provider-local numeric ID.
    pub provider_local_id: u32,
    /// Binding mode used to verify this resolution.
    pub binding_kind: ResolvedBindingKind,
}

/// Outcome of resolving every record in an [`ImportedReferenceTable`] against a
/// [`ProviderExportMap`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelocationResolution {
    /// Consumer module whose references were resolved.
    pub consumer_module: LogicalModuleId,
    /// Verified consumer-local reference -> provider target mappings.
    pub remapped: BTreeMap<ConsumerRefId, ResolvedReference>,
    /// Fail-closed misses keyed by consumer-local reference ID.
    pub misses: BTreeMap<ConsumerRefId, RelocationMissReason>,
}

impl RelocationResolution {
    /// Returns `true` when every reference resolved cleanly with zero misses.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.misses.is_empty()
    }

    /// Look up the verified target for `consumer_ref`.
    #[must_use]
    pub fn get(&self, consumer_ref: ConsumerRefId) -> Option<&ResolvedReference> {
        self.remapped.get(&consumer_ref)
    }

    /// Look up the miss reason for `consumer_ref`.
    #[must_use]
    pub fn miss(&self, consumer_ref: ConsumerRefId) -> Option<&RelocationMissReason> {
        self.misses.get(&consumer_ref)
    }

    /// Return `(provider_module, current_local_id)` for a verified consumer reference.
    #[must_use]
    pub fn target_location(&self, consumer_ref: ConsumerRefId) -> Option<(&LogicalModuleId, u32)> {
        self.remapped
            .get(&consumer_ref)
            .map(|resolved| (&resolved.provider_module, resolved.provider_local_id))
    }
}

/// Resolve and verify every imported reference in `table` against `providers`.
///
/// Always validates `table` (including schema version and integrity digest) before resolving.
/// Every record ends up strictly in either `remapped` or `misses`; resolution never guesses on
/// ambiguity, snapshot mismatch, kind mismatch, contract drift, colliding numeric IDs, or
/// unidentifiable synthetic targets.
///
/// # Errors
///
/// Returns [`RelocationError`] if `table` itself is invalid or fails integrity verification.
pub fn resolve_relocations(
    table: &ImportedReferenceTable,
    providers: &ProviderExportMap,
) -> Result<RelocationResolution, RelocationError> {
    table.validate()?;
    let mut remapped = BTreeMap::new();
    let mut misses = BTreeMap::new();

    for record in &table.records {
        let key = record.consumer_ref();
        match resolve_one_record(record, providers) {
            Ok(resolved) => {
                remapped.insert(key, resolved);
            }
            Err(reason) => {
                misses.insert(key, reason);
            }
        }
    }

    Ok(RelocationResolution {
        consumer_module: table.consumer_module.clone(),
        remapped,
        misses,
    })
}

fn resolve_one_record(
    record: &ImportedReferenceRecord,
    providers: &ProviderExportMap,
) -> Result<ResolvedReference, RelocationMissReason> {
    match &record.binding {
        ReferenceBindingMode::ExactSnapshot {
            provider_package,
            provider_module,
            provider_artifact_digest,
            provider_local_id,
        } => {
            let Some(provider) = providers.get(provider_package, provider_module) else {
                return Err(RelocationMissReason::MissingProvider {
                    provider_package: provider_package.clone(),
                    provider_module: provider_module.clone(),
                });
            };
            if &provider.snapshot_digest != provider_artifact_digest {
                return Err(RelocationMissReason::SnapshotDigestMismatch {
                    provider_module: provider_module.clone(),
                    expected_digest: provider_artifact_digest.clone(),
                    found_digest: provider.snapshot_digest.clone(),
                });
            }
            let local_ref = ConsumerRefId::new(record.id_space, *provider_local_id);
            if provider.colliding_exact_ids.contains(&local_ref) {
                let mut colliding_providers = BTreeSet::new();
                colliding_providers.insert(provider_module.clone());
                return Err(RelocationMissReason::CollidingNumericIdRejected {
                    id_space: record.id_space,
                    numeric_id: *provider_local_id,
                    expected_provider: provider_module.clone(),
                    colliding_providers,
                });
            }
            if !provider.exact_local_ids.contains(&local_ref) {
                return Err(RelocationMissReason::MissingTarget {
                    provider_module: provider_module.clone(),
                    target_label: local_ref.canonical_label(),
                });
            }
            Ok(ResolvedReference {
                provider_package: provider_package.clone(),
                provider_module: provider_module.clone(),
                id_space: record.id_space,
                provider_local_id: *provider_local_id,
                binding_kind: ResolvedBindingKind::ExactSnapshot,
            })
        }
        ReferenceBindingMode::Relocatable(descriptor) => {
            if !descriptor.eligibility().is_eligible() {
                return Err(RelocationMissReason::UnidentifiableSyntheticTarget {
                    provider_module: descriptor.provider_module.clone(),
                    target_label: descriptor.canonical_label(),
                });
            }
            let Some(provider) =
                providers.get(&descriptor.provider_package, &descriptor.provider_module)
            else {
                return Err(RelocationMissReason::MissingProvider {
                    provider_package: descriptor.provider_package.clone(),
                    provider_module: descriptor.provider_module.clone(),
                });
            };

            let candidates: Vec<&ProviderExportEntry> = provider
                .exports
                .iter()
                .filter(|entry| {
                    entry.matches_name_and_space(
                        &descriptor.owner_path,
                        &descriptor.canonical_name,
                        descriptor.disambiguator.as_deref(),
                        record.id_space,
                    )
                })
                .collect();

            if candidates.is_empty() {
                return Err(RelocationMissReason::MissingTarget {
                    provider_module: descriptor.provider_module.clone(),
                    target_label: descriptor.canonical_label(),
                });
            }

            let kind_matched: Vec<&ProviderExportEntry> = candidates
                .iter()
                .copied()
                .filter(|entry| entry.declaration_kind == descriptor.declaration_kind)
                .collect();

            if kind_matched.is_empty() {
                let mut found_kinds = BTreeSet::new();
                for candidate in candidates {
                    found_kinds.insert(candidate.declaration_kind);
                }
                return Err(RelocationMissReason::DeclarationKindMismatch {
                    provider_module: descriptor.provider_module.clone(),
                    expected: descriptor.declaration_kind,
                    found: found_kinds.into_iter().collect(),
                });
            }

            if kind_matched.len() > 1 {
                return Err(RelocationMissReason::AmbiguousTarget {
                    provider_module: descriptor.provider_module.clone(),
                    target_label: descriptor.canonical_label(),
                    match_count: kind_matched.len(),
                });
            }

            let target = kind_matched[0];
            if matches!(
                target.synthetic_kind,
                Some(SyntheticTargetKind::Unidentifiable { .. })
            ) {
                return Err(RelocationMissReason::UnidentifiableSyntheticTarget {
                    provider_module: descriptor.provider_module.clone(),
                    target_label: descriptor.canonical_label(),
                });
            }
            if target.contract_digest != descriptor.expected_contract_digest {
                return Err(RelocationMissReason::ContractDigestMismatch {
                    provider_module: descriptor.provider_module.clone(),
                    expected: descriptor.expected_contract_digest.clone(),
                    found: target.contract_digest.clone(),
                });
            }

            Ok(ResolvedReference {
                provider_package: descriptor.provider_package.clone(),
                provider_module: descriptor.provider_module.clone(),
                id_space: target.id_space,
                provider_local_id: target.local_id,
                binding_kind: ResolvedBindingKind::Relocated,
            })
        }
    }
}

fn collect_export_entries(
    summary: &DeclarationSummary,
    export: &SummaryExport,
    local_ids: &BTreeMap<CanonicalExportKey, ConsumerRefId>,
    table: &mut ProviderModuleExports,
) -> Result<(), RelocationError> {
    let decl_name = export.id.name.clone();
    let top_kind = match &export.kind {
        SummaryExportKind::Function { .. } => RelocationDeclKind::Function,
        SummaryExportKind::TypeAlias { .. } => RelocationDeclKind::TypeAlias,
        SummaryExportKind::Struct { .. } => RelocationDeclKind::Struct,
        SummaryExportKind::Enum { .. } => RelocationDeclKind::Enum,
        SummaryExportKind::Interface { .. } => RelocationDeclKind::Interface,
        SummaryExportKind::Space { .. } => RelocationDeclKind::Space,
        SummaryExportKind::Const { .. } => RelocationDeclKind::Const,
    };

    let top_key = CanonicalExportKey::top_level(top_kind, &decl_name);
    if let Some(&local_ref) = local_ids.get(&top_key) {
        let digest = compute_contract_digest(&summary.module, &top_key, &export.kind)?;
        table.insert_export(ProviderExportEntry {
            declaration_kind: top_kind,
            owner_path: Vec::new(),
            canonical_name: decl_name.clone(),
            disambiguator: None,
            id_space: local_ref.id_space,
            local_id: local_ref.local_id,
            contract_digest: digest,
            synthetic_kind: None,
        })?;
    }

    match &export.kind {
        SummaryExportKind::Struct { structure, .. } => {
            for field in &structure.fields {
                insert_summary_member(
                    summary,
                    RelocationDeclKind::Field,
                    vec![decl_name.clone()],
                    &field.name,
                    field,
                    local_ids,
                    table,
                )?;
            }
            for method in &structure.methods {
                insert_summary_member(
                    summary,
                    RelocationDeclKind::Method,
                    vec![decl_name.clone()],
                    &method.name,
                    method,
                    local_ids,
                    table,
                )?;
            }
        }
        SummaryExportKind::Enum { nominal, .. } => {
            for variant in &nominal.variants {
                insert_summary_member(
                    summary,
                    RelocationDeclKind::Variant,
                    vec![decl_name.clone()],
                    &variant.name,
                    variant,
                    local_ids,
                    table,
                )?;
                for field in &variant.fields {
                    insert_summary_member(
                        summary,
                        RelocationDeclKind::Field,
                        vec![decl_name.clone(), variant.name.clone()],
                        &field.name,
                        field,
                        local_ids,
                        table,
                    )?;
                }
            }
            for field in &nominal.shared_fields {
                insert_summary_member(
                    summary,
                    RelocationDeclKind::Field,
                    vec![decl_name.clone()],
                    &field.name,
                    field,
                    local_ids,
                    table,
                )?;
            }
            for method in &nominal.methods {
                insert_summary_member(
                    summary,
                    RelocationDeclKind::Method,
                    vec![decl_name.clone()],
                    &method.name,
                    method,
                    local_ids,
                    table,
                )?;
            }
        }
        SummaryExportKind::Interface { nominal, .. } => {
            for method in &nominal.methods {
                insert_summary_member(
                    summary,
                    RelocationDeclKind::Method,
                    vec![decl_name.clone()],
                    &method.name,
                    method,
                    local_ids,
                    table,
                )?;
            }
        }
        SummaryExportKind::Space { space, .. } => {
            for axis in &space.axes {
                insert_summary_member(
                    summary,
                    RelocationDeclKind::Axis,
                    vec![decl_name.clone()],
                    &axis.name,
                    axis,
                    local_ids,
                    table,
                )?;
            }
            for method in &space.methods {
                insert_summary_member(
                    summary,
                    RelocationDeclKind::Method,
                    vec![decl_name.clone()],
                    &method.name,
                    method,
                    local_ids,
                    table,
                )?;
            }
        }
        SummaryExportKind::Function { .. }
        | SummaryExportKind::TypeAlias { .. }
        | SummaryExportKind::Const { .. } => {}
    }
    Ok(())
}

fn insert_summary_member<T: Serialize>(
    summary: &DeclarationSummary,
    kind: RelocationDeclKind,
    owner_path: Vec<String>,
    member_name: &str,
    payload: &T,
    local_ids: &BTreeMap<CanonicalExportKey, ConsumerRefId>,
    table: &mut ProviderModuleExports,
) -> Result<(), RelocationError> {
    let key = CanonicalExportKey::member(kind, owner_path.clone(), member_name);
    if let Some(&local_ref) = local_ids.get(&key) {
        let digest = compute_contract_digest(&summary.module, &key, payload)?;
        table.insert_export(ProviderExportEntry {
            declaration_kind: kind,
            owner_path,
            canonical_name: member_name.to_owned(),
            disambiguator: None,
            id_space: local_ref.id_space,
            local_id: local_ref.local_id,
            contract_digest: digest,
            synthetic_kind: None,
        })?;
    }
    Ok(())
}

/// Compute a deterministic, domain-separated semantic contract digest for one export payload.
///
/// Independent of declaration ordering or arena-local numeric IDs.
///
/// # Errors
///
/// Returns [`RelocationError::Contract`] if JSON encoding fails.
pub fn compute_contract_digest<T: Serialize>(
    module: &LogicalModuleId,
    key: &CanonicalExportKey,
    payload: &T,
) -> Result<Sha256Hex, RelocationError> {
    let encoded = serde_json::to_vec(payload).map_err(|error| {
        RelocationError::Contract(StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    })?;
    let mut hasher = handroll::Sha256::new();
    hasher.update(CONTRACT_DIGEST_DOMAIN_V1);
    module.hash_into(&mut hasher);
    hasher.update(&[key.declaration_kind.tag_byte()]);
    hasher.update(&(key.owner_path.len() as u64).to_be_bytes());
    for segment in &key.owner_path {
        hash_len_prefixed_str(&mut hasher, segment);
    }
    hash_len_prefixed_str(&mut hasher, &key.canonical_name);
    hash_optional_str(&mut hasher, key.disambiguator.as_deref());
    hasher.update(&(encoded.len() as u64).to_be_bytes());
    hasher.update(&encoded);
    Ok(Sha256Hex::from_hasher(hasher))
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

fn hash_payload_digest(hasher: &mut handroll::Sha256, digest: &PayloadDigest) {
    hash_len_prefixed_str(hasher, digest.sha256.as_str());
    hasher.update(&digest.byte_len.to_be_bytes());
    hash_len_prefixed_str(hasher, digest.encoding.as_str());
}

#[cfg(test)]
#[path = "relocation_test.rs"]
mod relocation_test;
