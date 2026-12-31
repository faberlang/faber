//! Versioned, reloadable declaration summary for checking importers without provider HIR arenas.
//!
//! [`DeclarationSummary`] projects a provider's [`FileInterface`] into an owned, canonical JSON
//! contract keyed by [`LogicalModuleId`], declaration kind, and canonical owner/member name rather
//! than producer-local `DefId` or `TypeId` indices. Reloading produces an independent
//! [`FileInterface`] or projects directly into fresh consumer [`Interner`], [`TypeTable`], and
//! [`Resolver`] arenas while keeping unrelated providers isolated and unifying multiple aliases of
//! the same provider.
//!
//! Live-only evidence (`device_source_bodies`, `source_alias_key`), kernel/helper bodies, struct
//! field-default HIR expressions, `field_walk_template` bodies, unfolded constants, and
//! unresolved nominal identities are never fabricated as self-contained facts. They are explicitly
//! marked in [`SummaryEligibility::RequiresLiveProvider`] so downstream caches fail closed.
//!
//! These summaries are internal cache payloads and do not alter public `.fab` markers or
//! frontmatter tiers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use radix_module::hir::WordPolicySlot;
use radix_module::lexer::{Interner, Span};
use radix_module::syntax::{FieldModifier, GenericParamKind, MemberVisibility};
use radix_semantic_core::file_interface::{
    FileExport, FileExportKind, FileInterface, FileInterfaceError, InterfaceAliasExport,
    InterfaceAnnotationContract, InterfaceAnnotationContractField, InterfaceAppliedArg,
    InterfaceAssocSizeSupply, InterfaceAssocSizeSupplyRow, InterfaceBodyChannel, InterfaceCallable,
    InterfaceCallableParam, InterfaceConstValue, InterfaceDependentAxis,
    InterfaceDependentAxisDomain, InterfaceDependentSpace, InterfaceDeprecation,
    InterfaceDeviceContract, InterfaceDeviceRole, InterfaceDeviceVisibility,
    InterfaceEligibilityContract, InterfaceEligibilityProof, InterfaceEnumVariant,
    InterfaceGenericParam, InterfaceGenericParamDefault, InterfaceIndexSnapshot,
    InterfaceLibraryIdentity, InterfaceMethodExport, InterfaceNominalExport, InterfaceNominalKind,
    InterfaceNominalType, InterfaceParam, InterfacePolicyArg, InterfaceQualifiedIdentity,
    InterfaceSpaceAxis, InterfaceSpaceAxisDomain, InterfaceSpaceAxisValue, InterfaceSpaceBinder,
    InterfaceSpaceBinderBody, InterfaceSpaceBinderFiber, InterfaceSpaceBoundBinder,
    InterfaceSpaceBoundExpr, InterfaceSpaceDomain, InterfaceSpaceDomainAxis,
    InterfaceSpaceDomainMethod, InterfaceSpaceEnumVariant, InterfaceSpaceExport,
    InterfaceSpaceFamily, InterfaceSpaceFamilyParam, InterfaceSpaceMethod,
    InterfaceSpacePredicateExpr, InterfaceSpacePredicateProjectionStep, InterfaceSpaceValueParam,
    InterfaceStructExport, InterfaceStructField, InterfaceTensorEdgePolicyRequirement,
    InterfaceTypeParamConstraint, InterfaceTypeSnapshot, InterfaceUnavailable, RouteExport,
    RouteHandlerKind,
};
use radix_semantic_core::scope::FileInterfaceSkippedExport;
use radix_semantic_core::{Resolver, TypeTable};
use radix_types::{
    BitsWidth, BuiltinTensorEdgePolicy, DeviceMode, FloatPolicy, HeapDirection, InstansPrecision,
    IntPolicy, NumericWidth, Primitive, SemanticMutability, SemanticParamMode, SpacePredicateBinOp,
    SpacePredicateUnOp,
};
use serde::{Deserialize, Serialize};

use super::{LogicalModuleId, Sha256Hex, StoreContractError};

/// Schema version of the internal v1 declaration summary payload.
pub const DECLARATION_SUMMARY_SCHEMA_VERSION: u32 = 8;

const INTERNAL_PROVIDER_NAME: &str = "ir-cache";
const SUMMARY_PKG_DOMAIN_V1: &[u8] = b"faber.ir-cache.declaration-summary.pkg.v1\0";

/// Typed errors produced while building, validating, serializing, reloading, or projecting a
/// [`DeclarationSummary`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeclarationSummaryError {
    /// Serialized summary omitted the required `schema_version` field.
    MissingVersion,
    /// Serialized summary carried a `schema_version` that is not a valid `u32`.
    InvalidVersion {
        /// Human-readable description of the malformed version value.
        detail: String,
    },
    /// Serialized summary used an unsupported `schema_version`.
    UnsupportedVersion {
        /// Schema version found in the input.
        found: u32,
        /// Schema version expected by this reader ([`DECLARATION_SUMMARY_SCHEMA_VERSION`]).
        expected: u32,
    },
    /// Canonical JSON encoding or decoding failed.
    InvalidEncoding {
        /// Human-readable codec failure reason.
        detail: String,
    },
    /// An identity, module path, or contract invariant failed validation.
    InvalidSummary {
        /// Human-readable validation failure reason.
        detail: String,
    },
    /// Underlying IR cache identity contract rejected a module identity.
    Contract(StoreContractError),
    /// Consumer arena projection failed via `Resolver::set_file_interfaces_from_snapshots`.
    ImportProjectionFailed {
        /// Human-readable import failure reason.
        detail: String,
    },
}

impl From<StoreContractError> for DeclarationSummaryError {
    fn from(error: StoreContractError) -> Self {
        Self::Contract(error)
    }
}

impl From<FileInterfaceError> for DeclarationSummaryError {
    fn from(error: FileInterfaceError) -> Self {
        Self::ImportProjectionFailed {
            detail: format!("{error:?}"),
        }
    }
}

impl fmt::Display for DeclarationSummaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingVersion => {
                f.write_str("declaration summary is missing required `schema_version`")
            }
            Self::InvalidVersion { detail } => {
                write!(f, "invalid declaration summary `schema_version`: {detail}")
            }
            Self::UnsupportedVersion { found, expected } => write!(
                f,
                "unsupported declaration summary schema version {found} (expected {expected})"
            ),
            Self::InvalidEncoding { detail } => {
                write!(f, "invalid declaration summary encoding: {detail}")
            }
            Self::InvalidSummary { detail } => {
                write!(f, "invalid declaration summary: {detail}")
            }
            Self::Contract(error) => write!(f, "declaration summary identity error: {error}"),
            Self::ImportProjectionFailed { detail } => {
                write!(f, "declaration summary arena projection failed: {detail}")
            }
        }
    }
}

impl std::error::Error for DeclarationSummaryError {}

/// Derive a deterministic, collision-free [`InterfaceLibraryIdentity`] for a [`LogicalModuleId`].
///
/// The package component is a SHA-256 digest of length-prefixed `(name, version, source_id)` so
/// arbitrary characters in package metadata can never alias two distinct provider instances.
pub fn canonical_interface_identity_for_module(
    module: &LogicalModuleId,
) -> InterfaceLibraryIdentity {
    let mut hasher = handroll::Sha256::new();
    hasher.update(SUMMARY_PKG_DOMAIN_V1);
    module.package.hash_into(&mut hasher);
    InterfaceLibraryIdentity {
        provider: INTERNAL_PROVIDER_NAME.to_owned(),
        package: Some(hasher.finalize_hex()),
        module_path: module.source_path.split('/').map(str::to_owned).collect(),
    }
}

/// Top-level declaration category inside a [`DeclarationId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryDeclarationKind {
    /// Exported free function or callable companion.
    Function,
    /// Exported transparent type alias (`typus`).
    TypeAlias,
    /// Exported struct (`genus`).
    Struct,
    /// Exported enum or union (`ordo` / `discretio`).
    Enum,
    /// Exported interface/contract (`implendum`).
    Interface,
    /// Exported computational space (`spatium`).
    Space,
    /// Exported constant / `praefixum` binding.
    Const,
}

/// Member category inside a [`MemberId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryMemberKind {
    /// Data field on a struct or union commune.
    Field,
    /// Coordinate axis on a computational space (`spatium`).
    Axis,
    /// Callable method on a struct, interface, or space.
    Method,
    /// Variant of an enum or union.
    Variant,
    /// Member whose category could not be matched to an exported declaration body.
    Unknown,
}

/// Top-level export visibility recorded in a [`DeclarationSummary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryVisibility {
    /// Direct public export of the provider module.
    Public,
    /// Re-exported member exposed through a dotted prefix (for example `sub.Item`).
    Reexport,
}

/// Owned, arena-independent identity for one exported declaration.
///
/// Keyed by owning [`LogicalModuleId`], declaration kind, and canonical name (never a raw local
/// `DefId` or `TypeId`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeclarationId {
    /// Owning logical module.
    pub module: LogicalModuleId,
    /// Category of the declaration.
    pub kind: SummaryDeclarationKind,
    /// Canonical declaration spelling (without re-export prefix).
    pub name: String,
}

/// Owned, arena-independent identity for one member belonging to an exported declaration.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemberId {
    /// Owning declaration identity.
    pub owner: DeclarationId,
    /// Member category.
    pub kind: SummaryMemberKind,
    /// Member spelling inside its owner.
    pub name: String,
}

/// Explicit distinction between known metadata (including known-empty lists) and missing metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "state",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum MetadataPresence<T> {
    /// Fact was produced and is known (an empty collection means a known-empty contract).
    Known(T),
    /// Fact was unavailable or omitted by the producer; consumers must not assume it is empty.
    Unavailable,
}

impl<T> MetadataPresence<T> {
    /// Return a reference to the known value, or `None` if unavailable.
    pub const fn as_known(&self) -> Option<&T> {
        match self {
            Self::Known(value) => Some(value),
            Self::Unavailable => None,
        }
    }

    /// Returns `true` when this metadata row is explicitly marked unavailable.
    pub const fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable)
    }
}

/// Body availability state carried inside [`LiveProviderRequirement`] markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryBodyChannelState {
    /// Source body marker only; no HIR body is embedded in the summary.
    Source,
    /// Compiled canonical body digest metadata only; template bytes are omitted.
    Canonical,
    /// Neither a source body nor canonical body is available.
    Missing,
}

/// Closed body-proof domain mirrored from [`InterfaceEligibilityProof`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryEligibilityProof {
    /// Concrete synchronous scalar-f32 helper subset.
    ScalarF32V1,
    /// Explicitly pure and static fixed-width helper subset.
    PureStaticV1,
}

impl From<InterfaceEligibilityProof> for SummaryEligibilityProof {
    fn from(value: InterfaceEligibilityProof) -> Self {
        match value {
            InterfaceEligibilityProof::ScalarF32V1 => Self::ScalarF32V1,
            InterfaceEligibilityProof::PureStaticV1 => Self::PureStaticV1,
        }
    }
}

impl From<SummaryEligibilityProof> for InterfaceEligibilityProof {
    fn from(value: SummaryEligibilityProof) -> Self {
        match value {
            SummaryEligibilityProof::ScalarF32V1 => Self::ScalarF32V1,
            SummaryEligibilityProof::PureStaticV1 => Self::PureStaticV1,
        }
    }
}

/// Typed reason why a summary cannot be treated as fully self-contained without a live provider.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LiveProviderRequirement {
    /// Provider carried live `DeviceSourceBodies` evidence that is never serialized.
    DeviceSourceBodies,
    /// Exported `@ nucleum` callable needs a live body or verified canonical artifact.
    KernelBody {
        /// Export or `Owner.method` name.
        export_name: String,
        /// Observed body channel state.
        channel: SummaryBodyChannelState,
    },
    /// Callable carries a body-eligibility proof requiring the provider's live body.
    EligibilityProofBody {
        /// Export or `Owner.method` name.
        export_name: String,
        /// Proof domain attached by the producer.
        proof: SummaryEligibilityProof,
    },
    /// Generic `field_walk_template` requires body instantiation at cross-package call sites.
    FieldWalkTemplateBody {
        /// Export name.
        export_name: String,
        /// Whether the producer interface carried a portable template body (not embedded here).
        has_portable_template: bool,
    },
    /// Struct or variant field carries a default initializer HIR expression not embedded here.
    FieldDefaultBody {
        /// Owning export name.
        owner_name: String,
        /// Field name with the omitted initializer expression.
        field_name: String,
    },
    /// Exported constant / `praefixum` binding lacks a folded portable compile-time value.
    UnfoldedConstBody {
        /// Export name.
        export_name: String,
    },
    /// Attached callable eligibility contract failed its signature/channel shape validation.
    InvalidEligibilityContract {
        /// Export or `Owner.method` name.
        export_name: String,
    },
    /// Referenced nominal type lacked a home-module identity and did not match a local export.
    UnresolvedNominalIdentity {
        /// Export or `Owner.method` name containing the reference.
        export_name: String,
        /// Unanchored nominal spelling.
        nominal_name: String,
    },
    /// Unsupported or unserializable construct requiring live analysis.
    UnsupportedConstruct {
        /// Export name or context label.
        export_name: String,
        /// Explanation of the unsupported construct.
        detail: String,
    },
}

/// Whether a [`DeclarationSummary`] is complete for declaration-only importer checking.
///
/// Downstream cache layers must fail closed (treat as a conservative miss) whenever this is
/// [`SummaryEligibility::RequiresLiveProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummaryEligibility {
    /// All exported declaration facts are self-contained without the provider's HIR arena.
    SelfContained,
    /// One or more facts require a live provider body or analysis context.
    RequiresLiveProvider {
        /// Sorted, deduplicated list of typed reasons.
        reasons: Vec<LiveProviderRequirement>,
    },
}

impl SummaryEligibility {
    /// Returns `true` only when no live provider requirement was recorded.
    pub const fn is_self_contained(&self) -> bool {
        matches!(self, Self::SelfContained)
    }

    /// Borrow all live-provider requirements, or an empty slice when self-contained.
    pub fn reasons(&self) -> &[LiveProviderRequirement] {
        match self {
            Self::SelfContained => &[],
            Self::RequiresLiveProvider { reasons } => reasons,
        }
    }
}

/// Compact declaration counts derived from a [`DeclarationSummary`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeclarationInventory {
    /// Number of exported functions.
    pub functions: usize,
    /// Number of exported type aliases.
    pub type_aliases: usize,
    /// Number of exported structs.
    pub structs: usize,
    /// Number of exported enums/unions.
    pub enums: usize,
    /// Number of exported interfaces/contracts.
    pub interfaces: usize,
    /// Number of exported computational spaces (`spatium`).
    #[serde(default)]
    pub spaces: usize,
    /// Number of exported constants.
    pub consts: usize,
    /// Number of exports carrying a dotted re-export prefix.
    pub reexports: usize,
    /// Number of served `@ ad` route entries.
    pub routes: usize,
}

/// Versioned, reloadable summary of one module's exported declaration surface.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeclarationSummary {
    /// Envelope schema version (must equal [`DECLARATION_SUMMARY_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Canonical logical module identity of the provider.
    pub module: LogicalModuleId,
    /// Canonical library identity used for nominal unification across importer aliases.
    pub interface_identity: InterfaceLibraryIdentity,
    /// Explicit self-contained vs live-provider-required determination.
    pub eligibility: SummaryEligibility,
    /// Declaration counts matching `exports` and `routes`.
    pub inventory: DeclarationInventory,
    /// Exported declarations keyed by their export spelling (sorted lexically).
    pub exports: BTreeMap<String, SummaryExport>,
    /// Program-wide `@ ad` route contracts keyed by route spelling.
    pub routes: BTreeMap<String, SummaryRouteExport>,
    /// Canonical and consumer-visible names of exported functions assigned to `RadixLane::Air`.
    pub air_callables: BTreeSet<String>,
    /// Module-level deprecation metadata attached to `regio`, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module_deprecation: Option<SummaryDeprecation>,
    /// Deprecated members keyed by owned [`MemberId`], in canonical sorted order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deprecated_members: Vec<SummaryMemberDeprecation>,
    /// Optional metadata rows whose keys did not correspond to an entry in `exports`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orphan_metadata: Option<SummaryOrphanMetadata>,
}

/// Orphaned metadata entries retained only when a source [`FileInterface`] carries keys absent
/// from `FileInterface::exports`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryOrphanMetadata {
    /// Availability gates whose keys are absent from `exports`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unavailable: BTreeMap<String, Vec<SummaryUnavailable>>,
    /// Associated-size requirements whose keys are absent from `exports`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub assoc_size_requirements: BTreeMap<String, Vec<String>>,
    /// Associated-size supplies whose keys are absent from `exports`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub assoc_size_supplies: BTreeMap<String, Vec<SummaryAssocSizeSupplyRow>>,
    /// Field-walk templates whose keys are absent from `exports`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub field_walk_templates: BTreeMap<String, SummaryFieldWalkTemplateState>,
    /// Comparable type-parameter flags whose keys are absent from `exports`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub comparable_type_params: BTreeMap<String, Vec<bool>>,
    /// Function parameter names whose keys are absent from `exports`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub function_param_names: BTreeMap<String, Vec<String>>,
    /// Unbound size parameter rows whose keys are absent from `exports`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unbound_size_params: BTreeMap<String, Vec<SummaryUnboundSizeParam>>,
    /// Forwarded word-policy parameter rows whose keys are absent from `exports`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub word_policy_params: BTreeMap<String, Vec<SummaryWordPolicyParam>>,
    /// Shader contract roles whose keys are absent from `exports`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shader_contract_roles: BTreeMap<String, String>,
    /// Deprecations whose keys are absent from `exports`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub deprecated: BTreeMap<String, SummaryDeprecation>,
}

impl SummaryOrphanMetadata {
    fn is_empty(&self) -> bool {
        self.unavailable.is_empty()
            && self.assoc_size_requirements.is_empty()
            && self.assoc_size_supplies.is_empty()
            && self.field_walk_templates.is_empty()
            && self.comparable_type_params.is_empty()
            && self.function_param_names.is_empty()
            && self.unbound_size_params.is_empty()
            && self.word_policy_params.is_empty()
            && self.shader_contract_roles.is_empty()
            && self.deprecated.is_empty()
    }
}

/// One exported declaration record inside a [`DeclarationSummary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryExport {
    /// Export spelling matching the enclosing `BTreeMap` key.
    pub export_name: String,
    /// Owned declaration identity scoped by `module`, `kind`, and canonical `name`.
    pub id: DeclarationId,
    /// Dotted re-export prefix when exposed via a re-export (for example `"sub"` in `"sub.Item"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reexport_prefix: Option<String>,
    /// Export visibility posture.
    pub visibility: SummaryVisibility,
    /// Optional deprecation metadata attached to this export.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprecation: Option<SummaryDeprecation>,
    /// Declaration payload.
    pub kind: SummaryExportKind,
}

/// Exported declaration payload kinds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummaryExportKind {
    /// Exported callable signature and declaration-level metadata.
    Function {
        /// Callable signature.
        callable: SummaryCallable,
        /// `@ nondum` gates; `Known([])` means explicitly empty, `Unavailable` means no gate row.
        unavailable: MetadataPresence<Vec<SummaryUnavailable>>,
        /// Comparable type-parameter flags in declaration order.
        comparable_type_params: MetadataPresence<Vec<bool>>,
        /// Declared value-parameter names in declaration order.
        param_names: MetadataPresence<Vec<String>>,
        /// Precomputed TypeScript unbound runtime size parameters.
        unbound_size_params: MetadataPresence<Vec<SummaryUnboundSizeParam>>,
        /// Forwarded word-policy parameters.
        word_policy_params: MetadataPresence<Vec<SummaryWordPolicyParam>>,
        /// Optional `@ shader_contract "<role>"` role.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shader_contract_role: Option<String>,
        /// Whether this export is flagged `field_walk_template`.
        field_walk_template: SummaryFieldWalkTemplateState,
    },
    /// Exported transparent type alias.
    TypeAlias {
        /// Alias parameters and body.
        alias: SummaryAliasExport,
        /// Comparable type-parameter flags in declaration order.
        comparable_type_params: MetadataPresence<Vec<bool>>,
    },
    /// Exported struct (`genus`).
    Struct {
        /// Struct declaration contract.
        structure: SummaryStructExport,
        /// Checked associated-size supplies (`Known([])` vs `Unavailable`).
        assoc_size_supplies: MetadataPresence<Vec<SummaryAssocSizeSupplyRow>>,
        /// Comparable type-parameter flags in declaration order.
        comparable_type_params: MetadataPresence<Vec<bool>>,
    },
    /// Exported enum or union (`ordo` / `discretio`).
    Enum {
        /// Nominal declaration surface.
        nominal: SummaryNominalExport,
        /// Comparable type-parameter flags in declaration order.
        comparable_type_params: MetadataPresence<Vec<bool>>,
    },
    /// Exported interface/contract (`implendum`).
    Interface {
        /// Nominal contract surface.
        nominal: SummaryNominalExport,
        /// Required associated-size names (`Known([])` vs `Unavailable`).
        assoc_size_requirements: MetadataPresence<Vec<String>>,
        /// Comparable type-parameter flags in declaration order.
        comparable_type_params: MetadataPresence<Vec<bool>>,
    },
    /// Exported computational space (`spatium`).
    Space {
        /// Space declaration surface in declaration order.
        space: SummarySpaceExport,
        /// Comparable type-parameter flags in declaration order.
        comparable_type_params: MetadataPresence<Vec<bool>>,
    },
    /// Exported constant / `praefixum` declaration.
    Const {
        /// Constant type snapshot.
        ty: SummaryType,
        /// Folded constant value (`Known`) or omitted/unfolded (`Unavailable`).
        value: MetadataPresence<SummaryConstValue>,
    },
}

/// Whether an export carries a `field_walk_template`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryFieldWalkTemplateState {
    /// Not flagged `field_walk_template`.
    Absent,
    /// Producer carried a portable template body, omitted from this declaration summary.
    NotEmbedded,
    /// Producer marked the template body missing (`None`).
    MissingBody,
}

/// Whether a struct or variant field carries a default initializer expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryFieldDefault {
    /// No initializer HIR expression was attached.
    Absent,
    /// Producer carried an initializer HIR expression; live provider is required.
    RequiresLiveProvider,
}

/// Exported deprecation entry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryDeprecation {
    /// Version introduced (`since` / `ex`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since: Option<String>,
    /// Human explanation (`note` / `ratio`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Replacement hint (`replace` / `pro`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replace: Option<String>,
    /// Retirement edition name (`retired` / `finis`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retired: Option<String>,
}

/// Deprecation attached to a specific member identified by [`MemberId`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryMemberDeprecation {
    /// Owned member identity.
    pub member: MemberId,
    /// Deprecation metadata.
    pub deprecation: SummaryDeprecation,
}

/// One `@ nondum [target] ["reason"]` gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryUnavailable {
    /// Optional target selector; `None` applies to every target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Optional explanation text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Associated-size supply value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum SummaryAssocSizeSupply {
    /// Concrete natural literal.
    Literal(u64),
    /// Reference to an owner size parameter.
    ParamRef(String),
}

/// One associated-size supply row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryAssocSizeSupplyRow {
    /// Associated member name.
    pub name: String,
    /// Supplied value.
    pub supply: SummaryAssocSizeSupply,
}

/// Precomputed TypeScript unbound runtime size parameter descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryUnboundSizeParam {
    /// Zero-based parameter position.
    pub index: usize,
    /// Parameter name.
    pub name: String,
    /// Whether the whole shape is passed.
    pub whole_shape: bool,
}

/// Forwarded word-policy parameter descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryWordPolicyParam {
    /// Zero-based parameter position.
    pub index: usize,
    /// Parameter name.
    pub name: String,
    /// Intrinsic policy slot fed by the parameter.
    pub slot: WordPolicySlot,
}

/// Delivery shape of an `@ ad` route handler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryRouteHandlerKind {
    /// Synchronous handler.
    Sync,
    /// Asynchronous single-item handler.
    Async,
    /// Synchronous cursor/generator handler.
    Cursor,
    /// Asynchronous cursor/generator handler.
    AsyncCursor,
}

/// One `@ ad '<route>'` route contract (source byte span is intentionally omitted).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryRouteExport {
    /// Exact route spelling.
    pub route: String,
    /// Handler function name in the defining module.
    pub handler: String,
    /// Optional caller-sent opener type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opener: Option<SummaryType>,
    /// Optional declared reply type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply: Option<SummaryType>,
    /// Optional declared failure payload type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<SummaryType>,
    /// Handler delivery posture.
    pub kind: SummaryRouteHandlerKind,
    /// Whether the handler declares a failure channel.
    pub failable: bool,
    /// Whether this route is a bodiless host-route contract.
    pub external: bool,
}

impl SummaryRouteExport {
    /// Rebuild a portable [`RouteExport`] carrying the supplied body-relative `span`.
    pub fn to_route_export_with_span(&self, span: Span) -> RouteExport {
        RouteExport {
            route: self.route.clone(),
            handler: self.handler.clone(),
            opener: self.opener.as_ref().map(rebuild_type),
            reply: self.reply.as_ref().map(rebuild_type),
            error: self.error.as_ref().map(rebuild_type),
            kind: self.kind.into(),
            failable: self.failable,
            external: self.external,
            span,
        }
    }
}

/// Folded compile-time constant value.
///
/// Floats store IEEE-754 bit patterns so `-0.0`, precision, and `Eq` round-trip exactly through
/// canonical JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum SummaryConstValue {
    /// Folded integer value.
    Int(#[serde(with = "i128_str")] i128),
    /// Folded floating-point value stored as IEEE-754 bits.
    FloatBits(u64),
    /// Folded boolean value.
    Bool(bool),
    /// Folded owned text value.
    Text(String),
    /// Ordered list of folded elements.
    List(Vec<SummaryConstValue>),
}

/// Type alias declaration summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryAliasExport {
    /// Declaration name in its home module.
    pub name: String,
    /// Declaration-order generic parameters.
    pub params: Vec<SummaryGenericParam>,
    /// Structural alias target.
    pub body: SummaryType,
}

/// One generic parameter on a type declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryGenericParam {
    /// Parameter spelling.
    pub name: String,
    /// Parameter sort (`Type`, `Size`, `Policy`).
    pub kind: GenericParamKind,
    /// Optional declaration-time default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<SummaryGenericParamDefault>,
    /// Optional scoped policy domain member spellings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<Vec<String>>,
    /// Whether `domain` holds named enum member identities.
    pub domain_named: bool,
}

/// Struct declaration summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryStructExport {
    /// Whether the struct opts into typed JSON conversion.
    pub is_json: bool,
    /// Declared `implet` conformances in declaration order.
    pub implements: Vec<SummaryType>,
    /// Declaration name in its home module.
    pub name: String,
    /// Generic parameters in declaration order.
    pub params: Vec<SummaryGenericParam>,
    /// Struct fields in declaration order (including non-public fields).
    pub fields: Vec<SummaryStructField>,
    /// Inherent methods in declaration order.
    pub methods: Vec<SummaryMethodExport>,
    /// Optional annotation-contract schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotation_contract: Option<SummaryAnnotationContract>,
}

/// Annotation-contract schema attached to an `@ annotatio` struct.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryAnnotationContract {
    /// Attachment target token.
    pub target: String,
    /// Schema fields in declaration order.
    pub fields: Vec<SummaryAnnotationContractField>,
    /// Optional qualified identity for cross-unit matching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualified_identity: Option<SummaryQualifiedIdentity>,
}

/// One field of an annotation-contract schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryAnnotationContractField {
    /// Payload field name.
    pub name: String,
    /// Scalar type spelling.
    pub ty: String,
    /// Whether applications may omit this field.
    pub optional: bool,
}

/// Qualified portable identity for cross-unit annotation-contract matching.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryQualifiedIdentity {
    /// Provider identifier.
    pub provider: String,
    /// Optional package component.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package: Option<String>,
    /// Ordered module path components.
    pub module_path: Vec<String>,
    /// Export name within the module.
    pub export_name: String,
}

/// Struct, shared, or enum-variant payload field summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryStructField {
    /// Field name.
    pub name: String,
    /// Declared field type.
    pub ty: SummaryType,
    /// Whether the field is `sponte`.
    pub optional: bool,
    /// Whether construction must supply this field.
    pub required: bool,
    /// Whether an initializer HIR expression existed on the producer interface.
    pub default_state: SummaryFieldDefault,
    /// Optional authored field modifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modifier: Option<FieldModifier>,
    /// Member visibility.
    pub visibility: MemberVisibility,
}

/// Enum/union or interface/contract declaration summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryNominalExport {
    /// Declaration name in its home module.
    pub name: String,
    /// Generic parameters in declaration order.
    pub params: Vec<SummaryGenericParam>,
    /// Methods/requirements in declaration order.
    pub methods: Vec<SummaryMethodExport>,
    /// Enum/union variants in declaration order.
    pub variants: Vec<SummaryEnumVariant>,
    /// Shared `@ commune` fields in declaration order.
    pub shared_fields: Vec<SummaryStructField>,
    /// Optional `@ radix contract "<role>"` role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radix_contract: Option<String>,
}

/// Generic/witness parameter summary on an exported space family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceFamilyParam {
    /// Declared parameter spelling.
    pub name: String,
    /// Explicit `space`/`point` witness kind when authored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<radix_module::syntax::SpaceParamKind>,
    /// Whether this parameter is a compile-time `size` witness.
    pub is_size: bool,
}

/// Immutable value parameter summary on an exported space family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceValueParam {
    /// Declared parameter spelling.
    pub name: String,
    /// Declared parameter type (generic `space T` witnesses encoded as [`SummarySpaceRef::Param`]).
    pub ty: SummaryType,
    /// Whether the family body references this value parameter.
    pub used: bool,
}

/// Binder reference inside a summarized dependent space expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummarySpaceBoundBinder {
    /// Immutable family value parameter position.
    ValueParam {
        /// Zero-based position in the enclosing family's `value_params`.
        index: u32,
    },
    /// Strictly earlier coordinate axis position.
    Axis {
        /// Zero-based declaration order inside the enclosing space's `axes`.
        order: u32,
    },
}

/// Pure, deterministic expression inside a summarized dependent space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummarySpaceBoundExpr {
    /// Compile-time constant scalar or `size`-parameterized value.
    Value {
        /// Leaf value.
        value: SummarySpaceAxisValue,
    },
    /// Binder reference.
    Binder {
        /// Target binder.
        binder: SummarySpaceBoundBinder,
    },
    /// Typed projection path from a point-valued binder.
    Projection {
        /// Root binder reference.
        binder: SummarySpaceBoundBinder,
        /// Non-empty sequence of inner axis or method steps.
        steps: Vec<SummarySpacePredicateProjectionStep>,
        /// Resolved result type of the projection.
        ty: SummaryType,
    },
    /// Unary operator.
    Unary {
        /// Operator.
        op: SpacePredicateUnOp,
        /// Operand.
        operand: Box<SummarySpaceBoundExpr>,
    },
    /// Binary operator.
    Binary {
        /// Operator.
        op: SpacePredicateBinOp,
        /// Left operand.
        lhs: Box<SummarySpaceBoundExpr>,
        /// Right operand.
        rhs: Box<SummarySpaceBoundExpr>,
    },
    /// Static finite integer range membership.
    InRange {
        /// Candidate scalar expression.
        value: Box<SummarySpaceBoundExpr>,
        /// Lower bound expression.
        start: Box<SummarySpaceBoundExpr>,
        /// Upper bound expression.
        end: Box<SummarySpaceBoundExpr>,
        /// `true` for inclusive (`…`), `false` for exclusive (`‥`).
        inclusive: bool,
        /// Positive integer stride.
        step: u64,
        /// `true` for `∉`, `false` for `∈`.
        negated: bool,
    },
    /// Static finite list membership.
    InList {
        /// Candidate scalar expression.
        value: Box<SummarySpaceBoundExpr>,
        /// Candidate elements.
        elements: Vec<SummarySpaceBoundExpr>,
        /// `true` for `∉`, `false` for `∈`.
        negated: bool,
    },
}

/// Summarized dependent axis domain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummaryDependentAxisDomain {
    /// Explicit finite ordered coordinate list.
    Values {
        /// Ordered coordinate expressions.
        values: Vec<SummarySpaceBoundExpr>,
    },
    /// Bounded integer range with finite endpoints.
    IntRange {
        /// Lower bound expression.
        start: SummarySpaceBoundExpr,
        /// Upper bound expression.
        end: SummarySpaceBoundExpr,
        /// `true` for inclusive (`…`), `false` for exclusive (`‥`).
        inclusive: bool,
        /// Positive integer stride.
        step: u64,
    },
    /// Admitted finite ordinary space or mapping domain.
    Space {
        /// Referenced space.
        source: SummarySpaceRef,
    },
}

/// Summarized dependent axis specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryDependentAxis {
    /// Axis coordinate name.
    pub name: String,
    /// Resolved coordinate element type.
    pub ty: SummaryType,
    /// Normalized domain definition.
    pub domain: SummaryDependentAxisDomain,
    /// Distinct binders referenced by this axis's domain.
    pub deps: Vec<SummarySpaceBoundBinder>,
}

/// Summarized normalized dependent space body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryDependentSpace {
    /// Compile-time generic parameter names in declaration order.
    pub type_param_names: Vec<String>,
    /// Axes in declaration order.
    pub axes: Vec<SummaryDependentAxis>,
    /// Normalized membership predicate.
    pub predicate: SummarySpaceBoundExpr,
    /// Distinct family value-parameter positions referenced anywhere in axes or predicate.
    pub value_param_deps: Vec<u32>,
}

/// Summarized body of a dependent sum (`∑`) or product (`∏`) binder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummarySpaceBinderBody {
    /// Ordinary space reference.
    Ref {
        /// Referenced space.
        space: SummarySpaceRef,
    },
    /// Applied space family inside the binder body (`F(t)`).
    Apply {
        /// Base family reference.
        base: SummarySpaceRef,
        /// Source span `(start, end)`.
        span: (u32, u32),
    },
}

/// Summarized resolved fiber descriptor for a dependent binder body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummarySpaceBinderFiber {
    /// Constant fiber space reference.
    Constant {
        /// Constant fiber space.
        space: SummarySpaceRef,
    },
    /// Constant family whose domain does not depend on the binder argument.
    ConstantDomain {
        /// Canonical root family nominal target.
        root: SummaryNominalType,
        /// Pre-bound generic/size arguments.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        generic_args: Vec<SummaryAppliedArg>,
        /// Specialized local domain.
        domain: SummarySpaceDomain,
    },
    /// Dependent family applied directly to the binder variable.
    Family {
        /// Canonical root family nominal target.
        root: SummaryNominalType,
        /// Pre-bound generic/size arguments.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        generic_args: Vec<SummaryAppliedArg>,
        /// Normalized dependent domain specification.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dependent_domain: Option<SummaryDependentSpace>,
        /// Value parameter index receiving the binder point.
        binder_param_index: usize,
        /// Expected type of the binder point parameter.
        binder_param_ty: SummaryType,
    },
    /// Nested dependent binder body.
    Nested,
}

/// Summarized dependent sum (`∑`) or product (`∏`) binder declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceBinder {
    /// Whether this binder is a dependent sum (`∑`) or product (`∏`).
    pub op: radix_module::syntax::SpaceBinderOp,
    /// Base domain space reference.
    pub domain: SummarySpaceRef,
    /// Binder parameter spelling.
    pub binder_name: String,
    /// Fiber body reference.
    pub body: SummarySpaceBinderBody,
    /// Resolved fiber classification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_fiber: Option<SummarySpaceBinderFiber>,
    /// Source span `(start, end)`.
    pub span: (u32, u32),
}

/// Checked space-family or partial-alias summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceFamily {
    /// Canonical root family nominal target.
    pub root: SummaryNominalType,
    /// Pre-bound generic/size/witness arguments accumulated by partial aliases.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub partial_args: Vec<SummaryAppliedArg>,
    /// Remaining generic/witness parameters awaiting specialization.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<SummarySpaceFamilyParam>,
    /// Remaining immutable value parameters awaiting application.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub value_params: Vec<SummarySpaceValueParam>,
    /// Checked domain when independent of all value arguments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constant_domain: Option<SummarySpaceDomain>,
    /// Normalized dependent body when the family references value parameters or earlier axes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dependent_domain: Option<SummaryDependentSpace>,
}

/// Computational space (`spatium`) declaration summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceExport {
    /// Declaration name in its home module.
    pub name: String,
    /// Generic parameters in declaration order.
    pub params: Vec<SummaryGenericParam>,
    /// Declaration-ordered `space`/`point` witness kinds parallel to `params`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub witness_kinds: Vec<Option<radix_module::syntax::SpaceParamKind>>,
    /// Immutable value parameters awaiting application.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub value_params: Vec<SummarySpaceValueParam>,
    /// Coordinate axes in declaration order.
    pub axes: Vec<SummarySpaceAxis>,
    /// Zero-argument expression methods in declaration order.
    pub methods: Vec<SummarySpaceMethod>,
    /// Whether this space is derived from another space expression.
    pub is_derived: bool,
    /// Checked domain facts (finite axes, extents, method axis dependencies, predicate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<SummarySpaceDomain>,
    /// Portable function-space identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mapping: Option<SummarySpaceMapping>,
    /// Portable relation descriptor with ordered endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relation: Option<SummarySpaceRef>,
    /// Portable space-family / partial-alias descriptor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<SummarySpaceFamily>,
    /// Portable dependent sum (`∑`) or product (`∏`) binder descriptor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binder: Option<SummarySpaceBinder>,
}

/// Portable function-space operands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceMapping {
    /// Declaration parameter names in order.
    pub type_param_names: Vec<String>,
    /// Input space.
    pub domain: SummarySpaceRef,
    /// Output space.
    pub codomain: SummarySpaceRef,
    /// Authoritative aliased reference, if any.
    pub alias: Option<SummarySpaceRef>,
}

/// Checked finite domain specification for a summarized `spatium`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceDomain {
    /// Generic parameter names in declaration order.
    pub type_param_names: Vec<String>,
    /// Checked axes in declaration order.
    pub axes: Vec<SummarySpaceDomainAxis>,
    /// Checked methods with axis dependencies.
    pub methods: Vec<SummarySpaceDomainMethod>,
    /// Normalized static membership predicate.
    pub predicate: SummarySpacePredicateExpr,
}

/// Summarized checked axis domain metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceDomainAxis {
    /// Coordinate name.
    pub name: String,
    /// Canonical source member identity when available.
    pub origin: Option<radix_types::space::SpaceMemberOrigin>,
    /// Resolved coordinate type.
    pub ty: SummaryType,
    /// Finite domain definition.
    pub domain: SummarySpaceAxisDomain,
    /// Symbolic or concrete axis extent.
    pub extent: SummaryIndex,
    /// Whether runtime duplicate checking is required.
    pub requires_runtime_uniqueness_check: bool,
}

/// Summarized checked space method metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceDomainMethod {
    /// Method name.
    pub name: String,
    /// Canonical source member identity when available.
    pub origin: Option<radix_types::space::SpaceMemberOrigin>,
    /// Resolved return type.
    pub return_ty: SummaryType,
    /// Axis dependencies encoded as zero-based axis ordinals.
    pub axis_deps: Vec<u32>,
    /// Original size parameter names and specialized index expressions.
    pub size_bindings: Vec<(String, SummaryIndex)>,
}

/// Summarized unit enum variant used as a constant axis value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceEnumVariant {
    /// Enclosing enum nominal identity.
    pub enum_type: SummaryNominalType,
    /// Variant name within the enum.
    pub variant_name: String,
}

/// Summarized compile-time axis value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum SummarySpaceAxisValue {
    /// Exact integer constant.
    Int(#[serde(with = "i128_str")] i128),
    /// Parameter-dependent natural expression.
    SizeExpr(SummaryIndex),
    /// Canonicalized finite IEEE-754 float bits.
    FloatBits(u64),
    /// Boolean literal value.
    Bool(bool),
    /// String or ASCII literal text.
    Text(String),
    /// Unit enum variant value.
    EnumVariant(SummarySpaceEnumVariant),
    /// Explicit `nil` literal.
    Nil,
    /// Structured point coordinate belonging to a nested space domain.
    Point {
        /// Space domain identity.
        space: SummarySpaceRef,
        /// Inner coordinate values in declaration order.
        coordinates: Vec<SummarySpaceAxisValue>,
    },
}

/// Summarized finite domain of one space axis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummarySpaceAxisDomain {
    /// Explicit coordinate list.
    Values {
        /// Ordered coordinate values.
        values: Vec<SummarySpaceAxisValue>,
    },
    /// Bounded integer range.
    IntRange {
        /// Lower bound expression.
        start: SummarySpaceAxisValue,
        /// Upper bound expression.
        end: SummarySpaceAxisValue,
        /// Inclusive upper bound flag.
        inclusive: bool,
        /// Positive integer stride.
        step: u64,
    },
    /// Named ordinary space domain supplying finite point coordinates.
    Space {
        /// Referenced source space.
        source: SummarySpaceRef,
    },
}

/// Summarized projection step along a nested point path in a space predicate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummarySpacePredicateProjectionStep {
    /// Inner coordinate axis selected by zero-based declaration order.
    Axis {
        /// Zero-based declaration order inside the current inner domain.
        order: u32,
        /// Inner axis coordinate name.
        name: String,
    },
    /// Zero-argument inner point method selected by zero-based declaration order.
    Method {
        /// Zero-based declaration order inside the current inner domain.
        order: u32,
        /// Inner method name.
        name: String,
    },
}

/// Summarized normalized space membership predicate expression.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummarySpacePredicateExpr {
    /// Constant scalar or `size`-parameterized value.
    Value {
        /// Constant value.
        value: SummarySpaceAxisValue,
    },
    /// Reference to axis coordinate by zero-based declaration order.
    Axis {
        /// Axis ordinal.
        order: u32,
    },
    /// Typed projection path starting from an outer coordinate axis.
    Projection {
        /// Outer coordinate axis ordinal.
        axis: u32,
        /// Inner axis or zero-argument method steps.
        steps: Vec<SummarySpacePredicateProjectionStep>,
        /// Resolved result type of the full projection path.
        ty: SummaryType,
    },
    /// Unary operator application.
    Unary {
        /// Unary operator.
        op: SpacePredicateUnOp,
        /// Operand expression.
        operand: Box<Self>,
    },
    /// Binary operator application.
    Binary {
        /// Binary operator.
        op: SpacePredicateBinOp,
        /// Left operand.
        lhs: Box<Self>,
        /// Right operand.
        rhs: Box<Self>,
    },
    /// Static integer range membership.
    InRange {
        /// Candidate expression.
        value: Box<Self>,
        /// Lower bound.
        start: Box<Self>,
        /// Upper bound.
        end: Box<Self>,
        /// Inclusive upper bound flag.
        inclusive: bool,
        /// Positive stride.
        step: u64,
        /// Negated membership (`∉`).
        negated: bool,
    },
    /// Static finite list membership.
    InList {
        /// Candidate expression.
        value: Box<Self>,
        /// Candidate set elements.
        elements: Vec<Self>,
        /// Negated membership (`∉`).
        negated: bool,
    },
}

/// One coordinate axis summary in a computational space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceAxis {
    /// Axis coordinate name.
    pub name: String,
    /// Axis coordinate type snapshot.
    pub ty: SummaryType,
}

/// One zero-argument method summary in a computational space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarySpaceMethod {
    /// Method name.
    pub name: String,
    /// Method return type snapshot.
    pub ret: SummaryType,
}

/// One enum/union variant summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryEnumVariant {
    /// Variant name.
    pub name: String,
    /// Payload fields in declaration order.
    pub fields: Vec<SummaryStructField>,
}

/// One method export summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryMethodExport {
    /// Method name.
    pub name: String,
    /// Callable signature.
    pub callable: SummaryCallable,
    /// Member visibility.
    pub visibility: MemberVisibility,
    /// `@ nondum` gates in source order.
    pub unavailable: Vec<SummaryUnavailable>,
}

/// Callable signature summary preserving order, modes, constraints, defaults, effects, and gates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryCallable {
    /// Generic parameters in declaration order.
    pub type_params: Vec<SummaryCallableParam>,
    /// Tensor edge-policy obligations in declaration order.
    pub tensor_edge_policy_requirements: Vec<SummaryTensorEdgePolicyRequirement>,
    /// Value parameters in declaration order.
    pub params: Vec<SummaryParam>,
    /// Return type.
    pub ret: Box<SummaryType>,
    /// Optional separate alternate-exit type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub err: Option<Box<SummaryType>>,
    /// Async flag.
    pub is_async: bool,
    /// Generator flag.
    pub is_generator: bool,
    /// Capture effect flag.
    pub is_capturing: bool,
    /// Purity effect flag.
    pub is_pure: bool,
    /// Read-only effect flag.
    pub is_readonly: bool,
    /// Allocation-free (`generis` / `static`) effect flag.
    pub is_static: bool,
    /// Receiver-write evidence (`Unavailable` means no complete summary was available).
    pub mutates_receiver: MetadataPresence<bool>,
    /// Optional closed body-eligibility proof.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eligibility: Option<SummaryEligibilityContract>,
    /// Optional authored device contract.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<SummaryDeviceContract>,
}

/// Closed body-eligibility contract attached to a callable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryEligibilityContract {
    /// Proof domain.
    pub proof: SummaryEligibilityProof,
    /// Body channel metadata.
    pub body: SummaryBodyChannel,
}

/// Authored device contract attached to a `@ nucleum` callable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryDeviceContract {
    /// Device role.
    pub role: SummaryDeviceRole,
    /// Launch visibility.
    pub visibility: SummaryDeviceVisibility,
    /// Body channel metadata (canonical template bytes are omitted).
    pub body: SummaryBodyChannel,
}

/// Device role tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryDeviceRole {
    /// `@ nucleum` compute kernel.
    Kernel,
}

/// Device launch visibility tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryDeviceVisibility {
    /// Public kernel entry candidate.
    Public,
    /// Private helper-only kernel.
    Private,
}

/// Portable body-channel metadata (never embeds raw canonical body template bytes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "channel", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummaryBodyChannel {
    /// Source body marker only; no HIR body is embedded.
    Source,
    /// Canonical body digest metadata only; template bytes are omitted from summaries.
    Canonical {
        /// Compilation profile.
        device_mode: DeviceMode,
        /// FNV-1a/64 hex digest reported by the producer.
        body_hash: String,
        /// Byte length of the omitted template.
        byte_len: u64,
    },
    /// No usable body available.
    Missing,
}

impl SummaryBodyChannel {
    /// Return the compact channel state tag for this body channel.
    #[must_use]
    pub const fn state(&self) -> SummaryBodyChannelState {
        match self {
            Self::Source => SummaryBodyChannelState::Source,
            Self::Canonical { .. } => SummaryBodyChannelState::Canonical,
            Self::Missing => SummaryBodyChannelState::Missing,
        }
    }
}

/// One `limes<P>()` obligation on a generic policy parameter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryTensorEdgePolicyRequirement {
    /// Policy parameter name.
    pub policy_param: String,
    /// Tensor element type.
    pub element_type: SummaryType,
    /// Static tensor rank.
    pub rank: usize,
}

/// One generic parameter on a callable declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryCallableParam {
    /// Parameter spelling.
    pub name: String,
    /// Parameter sort.
    pub kind: GenericParamKind,
    /// Generic constraint.
    pub constraint: SummaryTypeParamConstraint,
    /// Optional declaration-time default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<SummaryGenericParamDefault>,
    /// Optional scoped policy domain member spellings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<Vec<String>>,
    /// Whether `domain` holds named enum member identities.
    pub domain_named: bool,
}

/// Default value on a generic parameter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum SummaryGenericParamDefault {
    /// Type-valued default.
    Type(Box<SummaryType>),
    /// Size-valued default.
    Size(u64),
    /// Policy-valued default.
    Policy(String),
}

/// Generic parameter constraint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummaryTypeParamConstraint {
    /// Unconstrained.
    Any,
    /// Allowed alternatives in stored order.
    OneOf {
        /// Allowed types.
        options: Vec<SummaryType>,
    },
    /// Required interface bounds in declaration order.
    Implements {
        /// Contract bounds.
        bounds: Vec<SummaryType>,
    },
    /// Float constraint.
    Float,
    /// Signed integer constraint.
    Signed,
    /// Unsigned integer constraint.
    Unsigned,
    /// Raw bits constraint.
    Bits,
    /// Word-aligned constraint.
    Word,
    /// Page-aligned constraint.
    Page,
    /// Fixed-point decimal constraint.
    Decimal,
}

/// One value parameter on a callable signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryParam {
    /// Parameter type.
    pub ty: SummaryType,
    /// Passing mode.
    pub mode: SemanticParamMode,
    /// Whether the argument may be omitted.
    pub optional: bool,
    /// Whether the parameter is declared `sponte`.
    pub sponte: bool,
    /// Whether the parameter carries the `axis` marker.
    pub axis: bool,
    /// Whether the parameter declares a source default expression (distinct from `sponte`).
    #[serde(default)]
    pub has_default: bool,
}

/// Nominal category tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryNominalKind {
    /// Struct nominal.
    Struct,
    /// Enum/union nominal.
    Enum,
    /// Interface/contract nominal.
    Interface,
    /// Computational space nominal (`spatium`).
    Space,
}

/// Compiler-owned builtin nominal identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryBuiltinNominal {
    /// `Sermo` frame struct.
    Conversation,
    /// `Scrinium` frame struct.
    Vault,
    /// `Meus` frame struct.
    Mine,
    /// `Tuus` frame struct.
    Yours,
    /// `Status` frame enum.
    Status,
}

/// Structural reference to a nominal type (no producer-local `DefId`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryNominalType {
    /// Nominal category.
    pub kind: SummaryNominalKind,
    /// Canonical declaration spelling.
    pub name: String,
    /// Canonical home-module identity, when anchored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<InterfaceLibraryIdentity>,
    /// Whether `kind` was guessed by a syntax-only producer.
    pub kind_guessed: bool,
}

/// Portable compile-time policy argument.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum SummaryPolicyArg {
    /// Concrete policy name.
    Policy(String),
    /// Reference to an enclosing policy parameter.
    Param(String),
}

/// Kinded generic application argument.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum SummaryAppliedArg {
    /// Type argument.
    Type(SummaryType),
    /// Size/shape index argument.
    Size(SummaryIndex),
    /// Policy argument.
    Via(SummaryPolicyArg),
}

/// Portable index tree for capacities, dimensions, and tensor shapes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummaryIndex {
    /// Natural literal.
    Literal {
        /// Value.
        value: u64,
    },
    /// Declared size parameter name.
    Param {
        /// Parameter spelling.
        name: String,
    },
    /// Bounded dimension range.
    LengthRange {
        /// Inclusive lower bound.
        min: u64,
        /// Optional upper bound.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max: Option<u64>,
        /// Whether the upper bound is inclusive.
        inclusive: bool,
    },
    /// Affine offset expression.
    Affine {
        /// Base index.
        base: Box<SummaryIndex>,
        /// Signed offset.
        #[serde(with = "i128_str")]
        offset: i128,
    },
    /// Exact division expression.
    Divide {
        /// Numerator index.
        numerator: Box<SummaryIndex>,
        /// Positive divisor.
        divisor: u64,
    },
    /// Constant scaling expression.
    Scale {
        /// Base index.
        base: Box<SummaryIndex>,
        /// Multiplicative factor.
        factor: u64,
    },
    /// Symbolic or checked index addition.
    Add {
        /// Left-hand summand.
        lhs: Box<SummaryIndex>,
        /// Right-hand summand.
        rhs: Box<SummaryIndex>,
    },
    /// Symbolic or checked index subtraction.
    Subtract {
        /// Left-hand minuend.
        lhs: Box<SummaryIndex>,
        /// Right-hand subtrahend.
        rhs: Box<SummaryIndex>,
    },
    /// Ordered shape tuple.
    Tuple {
        /// Axis dimensions in declaration order.
        dims: Vec<SummaryIndex>,
    },
    /// Runtime extent from a formal tensor parameter axis.
    RuntimeTensorParameterAxis {
        /// Zero-based parameter position.
        parameter: u32,
        /// Zero-based axis position.
        axis: u32,
    },
    /// Runtime extent from a tensor field on a formal parameter.
    RuntimeTensorParameterFieldAxis {
        /// Zero-based parameter position.
        parameter: u32,
        /// Ordered field path.
        fields: Vec<String>,
        /// Zero-based axis position.
        axis: u32,
    },
    /// Runtime extent from an axis of a formal `list<tensor<..>>` parameter element.
    RuntimeListElementParameterAxis {
        /// Zero-based parameter position.
        parameter: u32,
        /// Zero-based axis position.
        axis: u32,
    },
    /// Runtime extent supplied by a formal scalar parameter.
    RuntimeScalarParameter {
        /// Zero-based parameter position.
        parameter: u32,
    },
    /// Omitted shape sentinel.
    Unspecified,
}

/// Arena-independent structural type representation mirrored from [`InterfaceTypeSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummaryType {
    /// Primitive semantic type.
    Primitive {
        /// Primitive kind.
        value: Primitive,
    },
    /// Tensor edge policy selector.
    TensorEdgePolicy {
        /// Builtin policy.
        value: BuiltinTensorEdgePolicy,
    },
    /// Unbounded list.
    Array {
        /// Element type.
        element: Box<SummaryType>,
    },
    /// Bounded list.
    BoundedArray {
        /// Element type.
        element: Box<SummaryType>,
        /// Capacity index.
        capacity: SummaryIndex,
    },
    /// Ranged-length list.
    RangedArray {
        /// Element type.
        element: Box<SummaryType>,
        /// Inclusive minimum length.
        min: u64,
        /// Optional inclusive maximum length.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max: Option<u64>,
    },
    /// Unbounded queue.
    Queue {
        /// Element type.
        element: Box<SummaryType>,
    },
    /// Bounded queue.
    BoundedQueue {
        /// Element type.
        element: Box<SummaryType>,
        /// Capacity index.
        capacity: SummaryIndex,
    },
    /// Unbounded stack.
    Stack {
        /// Element type.
        element: Box<SummaryType>,
    },
    /// Bounded stack.
    BoundedStack {
        /// Element type.
        element: Box<SummaryType>,
        /// Capacity index.
        capacity: SummaryIndex,
    },
    /// Map container.
    Map {
        /// Key type.
        key: Box<SummaryType>,
        /// Value type.
        value: Box<SummaryType>,
    },
    /// Ledger container.
    Ledger {
        /// Key type.
        key: Box<SummaryType>,
        /// Value type.
        value: Box<SummaryType>,
    },
    /// Structural record with sorted field keys.
    Record {
        /// Record fields keyed by owned name.
        fields: BTreeMap<String, SummaryType>,
    },
    /// Set container.
    Set {
        /// Element type.
        element: Box<SummaryType>,
    },
    /// Asynchronous result.
    Promise {
        /// Success type.
        inner: Box<SummaryType>,
    },
    /// Failable asynchronous result.
    PromiseFailable {
        /// Success type.
        success: Box<SummaryType>,
        /// Alternate-exit type.
        alternate: Box<SummaryType>,
    },
    /// Synchronous cursor.
    Cursor {
        /// Item type.
        item: Box<SummaryType>,
    },
    /// Asynchronous cursor.
    AsyncCursor {
        /// Item type.
        item: Box<SummaryType>,
        /// Alternate-exit type.
        alternate: Box<SummaryType>,
    },
    /// Dense tensor.
    Tensor {
        /// Element type.
        element: Box<SummaryType>,
        /// Shape index.
        shape: SummaryIndex,
    },
    /// Vector.
    Vector {
        /// Element type.
        element: Box<SummaryType>,
        /// Width index.
        width: SummaryIndex,
    },
    /// Matrix.
    Matrix {
        /// Element type.
        element: Box<SummaryType>,
        /// Shape index.
        shape: SummaryIndex,
    },
    /// Sparse tensor.
    Sparse {
        /// Element type.
        element: Box<SummaryType>,
        /// Shape index.
        shape: SummaryIndex,
    },
    /// Atomic cell.
    Atomic {
        /// Element type.
        element: Box<SummaryType>,
    },
    /// Complex number.
    Complex {
        /// Element type.
        element: Box<SummaryType>,
    },
    /// Interval.
    Interval {
        /// Bound type.
        bound: Box<SummaryType>,
    },
    /// Fixed-width numeric type.
    SizedNumeric {
        /// Numeric family.
        primitive: Primitive,
        /// Fixed width.
        width: NumericWidth,
    },
    /// Raw bits.
    Bits {
        /// Bit width.
        width: BitsWidth,
    },
    /// Page-aligned buffer.
    Pages {
        /// Page count index.
        count: SummaryIndex,
    },
    /// Wrapping integer word.
    ModularWord {
        /// Width.
        width: NumericWidth,
    },
    /// Saturating integer word.
    SaturatingWord {
        /// Width.
        width: NumericWidth,
    },
    /// Ranged integer cell.
    RangedInt {
        /// Overflow policy.
        policy: IntPolicy,
        /// Word width.
        width: NumericWidth,
        /// Inclusive lower bound.
        #[serde(with = "i128_str")]
        lo: i128,
        /// Inclusive upper bound.
        #[serde(with = "i128_str")]
        hi: i128,
    },
    /// Policy-qualified float cell.
    PolicyFloat {
        /// Overflow policy.
        policy: FloatPolicy,
        /// Float width.
        width: NumericWidth,
    },
    /// Instant at fixed precision.
    SizedInstant {
        /// Precision.
        precision: InstansPrecision,
    },
    /// Optional value.
    Option {
        /// Inner type.
        inner: Box<SummaryType>,
    },
    /// Reference type.
    Ref {
        /// Mutability posture.
        mutability: SemanticMutability,
        /// Referenced type.
        inner: Box<SummaryType>,
    },
    /// Nested callable signature.
    Func {
        /// Callable signature.
        callable: SummaryCallable,
    },
    /// Type parameter reference.
    Param {
        /// Parameter name.
        name: String,
    },
    /// Generic application preserving argument order and kind.
    Applied {
        /// Base type.
        base: Box<SummaryType>,
        /// Ordered kinded arguments.
        args: Vec<SummaryAppliedArg>,
    },
    /// Union members in stored order.
    Union {
        /// Member types.
        members: Vec<SummaryType>,
    },
    /// Intersection members in stored order.
    Intersection {
        /// Member types.
        members: Vec<SummaryType>,
    },
    /// Positional tuple.
    Tuple {
        /// Element types in order.
        elements: Vec<SummaryType>,
    },
    /// Compiler-owned builtin nominal.
    BuiltinNominal {
        /// Builtin tag.
        builtin: SummaryBuiltinNominal,
    },
    /// User/library nominal reference.
    Nominal {
        /// Nominal identity and spelling.
        nominal: SummaryNominalType,
    },
    /// Priority queue.
    Heap {
        /// Element type.
        element: Box<SummaryType>,
        /// Optional capacity index.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        capacity: Option<SummaryIndex>,
        /// Pop direction.
        direction: HeapDirection,
    },
    /// Computational space point (`punctum<S>` / `point<S>`).
    Point {
        /// Referenced space expression.
        space: Box<SummarySpaceRef>,
    },
    /// Domain-indexed field signature.
    Field {
        /// Receiving domain.
        domain: Box<SummarySpaceRef>,
        /// Scalar payload.
        element: Box<SummaryType>,
        /// Static backing layout.
        layout: radix_types::FieldLayout,
    },
}

/// Portable space reference inside a declaration summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummarySpaceRef {
    /// Nominal space reference.
    Named {
        /// Anchored nominal target.
        nominal: SummaryNominalType,
    },
    /// Generic specialization.
    Specialize {
        /// Base space reference.
        base: Box<SummarySpaceRef>,
        /// Applied generic arguments.
        args: Vec<SummaryAppliedArg>,
    },
    /// Inline refinement block.
    Refine {
        /// Base space reference.
        base: Box<SummarySpaceRef>,
        /// Refinement byte range.
        span: (u32, u32),
        /// Checked normalized predicate, if available.
        predicate: Option<Box<SummarySpacePredicateExpr>>,
    },
    /// Space of total functions from the domain to the codomain.
    Mapping {
        /// Input space.
        domain: Box<SummarySpaceRef>,
        /// Output space.
        codomain: Box<SummarySpaceRef>,
    },
    /// Binary domain algebra operation.
    Binary {
        /// Left operand.
        left: Box<SummarySpaceRef>,
        /// Operator.
        op: radix_module::syntax::SpaceBinOp,
        /// Right operand.
        right: Box<SummarySpaceRef>,
    },
    /// Directed relation with ordered endpoints.
    Relation {
        /// Left endpoint.
        left: Box<SummarySpaceRef>,
        /// Right endpoint.
        right: Box<SummarySpaceRef>,
    },
    /// Positional reference to an enclosing generic `space T` witness parameter.
    Param {
        /// Zero-based index into the enclosing family's generic parameter list.
        index: u32,
    },
    /// Dependent sum (`∑`) or product (`∏`) binder with alpha-invariant scope.
    Binder {
        /// Whether this binder is a dependent sum (`∑`) or product (`∏`).
        op: radix_module::syntax::SpaceBinderOp,
        /// Base domain space reference.
        domain: Box<SummarySpaceRef>,
        /// Fiber domain space reference.
        body: Box<SummarySpaceRef>,
        /// Source interval `(start, end)`.
        span: (u32, u32),
    },
    /// De Bruijn reference to an enclosing [`Self::Binder`] (`0` = innermost).
    BinderVar {
        /// Zero-based binder depth relative to the enclosing `Binder` stack.
        depth: u32,
    },
}

struct BuildContext<'a> {
    module: &'a LogicalModuleId,
    interface_identity: &'a InterfaceLibraryIdentity,
    has_explicit_interface_identity: bool,
    local_nominals: BTreeMap<String, BTreeSet<SummaryNominalKind>>,
    requirements: BTreeSet<LiveProviderRequirement>,
}

impl BuildContext<'_> {
    fn anchor_nominal(
        &mut self,
        export_name: &str,
        nominal: &InterfaceNominalType,
    ) -> SummaryNominalType {
        let kind = nominal.kind.into();
        let identity = if let Some(existing) = &nominal.identity {
            Some(existing.clone())
        } else if self.is_local_nominal(&nominal.name, kind, nominal.kind_guessed) {
            // Identity-less local references inside a provider interface are anchored to this
            // provider's canonical interface identity so two unrelated providers exporting
            // same-named types never collide or become falsely ambiguous on reload.
            Some(self.interface_identity.clone())
        } else {
            if !self.has_explicit_interface_identity {
                self.requirements
                    .insert(LiveProviderRequirement::UnresolvedNominalIdentity {
                        export_name: export_name.to_owned(),
                        nominal_name: nominal.name.clone(),
                    });
            }
            None
        };
        SummaryNominalType {
            kind,
            name: nominal.name.clone(),
            identity,
            kind_guessed: nominal.kind_guessed,
        }
    }

    fn is_local_nominal(&self, name: &str, kind: SummaryNominalKind, kind_guessed: bool) -> bool {
        let Some(kinds) = self.local_nominals.get(name) else {
            return false;
        };
        kind_guessed || kinds.contains(&kind)
    }

    fn inspect_callable_requirements(&mut self, label: &str, callable: &InterfaceCallable) {
        if !callable.eligibility_contract_valid() {
            self.requirements
                .insert(LiveProviderRequirement::InvalidEligibilityContract {
                    export_name: label.to_owned(),
                });
        }
        if let Some(device) = &callable.device {
            self.requirements
                .insert(LiveProviderRequirement::KernelBody {
                    export_name: label.to_owned(),
                    channel: body_channel_state(&device.body),
                });
        }
        if let Some(elig) = &callable.eligibility {
            self.requirements
                .insert(LiveProviderRequirement::EligibilityProofBody {
                    export_name: label.to_owned(),
                    proof: elig.proof.into(),
                });
        }
    }

    fn build_type(&mut self, label: &str, ty: &InterfaceTypeSnapshot) -> SummaryType {
        match ty {
            InterfaceTypeSnapshot::Primitive(value) => SummaryType::Primitive { value: *value },
            InterfaceTypeSnapshot::TensorEdgePolicy(value) => {
                SummaryType::TensorEdgePolicy { value: *value }
            }
            InterfaceTypeSnapshot::Array(element) => SummaryType::Array {
                element: Box::new(self.build_type(label, element)),
            },
            InterfaceTypeSnapshot::BoundedArray(element, capacity) => SummaryType::BoundedArray {
                element: Box::new(self.build_type(label, element)),
                capacity: build_index(capacity),
            },
            InterfaceTypeSnapshot::RangedArray { element, min, max } => SummaryType::RangedArray {
                element: Box::new(self.build_type(label, element)),
                min: *min,
                max: *max,
            },
            InterfaceTypeSnapshot::Queue(element) => SummaryType::Queue {
                element: Box::new(self.build_type(label, element)),
            },
            InterfaceTypeSnapshot::BoundedQueue(element, capacity) => SummaryType::BoundedQueue {
                element: Box::new(self.build_type(label, element)),
                capacity: build_index(capacity),
            },
            InterfaceTypeSnapshot::Stack(element) => SummaryType::Stack {
                element: Box::new(self.build_type(label, element)),
            },
            InterfaceTypeSnapshot::BoundedStack(element, capacity) => SummaryType::BoundedStack {
                element: Box::new(self.build_type(label, element)),
                capacity: build_index(capacity),
            },
            InterfaceTypeSnapshot::Map(key, value) => SummaryType::Map {
                key: Box::new(self.build_type(label, key)),
                value: Box::new(self.build_type(label, value)),
            },
            InterfaceTypeSnapshot::Ledger(key, value) => SummaryType::Ledger {
                key: Box::new(self.build_type(label, key)),
                value: Box::new(self.build_type(label, value)),
            },
            InterfaceTypeSnapshot::Record(fields) => SummaryType::Record {
                fields: fields
                    .iter()
                    .map(|(name, field_ty)| (name.clone(), self.build_type(label, field_ty)))
                    .collect(),
            },
            InterfaceTypeSnapshot::Set(element) => SummaryType::Set {
                element: Box::new(self.build_type(label, element)),
            },
            InterfaceTypeSnapshot::Promissum(inner) => SummaryType::Promise {
                inner: Box::new(self.build_type(label, inner)),
            },
            InterfaceTypeSnapshot::PromissumFailable(success, alternate) => {
                SummaryType::PromiseFailable {
                    success: Box::new(self.build_type(label, success)),
                    alternate: Box::new(self.build_type(label, alternate)),
                }
            }
            InterfaceTypeSnapshot::Cursor(item) => SummaryType::Cursor {
                item: Box::new(self.build_type(label, item)),
            },
            InterfaceTypeSnapshot::AsyncCursor(item, alternate) => SummaryType::AsyncCursor {
                item: Box::new(self.build_type(label, item)),
                alternate: Box::new(self.build_type(label, alternate)),
            },
            InterfaceTypeSnapshot::Tensor(element, shape) => SummaryType::Tensor {
                element: Box::new(self.build_type(label, element)),
                shape: build_index(shape),
            },
            InterfaceTypeSnapshot::Vector(element, width) => SummaryType::Vector {
                element: Box::new(self.build_type(label, element)),
                width: build_index(width),
            },
            InterfaceTypeSnapshot::Matrix(element, shape) => SummaryType::Matrix {
                element: Box::new(self.build_type(label, element)),
                shape: build_index(shape),
            },
            InterfaceTypeSnapshot::Sparsa(element, shape) => SummaryType::Sparse {
                element: Box::new(self.build_type(label, element)),
                shape: build_index(shape),
            },
            InterfaceTypeSnapshot::Atomic(element) => SummaryType::Atomic {
                element: Box::new(self.build_type(label, element)),
            },
            InterfaceTypeSnapshot::Complex(element) => SummaryType::Complex {
                element: Box::new(self.build_type(label, element)),
            },
            InterfaceTypeSnapshot::Intervallum(bound) => SummaryType::Interval {
                bound: Box::new(self.build_type(label, bound)),
            },
            InterfaceTypeSnapshot::SizedNumeric(primitive, width) => SummaryType::SizedNumeric {
                primitive: *primitive,
                width: *width,
            },
            InterfaceTypeSnapshot::Bits(width) => SummaryType::Bits { width: *width },
            InterfaceTypeSnapshot::Pages(count) => SummaryType::Pages {
                count: build_index(count),
            },
            InterfaceTypeSnapshot::ModularWord(width) => SummaryType::ModularWord { width: *width },
            InterfaceTypeSnapshot::SaturatingWord(width) => {
                SummaryType::SaturatingWord { width: *width }
            }
            InterfaceTypeSnapshot::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => SummaryType::RangedInt {
                policy: *policy,
                width: *width,
                lo: *lo,
                hi: *hi,
            },
            InterfaceTypeSnapshot::PolicyFloat(policy, width) => SummaryType::PolicyFloat {
                policy: *policy,
                width: *width,
            },
            InterfaceTypeSnapshot::SizedInstans(precision) => SummaryType::SizedInstant {
                precision: *precision,
            },
            InterfaceTypeSnapshot::Option(inner) => SummaryType::Option {
                inner: Box::new(self.build_type(label, inner)),
            },
            InterfaceTypeSnapshot::Ref(mutability, inner) => SummaryType::Ref {
                mutability: *mutability,
                inner: Box::new(self.build_type(label, inner)),
            },
            InterfaceTypeSnapshot::Func(callable) => SummaryType::Func {
                callable: self.build_callable(label, callable),
            },
            InterfaceTypeSnapshot::Param(name) => SummaryType::Param { name: name.clone() },
            InterfaceTypeSnapshot::Applied(base, args) => SummaryType::Applied {
                base: Box::new(self.build_type(label, base)),
                args: args
                    .iter()
                    .map(|arg| match arg {
                        InterfaceAppliedArg::Type(ty) => {
                            SummaryAppliedArg::Type(self.build_type(label, ty))
                        }
                        InterfaceAppliedArg::Size(index) => {
                            SummaryAppliedArg::Size(build_index(index))
                        }
                        InterfaceAppliedArg::Via(policy) => SummaryAppliedArg::Via(match policy {
                            InterfacePolicyArg::Policy(name) => {
                                SummaryPolicyArg::Policy(name.clone())
                            }
                            InterfacePolicyArg::Param(name) => {
                                SummaryPolicyArg::Param(name.clone())
                            }
                        }),
                    })
                    .collect(),
            },
            InterfaceTypeSnapshot::Union(members) => SummaryType::Union {
                members: members
                    .iter()
                    .map(|member| self.build_type(label, member))
                    .collect(),
            },
            InterfaceTypeSnapshot::Intersection(members) => SummaryType::Intersection {
                members: members
                    .iter()
                    .map(|member| self.build_type(label, member))
                    .collect(),
            },
            InterfaceTypeSnapshot::Tuple(elements) => SummaryType::Tuple {
                elements: elements
                    .iter()
                    .map(|element| self.build_type(label, element))
                    .collect(),
            },
            InterfaceTypeSnapshot::BuiltinNominal(builtin) => SummaryType::BuiltinNominal {
                builtin: (*builtin).into(),
            },
            InterfaceTypeSnapshot::Nominal(nominal) => SummaryType::Nominal {
                nominal: self.anchor_nominal(label, nominal),
            },
            InterfaceTypeSnapshot::Heap(element, capacity, direction) => SummaryType::Heap {
                element: Box::new(self.build_type(label, element)),
                capacity: capacity.as_ref().map(build_index),
                direction: *direction,
            },
            InterfaceTypeSnapshot::Point(space) => SummaryType::Point {
                space: Box::new(self.build_space_ref(label, space)),
            },
            InterfaceTypeSnapshot::Field {
                domain,
                element,
                layout,
            } => SummaryType::Field {
                domain: Box::new(self.build_space_ref(label, domain)),
                element: Box::new(self.build_type(label, element)),
                layout: *layout,
            },
        }
    }

    fn build_space_ref(
        &mut self,
        label: &str,
        space: &radix_semantic_core::file_interface::InterfaceSpaceRef,
    ) -> SummarySpaceRef {
        match space {
            radix_semantic_core::file_interface::InterfaceSpaceRef::Named(nominal) => {
                SummarySpaceRef::Named {
                    nominal: self.anchor_nominal(label, nominal),
                }
            }
            radix_semantic_core::file_interface::InterfaceSpaceRef::Specialize { base, args } => {
                SummarySpaceRef::Specialize {
                    base: Box::new(self.build_space_ref(label, base)),
                    args: args
                        .iter()
                        .map(|arg| match arg {
                            InterfaceAppliedArg::Type(ty) => {
                                SummaryAppliedArg::Type(self.build_type(label, ty))
                            }
                            InterfaceAppliedArg::Size(index) => {
                                SummaryAppliedArg::Size(build_index(index))
                            }
                            InterfaceAppliedArg::Via(policy) => {
                                SummaryAppliedArg::Via(match policy {
                                    InterfacePolicyArg::Policy(name) => {
                                        SummaryPolicyArg::Policy(name.clone())
                                    }
                                    InterfacePolicyArg::Param(name) => {
                                        SummaryPolicyArg::Param(name.clone())
                                    }
                                })
                            }
                        })
                        .collect(),
                }
            }
            radix_semantic_core::file_interface::InterfaceSpaceRef::Refine {
                base,
                span,
                predicate,
            } => SummarySpaceRef::Refine {
                base: Box::new(self.build_space_ref(label, base)),
                span: *span,
                predicate: predicate
                    .as_ref()
                    .map(|predicate| Box::new(self.build_space_predicate_expr(label, predicate))),
            },
            radix_semantic_core::file_interface::InterfaceSpaceRef::Mapping {
                domain,
                codomain,
            } => SummarySpaceRef::Mapping {
                domain: Box::new(self.build_space_ref(label, domain)),
                codomain: Box::new(self.build_space_ref(label, codomain)),
            },
            radix_semantic_core::file_interface::InterfaceSpaceRef::Binary { left, op, right } => {
                SummarySpaceRef::Binary {
                    left: Box::new(self.build_space_ref(label, left)),
                    op: *op,
                    right: Box::new(self.build_space_ref(label, right)),
                }
            }
            radix_semantic_core::file_interface::InterfaceSpaceRef::Relation { left, right } => {
                SummarySpaceRef::Relation {
                    left: Box::new(self.build_space_ref(label, left)),
                    right: Box::new(self.build_space_ref(label, right)),
                }
            }
            radix_semantic_core::file_interface::InterfaceSpaceRef::Param { index } => {
                SummarySpaceRef::Param { index: *index }
            }
            radix_semantic_core::file_interface::InterfaceSpaceRef::Binder {
                op,
                domain,
                body,
                span,
            } => SummarySpaceRef::Binder {
                op: *op,
                domain: Box::new(self.build_space_ref(label, domain)),
                body: Box::new(self.build_space_ref(label, body)),
                span: *span,
            },
            radix_semantic_core::file_interface::InterfaceSpaceRef::BinderVar { depth } => {
                SummarySpaceRef::BinderVar { depth: *depth }
            }
        }
    }

    fn build_callable(&mut self, label: &str, callable: &InterfaceCallable) -> SummaryCallable {
        self.inspect_callable_requirements(label, callable);
        let type_params = callable
            .type_params
            .iter()
            .map(|param| SummaryCallableParam {
                name: param.name.clone(),
                kind: param.kind,
                constraint: self.build_constraint(label, &param.constraint),
                default: param
                    .default
                    .as_ref()
                    .map(|default| self.build_generic_default(label, default)),
                domain: param.domain.clone(),
                domain_named: param.domain_named,
            })
            .collect();
        let tensor_edge_policy_requirements = callable
            .tensor_edge_policy_requirements
            .iter()
            .map(|req| SummaryTensorEdgePolicyRequirement {
                policy_param: req.policy_param.clone(),
                element_type: self.build_type(label, &req.element_type),
                rank: req.rank,
            })
            .collect();
        let params = callable
            .params
            .iter()
            .map(|param| SummaryParam {
                ty: self.build_type(label, &param.ty),
                mode: param.mode,
                optional: param.optional,
                sponte: param.sponte,
                axis: param.axis,
                has_default: param.has_default,
            })
            .collect();
        let ret = Box::new(self.build_type(label, &callable.ret));
        let err = callable
            .err
            .as_ref()
            .map(|err_ty| Box::new(self.build_type(label, err_ty)));
        SummaryCallable {
            type_params,
            tensor_edge_policy_requirements,
            params,
            ret,
            err,
            is_async: callable.is_async,
            is_generator: callable.is_generator,
            is_capturing: callable.is_capturing,
            is_pure: callable.is_pure,
            is_readonly: callable.is_readonly,
            is_static: callable.is_static,
            mutates_receiver: match callable.mutates_receiver {
                Some(value) => MetadataPresence::Known(value),
                None => MetadataPresence::Unavailable,
            },
            eligibility: callable
                .eligibility
                .as_ref()
                .map(|contract| SummaryEligibilityContract {
                    proof: contract.proof.into(),
                    body: build_body_channel(&contract.body),
                }),
            device: callable
                .device
                .as_ref()
                .map(|contract| SummaryDeviceContract {
                    role: contract.role.into(),
                    visibility: contract.visibility.into(),
                    body: build_body_channel(&contract.body),
                }),
        }
    }

    fn build_constraint(
        &mut self,
        label: &str,
        constraint: &InterfaceTypeParamConstraint,
    ) -> SummaryTypeParamConstraint {
        match constraint {
            InterfaceTypeParamConstraint::Any => SummaryTypeParamConstraint::Any,
            InterfaceTypeParamConstraint::OneOf(options) => SummaryTypeParamConstraint::OneOf {
                options: options
                    .iter()
                    .map(|option| self.build_type(label, option))
                    .collect(),
            },
            InterfaceTypeParamConstraint::Implements(bounds) => {
                SummaryTypeParamConstraint::Implements {
                    bounds: bounds
                        .iter()
                        .map(|bound| self.build_type(label, bound))
                        .collect(),
                }
            }
            InterfaceTypeParamConstraint::Float => SummaryTypeParamConstraint::Float,
            InterfaceTypeParamConstraint::Signed => SummaryTypeParamConstraint::Signed,
            InterfaceTypeParamConstraint::Unsigned => SummaryTypeParamConstraint::Unsigned,
            InterfaceTypeParamConstraint::Bits => SummaryTypeParamConstraint::Bits,
            InterfaceTypeParamConstraint::Word => SummaryTypeParamConstraint::Word,
            InterfaceTypeParamConstraint::Page => SummaryTypeParamConstraint::Page,
            InterfaceTypeParamConstraint::Decimal => SummaryTypeParamConstraint::Decimal,
        }
    }

    fn build_generic_default(
        &mut self,
        label: &str,
        default: &InterfaceGenericParamDefault,
    ) -> SummaryGenericParamDefault {
        match default {
            InterfaceGenericParamDefault::Typus(ty) => {
                SummaryGenericParamDefault::Type(Box::new(self.build_type(label, ty)))
            }
            InterfaceGenericParamDefault::Magnitudo(value) => {
                SummaryGenericParamDefault::Size(*value)
            }
            InterfaceGenericParamDefault::Via(member) => {
                SummaryGenericParamDefault::Policy(member.clone())
            }
        }
    }

    fn build_generic_params(
        &mut self,
        label: &str,
        params: &[InterfaceGenericParam],
    ) -> Vec<SummaryGenericParam> {
        params
            .iter()
            .map(|param| SummaryGenericParam {
                name: param.name.clone(),
                kind: param.kind,
                default: param
                    .default
                    .as_ref()
                    .map(|default| self.build_generic_default(label, default)),
                domain: param.domain.clone(),
                domain_named: param.domain_named,
            })
            .collect()
    }

    fn build_field(
        &mut self,
        owner_name: &str,
        field: &InterfaceStructField,
    ) -> SummaryStructField {
        let default_state = if field.default.is_some() {
            self.requirements
                .insert(LiveProviderRequirement::FieldDefaultBody {
                    owner_name: owner_name.to_owned(),
                    field_name: field.name.clone(),
                });
            SummaryFieldDefault::RequiresLiveProvider
        } else {
            SummaryFieldDefault::Absent
        };
        SummaryStructField {
            name: field.name.clone(),
            ty: self.build_type(owner_name, &field.ty),
            optional: field.optional,
            required: field.required,
            default_state,
            modifier: field.modifier,
            visibility: field.visibility,
        }
    }

    fn build_method(
        &mut self,
        owner_name: &str,
        method: &InterfaceMethodExport,
    ) -> SummaryMethodExport {
        let label = format!("{owner_name}.{}", method.name);
        SummaryMethodExport {
            name: method.name.clone(),
            callable: self.build_callable(&label, &method.callable),
            visibility: method.visibility,
            unavailable: method.unavailable.iter().map(build_unavailable).collect(),
        }
    }

    fn build_space_bound_expr(
        &mut self,
        owner_name: &str,
        expr: &InterfaceSpaceBoundExpr,
    ) -> SummarySpaceBoundExpr {
        match expr {
            InterfaceSpaceBoundExpr::Value(value) => SummarySpaceBoundExpr::Value {
                value: self.build_space_axis_value(owner_name, value),
            },
            InterfaceSpaceBoundExpr::Binder(binder) => SummarySpaceBoundExpr::Binder {
                binder: build_space_bound_binder(*binder),
            },
            InterfaceSpaceBoundExpr::Projection { binder, steps, ty } => {
                SummarySpaceBoundExpr::Projection {
                    binder: build_space_bound_binder(*binder),
                    steps: steps
                        .iter()
                        .map(|step| match step {
                            InterfaceSpacePredicateProjectionStep::Axis { order, name } => {
                                SummarySpacePredicateProjectionStep::Axis {
                                    order: *order,
                                    name: name.clone(),
                                }
                            }
                            InterfaceSpacePredicateProjectionStep::Method { order, name } => {
                                SummarySpacePredicateProjectionStep::Method {
                                    order: *order,
                                    name: name.clone(),
                                }
                            }
                        })
                        .collect(),
                    ty: self.build_type(owner_name, ty),
                }
            }
            InterfaceSpaceBoundExpr::Unary { op, operand } => SummarySpaceBoundExpr::Unary {
                op: *op,
                operand: Box::new(self.build_space_bound_expr(owner_name, operand)),
            },
            InterfaceSpaceBoundExpr::Binary { op, lhs, rhs } => SummarySpaceBoundExpr::Binary {
                op: *op,
                lhs: Box::new(self.build_space_bound_expr(owner_name, lhs)),
                rhs: Box::new(self.build_space_bound_expr(owner_name, rhs)),
            },
            InterfaceSpaceBoundExpr::InRange {
                value,
                start,
                end,
                inclusive,
                step,
                negated,
            } => SummarySpaceBoundExpr::InRange {
                value: Box::new(self.build_space_bound_expr(owner_name, value)),
                start: Box::new(self.build_space_bound_expr(owner_name, start)),
                end: Box::new(self.build_space_bound_expr(owner_name, end)),
                inclusive: *inclusive,
                step: *step,
                negated: *negated,
            },
            InterfaceSpaceBoundExpr::InList {
                value,
                elements,
                negated,
            } => SummarySpaceBoundExpr::InList {
                value: Box::new(self.build_space_bound_expr(owner_name, value)),
                elements: elements
                    .iter()
                    .map(|elem| self.build_space_bound_expr(owner_name, elem))
                    .collect(),
                negated: *negated,
            },
        }
    }

    fn build_dependent_space(
        &mut self,
        owner_name: &str,
        dep: &InterfaceDependentSpace,
    ) -> SummaryDependentSpace {
        SummaryDependentSpace {
            type_param_names: dep.type_param_names.clone(),
            axes: dep
                .axes
                .iter()
                .map(|axis: &InterfaceDependentAxis| SummaryDependentAxis {
                    name: axis.name.clone(),
                    ty: self.build_type(&format!("{owner_name}.{}", axis.name), &axis.ty),
                    domain: match &axis.domain {
                        InterfaceDependentAxisDomain::Values(values) => {
                            SummaryDependentAxisDomain::Values {
                                values: values
                                    .iter()
                                    .map(|expr| self.build_space_bound_expr(owner_name, expr))
                                    .collect(),
                            }
                        }
                        InterfaceDependentAxisDomain::IntRange {
                            start,
                            end,
                            inclusive,
                            step,
                        } => SummaryDependentAxisDomain::IntRange {
                            start: self.build_space_bound_expr(owner_name, start),
                            end: self.build_space_bound_expr(owner_name, end),
                            inclusive: *inclusive,
                            step: *step,
                        },
                        InterfaceDependentAxisDomain::Space(source) => {
                            SummaryDependentAxisDomain::Space {
                                source: self.build_space_ref(owner_name, source),
                            }
                        }
                    },
                    deps: axis
                        .deps
                        .iter()
                        .copied()
                        .map(build_space_bound_binder)
                        .collect(),
                })
                .collect(),
            predicate: self.build_space_bound_expr(owner_name, &dep.predicate),
            value_param_deps: dep.value_param_deps.clone(),
        }
    }

    fn build_applied_args(
        &mut self,
        owner_name: &str,
        args: &[InterfaceAppliedArg],
    ) -> Vec<SummaryAppliedArg> {
        args.iter()
            .map(|arg| match arg {
                InterfaceAppliedArg::Type(ty) => {
                    SummaryAppliedArg::Type(self.build_type(owner_name, ty))
                }
                InterfaceAppliedArg::Size(index) => SummaryAppliedArg::Size(build_index(index)),
                InterfaceAppliedArg::Via(policy) => SummaryAppliedArg::Via(match policy {
                    InterfacePolicyArg::Policy(name) => SummaryPolicyArg::Policy(name.clone()),
                    InterfacePolicyArg::Param(name) => SummaryPolicyArg::Param(name.clone()),
                }),
            })
            .collect()
    }

    fn build_space_binder(
        &mut self,
        owner_name: &str,
        binder: &InterfaceSpaceBinder,
    ) -> SummarySpaceBinder {
        SummarySpaceBinder {
            op: binder.op,
            domain: self.build_space_ref(owner_name, &binder.domain),
            binder_name: binder.binder_name.clone(),
            body: match &binder.body {
                InterfaceSpaceBinderBody::Ref(space) => SummarySpaceBinderBody::Ref {
                    space: self.build_space_ref(owner_name, space),
                },
                InterfaceSpaceBinderBody::Apply { base, span } => SummarySpaceBinderBody::Apply {
                    base: self.build_space_ref(owner_name, base),
                    span: *span,
                },
            },
            body_fiber: binder.body_fiber.as_ref().map(|fiber| match fiber {
                InterfaceSpaceBinderFiber::Constant(space) => SummarySpaceBinderFiber::Constant {
                    space: self.build_space_ref(owner_name, space),
                },
                InterfaceSpaceBinderFiber::ConstantDomain {
                    root,
                    generic_args,
                    domain,
                } => SummarySpaceBinderFiber::ConstantDomain {
                    root: self.anchor_nominal(owner_name, root),
                    generic_args: self.build_applied_args(owner_name, generic_args),
                    domain: self.build_space_domain(owner_name, domain),
                },
                InterfaceSpaceBinderFiber::Family {
                    root,
                    generic_args,
                    dependent_domain,
                    binder_param_index,
                    binder_param_ty,
                } => SummarySpaceBinderFiber::Family {
                    root: self.anchor_nominal(owner_name, root),
                    generic_args: self.build_applied_args(owner_name, generic_args),
                    dependent_domain: dependent_domain
                        .as_ref()
                        .map(|dep| self.build_dependent_space(owner_name, dep)),
                    binder_param_index: *binder_param_index,
                    binder_param_ty: self.build_type(owner_name, binder_param_ty),
                },
                InterfaceSpaceBinderFiber::Nested => SummarySpaceBinderFiber::Nested,
            }),
            span: binder.span,
        }
    }

    fn build_space_domain(
        &mut self,
        owner_name: &str,
        domain: &InterfaceSpaceDomain,
    ) -> SummarySpaceDomain {
        SummarySpaceDomain {
            type_param_names: domain.type_param_names.clone(),
            axes: domain
                .axes
                .iter()
                .map(|axis| SummarySpaceDomainAxis {
                    name: axis.name.clone(),
                    origin: axis.origin.clone(),
                    ty: self.build_type(&format!("{owner_name}.{}", axis.name), &axis.ty),
                    domain: self.build_space_axis_domain(owner_name, &axis.domain),
                    extent: build_index(&axis.extent),
                    requires_runtime_uniqueness_check: axis.requires_runtime_uniqueness_check,
                })
                .collect(),
            methods: domain
                .methods
                .iter()
                .map(|method| SummarySpaceDomainMethod {
                    name: method.name.clone(),
                    origin: method.origin.clone(),
                    return_ty: self
                        .build_type(&format!("{owner_name}.{}", method.name), &method.return_ty),
                    axis_deps: method.axis_deps.clone(),
                    size_bindings: method
                        .size_bindings
                        .iter()
                        .map(|(name, index)| (name.clone(), build_index(index)))
                        .collect(),
                })
                .collect(),
            predicate: self.build_space_predicate_expr(owner_name, &domain.predicate),
        }
    }

    fn build_space_axis_value(
        &mut self,
        owner_name: &str,
        value: &InterfaceSpaceAxisValue,
    ) -> SummarySpaceAxisValue {
        match value {
            InterfaceSpaceAxisValue::Int(v) => SummarySpaceAxisValue::Int(*v),
            InterfaceSpaceAxisValue::SizeExpr(index) => {
                SummarySpaceAxisValue::SizeExpr(build_index(index))
            }
            InterfaceSpaceAxisValue::FloatBits(bits) => SummarySpaceAxisValue::FloatBits(*bits),
            InterfaceSpaceAxisValue::Bool(b) => SummarySpaceAxisValue::Bool(*b),
            InterfaceSpaceAxisValue::Text(text) => SummarySpaceAxisValue::Text(text.clone()),
            InterfaceSpaceAxisValue::EnumVariant(variant) => {
                SummarySpaceAxisValue::EnumVariant(SummarySpaceEnumVariant {
                    enum_type: self.anchor_nominal(owner_name, &variant.enum_type),
                    variant_name: variant.variant_name.clone(),
                })
            }
            InterfaceSpaceAxisValue::Nil => SummarySpaceAxisValue::Nil,
            InterfaceSpaceAxisValue::Point { space, coordinates } => SummarySpaceAxisValue::Point {
                space: self.build_space_ref(owner_name, space),
                coordinates: coordinates
                    .iter()
                    .map(|coord| self.build_space_axis_value(owner_name, coord))
                    .collect(),
            },
        }
    }

    fn build_space_axis_domain(
        &mut self,
        owner_name: &str,
        domain: &InterfaceSpaceAxisDomain,
    ) -> SummarySpaceAxisDomain {
        match domain {
            InterfaceSpaceAxisDomain::Values(values) => SummarySpaceAxisDomain::Values {
                values: values
                    .iter()
                    .map(|value| self.build_space_axis_value(owner_name, value))
                    .collect(),
            },
            InterfaceSpaceAxisDomain::IntRange {
                start,
                end,
                inclusive,
                step,
            } => SummarySpaceAxisDomain::IntRange {
                start: self.build_space_axis_value(owner_name, start),
                end: self.build_space_axis_value(owner_name, end),
                inclusive: *inclusive,
                step: *step,
            },
            InterfaceSpaceAxisDomain::Space(source) => SummarySpaceAxisDomain::Space {
                source: self.build_space_ref(owner_name, source),
            },
        }
    }

    fn build_space_predicate_expr(
        &mut self,
        owner_name: &str,
        expr: &InterfaceSpacePredicateExpr,
    ) -> SummarySpacePredicateExpr {
        match expr {
            InterfaceSpacePredicateExpr::Value(value) => SummarySpacePredicateExpr::Value {
                value: self.build_space_axis_value(owner_name, value),
            },
            InterfaceSpacePredicateExpr::Axis(order) => {
                SummarySpacePredicateExpr::Axis { order: *order }
            }
            InterfaceSpacePredicateExpr::Projection { axis, steps, ty } => {
                SummarySpacePredicateExpr::Projection {
                    axis: *axis,
                    steps: steps
                        .iter()
                        .map(|step| match step {
                            InterfaceSpacePredicateProjectionStep::Axis { order, name } => {
                                SummarySpacePredicateProjectionStep::Axis {
                                    order: *order,
                                    name: name.clone(),
                                }
                            }
                            InterfaceSpacePredicateProjectionStep::Method { order, name } => {
                                SummarySpacePredicateProjectionStep::Method {
                                    order: *order,
                                    name: name.clone(),
                                }
                            }
                        })
                        .collect(),
                    ty: self.build_type(owner_name, ty),
                }
            }
            InterfaceSpacePredicateExpr::Unary { op, operand } => {
                SummarySpacePredicateExpr::Unary {
                    op: *op,
                    operand: Box::new(self.build_space_predicate_expr(owner_name, operand)),
                }
            }
            InterfaceSpacePredicateExpr::Binary { op, lhs, rhs } => {
                SummarySpacePredicateExpr::Binary {
                    op: *op,
                    lhs: Box::new(self.build_space_predicate_expr(owner_name, lhs)),
                    rhs: Box::new(self.build_space_predicate_expr(owner_name, rhs)),
                }
            }
            InterfaceSpacePredicateExpr::InRange {
                value,
                start,
                end,
                inclusive,
                step,
                negated,
            } => SummarySpacePredicateExpr::InRange {
                value: Box::new(self.build_space_predicate_expr(owner_name, value)),
                start: Box::new(self.build_space_predicate_expr(owner_name, start)),
                end: Box::new(self.build_space_predicate_expr(owner_name, end)),
                inclusive: *inclusive,
                step: *step,
                negated: *negated,
            },
            InterfaceSpacePredicateExpr::InList {
                value,
                elements,
                negated,
            } => SummarySpacePredicateExpr::InList {
                value: Box::new(self.build_space_predicate_expr(owner_name, value)),
                elements: elements
                    .iter()
                    .map(|elem| self.build_space_predicate_expr(owner_name, elem))
                    .collect(),
                negated: *negated,
            },
        }
    }

    fn declaration_id(
        &self,
        kind: SummaryDeclarationKind,
        export_name: &str,
    ) -> (DeclarationId, Option<String>, SummaryVisibility) {
        match export_name.rsplit_once('.') {
            Some((prefix, canonical)) => (
                DeclarationId {
                    module: self.module.clone(),
                    kind,
                    name: canonical.to_owned(),
                },
                Some(prefix.to_owned()),
                SummaryVisibility::Reexport,
            ),
            None => (
                DeclarationId {
                    module: self.module.clone(),
                    kind,
                    name: export_name.to_owned(),
                },
                None,
                SummaryVisibility::Public,
            ),
        }
    }
}

impl DeclarationSummary {
    /// Build a versioned, owned [`DeclarationSummary`] from a provider's [`FileInterface`].
    ///
    /// Local identity-less nominal references matching this provider's exports are anchored to the
    /// summary's canonical `interface_identity` so unrelated providers never collide when reloaded.
    /// Live-only evidence (`device_source_bodies`), unembedded bodies, and missing metadata are
    /// recorded explicitly in [`Self::eligibility`].
    ///
    /// # Errors
    ///
    /// Returns [`DeclarationSummaryError`] if `module` fails identity validation or the resulting
    /// summary fails invariant validation.
    pub fn from_file_interface(
        module: LogicalModuleId,
        interface: &FileInterface,
    ) -> Result<Self, DeclarationSummaryError> {
        module.validate("summary.module.source_path")?;
        let has_explicit_interface_identity = interface.identity.is_some();
        let interface_identity = interface
            .identity
            .clone()
            .unwrap_or_else(|| canonical_interface_identity_for_module(&module));

        let mut local_nominals: BTreeMap<String, BTreeSet<SummaryNominalKind>> = BTreeMap::new();
        for (export_name, export) in &interface.exports {
            let nominal_kind = match &export.kind {
                FileExportKind::Struct(_) => Some(SummaryNominalKind::Struct),
                FileExportKind::Enum(_) => Some(SummaryNominalKind::Enum),
                FileExportKind::Interface(_) => Some(SummaryNominalKind::Interface),
                FileExportKind::Space(_) => Some(SummaryNominalKind::Space),
                FileExportKind::Function(_)
                | FileExportKind::TypeAlias(_)
                | FileExportKind::Const(..) => None,
            };
            if let Some(kind) = nominal_kind {
                local_nominals
                    .entry(export_name.clone())
                    .or_default()
                    .insert(kind);
                if let Some((_, canonical)) = export_name.rsplit_once('.') {
                    local_nominals
                        .entry(canonical.to_owned())
                        .or_default()
                        .insert(kind);
                }
            }
        }

        let mut ctx = BuildContext {
            module: &module,
            interface_identity: &interface_identity,
            has_explicit_interface_identity,
            local_nominals,
            requirements: BTreeSet::new(),
        };

        if interface.device_source_bodies.is_some() {
            ctx.requirements
                .insert(LiveProviderRequirement::DeviceSourceBodies);
        }

        for (export_name, maybe_template) in &interface.field_walk_templates {
            ctx.requirements
                .insert(LiveProviderRequirement::FieldWalkTemplateBody {
                    export_name: export_name.clone(),
                    has_portable_template: maybe_template.is_some(),
                });
        }

        let mut exports = BTreeMap::new();
        let mut export_ids: BTreeMap<String, (DeclarationId, SummaryMemberMap)> = BTreeMap::new();

        for (export_name, export) in &interface.exports {
            let deprecation = interface.deprecated.get(export_name).map(build_deprecation);
            let comparable_type_params =
                presence_from_opt(interface.comparable_type_params.get(export_name).cloned());

            let (decl_kind, summary_kind, members) = match &export.kind {
                FileExportKind::Function(callable) => {
                    let built_callable = ctx.build_callable(export_name, callable);
                    let unavailable = presence_from_opt(
                        interface
                            .unavailable
                            .get(export_name)
                            .map(|gates| gates.iter().map(build_unavailable).collect()),
                    );
                    let param_names =
                        presence_from_opt(interface.function_param_names.get(export_name).cloned());
                    let unbound_size_params = presence_from_opt(
                        interface.unbound_size_params.get(export_name).map(|rows| {
                            rows.iter()
                                .map(|(index, name, whole_shape)| SummaryUnboundSizeParam {
                                    index: *index,
                                    name: name.clone(),
                                    whole_shape: *whole_shape,
                                })
                                .collect()
                        }),
                    );
                    let word_policy_params = presence_from_opt(
                        interface.word_policy_params.get(export_name).map(|rows| {
                            rows.iter()
                                .map(|(index, name, slot)| SummaryWordPolicyParam {
                                    index: *index,
                                    name: name.clone(),
                                    slot: *slot,
                                })
                                .collect()
                        }),
                    );
                    let shader_contract_role =
                        interface.shader_contract_roles.get(export_name).cloned();
                    let field_walk_template = match interface.field_walk_templates.get(export_name)
                    {
                        None => SummaryFieldWalkTemplateState::Absent,
                        Some(Some(_)) => SummaryFieldWalkTemplateState::NotEmbedded,
                        Some(None) => SummaryFieldWalkTemplateState::MissingBody,
                    };
                    (
                        SummaryDeclarationKind::Function,
                        SummaryExportKind::Function {
                            callable: built_callable,
                            unavailable,
                            comparable_type_params,
                            param_names,
                            unbound_size_params,
                            word_policy_params,
                            shader_contract_role,
                            field_walk_template,
                        },
                        SummaryMemberMap::default(),
                    )
                }
                FileExportKind::TypeAlias(alias) => (
                    SummaryDeclarationKind::TypeAlias,
                    SummaryExportKind::TypeAlias {
                        alias: SummaryAliasExport {
                            name: alias.name.clone(),
                            params: ctx.build_generic_params(export_name, &alias.params),
                            body: ctx.build_type(export_name, &alias.body),
                        },
                        comparable_type_params,
                    },
                    SummaryMemberMap::default(),
                ),
                FileExportKind::Struct(strukt) => {
                    let mut member_map = SummaryMemberMap::default();
                    for field in &strukt.fields {
                        member_map.insert(field.name.clone(), SummaryMemberKind::Field);
                    }
                    for method in &strukt.methods {
                        member_map.insert(method.name.clone(), SummaryMemberKind::Method);
                    }
                    let structure = SummaryStructExport {
                        is_json: strukt.is_json,
                        implements: strukt
                            .implements
                            .iter()
                            .map(|contract| ctx.build_type(export_name, contract))
                            .collect(),
                        name: strukt.name.clone(),
                        params: ctx.build_generic_params(export_name, &strukt.params),
                        fields: strukt
                            .fields
                            .iter()
                            .map(|field| ctx.build_field(export_name, field))
                            .collect(),
                        methods: strukt
                            .methods
                            .iter()
                            .map(|method| ctx.build_method(export_name, method))
                            .collect(),
                        annotation_contract: strukt
                            .annotation_contract
                            .as_ref()
                            .map(build_annotation_contract),
                    };
                    let assoc_size_supplies = presence_from_opt(
                        interface.assoc_size_supplies.get(export_name).map(|rows| {
                            rows.iter()
                                .map(|row| SummaryAssocSizeSupplyRow {
                                    name: row.name.clone(),
                                    supply: match &row.supply {
                                        InterfaceAssocSizeSupply::Literal(value) => {
                                            SummaryAssocSizeSupply::Literal(*value)
                                        }
                                        InterfaceAssocSizeSupply::ParamRef(name) => {
                                            SummaryAssocSizeSupply::ParamRef(name.clone())
                                        }
                                    },
                                })
                                .collect()
                        }),
                    );
                    (
                        SummaryDeclarationKind::Struct,
                        SummaryExportKind::Struct {
                            structure,
                            assoc_size_supplies,
                            comparable_type_params,
                        },
                        member_map,
                    )
                }
                FileExportKind::Enum(enm) => {
                    let mut member_map = SummaryMemberMap::default();
                    for variant in &enm.variants {
                        member_map.insert(variant.name.clone(), SummaryMemberKind::Variant);
                    }
                    for field in &enm.shared_fields {
                        member_map.insert(field.name.clone(), SummaryMemberKind::Field);
                    }
                    for method in &enm.methods {
                        member_map.insert(method.name.clone(), SummaryMemberKind::Method);
                    }
                    let nominal = SummaryNominalExport {
                        name: enm.name.clone(),
                        params: ctx.build_generic_params(export_name, &enm.params),
                        methods: enm
                            .methods
                            .iter()
                            .map(|method| ctx.build_method(export_name, method))
                            .collect(),
                        variants: enm
                            .variants
                            .iter()
                            .map(|variant| SummaryEnumVariant {
                                name: variant.name.clone(),
                                fields: variant
                                    .fields
                                    .iter()
                                    .map(|field| {
                                        ctx.build_field(
                                            &format!("{export_name}.{}", variant.name),
                                            field,
                                        )
                                    })
                                    .collect(),
                            })
                            .collect(),
                        shared_fields: enm
                            .shared_fields
                            .iter()
                            .map(|field| ctx.build_field(export_name, field))
                            .collect(),
                        radix_contract: enm.radix_contract.clone(),
                    };
                    (
                        SummaryDeclarationKind::Enum,
                        SummaryExportKind::Enum {
                            nominal,
                            comparable_type_params,
                        },
                        member_map,
                    )
                }
                FileExportKind::Interface(iface) => {
                    let mut member_map = SummaryMemberMap::default();
                    for method in &iface.methods {
                        member_map.insert(method.name.clone(), SummaryMemberKind::Method);
                    }
                    let nominal = SummaryNominalExport {
                        name: iface.name.clone(),
                        params: ctx.build_generic_params(export_name, &iface.params),
                        methods: iface
                            .methods
                            .iter()
                            .map(|method| ctx.build_method(export_name, method))
                            .collect(),
                        variants: Vec::new(),
                        shared_fields: Vec::new(),
                        radix_contract: iface.radix_contract.clone(),
                    };
                    let assoc_size_requirements = presence_from_opt(
                        interface.assoc_size_requirements.get(export_name).cloned(),
                    );
                    (
                        SummaryDeclarationKind::Interface,
                        SummaryExportKind::Interface {
                            nominal,
                            assoc_size_requirements,
                            comparable_type_params,
                        },
                        member_map,
                    )
                }
                FileExportKind::Const(ty, value) => {
                    let built_ty = ctx.build_type(export_name, ty);
                    let built_value = match value {
                        Some(const_val) => MetadataPresence::Known(build_const_value(const_val)),
                        None => {
                            ctx.requirements
                                .insert(LiveProviderRequirement::UnfoldedConstBody {
                                    export_name: export_name.clone(),
                                });
                            MetadataPresence::Unavailable
                        }
                    };
                    (
                        SummaryDeclarationKind::Const,
                        SummaryExportKind::Const {
                            ty: built_ty,
                            value: built_value,
                        },
                        SummaryMemberMap::default(),
                    )
                }
                FileExportKind::Space(space) => {
                    let mut member_map = SummaryMemberMap::default();
                    for axis in &space.axes {
                        member_map.insert(axis.name.clone(), SummaryMemberKind::Axis);
                    }
                    for method in &space.methods {
                        member_map.insert(method.name.clone(), SummaryMemberKind::Method);
                    }
                    let summary_space = SummarySpaceExport {
                        name: space.name.clone(),
                        params: ctx.build_generic_params(export_name, &space.params),
                        witness_kinds: space.witness_kinds.clone(),
                        value_params: space
                            .value_params
                            .iter()
                            .map(|param| SummarySpaceValueParam {
                                name: param.name.clone(),
                                ty: ctx.build_type(
                                    &format!("{export_name}({})", param.name),
                                    &param.ty,
                                ),
                                used: param.used,
                            })
                            .collect(),
                        axes: space
                            .axes
                            .iter()
                            .map(|axis| SummarySpaceAxis {
                                name: axis.name.clone(),
                                ty: ctx
                                    .build_type(&format!("{export_name}.{}", axis.name), &axis.ty),
                            })
                            .collect(),
                        methods: space
                            .methods
                            .iter()
                            .map(|method| SummarySpaceMethod {
                                name: method.name.clone(),
                                ret: ctx.build_type(
                                    &format!("{export_name}.{}", method.name),
                                    &method.ret,
                                ),
                            })
                            .collect(),
                        is_derived: space.is_derived,
                        relation: space
                            .relation
                            .as_ref()
                            .map(|relation| ctx.build_space_ref(export_name, relation)),
                        mapping: space.mapping.as_ref().map(|mapping| SummarySpaceMapping {
                            type_param_names: mapping.type_param_names.clone(),
                            domain: ctx.build_space_ref(export_name, &mapping.domain),
                            codomain: ctx.build_space_ref(export_name, &mapping.codomain),
                            alias: mapping
                                .alias
                                .as_ref()
                                .map(|alias| ctx.build_space_ref(export_name, alias)),
                        }),
                        domain: space
                            .domain
                            .as_ref()
                            .map(|domain| ctx.build_space_domain(export_name, domain)),
                        family: space.family.as_ref().map(|family| SummarySpaceFamily {
                            root: ctx.anchor_nominal(export_name, &family.root),
                            partial_args: family
                                .partial_args
                                .iter()
                                .map(|arg| match arg {
                                    InterfaceAppliedArg::Type(ty) => {
                                        SummaryAppliedArg::Type(ctx.build_type(export_name, ty))
                                    }
                                    InterfaceAppliedArg::Size(index) => {
                                        SummaryAppliedArg::Size(build_index(index))
                                    }
                                    InterfaceAppliedArg::Via(policy) => {
                                        SummaryAppliedArg::Via(match policy {
                                            InterfacePolicyArg::Policy(name) => {
                                                SummaryPolicyArg::Policy(name.clone())
                                            }
                                            InterfacePolicyArg::Param(name) => {
                                                SummaryPolicyArg::Param(name.clone())
                                            }
                                        })
                                    }
                                })
                                .collect(),
                            params: family
                                .params
                                .iter()
                                .map(|param| SummarySpaceFamilyParam {
                                    name: param.name.clone(),
                                    kind: param.kind,
                                    is_size: param.is_size,
                                })
                                .collect(),
                            value_params: family
                                .value_params
                                .iter()
                                .map(|param| SummarySpaceValueParam {
                                    name: param.name.clone(),
                                    ty: ctx.build_type(
                                        &format!("{export_name}({})", param.name),
                                        &param.ty,
                                    ),
                                    used: param.used,
                                })
                                .collect(),
                            constant_domain: family
                                .constant_domain
                                .as_ref()
                                .map(|domain| ctx.build_space_domain(export_name, domain)),
                            dependent_domain: family
                                .dependent_domain
                                .as_ref()
                                .map(|dep| ctx.build_dependent_space(export_name, dep)),
                        }),
                        binder: space
                            .binder
                            .as_ref()
                            .map(|binder| ctx.build_space_binder(export_name, binder)),
                    };
                    let comparable_type_params = presence_from_opt(
                        interface.comparable_type_params.get(export_name).cloned(),
                    );
                    (
                        SummaryDeclarationKind::Space,
                        SummaryExportKind::Space {
                            space: summary_space,
                            comparable_type_params,
                        },
                        member_map,
                    )
                }
            };

            let (id, reexport_prefix, visibility) = ctx.declaration_id(decl_kind, export_name);
            export_ids.insert(export_name.clone(), (id.clone(), members));
            exports.insert(
                export_name.clone(),
                SummaryExport {
                    export_name: export_name.clone(),
                    id,
                    reexport_prefix,
                    visibility,
                    deprecation,
                    kind: summary_kind,
                },
            );
        }

        let mut routes = BTreeMap::new();
        for (route_key, route) in &interface.routes {
            let label = format!("@ad:{route_key}");
            routes.insert(
                route_key.clone(),
                SummaryRouteExport {
                    route: route.route.clone(),
                    handler: route.handler.clone(),
                    opener: route.opener.as_ref().map(|ty| ctx.build_type(&label, ty)),
                    reply: route.reply.as_ref().map(|ty| ctx.build_type(&label, ty)),
                    error: route.error.as_ref().map(|ty| ctx.build_type(&label, ty)),
                    kind: route.kind.into(),
                    failable: route.failable,
                    external: route.external,
                },
            );
        }

        let mut deprecated_members = Vec::new();
        for ((owner_name, member_name), dep) in &interface.deprecated_members {
            let (owner_id, member_kind) = match export_ids.get(owner_name) {
                Some((id, members)) => (
                    id.clone(),
                    members
                        .get(member_name)
                        .copied()
                        .unwrap_or(SummaryMemberKind::Unknown),
                ),
                None => (
                    DeclarationId {
                        module: module.clone(),
                        kind: SummaryDeclarationKind::Struct,
                        name: owner_name.clone(),
                    },
                    SummaryMemberKind::Unknown,
                ),
            };
            deprecated_members.push(SummaryMemberDeprecation {
                member: MemberId {
                    owner: owner_id,
                    kind: member_kind,
                    name: member_name.clone(),
                },
                deprecation: build_deprecation(dep),
            });
        }
        deprecated_members.sort_by(|left, right| left.member.cmp(&right.member));

        let orphans = collect_orphan_metadata(interface, &exports);
        let orphan_metadata = (!orphans.is_empty()).then_some(orphans);

        let eligibility = if ctx.requirements.is_empty() {
            SummaryEligibility::SelfContained
        } else {
            SummaryEligibility::RequiresLiveProvider {
                reasons: ctx.requirements.into_iter().collect(),
            }
        };

        let inventory = compute_inventory(&exports, &routes);
        let summary = Self {
            schema_version: DECLARATION_SUMMARY_SCHEMA_VERSION,
            module,
            interface_identity,
            eligibility,
            inventory,
            exports,
            routes,
            air_callables: interface.air_callables.clone(),
            module_deprecation: interface.module_deprecation.as_ref().map(build_deprecation),
            deprecated_members,
            orphan_metadata,
        };
        summary.validate()?;
        Ok(summary)
    }

    /// Returns `true` only when this summary is complete without any live provider body.
    pub const fn is_self_contained(&self) -> bool {
        self.eligibility.is_self_contained()
    }

    /// Borrow explicit live-provider requirements, or an empty slice when self-contained.
    pub fn live_provider_requirements(&self) -> &[LiveProviderRequirement] {
        self.eligibility.reasons()
    }

    /// Borrow the summary's validated declaration inventory.
    pub const fn inventory(&self) -> &DeclarationInventory {
        &self.inventory
    }

    /// Validate schema version, module identity, export key/identity consistency, inventory, and
    /// eligibility invariants.
    ///
    /// # Errors
    ///
    /// Returns [`DeclarationSummaryError`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), DeclarationSummaryError> {
        if self.schema_version != DECLARATION_SUMMARY_SCHEMA_VERSION {
            return Err(DeclarationSummaryError::UnsupportedVersion {
                found: self.schema_version,
                expected: DECLARATION_SUMMARY_SCHEMA_VERSION,
            });
        }
        self.module.validate("summary.module.source_path")?;
        super::validate_non_empty_field(
            "summary.interface_identity.provider",
            &self.interface_identity.provider,
        )?;
        if let Some(package) = &self.interface_identity.package {
            super::validate_non_empty_field("summary.interface_identity.package", package)?;
        }
        for (key, export) in &self.exports {
            if key != &export.export_name {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!(
                        "export key `{key}` does not match export_name `{}`",
                        export.export_name
                    ),
                });
            }
            if export.id.module != self.module {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!(
                        "export `{key}` id module `{}` does not match summary module `{}`",
                        export.id.module.canonical_label(),
                        self.module.canonical_label()
                    ),
                });
            }
            if export.id.name.is_empty() || export.id.name.contains('\0') {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!("export `{key}` has an empty or NUL declaration name"),
                });
            }
            let expected_name = match &export.reexport_prefix {
                Some(prefix) => format!("{prefix}.{}", export.id.name),
                None => export.id.name.clone(),
            };
            if expected_name != export.export_name {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!("export `{key}` does not match prefix+name `{expected_name}`"),
                });
            }
            let kind_matches = matches!(
                (&export.id.kind, &export.kind),
                (
                    SummaryDeclarationKind::Function,
                    SummaryExportKind::Function { .. }
                ) | (
                    SummaryDeclarationKind::TypeAlias,
                    SummaryExportKind::TypeAlias { .. }
                ) | (
                    SummaryDeclarationKind::Struct,
                    SummaryExportKind::Struct { .. }
                ) | (SummaryDeclarationKind::Enum, SummaryExportKind::Enum { .. })
                    | (
                        SummaryDeclarationKind::Interface,
                        SummaryExportKind::Interface { .. }
                    )
                    | (
                        SummaryDeclarationKind::Space,
                        SummaryExportKind::Space { .. }
                    )
                    | (
                        SummaryDeclarationKind::Const,
                        SummaryExportKind::Const { .. }
                    )
            );
            if !kind_matches {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!("export `{key}` id.kind does not match payload kind"),
                });
            }
            if let SummaryExportKind::Space { space, .. } = &export.kind {
                validate_summary_space_export(key, space)?;
            }
        }
        for (route_key, route) in &self.routes {
            if route_key != &route.route {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!(
                        "route key `{route_key}` does not match route `{}`",
                        route.route
                    ),
                });
            }
        }
        for entry in &self.deprecated_members {
            if entry.member.owner.module != self.module {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!(
                        "deprecated member `{}` owner module `{}` does not match summary module `{}`",
                        entry.member.name,
                        entry.member.owner.module.canonical_label(),
                        self.module.canonical_label()
                    ),
                });
            }
        }
        if let SummaryEligibility::RequiresLiveProvider { reasons } = &self.eligibility {
            if reasons.is_empty() {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: "requires_live_provider eligibility must list at least one reason"
                        .to_owned(),
                });
            }
            for pair in reasons.windows(2) {
                if pair[0] >= pair[1] {
                    return Err(DeclarationSummaryError::InvalidSummary {
                        detail: "live-provider requirements must be strictly sorted and unique"
                            .to_owned(),
                    });
                }
            }
        }
        let expected_inventory = compute_inventory(&self.exports, &self.routes);
        if self.inventory != expected_inventory {
            return Err(DeclarationSummaryError::InvalidSummary {
                detail: "declaration summary inventory does not match exports/routes".to_owned(),
            });
        }
        Ok(())
    }

    /// Encode this summary as deterministic canonical JSON after validating invariants.
    ///
    /// # Errors
    ///
    /// Returns [`DeclarationSummaryError`] if validation or JSON encoding fails.
    pub fn to_canonical_json(&self) -> Result<String, DeclarationSummaryError> {
        self.validate()?;
        serde_json::to_string(self).map_err(|error| DeclarationSummaryError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    /// Decode and validate a canonical JSON [`DeclarationSummary`].
    ///
    /// `schema_version` is checked before full struct decoding so older or future versions always
    /// return [`DeclarationSummaryError::UnsupportedVersion`] even when their fields differ.
    ///
    /// # Errors
    ///
    /// Returns [`DeclarationSummaryError`] on missing, malformed, or unsupported versions,
    /// unknown fields, invalid JSON, or invariant violations.
    pub fn from_canonical_json(input: &str) -> Result<Self, DeclarationSummaryError> {
        let value: serde_json::Value = serde_json::from_str(input).map_err(|error| {
            DeclarationSummaryError::InvalidEncoding {
                detail: error.to_string(),
            }
        })?;
        let object = value
            .as_object()
            .ok_or_else(|| DeclarationSummaryError::InvalidEncoding {
                detail: "declaration summary root must be a JSON object".to_owned(),
            })?;
        let raw_version = object
            .get("schema_version")
            .ok_or(DeclarationSummaryError::MissingVersion)?;
        let version_u64 =
            raw_version
                .as_u64()
                .ok_or_else(|| DeclarationSummaryError::InvalidVersion {
                    detail: format!("expected unsigned integer, found {raw_version}"),
                })?;
        let found =
            u32::try_from(version_u64).map_err(|_| DeclarationSummaryError::InvalidVersion {
                detail: format!("schema_version {version_u64} exceeds u32::MAX"),
            })?;
        if found != DECLARATION_SUMMARY_SCHEMA_VERSION {
            return Err(DeclarationSummaryError::UnsupportedVersion {
                found,
                expected: DECLARATION_SUMMARY_SCHEMA_VERSION,
            });
        }
        let summary: Self = serde_json::from_value(value).map_err(|error| {
            DeclarationSummaryError::InvalidEncoding {
                detail: error.to_string(),
            }
        })?;
        summary.validate()?;
        Ok(summary)
    }

    /// Compute the lowercase SHA-256 hex digest of this summary's canonical JSON encoding.
    ///
    /// # Errors
    ///
    /// Returns [`DeclarationSummaryError`] if validation or canonical JSON encoding fails.
    pub fn digest(&self) -> Result<Sha256Hex, DeclarationSummaryError> {
        let json = self.to_canonical_json()?;
        Ok(Sha256Hex::of_bytes(json.as_bytes()))
    }

    /// Reconstruct an independent [`FileInterface`] suitable for importing into fresh semantic
    /// arenas.
    ///
    /// Live-only fields (`device_source_bodies`, `source_alias_key`) are always `None`.
    /// Omitted canonical kernel template bytes reconstruct as `InterfaceBodyChannel::Missing`
    /// (fail-closed), and omitted field-default / `field_walk_template` bodies stay `None`.
    ///
    /// # Errors
    ///
    /// Returns [`DeclarationSummaryError`] if the summary fails validation.
    pub fn to_file_interface(&self) -> Result<FileInterface, DeclarationSummaryError> {
        self.validate()?;
        let mut interface = FileInterface::new().with_identity(self.interface_identity.clone());
        interface.air_callables = self.air_callables.clone();
        interface.module_deprecation = self.module_deprecation.as_ref().map(rebuild_deprecation);

        for (export_name, export) in &self.exports {
            if let Some(dep) = &export.deprecation {
                interface
                    .deprecated
                    .insert(export_name.clone(), rebuild_deprecation(dep));
            }
            let kind = match &export.kind {
                SummaryExportKind::Function {
                    callable,
                    unavailable,
                    comparable_type_params,
                    param_names,
                    unbound_size_params,
                    word_policy_params,
                    shader_contract_role,
                    field_walk_template,
                } => {
                    if let MetadataPresence::Known(gates) = unavailable {
                        interface.unavailable.insert(
                            export_name.clone(),
                            gates.iter().map(rebuild_unavailable).collect(),
                        );
                    }
                    if let MetadataPresence::Known(flags) = comparable_type_params {
                        interface
                            .comparable_type_params
                            .insert(export_name.clone(), flags.clone());
                    }
                    if let MetadataPresence::Known(names) = param_names {
                        interface
                            .function_param_names
                            .insert(export_name.clone(), names.clone());
                    }
                    if let MetadataPresence::Known(rows) = unbound_size_params {
                        interface.unbound_size_params.insert(
                            export_name.clone(),
                            rows.iter()
                                .map(|row| (row.index, row.name.clone(), row.whole_shape))
                                .collect(),
                        );
                    }
                    if let MetadataPresence::Known(rows) = word_policy_params {
                        interface.word_policy_params.insert(
                            export_name.clone(),
                            rows.iter()
                                .map(|row| (row.index, row.name.clone(), row.slot))
                                .collect(),
                        );
                    }
                    if let Some(role) = shader_contract_role {
                        interface
                            .shader_contract_roles
                            .insert(export_name.clone(), role.clone());
                    }
                    if matches!(
                        field_walk_template,
                        SummaryFieldWalkTemplateState::NotEmbedded
                            | SummaryFieldWalkTemplateState::MissingBody
                    ) {
                        // Fail-closed: never fabricate a template body.
                        interface
                            .field_walk_templates
                            .insert(export_name.clone(), None);
                    }
                    FileExportKind::Function(rebuild_callable(callable))
                }
                SummaryExportKind::TypeAlias {
                    alias,
                    comparable_type_params,
                } => {
                    if let MetadataPresence::Known(flags) = comparable_type_params {
                        interface
                            .comparable_type_params
                            .insert(export_name.clone(), flags.clone());
                    }
                    FileExportKind::TypeAlias(InterfaceAliasExport {
                        name: alias.name.clone(),
                        params: rebuild_generic_params(&alias.params),
                        body: rebuild_type(&alias.body),
                    })
                }
                SummaryExportKind::Struct {
                    structure,
                    assoc_size_supplies,
                    comparable_type_params,
                } => {
                    if let MetadataPresence::Known(rows) = assoc_size_supplies {
                        interface.assoc_size_supplies.insert(
                            export_name.clone(),
                            rows.iter()
                                .map(|row| InterfaceAssocSizeSupplyRow {
                                    name: row.name.clone(),
                                    supply: match &row.supply {
                                        SummaryAssocSizeSupply::Literal(value) => {
                                            InterfaceAssocSizeSupply::Literal(*value)
                                        }
                                        SummaryAssocSizeSupply::ParamRef(name) => {
                                            InterfaceAssocSizeSupply::ParamRef(name.clone())
                                        }
                                    },
                                })
                                .collect(),
                        );
                    }
                    if let MetadataPresence::Known(flags) = comparable_type_params {
                        interface
                            .comparable_type_params
                            .insert(export_name.clone(), flags.clone());
                    }
                    FileExportKind::Struct(InterfaceStructExport {
                        is_json: structure.is_json,
                        implements: structure.implements.iter().map(rebuild_type).collect(),
                        name: structure.name.clone(),
                        params: rebuild_generic_params(&structure.params),
                        fields: structure.fields.iter().map(rebuild_field).collect(),
                        methods: structure.methods.iter().map(rebuild_method).collect(),
                        annotation_contract: structure
                            .annotation_contract
                            .as_ref()
                            .map(rebuild_annotation_contract),
                    })
                }
                SummaryExportKind::Enum {
                    nominal,
                    comparable_type_params,
                } => {
                    if let MetadataPresence::Known(flags) = comparable_type_params {
                        interface
                            .comparable_type_params
                            .insert(export_name.clone(), flags.clone());
                    }
                    FileExportKind::Enum(rebuild_nominal(nominal))
                }
                SummaryExportKind::Interface {
                    nominal,
                    assoc_size_requirements,
                    comparable_type_params,
                } => {
                    if let MetadataPresence::Known(reqs) = assoc_size_requirements {
                        interface
                            .assoc_size_requirements
                            .insert(export_name.clone(), reqs.clone());
                    }
                    if let MetadataPresence::Known(flags) = comparable_type_params {
                        interface
                            .comparable_type_params
                            .insert(export_name.clone(), flags.clone());
                    }
                    FileExportKind::Interface(rebuild_nominal(nominal))
                }
                SummaryExportKind::Space {
                    space,
                    comparable_type_params,
                } => {
                    if let MetadataPresence::Known(flags) = comparable_type_params {
                        interface
                            .comparable_type_params
                            .insert(export_name.clone(), flags.clone());
                    }
                    FileExportKind::Space(InterfaceSpaceExport {
                        name: space.name.clone(),
                        params: rebuild_generic_params(&space.params),
                        witness_kinds: space.witness_kinds.clone(),
                        value_params: space
                            .value_params
                            .iter()
                            .map(|param| InterfaceSpaceValueParam {
                                name: param.name.clone(),
                                ty: rebuild_type(&param.ty),
                                used: param.used,
                            })
                            .collect(),
                        axes: space
                            .axes
                            .iter()
                            .map(|axis| InterfaceSpaceAxis {
                                name: axis.name.clone(),
                                ty: rebuild_type(&axis.ty),
                            })
                            .collect(),
                        methods: space
                            .methods
                            .iter()
                            .map(|method| InterfaceSpaceMethod {
                                name: method.name.clone(),
                                ret: rebuild_type(&method.ret),
                            })
                            .collect(),
                        is_derived: space.is_derived,
                        relation: space.relation.as_ref().map(rebuild_space_ref),
                        domain: space.domain.as_ref().map(rebuild_space_domain),
                        mapping: space.mapping.as_ref().map(|mapping| {
                            radix_semantic_core::file_interface::InterfaceSpaceMapping {
                                type_param_names: mapping.type_param_names.clone(),
                                domain: rebuild_space_ref(&mapping.domain),
                                codomain: rebuild_space_ref(&mapping.codomain),
                                alias: mapping.alias.as_ref().map(rebuild_space_ref),
                            }
                        }),
                        family: space.family.as_ref().map(|family| InterfaceSpaceFamily {
                            root: InterfaceNominalType {
                                kind: family.root.kind.into(),
                                name: family.root.name.clone(),
                                identity: family.root.identity.clone(),
                                kind_guessed: family.root.kind_guessed,
                            },
                            partial_args: family
                                .partial_args
                                .iter()
                                .map(|arg| match arg {
                                    SummaryAppliedArg::Type(ty) => {
                                        InterfaceAppliedArg::Type(rebuild_type(ty))
                                    }
                                    SummaryAppliedArg::Size(index) => {
                                        InterfaceAppliedArg::Size(rebuild_index(index))
                                    }
                                    SummaryAppliedArg::Via(policy) => {
                                        InterfaceAppliedArg::Via(match policy {
                                            SummaryPolicyArg::Policy(name) => {
                                                InterfacePolicyArg::Policy(name.clone())
                                            }
                                            SummaryPolicyArg::Param(name) => {
                                                InterfacePolicyArg::Param(name.clone())
                                            }
                                        })
                                    }
                                })
                                .collect(),
                            params: family
                                .params
                                .iter()
                                .map(|param| InterfaceSpaceFamilyParam {
                                    name: param.name.clone(),
                                    kind: param.kind,
                                    is_size: param.is_size,
                                })
                                .collect(),
                            value_params: family
                                .value_params
                                .iter()
                                .map(|param| InterfaceSpaceValueParam {
                                    name: param.name.clone(),
                                    ty: rebuild_type(&param.ty),
                                    used: param.used,
                                })
                                .collect(),
                            constant_domain: family
                                .constant_domain
                                .as_ref()
                                .map(rebuild_space_domain),
                            dependent_domain: family
                                .dependent_domain
                                .as_ref()
                                .map(rebuild_dependent_space),
                        }),
                        binder: space.binder.as_ref().map(rebuild_space_binder),
                    })
                }
                SummaryExportKind::Const { ty, value } => FileExportKind::Const(
                    rebuild_type(ty),
                    value.as_known().map(rebuild_const_value),
                ),
            };
            interface.insert(FileExport {
                name: export_name.clone(),
                kind,
            });
        }

        for (route_key, route) in &self.routes {
            interface.routes.insert(
                route_key.clone(),
                RouteExport {
                    route: route.route.clone(),
                    handler: route.handler.clone(),
                    opener: route.opener.as_ref().map(rebuild_type),
                    reply: route.reply.as_ref().map(rebuild_type),
                    error: route.error.as_ref().map(rebuild_type),
                    kind: route.kind.into(),
                    failable: route.failable,
                    external: route.external,
                    span: Span::default(),
                },
            );
        }

        for entry in &self.deprecated_members {
            interface.deprecated_members.insert(
                (entry.member.owner.name.clone(), entry.member.name.clone()),
                rebuild_deprecation(&entry.deprecation),
            );
        }

        if let Some(orphans) = &self.orphan_metadata {
            apply_orphan_metadata(orphans, &mut interface);
        }

        Ok(interface)
    }

    /// Project this single summary into fresh, independent semantic arenas under `binding`.
    ///
    /// # Errors
    ///
    /// Returns [`DeclarationSummaryError`] if summary validation or arena projection fails.
    pub fn project_into_arenas(
        &self,
        binding: &str,
        interner: &mut Interner,
        types: &mut TypeTable,
        resolver: &mut Resolver,
    ) -> Result<Vec<FileInterfaceSkippedExport>, DeclarationSummaryError> {
        project_summaries_into_arenas(&[(binding, self)], interner, types, resolver)
    }
}

/// Project one or more `(binding_alias, summary)` entries into fresh semantic arenas together.
///
/// Installing all summaries in one batch preserves phase-1 global nominal shell registration so:
/// - two unrelated providers exporting same-named types receive distinct `DefId`/`TypeId`s; and
/// - two aliases bound to the same provider unify onto a single `DefId`/`TypeId`.
///
/// # Errors
///
/// Returns [`DeclarationSummaryError`] if any summary fails validation or arena projection fails.
pub fn project_summaries_into_arenas(
    bindings: &[(&str, &DeclarationSummary)],
    interner: &mut Interner,
    types: &mut TypeTable,
    resolver: &mut Resolver,
) -> Result<Vec<FileInterfaceSkippedExport>, DeclarationSummaryError> {
    let mut interfaces = BTreeMap::new();
    for &(binding, summary) in bindings {
        interfaces.insert(binding.to_owned(), summary.to_file_interface()?);
    }
    let skipped = resolver.set_file_interfaces_from_snapshots(&interfaces, interner, types)?;
    Ok(skipped)
}

type SummaryMemberMap = BTreeMap<String, SummaryMemberKind>;

fn presence_from_opt<T>(value: Option<T>) -> MetadataPresence<T> {
    match value {
        Some(inner) => MetadataPresence::Known(inner),
        None => MetadataPresence::Unavailable,
    }
}

fn compute_inventory(
    exports: &BTreeMap<String, SummaryExport>,
    routes: &BTreeMap<String, SummaryRouteExport>,
) -> DeclarationInventory {
    let mut inventory = DeclarationInventory {
        routes: routes.len(),
        ..DeclarationInventory::default()
    };
    for export in exports.values() {
        if export.reexport_prefix.is_some() {
            inventory.reexports += 1;
        }
        match export.kind {
            SummaryExportKind::Function { .. } => inventory.functions += 1,
            SummaryExportKind::TypeAlias { .. } => inventory.type_aliases += 1,
            SummaryExportKind::Struct { .. } => inventory.structs += 1,
            SummaryExportKind::Enum { .. } => inventory.enums += 1,
            SummaryExportKind::Interface { .. } => inventory.interfaces += 1,
            SummaryExportKind::Space { .. } => inventory.spaces += 1,
            SummaryExportKind::Const { .. } => inventory.consts += 1,
        }
    }
    inventory
}

fn collect_orphan_metadata(
    interface: &FileInterface,
    exports: &BTreeMap<String, SummaryExport>,
) -> SummaryOrphanMetadata {
    let mut orphans = SummaryOrphanMetadata::default();
    for (key, gates) in &interface.unavailable {
        if !exports.contains_key(key) {
            orphans
                .unavailable
                .insert(key.clone(), gates.iter().map(build_unavailable).collect());
        }
    }
    for (key, reqs) in &interface.assoc_size_requirements {
        if !matches!(
            exports.get(key).map(|e| &e.kind),
            Some(SummaryExportKind::Interface { .. })
        ) {
            orphans
                .assoc_size_requirements
                .insert(key.clone(), reqs.clone());
        }
    }
    for (key, rows) in &interface.assoc_size_supplies {
        if !matches!(
            exports.get(key).map(|e| &e.kind),
            Some(SummaryExportKind::Struct { .. })
        ) {
            orphans.assoc_size_supplies.insert(
                key.clone(),
                rows.iter()
                    .map(|row| SummaryAssocSizeSupplyRow {
                        name: row.name.clone(),
                        supply: match &row.supply {
                            InterfaceAssocSizeSupply::Literal(value) => {
                                SummaryAssocSizeSupply::Literal(*value)
                            }
                            InterfaceAssocSizeSupply::ParamRef(name) => {
                                SummaryAssocSizeSupply::ParamRef(name.clone())
                            }
                        },
                    })
                    .collect(),
            );
        }
    }
    for (key, maybe_template) in &interface.field_walk_templates {
        if !matches!(
            exports.get(key).map(|e| &e.kind),
            Some(SummaryExportKind::Function { .. })
        ) {
            orphans.field_walk_templates.insert(
                key.clone(),
                if maybe_template.is_some() {
                    SummaryFieldWalkTemplateState::NotEmbedded
                } else {
                    SummaryFieldWalkTemplateState::MissingBody
                },
            );
        }
    }
    for (key, flags) in &interface.comparable_type_params {
        if !exports.contains_key(key)
            || matches!(
                exports.get(key).map(|e| &e.kind),
                Some(SummaryExportKind::Const { .. })
            )
        {
            orphans
                .comparable_type_params
                .insert(key.clone(), flags.clone());
        }
    }
    for (key, names) in &interface.function_param_names {
        if !matches!(
            exports.get(key).map(|e| &e.kind),
            Some(SummaryExportKind::Function { .. })
        ) {
            orphans
                .function_param_names
                .insert(key.clone(), names.clone());
        }
    }
    for (key, rows) in &interface.unbound_size_params {
        if !matches!(
            exports.get(key).map(|e| &e.kind),
            Some(SummaryExportKind::Function { .. })
        ) {
            orphans.unbound_size_params.insert(
                key.clone(),
                rows.iter()
                    .map(|(index, name, whole_shape)| SummaryUnboundSizeParam {
                        index: *index,
                        name: name.clone(),
                        whole_shape: *whole_shape,
                    })
                    .collect(),
            );
        }
    }
    for (key, rows) in &interface.word_policy_params {
        if !matches!(
            exports.get(key).map(|e| &e.kind),
            Some(SummaryExportKind::Function { .. })
        ) {
            orphans.word_policy_params.insert(
                key.clone(),
                rows.iter()
                    .map(|(index, name, slot)| SummaryWordPolicyParam {
                        index: *index,
                        name: name.clone(),
                        slot: *slot,
                    })
                    .collect(),
            );
        }
    }
    for (key, role) in &interface.shader_contract_roles {
        if !matches!(
            exports.get(key).map(|e| &e.kind),
            Some(SummaryExportKind::Function { .. })
        ) {
            orphans
                .shader_contract_roles
                .insert(key.clone(), role.clone());
        }
    }
    for (key, dep) in &interface.deprecated {
        if !exports.contains_key(key) {
            orphans
                .deprecated
                .insert(key.clone(), build_deprecation(dep));
        }
    }
    orphans
}

fn apply_orphan_metadata(orphans: &SummaryOrphanMetadata, interface: &mut FileInterface) {
    for (key, gates) in &orphans.unavailable {
        interface
            .unavailable
            .insert(key.clone(), gates.iter().map(rebuild_unavailable).collect());
    }
    for (key, reqs) in &orphans.assoc_size_requirements {
        interface
            .assoc_size_requirements
            .insert(key.clone(), reqs.clone());
    }
    for (key, rows) in &orphans.assoc_size_supplies {
        interface.assoc_size_supplies.insert(
            key.clone(),
            rows.iter()
                .map(|row| InterfaceAssocSizeSupplyRow {
                    name: row.name.clone(),
                    supply: match &row.supply {
                        SummaryAssocSizeSupply::Literal(value) => {
                            InterfaceAssocSizeSupply::Literal(*value)
                        }
                        SummaryAssocSizeSupply::ParamRef(name) => {
                            InterfaceAssocSizeSupply::ParamRef(name.clone())
                        }
                    },
                })
                .collect(),
        );
    }
    for (key, state) in &orphans.field_walk_templates {
        if matches!(
            state,
            SummaryFieldWalkTemplateState::NotEmbedded | SummaryFieldWalkTemplateState::MissingBody
        ) {
            interface.field_walk_templates.insert(key.clone(), None);
        }
    }
    for (key, flags) in &orphans.comparable_type_params {
        interface
            .comparable_type_params
            .insert(key.clone(), flags.clone());
    }
    for (key, names) in &orphans.function_param_names {
        interface
            .function_param_names
            .insert(key.clone(), names.clone());
    }
    for (key, rows) in &orphans.unbound_size_params {
        interface.unbound_size_params.insert(
            key.clone(),
            rows.iter()
                .map(|row| (row.index, row.name.clone(), row.whole_shape))
                .collect(),
        );
    }
    for (key, rows) in &orphans.word_policy_params {
        interface.word_policy_params.insert(
            key.clone(),
            rows.iter()
                .map(|row| (row.index, row.name.clone(), row.slot))
                .collect(),
        );
    }
    for (key, role) in &orphans.shader_contract_roles {
        interface
            .shader_contract_roles
            .insert(key.clone(), role.clone());
    }
    for (key, dep) in &orphans.deprecated {
        interface
            .deprecated
            .insert(key.clone(), rebuild_deprecation(dep));
    }
}

const fn body_channel_state(channel: &InterfaceBodyChannel) -> SummaryBodyChannelState {
    match channel {
        InterfaceBodyChannel::Source => SummaryBodyChannelState::Source,
        InterfaceBodyChannel::Canonical(_) => SummaryBodyChannelState::Canonical,
        InterfaceBodyChannel::Missing => SummaryBodyChannelState::Missing,
    }
}

fn build_body_channel(channel: &InterfaceBodyChannel) -> SummaryBodyChannel {
    match channel {
        InterfaceBodyChannel::Source => SummaryBodyChannel::Source,
        InterfaceBodyChannel::Canonical(body) => SummaryBodyChannel::Canonical {
            device_mode: body.device_mode,
            body_hash: body.body_hash.clone(),
            byte_len: body.template.len() as u64,
        },
        InterfaceBodyChannel::Missing => SummaryBodyChannel::Missing,
    }
}

fn rebuild_body_channel(channel: &SummaryBodyChannel) -> InterfaceBodyChannel {
    match channel {
        // `Source` is an availability marker (never embedded HIR); `device_source_bodies` remains
        // `None` on reload and `SummaryEligibility::RequiresLiveProvider` forces conservative
        // cache misses. Omitted canonical kernel template bytes fail closed to `Missing`.
        SummaryBodyChannel::Source => InterfaceBodyChannel::Source,
        SummaryBodyChannel::Canonical { .. } | SummaryBodyChannel::Missing => {
            InterfaceBodyChannel::Missing
        }
    }
}

fn build_unavailable(gate: &InterfaceUnavailable) -> SummaryUnavailable {
    SummaryUnavailable {
        target: gate.target.clone(),
        reason: gate.reason.clone(),
    }
}

fn rebuild_unavailable(gate: &SummaryUnavailable) -> InterfaceUnavailable {
    InterfaceUnavailable {
        target: gate.target.clone(),
        reason: gate.reason.clone(),
    }
}

fn build_deprecation(dep: &InterfaceDeprecation) -> SummaryDeprecation {
    SummaryDeprecation {
        since: dep.since.clone(),
        note: dep.note.clone(),
        replace: dep.replace.clone(),
        retired: dep.retired.clone(),
    }
}

fn rebuild_deprecation(dep: &SummaryDeprecation) -> InterfaceDeprecation {
    InterfaceDeprecation {
        since: dep.since.clone(),
        note: dep.note.clone(),
        replace: dep.replace.clone(),
        retired: dep.retired.clone(),
    }
}

fn build_annotation_contract(contract: &InterfaceAnnotationContract) -> SummaryAnnotationContract {
    SummaryAnnotationContract {
        target: contract.target.clone(),
        fields: contract
            .fields
            .iter()
            .map(|field| SummaryAnnotationContractField {
                name: field.name.clone(),
                ty: field.ty.clone(),
                optional: field.optional,
            })
            .collect(),
        qualified_identity: contract.qualified_identity.as_ref().map(|id| {
            SummaryQualifiedIdentity {
                provider: id.provider.clone(),
                package: id.package.clone(),
                module_path: id.module_path.clone(),
                export_name: id.export_name.clone(),
            }
        }),
    }
}

fn rebuild_annotation_contract(
    contract: &SummaryAnnotationContract,
) -> InterfaceAnnotationContract {
    InterfaceAnnotationContract {
        target: contract.target.clone(),
        fields: contract
            .fields
            .iter()
            .map(|field| InterfaceAnnotationContractField {
                name: field.name.clone(),
                ty: field.ty.clone(),
                optional: field.optional,
            })
            .collect(),
        qualified_identity: contract.qualified_identity.as_ref().map(|id| {
            InterfaceQualifiedIdentity {
                provider: id.provider.clone(),
                package: id.package.clone(),
                module_path: id.module_path.clone(),
                export_name: id.export_name.clone(),
            }
        }),
    }
}

fn build_const_value(value: &InterfaceConstValue) -> SummaryConstValue {
    match value {
        InterfaceConstValue::Int(v) => SummaryConstValue::Int(*v),
        InterfaceConstValue::Float(v) => SummaryConstValue::FloatBits(v.to_bits()),
        InterfaceConstValue::Bool(v) => SummaryConstValue::Bool(*v),
        InterfaceConstValue::Text(v) => SummaryConstValue::Text(v.clone()),
        InterfaceConstValue::List(items) => {
            SummaryConstValue::List(items.iter().map(build_const_value).collect())
        }
    }
}

fn rebuild_const_value(value: &SummaryConstValue) -> InterfaceConstValue {
    match value {
        SummaryConstValue::Int(v) => InterfaceConstValue::Int(*v),
        SummaryConstValue::FloatBits(bits) => InterfaceConstValue::Float(f64::from_bits(*bits)),
        SummaryConstValue::Bool(v) => InterfaceConstValue::Bool(*v),
        SummaryConstValue::Text(v) => InterfaceConstValue::Text(v.clone()),
        SummaryConstValue::List(items) => {
            InterfaceConstValue::List(items.iter().map(rebuild_const_value).collect())
        }
    }
}

fn build_index(index: &InterfaceIndexSnapshot) -> SummaryIndex {
    match index {
        InterfaceIndexSnapshot::Literal(value) => SummaryIndex::Literal { value: *value },
        InterfaceIndexSnapshot::Param(name) => SummaryIndex::Param { name: name.clone() },
        InterfaceIndexSnapshot::LengthRange {
            min,
            max,
            inclusive,
        } => SummaryIndex::LengthRange {
            min: *min,
            max: *max,
            inclusive: *inclusive,
        },
        InterfaceIndexSnapshot::Affine { base, offset } => SummaryIndex::Affine {
            base: Box::new(build_index(base)),
            offset: *offset,
        },
        InterfaceIndexSnapshot::Divide { numerator, divisor } => SummaryIndex::Divide {
            numerator: Box::new(build_index(numerator)),
            divisor: *divisor,
        },
        InterfaceIndexSnapshot::Scale { base, factor } => SummaryIndex::Scale {
            base: Box::new(build_index(base)),
            factor: *factor,
        },
        InterfaceIndexSnapshot::Add { lhs, rhs } => SummaryIndex::Add {
            lhs: Box::new(build_index(lhs)),
            rhs: Box::new(build_index(rhs)),
        },
        InterfaceIndexSnapshot::Subtract { lhs, rhs } => SummaryIndex::Subtract {
            lhs: Box::new(build_index(lhs)),
            rhs: Box::new(build_index(rhs)),
        },
        InterfaceIndexSnapshot::Tuple(dims) => SummaryIndex::Tuple {
            dims: dims.iter().map(build_index).collect(),
        },
        InterfaceIndexSnapshot::RuntimeTensorParameterAxis { parameter, axis } => {
            SummaryIndex::RuntimeTensorParameterAxis {
                parameter: *parameter,
                axis: *axis,
            }
        }
        InterfaceIndexSnapshot::RuntimeTensorParameterFieldAxis {
            parameter,
            fields,
            axis,
        } => SummaryIndex::RuntimeTensorParameterFieldAxis {
            parameter: *parameter,
            fields: fields.clone(),
            axis: *axis,
        },
        InterfaceIndexSnapshot::RuntimeListElementParameterAxis { parameter, axis } => {
            SummaryIndex::RuntimeListElementParameterAxis {
                parameter: *parameter,
                axis: *axis,
            }
        }
        InterfaceIndexSnapshot::RuntimeScalarParameter { parameter } => {
            SummaryIndex::RuntimeScalarParameter {
                parameter: *parameter,
            }
        }
        InterfaceIndexSnapshot::Unspecified => SummaryIndex::Unspecified,
    }
}

fn rebuild_index(index: &SummaryIndex) -> InterfaceIndexSnapshot {
    match index {
        SummaryIndex::Literal { value } => InterfaceIndexSnapshot::Literal(*value),
        SummaryIndex::Param { name } => InterfaceIndexSnapshot::Param(name.clone()),
        SummaryIndex::LengthRange {
            min,
            max,
            inclusive,
        } => InterfaceIndexSnapshot::LengthRange {
            min: *min,
            max: *max,
            inclusive: *inclusive,
        },
        SummaryIndex::Affine { base, offset } => InterfaceIndexSnapshot::Affine {
            base: Box::new(rebuild_index(base)),
            offset: *offset,
        },
        SummaryIndex::Divide { numerator, divisor } => InterfaceIndexSnapshot::Divide {
            numerator: Box::new(rebuild_index(numerator)),
            divisor: *divisor,
        },
        SummaryIndex::Scale { base, factor } => InterfaceIndexSnapshot::Scale {
            base: Box::new(rebuild_index(base)),
            factor: *factor,
        },
        SummaryIndex::Add { lhs, rhs } => InterfaceIndexSnapshot::Add {
            lhs: Box::new(rebuild_index(lhs)),
            rhs: Box::new(rebuild_index(rhs)),
        },
        SummaryIndex::Subtract { lhs, rhs } => InterfaceIndexSnapshot::Subtract {
            lhs: Box::new(rebuild_index(lhs)),
            rhs: Box::new(rebuild_index(rhs)),
        },
        SummaryIndex::Tuple { dims } => {
            InterfaceIndexSnapshot::Tuple(dims.iter().map(rebuild_index).collect())
        }
        SummaryIndex::RuntimeTensorParameterAxis { parameter, axis } => {
            InterfaceIndexSnapshot::RuntimeTensorParameterAxis {
                parameter: *parameter,
                axis: *axis,
            }
        }
        SummaryIndex::RuntimeTensorParameterFieldAxis {
            parameter,
            fields,
            axis,
        } => InterfaceIndexSnapshot::RuntimeTensorParameterFieldAxis {
            parameter: *parameter,
            fields: fields.clone(),
            axis: *axis,
        },
        SummaryIndex::RuntimeListElementParameterAxis { parameter, axis } => {
            InterfaceIndexSnapshot::RuntimeListElementParameterAxis {
                parameter: *parameter,
                axis: *axis,
            }
        }
        SummaryIndex::RuntimeScalarParameter { parameter } => {
            InterfaceIndexSnapshot::RuntimeScalarParameter {
                parameter: *parameter,
            }
        }
        SummaryIndex::Unspecified => InterfaceIndexSnapshot::Unspecified,
    }
}

fn build_space_bound_binder(binder: InterfaceSpaceBoundBinder) -> SummarySpaceBoundBinder {
    match binder {
        InterfaceSpaceBoundBinder::ValueParam { index } => {
            SummarySpaceBoundBinder::ValueParam { index }
        }
        InterfaceSpaceBoundBinder::Axis { order } => SummarySpaceBoundBinder::Axis { order },
    }
}

fn rebuild_space_bound_binder(binder: SummarySpaceBoundBinder) -> InterfaceSpaceBoundBinder {
    match binder {
        SummarySpaceBoundBinder::ValueParam { index } => {
            InterfaceSpaceBoundBinder::ValueParam { index }
        }
        SummarySpaceBoundBinder::Axis { order } => InterfaceSpaceBoundBinder::Axis { order },
    }
}

fn rebuild_space_bound_expr(expr: &SummarySpaceBoundExpr) -> InterfaceSpaceBoundExpr {
    match expr {
        SummarySpaceBoundExpr::Value { value } => {
            InterfaceSpaceBoundExpr::Value(rebuild_space_axis_value(value))
        }
        SummarySpaceBoundExpr::Binder { binder } => {
            InterfaceSpaceBoundExpr::Binder(rebuild_space_bound_binder(*binder))
        }
        SummarySpaceBoundExpr::Projection { binder, steps, ty } => {
            InterfaceSpaceBoundExpr::Projection {
                binder: rebuild_space_bound_binder(*binder),
                steps: steps
                    .iter()
                    .map(|step| match step {
                        SummarySpacePredicateProjectionStep::Axis { order, name } => {
                            InterfaceSpacePredicateProjectionStep::Axis {
                                order: *order,
                                name: name.clone(),
                            }
                        }
                        SummarySpacePredicateProjectionStep::Method { order, name } => {
                            InterfaceSpacePredicateProjectionStep::Method {
                                order: *order,
                                name: name.clone(),
                            }
                        }
                    })
                    .collect(),
                ty: rebuild_type(ty),
            }
        }
        SummarySpaceBoundExpr::Unary { op, operand } => InterfaceSpaceBoundExpr::Unary {
            op: *op,
            operand: Box::new(rebuild_space_bound_expr(operand)),
        },
        SummarySpaceBoundExpr::Binary { op, lhs, rhs } => InterfaceSpaceBoundExpr::Binary {
            op: *op,
            lhs: Box::new(rebuild_space_bound_expr(lhs)),
            rhs: Box::new(rebuild_space_bound_expr(rhs)),
        },
        SummarySpaceBoundExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => InterfaceSpaceBoundExpr::InRange {
            value: Box::new(rebuild_space_bound_expr(value)),
            start: Box::new(rebuild_space_bound_expr(start)),
            end: Box::new(rebuild_space_bound_expr(end)),
            inclusive: *inclusive,
            step: *step,
            negated: *negated,
        },
        SummarySpaceBoundExpr::InList {
            value,
            elements,
            negated,
        } => InterfaceSpaceBoundExpr::InList {
            value: Box::new(rebuild_space_bound_expr(value)),
            elements: elements.iter().map(rebuild_space_bound_expr).collect(),
            negated: *negated,
        },
    }
}

fn rebuild_dependent_space(dep: &SummaryDependentSpace) -> InterfaceDependentSpace {
    InterfaceDependentSpace {
        type_param_names: dep.type_param_names.clone(),
        axes: dep
            .axes
            .iter()
            .map(|axis| InterfaceDependentAxis {
                name: axis.name.clone(),
                ty: rebuild_type(&axis.ty),
                domain: match &axis.domain {
                    SummaryDependentAxisDomain::Values { values } => {
                        InterfaceDependentAxisDomain::Values(
                            values.iter().map(rebuild_space_bound_expr).collect(),
                        )
                    }
                    SummaryDependentAxisDomain::IntRange {
                        start,
                        end,
                        inclusive,
                        step,
                    } => InterfaceDependentAxisDomain::IntRange {
                        start: rebuild_space_bound_expr(start),
                        end: rebuild_space_bound_expr(end),
                        inclusive: *inclusive,
                        step: *step,
                    },
                    SummaryDependentAxisDomain::Space { source } => {
                        InterfaceDependentAxisDomain::Space(rebuild_space_ref(source))
                    }
                },
                deps: axis
                    .deps
                    .iter()
                    .copied()
                    .map(rebuild_space_bound_binder)
                    .collect(),
            })
            .collect(),
        predicate: rebuild_space_bound_expr(&dep.predicate),
        value_param_deps: dep.value_param_deps.clone(),
    }
}

fn rebuild_applied_args(args: &[SummaryAppliedArg]) -> Vec<InterfaceAppliedArg> {
    args.iter()
        .map(|arg| match arg {
            SummaryAppliedArg::Type(ty) => InterfaceAppliedArg::Type(rebuild_type(ty)),
            SummaryAppliedArg::Size(index) => InterfaceAppliedArg::Size(rebuild_index(index)),
            SummaryAppliedArg::Via(policy) => InterfaceAppliedArg::Via(match policy {
                SummaryPolicyArg::Policy(name) => InterfacePolicyArg::Policy(name.clone()),
                SummaryPolicyArg::Param(name) => InterfacePolicyArg::Param(name.clone()),
            }),
        })
        .collect()
}

fn rebuild_space_binder(binder: &SummarySpaceBinder) -> InterfaceSpaceBinder {
    InterfaceSpaceBinder {
        op: binder.op,
        domain: rebuild_space_ref(&binder.domain),
        binder_name: binder.binder_name.clone(),
        body: match &binder.body {
            SummarySpaceBinderBody::Ref { space } => {
                InterfaceSpaceBinderBody::Ref(rebuild_space_ref(space))
            }
            SummarySpaceBinderBody::Apply { base, span } => InterfaceSpaceBinderBody::Apply {
                base: rebuild_space_ref(base),
                span: *span,
            },
        },
        body_fiber: binder.body_fiber.as_ref().map(|fiber| match fiber {
            SummarySpaceBinderFiber::Constant { space } => {
                InterfaceSpaceBinderFiber::Constant(rebuild_space_ref(space))
            }
            SummarySpaceBinderFiber::ConstantDomain {
                root,
                generic_args,
                domain,
            } => InterfaceSpaceBinderFiber::ConstantDomain {
                root: InterfaceNominalType {
                    kind: root.kind.into(),
                    name: root.name.clone(),
                    identity: root.identity.clone(),
                    kind_guessed: root.kind_guessed,
                },
                generic_args: rebuild_applied_args(generic_args),
                domain: rebuild_space_domain(domain),
            },
            SummarySpaceBinderFiber::Family {
                root,
                generic_args,
                dependent_domain,
                binder_param_index,
                binder_param_ty,
            } => InterfaceSpaceBinderFiber::Family {
                root: InterfaceNominalType {
                    kind: root.kind.into(),
                    name: root.name.clone(),
                    identity: root.identity.clone(),
                    kind_guessed: root.kind_guessed,
                },
                generic_args: rebuild_applied_args(generic_args),
                dependent_domain: dependent_domain.as_ref().map(rebuild_dependent_space),
                binder_param_index: *binder_param_index,
                binder_param_ty: rebuild_type(binder_param_ty),
            },
            SummarySpaceBinderFiber::Nested => InterfaceSpaceBinderFiber::Nested,
        }),
        span: binder.span,
    }
}

fn rebuild_space_domain(domain: &SummarySpaceDomain) -> InterfaceSpaceDomain {
    InterfaceSpaceDomain {
        type_param_names: domain.type_param_names.clone(),
        axes: domain
            .axes
            .iter()
            .map(|axis| InterfaceSpaceDomainAxis {
                name: axis.name.clone(),
                origin: axis.origin.clone(),
                ty: rebuild_type(&axis.ty),
                domain: rebuild_space_axis_domain(&axis.domain),
                extent: rebuild_index(&axis.extent),
                requires_runtime_uniqueness_check: axis.requires_runtime_uniqueness_check,
            })
            .collect(),
        methods: domain
            .methods
            .iter()
            .map(|method| InterfaceSpaceDomainMethod {
                name: method.name.clone(),
                origin: method.origin.clone(),
                return_ty: rebuild_type(&method.return_ty),
                axis_deps: method.axis_deps.clone(),
                size_bindings: method
                    .size_bindings
                    .iter()
                    .map(|(name, index)| (name.clone(), rebuild_index(index)))
                    .collect(),
            })
            .collect(),
        predicate: rebuild_space_predicate_expr(&domain.predicate),
    }
}

fn rebuild_space_axis_value(value: &SummarySpaceAxisValue) -> InterfaceSpaceAxisValue {
    match value {
        SummarySpaceAxisValue::Int(v) => InterfaceSpaceAxisValue::Int(*v),
        SummarySpaceAxisValue::SizeExpr(index) => {
            InterfaceSpaceAxisValue::SizeExpr(rebuild_index(index))
        }
        SummarySpaceAxisValue::FloatBits(bits) => InterfaceSpaceAxisValue::FloatBits(*bits),
        SummarySpaceAxisValue::Bool(b) => InterfaceSpaceAxisValue::Bool(*b),
        SummarySpaceAxisValue::Text(text) => InterfaceSpaceAxisValue::Text(text.clone()),
        SummarySpaceAxisValue::EnumVariant(variant) => {
            InterfaceSpaceAxisValue::EnumVariant(InterfaceSpaceEnumVariant {
                enum_type: InterfaceNominalType {
                    kind: variant.enum_type.kind.into(),
                    name: variant.enum_type.name.clone(),
                    identity: variant.enum_type.identity.clone(),
                    kind_guessed: variant.enum_type.kind_guessed,
                },
                variant_name: variant.variant_name.clone(),
            })
        }
        SummarySpaceAxisValue::Nil => InterfaceSpaceAxisValue::Nil,
        SummarySpaceAxisValue::Point { space, coordinates } => InterfaceSpaceAxisValue::Point {
            space: rebuild_space_ref(space),
            coordinates: coordinates.iter().map(rebuild_space_axis_value).collect(),
        },
    }
}

fn rebuild_space_axis_domain(domain: &SummarySpaceAxisDomain) -> InterfaceSpaceAxisDomain {
    match domain {
        SummarySpaceAxisDomain::Values { values } => {
            InterfaceSpaceAxisDomain::Values(values.iter().map(rebuild_space_axis_value).collect())
        }
        SummarySpaceAxisDomain::IntRange {
            start,
            end,
            inclusive,
            step,
        } => InterfaceSpaceAxisDomain::IntRange {
            start: rebuild_space_axis_value(start),
            end: rebuild_space_axis_value(end),
            inclusive: *inclusive,
            step: *step,
        },
        SummarySpaceAxisDomain::Space { source } => {
            InterfaceSpaceAxisDomain::Space(rebuild_space_ref(source))
        }
    }
}

fn rebuild_space_predicate_expr(expr: &SummarySpacePredicateExpr) -> InterfaceSpacePredicateExpr {
    match expr {
        SummarySpacePredicateExpr::Value { value } => {
            InterfaceSpacePredicateExpr::Value(rebuild_space_axis_value(value))
        }
        SummarySpacePredicateExpr::Axis { order } => InterfaceSpacePredicateExpr::Axis(*order),
        SummarySpacePredicateExpr::Projection { axis, steps, ty } => {
            InterfaceSpacePredicateExpr::Projection {
                axis: *axis,
                steps: steps
                    .iter()
                    .map(|step| match step {
                        SummarySpacePredicateProjectionStep::Axis { order, name } => {
                            InterfaceSpacePredicateProjectionStep::Axis {
                                order: *order,
                                name: name.clone(),
                            }
                        }
                        SummarySpacePredicateProjectionStep::Method { order, name } => {
                            InterfaceSpacePredicateProjectionStep::Method {
                                order: *order,
                                name: name.clone(),
                            }
                        }
                    })
                    .collect(),
                ty: rebuild_type(ty),
            }
        }
        SummarySpacePredicateExpr::Unary { op, operand } => InterfaceSpacePredicateExpr::Unary {
            op: *op,
            operand: Box::new(rebuild_space_predicate_expr(operand)),
        },
        SummarySpacePredicateExpr::Binary { op, lhs, rhs } => InterfaceSpacePredicateExpr::Binary {
            op: *op,
            lhs: Box::new(rebuild_space_predicate_expr(lhs)),
            rhs: Box::new(rebuild_space_predicate_expr(rhs)),
        },
        SummarySpacePredicateExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => InterfaceSpacePredicateExpr::InRange {
            value: Box::new(rebuild_space_predicate_expr(value)),
            start: Box::new(rebuild_space_predicate_expr(start)),
            end: Box::new(rebuild_space_predicate_expr(end)),
            inclusive: *inclusive,
            step: *step,
            negated: *negated,
        },
        SummarySpacePredicateExpr::InList {
            value,
            elements,
            negated,
        } => InterfaceSpacePredicateExpr::InList {
            value: Box::new(rebuild_space_predicate_expr(value)),
            elements: elements.iter().map(rebuild_space_predicate_expr).collect(),
            negated: *negated,
        },
    }
}

fn rebuild_type(ty: &SummaryType) -> InterfaceTypeSnapshot {
    match ty {
        SummaryType::Primitive { value } => InterfaceTypeSnapshot::Primitive(*value),
        SummaryType::TensorEdgePolicy { value } => InterfaceTypeSnapshot::TensorEdgePolicy(*value),
        SummaryType::Array { element } => {
            InterfaceTypeSnapshot::Array(Box::new(rebuild_type(element)))
        }
        SummaryType::BoundedArray { element, capacity } => InterfaceTypeSnapshot::BoundedArray(
            Box::new(rebuild_type(element)),
            rebuild_index(capacity),
        ),
        SummaryType::RangedArray { element, min, max } => InterfaceTypeSnapshot::RangedArray {
            element: Box::new(rebuild_type(element)),
            min: *min,
            max: *max,
        },
        SummaryType::Queue { element } => {
            InterfaceTypeSnapshot::Queue(Box::new(rebuild_type(element)))
        }
        SummaryType::BoundedQueue { element, capacity } => InterfaceTypeSnapshot::BoundedQueue(
            Box::new(rebuild_type(element)),
            rebuild_index(capacity),
        ),
        SummaryType::Stack { element } => {
            InterfaceTypeSnapshot::Stack(Box::new(rebuild_type(element)))
        }
        SummaryType::BoundedStack { element, capacity } => InterfaceTypeSnapshot::BoundedStack(
            Box::new(rebuild_type(element)),
            rebuild_index(capacity),
        ),
        SummaryType::Map { key, value } => {
            InterfaceTypeSnapshot::Map(Box::new(rebuild_type(key)), Box::new(rebuild_type(value)))
        }
        SummaryType::Ledger { key, value } => InterfaceTypeSnapshot::Ledger(
            Box::new(rebuild_type(key)),
            Box::new(rebuild_type(value)),
        ),
        SummaryType::Record { fields } => InterfaceTypeSnapshot::Record(
            fields
                .iter()
                .map(|(name, field_ty)| (name.clone(), rebuild_type(field_ty)))
                .collect(),
        ),
        SummaryType::Set { element } => InterfaceTypeSnapshot::Set(Box::new(rebuild_type(element))),
        SummaryType::Promise { inner } => {
            InterfaceTypeSnapshot::Promissum(Box::new(rebuild_type(inner)))
        }
        SummaryType::PromiseFailable { success, alternate } => {
            InterfaceTypeSnapshot::PromissumFailable(
                Box::new(rebuild_type(success)),
                Box::new(rebuild_type(alternate)),
            )
        }
        SummaryType::Cursor { item } => InterfaceTypeSnapshot::Cursor(Box::new(rebuild_type(item))),
        SummaryType::AsyncCursor { item, alternate } => InterfaceTypeSnapshot::AsyncCursor(
            Box::new(rebuild_type(item)),
            Box::new(rebuild_type(alternate)),
        ),
        SummaryType::Tensor { element, shape } => {
            InterfaceTypeSnapshot::Tensor(Box::new(rebuild_type(element)), rebuild_index(shape))
        }
        SummaryType::Vector { element, width } => {
            InterfaceTypeSnapshot::Vector(Box::new(rebuild_type(element)), rebuild_index(width))
        }
        SummaryType::Matrix { element, shape } => {
            InterfaceTypeSnapshot::Matrix(Box::new(rebuild_type(element)), rebuild_index(shape))
        }
        SummaryType::Sparse { element, shape } => {
            InterfaceTypeSnapshot::Sparsa(Box::new(rebuild_type(element)), rebuild_index(shape))
        }
        SummaryType::Atomic { element } => {
            InterfaceTypeSnapshot::Atomic(Box::new(rebuild_type(element)))
        }
        SummaryType::Complex { element } => {
            InterfaceTypeSnapshot::Complex(Box::new(rebuild_type(element)))
        }
        SummaryType::Interval { bound } => {
            InterfaceTypeSnapshot::Intervallum(Box::new(rebuild_type(bound)))
        }
        SummaryType::SizedNumeric { primitive, width } => {
            InterfaceTypeSnapshot::SizedNumeric(*primitive, *width)
        }
        SummaryType::Bits { width } => InterfaceTypeSnapshot::Bits(*width),
        SummaryType::Pages { count } => InterfaceTypeSnapshot::Pages(rebuild_index(count)),
        SummaryType::ModularWord { width } => InterfaceTypeSnapshot::ModularWord(*width),
        SummaryType::SaturatingWord { width } => InterfaceTypeSnapshot::SaturatingWord(*width),
        SummaryType::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => InterfaceTypeSnapshot::RangedInt {
            policy: *policy,
            width: *width,
            lo: *lo,
            hi: *hi,
        },
        SummaryType::PolicyFloat { policy, width } => {
            InterfaceTypeSnapshot::PolicyFloat(*policy, *width)
        }
        SummaryType::SizedInstant { precision } => InterfaceTypeSnapshot::SizedInstans(*precision),
        SummaryType::Option { inner } => {
            InterfaceTypeSnapshot::Option(Box::new(rebuild_type(inner)))
        }
        SummaryType::Ref { mutability, inner } => {
            InterfaceTypeSnapshot::Ref(*mutability, Box::new(rebuild_type(inner)))
        }
        SummaryType::Func { callable } => InterfaceTypeSnapshot::Func(rebuild_callable(callable)),
        SummaryType::Param { name } => InterfaceTypeSnapshot::Param(name.clone()),
        SummaryType::Applied { base, args } => InterfaceTypeSnapshot::Applied(
            Box::new(rebuild_type(base)),
            args.iter()
                .map(|arg| match arg {
                    SummaryAppliedArg::Type(ty) => InterfaceAppliedArg::Type(rebuild_type(ty)),
                    SummaryAppliedArg::Size(index) => {
                        InterfaceAppliedArg::Size(rebuild_index(index))
                    }
                    SummaryAppliedArg::Via(policy) => InterfaceAppliedArg::Via(match policy {
                        SummaryPolicyArg::Policy(name) => InterfacePolicyArg::Policy(name.clone()),
                        SummaryPolicyArg::Param(name) => InterfacePolicyArg::Param(name.clone()),
                    }),
                })
                .collect(),
        ),
        SummaryType::Union { members } => {
            InterfaceTypeSnapshot::Union(members.iter().map(rebuild_type).collect())
        }
        SummaryType::Intersection { members } => {
            InterfaceTypeSnapshot::Intersection(members.iter().map(rebuild_type).collect())
        }
        SummaryType::Tuple { elements } => {
            InterfaceTypeSnapshot::Tuple(elements.iter().map(rebuild_type).collect())
        }
        SummaryType::BuiltinNominal { builtin } => {
            InterfaceTypeSnapshot::BuiltinNominal((*builtin).into())
        }
        SummaryType::Nominal { nominal } => InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
            kind: nominal.kind.into(),
            name: nominal.name.clone(),
            identity: nominal.identity.clone(),
            kind_guessed: nominal.kind_guessed,
        }),
        SummaryType::Heap {
            element,
            capacity,
            direction,
        } => InterfaceTypeSnapshot::Heap(
            Box::new(rebuild_type(element)),
            capacity.as_ref().map(rebuild_index),
            *direction,
        ),
        SummaryType::Point { space } => {
            InterfaceTypeSnapshot::Point(Box::new(rebuild_space_ref(space)))
        }
        SummaryType::Field {
            domain,
            element,
            layout,
        } => InterfaceTypeSnapshot::Field {
            domain: Box::new(rebuild_space_ref(domain)),
            element: Box::new(rebuild_type(element)),
            layout: *layout,
        },
    }
}

fn validate_summary_space_export(
    key: &str,
    space: &SummarySpaceExport,
) -> Result<(), DeclarationSummaryError> {
    if !space.witness_kinds.is_empty() {
        if space.witness_kinds.len() != space.params.len() {
            return Err(DeclarationSummaryError::InvalidSummary {
                detail: format!("space export `{key}` witness_kinds length does not match params"),
            });
        }
        for (param, kind) in space.params.iter().zip(&space.witness_kinds) {
            if kind.is_some() && param.kind != GenericParamKind::Type {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!("space export `{key}` witness kind requires a type parameter"),
                });
            }
        }
    }
    for param in &space.value_params {
        validate_summary_type_binders(key, &param.ty, space.params.len(), 0)?;
    }
    if let Some(family) = &space.family {
        for param in &family.params {
            if param.kind.is_some() && param.is_size {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!(
                        "space family `{key}` parameter `{}` cannot be both size and witness kind",
                        param.name
                    ),
                });
            }
        }
        if !space.witness_kinds.is_empty()
            && space.witness_kinds.len() == family.params.len()
            && space
                .witness_kinds
                .iter()
                .zip(&family.params)
                .any(|(expected, actual)| *expected != actual.kind)
        {
            return Err(DeclarationSummaryError::InvalidSummary {
                detail: format!("space family `{key}` witness_kinds disagrees with family.params"),
            });
        }
        for arg in &family.partial_args {
            if let SummaryAppliedArg::Type(ty) = arg {
                validate_summary_type_binders(key, ty, family.params.len(), 0)?;
            }
        }
        for param in &family.value_params {
            validate_summary_type_binders(key, &param.ty, family.params.len(), 0)?;
        }
        if let Some(dep) = &family.dependent_domain {
            validate_summary_dependent_space(key, dep, family.value_params.len())?;
        }
    }
    if let Some(binder) = &space.binder {
        if binder.span.0 > binder.span.1 {
            return Err(DeclarationSummaryError::InvalidSummary {
                detail: format!("space binder `{key}` has inverted span"),
            });
        }
        validate_summary_space_ref_binders(key, &binder.domain, space.params.len(), 0)?;
        match &binder.body {
            SummarySpaceBinderBody::Ref { space: body } => {
                validate_summary_space_ref_binders(key, body, space.params.len(), 1)?;
            }
            SummarySpaceBinderBody::Apply { base, span } => {
                if span.0 > span.1 {
                    return Err(DeclarationSummaryError::InvalidSummary {
                        detail: format!("space binder `{key}` body apply has inverted span"),
                    });
                }
                validate_summary_space_ref_binders(key, base, space.params.len(), 0)?;
            }
        }
        if let Some(SummarySpaceBinderFiber::Family {
            dependent_domain,
            binder_param_index,
            ..
        }) = &binder.body_fiber
        {
            if *binder_param_index > 1024 {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!("space binder `{key}` binder_param_index out of bounds"),
                });
            }
            if let Some(dep) = dependent_domain {
                validate_summary_dependent_space(key, dep, binder_param_index.saturating_add(1))?;
            }
        }
    }
    if let Some(relation) = &space.relation {
        validate_summary_space_ref_binders(key, relation, space.params.len(), 0)?;
    }
    if let Some(mapping) = &space.mapping {
        validate_summary_space_ref_binders(key, &mapping.domain, space.params.len(), 0)?;
        validate_summary_space_ref_binders(key, &mapping.codomain, space.params.len(), 0)?;
        if let Some(alias) = &mapping.alias {
            validate_summary_space_ref_binders(key, alias, space.params.len(), 0)?;
        }
    }
    Ok(())
}

fn validate_summary_bound_binder(
    key: &str,
    binder: SummarySpaceBoundBinder,
    value_param_count: usize,
    max_axis_order: Option<u32>,
    axis_count: usize,
) -> Result<(), DeclarationSummaryError> {
    match binder {
        SummarySpaceBoundBinder::ValueParam { index } => {
            if (index as usize) >= value_param_count {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!(
                        "dependent space `{key}` references unbound value param index {index}"
                    ),
                });
            }
        }
        SummarySpaceBoundBinder::Axis { order } => {
            if (order as usize) >= axis_count || max_axis_order.is_some_and(|limit| order >= limit)
            {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!(
                        "dependent space `{key}` references invalid or non-earlier axis {order}"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn validate_summary_bound_expr(
    key: &str,
    expr: &SummarySpaceBoundExpr,
    value_param_count: usize,
    max_axis_order: Option<u32>,
    axis_count: usize,
) -> Result<(), DeclarationSummaryError> {
    match expr {
        SummarySpaceBoundExpr::Value { .. } => Ok(()),
        SummarySpaceBoundExpr::Binder { binder } => validate_summary_bound_binder(
            key,
            *binder,
            value_param_count,
            max_axis_order,
            axis_count,
        ),
        SummarySpaceBoundExpr::Projection { binder, steps, .. } => {
            if steps.is_empty() {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!("dependent space `{key}` has empty projection steps"),
                });
            }
            validate_summary_bound_binder(
                key,
                *binder,
                value_param_count,
                max_axis_order,
                axis_count,
            )
        }
        SummarySpaceBoundExpr::Unary { operand, .. } => {
            validate_summary_bound_expr(key, operand, value_param_count, max_axis_order, axis_count)
        }
        SummarySpaceBoundExpr::Binary { lhs, rhs, .. } => {
            validate_summary_bound_expr(key, lhs, value_param_count, max_axis_order, axis_count)?;
            validate_summary_bound_expr(key, rhs, value_param_count, max_axis_order, axis_count)
        }
        SummarySpaceBoundExpr::InRange {
            value, start, end, ..
        } => {
            validate_summary_bound_expr(key, value, value_param_count, max_axis_order, axis_count)?;
            validate_summary_bound_expr(key, start, value_param_count, max_axis_order, axis_count)?;
            validate_summary_bound_expr(key, end, value_param_count, max_axis_order, axis_count)
        }
        SummarySpaceBoundExpr::InList {
            value, elements, ..
        } => {
            validate_summary_bound_expr(key, value, value_param_count, max_axis_order, axis_count)?;
            for elem in elements {
                validate_summary_bound_expr(
                    key,
                    elem,
                    value_param_count,
                    max_axis_order,
                    axis_count,
                )?;
            }
            Ok(())
        }
    }
}

fn validate_summary_dependent_space(
    key: &str,
    dep: &SummaryDependentSpace,
    value_param_count: usize,
) -> Result<(), DeclarationSummaryError> {
    let axis_count = dep.axes.len();
    for (order_usize, axis) in dep.axes.iter().enumerate() {
        let order =
            u32::try_from(order_usize).map_err(|_| DeclarationSummaryError::InvalidSummary {
                detail: format!("dependent space `{key}` axis count overflow"),
            })?;
        match &axis.domain {
            SummaryDependentAxisDomain::Values { values } => {
                for expr in values {
                    validate_summary_bound_expr(
                        key,
                        expr,
                        value_param_count,
                        Some(order),
                        axis_count,
                    )?;
                }
            }
            SummaryDependentAxisDomain::IntRange { start, end, .. } => {
                validate_summary_bound_expr(
                    key,
                    start,
                    value_param_count,
                    Some(order),
                    axis_count,
                )?;
                validate_summary_bound_expr(key, end, value_param_count, Some(order), axis_count)?;
            }
            SummaryDependentAxisDomain::Space { .. } => {}
        }
        for &b in &axis.deps {
            validate_summary_bound_binder(key, b, value_param_count, Some(order), axis_count)?;
        }
    }
    validate_summary_bound_expr(key, &dep.predicate, value_param_count, None, axis_count)?;
    for &index in &dep.value_param_deps {
        if (index as usize) >= value_param_count {
            return Err(DeclarationSummaryError::InvalidSummary {
                detail: format!(
                    "dependent space `{key}` value_param_deps index {index} out of bounds"
                ),
            });
        }
    }
    Ok(())
}

fn validate_summary_space_ref_binders(
    key: &str,
    space: &SummarySpaceRef,
    space_param_count: usize,
    binder_depth: u32,
) -> Result<(), DeclarationSummaryError> {
    match space {
        SummarySpaceRef::Named { .. } => Ok(()),
        SummarySpaceRef::Param { index } => {
            if (*index as usize) >= space_param_count {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!(
                        "space export `{key}` references unbound parameter index {index}"
                    ),
                });
            }
            Ok(())
        }
        SummarySpaceRef::BinderVar { depth } => {
            if *depth >= binder_depth {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!("space export `{key}` references unbound binder depth {depth}"),
                });
            }
            Ok(())
        }
        SummarySpaceRef::Binder {
            domain, body, span, ..
        } => {
            if span.0 > span.1 {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!("space export `{key}` has inverted binder span"),
                });
            }
            validate_summary_space_ref_binders(key, domain, space_param_count, binder_depth)?;
            let next_depth = binder_depth.checked_add(1).ok_or_else(|| {
                DeclarationSummaryError::InvalidSummary {
                    detail: format!("space export `{key}` binder depth overflow"),
                }
            })?;
            validate_summary_space_ref_binders(key, body, space_param_count, next_depth)
        }
        SummarySpaceRef::Specialize { base, args } => {
            validate_summary_space_ref_binders(key, base, space_param_count, binder_depth)?;
            for arg in args {
                if let SummaryAppliedArg::Type(ty) = arg {
                    validate_summary_type_binders(key, ty, space_param_count, binder_depth)?;
                }
            }
            Ok(())
        }
        SummarySpaceRef::Refine { base, span, .. } => {
            if span.0 > span.1 {
                return Err(DeclarationSummaryError::InvalidSummary {
                    detail: format!("space export `{key}` has inverted refine span"),
                });
            }
            validate_summary_space_ref_binders(key, base, space_param_count, binder_depth)
        }
        SummarySpaceRef::Mapping { domain, codomain } => {
            validate_summary_space_ref_binders(key, domain, space_param_count, binder_depth)?;
            validate_summary_space_ref_binders(key, codomain, space_param_count, binder_depth)
        }
        SummarySpaceRef::Binary { left, right, .. } | SummarySpaceRef::Relation { left, right } => {
            validate_summary_space_ref_binders(key, left, space_param_count, binder_depth)?;
            validate_summary_space_ref_binders(key, right, space_param_count, binder_depth)
        }
    }
}

fn validate_summary_type_binders(
    key: &str,
    ty: &SummaryType,
    space_param_count: usize,
    binder_depth: u32,
) -> Result<(), DeclarationSummaryError> {
    match ty {
        SummaryType::Point { space } => {
            validate_summary_space_ref_binders(key, space, space_param_count, binder_depth)
        }
        SummaryType::Field {
            domain, element, ..
        } => {
            validate_summary_space_ref_binders(key, domain, space_param_count, binder_depth)?;
            validate_summary_type_binders(key, element, space_param_count, binder_depth)
        }
        SummaryType::Array { element }
        | SummaryType::BoundedArray { element, .. }
        | SummaryType::RangedArray { element, .. }
        | SummaryType::Queue { element }
        | SummaryType::BoundedQueue { element, .. }
        | SummaryType::Stack { element }
        | SummaryType::BoundedStack { element, .. }
        | SummaryType::Heap { element, .. }
        | SummaryType::Set { element }
        | SummaryType::Tensor { element, .. }
        | SummaryType::Vector { element, .. }
        | SummaryType::Matrix { element, .. }
        | SummaryType::Sparse { element, .. }
        | SummaryType::Atomic { element }
        | SummaryType::Complex { element }
        | SummaryType::Promise { inner: element }
        | SummaryType::Cursor { item: element }
        | SummaryType::Interval { bound: element }
        | SummaryType::Option { inner: element }
        | SummaryType::Ref { inner: element, .. } => {
            validate_summary_type_binders(key, element, space_param_count, binder_depth)
        }
        SummaryType::Map { key: a, value: b }
        | SummaryType::Ledger { key: a, value: b }
        | SummaryType::PromiseFailable {
            success: a,
            alternate: b,
        }
        | SummaryType::AsyncCursor {
            item: a,
            alternate: b,
        } => {
            validate_summary_type_binders(key, a, space_param_count, binder_depth)?;
            validate_summary_type_binders(key, b, space_param_count, binder_depth)
        }
        SummaryType::Record { fields } => {
            for field_ty in fields.values() {
                validate_summary_type_binders(key, field_ty, space_param_count, binder_depth)?;
            }
            Ok(())
        }
        SummaryType::Union { members } | SummaryType::Intersection { members } => {
            for member in members {
                validate_summary_type_binders(key, member, space_param_count, binder_depth)?;
            }
            Ok(())
        }
        SummaryType::Tuple { elements } => {
            for element in elements {
                validate_summary_type_binders(key, element, space_param_count, binder_depth)?;
            }
            Ok(())
        }
        SummaryType::Applied { base, args } => {
            validate_summary_type_binders(key, base, space_param_count, binder_depth)?;
            for arg in args {
                if let SummaryAppliedArg::Type(ty) = arg {
                    validate_summary_type_binders(key, ty, space_param_count, binder_depth)?;
                }
            }
            Ok(())
        }
        SummaryType::Func { callable } => {
            for param in &callable.params {
                validate_summary_type_binders(key, &param.ty, space_param_count, binder_depth)?;
            }
            validate_summary_type_binders(key, &callable.ret, space_param_count, binder_depth)?;
            if let Some(err) = &callable.err {
                validate_summary_type_binders(key, err, space_param_count, binder_depth)?;
            }
            Ok(())
        }
        SummaryType::Primitive { .. }
        | SummaryType::TensorEdgePolicy { .. }
        | SummaryType::SizedNumeric { .. }
        | SummaryType::Bits { .. }
        | SummaryType::Pages { .. }
        | SummaryType::ModularWord { .. }
        | SummaryType::SaturatingWord { .. }
        | SummaryType::RangedInt { .. }
        | SummaryType::PolicyFloat { .. }
        | SummaryType::SizedInstant { .. }
        | SummaryType::Param { .. }
        | SummaryType::BuiltinNominal { .. }
        | SummaryType::Nominal { .. } => Ok(()),
    }
}

fn rebuild_space_ref(
    space: &SummarySpaceRef,
) -> radix_semantic_core::file_interface::InterfaceSpaceRef {
    match space {
        SummarySpaceRef::Named { nominal } => {
            radix_semantic_core::file_interface::InterfaceSpaceRef::Named(InterfaceNominalType {
                kind: nominal.kind.into(),
                name: nominal.name.clone(),
                identity: nominal.identity.clone(),
                kind_guessed: nominal.kind_guessed,
            })
        }
        SummarySpaceRef::Specialize { base, args } => {
            radix_semantic_core::file_interface::InterfaceSpaceRef::Specialize {
                base: Box::new(rebuild_space_ref(base)),
                args: args
                    .iter()
                    .map(|arg| match arg {
                        SummaryAppliedArg::Type(ty) => InterfaceAppliedArg::Type(rebuild_type(ty)),
                        SummaryAppliedArg::Size(index) => {
                            InterfaceAppliedArg::Size(rebuild_index(index))
                        }
                        SummaryAppliedArg::Via(policy) => InterfaceAppliedArg::Via(match policy {
                            SummaryPolicyArg::Policy(name) => {
                                InterfacePolicyArg::Policy(name.clone())
                            }
                            SummaryPolicyArg::Param(name) => {
                                InterfacePolicyArg::Param(name.clone())
                            }
                        }),
                    })
                    .collect(),
            }
        }
        SummarySpaceRef::Refine {
            base,
            span,
            predicate,
        } => radix_semantic_core::file_interface::InterfaceSpaceRef::Refine {
            base: Box::new(rebuild_space_ref(base)),
            span: *span,
            predicate: predicate
                .as_ref()
                .map(|predicate| Box::new(rebuild_space_predicate_expr(predicate))),
        },
        SummarySpaceRef::Mapping { domain, codomain } => {
            radix_semantic_core::file_interface::InterfaceSpaceRef::Mapping {
                domain: Box::new(rebuild_space_ref(domain)),
                codomain: Box::new(rebuild_space_ref(codomain)),
            }
        }
        SummarySpaceRef::Binary { left, op, right } => {
            radix_semantic_core::file_interface::InterfaceSpaceRef::Binary {
                left: Box::new(rebuild_space_ref(left)),
                op: *op,
                right: Box::new(rebuild_space_ref(right)),
            }
        }
        SummarySpaceRef::Relation { left, right } => {
            radix_semantic_core::file_interface::InterfaceSpaceRef::Relation {
                left: Box::new(rebuild_space_ref(left)),
                right: Box::new(rebuild_space_ref(right)),
            }
        }
        SummarySpaceRef::Param { index } => {
            radix_semantic_core::file_interface::InterfaceSpaceRef::Param { index: *index }
        }
        SummarySpaceRef::Binder {
            op,
            domain,
            body,
            span,
        } => radix_semantic_core::file_interface::InterfaceSpaceRef::Binder {
            op: *op,
            domain: Box::new(rebuild_space_ref(domain)),
            body: Box::new(rebuild_space_ref(body)),
            span: *span,
        },
        SummarySpaceRef::BinderVar { depth } => {
            radix_semantic_core::file_interface::InterfaceSpaceRef::BinderVar { depth: *depth }
        }
    }
}

fn rebuild_callable(callable: &SummaryCallable) -> InterfaceCallable {
    InterfaceCallable {
        type_params: callable
            .type_params
            .iter()
            .map(|param| InterfaceCallableParam {
                name: param.name.clone(),
                kind: param.kind,
                constraint: rebuild_constraint(&param.constraint),
                default: param.default.as_ref().map(rebuild_generic_default),
                domain: param.domain.clone(),
                domain_named: param.domain_named,
            })
            .collect(),
        tensor_edge_policy_requirements: callable
            .tensor_edge_policy_requirements
            .iter()
            .map(|req| InterfaceTensorEdgePolicyRequirement {
                policy_param: req.policy_param.clone(),
                element_type: rebuild_type(&req.element_type),
                rank: req.rank,
            })
            .collect(),
        params: callable
            .params
            .iter()
            .map(|param| InterfaceParam {
                ty: rebuild_type(&param.ty),
                mode: param.mode,
                optional: param.optional,
                sponte: param.sponte,
                axis: param.axis,
                has_default: param.has_default,
            })
            .collect(),
        ret: Box::new(rebuild_type(&callable.ret)),
        err: callable
            .err
            .as_ref()
            .map(|err_ty| Box::new(rebuild_type(err_ty))),
        is_async: callable.is_async,
        is_generator: callable.is_generator,
        is_capturing: callable.is_capturing,
        is_pure: callable.is_pure,
        is_readonly: callable.is_readonly,
        is_static: callable.is_static,
        mutates_receiver: callable.mutates_receiver.as_known().copied(),
        eligibility: callable
            .eligibility
            .as_ref()
            .map(|contract| InterfaceEligibilityContract {
                proof: contract.proof.into(),
                body: rebuild_body_channel(&contract.body),
            }),
        device: callable
            .device
            .as_ref()
            .map(|contract| InterfaceDeviceContract {
                role: contract.role.into(),
                visibility: contract.visibility.into(),
                body: rebuild_body_channel(&contract.body),
            }),
    }
}

fn rebuild_constraint(constraint: &SummaryTypeParamConstraint) -> InterfaceTypeParamConstraint {
    match constraint {
        SummaryTypeParamConstraint::Any => InterfaceTypeParamConstraint::Any,
        SummaryTypeParamConstraint::OneOf { options } => {
            InterfaceTypeParamConstraint::OneOf(options.iter().map(rebuild_type).collect())
        }
        SummaryTypeParamConstraint::Implements { bounds } => {
            InterfaceTypeParamConstraint::Implements(bounds.iter().map(rebuild_type).collect())
        }
        SummaryTypeParamConstraint::Float => InterfaceTypeParamConstraint::Float,
        SummaryTypeParamConstraint::Signed => InterfaceTypeParamConstraint::Signed,
        SummaryTypeParamConstraint::Unsigned => InterfaceTypeParamConstraint::Unsigned,
        SummaryTypeParamConstraint::Bits => InterfaceTypeParamConstraint::Bits,
        SummaryTypeParamConstraint::Word => InterfaceTypeParamConstraint::Word,
        SummaryTypeParamConstraint::Page => InterfaceTypeParamConstraint::Page,
        SummaryTypeParamConstraint::Decimal => InterfaceTypeParamConstraint::Decimal,
    }
}

fn rebuild_generic_default(default: &SummaryGenericParamDefault) -> InterfaceGenericParamDefault {
    match default {
        SummaryGenericParamDefault::Type(ty) => {
            InterfaceGenericParamDefault::Typus(Box::new(rebuild_type(ty)))
        }
        SummaryGenericParamDefault::Size(value) => InterfaceGenericParamDefault::Magnitudo(*value),
        SummaryGenericParamDefault::Policy(member) => {
            InterfaceGenericParamDefault::Via(member.clone())
        }
    }
}

fn rebuild_generic_params(params: &[SummaryGenericParam]) -> Vec<InterfaceGenericParam> {
    params
        .iter()
        .map(|param| InterfaceGenericParam {
            name: param.name.clone(),
            kind: param.kind,
            default: param.default.as_ref().map(rebuild_generic_default),
            domain: param.domain.clone(),
            domain_named: param.domain_named,
        })
        .collect()
}

fn rebuild_field(field: &SummaryStructField) -> InterfaceStructField {
    InterfaceStructField {
        name: field.name.clone(),
        ty: rebuild_type(&field.ty),
        optional: field.optional,
        required: field.required,
        // HIR field-default expressions are not embedded in declaration summaries.
        default: None,
        modifier: field.modifier,
        visibility: field.visibility,
    }
}

fn rebuild_method(method: &SummaryMethodExport) -> InterfaceMethodExport {
    InterfaceMethodExport {
        name: method.name.clone(),
        callable: rebuild_callable(&method.callable),
        visibility: method.visibility,
        unavailable: method.unavailable.iter().map(rebuild_unavailable).collect(),
    }
}

fn rebuild_nominal(nominal: &SummaryNominalExport) -> InterfaceNominalExport {
    InterfaceNominalExport {
        name: nominal.name.clone(),
        params: rebuild_generic_params(&nominal.params),
        methods: nominal.methods.iter().map(rebuild_method).collect(),
        variants: nominal
            .variants
            .iter()
            .map(|variant| InterfaceEnumVariant {
                name: variant.name.clone(),
                fields: variant.fields.iter().map(rebuild_field).collect(),
            })
            .collect(),
        shared_fields: nominal.shared_fields.iter().map(rebuild_field).collect(),
        radix_contract: nominal.radix_contract.clone(),
    }
}

impl From<InterfaceNominalKind> for SummaryNominalKind {
    fn from(value: InterfaceNominalKind) -> Self {
        match value {
            InterfaceNominalKind::Struct => Self::Struct,
            InterfaceNominalKind::Enum => Self::Enum,
            InterfaceNominalKind::Interface => Self::Interface,
            InterfaceNominalKind::Space => Self::Space,
        }
    }
}

impl From<SummaryNominalKind> for InterfaceNominalKind {
    fn from(value: SummaryNominalKind) -> Self {
        match value {
            SummaryNominalKind::Struct => Self::Struct,
            SummaryNominalKind::Enum => Self::Enum,
            SummaryNominalKind::Interface => Self::Interface,
            SummaryNominalKind::Space => Self::Space,
        }
    }
}

impl From<radix_semantic_core::file_interface::InterfaceBuiltinNominal> for SummaryBuiltinNominal {
    fn from(value: radix_semantic_core::file_interface::InterfaceBuiltinNominal) -> Self {
        match value {
            radix_semantic_core::file_interface::InterfaceBuiltinNominal::Sermo => {
                Self::Conversation
            }
            radix_semantic_core::file_interface::InterfaceBuiltinNominal::Scrinium => Self::Vault,
            radix_semantic_core::file_interface::InterfaceBuiltinNominal::Meus => Self::Mine,
            radix_semantic_core::file_interface::InterfaceBuiltinNominal::Tuus => Self::Yours,
            radix_semantic_core::file_interface::InterfaceBuiltinNominal::Status => Self::Status,
        }
    }
}

impl From<SummaryBuiltinNominal> for radix_semantic_core::file_interface::InterfaceBuiltinNominal {
    fn from(value: SummaryBuiltinNominal) -> Self {
        match value {
            SummaryBuiltinNominal::Conversation => Self::Sermo,
            SummaryBuiltinNominal::Vault => Self::Scrinium,
            SummaryBuiltinNominal::Mine => Self::Meus,
            SummaryBuiltinNominal::Yours => Self::Tuus,
            SummaryBuiltinNominal::Status => Self::Status,
        }
    }
}

impl From<InterfaceDeviceRole> for SummaryDeviceRole {
    fn from(value: InterfaceDeviceRole) -> Self {
        match value {
            InterfaceDeviceRole::Kernel => Self::Kernel,
        }
    }
}

impl From<SummaryDeviceRole> for InterfaceDeviceRole {
    fn from(value: SummaryDeviceRole) -> Self {
        match value {
            SummaryDeviceRole::Kernel => Self::Kernel,
        }
    }
}

impl From<InterfaceDeviceVisibility> for SummaryDeviceVisibility {
    fn from(value: InterfaceDeviceVisibility) -> Self {
        match value {
            InterfaceDeviceVisibility::Public => Self::Public,
            InterfaceDeviceVisibility::Private => Self::Private,
        }
    }
}

impl From<SummaryDeviceVisibility> for InterfaceDeviceVisibility {
    fn from(value: SummaryDeviceVisibility) -> Self {
        match value {
            SummaryDeviceVisibility::Public => Self::Public,
            SummaryDeviceVisibility::Private => Self::Private,
        }
    }
}

impl From<RouteHandlerKind> for SummaryRouteHandlerKind {
    fn from(value: RouteHandlerKind) -> Self {
        match value {
            RouteHandlerKind::Sync => Self::Sync,
            RouteHandlerKind::Async => Self::Async,
            RouteHandlerKind::Cursor => Self::Cursor,
            RouteHandlerKind::AsyncCursor => Self::AsyncCursor,
        }
    }
}

impl From<SummaryRouteHandlerKind> for RouteHandlerKind {
    fn from(value: SummaryRouteHandlerKind) -> Self {
        match value {
            SummaryRouteHandlerKind::Sync => Self::Sync,
            SummaryRouteHandlerKind::Async => Self::Async,
            SummaryRouteHandlerKind::Cursor => Self::Cursor,
            SummaryRouteHandlerKind::AsyncCursor => Self::AsyncCursor,
        }
    }
}

mod i128_str {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(value: &i128, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&value.to_string())
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<i128, D::Error>
    where
        D: Deserializer<'de>,
    {
        let text = String::deserialize(deserializer)?;
        text.parse::<i128>().map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
#[path = "declaration_summary_test.rs"]
mod declaration_summary_test;
