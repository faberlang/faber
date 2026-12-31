//! Semantic interface digests separated from source-location provenance.
//!
//! [`SemanticInterfaceDigest`] hashes normalized, consumer-visible semantic facts from a
//! [`DeclarationSummary`] using versioned, domain-separated, length-prefixed SHA-256 framing.
//! Producer-local IDs and source byte spans are excluded from the digest, and top-level
//! declaration maps (`exports`, `routes`, `air_callables`, `orphan_metadata`) iterate in canonical
//! lexical order so blank-line shifts, comment edits, and legal top-level declaration reordering
//! preserve the exact digest. Semantically ordered lists (parameters, tuple elements, struct
//! fields, variant fields, variants, methods, generic parameters, and applied arguments) preserve
//! exact order.
//!
//! Source locations live strictly outside the equality key in [`ProvenanceTable`], allowing
//! diagnostics to recover exact file, byte span, and line/column coordinates without polluting
//! semantic cache equality.
//!
//! Freshness is strictly **fail-closed** via [`DigestFreshness`]: summaries requiring a live
//! provider, missing required metadata, failing validation, or encountering a serialization/framing
//! error always produce [`DigestFreshness::Unprovable`] and never hash error text into a digest.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::marker::PhantomData;

use radix_module::driver::{AnalyzedModule, SourceFile};
use radix_module::hir::HirItemKind;
use radix_module::hir::WordPolicySlot;
use radix_module::lexer::Span;
use radix_module::syntax::{FieldModifier, GenericParamKind, MemberVisibility};
use radix_semantic_core::file_interface::{FileInterface, InterfaceLibraryIdentity};
use radix_types::{
    BitsWidth, BuiltinTensorEdgePolicy, DeviceMode, FloatPolicy, HeapDirection, InstansPrecision,
    IntPolicy, NumericWidth, Primitive, SemanticMutability, SemanticParamMode, SpacePredicateBinOp,
    SpacePredicateUnOp,
};
use serde::de::{SeqAccess, Visitor};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::declaration_summary::{
    SummarySpaceAxisDomain, SummarySpaceAxisValue, SummarySpaceDomain, SummarySpaceDomainAxis,
    SummarySpaceDomainMethod, SummarySpaceEnumVariant, SummarySpacePredicateExpr,
    SummarySpacePredicateProjectionStep,
};
use super::{
    DeclarationId, DeclarationInventory, DeclarationSummary, DeclarationSummaryError,
    LiveProviderRequirement, LogicalModuleId, MemberId, MetadataPresence, Sha256Hex,
    StoreContractError, SummaryAliasExport, SummaryAnnotationContract,
    SummaryAnnotationContractField, SummaryAppliedArg, SummaryAssocSizeSupply,
    SummaryAssocSizeSupplyRow, SummaryBodyChannel, SummaryBuiltinNominal, SummaryCallable,
    SummaryCallableParam, SummaryConstValue, SummaryDeclarationKind, SummaryDeprecation,
    SummaryDeviceContract, SummaryDeviceRole, SummaryDeviceVisibility, SummaryEligibility,
    SummaryEligibilityContract, SummaryEligibilityProof, SummaryEnumVariant, SummaryExport,
    SummaryExportKind, SummaryFieldDefault, SummaryFieldWalkTemplateState, SummaryGenericParam,
    SummaryGenericParamDefault, SummaryIndex, SummaryMemberDeprecation, SummaryMemberKind,
    SummaryMethodExport, SummaryNominalExport, SummaryNominalKind, SummaryNominalType,
    SummaryOrphanMetadata, SummaryParam, SummaryPolicyArg, SummaryQualifiedIdentity,
    SummaryRouteExport, SummaryRouteHandlerKind, SummarySpaceAxis, SummarySpaceExport,
    SummarySpaceMethod, SummaryStructExport, SummaryStructField,
    SummaryTensorEdgePolicyRequirement, SummaryType, SummaryTypeParamConstraint,
    SummaryUnavailable, SummaryUnboundSizeParam, SummaryVisibility, SummaryWordPolicyParam,
};

/// Schema version of the semantic interface digest framing contract.
pub const SEMANTIC_DIGEST_SCHEMA_VERSION: u32 = 6;

const SEMANTIC_DIGEST_DOMAIN_V1: &[u8] = b"faber.ir-cache.semantic-digest.v1\0";

/// Validated 64-character lowercase hexadecimal SHA-256 semantic interface digest.
///
/// Covers normalized consumer-visible semantic facts and resolved module identities, strictly
/// excluding source file positions, spans, and producer-local arena IDs.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SemanticInterfaceDigest(Sha256Hex);

impl SemanticInterfaceDigest {
    /// Construct from an existing validated lowercase hex SHA-256 string.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidDigest`] if `value` is not 64 lowercase ASCII hex
    /// characters.
    pub fn parse(
        field: &'static str,
        value: impl Into<String>,
    ) -> Result<Self, StoreContractError> {
        Sha256Hex::parse(field, value).map(Self)
    }

    /// Validate the underlying SHA-256 hex digest format.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidDigest`] if malformed.
    pub fn validate(&self, field: &'static str) -> Result<(), StoreContractError> {
        self.0.validate(field)
    }

    /// Borrow the lowercase hex digest text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    /// Borrow the underlying [`Sha256Hex`].
    #[must_use]
    pub const fn as_sha256(&self) -> &Sha256Hex {
        &self.0
    }
}

impl fmt::Display for SemanticInterfaceDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed reason why semantic freshness could not be proven for a [`DeclarationSummary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case", deny_unknown_fields)]
pub enum UnprovableFreshnessReason {
    /// Summary carried explicit live-provider requirements that cannot be proven from declarations.
    RequiresLiveProvider {
        /// Sorted, deduplicated reasons reported by the summary producer.
        reasons: Vec<LiveProviderRequirement>,
    },
    /// Required semantic metadata was explicitly marked [`MetadataPresence::Unavailable`].
    UnavailableMetadata {
        /// Export name whose metadata row was unavailable.
        export_name: String,
        /// Field name carrying the unavailable required metadata.
        field: String,
    },
    /// Summary failed structural or schema validation before hashing.
    InvalidSummary {
        /// Human-readable validation failure detail.
        detail: String,
    },
    /// Framing or serialization failed while producing the semantic digest.
    SerializationFailed {
        /// Human-readable framing/serialization failure detail.
        detail: String,
    },
}

impl fmt::Display for UnprovableFreshnessReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RequiresLiveProvider { reasons } => {
                write!(
                    f,
                    "semantic freshness requires live provider ({} reason(s))",
                    reasons.len()
                )
            }
            Self::UnavailableMetadata { export_name, field } => write!(
                f,
                "required metadata `{field}` is unavailable on export `{export_name}`"
            ),
            Self::InvalidSummary { detail } => {
                write!(f, "declaration summary failed validation: {detail}")
            }
            Self::SerializationFailed { detail } => {
                write!(f, "semantic digest serialization failed: {detail}")
            }
        }
    }
}

/// Fail-closed freshness verdict produced from hashing a [`DeclarationSummary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "status",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum DigestFreshness {
    /// All required semantic facts were present, validated, and framed into a verified digest.
    Provable(SemanticInterfaceDigest),
    /// Freshness could not be proven; downstream caches must treat this as a conservative miss.
    Unprovable(UnprovableFreshnessReason),
}

impl DigestFreshness {
    /// Returns `true` only when a verified [`SemanticInterfaceDigest`] was produced.
    #[must_use]
    pub const fn is_provable(&self) -> bool {
        matches!(self, Self::Provable(_))
    }

    /// Borrow the verified semantic digest when freshness is provable.
    #[must_use]
    pub const fn digest(&self) -> Option<&SemanticInterfaceDigest> {
        match self {
            Self::Provable(digest) => Some(digest),
            Self::Unprovable(_) => None,
        }
    }

    /// Borrow the reason freshness could not be proven, if unprovable.
    #[must_use]
    pub const fn unprovable_reason(&self) -> Option<&UnprovableFreshnessReason> {
        match self {
            Self::Provable(_) => None,
            Self::Unprovable(reason) => Some(reason),
        }
    }
}

/// Typed errors emitted by the fallible semantic framing sink path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemanticDigestError {
    /// Summary failed validation before framing began.
    InvalidSummary(DeclarationSummaryError),
    /// Serialization or frame-sink write failed.
    SerializationFailed {
        /// Human-readable error detail (never hashed into a digest).
        detail: String,
    },
}

impl From<DeclarationSummaryError> for SemanticDigestError {
    fn from(error: DeclarationSummaryError) -> Self {
        Self::InvalidSummary(error)
    }
}

impl fmt::Display for SemanticDigestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSummary(error) => write!(f, "invalid declaration summary: {error}"),
            Self::SerializationFailed { detail } => {
                write!(f, "semantic digest framing failed: {detail}")
            }
        }
    }
}

impl std::error::Error for SemanticDigestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidSummary(error) => Some(error),
            Self::SerializationFailed { .. } => None,
        }
    }
}

/// Fallible byte sink receiving canonical, domain-separated semantic digest frames.
///
/// Production code hashes directly into SHA-256 via an internal sink; tests can supply a custom
/// implementation to inject serialization or framing failures and assert fail-closed behavior.
pub trait SemanticFrameSink {
    /// Append exact framed bytes into the sink.
    ///
    /// # Errors
    ///
    /// Returns [`SemanticDigestError::SerializationFailed`] if the sink rejects or fails to
    /// consume the bytes.
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), SemanticDigestError>;

    /// Finalize the sink and return the lowercase SHA-256 hex digest string.
    ///
    /// # Errors
    ///
    /// Returns [`SemanticDigestError::SerializationFailed`] if finalization fails.
    fn finish(&mut self) -> Result<String, SemanticDigestError>;
}

struct Sha256FrameSink {
    hasher: Option<handroll::Sha256>,
}

impl Sha256FrameSink {
    fn new() -> Self {
        Self {
            hasher: Some(handroll::Sha256::new()),
        }
    }
}

impl SemanticFrameSink for Sha256FrameSink {
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), SemanticDigestError> {
        let hasher =
            self.hasher
                .as_mut()
                .ok_or_else(|| SemanticDigestError::SerializationFailed {
                    detail: "semantic frame sink already finalized".to_owned(),
                })?;
        hasher.update(bytes);
        Ok(())
    }

    fn finish(&mut self) -> Result<String, SemanticDigestError> {
        let hasher =
            self.hasher
                .take()
                .ok_or_else(|| SemanticDigestError::SerializationFailed {
                    detail: "semantic frame sink already finalized".to_owned(),
                })?;
        Ok(hasher.finalize_hex())
    }
}

/// One-based line and column coordinates associated with a byte offset in a source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LineColumn {
    /// One-based line number.
    pub line: u32,
    /// One-based column number.
    pub column: u32,
}

/// Source-location record kept outside [`SemanticInterfaceDigest`] for diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceLocation {
    /// Source file path or display label owning `span`.
    pub file: String,
    /// Exact byte span in the owning source buffer.
    pub span: Span,
    /// Optional resolved one-based start line/column.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<LineColumn>,
    /// Optional resolved one-based end line/column.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<LineColumn>,
}

impl SourceLocation {
    /// Construct a [`SourceLocation`], resolving line/column coordinates when `source_file` is
    /// provided.
    #[must_use]
    pub fn from_span(
        file: impl Into<String>,
        span: Span,
        source_file: Option<&SourceFile>,
    ) -> Self {
        let (start, end) = match source_file {
            Some(sf) => {
                let (start_line, start_col) = sf.offset_to_line_col(span.start);
                let (end_line, end_col) = sf.offset_to_line_col(span.end);
                (
                    Some(LineColumn {
                        line: start_line,
                        column: start_col,
                    }),
                    Some(LineColumn {
                        line: end_line,
                        column: end_col,
                    }),
                )
            }
            None => (None, None),
        };
        Self {
            file: file.into(),
            span,
            start,
            end,
        }
    }
}

/// Source location entry for a single exported declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeclarationProvenance {
    /// Owned declaration identity matching [`DeclarationSummary::exports`].
    pub id: DeclarationId,
    /// Actual source location of the declaration.
    pub location: SourceLocation,
}

/// Source location entry for a single exported member (field, method, or enum variant).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemberProvenance {
    /// Owned member identity.
    pub id: MemberId,
    /// Actual source location of the member.
    pub location: SourceLocation,
}

/// Separate provenance sidecar preserving exact source locations outside the semantic digest key.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProvenanceTable {
    /// Owning logical module when extracted from a module analysis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module: Option<LogicalModuleId>,
    /// Source locations keyed by owned [`DeclarationId`].
    #[serde(default, with = "sorted_map_entries")]
    pub declarations: BTreeMap<DeclarationId, SourceLocation>,
    /// Source locations keyed by owned [`MemberId`].
    #[serde(default, with = "sorted_map_entries")]
    pub members: BTreeMap<MemberId, SourceLocation>,
    /// Source locations for `@ ad` routes keyed by route spelling.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub routes: BTreeMap<String, SourceLocation>,
}

impl ProvenanceTable {
    /// Create an empty provenance table with no owning module.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty provenance table scoped to `module`.
    #[must_use]
    pub fn for_module(module: LogicalModuleId) -> Self {
        Self {
            module: Some(module),
            declarations: BTreeMap::new(),
            members: BTreeMap::new(),
            routes: BTreeMap::new(),
        }
    }

    /// Record or replace the source location of a declaration.
    pub fn insert_declaration(&mut self, id: DeclarationId, location: SourceLocation) {
        self.declarations.insert(id, location);
    }

    /// Record or replace the source location of a member.
    pub fn insert_member(&mut self, id: MemberId, location: SourceLocation) {
        self.members.insert(id, location);
    }

    /// Record or replace the source location of a route handler.
    pub fn insert_route(&mut self, route: impl Into<String>, location: SourceLocation) {
        self.routes.insert(route.into(), location);
    }

    /// Look up the source location of `id`, if recorded.
    #[must_use]
    pub fn declaration_location(&self, id: &DeclarationId) -> Option<&SourceLocation> {
        self.declarations.get(id)
    }

    /// Look up the source location of `id`, if recorded.
    #[must_use]
    pub fn member_location(&self, id: &MemberId) -> Option<&SourceLocation> {
        self.members.get(id)
    }

    /// Look up the source location of `route`, if recorded.
    #[must_use]
    pub fn route_location(&self, route: &str) -> Option<&SourceLocation> {
        self.routes.get(route)
    }

    /// Returns `true` when no declaration, member, or route locations are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.declarations.is_empty() && self.members.is_empty() && self.routes.is_empty()
    }

    /// Record `@ ad` route handler spans from an extracted [`FileInterface`].
    pub fn record_route_spans(
        &mut self,
        file: &str,
        interface: &FileInterface,
        source_file: Option<&SourceFile>,
    ) {
        for (route_key, route) in &interface.routes {
            self.routes.insert(
                route_key.clone(),
                SourceLocation::from_span(file, route.span, source_file),
            );
        }
    }

    /// Extract declaration and member source locations from an [`AnalyzedModule`] independently of
    /// [`SemanticInterfaceDigest`].
    #[must_use]
    pub fn from_analyzed_module(
        module: LogicalModuleId,
        file: &str,
        analysis: &AnalyzedModule,
        source_file: Option<&SourceFile>,
        exported_names: &[String],
    ) -> Self {
        let allowed: BTreeSet<&str> = exported_names.iter().map(String::as_str).collect();
        let mut table = Self::for_module(module.clone());

        for item in &analysis.hir.items {
            let (kind, name_sym) = match &item.kind {
                HirItemKind::Function(func) => (SummaryDeclarationKind::Function, func.name),
                HirItemKind::TypeAlias(alias) => (SummaryDeclarationKind::TypeAlias, alias.name),
                HirItemKind::Struct(strukt) => (SummaryDeclarationKind::Struct, strukt.name),
                HirItemKind::Enum(enm) => (SummaryDeclarationKind::Enum, enm.name),
                HirItemKind::Interface(iface) => (SummaryDeclarationKind::Interface, iface.name),
                HirItemKind::Space(space) => (SummaryDeclarationKind::Space, space.name),
                HirItemKind::Constant(constant) => (SummaryDeclarationKind::Const, constant.name),
                HirItemKind::Schema(_) | HirItemKind::Import(_) => continue,
            };
            let name = analysis.interner.resolve(name_sym);
            if !allowed.contains(name) {
                continue;
            }
            let decl_id = DeclarationId {
                module: module.clone(),
                kind,
                name: name.to_owned(),
            };
            table.insert_declaration(
                decl_id.clone(),
                SourceLocation::from_span(file, item.span, source_file),
            );

            match &item.kind {
                HirItemKind::Struct(strukt) => {
                    for field in &strukt.fields {
                        let member_id = MemberId {
                            owner: decl_id.clone(),
                            kind: SummaryMemberKind::Field,
                            name: analysis.interner.resolve(field.name).to_owned(),
                        };
                        table.insert_member(
                            member_id,
                            SourceLocation::from_span(file, field.span, source_file),
                        );
                    }
                    for method in &strukt.methods {
                        let member_id = MemberId {
                            owner: decl_id.clone(),
                            kind: SummaryMemberKind::Method,
                            name: analysis.interner.resolve(method.func.name).to_owned(),
                        };
                        table.insert_member(
                            member_id,
                            SourceLocation::from_span(file, method.span, source_file),
                        );
                    }
                }
                HirItemKind::Enum(enm) => {
                    for shared_field in &enm.commune_fields {
                        let member_id = MemberId {
                            owner: decl_id.clone(),
                            kind: SummaryMemberKind::Field,
                            name: analysis.interner.resolve(shared_field.name).to_owned(),
                        };
                        table.insert_member(
                            member_id,
                            SourceLocation::from_span(file, shared_field.span, source_file),
                        );
                    }
                    for variant in &enm.variants {
                        let member_id = MemberId {
                            owner: decl_id.clone(),
                            kind: SummaryMemberKind::Variant,
                            name: analysis.interner.resolve(variant.name).to_owned(),
                        };
                        table.insert_member(
                            member_id,
                            SourceLocation::from_span(file, variant.span, source_file),
                        );
                    }
                }
                HirItemKind::Interface(iface) => {
                    for method in &iface.methods {
                        let member_id = MemberId {
                            owner: decl_id.clone(),
                            kind: SummaryMemberKind::Method,
                            name: analysis.interner.resolve(method.name).to_owned(),
                        };
                        table.insert_member(
                            member_id,
                            SourceLocation::from_span(file, method.span, source_file),
                        );
                    }
                }
                HirItemKind::Space(space) => {
                    for axis in &space.axes {
                        let member_id = MemberId {
                            owner: decl_id.clone(),
                            kind: SummaryMemberKind::Axis,
                            name: analysis.interner.resolve(axis.name).to_owned(),
                        };
                        table.insert_member(
                            member_id,
                            SourceLocation::from_span(file, axis.span, source_file),
                        );
                    }
                    for method in &space.methods {
                        let member_id = MemberId {
                            owner: decl_id.clone(),
                            kind: SummaryMemberKind::Method,
                            name: analysis.interner.resolve(method.name).to_owned(),
                        };
                        table.insert_member(
                            member_id,
                            SourceLocation::from_span(file, method.span, source_file),
                        );
                    }
                }
                HirItemKind::Function(_)
                | HirItemKind::TypeAlias(_)
                | HirItemKind::Constant(_)
                | HirItemKind::Schema(_)
                | HirItemKind::Import(_) => {}
            }
        }

        table
    }
}

/// Combined result pairing fail-closed semantic freshness with separate source provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryDigestOutcome {
    /// Fail-closed semantic freshness verdict (excludes all source locations).
    pub freshness: DigestFreshness,
    /// Separate source provenance table retained for diagnostics.
    pub provenance: ProvenanceTable,
}

impl SummaryDigestOutcome {
    /// Compute [`DigestFreshness`] for `summary` and pair it with `provenance`.
    #[must_use]
    pub fn compute(summary: &DeclarationSummary, provenance: ProvenanceTable) -> Self {
        Self {
            freshness: compute_semantic_digest(summary),
            provenance,
        }
    }

    /// Returns `true` only when [`Self::freshness`] holds a verified semantic digest.
    #[must_use]
    pub const fn is_provable(&self) -> bool {
        self.freshness.is_provable()
    }

    /// Borrow the verified semantic digest when freshness is provable.
    #[must_use]
    pub const fn semantic_digest(&self) -> Option<&SemanticInterfaceDigest> {
        self.freshness.digest()
    }

    /// Recover the diagnostic source location for a declaration ID.
    #[must_use]
    pub fn declaration_location(&self, id: &DeclarationId) -> Option<&SourceLocation> {
        self.provenance.declaration_location(id)
    }

    /// Recover the diagnostic source location for a member ID.
    #[must_use]
    pub fn member_location(&self, id: &MemberId) -> Option<&SourceLocation> {
        self.provenance.member_location(id)
    }

    /// Recover the diagnostic source location for a route spelling.
    #[must_use]
    pub fn route_location(&self, route: &str) -> Option<&SourceLocation> {
        self.provenance.route_location(route)
    }
}

/// Compute a fail-closed [`DigestFreshness`] over `summary` using SHA-256 framing.
#[must_use]
pub fn compute_semantic_digest(summary: &DeclarationSummary) -> DigestFreshness {
    let mut sink = Sha256FrameSink::new();
    compute_semantic_digest_with_sink(summary, &mut sink)
}

/// Compute a fail-closed [`DigestFreshness`] over `summary` using a caller-supplied
/// [`SemanticFrameSink`].
///
/// Any validation error, live-provider requirement, unavailable required metadata, or sink error
/// produces [`DigestFreshness::Unprovable`]. Error text is never fed into the digest.
#[must_use]
pub fn compute_semantic_digest_with_sink<S: SemanticFrameSink>(
    summary: &DeclarationSummary,
    sink: &mut S,
) -> DigestFreshness {
    if let Err(error) = summary.validate() {
        return DigestFreshness::Unprovable(UnprovableFreshnessReason::InvalidSummary {
            detail: error.to_string(),
        });
    }
    if let SummaryEligibility::RequiresLiveProvider { reasons } = &summary.eligibility {
        return DigestFreshness::Unprovable(UnprovableFreshnessReason::RequiresLiveProvider {
            reasons: reasons.clone(),
        });
    }
    if let Err(reason) = check_required_metadata(summary) {
        return DigestFreshness::Unprovable(reason);
    }
    if let Err(error) = frame_summary(summary, sink) {
        return DigestFreshness::Unprovable(match error {
            SemanticDigestError::InvalidSummary(inner) => {
                UnprovableFreshnessReason::InvalidSummary {
                    detail: inner.to_string(),
                }
            }
            SemanticDigestError::SerializationFailed { detail } => {
                UnprovableFreshnessReason::SerializationFailed { detail }
            }
        });
    }
    let hex = match sink.finish() {
        Ok(hex) => hex,
        Err(error) => {
            return DigestFreshness::Unprovable(match error {
                SemanticDigestError::InvalidSummary(inner) => {
                    UnprovableFreshnessReason::InvalidSummary {
                        detail: inner.to_string(),
                    }
                }
                SemanticDigestError::SerializationFailed { detail } => {
                    UnprovableFreshnessReason::SerializationFailed { detail }
                }
            });
        }
    };
    match SemanticInterfaceDigest::parse("semantic_digest", hex) {
        Ok(digest) => DigestFreshness::Provable(digest),
        Err(error) => DigestFreshness::Unprovable(UnprovableFreshnessReason::SerializationFailed {
            detail: error.to_string(),
        }),
    }
}

/// Pair [`compute_semantic_digest`] with a separate [`ProvenanceTable`].
#[must_use]
pub fn digest_summary_with_provenance(
    summary: &DeclarationSummary,
    provenance: ProvenanceTable,
) -> SummaryDigestOutcome {
    SummaryDigestOutcome::compute(summary, provenance)
}

/// Write canonical, versioned, domain-separated semantic frames for `summary` into `sink`.
///
/// # Errors
///
/// Returns [`SemanticDigestError`] if `summary` fails validation or `sink` fails to write.
pub fn frame_semantic_summary_into<S: SemanticFrameSink>(
    summary: &DeclarationSummary,
    sink: &mut S,
) -> Result<(), SemanticDigestError> {
    summary.validate()?;
    frame_summary(summary, sink)
}

fn check_required_metadata(summary: &DeclarationSummary) -> Result<(), UnprovableFreshnessReason> {
    for (export_name, export) in &summary.exports {
        match &export.kind {
            SummaryExportKind::Const {
                value: MetadataPresence::Unavailable,
                ..
            } => {
                return Err(UnprovableFreshnessReason::UnavailableMetadata {
                    export_name: export_name.clone(),
                    field: "value".to_owned(),
                });
            }
            SummaryExportKind::Interface {
                assoc_size_requirements: MetadataPresence::Unavailable,
                ..
            } => {
                return Err(UnprovableFreshnessReason::UnavailableMetadata {
                    export_name: export_name.clone(),
                    field: "assoc_size_requirements".to_owned(),
                });
            }
            SummaryExportKind::Function {
                callable,
                param_names: MetadataPresence::Unavailable,
                ..
            } if !callable.params.is_empty() => {
                return Err(UnprovableFreshnessReason::UnavailableMetadata {
                    export_name: export_name.clone(),
                    field: "param_names".to_owned(),
                });
            }
            SummaryExportKind::Function { .. }
            | SummaryExportKind::TypeAlias { .. }
            | SummaryExportKind::Struct { .. }
            | SummaryExportKind::Enum { .. }
            | SummaryExportKind::Interface { .. }
            | SummaryExportKind::Space { .. }
            | SummaryExportKind::Const { .. } => {}
        }
    }
    Ok(())
}

fn frame_summary<S: SemanticFrameSink>(
    summary: &DeclarationSummary,
    sink: &mut S,
) -> Result<(), SemanticDigestError> {
    sink.write_bytes(SEMANTIC_DIGEST_DOMAIN_V1)?;
    write_u32(sink, SEMANTIC_DIGEST_SCHEMA_VERSION)?;
    write_u32(sink, summary.schema_version)?;
    write_logical_module_id(sink, &summary.module)?;
    write_interface_identity(sink, &summary.interface_identity)?;
    write_eligibility(sink, &summary.eligibility)?;
    write_inventory(sink, &summary.inventory)?;

    // `exports`, `routes`, and `air_callables` use BTreeMap/BTreeSet, so top-level declaration
    // reordering in source produces identical framed bytes.
    write_map(sink, &summary.exports, write_export)?;
    write_map(sink, &summary.routes, write_route)?;
    write_str_set(sink, &summary.air_callables)?;
    write_opt(sink, summary.module_deprecation.as_ref(), write_deprecation)?;

    // Sort borrowed references by MemberId so ordering differences in input vectors do not drift.
    let mut sorted_deprecated_members: Vec<&SummaryMemberDeprecation> =
        summary.deprecated_members.iter().collect();
    sorted_deprecated_members.sort_by(|left, right| left.member.cmp(&right.member));
    write_usize(sink, sorted_deprecated_members.len())?;
    for entry in sorted_deprecated_members {
        write_member_id(sink, &entry.member)?;
        write_deprecation(sink, &entry.deprecation)?;
    }

    write_opt(
        sink,
        summary.orphan_metadata.as_ref(),
        write_orphan_metadata,
    )?;
    Ok(())
}

fn write_u8<S: SemanticFrameSink>(sink: &mut S, value: u8) -> Result<(), SemanticDigestError> {
    sink.write_bytes(&[value])
}

fn write_bool<S: SemanticFrameSink>(sink: &mut S, value: bool) -> Result<(), SemanticDigestError> {
    write_u8(sink, u8::from(value))
}

fn write_u16<S: SemanticFrameSink>(sink: &mut S, value: u16) -> Result<(), SemanticDigestError> {
    sink.write_bytes(&value.to_be_bytes())
}

fn write_u32<S: SemanticFrameSink>(sink: &mut S, value: u32) -> Result<(), SemanticDigestError> {
    sink.write_bytes(&value.to_be_bytes())
}

fn write_u64<S: SemanticFrameSink>(sink: &mut S, value: u64) -> Result<(), SemanticDigestError> {
    sink.write_bytes(&value.to_be_bytes())
}

fn write_i128<S: SemanticFrameSink>(sink: &mut S, value: i128) -> Result<(), SemanticDigestError> {
    sink.write_bytes(&value.to_be_bytes())
}

fn write_usize<S: SemanticFrameSink>(
    sink: &mut S,
    value: usize,
) -> Result<(), SemanticDigestError> {
    let encoded = u64::try_from(value).map_err(|_| SemanticDigestError::SerializationFailed {
        detail: format!("length {value} exceeds u64::MAX"),
    })?;
    write_u64(sink, encoded)
}

fn write_str<S: SemanticFrameSink>(sink: &mut S, value: &str) -> Result<(), SemanticDigestError> {
    write_usize(sink, value.len())?;
    sink.write_bytes(value.as_bytes())
}

fn write_opt_str<S: SemanticFrameSink>(
    sink: &mut S,
    value: Option<&str>,
) -> Result<(), SemanticDigestError> {
    match value {
        None => write_u8(sink, 0),
        Some(text) => {
            write_u8(sink, 1)?;
            write_str(sink, text)
        }
    }
}

fn write_opt<S, T, F>(
    sink: &mut S,
    value: Option<&T>,
    write_value: F,
) -> Result<(), SemanticDigestError>
where
    S: SemanticFrameSink,
    F: FnOnce(&mut S, &T) -> Result<(), SemanticDigestError>,
{
    match value {
        None => write_u8(sink, 0),
        Some(inner) => {
            write_u8(sink, 1)?;
            write_value(sink, inner)
        }
    }
}

fn write_presence<S, T, F>(
    sink: &mut S,
    value: &MetadataPresence<T>,
    write_value: F,
) -> Result<(), SemanticDigestError>
where
    S: SemanticFrameSink,
    F: FnOnce(&mut S, &T) -> Result<(), SemanticDigestError>,
{
    match value {
        MetadataPresence::Unavailable => write_u8(sink, 0),
        MetadataPresence::Known(inner) => {
            write_u8(sink, 1)?;
            write_value(sink, inner)
        }
    }
}

fn write_slice<S, T, F>(
    sink: &mut S,
    items: &[T],
    mut write_item: F,
) -> Result<(), SemanticDigestError>
where
    S: SemanticFrameSink,
    F: FnMut(&mut S, &T) -> Result<(), SemanticDigestError>,
{
    write_usize(sink, items.len())?;
    for item in items {
        write_item(sink, item)?;
    }
    Ok(())
}

fn write_map<S, V, F>(
    sink: &mut S,
    map: &BTreeMap<String, V>,
    mut write_value: F,
) -> Result<(), SemanticDigestError>
where
    S: SemanticFrameSink,
    F: FnMut(&mut S, &V) -> Result<(), SemanticDigestError>,
{
    write_usize(sink, map.len())?;
    for (key, value) in map {
        write_str(sink, key)?;
        write_value(sink, value)?;
    }
    Ok(())
}

fn write_str_set<S: SemanticFrameSink>(
    sink: &mut S,
    set: &BTreeSet<String>,
) -> Result<(), SemanticDigestError> {
    write_usize(sink, set.len())?;
    for item in set {
        write_str(sink, item)?;
    }
    Ok(())
}

fn write_logical_module_id<S: SemanticFrameSink>(
    sink: &mut S,
    module: &LogicalModuleId,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &module.package.name)?;
    write_str(sink, &module.package.version)?;
    write_str(sink, &module.package.source_id)?;
    write_str(sink, &module.source_path)
}

fn write_interface_identity<S: SemanticFrameSink>(
    sink: &mut S,
    identity: &InterfaceLibraryIdentity,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &identity.provider)?;
    write_opt_str(sink, identity.package.as_deref())?;
    write_slice(sink, &identity.module_path, |s, part| write_str(s, part))
}

fn write_declaration_kind<S: SemanticFrameSink>(
    sink: &mut S,
    kind: SummaryDeclarationKind,
) -> Result<(), SemanticDigestError> {
    let tag = match kind {
        SummaryDeclarationKind::Function => 0,
        SummaryDeclarationKind::TypeAlias => 1,
        SummaryDeclarationKind::Struct => 2,
        SummaryDeclarationKind::Enum => 3,
        SummaryDeclarationKind::Interface => 4,
        SummaryDeclarationKind::Const => 5,
        SummaryDeclarationKind::Space => 6,
    };
    write_u8(sink, tag)
}

fn write_member_kind<S: SemanticFrameSink>(
    sink: &mut S,
    kind: SummaryMemberKind,
) -> Result<(), SemanticDigestError> {
    let tag = match kind {
        SummaryMemberKind::Field => 0,
        SummaryMemberKind::Method => 1,
        SummaryMemberKind::Variant => 2,
        SummaryMemberKind::Unknown => 3,
        SummaryMemberKind::Axis => 4,
    };
    write_u8(sink, tag)
}

fn write_declaration_id<S: SemanticFrameSink>(
    sink: &mut S,
    id: &DeclarationId,
) -> Result<(), SemanticDigestError> {
    write_logical_module_id(sink, &id.module)?;
    write_declaration_kind(sink, id.kind)?;
    write_str(sink, &id.name)
}

fn write_member_id<S: SemanticFrameSink>(
    sink: &mut S,
    id: &MemberId,
) -> Result<(), SemanticDigestError> {
    write_declaration_id(sink, &id.owner)?;
    write_member_kind(sink, id.kind)?;
    write_str(sink, &id.name)
}

fn write_eligibility<S: SemanticFrameSink>(
    sink: &mut S,
    eligibility: &SummaryEligibility,
) -> Result<(), SemanticDigestError> {
    match eligibility {
        SummaryEligibility::SelfContained => write_u8(sink, 0),
        SummaryEligibility::RequiresLiveProvider { reasons } => {
            write_u8(sink, 1)?;
            write_slice(sink, reasons, write_live_requirement)
        }
    }
}

fn write_live_requirement<S: SemanticFrameSink>(
    sink: &mut S,
    req: &LiveProviderRequirement,
) -> Result<(), SemanticDigestError> {
    match req {
        LiveProviderRequirement::DeviceSourceBodies => write_u8(sink, 0),
        LiveProviderRequirement::KernelBody {
            export_name,
            channel,
        } => {
            write_u8(sink, 1)?;
            write_str(sink, export_name)?;
            write_u8(
                sink,
                match channel {
                    super::SummaryBodyChannelState::Source => 0,
                    super::SummaryBodyChannelState::Canonical => 1,
                    super::SummaryBodyChannelState::Missing => 2,
                },
            )
        }
        LiveProviderRequirement::EligibilityProofBody { export_name, proof } => {
            write_u8(sink, 2)?;
            write_str(sink, export_name)?;
            write_eligibility_proof(sink, *proof)
        }
        LiveProviderRequirement::FieldWalkTemplateBody {
            export_name,
            has_portable_template,
        } => {
            write_u8(sink, 3)?;
            write_str(sink, export_name)?;
            write_bool(sink, *has_portable_template)
        }
        LiveProviderRequirement::FieldDefaultBody {
            owner_name,
            field_name,
        } => {
            write_u8(sink, 4)?;
            write_str(sink, owner_name)?;
            write_str(sink, field_name)
        }
        LiveProviderRequirement::UnfoldedConstBody { export_name } => {
            write_u8(sink, 5)?;
            write_str(sink, export_name)
        }
        LiveProviderRequirement::InvalidEligibilityContract { export_name } => {
            write_u8(sink, 6)?;
            write_str(sink, export_name)
        }
        LiveProviderRequirement::UnresolvedNominalIdentity {
            export_name,
            nominal_name,
        } => {
            write_u8(sink, 7)?;
            write_str(sink, export_name)?;
            write_str(sink, nominal_name)
        }
        LiveProviderRequirement::UnsupportedConstruct {
            export_name,
            detail,
        } => {
            write_u8(sink, 8)?;
            write_str(sink, export_name)?;
            write_str(sink, detail)
        }
    }
}

fn write_inventory<S: SemanticFrameSink>(
    sink: &mut S,
    inv: &DeclarationInventory,
) -> Result<(), SemanticDigestError> {
    write_usize(sink, inv.functions)?;
    write_usize(sink, inv.type_aliases)?;
    write_usize(sink, inv.structs)?;
    write_usize(sink, inv.enums)?;
    write_usize(sink, inv.interfaces)?;
    write_usize(sink, inv.spaces)?;
    write_usize(sink, inv.consts)?;
    write_usize(sink, inv.reexports)?;
    write_usize(sink, inv.routes)
}

fn write_export<S: SemanticFrameSink>(
    sink: &mut S,
    export: &SummaryExport,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &export.export_name)?;
    write_declaration_id(sink, &export.id)?;
    write_opt_str(sink, export.reexport_prefix.as_deref())?;
    write_u8(
        sink,
        match export.visibility {
            SummaryVisibility::Public => 0,
            SummaryVisibility::Reexport => 1,
        },
    )?;
    write_opt(sink, export.deprecation.as_ref(), write_deprecation)?;
    write_export_kind(sink, &export.kind)
}

fn write_export_kind<S: SemanticFrameSink>(
    sink: &mut S,
    kind: &SummaryExportKind,
) -> Result<(), SemanticDigestError> {
    match kind {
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
            write_u8(sink, 0)?;
            write_callable(sink, callable)?;
            write_presence(sink, unavailable, |s, gates| {
                write_slice(s, gates, write_unavailable)
            })?;
            write_presence(sink, comparable_type_params, write_bool_slice)?;
            write_presence(sink, param_names, |s, names| {
                write_slice(s, names, |inner, name| write_str(inner, name))
            })?;
            write_presence(sink, unbound_size_params, |s, rows| {
                write_slice(s, rows, write_unbound_size_param)
            })?;
            write_presence(sink, word_policy_params, |s, rows| {
                write_slice(s, rows, write_word_policy_param)
            })?;
            write_opt_str(sink, shader_contract_role.as_deref())?;
            write_field_walk_template_state(sink, *field_walk_template)
        }
        SummaryExportKind::TypeAlias {
            alias,
            comparable_type_params,
        } => {
            write_u8(sink, 1)?;
            write_alias(sink, alias)?;
            write_presence(sink, comparable_type_params, write_bool_slice)
        }
        SummaryExportKind::Struct {
            structure,
            assoc_size_supplies,
            comparable_type_params,
        } => {
            write_u8(sink, 2)?;
            write_struct(sink, structure)?;
            write_presence(sink, assoc_size_supplies, |s, rows| {
                write_slice(s, rows, write_assoc_size_supply_row)
            })?;
            write_presence(sink, comparable_type_params, write_bool_slice)
        }
        SummaryExportKind::Enum {
            nominal,
            comparable_type_params,
        } => {
            write_u8(sink, 3)?;
            write_nominal(sink, nominal)?;
            write_presence(sink, comparable_type_params, write_bool_slice)
        }
        SummaryExportKind::Interface {
            nominal,
            assoc_size_requirements,
            comparable_type_params,
        } => {
            write_u8(sink, 4)?;
            write_nominal(sink, nominal)?;
            write_presence(sink, assoc_size_requirements, |s, reqs| {
                write_slice(s, reqs, |inner, name| write_str(inner, name))
            })?;
            write_presence(sink, comparable_type_params, write_bool_slice)
        }
        SummaryExportKind::Space {
            space,
            comparable_type_params,
        } => {
            write_u8(sink, 6)?;
            write_space(sink, space)?;
            write_presence(sink, comparable_type_params, write_bool_slice)
        }
        SummaryExportKind::Const { ty, value } => {
            write_u8(sink, 5)?;
            write_type(sink, ty)?;
            write_presence(sink, value, write_const_value)
        }
    }
}

fn write_space<S: SemanticFrameSink>(
    sink: &mut S,
    space: &SummarySpaceExport,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &space.name)?;
    write_slice(sink, &space.params, write_generic_param)?;
    write_slice(sink, &space.witness_kinds, |s, kind| {
        write_u8(
            s,
            match kind {
                None => 0,
                Some(radix_module::syntax::SpaceParamKind::Space) => 1,
                Some(radix_module::syntax::SpaceParamKind::Point) => 2,
            },
        )
    })?;
    // Value-parameter identity is structural (type + usage flag), not parameter spelling,
    // so alpha-renaming preserves the digest while type/usage/bound edits invalidate it.
    write_slice(sink, &space.value_params, |s, param| {
        write_type(s, &param.ty)?;
        write_bool(s, param.used)
    })?;
    write_slice(sink, &space.axes, |s, axis: &SummarySpaceAxis| {
        write_str(s, &axis.name)?;
        write_type(s, &axis.ty)
    })?;
    write_slice(sink, &space.methods, |s, method: &SummarySpaceMethod| {
        write_str(s, &method.name)?;
        write_type(s, &method.ret)
    })?;
    write_bool(sink, space.is_derived)?;
    write_opt(sink, space.domain.as_ref(), write_space_domain)?;
    write_opt(sink, space.relation.as_ref(), write_space_ref)?;
    write_opt(sink, space.mapping.as_ref(), |sink, mapping| {
        write_slice(sink, &mapping.type_param_names, |sink, name| {
            write_str(sink, name)
        })?;
        write_space_ref(sink, &mapping.domain)?;
        write_space_ref(sink, &mapping.codomain)?;
        write_opt(sink, mapping.alias.as_ref(), write_space_ref)
    })?;
    write_opt(sink, space.family.as_ref(), |sink, family| {
        write_nominal_type(sink, &family.root)?;
        write_slice(sink, &family.partial_args, write_applied_arg)?;
        // Witness kinds and size flags participate; param names are alpha-erased.
        write_slice(sink, &family.params, |s, param| {
            write_u8(
                s,
                match param.kind {
                    None => 0,
                    Some(radix_module::syntax::SpaceParamKind::Space) => 1,
                    Some(radix_module::syntax::SpaceParamKind::Point) => 2,
                },
            )?;
            write_bool(s, param.is_size)
        })?;
        write_slice(sink, &family.value_params, |s, param| {
            write_type(s, &param.ty)?;
            write_bool(s, param.used)
        })?;
        write_opt(sink, family.constant_domain.as_ref(), write_space_domain)?;
        write_opt(
            sink,
            family.dependent_domain.as_ref(),
            write_dependent_space,
        )
    })?;
    write_opt(sink, space.binder.as_ref(), write_space_binder)
}

fn write_space_bound_binder<S: SemanticFrameSink>(
    sink: &mut S,
    binder: &super::declaration_summary::SummarySpaceBoundBinder,
) -> Result<(), SemanticDigestError> {
    match binder {
        super::declaration_summary::SummarySpaceBoundBinder::ValueParam { index } => {
            write_u8(sink, 0)?;
            write_u32(sink, *index)
        }
        super::declaration_summary::SummarySpaceBoundBinder::Axis { order } => {
            write_u8(sink, 1)?;
            write_u32(sink, *order)
        }
    }
}

fn write_space_bound_expr<S: SemanticFrameSink>(
    sink: &mut S,
    expr: &super::declaration_summary::SummarySpaceBoundExpr,
) -> Result<(), SemanticDigestError> {
    use super::declaration_summary::SummarySpaceBoundExpr;
    match expr {
        SummarySpaceBoundExpr::Value { value } => {
            write_u8(sink, 0)?;
            write_space_axis_value(sink, value)
        }
        SummarySpaceBoundExpr::Binder { binder } => {
            write_u8(sink, 1)?;
            write_space_bound_binder(sink, binder)
        }
        SummarySpaceBoundExpr::Projection { binder, steps, ty } => {
            write_u8(sink, 2)?;
            write_space_bound_binder(sink, binder)?;
            write_slice(sink, steps, |sink, step| match step {
                SummarySpacePredicateProjectionStep::Axis { order, name } => {
                    write_u8(sink, 0)?;
                    write_u32(sink, *order)?;
                    write_str(sink, name)
                }
                SummarySpacePredicateProjectionStep::Method { order, name } => {
                    write_u8(sink, 1)?;
                    write_u32(sink, *order)?;
                    write_str(sink, name)
                }
            })?;
            write_type(sink, ty)
        }
        SummarySpaceBoundExpr::Unary { op, operand } => {
            write_u8(sink, 3)?;
            write_u8(
                sink,
                match op {
                    SpacePredicateUnOp::Not => 0,
                    SpacePredicateUnOp::Neg => 1,
                    SpacePredicateUnOp::BitNot => 2,
                },
            )?;
            write_space_bound_expr(sink, operand)
        }
        SummarySpaceBoundExpr::Binary { op, lhs, rhs } => {
            write_u8(sink, 4)?;
            write_u8(
                sink,
                match op {
                    SpacePredicateBinOp::And => 0,
                    SpacePredicateBinOp::Or => 1,
                    SpacePredicateBinOp::Add => 2,
                    SpacePredicateBinOp::Sub => 3,
                    SpacePredicateBinOp::Mul => 4,
                    SpacePredicateBinOp::Div => 5,
                    SpacePredicateBinOp::TrueDiv => 6,
                    SpacePredicateBinOp::Mod => 7,
                    SpacePredicateBinOp::BitAnd => 8,
                    SpacePredicateBinOp::BitOr => 9,
                    SpacePredicateBinOp::BitXor => 10,
                    SpacePredicateBinOp::Shl => 11,
                    SpacePredicateBinOp::Shr => 12,
                    SpacePredicateBinOp::Eq => 13,
                    SpacePredicateBinOp::NotEq => 14,
                    SpacePredicateBinOp::Lt => 15,
                    SpacePredicateBinOp::LtEq => 16,
                    SpacePredicateBinOp::Gt => 17,
                    SpacePredicateBinOp::GtEq => 18,
                },
            )?;
            write_space_bound_expr(sink, lhs)?;
            write_space_bound_expr(sink, rhs)
        }
        SummarySpaceBoundExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => {
            write_u8(sink, 5)?;
            write_space_bound_expr(sink, value)?;
            write_space_bound_expr(sink, start)?;
            write_space_bound_expr(sink, end)?;
            write_bool(sink, *inclusive)?;
            write_u64(sink, *step)?;
            write_bool(sink, *negated)
        }
        SummarySpaceBoundExpr::InList {
            value,
            elements,
            negated,
        } => {
            write_u8(sink, 6)?;
            write_space_bound_expr(sink, value)?;
            write_slice(sink, elements, write_space_bound_expr)?;
            write_bool(sink, *negated)
        }
    }
}

fn write_dependent_space<S: SemanticFrameSink>(
    sink: &mut S,
    dep: &super::declaration_summary::SummaryDependentSpace,
) -> Result<(), SemanticDigestError> {
    use super::declaration_summary::SummaryDependentAxisDomain;
    write_slice(sink, &dep.type_param_names, |s, name| write_str(s, name))?;
    write_slice(sink, &dep.axes, |s, axis| {
        write_str(s, &axis.name)?;
        write_type(s, &axis.ty)?;
        match &axis.domain {
            SummaryDependentAxisDomain::Values { values } => {
                write_u8(s, 0)?;
                write_slice(s, values, write_space_bound_expr)?;
            }
            SummaryDependentAxisDomain::IntRange {
                start,
                end,
                inclusive,
                step,
            } => {
                write_u8(s, 1)?;
                write_space_bound_expr(s, start)?;
                write_space_bound_expr(s, end)?;
                write_bool(s, *inclusive)?;
                write_u64(s, *step)?;
            }
            SummaryDependentAxisDomain::Space { source } => {
                write_u8(s, 2)?;
                write_space_ref(s, source)?;
            }
        }
        write_slice(s, &axis.deps, write_space_bound_binder)
    })?;
    write_space_bound_expr(sink, &dep.predicate)?;
    write_slice(sink, &dep.value_param_deps, |s, idx| write_u32(s, *idx))
}

fn write_space_binder<S: SemanticFrameSink>(
    sink: &mut S,
    binder: &super::declaration_summary::SummarySpaceBinder,
) -> Result<(), SemanticDigestError> {
    use super::declaration_summary::{SummarySpaceBinderBody, SummarySpaceBinderFiber};
    write_u8(
        sink,
        match binder.op {
            radix_module::syntax::SpaceBinderOp::Sum => 0,
            radix_module::syntax::SpaceBinderOp::Product => 1,
        },
    )?;
    write_space_ref(sink, &binder.domain)?;
    // Binder parameter spelling is alpha-erased; structure participates in digest.
    match &binder.body {
        SummarySpaceBinderBody::Ref { space } => {
            write_u8(sink, 0)?;
            write_space_ref(sink, space)?;
        }
        SummarySpaceBinderBody::Apply { base, .. } => {
            write_u8(sink, 1)?;
            write_space_ref(sink, base)?;
        }
    }
    write_opt(sink, binder.body_fiber.as_ref(), |s, fiber| match fiber {
        SummarySpaceBinderFiber::Constant { space } => {
            write_u8(s, 0)?;
            write_space_ref(s, space)
        }
        SummarySpaceBinderFiber::ConstantDomain {
            root,
            generic_args,
            domain,
        } => {
            write_u8(s, 1)?;
            write_nominal_type(s, root)?;
            write_slice(s, generic_args, write_applied_arg)?;
            write_space_domain(s, domain)
        }
        SummarySpaceBinderFiber::Family {
            root,
            generic_args,
            dependent_domain,
            binder_param_index,
            binder_param_ty,
        } => {
            write_u8(s, 2)?;
            write_nominal_type(s, root)?;
            write_slice(s, generic_args, write_applied_arg)?;
            write_opt(s, dependent_domain.as_ref(), write_dependent_space)?;
            write_usize(s, *binder_param_index)?;
            write_type(s, binder_param_ty)
        }
        SummarySpaceBinderFiber::Nested => write_u8(s, 3),
    })
}

fn write_space_domain<S: SemanticFrameSink>(
    sink: &mut S,
    domain: &SummarySpaceDomain,
) -> Result<(), SemanticDigestError> {
    write_slice(sink, &domain.type_param_names, |s, name: &String| {
        write_str(s, name)
    })?;
    write_slice(sink, &domain.axes, write_space_domain_axis)?;
    write_slice(sink, &domain.methods, write_space_domain_method)?;
    write_space_predicate_expr(sink, &domain.predicate)
}

fn write_space_domain_axis<S: SemanticFrameSink>(
    sink: &mut S,
    axis: &SummarySpaceDomainAxis,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &axis.name)?;
    write_opt(sink, axis.origin.as_ref(), write_space_member_origin)?;
    write_type(sink, &axis.ty)?;
    write_space_axis_domain(sink, &axis.domain)?;
    write_index(sink, &axis.extent)?;
    write_bool(sink, axis.requires_runtime_uniqueness_check)
}

fn write_space_domain_method<S: SemanticFrameSink>(
    sink: &mut S,
    method: &SummarySpaceDomainMethod,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &method.name)?;
    write_opt(sink, method.origin.as_ref(), write_space_member_origin)?;
    write_type(sink, &method.return_ty)?;
    write_slice(sink, &method.axis_deps, |s, ord| write_u32(s, *ord))?;
    write_slice(sink, &method.size_bindings, |s, (name, index)| {
        write_str(s, name)?;
        write_index(s, index)
    })
}

fn write_space_member_origin<S: SemanticFrameSink>(
    sink: &mut S,
    origin: &radix_types::space::SpaceMemberOrigin,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &origin.provider)?;
    write_opt(sink, origin.package.as_ref(), |s, package| {
        write_str(s, package)
    })?;
    write_slice(sink, &origin.module_path, |s, part| write_str(s, part))?;
    write_str(sink, &origin.space)?;
    write_str(sink, &origin.member)
}

fn write_space_axis_value<S: SemanticFrameSink>(
    sink: &mut S,
    value: &SummarySpaceAxisValue,
) -> Result<(), SemanticDigestError> {
    match value {
        SummarySpaceAxisValue::Int(v) => {
            write_u8(sink, 0)?;
            write_i128(sink, *v)
        }
        SummarySpaceAxisValue::SizeExpr(index) => {
            write_u8(sink, 1)?;
            write_index(sink, index)
        }
        SummarySpaceAxisValue::FloatBits(bits) => {
            write_u8(sink, 2)?;
            write_u64(sink, *bits)
        }
        SummarySpaceAxisValue::Bool(b) => {
            write_u8(sink, 3)?;
            write_bool(sink, *b)
        }
        SummarySpaceAxisValue::Text(text) => {
            write_u8(sink, 4)?;
            write_str(sink, text)
        }
        SummarySpaceAxisValue::EnumVariant(SummarySpaceEnumVariant {
            enum_type,
            variant_name,
        }) => {
            write_u8(sink, 5)?;
            write_nominal_type(sink, enum_type)?;
            write_str(sink, variant_name)
        }
        SummarySpaceAxisValue::Nil => write_u8(sink, 6),
        SummarySpaceAxisValue::Point { space, coordinates } => {
            write_u8(sink, 7)?;
            write_space_ref(sink, space)?;
            write_usize(sink, coordinates.len())?;
            for coord in coordinates {
                write_space_axis_value(sink, coord)?;
            }
            Ok(())
        }
    }
}

fn write_space_axis_domain<S: SemanticFrameSink>(
    sink: &mut S,
    domain: &SummarySpaceAxisDomain,
) -> Result<(), SemanticDigestError> {
    match domain {
        SummarySpaceAxisDomain::Values { values } => {
            write_u8(sink, 0)?;
            write_slice(sink, values, write_space_axis_value)
        }
        SummarySpaceAxisDomain::IntRange {
            start,
            end,
            inclusive,
            step,
        } => {
            write_u8(sink, 1)?;
            write_space_axis_value(sink, start)?;
            write_space_axis_value(sink, end)?;
            write_bool(sink, *inclusive)?;
            write_u64(sink, *step)
        }
        SummarySpaceAxisDomain::Space { source } => {
            write_u8(sink, 2)?;
            write_space_ref(sink, source)
        }
    }
}

fn write_space_predicate_expr<S: SemanticFrameSink>(
    sink: &mut S,
    expr: &SummarySpacePredicateExpr,
) -> Result<(), SemanticDigestError> {
    match expr {
        SummarySpacePredicateExpr::Value { value } => {
            write_u8(sink, 0)?;
            write_space_axis_value(sink, value)
        }
        SummarySpacePredicateExpr::Axis { order } => {
            write_u8(sink, 1)?;
            write_u32(sink, *order)
        }
        SummarySpacePredicateExpr::Projection { axis, steps, ty } => {
            write_u8(sink, 6)?;
            write_u32(sink, *axis)?;
            write_slice(sink, steps, |sink, step| match step {
                SummarySpacePredicateProjectionStep::Axis { order, name } => {
                    write_u8(sink, 0)?;
                    write_u32(sink, *order)?;
                    write_str(sink, name)
                }
                SummarySpacePredicateProjectionStep::Method { order, name } => {
                    write_u8(sink, 1)?;
                    write_u32(sink, *order)?;
                    write_str(sink, name)
                }
            })?;
            write_type(sink, ty)
        }
        SummarySpacePredicateExpr::Unary { op, operand } => {
            write_u8(sink, 2)?;
            write_u8(
                sink,
                match op {
                    SpacePredicateUnOp::Not => 0,
                    SpacePredicateUnOp::Neg => 1,
                    SpacePredicateUnOp::BitNot => 2,
                },
            )?;
            write_space_predicate_expr(sink, operand)
        }
        SummarySpacePredicateExpr::Binary { op, lhs, rhs } => {
            write_u8(sink, 3)?;
            write_u8(
                sink,
                match op {
                    SpacePredicateBinOp::And => 0,
                    SpacePredicateBinOp::Or => 1,
                    SpacePredicateBinOp::Add => 2,
                    SpacePredicateBinOp::Sub => 3,
                    SpacePredicateBinOp::Mul => 4,
                    SpacePredicateBinOp::Div => 5,
                    SpacePredicateBinOp::TrueDiv => 6,
                    SpacePredicateBinOp::Mod => 7,
                    SpacePredicateBinOp::BitAnd => 8,
                    SpacePredicateBinOp::BitOr => 9,
                    SpacePredicateBinOp::BitXor => 10,
                    SpacePredicateBinOp::Shl => 11,
                    SpacePredicateBinOp::Shr => 12,
                    SpacePredicateBinOp::Eq => 13,
                    SpacePredicateBinOp::NotEq => 14,
                    SpacePredicateBinOp::Lt => 15,
                    SpacePredicateBinOp::LtEq => 16,
                    SpacePredicateBinOp::Gt => 17,
                    SpacePredicateBinOp::GtEq => 18,
                },
            )?;
            write_space_predicate_expr(sink, lhs)?;
            write_space_predicate_expr(sink, rhs)
        }
        SummarySpacePredicateExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => {
            write_u8(sink, 4)?;
            write_space_predicate_expr(sink, value)?;
            write_space_predicate_expr(sink, start)?;
            write_space_predicate_expr(sink, end)?;
            write_bool(sink, *inclusive)?;
            write_u64(sink, *step)?;
            write_bool(sink, *negated)
        }
        SummarySpacePredicateExpr::InList {
            value,
            elements,
            negated,
        } => {
            write_u8(sink, 5)?;
            write_space_predicate_expr(sink, value)?;
            write_slice(sink, elements, write_space_predicate_expr)?;
            write_bool(sink, *negated)
        }
    }
}

fn write_bool_slice<S: SemanticFrameSink>(
    sink: &mut S,
    flags: &Vec<bool>,
) -> Result<(), SemanticDigestError> {
    write_slice(sink, flags, |s, flag| write_bool(s, *flag))
}

fn write_deprecation<S: SemanticFrameSink>(
    sink: &mut S,
    dep: &SummaryDeprecation,
) -> Result<(), SemanticDigestError> {
    write_opt_str(sink, dep.since.as_deref())?;
    write_opt_str(sink, dep.note.as_deref())?;
    write_opt_str(sink, dep.replace.as_deref())?;
    write_opt_str(sink, dep.retired.as_deref())
}

fn write_unavailable<S: SemanticFrameSink>(
    sink: &mut S,
    gate: &SummaryUnavailable,
) -> Result<(), SemanticDigestError> {
    write_opt_str(sink, gate.target.as_deref())?;
    write_opt_str(sink, gate.reason.as_deref())
}

fn write_field_walk_template_state<S: SemanticFrameSink>(
    sink: &mut S,
    state: SummaryFieldWalkTemplateState,
) -> Result<(), SemanticDigestError> {
    write_u8(
        sink,
        match state {
            SummaryFieldWalkTemplateState::Absent => 0,
            SummaryFieldWalkTemplateState::NotEmbedded => 1,
            SummaryFieldWalkTemplateState::MissingBody => 2,
        },
    )
}

fn write_assoc_size_supply_row<S: SemanticFrameSink>(
    sink: &mut S,
    row: &SummaryAssocSizeSupplyRow,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &row.name)?;
    match &row.supply {
        SummaryAssocSizeSupply::Literal(value) => {
            write_u8(sink, 0)?;
            write_u64(sink, *value)
        }
        SummaryAssocSizeSupply::ParamRef(name) => {
            write_u8(sink, 1)?;
            write_str(sink, name)
        }
    }
}

fn write_unbound_size_param<S: SemanticFrameSink>(
    sink: &mut S,
    row: &SummaryUnboundSizeParam,
) -> Result<(), SemanticDigestError> {
    write_usize(sink, row.index)?;
    write_str(sink, &row.name)?;
    write_bool(sink, row.whole_shape)
}

fn write_word_policy_param<S: SemanticFrameSink>(
    sink: &mut S,
    row: &SummaryWordPolicyParam,
) -> Result<(), SemanticDigestError> {
    write_usize(sink, row.index)?;
    write_str(sink, &row.name)?;
    write_u8(
        sink,
        match row.slot {
            WordPolicySlot::RopeLayout => 0,
            WordPolicySlot::SoftmaxMask => 1,
        },
    )
}

fn write_const_value<S: SemanticFrameSink>(
    sink: &mut S,
    value: &SummaryConstValue,
) -> Result<(), SemanticDigestError> {
    match value {
        SummaryConstValue::Int(int) => {
            write_u8(sink, 0)?;
            write_i128(sink, *int)
        }
        SummaryConstValue::FloatBits(bits) => {
            write_u8(sink, 1)?;
            write_u64(sink, *bits)
        }
        SummaryConstValue::Bool(flag) => {
            write_u8(sink, 2)?;
            write_bool(sink, *flag)
        }
        SummaryConstValue::Text(text) => {
            write_u8(sink, 3)?;
            write_str(sink, text)
        }
        SummaryConstValue::List(items) => {
            write_u8(sink, 4)?;
            write_slice(sink, items, write_const_value)
        }
    }
}

fn write_route<S: SemanticFrameSink>(
    sink: &mut S,
    route: &SummaryRouteExport,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &route.route)?;
    write_str(sink, &route.handler)?;
    write_opt(sink, route.opener.as_ref(), write_type)?;
    write_opt(sink, route.reply.as_ref(), write_type)?;
    write_opt(sink, route.error.as_ref(), write_type)?;
    write_u8(
        sink,
        match route.kind {
            SummaryRouteHandlerKind::Sync => 0,
            SummaryRouteHandlerKind::Async => 1,
            SummaryRouteHandlerKind::Cursor => 2,
            SummaryRouteHandlerKind::AsyncCursor => 3,
        },
    )?;
    write_bool(sink, route.failable)?;
    write_bool(sink, route.external)
}

fn write_alias<S: SemanticFrameSink>(
    sink: &mut S,
    alias: &SummaryAliasExport,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &alias.name)?;
    write_slice(sink, &alias.params, write_generic_param)?;
    write_type(sink, &alias.body)
}

fn write_generic_param<S: SemanticFrameSink>(
    sink: &mut S,
    param: &SummaryGenericParam,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &param.name)?;
    write_generic_param_kind(sink, param.kind)?;
    write_opt(sink, param.default.as_ref(), write_generic_param_default)?;
    write_opt(sink, param.domain.as_ref(), |s, domain| {
        write_slice(s, domain, |inner, member| write_str(inner, member))
    })?;
    write_bool(sink, param.domain_named)
}

fn write_generic_param_kind<S: SemanticFrameSink>(
    sink: &mut S,
    kind: GenericParamKind,
) -> Result<(), SemanticDigestError> {
    write_u8(
        sink,
        match kind {
            GenericParamKind::Type => 0,
            GenericParamKind::Size => 1,
            GenericParamKind::Policy => 2,
        },
    )
}

fn write_generic_param_default<S: SemanticFrameSink>(
    sink: &mut S,
    default: &SummaryGenericParamDefault,
) -> Result<(), SemanticDigestError> {
    match default {
        SummaryGenericParamDefault::Type(ty) => {
            write_u8(sink, 0)?;
            write_type(sink, ty)
        }
        SummaryGenericParamDefault::Size(size) => {
            write_u8(sink, 1)?;
            write_u64(sink, *size)
        }
        SummaryGenericParamDefault::Policy(member) => {
            write_u8(sink, 2)?;
            write_str(sink, member)
        }
    }
}

fn write_struct<S: SemanticFrameSink>(
    sink: &mut S,
    structure: &SummaryStructExport,
) -> Result<(), SemanticDigestError> {
    write_bool(sink, structure.is_json)?;
    write_slice(sink, &structure.implements, write_type)?;
    write_str(sink, &structure.name)?;
    write_slice(sink, &structure.params, write_generic_param)?;
    write_slice(sink, &structure.fields, write_struct_field)?;
    write_slice(sink, &structure.methods, write_method)?;
    write_opt(
        sink,
        structure.annotation_contract.as_ref(),
        write_annotation_contract,
    )
}

fn write_annotation_contract<S: SemanticFrameSink>(
    sink: &mut S,
    contract: &SummaryAnnotationContract,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &contract.target)?;
    write_slice(sink, &contract.fields, write_annotation_contract_field)?;
    write_opt(
        sink,
        contract.qualified_identity.as_ref(),
        write_qualified_identity,
    )
}

fn write_annotation_contract_field<S: SemanticFrameSink>(
    sink: &mut S,
    field: &SummaryAnnotationContractField,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &field.name)?;
    write_str(sink, &field.ty)?;
    write_bool(sink, field.optional)
}

fn write_qualified_identity<S: SemanticFrameSink>(
    sink: &mut S,
    id: &SummaryQualifiedIdentity,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &id.provider)?;
    write_opt_str(sink, id.package.as_deref())?;
    write_slice(sink, &id.module_path, |s, part| write_str(s, part))?;
    write_str(sink, &id.export_name)
}

fn write_struct_field<S: SemanticFrameSink>(
    sink: &mut S,
    field: &SummaryStructField,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &field.name)?;
    write_type(sink, &field.ty)?;
    write_bool(sink, field.optional)?;
    write_bool(sink, field.required)?;
    write_u8(
        sink,
        match field.default_state {
            SummaryFieldDefault::Absent => 0,
            SummaryFieldDefault::RequiresLiveProvider => 1,
        },
    )?;
    write_opt(sink, field.modifier.as_ref(), |s, modifier| {
        write_u8(
            s,
            match modifier {
                FieldModifier::Let => 0,
                FieldModifier::Mut => 1,
                FieldModifier::Const => 2,
            },
        )
    })?;
    write_member_visibility(sink, field.visibility)
}

fn write_member_visibility<S: SemanticFrameSink>(
    sink: &mut S,
    visibility: MemberVisibility,
) -> Result<(), SemanticDigestError> {
    write_u8(
        sink,
        match visibility {
            MemberVisibility::Public => 0,
            MemberVisibility::Internal => 1,
            MemberVisibility::Private => 2,
        },
    )
}

fn write_nominal<S: SemanticFrameSink>(
    sink: &mut S,
    nominal: &SummaryNominalExport,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &nominal.name)?;
    write_slice(sink, &nominal.params, write_generic_param)?;
    write_slice(sink, &nominal.methods, write_method)?;
    write_slice(sink, &nominal.variants, write_enum_variant)?;
    write_slice(sink, &nominal.shared_fields, write_struct_field)?;
    write_opt_str(sink, nominal.radix_contract.as_deref())
}

fn write_enum_variant<S: SemanticFrameSink>(
    sink: &mut S,
    variant: &SummaryEnumVariant,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &variant.name)?;
    write_slice(sink, &variant.fields, write_struct_field)
}

fn write_method<S: SemanticFrameSink>(
    sink: &mut S,
    method: &SummaryMethodExport,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &method.name)?;
    write_callable(sink, &method.callable)?;
    write_member_visibility(sink, method.visibility)?;
    write_slice(sink, &method.unavailable, write_unavailable)
}

fn write_callable<S: SemanticFrameSink>(
    sink: &mut S,
    callable: &SummaryCallable,
) -> Result<(), SemanticDigestError> {
    write_slice(sink, &callable.type_params, write_callable_param)?;
    write_slice(
        sink,
        &callable.tensor_edge_policy_requirements,
        write_tensor_edge_policy_req,
    )?;
    write_slice(sink, &callable.params, write_param)?;
    write_type(sink, &callable.ret)?;
    write_opt(sink, callable.err.as_deref(), write_type)?;
    write_bool(sink, callable.is_async)?;
    write_bool(sink, callable.is_generator)?;
    write_bool(sink, callable.is_capturing)?;
    write_bool(sink, callable.is_pure)?;
    write_bool(sink, callable.is_readonly)?;
    write_bool(sink, callable.is_static)?;
    write_presence(sink, &callable.mutates_receiver, |s, flag| {
        write_bool(s, *flag)
    })?;
    write_opt(
        sink,
        callable.eligibility.as_ref(),
        write_eligibility_contract,
    )?;
    write_opt(sink, callable.device.as_ref(), write_device_contract)
}

fn write_eligibility_contract<S: SemanticFrameSink>(
    sink: &mut S,
    contract: &SummaryEligibilityContract,
) -> Result<(), SemanticDigestError> {
    write_eligibility_proof(sink, contract.proof)?;
    write_body_channel(sink, &contract.body)
}

fn write_eligibility_proof<S: SemanticFrameSink>(
    sink: &mut S,
    proof: SummaryEligibilityProof,
) -> Result<(), SemanticDigestError> {
    write_u8(
        sink,
        match proof {
            SummaryEligibilityProof::ScalarF32V1 => 0,
            SummaryEligibilityProof::PureStaticV1 => 1,
        },
    )
}

fn write_device_contract<S: SemanticFrameSink>(
    sink: &mut S,
    contract: &SummaryDeviceContract,
) -> Result<(), SemanticDigestError> {
    write_u8(
        sink,
        match contract.role {
            SummaryDeviceRole::Kernel => 0,
        },
    )?;
    write_u8(
        sink,
        match contract.visibility {
            SummaryDeviceVisibility::Public => 0,
            SummaryDeviceVisibility::Private => 1,
        },
    )?;
    write_body_channel(sink, &contract.body)
}

fn write_body_channel<S: SemanticFrameSink>(
    sink: &mut S,
    channel: &SummaryBodyChannel,
) -> Result<(), SemanticDigestError> {
    match channel {
        SummaryBodyChannel::Source => write_u8(sink, 0),
        SummaryBodyChannel::Canonical {
            device_mode,
            body_hash,
            byte_len,
        } => {
            write_u8(sink, 1)?;
            write_u8(
                sink,
                match device_mode {
                    DeviceMode::Explicit => 0,
                    DeviceMode::Eligible => 1,
                },
            )?;
            write_str(sink, body_hash)?;
            write_u64(sink, *byte_len)
        }
        SummaryBodyChannel::Missing => write_u8(sink, 2),
    }
}

fn write_tensor_edge_policy_req<S: SemanticFrameSink>(
    sink: &mut S,
    req: &SummaryTensorEdgePolicyRequirement,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &req.policy_param)?;
    write_type(sink, &req.element_type)?;
    write_usize(sink, req.rank)
}

fn write_callable_param<S: SemanticFrameSink>(
    sink: &mut S,
    param: &SummaryCallableParam,
) -> Result<(), SemanticDigestError> {
    write_str(sink, &param.name)?;
    write_generic_param_kind(sink, param.kind)?;
    write_type_param_constraint(sink, &param.constraint)?;
    write_opt(sink, param.default.as_ref(), write_generic_param_default)?;
    write_opt(sink, param.domain.as_ref(), |s, domain| {
        write_slice(s, domain, |inner, member| write_str(inner, member))
    })?;
    write_bool(sink, param.domain_named)
}

fn write_type_param_constraint<S: SemanticFrameSink>(
    sink: &mut S,
    constraint: &SummaryTypeParamConstraint,
) -> Result<(), SemanticDigestError> {
    match constraint {
        SummaryTypeParamConstraint::Any => write_u8(sink, 0),
        SummaryTypeParamConstraint::OneOf { options } => {
            write_u8(sink, 1)?;
            write_slice(sink, options, write_type)
        }
        SummaryTypeParamConstraint::Implements { bounds } => {
            write_u8(sink, 2)?;
            write_slice(sink, bounds, write_type)
        }
        SummaryTypeParamConstraint::Float => write_u8(sink, 3),
        SummaryTypeParamConstraint::Signed => write_u8(sink, 4),
        SummaryTypeParamConstraint::Unsigned => write_u8(sink, 5),
        SummaryTypeParamConstraint::Bits => write_u8(sink, 6),
        SummaryTypeParamConstraint::Word => write_u8(sink, 7),
        SummaryTypeParamConstraint::Page => write_u8(sink, 8),
        SummaryTypeParamConstraint::Decimal => write_u8(sink, 9),
    }
}

fn write_param<S: SemanticFrameSink>(
    sink: &mut S,
    param: &SummaryParam,
) -> Result<(), SemanticDigestError> {
    write_type(sink, &param.ty)?;
    write_u8(
        sink,
        match param.mode {
            SemanticParamMode::Owned => 0,
            SemanticParamMode::Ref => 1,
            SemanticParamMode::MutRef => 2,
            SemanticParamMode::Move => 3,
        },
    )?;
    write_bool(sink, param.optional)?;
    write_bool(sink, param.sponte)?;
    write_bool(sink, param.axis)?;
    write_bool(sink, param.has_default)
}

fn write_orphan_metadata<S: SemanticFrameSink>(
    sink: &mut S,
    orphans: &SummaryOrphanMetadata,
) -> Result<(), SemanticDigestError> {
    write_map(sink, &orphans.unavailable, |s, gates| {
        write_slice(s, gates, write_unavailable)
    })?;
    write_map(sink, &orphans.assoc_size_requirements, |s, reqs| {
        write_slice(s, reqs, |inner, name| write_str(inner, name))
    })?;
    write_map(sink, &orphans.assoc_size_supplies, |s, rows| {
        write_slice(s, rows, write_assoc_size_supply_row)
    })?;
    write_map(sink, &orphans.field_walk_templates, |s, state| {
        write_field_walk_template_state(s, *state)
    })?;
    write_map(sink, &orphans.comparable_type_params, write_bool_slice)?;
    write_map(sink, &orphans.function_param_names, |s, names| {
        write_slice(s, names, |inner, name| write_str(inner, name))
    })?;
    write_map(sink, &orphans.unbound_size_params, |s, rows| {
        write_slice(s, rows, write_unbound_size_param)
    })?;
    write_map(sink, &orphans.word_policy_params, |s, rows| {
        write_slice(s, rows, write_word_policy_param)
    })?;
    write_map(sink, &orphans.shader_contract_roles, |s, role| {
        write_str(s, role)
    })?;
    write_map(sink, &orphans.deprecated, write_deprecation)
}

fn write_index<S: SemanticFrameSink>(
    sink: &mut S,
    index: &SummaryIndex,
) -> Result<(), SemanticDigestError> {
    match index {
        SummaryIndex::Literal { value } => {
            write_u8(sink, 0)?;
            write_u64(sink, *value)
        }
        SummaryIndex::Param { name } => {
            write_u8(sink, 1)?;
            write_str(sink, name)
        }
        SummaryIndex::LengthRange {
            min,
            max,
            inclusive,
        } => {
            write_u8(sink, 2)?;
            write_u64(sink, *min)?;
            write_opt(sink, max.as_ref(), |s, upper| write_u64(s, *upper))?;
            write_bool(sink, *inclusive)
        }
        SummaryIndex::Affine { base, offset } => {
            write_u8(sink, 3)?;
            write_index(sink, base)?;
            write_i128(sink, *offset)
        }
        SummaryIndex::Divide { numerator, divisor } => {
            write_u8(sink, 4)?;
            write_index(sink, numerator)?;
            write_u64(sink, *divisor)
        }
        SummaryIndex::Scale { base, factor } => {
            write_u8(sink, 5)?;
            write_index(sink, base)?;
            write_u64(sink, *factor)
        }
        SummaryIndex::Add { lhs, rhs } => {
            write_u8(sink, 12)?;
            write_index(sink, lhs)?;
            write_index(sink, rhs)
        }
        SummaryIndex::Subtract { lhs, rhs } => {
            write_u8(sink, 13)?;
            write_index(sink, lhs)?;
            write_index(sink, rhs)
        }
        SummaryIndex::Tuple { dims } => {
            write_u8(sink, 6)?;
            write_slice(sink, dims, write_index)
        }
        SummaryIndex::RuntimeTensorParameterAxis { parameter, axis } => {
            write_u8(sink, 7)?;
            write_u32(sink, *parameter)?;
            write_u32(sink, *axis)
        }
        SummaryIndex::RuntimeTensorParameterFieldAxis {
            parameter,
            fields,
            axis,
        } => {
            write_u8(sink, 8)?;
            write_u32(sink, *parameter)?;
            write_slice(sink, fields, |s, field| write_str(s, field))?;
            write_u32(sink, *axis)
        }
        SummaryIndex::RuntimeListElementParameterAxis { parameter, axis } => {
            write_u8(sink, 9)?;
            write_u32(sink, *parameter)?;
            write_u32(sink, *axis)
        }
        SummaryIndex::RuntimeScalarParameter { parameter } => {
            write_u8(sink, 10)?;
            write_u32(sink, *parameter)
        }
        SummaryIndex::Unspecified => write_u8(sink, 11),
    }
}

fn write_type<S: SemanticFrameSink>(
    sink: &mut S,
    ty: &SummaryType,
) -> Result<(), SemanticDigestError> {
    match ty {
        SummaryType::Primitive { value } => {
            write_u8(sink, 0)?;
            write_primitive(sink, *value)
        }
        SummaryType::TensorEdgePolicy { value } => {
            write_u8(sink, 1)?;
            write_u8(
                sink,
                match value {
                    BuiltinTensorEdgePolicy::Clamp => 0,
                    BuiltinTensorEdgePolicy::Reflect => 1,
                    BuiltinTensorEdgePolicy::Wrap => 2,
                },
            )
        }
        SummaryType::Array { element } => {
            write_u8(sink, 2)?;
            write_type(sink, element)
        }
        SummaryType::BoundedArray { element, capacity } => {
            write_u8(sink, 3)?;
            write_type(sink, element)?;
            write_index(sink, capacity)
        }
        SummaryType::RangedArray { element, min, max } => {
            write_u8(sink, 4)?;
            write_type(sink, element)?;
            write_u64(sink, *min)?;
            write_opt(sink, max.as_ref(), |s, upper| write_u64(s, *upper))
        }
        SummaryType::Queue { element } => {
            write_u8(sink, 5)?;
            write_type(sink, element)
        }
        SummaryType::BoundedQueue { element, capacity } => {
            write_u8(sink, 6)?;
            write_type(sink, element)?;
            write_index(sink, capacity)
        }
        SummaryType::Stack { element } => {
            write_u8(sink, 7)?;
            write_type(sink, element)
        }
        SummaryType::BoundedStack { element, capacity } => {
            write_u8(sink, 8)?;
            write_type(sink, element)?;
            write_index(sink, capacity)
        }
        SummaryType::Map { key, value } => {
            write_u8(sink, 9)?;
            write_type(sink, key)?;
            write_type(sink, value)
        }
        SummaryType::Ledger { key, value } => {
            write_u8(sink, 10)?;
            write_type(sink, key)?;
            write_type(sink, value)
        }
        SummaryType::Record { fields } => {
            write_u8(sink, 11)?;
            write_map(sink, fields, write_type)
        }
        SummaryType::Set { element } => {
            write_u8(sink, 12)?;
            write_type(sink, element)
        }
        SummaryType::Promise { inner } => {
            write_u8(sink, 13)?;
            write_type(sink, inner)
        }
        SummaryType::PromiseFailable { success, alternate } => {
            write_u8(sink, 14)?;
            write_type(sink, success)?;
            write_type(sink, alternate)
        }
        SummaryType::Cursor { item } => {
            write_u8(sink, 15)?;
            write_type(sink, item)
        }
        SummaryType::AsyncCursor { item, alternate } => {
            write_u8(sink, 16)?;
            write_type(sink, item)?;
            write_type(sink, alternate)
        }
        SummaryType::Tensor { element, shape } => {
            write_u8(sink, 17)?;
            write_type(sink, element)?;
            write_index(sink, shape)
        }
        SummaryType::Vector { element, width } => {
            write_u8(sink, 18)?;
            write_type(sink, element)?;
            write_index(sink, width)
        }
        SummaryType::Matrix { element, shape } => {
            write_u8(sink, 19)?;
            write_type(sink, element)?;
            write_index(sink, shape)
        }
        SummaryType::Sparse { element, shape } => {
            write_u8(sink, 20)?;
            write_type(sink, element)?;
            write_index(sink, shape)
        }
        SummaryType::Atomic { element } => {
            write_u8(sink, 21)?;
            write_type(sink, element)
        }
        SummaryType::Complex { element } => {
            write_u8(sink, 22)?;
            write_type(sink, element)
        }
        SummaryType::Interval { bound } => {
            write_u8(sink, 23)?;
            write_type(sink, bound)
        }
        SummaryType::SizedNumeric { primitive, width } => {
            write_u8(sink, 24)?;
            write_primitive(sink, *primitive)?;
            write_numeric_width(sink, *width)
        }
        SummaryType::Bits { width } => {
            write_u8(sink, 25)?;
            write_bits_width(sink, *width)
        }
        SummaryType::Pages { count } => {
            write_u8(sink, 26)?;
            write_index(sink, count)
        }
        SummaryType::ModularWord { width } => {
            write_u8(sink, 27)?;
            write_numeric_width(sink, *width)
        }
        SummaryType::SaturatingWord { width } => {
            write_u8(sink, 28)?;
            write_numeric_width(sink, *width)
        }
        SummaryType::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => {
            write_u8(sink, 29)?;
            write_u8(
                sink,
                match policy {
                    IntPolicy::Trapping => 0,
                    IntPolicy::Wrapping => 1,
                    IntPolicy::Saturating => 2,
                },
            )?;
            write_numeric_width(sink, *width)?;
            write_i128(sink, *lo)?;
            write_i128(sink, *hi)
        }
        SummaryType::PolicyFloat { policy, width } => {
            write_u8(sink, 30)?;
            write_u8(
                sink,
                match policy {
                    FloatPolicy::Trapping => 0,
                    FloatPolicy::Saturating => 1,
                },
            )?;
            write_numeric_width(sink, *width)
        }
        SummaryType::SizedInstant { precision } => {
            write_u8(sink, 31)?;
            write_u8(
                sink,
                match precision {
                    InstansPrecision::Millis => 0,
                    InstansPrecision::Micros => 1,
                    InstansPrecision::Nanos => 2,
                },
            )
        }
        SummaryType::Option { inner } => {
            write_u8(sink, 32)?;
            write_type(sink, inner)
        }
        SummaryType::Ref { mutability, inner } => {
            write_u8(sink, 33)?;
            write_u8(
                sink,
                match mutability {
                    SemanticMutability::Immutable => 0,
                    SemanticMutability::Mutable => 1,
                    SemanticMutability::Own => 2,
                    SemanticMutability::Copy => 3,
                },
            )?;
            write_type(sink, inner)
        }
        SummaryType::Func { callable } => {
            write_u8(sink, 34)?;
            write_callable(sink, callable)
        }
        SummaryType::Param { name } => {
            write_u8(sink, 35)?;
            write_str(sink, name)
        }
        SummaryType::Applied { base, args } => {
            write_u8(sink, 36)?;
            write_type(sink, base)?;
            write_slice(sink, args, write_applied_arg)
        }
        SummaryType::Union { members } => {
            write_u8(sink, 37)?;
            write_slice(sink, members, write_type)
        }
        SummaryType::Intersection { members } => {
            write_u8(sink, 38)?;
            write_slice(sink, members, write_type)
        }
        SummaryType::Tuple { elements } => {
            write_u8(sink, 39)?;
            write_slice(sink, elements, write_type)
        }
        SummaryType::BuiltinNominal { builtin } => {
            write_u8(sink, 40)?;
            write_u8(
                sink,
                match builtin {
                    SummaryBuiltinNominal::Conversation => 0,
                    SummaryBuiltinNominal::Vault => 1,
                    SummaryBuiltinNominal::Mine => 2,
                    SummaryBuiltinNominal::Yours => 3,
                    SummaryBuiltinNominal::Status => 4,
                },
            )
        }
        SummaryType::Nominal { nominal } => {
            write_u8(sink, 41)?;
            write_nominal_type(sink, nominal)
        }
        SummaryType::Heap {
            element,
            capacity,
            direction,
        } => {
            write_u8(sink, 42)?;
            write_type(sink, element)?;
            write_opt(sink, capacity.as_ref(), write_index)?;
            write_u8(
                sink,
                match direction {
                    HeapDirection::Ascending => 0,
                    HeapDirection::Descending => 1,
                },
            )
        }
        SummaryType::Point { space } => {
            write_u8(sink, 43)?;
            write_space_ref(sink, space)
        }
        SummaryType::Field {
            domain,
            element,
            layout,
        } => {
            write_u8(sink, 44)?;
            write_space_ref(sink, domain)?;
            write_type(sink, element)?;
            write_u8(
                sink,
                match layout {
                    radix_types::FieldLayout::Compact => 0,
                    radix_types::FieldLayout::Masked => 1,
                },
            )
        }
    }
}

fn write_space_ref<S: SemanticFrameSink>(
    sink: &mut S,
    space: &super::declaration_summary::SummarySpaceRef,
) -> Result<(), SemanticDigestError> {
    match space {
        super::declaration_summary::SummarySpaceRef::Named { nominal } => {
            write_u8(sink, 0)?;
            write_nominal_type(sink, nominal)
        }
        super::declaration_summary::SummarySpaceRef::Specialize { base, args } => {
            write_u8(sink, 1)?;
            write_space_ref(sink, base)?;
            write_slice(sink, args, write_applied_arg)
        }
        super::declaration_summary::SummarySpaceRef::Refine {
            base,
            span,
            predicate,
        } => {
            write_u8(sink, 2)?;
            write_space_ref(sink, base)?;
            write_u32(sink, span.0)?;
            write_u32(sink, span.1)?;
            write_opt(sink, predicate.as_deref(), write_space_predicate_expr)
        }
        super::declaration_summary::SummarySpaceRef::Mapping { domain, codomain } => {
            write_u8(sink, 4)?;
            write_space_ref(sink, domain)?;
            write_space_ref(sink, codomain)
        }
        super::declaration_summary::SummarySpaceRef::Relation { left, right } => {
            write_u8(sink, 5)?;
            write_space_ref(sink, left)?;
            write_space_ref(sink, right)
        }
        super::declaration_summary::SummarySpaceRef::Param { index } => {
            write_u8(sink, 6)?;
            write_u32(sink, *index)
        }
        super::declaration_summary::SummarySpaceRef::Binder {
            op, domain, body, ..
        } => {
            write_u8(sink, 7)?;
            write_u8(
                sink,
                match op {
                    radix_module::syntax::SpaceBinderOp::Sum => 0,
                    radix_module::syntax::SpaceBinderOp::Product => 1,
                },
            )?;
            write_space_ref(sink, domain)?;
            write_space_ref(sink, body)
        }
        super::declaration_summary::SummarySpaceRef::BinderVar { depth } => {
            write_u8(sink, 8)?;
            write_u32(sink, *depth)
        }
        super::declaration_summary::SummarySpaceRef::Binary { left, op, right } => {
            write_u8(sink, 3)?;
            write_space_ref(sink, left)?;
            write_u8(
                sink,
                match op {
                    radix_module::syntax::SpaceBinOp::Product => 0,
                    radix_module::syntax::SpaceBinOp::Intersection => 1,
                    radix_module::syntax::SpaceBinOp::Union => 2,
                    radix_module::syntax::SpaceBinOp::Difference => 3,
                },
            )?;
            write_space_ref(sink, right)
        }
    }
}

fn write_applied_arg<S: SemanticFrameSink>(
    sink: &mut S,
    arg: &SummaryAppliedArg,
) -> Result<(), SemanticDigestError> {
    match arg {
        SummaryAppliedArg::Type(ty) => {
            write_u8(sink, 0)?;
            write_type(sink, ty)
        }
        SummaryAppliedArg::Size(index) => {
            write_u8(sink, 1)?;
            write_index(sink, index)
        }
        SummaryAppliedArg::Via(policy) => {
            write_u8(sink, 2)?;
            match policy {
                SummaryPolicyArg::Policy(name) => {
                    write_u8(sink, 0)?;
                    write_str(sink, name)
                }
                SummaryPolicyArg::Param(name) => {
                    write_u8(sink, 1)?;
                    write_str(sink, name)
                }
            }
        }
    }
}

fn write_nominal_type<S: SemanticFrameSink>(
    sink: &mut S,
    nominal: &SummaryNominalType,
) -> Result<(), SemanticDigestError> {
    write_u8(
        sink,
        match nominal.kind {
            SummaryNominalKind::Struct => 0,
            SummaryNominalKind::Enum => 1,
            SummaryNominalKind::Interface => 2,
            SummaryNominalKind::Space => 3,
        },
    )?;
    write_str(sink, &nominal.name)?;
    write_opt(sink, nominal.identity.as_ref(), write_interface_identity)?;
    write_bool(sink, nominal.kind_guessed)
}

fn write_primitive<S: SemanticFrameSink>(
    sink: &mut S,
    primitive: Primitive,
) -> Result<(), SemanticDigestError> {
    write_u8(
        sink,
        match primitive {
            Primitive::Ascii => 0,
            Primitive::String => 1,
            Primitive::Int => 2,
            Primitive::Float => 3,
            Primitive::Bool => 4,
            Primitive::None => 5,
            Primitive::Void => 6,
            Primitive::Never => 7,
            Primitive::Unknown => 8,
            Primitive::Bytes => 9,
            Primitive::Regex => 10,
            Primitive::Match => 11,
            Primitive::Json => 12,
            Primitive::Value => 13,
            Primitive::Instant => 14,
            Primitive::Signed => 15,
            Primitive::Unsigned => 16,
            Primitive::Decimal => 17,
        },
    )
}

fn write_numeric_width<S: SemanticFrameSink>(
    sink: &mut S,
    width: NumericWidth,
) -> Result<(), SemanticDigestError> {
    match width {
        NumericWidth::I8 => write_u8(sink, 0),
        NumericWidth::I16 => write_u8(sink, 1),
        NumericWidth::I32 => write_u8(sink, 2),
        NumericWidth::I64 => write_u8(sink, 3),
        NumericWidth::SignedBits(bits) => {
            write_u8(sink, 4)?;
            write_u16(sink, bits)
        }
        NumericWidth::U8 => write_u8(sink, 5),
        NumericWidth::U16 => write_u8(sink, 6),
        NumericWidth::U32 => write_u8(sink, 7),
        NumericWidth::U64 => write_u8(sink, 8),
        NumericWidth::UnsignedBits(bits) => {
            write_u8(sink, 9)?;
            write_u16(sink, bits)
        }
        NumericWidth::F16 => write_u8(sink, 10),
        NumericWidth::BF16 => write_u8(sink, 11),
        NumericWidth::F32 => write_u8(sink, 12),
        NumericWidth::F64 => write_u8(sink, 13),
        NumericWidth::D64 => write_u8(sink, 14),
        NumericWidth::Inf => write_u8(sink, 15),
        NumericWidth::FloatBits(format) => {
            write_u8(sink, 16)?;
            write_bool(sink, format.is_signed())?;
            write_u8(sink, format.exp_bits())?;
            write_u8(sink, format.mant_bits())
        }
        NumericWidth::DecimalBits(format) => {
            write_u8(sink, 17)?;
            write_u8(sink, format.bits())?;
            write_u8(sink, format.scale())
        }
    }
}

fn write_bits_width<S: SemanticFrameSink>(
    sink: &mut S,
    width: BitsWidth,
) -> Result<(), SemanticDigestError> {
    match width {
        BitsWidth::B8 => write_u8(sink, 0),
        BitsWidth::B16 => write_u8(sink, 1),
        BitsWidth::B32 => write_u8(sink, 2),
        BitsWidth::B64 => write_u8(sink, 3),
        BitsWidth::Width(bits) => {
            write_u8(sink, 4)?;
            write_u16(sink, bits)
        }
    }
}

/// JSON-friendly sorted-entry serde adapter for `BTreeMap`s with structured keys.
mod sorted_map_entries {
    use super::*;

    pub fn serialize<S, K, V>(map: &BTreeMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        K: Serialize,
        V: Serialize,
    {
        let mut seq = serializer.serialize_seq(Some(map.len()))?;
        for (key, value) in map {
            seq.serialize_element(&(key, value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D, K, V>(deserializer: D) -> Result<BTreeMap<K, V>, D::Error>
    where
        D: Deserializer<'de>,
        K: Ord + Deserialize<'de>,
        V: Deserialize<'de>,
    {
        struct MapEntriesVisitor<K, V>(PhantomData<(K, V)>);

        impl<'de, K, V> Visitor<'de> for MapEntriesVisitor<K, V>
        where
            K: Ord + Deserialize<'de>,
            V: Deserialize<'de>,
        {
            type Value = BTreeMap<K, V>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a sequence of [key, value] provenance entries")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut map = BTreeMap::new();
                while let Some((key, value)) = seq.next_element::<(K, V)>()? {
                    map.insert(key, value);
                }
                Ok(map)
            }
        }

        deserializer.deserialize_seq(MapEntriesVisitor(PhantomData))
    }
}

#[cfg(test)]
#[path = "semantic_digest_test.rs"]
mod semantic_digest_test;
