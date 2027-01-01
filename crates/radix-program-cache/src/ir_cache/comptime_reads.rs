//! Linked compile-time read tracking and folded-interface republication gating (G1, #345).
//!
//! When a module evaluates deferred `praefixum` / `comptime` initializers against linked local
//! providers (or their evaluated shadows under `Target::HirFhir`), the caller depends on the
//! **bodies**, transitive helpers, constant values, and embedded inputs (`insere`) actually read
//! during evaluation — even when every provider's exported signature stays identical.
//!
//! This module records those exact reads without modifying `.fab` text format, document signing,
//! or canonical HIR semantics:
//!
//! - [`ComptimeReadManifest`] binds a module's pre-evaluation transitive read closure
//!   ([`ComptimeBodyRead`], [`ComptimeEmbeddedInput`]), explicit authored-vs-shadow flag
//!   (`is_evaluated_shadow`), fail-closed [`ComptimeReadValidity`], and the post-fold republished
//!   exported constant values and semantic digest.
//! - [`ComptimeReadCapture`] snapshots transitive reads **before** `evaluate_deferred_module`
//!   replaces `HirExpressionKind::Comptime` nodes with literals, and finalizes the manifest
//!   **after** `file_interface` is republished from the evaluated analysis.
//! - [`evaluate_comptime_reuse`] decides whether a module with a baseline manifest is
//!   [`ComptimeReuseVerdict::Unchanged`], [`ComptimeReuseVerdict::MustReevaluate`], or must fall
//!   back to [`ComptimeReuseVerdict::ClosureInvalidation`] (cold path).
//! - [`decide_downstream_after_republish`] decides whether downstream consumers (such as `C` in
//!   `A -> B -> C`) may skip after `B` re-evaluates and republishes: ONLY proven-equal, complete
//!   folded facts permit [`DownstreamFoldVerdict::SkipPermitted`]; every change or gap returns
//!   [`DownstreamFoldVerdict::MustInvalidate`].
//!
//! All collections use deterministic `BTreeMap` / `BTreeSet` ordering and fail closed on any
//! missing, unreadable, malformed, or untracked input.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::Path;

use radix_module::driver::AnalyzedModule;
use radix_module::file_interface::FileInterface;
use radix_module::hir::{
    DefId, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction,
    HirItemKind, HirLiteral, HirModule, HirObjectKey, HirParam, HirPattern, HirPatternFamily,
    HirPolicyPattern, HirReductionOp, HirSortDirection, HirStatement, HirStatementKind,
};
use radix_module::lexer::Interner;
use radix_module::semantic::passes::comptime::{
    ImportedReference, ImportedReferenceKind, evaluation_order, imported_references,
    reached_functions,
};
use radix_module::semantic::{Resolver, TypeTable};
use radix_module::syntax::JsonValue;
use radix_semantic::file_interface::{
    InterfaceLibraryIdentity, snapshot_interface_type_with_identity,
};
use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp, ShapedFamily};
use radix_types::{IndexExpr, IndexId, TypeId};
use serde::{Deserialize, Serialize};

use super::declaration_summary::{
    DeclarationSummary, MetadataPresence, SummaryConstValue, SummaryEligibility, SummaryExportKind,
    canonical_interface_identity_for_module,
};
use super::semantic_digest::{DigestFreshness, SemanticInterfaceDigest, compute_semantic_digest};
use super::{
    LogicalModuleId, PackageInstanceId, Sha256Hex, StoreContractError, hash_len_prefixed_str,
    normalize_source_path, validate_non_empty_field,
};
use crate::analyze::{AnalyzedProgramNode, ModuleGraph, ModuleId};

/// Schema version of [`ComptimeReadManifest`].
pub const COMPTIME_READS_SCHEMA_VERSION: u32 = 1;

const COMPTIME_READS_MANIFEST_DOMAIN_V1: &[u8] = b"faber.ir-cache.comptime-reads.manifest.v1\0";
const COMPTIME_BODY_DOMAIN_V1: &[u8] = b"faber.ir-cache.comptime-reads.body.v1\0";
const COMPTIME_CONST_DOMAIN_V1: &[u8] = b"faber.ir-cache.comptime-reads.const.v1\0";

/// Category of cross-module dependency read by a linked compile-time initializer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComptimeReadKind {
    /// Top-level function body evaluated (directly or as a transitive helper).
    FunctionBody,
    /// Struct / genus method body evaluated (`Owner.method`).
    MethodBody,
    /// Cross-module exported constant value read during evaluation.
    ConstantValue,
}

impl ComptimeReadKind {
    /// Canonical lowercase label for framing and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FunctionBody => "function_body",
            Self::MethodBody => "method_body",
            Self::ConstantValue => "constant_value",
        }
    }
}

/// One tracked body or constant value read performed during linked compile-time evaluation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComptimeBodyRead {
    /// Defining logical module of the read symbol (local or external).
    pub provider: LogicalModuleId,
    /// Canonical symbol name inside `provider` (`func`, `Owner.method`, or `CONST`).
    pub symbol: String,
    /// Category of read (`function_body`, `method_body`, or `constant_value`).
    pub kind: ComptimeReadKind,
    /// Span-free, domain-separated SHA-256 over the read body (or folded constant value).
    pub content_digest: Sha256Hex,
    /// Optional SHA-256 of the defining module's raw source bytes on disk when observed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_digest: Option<Sha256Hex>,
}

impl ComptimeBodyRead {
    /// Validate identity, symbol, and digest fields.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field is empty, unnormalized, or malformed.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        self.provider
            .validate("comptime_reads.body_read.provider")?;
        validate_non_empty_field("comptime_reads.body_read.symbol", &self.symbol)?;
        self.content_digest
            .validate("comptime_reads.body_read.content_digest")?;
        if let Some(src) = &self.source_digest {
            src.validate("comptime_reads.body_read.source_digest")?;
        }
        Ok(())
    }
}

/// One embedded build-time input (`insere`) observed by the evaluating module or a read provider.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComptimeEmbeddedInput {
    /// Normalized forward-slash path of the embedded input.
    pub path: String,
    /// SHA-256 digest of the embedded input bytes at capture time.
    pub sha256: Sha256Hex,
}

impl ComptimeEmbeddedInput {
    /// Validate path normalization and digest formatting.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if `path` or `sha256` fails validation.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        validate_non_empty_field("comptime_reads.embedded_input.path", &self.path)?;
        self.sha256
            .validate("comptime_reads.embedded_input.sha256")?;
        Ok(())
    }
}

/// Typed fail-closed reason why a compile-time read closure could not be completely tracked.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ComptimeUnknownReadReason {
    /// A referenced provider module node was absent from the evaluation closure.
    MissingProviderNode {
        /// Module label or path.
        module: String,
    },
    /// An import namespace binding did not resolve to a graph edge.
    MissingImportBinding {
        /// Referring module label.
        from_module: String,
        /// Unresolved namespace binding spelling.
        binding: String,
    },
    /// A referenced member did not resolve in the target provider module.
    UnresolvedMember {
        /// Referring module label.
        from_module: String,
        /// Target provider label.
        provider: String,
        /// Member spelling.
        member: String,
    },
    /// A resolved function or method lacked an executable HIR body.
    MissingFunctionBody {
        /// Provider module label.
        provider: String,
        /// Symbol spelling.
        symbol: String,
    },
    /// A method call's nominal receiver could not be anchored to a local provider module.
    MissingMethodReceiverHome {
        /// Referring module label.
        from_module: String,
        /// Receiver struct spelling.
        receiver: String,
        /// Method spelling.
        member: String,
    },
    /// A referenced library module body was unavailable for transitive read inspection.
    LibraryBodyUnavailable {
        /// Provider/binding label.
        provider: String,
        /// Referenced member name.
        member: String,
    },
    /// An embedded input (`insere`) file could not be read or hashed.
    UnreadableEmbeddedInput {
        /// Path label that failed to read.
        path: String,
    },
    /// An exported constant lacked a folded portable value at read or republication time.
    UnfoldedExportedConst {
        /// Module label owning the constant.
        module: String,
        /// Constant export name.
        name: String,
    },
    /// A dynamic or otherwise untracked read prevented sound closure verification.
    DynamicOrUntrackedRead {
        /// Module label performing the read.
        module: String,
        /// Human-readable description.
        detail: String,
    },
    /// No baseline read manifest existed for the module.
    MissingBaselineManifest {
        /// Module label lacking a baseline manifest.
        module: String,
    },
    /// The persisted manifest failed integrity or schema verification.
    InvalidManifest {
        /// Human-readable validation or digest mismatch detail.
        detail: String,
    },
    /// The module did not record its evaluated shadow facts when required.
    EvaluationShadowMissing {
        /// Module label missing its shadow facts.
        module: String,
    },
}

impl fmt::Display for ComptimeUnknownReadReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingProviderNode { module } => {
                write!(f, "missing provider node `{module}`")
            }
            Self::MissingImportBinding {
                from_module,
                binding,
            } => write!(
                f,
                "unresolved import binding `{binding}` in `{from_module}`"
            ),
            Self::UnresolvedMember {
                from_module,
                provider,
                member,
            } => write!(
                f,
                "unresolved member `{provider}.{member}` read from `{from_module}`"
            ),
            Self::MissingFunctionBody { provider, symbol } => {
                write!(f, "missing body for `{provider}.{symbol}`")
            }
            Self::MissingMethodReceiverHome {
                from_module,
                receiver,
                member,
            } => write!(
                f,
                "unresolved receiver home for `{receiver}.{member}` in `{from_module}`"
            ),
            Self::LibraryBodyUnavailable { provider, member } => {
                write!(f, "unavailable library body for `{provider}.{member}`")
            }
            Self::UnreadableEmbeddedInput { path } => {
                write!(f, "unreadable embedded input `{path}`")
            }
            Self::UnfoldedExportedConst { module, name } => {
                write!(f, "unfolded exported constant `{module}.{name}`")
            }
            Self::DynamicOrUntrackedRead { module, detail } => {
                write!(f, "untracked read in `{module}`: {detail}")
            }
            Self::MissingBaselineManifest { module } => {
                write!(f, "missing baseline comptime read manifest for `{module}`")
            }
            Self::InvalidManifest { detail } => {
                write!(f, "invalid comptime read manifest: {detail}")
            }
            Self::EvaluationShadowMissing { module } => {
                write!(f, "missing evaluated shadow facts for `{module}`")
            }
        }
    }
}

/// Completeness verdict over all transitive reads recorded in a [`ComptimeReadManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ComptimeReadValidity {
    /// Every transitive body read, constant read, and embedded input is tracked with digests.
    Complete,
    /// One or more reads could not be tracked; consumers MUST fail closed (closure invalidation).
    Incomplete {
        /// Sorted, deduplicated reasons explaining the gap.
        reasons: Vec<ComptimeUnknownReadReason>,
    },
}

impl ComptimeReadValidity {
    /// Returns `true` only when every read in the transitive closure is completely tracked.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self, Self::Complete)
    }

    /// Borrow all incompleteness reasons, or an empty slice when complete.
    #[must_use]
    pub fn reasons(&self) -> &[ComptimeUnknownReadReason] {
        match self {
            Self::Complete => &[],
            Self::Incomplete { reasons } => reasons,
        }
    }
}

/// Reason why a module carrying tracked compile-time reads must re-evaluate.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ComptimeReevaluateReason {
    /// The module's own raw source bytes changed.
    OwnSourceChanged,
    /// A tracked provider function body, method body, or constant value changed.
    BodyReadChanged {
        /// Defining provider module.
        provider: LogicalModuleId,
        /// Symbol whose body or constant value changed.
        symbol: String,
        /// Read category.
        read_kind: ComptimeReadKind,
    },
    /// A tracked embedded input (`insere`) changed content bytes.
    EmbeddedInputChanged {
        /// Normalized path of the modified embedded input.
        path: String,
    },
    /// The set of tracked reads or embedded inputs changed relative to baseline.
    ReadSetChanged,
}

/// Reuse verdict for a module with linked compile-time reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ComptimeReuseVerdict {
    /// Every tracked read and embedded input matches baseline; re-evaluation may be skipped.
    Unchanged,
    /// At least one tracked input changed; re-evaluate this module and republish its folded
    /// interface values before deciding whether downstream consumers may skip.
    MustReevaluate {
        /// Sorted, deduplicated reasons requiring re-evaluation.
        reasons: Vec<ComptimeReevaluateReason>,
    },
    /// Evidence is missing, corrupted, or contains unknown/untracked reads; fall back to
    /// conservative closure invalidation (cold path).
    ClosureInvalidation {
        /// Sorted, deduplicated fail-closed reasons.
        reasons: Vec<ComptimeUnknownReadReason>,
    },
}

/// Specific reason why a downstream consumer (e.g. `C` in `A -> B -> C`) cannot skip after `B`
/// republished its folded facts.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DownstreamInvalidationReason {
    /// Baseline or republished manifest failed validation or digest verification.
    InvalidManifest {
        /// Validation failure detail.
        detail: String,
    },
    /// Baseline or republished manifest was incomplete (unknown/untracked reads).
    IncompleteReads {
        /// Fail-closed reasons reported on the manifest.
        reasons: Vec<ComptimeUnknownReadReason>,
    },
    /// Republished semantic digest could not be proven for either baseline or current fold.
    UnprovableRepublishedDigest,
    /// The set of folded exported constant names changed.
    FoldedExportSetChanged,
    /// One exported constant's folded value changed or became unavailable.
    FoldedValueChanged {
        /// Exported constant name whose value differed.
        export_name: String,
    },
    /// The republished semantic interface digest differed even though folded const entries matched
    /// (for example a type or non-const export changed).
    RepublishedInterfaceDigestChanged,
}

/// Decision for downstream consumers after an upstream compile-time module re-evaluates and
/// republishes its folded interface facts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum DownstreamFoldVerdict {
    /// Republished folded facts and semantic digest are proven equal to baseline; downstream
    /// declaration-only consumers MAY skip re-analysis.
    SkipPermitted {
        /// Verified republished digest matching baseline.
        digest: SemanticInterfaceDigest,
    },
    /// Folded facts changed or could not be proven equal; downstream consumers MUST invalidate.
    MustInvalidate {
        /// Fail-closed invalidation reason.
        reason: DownstreamInvalidationReason,
    },
}

/// Persisted, integrity-bound record of what a module's linked compile-time initializers read
/// and what folded exported constant values were republished after evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComptimeReadManifest {
    /// Manifest schema version ([`COMPTIME_READS_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Owning logical module containing the compile-time initializer(s).
    pub module: LogicalModuleId,
    /// `true` when evaluation ran on a separate evaluated shadow while the published node kept
    /// authored HIR (for example `Target::HirFhir`).
    pub is_evaluated_shadow: bool,
    /// Explicit completeness verdict over all transitive reads.
    pub validity: ComptimeReadValidity,
    /// Sorted set of transitive cross-module body and constant reads.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub body_reads: BTreeSet<ComptimeBodyRead>,
    /// Sorted set of embedded build-time inputs (`insere`) read directly or transitively.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub embedded_inputs: BTreeSet<ComptimeEmbeddedInput>,
    /// Exported constant values republished from the post-fold [`FileInterface`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub folded_exports: BTreeMap<String, MetadataPresence<SummaryConstValue>>,
    /// Provable semantic interface digest of the post-fold republished [`DeclarationSummary`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub republished_summary_digest: Option<SemanticInterfaceDigest>,
    /// Domain-separated SHA-256 digest binding every field above.
    pub manifest_digest: Sha256Hex,
}

impl ComptimeReadManifest {
    /// Construct a validated manifest with a freshly computed [`Self::manifest_digest`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field fails structural validation.
    pub fn build(mut manifest: Self) -> Result<Self, StoreContractError> {
        if let ComptimeReadValidity::Incomplete { reasons } = &mut manifest.validity {
            reasons.sort();
            reasons.dedup();
        }
        manifest.manifest_digest = manifest.compute_digest()?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validate schema version, module identity, nested reads, inputs, and digest syntax.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] for the first violated contract invariant.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != COMPTIME_READS_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: COMPTIME_READS_SCHEMA_VERSION,
            });
        }
        self.module.validate("comptime_reads.module")?;
        for read in &self.body_reads {
            read.validate()?;
        }
        for input in &self.embedded_inputs {
            input.validate()?;
        }
        for name in self.folded_exports.keys() {
            validate_non_empty_field("comptime_reads.folded_exports.name", name)?;
        }
        if let Some(digest) = &self.republished_summary_digest {
            digest.validate("comptime_reads.republished_summary_digest")?;
        }
        self.manifest_digest
            .validate("comptime_reads.manifest_digest")
    }

    /// Recompute the domain-separated SHA-256 digest over every non-digest field.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidEncoding`] if any nested payload cannot be
    /// canonically encoded.
    pub fn compute_digest(&self) -> Result<Sha256Hex, StoreContractError> {
        let mut hasher = handroll::Sha256::new();
        hasher.update(COMPTIME_READS_MANIFEST_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        self.module.hash_into(&mut hasher);
        hasher.update(&[u8::from(self.is_evaluated_shadow)]);
        match &self.validity {
            ComptimeReadValidity::Complete => hasher.update(&[1]),
            ComptimeReadValidity::Incomplete { reasons } => {
                hasher.update(&[0]);
                let mut sorted = reasons.clone();
                sorted.sort();
                sorted.dedup();
                hasher.update(&(sorted.len() as u64).to_be_bytes());
                for reason in &sorted {
                    let encoded = serde_json::to_string(reason).map_err(|err| {
                        StoreContractError::InvalidEncoding {
                            detail: format!("failed to encode comptime unknown read reason: {err}"),
                        }
                    })?;
                    hash_len_prefixed_str(&mut hasher, &encoded);
                }
            }
        }
        hasher.update(&(self.body_reads.len() as u64).to_be_bytes());
        for read in &self.body_reads {
            read.provider.hash_into(&mut hasher);
            hash_len_prefixed_str(&mut hasher, &read.symbol);
            hash_len_prefixed_str(&mut hasher, read.kind.as_str());
            hash_len_prefixed_str(&mut hasher, read.content_digest.as_str());
            match &read.source_digest {
                Some(src) => {
                    hasher.update(&[1]);
                    hash_len_prefixed_str(&mut hasher, src.as_str());
                }
                None => hasher.update(&[0]),
            }
        }
        hasher.update(&(self.embedded_inputs.len() as u64).to_be_bytes());
        for input in &self.embedded_inputs {
            hash_len_prefixed_str(&mut hasher, &input.path);
            hash_len_prefixed_str(&mut hasher, input.sha256.as_str());
        }
        hasher.update(&(self.folded_exports.len() as u64).to_be_bytes());
        for (name, value) in &self.folded_exports {
            hash_len_prefixed_str(&mut hasher, name);
            let encoded = serde_json::to_string(value).map_err(|err| {
                StoreContractError::InvalidEncoding {
                    detail: format!("failed to encode comptime folded export `{name}`: {err}"),
                }
            })?;
            hash_len_prefixed_str(&mut hasher, &encoded);
        }
        match &self.republished_summary_digest {
            Some(digest) => {
                hasher.update(&[1]);
                hash_len_prefixed_str(&mut hasher, digest.as_str());
            }
            None => hasher.update(&[0]),
        }
        Ok(Sha256Hex::from_hasher(hasher))
    }

    /// Verify both structural validity and integrity of [`Self::manifest_digest`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive detail string on validation or digest failure.
    pub fn verify(&self) -> Result<(), String> {
        self.validate().map_err(|err| err.to_string())?;
        let expected = self.compute_digest().map_err(|err| err.to_string())?;
        if self.manifest_digest != expected {
            return Err(format!(
                "manifest digest mismatch: expected `{}`, found `{}`",
                expected.as_str(),
                self.manifest_digest.as_str()
            ));
        }
        Ok(())
    }

    /// Encode as deterministic canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns a JSON encoding error description if serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|err| err.to_string())
    }

    /// Decode from JSON and verify schema, fields, and [`Self::manifest_digest`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error on malformed JSON, unknown fields, schema mismatch, or digest
    /// tampering.
    pub fn from_json_verified(json: &str) -> Result<Self, String> {
        let parsed: Self = serde_json::from_str(json).map_err(|err| err.to_string())?;
        parsed.verify()?;
        Ok(parsed)
    }

    /// Returns `true` only when every read is completely tracked.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.validity.is_complete()
    }
}

/// Pre-evaluation snapshot of transitive compile-time reads captured **before**
/// `evaluate_deferred_module` replaces `HirExpressionKind::Comptime` nodes with literals.
#[derive(Debug, Clone)]
pub struct ComptimeReadCapture {
    module: LogicalModuleId,
    is_evaluated_shadow: bool,
    body_reads: BTreeSet<ComptimeBodyRead>,
    embedded_inputs: BTreeSet<ComptimeEmbeddedInput>,
    unknown_reasons: Vec<ComptimeUnknownReadReason>,
}

impl ComptimeReadCapture {
    /// Finalize the manifest after `evaluate_deferred_module` succeeds and `file_interface` has
    /// been republished from the evaluated analysis.
    ///
    /// Any exported constant lacking a folded value is recorded as
    /// [`ComptimeUnknownReadReason::UnfoldedExportedConst`] so downstream consumers fail closed.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if the resulting manifest fails structural validation.
    pub fn finalize_after_eval(
        mut self,
        republished_interface: &FileInterface,
    ) -> Result<ComptimeReadManifest, StoreContractError> {
        let mut folded_exports = BTreeMap::new();
        let mut republished_summary_digest = None;

        match DeclarationSummary::from_file_interface(self.module.clone(), republished_interface) {
            Ok(summary) => {
                for (name, export) in &summary.exports {
                    if let SummaryExportKind::Const { value, .. } = &export.kind {
                        folded_exports.insert(name.clone(), value.clone());
                        if value.is_unavailable() {
                            self.unknown_reasons.push(
                                ComptimeUnknownReadReason::UnfoldedExportedConst {
                                    module: self.module.canonical_label(),
                                    name: name.clone(),
                                },
                            );
                        }
                    }
                }
                if let DigestFreshness::Provable(digest) = compute_comptime_summary_digest(&summary)
                {
                    republished_summary_digest = Some(digest);
                }
            }
            Err(err) => {
                self.unknown_reasons
                    .push(ComptimeUnknownReadReason::DynamicOrUntrackedRead {
                        module: self.module.canonical_label(),
                        detail: format!("failed to summarize republished interface: {err}"),
                    });
            }
        }

        self.unknown_reasons.sort();
        self.unknown_reasons.dedup();
        let validity = if self.unknown_reasons.is_empty() {
            ComptimeReadValidity::Complete
        } else {
            ComptimeReadValidity::Incomplete {
                reasons: self.unknown_reasons,
            }
        };

        ComptimeReadManifest::build(ComptimeReadManifest {
            schema_version: COMPTIME_READS_SCHEMA_VERSION,
            module: self.module,
            is_evaluated_shadow: self.is_evaluated_shadow,
            validity,
            body_reads: self.body_reads,
            embedded_inputs: self.embedded_inputs,
            folded_exports,
            republished_summary_digest,
            manifest_digest: Sha256Hex::of_bytes(b""),
        })
    }

    /// Convert directly into a read-only manifest without a republished interface (used when
    /// inspecting current read sets before deciding whether to re-evaluate).
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if validation fails.
    pub fn into_manifest_without_republish(
        mut self,
    ) -> Result<ComptimeReadManifest, StoreContractError> {
        self.unknown_reasons.sort();
        self.unknown_reasons.dedup();
        let validity = if self.unknown_reasons.is_empty() {
            ComptimeReadValidity::Complete
        } else {
            ComptimeReadValidity::Incomplete {
                reasons: self.unknown_reasons,
            }
        };
        ComptimeReadManifest::build(ComptimeReadManifest {
            schema_version: COMPTIME_READS_SCHEMA_VERSION,
            module: self.module,
            is_evaluated_shadow: self.is_evaluated_shadow,
            validity,
            body_reads: self.body_reads,
            embedded_inputs: self.embedded_inputs,
            folded_exports: BTreeMap::new(),
            republished_summary_digest: None,
            manifest_digest: Sha256Hex::of_bytes(b""),
        })
    }
}

/// Capture every transitive body read, helper read, constant value read, and embedded input
/// (`insere`) reachable from `analysis`'s deferred compile-time sites inside `nodes`.
///
/// MUST be invoked **before** `evaluate_deferred_module` replaces `HirExpressionKind::Comptime`
/// expressions with literals.
#[must_use]
pub fn capture_comptime_reads_before_eval(
    package: &PackageInstanceId,
    package_root: &Path,
    imports: &ModuleGraph,
    nodes: &BTreeMap<ModuleId, AnalyzedProgramNode>,
    module_id: &ModuleId,
    analysis: &AnalyzedModule,
    module_path: &Path,
    is_evaluated_shadow: bool,
) -> ComptimeReadCapture {
    let logical_self = logical_id_for_path(package, package_root, module_path);
    let mut tracer = ReadTracer {
        package,
        package_root,
        imports,
        nodes,
        body_reads: BTreeSet::new(),
        embedded_inputs: BTreeSet::new(),
        unknown_reasons: Vec::new(),
        visited_functions: BTreeSet::new(),
        visited_modules_for_embeds: BTreeSet::new(),
        source_digest_cache: BTreeMap::new(),
    };

    tracer.record_embedded_inputs(module_path, &analysis.embedded_inputs);

    let Ok(sites) = evaluation_order(&analysis.hir, &analysis.types) else {
        tracer
            .unknown_reasons
            .push(ComptimeUnknownReadReason::DynamicOrUntrackedRead {
                module: logical_self.canonical_label(),
                detail: "failed to compute acyclic comptime evaluation order".to_owned(),
            });
        return ComptimeReadCapture {
            module: logical_self,
            is_evaluated_shadow,
            body_reads: tracer.body_reads,
            embedded_inputs: tracer.embedded_inputs,
            unknown_reasons: tracer.unknown_reasons,
        };
    };

    for site in &sites {
        let refs = imported_references(&analysis.hir, &analysis.types, site.def_id);
        for reference in &refs {
            tracer.trace_imported_ref(module_id, &logical_self, analysis, reference);
        }
    }

    ComptimeReadCapture {
        module: logical_self,
        is_evaluated_shadow,
        body_reads: tracer.body_reads,
        embedded_inputs: tracer.embedded_inputs,
        unknown_reasons: tracer.unknown_reasons,
    }
}

/// Compute a fail-closed [`DigestFreshness`] for a post-fold [`DeclarationSummary`] carrying
/// folded constants (and optional benign `DeviceSourceBodies` / `PureStaticV1` markers).
///
/// Unlike [`super::frontend_skip::compute_non_device_semantic_digest`], this helper explicitly
/// serves the **G1 comptime folded-constant** class only:
/// - Any unfolded constant (`MetadataPresence::Unavailable` / `UnfoldedConstBody`) remains
///   unprovable (fail closed).
/// - Any genuine kernel, `@ nucleum`, field default, field-walk template, or unresolved nominal
///   remains unprovable (fail closed).
#[must_use]
pub fn compute_comptime_summary_digest(summary: &DeclarationSummary) -> DigestFreshness {
    let mut sanitized = summary.clone();
    if let SummaryEligibility::RequiresLiveProvider { reasons } = &sanitized.eligibility
        && reasons.iter().all(|reason| {
            matches!(
                reason,
                super::declaration_summary::LiveProviderRequirement::DeviceSourceBodies
                    | super::declaration_summary::LiveProviderRequirement::EligibilityProofBody {
                        proof: super::declaration_summary::SummaryEligibilityProof::PureStaticV1,
                        ..
                    }
            )
        })
    {
        sanitized.eligibility = SummaryEligibility::SelfContained;
    }
    compute_semantic_digest(&sanitized)
}

/// Decide whether a compile-time module can stay skipped or must re-evaluate against current
/// provider analyses and embedded inputs.
#[must_use]
pub fn evaluate_comptime_reuse(
    baseline: Option<&ComptimeReadManifest>,
    module_label: &str,
    own_source_changed: bool,
    current_body_reads: &BTreeSet<ComptimeBodyRead>,
    current_embedded_inputs: &BTreeSet<ComptimeEmbeddedInput>,
    current_unknown_reasons: &[ComptimeUnknownReadReason],
) -> ComptimeReuseVerdict {
    let Some(base) = baseline else {
        return ComptimeReuseVerdict::ClosureInvalidation {
            reasons: vec![ComptimeUnknownReadReason::MissingBaselineManifest {
                module: module_label.to_owned(),
            }],
        };
    };
    if let Err(detail) = base.verify() {
        return ComptimeReuseVerdict::ClosureInvalidation {
            reasons: vec![ComptimeUnknownReadReason::InvalidManifest { detail }],
        };
    }

    let mut invalidation = Vec::new();
    if let ComptimeReadValidity::Incomplete { reasons } = &base.validity {
        invalidation.extend(reasons.iter().cloned());
    }
    invalidation.extend(current_unknown_reasons.iter().cloned());
    if !invalidation.is_empty() {
        invalidation.sort();
        invalidation.dedup();
        return ComptimeReuseVerdict::ClosureInvalidation {
            reasons: invalidation,
        };
    }

    let mut reeval = Vec::new();
    if own_source_changed {
        reeval.push(ComptimeReevaluateReason::OwnSourceChanged);
    }

    let base_reads: BTreeMap<(&LogicalModuleId, &str, ComptimeReadKind), &Sha256Hex> = base
        .body_reads
        .iter()
        .map(|r| ((&r.provider, r.symbol.as_str(), r.kind), &r.content_digest))
        .collect();
    let cur_reads: BTreeMap<(&LogicalModuleId, &str, ComptimeReadKind), &Sha256Hex> =
        current_body_reads
            .iter()
            .map(|r| ((&r.provider, r.symbol.as_str(), r.kind), &r.content_digest))
            .collect();

    if base_reads.len() != cur_reads.len()
        || !base_reads.keys().all(|key| cur_reads.contains_key(key))
    {
        reeval.push(ComptimeReevaluateReason::ReadSetChanged);
    }
    for (key, base_digest) in &base_reads {
        if let Some(cur_digest) = cur_reads.get(key)
            && *cur_digest != *base_digest
        {
            reeval.push(ComptimeReevaluateReason::BodyReadChanged {
                provider: key.0.clone(),
                symbol: (*key.1).to_owned(),
                read_kind: key.2,
            });
        }
    }

    let base_embeds: BTreeMap<&str, &Sha256Hex> = base
        .embedded_inputs
        .iter()
        .map(|e| (e.path.as_str(), &e.sha256))
        .collect();
    let cur_embeds: BTreeMap<&str, &Sha256Hex> = current_embedded_inputs
        .iter()
        .map(|e| (e.path.as_str(), &e.sha256))
        .collect();

    if base_embeds.len() != cur_embeds.len()
        || !base_embeds.keys().all(|key| cur_embeds.contains_key(key))
    {
        reeval.push(ComptimeReevaluateReason::ReadSetChanged);
    }
    for (path, base_digest) in &base_embeds {
        if let Some(cur_digest) = cur_embeds.get(path)
            && *cur_digest != *base_digest
        {
            reeval.push(ComptimeReevaluateReason::EmbeddedInputChanged {
                path: (*path).to_owned(),
            });
        }
    }

    if reeval.is_empty() {
        ComptimeReuseVerdict::Unchanged
    } else {
        reeval.sort();
        reeval.dedup();
        ComptimeReuseVerdict::MustReevaluate { reasons: reeval }
    }
}

/// Convenience helper evaluating reuse directly from a baseline manifest and a freshly captured
/// pre-evaluation [`ComptimeReadManifest`] (or [`ComptimeReadCapture`]).
#[must_use]
pub fn evaluate_comptime_reuse_from_manifests(
    baseline: Option<&ComptimeReadManifest>,
    current: &ComptimeReadManifest,
    own_source_changed: bool,
) -> ComptimeReuseVerdict {
    if let Err(detail) = current.verify() {
        return ComptimeReuseVerdict::ClosureInvalidation {
            reasons: vec![ComptimeUnknownReadReason::InvalidManifest { detail }],
        };
    }
    evaluate_comptime_reuse(
        baseline,
        &current.module.canonical_label(),
        own_source_changed,
        &current.body_reads,
        &current.embedded_inputs,
        current.validity.reasons(),
    )
}

/// Decide whether downstream consumers (such as `C` in `A -> B -> C`) may skip after `B`
/// re-evaluated and republished its post-fold interface facts.
///
/// Permits [`DownstreamFoldVerdict::SkipPermitted`] **only** when BOTH manifests verify cleanly,
/// have [`ComptimeReadValidity::Complete`], carry identical folded exported constant maps, and
/// carry equal provable `republished_summary_digest` values.
#[must_use]
pub fn decide_downstream_after_republish(
    baseline: &ComptimeReadManifest,
    republished: &ComptimeReadManifest,
) -> DownstreamFoldVerdict {
    if let Err(detail) = baseline.verify() {
        return DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::InvalidManifest { detail },
        };
    }
    if let Err(detail) = republished.verify() {
        return DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::InvalidManifest { detail },
        };
    }
    if let ComptimeReadValidity::Incomplete { reasons } = &baseline.validity {
        return DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::IncompleteReads {
                reasons: reasons.clone(),
            },
        };
    }
    if let ComptimeReadValidity::Incomplete { reasons } = &republished.validity {
        return DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::IncompleteReads {
                reasons: reasons.clone(),
            },
        };
    }
    if baseline.folded_exports.len() != republished.folded_exports.len()
        || !baseline
            .folded_exports
            .keys()
            .all(|name| republished.folded_exports.contains_key(name))
    {
        return DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::FoldedExportSetChanged,
        };
    }
    for (name, base_value) in &baseline.folded_exports {
        match republished.folded_exports.get(name) {
            Some(MetadataPresence::Known(cur)) if matches!(base_value, MetadataPresence::Known(b) if b == cur) =>
                {}
            _ => {
                return DownstreamFoldVerdict::MustInvalidate {
                    reason: DownstreamInvalidationReason::FoldedValueChanged {
                        export_name: name.clone(),
                    },
                };
            }
        }
    }
    let (Some(base_digest), Some(cur_digest)) = (
        &baseline.republished_summary_digest,
        &republished.republished_summary_digest,
    ) else {
        return DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::UnprovableRepublishedDigest,
        };
    };
    if base_digest != cur_digest {
        return DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::RepublishedInterfaceDigestChanged,
        };
    }
    DownstreamFoldVerdict::SkipPermitted {
        digest: cur_digest.clone(),
    }
}

struct ReadTracer<'a> {
    package: &'a PackageInstanceId,
    package_root: &'a Path,
    imports: &'a ModuleGraph,
    nodes: &'a BTreeMap<ModuleId, AnalyzedProgramNode>,
    body_reads: BTreeSet<ComptimeBodyRead>,
    embedded_inputs: BTreeSet<ComptimeEmbeddedInput>,
    unknown_reasons: Vec<ComptimeUnknownReadReason>,
    visited_functions: BTreeSet<(ModuleId, u32)>,
    visited_modules_for_embeds: BTreeSet<ModuleId>,
    source_digest_cache: BTreeMap<ModuleId, Option<Sha256Hex>>,
}

impl<'a> ReadTracer<'a> {
    fn source_digest(&mut self, module_id: &ModuleId, path: &Path) -> Option<Sha256Hex> {
        if let Some(cached) = self.source_digest_cache.get(module_id) {
            return cached.clone();
        }
        let digest = std::fs::read(path)
            .ok()
            .map(|bytes| Sha256Hex::of_bytes(&bytes));
        self.source_digest_cache
            .insert(module_id.clone(), digest.clone());
        digest
    }

    fn record_embedded_inputs(&mut self, owner_path: &Path, paths: &[std::path::PathBuf]) {
        for embed_path in paths {
            let norm_label = display_normalized_embed_path(self.package_root, embed_path);
            let resolved = if embed_path.is_absolute() {
                embed_path.clone()
            } else {
                owner_path
                    .parent()
                    .map_or_else(|| embed_path.clone(), |parent| parent.join(embed_path))
            };
            match std::fs::read(&resolved) {
                Ok(bytes) => {
                    self.embedded_inputs.insert(ComptimeEmbeddedInput {
                        path: norm_label,
                        sha256: Sha256Hex::of_bytes(&bytes),
                    });
                }
                Err(_) => {
                    self.unknown_reasons
                        .push(ComptimeUnknownReadReason::UnreadableEmbeddedInput {
                            path: norm_label,
                        });
                }
            }
        }
    }

    fn trace_imported_ref(
        &mut self,
        from_id: &ModuleId,
        from_logical: &LogicalModuleId,
        from_analysis: &AnalyzedModule,
        reference: &ImportedReference,
    ) {
        if reference.kind == ImportedReferenceKind::Method {
            self.trace_method_ref(from_id, from_logical, from_analysis, reference);
            return;
        }
        let Some(from_node) = self.nodes.get(from_id) else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::MissingProviderNode {
                    module: from_logical.canonical_label(),
                });
            return;
        };
        let Some(binding) = namespace_binding(from_node, reference.namespace) else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::DynamicOrUntrackedRead {
                    module: from_logical.canonical_label(),
                    detail: "imported reference lacked a namespace binding".to_owned(),
                });
            return;
        };
        let member = from_analysis.interner.resolve(reference.member).to_owned();
        if let Some((_, target_id)) = self
            .imports
            .local_edges(from_id)
            .iter()
            .find(|(edge, _)| *edge == binding)
            .cloned()
        {
            let Some(target_node) = self.nodes.get(&target_id) else {
                self.unknown_reasons
                    .push(ComptimeUnknownReadReason::MissingProviderNode {
                        module: format!("{target_id:?}"),
                    });
                return;
            };
            let target_logical =
                logical_id_for_path(self.package, self.package_root, &target_node.path);
            let target_path = target_node.path.clone();
            if self.visited_modules_for_embeds.insert(target_id.clone()) {
                let target_embeds = target_node.analysis.embedded_inputs.clone();
                self.record_embedded_inputs(&target_path, &target_embeds);
            }
            match reference.kind {
                ImportedReferenceKind::Value => {
                    self.record_constant_read(&target_id, &target_logical, from_logical, &member);
                }
                ImportedReferenceKind::Call => {
                    let Some(def_id) = top_level_function(&target_node.analysis, &member) else {
                        self.unknown_reasons
                            .push(ComptimeUnknownReadReason::UnresolvedMember {
                                from_module: from_logical.canonical_label(),
                                provider: target_logical.canonical_label(),
                                member,
                            });
                        return;
                    };
                    self.trace_function_closure(&target_id, &target_logical, def_id, None);
                }
                ImportedReferenceKind::Method => {}
            }
            return;
        }
        // Check if this is an expanded library edge — bodies are not carried here, so fail closed!
        if from_node
            .expanded_library_imports
            .iter()
            .any(|import| import.binding == binding)
        {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::LibraryBodyUnavailable {
                    provider: binding,
                    member,
                });
        } else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::MissingImportBinding {
                    from_module: from_logical.canonical_label(),
                    binding,
                });
        }
    }

    fn trace_method_ref(
        &mut self,
        from_id: &ModuleId,
        from_logical: &LogicalModuleId,
        from_analysis: &AnalyzedModule,
        reference: &ImportedReference,
    ) {
        let Some(from_node) = self.nodes.get(from_id) else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::MissingProviderNode {
                    module: from_logical.canonical_label(),
                });
            return;
        };
        let Some(symbol) = from_analysis.resolver.get_symbol(reference.namespace) else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::MissingMethodReceiverHome {
                    from_module: from_logical.canonical_label(),
                    receiver: "<unknown>".to_owned(),
                    member: from_analysis.interner.resolve(reference.member).to_owned(),
                });
            return;
        };
        let genus = from_analysis.interner.resolve(symbol.name).to_owned();
        let member = from_analysis.interner.resolve(reference.member).to_owned();
        let Some(target_id) = receiver_home(self.imports, from_id, from_node, reference.namespace)
        else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::MissingMethodReceiverHome {
                    from_module: from_logical.canonical_label(),
                    receiver: genus,
                    member,
                });
            return;
        };
        let Some(target_node) = self.nodes.get(&target_id) else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::MissingProviderNode {
                    module: format!("{target_id:?}"),
                });
            return;
        };
        let target_logical =
            logical_id_for_path(self.package, self.package_root, &target_node.path);
        let target_path = target_node.path.clone();
        if self.visited_modules_for_embeds.insert(target_id.clone()) {
            let target_embeds = target_node.analysis.embedded_inputs.clone();
            self.record_embedded_inputs(&target_path, &target_embeds);
        }
        let Some(method_def) = genus_method(&target_node.analysis, &genus, &member) else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::UnresolvedMember {
                    from_module: from_logical.canonical_label(),
                    provider: target_logical.canonical_label(),
                    member: format!("{genus}.{member}"),
                });
            return;
        };
        self.trace_function_closure(
            &target_id,
            &target_logical,
            method_def,
            Some(format!("{genus}.{member}")),
        );
    }

    fn record_constant_read(
        &mut self,
        target_id: &ModuleId,
        target_logical: &LogicalModuleId,
        from_logical: &LogicalModuleId,
        member: &str,
    ) {
        let Some(target_node) = self.nodes.get(target_id) else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::MissingProviderNode {
                    module: target_logical.canonical_label(),
                });
            return;
        };
        let source_digest = self.source_digest(target_id, &target_node.path);
        let Some(export) = target_node.file_interface.exports.get(member) else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::UnresolvedMember {
                    from_module: from_logical.canonical_label(),
                    provider: target_logical.canonical_label(),
                    member: member.to_owned(),
                });
            return;
        };
        let radix_module::file_interface::FileExportKind::Const(ty, Some(value)) = &export.kind
        else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::UnfoldedExportedConst {
                    module: target_logical.canonical_label(),
                    name: member.to_owned(),
                });
            return;
        };
        let mut hasher = handroll::Sha256::new();
        hasher.update(COMPTIME_CONST_DOMAIN_V1);
        hash_len_prefixed_str(&mut hasher, member);
        hash_len_prefixed_str(&mut hasher, &format!("{ty:?}"));
        hash_interface_const_value(&mut hasher, value);
        self.body_reads.insert(ComptimeBodyRead {
            provider: target_logical.clone(),
            symbol: member.to_owned(),
            kind: ComptimeReadKind::ConstantValue,
            content_digest: Sha256Hex::from_hasher(hasher),
            source_digest,
        });
    }

    fn trace_function_closure(
        &mut self,
        target_id: &ModuleId,
        target_logical: &LogicalModuleId,
        root_def: DefId,
        explicit_method_symbol: Option<String>,
    ) {
        let Some(target_node) = self.nodes.get(target_id) else {
            self.unknown_reasons
                .push(ComptimeUnknownReadReason::MissingProviderNode {
                    module: target_logical.canonical_label(),
                });
            return;
        };
        let source_digest = self.source_digest(target_id, &target_node.path);
        let mut local_queue = VecDeque::from([root_def]);
        let mut first = true;
        while let Some(def_id) = local_queue.pop_front() {
            let is_root = first;
            first = false;
            if !self.visited_functions.insert((target_id.clone(), def_id.0)) {
                continue;
            }
            let Some(found) = find_callable(
                &target_node.analysis.hir,
                &target_node.analysis.interner,
                def_id,
            ) else {
                let sym = if is_root {
                    explicit_method_symbol
                        .clone()
                        .unwrap_or_else(|| format!("{def_id:?}"))
                } else {
                    format!("{def_id:?}")
                };
                self.unknown_reasons
                    .push(ComptimeUnknownReadReason::MissingFunctionBody {
                        provider: target_logical.canonical_label(),
                        symbol: sym,
                    });
                continue;
            };
            let (kind, symbol, func) = found;
            if func.body.is_none() {
                self.unknown_reasons
                    .push(ComptimeUnknownReadReason::MissingFunctionBody {
                        provider: target_logical.canonical_label(),
                        symbol,
                    });
                continue;
            }
            let identity = canonical_interface_identity_for_module(target_logical);
            let digest = match hash_hir_callable(
                &target_node.analysis.hir,
                &target_node.analysis.types,
                &target_node.analysis.interner,
                &target_node.analysis.resolver,
                &identity,
                &symbol,
                kind,
                func,
            ) {
                Ok(digest) => digest,
                Err(detail) => {
                    self.unknown_reasons
                        .push(ComptimeUnknownReadReason::DynamicOrUntrackedRead {
                            module: target_logical.canonical_label(),
                            detail: format!("canonical hash failed for `{symbol}`: {detail}"),
                        });
                    continue;
                }
            };
            self.body_reads.insert(ComptimeBodyRead {
                provider: target_logical.clone(),
                symbol,
                kind,
                content_digest: digest,
                source_digest: source_digest.clone(),
            });

            // Follow all local synchronous callees inside the provider module.
            let local_callees = reached_functions(
                &target_node.analysis.hir,
                &target_node.analysis.types,
                def_id,
            );
            for callee in local_callees {
                if !self
                    .visited_functions
                    .contains(&(target_id.clone(), callee.0))
                {
                    local_queue.push_back(callee);
                }
            }

            // Follow all cross-module references originating from this function/method.
            let refs = imported_references(
                &target_node.analysis.hir,
                &target_node.analysis.types,
                def_id,
            );
            let target_analysis_clone = target_node.analysis.clone();
            for reference in &refs {
                self.trace_imported_ref(
                    target_id,
                    target_logical,
                    &target_analysis_clone,
                    reference,
                );
            }
        }
    }
}

fn logical_id_for_path(
    package: &PackageInstanceId,
    package_root: &Path,
    path: &Path,
) -> LogicalModuleId {
    let rel = path.strip_prefix(package_root).unwrap_or(path);
    let raw = rel
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(part) => part.to_str(),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/");
    let normalized = normalize_source_path(&raw).unwrap_or_else(|_| {
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("module.fab")
            .to_owned()
    });
    LogicalModuleId::new(package.clone(), normalized).unwrap_or_else(|_| LogicalModuleId {
        package: package.clone(),
        source_path: "module.fab".to_owned(),
    })
}

fn display_normalized_embed_path(package_root: &Path, path: &Path) -> String {
    let canon_root =
        std::fs::canonicalize(package_root).unwrap_or_else(|_| package_root.to_path_buf());
    let canon_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let rel = canon_path
        .strip_prefix(&canon_root)
        .or_else(|_| path.strip_prefix(package_root))
        .unwrap_or(path);
    let joined = rel
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(part) => part.to_str(),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/");
    if joined.is_empty() {
        path.display().to_string().replace('\\', "/")
    } else {
        joined
    }
}

fn namespace_binding(node: &AnalyzedProgramNode, namespace: DefId) -> Option<String> {
    node.analysis.hir.items.iter().find_map(|item| {
        let HirItemKind::Import(import) = &item.kind else {
            return None;
        };
        if import.selective {
            return None;
        }
        import
            .items
            .iter()
            .find(|entry| entry.def_id == namespace)
            .map(|entry| {
                node.analysis
                    .interner
                    .resolve(entry.alias.unwrap_or(entry.name))
                    .to_owned()
            })
    })
}

fn receiver_home(
    imports: &ModuleGraph,
    module_id: &ModuleId,
    node: &AnalyzedProgramNode,
    receiver: DefId,
) -> Option<ModuleId> {
    let resolver = &node.analysis.resolver;
    imports
        .local_edges(module_id)
        .iter()
        .find(|(binding, _)| {
            resolver
                .file_interface_namespace(binding, &node.analysis.interner)
                .is_some_and(|namespace| {
                    resolver
                        .imported_file_type_exports(namespace)
                        .iter()
                        .any(|export| export.def_id == receiver)
                })
        })
        .map(|(_, target_id)| target_id.clone())
}

fn top_level_function(analysis: &AnalyzedModule, name: &str) -> Option<DefId> {
    analysis.hir.items.iter().find_map(|item| {
        let HirItemKind::Function(function) = &item.kind else {
            return None;
        };
        (analysis.interner.resolve(function.name) == name).then_some(item.def_id)
    })
}

fn genus_method(analysis: &AnalyzedModule, genus: &str, method: &str) -> Option<DefId> {
    analysis.hir.items.iter().find_map(|item| {
        let HirItemKind::Struct(strukt) = &item.kind else {
            return None;
        };
        if analysis.interner.resolve(strukt.name) != genus {
            return None;
        }
        strukt
            .methods
            .iter()
            .find(|candidate| analysis.interner.resolve(candidate.func.name) == method)
            .map(|candidate| candidate.def_id)
    })
}

fn find_callable<'a>(
    hir: &'a HirModule,
    interner: &Interner,
    def_id: DefId,
) -> Option<(ComptimeReadKind, String, &'a HirFunction)> {
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) if item.def_id == def_id => {
                return Some((
                    ComptimeReadKind::FunctionBody,
                    interner.resolve(func.name).to_owned(),
                    func,
                ));
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if method.def_id == def_id {
                        let owner = interner.resolve(strukt.name);
                        let name = interner.resolve(method.func.name);
                        return Some((
                            ComptimeReadKind::MethodBody,
                            format!("{owner}.{name}"),
                            &method.func,
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn hash_interface_const_value(
    hasher: &mut handroll::Sha256,
    value: &radix_module::file_interface::InterfaceConstValue,
) {
    use radix_module::file_interface::InterfaceConstValue;
    match value {
        InterfaceConstValue::Int(v) => {
            hasher.update(&[1]);
            hasher.update(&v.to_be_bytes());
        }
        InterfaceConstValue::Float(v) => {
            hasher.update(&[2]);
            hasher.update(&v.to_bits().to_be_bytes());
        }
        InterfaceConstValue::Bool(v) => {
            hasher.update(&[3, u8::from(*v)]);
        }
        InterfaceConstValue::Text(v) => {
            hasher.update(&[4]);
            hash_len_prefixed_str(hasher, v);
        }
        InterfaceConstValue::List(items) => {
            hasher.update(&[5]);
            hasher.update(&(items.len() as u64).to_be_bytes());
            for item in items {
                hash_interface_const_value(hasher, item);
            }
        }
    }
}

fn hash_hir_callable(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    identity: &InterfaceLibraryIdentity,
    canonical_symbol: &str,
    kind: ComptimeReadKind,
    func: &HirFunction,
) -> Result<Sha256Hex, String> {
    let mut item_names: BTreeMap<u32, String> = BTreeMap::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(f) => {
                item_names.insert(item.def_id.0, format!("fn:{}", interner.resolve(f.name)));
            }
            HirItemKind::Constant(c) => {
                item_names.insert(item.def_id.0, format!("const:{}", interner.resolve(c.name)));
            }
            HirItemKind::Struct(s) => {
                let sname = interner.resolve(s.name);
                item_names.insert(item.def_id.0, format!("struct:{sname}"));
                for m in &s.methods {
                    item_names.insert(
                        m.def_id.0,
                        format!("method:{sname}.{}", interner.resolve(m.func.name)),
                    );
                }
            }
            HirItemKind::Enum(e) => {
                let ename = interner.resolve(e.name);
                item_names.insert(item.def_id.0, format!("enum:{ename}"));
                for v in &e.variants {
                    item_names.insert(
                        v.def_id.0,
                        format!("variant:{ename}.{}", interner.resolve(v.name)),
                    );
                }
            }
            HirItemKind::Interface(i) => {
                item_names.insert(item.def_id.0, format!("iface:{}", interner.resolve(i.name)));
            }
            HirItemKind::TypeAlias(a) => {
                item_names.insert(item.def_id.0, format!("alias:{}", interner.resolve(a.name)));
            }
            HirItemKind::Import(imp) => {
                let path = interner.resolve(imp.path);
                for entry in &imp.items {
                    let alias = interner.resolve(entry.alias.unwrap_or(entry.name));
                    item_names.insert(entry.def_id.0, format!("import:{path}:{alias}"));
                }
            }
            HirItemKind::Space(space) => {
                let sname = interner.resolve(space.name);
                item_names.insert(item.def_id.0, format!("space:{sname}"));
                for axis in &space.axes {
                    item_names.insert(
                        axis.def_id.0,
                        format!("space-axis:{sname}.{}", interner.resolve(axis.name)),
                    );
                }
                for method in &space.methods {
                    item_names.insert(
                        method.def_id.0,
                        format!("space-method:{sname}.{}", interner.resolve(method.name)),
                    );
                }
            }
            HirItemKind::Schema(_) => {}
        }
    }

    let mut hasher = BodyHasher {
        hasher: handroll::Sha256::new(),
        types,
        interner,
        resolver,
        identity,
        item_names: &item_names,
        local_ordinals: BTreeMap::new(),
        next_local: 0,
        canonical_error: None,
    };
    hasher.hasher.update(COMPTIME_BODY_DOMAIN_V1);
    hash_len_prefixed_str(&mut hasher.hasher, kind.as_str());
    hash_len_prefixed_str(&mut hasher.hasher, canonical_symbol);
    hasher.hasher.update(&[
        u8::from(func.is_async),
        u8::from(func.is_generator),
        u8::from(func.is_capturing),
        u8::from(func.is_pure),
        u8::from(func.is_readonly),
        u8::from(func.is_kernel),
    ]);
    hasher.hash_opt_type(func.ret_ty);
    hasher.hash_opt_type(func.err_ty);
    hasher.hash_usize(func.params.len());
    for param in &func.params {
        hasher.hash_param(param);
    }
    match &func.body {
        Some(block) => {
            hasher.hasher.update(&[1]);
            hasher.hash_block(block);
        }
        None => hasher.hasher.update(&[0]),
    }
    if let Some(err) = hasher.canonical_error {
        return Err(err);
    }
    Ok(Sha256Hex::from_hasher(hasher.hasher))
}

struct BodyHasher<'a> {
    hasher: handroll::Sha256,
    types: &'a TypeTable,
    interner: &'a Interner,
    resolver: &'a Resolver,
    identity: &'a InterfaceLibraryIdentity,
    item_names: &'a BTreeMap<u32, String>,
    local_ordinals: BTreeMap<u32, u32>,
    next_local: u32,
    canonical_error: Option<String>,
}

impl<'a> BodyHasher<'a> {
    fn record_error(&mut self, detail: String) {
        if self.canonical_error.is_none() {
            self.canonical_error = Some(detail);
        }
    }

    fn tag(&mut self, value: u8) {
        self.hasher.update(&[value]);
    }

    fn hash_usize(&mut self, value: usize) {
        self.hasher.update(&(value as u64).to_be_bytes());
    }

    fn hash_str(&mut self, value: &str) {
        hash_len_prefixed_str(&mut self.hasher, value);
    }

    fn hash_sym(&mut self, sym: radix_module::lexer::Symbol) {
        let resolved = self.interner.resolve(sym);
        hash_len_prefixed_str(&mut self.hasher, resolved);
    }

    fn hash_def(&mut self, def_id: DefId) {
        if let Some(name) = self.item_names.get(&def_id.0) {
            self.tag(1);
            hash_len_prefixed_str(&mut self.hasher, name);
            return;
        }
        let ord = *self.local_ordinals.entry(def_id.0).or_insert_with(|| {
            let cur = self.next_local;
            self.next_local += 1;
            cur
        });
        self.tag(2);
        self.hasher.update(&ord.to_be_bytes());
    }

    fn bind_local(&mut self, def_id: DefId) {
        let ord = self.next_local;
        self.next_local += 1;
        self.local_ordinals.insert(def_id.0, ord);
        self.hasher.update(&ord.to_be_bytes());
    }

    fn hash_opt_type(&mut self, ty: Option<TypeId>) {
        match ty {
            Some(id) => {
                self.tag(1);
                match snapshot_interface_type_with_identity(
                    id,
                    self.types,
                    self.interner,
                    self.resolver,
                    Some(self.identity),
                ) {
                    Ok(snapshot) => match serde_json::to_string(&snapshot) {
                        Ok(json) => hash_len_prefixed_str(&mut self.hasher, &json),
                        Err(err) => self.record_error(format!(
                            "failed to encode canonical type snapshot: {err}"
                        )),
                    },
                    Err(err) => self.record_error(format!(
                        "non-canonicalizable type in comptime body: {err:?}"
                    )),
                }
            }
            None => self.tag(0),
        }
    }

    fn hash_index(&mut self, idx_id: IndexId) {
        match self.types.get_index(idx_id) {
            IndexExpr::Literal(val) => {
                self.tag(1);
                self.hasher.update(&val.to_be_bytes());
            }
            IndexExpr::Param(sym) => {
                self.tag(2);
                self.hash_sym(*sym);
            }
            IndexExpr::LengthRange {
                min,
                max,
                inclusive,
            } => {
                self.tag(3);
                self.hasher.update(&min.to_be_bytes());
                match max {
                    Some(m) => {
                        self.tag(1);
                        self.hasher.update(&m.to_be_bytes());
                    }
                    None => self.tag(0),
                }
                self.tag(u8::from(*inclusive));
            }
            IndexExpr::Affine { base, offset } => {
                self.tag(4);
                self.hash_index(*base);
                self.hasher.update(&offset.to_be_bytes());
            }
            IndexExpr::Divide { numerator, divisor } => {
                self.tag(5);
                self.hash_index(*numerator);
                self.hasher.update(&divisor.to_be_bytes());
            }
            IndexExpr::Tuple(items) => {
                self.tag(6);
                self.hash_usize(items.len());
                for item in items {
                    self.hash_index(*item);
                }
            }
            IndexExpr::Add { lhs, rhs } => {
                self.tag(7);
                self.hash_index(*lhs);
                self.hash_index(*rhs);
            }
            IndexExpr::Subtract { lhs, rhs } => {
                self.tag(8);
                self.hash_index(*lhs);
                self.hash_index(*rhs);
            }
            IndexExpr::Scale { base, factor } => {
                self.tag(9);
                self.hash_index(*base);
                self.hasher.update(&factor.to_be_bytes());
            }
            IndexExpr::Infer(_) | IndexExpr::Runtime(_) | IndexExpr::Unspecified => {
                self.record_error(
                    "non-canonicalizable index expression in comptime body".to_owned(),
                );
            }
        }
    }

    fn hash_policy_pattern(&mut self, pattern: &HirPolicyPattern) {
        match pattern {
            HirPolicyPattern::Member(sym) => {
                self.tag(1);
                self.hash_sym(*sym);
            }
            HirPolicyPattern::Wildcard => self.tag(2),
            HirPolicyPattern::Or(alts) => {
                self.tag(3);
                self.hash_usize(alts.len());
                for alt in alts {
                    self.hash_policy_pattern(alt);
                }
            }
        }
    }

    fn hash_pattern(&mut self, pattern: &HirPattern) {
        match pattern {
            HirPattern::Wildcard => self.tag(1),
            HirPattern::Binding(def_id, name) => {
                self.tag(2);
                self.bind_local(*def_id);
                self.hash_sym(*name);
            }
            HirPattern::Alias(def_id, name, inner) => {
                self.tag(3);
                self.bind_local(*def_id);
                self.hash_sym(*name);
                self.hash_pattern(inner);
            }
            HirPattern::Variant(def_id, subpatterns) => {
                self.tag(4);
                self.hash_def(*def_id);
                self.hash_usize(subpatterns.len());
                for sub in subpatterns {
                    self.hash_pattern(sub);
                }
            }
            HirPattern::TypeTest {
                ty,
                candidate,
                binding,
            } => {
                self.tag(5);
                self.hash_opt_type(Some(*ty));
                match candidate {
                    Some(def_id) => {
                        self.tag(1);
                        self.hash_def(*def_id);
                    }
                    None => self.tag(0),
                }
                match binding {
                    Some((def_id, name)) => {
                        self.tag(1);
                        self.bind_local(*def_id);
                        self.hash_sym(*name);
                    }
                    None => self.tag(0),
                }
            }
            HirPattern::Family {
                family,
                binding,
                resolved,
            } => {
                self.tag(6);
                match family {
                    HirPatternFamily::Record => self.tag(1),
                    HirPatternFamily::Tensor => self.tag(2),
                }
                match binding {
                    Some((def_id, name)) => {
                        self.tag(1);
                        self.bind_local(*def_id);
                        self.hash_sym(*name);
                    }
                    None => self.tag(0),
                }
                self.hash_opt_type(*resolved);
            }
            HirPattern::Or(alts) => {
                self.tag(7);
                self.hash_usize(alts.len());
                for alt in alts {
                    self.hash_pattern(alt);
                }
            }
            HirPattern::Literal(lit) => {
                self.tag(8);
                self.hash_literal(lit);
            }
            HirPattern::NegatedLiteral(lit) => {
                self.tag(9);
                self.hash_literal(lit);
            }
        }
    }

    fn hash_json_value(&mut self, value: &JsonValue) {
        match value {
            JsonValue::Object(members) => {
                self.tag(1);
                self.hash_usize(members.len());
                for member in members {
                    self.hash_sym(member.key);
                    self.hash_json_value(&member.value);
                }
            }
            JsonValue::Array(items) => {
                self.tag(2);
                self.hash_usize(items.len());
                for item in items {
                    self.hash_json_value(item);
                }
            }
            JsonValue::String(sym) => {
                self.tag(3);
                self.hash_sym(*sym);
            }
            JsonValue::Int(v) => {
                self.tag(4);
                self.hasher.update(&v.to_be_bytes());
            }
            JsonValue::Float(v) => {
                self.tag(5);
                self.hasher.update(&v.to_bits().to_be_bytes());
            }
            JsonValue::Bool(v) => {
                self.tag(6);
                self.tag(u8::from(*v));
            }
            JsonValue::Null => self.tag(7),
        }
    }

    fn hash_object_key(&mut self, key: &HirObjectKey) {
        match key {
            HirObjectKey::Ident(sym) => {
                self.tag(1);
                self.hash_sym(*sym);
            }
            HirObjectKey::String(sym) => {
                self.tag(2);
                self.hash_sym(*sym);
            }
            HirObjectKey::Computed(expr) => {
                self.tag(3);
                self.hash_expr(expr);
            }
            HirObjectKey::Spread(expr) => {
                self.tag(4);
                self.hash_expr(expr);
            }
        }
    }

    fn hash_conversion_target(&mut self, target: &HirConversionTarget) {
        match target {
            HirConversionTarget::Type(ty) => {
                self.tag(1);
                self.hash_opt_type(Some(*ty));
            }
        }
    }

    fn hash_reduction_op(&mut self, op: HirReductionOp) {
        match op {
            HirReductionOp::Sum => self.tag(1),
            HirReductionOp::Product => self.tag(2),
            HirReductionOp::Max => self.tag(3),
            HirReductionOp::Min => self.tag(4),
            HirReductionOp::ArgMax => self.tag(5),
            HirReductionOp::ArgMin => self.tag(6),
            HirReductionOp::All => self.tag(7),
            HirReductionOp::Any => self.tag(8),
            HirReductionOp::Count => self.tag(9),
            HirReductionOp::First => self.tag(10),
            HirReductionOp::Param(sym) => {
                self.tag(11);
                self.hash_sym(sym);
            }
        }
    }

    fn hash_sort_direction(&mut self, dir: HirSortDirection) {
        match dir {
            HirSortDirection::Ascending => self.tag(1),
            HirSortDirection::Descending => self.tag(2),
            HirSortDirection::Param(sym) => {
                self.tag(3);
                self.hash_sym(sym);
            }
        }
    }

    fn hash_param(&mut self, param: &HirParam) {
        self.bind_local(param.def_id);
        self.hash_sym(param.name);
        self.hash_opt_type(Some(param.ty));
        if let Some(default) = &param.default {
            self.tag(1);
            self.hash_expr(default);
        } else {
            self.tag(0);
        }
    }

    fn hash_block(&mut self, block: &HirBlock) {
        self.hash_usize(block.statements.len());
        for stmt in &block.statements {
            self.hash_stmt(stmt);
        }
        if let Some(tail) = &block.expr {
            self.tag(1);
            self.hash_expr(tail);
        } else {
            self.tag(0);
        }
    }

    fn hash_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                self.tag(1);
                self.bind_local(local.def_id);
                self.hash_sym(local.name);
                self.hash_opt_type(local.ty);
                self.tag(u8::from(local.mutable));
                self.tag(u8::from(local.is_await));
                if let Some(init) = &local.init {
                    self.tag(1);
                    self.hash_expr(init);
                } else {
                    self.tag(0);
                }
            }
            HirStatementKind::Expr(expr) => {
                self.tag(2);
                self.hash_expr(expr);
            }
            HirStatementKind::Return(opt) => {
                self.tag(3);
                if let Some(expr) = opt {
                    self.tag(1);
                    self.hash_expr(expr);
                } else {
                    self.tag(0);
                }
            }
            HirStatementKind::ReturnThread(opt) => {
                self.tag(4);
                if let Some(expr) = opt {
                    self.tag(1);
                    self.hash_expr(expr);
                } else {
                    self.tag(0);
                }
            }
            HirStatementKind::ReduceNext(expr) => {
                self.tag(5);
                self.hash_expr(expr);
            }
            HirStatementKind::ReduceStop => self.tag(6),
            HirStatementKind::UnsupportedReduceStop => self.tag(7),
            HirStatementKind::Break(target) => {
                self.tag(8);
                self.hash_control_target(target.as_ref());
            }
            HirStatementKind::Continue(target) => {
                self.tag(9);
                self.hash_control_target(target.as_ref());
            }
            HirStatementKind::Pass => self.tag(10),
            HirStatementKind::IncDec(inc) => {
                self.tag(11);
                let op = format!("{:?}", inc.op);
                self.hash_str(&op);
                self.hash_expr(&inc.target);
            }
            HirStatementKind::Guard(guard) => {
                self.tag(12);
                self.hash_usize(guard.clauses.len());
                for clause in &guard.clauses {
                    self.hash_expr(&clause.cond);
                    self.hash_block(&clause.body);
                }
            }
        }
    }

    fn hash_control_target(&mut self, target: Option<&radix_module::hir::HirControlTarget>) {
        let Some(target) = target else {
            self.tag(0);
            return;
        };
        self.tag(1);
        self.hash_usize(target.coordinates.len());
        for (def_id, sym) in &target.coordinates {
            self.hash_def(*def_id);
            self.hash_sym(*sym);
        }
        match target.target_id {
            None => self.tag(0),
            Some(radix_module::hir::ControlTargetId::Sequential(id, level)) => {
                self.tag(1);
                self.hash_usize(id.0 as usize);
                self.hash_usize(level);
            }
            Some(radix_module::hir::ControlTargetId::Lane(id)) => {
                self.tag(2);
                self.hash_usize(id.0 as usize);
            }
            Some(radix_module::hir::ControlTargetId::Breakable(id)) => {
                self.tag(3);
                self.hash_usize(id.0 as usize);
            }
        }
    }

    fn hash_literal(&mut self, lit: &HirLiteral) {
        match lit {
            HirLiteral::Int(v) => {
                self.tag(1);
                self.hasher.update(&v.to_be_bytes());
            }
            HirLiteral::IntText { value, text } => {
                self.tag(2);
                self.hasher.update(&value.to_be_bytes());
                self.hash_sym(*text);
            }
            HirLiteral::BigInt(digits) => {
                self.tag(3);
                self.hash_str(digits);
            }
            HirLiteral::Infinity => self.tag(4),
            HirLiteral::NaN => self.tag(5),
            HirLiteral::Float(v) => {
                self.tag(6);
                self.hasher.update(&v.to_bits().to_be_bytes());
            }
            HirLiteral::FloatText { value, text, atom } => {
                self.tag(7);
                self.hasher.update(&value.to_bits().to_be_bytes());
                self.hash_sym(*text);
                match atom {
                    Some(a) => {
                        self.tag(1);
                        self.hash_str(&a.glyph().to_string());
                    }
                    None => self.tag(0),
                }
            }
            HirLiteral::String(s) => {
                self.tag(8);
                self.hash_sym(*s);
            }
            HirLiteral::Ascii(s) => {
                self.tag(9);
                self.hash_sym(*s);
            }
            HirLiteral::Bytes(s) => {
                self.tag(10);
                self.hash_sym(*s);
            }
            HirLiteral::JsonValue(v) => {
                self.tag(11);
                self.hash_json_value(v);
            }
            HirLiteral::Regex(pat, flags) => {
                self.tag(12);
                self.hash_sym(*pat);
                if let Some(f) = flags {
                    self.tag(1);
                    self.hash_sym(*f);
                } else {
                    self.tag(0);
                }
            }
            HirLiteral::Bool(b) => {
                self.tag(13);
                self.tag(u8::from(*b));
            }
            HirLiteral::Nil => self.tag(14),
        }
    }

    #[allow(clippy::too_many_lines)] // WHY: exhaustive span-free hash over every HirExpressionKind variant.
    fn hash_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                self.tag(1);
                self.hash_def(*def_id);
            }
            HirExpressionKind::Literal(lit) => {
                self.tag(2);
                self.hash_literal(lit);
            }
            HirExpressionKind::Empty => self.tag(3),
            HirExpressionKind::Binary(op, lhs, rhs) => {
                self.tag(4);
                let op_dbg = format!("{op:?}");
                self.hash_str(&op_dbg);
                self.hash_expr(lhs);
                self.hash_expr(rhs);
            }
            HirExpressionKind::Unary(op, operand) => {
                self.tag(5);
                let op_dbg = format!("{op:?}");
                self.hash_str(&op_dbg);
                self.hash_expr(operand);
            }
            HirExpressionKind::Call(callee, type_args, args, err_arm) => {
                self.tag(6);
                self.hash_expr(callee);
                self.hash_usize(type_args.len());
                for ty in type_args {
                    self.hash_opt_type(Some(*ty));
                }
                self.hash_usize(args.len());
                for arg in args {
                    self.hash_expr(&arg.expr);
                }
                if let Some(arm) = err_arm {
                    self.tag(1);
                    self.hash_def(*arm);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                self.tag(7);
                self.hash_expr(call);
                self.hash_usize(selected_arguments.len());
                for sel in selected_arguments {
                    self.hash_expr(sel);
                }
            }
            HirExpressionKind::MethodCall(recv, method, type_args, args, err_arm) => {
                self.tag(8);
                self.hash_expr(recv);
                self.hash_sym(*method);
                self.hash_usize(type_args.len());
                for ty in type_args {
                    self.hash_opt_type(Some(*ty));
                }
                self.hash_usize(args.len());
                for arg in args {
                    self.hash_expr(&arg.expr);
                }
                if let Some(arm) = err_arm {
                    self.tag(1);
                    self.hash_def(*arm);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::Field(base, field) => {
                self.tag(9);
                self.hash_expr(base);
                self.hash_sym(*field);
            }
            HirExpressionKind::Index(base, idx) => {
                self.tag(10);
                self.hash_expr(base);
                self.hash_expr(idx);
            }
            HirExpressionKind::OptionalChain(base, kind) => {
                self.tag(11);
                self.hash_expr(base);
                match kind {
                    radix_module::hir::HirOptionalChainKind::Member(sym) => {
                        self.tag(1);
                        self.hash_sym(*sym);
                    }
                    radix_module::hir::HirOptionalChainKind::Index(idx) => {
                        self.tag(2);
                        self.hash_expr(idx);
                    }
                    radix_module::hir::HirOptionalChainKind::Call(args) => {
                        self.tag(3);
                        self.hash_usize(args.len());
                        for arg in args {
                            self.hash_expr(&arg.expr);
                        }
                    }
                }
            }
            HirExpressionKind::NonNull(base, kind) => {
                self.tag(12);
                self.hash_expr(base);
                match kind {
                    radix_module::hir::HirNonNullKind::Value => {
                        self.tag(0);
                    }
                    radix_module::hir::HirNonNullKind::Member(sym) => {
                        self.tag(1);
                        self.hash_sym(*sym);
                    }
                    radix_module::hir::HirNonNullKind::Index(idx) => {
                        self.tag(2);
                        self.hash_expr(idx);
                    }
                    radix_module::hir::HirNonNullKind::Call(args) => {
                        self.tag(3);
                        self.hash_usize(args.len());
                        for arg in args {
                            self.hash_expr(&arg.expr);
                        }
                    }
                }
            }
            HirExpressionKind::Block(block) => {
                self.tag(13);
                self.hash_block(block);
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                self.tag(14);
                self.hash_expr(cond);
                self.hash_block(then_block);
                if let Some(catch) = then_catch {
                    self.tag(1);
                    self.hash_block(&catch.body);
                } else {
                    self.tag(0);
                }
                if let Some(el) = else_block {
                    self.tag(1);
                    self.hash_block(el);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::Match {
                scrutinees,
                arms,
                exhaustive,
            } => {
                self.tag(15);
                self.tag(u8::from(*exhaustive));
                self.hash_usize(scrutinees.len());
                for s in scrutinees {
                    self.hash_expr(s);
                }
                self.hash_usize(arms.len());
                for arm in arms {
                    self.hash_usize(arm.patterns.len());
                    for pat in &arm.patterns {
                        self.hash_pattern(pat);
                    }
                    self.hash_expr(&arm.body);
                }
            }
            HirExpressionKind::PolicyDispatch {
                param,
                arms,
                exhaustive,
                ..
            } => {
                self.tag(16);
                self.hash_sym(*param);
                self.tag(u8::from(*exhaustive));
                self.hash_usize(arms.len());
                for arm in arms {
                    self.hash_policy_pattern(&arm.pattern);
                    self.tag(u8::from(arm.is_default));
                    self.hash_expr(&arm.body);
                }
            }
            HirExpressionKind::PolicyTest {
                param,
                member,
                negated,
                ..
            } => {
                self.tag(17);
                self.hash_sym(*param);
                self.hash_sym(*member);
                self.tag(u8::from(*negated));
            }
            HirExpressionKind::For {
                mode,
                binding,
                binding_name,
                iter,
                guard,
                filter,
                body,
                mutable,
                ..
            } => {
                self.tag(18);
                let mode_dbg = format!("{mode:?}");
                self.hash_str(&mode_dbg);
                self.bind_local(*binding);
                self.hash_sym(*binding_name);
                self.tag(u8::from(*mutable));
                self.hash_expr(iter);
                if let Some(g) = guard {
                    self.tag(1);
                    self.hash_expr(&g.cond);
                } else {
                    self.tag(0);
                }
                if let Some(f) = filter {
                    self.tag(1);
                    self.hash_expr(f);
                } else {
                    self.tag(0);
                }
                self.hash_block(body);
            }
            HirExpressionKind::ForLockstep {
                sources,
                bindings,
                guard,
                filter,
                body,
                mutable,
                ..
            } => {
                self.tag(19);
                self.tag(u8::from(*mutable));
                self.hash_usize(sources.len());
                for s in sources {
                    self.hash_expr(s);
                }
                for (def, sym) in bindings {
                    self.bind_local(*def);
                    self.hash_sym(*sym);
                }
                if let Some(g) = guard {
                    self.tag(1);
                    self.hash_expr(&g.cond);
                } else {
                    self.tag(0);
                }
                if let Some(f) = filter {
                    self.tag(1);
                    self.hash_expr(f);
                } else {
                    self.tag(0);
                }
                self.hash_block(body);
            }
            HirExpressionKind::ForFields {
                source,
                name_binding,
                name_binding_name,
                value_binding,
                value_binding_name,
                guard,
                filter,
                authored_body,
                ..
            } => {
                self.tag(20);
                self.hash_expr(source);
                self.bind_local(*name_binding);
                self.hash_sym(*name_binding_name);
                self.bind_local(*value_binding);
                self.hash_sym(*value_binding_name);
                if let Some(g) = guard {
                    self.tag(1);
                    self.hash_expr(&g.cond);
                } else {
                    self.tag(0);
                }
                if let Some(f) = filter {
                    self.tag(1);
                    self.hash_expr(f);
                } else {
                    self.tag(0);
                }
                self.hash_block(authored_body);
            }
            HirExpressionKind::MapFields {
                source,
                binder,
                binder_name,
                name_binding,
                coordinates,
                space_map,
                conversion,
                authored_body,
                ..
            } => {
                self.tag(21);
                self.hash_expr(source);
                self.bind_local(*binder);
                self.hash_sym(*binder_name);
                if *space_map {
                    self.tag(1);
                    if let Some((def, name)) = name_binding {
                        self.tag(1);
                        self.bind_local(*def);
                        self.hash_sym(*name);
                    } else {
                        self.tag(0);
                    }
                    self.hash_usize(coordinates.len());
                    for (def, name) in coordinates {
                        self.bind_local(*def);
                        self.hash_sym(*name);
                    }
                    self.hash_opt_type(*conversion);
                }
                self.hash_block(authored_body);
            }
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                mutable,
            } => {
                self.tag(22);
                self.tag(u8::from(*mutable));
                self.hash_usize(ranges.len());
                for r in ranges {
                    self.hash_expr(r);
                }
                for (def, sym) in bindings {
                    self.bind_local(*def);
                    self.hash_sym(*sym);
                }
                self.hash_block(body);
            }
            HirExpressionKind::Range {
                start,
                end,
                step,
                implied_start,
                descending,
                kind,
                ..
            } => {
                self.tag(23);
                self.hash_expr(start);
                self.hash_expr(end);
                if let Some(s) = step {
                    self.tag(1);
                    self.hash_expr(s);
                } else {
                    self.tag(0);
                }
                self.tag(u8::from(*implied_start));
                self.tag(u8::from(*descending));
                let kind_dbg = format!("{kind:?}");
                self.hash_str(&kind_dbg);
            }
            HirExpressionKind::Assign(lhs, rhs) => {
                self.tag(24);
                self.hash_expr(lhs);
                self.hash_expr(rhs);
            }
            HirExpressionKind::Marked { marker, expr } => {
                self.tag(25);
                let m = format!("{marker:?}");
                self.hash_str(&m);
                self.hash_expr(expr);
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                params,
            } => {
                self.tag(26);
                self.hash_expr(target);
                self.hash_expr(source);
                if let Some(r) = recovery {
                    self.tag(1);
                    self.hash_expr(r);
                } else {
                    self.tag(0);
                }
                for p in params {
                    self.hash_sym(*p);
                }
            }
            HirExpressionKind::Array(elems) => {
                self.tag(27);
                self.hash_usize(elems.len());
                for elem in elems {
                    match elem {
                        radix_module::hir::HirArrayElement::Expr(e) => {
                            self.tag(1);
                            self.hash_expr(e);
                        }
                        radix_module::hir::HirArrayElement::Spread(e) => {
                            self.tag(2);
                            self.hash_expr(e);
                        }
                        radix_module::hir::HirArrayElement::Infer(_) => {
                            self.tag(3);
                        }
                    }
                }
            }
            HirExpressionKind::Struct(def_id, fields) => {
                self.tag(28);
                self.hash_def(*def_id);
                self.hash_usize(fields.len());
                for (name, value) in fields {
                    self.hash_sym(*name);
                    self.hash_expr(value);
                }
            }
            HirExpressionKind::Tuple(elems, opt_tys) => {
                self.tag(29);
                self.hash_usize(elems.len());
                for e in elems {
                    self.hash_expr(e);
                }
                if let Some(tys) = opt_tys {
                    self.tag(1);
                    self.hash_usize(tys.len());
                    for ty in tys {
                        self.hash_opt_type(Some(*ty));
                    }
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::FormatCall(template, args) => {
                self.tag(30);
                self.hash_sym(*template);
                self.hash_usize(args.len());
                for arg in args {
                    self.hash_expr(arg);
                }
            }
            HirExpressionKind::ReadLine => self.tag(31),
            HirExpressionKind::Comptime(inner) => {
                self.tag(32);
                self.hash_expr(inner);
            }
            HirExpressionKind::Embed(sym) => {
                self.tag(33);
                self.hash_sym(*sym);
            }
            HirExpressionKind::Assert(cond, msg) => {
                self.tag(34);
                self.hash_expr(cond);
                if let Some(m) = msg {
                    self.tag(1);
                    self.hash_expr(m);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::Panic(inner) => {
                self.tag(35);
                self.hash_expr(inner);
            }
            HirExpressionKind::Throw(inner) => {
                self.tag(36);
                self.hash_expr(inner);
            }
            HirExpressionKind::Handled { body, catch } => {
                self.tag(37);
                self.hash_block(body);
                self.hash_block(&catch.body);
            }
            HirExpressionKind::Trap(block) => {
                self.tag(38);
                self.hash_block(block);
            }
            HirExpressionKind::CallDefault {
                body,
                default,
                err_ty,
            } => {
                self.tag(39);
                self.hash_block(body);
                self.hash_expr(default);
                self.hash_opt_type(*err_ty);
            }
            HirExpressionKind::Closure(params, ret_ty, err_ty, body) => {
                self.tag(40);
                self.hash_usize(params.len());
                for p in params {
                    self.hash_param(p);
                }
                self.hash_opt_type(*ret_ty);
                self.hash_opt_type(*err_ty);
                self.hash_expr(body);
            }
            HirExpressionKind::LegacySuspend(inner) => {
                self.tag(41);
                self.hash_expr(inner);
            }
            HirExpressionKind::ReturnAwait(inner) => {
                self.tag(42);
                self.hash_expr(inner);
            }
            HirExpressionKind::Await(inner) => {
                self.tag(43);
                self.hash_expr(inner);
            }
            HirExpressionKind::Yield(inner) => {
                self.tag(44);
                self.hash_expr(inner);
            }
            HirExpressionKind::Ascribe {
                source,
                target,
                entries,
            } => {
                self.tag(45);
                self.hash_expr(source);
                self.hash_opt_type(Some(*target));
                if let Some(fields) = entries {
                    self.tag(1);
                    self.hash_usize(fields.len());
                    for field in fields {
                        self.hash_object_key(&field.key);
                        if let Some(val) = &field.value {
                            self.tag(1);
                            self.hash_expr(val);
                        } else {
                            self.tag(0);
                        }
                    }
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::Conversion {
                source,
                target,
                params,
                recovery,
                ..
            } => {
                self.tag(46);
                self.hash_expr(source);
                self.hash_conversion_target(target);
                for p in params {
                    self.hash_sym(*p);
                }
                if let Some(r) = recovery {
                    self.tag(1);
                    self.hash_expr(r);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::Widen { operand, from, to } => {
                self.tag(47);
                self.hash_expr(operand);
                self.hash_opt_type(Some(*from));
                self.hash_opt_type(Some(*to));
            }
            HirExpressionKind::Route { route, opener } => {
                self.tag(48);
                self.hash_sym(*route);
                if let Some(op) = opener {
                    self.tag(1);
                    self.hash_expr(op);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::Ref(kind, inner) => {
                self.tag(49);
                let k_dbg = format!("{kind:?}");
                self.hash_str(&k_dbg);
                self.hash_expr(inner);
            }
            HirExpressionKind::Deref(inner) => {
                self.tag(50);
                self.hash_expr(inner);
            }
            HirExpressionKind::TypeCheck { positive, expr, ty } => {
                self.tag(51);
                self.tag(u8::from(*positive));
                self.hash_expr(expr);
                self.hash_opt_type(Some(*ty));
            }
            HirExpressionKind::CopyInto { target, value } => {
                self.tag(52);
                self.hash_expr(target);
                self.hash_expr(value);
            }
            HirExpressionKind::SinkInto { sink, item } => {
                self.tag(53);
                self.hash_expr(sink);
                self.hash_expr(item);
            }
            HirExpressionKind::Format { value, spec } => {
                self.tag(54);
                self.hash_expr(value);
                self.hash_sym(*spec);
            }
            HirExpressionKind::Error => self.tag(55),
            HirExpressionKind::Reduction {
                op,
                source,
                group,
                filter,
                body,
                identity,
                ..
            } => {
                self.tag(56);
                self.hash_reduction_op(*op);
                self.hash_expr(source);
                if let Some(g) = group {
                    self.tag(1);
                    self.hash_expr(g);
                } else {
                    self.tag(0);
                }
                if let Some(f) = filter {
                    self.tag(1);
                    self.hash_expr(f);
                } else {
                    self.tag(0);
                }
                if let Some(b) = body {
                    self.tag(1);
                    self.hash_block(b);
                } else {
                    self.tag(0);
                }
                if let Some(id) = identity {
                    self.tag(1);
                    self.hash_expr(id);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::CarriedReduction { init, walk, .. } => {
                self.tag(57);
                self.hash_expr(init);
                self.hash_expr(walk);
            }
            HirExpressionKind::CarriedReduce {
                init, levels, nest, ..
            } => {
                self.tag(58);
                self.hash_expr(init);
                self.hash_usize(*levels);
                self.hash_expr(nest);
            }
            HirExpressionKind::Scan {
                op,
                total,
                source,
                group,
                order,
                body,
                ..
            } => {
                self.tag(59);
                self.hash_reduction_op(*op);
                let tot_dbg = format!("{total:?}");
                self.hash_str(&tot_dbg);
                self.hash_sort_direction(*order);
                self.hash_expr(source);
                if let Some(g) = group {
                    self.tag(1);
                    self.hash_expr(g);
                } else {
                    self.tag(0);
                }
                self.hash_block(body);
            }
            HirExpressionKind::Sort {
                direction,
                source_mode,
                source,
                body,
                mutable,
                ..
            } => {
                self.tag(60);
                self.hash_sort_direction(*direction);
                let mode_dbg = format!("{source_mode:?}");
                self.hash_str(&mode_dbg);
                self.tag(u8::from(*mutable));
                self.hash_expr(source);
                if let Some(b) = body {
                    self.tag(1);
                    self.hash_block(b);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::SortKeys {
                source_mode,
                source,
                keys,
                range,
            } => {
                self.tag(66);
                let mode_dbg = format!("{source_mode:?}");
                self.hash_str(&mode_dbg);
                self.hash_expr(source);
                self.hash_usize(keys.len());
                for key in keys {
                    self.hash_sym(key.name);
                    self.hash_str(key.direction.glyph());
                }
                if let Some(range) = range {
                    self.tag(1);
                    let mode_dbg = format!("{:?}", range.mode);
                    self.hash_str(&mode_dbg);
                    self.hash_expr(&range.expr);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::ShapedCompare(cmp) => {
                self.tag(61);
                match cmp.op {
                    ShapedCompareOp::Below => self.tag(1),
                    ShapedCompareOp::BelowEq => self.tag(2),
                    ShapedCompareOp::Above => self.tag(3),
                    ShapedCompareOp::AboveEq => self.tag(4),
                }
                match cmp.ty.family {
                    ShapedFamily::Tensor => self.tag(1),
                    ShapedFamily::Vector => self.tag(2),
                    ShapedFamily::Matrix => self.tag(3),
                }
                self.hash_opt_type(Some(cmp.ty.element));
                self.hash_index(cmp.ty.shape);
                match cmp.operands.broadcast() {
                    ShapedCompareBroadcast::Shapes => self.tag(1),
                    ShapedCompareBroadcast::ShapeScalar => self.tag(2),
                    ShapedCompareBroadcast::ScalarShape => self.tag(3),
                }
                self.hash_expr(cmp.operands.left());
                self.hash_expr(cmp.operands.right());
            }
            HirExpressionKind::ShapedConversion(conv) => {
                self.tag(62);
                self.hash_expr(&conv.source);
                self.hash_opt_type(Some(conv.target_element));
                self.hash_usize(conv.params.len());
                for p in &conv.params {
                    self.hash_sym(*p);
                }
                if let Some(r) = &conv.recovery {
                    self.tag(1);
                    self.hash_expr(r);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::ShapedConversionAssign(conv) => {
                self.tag(63);
                self.hash_expr(&conv.target);
                self.hash_expr(&conv.source);
                self.hash_usize(conv.params.len());
                for p in &conv.params {
                    self.hash_sym(*p);
                }
                if let Some(r) = &conv.recovery {
                    self.tag(1);
                    self.hash_expr(r);
                } else {
                    self.tag(0);
                }
            }
            HirExpressionKind::PointConstruct { target, fields, .. } => {
                self.tag(64);
                self.hash_opt_type(Some(*target));
                self.hash_usize(fields.len());
                for field in fields {
                    match &field.key {
                        radix_module::hir::HirObjectKey::Ident(s) => {
                            self.tag(1);
                            self.hash_sym(*s);
                        }
                        radix_module::hir::HirObjectKey::String(s) => {
                            self.tag(2);
                            self.hash_sym(*s);
                        }
                        radix_module::hir::HirObjectKey::Computed(e) => {
                            self.tag(3);
                            self.hash_expr(e);
                        }
                        radix_module::hir::HirObjectKey::Spread(e) => {
                            self.tag(4);
                            self.hash_expr(e);
                        }
                    }
                    if let Some(value) = &field.value {
                        self.tag(1);
                        self.hash_expr(value);
                    } else {
                        self.tag(0);
                    }
                }
            }
            HirExpressionKind::SpaceSpecialize { space } => {
                self.tag(65);
                self.hash_space_expr(space);
            }
        }
    }

    fn hash_space_expr(&mut self, space: &radix_module::hir::HirSpaceExpr) {
        use radix_module::hir::HirSpaceExprKind;
        use radix_types::AppliedArg;
        match &space.kind {
            HirSpaceExprKind::Named { def_id, path } => {
                self.tag(1);
                self.tag(u8::from(def_id.is_some()));
                if let Some(def_id) = def_id {
                    self.hash_def(*def_id);
                }
                self.hash_usize(path.len());
                for segment in path {
                    self.hash_sym(*segment);
                }
            }
            HirSpaceExprKind::Paren(inner) => {
                self.tag(2);
                self.hash_space_expr(inner);
            }
            HirSpaceExprKind::Apply { base, args } => {
                self.tag(8);
                self.hash_space_expr(base);
                self.hash_usize(args.len());
                for arg in args {
                    self.hash_expr(arg);
                }
            }
            HirSpaceExprKind::Binder {
                op,
                binder_def_id,
                binder,
                binder_span,
                domain,
                body,
            } => {
                self.tag(9);
                self.tag(match op {
                    radix_module::syntax::SpaceBinderOp::Sum => 0,
                    radix_module::syntax::SpaceBinderOp::Product => 1,
                });
                self.hash_def(*binder_def_id);
                self.hash_sym(*binder);
                self.hash_usize(binder_span.start as usize);
                self.hash_usize(binder_span.end as usize);
                self.hash_space_expr(domain);
                self.hash_space_expr(body);
            }
            HirSpaceExprKind::Specialize { base, args } => {
                self.tag(3);
                self.hash_space_expr(base);
                self.hash_usize(args.len());
                for arg in args {
                    match arg {
                        AppliedArg::Type(ty) => {
                            self.tag(1);
                            self.hash_opt_type(Some(*ty));
                        }
                        AppliedArg::Size(idx) => {
                            self.tag(2);
                            self.hash_index(*idx);
                        }
                        AppliedArg::Policy(policy) => {
                            self.tag(3);
                            self.hash_str(&format!("{policy:?}"));
                        }
                    }
                }
            }
            HirSpaceExprKind::Refine { base, constraints } => {
                self.tag(4);
                self.hash_space_expr(base);
                self.hash_usize(constraints.len());
                for constraint in constraints {
                    self.hash_expr(&constraint.predicate);
                }
            }
            HirSpaceExprKind::Binary { left, op, right } => {
                self.tag(5);
                self.hash_space_expr(left);
                self.tag(*op as u8);
                self.hash_space_expr(right);
            }
            HirSpaceExprKind::Mapping { domain, codomain } => {
                self.tag(6);
                self.hash_space_expr(domain);
                self.hash_space_expr(codomain);
            }
            HirSpaceExprKind::Relation { left, right } => {
                self.tag(7);
                self.hash_space_expr(left);
                self.hash_space_expr(right);
            }
        }
    }
}

#[cfg(test)]
#[path = "comptime_reads_test.rs"]
mod comptime_reads_test;
