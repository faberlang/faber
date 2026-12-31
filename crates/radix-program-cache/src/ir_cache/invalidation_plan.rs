//! Dependency-ordered IR cache invalidation planner and clean-build audit evaluator.
//!
//! Predicts per-unit, per-stage reuse **without serving cached answers**, exposing unsafe
//! predictions before frontend skipping is enabled. Providers are walked strictly before
//! consumers over the resolved import graph, preserving cycle errors and failing closed on
//! incomplete evidence, unknown body reads, live-provider requirements, or unsupported seams.
//!
//! Distinct invalidation classes are tracked explicitly:
//!
//! - Raw source changes ([`InvalidationReason::SourceChanged`]).
//! - Exported semantic fact changes via [`DigestFreshness`] / [`DeclarationSummary`]
//!   ([`InvalidationReason::ExportedFactsChanged`]).
//! - Retained payload dependency changes via [`ResolvedImportContract`], [`ProviderCarriageMode`],
//!   and embedded external library edges
//!   ([`InvalidationReason::RetainedPayloadDependencyChanged`],
//!   [`InvalidationReason::ExternalImplementationChanged`]).
//! - Unknown body reads, live-provider requirements, unprovable digests, unsupported import seams,
//!   and cycles (always forcing a conservative miss).
//!
//! Two stages are predicted separately for each logical unit:
//!
//! - [`PlanStage::FrontendAnalysis`]: declaration-only semantic analysis reuse (exported surface,
//!   namespace exports, diagnostics, and own HIR semantics).
//! - [`PlanStage::TransportSerialization`]: retained transport payload reuse (raw source,
//!   `portable_hir_import_digests`, import contract, embedded external providers, and transitive
//!   local carried providers when [`ProviderCarriageMode::IncludeCarried`] is active).
//!
//! Fresh compilation ([`crate::analyze::analyze_package`]) remains the sole authority. Use
//! [`audit_plan_against_fresh_builds`] to compare predictions against two independent fresh builds
//! and record `false_positives` separately from `conservative_misses`.
//!
//! These plans stay strictly internal to `ir_cache` and do not alter public `.fab` markers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;

use radix_module::diagnostics::Severity;
use radix_module::hir::{HirItemKind, HirModule};
use radix_module::lexer::Interner;
use serde::{Deserialize, Serialize};

use super::comptime_reads::{
    ComptimeReadManifest, ComptimeReadValidity, ComptimeReuseVerdict, DownstreamFoldVerdict,
    DownstreamInvalidationReason, decide_downstream_after_republish,
    evaluate_comptime_reuse_from_manifests,
};
use super::declaration_summary::{DeclarationSummary, LiveProviderRequirement, SummaryEligibility};
use super::import_contract::{
    ContractAccessSeam, ContractVisibilityTier, ImportContractEligibility, ResolvedImportContract,
    UnsupportedSeamReason,
};
use super::input_fingerprint::{
    InputMismatchReason, InputRevalidationOutcome, PackageInputFingerprint,
};
use super::semantic_digest::{DigestFreshness, compute_semantic_digest};
use super::{
    LogicalModuleId, PackageInstanceId, ProviderCarriageMode, Sha256Hex, hash_len_prefixed_str,
    normalize_source_path,
};
use crate::analyze::{AnalyzedProgram, ModuleId};
use crate::library::{
    LibraryInterfaceCache, library_cached_analysis, library_cached_file_interface,
};

/// Schema version of the internal v1 invalidation plan payload.
pub const INVALIDATION_PLAN_SCHEMA_VERSION: u32 = 1;

const FRONTEND_GT_DOMAIN_V1: &[u8] = b"faber.ir-cache.invalidation-gt.frontend.v1\0";
const TRANSPORT_GT_DOMAIN_V1: &[u8] = b"faber.ir-cache.invalidation-gt.transport.v1\0";
const UNPROVABLE_IFACE_DOMAIN_V1: &[u8] = b"faber.ir-cache.invalidation-gt.iface-raw.v1\0";

/// Stage for which the planner emits a hit or miss prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStage {
    /// Declaration-only semantic analysis reuse (exported facts, namespaces, diagnostics).
    FrontendAnalysis,
    /// Retained payload reuse (raw source, import contract, portable digests, carried providers).
    TransportSerialization,
}

impl PlanStage {
    /// Canonical lowercase label for this stage.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FrontendAnalysis => "frontend_analysis",
            Self::TransportSerialization => "transport_serialization",
        }
    }
}

/// Ownership category of a node in a [`PackagePlanSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitKind {
    /// Module owned by the root package.
    LocalModule,
    /// External library provider module resolved outside the root package.
    ExternalLibrary,
}

/// Typed reason explaining why a unit/stage prediction is a miss.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum InvalidationReason {
    /// Unit had no matching entry in the baseline snapshot.
    NoBaselineSnapshot,
    /// Unit's own raw source bytes changed.
    SourceChanged,
    /// Unit's raw source digest was unavailable in baseline or current snapshot.
    SourceDigestMissing,
    /// A direct provider's provable exported semantic facts changed.
    ExportedFactsChanged {
        /// Provider logical module whose exported facts changed.
        provider: LogicalModuleId,
    },
    /// A dependency changed in a way affecting retained payload bytes.
    RetainedPayloadDependencyChanged {
        /// Provider logical module affecting the retained payload.
        provider: LogicalModuleId,
    },
    /// An external library provider's implementation changed even if its signature matched.
    ExternalImplementationChanged {
        /// External library provider logical module whose implementation changed.
        provider: LogicalModuleId,
    },
    /// The consumer's resolved import contract digest changed.
    ImportContractChanged,
    /// Local unit lacked a captured import contract digest.
    ImportContractMissing,
    /// `portable_hir_import_digests` was unavailable (`None`) on a local unit.
    PortableImportDigestsUnavailable,
    /// `portable_hir_import_digests` differed from baseline.
    PortableImportDigestsChanged,
    /// Effective carriage mode differed between baseline and current snapshots.
    CarriageModeChanged {
        /// Previous carriage mode.
        baseline: ProviderCarriageMode,
        /// Current carriage mode.
        current: ProviderCarriageMode,
    },
    /// Effective policy fingerprint digest differed or was incomplete.
    PolicyFingerprintChanged,
    /// Package-level input fingerprint reported a mismatch requiring invalidation.
    InputFingerprintChanged {
        /// Deterministic summary of the mismatch.
        detail: String,
    },
    /// A package-level unsupported seam conservatively invalidated the plan.
    UnsupportedPackageSeam {
        /// Human-readable seam description.
        detail: String,
    },
    /// An import contract carried unsupported seams, missing targets, or ambiguous bindings.
    UnsupportedImportSeam {
        /// Sorted, deduplicated unsupported seam reasons.
        reasons: Vec<UnsupportedSeamReason>,
    },
    /// This unit or a dependency requires live-provider bodies.
    LiveProviderRequired {
        /// Module requiring live provider facts.
        unit: LogicalModuleId,
        /// Sorted, deduplicated live-provider requirements.
        reasons: Vec<LiveProviderRequirement>,
    },
    /// Semantic freshness digest could not be proven.
    UnprovableSemanticDigest {
        /// Module whose semantic digest was unprovable.
        unit: LogicalModuleId,
        /// Fail-closed reason reported by `semantic_digest`.
        detail: String,
    },
    /// An unknown body read (such as deferred `praefixum` evaluation) prevented safe skipping.
    UnknownBodyRead {
        /// Module performing or transitively requiring the unknown body read.
        unit: LogicalModuleId,
        /// Description of the body read requirement.
        detail: String,
    },
    /// A resolved dependency edge targeted a provider absent from the current snapshot.
    MissingDependencyFacts {
        /// Missing provider logical module.
        provider: LogicalModuleId,
    },
    /// The unit belongs to or transitively depends on an import cycle.
    CycleDetected {
        /// Deterministic cycle path (closing node repeated at end when available).
        cycle: Vec<LogicalModuleId>,
    },
    /// Provider missed and could not prove unchanged exported facts.
    ConservativePropagatedMiss {
        /// Upstream provider whose reuse could not be proven.
        provider: LogicalModuleId,
    },
}

impl fmt::Display for InvalidationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoBaselineSnapshot => f.write_str("no baseline snapshot"),
            Self::SourceChanged => f.write_str("own source changed"),
            Self::SourceDigestMissing => f.write_str("own source digest missing"),
            Self::ExportedFactsChanged { provider } => {
                write!(
                    f,
                    "exported facts changed in `{}`",
                    provider.canonical_label()
                )
            }
            Self::RetainedPayloadDependencyChanged { provider } => {
                write!(
                    f,
                    "retained payload dependency changed in `{}`",
                    provider.canonical_label()
                )
            }
            Self::ExternalImplementationChanged { provider } => {
                write!(
                    f,
                    "external implementation changed in `{}`",
                    provider.canonical_label()
                )
            }
            Self::ImportContractChanged => f.write_str("resolved import contract changed"),
            Self::ImportContractMissing => f.write_str("resolved import contract missing"),
            Self::PortableImportDigestsUnavailable => {
                f.write_str("portable HIR import digests unavailable")
            }
            Self::PortableImportDigestsChanged => {
                f.write_str("portable HIR import digests changed")
            }
            Self::CarriageModeChanged { baseline, current } => {
                write!(f, "carriage mode changed ({baseline:?} -> {current:?})")
            }
            Self::PolicyFingerprintChanged => f.write_str("effective policy fingerprint changed"),
            Self::InputFingerprintChanged { detail } => {
                write!(f, "package input fingerprint changed: {detail}")
            }
            Self::UnsupportedPackageSeam { detail } => {
                write!(f, "unsupported package seam: {detail}")
            }
            Self::UnsupportedImportSeam { reasons } => {
                write!(f, "unsupported import seam ({} reason(s))", reasons.len())
            }
            Self::LiveProviderRequired { unit, reasons } => {
                write!(
                    f,
                    "live provider required by `{}` ({} reason(s))",
                    unit.canonical_label(),
                    reasons.len()
                )
            }
            Self::UnprovableSemanticDigest { unit, detail } => {
                write!(
                    f,
                    "unprovable semantic digest on `{}`: {detail}",
                    unit.canonical_label()
                )
            }
            Self::UnknownBodyRead { unit, detail } => {
                write!(
                    f,
                    "unknown body read on `{}`: {detail}",
                    unit.canonical_label()
                )
            }
            Self::MissingDependencyFacts { provider } => {
                write!(
                    f,
                    "missing dependency facts for `{}`",
                    provider.canonical_label()
                )
            }
            Self::CycleDetected { cycle } => {
                let labels: Vec<String> =
                    cycle.iter().map(LogicalModuleId::canonical_label).collect();
                write!(f, "import cycle detected: {}", labels.join(" -> "))
            }
            Self::ConservativePropagatedMiss { provider } => {
                write!(
                    f,
                    "conservative propagated miss from `{}`",
                    provider.canonical_label()
                )
            }
        }
    }
}

/// Reuse prediction for one unit at one stage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case", deny_unknown_fields)]
pub enum StagePrediction {
    /// Reuse is predicted safe at this stage (never served directly by the planner).
    Hit,
    /// Reuse is predicted unsafe; stage must execute fresh work.
    Miss {
        /// Sorted, deduplicated list of reasons forcing the miss.
        reasons: Vec<InvalidationReason>,
    },
}

impl StagePrediction {
    /// Returns `true` when reuse is predicted safe.
    #[must_use]
    pub const fn is_hit(&self) -> bool {
        matches!(self, Self::Hit)
    }

    /// Borrow all miss reasons, or an empty slice on a hit.
    #[must_use]
    pub fn reasons(&self) -> &[InvalidationReason] {
        match self {
            Self::Hit => &[],
            Self::Miss { reasons } => reasons,
        }
    }

    fn from_reasons(mut reasons: Vec<InvalidationReason>) -> Self {
        reasons.sort();
        reasons.dedup();
        if reasons.is_empty() {
            Self::Hit
        } else {
            Self::Miss { reasons }
        }
    }
}

/// One resolved dependency edge from a consumer unit to a provider unit.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedDependencyEdge {
    /// Local binding name or expanded closure slot key.
    pub binding: String,
    /// Resolved canonical target module identity.
    pub target: LogicalModuleId,
    /// Same-package or cross-package access seam.
    pub access_seam: ContractAccessSeam,
    /// `true` when the consumer's retained transport payload embeds this provider's payload
    /// (for example external library providers even under [`ProviderCarriageMode::OmitCarried`]).
    pub embedded_payload: bool,
}

/// Per-unit facts supplied to [`plan_invalidation`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitSnapshot {
    /// Canonical logical module identity.
    pub module: LogicalModuleId,
    /// Root-package module or external library provider.
    pub kind: UnitKind,
    /// Full content SHA-256 of the unit's raw source (`None` forces a conservative miss).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_digest: Option<Sha256Hex>,
    /// Fail-closed semantic digest over this unit's exported declaration summary.
    pub semantic_freshness: DigestFreshness,
    /// Eligibility classification from this unit's [`DeclarationSummary`].
    pub summary_eligibility: SummaryEligibility,
    /// Canonical digest of this unit's [`ResolvedImportContract`], when captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import_contract_digest: Option<Sha256Hex>,
    /// Eligibility classification of this unit's [`ResolvedImportContract`], when captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import_contract_eligibility: Option<ImportContractEligibility>,
    /// Direct imported-interface digests captured during analysis (`None` fails closed for
    /// transport reuse on local modules).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub portable_hir_import_digests: Option<Vec<String>>,
    /// Resolved provider dependencies in deterministic order.
    pub dependencies: Vec<ResolvedDependencyEdge>,
    /// Unknown body reads detected on this unit (for example deferred `praefixum` evaluation).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknown_body_reads: Vec<String>,
    /// Optional tracked linked compile-time read closure and republished folded facts (`G1`, #345).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comptime_reads: Option<ComptimeReadManifest>,
    /// Canonical SHA-256 digest over domain/predicate/method bodies of `spatium` items in this unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space_bodies_digest: Option<Sha256Hex>,
    /// Sorted public export names produced by this unit.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub export_names: Vec<String>,
    /// Namespace export visibility surface observed by this unit.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub namespace_exports: BTreeMap<String, BTreeMap<String, ContractVisibilityTier>>,
}

impl UnitSnapshot {
    /// Populate `import_contract_digest` and `import_contract_eligibility` from a captured
    /// [`ResolvedImportContract`].
    pub fn set_import_contract(&mut self, contract: &ResolvedImportContract) {
        self.import_contract_digest = Some(contract.digest.clone());
        self.import_contract_eligibility = Some(contract.eligibility.clone());
    }
}

/// Complete package-level snapshot of one build input state passed to [`plan_invalidation`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackagePlanSnapshot {
    /// Snapshot schema version ([`INVALIDATION_PLAN_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Root package instance identity.
    pub package: PackageInstanceId,
    /// Effective provider carriage mode for retained transport payloads.
    pub carriage_mode: ProviderCarriageMode,
    /// Optional effective policy fingerprint digest (`#327`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_fingerprint_digest: Option<Sha256Hex>,
    /// Optional package input fingerprint (`#326`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_fingerprint: Option<PackageInputFingerprint>,
    /// Local and external library units keyed by canonical [`LogicalModuleId`].
    pub units: BTreeMap<LogicalModuleId, UnitSnapshot>,
    /// Externally detected cycle paths preserved verbatim alongside graph-derived cycles.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cycle_errors: Vec<Vec<LogicalModuleId>>,
    /// Package-level unsupported seams forcing conservative misses across all units.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unsupported_package_seams: Vec<String>,
}

/// Stage-by-stage reuse prediction and diagnostics for a single unit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitPlan {
    /// Canonical logical module identity.
    pub module: LogicalModuleId,
    /// Root-package module or external library provider.
    pub kind: UnitKind,
    /// Position in the planner's provider-before-consumer traversal order.
    pub topological_index: usize,
    /// Whether this unit's own source digest changed relative to baseline.
    pub source_changed: bool,
    /// Whether this unit's exported semantic facts changed (or could not be proven unchanged).
    pub exported_facts_changed: bool,
    /// Whether this unit's exported semantic facts were provable in both baseline and current.
    pub exported_facts_provable: bool,
    /// Whether this unit's retained payload bytes changed relative to baseline.
    pub retained_payload_changed: bool,
    /// Whether this unit belongs to or depends on an import cycle.
    pub in_cycle: bool,
    /// Reuse prediction for [`PlanStage::FrontendAnalysis`].
    pub frontend_analysis: StagePrediction,
    /// Reuse prediction for [`PlanStage::TransportSerialization`].
    pub transport_serialization: StagePrediction,
}

/// Aggregate hit/miss counts across an [`InvalidationPlan`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanSummary {
    /// Total number of units evaluated.
    pub total_units: usize,
    /// Units predicted reusable at [`PlanStage::FrontendAnalysis`].
    pub frontend_hits: usize,
    /// Units predicted invalidated at [`PlanStage::FrontendAnalysis`].
    pub frontend_misses: usize,
    /// Units predicted reusable at [`PlanStage::TransportSerialization`].
    pub transport_hits: usize,
    /// Units predicted invalidated at [`PlanStage::TransportSerialization`].
    pub transport_misses: usize,
    /// Units invalidated due to participating in or depending on an import cycle.
    pub cycle_affected_units: usize,
}

/// Complete invalidation plan emitted without serving any cached answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InvalidationPlan {
    /// Plan schema version ([`INVALIDATION_PLAN_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Root package instance identity.
    pub package: PackageInstanceId,
    /// Effective provider carriage mode evaluated.
    pub carriage_mode: ProviderCarriageMode,
    /// Exact provider-before-consumer traversal order walked by the planner.
    pub topological_order: Vec<LogicalModuleId>,
    /// Preserved and graph-detected import cycles (sorted deterministically).
    pub cycles: Vec<Vec<LogicalModuleId>>,
    /// Per-unit predictions keyed by canonical [`LogicalModuleId`].
    pub units: BTreeMap<LogicalModuleId, UnitPlan>,
    /// Aggregate summary counts.
    pub summary: PlanSummary,
}

impl InvalidationPlan {
    /// Encode this plan as deterministic canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns a JSON serialization error string if encoding fails.
    pub fn to_canonical_json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|err| err.to_string())
    }
}

/// Ground-truth stage digests extracted from an independent fresh [`AnalyzedProgram`] build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitGroundTruth {
    /// Canonical logical module identity.
    pub module: LogicalModuleId,
    /// Unit ownership category.
    pub kind: UnitKind,
    /// Declaration-only frontend output digest (semantic surface, export names, namespace
    /// exports, own diagnostics, and own normalized HIR declarations).
    pub frontend_output_digest: Sha256Hex,
    /// Retained transport payload digest matching the snapshot's [`ProviderCarriageMode`].
    pub transport_output_digest: Sha256Hex,
}

/// Classification of one predicted stage verdict against independent fresh builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditOutcome {
    /// Predicted Hit and fresh builds produced identical stage output.
    TrueHit,
    /// Predicted Miss and fresh builds produced different stage output.
    TrueMiss,
    /// Predicted Miss even though fresh builds produced identical stage output (safe overhead).
    ConservativeMiss,
    /// Predicted Hit even though fresh builds produced different stage output (UNSAFE!).
    FalsePositive,
}

/// Aggregate audit counters for one stage.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageAuditCounts {
    /// Safe predicted hits verified identical against fresh builds.
    pub true_hits: usize,
    /// Accurate predicted misses where fresh builds actually differed.
    pub true_misses: usize,
    /// Safe but unnecessary misses where fresh builds stayed identical.
    pub conservative_misses: usize,
    /// Unsafe predicted hits where fresh builds actually differed.
    pub false_positives: usize,
}

impl StageAuditCounts {
    fn record(&mut self, outcome: AuditOutcome) {
        match outcome {
            AuditOutcome::TrueHit => self.true_hits += 1,
            AuditOutcome::TrueMiss => self.true_misses += 1,
            AuditOutcome::ConservativeMiss => self.conservative_misses += 1,
            AuditOutcome::FalsePositive => self.false_positives += 1,
        }
    }
}

/// Per-unit comparison between an [`InvalidationPlan`] and two fresh builds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitAuditEntry {
    /// Canonical logical module identity.
    pub module: LogicalModuleId,
    /// Unit ownership category.
    pub kind: UnitKind,
    /// Audit verdict for [`PlanStage::FrontendAnalysis`].
    pub frontend_outcome: AuditOutcome,
    /// Audit verdict for [`PlanStage::TransportSerialization`].
    pub transport_outcome: AuditOutcome,
    /// Miss reasons emitted by the planner for [`PlanStage::FrontendAnalysis`].
    pub frontend_reasons: Vec<InvalidationReason>,
    /// Miss reasons emitted by the planner for [`PlanStage::TransportSerialization`].
    pub transport_reasons: Vec<InvalidationReason>,
}

/// Audit report comparing predicted reuse against independent fresh builds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditReport {
    /// Counts for [`PlanStage::FrontendAnalysis`].
    pub frontend: StageAuditCounts,
    /// Counts for [`PlanStage::TransportSerialization`].
    pub transport: StageAuditCounts,
    /// Combined false-positive count across both stages (must be `0` for a sound planner).
    pub total_false_positives: usize,
    /// Combined conservative-miss count across both stages.
    pub total_conservative_misses: usize,
    /// Sorted unique units carrying at least one false positive.
    pub false_positive_units: Vec<LogicalModuleId>,
    /// Sorted unique units carrying at least one conservative miss.
    pub conservative_miss_units: Vec<LogicalModuleId>,
    /// Per-unit audit outcomes keyed by canonical [`LogicalModuleId`].
    pub units: BTreeMap<LogicalModuleId, UnitAuditEntry>,
}

/// Plan per-unit, per-stage invalidation in provider-before-consumer order without serving any
/// cached answers.
#[must_use]
pub fn plan_invalidation(
    baseline: Option<&PackagePlanSnapshot>,
    current: &PackagePlanSnapshot,
) -> InvalidationPlan {
    let (topological_order, detected_cycles) = compute_topological_order_and_cycles(current);
    let mut cycles = current.cycle_errors.clone();
    cycles.extend(detected_cycles);
    cycles.sort();
    cycles.dedup();

    let mut cycle_membership: BTreeMap<LogicalModuleId, Vec<LogicalModuleId>> = BTreeMap::new();
    for cycle in &cycles {
        for member in cycle {
            cycle_membership
                .entry(member.clone())
                .or_insert_with(|| cycle.clone());
        }
    }

    let (package_frontend_reasons, package_transport_reasons) =
        collect_package_global_reasons(baseline, current);

    let mut plans: BTreeMap<LogicalModuleId, UnitPlan> = BTreeMap::new();
    let mut summary = PlanSummary::default();

    for (topological_index, unit_id) in topological_order.iter().enumerate() {
        let Some(cur_unit) = current.units.get(unit_id) else {
            continue;
        };
        let base_unit = baseline.and_then(|snap| snap.units.get(unit_id));

        let mut frontend_reasons = package_frontend_reasons.clone();
        let mut transport_reasons = package_transport_reasons.clone();
        let mut in_cycle = false;
        let mut cycle_witness: Option<Vec<LogicalModuleId>> = None;

        if let Some(cycle) = cycle_membership.get(unit_id) {
            in_cycle = true;
            cycle_witness = Some(cycle.clone());
            frontend_reasons.push(InvalidationReason::CycleDetected {
                cycle: cycle.clone(),
            });
            transport_reasons.push(InvalidationReason::CycleDetected {
                cycle: cycle.clone(),
            });
        }

        if base_unit.is_none() {
            frontend_reasons.push(InvalidationReason::NoBaselineSnapshot);
            transport_reasons.push(InvalidationReason::NoBaselineSnapshot);
        }

        let source_changed = match (
            base_unit.and_then(|u| u.source_digest.as_ref()),
            cur_unit.source_digest.as_ref(),
        ) {
            (Some(base_digest), Some(cur_digest)) => base_digest != cur_digest,
            (None, None) | (Some(_), None) | (None, Some(_)) => {
                if base_unit.is_some() {
                    frontend_reasons.push(InvalidationReason::SourceDigestMissing);
                    transport_reasons.push(InvalidationReason::SourceDigestMissing);
                }
                true
            }
        };
        if source_changed && base_unit.is_some() && cur_unit.source_digest.is_some() {
            if let Some(base_u) = base_unit
                && base_u.source_digest.is_some()
            {
                frontend_reasons.push(InvalidationReason::SourceChanged);
                transport_reasons.push(InvalidationReason::SourceChanged);
            }
        }

        check_unit_own_contract_reasons(
            base_unit,
            cur_unit,
            &mut frontend_reasons,
            &mut transport_reasons,
        );

        let cur_provable = cur_unit.summary_eligibility.is_self_contained()
            && cur_unit.semantic_freshness.is_provable();
        let base_provable = base_unit.is_some_and(|u| {
            u.summary_eligibility.is_self_contained() && u.semantic_freshness.is_provable()
        });
        let exported_facts_provable = cur_provable && base_provable;
        let exported_facts_changed = if !exported_facts_provable {
            true
        } else {
            let base_digest = base_unit.and_then(|u| u.semantic_freshness.digest());
            let cur_digest = cur_unit.semantic_freshness.digest();
            let base_exports = base_unit.map(|u| u.export_names.as_slice());
            let base_space_bodies = base_unit.and_then(|u| u.space_bodies_digest.as_ref());
            let cur_space_bodies = cur_unit.space_bodies_digest.as_ref();
            base_digest != cur_digest
                || base_exports != Some(cur_unit.export_names.as_slice())
                || base_space_bodies != cur_space_bodies
        };

        if let SummaryEligibility::RequiresLiveProvider { reasons } = &cur_unit.summary_eligibility
        {
            let reason = InvalidationReason::LiveProviderRequired {
                unit: unit_id.clone(),
                reasons: reasons.clone(),
            };
            frontend_reasons.push(reason.clone());
            transport_reasons.push(reason);
        }
        if let DigestFreshness::Unprovable(reason) = &cur_unit.semantic_freshness {
            let inv = InvalidationReason::UnprovableSemanticDigest {
                unit: unit_id.clone(),
                detail: reason.to_string(),
            };
            frontend_reasons.push(inv.clone());
            transport_reasons.push(inv);
        }
        for read in &cur_unit.unknown_body_reads {
            let inv = InvalidationReason::UnknownBodyRead {
                unit: unit_id.clone(),
                detail: read.clone(),
            };
            frontend_reasons.push(inv.clone());
            transport_reasons.push(inv);
        }
        if let Some(manifest) = &cur_unit.comptime_reads {
            if let Err(detail) = manifest.verify() {
                let inv = InvalidationReason::UnknownBodyRead {
                    unit: unit_id.clone(),
                    detail: format!("invalid_comptime_reads:{detail}"),
                };
                frontend_reasons.push(inv.clone());
                transport_reasons.push(inv);
            } else if let ComptimeReadValidity::Incomplete { reasons } = &manifest.validity {
                for reason in reasons {
                    let inv = InvalidationReason::UnknownBodyRead {
                        unit: unit_id.clone(),
                        detail: format!("comptime_incomplete:{reason}"),
                    };
                    frontend_reasons.push(inv.clone());
                    transport_reasons.push(inv);
                }
            } else if base_unit.is_some() {
                let base_manifest = base_unit.and_then(|u| u.comptime_reads.as_ref());
                match evaluate_comptime_reuse_from_manifests(
                    base_manifest,
                    manifest,
                    source_changed,
                ) {
                    ComptimeReuseVerdict::Unchanged => {}
                    ComptimeReuseVerdict::MustReevaluate { reasons } => {
                        for reason in reasons {
                            let inv = InvalidationReason::UnknownBodyRead {
                                unit: unit_id.clone(),
                                detail: format!("comptime_reevaluate:{reason:?}"),
                            };
                            frontend_reasons.push(inv.clone());
                            transport_reasons.push(inv);
                        }
                    }
                    ComptimeReuseVerdict::ClosureInvalidation { reasons } => {
                        for reason in reasons {
                            let inv = InvalidationReason::UnknownBodyRead {
                                unit: unit_id.clone(),
                                detail: format!("comptime_closure_invalidated:{reason}"),
                            };
                            frontend_reasons.push(inv.clone());
                            transport_reasons.push(inv);
                        }
                    }
                }
            }
        } else if !source_changed && base_unit.is_some_and(|u| u.comptime_reads.is_some()) {
            let inv = InvalidationReason::UnknownBodyRead {
                unit: unit_id.clone(),
                detail: "comptime_manifest_removed".to_owned(),
            };
            frontend_reasons.push(inv.clone());
            transport_reasons.push(inv);
        }

        if cur_unit.kind == UnitKind::LocalModule {
            match (
                base_unit.and_then(|u| u.portable_hir_import_digests.as_ref()),
                cur_unit.portable_hir_import_digests.as_ref(),
            ) {
                (_, None) => {
                    transport_reasons.push(InvalidationReason::PortableImportDigestsUnavailable);
                }
                (Some(base_digests), Some(cur_digests)) if base_digests != cur_digests => {
                    transport_reasons.push(InvalidationReason::PortableImportDigestsChanged);
                }
                (None, Some(_)) => {
                    if base_unit.is_some() {
                        transport_reasons
                            .push(InvalidationReason::PortableImportDigestsUnavailable);
                    }
                }
                (Some(_), Some(_)) => {}
            }
        }

        // Check dependency-edge propagation (providers already visited in topological order).
        let mut sorted_deps = cur_unit.dependencies.clone();
        sorted_deps.sort();
        sorted_deps.dedup();
        for edge in &sorted_deps {
            let Some(prov_cur) = current.units.get(&edge.target) else {
                let inv = InvalidationReason::MissingDependencyFacts {
                    provider: edge.target.clone(),
                };
                frontend_reasons.push(inv.clone());
                transport_reasons.push(inv);
                continue;
            };
            let Some(prov_plan) = plans.get(&edge.target) else {
                // Back edge to an unvisited node implies a cycle.
                in_cycle = true;
                let cycle = cycle_witness
                    .clone()
                    .unwrap_or_else(|| vec![unit_id.clone(), edge.target.clone(), unit_id.clone()]);
                let inv = InvalidationReason::CycleDetected { cycle };
                frontend_reasons.push(inv.clone());
                transport_reasons.push(inv);
                continue;
            };

            if prov_plan.in_cycle {
                in_cycle = true;
                let cycle = cycle_witness
                    .clone()
                    .or_else(|| cycle_membership.get(&edge.target).cloned())
                    .unwrap_or_else(|| vec![edge.target.clone()]);
                let inv = InvalidationReason::CycleDetected { cycle };
                frontend_reasons.push(inv.clone());
                transport_reasons.push(inv);
            }

            if let SummaryEligibility::RequiresLiveProvider { reasons } =
                &prov_cur.summary_eligibility
            {
                let inv = InvalidationReason::LiveProviderRequired {
                    unit: edge.target.clone(),
                    reasons: reasons.clone(),
                };
                frontend_reasons.push(inv.clone());
                transport_reasons.push(inv);
            }

            if !prov_plan.exported_facts_provable {
                let inv = if let DigestFreshness::Unprovable(reason) = &prov_cur.semantic_freshness
                {
                    InvalidationReason::UnprovableSemanticDigest {
                        unit: edge.target.clone(),
                        detail: reason.to_string(),
                    }
                } else {
                    InvalidationReason::ConservativePropagatedMiss {
                        provider: edge.target.clone(),
                    }
                };
                frontend_reasons.push(inv.clone());
                transport_reasons.push(inv);
            } else if prov_plan.exported_facts_changed {
                let inv = InvalidationReason::ExportedFactsChanged {
                    provider: edge.target.clone(),
                };
                frontend_reasons.push(inv.clone());
                transport_reasons.push(inv);
            }

            // Propagate unknown body reads from providers so transitive consumers fail closed.
            for read in &prov_cur.unknown_body_reads {
                let inv = InvalidationReason::UnknownBodyRead {
                    unit: edge.target.clone(),
                    detail: read.clone(),
                };
                frontend_reasons.push(inv.clone());
                transport_reasons.push(inv);
            }
            if let Some(manifest) = &prov_cur.comptime_reads {
                if let Err(detail) = manifest.verify() {
                    let inv = InvalidationReason::UnknownBodyRead {
                        unit: edge.target.clone(),
                        detail: format!("invalid_comptime_reads:{detail}"),
                    };
                    frontend_reasons.push(inv.clone());
                    transport_reasons.push(inv);
                } else if let ComptimeReadValidity::Incomplete { reasons } = &manifest.validity {
                    for reason in reasons {
                        let inv = InvalidationReason::UnknownBodyRead {
                            unit: edge.target.clone(),
                            detail: format!("comptime_incomplete:{reason}"),
                        };
                        frontend_reasons.push(inv.clone());
                        transport_reasons.push(inv);
                    }
                } else if let Some(prov_base) =
                    baseline.and_then(|snap| snap.units.get(&edge.target))
                {
                    match prov_base.comptime_reads.as_ref() {
                        Some(base_manifest) => {
                            match decide_downstream_after_republish(base_manifest, manifest) {
                                DownstreamFoldVerdict::SkipPermitted { .. } => {}
                                DownstreamFoldVerdict::MustInvalidate { reason } => {
                                    let inv = match reason {
                                        DownstreamInvalidationReason::FoldedExportSetChanged
                                        | DownstreamInvalidationReason::FoldedValueChanged {
                                            ..
                                        }
                                        | DownstreamInvalidationReason::RepublishedInterfaceDigestChanged => {
                                            InvalidationReason::ExportedFactsChanged {
                                                provider: edge.target.clone(),
                                            }
                                        }
                                        DownstreamInvalidationReason::InvalidManifest { detail } => {
                                            InvalidationReason::UnknownBodyRead {
                                                unit: edge.target.clone(),
                                                detail: format!("invalid_comptime_reads:{detail}"),
                                            }
                                        }
                                        DownstreamInvalidationReason::IncompleteReads {
                                            reasons,
                                        } => {
                                            let detail = reasons
                                                .first()
                                                .map_or_else(
                                                    || "incomplete".to_owned(),
                                                    ToString::to_string,
                                                );
                                            InvalidationReason::UnknownBodyRead {
                                                unit: edge.target.clone(),
                                                detail: format!("comptime_incomplete:{detail}"),
                                            }
                                        }
                                        DownstreamInvalidationReason::UnprovableRepublishedDigest => {
                                            InvalidationReason::UnknownBodyRead {
                                                unit: edge.target.clone(),
                                                detail: "comptime_unprovable_republished_digest"
                                                    .to_owned(),
                                            }
                                        }
                                    };
                                    frontend_reasons.push(inv.clone());
                                    transport_reasons.push(inv);
                                }
                            }
                        }
                        None => {
                            let inv = InvalidationReason::UnknownBodyRead {
                                unit: edge.target.clone(),
                                detail: "comptime_manifest_added".to_owned(),
                            };
                            frontend_reasons.push(inv.clone());
                            transport_reasons.push(inv);
                        }
                    }
                }
            }

            let carries_provider_payload = edge.embedded_payload
                || current.carriage_mode == ProviderCarriageMode::IncludeCarried
                || prov_cur.kind == UnitKind::ExternalLibrary;
            if carries_provider_payload && prov_plan.retained_payload_changed {
                if prov_cur.kind == UnitKind::ExternalLibrary && !prov_plan.exported_facts_changed {
                    transport_reasons.push(InvalidationReason::ExternalImplementationChanged {
                        provider: edge.target.clone(),
                    });
                }
                transport_reasons.push(InvalidationReason::RetainedPayloadDependencyChanged {
                    provider: edge.target.clone(),
                });
            }
        }

        let frontend_analysis = StagePrediction::from_reasons(frontend_reasons);
        let transport_serialization = StagePrediction::from_reasons(transport_reasons);
        let retained_payload_changed = source_changed || !transport_serialization.is_hit();

        summary.total_units += 1;
        if frontend_analysis.is_hit() {
            summary.frontend_hits += 1;
        } else {
            summary.frontend_misses += 1;
        }
        if transport_serialization.is_hit() {
            summary.transport_hits += 1;
        } else {
            summary.transport_misses += 1;
        }
        if in_cycle {
            summary.cycle_affected_units += 1;
        }

        plans.insert(
            unit_id.clone(),
            UnitPlan {
                module: unit_id.clone(),
                kind: cur_unit.kind,
                topological_index,
                source_changed,
                exported_facts_changed,
                exported_facts_provable,
                retained_payload_changed,
                in_cycle,
                frontend_analysis,
                transport_serialization,
            },
        );
    }

    InvalidationPlan {
        schema_version: INVALIDATION_PLAN_SCHEMA_VERSION,
        package: current.package.clone(),
        carriage_mode: current.carriage_mode,
        topological_order,
        cycles,
        units: plans,
        summary,
    }
}

fn check_unit_own_contract_reasons(
    base_unit: Option<&UnitSnapshot>,
    cur_unit: &UnitSnapshot,
    frontend_reasons: &mut Vec<InvalidationReason>,
    transport_reasons: &mut Vec<InvalidationReason>,
) {
    if let Some(ImportContractEligibility::Unsupported { reasons }) =
        &cur_unit.import_contract_eligibility
    {
        let inv = InvalidationReason::UnsupportedImportSeam {
            reasons: reasons.clone(),
        };
        frontend_reasons.push(inv.clone());
        transport_reasons.push(inv);
    }
    if let Some(base_u) = base_unit {
        if let Some(ImportContractEligibility::Unsupported { reasons }) =
            &base_u.import_contract_eligibility
        {
            let inv = InvalidationReason::UnsupportedImportSeam {
                reasons: reasons.clone(),
            };
            frontend_reasons.push(inv.clone());
            transport_reasons.push(inv);
        }
        if cur_unit.kind == UnitKind::LocalModule
            && (cur_unit.import_contract_digest.is_none()
                || base_u.import_contract_digest.is_none())
        {
            frontend_reasons.push(InvalidationReason::ImportContractMissing);
            transport_reasons.push(InvalidationReason::ImportContractMissing);
        } else if cur_unit.import_contract_digest != base_u.import_contract_digest {
            frontend_reasons.push(InvalidationReason::ImportContractChanged);
            transport_reasons.push(InvalidationReason::ImportContractChanged);
        }
        if cur_unit.namespace_exports != base_u.namespace_exports {
            frontend_reasons.push(InvalidationReason::ImportContractChanged);
            transport_reasons.push(InvalidationReason::ImportContractChanged);
        }
    } else if cur_unit.kind == UnitKind::LocalModule && cur_unit.import_contract_digest.is_none() {
        frontend_reasons.push(InvalidationReason::ImportContractMissing);
        transport_reasons.push(InvalidationReason::ImportContractMissing);
    }
}

fn collect_package_global_reasons(
    baseline: Option<&PackagePlanSnapshot>,
    current: &PackagePlanSnapshot,
) -> (Vec<InvalidationReason>, Vec<InvalidationReason>) {
    let mut frontend = Vec::new();
    let mut transport = Vec::new();

    for seam in &current.unsupported_package_seams {
        let inv = InvalidationReason::UnsupportedPackageSeam {
            detail: seam.clone(),
        };
        frontend.push(inv.clone());
        transport.push(inv);
    }

    let Some(base) = baseline else {
        return (frontend, transport);
    };

    if base.carriage_mode != current.carriage_mode {
        transport.push(InvalidationReason::CarriageModeChanged {
            baseline: base.carriage_mode,
            current: current.carriage_mode,
        });
    }

    if base.policy_fingerprint_digest != current.policy_fingerprint_digest {
        frontend.push(InvalidationReason::PolicyFingerprintChanged);
        transport.push(InvalidationReason::PolicyFingerprintChanged);
    }

    if let (Some(base_fp), Some(cur_fp)) = (&base.input_fingerprint, &current.input_fingerprint) {
        if let InputRevalidationOutcome::Miss { reasons, .. } = base_fp.diff_against(cur_fp) {
            for reason in reasons {
                if !is_unit_scoped_input_mismatch(&reason, base, current) {
                    let inv = InvalidationReason::InputFingerprintChanged {
                        detail: format!("{reason:?}"),
                    };
                    frontend.push(inv.clone());
                    transport.push(inv);
                }
            }
        }
    } else if base.input_fingerprint.is_some() != current.input_fingerprint.is_some() {
        let inv = InvalidationReason::InputFingerprintChanged {
            detail: "input fingerprint present in only one snapshot".to_owned(),
        };
        frontend.push(inv.clone());
        transport.push(inv);
    }

    (frontend, transport)
}

/// Returns `true` only when a reported [`InputMismatchReason`] is already tracked precisely by a
/// unit-level snapshot field (`source_digest`, `import_contract_digest`, or external unit digest).
fn is_unit_scoped_input_mismatch(
    reason: &InputMismatchReason,
    baseline: &PackagePlanSnapshot,
    current: &PackagePlanSnapshot,
) -> bool {
    match reason {
        InputMismatchReason::ModifiedSourceContent { path, .. } => {
            let norm = normalize_source_path(path).unwrap_or_else(|_| path.clone());
            current.units.iter().any(|(id, unit)| {
                unit.kind == UnitKind::LocalModule
                    && id.source_path == norm
                    && baseline
                        .units
                        .get(id)
                        .and_then(|b| b.source_digest.as_ref())
                        != unit.source_digest.as_ref()
            })
        }
        InputMismatchReason::LibraryChanged { provider, .. } => {
            current.units.iter().any(|(id, unit)| {
                unit.kind == UnitKind::ExternalLibrary
                    && id.package.name == *provider
                    && baseline
                        .units
                        .get(id)
                        .and_then(|b| b.source_digest.as_ref())
                        != unit.source_digest.as_ref()
            })
        }
        InputMismatchReason::ImportResolutionChanged { from_module, .. }
        | InputMismatchReason::ImportAliasChanged { from_module, .. } => current
            .units
            .get(from_module)
            .is_some_and(|u| u.import_contract_digest.is_some()),
        InputMismatchReason::SchemaVersionChanged { .. }
        | InputMismatchReason::PackageIdentityChanged { .. }
        | InputMismatchReason::DiscoveryModeChanged { .. }
        | InputMismatchReason::AddedSourceFile { .. }
        | InputMismatchReason::RemovedSourceFile { .. }
        | InputMismatchReason::ManifestChanged { .. }
        | InputMismatchReason::LockChanged { .. }
        | InputMismatchReason::PackageDataFileChanged { .. }
        | InputMismatchReason::TemplateChanged { .. }
        | InputMismatchReason::ShadowingProviderAdded { .. }
        | InputMismatchReason::ShadowingFileAdded { .. }
        | InputMismatchReason::SearchPrecedenceChanged { .. }
        | InputMismatchReason::NormaChanged { .. }
        | InputMismatchReason::DigestMismatch { .. } => false,
    }
}

/// Compute a deterministic provider-before-consumer visit order and all detected cycle paths.
fn compute_topological_order_and_cycles(
    snapshot: &PackagePlanSnapshot,
) -> (Vec<LogicalModuleId>, Vec<Vec<LogicalModuleId>>) {
    let mut visiting = BTreeSet::new();
    let mut visited = BTreeSet::new();
    let mut stack = Vec::new();
    let mut order = Vec::with_capacity(snapshot.units.len());
    let mut cycles = Vec::new();

    for module_id in snapshot.units.keys() {
        visit_unit_dfs(
            module_id,
            snapshot,
            &mut visiting,
            &mut visited,
            &mut stack,
            &mut order,
            &mut cycles,
        );
    }

    (order, cycles)
}

fn visit_unit_dfs(
    module_id: &LogicalModuleId,
    snapshot: &PackagePlanSnapshot,
    visiting: &mut BTreeSet<LogicalModuleId>,
    visited: &mut BTreeSet<LogicalModuleId>,
    stack: &mut Vec<LogicalModuleId>,
    order: &mut Vec<LogicalModuleId>,
    cycles: &mut Vec<Vec<LogicalModuleId>>,
) {
    if visited.contains(module_id) {
        return;
    }
    if !visiting.insert(module_id.clone()) {
        return;
    }
    stack.push(module_id.clone());

    if let Some(unit) = snapshot.units.get(module_id) {
        let mut targets: Vec<LogicalModuleId> =
            unit.dependencies.iter().map(|e| e.target.clone()).collect();
        targets.sort();
        targets.dedup();
        for target in targets {
            if visiting.contains(&target) {
                let start = stack.iter().position(|item| item == &target).unwrap_or(0);
                let mut cycle: Vec<LogicalModuleId> = stack[start..].to_vec();
                cycle.push(target);
                cycles.push(cycle);
                continue;
            }
            if snapshot.units.contains_key(&target) {
                visit_unit_dfs(&target, snapshot, visiting, visited, stack, order, cycles);
            }
        }
    }

    stack.pop();
    visiting.remove(module_id);
    visited.insert(module_id.clone());
    order.push(module_id.clone());
}

/// Compare an [`InvalidationPlan`] against ground-truth outputs from two independent fresh builds.
///
/// Records `false_positives` (predicted Hit when fresh builds differed) separately from
/// `conservative_misses` (predicted Miss when fresh builds stayed identical).
#[must_use]
pub fn audit_plan_against_fresh_builds(
    plan: &InvalidationPlan,
    baseline_truth: &BTreeMap<LogicalModuleId, UnitGroundTruth>,
    current_truth: &BTreeMap<LogicalModuleId, UnitGroundTruth>,
) -> AuditReport {
    let mut frontend = StageAuditCounts::default();
    let mut transport = StageAuditCounts::default();
    let mut fp_set = BTreeSet::new();
    let mut cm_set = BTreeSet::new();
    let mut units = BTreeMap::new();

    for (module_id, unit_plan) in &plan.units {
        let base = baseline_truth.get(module_id);
        let cur = current_truth.get(module_id);

        let frontend_changed = match (base, cur) {
            (Some(b), Some(c)) => b.frontend_output_digest != c.frontend_output_digest,
            _ => true,
        };
        let transport_changed = match (base, cur) {
            (Some(b), Some(c)) => b.transport_output_digest != c.transport_output_digest,
            _ => true,
        };

        let frontend_outcome =
            classify_outcome(unit_plan.frontend_analysis.is_hit(), frontend_changed);
        let transport_outcome = classify_outcome(
            unit_plan.transport_serialization.is_hit(),
            transport_changed,
        );

        frontend.record(frontend_outcome);
        transport.record(transport_outcome);

        if frontend_outcome == AuditOutcome::FalsePositive
            || transport_outcome == AuditOutcome::FalsePositive
        {
            fp_set.insert(module_id.clone());
        }
        if frontend_outcome == AuditOutcome::ConservativeMiss
            || transport_outcome == AuditOutcome::ConservativeMiss
        {
            cm_set.insert(module_id.clone());
        }

        units.insert(
            module_id.clone(),
            UnitAuditEntry {
                module: module_id.clone(),
                kind: unit_plan.kind,
                frontend_outcome,
                transport_outcome,
                frontend_reasons: unit_plan.frontend_analysis.reasons().to_vec(),
                transport_reasons: unit_plan.transport_serialization.reasons().to_vec(),
            },
        );
    }

    let total_false_positives = frontend.false_positives + transport.false_positives;
    let total_conservative_misses = frontend.conservative_misses + transport.conservative_misses;

    AuditReport {
        frontend,
        transport,
        total_false_positives,
        total_conservative_misses,
        false_positive_units: fp_set.into_iter().collect(),
        conservative_miss_units: cm_set.into_iter().collect(),
        units,
    }
}

const fn classify_outcome(predicted_hit: bool, actually_changed: bool) -> AuditOutcome {
    match (predicted_hit, actually_changed) {
        (true, false) => AuditOutcome::TrueHit,
        (false, true) => AuditOutcome::TrueMiss,
        (false, false) => AuditOutcome::ConservativeMiss,
        (true, true) => AuditOutcome::FalsePositive,
    }
}

/// Extract both a [`PackagePlanSnapshot`] and fresh-build [`UnitGroundTruth`] map directly from a
/// completed [`AnalyzedProgram`].
///
/// Reads raw source bytes from disk for each local and external library module to compute full
/// content SHA-256 digests, builds [`DeclarationSummary`] and [`DigestFreshness`] for every
/// module, and computes deterministic import-contract and stage ground-truth digests without
/// serving any cached answers.
///
/// # Errors
///
/// Returns a descriptive error string if module identities fail validation or summaries fail
/// invariant checks.
pub fn capture_snapshot_from_analyzed_program(
    package: PackageInstanceId,
    program: &AnalyzedProgram,
    library_cache: &mut LibraryInterfaceCache,
    carriage_mode: ProviderCarriageMode,
    import_contracts: Option<&BTreeMap<LogicalModuleId, ResolvedImportContract>>,
    extra_unknown_body_reads: Option<&BTreeMap<LogicalModuleId, Vec<String>>>,
) -> Result<
    (
        PackagePlanSnapshot,
        BTreeMap<LogicalModuleId, UnitGroundTruth>,
    ),
    String,
> {
    capture_snapshot_from_analyzed_program_with_comptime_reads(
        package,
        program,
        library_cache,
        carriage_mode,
        import_contracts,
        extra_unknown_body_reads,
        None,
    )
}

/// Extract a [`PackagePlanSnapshot`] and fresh-build [`UnitGroundTruth`] map from a completed
/// [`AnalyzedProgram`], attaching captured G1 [`ComptimeReadManifest`] records when available.
///
/// # Errors
///
/// Returns a descriptive error string if module identities fail validation or summaries fail
/// invariant checks.
pub fn capture_snapshot_from_analyzed_program_with_comptime_reads(
    package: PackageInstanceId,
    program: &AnalyzedProgram,
    library_cache: &mut LibraryInterfaceCache,
    carriage_mode: ProviderCarriageMode,
    import_contracts: Option<&BTreeMap<LogicalModuleId, ResolvedImportContract>>,
    extra_unknown_body_reads: Option<&BTreeMap<LogicalModuleId, Vec<String>>>,
    comptime_reads: Option<&BTreeMap<LogicalModuleId, ComptimeReadManifest>>,
) -> Result<
    (
        PackagePlanSnapshot,
        BTreeMap<LogicalModuleId, UnitGroundTruth>,
    ),
    String,
> {
    let package_root = &program.spec.package_root;
    let mut units: BTreeMap<LogicalModuleId, UnitSnapshot> = BTreeMap::new();
    let mut module_id_to_logical: BTreeMap<ModuleId, LogicalModuleId> = BTreeMap::new();
    let mut frontend_truth: BTreeMap<LogicalModuleId, Sha256Hex> = BTreeMap::new();
    let mut raw_transport_parts: BTreeMap<LogicalModuleId, Sha256Hex> = BTreeMap::new();

    for (mod_id, node) in &program.nodes {
        let rel = rel_path_string(package_root, &node.path)?;
        let logical = LogicalModuleId::new(package.clone(), rel).map_err(|err| {
            format!(
                "invalid local module identity `{}`: {err}",
                node.path.display()
            )
        })?;
        module_id_to_logical.insert(mod_id.clone(), logical);
    }

    for (mod_id, node) in &program.nodes {
        let Some(logical) = module_id_to_logical.get(mod_id).cloned() else {
            continue;
        };

        let source_digest = read_file_sha256(&node.path);
        let summary =
            DeclarationSummary::from_file_interface(logical.clone(), &node.file_interface)
                .map_err(|err| {
                    format!(
                        "failed to build declaration summary for `{}`: {err}",
                        logical.canonical_label()
                    )
                })?;
        let semantic_freshness = compute_semantic_digest(&summary);
        let summary_eligibility = summary.eligibility.clone();

        let mut dependencies = Vec::new();
        for (binding, target_mod_id) in program.imports.local_edges(mod_id) {
            if let Some(target_logical) = module_id_to_logical.get(target_mod_id) {
                dependencies.push(ResolvedDependencyEdge {
                    binding: binding.clone(),
                    target: target_logical.clone(),
                    access_seam: ContractAccessSeam::SamePackage,
                    embedded_payload: carriage_mode == ProviderCarriageMode::IncludeCarried,
                });
            }
        }

        for lib_binding in &node.expanded_library_imports {
            let lib_pkg = external_package_id(
                &lib_binding.module.package,
                &lib_binding.module.interface_path,
            )?;
            let lib_rel = format!("{}.fab", lib_binding.module.module_path.join("/"));
            let lib_logical = LogicalModuleId::new(lib_pkg, lib_rel).map_err(|err| {
                format!(
                    "invalid external library identity `{}`: {err}",
                    lib_binding.module.interface_path.display()
                )
            })?;

            if !units.contains_key(&lib_logical) {
                let lib_source_digest = read_file_sha256(&lib_binding.module.interface_path);
                let lib_iface = library_cached_file_interface(
                    lib_binding,
                    &program.library_resolver,
                    library_cache,
                )
                .ok();
                let lib_analysis =
                    library_cached_analysis(lib_binding, &program.library_resolver, library_cache)
                        .ok();
                let (lib_freshness, lib_eligibility, lib_exports, lib_space_bodies_digest) =
                    match lib_iface {
                        Some(iface) => {
                            let lib_summary = DeclarationSummary::from_file_interface(
                                lib_logical.clone(),
                                &iface,
                            )
                            .map_err(|err| {
                                format!(
                                    "failed to summarize external library `{}`: {err}",
                                    lib_logical.canonical_label()
                                )
                            })?;
                            let exports: Vec<String> =
                                lib_summary.exports.keys().cloned().collect();
                            if let Some(analysis) = lib_analysis {
                                let freshness = compute_semantic_digest(&lib_summary);
                                let elig = lib_summary.eligibility.clone();
                                let space_bodies = compute_space_bodies_digest(
                                    &analysis.hir,
                                    &analysis.types,
                                    &analysis.interner,
                                )?;
                                (freshness, elig, exports, space_bodies)
                            } else {
                                (
                                    DigestFreshness::Unprovable(
                                        super::semantic_digest::UnprovableFreshnessReason::InvalidSummary {
                                            detail: "external library analysis missing from library cache"
                                                .to_owned(),
                                        },
                                    ),
                                    SummaryEligibility::RequiresLiveProvider {
                                        reasons: vec![LiveProviderRequirement::UnsupportedConstruct {
                                            export_name: lib_logical.canonical_label(),
                                            detail: "external library analysis missing from library cache"
                                                .to_owned(),
                                        }],
                                    },
                                    exports,
                                    None,
                                )
                            }
                        }
                        None => (
                            DigestFreshness::Unprovable(
                                super::semantic_digest::UnprovableFreshnessReason::InvalidSummary {
                                    detail: "external library interface missing from library cache"
                                        .to_owned(),
                                },
                            ),
                            SummaryEligibility::RequiresLiveProvider {
                                reasons: vec![LiveProviderRequirement::UnsupportedConstruct {
                                    export_name: lib_logical.canonical_label(),
                                    detail: "external library interface missing from library cache"
                                        .to_owned(),
                                }],
                            },
                            Vec::new(),
                            None,
                        ),
                    };

                let mut lib_unknown_reads = Vec::new();
                if let Some(map) = extra_unknown_body_reads
                    && let Some(extra) = map.get(&lib_logical)
                {
                    lib_unknown_reads.extend(extra.iter().cloned());
                    lib_unknown_reads.sort();
                    lib_unknown_reads.dedup();
                }

                let lib_fe_gt =
                    compute_library_frontend_gt(&lib_logical, &lib_freshness, &lib_exports)?;
                let lib_tr_gt = compute_library_transport_gt(
                    &lib_logical,
                    lib_source_digest.as_ref(),
                    &lib_fe_gt,
                )?;
                frontend_truth.insert(lib_logical.clone(), lib_fe_gt);
                raw_transport_parts.insert(lib_logical.clone(), lib_tr_gt);

                units.insert(
                    lib_logical.clone(),
                    UnitSnapshot {
                        module: lib_logical.clone(),
                        kind: UnitKind::ExternalLibrary,
                        source_digest: lib_source_digest,
                        semantic_freshness: lib_freshness,
                        summary_eligibility: lib_eligibility,
                        import_contract_digest: None,
                        import_contract_eligibility: None,
                        portable_hir_import_digests: None,
                        dependencies: Vec::new(),
                        unknown_body_reads: lib_unknown_reads,
                        comptime_reads: comptime_reads
                            .and_then(|map| map.get(&lib_logical).cloned()),
                        space_bodies_digest: lib_space_bodies_digest,
                        export_names: lib_exports,
                        namespace_exports: BTreeMap::new(),
                    },
                );
            }

            dependencies.push(ResolvedDependencyEdge {
                binding: lib_binding.binding.clone(),
                target: lib_logical,
                access_seam: ContractAccessSeam::CrossPackage,
                embedded_payload: true,
            });
        }

        dependencies.sort();
        dependencies.dedup();

        let (import_contract_digest, import_contract_eligibility) =
            match import_contracts.and_then(|map| map.get(&logical)) {
                Some(contract) => (
                    Some(contract.digest.clone()),
                    Some(contract.eligibility.clone()),
                ),
                None => (
                    Some(fallback_local_contract_digest(
                        &dependencies,
                        &node.namespace_exports,
                    )?),
                    Some(ImportContractEligibility::Eligible),
                ),
            };

        let mut unknown_body_reads = detect_unknown_body_reads(
            &node.analysis.hir,
            &node.analysis.types,
            &node.analysis.interner,
        );
        if let Some(map) = extra_unknown_body_reads
            && let Some(extra) = map.get(&logical)
        {
            unknown_body_reads.extend(extra.iter().cloned());
        }
        unknown_body_reads.sort();
        unknown_body_reads.dedup();

        let mut export_names = node.export_names.clone();
        export_names.sort();
        export_names.dedup();

        let namespace_exports: BTreeMap<String, BTreeMap<String, ContractVisibilityTier>> = node
            .namespace_exports
            .iter()
            .map(|(ns, entries)| {
                let converted = entries
                    .iter()
                    .map(|(name, tier)| {
                        (name.clone(), ContractVisibilityTier::from_semantic(*tier))
                    })
                    .collect();
                (ns.clone(), converted)
            })
            .collect();

        let file_display = node.path.display().to_string();
        let unit_diags: Vec<(Severity, String, String)> = program
            .diagnostics
            .iter()
            .filter(|d| d.file == file_display)
            .map(|d| {
                (
                    d.severity,
                    d.diagnostic_id()
                        .map_or_else(String::new, |id| format!("{id:?}")),
                    d.message.clone(),
                )
            })
            .collect();

        let fe_gt = compute_local_frontend_gt(
            &logical,
            &semantic_freshness,
            &node.file_interface,
            &export_names,
            &namespace_exports,
            &unit_diags,
        )?;
        let tr_gt = compute_local_transport_base_gt(
            &logical,
            source_digest.as_ref(),
            import_contract_digest.as_ref(),
            node.portable_hir_import_digests.as_deref(),
            &export_names,
            &namespace_exports,
        )?;
        frontend_truth.insert(logical.clone(), fe_gt);
        raw_transport_parts.insert(logical.clone(), tr_gt);

        let unit_comptime_reads = comptime_reads.and_then(|map| map.get(&logical).cloned());
        let space_bodies_digest = compute_space_bodies_digest(
            &node.analysis.hir,
            &node.analysis.types,
            &node.analysis.interner,
        )?;
        units.insert(
            logical.clone(),
            UnitSnapshot {
                module: logical,
                kind: UnitKind::LocalModule,
                source_digest,
                semantic_freshness,
                summary_eligibility,
                import_contract_digest,
                import_contract_eligibility,
                portable_hir_import_digests: node.portable_hir_import_digests.clone(),
                dependencies,
                unknown_body_reads,
                comptime_reads: unit_comptime_reads,
                space_bodies_digest,
                export_names,
                namespace_exports,
            },
        );
    }

    let snapshot = PackagePlanSnapshot {
        schema_version: INVALIDATION_PLAN_SCHEMA_VERSION,
        package,
        carriage_mode,
        policy_fingerprint_digest: None,
        input_fingerprint: None,
        units,
        cycle_errors: Vec::new(),
        unsupported_package_seams: Vec::new(),
    };

    let (topo, _) = compute_topological_order_and_cycles(&snapshot);
    let mut final_transport_truth: BTreeMap<LogicalModuleId, Sha256Hex> = BTreeMap::new();
    for unit_id in &topo {
        let Some(unit) = snapshot.units.get(unit_id) else {
            continue;
        };
        let mut hasher = handroll::Sha256::new();
        hasher.update(TRANSPORT_GT_DOMAIN_V1);
        unit_id.hash_into(&mut hasher);
        if let Some(base_digest) = raw_transport_parts.get(unit_id) {
            hash_len_prefixed_str(&mut hasher, base_digest.as_str());
        }
        let mut sorted_deps = unit.dependencies.clone();
        sorted_deps.sort();
        sorted_deps.dedup();
        for edge in &sorted_deps {
            let prov_kind = snapshot.units.get(&edge.target).map(|u| u.kind);
            let include_dep = edge.embedded_payload
                || carriage_mode == ProviderCarriageMode::IncludeCarried
                || prov_kind == Some(UnitKind::ExternalLibrary);
            if include_dep {
                hasher.update(&[1]);
                edge.target.hash_into(&mut hasher);
                if let Some(dep_digest) = final_transport_truth
                    .get(&edge.target)
                    .or_else(|| raw_transport_parts.get(&edge.target))
                {
                    hash_len_prefixed_str(&mut hasher, dep_digest.as_str());
                }
            }
        }
        final_transport_truth.insert(
            unit_id.clone(),
            Sha256Hex::parse("transport_gt", hasher.finalize_hex())
                .map_err(|err| err.to_string())?,
        );
    }

    let mut ground_truth = BTreeMap::new();
    for (unit_id, unit) in &snapshot.units {
        let fe = frontend_truth
            .get(unit_id)
            .cloned()
            .unwrap_or_else(|| Sha256Hex::of_bytes(b"missing-frontend-gt"));
        let tr = final_transport_truth
            .get(unit_id)
            .cloned()
            .unwrap_or_else(|| Sha256Hex::of_bytes(b"missing-transport-gt"));
        ground_truth.insert(
            unit_id.clone(),
            UnitGroundTruth {
                module: unit_id.clone(),
                kind: unit.kind,
                frontend_output_digest: fe,
                transport_output_digest: tr,
            },
        );
    }

    Ok((snapshot, ground_truth))
}

fn rel_path_string(package_root: &Path, path: &Path) -> Result<String, String> {
    let raw = path
        .strip_prefix(package_root)
        .map_or_else(|_| path.display().to_string(), |p| p.display().to_string());
    normalize_source_path(&raw).map_err(|err| format!("failed to normalize `{raw}`: {err}"))
}

fn external_package_id(
    provider_name: &str,
    interface_path: &Path,
) -> Result<PackageInstanceId, String> {
    let path_str = interface_path.display().to_string();
    let dir_discriminator = interface_path.parent().map_or(path_str.as_str(), |p| {
        p.to_str().unwrap_or(path_str.as_str())
    });
    let disc = format!(
        "lib:{}",
        Sha256Hex::of_bytes(dir_discriminator.as_bytes()).as_str()
    );
    PackageInstanceId::new(provider_name, "0.0.0-resolved", disc)
        .map_err(|err| format!("invalid external package identity `{provider_name}`: {err}"))
}

fn read_file_sha256(path: &Path) -> Option<Sha256Hex> {
    fs::read(path).ok().map(|bytes| Sha256Hex::of_bytes(&bytes))
}

fn finish_sha256(field: &'static str, hasher: handroll::Sha256) -> Result<Sha256Hex, String> {
    Sha256Hex::parse(field, hasher.finalize_hex()).map_err(|err| err.to_string())
}

fn fallback_local_contract_digest(
    dependencies: &[ResolvedDependencyEdge],
    namespace_exports: &BTreeMap<
        String,
        BTreeMap<String, radix_module::semantic::passes::visibility_annotation::VisibilityTier>,
    >,
) -> Result<Sha256Hex, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(b"faber.ir-cache.invalidation-contract-fallback.v1\0");
    hasher.update(&(dependencies.len() as u64).to_be_bytes());
    for edge in dependencies {
        hash_len_prefixed_str(&mut hasher, &edge.binding);
        edge.target.hash_into(&mut hasher);
        hasher.update(&[u8::from(edge.embedded_payload)]);
    }
    hasher.update(&(namespace_exports.len() as u64).to_be_bytes());
    for (ns, entries) in namespace_exports {
        hash_len_prefixed_str(&mut hasher, ns);
        hasher.update(&(entries.len() as u64).to_be_bytes());
        for (name, tier) in entries {
            hash_len_prefixed_str(&mut hasher, name);
            let tag = match ContractVisibilityTier::from_semantic(*tier) {
                ContractVisibilityTier::Public => 1u8,
                ContractVisibilityTier::Internal => 2u8,
                ContractVisibilityTier::Private => 3u8,
            };
            hasher.update(&[tag]);
        }
    }
    finish_sha256("contract_fallback", hasher)
}

/// Detect conservative unknown body reads in a lowered local HIR module (for example `praefixum`
/// compile-time evaluation sites or external kernel definitions).
fn detect_unknown_body_reads(
    hir: &HirModule,
    types: &radix_module::semantic::TypeTable,
    interner: &Interner,
) -> Vec<String> {
    let mut reads = Vec::new();
    if let Ok(sites) = radix_module::semantic::passes::comptime::evaluation_order(hir, types)
        && !sites.is_empty()
    {
        reads.push(format!("deferred_praefixum_sites:{}", sites.len()));
    }
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind
            && func.is_kernel
        {
            reads.push(format!("kernel_function:{}", interner.resolve(func.name)));
        }
    }
    reads.sort();
    reads.dedup();
    reads
}

fn compute_library_frontend_gt(
    module: &LogicalModuleId,
    freshness: &DigestFreshness,
    exports: &[String],
) -> Result<Sha256Hex, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(FRONTEND_GT_DOMAIN_V1);
    hasher.update(&[2]);
    module.hash_into(&mut hasher);
    match freshness {
        DigestFreshness::Provable(digest) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(&mut hasher, digest.as_str());
        }
        DigestFreshness::Unprovable(reason) => {
            hasher.update(&[0]);
            hash_len_prefixed_str(&mut hasher, &reason.to_string());
        }
    }
    hasher.update(&(exports.len() as u64).to_be_bytes());
    for name in exports {
        hash_len_prefixed_str(&mut hasher, name);
    }
    finish_sha256("library_frontend_gt", hasher)
}

fn compute_library_transport_gt(
    module: &LogicalModuleId,
    source_digest: Option<&Sha256Hex>,
    frontend_gt: &Sha256Hex,
) -> Result<Sha256Hex, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(TRANSPORT_GT_DOMAIN_V1);
    hasher.update(&[2]);
    module.hash_into(&mut hasher);
    match source_digest {
        Some(digest) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(&mut hasher, digest.as_str());
        }
        None => hasher.update(&[0]),
    }
    hash_len_prefixed_str(&mut hasher, frontend_gt.as_str());
    finish_sha256("library_transport_gt", hasher)
}

fn compute_local_frontend_gt(
    module: &LogicalModuleId,
    freshness: &DigestFreshness,
    file_interface: &radix_module::file_interface::FileInterface,
    export_names: &[String],
    namespace_exports: &BTreeMap<String, BTreeMap<String, ContractVisibilityTier>>,
    diagnostics: &[(Severity, String, String)],
) -> Result<Sha256Hex, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(FRONTEND_GT_DOMAIN_V1);
    hasher.update(&[1]);
    module.hash_into(&mut hasher);
    match freshness {
        DigestFreshness::Provable(digest) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(&mut hasher, digest.as_str());
        }
        DigestFreshness::Unprovable(reason) => {
            hasher.update(&[0]);
            hash_len_prefixed_str(&mut hasher, &reason.to_string());
            hasher.update(UNPROVABLE_IFACE_DOMAIN_V1);
            let normalized = file_interface.normalized_for_digest();
            if let Ok(encoded) = postcard::to_allocvec(&normalized) {
                hasher.update(&(encoded.len() as u64).to_be_bytes());
                hasher.update(&encoded);
            }
        }
    }
    hasher.update(&(export_names.len() as u64).to_be_bytes());
    for name in export_names {
        hash_len_prefixed_str(&mut hasher, name);
    }
    hasher.update(&(namespace_exports.len() as u64).to_be_bytes());
    for (ns, entries) in namespace_exports {
        hash_len_prefixed_str(&mut hasher, ns);
        hasher.update(&(entries.len() as u64).to_be_bytes());
        for (name, tier) in entries {
            hash_len_prefixed_str(&mut hasher, name);
            let tag = match tier {
                ContractVisibilityTier::Public => 1u8,
                ContractVisibilityTier::Internal => 2u8,
                ContractVisibilityTier::Private => 3u8,
            };
            hasher.update(&[tag]);
        }
    }
    let mut sorted_diags = diagnostics.to_vec();
    sorted_diags.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
    hasher.update(&(sorted_diags.len() as u64).to_be_bytes());
    for (severity, id, msg) in sorted_diags {
        let sev = match severity {
            Severity::Error => 1u8,
            Severity::Warning => 2u8,
            Severity::Info => 3u8,
        };
        hasher.update(&[sev]);
        hash_len_prefixed_str(&mut hasher, &id);
        hash_len_prefixed_str(&mut hasher, &msg);
    }
    finish_sha256("local_frontend_gt", hasher)
}

fn compute_local_transport_base_gt(
    module: &LogicalModuleId,
    source_digest: Option<&Sha256Hex>,
    import_contract_digest: Option<&Sha256Hex>,
    portable_digests: Option<&[String]>,
    export_names: &[String],
    namespace_exports: &BTreeMap<String, BTreeMap<String, ContractVisibilityTier>>,
) -> Result<Sha256Hex, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(TRANSPORT_GT_DOMAIN_V1);
    hasher.update(&[1]);
    module.hash_into(&mut hasher);
    match source_digest {
        Some(d) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(&mut hasher, d.as_str());
        }
        None => hasher.update(&[0]),
    }
    match import_contract_digest {
        Some(d) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(&mut hasher, d.as_str());
        }
        None => hasher.update(&[0]),
    }
    match portable_digests {
        Some(list) => {
            hasher.update(&[1]);
            hasher.update(&(list.len() as u64).to_be_bytes());
            for item in list {
                hash_len_prefixed_str(&mut hasher, item);
            }
        }
        None => hasher.update(&[0]),
    }
    hasher.update(&(export_names.len() as u64).to_be_bytes());
    for name in export_names {
        hash_len_prefixed_str(&mut hasher, name);
    }
    hasher.update(&(namespace_exports.len() as u64).to_be_bytes());
    for (ns, entries) in namespace_exports {
        hash_len_prefixed_str(&mut hasher, ns);
        hasher.update(&(entries.len() as u64).to_be_bytes());
        for (name, tier) in entries {
            hash_len_prefixed_str(&mut hasher, name);
            let tag = match tier {
                ContractVisibilityTier::Public => 1u8,
                ContractVisibilityTier::Internal => 2u8,
                ContractVisibilityTier::Private => 3u8,
            };
            hasher.update(&[tag]);
        }
    }
    finish_sha256("local_transport_base_gt", hasher)
}

fn compute_space_bodies_digest(
    hir: &HirModule,
    types: &radix_module::semantic::TypeTable,
    interner: &Interner,
) -> Result<Option<Sha256Hex>, String> {
    use radix_module::hir::visit::{
        HirVisitor, walk_annotation, walk_expr, walk_object_field, walk_space, walk_space_axis,
        walk_space_constraint, walk_space_expr, walk_space_method,
    };
    use radix_module::hir::{
        HirAnnotation, HirAnnotationValue, HirExpression, HirExpressionKind, HirLiteral,
        HirObjectField, HirObjectKey, HirSpaceAxis, HirSpaceConstraint, HirSpaceDecl, HirSpaceExpr,
        HirSpaceExprKind, HirSpaceMethod, HirTypeParamDomain,
    };
    use radix_module::syntax::{GenericParamKind, SpaceConstraintPolarity};
    use radix_types::{AppliedArg, GenericPolicyArg, TypeId};

    let mut spaces: Vec<&HirSpaceDecl> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Space(space) => Some(space),
            _ => None,
        })
        .collect();
    if spaces.is_empty() {
        return Ok(None);
    }
    spaces.sort_by_key(|space| interner.resolve(space.name));

    struct SpaceBodyHasher<'a> {
        hasher: handroll::Sha256,
        types: &'a radix_module::semantic::TypeTable,
        interner: &'a Interner,
        binders: Vec<radix_types::DefId>,
    }

    impl<'a> SpaceBodyHasher<'a> {
        fn hash_str(&mut self, value: &str) {
            hash_len_prefixed_str(&mut self.hasher, value);
        }

        fn hash_sym(&mut self, sym: radix_module::lexer::Symbol) {
            self.hash_str(self.interner.resolve(sym));
        }

        fn hash_type(&mut self, ty: TypeId) {
            let entry = self.types.get(ty);
            self.hash_str(&format!("{entry:?}"));
        }

        fn hash_applied_arg(&mut self, arg: &AppliedArg) {
            match arg {
                AppliedArg::Type(ty) => {
                    self.hasher.update(&[1]);
                    self.hash_type(*ty);
                }
                AppliedArg::Size(idx) => {
                    self.hasher.update(&[2]);
                    self.hash_str(&format!("{:?}", self.types.get_index(*idx)));
                }
                AppliedArg::Policy(policy) => {
                    self.hasher.update(&[3]);
                    match policy {
                        GenericPolicyArg::Policy(sym) | GenericPolicyArg::Param(sym) => {
                            self.hash_sym(*sym);
                        }
                        GenericPolicyArg::Infer(id) => {
                            self.hash_str(&format!("{id:?}"));
                        }
                    }
                }
            }
        }

        fn hash_literal(&mut self, lit: &HirLiteral) {
            match lit {
                HirLiteral::Int(v) => {
                    self.hasher.update(&[1]);
                    self.hasher.update(&v.to_be_bytes());
                }
                HirLiteral::IntText { value, text } => {
                    self.hasher.update(&[2]);
                    self.hasher.update(&value.to_be_bytes());
                    self.hash_sym(*text);
                }
                HirLiteral::BigInt(s) => {
                    self.hasher.update(&[3]);
                    self.hash_str(s);
                }
                HirLiteral::Infinity => self.hasher.update(&[4]),
                HirLiteral::NaN => self.hasher.update(&[5]),
                HirLiteral::Float(v) => {
                    self.hasher.update(&[6]);
                    self.hasher.update(&v.to_bits().to_be_bytes());
                }
                HirLiteral::FloatText { value, text, atom } => {
                    self.hasher.update(&[7]);
                    self.hasher.update(&value.to_bits().to_be_bytes());
                    self.hash_sym(*text);
                    self.hash_str(&format!("{atom:?}"));
                }
                HirLiteral::String(sym) => {
                    self.hasher.update(&[8]);
                    self.hash_sym(*sym);
                }
                HirLiteral::Ascii(sym) => {
                    self.hasher.update(&[9]);
                    self.hash_sym(*sym);
                }
                HirLiteral::Bytes(sym) => {
                    self.hasher.update(&[10]);
                    self.hash_sym(*sym);
                }
                HirLiteral::JsonValue(val) => {
                    self.hasher.update(&[11]);
                    self.hash_str(&format!("{val:?}"));
                }
                HirLiteral::Regex(pat, flags) => {
                    self.hasher.update(&[12]);
                    self.hash_sym(*pat);
                    if let Some(f) = flags {
                        self.hasher.update(&[1]);
                        self.hash_sym(*f);
                    } else {
                        self.hasher.update(&[0]);
                    }
                }
                HirLiteral::Bool(b) => self.hasher.update(&[13, u8::from(*b)]),
                HirLiteral::Nil => self.hasher.update(&[14]),
            }
        }
    }

    impl HirVisitor for SpaceBodyHasher<'_> {
        fn visit_space(&mut self, space: &HirSpaceDecl) {
            self.hash_str("space");
            self.hash_sym(space.name);
            self.hasher
                .update(&(space.type_params.len() as u64).to_be_bytes());
            self.hasher
                .update(&(space.witness_kinds.len() as u64).to_be_bytes());
            for kind in &space.witness_kinds {
                let tag = match kind {
                    None => 0,
                    Some(radix_module::syntax::SpaceParamKind::Space) => 1,
                    Some(radix_module::syntax::SpaceParamKind::Point) => 2,
                };
                self.hasher.update(&[tag]);
            }
            self.hasher
                .update(&(space.value_params.len() as u64).to_be_bytes());
            for param in &space.value_params {
                self.hash_sym(param.name);
                self.hash_type(param.ty);
                self.hasher.update(&[u8::from(param.default.is_some())]);
            }
            for tp in &space.type_params {
                self.hash_sym(tp.name);
                let kind_tag = match tp.kind {
                    GenericParamKind::Type => 1u8,
                    GenericParamKind::Size => 2u8,
                    GenericParamKind::Policy => 3u8,
                };
                self.hasher.update(&[kind_tag]);
                match &tp.domain {
                    None => self.hasher.update(&[0]),
                    Some(HirTypeParamDomain::Named { enum_name, members }) => {
                        self.hasher.update(&[1]);
                        self.hash_sym(*enum_name);
                        self.hasher.update(&(members.len() as u64).to_be_bytes());
                        for m in members {
                            self.hash_sym(*m);
                        }
                    }
                    Some(HirTypeParamDomain::Members(members)) => {
                        self.hasher.update(&[2]);
                        self.hasher.update(&(members.len() as u64).to_be_bytes());
                        for m in members {
                            self.hash_sym(*m);
                        }
                    }
                }
            }
            self.hasher.update(&[u8::from(space.derived.is_some())]);
            walk_space(self, space);
        }

        fn visit_space_axis(&mut self, axis: &HirSpaceAxis) {
            self.hash_str("axis");
            self.hasher.update(&axis.order.to_be_bytes());
            self.hash_sym(axis.name);
            self.hash_type(axis.ty);
            self.hasher
                .update(&(axis.annotations.len() as u64).to_be_bytes());
            walk_space_axis(self, axis);
        }

        fn visit_space_constraint(&mut self, constraint: &HirSpaceConstraint) {
            self.hash_str("constraint");
            let polarity_tag = match constraint.polarity {
                SpaceConstraintPolarity::With => 1u8,
                SpaceConstraintPolarity::Without => 2u8,
            };
            self.hasher.update(&[polarity_tag]);
            self.hasher
                .update(&(constraint.annotations.len() as u64).to_be_bytes());
            walk_space_constraint(self, constraint);
        }

        fn visit_space_method(&mut self, method: &HirSpaceMethod) {
            self.hash_str("method");
            self.hash_sym(method.name);
            self.hash_type(method.ret_ty);
            self.hasher
                .update(&(method.annotations.len() as u64).to_be_bytes());
            self.hasher
                .update(&(method.axis_deps.len() as u64).to_be_bytes());
            for dep in &method.axis_deps {
                self.hasher.update(&dep.0.to_be_bytes());
            }
            walk_space_method(self, method);
        }

        fn visit_space_expr(&mut self, space: &HirSpaceExpr) {
            self.hash_str("space-expr");
            match &space.kind {
                HirSpaceExprKind::Named { path, .. } => {
                    self.hasher.update(&[1]);
                    self.hasher.update(&(path.len() as u64).to_be_bytes());
                    for seg in path {
                        self.hash_sym(*seg);
                    }
                }
                HirSpaceExprKind::Paren(_) => {
                    self.hasher.update(&[2]);
                }
                HirSpaceExprKind::Apply { args, .. } => {
                    self.hasher.update(&[8]);
                    self.hasher.update(&(args.len() as u64).to_be_bytes());
                }
                HirSpaceExprKind::Binder {
                    op,
                    binder_def_id,
                    domain,
                    body,
                    ..
                } => {
                    self.hasher.update(&[9]);
                    self.hasher.update(&[match op {
                        radix_module::syntax::SpaceBinderOp::Sum => 0,
                        radix_module::syntax::SpaceBinderOp::Product => 1,
                    }]);
                    // Domain is outside the binder's scope; alpha-normalize body uses
                    // via De Bruijn depth so renaming the binder preserves the digest.
                    self.visit_space_expr(domain);
                    self.binders.push(*binder_def_id);
                    self.visit_space_expr(body);
                    self.binders.pop();
                    return;
                }
                HirSpaceExprKind::Specialize { args, .. } => {
                    self.hasher.update(&[3]);
                    self.hasher.update(&(args.len() as u64).to_be_bytes());
                    for arg in args {
                        self.hash_applied_arg(arg);
                    }
                }
                HirSpaceExprKind::Refine { constraints, .. } => {
                    self.hasher.update(&[4]);
                    self.hasher
                        .update(&(constraints.len() as u64).to_be_bytes());
                }
                HirSpaceExprKind::Binary { op, .. } => {
                    self.hasher.update(&[5]);
                    self.hash_str(&format!("{op:?}"));
                }
                HirSpaceExprKind::Mapping { .. } => {
                    self.hasher.update(&[6]);
                }
                HirSpaceExprKind::Relation { .. } => {
                    self.hasher.update(&[7]);
                }
            }
            walk_space_expr(self, space);
        }

        fn visit_annotation(&mut self, annotation: &HirAnnotation) {
            self.hash_str("annotation");
            self.hash_sym(annotation.family);
            self.hasher.update(&[
                u8::from(annotation.brace_authored),
                u8::from(annotation.has_unpromoted_args),
            ]);
            self.hasher
                .update(&(annotation.fields.len() as u64).to_be_bytes());
            for field in &annotation.fields {
                self.hash_sym(field.name);
                match &field.value {
                    HirAnnotationValue::Expr(_) => self.hasher.update(&[1]),
                    HirAnnotationValue::Type(ty) => {
                        self.hasher.update(&[2]);
                        self.hash_type(*ty);
                    }
                    HirAnnotationValue::Symbol(sym) => {
                        self.hasher.update(&[3]);
                        self.hash_sym(*sym);
                    }
                    HirAnnotationValue::String(sym) => {
                        self.hasher.update(&[4]);
                        self.hash_sym(*sym);
                    }
                    HirAnnotationValue::Bool(val) => {
                        self.hasher.update(&[5, u8::from(*val)]);
                    }
                    HirAnnotationValue::Int(val) => {
                        self.hasher.update(&[6]);
                        self.hasher.update(&val.to_be_bytes());
                    }
                    HirAnnotationValue::Float(val) => {
                        self.hasher.update(&[7]);
                        self.hasher.update(&val.to_bits().to_be_bytes());
                    }
                    HirAnnotationValue::Nil => {
                        self.hasher.update(&[8]);
                    }
                }
            }
            walk_annotation(self, annotation);
        }

        fn visit_object_field(&mut self, field: &HirObjectField) {
            match &field.key {
                HirObjectKey::Ident(sym) => {
                    self.hasher.update(&[1]);
                    self.hash_sym(*sym);
                }
                HirObjectKey::String(sym) => {
                    self.hasher.update(&[2]);
                    self.hash_sym(*sym);
                }
                HirObjectKey::Computed(_) => {
                    self.hasher.update(&[3]);
                }
                HirObjectKey::Spread(_) => {
                    self.hasher.update(&[4]);
                }
            }
            self.hasher.update(&[u8::from(field.value.is_some())]);
            walk_object_field(self, field);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            self.hash_str(&format!("{:?}", std::mem::discriminant(&expr.kind)));
            match expr.ty {
                Some(ty) => {
                    self.hasher.update(&[1]);
                    self.hash_type(ty);
                }
                None => self.hasher.update(&[0]),
            }
            match &expr.kind {
                HirExpressionKind::Literal(lit) => self.hash_literal(lit),
                HirExpressionKind::Path(def_id) => {
                    if let Some(pos) = self.binders.iter().rev().position(|id| *id == *def_id) {
                        self.hash_str("binder-var");
                        self.hasher.update(&(pos as u64).to_be_bytes());
                    } else {
                        self.hasher.update(&def_id.0.to_be_bytes());
                    }
                }
                HirExpressionKind::Binary(op, _, _) => {
                    self.hash_str(&format!("{op:?}"));
                }
                HirExpressionKind::Unary(op, _) => {
                    self.hash_str(&format!("{op:?}"));
                }
                HirExpressionKind::Field(_, sym) => {
                    self.hash_sym(*sym);
                }
                HirExpressionKind::MethodCall(_, sym, type_args, _, _) => {
                    self.hash_sym(*sym);
                    self.hasher.update(&(type_args.len() as u64).to_be_bytes());
                    for ty in type_args {
                        self.hash_type(*ty);
                    }
                }
                HirExpressionKind::Range {
                    implied_start,
                    descending,
                    kind,
                    ..
                } => {
                    self.hasher
                        .update(&[u8::from(*implied_start), u8::from(*descending)]);
                    self.hash_str(&format!("{kind:?}"));
                }
                HirExpressionKind::PointConstruct { target, .. } => {
                    self.hash_type(*target);
                }
                HirExpressionKind::SpaceSpecialize { .. } => {
                    self.hash_str("space_specialize");
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut hasher = handroll::Sha256::new();
    hasher.update(b"faber.ir-cache.space-bodies.v2\0");
    hasher.update(&(spaces.len() as u64).to_be_bytes());
    let mut visitor = SpaceBodyHasher {
        hasher,
        types,
        interner,
        binders: Vec::new(),
    };
    for space in spaces {
        visitor.visit_space(space);
    }
    finish_sha256("space_bodies_digest", visitor.hasher).map(Some)
}

#[cfg(test)]
#[path = "invalidation_plan_test.rs"]
mod invalidation_plan_test;
