//! Reconciliation and work-audit framework across direct host, dense device,
//! and bounded device space-optimization executions (`#3108`).
//!
//! Separates measured execution facts from estimated planner facts, tracks
//! seed/pilot probes and float refinement replays independently from unique
//! scored coverage, and verifies exact per-position or disjoint-range coverage
//! without introducing full-grid logs or extra syncs on production paths.

pub mod audit;
#[cfg(feature = "mir-clif")]
mod bounded_sim;
#[cfg(feature = "mir-clif")]
pub mod harness;
#[cfg(feature = "mir-clif")]
mod host_eval;
#[cfg(feature = "mir-clif")]
mod matrix;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "../space_opt_reconcile_test.rs"]
mod space_opt_reconcile_test;

pub use audit::{SpaceOptAuditError, reconcile_disjoint_ranges, reconcile_small_domain_coverage};
#[cfg(feature = "mir-clif")]
pub use harness::{
    SpaceOptBackendMatrixRow, SpaceOptReconcileConfig, SpaceOptReconcileError,
    SpaceOptReconcileSuiteReport, SpaceOptUninstrumentedCheck, reconcile_cpu_kir_routes,
    reconcile_cpu_kir_routes_with_config,
};

/// Execution route taken by a space-optimization run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceOptExecutionRoute {
    DirectHost,
    OrdinaryDevice,
    DenseDevice,
    BoundedDevice,
    HostFloatRefined,
}

/// Execution backend tier, separating emission-only, CPU KIR, and hardware runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptExecutionTier {
    HostClif,
    CpuKir,
    MetalEmissionOnly,
    MetalHardware,
    Skipped { reason: String },
}

/// Measured work counters observed for a single execution.
///
/// All fields here represent observed/measured work and are kept strictly
/// distinct from planner estimates in [`SpaceOptEstimatedPlanFacts`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptMeasuredWork {
    pub domain_capacity: u64,
    pub known_valid_count: Option<u64>,
    pub static_holes: Option<u64>,
    pub prefix_decisions: Option<u64>,
    pub admitted_prefixes: Option<u64>,
    pub eliminated_prefixes: Option<u64>,
    pub uniquely_scored_points: Option<u64>,
    pub certified_exclusions: Option<u64>,
    pub seed_or_pilot_probes: u64,
    pub refinement_replays: u64,
    pub preparation_cells: u64,
    pub peak_scratch_bytes: u64,
}

/// Planner estimates and budget bounds associated with a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptEstimatedPlanFacts {
    pub estimated_peak_scratch_bytes: u64,
    pub budget_bytes: u64,
    pub split_depth: Option<usize>,
    pub tile_len: Option<u64>,
}

/// Stage-level nanosecond timing breakdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpaceOptTimingBreakdown {
    pub prep_ns: u64,
    pub synchronized_search_ns: u64,
    pub replay_ns: u64,
}

/// Exact small-domain coverage audit summary over original domain ordinals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmallDomainAuditSummary {
    pub domain_capacity: u64,
    pub known_valid_count: u64,
    pub static_holes: u64,
    pub uniquely_scored_points: u64,
    pub certified_exclusions: u64,
    pub seed_or_pilot_probes: u64,
    pub refinement_replays: u64,
}

/// Large-domain disjoint half-open range partition audit summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisjointRangeAuditSummary {
    pub domain_capacity: u64,
    pub known_valid_count: u64,
    pub static_holes: u64,
    pub uniquely_scored_points: u64,
    pub certified_exclusions: u64,
    pub scored_range_count: usize,
    pub excluded_range_count: usize,
    pub static_hole_range_count: usize,
}

/// Coverage verification status for an execution run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptCoverageKind {
    ExactSmallDomain(SmallDomainAuditSummary),
    DisjointRanges(DisjointRangeAuditSummary),
    Unavailable { reason: &'static str },
}

/// Complete reconciliation report for one execution route/tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptRunReconciliation {
    pub route: SpaceOptExecutionRoute,
    pub tier: SpaceOptExecutionTier,
    pub target_id: String,
    pub measured: SpaceOptMeasuredWork,
    pub estimated: SpaceOptEstimatedPlanFacts,
    pub timings: SpaceOptTimingBreakdown,
    pub coverage: SpaceOptCoverageKind,
    pub dispatch_count: u64,
    pub sync_count: u64,
    pub readback_count: u64,
    pub instrumentation_enabled: bool,
    pub winner_valid: bool,
    pub winner_score: Option<i64>,
    pub winner_ordinal: Option<u64>,
}
