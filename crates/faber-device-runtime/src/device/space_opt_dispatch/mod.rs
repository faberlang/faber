//! Staged device space-optimization planner, program builder, CPU KIR executor,
//! and `kir_grid_units` integration (`#3105`).
//!
//! Connects device factor preparation (`space_opt_prep`, `#3100`), dense fold
//! (`space_opt_dense`, `#3101`), prefix bounds (`space_opt_bounds`, `#3102`),
//! survivor compaction (`space_opt_compact`, `#3103`), and compacted suffix fold
//! (`space_opt_suffix`, `#3104`) under an explicit checked memory budget.

#[cfg(feature = "mir-clif")]
mod clif_stage;
#[cfg(feature = "mir-clif")]
pub mod executor;
pub mod grid_hook;
pub mod plan;
pub mod program;
mod rewrite;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "../space_opt_dispatch_edge_test.rs"]
mod space_opt_dispatch_edge_test;
#[cfg(all(test, feature = "mir-clif"))]
#[path = "../space_opt_dispatch_test.rs"]
mod space_opt_dispatch_test;

#[cfg(feature = "mir-clif")]
pub use clif_stage::SpaceOptInvokeInputs;
#[cfg(all(test, feature = "mir-clif"))]
pub(crate) use clif_stage::alloc_program_scratches;
#[cfg(feature = "mir-clif")]
pub use executor::{CompiledCpuKirSpaceOpt, SpaceOptInvokeTimings};
pub use grid_hook::try_lower_virtual_space_opt_programs;
pub use plan::{
    SpaceOptBoundedTilePlan, SpaceOptDensePlanSummary, SpaceOptDeviceBudgetConfig,
    SpaceOptDeviceRoute, SpaceOptDeviceRoutePreference, plan_device_space_opt_route,
};
pub use program::{
    MAX_SINGLE_PROGRAM_TILES, SpaceOptStagedBundle, build_bounded_single_program,
    build_staged_bundle,
};

use radix_kir::ir::StorePolicy;
use radix_kir::{Determinism, KernelTier, ScalarType};
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_bounds::SpaceOptBoundsError;
use radix_kir_lower::space_opt_compact::SpaceOptCompactError;
use radix_kir_lower::space_opt_dense::{SpaceOptDenseError, SpaceOptDenseMembership};
use radix_kir_lower::space_opt_prep::{SpaceOptPrepError, SpaceOptPrepSource};
use radix_kir_lower::space_opt_suffix::SpaceOptSuffixError;
use std::fmt;

/// Executed route kind recorded in [`SpaceOptDispatchReceipt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceOptExecutedRouteKind {
    BoundedTiled,
    DenseFactored,
    OrdinaryDevice,
}

/// Structured execution receipt emitted by [`CompiledCpuKirSpaceOpt::invoke`]
/// for telemetry and downstream verification (`#3106`, `#3108`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptDispatchReceipt {
    pub target_id: String,
    pub route: SpaceOptExecutedRouteKind,
    pub split_depth: Option<usize>,
    pub tile_len: Option<u64>,
    pub num_tiles: u64,
    pub peak_scratch_bytes: u64,
    pub budget_bytes: u64,
    pub dispatch_count: u64,
    pub stage_launch_count: u64,
    pub sync_count: u64,
    pub readback_count: u64,
    pub seed_prefixes: u64,
    pub active_prefixes: Option<u64>,
    pub skipped_prefixes: Option<u64>,
    pub scored_members: Option<u64>,
    pub succeeded: bool,
}

/// Problem contract passed to [`plan_device_space_opt_route`] and program builders.
#[derive(Debug, Clone)]
pub struct SpaceOptDispatchSpec {
    pub program_name: String,
    pub prep_source: SpaceOptPrepSource,
    pub output_name: String,
    pub output_elem: ScalarType,
    pub output_policy: StorePolicy,
    pub arg_coords: ArgCoords,
    pub result_presence_name: Option<String>,
    pub fallback: Option<i64>,
    pub membership: Option<SpaceOptDenseMembership>,
    pub allow_masked_dense_table_reads: bool,
    pub tier: KernelTier,
    pub determinism: Determinism,
}

impl SpaceOptDispatchSpec {
    /// Construct a dispatch spec with standard defaults (`Plain`, `Flat`, deterministic).
    #[must_use]
    pub fn new(
        program_name: impl Into<String>,
        prep_source: SpaceOptPrepSource,
        output_name: impl Into<String>,
        output_elem: ScalarType,
    ) -> Self {
        Self {
            program_name: program_name.into(),
            prep_source,
            output_name: output_name.into(),
            output_elem,
            output_policy: StorePolicy::Plain,
            arg_coords: ArgCoords::Flat,
            result_presence_name: None,
            fallback: None,
            membership: None,
            allow_masked_dense_table_reads: false,
            tier: KernelTier::Default,
            determinism: Determinism::Deterministic,
        }
    }
}

/// Structured fail-closed error returned by staged device planning, building, or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptDispatchError {
    UnsupportedTarget(&'static str),
    InvalidPlan(&'static str),
    Prep(SpaceOptPrepError),
    Dense(SpaceOptDenseError),
    Bounds(SpaceOptBoundsError),
    Compact(SpaceOptCompactError),
    Suffix(SpaceOptSuffixError),
    KirValidation(String),
    TooManyTilesForSingleProgram {
        num_bounded_tiles: u64,
        limit: u64,
    },
    OrdinaryRouteSelected {
        reason: String,
    },
    ResourceGuard {
        detail: String,
        receipt: Box<SpaceOptDispatchReceipt>,
    },
    KernelFault {
        stage: String,
        fault_kind: u32,
        detail: u32,
        receipt: Box<SpaceOptDispatchReceipt>,
    },
}

impl From<SpaceOptPrepError> for SpaceOptDispatchError {
    fn from(value: SpaceOptPrepError) -> Self {
        Self::Prep(value)
    }
}

impl From<SpaceOptDenseError> for SpaceOptDispatchError {
    fn from(value: SpaceOptDenseError) -> Self {
        Self::Dense(value)
    }
}

impl From<SpaceOptBoundsError> for SpaceOptDispatchError {
    fn from(value: SpaceOptBoundsError) -> Self {
        Self::Bounds(value)
    }
}

impl From<SpaceOptCompactError> for SpaceOptDispatchError {
    fn from(value: SpaceOptCompactError) -> Self {
        Self::Compact(value)
    }
}

impl From<SpaceOptSuffixError> for SpaceOptDispatchError {
    fn from(value: SpaceOptSuffixError) -> Self {
        Self::Suffix(value)
    }
}

impl fmt::Display for SpaceOptDispatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedTarget(msg) => write!(f, "unsupported target: {msg}"),
            Self::InvalidPlan(msg) => write!(f, "invalid space-opt dispatch plan: {msg}"),
            Self::Prep(err) => write!(f, "prep error: {err}"),
            Self::Dense(err) => write!(f, "dense fold error: {err}"),
            Self::Bounds(err) => write!(f, "prefix bounds error: {err}"),
            Self::Compact(err) => write!(f, "compaction error: {err}"),
            Self::Suffix(err) => write!(f, "suffix fold error: {err}"),
            Self::KirValidation(msg) => write!(f, "KIR validation failed: {msg}"),
            Self::TooManyTilesForSingleProgram {
                num_bounded_tiles,
                limit,
            } => write!(
                f,
                "single-program dispatch limited to {limit} bounded tiles, got {num_bounded_tiles}"
            ),
            Self::OrdinaryRouteSelected { reason } => {
                write!(f, "ordinary device route selected: {reason}")
            }
            Self::ResourceGuard { detail, .. } => write!(f, "resource guard failure: {detail}"),
            Self::KernelFault {
                stage,
                fault_kind,
                detail,
                ..
            } => write!(
                f,
                "kernel fault in stage `{stage}` (kind={fault_kind}, detail={detail})"
            ),
        }
    }
}

impl std::error::Error for SpaceOptDispatchError {}
