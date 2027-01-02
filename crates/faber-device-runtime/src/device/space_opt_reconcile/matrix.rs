//! Reconciliation error, backend matrix summary, and winner decoding helpers (`#3108`).

use super::audit::SpaceOptAuditError;
use super::host_eval::{decode_coords_row_major, evaluate_point_direct};
use super::{
    SpaceOptExecutionRoute, SpaceOptExecutionTier, SpaceOptRunReconciliation,
    SpaceOptTimingBreakdown,
};
use crate::device::space_opt_dispatch::{
    SpaceOptDispatchError, SpaceOptDispatchSpec, SpaceOptInvokeInputs,
};
use radix_kir::ScalarType;
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_mir::MirDeviceSpaceExtremumOp;
use std::fmt;
use std::time::Instant;

/// Structured fail-closed error returned by [`super::harness::reconcile_cpu_kir_routes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptReconcileError {
    Dispatch(SpaceOptDispatchError),
    Audit(SpaceOptAuditError),
    InvalidSpec(String),
    RouteDeclined { route: &'static str, reason: String },
    WinnerMismatch { detail: String },
    WorkCounterMismatch { detail: String },
    BudgetViolation { detail: String },
    UninstrumentedOverhead { detail: String },
}

impl From<SpaceOptDispatchError> for SpaceOptReconcileError {
    fn from(value: SpaceOptDispatchError) -> Self {
        Self::Dispatch(value)
    }
}

impl From<SpaceOptAuditError> for SpaceOptReconcileError {
    fn from(value: SpaceOptAuditError) -> Self {
        Self::Audit(value)
    }
}

impl fmt::Display for SpaceOptReconcileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dispatch(err) => write!(f, "dispatch error: {err}"),
            Self::Audit(err) => write!(f, "coverage audit error: {err}"),
            Self::InvalidSpec(msg) => write!(f, "invalid spec: {msg}"),
            Self::RouteDeclined { route, reason } => {
                write!(f, "route `{route}` declined: {reason}")
            }
            Self::WinnerMismatch { detail } => write!(f, "winner mismatch: {detail}"),
            Self::WorkCounterMismatch { detail } => write!(f, "work counter mismatch: {detail}"),
            Self::BudgetViolation { detail } => write!(f, "budget invariant failed: {detail}"),
            Self::UninstrumentedOverhead { detail } => {
                write!(f, "uninstrumented overhead check failed: {detail}")
            }
        }
    }
}

impl std::error::Error for SpaceOptReconcileError {}

/// Single-row backend comparison summary separating `CpuKir`,
/// `MetalEmissionOnly`, `MetalHardware`, and `Skipped` without conflation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptBackendMatrixRow {
    pub problem_name: String,
    pub route: SpaceOptExecutionRoute,
    pub tier: SpaceOptExecutionTier,
    pub target_id: String,
    pub executed_on_hardware: bool,
    pub emission_only: bool,
    pub skipped: bool,
    pub skip_reason: Option<String>,
    pub winner_valid: bool,
    pub winner_score: Option<i64>,
    pub winner_ordinal: Option<u64>,
    pub uniquely_scored_points: Option<u64>,
    pub certified_exclusions: Option<u64>,
    pub peak_scratch_bytes: u64,
    pub budget_bytes: u64,
    pub sync_count: u64,
    pub readback_count: u64,
    pub timings: SpaceOptTimingBreakdown,
}

impl SpaceOptBackendMatrixRow {
    /// Summarize a completed [`SpaceOptRunReconciliation`] into a matrix row.
    #[must_use]
    pub fn from_reconciliation(
        problem_name: impl Into<String>,
        rec: &SpaceOptRunReconciliation,
    ) -> Self {
        let (executed_on_hardware, emission_only, skipped, skip_reason) = match &rec.tier {
            SpaceOptExecutionTier::HostClif | SpaceOptExecutionTier::CpuKir => {
                (false, false, false, None)
            }
            SpaceOptExecutionTier::MetalEmissionOnly => (false, true, false, None),
            SpaceOptExecutionTier::MetalHardware => (true, false, false, None),
            SpaceOptExecutionTier::Skipped { reason } => (false, false, true, Some(reason.clone())),
        };
        let (uniquely_scored_points, certified_exclusions) = (
            rec.measured.uniquely_scored_points,
            rec.measured.certified_exclusions,
        );
        Self {
            problem_name: problem_name.into(),
            route: rec.route,
            tier: rec.tier.clone(),
            target_id: rec.target_id.clone(),
            executed_on_hardware,
            emission_only,
            skipped,
            skip_reason,
            winner_valid: rec.winner_valid,
            winner_score: rec.winner_score,
            winner_ordinal: rec.winner_ordinal,
            uniquely_scored_points,
            certified_exclusions,
            peak_scratch_bytes: rec.measured.peak_scratch_bytes,
            budget_bytes: rec.estimated.budget_bytes,
            sync_count: rec.sync_count,
            readback_count: rec.readback_count,
            timings: rec.timings,
        }
    }

    /// Record a skipped backend execution cleanly without conflating it with hardware.
    #[must_use]
    pub fn skipped(
        problem_name: impl Into<String>,
        route: SpaceOptExecutionRoute,
        target_id: impl Into<String>,
        reason: impl Into<String>,
        budget_bytes: u64,
    ) -> Self {
        let reason_str = reason.into();
        Self {
            problem_name: problem_name.into(),
            route,
            tier: SpaceOptExecutionTier::Skipped {
                reason: reason_str.clone(),
            },
            target_id: target_id.into(),
            executed_on_hardware: false,
            emission_only: false,
            skipped: true,
            skip_reason: Some(reason_str),
            winner_valid: false,
            winner_score: None,
            winner_ordinal: None,
            uniquely_scored_points: None,
            certified_exclusions: None,
            peak_scratch_bytes: 0,
            budget_bytes,
            sync_count: 0,
            readback_count: 0,
            timings: SpaceOptTimingBreakdown::default(),
        }
    }

    /// Record a Metal compile/emission-only check separately from hardware execution.
    #[must_use]
    pub fn metal_emission_only(
        problem_name: impl Into<String>,
        route: SpaceOptExecutionRoute,
        target_id: impl Into<String>,
        peak_scratch_bytes: u64,
        budget_bytes: u64,
        prep_ns: u64,
    ) -> Self {
        Self {
            problem_name: problem_name.into(),
            route,
            tier: SpaceOptExecutionTier::MetalEmissionOnly,
            target_id: target_id.into(),
            executed_on_hardware: false,
            emission_only: true,
            skipped: false,
            skip_reason: None,
            winner_valid: false,
            winner_score: None,
            winner_ordinal: None,
            uniquely_scored_points: None,
            certified_exclusions: None,
            peak_scratch_bytes,
            budget_bytes,
            sync_count: 0,
            readback_count: 0,
            timings: SpaceOptTimingBreakdown {
                prep_ns,
                synchronized_search_ns: 0,
                replay_ns: 0,
            },
        }
    }
}

/// Verification report for the uninstrumented (`enable_work_counters = false`) control run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptUninstrumentedCheck {
    pub reconciliation: SpaceOptRunReconciliation,
    pub allocated_device_bytes: u64,
    pub instrumented_allocated_device_bytes: u64,
    pub counter_bytes_overhead: u64,
    pub full_grid_log_bytes: u64,
}

/// Full multi-route reconciliation report across `DirectHost`, `DenseDevice`,
/// `BoundedDevice`, and optional uninstrumented bounded control.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptReconcileSuiteReport {
    pub direct_host: SpaceOptRunReconciliation,
    pub dense_device: SpaceOptRunReconciliation,
    pub bounded_device: SpaceOptRunReconciliation,
    pub uninstrumented_bounded: Option<SpaceOptUninstrumentedCheck>,
    pub backend_matrix: Vec<SpaceOptBackendMatrixRow>,
}

pub(super) fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

pub(super) fn domain_capacity(extents: &[u64]) -> Result<u64, SpaceOptReconcileError> {
    extents
        .iter()
        .try_fold(1u64, |acc, &e| acc.checked_mul(e))
        .ok_or_else(|| SpaceOptReconcileError::InvalidSpec("domain capacity overflow".to_owned()))
}

pub(super) fn output_buffer_len(spec: &SpaceOptDispatchSpec) -> usize {
    let cells = match spec.arg_coords {
        ArgCoords::Flat => 1usize,
        ArgCoords::RowMajor { rank } => usize::from(rank),
    };
    cells * (spec.output_elem.size_bytes() as usize)
}

fn decode_scalar_i64(bytes: &[u8], elem: ScalarType) -> Result<i64, SpaceOptReconcileError> {
    match elem {
        ScalarType::I32 if bytes.len() >= 4 => Ok(i64::from(i32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ]))),
        ScalarType::I64 if bytes.len() >= 8 => Ok(i64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])),
        ScalarType::U32 if bytes.len() >= 4 => Ok(i64::from(u32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ]))),
        ScalarType::U64 if bytes.len() >= 8 => {
            let v = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            i64::try_from(v).map_err(|_| {
                SpaceOptReconcileError::InvalidSpec("u64 output overflows i64".to_owned())
            })
        }
        _ => Err(SpaceOptReconcileError::InvalidSpec(format!(
            "unsupported output element {elem:?} or short buffer"
        ))),
    }
}

pub(super) fn decode_device_winner(
    spec: &SpaceOptDispatchSpec,
    inputs: &SpaceOptInvokeInputs<'_>,
    out_buf: &[u8],
    pres_buf: &[u8],
) -> Result<(bool, Option<i64>, Option<u64>), SpaceOptReconcileError> {
    let plan = spec.prep_source.plan();
    let capacity = domain_capacity(&plan.ordered_extents)?;
    let winner_valid = if spec.result_presence_name.is_some() {
        pres_buf.len() >= 4
            && u32::from_le_bytes([pres_buf[0], pres_buf[1], pres_buf[2], pres_buf[3]]) == 1
    } else {
        true
    };
    if !winner_valid {
        if matches!(
            plan.op,
            MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max
        ) && let Some(fb) = spec.fallback
        {
            let written = decode_scalar_i64(out_buf, spec.output_elem)?;
            if written != fb {
                return Err(SpaceOptReconcileError::WinnerMismatch {
                    detail: format!(
                        "empty-domain fallback mismatch: device wrote {written}, expected {fb}"
                    ),
                });
            }
            return Ok((false, Some(fb), None));
        }
        return Ok((false, None, None));
    }
    match plan.op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            let score = decode_scalar_i64(out_buf, spec.output_elem)?;
            Ok((true, Some(score), None))
        }
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
            let elem_bytes = spec.output_elem.size_bytes() as usize;
            let ord = match spec.arg_coords {
                ArgCoords::Flat => {
                    let raw = decode_scalar_i64(out_buf, spec.output_elem)?;
                    let ord =
                        u64::try_from(raw).map_err(|_| SpaceOptReconcileError::WinnerMismatch {
                            detail: format!("negative winner ordinal {raw}"),
                        })?;
                    if ord >= capacity {
                        return Err(SpaceOptReconcileError::WinnerMismatch {
                            detail: format!(
                                "decoded ordinal {ord} out of bounds for capacity {capacity}"
                            ),
                        });
                    }
                    ord
                }
                ArgCoords::RowMajor { rank } => {
                    if usize::from(rank) != plan.ordered_extents.len() {
                        return Err(SpaceOptReconcileError::InvalidSpec(
                            "RowMajor rank mismatch with ordered_extents".to_owned(),
                        ));
                    }
                    let mut ord = 0u64;
                    for axis in 0..usize::from(rank) {
                        let start = axis * elem_bytes;
                        let coord_i64 = decode_scalar_i64(&out_buf[start..], spec.output_elem)?;
                        let coord = u64::try_from(coord_i64).map_err(|_| {
                            SpaceOptReconcileError::WinnerMismatch {
                                detail: format!("negative coordinate {coord_i64} on axis {axis}"),
                            }
                        })?;
                        let extent = plan.ordered_extents[axis];
                        if coord >= extent {
                            return Err(SpaceOptReconcileError::WinnerMismatch {
                                detail: format!(
                                    "decoded coordinate {coord} on axis {axis} exceeds extent {extent}"
                                ),
                            });
                        }
                        ord = ord
                            .checked_mul(extent)
                            .and_then(|v| v.checked_add(coord))
                            .ok_or_else(|| SpaceOptReconcileError::WinnerMismatch {
                                detail: "decoded ordinal overflow".to_owned(),
                            })?;
                    }
                    if ord >= capacity {
                        return Err(SpaceOptReconcileError::WinnerMismatch {
                            detail: format!(
                                "decoded ordinal {ord} out of bounds for capacity {capacity}"
                            ),
                        });
                    }
                    ord
                }
            };
            let coords = decode_coords_row_major(&plan.ordered_extents, ord);
            let score = evaluate_point_direct(&spec.prep_source, inputs, &coords)?;
            Ok((true, Some(score), Some(ord)))
        }
    }
}

pub(super) fn check_scratch_budget(
    route_label: &str,
    measured: u64,
    estimated: u64,
    budget: u64,
) -> Result<(), SpaceOptReconcileError> {
    if measured > estimated || estimated > budget {
        return Err(SpaceOptReconcileError::BudgetViolation {
            detail: format!(
                "{route_label}: measured={measured}, estimated={estimated}, budget={budget}"
            ),
        });
    }
    Ok(())
}

pub(super) fn verify_winner_parity(
    route_label: &str,
    oracle: &SpaceOptRunReconciliation,
    candidate: &SpaceOptRunReconciliation,
) -> Result<(), SpaceOptReconcileError> {
    if oracle.winner_valid != candidate.winner_valid {
        return Err(SpaceOptReconcileError::WinnerMismatch {
            detail: format!(
                "{route_label} validity {} != DirectHost {}",
                candidate.winner_valid, oracle.winner_valid
            ),
        });
    }
    if oracle.winner_score != candidate.winner_score {
        return Err(SpaceOptReconcileError::WinnerMismatch {
            detail: format!(
                "{route_label} score {:?} != DirectHost {:?}",
                candidate.winner_score, oracle.winner_score
            ),
        });
    }
    if let (Some(o_ord), Some(c_ord)) = (oracle.winner_ordinal, candidate.winner_ordinal)
        && o_ord != c_ord
    {
        return Err(SpaceOptReconcileError::WinnerMismatch {
            detail: format!("{route_label} ordinal {c_ord} != DirectHost {o_ord}"),
        });
    }
    Ok(())
}
