//! Mixed-duration Metal corpus scheduler, shared cost history, and parity comparison harness.
//!
//! Compares three worker-pool scheduling strategies over the same mixed Metal case list:
//! - [`MetalSchedulePolicy::StaticShards`]: stride assignment (`index % workers == worker_id`).
//! - [`MetalSchedulePolicy::NextAvailable`]: shared FIFO queue drained by whichever worker finishes
//!   next.
//! - [`MetalSchedulePolicy::CostPrioritized`]: longest-processing-time-first (LPT) assignment
//!   backed by a shared [`CostHistory`], with deterministic cold-history fallback and explicit
//!   guards for both **first completion** and **starvation**.
//!
//! ## Addressing the Prototype's Delayed First Result
//!
//! In the experimental resident Metal pool (`tools/resident-spike/src/bin/metal_pool.rs`), pure
//! cost-descending dispatch lowered median wall time from 16.54 s (static shards) to 11.45 s by
//! front-loading expensive cases so tail stragglers overlap with shorter work. That pure LPT order
//! delayed the first completion because every worker began with a slow fixture.
//!
//! [`PriorityGuardConfig`] resolves that trade-off without losing tail overlap:
//! - `fast_head_count`: reserves up to `fast_head_count.min(workers.saturating_sub(1))` initial
//!   dispatches for the cheapest known case so an early verdict lands quickly while remaining
//!   workers immediately start the heaviest known cases. Setting `fast_head_count = 0` reproduces
//!   pure LPT for direct comparison.
//! - `max_deferrals`: bounds how many higher-priority dispatches may jump ahead of any earlier
//!   pending case before aging promotes it to the front, preventing starvation of short or cold
//!   fixtures.
//! - `unknown_placement`: explicitly places cold (unmeasured or fingerprint-changed) cases relative
//!   to warm-history entries (`FifoFallback` uses the pending median estimate, `AfterKnownHot`
//!   defers behind hot cases, `ProbeEarly` measures them first).
//!
//! ## Lifecycle & Accounting Guarantees
//!
//! - Workers retain a single context and pipeline cache across healthy cases while resetting
//!   per-case buffers after every case (`retained_buffers_after == 0`).
//! - Every case emits a [`CaseLaunchReceipt`] attributed to its exact `case_id`, preserving
//!   device placement and keeping `Missing` and `ZeroLaunch` cases explicitly visible.
//! - [`verify_schedule_parity`] requires identical per-`case_id` verdicts, device placement, and
//!   launch counts across all policies and input orderings, plus zero retained per-case buffers.
//! - [`SupervisorCostDispatch`] exposes the same cost-history and anti-starvation logic through
//!   [`super::supervisor::DispatchPolicy`] for direct integration with `ResidentSupervisor`.
//!
//! This module does not change the existing `faber corpus` command, target oracles, or CI policy.

#[cfg(test)]
#[path = "metal_scheduler_test.rs"]
mod metal_scheduler_test;

use super::manifest::ManifestCase;
use super::supervisor::{DispatchPolicy, JobSpec};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static HISTORY_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Persisted schema version for [`CostHistory`].
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const COST_HISTORY_VERSION: u32 = 1;
/// Default number of initial worker dispatches reserved for fast-probe first completion.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_FAST_HEAD_COUNT: usize = 1;
/// Default maximum deferrals allowed before aging promotes a waiting case.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_MAX_DEFERRALS: usize = 4;

/// Scheduling policy compared on identical mixed-duration Metal case lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum MetalSchedulePolicy {
    /// Fixed stride assignment (`index % workers == worker_id`).
    StaticShards,
    /// Shared FIFO queue; whichever worker becomes idle next claims the next case.
    NextAvailable,
    /// Shared cost-history-prioritized queue (LPT) with cold-history and starvation guards.
    CostPrioritized,
}

#[cfg_attr(not(test), allow(dead_code))]
impl MetalSchedulePolicy {
    /// All three policies in canonical comparison order.
    pub(super) const ALL: [Self; 3] = [
        Self::StaticShards,
        Self::NextAvailable,
        Self::CostPrioritized,
    ];

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::StaticShards => "static_shards",
            Self::NextAvailable => "next_available",
            Self::CostPrioritized => "cost_prioritized",
        }
    }
}

impl fmt::Display for MetalSchedulePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strategy for positioning cold (unmeasured or stale-fingerprint) cases relative to warm cases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum UnknownCostPlacement {
    /// Assign cold cases the median known duration of the current pending set so they interleave
    /// naturally in FIFO order without being stranded behind every hot job.
    #[default]
    FifoFallback,
    /// Schedule known-expensive cases ahead of cold cases (bounded by `max_deferrals`).
    AfterKnownHot,
    /// Probe cold cases ahead of known-expensive cases so new fixtures gather timing immediately.
    ProbeEarly,
}

/// Controls balancing tail-overlap wall time against first completion and starvation prevention.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct PriorityGuardConfig {
    /// Number of initial dispatches reserved for the cheapest known case (clamped to
    /// `workers.saturating_sub(1)` so single-worker pools never reorder needlessly).
    pub(super) fast_head_count: usize,
    /// Maximum number of higher-priority dispatches permitted to jump ahead of a pending case
    /// before aging promotes that case.
    pub(super) max_deferrals: usize,
    /// Placement strategy for cold/unmeasured cases mixed with warm history.
    pub(super) unknown_placement: UnknownCostPlacement,
}

impl Default for PriorityGuardConfig {
    fn default() -> Self {
        Self {
            fast_head_count: DEFAULT_FAST_HEAD_COUNT,
            max_deferrals: DEFAULT_MAX_DEFERRALS,
            unknown_placement: UnknownCostPlacement::FifoFallback,
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl PriorityGuardConfig {
    /// Pure longest-processing-time-first configuration matching the prototype (may delay first
    /// completion and starve short cases under continuous heavy arrivals).
    pub(super) fn pure_lpt() -> Self {
        Self {
            fast_head_count: 0,
            max_deferrals: usize::MAX,
            unknown_placement: UnknownCostPlacement::AfterKnownHot,
        }
    }

    /// Effective fast-head dispatch budget clamped for the active worker pool size.
    pub(super) fn effective_fast_head(&self, workers: usize) -> usize {
        if workers <= 1 {
            0
        } else {
            self.fast_head_count.min(workers.saturating_sub(1))
        }
    }
}

/// Device placement reported for a case expectation or execution receipt.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum DevicePlacement {
    Metal,
    Cpu,
    None,
    Other(String),
}

/// Terminal verdict for one scheduled Metal corpus case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum CaseVerdict {
    /// Output/status matched with at least one GPU launch and zero CPU fallback launches.
    Pass,
    /// Case ran without error (or matched stdout) but submitted zero GPU launches.
    ZeroLaunch,
    /// Listed path or manifest input was missing on disk.
    Missing,
    /// Compilation, JIT, oracle, device-placement, or runtime failure.
    Fail,
    /// Worker process exited abnormally or timed out while running this case.
    WorkerExit,
}

/// Why the scheduler chose a particular pending entry for dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum DispatchReason {
    StaticShard,
    NextAvailable,
    ColdFallback,
    FastHead,
    AgingPromotion,
    CostPriority,
}

/// One historical timing observation keyed by stable `case_id`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct CostRecord {
    pub(super) duration_us: u64,
    pub(super) samples: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) fingerprint: Option<String>,
    #[serde(default)]
    pub(super) gpu_launches: u64,
}

/// Outcome of loading an optional persisted cost history file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum HistoryLoadState {
    ColdMissing,
    WarmLoaded,
}

/// Error returned when reading, validating, or writing persisted [`CostHistory`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum CostHistoryError {
    Io(String),
    InvalidJson(String),
    UnsupportedVersion { expected: u32, got: u32 },
}

impl fmt::Display for CostHistoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "cost history I/O error: {msg}"),
            Self::InvalidJson(msg) => write!(f, "cost history JSON error: {msg}"),
            Self::UnsupportedVersion { expected, got } => {
                write!(
                    f,
                    "unsupported cost history version {got} (expected {expected})"
                )
            }
        }
    }
}

/// Shared historical duration store keyed by stable `case_id` with fingerprint invalidation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct CostHistory {
    pub(super) version: u32,
    pub(super) entries: BTreeMap<String, CostRecord>,
}

impl Default for CostHistory {
    fn default() -> Self {
        Self::empty()
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl CostHistory {
    pub(super) fn empty() -> Self {
        Self {
            version: COST_HISTORY_VERSION,
            entries: BTreeMap::new(),
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Look up a warm cost estimate, treating missing entries or changed fingerprints as cold.
    pub(super) fn lookup(&self, case_id: &str, fingerprint: Option<&str>) -> Option<&CostRecord> {
        let record = self.entries.get(case_id)?;
        if let (Some(recorded_fp), Some(current_fp)) = (record.fingerprint.as_deref(), fingerprint)
            && recorded_fp != current_fp
        {
            return None;
        }
        Some(record)
    }

    /// Return the estimated duration in microseconds when a valid warm record exists.
    pub(super) fn estimate_us(&self, case_id: &str, fingerprint: Option<&str>) -> Option<u64> {
        self.lookup(case_id, fingerprint)
            .map(|record| record.duration_us)
    }

    /// Record one observed duration using deterministic integer EWMA smoothing.
    ///
    /// A changed fingerprint resets the entry instead of blending timings from different source.
    pub(super) fn record(
        &mut self,
        case_id: impl Into<String>,
        fingerprint: Option<String>,
        duration_us: u64,
        gpu_launches: u64,
    ) {
        let key = case_id.into();
        match self.entries.get_mut(&key) {
            Some(existing) if existing.fingerprint == fingerprint => {
                // Deterministic 50/50 integer EWMA reacts quickly without float drift.
                existing.duration_us = existing.duration_us / 2
                    + duration_us / 2
                    + ((existing.duration_us & 1) + (duration_us & 1)) / 2;
                existing.samples = existing.samples.saturating_add(1);
                existing.gpu_launches = gpu_launches;
            }
            _ => {
                self.entries.insert(
                    key,
                    CostRecord {
                        duration_us,
                        samples: 1,
                        fingerprint,
                        gpu_launches,
                    },
                );
            }
        }
    }

    /// Update history from executed receipts, ignoring missing cases and worker-exit failures.
    pub(super) fn update_from_receipts(&mut self, receipts: &[CaseLaunchReceipt]) {
        for receipt in receipts {
            if matches!(
                receipt.verdict,
                CaseVerdict::Missing | CaseVerdict::WorkerExit
            ) {
                continue;
            }
            self.record(
                receipt.case_id.clone(),
                receipt.fingerprint.clone(),
                receipt.duration_us,
                receipt.launch.gpu_launch_count,
            );
        }
    }

    /// Seed a fresh cost history from a completed baseline run.
    pub(super) fn from_receipts(receipts: &[CaseLaunchReceipt]) -> Self {
        let mut history = Self::empty();
        history.update_from_receipts(receipts);
        history
    }

    /// Load persisted cost history, returning [`HistoryLoadState::ColdMissing`] when absent.
    ///
    /// Corrupt JSON or unsupported schema versions fail loudly instead of silently resetting.
    ///
    /// # Errors
    ///
    /// Returns [`CostHistoryError`] on I/O, JSON, or schema-version errors.
    pub(super) fn load_or_empty(path: &Path) -> Result<(Self, HistoryLoadState), CostHistoryError> {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok((Self::empty(), HistoryLoadState::ColdMissing));
            }
            Err(error) => return Err(CostHistoryError::Io(error.to_string())),
        };
        let history: Self = serde_json::from_slice(&bytes)
            .map_err(|error| CostHistoryError::InvalidJson(error.to_string()))?;
        if history.version != COST_HISTORY_VERSION {
            return Err(CostHistoryError::UnsupportedVersion {
                expected: COST_HISTORY_VERSION,
                got: history.version,
            });
        }
        Ok((history, HistoryLoadState::WarmLoaded))
    }

    /// Persist cost history atomically via a sibling temporary file and rename.
    ///
    /// # Errors
    ///
    /// Returns [`CostHistoryError`] if serialization, temp-file writing, or renaming fails.
    pub(super) fn save_atomic(&self, path: &Path) -> Result<(), CostHistoryError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|error| CostHistoryError::Io(error.to_string()))?;
        }
        let encoded = serde_json::to_vec_pretty(self)
            .map_err(|error| CostHistoryError::InvalidJson(error.to_string()))?;
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("cost-history.json");
        let seq = HISTORY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path =
            path.with_file_name(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
        if let Err(error) = fs::write(&tmp_path, encoded) {
            drop(fs::remove_file(&tmp_path));
            return Err(CostHistoryError::Io(error.to_string()));
        }
        if let Err(error) = fs::rename(&tmp_path, path) {
            drop(fs::remove_file(&tmp_path));
            return Err(CostHistoryError::Io(error.to_string()));
        }
        Ok(())
    }
}

/// One fixture scheduled across the Metal worker pool.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct MetalCaseSpec {
    pub(super) case_id: String,
    pub(super) path: PathBuf,
    pub(super) fingerprint: Option<String>,
    pub(super) expected_device: DevicePlacement,
    /// True when the case path was absent on disk or missing from the manifest; kept visible.
    pub(super) missing: bool,
    pub(super) timeout: Duration,
    pub(super) reps: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
impl MetalCaseSpec {
    /// Construct one scheduled case entry from a production [`ManifestCase`].
    pub(super) fn from_manifest_case(
        case: &ManifestCase,
        expected_device: DevicePlacement,
        reps: usize,
        timeout: Duration,
    ) -> Self {
        Self {
            case_id: case.id.clone(),
            path: case.input.clone(),
            fingerprint: case.fingerprint.clone(),
            expected_device,
            missing: !case.input.exists(),
            timeout,
            reps: reps.max(1),
        }
    }

    /// Construct a deduplicated case list from paths, keeping missing files visible.
    ///
    /// # Errors
    ///
    /// Returns an error if `paths` is empty or contains duplicate path strings.
    pub(super) fn from_path_list(
        paths: &[PathBuf],
        expected_device: DevicePlacement,
        reps: usize,
        timeout: Duration,
    ) -> Result<Vec<Self>, ScheduleError> {
        if paths.is_empty() {
            return Err(ScheduleError::EmptyCaseList);
        }
        let mut seen = BTreeSet::new();
        let mut specs = Vec::with_capacity(paths.len());
        for path in paths {
            let case_id = path.to_string_lossy().into_owned();
            if !seen.insert(case_id.clone()) {
                return Err(ScheduleError::DuplicateCaseId(case_id));
            }
            specs.push(Self {
                case_id,
                path: path.clone(),
                fingerprint: None,
                expected_device: expected_device.clone(),
                missing: !path.exists(),
                timeout,
                reps: reps.max(1),
            });
        }
        Ok(specs)
    }
}

/// GPU/CPU launch counters attributed to one case execution (matching `metal.rs` receipts).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct LaunchReceipt {
    pub(super) prepare_us: u64,
    pub(super) first_run_us: u64,
    pub(super) warm_runs_us: u64,
    pub(super) gpu_launch_count: u64,
    pub(super) cpu_launch_count: u64,
    pub(super) command_submit_count: u64,
    pub(super) timed_launch_count: u64,
    pub(super) gpu_busy_ns: u64,
    pub(super) session_open_during_run: bool,
}

/// Resource snapshot reported by a Metal worker after finishing one case.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct WorkerResourceState {
    pub(super) context_id: u64,
    pub(super) pipeline_cache_id: u64,
    pub(super) cached_pipelines: u64,
    pub(super) pipeline_cache_hits: u64,
    /// Per-case buffers still live after case teardown (must be 0).
    pub(super) retained_case_buffers: u64,
}

/// Raw execution result returned by a [`MetalWorkerHandle`] for one case.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct CaseExecutionOutput {
    pub(super) verdict: CaseVerdict,
    pub(super) actual_device: DevicePlacement,
    pub(super) launch: LaunchReceipt,
    pub(super) peak_case_buffers: u64,
    pub(super) retained_buffers_after: u64,
    pub(super) session_released: bool,
    pub(super) detail: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct MetalWorkerRequest {
    pub(super) path: PathBuf,
    pub(super) reps: usize,
}

#[derive(Serialize, Deserialize)]
pub(super) struct MetalWorkerResponse {
    pub(super) output: CaseExecutionOutput,
    pub(super) state: WorkerResourceState,
}

/// Classify a program execution using the Metal launch-guard rules from `metal.rs`.
///
/// Zero-launch completions stay explicitly visible as [`CaseVerdict::ZeroLaunch`]; unexpected CPU
/// fallback or device mismatch fails loudly as [`CaseVerdict::Fail`].
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn classify_metal_verdict(
    output_ok: bool,
    expected_device: &DevicePlacement,
    actual_device: &DevicePlacement,
    launch: &LaunchReceipt,
) -> CaseVerdict {
    if !output_ok {
        return CaseVerdict::Fail;
    }
    if *expected_device == DevicePlacement::Metal
        && (*actual_device != DevicePlacement::Metal || launch.cpu_launch_count > 0)
    {
        return CaseVerdict::Fail;
    }
    if launch.gpu_launch_count == 0 || launch.command_submit_count == 0 {
        return CaseVerdict::ZeroLaunch;
    }
    if !launch.session_open_during_run {
        return CaseVerdict::Fail;
    }
    CaseVerdict::Pass
}

/// Resident Metal worker handle retaining one context and pipeline cache across cases.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) trait MetalWorkerHandle: Send {
    /// Current retained context, pipeline cache, and buffer state for this worker.
    fn resource_state(&self) -> WorkerResourceState;

    /// Execute one case using the worker's retained context/pipeline cache and fresh per-case
    /// buffers, tearing down all per-case buffers before returning.
    fn execute_case(&mut self, spec: &MetalCaseSpec) -> CaseExecutionOutput;
}

/// Factory opening resident Metal workers for [`run_metal_schedule`].
#[cfg_attr(not(test), allow(dead_code))]
pub(super) trait MetalWorkerRuntime: Sync {
    type Handle: MetalWorkerHandle;

    /// Open a fresh worker with its own retained Metal context and pipeline cache.
    fn open_worker(&self, worker_id: usize, generation: u64) -> Self::Handle;
}

/// Full per-case attribution record emitted by a scheduling run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct CaseLaunchReceipt {
    pub(super) case_id: String,
    pub(super) fingerprint: Option<String>,
    pub(super) input_index: usize,
    pub(super) dispatch_seq: usize,
    pub(super) worker_id: usize,
    pub(super) worker_generation: u64,
    pub(super) context_id: u64,
    pub(super) pipeline_cache_id: u64,
    pub(super) reason: DispatchReason,
    pub(super) deferrals: usize,
    pub(super) estimated_cost_us: Option<u64>,
    pub(super) verdict: CaseVerdict,
    pub(super) expected_device: DevicePlacement,
    pub(super) actual_device: DevicePlacement,
    pub(super) duration_us: u64,
    pub(super) started_us: u64,
    pub(super) completed_us: u64,
    pub(super) peak_case_buffers: u64,
    pub(super) retained_buffers_after: u64,
    pub(super) session_released: bool,
    pub(super) launch: LaunchReceipt,
    pub(super) detail: Option<String>,
}

/// Aggregated occupancy, latency, buffer-retention, and fairness metrics for one run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ScheduleMetrics {
    pub(super) total_cases: usize,
    pub(super) passed_cases: usize,
    pub(super) zero_launch_cases: usize,
    pub(super) missing_cases: usize,
    pub(super) failed_cases: usize,
    pub(super) worker_exit_cases: usize,
    pub(super) first_completion_us: Option<u64>,
    pub(super) wall_time_us: u64,
    pub(super) total_busy_us: u64,
    pub(super) occupancy: f64,
    pub(super) per_worker_busy_us: Vec<u64>,
    pub(super) per_worker_cases: Vec<usize>,
    pub(super) per_worker_occupancy: Vec<f64>,
    pub(super) max_worker_busy_us: u64,
    pub(super) min_worker_busy_us: u64,
    pub(super) imbalance_ratio: f64,
    pub(super) total_retained_buffers_after: u64,
    pub(super) max_retained_buffers_after: u64,
    pub(super) workers_contexts_opened: usize,
    pub(super) workers_replaced: usize,
    pub(super) total_cached_pipelines: u64,
    pub(super) total_pipeline_cache_hits: u64,
    pub(super) max_deferrals_observed: usize,
    pub(super) aging_promotions: usize,
    pub(super) fast_head_dispatches: usize,
    pub(super) gpu_launch_total: u64,
    pub(super) cpu_launch_total: u64,
    pub(super) command_submit_total: u64,
    pub(super) missing_case_ids: Vec<String>,
    pub(super) zero_launch_case_ids: Vec<String>,
    pub(super) placement_mismatches: Vec<String>,
}

/// Complete report for one `(policy, order, history)` scheduling run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ScheduleRunReport {
    pub(super) policy: MetalSchedulePolicy,
    pub(super) worker_count: usize,
    pub(super) cold_history: bool,
    pub(super) history_hits: usize,
    pub(super) history_misses: usize,
    pub(super) receipts: Vec<CaseLaunchReceipt>,
    pub(super) metrics: ScheduleMetrics,
}

/// Input ordering used when alternating schedules across trials.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum InputOrder {
    Forward,
    Reversed,
    Shuffled { seed: u64 },
}

/// Errors produced when validating a schedule configuration or case list.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum ScheduleError {
    ZeroWorkers,
    EmptyCaseList,
    DuplicateCaseId(String),
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroWorkers => f.write_str("worker_count must be at least 1"),
            Self::EmptyCaseList => f.write_str("case list must not be empty"),
            Self::DuplicateCaseId(id) => write!(f, "duplicate case id {id:?} in Metal schedule"),
        }
    }
}

/// Configuration shared across a scheduling run.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ScheduleConfig {
    pub(super) worker_count: usize,
    pub(super) guard: PriorityGuardConfig,
}

#[cfg_attr(not(test), allow(dead_code))]
impl ScheduleConfig {
    pub(super) fn new(worker_count: usize) -> Self {
        Self {
            worker_count,
            guard: PriorityGuardConfig::default(),
        }
    }

    pub(super) fn with_guard(mut self, guard: PriorityGuardConfig) -> Self {
        self.guard = guard;
        self
    }
}

/// Specific discrepancy found when checking verdict, placement, launch, or buffer parity.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum ParityMismatch {
    MissingCase {
        case_id: String,
        side: &'static str,
    },
    Verdict {
        case_id: String,
        baseline: CaseVerdict,
        candidate: CaseVerdict,
    },
    ExpectedDevice {
        case_id: String,
        baseline: DevicePlacement,
        candidate: DevicePlacement,
    },
    ActualDevice {
        case_id: String,
        baseline: DevicePlacement,
        candidate: DevicePlacement,
    },
    LaunchCounts {
        case_id: String,
        baseline: (u64, u64, u64),
        candidate: (u64, u64, u64),
    },
    RetainedBuffers {
        case_id: String,
        side: &'static str,
        retained: u64,
    },
}

impl fmt::Display for ParityMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingCase { case_id, side } => {
                write!(f, "case {case_id:?} absent from {side} receipts")
            }
            Self::Verdict {
                case_id,
                baseline,
                candidate,
            } => write!(
                f,
                "case {case_id:?} verdict mismatch: baseline={baseline:?}, candidate={candidate:?}"
            ),
            Self::ExpectedDevice {
                case_id,
                baseline,
                candidate,
            } => write!(
                f,
                "case {case_id:?} expected device mismatch: baseline={baseline:?}, candidate={candidate:?}"
            ),
            Self::ActualDevice {
                case_id,
                baseline,
                candidate,
            } => write!(
                f,
                "case {case_id:?} actual device mismatch: baseline={baseline:?}, candidate={candidate:?}"
            ),
            Self::LaunchCounts {
                case_id,
                baseline,
                candidate,
            } => write!(
                f,
                "case {case_id:?} launch count mismatch (gpu, cpu, submits): baseline={baseline:?}, candidate={candidate:?}"
            ),
            Self::RetainedBuffers {
                case_id,
                side,
                retained,
            } => write!(
                f,
                "case {case_id:?} retained {retained} per-case buffer(s) on {side}"
            ),
        }
    }
}

/// Deterministic order helper producing forward, reversed, or SplitMix64-shuffled copies.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn reorder_cases(cases: &[MetalCaseSpec], order: InputOrder) -> Vec<MetalCaseSpec> {
    let mut out = cases.to_vec();
    match order {
        InputOrder::Forward => {}
        InputOrder::Reversed => out.reverse(),
        InputOrder::Shuffled { seed } => {
            let mut state = seed;
            for i in (1..out.len()).rev() {
                state = splitmix64(state);
                let j = (state as usize) % (i + 1);
                out.swap(i, j);
            }
        }
    }
    out
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn validate_inputs(
    cases: &[MetalCaseSpec],
    config: &ScheduleConfig,
) -> Result<usize, ScheduleError> {
    if config.worker_count == 0 {
        return Err(ScheduleError::ZeroWorkers);
    }
    if cases.is_empty() {
        return Err(ScheduleError::EmptyCaseList);
    }
    let mut seen = BTreeSet::new();
    for spec in cases {
        if !seen.insert(spec.case_id.as_str()) {
            return Err(ScheduleError::DuplicateCaseId(spec.case_id.clone()));
        }
    }
    Ok(config.worker_count.min(cases.len()))
}

struct PendingItem {
    input_index: usize,
    spec: MetalCaseSpec,
    estimated_cost_us: Option<u64>,
    deferrals: usize,
}

struct ChosenItem {
    input_index: usize,
    spec: MetalCaseSpec,
    dispatch_seq: usize,
    reason: DispatchReason,
    deferrals: usize,
    estimated_cost_us: Option<u64>,
}

struct SharedQueue {
    policy: MetalSchedulePolicy,
    guard: PriorityGuardConfig,
    /// Shared queue for `NextAvailable` and `CostPrioritized`.
    pending: VecDeque<PendingItem>,
    /// Per-worker stride queues for `StaticShards`.
    shards: Vec<VecDeque<PendingItem>>,
    fast_head_remaining: usize,
    next_dispatch_seq: usize,
    history_hits: usize,
    history_misses: usize,
    cold_history: bool,
    aging_promotions: usize,
    fast_head_dispatches: usize,
}

impl SharedQueue {
    fn new(
        cases: &[MetalCaseSpec],
        policy: MetalSchedulePolicy,
        workers: usize,
        guard: PriorityGuardConfig,
        history: &CostHistory,
    ) -> Self {
        let mut history_hits = 0_usize;
        let mut history_misses = 0_usize;
        let mut pending = VecDeque::new();
        let mut shards: Vec<VecDeque<PendingItem>> =
            (0..workers).map(|_| VecDeque::new()).collect();

        for (input_index, spec) in cases.iter().enumerate() {
            let estimated_cost_us = history.estimate_us(&spec.case_id, spec.fingerprint.as_deref());
            if estimated_cost_us.is_some() {
                history_hits += 1;
            } else {
                history_misses += 1;
            }
            let item = PendingItem {
                input_index,
                spec: spec.clone(),
                estimated_cost_us,
                deferrals: 0,
            };
            match policy {
                MetalSchedulePolicy::StaticShards => shards[input_index % workers].push_back(item),
                MetalSchedulePolicy::NextAvailable | MetalSchedulePolicy::CostPrioritized => {
                    pending.push_back(item);
                }
            }
        }
        let fast_head_remaining =
            if policy == MetalSchedulePolicy::CostPrioritized && history_hits > 0 {
                guard.effective_fast_head(workers)
            } else {
                0
            };
        Self {
            policy,
            guard,
            pending,
            shards,
            fast_head_remaining,
            next_dispatch_seq: 0,
            history_hits,
            history_misses,
            cold_history: history_hits == 0,
            aging_promotions: 0,
            fast_head_dispatches: 0,
        }
    }

    fn next_for(&mut self, worker_id: usize) -> Option<ChosenItem> {
        let (item, reason) = match self.policy {
            MetalSchedulePolicy::StaticShards => (
                self.shards.get_mut(worker_id)?.pop_front()?,
                DispatchReason::StaticShard,
            ),
            MetalSchedulePolicy::NextAvailable => {
                (self.pending.pop_front()?, DispatchReason::NextAvailable)
            }
            MetalSchedulePolicy::CostPrioritized => {
                let (pos, reason) = select_cost_prioritized_index(
                    &self.pending,
                    |entry| entry.estimated_cost_us,
                    |entry| entry.deferrals,
                    |entry| entry.input_index,
                    &mut self.fast_head_remaining,
                    &self.guard,
                )?;
                if reason == DispatchReason::AgingPromotion {
                    self.aging_promotions += 1;
                } else if reason == DispatchReason::FastHead {
                    self.fast_head_dispatches += 1;
                }
                for entry in self.pending.iter_mut().take(pos) {
                    entry.deferrals = entry.deferrals.saturating_add(1);
                }
                (self.pending.remove(pos)?, reason)
            }
        };
        let dispatch_seq = self.next_dispatch_seq;
        self.next_dispatch_seq += 1;
        Some(ChosenItem {
            input_index: item.input_index,
            spec: item.spec,
            dispatch_seq,
            reason,
            deferrals: item.deferrals,
            estimated_cost_us: item.estimated_cost_us,
        })
    }
}

fn select_cost_prioritized_index<T>(
    pending: &VecDeque<T>,
    cost_of: impl Fn(&T) -> Option<u64>,
    deferrals_of: impl Fn(&T) -> usize,
    order_of: impl Fn(&T) -> usize,
    fast_head_remaining: &mut usize,
    guard: &PriorityGuardConfig,
) -> Option<(usize, DispatchReason)> {
    if pending.is_empty() {
        return None;
    }

    let mut known_costs: Vec<u64> = pending.iter().filter_map(&cost_of).collect();
    if known_costs.is_empty() {
        return Some((0, DispatchReason::ColdFallback));
    }

    // 1. Starvation guard: promote the most-deferred item that reached `max_deferrals`.
    if let Some((pos, _)) = pending
        .iter()
        .enumerate()
        .filter(|(_, item)| deferrals_of(item) >= guard.max_deferrals)
        .max_by_key(|(_, item)| (deferrals_of(item), std::cmp::Reverse(order_of(item))))
    {
        return Some((pos, DispatchReason::AgingPromotion));
    }

    // 2. First-completion guard: dispatch cheapest known case(s) on initial worker slot(s).
    if *fast_head_remaining > 0 {
        *fast_head_remaining -= 1;
        let pos = pending
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| cost_of(item).map(|cost| (idx, cost, order_of(item))))
            .min_by_key(|&(_, cost, order)| (cost, order))
            .map_or(0, |(idx, _, _)| idx);
        return Some((pos, DispatchReason::FastHead));
    }

    // 3. Normal priority ranking with explicit cold-case placement.
    known_costs.sort_unstable();
    let median_cost = known_costs[known_costs.len() / 2];
    let pos = pending
        .iter()
        .enumerate()
        .max_by_key(|(_, item)| {
            let order_tie = std::cmp::Reverse(order_of(item));
            match (cost_of(item), guard.unknown_placement) {
                (Some(cost), UnknownCostPlacement::AfterKnownHot) => (1_u8, cost, order_tie),
                (None, UnknownCostPlacement::AfterKnownHot) => (0_u8, 0_u64, order_tie),
                (Some(cost), UnknownCostPlacement::ProbeEarly) => (0_u8, cost, order_tie),
                (None, UnknownCostPlacement::ProbeEarly) => (1_u8, 0_u64, order_tie),
                (Some(cost), UnknownCostPlacement::FifoFallback) => (0_u8, cost, order_tie),
                (None, UnknownCostPlacement::FifoFallback) => (0_u8, median_cost, order_tie),
            }
        })
        .map_or(0, |(idx, _)| idx);
    Some((pos, DispatchReason::CostPriority))
}

#[derive(Default)]
struct WorkerAggregate {
    busy_us: u64,
    cases: usize,
    contexts_opened: usize,
    workers_replaced: usize,
    last_cached_pipelines: u64,
    last_pipeline_cache_hits: u64,
    cached_pipelines_accum: u64,
    pipeline_cache_hits_accum: u64,
}

impl WorkerAggregate {
    fn record_generation_end(&mut self) {
        self.cached_pipelines_accum = self
            .cached_pipelines_accum
            .saturating_add(self.last_cached_pipelines);
        self.pipeline_cache_hits_accum = self
            .pipeline_cache_hits_accum
            .saturating_add(self.last_pipeline_cache_hits);
        self.last_cached_pipelines = 0;
        self.last_pipeline_cache_hits = 0;
    }

    fn total_cached_pipelines(&self) -> u64 {
        self.cached_pipelines_accum
            .saturating_add(self.last_cached_pipelines)
    }

    fn total_pipeline_cache_hits(&self) -> u64 {
        self.pipeline_cache_hits_accum
            .saturating_add(self.last_pipeline_cache_hits)
    }
}

fn duration_to_us(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

fn build_receipt(
    chosen: ChosenItem,
    worker_id: usize,
    worker_generation: u64,
    context_id: u64,
    pipeline_cache_id: u64,
    started_us: u64,
    duration_us: u64,
    completed_us: u64,
    retained_buffers_after: u64,
    output: CaseExecutionOutput,
) -> CaseLaunchReceipt {
    CaseLaunchReceipt {
        case_id: chosen.spec.case_id,
        fingerprint: chosen.spec.fingerprint,
        input_index: chosen.input_index,
        dispatch_seq: chosen.dispatch_seq,
        worker_id,
        worker_generation,
        context_id,
        pipeline_cache_id,
        reason: chosen.reason,
        deferrals: chosen.deferrals,
        estimated_cost_us: chosen.estimated_cost_us,
        verdict: output.verdict,
        expected_device: chosen.spec.expected_device,
        actual_device: output.actual_device,
        duration_us,
        started_us,
        completed_us,
        peak_case_buffers: output.peak_case_buffers,
        retained_buffers_after,
        session_released: output.session_released,
        launch: output.launch,
        detail: output.detail,
    }
}

fn missing_output(spec: &MetalCaseSpec) -> CaseExecutionOutput {
    CaseExecutionOutput {
        verdict: CaseVerdict::Missing,
        actual_device: DevicePlacement::None,
        launch: LaunchReceipt::default(),
        peak_case_buffers: 0,
        retained_buffers_after: 0,
        session_released: true,
        detail: Some(format!("missing case input: {}", spec.path.display())),
    }
}

fn finalize_report(
    policy: MetalSchedulePolicy,
    workers: usize,
    wall_time_us: u64,
    queue: SharedQueue,
    mut receipts: Vec<CaseLaunchReceipt>,
    worker_aggs: &[WorkerAggregate],
) -> ScheduleRunReport {
    receipts.sort_by(|a, b| a.case_id.cmp(&b.case_id));

    let mut passed_cases = 0_usize;
    let mut zero_launch_cases = 0_usize;
    let mut missing_cases = 0_usize;
    let mut failed_cases = 0_usize;
    let mut worker_exit_cases = 0_usize;
    let mut first_completion_us: Option<u64> = None;
    let mut total_retained_buffers_after = 0_u64;
    let mut max_retained_buffers_after = 0_u64;
    let mut max_deferrals_observed = 0_usize;
    let mut gpu_launch_total = 0_u64;
    let mut cpu_launch_total = 0_u64;
    let mut command_submit_total = 0_u64;
    let mut missing_case_ids = Vec::new();
    let mut zero_launch_case_ids = Vec::new();
    let mut placement_mismatches = Vec::new();

    for receipt in &receipts {
        match receipt.verdict {
            CaseVerdict::Pass => passed_cases += 1,
            CaseVerdict::ZeroLaunch => {
                zero_launch_cases += 1;
                zero_launch_case_ids.push(receipt.case_id.clone());
            }
            CaseVerdict::Missing => {
                missing_cases += 1;
                missing_case_ids.push(receipt.case_id.clone());
            }
            CaseVerdict::Fail => failed_cases += 1,
            CaseVerdict::WorkerExit => worker_exit_cases += 1,
        }
        if receipt.verdict != CaseVerdict::Missing
            && (receipt.actual_device != receipt.expected_device
                || (receipt.expected_device == DevicePlacement::Metal
                    && receipt.launch.cpu_launch_count > 0))
        {
            placement_mismatches.push(receipt.case_id.clone());
        }
        first_completion_us = Some(
            first_completion_us.map_or(receipt.completed_us, |prev| prev.min(receipt.completed_us)),
        );
        total_retained_buffers_after =
            total_retained_buffers_after.saturating_add(receipt.retained_buffers_after);
        max_retained_buffers_after = max_retained_buffers_after.max(receipt.retained_buffers_after);
        max_deferrals_observed = max_deferrals_observed.max(receipt.deferrals);
        gpu_launch_total = gpu_launch_total.saturating_add(receipt.launch.gpu_launch_count);
        cpu_launch_total = cpu_launch_total.saturating_add(receipt.launch.cpu_launch_count);
        command_submit_total =
            command_submit_total.saturating_add(receipt.launch.command_submit_count);
    }

    let per_worker_busy_us: Vec<u64> = worker_aggs.iter().map(|w| w.busy_us).collect();
    let per_worker_cases: Vec<usize> = worker_aggs.iter().map(|w| w.cases).collect();
    let per_worker_occupancy: Vec<f64> = per_worker_busy_us
        .iter()
        .map(|&busy| {
            if wall_time_us == 0 {
                0.0
            } else {
                ((busy as f64) / (wall_time_us as f64)).clamp(0.0, 1.0)
            }
        })
        .collect();
    let total_busy_us: u64 = per_worker_busy_us.iter().copied().sum();
    let occupancy = if wall_time_us == 0 || workers == 0 {
        0.0
    } else {
        ((total_busy_us as f64) / ((wall_time_us as f64) * (workers as f64))).clamp(0.0, 1.0)
    };
    let max_worker_busy_us = per_worker_busy_us.iter().copied().max().unwrap_or(0);
    let min_worker_busy_us = per_worker_busy_us.iter().copied().min().unwrap_or(0);
    let mean_busy = if workers == 0 {
        0.0
    } else {
        (total_busy_us as f64) / (workers as f64)
    };
    let imbalance_ratio = if mean_busy <= f64::EPSILON {
        1.0
    } else {
        (max_worker_busy_us as f64) / mean_busy
    };

    ScheduleRunReport {
        policy,
        worker_count: workers,
        cold_history: queue.cold_history,
        history_hits: queue.history_hits,
        history_misses: queue.history_misses,
        receipts,
        metrics: ScheduleMetrics {
            total_cases: worker_aggs.iter().map(|w| w.cases).sum(),
            passed_cases,
            zero_launch_cases,
            missing_cases,
            failed_cases,
            worker_exit_cases,
            first_completion_us,
            wall_time_us,
            total_busy_us,
            occupancy,
            per_worker_busy_us,
            per_worker_cases,
            per_worker_occupancy,
            max_worker_busy_us,
            min_worker_busy_us,
            imbalance_ratio,
            total_retained_buffers_after,
            max_retained_buffers_after,
            workers_contexts_opened: worker_aggs.iter().map(|w| w.contexts_opened).sum(),
            workers_replaced: worker_aggs.iter().map(|w| w.workers_replaced).sum(),
            total_cached_pipelines: worker_aggs
                .iter()
                .map(WorkerAggregate::total_cached_pipelines)
                .sum(),
            total_pipeline_cache_hits: worker_aggs
                .iter()
                .map(WorkerAggregate::total_pipeline_cache_hits)
                .sum(),
            max_deferrals_observed,
            aging_promotions: queue.aging_promotions,
            fast_head_dispatches: queue.fast_head_dispatches,
            gpu_launch_total,
            cpu_launch_total,
            command_submit_total,
            missing_case_ids,
            zero_launch_case_ids,
            placement_mismatches,
        },
    }
}

/// Execute `cases` on a real multi-threaded worker pool using `policy` and `history`.
///
/// Each worker retains one context and pipeline cache across healthy cases. On
/// [`CaseVerdict::WorkerExit`], the affected worker is replaced with a fresh generation without
/// disturbing healthy peers. Missing cases stay explicitly visible in the returned receipts.
///
/// # Errors
///
/// Returns [`ScheduleError`] when `worker_count == 0`, `cases` is empty, or duplicate `case_id`s
/// are supplied.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn run_metal_schedule<R: MetalWorkerRuntime>(
    cases: &[MetalCaseSpec],
    policy: MetalSchedulePolicy,
    config: &ScheduleConfig,
    history: &CostHistory,
    runtime: &R,
) -> Result<ScheduleRunReport, ScheduleError> {
    run_metal_schedule_with_observer(cases, policy, config, history, runtime, &|_| {})
}

pub(super) fn run_metal_schedule_with_observer<R: MetalWorkerRuntime>(
    cases: &[MetalCaseSpec],
    policy: MetalSchedulePolicy,
    config: &ScheduleConfig,
    history: &CostHistory,
    runtime: &R,
    observer: &(impl Fn(&CaseLaunchReceipt) + Sync),
) -> Result<ScheduleRunReport, ScheduleError> {
    let workers = validate_inputs(cases, config)?;
    let queue = Mutex::new(SharedQueue::new(
        cases,
        policy,
        workers,
        config.guard.clone(),
        history,
    ));
    let start = Instant::now();

    let (all_receipts, worker_aggs) = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let queue_ref = &queue;
            handles.push(scope.spawn(move || {
                let mut generation = 1_u64;
                let mut worker_handle: Option<R::Handle> = None;
                let mut agg = WorkerAggregate::default();
                let mut local_receipts = Vec::new();
                loop {
                    let next = match queue_ref.lock() {
                        Ok(mut guard) => guard.next_for(worker_id),
                        Err(poisoned) => poisoned.into_inner().next_for(worker_id),
                    };
                    let Some(chosen) = next else {
                        break;
                    };
                    let (
                        started_us,
                        duration_us,
                        completed_us,
                        before_ctx,
                        before_cache,
                        output,
                        retained_after,
                    ) = if chosen.spec.missing {
                        let now_us = duration_to_us(start.elapsed());
                        let (ctx_id, cache_id) = worker_handle.as_ref().map_or((0, 0), |h| {
                            let state = h.resource_state();
                            (state.context_id, state.pipeline_cache_id)
                        });
                        let output = missing_output(&chosen.spec);
                        (now_us, 0, now_us, ctx_id, cache_id, output, 0)
                    } else {
                        let handle = worker_handle.get_or_insert_with(|| {
                            agg.contexts_opened += 1;
                            runtime.open_worker(worker_id, generation)
                        });
                        let before_state = handle.resource_state();
                        let started_us = duration_to_us(start.elapsed());
                        let case_start = Instant::now();
                        let output = handle.execute_case(&chosen.spec);
                        let duration_us = duration_to_us(case_start.elapsed());
                        let completed_us = duration_to_us(start.elapsed());
                        let after_state = handle.resource_state();
                        agg.last_cached_pipelines = after_state.cached_pipelines;
                        agg.last_pipeline_cache_hits = after_state.pipeline_cache_hits;
                        let retained_after = output
                            .retained_buffers_after
                            .max(after_state.retained_case_buffers);
                        (
                            started_us,
                            duration_us,
                            completed_us,
                            before_state.context_id,
                            before_state.pipeline_cache_id,
                            output,
                            retained_after,
                        )
                    };

                    agg.busy_us = agg.busy_us.saturating_add(duration_us);
                    agg.cases += 1;

                    let verdict = output.verdict;
                    let replace_worker = verdict == CaseVerdict::WorkerExit
                        || (!chosen.spec.missing && !output.session_released);
                    let receipt = build_receipt(
                        chosen,
                        worker_id,
                        generation,
                        before_ctx,
                        before_cache,
                        started_us,
                        duration_us,
                        completed_us,
                        retained_after,
                        output,
                    );
                    observer(&receipt);
                    local_receipts.push(receipt);

                    if replace_worker {
                        agg.record_generation_end();
                        agg.workers_replaced += 1;
                        worker_handle = None;
                        generation += 1;
                    }
                }
                (local_receipts, agg)
            }));
        }
        let mut receipts = Vec::with_capacity(cases.len());
        let mut aggs = Vec::with_capacity(workers);
        for handle in handles {
            match handle.join() {
                Ok((mut local, agg)) => {
                    receipts.append(&mut local);
                    aggs.push(agg);
                }
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        (receipts, aggs)
    });

    let wall_time_us = duration_to_us(start.elapsed());
    let final_queue = match queue.into_inner() {
        Ok(q) => q,
        Err(poisoned) => poisoned.into_inner(),
    };
    Ok(finalize_report(
        policy,
        workers,
        wall_time_us,
        final_queue,
        all_receipts,
        &worker_aggs,
    ))
}

/// Deterministic simulated execution plan for one case (duration in microseconds + outcome).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct SimulatedCasePlan {
    pub(super) duration_us: u64,
    pub(super) output: CaseExecutionOutput,
}

/// Discrete-event simulation driving the exact same [`SharedQueue`] and metrics aggregation as
/// [`run_metal_schedule`] without wall-clock sleeps.
///
/// Models per-worker retained context/pipeline cache identity, cache hits on repeated cases or
/// shared pipelines, per-case buffer teardown, and worker replacement on [`CaseVerdict::WorkerExit`].
///
/// # Errors
///
/// Returns [`ScheduleError`] when `worker_count == 0`, `cases` is empty, or duplicate `case_id`s
/// are supplied.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn simulate_metal_schedule<F>(
    cases: &[MetalCaseSpec],
    policy: MetalSchedulePolicy,
    config: &ScheduleConfig,
    history: &CostHistory,
    mut plan_for: F,
) -> Result<ScheduleRunReport, ScheduleError>
where
    F: FnMut(&MetalCaseSpec) -> SimulatedCasePlan,
{
    let workers = validate_inputs(cases, config)?;
    let mut queue = SharedQueue::new(cases, policy, workers, config.guard.clone(), history);

    struct SimWorker {
        free_at_us: u64,
        generation: u64,
        context_id: u64,
        pipeline_cache_id: u64,
        seen_cases: BTreeSet<String>,
        agg: WorkerAggregate,
    }

    let mut next_context_id = 1_u64;
    let mut sim_workers: Vec<SimWorker> = (0..workers)
        .map(|_| SimWorker {
            free_at_us: 0,
            generation: 1,
            context_id: 0,
            pipeline_cache_id: 0,
            seen_cases: BTreeSet::new(),
            agg: WorkerAggregate::default(),
        })
        .collect();

    let mut receipts = Vec::with_capacity(cases.len());
    loop {
        // Pick earliest-free worker with an available case (tie-break: lowest worker_id).
        let mut selected_worker: Option<(u64, usize, ChosenItem)> = None;
        let mut candidate_indices: Vec<usize> = (0..workers).collect();
        candidate_indices.sort_by_key(|&id| (sim_workers[id].free_at_us, id));
        for worker_id in candidate_indices {
            if let Some(chosen) = queue.next_for(worker_id) {
                selected_worker = Some((sim_workers[worker_id].free_at_us, worker_id, chosen));
                break;
            }
        }
        let Some((started_us, worker_id, chosen)) = selected_worker else {
            break;
        };

        let w = &mut sim_workers[worker_id];
        let plan = if chosen.spec.missing {
            SimulatedCasePlan {
                duration_us: 0,
                output: missing_output(&chosen.spec),
            }
        } else {
            if w.context_id == 0 {
                w.context_id = next_context_id;
                w.pipeline_cache_id = next_context_id;
                next_context_id += 1;
                w.agg.contexts_opened += 1;
            }
            plan_for(&chosen.spec)
        };
        let completed_us = started_us.saturating_add(plan.duration_us);
        w.free_at_us = completed_us;
        w.agg.busy_us = w.agg.busy_us.saturating_add(plan.duration_us);
        w.agg.cases += 1;
        if !chosen.spec.missing && plan.output.verdict != CaseVerdict::WorkerExit {
            if w.seen_cases.insert(chosen.spec.case_id.clone()) {
                w.agg.last_cached_pipelines = w.agg.last_cached_pipelines.saturating_add(1);
            } else {
                w.agg.last_pipeline_cache_hits = w.agg.last_pipeline_cache_hits.saturating_add(1);
            }
        }

        let verdict = plan.output.verdict;
        let retained_after = plan.output.retained_buffers_after;
        receipts.push(build_receipt(
            chosen,
            worker_id,
            w.generation,
            w.context_id,
            w.pipeline_cache_id,
            started_us,
            plan.duration_us,
            completed_us,
            retained_after,
            plan.output,
        ));

        if verdict == CaseVerdict::WorkerExit {
            w.agg.record_generation_end();
            w.agg.workers_replaced += 1;
            w.generation += 1;
            w.context_id = 0;
            w.pipeline_cache_id = 0;
            w.seen_cases.clear();
        }
    }

    let wall_time_us = sim_workers.iter().map(|w| w.free_at_us).max().unwrap_or(0);
    let aggs: Vec<WorkerAggregate> = sim_workers.into_iter().map(|w| w.agg).collect();
    Ok(finalize_report(
        policy,
        workers,
        wall_time_us,
        queue,
        receipts,
        &aggs,
    ))
}

/// Verify per-`case_id` verdict, device-placement, launch-count, and buffer-retention parity
/// between two schedule reports regardless of execution order or policy.
///
/// # Errors
///
/// Returns every detected [`ParityMismatch`] when the two reports disagree.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn verify_schedule_parity(
    baseline: &ScheduleRunReport,
    candidate: &ScheduleRunReport,
) -> Result<(), Vec<ParityMismatch>> {
    let base_map: BTreeMap<&str, &CaseLaunchReceipt> = baseline
        .receipts
        .iter()
        .map(|r| (r.case_id.as_str(), r))
        .collect();
    let cand_map: BTreeMap<&str, &CaseLaunchReceipt> = candidate
        .receipts
        .iter()
        .map(|r| (r.case_id.as_str(), r))
        .collect();
    let mut mismatches = Vec::new();

    for (&case_id, base) in &base_map {
        if base.retained_buffers_after != 0 {
            mismatches.push(ParityMismatch::RetainedBuffers {
                case_id: case_id.to_owned(),
                side: "baseline",
                retained: base.retained_buffers_after,
            });
        }
        let Some(cand) = cand_map.get(case_id) else {
            mismatches.push(ParityMismatch::MissingCase {
                case_id: case_id.to_owned(),
                side: "candidate",
            });
            continue;
        };
        if cand.retained_buffers_after != 0 {
            mismatches.push(ParityMismatch::RetainedBuffers {
                case_id: case_id.to_owned(),
                side: "candidate",
                retained: cand.retained_buffers_after,
            });
        }
        if base.verdict != cand.verdict {
            mismatches.push(ParityMismatch::Verdict {
                case_id: case_id.to_owned(),
                baseline: base.verdict,
                candidate: cand.verdict,
            });
        }
        if base.expected_device != cand.expected_device {
            mismatches.push(ParityMismatch::ExpectedDevice {
                case_id: case_id.to_owned(),
                baseline: base.expected_device.clone(),
                candidate: cand.expected_device.clone(),
            });
        }
        if base.actual_device != cand.actual_device {
            mismatches.push(ParityMismatch::ActualDevice {
                case_id: case_id.to_owned(),
                baseline: base.actual_device.clone(),
                candidate: cand.actual_device.clone(),
            });
        }
        let base_counts = (
            base.launch.gpu_launch_count,
            base.launch.cpu_launch_count,
            base.launch.command_submit_count,
        );
        let cand_counts = (
            cand.launch.gpu_launch_count,
            cand.launch.cpu_launch_count,
            cand.launch.command_submit_count,
        );
        if base_counts != cand_counts {
            mismatches.push(ParityMismatch::LaunchCounts {
                case_id: case_id.to_owned(),
                baseline: base_counts,
                candidate: cand_counts,
            });
        }
    }

    for &case_id in cand_map.keys() {
        if !base_map.contains_key(case_id) {
            mismatches.push(ParityMismatch::MissingCase {
                case_id: case_id.to_owned(),
                side: "baseline",
            });
        }
    }

    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(mismatches)
    }
}

/// [`DispatchPolicy`] adapter plugging [`CostHistory`] and [`PriorityGuardConfig`] directly into
/// [`super::supervisor::ResidentSupervisor::run_with_policy`].
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct SupervisorCostDispatch {
    history: CostHistory,
    guard: PriorityGuardConfig,
    fast_head_remaining: usize,
    deferrals: BTreeMap<usize, usize>,
    aging_promotions: usize,
    fast_head_dispatches: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
impl SupervisorCostDispatch {
    pub(super) fn new(
        history: CostHistory,
        worker_count: usize,
        guard: PriorityGuardConfig,
    ) -> Self {
        let fast_head_remaining = if history.is_empty() {
            0
        } else {
            guard.effective_fast_head(worker_count)
        };
        Self {
            history,
            guard,
            fast_head_remaining,
            deferrals: BTreeMap::new(),
            aging_promotions: 0,
            fast_head_dispatches: 0,
        }
    }

    pub(super) fn aging_promotions(&self) -> usize {
        self.aging_promotions
    }

    pub(super) fn fast_head_dispatches(&self) -> usize {
        self.fast_head_dispatches
    }
}

impl<P> DispatchPolicy<P> for SupervisorCostDispatch {
    fn select_next(&mut self, pending: &VecDeque<JobSpec<P>>, _slot: usize) -> Option<usize> {
        let (pos, reason) = select_cost_prioritized_index(
            pending,
            |job| {
                self.history
                    .estimate_us(&job.case_id, job.fingerprint.as_deref())
            },
            |job| self.deferrals.get(&job.report_index).copied().unwrap_or(0),
            |job| job.report_index,
            &mut self.fast_head_remaining,
            &self.guard,
        )?;
        if reason == DispatchReason::AgingPromotion {
            self.aging_promotions += 1;
        } else if reason == DispatchReason::FastHead {
            self.fast_head_dispatches += 1;
        }
        for job in pending.iter().take(pos) {
            let entry = self.deferrals.entry(job.report_index).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        let chosen = pending.get(pos)?;
        self.deferrals.remove(&chosen.report_index);
        Some(pos)
    }
}
