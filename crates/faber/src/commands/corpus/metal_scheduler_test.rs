use super::super::manifest::load_single_manifest;
use super::super::supervisor::{
    CapturedStreams, EventSender, JobIdentity, JobSpec, ResidentSupervisor, SupervisorConfig,
    TerminalResult, TerminalStatus, WorkerBackend, WorkerEvent, WorkerEventKind, WorkerOutcome,
};
use super::{
    COST_HISTORY_VERSION, CaseExecutionOutput, CaseVerdict, CostHistory, CostHistoryError,
    DevicePlacement, DispatchReason, HistoryLoadState, InputOrder, LaunchReceipt, MetalCaseSpec,
    MetalSchedulePolicy, MetalWorkerHandle, MetalWorkerRuntime, ParityMismatch,
    PriorityGuardConfig, ScheduleConfig, ScheduleError, SupervisorCostDispatch,
    UnknownCostPlacement, WorkerResourceState, classify_metal_verdict, reorder_cases,
    run_metal_schedule, simulate_metal_schedule, verify_schedule_parity,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

fn gpu_launch(prepare_us: u64, first_run_us: u64, gpu_launches: u64) -> LaunchReceipt {
    LaunchReceipt {
        prepare_us,
        first_run_us,
        warm_runs_us: 0,
        gpu_launch_count: gpu_launches,
        cpu_launch_count: 0,
        command_submit_count: gpu_launches,
        timed_launch_count: gpu_launches,
        gpu_busy_ns: gpu_launches.saturating_mul(10_000),
        session_open_during_run: true,
    }
}

fn spec(id: &str, missing: bool) -> MetalCaseSpec {
    MetalCaseSpec {
        case_id: id.to_owned(),
        path: PathBuf::from(id),
        fingerprint: Some(format!("fp-{id}")),
        expected_device: DevicePlacement::Metal,
        missing,
        timeout: Duration::from_secs(30),
        reps: 1,
    }
}

fn pass_output(gpu_launches: u64, peak_buffers: u64) -> CaseExecutionOutput {
    CaseExecutionOutput {
        verdict: CaseVerdict::Pass,
        actual_device: DevicePlacement::Metal,
        launch: gpu_launch(500, 1_000, gpu_launches),
        peak_case_buffers: peak_buffers,
        retained_buffers_after: 0,
        session_released: true,
        detail: None,
    }
}

fn zero_launch_output() -> CaseExecutionOutput {
    CaseExecutionOutput {
        verdict: CaseVerdict::ZeroLaunch,
        actual_device: DevicePlacement::Metal,
        launch: LaunchReceipt {
            prepare_us: 200,
            first_run_us: 100,
            warm_runs_us: 0,
            gpu_launch_count: 0,
            cpu_launch_count: 0,
            command_submit_count: 0,
            timed_launch_count: 0,
            gpu_busy_ns: 0,
            session_open_during_run: true,
        },
        peak_case_buffers: 0,
        retained_buffers_after: 0,
        session_released: true,
        detail: Some("matched stdout with zero GPU submits".to_owned()),
    }
}

fn fail_output() -> CaseExecutionOutput {
    CaseExecutionOutput {
        verdict: CaseVerdict::Fail,
        actual_device: DevicePlacement::Metal,
        launch: LaunchReceipt {
            prepare_us: 300,
            first_run_us: 0,
            warm_runs_us: 0,
            gpu_launch_count: 0,
            cpu_launch_count: 0,
            command_submit_count: 0,
            timed_launch_count: 0,
            gpu_busy_ns: 0,
            session_open_during_run: false,
        },
        peak_case_buffers: 1,
        retained_buffers_after: 0,
        session_released: true,
        detail: Some("JIT failure".to_owned()),
    }
}

/// Build a mixed-duration cohort mirroring the prototype's heavy-tail distribution, including
/// passing GPU cases, zero-launch cases, a missing case, and a failing case.
fn mixed_metal_cohort() -> (
    Vec<MetalCaseSpec>,
    BTreeMap<String, (u64, CaseExecutionOutput)>,
) {
    let mut specs = Vec::new();
    let mut plans = BTreeMap::new();

    // 48 fast cases (50 ms each) interleaved before heavy tail cases.
    for i in 0..48_u64 {
        let id = format!("fast-{i:02}");
        specs.push(spec(&id, false));
        plans.insert(id, (50_000, pass_output(3 + (i % 4), 2)));
    }
    // 2 zero-launch cases (must remain explicitly visible).
    for i in 0..2 {
        let id = format!("zero-launch-{i}");
        specs.push(spec(&id, false));
        plans.insert(id, (20_000, zero_launch_output()));
    }
    // 1 missing case (must remain explicitly visible).
    specs.push(spec("missing-fixture", true));
    // 1 failing case.
    specs.push(spec("known-fail", false));
    plans.insert("known-fail".to_owned(), (30_000, fail_output()));

    // 8 medium cases (400 ms - 1.1 s).
    for i in 0..8_u64 {
        let id = format!("medium-{i}");
        specs.push(spec(&id, false));
        plans.insert(id, (400_000 + i * 100_000, pass_output(12 + i, 4)));
    }
    // 3 heavy tail stragglers placed at the end (stride hits worker 0 twice on 4 workers).
    let heavy = [
        ("heavy-norm-0", 3_000_000_u64, 48_u64),
        ("heavy-norm-1", 4_200_000_u64, 64_u64),
        ("heavy-norm-2", 5_500_000_u64, 80_u64),
    ];
    for (id, dur_us, launches) in heavy {
        specs.push(spec(id, false));
        plans.insert(id.to_owned(), (dur_us, pass_output(launches, 8)));
    }
    (specs, plans)
}

fn run_sim(
    cases: &[MetalCaseSpec],
    plans: &BTreeMap<String, (u64, CaseExecutionOutput)>,
    policy: MetalSchedulePolicy,
    config: &ScheduleConfig,
    history: &CostHistory,
) -> super::ScheduleRunReport {
    simulate_metal_schedule(cases, policy, config, history, |case| {
        let (duration_us, output) = plans
            .get(&case.case_id)
            .cloned()
            .unwrap_or_else(|| (10_000, pass_output(1, 1)));
        super::SimulatedCasePlan {
            duration_us,
            output,
        }
    })
    .expect("valid simulation input")
}

#[test]
fn compares_three_policies_across_alternate_orders_with_full_parity() {
    let (base_cases, plans) = mixed_metal_cohort();
    let workers = 4;
    let cold_config = ScheduleConfig::new(workers);
    let cold_history = CostHistory::empty();

    // Seed shared cost history from a cold static baseline run.
    let cold_static = run_sim(
        &base_cases,
        &plans,
        MetalSchedulePolicy::StaticShards,
        &cold_config,
        &cold_history,
    );
    assert!(cold_static.cold_history);
    assert_eq!(cold_static.history_hits, 0);
    assert_eq!(
        cold_static.metrics.missing_case_ids,
        vec!["missing-fixture"]
    );
    assert_eq!(
        cold_static.metrics.zero_launch_case_ids,
        vec!["zero-launch-0", "zero-launch-1"]
    );
    assert_eq!(cold_static.metrics.failed_cases, 1);
    assert_eq!(cold_static.metrics.total_cases, base_cases.len());

    let warm_history = CostHistory::from_receipts(&cold_static.receipts);
    assert!(!warm_history.entries.contains_key("missing-fixture"));
    assert_eq!(warm_history.len(), base_cases.len() - 1);

    let pure_lpt_config = ScheduleConfig::new(workers).with_guard(PriorityGuardConfig::pure_lpt());
    let guarded_config = ScheduleConfig::new(workers).with_guard(PriorityGuardConfig {
        fast_head_count: 1,
        max_deferrals: 4,
        unknown_placement: UnknownCostPlacement::FifoFallback,
    });

    let orders = [
        InputOrder::Forward,
        InputOrder::Reversed,
        InputOrder::Shuffled { seed: 42 },
        InputOrder::Shuffled { seed: 1_337 },
    ];

    for order in orders {
        let ordered = reorder_cases(&base_cases, order);
        let mut reports = Vec::new();
        for policy in MetalSchedulePolicy::ALL {
            let cfg = if policy == MetalSchedulePolicy::CostPrioritized {
                &pure_lpt_config
            } else {
                &cold_config
            };
            reports.push(run_sim(&ordered, &plans, policy, cfg, &warm_history));
        }
        let guarded_rep = run_sim(
            &ordered,
            &plans,
            MetalSchedulePolicy::CostPrioritized,
            &guarded_config,
            &warm_history,
        );
        reports.push(guarded_rep);

        for candidate in &reports {
            verify_schedule_parity(&cold_static, candidate)
                .expect("identical verdicts, placement, launches, and zero leaked buffers");
            assert_eq!(candidate.metrics.total_retained_buffers_after, 0);
            assert_eq!(candidate.metrics.missing_case_ids, vec!["missing-fixture"]);
            assert_eq!(
                candidate.metrics.zero_launch_case_ids,
                vec!["zero-launch-0", "zero-launch-1"]
            );
            assert!(candidate.metrics.placement_mismatches.is_empty());
            assert_eq!(candidate.metrics.workers_contexts_opened, workers);
        }
        assert!(
            reports
                .last()
                .expect("guarded report")
                .metrics
                .fast_head_dispatches
                >= 1
        );
    }

    // Demonstrate the exact prototype trade-off on the forward order:
    // pure LPT lowers wall time and raises occupancy, but delays the first completion;
    // guarded CostPrioritized keeps the tail gain AND delivers the first result immediately.
    let next_fwd = run_sim(
        &base_cases,
        &plans,
        MetalSchedulePolicy::NextAvailable,
        &cold_config,
        &warm_history,
    );
    let pure_lpt_fwd = run_sim(
        &base_cases,
        &plans,
        MetalSchedulePolicy::CostPrioritized,
        &pure_lpt_config,
        &warm_history,
    );
    let guarded_fwd = run_sim(
        &base_cases,
        &plans,
        MetalSchedulePolicy::CostPrioritized,
        &guarded_config,
        &warm_history,
    );

    assert!(pure_lpt_fwd.metrics.wall_time_us < next_fwd.metrics.wall_time_us);
    assert!(pure_lpt_fwd.metrics.occupancy > next_fwd.metrics.occupancy);
    // Pure LPT starts all 4 workers with heavy/slow jobs -> delayed first result.
    assert!(
        pure_lpt_fwd
            .metrics
            .first_completion_us
            .expect("has completion")
            > 1_000_000
    );
    // Guarded LPT dispatches the cheapest known case immediately -> fast first result AND low wall.
    assert!(
        guarded_fwd
            .metrics
            .first_completion_us
            .expect("has completion")
            <= 50_000
    );
    assert!(
        guarded_fwd
            .metrics
            .first_completion_us
            .expect("has completion")
            < pure_lpt_fwd
                .metrics
                .first_completion_us
                .expect("has completion")
    );
    assert!(guarded_fwd.metrics.wall_time_us < next_fwd.metrics.wall_time_us);
    assert!(guarded_fwd.metrics.occupancy > next_fwd.metrics.occupancy);
}

#[test]
fn cold_history_falls_back_to_fifo_deterministically() {
    let cases = vec![spec("a", false), spec("b", false), spec("c", false)];
    let plans = BTreeMap::from([
        ("a".to_owned(), (10_000, pass_output(1, 1))),
        ("b".to_owned(), (20_000, pass_output(2, 1))),
        ("c".to_owned(), (30_000, pass_output(3, 1))),
    ]);
    let report = run_sim(
        &cases,
        &plans,
        MetalSchedulePolicy::CostPrioritized,
        &ScheduleConfig::new(2),
        &CostHistory::empty(),
    );
    assert!(report.cold_history);
    assert_eq!(report.history_hits, 0);
    assert_eq!(report.history_misses, 3);
    assert_eq!(report.metrics.fast_head_dispatches, 0);

    let mut by_dispatch = report.receipts.clone();
    by_dispatch.sort_by_key(|r| r.dispatch_seq);
    let ids: Vec<&str> = by_dispatch.iter().map(|r| r.case_id.as_str()).collect();
    assert_eq!(ids, vec!["a", "b", "c"]);
    assert!(
        by_dispatch
            .iter()
            .all(|r| r.reason == DispatchReason::ColdFallback)
    );
}

#[test]
fn starvation_guard_promotes_deferred_cold_and_short_cases() {
    // One cold case sits at index 0 ahead of 8 heavy warm cases.
    let mut cases = vec![spec("cold-waiting", false)];
    let mut plans = BTreeMap::from([("cold-waiting".to_owned(), (10_000, pass_output(1, 1)))]);
    let mut history = CostHistory::empty();
    for i in 0..8_u64 {
        let id = format!("hot-{i}");
        let mut s = spec(&id, false);
        s.fingerprint = Some(format!("fp-{id}"));
        history.record(&id, s.fingerprint.clone(), 1_000_000 + i * 10_000, 10);
        cases.push(s);
        plans.insert(id, (1_000_000 + i * 10_000, pass_output(10, 2)));
    }

    // With `AfterKnownHot` and `max_deferrals = 2`, the cold case must be aging-promoted
    // after 2 hot dispatches instead of waiting behind all 8 heavy cases.
    let guarded = run_sim(
        &cases,
        &plans,
        MetalSchedulePolicy::CostPrioritized,
        &ScheduleConfig::new(1).with_guard(PriorityGuardConfig {
            fast_head_count: 0,
            max_deferrals: 2,
            unknown_placement: UnknownCostPlacement::AfterKnownHot,
        }),
        &history,
    );
    let cold_receipt = guarded
        .receipts
        .iter()
        .find(|r| r.case_id == "cold-waiting")
        .expect("cold case receipt");
    assert_eq!(cold_receipt.reason, DispatchReason::AgingPromotion);
    assert_eq!(cold_receipt.deferrals, 2);
    assert_eq!(cold_receipt.dispatch_seq, 2);
    // Ascending hot cases also benefit from the bounded deferral cap (`max_deferrals == 2`).
    assert_eq!(guarded.metrics.max_deferrals_observed, 2);
    assert!(guarded.metrics.aging_promotions >= 1);

    // Pure LPT without starvation guard pushes the cold case to the very end (dispatch_seq == 8).
    let unguarded = run_sim(
        &cases,
        &plans,
        MetalSchedulePolicy::CostPrioritized,
        &ScheduleConfig::new(1).with_guard(PriorityGuardConfig::pure_lpt()),
        &history,
    );
    let unguarded_cold = unguarded
        .receipts
        .iter()
        .find(|r| r.case_id == "cold-waiting")
        .expect("cold case receipt");
    assert_eq!(unguarded_cold.dispatch_seq, 8);
    assert_eq!(unguarded_cold.deferrals, 8);
    assert_eq!(unguarded.metrics.aging_promotions, 0);

    // ProbeEarly puts the cold case first (dispatch_seq == 0).
    let probe_early = run_sim(
        &cases,
        &plans,
        MetalSchedulePolicy::CostPrioritized,
        &ScheduleConfig::new(1).with_guard(PriorityGuardConfig {
            fast_head_count: 0,
            max_deferrals: 4,
            unknown_placement: UnknownCostPlacement::ProbeEarly,
        }),
        &history,
    );
    let early_cold = probe_early
        .receipts
        .iter()
        .find(|r| r.case_id == "cold-waiting")
        .expect("cold case receipt");
    assert_eq!(early_cold.dispatch_seq, 0);

    // FifoFallback places the cold case at the pending median (neither first nor last).
    let median_placed = run_sim(
        &cases,
        &plans,
        MetalSchedulePolicy::CostPrioritized,
        &ScheduleConfig::new(1).with_guard(PriorityGuardConfig {
            fast_head_count: 0,
            max_deferrals: 16,
            unknown_placement: UnknownCostPlacement::FifoFallback,
        }),
        &history,
    );
    let median_cold = median_placed
        .receipts
        .iter()
        .find(|r| r.case_id == "cold-waiting")
        .expect("cold case receipt");
    assert!(median_cold.dispatch_seq > 0 && median_cold.dispatch_seq < 8);
}

#[test]
fn cost_history_persists_atomically_invalidates_stale_fingerprints_and_rejects_corruption() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("nested/metal-cost-history.json");

    // Absent file reports ColdMissing without error.
    let (loaded, state) = CostHistory::load_or_empty(&path).expect("missing file is cold");
    assert_eq!(state, HistoryLoadState::ColdMissing);
    assert!(loaded.is_empty());

    let mut history = CostHistory::empty();
    history.record("case-a", Some("fp-v1".to_owned()), 10_000, 3);
    history.record("case-a", Some("fp-v1".to_owned()), 20_000, 4);
    assert_eq!(history.estimate_us("case-a", Some("fp-v1")), Some(15_000));
    assert_eq!(
        history
            .lookup("case-a", Some("fp-v1"))
            .expect("entry")
            .samples,
        2
    );
    // Changed fingerprint is treated as cold rather than mis-scheduling from stale cost.
    assert_eq!(history.estimate_us("case-a", Some("fp-v2")), None);
    // Recording a new fingerprint resets sample count instead of blending.
    history.record("case-a", Some("fp-v2".to_owned()), 9_000, 2);
    assert_eq!(
        history
            .lookup("case-a", Some("fp-v2"))
            .expect("entry")
            .samples,
        1
    );

    history.save_atomic(&path).expect("atomic save");
    let (reloaded, reload_state) = CostHistory::load_or_empty(&path).expect("warm reload");
    assert_eq!(reload_state, HistoryLoadState::WarmLoaded);
    assert_eq!(reloaded, history);

    // Corrupt JSON fails loudly.
    fs::write(&path, b"{not json").expect("write corrupt");
    assert!(matches!(
        CostHistory::load_or_empty(&path),
        Err(CostHistoryError::InvalidJson(_))
    ));

    // Unsupported version fails loudly.
    let bad_version = format!(
        r#"{{"version":{},"entries":{{}}}}"#,
        COST_HISTORY_VERSION + 9
    );
    fs::write(&path, bad_version).expect("write bad version");
    assert!(matches!(
        CostHistory::load_or_empty(&path),
        Err(CostHistoryError::UnsupportedVersion { .. })
    ));
}

struct MockMetalRuntime {
    next_context_id: AtomicU64,
    crash_case: Option<String>,
    crashed_once: Mutex<bool>,
}

impl MockMetalRuntime {
    fn new(crash_case: Option<&str>) -> Self {
        Self {
            next_context_id: AtomicU64::new(1),
            crash_case: crash_case.map(str::to_owned),
            crashed_once: Mutex::new(false),
        }
    }
}

struct MockMetalWorker {
    context_id: u64,
    pipeline_cache_id: u64,
    cached_pipelines: u64,
    pipeline_cache_hits: u64,
    crash_case: Option<String>,
    crashed_once: bool,
}

impl MetalWorkerHandle for MockMetalWorker {
    fn resource_state(&self) -> WorkerResourceState {
        WorkerResourceState {
            context_id: self.context_id,
            pipeline_cache_id: self.pipeline_cache_id,
            cached_pipelines: self.cached_pipelines,
            pipeline_cache_hits: self.pipeline_cache_hits,
            retained_case_buffers: 0,
        }
    }

    fn execute_case(&mut self, spec: &MetalCaseSpec) -> CaseExecutionOutput {
        thread::sleep(Duration::from_millis(5));
        if self.crash_case.as_deref() == Some(spec.case_id.as_str()) && !self.crashed_once {
            self.crashed_once = true;
            return CaseExecutionOutput {
                verdict: CaseVerdict::WorkerExit,
                actual_device: DevicePlacement::Metal,
                launch: LaunchReceipt::default(),
                peak_case_buffers: 2,
                retained_buffers_after: 0,
                session_released: false,
                detail: Some("simulated worker exit".to_owned()),
            };
        }
        if self.cached_pipelines > 0 {
            self.pipeline_cache_hits += 1;
        }
        self.cached_pipelines += 1;
        if spec.case_id.starts_with("zero") {
            return zero_launch_output();
        }
        pass_output(2, 3)
    }
}

impl MetalWorkerRuntime for MockMetalRuntime {
    type Handle = MockMetalWorker;

    fn open_worker(&self, _worker_id: usize, _generation: u64) -> Self::Handle {
        let id = self.next_context_id.fetch_add(1, Ordering::Relaxed);
        let crashed_once = self.crashed_once.lock().map(|g| *g).unwrap_or(false);
        MockMetalWorker {
            context_id: id,
            pipeline_cache_id: id,
            cached_pipelines: 0,
            pipeline_cache_hits: 0,
            crash_case: self.crash_case.clone(),
            crashed_once,
        }
    }
}

#[test]
fn real_threaded_runner_retains_contexts_and_replaces_only_crashed_worker() {
    let cases = vec![
        spec("pass-0", false),
        spec("pass-1", false),
        spec("pass-2", false),
        spec("pass-3", false),
        spec("zero-0", false),
        spec("missing-only", true),
    ];
    let runtime = MockMetalRuntime::new(None);
    let report = run_metal_schedule(
        &cases,
        MetalSchedulePolicy::NextAvailable,
        &ScheduleConfig::new(2),
        &CostHistory::empty(),
        &runtime,
    )
    .expect("run succeeds");

    assert_eq!(report.metrics.workers_contexts_opened, 2);
    assert_eq!(report.metrics.workers_replaced, 0);
    assert_eq!(report.metrics.total_retained_buffers_after, 0);
    assert_eq!(report.metrics.missing_case_ids, vec!["missing-only"]);
    assert_eq!(report.metrics.zero_launch_case_ids, vec!["zero-0"]);
    assert!(report.metrics.total_pipeline_cache_hits > 0);
    assert!(report.metrics.wall_time_us > 0);
    assert!(report.metrics.occupancy > 0.0 && report.metrics.occupancy <= 1.0);

    // Every non-missing case executed by a worker must share that worker's single context/cache.
    let mut ctx_by_worker: BTreeMap<usize, u64> = BTreeMap::new();
    for receipt in &report.receipts {
        if receipt.verdict == CaseVerdict::Missing {
            continue;
        }
        assert_eq!(receipt.retained_buffers_after, 0);
        let prev = *ctx_by_worker
            .entry(receipt.worker_id)
            .or_insert(receipt.context_id);
        assert_eq!(prev, receipt.context_id);
        assert_eq!(receipt.context_id, receipt.pipeline_cache_id);
    }

    // Missing-only run opens zero worker contexts.
    let missing_only = vec![spec("absent-a", true), spec("absent-b", true)];
    let missing_rt = MockMetalRuntime::new(None);
    let missing_report = run_metal_schedule(
        &missing_only,
        MetalSchedulePolicy::StaticShards,
        &ScheduleConfig::new(2),
        &CostHistory::empty(),
        &missing_rt,
    )
    .expect("missing-only run succeeds");
    assert_eq!(missing_report.metrics.workers_contexts_opened, 0);
    assert_eq!(missing_report.metrics.missing_cases, 2);

    // WorkerExit replaces the crashed worker slot while keeping the healthy peer intact.
    let crash_runtime = MockMetalRuntime::new(Some("pass-0"));
    let crash_cases = vec![
        spec("pass-0", false),
        spec("pass-1", false),
        spec("pass-2", false),
        spec("pass-3", false),
    ];
    let crash_report = run_metal_schedule(
        &crash_cases,
        MetalSchedulePolicy::StaticShards,
        &ScheduleConfig::new(2),
        &CostHistory::empty(),
        &crash_runtime,
    )
    .expect("crash recovery run succeeds");
    assert_eq!(crash_report.metrics.worker_exit_cases, 1);
    assert_eq!(crash_report.metrics.workers_replaced, 1);
    assert_eq!(crash_report.metrics.workers_contexts_opened, 3);
    assert_eq!(crash_report.metrics.total_retained_buffers_after, 0);
}

#[test]
fn parity_and_verdict_guards_reject_leaks_cpu_fallback_and_dropped_cases() {
    assert_eq!(
        classify_metal_verdict(
            true,
            &DevicePlacement::Metal,
            &DevicePlacement::Metal,
            &gpu_launch(10, 20, 2)
        ),
        CaseVerdict::Pass
    );
    assert_eq!(
        classify_metal_verdict(
            true,
            &DevicePlacement::Metal,
            &DevicePlacement::Metal,
            &LaunchReceipt {
                session_open_during_run: true,
                ..LaunchReceipt::default()
            }
        ),
        CaseVerdict::ZeroLaunch
    );
    // Silent CPU launch on an expected-Metal case must fail.
    assert_eq!(
        classify_metal_verdict(
            true,
            &DevicePlacement::Metal,
            &DevicePlacement::Metal,
            &LaunchReceipt {
                cpu_launch_count: 1,
                gpu_launch_count: 2,
                command_submit_count: 2,
                session_open_during_run: true,
                ..LaunchReceipt::default()
            }
        ),
        CaseVerdict::Fail
    );
    assert_eq!(
        classify_metal_verdict(
            true,
            &DevicePlacement::Metal,
            &DevicePlacement::Cpu,
            &gpu_launch(10, 20, 2)
        ),
        CaseVerdict::Fail
    );

    let cases = vec![spec("a", false), spec("b", false)];
    let plans = BTreeMap::from([
        ("a".to_owned(), (10_000, pass_output(2, 1))),
        ("b".to_owned(), (10_000, pass_output(3, 1))),
    ]);
    let base = run_sim(
        &cases,
        &plans,
        MetalSchedulePolicy::StaticShards,
        &ScheduleConfig::new(2),
        &CostHistory::empty(),
    );

    // Retained buffer leak caught.
    let mut leaked = base.clone();
    leaked.receipts[0].retained_buffers_after = 1;
    let errs = verify_schedule_parity(&base, &leaked).expect_err("must detect buffer leak");
    assert!(errs.iter().any(|e| matches!(
        e,
        ParityMismatch::RetainedBuffers {
            side: "candidate",
            retained: 1,
            ..
        }
    )));

    // Dropped case caught.
    let mut dropped = base.clone();
    dropped.receipts.pop();
    let errs = verify_schedule_parity(&base, &dropped).expect_err("must detect missing case");
    assert!(errs.iter().any(|e| matches!(
        e,
        ParityMismatch::MissingCase {
            side: "candidate",
            ..
        }
    )));

    // Actual device placement mismatch caught.
    let mut wrong_dev = base.clone();
    wrong_dev.receipts[0].actual_device = DevicePlacement::Cpu;
    let errs = verify_schedule_parity(&base, &wrong_dev).expect_err("must detect device mismatch");
    assert!(
        errs.iter()
            .any(|e| matches!(e, ParityMismatch::ActualDevice { .. }))
    );

    // Launch count mismatch caught.
    let mut wrong_launches = base.clone();
    wrong_launches.receipts[1].launch.gpu_launch_count = 99;
    let errs =
        verify_schedule_parity(&base, &wrong_launches).expect_err("must detect launch drift");
    assert!(
        errs.iter()
            .any(|e| matches!(e, ParityMismatch::LaunchCounts { .. }))
    );
}

#[test]
fn path_list_and_manifest_builders_preserve_missing_and_reject_invalid_inputs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let present = dir.path().join("present.fab");
    fs::write(
        &present,
        "+++ toml\ncategory = \"general\"\n\n+++ faber\nmain { }\n\n+++ text stdout\nok\n",
    )
    .expect("write fixture");
    let missing = dir.path().join("missing.fab");

    let specs = MetalCaseSpec::from_path_list(
        &[present.clone(), missing],
        DevicePlacement::Metal,
        1,
        Duration::from_secs(30),
    )
    .expect("valid path list");
    assert_eq!(specs.len(), 2);
    assert!(!specs[0].missing);
    assert!(specs[1].missing);

    assert_eq!(
        MetalCaseSpec::from_path_list(&[], DevicePlacement::Metal, 1, Duration::from_secs(1)),
        Err(ScheduleError::EmptyCaseList)
    );
    assert!(matches!(
        MetalCaseSpec::from_path_list(
            &[present.clone(), present.clone()],
            DevicePlacement::Metal,
            1,
            Duration::from_secs(1),
        ),
        Err(ScheduleError::DuplicateCaseId(_))
    ));

    // Integrate with the production corpus manifest loader.
    let manifest = load_single_manifest(&present, &["clif-jit"])
        .unwrap_or_else(|err| panic!("single manifest: {}", err.message));
    let from_manifest = MetalCaseSpec::from_manifest_case(
        &manifest.cases[0],
        DevicePlacement::Metal,
        2,
        Duration::from_secs(15),
    );
    assert_eq!(from_manifest.case_id, manifest.cases[0].id);
    assert_eq!(from_manifest.fingerprint, manifest.cases[0].fingerprint);
    assert!(!from_manifest.missing);
    assert_eq!(from_manifest.reps, 2);

    // Validation errors and single-worker fast-head clamp.
    assert_eq!(
        simulate_metal_schedule(
            &specs,
            MetalSchedulePolicy::StaticShards,
            &ScheduleConfig::new(0),
            &CostHistory::empty(),
            |_| unreachable!(),
        ),
        Err(ScheduleError::ZeroWorkers)
    );
    assert_eq!(PriorityGuardConfig::default().effective_fast_head(1), 0);
    assert_eq!(PriorityGuardConfig::default().effective_fast_head(4), 1);
}

struct RecordingSupervisorBackend {
    senders: BTreeMap<(usize, u64), EventSender>,
    dispatched: Arc<Mutex<Vec<String>>>,
}

impl WorkerBackend<()> for RecordingSupervisorBackend {
    fn spawn(
        &mut self,
        slot: usize,
        worker_generation: u64,
        events: EventSender,
    ) -> Result<(), String> {
        self.senders.insert((slot, worker_generation), events);
        Ok(())
    }

    fn submit(
        &mut self,
        slot: usize,
        worker_generation: u64,
        job: &JobSpec<()>,
    ) -> Result<(), String> {
        if let Ok(mut guard) = self.dispatched.lock() {
            guard.push(job.case_id.clone());
        }
        let sender = self
            .senders
            .get(&(slot, worker_generation))
            .cloned()
            .ok_or_else(|| "missing sender".to_owned())?;
        let identity = JobIdentity {
            report_index: job.report_index,
            case_id: job.case_id.clone(),
            target: job.target.clone(),
            attempt: job.attempt,
            worker_generation,
        };
        sender
            .send(WorkerEvent {
                slot,
                worker_generation,
                kind: WorkerEventKind::Completed {
                    identity,
                    outcome: WorkerOutcome {
                        exit_code: 0,
                        streams: CapturedStreams::default(),
                    },
                    released: true,
                },
            })
            .map_err(|_| "event send failed".to_owned())
    }

    fn terminate(&mut self, slot: usize, worker_generation: u64) {
        self.senders.remove(&(slot, worker_generation));
    }

    fn shutdown(&mut self, slot: usize, worker_generation: u64) {
        self.senders.remove(&(slot, worker_generation));
    }
}

#[test]
fn supervisor_cost_dispatch_integrates_with_resident_supervisor() {
    let mut history = CostHistory::empty();
    history.record("slow-a", Some("fp-0".to_owned()), 500_000, 10);
    history.record("fast-b", Some("fp-1".to_owned()), 10_000, 1);
    history.record("slow-c", Some("fp-2".to_owned()), 400_000, 8);
    history.record("med-d", Some("fp-3".to_owned()), 200_000, 4);

    let jobs: Vec<JobSpec<()>> = [
        ("slow-a", "fp-0"),
        ("fast-b", "fp-1"),
        ("slow-c", "fp-2"),
        ("med-d", "fp-3"),
    ]
    .into_iter()
    .enumerate()
    .map(|(report_index, (id, fp))| JobSpec {
        report_index,
        case_id: id.to_owned(),
        target: "clif-jit".to_owned(),
        attempt: 1,
        fingerprint: Some(fp.to_owned()),
        timeout: Duration::from_secs(5),
        workspace_dir: None,
        payload: (),
    })
    .collect();

    let dispatched = Arc::new(Mutex::new(Vec::new()));
    let backend = RecordingSupervisorBackend {
        senders: BTreeMap::new(),
        dispatched: Arc::clone(&dispatched),
    };
    let mut config = SupervisorConfig::isolated(2);
    config.max_pending = 4;
    config.max_window = 4;
    let mut supervisor = ResidentSupervisor::new(config, backend).expect("supervisor");
    let mut policy = SupervisorCostDispatch::new(
        history,
        2,
        PriorityGuardConfig {
            fast_head_count: 1,
            max_deferrals: 4,
            unknown_placement: UnknownCostPlacement::FifoFallback,
        },
    );
    let mut results: Vec<TerminalResult> = Vec::new();
    let stats = supervisor
        .run_with_policy(jobs, &mut policy, &mut |result| results.push(result))
        .expect("supervisor run");

    assert_eq!(stats.emitted, 4);
    assert_eq!(policy.fast_head_dispatches(), 1);
    assert_eq!(policy.aging_promotions(), 0);
    // Ordered emission stays strictly 0, 1, 2, 3 despite cost-reordered dispatch.
    let emitted_indices: Vec<usize> = results.iter().map(|r| r.report_index).collect();
    assert_eq!(emitted_indices, vec![0, 1, 2, 3]);
    assert!(
        results
            .iter()
            .all(|r| matches!(r.status, TerminalStatus::Completed(_)))
    );
    // Dispatch order starts with the fast-head probe, then heaviest-first.
    let order = dispatched.lock().expect("dispatched lock").clone();
    assert_eq!(order, vec!["fast-b", "slow-a", "slow-c", "med-d"]);
}
