use super::*;
use crate::commands::corpus::manifest::{BehaviorDiagnostic, BehaviorStatus, ExitExpectation};
use crate::commands::corpus::mesh::jsonl_stream::JsonlOutputSink;
use crate::commands::corpus::mesh::protocol::{
    ArtifactFile, PROTOCOL_VERSION, PreJudgedOutcome, TargetArtifactSet, compile_worker_route,
    worker_route,
};
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn contract(target: &str, outcome: ResolvedOutcome) -> TargetContract {
    TargetContract {
        target: target.to_owned(),
        outcome,
        reason: None,
        phase: None,
        group_declared_noop: false,
        from_target_override: false,
        inherited_from_interpreter: false,
        needs_device_only: false,
        device_mode: None,
        engine: None,
        threads: None,
        args: Vec::new(),
        working_dir: PathBuf::from("."),
        stdin: None,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        files: Vec::new(),
        exit: ExitExpectation::Exact(0),
        check_only: false,
        implicit_library: false,
        run_tests: false,
        reject_tokens: Vec::new(),
        run_timeout: Duration::from_secs(5),
        setup_timeout: Duration::from_secs(5),
    }
}

fn manifest_case(index: usize, targets: &[&str]) -> ManifestCase {
    let mut map = BTreeMap::new();
    for &t in targets {
        map.insert(t.to_owned(), contract(t, ResolvedOutcome::Pass));
    }
    ManifestCase {
        index,
        id: format!("corpus/synth/case_{index:05}.fab"),
        fingerprint: Some(format!("fp-{index:05}")),
        category: None,
        domain: None,
        input: PathBuf::from(format!("corpus/synth/case_{index:05}.fab")),
        working_dir: PathBuf::from("corpus/synth"),
        has_tests: false,
        test_only: false,
        needs_device_only: false,
        bound_target: None,
        package_library_home: None,
        behavior: BehaviorDiagnostic {
            status: BehaviorStatus::Runnable,
            stdin: None,
            stdout: None,
            stderr: None,
            stdout_contains: None,
            stderr_contains: Vec::new(),
            exit: ExitExpectation::Exact(0),
            files: Vec::new(),
            args: Vec::new(),
            diagnostics: Vec::new(),
            check_only: false,
        },
        targets: map,
    }
}

fn reg_compile(id: &str, slots: u32) -> RegisterRequest {
    RegisterRequest {
        protocol_version: PROTOCOL_VERSION,
        worker_id: id.to_owned(),
        node_id: "node-0".to_owned(),
        route: compile_worker_route(id),
        kind: WorkerKind::Compile,
        slots,
        max_inflight_bytes: DEFAULT_MAX_INFLIGHT_BYTES,
        capabilities: Vec::new(),
    }
}

fn reg_target(
    id: &str,
    targets: &[&str],
    tier: Tier,
    slots: u32,
    max_inflight_bytes: u64,
    max_payload_bytes: u64,
) -> RegisterRequest {
    RegisterRequest {
        protocol_version: PROTOCOL_VERSION,
        worker_id: id.to_owned(),
        node_id: "node-0".to_owned(),
        route: worker_route(id),
        kind: WorkerKind::Target,
        slots,
        max_inflight_bytes,
        capabilities: targets
            .iter()
            .map(|&t| TargetCapability {
                target: t.to_owned(),
                tiers: vec![tier],
                toolchain_id: "tc-1".to_owned(),
                max_payload_bytes,
            })
            .collect(),
    }
}

fn compile_resp(
    req: &CompileCaseRequest,
    pre: &[&str],
    artifacts: Vec<(&str, usize)>,
) -> CompileCaseResponse {
    CompileCaseResponse {
        job_id: req.job_id.clone(),
        case_id: req.case_id.clone(),
        outcomes: pre
            .iter()
            .map(|&t| PreJudgedOutcome {
                target: t.to_owned(),
                ok: true,
                phase: "check".to_owned(),
                refusal_class: None,
                refusal_feature: None,
                diagnostics: String::new(),
                timing_ms: 1,
            })
            .collect(),
        artifacts: artifacts
            .into_iter()
            .map(|(t, size)| TargetArtifactSet {
                target: t.to_owned(),
                entry: "out.bin".to_owned(),
                files: vec![ArtifactFile {
                    path: "out.bin".to_owned(),
                    content: ArtifactContent::Bytes(vec![0x55; size]),
                }],
            })
            .collect(),
        frontend_analyses: 1,
        shared_mir_lowerings: 1,
        cache_hit: false,
        timing_ms: 2,
    }
}

fn target_ok(req: &TargetJobRequest) -> TargetJobResponse {
    TargetJobResponse {
        job_id: req.job_id.clone(),
        ok: true,
        phase: "emit".to_owned(),
        refusal_class: None,
        refusal_feature: None,
        diagnostics: String::new(),
        exit_code: None,
        stdout: Vec::new(),
        stderr: Vec::new(),
        files: Vec::new(),
        timing_ms: 3,
    }
}

#[test]
fn bounded_window_handles_10000_cases_in_exact_input_order() {
    const TOTAL: usize = 10_000;
    const WINDOW: usize = 16;
    let targets = vec!["clif-jit".to_owned(), "wasm".to_owned()];
    let cases: Vec<_> = (0..TOTAL)
        .map(|i| manifest_case(i, &["clif-jit", "wasm"]))
        .collect();
    let mut cfg = SchedulerConfig::default_for(Tier::Check, targets, 4);
    cfg.max_active_cases = WINDOW;

    let mut sched = MeshScheduler::new(cases, cfg);
    sched.on_worker_registered(reg_compile("c0", 8));
    sched.on_worker_registered(reg_target(
        "w0",
        &["wasm"],
        Tier::Check,
        8,
        DEFAULT_MAX_INFLIGHT_BYTES,
        MAX_WIRE_PAYLOAD_BYTES as u64,
    ));
    sched.mark_worker_discovery_complete();

    let now = Instant::now();
    let mut pending_c = VecDeque::new();
    let mut pending_t = VecDeque::new();
    let mut emitted_ids = Vec::new();
    let mut step = 0usize;

    while !sched.is_done() {
        for action in sched.poll_actions(now) {
            match action {
                SchedulerAction::DispatchCompile {
                    req_id, request, ..
                } => pending_c.push_back((req_id, request)),
                SchedulerAction::DispatchTarget {
                    req_id, request, ..
                } => pending_t.push_back((req_id, request)),
                SchedulerAction::CancelCall { .. } => panic!("unexpected cancel"),
            }
        }
        assert!(
            sched.active_case_count() <= WINDOW,
            "active window exceeded at step {step}"
        );
        // Complete out of order (back first) to stress contiguous-prefix buffering.
        if let Some((req_id, req)) = if step % 2 == 0 {
            pending_c.pop_back()
        } else {
            pending_c.pop_front()
        } {
            sched.on_compile_complete(
                req_id,
                compile_resp(&req, &["clif-jit"], vec![("wasm", 64)]),
            );
        }
        if let Some((req_id, req)) = if step % 3 == 0 {
            pending_t.pop_back()
        } else {
            pending_t.pop_front()
        } {
            sched.on_target_complete(req_id, target_ok(&req));
        }
        for v in sched.drain_verdicts() {
            emitted_ids.push((v.case_id, v.target, v.status));
        }
        step += 1;
    }

    assert!(sched.telemetry().peak_active_cases <= WINDOW);
    assert_eq!(sched.telemetry().frontend_analyses, TOTAL as u64);
    assert_eq!(emitted_ids.len(), TOTAL * 2);
    for i in 0..TOTAL {
        let expected = format!("corpus/synth/case_{i:05}.fab");
        assert_eq!(emitted_ids[i * 2].0, expected);
        assert_eq!(emitted_ids[i * 2].1, "clif-jit");
        assert_eq!(emitted_ids[i * 2].2, CaseStatus::Pass);
        assert_eq!(emitted_ids[i * 2 + 1].0, expected);
        assert_eq!(emitted_ids[i * 2 + 1].1, "wasm");
        assert_eq!(emitted_ids[i * 2 + 1].2, CaseStatus::Pass);
    }
    let summaries = sched.take_summaries();
    assert_eq!(summaries.len(), 2);
    assert_eq!(summaries[0].passed, TOTAL);
    assert_eq!(summaries[1].passed, TOTAL);
    assert_eq!(summaries[0].status(), "pass");
}

#[test]
fn byte_credit_throttles_below_4mib_and_admits_single_large_job_when_idle() {
    let targets = vec!["wasm".to_owned()];
    let cases = vec![
        manifest_case(0, &["wasm"]),
        manifest_case(1, &["wasm"]),
        manifest_case(2, &["wasm"]),
        manifest_case(3, &["wasm"]),
    ];
    let cfg = SchedulerConfig::default_for(Tier::Check, targets, 1);
    let mut sched = MeshScheduler::new(cases, cfg);
    sched.on_worker_registered(reg_compile("c0", 4));
    // Worker advertises 8 MiB, but scheduler clamps steady-state credit to 4 MiB.
    sched.on_worker_registered(reg_target(
        "w0",
        &["wasm"],
        Tier::Check,
        4,
        8 * 1024 * 1024,
        MAX_WIRE_PAYLOAD_BYTES as u64,
    ));
    sched.mark_worker_discovery_complete();

    let now = Instant::now();
    let compiles: Vec<_> = sched
        .poll_actions(now)
        .into_iter()
        .filter_map(|a| match a {
            SchedulerAction::DispatchCompile {
                req_id, request, ..
            } => Some((req_id, request)),
            _ => None,
        })
        .collect();
    assert_eq!(compiles.len(), 4);

    let mib = 1024 * 1024;
    // Case 0: 2 MiB, Case 1: 2.5 MiB (would exceed 4 MiB alongside Case 0),
    // Case 2: 5 MiB (> 4 MiB cap; must wait until idle), Case 3: 512 KiB (fits with Case 0!).
    sched.on_compile_complete(
        compiles[0].0,
        compile_resp(&compiles[0].1, &[], vec![("wasm", 2 * mib)]),
    );
    sched.on_compile_complete(
        compiles[1].0,
        compile_resp(&compiles[1].1, &[], vec![("wasm", 2 * mib + mib / 2)]),
    );
    sched.on_compile_complete(
        compiles[2].0,
        compile_resp(&compiles[2].1, &[], vec![("wasm", 5 * mib)]),
    );
    sched.on_compile_complete(
        compiles[3].0,
        compile_resp(&compiles[3].1, &[], vec![("wasm", mib / 2)]),
    );

    let first_wave: Vec<_> = sched
        .poll_actions(now)
        .into_iter()
        .filter_map(|a| match a {
            SchedulerAction::DispatchTarget {
                req_id,
                case_index,
                request,
                ..
            } => Some((req_id, case_index, request)),
            _ => None,
        })
        .collect();
    assert_eq!(first_wave.len(), 2);
    assert_eq!(first_wave[0].1, 0);
    assert_eq!(first_wave[1].1, 3);
    assert!(sched.worker_inflight_bytes("w0") <= DEFAULT_MAX_INFLIGHT_BYTES);

    // Finish cases 0 and 3 so worker becomes idle; 5 MiB job must now admit without deadlock.
    sched.on_target_complete(first_wave[0].0, target_ok(&first_wave[0].2));
    sched.on_target_complete(first_wave[1].0, target_ok(&first_wave[1].2));
    assert_eq!(sched.worker_inflight_slots("w0"), 0);

    let second_wave: Vec<_> = sched
        .poll_actions(now)
        .into_iter()
        .filter_map(|a| match a {
            SchedulerAction::DispatchTarget {
                req_id,
                case_index,
                request,
                ..
            } => Some((req_id, case_index, request)),
            _ => None,
        })
        .collect();
    assert_eq!(second_wave.len(), 1);
    assert_eq!(second_wave[0].1, 1);
    sched.on_target_complete(second_wave[0].0, target_ok(&second_wave[0].2));

    let large_wave: Vec<_> = sched
        .poll_actions(now)
        .into_iter()
        .filter_map(|a| match a {
            SchedulerAction::DispatchTarget {
                req_id,
                case_index,
                request,
                ..
            } => Some((req_id, case_index, request)),
            _ => None,
        })
        .collect();
    assert_eq!(large_wave.len(), 1);
    assert_eq!(large_wave[0].1, 2);
    assert!(sched.worker_inflight_bytes("w0") > 5 * mib as u64);
    assert!(sched.worker_inflight_bytes("w0") < MAX_WIRE_PAYLOAD_BYTES as u64);

    // No second job can piggyback while the 5 MiB job is in flight.
    sched.on_target_complete(large_wave[0].0, target_ok(&large_wave[0].2));
    assert!(sched.is_done());
}

#[test]
fn multi_replica_balances_load_across_unique_routes() {
    let cases: Vec<_> = (0..12).map(|i| manifest_case(i, &["wasm"])).collect();
    let mut cfg = SchedulerConfig::default_for(Tier::Check, vec!["wasm".to_owned()], 2);
    cfg.max_active_cases = 12;
    let mut sched = MeshScheduler::new(cases, cfg);
    sched.on_worker_registered(reg_compile("c0", 12));
    // Replica a: 2 slots; replica b: 4 slots -> balanced proportional load 1:2.
    sched.on_worker_registered(reg_target(
        "wa",
        &["wasm"],
        Tier::Check,
        2,
        DEFAULT_MAX_INFLIGHT_BYTES,
        1024 * 1024,
    ));
    sched.on_worker_registered(reg_target(
        "wb",
        &["wasm"],
        Tier::Check,
        4,
        DEFAULT_MAX_INFLIGHT_BYTES,
        1024 * 1024,
    ));
    sched.mark_worker_discovery_complete();

    let now = Instant::now();
    for action in sched.poll_actions(now) {
        if let SchedulerAction::DispatchCompile {
            req_id, request, ..
        } = action
        {
            sched.on_compile_complete(req_id, compile_resp(&request, &[], vec![("wasm", 128)]));
        }
    }

    let dispatches: Vec<_> = sched
        .poll_actions(now)
        .into_iter()
        .filter_map(|a| match a {
            SchedulerAction::DispatchTarget {
                worker_id,
                worker_route,
                ..
            } => Some((worker_id, worker_route)),
            _ => None,
        })
        .collect();
    assert_eq!(dispatches.len(), 6);
    for (id, route) in &dispatches {
        assert_eq!(*route, worker_route(id));
    }
    let a_count = dispatches.iter().filter(|(id, _)| id == "wa").count();
    let b_count = dispatches.iter().filter(|(id, _)| id == "wb").count();
    assert_eq!(a_count, 2);
    assert_eq!(b_count, 4);
    assert_eq!(sched.worker_total_dispatched("wa"), 2);
    assert_eq!(sched.worker_total_dispatched("wb"), 4);
}

#[test]
fn worker_disconnect_requeues_onto_healthy_replica_and_drain_stops_new_work() {
    let cases = vec![manifest_case(0, &["wasm"]), manifest_case(1, &["wasm"])];
    let cfg = SchedulerConfig::default_for(Tier::Check, vec!["wasm".to_owned()], 1);
    let mut sched = MeshScheduler::new(cases, cfg);
    sched.on_worker_registered(reg_compile("c0", 4));
    sched.on_worker_registered(reg_target(
        "w1",
        &["wasm"],
        Tier::Check,
        2,
        DEFAULT_MAX_INFLIGHT_BYTES,
        1024 * 1024,
    ));
    sched.on_worker_registered(reg_target(
        "w2",
        &["wasm"],
        Tier::Check,
        2,
        DEFAULT_MAX_INFLIGHT_BYTES,
        1024 * 1024,
    ));
    sched.mark_worker_discovery_complete();

    let now = Instant::now();
    for action in sched.poll_actions(now) {
        if let SchedulerAction::DispatchCompile {
            req_id, request, ..
        } = action
        {
            sched.on_compile_complete(req_id, compile_resp(&request, &[], vec![("wasm", 64)]));
        }
    }
    let dispatched: Vec<_> = sched
        .poll_actions(now)
        .into_iter()
        .filter_map(|a| match a {
            SchedulerAction::DispatchTarget {
                req_id,
                worker_id,
                request,
                ..
            } => Some((req_id, worker_id, request)),
            _ => None,
        })
        .collect();
    assert_eq!(dispatched.len(), 2);

    // Drain w1 and disconnect w1; its job must retry on w2 with zero lost items.
    sched.on_worker_draining("w1");
    let crashed_id = dispatched[0].1.clone();
    sched.on_worker_disconnected(&crashed_id);
    assert_eq!(sched.telemetry().worker_losses, 1);
    assert_eq!(sched.telemetry().interrupted_jobs, 1);
    assert_eq!(sched.telemetry().retries, 1);

    let retried = sched.poll_actions(now);
    assert_eq!(retried.len(), 1);
    let SchedulerAction::DispatchTarget {
        req_id: retry_req,
        worker_id: retry_wid,
        request: retry_payload,
        ..
    } = &retried[0]
    else {
        panic!("expected retried DispatchTarget");
    };
    assert_ne!(retry_wid, &crashed_id);
    sched.on_target_complete(*retry_req, target_ok(retry_payload));

    let survivor = dispatched
        .iter()
        .find(|(_, wid, _)| wid != &crashed_id)
        .unwrap();
    sched.on_target_complete(survivor.0, target_ok(&survivor.2));

    let verdicts = sched.drain_verdicts();
    assert_eq!(verdicts.len(), 2);
    assert!(verdicts.iter().all(|v| v.status == CaseStatus::Pass));
    assert!(sched.is_done());
}

#[test]
fn disconnect_without_replica_and_exhausted_retries_fail_cleanly() {
    let cases = vec![manifest_case(0, &["wasm"])];
    let mut cfg = SchedulerConfig::default_for(Tier::Check, vec!["wasm".to_owned()], 1);
    cfg.max_retries = 1;
    let mut sched = MeshScheduler::new(cases, cfg);
    sched.on_worker_registered(reg_compile("c0", 1));
    sched.on_worker_registered(reg_target(
        "w0",
        &["wasm"],
        Tier::Check,
        1,
        DEFAULT_MAX_INFLIGHT_BYTES,
        1024 * 1024,
    ));
    sched.mark_worker_discovery_complete();

    let now = Instant::now();
    let actions = sched.poll_actions(now);
    let SchedulerAction::DispatchCompile {
        req_id, request, ..
    } = &actions[0]
    else {
        panic!("expected compile");
    };
    sched.on_compile_complete(*req_id, compile_resp(request, &[], vec![("wasm", 64)]));
    let _ = sched.poll_actions(now);

    sched.on_worker_disconnected("w0");
    assert_eq!(sched.telemetry().worker_losses, 1);
    assert_eq!(sched.telemetry().interrupted_jobs, 1);
    let verdicts = sched.drain_verdicts();
    assert_eq!(verdicts.len(), 1);
    assert_eq!(verdicts[0].status, CaseStatus::Fail);
    assert!(
        verdicts[0]
            .reason
            .as_deref()
            .unwrap()
            .contains("no healthy worker remains")
    );
    assert!(sched.is_done());
}

#[test]
fn deadline_emits_cancel_retries_and_ignores_late_replies() {
    let cases = vec![manifest_case(0, &["wasm"])];
    let mut cfg = SchedulerConfig::default_for(Tier::Check, vec!["wasm".to_owned()], 1);
    cfg.max_retries = 1;
    cfg.compile_timeout = Duration::from_secs(5);
    cfg.target_timeout = Duration::from_secs(2);
    let mut sched = MeshScheduler::new(cases, cfg);
    sched.on_worker_registered(reg_compile("c0", 1));
    sched.on_worker_registered(reg_target(
        "w0",
        &["wasm"],
        Tier::Check,
        1,
        DEFAULT_MAX_INFLIGHT_BYTES,
        1024 * 1024,
    ));
    sched.mark_worker_discovery_complete();

    let t0 = Instant::now();
    let a = sched.poll_actions(t0);
    let SchedulerAction::DispatchCompile {
        req_id: c_id,
        request: c_req,
        ..
    } = &a[0]
    else {
        panic!("expected compile");
    };
    sched.on_compile_complete(*c_id, compile_resp(c_req, &[], vec![("wasm", 64)]));
    let t_actions = sched.poll_actions(t0);
    let SchedulerAction::DispatchTarget {
        req_id: req1,
        request: t_req1,
        ..
    } = &t_actions[0]
    else {
        panic!("expected target");
    };
    let deadline1 = sched.next_deadline().unwrap();
    assert_eq!(deadline1, t0 + Duration::from_secs(2));

    // Before deadline: no cancel.
    assert!(sched.on_tick(t0 + Duration::from_secs(1)).is_empty());

    // At deadline: CancelCall + retry dispatch.
    let tick_actions = sched.on_tick(deadline1);
    assert_eq!(tick_actions.len(), 2);
    assert_eq!(
        tick_actions[0],
        SchedulerAction::CancelCall {
            req_id: *req1,
            worker_id: "w0".to_owned(),
        }
    );
    let SchedulerAction::DispatchTarget { req_id: req2, .. } = tick_actions[1] else {
        panic!("expected retry dispatch");
    };
    // Late reply for canceled req1 is ignored cleanly.
    sched.on_target_complete(*req1, target_ok(t_req1));
    assert_eq!(sched.telemetry().late_replies, 1);
    assert!(!sched.is_done());

    // Second timeout exhausts retries -> clean fail.
    let deadline2 = sched.next_deadline().unwrap();
    let tick2 = sched.on_tick(deadline2);
    assert_eq!(
        tick2,
        vec![SchedulerAction::CancelCall {
            req_id: req2,
            worker_id: "w0".to_owned()
        }]
    );
    assert_eq!(sched.telemetry().timeouts, 2);
    assert_eq!(sched.telemetry().exhausted_retries, 1);
    let v = sched.drain_verdicts();
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].status, CaseStatus::Fail);
    assert!(sched.is_done());
}

#[test]
fn missing_workers_resolve_as_refused_never_unavailable_and_not_applicable_skips_compile() {
    let mut na_case = manifest_case(0, &["wasm"]);
    na_case.targets.get_mut("wasm").unwrap().outcome = ResolvedOutcome::NotApplicable;
    let c1 = manifest_case(1, &["wasm", "missing-target"]);
    let cfg = SchedulerConfig::default_for(
        Tier::Check,
        vec!["wasm".to_owned(), "missing-target".to_owned()],
        1,
    );
    let mut sched = MeshScheduler::new(vec![na_case, c1], cfg);
    sched.on_worker_registered(reg_compile("c0", 2));
    sched.on_worker_registered(reg_target(
        "w0",
        &["wasm"],
        Tier::Check,
        2,
        DEFAULT_MAX_INFLIGHT_BYTES,
        1024 * 1024,
    ));
    sched.mark_worker_discovery_complete();

    let now = Instant::now();
    let actions = sched.poll_actions(now);
    // Only case 1 triggers compile; case 0 is entirely NotApplicable.
    assert_eq!(actions.len(), 1);
    let SchedulerAction::DispatchCompile {
        req_id, request, ..
    } = &actions[0]
    else {
        panic!("expected compile");
    };
    assert_eq!(request.case_id, "corpus/synth/case_00001.fab");
    sched.on_compile_complete(
        *req_id,
        compile_resp(request, &[], vec![("wasm", 32), ("missing-target", 32)]),
    );
    let t_actions = sched.poll_actions(now);
    assert_eq!(t_actions.len(), 1);
    let SchedulerAction::DispatchTarget {
        req_id: tid,
        request: treq,
        ..
    } = &t_actions[0]
    else {
        panic!("expected wasm dispatch");
    };
    sched.on_target_complete(*tid, target_ok(treq));

    let verdicts = sched.drain_verdicts();
    assert_eq!(verdicts.len(), 3);
    assert_eq!(verdicts[0].status, CaseStatus::NotApplicable);
    assert_eq!(verdicts[1].target, "wasm");
    assert_eq!(verdicts[1].status, CaseStatus::Pass);
    assert_eq!(verdicts[2].target, "missing-target");
    assert_eq!(verdicts[2].status, CaseStatus::Refused);
    assert_eq!(verdicts[2].refusal, Some(RefusalClass::Never));
    assert_eq!(verdicts[2].refusal_feature.as_deref(), Some("unavailable"));
    assert_eq!(sched.telemetry().unavailable_refusals, 1);
    assert!(sched.is_done());
}

#[test]
fn ordered_jsonl_sink_splits_out_dir_legs_matching_combined_stream() {
    let targets = vec!["clif-jit".to_owned(), "wasm".to_owned()];
    let mut buf = OrderedJsonlBuffer::new(2, targets.clone(), Tier::Check);

    let v1_wasm = CaseVerdict {
        case_id: "corpus/b.fab".to_owned(),
        target: "wasm".to_owned(),
        tier: Tier::Check,
        status: CaseStatus::Refused,
        phase: "dispatch".to_owned(),
        fingerprint: None,
        reason: Some("no worker".to_owned()),
        refusal: Some(RefusalClass::Never),
        refusal_feature: Some("unavailable".to_owned()),
        timing_ms: 0,
    };
    let v1_clif = CaseVerdict {
        case_id: "corpus/b.fab".to_owned(),
        target: "clif-jit".to_owned(),
        tier: Tier::Check,
        status: CaseStatus::Pass,
        phase: "check".to_owned(),
        fingerprint: None,
        reason: None,
        refusal: None,
        refusal_feature: None,
        timing_ms: 1,
    };
    // Out-of-order case 1 stays buffered until case 0 completes.
    assert!(buf.record_case(1, vec![v1_wasm, v1_clif]).is_empty());
    assert_eq!(buf.buffered_case_count(), 1);
    assert!(buf.take_summaries().is_empty());

    let v0_clif = CaseVerdict {
        case_id: "corpus/a.fab".to_owned(),
        target: "clif-jit".to_owned(),
        tier: Tier::Check,
        status: CaseStatus::Pass,
        phase: "check".to_owned(),
        fingerprint: None,
        reason: None,
        refusal: None,
        refusal_feature: None,
        timing_ms: 2,
    };
    let v0_wasm = CaseVerdict {
        case_id: "corpus/a.fab".to_owned(),
        target: "wasm".to_owned(),
        tier: Tier::Check,
        status: CaseStatus::Pass,
        phase: "emit".to_owned(),
        fingerprint: None,
        reason: None,
        refusal: None,
        refusal_feature: None,
        timing_ms: 3,
    };
    let flushed = buf.record_case(0, vec![v0_wasm, v0_clif]);
    assert_eq!(flushed.len(), 4);
    assert_eq!(buf.buffered_case_count(), 0);
    let summaries = buf.take_summaries();
    assert_eq!(summaries.len(), 2);

    let out_dir = tempfile::tempdir().unwrap();
    let mut combined = Vec::new();
    let mut sink = JsonlOutputSink::new(&mut combined, Some(out_dir.path()), &targets).unwrap();
    sink.write_all(&flushed, &summaries).unwrap();

    let combined_rows: Vec<serde_json::Value> = String::from_utf8(combined)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(combined_rows.len(), 6);
    assert_eq!(combined_rows[0]["case"], "corpus/a.fab");
    assert_eq!(combined_rows[0]["target"], "clif-jit");
    assert_eq!(combined_rows[1]["case"], "corpus/a.fab");
    assert_eq!(combined_rows[1]["target"], "wasm");
    assert_eq!(combined_rows[2]["case"], "corpus/b.fab");
    assert_eq!(combined_rows[2]["target"], "clif-jit");
    assert_eq!(combined_rows[3]["case"], "corpus/b.fab");
    assert_eq!(combined_rows[3]["target"], "wasm");
    assert_eq!(combined_rows[3]["refusal_feature"], "unavailable");
    assert_eq!(combined_rows[4]["type"], "summary");
    assert_eq!(combined_rows[5]["type"], "summary");

    for target in &targets {
        let leg = std::fs::read_to_string(out_dir.path().join(format!("{target}.jsonl"))).unwrap();
        let leg_rows: Vec<serde_json::Value> = leg
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let expected: Vec<serde_json::Value> = combined_rows
            .iter()
            .filter(|r| r["target"] == target.as_str())
            .cloned()
            .collect();
        assert_eq!(leg_rows, expected);
        assert_eq!(leg_rows.last().unwrap()["type"], "summary");
        assert_eq!(leg_rows[0]["tier"], "check");
    }
}

#[test]
fn dead_worker_eviction_reroutes_and_discovery_pending_holds_unavailable() {
    let cases = vec![manifest_case(0, &["mir"]), manifest_case(1, &["mir"])];
    let cfg = SchedulerConfig::default_for(Tier::Check, vec!["mir".to_owned()], 2);
    let mut sched = MeshScheduler::new(cases, cfg);
    sched.on_worker_registered(reg_compile("c1", 1));
    sched.on_worker_registered(reg_compile("c2", 1));
    sched.mark_worker_discovery_complete();

    let now = Instant::now();
    let actions = sched.poll_actions(now);
    assert_eq!(actions.len(), 2);
    let (dead_req, dead_wid) = match &actions[0] {
        SchedulerAction::DispatchCompile {
            req_id, worker_id, ..
        } => (*req_id, worker_id.clone()),
        _ => panic!("expected compile dispatch"),
    };
    assert_eq!(
        sched.inflight_worker_id(dead_req).as_deref(),
        Some(dead_wid.as_str())
    );
    // Simulate `no_route` eviction: remove dead worker and requeue its job onto healthy peer.
    sched.on_worker_disconnected(&dead_wid);
    assert!(sched.inflight_worker_id(dead_req).is_none());
    let survivor_wid = if dead_wid == "c1" { "c2" } else { "c1" };
    let (surv_req, surv_payload) = match &actions[1] {
        SchedulerAction::DispatchCompile {
            req_id, request, ..
        } => (*req_id, request.clone()),
        _ => panic!("expected survivor dispatch"),
    };
    sched.on_compile_complete(surv_req, compile_resp(&surv_payload, &["mir"], vec![]));

    let rerouted = sched.poll_actions(now);
    assert_eq!(rerouted.len(), 1);
    let SchedulerAction::DispatchCompile {
        req_id: retry_req,
        worker_id: retry_wid,
        ..
    } = &rerouted[0]
    else {
        panic!("expected rerouted compile");
    };
    assert_eq!(retry_wid, survivor_wid);

    // Simulate last compile worker crash while respawn is pending: jobs must NOT fail.
    sched.set_discovery_pending();
    sched.on_worker_disconnected(survivor_wid);
    assert!(!sched.is_done());
    assert!(sched.drain_verdicts().is_empty());
    assert!(sched.inflight_worker_id(*retry_req).is_none());

    // Once respawned worker registers, the held job completes cleanly.
    sched.on_worker_registered(reg_compile("c2-r1", 1));
    sched.mark_worker_discovery_complete();
    let resumed = sched.poll_actions(now);
    assert_eq!(resumed.len(), 1);
    let SchedulerAction::DispatchCompile {
        req_id: final_req,
        worker_id: final_wid,
        request: final_payload,
        ..
    } = &resumed[0]
    else {
        panic!("expected resumed compile");
    };
    assert_eq!(final_wid, "c2-r1");
    sched.on_compile_complete(*final_req, compile_resp(final_payload, &["mir"], vec![]));
    let verdicts = sched.drain_verdicts();
    assert_eq!(verdicts.len(), 2);
    assert!(verdicts.iter().all(|v| v.status == CaseStatus::Pass));
    assert!(sched.is_done());
}
