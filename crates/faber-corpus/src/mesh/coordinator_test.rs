//! Integration and CLI-validation tests for the FCH1 mesh-reactor coordinator loop.

use crate::manifest::{
    BehaviorDiagnostic, BehaviorStatus, ExitExpectation, ManifestCase, ResolvedOutcome,
    TargetContract,
};
use crate::mesh::coordinator::{
    CoordEndpointInfo, CoordinatorConfig, RequiredSource, finish_source_status, run_coordinator,
    should_fail_source_loss,
};
use crate::mesh::coordinator_cli::{
    DEFAULT_MESH_TARGETS, build_tls_options, exit_code_for_summaries, expand_targets,
    parse_ws_headers, validate_mesh_args,
};
use crate::mesh::coordinator_spawn::{
    ExternalWorkerPaths, LocalSpawnConfig, WorkerLaunchKind, plan_local_workers, respawn_spec,
};
use crate::mesh::protocol::{
    ArtifactContent, ArtifactFile, COORD_REGISTER_ROUTE, CompileCaseRequest, CompileCaseResponse,
    PROTOCOL_VERSION, PreJudgedOutcome, RegisterAck, RegisterRequest, TargetArtifactSet,
    TargetCapability, TargetJobRequest, TargetJobResponse, Tier, WorkerKind, compile_worker_route,
};
use crate::mesh::target_worker::{
    TargetChecker, WorkerConnectConfig, ok_response, run_target_worker,
};
use clap::Parser;
use faber_cli_core::cli::{Cli, CorpusCommand};
use faber_leaf::mesh::MeshReadinessFilter;
use faber_leaf::mixed_wait::MixedWaitOwner;
use faber_leaf::readiness::{RearmStatus, WaitStatus};
use faber_leaf::{Arg, Reply};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

#[test]
fn unexpected_mesh_and_pool_source_loss_is_reported_only_while_required() {
    for status in [RearmStatus::Closed, RearmStatus::Rejected] {
        assert_eq!(
            finish_source_status(status, RequiredSource::CoordinatorMesh, true),
            Err("coordinator mesh source closed while work remained".to_owned())
        );
        assert_eq!(
            finish_source_status(status, RequiredSource::WorkerPool, true),
            Err("local worker pool source closed while work remained".to_owned())
        );
        assert_eq!(
            finish_source_status(status, RequiredSource::CoordinatorMesh, false),
            Ok(true)
        );
        assert_eq!(
            finish_source_status(status, RequiredSource::WorkerPool, false),
            Ok(true)
        );
    }
    assert_eq!(
        finish_source_status(RearmStatus::Armed, RequiredSource::CoordinatorMesh, true),
        Ok(false)
    );
    assert!(should_fail_source_loss(true, false, false));
    assert!(!should_fail_source_loss(true, true, false));
    assert!(!should_fail_source_loss(true, false, true));
    assert!(!should_fail_source_loss(false, false, false));
}

#[test]
#[cfg(unix)]
fn bound_mesh_stop_and_pool_reset_reach_the_source_loss_handler() {
    const CHILD_ENV: &str = "FABER_COORDINATOR_SOURCE_LOSS_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let test_name = std::thread::current()
            .name()
            .expect("named Rust test thread")
            .to_owned();
        let status = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", test_name.as_str()])
            .env(CHILD_ENV, "1")
            .status()
            .expect("run isolated source-loss test child");
        assert!(
            status.success(),
            "isolated source-loss test failed: {status}"
        );
        return;
    }

    let mut owner = MixedWaitOwner::new();
    let tmp = tempfile::Builder::new()
        .prefix("faber-coord-close-")
        .tempdir_in("/tmp")
        .expect("temp mesh socket directory");
    let mesh_handle = match faber_leaf::serve(
        "mesh:start_node",
        &[
            Arg::Int(4_100),
            Arg::Str(format!("unix://{}/coord.sock", tmp.path().display())),
            Arg::Strs(Vec::new()),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(false),
        ],
    )
    .expect("mesh:start_node present")
    .expect("mesh:start_node succeeds")
    {
        Reply::Int(handle) => handle,
        other => panic!("expected mesh handle, got {other:?}"),
    };
    let mesh_source = owner
        .register_mesh(mesh_handle, MeshReadinessFilter::General, 8)
        .expect("bind coordinator mesh source");
    assert_eq!(
        faber_leaf::serve("mesh:stop_node", &[Arg::Int(mesh_handle)])
            .expect("mesh:stop_node present")
            .expect("stop node succeeds"),
        Reply::Bool(true)
    );
    let mesh_status = drain_closed_bound_source(&mut owner, mesh_source);
    assert_eq!(
        finish_source_status(mesh_status, RequiredSource::CoordinatorMesh, true),
        Err("coordinator mesh source closed while work remained".to_owned())
    );

    let pool_source = owner
        .register_process_pool(8)
        .expect("bind isolated test process pool generation");
    assert_eq!(
        faber_leaf::serve("processus:pool_shutdown", &[Arg::Bool(true)])
            .expect("pool shutdown present")
            .expect("pool shutdown succeeds"),
        Reply::Unit
    );
    let pool_status = drain_closed_bound_source(&mut owner, pool_source);
    assert_eq!(
        finish_source_status(pool_status, RequiredSource::WorkerPool, true),
        Err("local worker pool source closed while work remained".to_owned())
    );
    drop(owner.shutdown());
}

fn drain_closed_bound_source(
    owner: &mut MixedWaitOwner,
    source: faber_leaf::readiness::SourceId,
) -> RearmStatus {
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut ready = Vec::new();
    loop {
        match owner
            .wait_into(Some(deadline), 4, &mut ready)
            .expect("wait on bound source")
        {
            faber_leaf::readiness::WaitStatus::Ready(_) => {
                assert!(
                    ready.iter().any(|item| item.source == source),
                    "closed source became ready"
                );
                let events = owner
                    .drain_source(source)
                    .expect("drain closed source attachment");
                owner.record_drained(source, events.len());
                return owner
                    .finish_source_turn(source)
                    .expect("finish closed source turn");
            }
            faber_leaf::readiness::WaitStatus::TimedOut => panic!("closed source did not wake"),
            faber_leaf::readiness::WaitStatus::Closed => panic!("owner closed before source wake"),
        }
    }
}

struct SharedBuf(Arc<Mutex<Vec<u8>>>);

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut g = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct BrokenPipeWriter;

impl Write for BrokenPipeWriter {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "pipe closed"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn contract(target: &str, reject_tokens: &[&str]) -> TargetContract {
    TargetContract {
        target: target.to_owned(),
        outcome: if reject_tokens.is_empty() {
            ResolvedOutcome::Pass
        } else {
            ResolvedOutcome::Rejects
        },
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
        reject_tokens: reject_tokens.iter().map(|s| (*s).to_owned()).collect(),
        run_timeout: Duration::from_secs(5),
        setup_timeout: Duration::from_secs(5),
    }
}

fn make_case(index: usize, id: &str, input: &str, contracts: Vec<TargetContract>) -> ManifestCase {
    let mut targets = BTreeMap::new();
    for c in contracts {
        targets.insert(c.target.clone(), c);
    }
    ManifestCase {
        index,
        id: id.to_owned(),
        fingerprint: Some(format!("fp-{id}")),
        category: None,
        domain: None,
        input: PathBuf::from(input),
        working_dir: PathBuf::from("."),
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
        targets,
    }
}

struct MockRustChecker {
    seen_file_counts: Arc<Mutex<BTreeMap<String, usize>>>,
}

impl TargetChecker for MockRustChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        vec![TargetCapability {
            target: "rust".to_owned(),
            tiers: vec![Tier::Check],
            toolchain_id: "mock-rustc".to_owned(),
            max_payload_bytes: 1024 * 1024,
        }]
    }

    fn check(&self, req: &TargetJobRequest) -> TargetJobResponse {
        self.seen_file_counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(req.case_id.clone(), req.files.len());
        // Delay first case so replies arrive out of manifest order and test ordered buffering.
        if req.case_id == "case-0" {
            thread::sleep(Duration::from_millis(80));
        }
        ok_response(&req.job_id, "check", 1)
    }
}

fn run_mock_compile_worker(
    coord_addr: &str,
    coord_node_id: u16,
    cancel: Arc<AtomicBool>,
) -> Result<(), String> {
    let tmp = tempfile::TempDir::new().map_err(|e| e.to_string())?;
    let listen = format!("unix://{}/cw.sock", tmp.path().display());
    let route = compile_worker_route("compile-mock");
    let handle = match faber_leaf::serve(
        "mesh:start_node",
        &[
            Arg::Int(201),
            Arg::Str(listen),
            Arg::Strs(vec![route.clone()]),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(false),
        ],
    )
    .ok_or("missing mesh:start_node")?
    .map_err(|e| e.to_string())?
    {
        Reply::Int(h) => h,
        _ => return Err("unexpected handle".to_owned()),
    };
    faber_leaf::serve(
        "mesh:add_link",
        &[
            Arg::Int(handle),
            Arg::Int(i64::from(coord_node_id)),
            Arg::Str(coord_addr.to_owned()),
            Arg::Nil,
            Arg::Nil,
        ],
    )
    .ok_or("missing mesh:add_link")?
    .map_err(|e| e.to_string())?;

    let mut owner = MixedWaitOwner::new();
    let mesh_src = owner.register_mesh(handle, MeshReadinessFilter::General, 32)?;
    let mut registered = false;
    let mut ack_pending = false;
    let mut ready = Vec::with_capacity(2);
    let dl = Instant::now() + Duration::from_secs(10);

    while !cancel.load(Ordering::Acquire) && Instant::now() < dl {
        if !registered && !ack_pending && is_route_ready(handle, COORD_REGISTER_ROUTE) {
            let reg = RegisterRequest {
                protocol_version: PROTOCOL_VERSION,
                worker_id: "compile-mock".to_owned(),
                node_id: "201".to_owned(),
                route: route.clone(),
                kind: WorkerKind::Compile,
                slots: 4,
                max_inflight_bytes: 1024 * 1024,
                capabilities: Vec::new(),
            };
            let arg = reg.encode_arg().map_err(|e| e.to_string())?;
            faber_leaf::serve(
                "mesh:call_async",
                &[
                    Arg::Int(handle),
                    Arg::Int(1),
                    Arg::Str(COORD_REGISTER_ROUTE.to_owned()),
                    arg,
                ],
            )
            .ok_or("missing call_async")?
            .map_err(|e| e.to_string())?;
            ack_pending = true;
        }
        match owner.wait_into(
            Some(Instant::now() + Duration::from_millis(15)),
            4,
            &mut ready,
        ) {
            Ok(WaitStatus::Ready(_)) => {
                if let Some(Ok(Reply::List(evs))) = faber_leaf::serve(
                    "mesh:next_events",
                    &[
                        Arg::Int(handle),
                        Arg::Int(0),
                        Arg::Int(32),
                        Arg::Bool(false),
                    ],
                ) {
                    let count = evs.len();
                    for ev in evs {
                        let Reply::Map(rows) = ev else { continue };
                        let kind = rows.iter().find_map(|(k, v)| match v {
                            Reply::Str(s) if k == "kind" => Some(s.as_str()),
                            _ => None,
                        });
                        match kind {
                            Some("reply") => {
                                if let Some((_, data)) = rows.iter().find(|(k, _)| k == "data") {
                                    let ack = RegisterAck::decode_reply(data)
                                        .map_err(|e| e.to_string())?;
                                    if !ack.accepted {
                                        return Err("register rejected".to_owned());
                                    }
                                    registered = true;
                                    ack_pending = false;
                                }
                            }
                            Some("request") => {
                                let in_id = rows.iter().find_map(|(k, v)| match v {
                                    Reply::Int(n) if k == "in_id" => Some(*n),
                                    _ => None,
                                });
                                let payload =
                                    rows.iter().find(|(k, _)| k == "payload").map(|(_, v)| v);
                                if let (Some(in_id), Some(p)) = (in_id, payload) {
                                    let req = CompileCaseRequest::decode_reply(p)
                                        .map_err(|e| e.to_string())?;
                                    let resp = build_mock_compile_response(&req);
                                    let arg = resp.encode_arg().map_err(|e| e.to_string())?;
                                    drop(faber_leaf::serve(
                                        "mesh:reply",
                                        &[Arg::Int(handle), Arg::Int(in_id), arg],
                                    ));
                                }
                            }
                            _ => {}
                        }
                    }
                    owner.record_drained(mesh_src, count);
                    if matches!(owner.finish_source_turn(mesh_src), Ok(RearmStatus::Closed)) {
                        break;
                    }
                }
            }
            Ok(WaitStatus::TimedOut) => {}
            Ok(WaitStatus::Closed) => break,
            Err(e) => return Err(e),
        }
    }
    drop(owner.shutdown());
    drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(handle)]));
    Ok(())
}

fn build_mock_compile_response(req: &CompileCaseRequest) -> CompileCaseResponse {
    let mut artifacts = Vec::new();
    let mut outcomes = Vec::new();
    for t in &req.targets {
        match (req.case_id.as_str(), t.as_str()) {
            ("case-reject", "mir") => outcomes.push(PreJudgedOutcome {
                target: t.clone(),
                ok: false,
                phase: "analyze".to_owned(),
                refusal_class: None,
                refusal_feature: None,
                diagnostics: "error[E0297]: invalid binding".to_owned(),
                timing_ms: 1,
            }),
            ("case-reject", "rust") => outcomes.push(PreJudgedOutcome {
                target: t.clone(),
                ok: false,
                phase: "analyze".to_owned(),
                refusal_class: None,
                refusal_feature: None,
                diagnostics: "error[E0297]: invalid binding".to_owned(),
                timing_ms: 1,
            }),
            (_, "mir") => outcomes.push(PreJudgedOutcome {
                target: t.clone(),
                ok: true,
                phase: "check".to_owned(),
                refusal_class: None,
                refusal_feature: None,
                diagnostics: String::new(),
                timing_ms: 1,
            }),
            ("case-multi", "rust") => artifacts.push(TargetArtifactSet {
                target: t.clone(),
                entry: "main.rs".to_owned(),
                files: vec![
                    ArtifactFile {
                        path: "main.rs".to_owned(),
                        content: ArtifactContent::Text("mod helper; fn main() {}".to_owned()),
                    },
                    ArtifactFile {
                        path: "helper.rs".to_owned(),
                        content: ArtifactContent::Text("pub fn h() {}".to_owned()),
                    },
                ],
            }),
            (_, "rust") => artifacts.push(TargetArtifactSet {
                target: t.clone(),
                entry: "main.rs".to_owned(),
                files: vec![ArtifactFile {
                    path: "main.rs".to_owned(),
                    content: ArtifactContent::Text("fn main() {}".to_owned()),
                }],
            }),
            (_, "cuda") => artifacts.push(TargetArtifactSet {
                target: t.clone(),
                entry: "k.ptx".to_owned(),
                files: vec![ArtifactFile {
                    path: "k.ptx".to_owned(),
                    content: ArtifactContent::Text(".version 8.0".to_owned()),
                }],
            }),
            _ => outcomes.push(PreJudgedOutcome {
                target: t.clone(),
                ok: true,
                phase: "check".to_owned(),
                refusal_class: None,
                refusal_feature: None,
                diagnostics: String::new(),
                timing_ms: 1,
            }),
        }
    }
    CompileCaseResponse {
        job_id: req.job_id.clone(),
        case_id: req.case_id.clone(),
        artifacts,
        outcomes,
        frontend_analyses: 1,
        shared_mir_lowerings: 1,
        cache_hit: false,
        timing_ms: 2,
    }
}

fn is_route_ready(handle: i64, route: &str) -> bool {
    let Some(Ok(Reply::Map(m))) = faber_leaf::serve("mesh:routes", &[Arg::Int(handle)]) else {
        return false;
    };
    matches!(
        m.iter().find(|(k, _)| k == "routes").map(|(_, v)| v),
        Some(Reply::List(rs)) if rs.iter().any(|r| {
            matches!(r, Reply::Map(row) if row.iter().any(|(k, v)| k == "route" && matches!(v, Reply::Str(s) if s == route)))
        })
    )
}

#[test]
fn coordinator_e2e_loopback_orders_jsonl_splits_legs_and_shuts_down_cleanly() {
    let targets = vec!["mir".to_owned(), "rust".to_owned(), "cuda".to_owned()];
    let cases = vec![
        make_case(
            0,
            "case-0",
            "/fake/case-0.fab",
            vec![
                contract("mir", &[]),
                contract("rust", &[]),
                contract("cuda", &[]),
            ],
        ),
        make_case(
            1,
            "case-multi",
            "/fake/pkg/main.fab",
            vec![
                contract("mir", &[]),
                contract("rust", &[]),
                contract("cuda", &[]),
            ],
        ),
        make_case(
            2,
            "case-reject",
            "/fake/reject.fab",
            vec![
                contract("mir", &["E0297"]),
                contract("rust", &["E0297"]),
                contract("cuda", &["E0297"]),
            ],
        ),
    ];

    let out_dir = tempfile::TempDir::new().expect("temp out_dir");
    let (ready_tx, ready_rx) = mpsc::channel::<CoordEndpointInfo>();
    let cancel_workers = Arc::new(AtomicBool::new(false));
    let seen_files = Arc::new(Mutex::new(BTreeMap::new()));

    let mut cfg = CoordinatorConfig::new(Tier::Check, targets, 2);
    cfg.wait_workers = Duration::from_millis(600);
    cfg.out_dir = Some(out_dir.path().to_path_buf());
    cfg.on_ready = Some(ready_tx);

    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer = SharedBuf(Arc::clone(&out_buf));

    let cw_cancel = Arc::clone(&cancel_workers);
    let tw_cancel = Arc::clone(&cancel_workers);
    let seen_clone = Arc::clone(&seen_files);
    let spawner = thread::spawn(move || {
        let info = ready_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("coord ready");
        let cw_addr = info.coord_addr.clone();
        let cw_nid = info.coord_node_id;
        let h_cw = thread::spawn(move || run_mock_compile_worker(&cw_addr, cw_nid, cw_cancel));

        let tmp = tempfile::TempDir::new().expect("tw sock dir");
        let tw_cfg = WorkerConnectConfig {
            worker_id: "rust-mock".to_owned(),
            node_id: 202,
            coord_node_id: info.coord_node_id,
            coord_endpoint: info.coord_addr,
            listen_endpoint: format!("unix://{}/tw.sock", tmp.path().display()),
            slots: 2,
            max_inflight_bytes: 1024 * 1024,
            tls: None,
            ws_headers: BTreeMap::new(),
            max_reconnect_attempts: 3,
        };
        let checker = Box::new(MockRustChecker {
            seen_file_counts: seen_clone,
        });
        let h_tw = thread::spawn(move || run_target_worker(tw_cfg, vec![checker], tw_cancel));
        (h_cw, h_tw)
    });

    let res = run_coordinator(cases, cfg, writer, None).expect("coordinator ok");
    cancel_workers.store(true, Ordering::Release);
    let (h_cw, h_tw) = spawner.join().expect("spawner join");
    h_cw.join().expect("cw join").expect("cw ok");
    let tw_stats = h_tw.join().expect("tw join").expect("tw ok");

    assert_eq!(res.leaked_registrations, 0);
    assert!(!res.broken_pipe);
    assert!(res.workers_registered >= 2);
    assert_eq!(res.summaries.len(), 3, "one summary per target");
    assert_eq!(exit_code_for_summaries(&res.summaries), 0);
    let mut failing = res.summaries.clone();
    failing[0].failed = 1;
    assert_eq!(
        exit_code_for_summaries(&failing),
        faber_cli_core::exit_status::FAILURE
    );
    assert_eq!(tw_stats.advertised_targets, vec!["rust"]);
    assert_eq!(
        seen_files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get("case-multi"),
        Some(&2),
        "multi-file package must preserve all files"
    );

    let text = String::from_utf8(out_buf.lock().unwrap().clone()).expect("utf8 jsonl");
    let rows: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid json row"))
        .collect();
    let case_rows: Vec<&Value> = rows.iter().filter(|r| r["type"] == "case").collect();
    assert_eq!(case_rows.len(), 9, "3 cases x 3 targets");

    // Verify strict manifest order: case-0, case-multi, case-reject (even though case-0 slept 80ms).
    let order: Vec<&str> = case_rows
        .iter()
        .map(|r| r["case"].as_str().unwrap())
        .collect();
    assert_eq!(
        order,
        vec![
            "case-0",
            "case-0",
            "case-0",
            "case-multi",
            "case-multi",
            "case-multi",
            "case-reject",
            "case-reject",
            "case-reject",
        ]
    );
    for r in &case_rows {
        assert_eq!(r["tier"], "check");
        assert_eq!(r["mode"], "mesh");
    }

    let find = |c: &str, t: &str| {
        case_rows
            .iter()
            .find(|r| r["case"] == c && r["target"] == t)
            .expect("row present")
    };
    assert_eq!(find("case-0", "mir")["status"], "pass");
    assert_eq!(find("case-0", "rust")["status"], "pass");
    assert_eq!(find("case-0", "cuda")["status"], "refused");
    assert_eq!(find("case-0", "cuda")["refusal"], "never");
    assert_eq!(find("case-0", "cuda")["refusal_feature"], "unavailable");
    assert_eq!(find("case-reject", "mir")["status"], "refused");
    assert_eq!(find("case-reject", "mir")["refusal"], "designed");

    // Verify --out-dir leg files exist and contain case + summary rows.
    for target in ["mir", "rust", "cuda"] {
        let leg_path = out_dir.path().join(format!("{target}.jsonl"));
        let leg_text = std::fs::read_to_string(&leg_path).expect("leg file readable");
        let leg_rows: Vec<Value> = leg_text
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid leg json"))
            .collect();
        assert_eq!(leg_rows.iter().filter(|r| r["type"] == "case").count(), 3);
        assert_eq!(
            leg_rows.iter().filter(|r| r["type"] == "summary").count(),
            1
        );
    }
}

#[test]
fn coordinator_handles_broken_pipe_cleanly() {
    let cases = vec![make_case(
        0,
        "c0",
        "/fake/c0.fab",
        vec![contract("mir", &[])],
    )];
    let mut cfg = CoordinatorConfig::new(Tier::Check, vec!["mir".to_owned()], 1);
    cfg.wait_workers = Duration::from_millis(20);
    let res = run_coordinator(cases, cfg, BrokenPipeWriter, None).expect("no crash on EPIPE");
    assert!(res.broken_pipe);
    assert_eq!(res.leaked_registrations, 0);
}

#[test]
fn cli_mesh_flags_and_worker_subcommand_validate() {
    let parsed = Cli::try_parse_from([
        "faber",
        "corpus",
        "corpus/reference",
        "--mesh",
        "--targets",
        "mir,rust",
        "--cache-dir",
        "/tmp/cache",
        "--tier",
        "check",
        "--mesh-workers",
        "2",
        "--wait-workers-ms",
        "500",
        "--no-local-workers",
        "--listen",
        "tcp://127.0.0.1:0",
        "--ws-header",
        "X-Auth=secret",
        "--out-dir",
        "/tmp/out",
    ])
    .expect("mesh flags parse");
    let Some(faber_cli_core::cli::Command::Corpus(corpus)) = parsed.command else {
        panic!("expected corpus command");
    };
    assert!(validate_mesh_args(corpus.run_args()).is_ok());

    let conflict =
        Cli::try_parse_from(["faber", "corpus", "corpus/reference", "--mesh", "--unified"])
            .expect("clap parses both so validate_mesh_args rejects");
    let Some(faber_cli_core::cli::Command::Corpus(corpus)) = conflict.command else {
        panic!("expected corpus command");
    };
    assert!(validate_mesh_args(corpus.run_args()).is_err());

    assert!(
        Cli::try_parse_from(["faber", "corpus", "--mesh-workers", "2"]).is_err(),
        "--mesh-workers requires --mesh"
    );

    let worker = Cli::try_parse_from([
        "faber",
        "corpus",
        "worker",
        "--connect",
        "unix:///tmp/c.sock",
        "--targets",
        "rust,swift",
        "--slots",
        "2",
        "--tier",
        "check",
        "--ws-header",
        "Authorization=Bearer tok",
    ])
    .expect("corpus worker parses");
    let Some(faber_cli_core::cli::Command::Corpus(corpus)) = worker.command else {
        panic!("expected corpus command");
    };
    let Some(CorpusCommand::Worker(w)) = corpus.command else {
        panic!("expected worker subcommand");
    };
    assert_eq!(w.connect, "unix:///tmp/c.sock");
    assert_eq!(w.targets, vec!["rust", "swift"]);
    assert_eq!(w.slots, 2);
}

#[test]
fn expand_targets_and_option_helpers_work() {
    assert_eq!(expand_targets(&[]).len(), DEFAULT_MESH_TARGETS.len());
    assert_eq!(
        expand_targets(&["all".to_owned(), "rust".to_owned()]).len(),
        DEFAULT_MESH_TARGETS.len()
    );
    assert_eq!(
        expand_targets(&["rust".to_owned(), "mir".to_owned(), "rust".to_owned()]),
        vec!["rust", "mir"]
    );
    let headers = parse_ws_headers(&["X-A=1".to_owned(), "X-B=2=3".to_owned()]).expect("headers");
    assert_eq!(headers.get("X-A").map(String::as_str), Some("1"));
    assert_eq!(headers.get("X-B").map(String::as_str), Some("2=3"));
    assert!(parse_ws_headers(&["no-equals".to_owned()]).is_err());
    assert!(parse_ws_headers(&["=val".to_owned()]).is_err());

    assert!(
        build_tls_options(None, None, None, None, &[])
            .expect("none")
            .is_none()
    );
    assert!(build_tls_options(None, Some(Path::new("c.pem")), None, None, &[]).is_err());
    assert!(
        build_tls_options(
            Some(Path::new("ca.pem")),
            Some(Path::new("c.pem")),
            Some(Path::new("k.pem")),
            Some("coord.local"),
            &["abc".to_owned()],
        )
        .expect("tls ok")
        .is_some()
    );
}

#[test]
fn plan_and_respawn_local_workers_assigns_unique_ids() {
    let cfg = LocalSpawnConfig {
        targets: vec![
            "rust".to_owned(),
            "swift".to_owned(),
            "llvm".to_owned(),
            "haskell".to_owned(),
            "sexp".to_owned(),
        ],
        tier: Tier::Check,
        compile_workers: 2,
        library_home: None,
        cache_dir: None,
        external: ExternalWorkerPaths::default(),
    };
    let (specs, next_id) =
        plan_local_workers(&cfg, "unix:///tmp/coord.sock", 65_000).expect("plan ok");
    assert_eq!(
        specs.len(),
        6,
        "2 compile + rust + apple + gpu-ir + extended"
    );
    assert_eq!(
        specs
            .iter()
            .filter(|s| s.kind == WorkerLaunchKind::Compile)
            .count(),
        2
    );
    assert!(next_id > specs.last().unwrap().node_id);

    let respawned = respawn_spec(&specs[0], next_id, 1);
    assert_ne!(respawned.worker_id, specs[0].worker_id);
    assert_eq!(respawned.node_id, next_id);
    assert!(respawned.argv.contains(&respawned.worker_id));
    assert!(respawned.argv.contains(&next_id.to_string()));
}

#[test]
fn local_bridge_node_id_satisfies_dialer_tie_breaker() {
    use crate::mesh::coordinator::{COORD_NODE_ID, LOCAL_BRIDGE_NODE_ID};
    assert!(
        LOCAL_BRIDGE_NODE_ID > COORD_NODE_ID,
        "bridge ({LOCAL_BRIDGE_NODE_ID}) must exceed coordinator ({COORD_NODE_ID}) for dialer < listener"
    );
    let tmp = tempfile::TempDir::new().expect("temp sock dir");
    let coord_ep = format!("unix://{}/coord.sock", tmp.path().display());
    let bridge_ep = format!("unix://{}/bridge.sock", tmp.path().display());
    let start = |id: u16, ep: &str, routes: Vec<String>| -> i64 {
        match faber_leaf::serve(
            "mesh:start_node",
            &[
                Arg::Int(i64::from(id)),
                Arg::Str(ep.to_owned()),
                Arg::Strs(routes),
                Arg::Nil,
                Arg::Nil,
                Arg::Bool(true),
                Arg::Nil,
            ],
        )
        .expect("mesh:start_node present")
        .expect("mesh:start_node ok")
        {
            Reply::Int(h) => h,
            _ => panic!("unexpected mesh:start_node reply"),
        }
    };
    let coord_h = start(
        COORD_NODE_ID,
        &coord_ep,
        vec![COORD_REGISTER_ROUTE.to_owned()],
    );
    let bridge_h = start(LOCAL_BRIDGE_NODE_ID, &bridge_ep, Vec::new());
    let link_res = faber_leaf::serve(
        "mesh:add_link",
        &[
            Arg::Int(coord_h),
            Arg::Int(i64::from(LOCAL_BRIDGE_NODE_ID)),
            Arg::Str(bridge_ep.clone()),
            Arg::Nil,
            Arg::Nil,
        ],
    )
    .expect("mesh:add_link present");
    assert!(
        link_res.is_ok(),
        "coord -> bridge link must succeed: {link_res:?}"
    );
    let dl = Instant::now() + Duration::from_secs(3);
    let mut connected = false;
    while Instant::now() < dl {
        if is_route_ready(bridge_h, COORD_REGISTER_ROUTE) {
            connected = true;
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }
    drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(bridge_h)]));
    drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(coord_h)]));
    assert!(
        connected,
        "bridge node {LOCAL_BRIDGE_NODE_ID} must learn coordinator route from {COORD_NODE_ID}"
    );
}

#[test]
fn timed_out_compile_worker_is_evicted_before_retry_and_bridge_node_id_is_capped() {
    use super::{
        COORD_NODE_ID, CallKind, LOCAL_BRIDGE_NODE_ID, ReactorState, SpawnStatus, TrackedProc,
    };
    use crate::mesh::coordinator_spawn::LocalWorkerSpec;
    use crate::mesh::scheduler::{MeshScheduler, SchedulerAction, SchedulerConfig};

    let cases = vec![make_case(
        0,
        "c-timeout",
        "/fake/timeout.fab",
        vec![contract("mir", &[])],
    )];
    let mut sched_cfg = SchedulerConfig::default_for(Tier::Check, vec!["mir".to_owned()], 2);
    sched_cfg.compile_timeout = Duration::from_millis(50);
    sched_cfg.max_retries = 2;
    let mut sched = MeshScheduler::new(cases, sched_cfg);

    for (wid, nid) in [("compile-1", 100u16), ("compile-2", 101u16)] {
        sched.on_worker_registered(RegisterRequest {
            protocol_version: PROTOCOL_VERSION,
            worker_id: wid.to_owned(),
            node_id: nid.to_string(),
            route: compile_worker_route(wid),
            kind: WorkerKind::Compile,
            slots: 1,
            max_inflight_bytes: 1024 * 1024,
            capabilities: Vec::new(),
        });
    }
    sched.mark_worker_discovery_complete();

    let t0 = Instant::now();
    let initial = sched.poll_actions(t0);
    assert_eq!(initial.len(), 1);
    let (req_id, first_wid) = match &initial[0] {
        SchedulerAction::DispatchCompile {
            req_id, worker_id, ..
        } => (*req_id, worker_id.clone()),
        other => panic!("unexpected initial action: {other:?}"),
    };

    let make_proc = |wid: &str, nid: u16| TrackedProc {
        spec: LocalWorkerSpec {
            proc_id: wid.to_owned(),
            worker_id: wid.to_owned(),
            node_id: nid,
            coord_node_id: LOCAL_BRIDGE_NODE_ID,
            argv: vec!["/nonexistent/faber".to_owned()],
            cwd: None,
            kind: WorkerLaunchKind::Compile,
        },
        status: SpawnStatus::Registered,
        respawns_used: 0,
    };
    let mut procs = BTreeMap::new();
    let mut worker_to_proc = BTreeMap::new();
    for (wid, nid) in [("compile-1", 100u16), ("compile-2", 101u16)] {
        worker_to_proc.insert(wid.to_owned(), wid.to_owned());
        procs.insert(wid.to_owned(), make_proc(wid, nid));
    }
    let mut state = ReactorState {
        coord_handle: -1,
        scheduler: sched,
        pending_calls: BTreeMap::from([(req_id, CallKind::Compile)]),
        procs,
        worker_to_proc,
        // Sit right at COORD_NODE_ID so bridge-mode orig.coord_node_id (65_001) would collide without the cap.
        next_worker_node_id: COORD_NODE_ID,
        max_compile_respawns: 3,
        respawns: 0,
        workers_registered: 2,
        discovery_done: true,
        discovery_deadline: t0 + Duration::from_secs(5),
        has_remote_listener: true,
        stop: false,
        broken_pipe: false,
    };

    // Timeout fires: drain_expired -> execute_actions evicts wedged compile worker before poll_actions.
    let t1 = t0 + Duration::from_millis(60);
    let cancels = state.scheduler.drain_expired(t1);
    assert!(matches!(
        cancels.as_slice(),
        [SchedulerAction::CancelCall { req_id: id, worker_id }] if *id == req_id && worker_id == &first_wid
    ));
    state.execute_actions(cancels);
    assert!(!state.pending_calls.contains_key(&req_id));
    assert_eq!(state.procs[&first_wid].status, SpawnStatus::Killing);
    assert_eq!(state.scheduler.telemetry().worker_losses, 1);

    // A duplicate CancelCall on the same Killing worker must be a no-op (no double-evict).
    state.execute_actions(vec![SchedulerAction::CancelCall {
        req_id,
        worker_id: first_wid.clone(),
    }]);
    assert_eq!(state.scheduler.telemetry().worker_losses, 1);

    // Next poll_actions must route the retried job exclusively to the healthy replica (no dead socket, no wasted attempt).
    let retried = state.scheduler.poll_actions(t1);
    assert_eq!(retried.len(), 1);
    match &retried[0] {
        SchedulerAction::DispatchCompile { worker_id, .. } => {
            assert_ne!(
                worker_id, &first_wid,
                "retried job must not land on evicted timed-out compile worker"
            );
        }
        other => panic!("expected DispatchCompile retry, got {other:?}"),
    }
    assert_eq!(state.scheduler.telemetry().retries, 1);
    assert_eq!(state.scheduler.telemetry().exhausted_retries, 0);

    // When the killed bridge-mode worker exits, next_worker_node_id == COORD_NODE_ID must prevent respawn collision.
    state.on_worker_exit(&first_wid, 0, 9);
    assert_eq!(state.procs[&first_wid].status, SpawnStatus::Exited);
    assert_eq!(
        state.respawns, 0,
        "respawn must not allocate COORD_NODE_ID when orig.coord_node_id is LOCAL_BRIDGE_NODE_ID"
    );
}
