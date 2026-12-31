use super::*;
use crate::commands::corpus::FileOracle;
use crate::commands::corpus::fixture::Fixture;
use crate::commands::corpus::manifest::{
    BehaviorDiagnostic, BehaviorStatus, ExitExpectation, ManifestCase, ResolvedOutcome,
    TargetContract,
};
use crate::commands::corpus::mesh::coordinator::{
    CoordEndpointInfo, CoordinatorConfig, run_coordinator,
};
use crate::commands::corpus::mesh::coordinator_spawn::{
    ExternalWorkerPaths, LocalSpawnConfig, WorkerLaunchKind, plan_local_workers,
};
use crate::commands::corpus::mesh::judge::{CaseStatus, judge_target_response};
use crate::commands::corpus::mesh::protocol::{
    ArtifactContent, ArtifactFile, COORD_REGISTER_ROUTE, CompileCaseRequest, CompileCaseResponse,
    PROTOCOL_VERSION, RegisterAck, RegisterRequest, TargetArtifactSet, TargetJobRequest,
    WorkerKind, compile_worker_route,
};
use crate::commands::corpus::mesh::target_worker::{WorkerConnectConfig, run_target_worker};
use crate::commands::corpus::mesh::target_worker_pool::{leaf, map_get, map_int, map_str};
use faber_leaf::{Arg, Reply};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn default_checker() -> RunChecker {
    RunChecker::probe(RunRuntimeConfig::from_repo_root(&repo_root()))
}

fn has_cap(checker: &RunChecker, target: &str) -> bool {
    TargetRunner::capabilities(checker)
        .iter()
        .any(|c| c.target == target && c.tiers == vec![Tier::Run])
}

fn req(
    job_id: &str,
    target: &str,
    entry: &str,
    content: ArtifactContent,
    args: Vec<&str>,
    stdin: Option<&[u8]>,
    timeout_ms: u64,
) -> TargetJobRequest {
    TargetJobRequest {
        job_id: job_id.to_owned(),
        case_id: job_id.to_owned(),
        target: target.to_owned(),
        tier: Tier::Run,
        entry: entry.to_owned(),
        files: vec![ArtifactFile {
            path: entry.to_owned(),
            content,
        }],
        args: args.into_iter().map(str::to_owned).collect(),
        stdin: stdin.map(|b| ArtifactContent::Bytes(b.to_vec())),
        timeout_ms,
    }
}

fn base_contract(target: &str) -> TargetContract {
    TargetContract {
        target: target.to_owned(),
        outcome: ResolvedOutcome::Pass,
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
        run_timeout: Duration::from_secs(15),
        setup_timeout: Duration::from_secs(15),
    }
}

fn minimal_wasm_main_bytes() -> Vec<u8> {
    // Valid Wasm 1.0 module: (module (func (export "main")))
    vec![
        0x00, 0x61, 0x73, 0x6d, // magic
        0x01, 0x00, 0x00, 0x00, // version
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type section: () -> ()
        0x03, 0x02, 0x01, 0x00, // function section: 1 fn of type 0
        0x07, 0x08, 0x01, 0x04, b'm', b'a', b'i', b'n', 0x00, 0x00, // export "main" -> fn 0
        0x0a, 0x04, 0x01, 0x02, 0x00, 0x0b, // code section: empty body
    ]
}

struct SharedBuf(Arc<Mutex<Vec<u8>>>);
impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn run_checker_advertises_run_tier_and_rejects_check_tier() {
    let checker = default_checker();
    let caps = TargetRunner::capabilities(&checker);
    assert!(!caps.is_empty(), "expected at least one host toolchain");
    for cap in &caps {
        assert_eq!(cap.tiers, vec![Tier::Run]);
        assert!(!cap.toolchain_id.is_empty());
    }

    let mut bad = req(
        "wrong-tier",
        &caps[0].target,
        "main.py",
        ArtifactContent::Text("print('no')\n".to_owned()),
        vec![],
        None,
        5_000,
    );
    bad.tier = Tier::Check;
    let resp = TargetRunner::run(&checker, &bad);
    assert!(!resp.ok);
    assert!(resp.diagnostics.contains("unsupported tier"));

    let no_wasm_host = RunChecker::probe(RunRuntimeConfig::default());
    assert!(!has_cap(&no_wasm_host, "wasm"));
}

#[test]
fn runnable_programs_execute_across_available_targets() {
    let checker = default_checker();
    let cases = [
        (
            "python",
            "main.py",
            ArtifactContent::Text("print('hi python')\n".to_owned()),
            b"hi python\n".as_slice(),
        ),
        (
            "ts",
            "main.ts",
            ArtifactContent::Text("const msg: string = 'hi ts';\nconsole.log(msg);\n".to_owned()),
            b"hi ts\n".as_slice(),
        ),
        (
            "c",
            "main.c",
            ArtifactContent::Text(
                "#include <stdio.h>\nint main(void) { puts(\"hi c\"); return 0; }\n".to_owned(),
            ),
            b"hi c\n".as_slice(),
        ),
        (
            "go",
            "main.go",
            ArtifactContent::Text(
                "package main\nimport \"fmt\"\nfunc main() { fmt.Println(\"hi go\") }\n".to_owned(),
            ),
            b"hi go\n".as_slice(),
        ),
        (
            "rust",
            "main.rs",
            ArtifactContent::Text("fn main() { println!(\"hi rust\"); }\n".to_owned()),
            b"hi rust\n".as_slice(),
        ),
        (
            "wasm",
            "main.wasm",
            ArtifactContent::Bytes(minimal_wasm_main_bytes()),
            b"".as_slice(),
        ),
    ];

    for (target, entry, content, expected_stdout) in cases {
        if !has_cap(&checker, target) {
            continue;
        }
        let resp = TargetRunner::run(
            &checker,
            &req(
                &format!("run-{target}"),
                target,
                entry,
                content,
                vec![],
                None,
                30_000,
            ),
        );
        assert!(
            resp.ok,
            "target {target} failed: phase={} diag={} stderr={}",
            resp.phase,
            resp.diagnostics,
            String::from_utf8_lossy(&resp.stderr)
        );
        assert_eq!(resp.phase, "run");
        assert_eq!(resp.exit_code, Some(0));
        assert_eq!(resp.stdout, expected_stdout);

        let mut contract = base_contract(target);
        contract.stdout = Some(Fixture::text(std::str::from_utf8(expected_stdout).unwrap()));
        assert_eq!(
            judge_target_response("run-case", None, &contract, Tier::Run, &resp).status,
            CaseStatus::Pass
        );
    }
}

#[test]
fn nonzero_trap_stdin_args_and_file_oracle_match_judge() {
    let checker = default_checker();
    assert!(has_cap(&checker, "python"), "python3 required for test");

    // Expected nonzero trap with stderr.
    let trap_req = req(
        "trap",
        "python",
        "main.py",
        ArtifactContent::Text("import sys\nsys.stderr.write('boom\\n')\nsys.exit(7)\n".to_owned()),
        vec![],
        None,
        10_000,
    );
    let trap_resp = TargetRunner::run(&checker, &trap_req);
    assert!(!trap_resp.ok);
    assert_eq!(trap_resp.phase, "run");
    assert_eq!(trap_resp.exit_code, Some(7));
    assert_eq!(trap_resp.stderr, b"boom\n");

    let mut exact = base_contract("python");
    exact.exit = ExitExpectation::Exact(7);
    exact.stderr_contains = vec!["boom".to_owned()];
    assert_eq!(
        judge_target_response("trap", None, &exact, Tier::Run, &trap_resp).status,
        CaseStatus::Pass
    );
    let mut nonzero = base_contract("python");
    nonzero.exit = ExitExpectation::NonZero;
    assert_eq!(
        judge_target_response("trap", None, &nonzero, Tier::Run, &trap_resp).status,
        CaseStatus::Pass
    );

    // stdin piping + args forwarding + nested {file:<path>} oracle capture.
    let oracle_bytes = b"payload:\x00\x01\x02\n";
    let script = "\
import sys
data = sys.stdin.buffer.read()
out_path = sys.argv[1]
extra = sys.argv[2]
with open(out_path, 'wb') as f:
    f.write(b'payload:\\x00\\x01\\x02\\n')
sys.stdout.buffer.write(extra.encode() + b'|' + data)
";
    let io_req = req(
        "io",
        "python",
        "main.py",
        ArtifactContent::Text(script.to_owned()),
        vec!["{file:sub/out.bin}", "arg-ok"],
        Some(b"line1\nline2\n"),
        10_000,
    );
    let io_resp = TargetRunner::run(&checker, &io_req);
    assert!(io_resp.ok, "diag={}", io_resp.diagnostics);
    assert_eq!(io_resp.stdout, b"arg-ok|line1\nline2\n");
    assert_eq!(io_resp.files.len(), 1);
    assert_eq!(io_resp.files[0].path, "sub/out.bin");
    assert_eq!(io_resp.files[0].content.as_bytes(), oracle_bytes);

    let mut io_contract = base_contract("python");
    io_contract.stdout = Some(Fixture::text("arg-ok|line1\nline2\n"));
    io_contract.files.push(FileOracle {
        path: PathBuf::from("sub/out.bin"),
        sha256: handroll::sha256_hex(oracle_bytes),
    });
    assert_eq!(
        judge_target_response("io", None, &io_contract, Tier::Run, &io_resp).status,
        CaseStatus::Pass
    );

    let mut bad_contract = io_contract;
    bad_contract.files[0].sha256 = handroll::sha256_hex(b"wrong");
    assert_eq!(
        judge_target_response("io", None, &bad_contract, Tier::Run, &io_resp).status,
        CaseStatus::Fail
    );
}

#[test]
fn timeout_kills_process_group_and_rejects_path_traversal() {
    let checker = default_checker();
    assert!(has_cap(&checker, "python"), "python3 required for test");

    let tmp = tempfile::tempdir().unwrap();
    let pid_file = tmp.path().join("child.pid");
    let script = format!(
        "import subprocess, time\np = subprocess.Popen(['sleep', '30'])\nopen({:?}, 'w').write(str(p.pid))\ntime.sleep(30)\n",
        pid_file.display().to_string()
    );
    let started = Instant::now();
    let resp = TargetRunner::run(
        &checker,
        &req(
            "hang",
            "python",
            "main.py",
            ArtifactContent::Text(script),
            vec![],
            None,
            400,
        ),
    );
    assert!(!resp.ok);
    assert_eq!(resp.phase, "timeout");
    assert!(started.elapsed() < Duration::from_secs(5));

    #[cfg(unix)]
    if let Ok(raw) = std::fs::read_to_string(&pid_file)
        && let Ok(pid) = raw.trim().parse::<libc::pid_t>()
    {
        // Wait briefly for kernel reap after process-group SIGTERM/SIGKILL.
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut alive = true;
        while Instant::now() < deadline {
            // SAFETY: signal 0 only checks process existence.
            let rc = unsafe { libc::kill(pid, 0) };
            if rc != 0 {
                alive = false;
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        assert!(!alive, "grandchild process {pid} survived timeout cancel");
    }

    let escape_file = req(
        "esc-file",
        "python",
        "main.py",
        ArtifactContent::Text("print(1)\n".to_owned()),
        vec!["{file:../escape.txt}"],
        None,
        5_000,
    );
    let esc_resp = TargetRunner::run(&checker, &escape_file);
    assert!(!esc_resp.ok);
    assert!(esc_resp.diagnostics.contains("escapes"));

    let escape_src = req(
        "esc-src",
        "python",
        "../evil.py",
        ArtifactContent::Text("print(1)\n".to_owned()),
        vec![],
        None,
        5_000,
    );
    let esc_src_resp = TargetRunner::run(&checker, &escape_src);
    assert!(!esc_src_resp.ok);
    assert!(esc_src_resp.diagnostics.contains("escapes"));
}

#[test]
fn plan_local_workers_plans_single_run_worker_for_run_tier() {
    let cfg = LocalSpawnConfig {
        targets: vec!["c".into(), "go".into(), "rust".into(), "python".into()],
        tier: Tier::Run,
        compile_workers: 2,
        library_home: None,
        cache_dir: None,
        external: ExternalWorkerPaths::default(),
    };
    let (specs, _) = plan_local_workers(&cfg, "unix:///tmp/coord.sock", 65_000).unwrap();
    let target_specs: Vec<_> = specs
        .iter()
        .filter(|s| matches!(s.kind, WorkerLaunchKind::TargetFamily(_)))
        .collect();
    assert_eq!(target_specs.len(), 1);
    assert_eq!(target_specs[0].worker_id, "run-1");
    assert!(
        target_specs[0]
            .argv
            .windows(2)
            .any(|w| w == ["--tier", "run"])
    );
    assert!(
        target_specs[0]
            .argv
            .windows(2)
            .any(|w| w == ["--targets", "c,go,rust,python"])
    );
}

fn manifest_case(index: usize, id: &str, contract: TargetContract) -> ManifestCase {
    let behavior = BehaviorDiagnostic {
        status: BehaviorStatus::Runnable,
        stdin: contract.stdin.clone(),
        stdout: contract.stdout.clone(),
        stderr: contract.stderr.clone(),
        stdout_contains: contract.stdout_contains.clone(),
        stderr_contains: contract.stderr_contains.clone(),
        exit: contract.exit,
        files: contract.files.clone(),
        args: contract.args.clone(),
        diagnostics: Vec::new(),
        check_only: false,
    };
    let mut targets = BTreeMap::new();
    targets.insert(contract.target.clone(), contract);
    ManifestCase {
        index,
        id: id.to_owned(),
        fingerprint: None,
        category: None,
        domain: None,
        input: PathBuf::from(format!("{id}.fab")),
        working_dir: PathBuf::from("."),
        has_tests: false,
        test_only: false,
        needs_device_only: false,
        bound_target: None,
        package_library_home: None,
        behavior,
        targets,
    }
}

fn run_mock_compile_worker(coord_addr: String, coord_node_id: u16, stop: Arc<AtomicBool>) {
    let dir = tempfile::tempdir().unwrap();
    let listen = format!("unix://{}/mc.sock", dir.path().display());
    let route = compile_worker_route("mc-1");
    let Reply::Int(h) = leaf(
        "mesh:start_node",
        &[
            Arg::Int(11),
            Arg::Str(listen),
            Arg::Strs(vec![route.clone()]),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(false),
        ],
    )
    .unwrap() else {
        panic!("expected node handle");
    };
    leaf(
        "mesh:add_link",
        &[
            Arg::Int(h),
            Arg::Int(i64::from(coord_node_id)),
            Arg::Str(coord_addr),
            Arg::Nil,
            Arg::Nil,
        ],
    )
    .unwrap();
    let reg = RegisterRequest {
        protocol_version: PROTOCOL_VERSION,
        worker_id: "mc-1".to_owned(),
        node_id: "11".to_owned(),
        route,
        kind: WorkerKind::Compile,
        slots: 2,
        max_inflight_bytes: 16 * 1024 * 1024,
        capabilities: Vec::new(),
    };
    let mut registered = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while !stop.load(Ordering::Acquire) && Instant::now() < deadline {
        if !registered
            && let Ok(Reply::Map(rm)) = leaf("mesh:routes", &[Arg::Int(h)])
            && matches!(map_get(&rm, "routes"), Some(Reply::List(rs)) if rs.iter().any(|r| {
                matches!(r, Reply::Map(row) if map_str(row, "route") == Some(COORD_REGISTER_ROUTE))
            }))
        {
            leaf(
                "mesh:call_async",
                &[
                    Arg::Int(h),
                    Arg::Int(1),
                    Arg::Str(COORD_REGISTER_ROUTE.to_owned()),
                    reg.encode_arg().unwrap(),
                ],
            )
            .unwrap();
            registered = true;
        }
        let Ok(Reply::List(evs)) = leaf(
            "mesh:next_events",
            &[Arg::Int(h), Arg::Int(20), Arg::Int(32), Arg::Bool(false)],
        ) else {
            continue;
        };
        for ev in evs {
            let Reply::Map(m) = ev else { continue };
            if map_str(&m, "kind") == Some("request") {
                let in_id = map_int(&m, "in_id").unwrap();
                let req =
                    CompileCaseRequest::decode_reply(map_get(&m, "payload").unwrap()).unwrap();
                let code = match req.case_id.as_str() {
                    "ok-stdin" => "import sys; print('echo:' + sys.stdin.read().strip())\n",
                    "trap-exit" => {
                        "import sys; sys.stderr.write('expected-trap\\n'); sys.exit(9)\n"
                    }
                    _ => "import sys; open(sys.argv[1], 'wb').write(b'oracle-data')\n",
                };
                let resp = CompileCaseResponse {
                    job_id: req.job_id,
                    case_id: req.case_id,
                    artifacts: vec![TargetArtifactSet {
                        target: "python".to_owned(),
                        entry: "main.py".to_owned(),
                        files: vec![ArtifactFile {
                            path: "main.py".to_owned(),
                            content: ArtifactContent::Text(code.to_owned()),
                        }],
                    }],
                    outcomes: Vec::new(),
                    frontend_analyses: 1,
                    shared_mir_lowerings: 0,
                    cache_hit: false,
                    timing_ms: 1,
                };
                leaf(
                    "mesh:reply",
                    &[Arg::Int(h), Arg::Int(in_id), resp.encode_arg().unwrap()],
                )
                .unwrap();
            } else if map_str(&m, "kind") == Some("reply")
                && let Some(data) = map_get(&m, "data")
            {
                let _ack = RegisterAck::decode_reply(data);
            }
        }
    }
    drop(leaf("mesh:stop_node", &[Arg::Int(h)]));
}

#[test]
fn coordinator_dispatches_run_tier_to_run_checker_and_judges_oracles() {
    let checker = default_checker();
    assert!(has_cap(&checker, "python"), "python3 required for test");

    let mut c_ok = base_contract("python");
    c_ok.stdin = Some(Fixture::text("hello-mesh\n"));
    c_ok.stdout = Some(Fixture::text("echo:hello-mesh\n"));

    let mut c_trap = base_contract("python");
    c_trap.exit = ExitExpectation::Exact(9);
    c_trap.stderr_contains = vec!["expected-trap".to_owned()];

    let mut c_file = base_contract("python");
    c_file.args = vec!["{file:data/result.bin}".to_owned()];
    c_file.files.push(FileOracle {
        path: PathBuf::from("data/result.bin"),
        sha256: handroll::sha256_hex(b"oracle-data"),
    });

    let cases = vec![
        manifest_case(0, "ok-stdin", c_ok),
        manifest_case(1, "trap-exit", c_trap),
        manifest_case(2, "file-oracle", c_file),
    ];
    let (ready_tx, ready_rx) = mpsc::channel::<CoordEndpointInfo>();
    let mut cfg = CoordinatorConfig::new(Tier::Run, vec!["python".to_owned()], 1);
    cfg.wait_workers = Duration::from_secs(5);
    cfg.on_ready = Some(ready_tx);

    let out = Arc::new(Mutex::new(Vec::new()));
    let writer = SharedBuf(Arc::clone(&out));
    let coord_cancel = Arc::new(AtomicBool::new(false));
    let coord_handle = thread::spawn({
        let c = Arc::clone(&coord_cancel);
        move || run_coordinator(cases, cfg, writer, Some(c))
    });
    let ep = ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let mc = thread::spawn({
        let (addr, s) = (ep.coord_addr.clone(), Arc::clone(&stop));
        move || run_mock_compile_worker(addr, ep.coord_node_id, s)
    });
    let worker_dir = tempfile::tempdir().unwrap();
    let wcfg = WorkerConnectConfig {
        worker_id: "run-w1".to_owned(),
        node_id: 12,
        coord_node_id: ep.coord_node_id,
        coord_endpoint: ep.coord_addr,
        listen_endpoint: format!("unix://{}/rw.sock", worker_dir.path().display()),
        slots: 2,
        max_inflight_bytes: 16 * 1024 * 1024,
        tls: None,
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 2,
    };
    let wt = thread::spawn({
        let s = Arc::clone(&stop);
        move || run_target_worker(wcfg, vec![Box::new(checker)], s)
    });

    let res = coord_handle.join().unwrap().unwrap();
    stop.store(true, Ordering::Release);
    drop(mc.join());
    drop(wt.join());

    assert_eq!(res.summaries.len(), 1);
    assert_eq!(res.summaries[0].passed, 3);
    assert_eq!(res.summaries[0].failed, 0);
    assert_eq!(res.summaries[0].tier, Tier::Run);
}

#[test]
fn go_and_ts_runtime_imports_and_bounded_file_oracle_capture_work() {
    let checker = default_checker();

    if has_cap(&checker, "go") {
        let go_rt_req = req(
            "go-rt",
            "go",
            "main.go",
            ArtifactContent::Text(
                "package main\nimport (\n\t\"fmt\"\n\t_ \"faber/rt\"\n)\nfunc main() { fmt.Println(\"go-rt-ok\") }\n".to_owned(),
            ),
            vec![],
            None,
            30_000,
        );
        let resp = TargetRunner::run(&checker, &go_rt_req);
        assert!(
            resp.ok,
            "go faber/rt failed: phase={} diag={} stderr={}",
            resp.phase,
            resp.diagnostics,
            String::from_utf8_lossy(&resp.stderr)
        );
        assert_eq!(resp.stdout, b"go-rt-ok\n");
    }

    if has_cap(&checker, "ts") {
        let ts_rt_req = req(
            "ts-rt",
            "ts",
            "main.ts",
            ArtifactContent::Text(
                "import { display } from \"@faber/runtime\";\nconsole.log(typeof display);\n"
                    .to_owned(),
            ),
            vec![],
            None,
            30_000,
        );
        let resp = TargetRunner::run(&checker, &ts_rt_req);
        assert!(
            resp.ok,
            "ts @faber/runtime failed: phase={} diag={} stderr={}",
            resp.phase,
            resp.diagnostics,
            String::from_utf8_lossy(&resp.stderr)
        );
        assert_eq!(resp.stdout, b"object\n");
    }

    // Bounded capture skips oversized file-oracle outputs without reading the entire file.
    let dir = tempfile::tempdir().unwrap();
    let big = dir.path().join("big.bin");
    let small = dir.path().join("small.bin");
    std::fs::write(&big, vec![b'x'; 256]).unwrap();
    std::fs::write(&small, b"ok").unwrap();
    let collected = collect_output_files(
        dir.path(),
        &["big.bin".to_owned(), "small.bin".to_owned()],
        64,
    );
    assert_eq!(collected.len(), 1);
    assert_eq!(collected[0].path, "small.bin");
    assert_eq!(collected[0].content.as_bytes(), b"ok");
}
