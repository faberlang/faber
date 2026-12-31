use super::*;
#[cfg(unix)]
use crate::commands::corpus::mesh::protocol::{
    COORD_REGISTER_ROUTE, CompileCaseResponse, RegisterAck, RegisterRequest, Tier, WorkerKind,
};
#[cfg(unix)]
use faber_leaf::{Arg, Reply};
#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use std::thread;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
struct TestCoord {
    handle: i64,
    socket_path: PathBuf,
    node_id: u16,
    next_req_id: i64,
}

#[cfg(unix)]
impl TestCoord {
    fn start(node_id: u16, socket_path: PathBuf) -> Self {
        let endpoint = format!("unix://{}", socket_path.display());
        let Reply::Int(handle) = faber_leaf::serve(
            "mesh:start_node",
            &[
                Arg::Int(i64::from(node_id)),
                Arg::Str(endpoint),
                Arg::Strs(vec![COORD_REGISTER_ROUTE.to_owned()]),
                Arg::Nil,
                Arg::Nil,
                Arg::Bool(true),
            ],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected mesh handle");
        };
        Self {
            handle,
            socket_path,
            node_id,
            next_req_id: 1,
        }
    }

    fn next_events(&self, timeout_ms: i64) -> Vec<Vec<(String, Reply)>> {
        let Reply::List(items) = faber_leaf::serve(
            "mesh:next_events",
            &[
                Arg::Int(self.handle),
                Arg::Int(timeout_ms),
                Arg::Int(64),
                Arg::Bool(false),
            ],
        )
        .unwrap()
        .unwrap() else {
            return Vec::new();
        };
        items
            .into_iter()
            .filter_map(|v| match v {
                Reply::Map(m) => Some(m),
                _ => None,
            })
            .collect()
    }

    fn wait_register(&self, timeout: Duration) -> RegisterRequest {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            for ev in self.next_events(25) {
                if map_str(&ev, "kind") == Some("request")
                    && map_str(&ev, "route") == Some(COORD_REGISTER_ROUTE)
                {
                    let in_id = map_int(&ev, "in_id").unwrap();
                    let req =
                        RegisterRequest::decode_reply(map_get(&ev, "payload").unwrap()).unwrap();
                    let ack = RegisterAck {
                        accepted: true,
                        reason: None,
                    };
                    faber_leaf::serve(
                        "mesh:reply",
                        &[
                            Arg::Int(self.handle),
                            Arg::Int(in_id),
                            ack.encode_arg().unwrap(),
                        ],
                    )
                    .unwrap()
                    .unwrap();
                    return req;
                }
            }
        }
        panic!("timed out waiting for RegisterRequest");
    }

    fn wait_route(&self, route: &str, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Ok(Reply::Map(entries)) =
                faber_leaf::serve("mesh:routes", &[Arg::Int(self.handle)]).unwrap()
                && let Some(Reply::List(routes)) = map_get(&entries, "routes")
                && routes
                    .iter()
                    .any(|r| matches!(r, Reply::Map(row) if map_str(row, "route") == Some(route)))
            {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        panic!("timed out waiting for route `{route}`");
    }

    fn call(&mut self, route: &str, arg: Arg, timeout: Duration) -> Result<Reply, String> {
        let req_id = self.next_req_id;
        self.next_req_id += 1;
        faber_leaf::serve(
            "mesh:call_async",
            &[
                Arg::Int(self.handle),
                Arg::Int(req_id),
                Arg::Str(route.to_owned()),
                arg,
            ],
        )
        .unwrap()
        .unwrap();
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            for ev in self.next_events(25) {
                if map_str(&ev, "kind") == Some("reply") && map_int(&ev, "req_id") == Some(req_id) {
                    if matches!(map_get(&ev, "ok"), Some(Reply::Bool(true))) {
                        return Ok(map_get(&ev, "data").cloned().unwrap_or(Reply::Nil));
                    }
                    return Err(map_str(&ev, "error").unwrap_or("unknown").to_owned());
                }
            }
        }
        Err("timeout".to_owned())
    }
}

#[cfg(unix)]
impl Drop for TestCoord {
    fn drop(&mut self) {
        drop(faber_leaf::serve(
            "mesh:stop_node",
            &[Arg::Int(self.handle)],
        ));
    }
}

#[cfg(unix)]
fn map_get<'a>(m: &'a [(String, Reply)], k: &str) -> Option<&'a Reply> {
    m.iter().find(|(n, _)| n == k).map(|(_, v)| v)
}

#[cfg(unix)]
fn map_str<'a>(m: &'a [(String, Reply)], k: &str) -> Option<&'a str> {
    match map_get(m, k) {
        Some(Reply::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

#[cfg(unix)]
fn map_int(m: &[(String, Reply)], k: &str) -> Option<i64> {
    match map_get(m, k) {
        Some(Reply::Int(v)) => Some(*v),
        _ => None,
    }
}

#[cfg(unix)]
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn os(items: &[&str]) -> Vec<OsString> {
    items.iter().map(OsString::from).collect()
}

#[test]
fn parse_args_validates_required_and_rejects_invalid_flags() {
    let valid = parse_args(&os(&[
        "--connect",
        "unix:///tmp/faber-test.sock",
        "--worker-id",
        "cw-01",
        "--node-id",
        "10",
        "--coord-node-id",
        "65000",
        "--library-home",
        "/tmp/lib",
        "--cache-dir",
        "/tmp/cache",
        "--max-inflight-bytes",
        "4096",
    ]))
    .unwrap();
    assert_eq!(valid.connect, PathBuf::from("/tmp/faber-test.sock"));
    assert_eq!(valid.worker_id, "cw-01");
    assert_eq!(valid.node_id, 10);
    assert_eq!(valid.coord_node_id, 65_000);
    assert_eq!(valid.library_home, Some(PathBuf::from("/tmp/lib")));
    assert_eq!(valid.cache_dir, Some(PathBuf::from("/tmp/cache")));
    assert_eq!(valid.max_inflight_bytes, 4096);

    assert!(parse_args(&os(&["--bogus", "1"])).is_err());
    assert!(parse_args(&os(&["--connect"])).is_err());
    assert!(
        parse_args(&os(&[
            "--connect",
            "/tmp/a.sock",
            "--worker-id",
            "cw-01",
            "--node-id",
            "42",
            "--coord-node-id",
            "42",
        ]))
        .is_err()
    );
    assert!(
        parse_args(&os(&[
            "--connect",
            "/tmp/a.sock",
            "--worker-id",
            "cw-01",
            "--node-id",
            "1",
            "--coord-node-id",
            "2",
            "--node-id",
            "3",
        ]))
        .is_err()
    );
    assert!(
        parse_args(&os(&[
            "--connect",
            "/tmp/a.sock",
            "--worker-id",
            "bad/id",
            "--node-id",
            "1",
            "--coord-node-id",
            "2",
        ]))
        .is_err()
    );
}

#[cfg(unix)]
#[test]
fn sync_fch1_worker_registers_and_compiles_reference_fixture_twice_over_real_mesh() {
    init_runtime();
    let dir = tempfile::TempDir::new().unwrap();
    let sock = dir.path().join("coord.sock");
    let cache_dir = dir.path().join("cache");
    let mut coord = TestCoord::start(65_000, sock.clone());

    let cfg = CompileWorkerConfig {
        connect: sock,
        worker_id: "cw-ref".to_owned(),
        node_id: 17,
        coord_node_id: coord.node_id,
        library_home: Some(repo_root().join("native")),
        cache_dir: Some(cache_dir),
        max_inflight_bytes: MAX_WIRE_PAYLOAD_BYTES as u64,
    };
    let route = protocol::compile_worker_route(&cfg.worker_id);
    let worker_thread = thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || run_client_loop(&cfg, false))
        .unwrap();

    let reg = coord.wait_register(Duration::from_secs(5));
    assert_eq!(reg.protocol_version, PROTOCOL_VERSION);
    assert_eq!(reg.worker_id, "cw-ref");
    assert_eq!(reg.kind, WorkerKind::Compile);
    assert_eq!(reg.slots, 1);
    assert_eq!(reg.route, route);
    assert!(reg.capabilities.is_empty());
    coord.wait_route(&route, Duration::from_secs(5));

    let fixture = repo_root().join("corpus/reference/keyword/incipit/salve-munde.fab");
    assert!(fixture.is_file(), "missing fixture {}", fixture.display());

    for job_idx in 1..=2 {
        let req = CompileCaseRequest {
            job_id: format!("job-{job_idx}"),
            case_id: "salve-munde".to_owned(),
            input_path: fixture.display().to_string(),
            targets: vec!["hir".to_owned()],
            tier: Tier::Check,
            timeout_ms: 15_000,
        };
        let reply = coord
            .call(&route, req.encode_arg().unwrap(), Duration::from_secs(20))
            .unwrap_or_else(|err| panic!("compile RPC {job_idx} failed: {err}"));
        let resp = CompileCaseResponse::decode_reply(&reply).unwrap();
        assert_eq!(resp.job_id, format!("job-{job_idx}"));
        assert_eq!(resp.case_id, "salve-munde");
        assert_eq!(resp.outcomes.len(), 1);
        assert!(
            resp.outcomes[0].ok,
            "salve-munde hir failed on run {job_idx}: {}",
            resp.outcomes[0].diagnostics
        );
        if job_idx == 2 {
            assert!(
                resp.cache_hit,
                "second compile on resident worker should hit cache"
            );
        }
    }

    // Drop coordinator cleanly so the worker sees EOF and exits cleanly.
    drop(coord);
    let served = worker_thread.join().unwrap().unwrap();
    assert_eq!(served, 2);
}

#[cfg(unix)]
#[test]
fn simulated_worker_disconnect_is_observable_by_coordinator() {
    let dir = tempfile::TempDir::new().unwrap();
    let sock = dir.path().join("crash.sock");
    let mut coord = TestCoord::start(65_001, sock.clone());

    let route = protocol::compile_worker_route("cw-crash");
    let mut client = SyncMeshClient::connect(&sock, 19, coord.node_id, route.clone()).unwrap();
    client.handshake().unwrap();
    let reg = RegisterRequest {
        protocol_version: PROTOCOL_VERSION,
        worker_id: "cw-crash".to_owned(),
        node_id: "19".to_owned(),
        route: route.clone(),
        kind: WorkerKind::Compile,
        slots: 1,
        max_inflight_bytes: MAX_WIRE_PAYLOAD_BYTES as u64,
        capabilities: Vec::new(),
    };
    let coord_handle = thread::spawn(move || {
        let got = coord.wait_register(Duration::from_secs(5));
        assert_eq!(got.worker_id, "cw-crash");
        coord.wait_route(&route, Duration::from_secs(5));
        let req = CompileCaseRequest {
            job_id: "crash-1".to_owned(),
            case_id: "x".to_owned(),
            input_path: "/nonexistent.fab".to_owned(),
            targets: vec!["hir".to_owned()],
            tier: Tier::Check,
            timeout_ms: 5_000,
        };
        let err = coord
            .call(&route, req.encode_arg().unwrap(), Duration::from_secs(5))
            .unwrap_err();
        (err, coord)
    });

    client.register(&reg).unwrap();
    let open = client.next_frame().unwrap().expect("expected Open frame");
    assert_eq!(open.kind, FrameKind::Open);
    // Simulate sudden worker crash: drop the socket without replying.
    drop(client);

    let (err, _coord) = coord_handle.join().unwrap();
    assert!(
        err.contains("peer_disconnected") || err.contains("no_route"),
        "unexpected error on worker crash: {err}"
    );
}

#[cfg(unix)]
#[test]
fn sync_fch1_client_answers_ping_with_pong_and_exits_on_eof() {
    use faber_leaf::faber_channel_wire::protocol::{
        FrameDecoder, FrameKind, RawFrame, Value, encode_raw_frame, encode_value_vec,
    };
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;

    let dir = tempfile::TempDir::new().unwrap();
    let sock = dir.path().join("ping.sock");
    let listener = UnixListener::bind(&sock).unwrap();

    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut writer = stream.try_clone().unwrap();
        let mut decoder = FrameDecoder::default();
        let mut buf = [0u8; 4096];
        let mut read_next = || -> RawFrame {
            loop {
                if let Some(frame) = decoder.next_frame().unwrap() {
                    return frame;
                }
                let n = stream.read(&mut buf).unwrap();
                assert!(n > 0, "unexpected EOF");
                decoder.push(&buf[..n]);
            }
        };
        let hello = read_next();
        assert_eq!(hello.kind, FrameKind::Hello);
        let reply_hello = RawFrame {
            kind: FrameKind::Hello,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: encode_value_vec(&Value::Map(vec![
                ("kind".to_owned(), Value::Str("mesh".to_owned())),
                ("lsa_endpoints".to_owned(), Value::Int(1)),
                ("node_id".to_owned(), Value::Int(65_003)),
            ])),
        };
        let mut out = Vec::new();
        encode_raw_frame(&reply_hello, &mut out).unwrap();
        let ping = RawFrame {
            kind: FrameKind::Ping,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 77,
            deadline_ms: 0,
            route: String::new(),
            payload: Vec::new(),
        };
        encode_raw_frame(&ping, &mut out).unwrap();
        writer.write_all(&out).unwrap();
        writer.flush().unwrap();

        let lsa = read_next();
        assert_eq!(lsa.kind, FrameKind::Lsa);
        let dbd = read_next();
        assert_eq!(dbd.kind, FrameKind::Dbd);
        let pong = read_next();
        assert_eq!(pong.kind, FrameKind::Pong);
        assert_eq!(pong.seq, 77);
    });

    let route = protocol::compile_worker_route("cw-ping");
    let mut client = SyncMeshClient::connect(&sock, 23, 65_003, route).unwrap();
    client.handshake().unwrap();
    let ping = client.next_frame().unwrap().expect("expected Ping frame");
    assert_eq!(ping.kind, FrameKind::Ping);
    client.handle_control_frame(&ping).unwrap();
    server.join().unwrap();
    assert!(client.next_frame().unwrap().is_none(), "expected clean EOF");
}

#[cfg(unix)]
#[test]
fn run_client_loop_rejects_multithreaded_process_when_enforced() {
    let dir = tempfile::TempDir::new().unwrap();
    let sock = dir.path().join("mt.sock");
    let mut coord = TestCoord::start(65_002, sock.clone());
    let cfg = CompileWorkerConfig {
        connect: sock,
        worker_id: "cw-mt".to_owned(),
        node_id: 21,
        coord_node_id: coord.node_id,
        library_home: None,
        cache_dir: None,
        max_inflight_bytes: MAX_WIRE_PAYLOAD_BYTES as u64,
    };
    let route = protocol::compile_worker_route(&cfg.worker_id);
    // Spawning a peer thread alongside TestCoord guarantees the process is multi-threaded.
    let worker = thread::spawn(move || run_client_loop(&cfg, true));
    let _reg = coord.wait_register(Duration::from_secs(5));
    coord.wait_route(&route, Duration::from_secs(5));
    let req = CompileCaseRequest {
        job_id: "mt-1".to_owned(),
        case_id: "x".to_owned(),
        input_path: "/nonexistent.fab".to_owned(),
        targets: vec!["hir".to_owned()],
        tier: Tier::Check,
        timeout_ms: 5_000,
    };
    let err = coord
        .call(&route, req.encode_arg().unwrap(), Duration::from_secs(5))
        .unwrap_err();
    assert!(
        err.contains("not_single_threaded"),
        "expected not_single_threaded error, got: {err}"
    );
    let loop_err = worker.join().unwrap().unwrap_err();
    assert!(
        loop_err.contains("single-threaded"),
        "expected single-threaded invariant error, got: {loop_err}"
    );
}
