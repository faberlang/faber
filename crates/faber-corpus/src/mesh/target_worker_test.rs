use super::*;
use crate::mesh::protocol::{
    ArtifactContent, ArtifactFile, DrainNotice, RegisterAck, RegisterRequest, Tier, WorkerKind,
};
use crate::mesh::target_worker_pool::map_get;
use std::sync::atomic::AtomicUsize;
use std::thread;

struct MockCoord {
    handle: i64,
    endpoint: String,
    node_id: u16,
    next_req_id: i64,
}

impl MockCoord {
    fn start(node_id: u16, endpoint: &str) -> Self {
        let reply = faber_leaf::serve(
            "mesh:start_node",
            &[
                Arg::Int(i64::from(node_id)),
                Arg::Str(endpoint.to_owned()),
                Arg::Strs(vec![
                    COORD_REGISTER_ROUTE.to_owned(),
                    COORD_DRAIN_ROUTE.to_owned(),
                ]),
                Arg::Nil,
                Arg::Nil,
                Arg::Bool(true),
            ],
        )
        .unwrap()
        .unwrap();
        let Reply::Int(handle) = reply else {
            panic!("expected mesh handle");
        };
        let Reply::Str(addr) = faber_leaf::serve("mesh:addr", &[Arg::Int(handle)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected mesh addr");
        };
        Self {
            handle,
            endpoint: addr,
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

    fn wait_register(
        &self,
        accepted: bool,
        reason: Option<&str>,
        timeout: Duration,
    ) -> RegisterRequest {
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
                        accepted,
                        reason: reason.map(str::to_owned),
                    };
                    leaf(
                        "mesh:reply",
                        &[
                            Arg::Int(self.handle),
                            Arg::Int(in_id),
                            ack.encode_arg().unwrap(),
                        ],
                    )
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
            if let Ok(Reply::Map(entries)) = leaf("mesh:routes", &[Arg::Int(self.handle)])
                && let Some(Reply::List(routes)) = map_get(&entries, "routes")
                && routes
                    .iter()
                    .any(|r| matches!(r, Reply::Map(row) if map_str(row, "route") == Some(route)))
            {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        panic!("timed out waiting for route {route}");
    }

    fn call_raw(&mut self, route: &str, payload: Arg) -> i64 {
        let req_id = self.next_req_id;
        self.next_req_id += 1;
        call_async(self.handle, req_id, route, payload).unwrap();
        req_id
    }

    fn call_job(&mut self, route: &str, req: &TargetJobRequest) -> i64 {
        self.call_raw(route, req.encode_arg().unwrap())
    }

    fn collect_replies(
        &self,
        expected: usize,
        timeout: Duration,
    ) -> (BTreeMap<i64, Result<Reply, String>>, Vec<DrainNotice>) {
        let mut replies = BTreeMap::new();
        let mut drains = Vec::new();
        let deadline = Instant::now() + timeout;
        while replies.len() < expected && Instant::now() < deadline {
            for ev in self.next_events(25) {
                match map_str(&ev, "kind") {
                    Some("reply") => {
                        let req_id = map_int(&ev, "req_id").unwrap();
                        let ok = matches!(map_get(&ev, "ok"), Some(Reply::Bool(true)));
                        if ok {
                            replies.insert(req_id, Ok(map_get(&ev, "data").unwrap().clone()));
                        } else {
                            replies.insert(
                                req_id,
                                Err(map_str(&ev, "error").unwrap_or("unknown").to_owned()),
                            );
                        }
                    }
                    Some("request") if map_str(&ev, "route") == Some(COORD_DRAIN_ROUTE) => {
                        let in_id = map_int(&ev, "in_id").unwrap();
                        let notice =
                            DrainNotice::decode_reply(map_get(&ev, "payload").unwrap()).unwrap();
                        drains.push(notice);
                        leaf(
                            "mesh:reply",
                            &[Arg::Int(self.handle), Arg::Int(in_id), Arg::Bool(true)],
                        )
                        .unwrap();
                    }
                    _ => {}
                }
            }
        }
        (replies, drains)
    }

    fn wait_drain(&self, timeout: Duration) -> DrainNotice {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            for ev in self.next_events(25) {
                if map_str(&ev, "kind") == Some("request")
                    && map_str(&ev, "route") == Some(COORD_DRAIN_ROUTE)
                {
                    let in_id = map_int(&ev, "in_id").unwrap();
                    let notice =
                        DrainNotice::decode_reply(map_get(&ev, "payload").unwrap()).unwrap();
                    leaf(
                        "mesh:reply",
                        &[Arg::Int(self.handle), Arg::Int(in_id), Arg::Bool(true)],
                    )
                    .unwrap();
                    return notice;
                }
            }
        }
        panic!("timed out waiting for DrainNotice");
    }

    fn stop(self) {
        leaf("mesh:stop_node", &[Arg::Int(self.handle)]).unwrap();
    }
}

struct StubChecker {
    target: &'static str,
    delay: Duration,
    active: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
    started_count: Arc<AtomicUsize>,
}

impl StubChecker {
    fn fast(target: &'static str) -> Self {
        Self {
            target,
            delay: Duration::ZERO,
            active: Arc::new(AtomicUsize::new(0)),
            peak: Arc::new(AtomicUsize::new(0)),
            started_count: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn delayed(
        target: &'static str,
        delay: Duration,
        active: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
        started_count: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            target,
            delay,
            active,
            peak,
            started_count,
        }
    }
}

impl TargetChecker for StubChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        vec![TargetCapability {
            target: self.target.to_owned(),
            tiers: vec![Tier::Check],
            toolchain_id: "stub-1".to_owned(),
            max_payload_bytes: 1024 * 1024,
        }]
    }

    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse {
        self.started_count.fetch_add(1, Ordering::AcqRel);
        let cur = self.active.fetch_add(1, Ordering::AcqRel) + 1;
        let mut prev = self.peak.load(Ordering::Acquire);
        while cur > prev {
            match self
                .peak
                .compare_exchange_weak(prev, cur, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => prev = actual,
            }
        }
        if !self.delay.is_zero() {
            thread::sleep(self.delay);
        }
        self.active.fetch_sub(1, Ordering::AcqRel);
        let mut resp = ok_response(&request.job_id, "check", 1);
        resp.stdout = format!("checked:{}", request.case_id).into_bytes();
        resp
    }
}

struct EmptyChecker;

impl TargetChecker for EmptyChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        Vec::new()
    }

    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse {
        error_response(&request.job_id, "check", "unreachable", 0)
    }
}

fn sample_job(
    job_id: &str,
    target: &str,
    tier: Tier,
    timeout_ms: u64,
    payload_len: usize,
) -> TargetJobRequest {
    TargetJobRequest {
        job_id: job_id.to_owned(),
        case_id: format!("case-{job_id}"),
        target: target.to_owned(),
        tier,
        entry: "main.txt".to_owned(),
        files: vec![ArtifactFile {
            path: "main.txt".to_owned(),
            content: ArtifactContent::Bytes(vec![b'x'; payload_len]),
        }],
        args: Vec::new(),
        stdin: None,
        timeout_ms,
    }
}

fn base_config(
    worker_id: &str,
    node_id: u16,
    coord: &MockCoord,
    listen: &str,
) -> WorkerConnectConfig {
    WorkerConnectConfig {
        worker_id: worker_id.to_owned(),
        node_id,
        coord_node_id: coord.node_id,
        coord_endpoint: coord.endpoint.clone(),
        listen_endpoint: listen.to_owned(),
        slots: 2,
        max_inflight_bytes: 1024 * 1024,
        tls: None,
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 3,
    }
}

#[test]
fn response_helpers_populate_expected_fields() {
    let ok = ok_response("j1", "check", 7);
    assert!(ok.ok);
    assert_eq!(ok.exit_code, Some(0));
    assert_eq!(ok.timing_ms, 7);

    let err = error_response("j2", "emit", "boom", 9);
    assert!(!err.ok);
    assert_eq!(err.exit_code, None);
    assert_eq!(err.diagnostics, "boom");

    let ref_r = refusal_response("j3", "check", "not-yet", "lir:async", "unsupported", 11);
    assert!(!ref_r.ok);
    assert_eq!(ref_r.refusal_class.as_deref(), Some("not-yet"));
    assert_eq!(ref_r.refusal_feature.as_deref(), Some("lir:async"));

    let to = timeout_response("j4", 50, 52);
    assert!(!to.ok);
    assert_eq!(to.phase, "timeout");
    assert!(to.diagnostics.contains("50"));
}

fn dispatch_worker_for_node(handle: i64) -> (MixedWaitOwner, Worker, SourceId, SourceId) {
    let mut owner = MixedWaitOwner::new();
    let mesh_src = owner
        .register_mesh(handle, MeshReadinessFilter::General, MAX_BATCH)
        .unwrap();
    let (wake_src, wake_n) = owner.register_external_wake().unwrap();
    let (done_tx, done_rx) = mpsc::channel();
    let pool = JobPool::start(1, &done_tx, &wake_n).unwrap();
    drop(done_tx);
    let mut worker = Worker {
        cfg: WorkerConnectConfig {
            worker_id: "w-dispatch".to_owned(),
            node_id: 65_121,
            coord_node_id: 65_122,
            coord_endpoint: "tcp://127.0.0.1:1".to_owned(),
            listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
            slots: 1,
            max_inflight_bytes: 1024,
            tls: None,
            ws_headers: BTreeMap::new(),
            max_reconnect_attempts: 0,
        },
        handle,
        route: "corpus:w/w-dispatch".to_owned(),
        caps: Vec::new(),
        checkers: CheckerMap::new(),
        pool,
        done_rx,
        inflight: BTreeMap::new(),
        bytes: 0,
        req_seq: 1,
        reconn_used: 0,
        link_timeout: Duration::from_secs(1),
        phase: Phase::Ready(Instant::now()),
        stats: WorkerStats::default(),
        fatal: None,
        stop: false,
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    worker.inflight.insert(
        1,
        Inflight {
            job_id: "pending".to_owned(),
            timeout_ms: 0,
            started: Instant::now(),
            deadline: None,
            bytes: 1,
            cancelled,
            replied: false,
        },
    );
    (owner, worker, mesh_src, wake_src)
}

#[test]
fn dispatch_stops_on_bound_mesh_shutdown_and_cleans_up_jobs() {
    let cfg = WorkerConnectConfig {
        worker_id: "w-dispatch".to_owned(),
        node_id: 65_121,
        coord_node_id: 65_122,
        coord_endpoint: "tcp://127.0.0.1:1".to_owned(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024,
        tls: None,
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 0,
    };
    let handle = start_worker_node(&cfg, "corpus:w/w-dispatch").unwrap();
    let (mut owner, mut worker, mesh_src, wake_src) = dispatch_worker_for_node(handle);
    drop(leaf("mesh:stop_node", &[Arg::Int(handle)]));
    let mut ready = Vec::new();
    assert!(matches!(
        owner.wait_into(Some(Instant::now() + Duration::from_secs(1)), 8, &mut ready),
        Ok(WaitStatus::Ready(_))
    ));
    worker.dispatch(&mut owner, mesh_src, wake_src, &ready);
    assert!(worker.stop);
    assert!(worker.fatal.is_none());
    drop(owner.shutdown());
    assert_eq!(owner.active_sources(), 0);
    assert_eq!(owner.wait_stats().active, 0);
    cancel_inflight_jobs(&worker.inflight);
    assert!(worker.inflight[&1].cancelled.load(Ordering::Acquire));
    worker.pool.shutdown();
}

#[test]
fn dispatch_reports_stale_mesh_source_and_retires_external_wake() {
    let cfg = WorkerConnectConfig {
        worker_id: "w-stale".to_owned(),
        node_id: 65_123,
        coord_node_id: 65_124,
        coord_endpoint: "tcp://127.0.0.1:1".to_owned(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024,
        tls: None,
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 0,
    };
    let handle = start_worker_node(&cfg, "corpus:w/w-stale").unwrap();
    let (mut owner, mut worker, mesh_src, wake_src) = dispatch_worker_for_node(handle);
    owner.cancel(mesh_src).unwrap();
    let ready = [
        ReadySource {
            source: wake_src,
            kind: faber_leaf::mixed_wait::SourceKind::ExternalWake,
            max_events: 1,
        },
        ReadySource {
            source: mesh_src,
            kind: faber_leaf::mixed_wait::SourceKind::MeshNode {
                node_id: handle,
                filter: MeshReadinessFilter::General,
            },
            max_events: MAX_BATCH,
        },
    ];
    worker.dispatch(&mut owner, mesh_src, wake_src, &ready);
    assert!(worker.stop);
    assert!(worker.fatal.is_some());
    assert!(owner.source_stats(wake_src).is_some());
    drop(owner.shutdown());
    assert_eq!(owner.active_sources(), 0);
    assert_eq!(owner.wait_stats().active, 0);
    cancel_inflight_jobs(&worker.inflight);
    assert!(worker.inflight[&1].cancelled.load(Ordering::Acquire));
    worker.pool.shutdown();
    drop(leaf("mesh:stop_node", &[Arg::Int(handle)]));
}

#[test]
fn validate_config_enforces_node_id_and_bounds() {
    let mut cfg = WorkerConnectConfig {
        worker_id: "w-val".to_owned(),
        node_id: 10,
        coord_node_id: DEFAULT_COORD_NODE_ID,
        coord_endpoint: "tcp://127.0.0.1:9000".to_owned(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024,
        tls: None,
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 1,
    };
    assert!(validate_config(&cfg).is_ok());

    cfg.node_id = cfg.coord_node_id;
    assert!(validate_config(&cfg).is_err());

    cfg.node_id = cfg.coord_node_id + 1;
    assert!(validate_config(&cfg).is_err());

    cfg.coord_endpoint = "wss://relay.example.com/mesh".to_owned();
    assert!(validate_config(&cfg).is_ok());

    cfg.slots = 0;
    assert!(validate_config(&cfg).is_err());
    cfg.slots = 1;

    cfg.max_inflight_bytes = 0;
    assert!(validate_config(&cfg).is_err());
    cfg.max_inflight_bytes = 1024;

    cfg.worker_id = "bad/id".to_owned();
    assert!(validate_config(&cfg).is_err());
}

#[test]
fn empty_capabilities_returns_cleanly_without_connecting() {
    let cfg = WorkerConnectConfig {
        worker_id: "w-empty".to_owned(),
        node_id: 1,
        coord_node_id: DEFAULT_COORD_NODE_ID,
        coord_endpoint: "tcp://127.0.0.1:1".to_owned(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024,
        tls: None,
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 0,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let stats = run_target_worker(cfg, vec![Box::new(EmptyChecker)], cancel).unwrap();
    assert_eq!(stats.registrations, 0);
    assert!(stats.advertised_targets.is_empty());
}

#[test]
fn unix_worker_registers_executes_and_drains_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let coord_sock = format!("unix://{}", dir.path().join("coord.sock").display());
    let worker_sock = format!("unix://{}", dir.path().join("worker.sock").display());
    let mut coord = MockCoord::start(65_010, &coord_sock);
    let cfg = base_config("w-unix-1", 10, &coord, &worker_sock);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_w = Arc::clone(&cancel);
    let worker_thread = thread::spawn(move || {
        run_target_worker(
            cfg,
            vec![Box::new(EmptyChecker), Box::new(StubChecker::fast("c"))],
            cancel_w,
        )
    });

    let reg = coord.wait_register(true, None, Duration::from_secs(3));
    assert_eq!(reg.worker_id, "w-unix-1");
    assert_eq!(reg.route, "corpus:w/w-unix-1");
    assert_eq!(reg.kind, WorkerKind::Target);
    assert_eq!(reg.capabilities.len(), 1);
    assert_eq!(reg.capabilities[0].target, "c");

    coord.wait_route("corpus:w/w-unix-1", Duration::from_secs(3));
    let req_id = coord.call_job(
        "corpus:w/w-unix-1",
        &sample_job("j1", "c", Tier::Check, 2_000, 16),
    );
    let (replies, _) = coord.collect_replies(1, Duration::from_secs(3));
    let resp =
        TargetJobResponse::decode_reply(replies.get(&req_id).unwrap().as_ref().unwrap()).unwrap();
    assert!(resp.ok);
    assert_eq!(resp.stdout, b"checked:case-j1");

    cancel.store(true, Ordering::Release);
    let drain = coord.wait_drain(Duration::from_secs(3));
    assert_eq!(drain.worker_id, "w-unix-1");

    let stats = worker_thread.join().unwrap().unwrap();
    assert_eq!(stats.registrations, 1);
    assert_eq!(stats.jobs_completed, 1);
    assert!(stats.drain_sent);
    assert_eq!(stats.advertised_targets, vec!["c"]);
    coord.stop();
}

#[test]
fn tcp_worker_multiplexes_across_slots_and_enforces_backpressure() {
    let mut coord = MockCoord::start(65_011, "tcp://127.0.0.1:0");
    let mut cfg = base_config("w-tcp-mux", 11, &coord, "tcp://127.0.0.1:0");
    cfg.slots = 2;
    cfg.max_inflight_bytes = 256;
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let started = Arc::new(AtomicUsize::new(0));
    let checker = StubChecker::delayed(
        "rust",
        Duration::from_millis(60),
        Arc::clone(&active),
        Arc::clone(&peak),
        Arc::clone(&started),
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_w = Arc::clone(&cancel);
    let worker_thread =
        thread::spawn(move || run_target_worker(cfg, vec![Box::new(checker)], cancel_w));

    coord.wait_register(true, None, Duration::from_secs(3));
    coord.wait_route("corpus:w/w-tcp-mux", Duration::from_secs(3));

    let mut req_ids = Vec::new();
    for i in 0..6 {
        req_ids.push(coord.call_job(
            "corpus:w/w-tcp-mux",
            &sample_job(&format!("m{i}"), "rust", Tier::Check, 3_000, 16),
        ));
    }
    let bad_target = coord.call_job(
        "corpus:w/w-tcp-mux",
        &sample_job("bt", "go", Tier::Check, 1_000, 8),
    );
    let bad_tier = coord.call_job(
        "corpus:w/w-tcp-mux",
        &sample_job("br", "rust", Tier::Run, 1_000, 8),
    );
    let bad_size = coord.call_job(
        "corpus:w/w-tcp-mux",
        &sample_job("bs", "rust", Tier::Check, 1_000, 512),
    );
    let bad_shape = coord.call_raw("corpus:w/w-tcp-mux", Arg::Str("not-a-request".to_owned()));

    let (replies, _) = coord.collect_replies(10, Duration::from_secs(5));
    for id in req_ids {
        let resp =
            TargetJobResponse::decode_reply(replies.get(&id).unwrap().as_ref().unwrap()).unwrap();
        assert!(resp.ok);
    }
    assert!(replies.get(&bad_target).unwrap().is_err());
    assert!(replies.get(&bad_tier).unwrap().is_err());
    assert!(replies.get(&bad_size).unwrap().is_err());
    assert!(replies.get(&bad_shape).unwrap().is_err());
    assert_eq!(peak.load(Ordering::Acquire), 2);

    cancel.store(true, Ordering::Release);
    let _ = coord.wait_drain(Duration::from_secs(3));
    let stats = worker_thread.join().unwrap().unwrap();
    assert_eq!(stats.jobs_completed, 6);
    assert_eq!(stats.jobs_rejected, 4);
    coord.stop();
}

#[test]
fn timeout_replies_before_slow_checker_and_worker_recovers() {
    let mut coord = MockCoord::start(65_012, "tcp://127.0.0.1:0");
    let mut cfg = base_config("w-timeout", 12, &coord, "tcp://127.0.0.1:0");
    cfg.slots = 1;
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let started = Arc::new(AtomicUsize::new(0));
    let checker = StubChecker::delayed("llvm", Duration::from_millis(250), active, peak, started);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_w = Arc::clone(&cancel);
    let worker_thread =
        thread::spawn(move || run_target_worker(cfg, vec![Box::new(checker)], cancel_w));

    coord.wait_register(true, None, Duration::from_secs(3));
    coord.wait_route("corpus:w/w-timeout", Duration::from_secs(3));

    let t0 = Instant::now();
    let slow_id = coord.call_job(
        "corpus:w/w-timeout",
        &sample_job("slow", "llvm", Tier::Check, 50, 8),
    );
    let (replies, _) = coord.collect_replies(1, Duration::from_secs(2));
    let elapsed = t0.elapsed();
    let slow_resp =
        TargetJobResponse::decode_reply(replies.get(&slow_id).unwrap().as_ref().unwrap()).unwrap();
    assert!(!slow_resp.ok);
    assert_eq!(slow_resp.phase, "timeout");
    assert!(
        elapsed < Duration::from_millis(230),
        "timeout took {elapsed:?}"
    );

    let ok_id = coord.call_job(
        "corpus:w/w-timeout",
        &sample_job("ok", "llvm", Tier::Check, 2_000, 8),
    );
    let (replies2, _) = coord.collect_replies(1, Duration::from_secs(3));
    let ok_resp =
        TargetJobResponse::decode_reply(replies2.get(&ok_id).unwrap().as_ref().unwrap()).unwrap();
    assert!(ok_resp.ok);

    cancel.store(true, Ordering::Release);
    let _ = coord.wait_drain(Duration::from_secs(3));
    let stats = worker_thread.join().unwrap().unwrap();
    assert_eq!(stats.jobs_timed_out, 1);
    assert_eq!(stats.jobs_completed, 1);
    coord.stop();
}

#[test]
fn reconnects_and_reregisters_over_unix_and_tcp() {
    let dir = tempfile::tempdir().unwrap();
    let unix_ep = format!("unix://{}", dir.path().join("reconn.sock").display());
    let unix_worker_ep = format!("unix://{}", dir.path().join("reconn-w.sock").display());
    assert_reconnect_cycle(65_013, 13, &unix_ep, &unix_worker_ep, "w-reconn-unix");

    let tcp_coord = MockCoord::start(65_014, "tcp://127.0.0.1:0");
    let tcp_ep = tcp_coord.endpoint.clone();
    tcp_coord.stop();
    assert_reconnect_cycle(65_014, 14, &tcp_ep, "tcp://127.0.0.1:0", "w-reconn-tcp");
}

fn assert_reconnect_cycle(
    coord_id: u16,
    worker_id_num: u16,
    coord_ep: &str,
    worker_ep: &str,
    worker_name: &str,
) {
    let coord1 = MockCoord::start(coord_id, coord_ep);
    let cfg = base_config(worker_name, worker_id_num, &coord1, worker_ep);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_w = Arc::clone(&cancel);
    let worker_thread = thread::spawn(move || {
        run_target_worker(cfg, vec![Box::new(StubChecker::fast("wasm"))], cancel_w)
    });

    coord1.wait_register(true, None, Duration::from_secs(3));
    coord1.stop();
    thread::sleep(Duration::from_millis(80));

    let mut coord2 = MockCoord::start(coord_id, coord_ep);
    let reg2 = coord2.wait_register(true, None, Duration::from_secs(5));
    assert_eq!(reg2.worker_id, worker_name);
    let worker_route = protocol::worker_route(worker_name);
    coord2.wait_route(&worker_route, Duration::from_secs(3));
    let req_id = coord2.call_job(
        &worker_route,
        &sample_job("after", "wasm", Tier::Check, 2_000, 8),
    );
    let (replies, _) = coord2.collect_replies(1, Duration::from_secs(3));
    let resp =
        TargetJobResponse::decode_reply(replies.get(&req_id).unwrap().as_ref().unwrap()).unwrap();
    assert!(resp.ok);

    cancel.store(true, Ordering::Release);
    let _ = coord2.wait_drain(Duration::from_secs(3));
    let stats = worker_thread.join().unwrap().unwrap();
    assert!(
        stats.registrations >= 2,
        "registrations={}",
        stats.registrations
    );
    assert!(stats.reconnects >= 1, "reconnects={}", stats.reconnects);
    assert_eq!(stats.jobs_completed, 1);
    coord2.stop();
}

#[test]
fn rejected_registration_returns_error_and_stops_cleanly() {
    let coord = MockCoord::start(65_015, "tcp://127.0.0.1:0");
    let cfg = base_config("w-reject", 15, &coord, "tcp://127.0.0.1:0");
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_thread = thread::spawn(move || {
        run_target_worker(cfg, vec![Box::new(StubChecker::fast("c"))], cancel)
    });
    coord.wait_register(false, Some("pool full"), Duration::from_secs(3));
    let err = worker_thread.join().unwrap().unwrap_err();
    assert!(err.contains("pool full"), "unexpected error: {err}");
    coord.stop();
}

#[test]
fn prepare_job_overflowing_timeout_does_not_panic() {
    use crate::mesh::target_worker_pool::{prepare_job, probe_checkers};
    let (_, checkers) = probe_checkers(vec![Box::new(StubChecker::fast("c"))]).unwrap();
    // Wire `u64` fields encode as non-negative `i64`, so `i64::MAX` is the maximum wire timeout.
    let timeout_ms = i64::MAX as u64;
    let req = sample_job("overflow", "c", Tier::Check, timeout_ms, 8);
    let payload = req.encode_reply().unwrap();
    let ev = vec![
        ("in_id".to_owned(), Reply::Int(7)),
        ("payload".to_owned(), payload),
    ];
    let expected_none = Instant::now()
        .checked_add(Duration::from_millis(timeout_ms))
        .is_none();
    let (_, _, inflight) = prepare_job(&ev, &checkers, 0, 1024).unwrap();
    // On platforms with 128-bit `Instant` (e.g. macOS `timespec`), `i64::MAX` ms fits without
    // overflow; on narrower `Instant` representations `checked_add` yields `None`.
    assert_eq!(inflight.deadline.is_none(), expected_none);
}

#[test]
fn wait_route_expiry_consumes_reconnect_budget_and_recovers() {
    let dir = tempfile::tempdir().unwrap();
    let coord_ep = format!("unix://{}", dir.path().join("expiry-c.sock").display());
    let worker_ep = format!("unix://{}", dir.path().join("expiry-w.sock").display());
    let coord1 = MockCoord::start(65_016, &coord_ep);
    let cfg = base_config("w-expiry", 16, &coord1, &worker_ep);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_w = Arc::clone(&cancel);
    let worker_thread = thread::spawn(move || {
        run_target_worker_with_link_timeout(
            cfg,
            vec![Box::new(StubChecker::fast("wasm"))],
            cancel_w,
            Duration::from_millis(120),
        )
    });

    coord1.wait_register(true, None, Duration::from_secs(3));
    coord1.stop();
    thread::sleep(Duration::from_millis(260));

    let coord2 = MockCoord::start(65_016, &coord_ep);
    let reg2 = coord2.wait_register(true, None, Duration::from_secs(3));
    assert_eq!(reg2.worker_id, "w-expiry");

    cancel.store(true, Ordering::Release);
    let _ = coord2.wait_drain(Duration::from_secs(3));
    let stats = worker_thread.join().unwrap().unwrap();
    assert!(
        stats.registrations >= 2,
        "registrations={}",
        stats.registrations
    );
    assert!(stats.reconnects >= 1, "reconnects={}", stats.reconnects);
    coord2.stop();
}

struct GateChecker {
    started: Arc<AtomicBool>,
    gate: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
}

impl TargetChecker for GateChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        vec![TargetCapability {
            target: "hung".to_owned(),
            tiers: vec![Tier::Check],
            toolchain_id: "gate-1".to_owned(),
            max_payload_bytes: 1024,
        }]
    }

    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse {
        self.started.store(true, Ordering::Release);
        let mut g = self.gate.0.lock().unwrap();
        while !*g {
            g = self.gate.1.wait(g).unwrap();
        }
        ok_response(&request.job_id, "check", 1)
    }
}

#[test]
fn cancel_during_hung_checker_returns_without_blocking_on_join() {
    let mut coord = MockCoord::start(65_017, "tcp://127.0.0.1:0");
    let mut cfg = base_config("w-hung", 17, &coord, "tcp://127.0.0.1:0");
    cfg.slots = 1;
    let started = Arc::new(AtomicBool::new(false));
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let checker = GateChecker {
        started: Arc::clone(&started),
        gate: Arc::clone(&gate),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_w = Arc::clone(&cancel);
    let worker_thread =
        thread::spawn(move || run_target_worker(cfg, vec![Box::new(checker)], cancel_w));

    coord.wait_register(true, None, Duration::from_secs(3));
    coord.wait_route("corpus:w/w-hung", Duration::from_secs(3));
    coord.call_job(
        "corpus:w/w-hung",
        &sample_job("hung-1", "hung", Tier::Check, 0, 8),
    );
    let deadline = Instant::now() + Duration::from_secs(2);
    while !started.load(Ordering::Acquire) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(started.load(Ordering::Acquire));

    let t0 = Instant::now();
    cancel.store(true, Ordering::Release);
    let _ = coord.wait_drain(Duration::from_secs(2));
    let stats = worker_thread.join().unwrap().unwrap();
    let elapsed = t0.elapsed();
    assert!(stats.drain_sent);
    assert!(
        elapsed < DRAIN_JOBS + Duration::from_secs(1),
        "shutdown took {elapsed:?}"
    );

    {
        let mut g = gate.0.lock().unwrap();
        *g = true;
        gate.1.notify_all();
    }
    coord.stop();
}
