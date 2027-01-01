use super::*;
use crate::protocol::{
    ArtifactContent, ArtifactFile, DrainNotice, RegisterAck, RegisterRequest, TargetJobRequest,
    TargetJobResponse, Tier, WorkerKind,
};
use crate::worker_pool::{error_response, ok_response};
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
                    let payload = ev
                        .iter()
                        .find(|(k, _)| k == "payload")
                        .map(|(_, v)| v)
                        .unwrap();
                    let req = RegisterRequest::decode_reply(payload).unwrap();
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
                && let Some((_, Reply::List(routes))) = entries.iter().find(|(k, _)| k == "routes")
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

    fn call_job(&mut self, route: &str, req: &TargetJobRequest) -> i64 {
        let req_id = self.next_req_id;
        self.next_req_id += 1;
        call_async(self.handle, req_id, route, req.encode_arg().unwrap()).unwrap();
        req_id
    }

    fn collect_replies(
        &self,
        expected: usize,
        timeout: Duration,
    ) -> BTreeMap<i64, Result<Reply, String>> {
        let mut replies = BTreeMap::new();
        let deadline = Instant::now() + timeout;
        while replies.len() < expected && Instant::now() < deadline {
            for ev in self.next_events(25) {
                if map_str(&ev, "kind") == Some("reply") {
                    let req_id = map_int(&ev, "req_id").unwrap();
                    let ok = matches!(
                        ev.iter().find(|(k, _)| k == "ok").map(|(_, v)| v),
                        Some(Reply::Bool(true))
                    );
                    if ok {
                        let data = ev
                            .iter()
                            .find(|(k, _)| k == "data")
                            .map(|(_, v)| v.clone())
                            .unwrap();
                        replies.insert(req_id, Ok(data));
                    } else {
                        replies.insert(
                            req_id,
                            Err(map_str(&ev, "error").unwrap_or("unknown").to_owned()),
                        );
                    }
                }
            }
        }
        replies
    }

    fn wait_drain(&self, timeout: Duration) -> DrainNotice {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            for ev in self.next_events(25) {
                if map_str(&ev, "kind") == Some("request")
                    && map_str(&ev, "route") == Some(COORD_DRAIN_ROUTE)
                {
                    let in_id = map_int(&ev, "in_id").unwrap();
                    let payload = ev
                        .iter()
                        .find(|(k, _)| k == "payload")
                        .map(|(_, v)| v)
                        .unwrap();
                    let notice = DrainNotice::decode_reply(payload).unwrap();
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
}

impl StubChecker {
    fn fast(target: &'static str) -> Self {
        Self {
            target,
            delay: Duration::ZERO,
            active: Arc::new(AtomicUsize::new(0)),
            peak: Arc::new(AtomicUsize::new(0)),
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
        resp.stdout = format!("ok:{}", request.case_id).into_bytes();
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

fn sample_job(job_id: &str, target: &str) -> TargetJobRequest {
    TargetJobRequest {
        job_id: job_id.to_owned(),
        case_id: format!("case-{job_id}"),
        target: target.to_owned(),
        tier: Tier::Check,
        entry: "main.txt".to_owned(),
        files: vec![ArtifactFile {
            path: "main.txt".to_owned(),
            content: ArtifactContent::Bytes(b"abc".to_vec()),
        }],
        args: Vec::new(),
        stdin: None,
        timeout_ms: 2_000,
    }
}

fn base_cfg(worker_id: &str, node_id: u16, coord: &MockCoord, listen: &str) -> WorkerConnectConfig {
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
        reconnect_base_delay: Duration::from_millis(20),
        reconnect_max_delay: Duration::from_millis(120),
    }
}

#[test]
fn backoff_delay_doubles_and_caps() {
    let base = Duration::from_millis(50);
    let max = Duration::from_millis(300);
    assert_eq!(backoff_delay(base, max, 1), Duration::from_millis(50));
    assert_eq!(backoff_delay(base, max, 2), Duration::from_millis(100));
    assert_eq!(backoff_delay(base, max, 3), Duration::from_millis(200));
    assert_eq!(backoff_delay(base, max, 4), Duration::from_millis(300));
    assert_eq!(backoff_delay(base, max, 99), Duration::from_millis(300));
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
            node_id: 65_111,
            coord_node_id: 65_112,
            coord_endpoint: "tcp://127.0.0.1:1".to_owned(),
            listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
            slots: 1,
            max_inflight_bytes: 1024,
            tls: None,
            ws_headers: BTreeMap::new(),
            max_reconnect_attempts: 0,
            reconnect_base_delay: Duration::ZERO,
            reconnect_max_delay: Duration::ZERO,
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
            cancelled: Arc::clone(&cancelled),
            replied: false,
        },
    );
    (owner, worker, mesh_src, wake_src)
}

#[test]
fn dispatch_stops_on_bound_mesh_shutdown_and_cleans_up_jobs_and_wake() {
    let cfg = WorkerConnectConfig {
        worker_id: "w-dispatch".to_owned(),
        node_id: 65_111,
        coord_node_id: 65_112,
        coord_endpoint: "tcp://127.0.0.1:1".to_owned(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024,
        tls: None,
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 0,
        reconnect_base_delay: Duration::ZERO,
        reconnect_max_delay: Duration::ZERO,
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
fn dispatch_reports_stale_mesh_source_and_still_retires_external_wake() {
    let cfg = WorkerConnectConfig {
        worker_id: "w-stale".to_owned(),
        node_id: 65_113,
        coord_node_id: 65_114,
        coord_endpoint: "tcp://127.0.0.1:1".to_owned(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024,
        tls: None,
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 0,
        reconnect_base_delay: Duration::ZERO,
        reconnect_max_delay: Duration::ZERO,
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
fn validate_config_checks_bounds_and_node_id() {
    let mut cfg = WorkerConnectConfig {
        worker_id: "w-1".to_owned(),
        node_id: 1,
        coord_node_id: DEFAULT_COORD_NODE_ID,
        coord_endpoint: "tcp://127.0.0.1:9000".to_owned(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024,
        tls: None,
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 1,
        reconnect_base_delay: Duration::from_millis(10),
        reconnect_max_delay: Duration::from_millis(100),
    };
    assert!(validate_config(&cfg).is_ok());
    cfg.node_id = cfg.coord_node_id;
    assert!(validate_config(&cfg).is_err());
    cfg.node_id = cfg.coord_node_id + 1;
    assert!(validate_config(&cfg).is_err());
    cfg.coord_endpoint = "wss://relay.example.com/mesh".to_owned();
    assert!(validate_config(&cfg).is_ok());
    cfg.reconnect_base_delay = Duration::from_millis(200);
    assert!(validate_config(&cfg).is_err());
}

#[test]
fn empty_capabilities_returns_without_connecting() {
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
        reconnect_base_delay: Duration::ZERO,
        reconnect_max_delay: Duration::ZERO,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let stats = run_target_worker(cfg, vec![Box::new(EmptyChecker)], cancel).unwrap();
    assert_eq!(stats.registrations, 0);
}

#[test]
fn unix_worker_registers_executes_and_drains() {
    let dir = tempfile::tempdir().unwrap();
    let coord_ep = format!("unix://{}", dir.path().join("coord.sock").display());
    let worker_ep = format!("unix://{}", dir.path().join("worker.sock").display());
    let mut coord = MockCoord::start(65_101, &coord_ep);
    let cfg = base_cfg("w-unix", 1, &coord, &worker_ep);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_w = Arc::clone(&cancel);
    let handle = thread::spawn(move || {
        run_target_worker(cfg, vec![Box::new(StubChecker::fast("c"))], cancel_w)
    });

    let reg = coord.wait_register(true, None, Duration::from_secs(3));
    assert_eq!(reg.kind, WorkerKind::Target);
    assert_eq!(reg.route, "corpus:w/w-unix");
    coord.wait_route("corpus:w/w-unix", Duration::from_secs(3));

    let req_id = coord.call_job("corpus:w/w-unix", &sample_job("j1", "c"));
    let replies = coord.collect_replies(1, Duration::from_secs(3));
    let resp =
        TargetJobResponse::decode_reply(replies.get(&req_id).unwrap().as_ref().unwrap()).unwrap();
    assert!(resp.ok);
    assert_eq!(resp.stdout, b"ok:case-j1");

    cancel.store(true, Ordering::Release);
    assert_eq!(coord.wait_drain(Duration::from_secs(3)).worker_id, "w-unix");
    let stats = handle.join().unwrap().unwrap();
    assert_eq!(stats.jobs_completed, 1);
    assert!(stats.drain_sent);
    coord.stop();
}

#[test]
fn reconnects_with_backoff_after_coordinator_restart() {
    let dir = tempfile::tempdir().unwrap();
    let coord_ep = format!("unix://{}", dir.path().join("reconn-c.sock").display());
    let worker_ep = format!("unix://{}", dir.path().join("reconn-w.sock").display());
    let coord1 = MockCoord::start(65_102, &coord_ep);
    let cfg = base_cfg("w-reconn", 2, &coord1, &worker_ep);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_w = Arc::clone(&cancel);
    let handle = thread::spawn(move || {
        run_target_worker(cfg, vec![Box::new(StubChecker::fast("rust"))], cancel_w)
    });

    coord1.wait_register(true, None, Duration::from_secs(3));
    coord1.stop();
    thread::sleep(Duration::from_millis(80));

    let mut coord2 = MockCoord::start(65_102, &coord_ep);
    let reg2 = coord2.wait_register(true, None, Duration::from_secs(5));
    assert_eq!(reg2.worker_id, "w-reconn");
    coord2.wait_route("corpus:w/w-reconn", Duration::from_secs(3));
    let req_id = coord2.call_job("corpus:w/w-reconn", &sample_job("after", "rust"));
    let replies = coord2.collect_replies(1, Duration::from_secs(3));
    let resp =
        TargetJobResponse::decode_reply(replies.get(&req_id).unwrap().as_ref().unwrap()).unwrap();
    assert!(resp.ok);

    cancel.store(true, Ordering::Release);
    let _ = coord2.wait_drain(Duration::from_secs(3));
    let stats = handle.join().unwrap().unwrap();
    assert!(stats.registrations >= 2);
    assert!(stats.reconnects >= 1);
    coord2.stop();
}
