//! Host proof driving an HTTP listener (two separate shards), an HTTP client
//! pool, a shared Mesh endpoint, real supervised child output, and owner-thread
//! `HostedDriver` resumption through one blocking `faber_leaf::readiness::WaitSet`.
#![cfg(unix)]

use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use faber::{FaberZero, Valor};
use faber_compiler_host::agent_address::{
    AgentAddress, AgentEnvelope, MessageKind, PeerGrant, RuntimeId,
};
use faber_compiler_host::hosted::driver::{HostedDriver, SessionPoll};
use faber_compiler_host::hosted::mixed_wait::{MixedWaitOwner, ReadySource};
use faber_compiler_host::hosted::{COMPLETE_ROUTE, HostedSession};
use faber_compiler_host::hosted_mesh::{HostedMesh, MeshLimits};
use faber_compiler_host::mesh_auth::MeshIdentity;
use faber_compiler_host::{AgentHandle, HandleKind, INBOX_DRAIN_ROUTE, INBOX_WAIT_ROUTE};
use faber_gen_agent::{agent, config::Config};
use faber_leaf::mesh::{self, MeshReadinessFilter};
use faber_leaf::readiness::{
    RegisterStatus, SourceId, SubscriptionMode, WaitSet, WaitStatus, WakeTarget,
};
use faber_leaf::{Arg, Reply, http};
use ring::signature::{Ed25519KeyPair, KeyPair};
use serde_json::json;
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const BOUNDED_MAX_EVENTS: usize = 4;
const IDLE_WINDOW: Duration = Duration::from_millis(150);
const RUN_DEADLINE: Duration = Duration::from_secs(5);
const BUSY_MESH_COUNT: usize = 32;
const BUSY_HTTP_COUNT: usize = 24;
const BUSY_CHILD_LINES: usize = 32;
const HTTP_POOL_SLOTS: usize = 8;

fn leaf(route: &str, args: &[Arg]) -> Reply {
    faber_leaf::serve(route, args).unwrap().unwrap()
}

fn field<'a>(reply: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(entries) = reply else {
        return None;
    };
    entries
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, val)| val)
}

fn field_str<'a>(reply: &'a Reply, key: &str) -> &'a str {
    match field(reply, key) {
        Some(Reply::Str(text)) => text.as_str(),
        other => panic!("expected string field {key}, got {other:?}"),
    }
}

fn field_int(reply: &Reply, key: &str) -> i64 {
    match field(reply, key) {
        Some(Reply::Int(value)) => *value,
        other => panic!("expected int field {key}, got {other:?}"),
    }
}

fn drain_process_events(max_events: usize) -> Vec<Reply> {
    let Reply::List(events) = leaf(
        "processus:pool_next_events",
        &[Arg::Int(0), Arg::Int(i64::try_from(max_events).unwrap())],
    ) else {
        panic!("expected list from processus:pool_next_events");
    };
    events
}

fn drain_list(route: &str, id: i64, max_events: usize) -> Vec<Reply> {
    let Reply::List(events) = leaf(
        route,
        &[
            Arg::Int(id),
            Arg::Int(0),
            Arg::Int(i64::try_from(max_events).unwrap()),
        ],
    ) else {
        panic!("expected list from {route}");
    };
    events
}

fn send_http_get(port: i64, path: &str) -> TcpStream {
    let mut stream = TcpStream::connect(("127.0.0.1", u16::try_from(port).unwrap())).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    stream
}

fn read_http_body(stream: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).unwrap();
    let text = String::from_utf8(buf).unwrap();
    text.split_once("\r\n\r\n")
        .map(|(_, body)| body.to_owned())
        .unwrap_or_default()
}

fn percentile_us(samples: &mut [u64], pct: usize) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    samples.sort_unstable();
    let idx = (samples.len().saturating_sub(1)) * pct / 100;
    samples[idx]
}

#[cfg(target_os = "macos")]
fn sample_thread_count() -> Option<usize> {
    let info_size = i32::try_from(std::mem::size_of::<libc::proc_taskallinfo>()).ok()?;
    let mut info = std::mem::MaybeUninit::<libc::proc_taskallinfo>::zeroed();
    // SAFETY: `info` is writable for the exact `proc_taskallinfo` byte size.
    let read = unsafe {
        libc::proc_pidinfo(
            std::process::id().cast_signed(),
            libc::PROC_PIDTASKALLINFO,
            0,
            info.as_mut_ptr().cast(),
            info_size,
        )
    };
    if read != info_size {
        return None;
    }
    // SAFETY: `proc_pidinfo` returned the exact structure size.
    let info = unsafe { info.assume_init() };
    usize::try_from(info.ptinfo.pti_threadnum).ok()
}

#[cfg(target_os = "linux")]
fn sample_thread_count() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Threads:") {
            return rest.trim().parse().ok();
        }
    }
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn sample_thread_count() -> Option<usize> {
    None
}

struct RetainedHost {
    pending: Arc<Mutex<Vec<ResponseSender>>>,
    polls_on_owner: Arc<AtomicUsize>,
    owner_thread: thread::ThreadId,
}

impl HostDispatch for RetainedHost {
    fn start(
        &self,
        req: SermoRequest,
        sender: ResponseSender,
        _cancel: Cancellation,
    ) -> Result<(), DispatchError> {
        assert_eq!(
            thread::current().id(),
            self.owner_thread,
            "HostedSession dispatch must execute on owner thread"
        );
        self.polls_on_owner.fetch_add(1, Ordering::Relaxed);
        match req.route.as_str() {
            COMPLETE_ROUTE => {
                self.pending.lock().unwrap().push(sender);
                Ok(())
            }
            "faber:compiler/tools_list" => {
                sender
                    .item(Valor::Textus(r#"{"tools":[]}"#.into()))
                    .unwrap();
                sender.done().unwrap();
                Ok(())
            }
            INBOX_DRAIN_ROUTE | INBOX_WAIT_ROUTE => {
                sender
                    .item(Valor::Textus(
                        r#"{"messages":[],"pending_notify":0,"cancelled":false,"done":true}"#
                            .into(),
                    ))
                    .unwrap();
                sender.done().unwrap();
                Ok(())
            }
            "solum:appone" | "faber:fs/appone" => {
                faber::leaf::LeafDispatch.start(req, sender, _cancel)
            }
            other => {
                eprintln!("RetainedHost unexpected route: {other}");
                Err(DispatchError::new(
                    "NotFound",
                    format!("unexpected {other}"),
                ))
            }
        }
    }
}

fn public_key(seed: &[u8; 32]) -> [u8; 32] {
    Ed25519KeyPair::from_seed_unchecked(seed)
        .unwrap()
        .public_key()
        .as_ref()
        .try_into()
        .unwrap()
}

fn wait_route_ready(node: &HostedMesh, target: &RuntimeId) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if node.route_hops(target).unwrap() == Some(1) {
            return;
        }
        thread::sleep(Duration::from_millis(5));
    }
    panic!("mesh route did not converge");
}

fn make_envelope(
    origin: &AgentAddress,
    destination: &AgentAddress,
    req_id: &str,
    tag: &str,
) -> AgentEnvelope {
    AgentEnvelope {
        origin: origin.clone(),
        destination: destination.clone(),
        conversation: "mixed-wait-proof".into(),
        request: req_id.into(),
        kind: MessageKind::Request,
        tool_call_id: None,
        payload: json!({ "tag": tag }),
    }
}

fn finish_retained_reply(sender: ResponseSender, text: &str) {
    let reply = json!({
        "choices": [{
            "message": { "role": "assistant", "content": text },
            "finish_reason": "stop"
        }]
    })
    .to_string();
    sender.item(Valor::Textus(reply)).unwrap();
    sender.done().unwrap();
}

#[derive(Default)]
struct Metrics {
    peak_http_listener_batch: usize,
    peak_http_pool_batch: usize,
    peak_mesh_batch: usize,
    peak_child_batch: usize,
    peak_http_in_flight: usize,
    peak_mesh_in_flight: usize,
    peak_driver_in_flight: usize,
    http_served: usize,
    pool_completed: usize,
    mesh_received: usize,
    child_lines: usize,
    driver_completed: usize,
    driver_cancelled: usize,
    latencies_us: Vec<u64>,
    cold_latencies_us: Vec<u64>,
    threads_before: Option<usize>,
    threads_peak: Option<usize>,
    threads_after_waits: Option<usize>,
    threads_after_teardown: Option<usize>,
}

impl Metrics {
    fn sample_peak_threads(&mut self) {
        if let Some(count) = sample_thread_count() {
            self.threads_peak = Some(self.threads_peak.map_or(count, |prev| prev.max(count)));
        }
    }
}

#[test]
fn mixed_source_owner_bounded_turns_single_wait() {
    let owner_thread = thread::current().id();
    let mut metrics = Metrics::default();

    // 1. Bind primary HTTP listener with 2 separate shards (preserving shard ownership)
    //    plus a second HTTP listener that will be cancelled mid-run while siblings continue.
    let Reply::Int(listener_id) = leaf(
        "http:server_bind",
        &[Arg::Map(vec![
            ("host".into(), Arg::Str("127.0.0.1".into())),
            ("port".into(), Arg::Int(0)),
            ("workers".into(), Arg::Int(2)),
        ])],
    ) else {
        panic!("expected primary listener id");
    };
    let Reply::Int(listener_port) = leaf("http:port", &[Arg::Int(listener_id)]) else {
        panic!("expected primary listener port");
    };

    let Reply::Int(cancel_listener_id) = leaf(
        "http:server_bind",
        &[Arg::Map(vec![
            ("host".into(), Arg::Str("127.0.0.1".into())),
            ("port".into(), Arg::Int(0)),
            ("workers".into(), Arg::Int(1)),
        ])],
    ) else {
        panic!("expected secondary listener id");
    };

    // 2. Open HTTP client pool sharing the single WaitSet.
    let Reply::Int(pool_id) = leaf(
        "http:client_open_pool",
        &[Arg::Map(vec![
            ("max_total_conns".into(), Arg::Int(8)),
            ("max_idle_per_host".into(), Arg::Int(8)),
            ("max_body_bytes".into(), Arg::Int(4096)),
        ])],
    ) else {
        panic!("expected client pool id");
    };

    // 3. Start two linked authenticated HostedMesh endpoints (owner node + peer node).
    let owner_rt = RuntimeId::generate().unwrap();
    let peer_rt = RuntimeId::generate().unwrap();
    let owner_handle = AgentHandle::allocate(HandleKind::Agent).unwrap();
    let peer_handle = AgentHandle::allocate(HandleKind::Agent).unwrap();
    let owner_addr = AgentAddress::new(owner_rt.clone(), owner_handle).unwrap();
    let peer_addr = AgentAddress::new(peer_rt.clone(), peer_handle).unwrap();
    let owner_key = [21_u8; 32];
    let peer_key = [22_u8; 32];
    let owner_id = MeshIdentity::new(
        owner_rt.clone(),
        &owner_key,
        vec![(peer_rt.clone(), public_key(&peer_key))],
    )
    .unwrap();
    let peer_id = MeshIdentity::new(
        peer_rt.clone(),
        &peer_key,
        vec![(owner_rt.clone(), public_key(&owner_key))],
    )
    .unwrap();
    let limits = MeshLimits {
        queued_per_session: 64,
        queued_per_peer: 64,
        queued_global: 128,
        rpc_per_peer: 64,
        rpc_global: 128,
    };
    let mut owner_mesh = HostedMesh::start_authenticated(
        owner_rt.clone(),
        701,
        "tcp://127.0.0.1:0",
        Arg::Nil,
        PeerGrant {
            local_runtime: owner_rt.clone(),
            origins: vec![peer_addr.clone()],
            destinations: vec![owner_addr.clone()],
        },
        owner_id,
        limits,
    )
    .unwrap();
    let mut peer_mesh = HostedMesh::start_authenticated(
        peer_rt.clone(),
        702,
        "tcp://127.0.0.1:0",
        Arg::Nil,
        PeerGrant {
            local_runtime: peer_rt.clone(),
            origins: vec![owner_addr.clone()],
            destinations: vec![peer_addr.clone()],
        },
        peer_id,
        limits,
    )
    .unwrap();
    owner_mesh.register(owner_handle).unwrap();
    peer_mesh.register(peer_handle).unwrap();
    owner_mesh
        .link(702, peer_mesh.endpoint(), Arg::Nil, Arg::Nil)
        .unwrap();
    peer_mesh
        .link(701, owner_mesh.endpoint(), Arg::Nil, Arg::Nil)
        .unwrap();
    wait_route_ready(&owner_mesh, &peer_rt);
    wait_route_ready(&peer_mesh, &owner_rt);

    // 4. Reset process pool and attach all sources to ONE MixedWaitOwner.
    drop(leaf("processus:pool_shutdown", &[Arg::Bool(true)]));
    let mut owner = MixedWaitOwner::new();
    let listener_src = owner
        .register_http_listener(listener_id, BOUNDED_MAX_EVENTS)
        .unwrap();
    let cancel_listener_src = owner
        .register_http_listener(cancel_listener_id, BOUNDED_MAX_EVENTS)
        .unwrap();
    let pool_src = owner
        .register_http_pool(pool_id, BOUNDED_MAX_EVENTS)
        .unwrap();
    let mesh_src = owner
        .register_mesh(
            owner_mesh.node_id(),
            MeshReadinessFilter::General,
            BOUNDED_MAX_EVENTS,
        )
        .unwrap();
    let mesh_srv_cancel_src = owner
        .register_mesh(
            owner_mesh.node_id(),
            MeshReadinessFilter::ServerOnly,
            BOUNDED_MAX_EVENTS,
        )
        .unwrap();
    let child_src = owner.register_process_pool(BOUNDED_MAX_EVENTS).unwrap();
    let (driver_src, driver_notifier) = owner.register_driver_wake().unwrap();

    // Verify off-thread enforcement rejects foreign callers cleanly.
    let foreign_err = thread::scope(|scope| {
        let owner_ref = &mut owner;
        scope
            .spawn(move || owner_ref.cancel(listener_src))
            .join()
            .unwrap()
    });
    assert!(
        foreign_err.is_err(),
        "expected non-owner thread cancel to be rejected"
    );

    // 5. Wire HostedDriver onto the exact same WaitSet notifier.
    let mut driver = HostedDriver::new(4, move || {
        let _ = driver_notifier.notify();
    });
    let retained_pending = Arc::new(Mutex::new(Vec::new()));
    let owner_polls = Arc::new(AtomicUsize::new(0));
    let admit_session = |driver: &mut HostedDriver, prompt: &str| {
        let host = Arc::new(RetainedHost {
            pending: retained_pending.clone(),
            polls_on_owner: owner_polls.clone(),
            owner_thread,
        });
        let cfg = Config {
            hosted: true,
            reference_hosted: false,
            system_prompt: "sys".into(),
            prompt: prompt.into(),
            events_file: "/dev/null".into(),
            model: "fixture".into(),
            enable_tools: false,
            context_budget_chars: 0,
            max_steps: 2,
            ..Config::faber_zero()
        };
        driver
            .admit(HostedSession::new(host, agent::run(cfg)))
            .unwrap()
    };

    // Baseline thread count after setup (before any blocking waits).
    metrics.threads_before = sample_thread_count();
    metrics.sample_peak_threads();

    // -------------------------------------------------------------------------
    // Phase 1: Idle interval — single blocking wait, ZERO polling wakeups.
    // -------------------------------------------------------------------------
    let mut ready_sources: Vec<ReadySource> = Vec::with_capacity(8);
    owner.wait_set().reset_stats();
    let idle_start = Instant::now();
    let idle_status = owner
        .wait_into(Some(idle_start + IDLE_WINDOW), 8, &mut ready_sources)
        .unwrap();
    let idle_elapsed = idle_start.elapsed();
    assert_eq!(idle_status, WaitStatus::TimedOut);
    assert!(ready_sources.is_empty());
    assert!(
        idle_elapsed >= Duration::from_millis(130),
        "idle wait returned early: {idle_elapsed:?}"
    );
    let idle_stats = owner.wait_set().stats();
    assert_eq!(
        idle_stats.wakeups, 1,
        "expected exactly one timeout wakeup during idle interval, got {}",
        idle_stats.wakeups
    );
    assert_eq!(idle_stats.popped, 0);

    // -------------------------------------------------------------------------
    // Phase 2: Delayed producer across child stdout, Mesh, and HTTP.
    // -------------------------------------------------------------------------
    owner.wait_set().reset_stats();
    let delayed_start = Instant::now();
    let child_sent_at = Arc::new(Mutex::new(None::<Instant>));
    let _ = leaf(
        "processus:pool_spawn",
        &[
            Arg::Str("delayed-child".into()),
            Arg::Str("delayed-spec".into()),
            Arg::Strs(vec![
                "/bin/sh".into(),
                "-c".into(),
                "sleep 0.08; printf 'delayed-child-ok\\n'; exit 0".into(),
            ]),
        ],
    );
    *child_sent_at.lock().unwrap() = Some(Instant::now());

    let mesh_sent_at = Arc::new(Mutex::new(None::<Instant>));
    let mesh_sent_flag = mesh_sent_at.clone();
    let delayed_mesh_peer_addr = peer_addr.clone();
    let delayed_mesh_owner_addr = owner_addr.clone();
    let mesh_producer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(100));
        *mesh_sent_flag.lock().unwrap() = Some(Instant::now());
        peer_mesh
            .send(&make_envelope(
                &delayed_mesh_peer_addr,
                &delayed_mesh_owner_addr,
                "delayed-mesh-1",
                "delayed",
            ))
            .unwrap();
        peer_mesh
    });

    let http_sent_at = Arc::new(Mutex::new(None::<Instant>));
    let http_sent_flag = http_sent_at.clone();
    let http_producer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(120));
        *http_sent_flag.lock().unwrap() = Some(Instant::now());
        let mut s = send_http_get(listener_port, "/delayed");
        read_http_body(&mut s)
    });

    let mut saw_delayed_child = false;
    let mut saw_delayed_mesh = false;
    let mut saw_delayed_http = false;
    let mut child_buf = String::new();
    let mut phase2_wakeups = 0u64;
    let mut in_flight_pool: HashMap<i64, (String, Instant, bool)> = HashMap::new();

    while !(saw_delayed_child && saw_delayed_mesh && saw_delayed_http) {
        assert!(delayed_start.elapsed() < RUN_DEADLINE, "phase 2 timed out");
        let status = owner
            .wait_into(Some(delayed_start + RUN_DEADLINE), 8, &mut ready_sources)
            .unwrap();
        assert_eq!(thread::current().id(), owner_thread);
        metrics.sample_peak_threads();
        assert!(matches!(status, WaitStatus::Ready(_)));
        phase2_wakeups += 1;

        for ready in ready_sources.drain(..) {
            match ready.source {
                src if src == child_src => {
                    let events = drain_process_events(ready.max_events);
                    owner.record_drained(src, events.len());
                    metrics.peak_child_batch = metrics.peak_child_batch.max(events.len());
                    for ev in events {
                        match field_str(&ev, "stream") {
                            "stdout" => {
                                if let Some(Reply::Bytes(data)) = field(&ev, "data") {
                                    child_buf.push_str(&String::from_utf8_lossy(data));
                                }
                            }
                            "exit" => {
                                if field_str(&ev, "id") == "delayed-child" {
                                    assert!(child_buf.contains("delayed-child-ok"));
                                    if let Some(t0) = *child_sent_at.lock().unwrap() {
                                        metrics
                                            .latencies_us
                                            .push(u64::try_from(t0.elapsed().as_micros()).unwrap());
                                    }
                                    saw_delayed_child = true;
                                }
                            }
                            _ => {}
                        }
                    }
                    let _ = owner.finish_source_turn(src).unwrap();
                }
                src if src == mesh_src => {
                    let count = owner_mesh
                        .poll_bounded(ready.max_events, false, |_| Ok(()))
                        .unwrap();
                    owner.record_drained(src, count);
                    metrics.peak_mesh_batch = metrics.peak_mesh_batch.max(count);
                    while let Some(delivery) = owner_mesh.receive(owner_handle) {
                        if delivery.envelope.request == "delayed-mesh-1" {
                            saw_delayed_mesh = true;
                            if let Some(t0) = *mesh_sent_at.lock().unwrap() {
                                metrics
                                    .latencies_us
                                    .push(u64::try_from(t0.elapsed().as_micros()).unwrap());
                            }
                        }
                    }
                    let _ = owner.finish_source_turn(src).unwrap();
                }
                src if src == listener_src => {
                    let events =
                        drain_list("http:server_next_events", listener_id, ready.max_events);
                    owner.record_drained(src, events.len());
                    metrics.peak_http_listener_batch =
                        metrics.peak_http_listener_batch.max(events.len());
                    for ev in events {
                        if field_str(&ev, "kind") == "request" {
                            let req_id = field_str(&ev, "id").to_owned();
                            let path = field_str(&ev, "path").to_owned();
                            if path == "/delayed" {
                                let _ = leaf(
                                    "http:server_reply",
                                    &[
                                        Arg::Str(req_id),
                                        Arg::Int(200),
                                        Arg::Nil,
                                        Arg::Str("delayed-http-ok".into()),
                                    ],
                                );
                                saw_delayed_http = true;
                                if let Some(t0) = *http_sent_at.lock().unwrap() {
                                    metrics
                                        .latencies_us
                                        .push(u64::try_from(t0.elapsed().as_micros()).unwrap());
                                }
                            }
                        }
                    }
                    let _ = owner.finish_source_turn(src).unwrap();
                }
                other => {
                    let _ = owner.finish_source_turn(other);
                }
            }
        }
    }
    let mut peer_mesh = mesh_producer.join().unwrap();
    assert_eq!(http_producer.join().unwrap(), "delayed-http-ok");
    let _ = leaf("processus:pool_ack", &[Arg::Str("delayed-child".into())]);
    // Must wake only when events arrive, not on a fixed polling timer.
    assert!(
        phase2_wakeups <= 12,
        "delayed producer took too many wakeups ({phase2_wakeups})"
    );

    // -------------------------------------------------------------------------
    // Phase 3: Cancellation — cancel sibling Mesh ServerOnly subscription,
    //          secondary HTTP listener, an in-flight HTTP client request, and
    //          an in-flight HostedDriver session while siblings keep running.
    // -------------------------------------------------------------------------
    assert!(owner.cancel(mesh_srv_cancel_src).unwrap());
    assert!(!owner.is_registered(mesh_srv_cancel_src));
    assert!(!owner.cancel(mesh_srv_cancel_src).unwrap());
    assert!(owner.cancel(cancel_listener_src).unwrap());
    assert!(!owner.is_registered(cancel_listener_src));
    let _ = leaf("http:stop", &[Arg::Int(cancel_listener_id)]);

    let cancelled_session = admit_session(&mut driver, "cancel-me");
    let live_session = admit_session(&mut driver, "keep-me");
    assert!(driver.cancel(cancelled_session));
    metrics.driver_cancelled += 1;

    // -------------------------------------------------------------------------
    // Phase 4: Busy peer + HTTP (2 shards) + client pool + real child burst
    //          + HostedDriver retained Sermo reply under bounded turns.
    // -------------------------------------------------------------------------
    owner.wait_set().reset_stats();
    let burst_start = Instant::now();
    let mut sent_times: HashMap<String, Instant> = HashMap::new();
    let mut mesh_in_flight = 0usize;

    // Enqueue a busy Mesh burst (32 requests).
    for i in 0..BUSY_MESH_COUNT {
        let req_id = format!("busy-mesh-{i}");
        sent_times.insert(req_id.clone(), Instant::now());
        peer_mesh
            .send(&make_envelope(&peer_addr, &owner_addr, &req_id, "busy"))
            .unwrap();
        mesh_in_flight += 1;
        metrics.peak_mesh_in_flight = metrics.peak_mesh_in_flight.max(mesh_in_flight);
    }

    // Spawn a busy real child emitting 32 lines of stdout.
    let child_script = format!(
        "i=0; while [ $i -lt {BUSY_CHILD_LINES} ]; do printf 'line-%d\\n' \"$i\"; i=$((i+1)); done; exit 0"
    );
    let _ = leaf(
        "processus:pool_spawn",
        &[
            Arg::Str("busy-child".into()),
            Arg::Str("busy-spec".into()),
            Arg::Strs(vec!["/bin/sh".into(), "-c".into(), child_script]),
        ],
    );

    // Enqueue 24 HTTP client requests plus one cold-peer request tagged `/cold`,
    // respecting the pool's bounded concurrency cap (`HTTP_POOL_SLOTS`).
    let mut http_queue: VecDeque<(String, String, bool)> = (0..BUSY_HTTP_COUNT)
        .map(|i| {
            (
                format!("http://127.0.0.1:{listener_port}/item/{i}"),
                format!("item-{i}"),
                false,
            )
        })
        .collect();
    http_queue.push_back((
        format!("http://127.0.0.1:{listener_port}/cold"),
        "cold".into(),
        true,
    ));
    let refill_http_pool = |queue: &mut VecDeque<(String, String, bool)>,
                            in_flight: &mut HashMap<i64, (String, Instant, bool)>,
                            metrics: &mut Metrics| {
        while in_flight.len() < HTTP_POOL_SLOTS {
            let Some((url, label, is_cold)) = queue.pop_front() else {
                break;
            };
            let Reply::Int(req_id) = leaf(
                "http:client_start",
                &[Arg::Int(pool_id), Arg::Str("GET".into()), Arg::Str(url)],
            ) else {
                panic!("expected client request id");
            };
            in_flight.insert(req_id, (label, Instant::now(), is_cold));
            metrics.peak_http_in_flight = metrics.peak_http_in_flight.max(in_flight.len());
        }
    };
    refill_http_pool(&mut http_queue, &mut in_flight_pool, &mut metrics);
    let cold_mesh_id = "cold-mesh-1".to_owned();
    let cold_mesh_t0 = Instant::now();
    peer_mesh
        .send(&make_envelope(
            &peer_addr,
            &owner_addr,
            &cold_mesh_id,
            "cold",
        ))
        .unwrap();
    mesh_in_flight += 1;
    metrics.peak_mesh_in_flight = metrics.peak_mesh_in_flight.max(mesh_in_flight);

    let mut busy_child_buf = String::new();
    let mut busy_child_exited = false;
    let total_expected_pool = BUSY_HTTP_COUNT + 1;
    let total_expected_mesh = BUSY_MESH_COUNT + 1;
    let mut resolved_retained = false;

    while metrics.pool_completed < total_expected_pool
        || metrics.mesh_received < total_expected_mesh
        || !busy_child_exited
        || metrics.driver_completed < 1
    {
        assert!(
            burst_start.elapsed() < RUN_DEADLINE,
            "phase 4 timed out: http_served={} pool={} mesh={} child_exit={} driver={}",
            metrics.http_served,
            metrics.pool_completed,
            metrics.mesh_received,
            busy_child_exited,
            metrics.driver_completed
        );
        metrics.peak_driver_in_flight = metrics.peak_driver_in_flight.max(driver.len());
        let status = owner
            .wait_into(Some(burst_start + RUN_DEADLINE), 8, &mut ready_sources)
            .unwrap();
        assert_eq!(thread::current().id(), owner_thread);
        metrics.sample_peak_threads();
        assert!(
            matches!(status, WaitStatus::Ready(_)),
            "phase 4 wait returned {status:?}: http_served={} pool={}/{} mesh={}/{} child_exit={} driver_done={} driver_len={} pending={} resolved={}",
            metrics.http_served,
            metrics.pool_completed,
            total_expected_pool,
            metrics.mesh_received,
            total_expected_mesh,
            busy_child_exited,
            metrics.driver_completed,
            driver.len(),
            retained_pending.lock().unwrap().len(),
            resolved_retained
        );

        for ready in ready_sources.drain(..) {
            match ready.source {
                src if src == listener_src => {
                    let events =
                        drain_list("http:server_next_events", listener_id, ready.max_events);
                    owner.record_drained(src, events.len());
                    metrics.peak_http_listener_batch =
                        metrics.peak_http_listener_batch.max(events.len());
                    for ev in events {
                        if field_str(&ev, "kind") == "request" {
                            let req_id = field_str(&ev, "id").to_owned();
                            let path = field_str(&ev, "path").to_owned();
                            let body = if path == "/cold" {
                                "cold-ok"
                            } else {
                                "busy-ok"
                            };
                            let _ = leaf(
                                "http:server_reply",
                                &[
                                    Arg::Str(req_id),
                                    Arg::Int(200),
                                    Arg::Nil,
                                    Arg::Str(body.into()),
                                ],
                            );
                            metrics.http_served += 1;
                        }
                    }
                    let _ = owner.finish_source_turn(src).unwrap();
                }
                src if src == pool_src => {
                    let events = drain_list("http:client_next_events", pool_id, ready.max_events);
                    owner.record_drained(src, events.len());
                    metrics.peak_http_pool_batch = metrics.peak_http_pool_batch.max(events.len());
                    for ev in events {
                        match field_str(&ev, "kind") {
                            "response" => {
                                let req_id = field_int(&ev, "req_id");
                                if let Some((_, t0, is_cold)) = in_flight_pool.remove(&req_id) {
                                    let us = u64::try_from(t0.elapsed().as_micros()).unwrap();
                                    metrics.latencies_us.push(us);
                                    if is_cold {
                                        metrics.cold_latencies_us.push(us);
                                    }
                                    metrics.pool_completed += 1;
                                    // Once a real HTTP reply completes, resume the retained HostedSession.
                                    if !resolved_retained {
                                        let senders: Vec<_> =
                                            retained_pending.lock().unwrap().drain(..).collect();
                                        if !senders.is_empty() {
                                            for sender in senders {
                                                finish_retained_reply(sender, "resumed-from-http");
                                            }
                                            resolved_retained = true;
                                        }
                                    }
                                }
                                refill_http_pool(
                                    &mut http_queue,
                                    &mut in_flight_pool,
                                    &mut metrics,
                                );
                            }
                            "error" => panic!("unexpected HTTP pool error event: {ev:?}"),
                            _ => {}
                        }
                    }
                    let _ = owner.finish_source_turn(src).unwrap();
                }
                src if src == mesh_src => {
                    let count = owner_mesh
                        .poll_bounded(ready.max_events, false, |_| Ok(()))
                        .unwrap();
                    owner.record_drained(src, count);
                    metrics.peak_mesh_batch = metrics.peak_mesh_batch.max(count);
                    while let Some(delivery) = owner_mesh.receive(owner_handle) {
                        metrics.mesh_received += 1;
                        mesh_in_flight = mesh_in_flight.saturating_sub(1);
                        if delivery.envelope.request == cold_mesh_id {
                            let us = u64::try_from(cold_mesh_t0.elapsed().as_micros()).unwrap();
                            metrics.latencies_us.push(us);
                            metrics.cold_latencies_us.push(us);
                        } else if let Some(t0) = sent_times.remove(&delivery.envelope.request) {
                            metrics
                                .latencies_us
                                .push(u64::try_from(t0.elapsed().as_micros()).unwrap());
                        }
                    }
                    let _ = owner.finish_source_turn(src).unwrap();
                }
                src if src == child_src => {
                    let events = drain_process_events(ready.max_events);
                    owner.record_drained(src, events.len());
                    metrics.peak_child_batch = metrics.peak_child_batch.max(events.len());
                    for ev in events {
                        match field_str(&ev, "stream") {
                            "stdout" => {
                                if let Some(Reply::Bytes(data)) = field(&ev, "data") {
                                    busy_child_buf.push_str(&String::from_utf8_lossy(data));
                                }
                            }
                            "exit" if field_str(&ev, "id") == "busy-child" => {
                                assert_eq!(field_int(&ev, "exit_code"), 0);
                                busy_child_exited = true;
                            }
                            _ => {}
                        }
                    }
                    let _ = owner.finish_source_turn(src).unwrap();
                }
                src if src == driver_src => {
                    owner.record_drained(src, 1);
                    if let Some((handle, SessionPoll::Complete(output))) = driver.poll_next() {
                        assert_eq!(thread::current().id(), owner_thread);
                        assert_eq!(handle, live_session);
                        assert_eq!(
                            output.result,
                            Ok(0),
                            "stdout={:?} stderr={:?}",
                            output.stdout,
                            output.stderr
                        );
                        assert_eq!(output.stdout.trim(), "resumed-from-http");
                        metrics.driver_completed += 1;
                    } else if !resolved_retained && metrics.pool_completed > 0 {
                        let senders: Vec<_> = retained_pending.lock().unwrap().drain(..).collect();
                        if !senders.is_empty() {
                            for sender in senders {
                                finish_retained_reply(sender, "resumed-from-http");
                            }
                            resolved_retained = true;
                        }
                    }
                    let _ = owner.finish_driver_turn(src, false).unwrap();
                }
                other => {
                    let _ = owner.finish_source_turn(other);
                }
            }
        }
    }

    metrics.child_lines = busy_child_buf.lines().count();
    assert_eq!(metrics.child_lines, BUSY_CHILD_LINES);
    assert!(
        metrics.peak_http_listener_batch <= BOUNDED_MAX_EVENTS
            && metrics.peak_http_pool_batch <= BOUNDED_MAX_EVENTS
            && metrics.peak_mesh_batch <= BOUNDED_MAX_EVENTS
            && metrics.peak_child_batch <= BOUNDED_MAX_EVENTS,
        "bounded drain exceeded max_events={BOUNDED_MAX_EVENTS}: listener={} pool={} mesh={} child={}",
        metrics.peak_http_listener_batch,
        metrics.peak_http_pool_batch,
        metrics.peak_mesh_batch,
        metrics.peak_child_batch
    );
    assert_eq!(metrics.http_served, total_expected_pool);
    assert_eq!(metrics.pool_completed, total_expected_pool);
    assert_eq!(metrics.mesh_received, total_expected_mesh);
    assert_eq!(metrics.driver_completed, 1);
    assert!(driver.is_empty());
    assert!(in_flight_pool.is_empty());

    let burst_wait_stats = owner.wait_stats();
    let listener_stats = owner.source_stats(listener_src).unwrap();
    let pool_stats = owner.source_stats(pool_src).unwrap();
    let mesh_stats = owner.source_stats(mesh_src).unwrap();
    let child_stats = owner.source_stats(child_src).unwrap();
    let driver_stats = owner.source_stats(driver_src).unwrap();
    assert!(
        burst_wait_stats.requeued > 0,
        "expected bounded turns to requeue busy sources at FIFO tail"
    );

    // Check separate HTTP shard ownership metrics via http:server_stats.
    let srv_stats = leaf("http:server_stats", &[Arg::Int(listener_id)]);
    assert_eq!(field_int(&srv_stats, "in_flight_reqs"), 0);
    assert!(field_int(&srv_stats, "total_requests") >= i64::try_from(total_expected_pool).unwrap());

    // Thread count after all waits must not grow with wait/event count.
    metrics.threads_after_waits = sample_thread_count();
    if let (Some(before), Some(after)) = (metrics.threads_before, metrics.threads_after_waits) {
        assert!(
            after <= before + 1,
            "unexpected thread growth across waits: before={before} after={after}"
        );
    }

    // -------------------------------------------------------------------------
    // Phase 5: Clean shutdown and zero leaked registrations.
    // -------------------------------------------------------------------------
    let owner_mesh_node_id = owner_mesh.node_id();
    let _ = leaf("processus:pool_ack", &[Arg::Str("busy-child".into())]);
    owner.shutdown().unwrap();
    let final_wait_stats = owner.wait_stats();
    assert_eq!(owner.active_sources(), 0);
    assert_eq!(final_wait_stats.active, 0);
    assert_eq!(final_wait_stats.ready, 0);
    assert!(final_wait_stats.closed);
    assert!(owner.wait_set().register(SourceId(99)).is_none());

    drop(leaf("http:client_close_pool", &[Arg::Int(pool_id)]));
    drop(leaf("http:stop", &[Arg::Int(listener_id)]));
    drop(owner_mesh);
    drop(peer_mesh);
    drop(leaf("processus:pool_shutdown", &[Arg::Bool(true)]));

    // Verify torn-down sources refuse new subscriptions (zero leaked hubs).
    let probe_ws = WaitSet::new();
    let (_, probe_notifier) = probe_ws.register_with_notifier(SourceId(1)).unwrap();
    assert_eq!(
        http::subscribe_listener_readiness(
            listener_id,
            SubscriptionMode::Persistent,
            WakeTarget::WaitSet(probe_notifier.clone()),
        ),
        RegisterStatus::Closed
    );
    assert_eq!(
        http::subscribe_pool_readiness(
            pool_id,
            SubscriptionMode::Persistent,
            WakeTarget::WaitSet(probe_notifier.clone()),
        ),
        RegisterStatus::Closed
    );
    assert_eq!(
        mesh::subscribe_readiness(
            owner_mesh_node_id,
            MeshReadinessFilter::General,
            SubscriptionMode::Persistent,
            WakeTarget::WaitSet(probe_notifier),
        ),
        RegisterStatus::Closed
    );
    probe_ws.close();

    let Reply::List(remaining_children) = leaf("processus:pool_list", &[]) else {
        panic!("expected pool_list");
    };
    assert!(
        remaining_children.is_empty(),
        "expected zero remaining children, got {remaining_children:?}"
    );

    metrics.threads_after_teardown = sample_thread_count();
    let p50 = percentile_us(&mut metrics.latencies_us, 50);
    let p95 = percentile_us(&mut metrics.latencies_us, 95);
    let p99 = percentile_us(&mut metrics.latencies_us, 99);
    let cold_p99 = percentile_us(&mut metrics.cold_latencies_us, 99);
    eprintln!(
        "mixed_wait_proof idle_wakeups={} idle_elapsed_ms={} phase2_wakeups={} \
         http_served={} pool_completed={} mesh_received={} child_lines={} \
         driver_completed={} driver_cancelled={} owner_polls={} \
         peak_batches=[listener={},pool={},mesh={},child={}] \
         peak_inflight=[http={},mesh={},driver={}] \
         ready_visits=[listener={},pool={},mesh={},child={},driver={}] \
         requeues=[listener={},pool={},mesh={},child={},driver={}] \
         wait_stats=[visited={},popped={},coalesced={},requeued={},wakeups={},active={},ready={}] \
         threads=[before={:?},peak={:?},after_waits={:?},after_teardown={:?}] \
         latency_us=[p50={},p95={},p99={},cold_p99={}] \
         leaked_registrations=0 remaining_children=0",
        idle_stats.wakeups,
        idle_elapsed.as_millis(),
        phase2_wakeups,
        metrics.http_served,
        metrics.pool_completed,
        metrics.mesh_received,
        metrics.child_lines,
        metrics.driver_completed,
        metrics.driver_cancelled,
        owner_polls.load(Ordering::Relaxed),
        metrics.peak_http_listener_batch,
        metrics.peak_http_pool_batch,
        metrics.peak_mesh_batch,
        metrics.peak_child_batch,
        metrics.peak_http_in_flight,
        metrics.peak_mesh_in_flight,
        metrics.peak_driver_in_flight,
        listener_stats.ready_visits,
        pool_stats.ready_visits,
        mesh_stats.ready_visits,
        child_stats.ready_visits,
        driver_stats.ready_visits,
        listener_stats.requeues,
        pool_stats.requeues,
        mesh_stats.requeues,
        child_stats.requeues,
        driver_stats.requeues,
        burst_wait_stats.visited,
        burst_wait_stats.popped,
        burst_wait_stats.coalesced,
        burst_wait_stats.requeued,
        burst_wait_stats.wakeups,
        final_wait_stats.active,
        final_wait_stats.ready,
        metrics.threads_before,
        metrics.threads_peak,
        metrics.threads_after_waits,
        metrics.threads_after_teardown,
        p50,
        p95,
        p99,
        cold_p99,
    );
}
