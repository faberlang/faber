//! Companion tests for readiness-driven HTTP event queue waits in `leaf_wait`.

use super::*;
use crate::frame::{self, FrameStatus, SermoRequest};
use crate::leaf::LeafDispatch;
use crate::{HostDispatch, Valor};
use faber_leaf::{Arg, Reply};
use std::future::Future;
use std::io::Write;
use std::net::TcpStream;
use std::sync::{Arc, Barrier};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::time::{Duration, Instant};

struct NoopWake;

impl Wake for NoopWake {
    fn wake(self: Arc<Self>) {}
    fn wake_by_ref(self: &Arc<Self>) {}
}

fn noop_waker() -> Waker {
    Waker::from(Arc::new(NoopWake))
}

fn bind_listener() -> (i64, u16) {
    let cfg = vec![
        ("host".to_owned(), Arg::Str("127.0.0.1".to_owned())),
        ("port".to_owned(), Arg::Int(0)),
        ("workers".to_owned(), Arg::Int(1)),
    ];
    let Reply::Int(id) = faber_leaf::serve("http:server_bind", &[Arg::Map(cfg)])
        .expect("http:server_bind route")
        .expect("bind listener")
    else {
        panic!("expected listener id");
    };
    let Reply::Int(port) = faber_leaf::serve("http:port", &[Arg::Int(id)])
        .expect("http:port route")
        .expect("read bound port")
    else {
        panic!("expected port");
    };
    (id, u16::try_from(port).expect("u16 port"))
}

fn stop_listener(id: i64) {
    drop(faber_leaf::serve("http:stop", &[Arg::Int(id)]));
}

fn open_pool() -> i64 {
    let Reply::Int(pool_id) = faber_leaf::serve("http:client_open_pool", &[])
        .expect("http:client_open_pool route")
        .expect("open client pool")
    else {
        panic!("expected pool id");
    };
    pool_id
}

fn close_pool(pool_id: i64) {
    drop(faber_leaf::serve(
        "http:client_close_pool",
        &[Arg::Int(pool_id)],
    ));
}

fn send_http_get(port: u16, path: &str) -> TcpStream {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect listener");
    stream.set_nodelay(true).expect("nodelay");
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
    )
    .expect("write request");
    stream.flush().expect("flush request");
    stream
}

fn start_wait_request(route: &str, opener: Valor) -> (frame::Sermo, Cancellation) {
    let (sermo, responses, cancellation) = frame::test_response_sender(route);
    LeafDispatch
        .start(
            SermoRequest {
                conversation_id: sermo.conversation_id(),
                route: route.to_owned(),
                opener,
                target: None,
            },
            responses,
            cancellation.clone(),
        )
        .expect("LeafDispatch must accept HTTP wait route");
    (sermo, cancellation)
}

fn opener_triple(id: i64, timeout_ms: i64, max_events: i64) -> Valor {
    Valor::Lista(vec![
        Valor::Numerus(id),
        Valor::Numerus(timeout_ms),
        Valor::Numerus(max_events),
    ])
}

fn recv_event_list(sermo: &mut frame::Sermo) -> Vec<Valor> {
    let item = frame::sermo_recv(sermo).expect("expected event list item");
    assert_eq!(item.status, FrameStatus::Item);
    let done = frame::sermo_recv(sermo).expect("expected Done terminal");
    assert_eq!(done.status, FrameStatus::Done);
    let Valor::Lista(events) = item.data else {
        panic!("expected Lista reply, got {:?}", item.data);
    };
    events
}

fn recv_error_facts(sermo: &mut frame::Sermo) -> (String, String) {
    let err = frame::sermo_recv(sermo).expect("expected error terminal");
    assert_eq!(err.status, FrameStatus::Error, "got {:?}", err);
    let Valor::Tabula(facts) = err.data else {
        panic!("expected fault facts map, got {:?}", err.data);
    };
    let kind = match facts.get("kind") {
        Some(Valor::Textus(k)) => k.clone(),
        other => panic!("expected fault kind, got {other:?}"),
    };
    let path = match facts.get("path") {
        Some(Valor::Textus(p)) => p.clone(),
        other => panic!("expected fault path, got {other:?}"),
    };
    (kind, path)
}

fn wait_for_condition(timeout: Duration, label: &str, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {label}");
        thread::sleep(Duration::from_millis(2));
    }
}

static GLOBAL_TEST_LOCK: Mutex<()> = Mutex::new(());

fn wait_until_buffered(listener_id: i64) {
    let ws = WaitSet::new();
    let (key, notifier) = ws.register_with_notifier(SourceId(1)).expect("register");
    let mut ready = Vec::new();
    match faber_leaf::http::subscribe_listener_readiness(
        listener_id,
        SubscriptionMode::OneShot,
        WakeTarget::WaitSet(notifier),
    ) {
        RegisterStatus::Ready(_) => {}
        RegisterStatus::Armed(lease) => {
            let status = ws.wait_timeout(Duration::from_secs(2), 1, &mut ready);
            let _was_live = faber_leaf::http::cancel_listener_readiness(listener_id, lease);
            assert!(
                matches!(status, WaitStatus::Ready(1)),
                "event did not arrive"
            );
        }
        other => panic!("unexpected register status: {other:?}"),
    }
    ws.cancel(key);
}

#[test]
fn http_wait_immediate_delayed_timeout_and_validation() {
    let _guard = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let before = global_stats();
    let (listener_id, port) = bind_listener();

    // 1. Opener validation preserved (no registration, no lease leak).
    let (mut bad_srv, _) = start_wait_request(
        "http:server_next_events",
        Valor::Lista(vec![Valor::Textus("not-an-id".to_owned())]),
    );
    let (kind, _) = recv_error_facts(&mut bad_srv);
    assert_eq!(kind, "InvalidArgument");

    let (mut bad_cli, _) = start_wait_request(
        "http:client_next_events",
        Valor::Lista(vec![Valor::Numerus(1), Valor::Numerus(100)]),
    );
    let (kind, _) = recv_error_facts(&mut bad_cli);
    assert_eq!(kind, "InvalidArgument");

    // 2. Immediate reply on buffered event (canonical route spelling).
    let _req1 = send_http_get(port, "/immediate");
    wait_until_buffered(listener_id);
    let (mut immediate, _) = start_wait_request(
        "faber:http/server_next_events",
        opener_triple(listener_id, 2000, 8),
    );
    let events = recv_event_list(&mut immediate);
    assert_eq!(events.len(), 1, "expected 1 buffered event");

    // 3. Delayed reply delivered through retained ResponseSender on single driver.
    let (mut delayed, _) = start_wait_request(
        "http:server_next_events",
        opener_triple(listener_id, 3000, 8),
    );
    assert!(!delayed.released(), "empty queue must park the wait");
    wait_for_condition(
        Duration::from_secs(1),
        "delayed registration active",
        || {
            let s = global_stats();
            s.active_registrations >= 1 && s.active_leases >= 1 && s.worker_threads == 1
        },
    );
    let started = Instant::now();
    let _req2 = send_http_get(port, "/delayed");
    let events = recv_event_list(&mut delayed);
    assert_eq!(events.len(), 1, "expected 1 delayed event");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "delayed reply must wake promptly instead of timing out"
    );

    // 4. Timeout returns empty list cleanly with zero residual leases.
    let timeout_start = Instant::now();
    let (mut timed_out, _) =
        start_wait_request("http:server_next_events", opener_triple(listener_id, 50, 8));
    let events = recv_event_list(&mut timed_out);
    assert!(events.is_empty(), "timeout must deliver empty event list");
    assert!(timeout_start.elapsed() >= Duration::from_millis(40));

    wait_for_condition(Duration::from_secs(1), "zero residual leases", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });
    let after = global_stats();
    assert_eq!(after.worker_threads, 1);
    assert!(after.total_submitted >= before.total_submitted + 5);
    assert!(after.immediate_completions >= before.immediate_completions + 3);
    assert!(after.delayed_completions >= before.delayed_completions + 1);
    assert!(after.timeout_completions >= before.timeout_completions + 1);
    stop_listener(listener_id);
}

#[test]
fn http_wait_cancel_race_abandoned_and_closed_sources() {
    let _guard = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let (listener_id, port) = bind_listener();

    // 1. Deterministic cancel before delivery preserves queued event and leaves zero leases.
    let (mut cancelled, cancel_token) = start_wait_request(
        "http:server_next_events",
        opener_triple(listener_id, 5000, 8),
    );
    wait_for_condition(Duration::from_secs(1), "wait parked before cancel", || {
        let s = global_stats();
        s.active_registrations == 1 && s.active_leases == 1
    });
    cancel_token.cancel();
    let frame = frame::sermo_recv(&mut cancelled).expect("cancel terminal");
    assert_eq!(frame.status, FrameStatus::Cancel);
    wait_for_condition(Duration::from_secs(1), "cancelled lease cleaned up", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });

    // 2. Cancellation racing delivery across 20 rounds: always either Cancel or complete (Item, Done).
    for round in 0..20 {
        let (mut sermo, cancel_token) = start_wait_request(
            "http:server_next_events",
            opener_triple(listener_id, 2000, 8),
        );
        let barrier = Arc::new(Barrier::new(2));
        let b2 = Arc::clone(&barrier);
        let cancel_thread = thread::spawn(move || {
            b2.wait();
            cancel_token.cancel();
        });
        barrier.wait();
        let _stream = send_http_get(port, &format!("/race-{round}"));
        cancel_thread.join().expect("cancel thread join");

        let first = frame::sermo_recv(&mut sermo).expect("first frame");
        match first.status {
            FrameStatus::Cancel => {}
            FrameStatus::Item => {
                let second = frame::sermo_recv(&mut sermo).expect("terminal after item");
                assert!(
                    matches!(second.status, FrameStatus::Done | FrameStatus::Cancel),
                    "round {round}: item must terminate with Done or Cancel (cancellation precedence), got {:?}",
                    second.status
                );
            }
            other => panic!("round {round}: unexpected status {other:?}"),
        }
        // Drain any event left untouched by a winning cancellation.
        let (mut drain, _) =
            start_wait_request("http:server_next_events", opener_triple(listener_id, 0, 16));
        drop(recv_event_list(&mut drain));
    }
    wait_for_condition(Duration::from_secs(1), "post-race leases drained", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });

    // 3. Abandoned receive (SermoRecvFuture dropped while parked) on a fresh idle listener.
    let (idle_listener_id, _) = bind_listener();
    let mut abandoned =
        frame::sermo_open_with_dispatch("http:server_next_events", Arc::new(LeafDispatch));
    frame::sermo_set_opener(&mut abandoned, opener_triple(idle_listener_id, 5000, 8));
    let waker = noop_waker();
    let mut cx = Context::from_waker(&waker);
    let abandon_start = Instant::now();
    {
        let mut fut = Box::pin(frame::sermo_recv_async(&mut abandoned));
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        wait_for_condition(Duration::from_secs(1), "abandoned wait parked", || {
            let s = global_stats();
            s.active_registrations == 1 && s.active_leases == 1
        });
    }
    wait_for_condition(Duration::from_secs(1), "abandoned wait retired", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });
    assert!(
        abandon_start.elapsed() < Duration::from_secs(1),
        "abandoned receive must release lease immediately, not wait for timeout"
    );

    // 4. Closed client pool wakes parked waiter immediately with Closed error.
    let pool_id = open_pool();
    let (mut pool_wait, _) = start_wait_request(
        "faber:http/client_next_events",
        opener_triple(pool_id, 5000, 8),
    );
    wait_for_condition(Duration::from_secs(1), "pool wait parked", || {
        let s = global_stats();
        s.active_registrations == 1 && s.active_leases == 1
    });
    let close_start = Instant::now();
    close_pool(pool_id);
    let (kind, path) = recv_error_facts(&mut pool_wait);
    assert_eq!(kind, "Closed");
    assert_eq!(path, "", "LeafError::closed carries empty path");
    assert!(close_start.elapsed() < Duration::from_secs(1));

    // 5. Closed server listener wakes parked waiter immediately with Closed error.
    let (mut listener_wait, _) = start_wait_request(
        "http:server_next_events",
        opener_triple(idle_listener_id, 5000, 8),
    );
    wait_for_condition(Duration::from_secs(1), "listener wait parked", || {
        let s = global_stats();
        s.active_registrations == 1 && s.active_leases == 1
    });
    let stop_start = Instant::now();
    stop_listener(idle_listener_id);
    let (kind, _) = recv_error_facts(&mut listener_wait);
    assert_eq!(kind, "Closed");
    assert!(stop_start.elapsed() < Duration::from_secs(1));

    stop_listener(listener_id);

    wait_for_condition(Duration::from_secs(1), "final residual leases zero", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });
}

#[test]
fn http_wait_simultaneous_unrelated_sources_bounded_worker_and_peak_metrics() {
    // Use an isolated WaitDriver instance so concurrent tests never perturb
    // peak_registrations vs total_submitted reporting.
    let driver = WaitDriver::new().expect("create isolated WaitDriver");
    let mut listeners = Vec::new();
    let mut pools = Vec::new();
    for _ in 0..4 {
        listeners.push(bind_listener());
        pools.push(open_pool());
    }

    let mut total_submitted = 0u64;
    let deadline = Some(Instant::now() + Duration::from_secs(5));

    // Wave 1: 8 unrelated simultaneous parked waits (4 listeners + 4 pools).
    let mut listener_waits = Vec::new();
    for &(id, _) in &listeners {
        let (sermo, responses, cancel) = frame::test_response_sender("http:server_next_events");
        driver.enqueue(
            QueueSource::HttpListener(id),
            8,
            deadline,
            responses,
            cancel.clone(),
        );
        total_submitted += 1;
        listener_waits.push((sermo, cancel));
    }
    let mut pool_waits = Vec::new();
    for &pool_id in &pools {
        let (sermo, responses, cancel) = frame::test_response_sender("http:client_next_events");
        driver.enqueue(
            QueueSource::HttpClientPool(pool_id),
            8,
            deadline,
            responses,
            cancel.clone(),
        );
        total_submitted += 1;
        pool_waits.push((sermo, cancel));
    }

    let mid = driver.stats();
    assert_eq!(mid.worker_threads, 1, "bounded to 1 shared driver worker");
    assert_eq!(mid.active_registrations, 8);
    assert_eq!(mid.active_leases, 8);
    assert_eq!(mid.peak_registrations, 8);

    // Complete out of order across unrelated listeners and pools.
    close_pool(pools[2]);
    let (kind, _) = recv_error_facts(&mut pool_waits[2].0);
    assert_eq!(kind, "Closed");

    let _req_l1 = send_http_get(listeners[1].1, "/wave1-l1");
    assert_eq!(recv_event_list(&mut listener_waits[1].0).len(), 1);

    listener_waits[3].1.cancel();
    assert_eq!(
        frame::sermo_recv(&mut listener_waits[3].0)
            .expect("cancel frame")
            .status,
        FrameStatus::Cancel
    );

    close_pool(pools[0]);
    assert_eq!(recv_error_facts(&mut pool_waits[0].0).0, "Closed");

    let _req_l0 = send_http_get(listeners[0].1, "/wave1-l0");
    assert_eq!(recv_event_list(&mut listener_waits[0].0).len(), 1);

    pool_waits[1].1.cancel();
    assert_eq!(
        frame::sermo_recv(&mut pool_waits[1].0)
            .expect("cancel frame")
            .status,
        FrameStatus::Cancel
    );
    close_pool(pools[1]);

    stop_listener(listeners[2].0);
    assert_eq!(recv_error_facts(&mut listener_waits[2].0).0, "Closed");

    close_pool(pools[3]);
    assert_eq!(recv_error_facts(&mut pool_waits[3].0).0, "Closed");

    // Wave 2: 4 more sequential waits on a dedicated listener so
    // total_submitted > peak_registrations and Wave 1 disconnects cannot mix in.
    let (wave2_listener, wave2_port) = bind_listener();
    let mut wave2_streams = Vec::new();
    for i in 0..4 {
        let (mut sermo, responses, cancel) = frame::test_response_sender("http:server_next_events");
        let path = format!("/wave2-{i}");
        driver.enqueue(
            QueueSource::HttpListener(wave2_listener),
            8,
            Some(Instant::now() + Duration::from_secs(2)),
            responses,
            cancel,
        );
        total_submitted += 1;
        wave2_streams.push(send_http_get(wave2_port, &path));
        assert_eq!(recv_event_list(&mut sermo).len(), 1);
    }
    drop(wave2_streams);
    stop_listener(wave2_listener);

    wait_for_condition(Duration::from_secs(1), "all wave leases retired", || {
        let s = driver.stats();
        s.active_registrations == 0 && s.active_leases == 0
    });
    let final_stats = driver.stats();
    assert_eq!(final_stats.worker_threads, 1);
    assert_eq!(final_stats.total_registered, total_submitted);
    assert_eq!(final_stats.peak_registrations, 8);
    assert_eq!(final_stats.peak_leases, 8);
    assert_eq!(final_stats.active_registrations, 0);
    assert_eq!(final_stats.active_leases, 0);
    assert_eq!(final_stats.delayed_completions, 6);
    assert_eq!(final_stats.closed_completions, 4);
    assert_eq!(final_stats.cancelled_completions, 2);
    eprintln!(
        "LEAF_WAIT_METRICS worker_threads={} total_submitted={} total_registered={} peak_registrations={} peak_leases={} active_registrations={} active_leases={} delayed={} closed={} cancelled={}",
        final_stats.worker_threads,
        total_submitted,
        final_stats.total_registered,
        final_stats.peak_registrations,
        final_stats.peak_leases,
        final_stats.active_registrations,
        final_stats.active_leases,
        final_stats.delayed_completions,
        final_stats.closed_completions,
        final_stats.cancelled_completions,
    );

    stop_listener(listeners[0].0);
    stop_listener(listeners[1].0);
    stop_listener(listeners[3].0);
}

#[test]
fn retained_wait_route_parsing_preserves_defaults_and_polling() {
    use super::{MeshReadinessFilter, ParsedSource, WaitTimeout, parse_wait_request};
    use faber_leaf::Arg;

    let mesh = parse_wait_request("mesh:next_events", &[Arg::Int(7), Arg::Int(-1)])
        .expect("negative timeout means no deadline");
    assert!(matches!(
        mesh.source,
        ParsedSource::MeshNode(7, MeshReadinessFilter::General)
    ));
    assert_eq!(mesh.timeout, WaitTimeout::Infinite);
    assert_eq!(mesh.max_events, 128);

    let channel = parse_wait_request("channel:next_events", &[Arg::Int(3)])
        .expect("positive channel timeout parks");
    assert_eq!(channel.timeout, WaitTimeout::Millis(3));
    assert_eq!(channel.max_events, 64);

    let process = parse_wait_request("processus:pool_next_events", &[Arg::Int(2)])
        .expect("positive pool timeout parks");
    assert_eq!(process.timeout, WaitTimeout::Millis(2));
    assert_eq!(process.max_events, 64);

    assert!(parse_wait_request("channel:next_events", &[Arg::Int(0)]).is_none());
}

#[test]
fn retained_wait_routes_share_driver_and_retire_attached_sources() {
    let _guard = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let before = global_stats();
    let (listener_id, _) = bind_listener();
    let pool_id = open_pool();
    let Reply::Int(mesh_id) = faber_leaf::serve(
        "mesh:start_node",
        &[
            Arg::Int(4748),
            Arg::Str("tcp://127.0.0.1:0".to_owned()),
            Arg::Strs(Vec::new()),
        ],
    )
    .expect("mesh:start_node route")
    .expect("start mesh node") else {
        panic!("expected mesh handle");
    };

    let (mut http_listener, _) = start_wait_request(
        "http:server_next_events",
        opener_triple(listener_id, 5000, 8),
    );
    let (mut http_pool, _) =
        start_wait_request("http:client_next_events", opener_triple(pool_id, 5000, 8));
    let (mut channel, channel_cancel) = start_wait_request(
        "channel:next_events",
        Valor::Lista(vec![Valor::Numerus(-1), Valor::Numerus(64)]),
    );
    let (mut mesh, _) = start_wait_request(
        "mesh:next_events",
        Valor::Lista(vec![
            Valor::Numerus(mesh_id),
            Valor::Numerus(-1),
            Valor::Numerus(128),
            Valor::Bivalens(true),
        ]),
    );
    let (mut process, _) = start_wait_request(
        "processus:pool_next_events",
        Valor::Lista(vec![Valor::Numerus(-1), Valor::Numerus(64)]),
    );

    wait_for_condition(Duration::from_secs(2), "five attached waits parked", || {
        let stats = global_stats();
        stats.worker_threads == 1
            && stats.active_registrations == before.active_registrations + 5
            && stats.active_leases == before.active_leases + 5
    });

    channel_cancel.cancel();
    assert_eq!(
        frame::sermo_recv(&mut channel)
            .expect("cancelled channel wait")
            .status,
        FrameStatus::Cancel
    );
    wait_for_condition(Duration::from_secs(1), "channel lease retired", || {
        let stats = global_stats();
        stats.active_registrations == before.active_registrations + 4
            && stats.active_leases == before.active_leases + 4
    });

    let stopped = faber_leaf::serve("mesh:stop_node", &[Arg::Int(mesh_id)])
        .expect("mesh:stop_node route")
        .expect("stop mesh node");
    assert_eq!(stopped, Reply::Bool(true));
    wait_for_condition(Duration::from_secs(1), "mesh wait closed", || {
        global_stats().active_registrations == before.active_registrations + 3
    });
    let events = recv_event_list(&mut mesh);
    assert_eq!(events.len(), 1, "attached mesh wait must drain shutdown");
    let Valor::Tabula(fields) = &events[0] else {
        panic!("expected mesh event map, got {:?}", events[0]);
    };
    assert_eq!(
        fields.fields().get("kind"),
        Some(&Valor::Textus("shutdown".to_owned()))
    );

    assert_eq!(
        faber_leaf::serve("processus:pool_shutdown", &[Arg::Bool(true)]),
        Some(Ok(Reply::Unit))
    );
    wait_for_condition(Duration::from_secs(1), "process pool wait closed", || {
        global_stats().active_registrations == before.active_registrations + 2
    });
    assert!(recv_event_list(&mut process).is_empty());
    close_pool(pool_id);
    wait_for_condition(Duration::from_secs(1), "HTTP pool wait closed", || {
        global_stats().active_registrations == before.active_registrations + 1
    });
    assert_eq!(recv_error_facts(&mut http_pool).0, "Closed");
    stop_listener(listener_id);
    assert_eq!(recv_error_facts(&mut http_listener).0, "Closed");

    wait_for_condition(
        Duration::from_secs(2),
        "all attached registrations retired",
        || {
            let stats = global_stats();
            stats.active_registrations == before.active_registrations
                && stats.active_leases == before.active_leases
                && stats.worker_threads == 1
        },
    );
}
