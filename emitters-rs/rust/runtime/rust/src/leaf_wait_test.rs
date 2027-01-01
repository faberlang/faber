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

fn channel_listen(name: &str, managed: bool) -> String {
    let Reply::Bool(true) = faber_leaf::serve(
        "channel:listen",
        &[
            Arg::Str(name.to_owned()),
            Arg::Str("tcp://127.0.0.1:0".to_owned()),
            Arg::Bool(true),
            Arg::Bool(managed),
        ],
    )
    .expect("channel:listen route")
    .expect("listen channel") else {
        panic!("expected true from channel:listen");
    };
    let Reply::Str(addr) = faber_leaf::serve("channel:listener_addr", &[Arg::Str(name.to_owned())])
        .expect("channel:listener_addr route")
        .expect("channel listener addr")
    else {
        panic!("expected listener addr string");
    };
    addr
}

fn channel_connect(peer: &str, addr: &str) {
    let Reply::Bool(true) = faber_leaf::serve(
        "channel:connect",
        &[Arg::Str(peer.to_owned()), Arg::Str(addr.to_owned())],
    )
    .expect("channel:connect route")
    .expect("connect channel peer") else {
        panic!("expected true from channel:connect");
    };
}

fn channel_open(peer: &str, route: &str) -> i64 {
    let Reply::Int(stream_id) = faber_leaf::serve(
        "channel:open",
        &[
            Arg::Str(peer.to_owned()),
            Arg::Str(route.to_owned()),
            Arg::Str("ping".to_owned()),
        ],
    )
    .expect("channel:open route")
    .expect("open channel stream") else {
        panic!("expected stream id");
    };
    stream_id
}

fn mesh_start_node(node_id: i64, route: &str) -> (i64, String) {
    let Reply::Int(handle_id) = faber_leaf::serve(
        "mesh:start_node",
        &[
            Arg::Int(node_id),
            Arg::Str("tcp://127.0.0.1:0".to_owned()),
            Arg::Str(route.to_owned()),
        ],
    )
    .expect("mesh:start_node route")
    .expect("start mesh node") else {
        panic!("expected mesh handle id");
    };
    let Reply::Str(addr) = faber_leaf::serve("mesh:addr", &[Arg::Int(handle_id)])
        .expect("mesh:addr route")
        .expect("mesh addr")
    else {
        panic!("expected mesh addr");
    };
    (handle_id, addr)
}

fn mesh_add_link(handle_id: i64, peer_id: i64, addr: &str) {
    let Reply::Bool(true) = faber_leaf::serve(
        "mesh:add_link",
        &[
            Arg::Int(handle_id),
            Arg::Int(peer_id),
            Arg::Str(addr.to_owned()),
        ],
    )
    .expect("mesh:add_link route")
    .expect("add mesh link") else {
        panic!("expected true from mesh:add_link");
    };
}

fn wait_for_mesh_route(handle_id: i64, route: &str) {
    wait_for_condition(Duration::from_secs(5), "mesh route convergence", || {
        let Some(Ok(Reply::Map(doc))) = faber_leaf::serve("mesh:routes", &[Arg::Int(handle_id)])
        else {
            return false;
        };
        let Some((_, Reply::List(rows))) = doc.iter().find(|(k, _)| k == "routes") else {
            return false;
        };
        rows.iter().any(|row| {
            let Reply::Map(fields) = row else {
                return false;
            };
            fields
                .iter()
                .any(|(k, v)| k == "route" && matches!(v, Reply::Str(s) if s == route))
        })
    });
}

fn event_kind(valor: &Valor) -> Option<&str> {
    let Valor::Tabula(fields) = valor else {
        return None;
    };
    match fields.get("kind") {
        Some(Valor::Textus(kind)) => Some(kind.as_str()),
        _ => None,
    }
}

fn event_str<'a>(valor: &'a Valor, key: &str) -> Option<&'a str> {
    let Valor::Tabula(fields) = valor else {
        return None;
    };
    match fields.get(key) {
        Some(Valor::Textus(val)) => Some(val.as_str()),
        _ => None,
    }
}

#[test]
fn parse_wait_request_and_deadline_helpers_cover_all_five_routes() {
    assert!(is_wait_route("http:server_next_events"));
    assert!(is_wait_route("http:client_next_events"));
    assert!(is_wait_route("channel:next_events"));
    assert!(is_wait_route("mesh:next_events"));
    assert!(is_wait_route("processus:pool_next_events"));
    assert!(!is_wait_route("http:get"));

    // Channel defaults, infinite timeout, zero timeout, and invalid types.
    let ch_default = parse_wait_request("channel:next_events", &[]).expect("channel default");
    assert_eq!(
        ch_default.source,
        QueueSource::Channel(ChannelReadinessFilter::Unmanaged)
    );
    assert_eq!(ch_default.timeout, WaitTimeout::Millis(100));
    assert_eq!(ch_default.max_events, 64);

    let ch_named = parse_wait_request(
        "channel:next_events",
        &[Arg::Int(-1), Arg::Int(0), Arg::Str("alpha".to_owned())],
    )
    .expect("channel named infinite");
    assert_eq!(
        ch_named.source,
        QueueSource::Channel(ChannelReadinessFilter::Listener("alpha".to_owned()))
    );
    assert_eq!(ch_named.timeout, WaitTimeout::Infinite);
    assert_eq!(ch_named.max_events, 64);

    assert!(parse_wait_request("channel:next_events", &[Arg::Int(0)]).is_none());
    assert!(parse_wait_request("channel:next_events", &[Arg::Str("bad".to_owned())]).is_none());
    assert!(parse_wait_request("channel:next_events", &[Arg::Int(10), Arg::Bool(true)]).is_none());
    assert!(
        parse_wait_request(
            "channel:next_events",
            &[Arg::Int(10), Arg::Int(8), Arg::Int(5)]
        )
        .is_none()
    );
    assert!(
        parse_wait_request("channel:next_events", &[Arg::Strs(vec!["bad".to_owned()])]).is_none()
    );

    // Mesh defaults, infinite timeout, zero timeout, and invalid types.
    let mesh_default =
        parse_wait_request("mesh:next_events", &[Arg::Int(7)]).expect("mesh default");
    assert_eq!(
        mesh_default.source,
        QueueSource::MeshNode {
            handle_id: 7,
            filter: MeshReadinessFilter::General,
        }
    );
    assert_eq!(mesh_default.timeout, WaitTimeout::Millis(50));
    assert_eq!(mesh_default.max_events, 128);

    let mesh_srv = parse_wait_request(
        "mesh:next_events",
        &[Arg::Int(7), Arg::Int(-5), Arg::Nil, Arg::Bool(true)],
    )
    .expect("mesh server_only infinite");
    assert_eq!(
        mesh_srv.source,
        QueueSource::MeshNode {
            handle_id: 7,
            filter: MeshReadinessFilter::ServerOnly,
        }
    );
    assert_eq!(mesh_srv.timeout, WaitTimeout::Infinite);
    assert_eq!(mesh_srv.max_events, 128);

    assert!(parse_wait_request("mesh:next_events", &[Arg::Int(7), Arg::Int(0)]).is_none());
    assert!(parse_wait_request("mesh:next_events", &[Arg::Str("bad".to_owned())]).is_none());
    assert!(
        parse_wait_request(
            "mesh:next_events",
            &[Arg::Int(7), Arg::Int(10), Arg::Int(8), Arg::Int(1)]
        )
        .is_none()
    );

    // Process pool defaults, infinite timeout, zero timeout, and invalid types.
    let pool_default = parse_wait_request("processus:pool_next_events", &[]).expect("pool default");
    assert_eq!(pool_default.source, QueueSource::ProcessPool);
    assert_eq!(pool_default.timeout, WaitTimeout::Millis(100));
    assert_eq!(pool_default.max_events, 64);

    let pool_inf = parse_wait_request("processus:pool_next_events", &[Arg::Int(-1), Arg::Int(12)])
        .expect("pool infinite");
    assert_eq!(pool_inf.timeout, WaitTimeout::Infinite);
    assert_eq!(pool_inf.max_events, 12);

    assert!(parse_wait_request("processus:pool_next_events", &[Arg::Int(0)]).is_none());
    assert!(parse_wait_request("processus:pool_next_events", &[Arg::Bool(false)]).is_none());
    assert!(
        parse_wait_request(
            "processus:pool_next_events",
            &[Arg::Int(10), Arg::Str("x".to_owned())]
        )
        .is_none()
    );

    // Deadline ordering helper.
    let now = Instant::now();
    let later = now + Duration::from_secs(5);
    assert!(is_earlier_deadline(None, Some(now)));
    assert!(is_earlier_deadline(Some(later), Some(now)));
    assert!(!is_earlier_deadline(Some(now), Some(later)));
    assert!(!is_earlier_deadline(Some(now), None));
    assert!(!is_earlier_deadline(None, None));
}

#[test]
fn channel_wait_filters_timeout_infinite_cancel_and_reset() {
    let _guard = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    faber_leaf::channel::reset_handles();

    // 1. Validation delegated cleanly to faber_leaf.
    let (mut bad_timeout, _) = start_wait_request(
        "channel:next_events",
        Valor::Lista(vec![Valor::Textus("oops".to_owned())]),
    );
    assert_eq!(recv_error_facts(&mut bad_timeout).0, "InvalidArgument");

    let (mut bad_listener, _) = start_wait_request(
        "channel:next_events",
        Valor::Lista(vec![
            Valor::Numerus(50),
            Valor::Numerus(8),
            Valor::Numerus(9),
        ]),
    );
    assert_eq!(recv_error_facts(&mut bad_listener).0, "InvalidArgument");

    // 2. Named managed listener filter vs unmanaged filter isolation & delayed wake.
    let alpha_addr = channel_listen("alpha", true);
    let beta_addr = channel_listen("beta", false);
    channel_connect("to_alpha", &alpha_addr);
    channel_connect("to_beta", &beta_addr);

    let (mut alpha_wait, _) = start_wait_request(
        "faber:channel/next_events",
        Valor::Lista(vec![
            Valor::Numerus(5000),
            Valor::Numerus(8),
            Valor::Textus("alpha".to_owned()),
        ]),
    );
    let (mut unmanaged_wait, _) = start_wait_request(
        "channel:next_events",
        Valor::Lista(vec![Valor::Numerus(5000), Valor::Numerus(8), Valor::Nihil]),
    );
    wait_for_condition(Duration::from_secs(1), "both channel waits parked", || {
        let s = global_stats();
        s.active_registrations == 2 && s.active_leases == 2 && s.worker_threads == 1
    });

    let _s1 = channel_open("to_alpha", "svc:alpha");
    let alpha_events = recv_event_list(&mut alpha_wait);
    assert_eq!(alpha_events.len(), 1);
    assert_eq!(event_kind(&alpha_events[0]), Some("inbound_open"));
    assert_eq!(event_str(&alpha_events[0], "listener"), Some("alpha"));
    assert!(
        !unmanaged_wait.released(),
        "managed listener open must not wake unmanaged wait"
    );

    let _s2 = channel_open("to_beta", "svc:beta");
    let unmanaged_events = recv_event_list(&mut unmanaged_wait);
    assert_eq!(unmanaged_events.len(), 1);
    assert_eq!(event_kind(&unmanaged_events[0]), Some("inbound_open"));
    assert_eq!(event_str(&unmanaged_events[0], "listener"), Some("beta"));

    // 3. Finite timeout returns empty list cleanly.
    let timeout_start = Instant::now();
    let (mut timed_out, _) = start_wait_request(
        "channel:next_events",
        Valor::Lista(vec![Valor::Numerus(50), Valor::Numerus(8)]),
    );
    assert!(recv_event_list(&mut timed_out).is_empty());
    assert!(timeout_start.elapsed() >= Duration::from_millis(40));

    // 4. Negative infinite timeout + cancellation releases lease immediately.
    let (mut inf_cancel, cancel_token) = start_wait_request(
        "channel:next_events",
        Valor::Lista(vec![Valor::Numerus(-1), Valor::Numerus(8)]),
    );
    wait_for_condition(
        Duration::from_secs(1),
        "infinite channel wait parked",
        || {
            let s = global_stats();
            s.active_registrations == 1 && s.active_leases == 1
        },
    );
    cancel_token.cancel();
    assert_eq!(
        frame::sermo_recv(&mut inf_cancel)
            .expect("cancel frame")
            .status,
        FrameStatus::Cancel
    );
    wait_for_condition(Duration::from_secs(1), "channel cancel cleaned up", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });

    // 5. Singleton reset wakes parked infinite waiter with Ok(empty list), not Closed error.
    // First clear open streams from step 2 so reset_all() exercises clear_with_wakes()
    // without racing an `inbound_cancel` event from drop_server_client().
    faber_leaf::channel::reset_handles();
    let (mut reset_wait, _) = start_wait_request(
        "channel:next_events",
        Valor::Lista(vec![Valor::Numerus(-1), Valor::Numerus(8)]),
    );
    wait_for_condition(Duration::from_secs(1), "reset channel wait parked", || {
        let s = global_stats();
        s.active_registrations == 1 && s.active_leases == 1
    });
    let reset_start = Instant::now();
    faber_leaf::channel::reset_handles();
    assert!(recv_event_list(&mut reset_wait).is_empty());
    assert!(reset_start.elapsed() < Duration::from_secs(1));

    wait_for_condition(Duration::from_secs(1), "channel leases zero", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });
}

#[test]
fn mesh_wait_filters_delayed_wake_stop_removed_and_cancel() {
    let _guard = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    faber_leaf::mesh::reset_handles();

    // 1. Validation delegated cleanly.
    let (mut bad_handle, _) = start_wait_request(
        "mesh:next_events",
        Valor::Lista(vec![Valor::Textus("bad".to_owned())]),
    );
    assert_eq!(recv_error_facts(&mut bad_handle).0, "InvalidArgument");

    let (h1, addr1) = mesh_start_node(1, "svc:ping");
    let (h2, addr2) = mesh_start_node(2, "svc:pong");
    mesh_add_link(h1, 2, &addr2);
    mesh_add_link(h2, 1, &addr1);
    wait_for_mesh_route(h1, "svc:pong");
    wait_for_mesh_route(h2, "svc:ping");

    // 2. General vs server_only filter isolation and delayed wake.
    let (mut srv_wait, _) = start_wait_request(
        "faber:mesh/next_events",
        Valor::Lista(vec![
            Valor::Numerus(h1),
            Valor::Numerus(5000),
            Valor::Numerus(16),
            Valor::Bivalens(true),
        ]),
    );
    let (mut gen_wait, _) = start_wait_request(
        "mesh:next_events",
        Valor::Lista(vec![
            Valor::Numerus(h1),
            Valor::Numerus(5000),
            Valor::Numerus(16),
            Valor::Bivalens(false),
        ]),
    );
    wait_for_condition(Duration::from_secs(1), "both mesh waits parked", || {
        let s = global_stats();
        s.active_registrations == 2 && s.active_leases == 2 && s.worker_threads == 1
    });

    // Unrouted call produces a client-side `reply` (`ok: false`, `error: "no_route"`): wakes General only.
    drop(faber_leaf::serve(
        "mesh:call_async",
        &[
            Arg::Int(h1),
            Arg::Int(10),
            Arg::Str("svc:does_not_exist".to_owned()),
            Arg::Str("x".to_owned()),
        ],
    ));
    let gen_events = recv_event_list(&mut gen_wait);
    assert_eq!(gen_events.len(), 1);
    assert_eq!(event_kind(&gen_events[0]), Some("reply"));
    assert_eq!(event_str(&gen_events[0], "error"), Some("no_route"));
    assert!(
        !srv_wait.released(),
        "client-side mesh reply must not wake server_only wait"
    );

    // Inbound call from h2 produces a server-side `request` event: wakes ServerOnly.
    drop(faber_leaf::serve(
        "mesh:call_async",
        &[
            Arg::Int(h2),
            Arg::Int(11),
            Arg::Str("svc:ping".to_owned()),
            Arg::Str("hello".to_owned()),
        ],
    ));
    let srv_events = recv_event_list(&mut srv_wait);
    assert_eq!(srv_events.len(), 1);
    assert_eq!(event_kind(&srv_events[0]), Some("request"));

    // 3. Infinite timeout + cancellation.
    let (mut inf_cancel, cancel_token) = start_wait_request(
        "mesh:next_events",
        Valor::Lista(vec![
            Valor::Numerus(h1),
            Valor::Numerus(-1),
            Valor::Numerus(16),
        ]),
    );
    wait_for_condition(Duration::from_secs(1), "infinite mesh wait parked", || {
        let s = global_stats();
        s.active_registrations == 1 && s.active_leases == 1
    });
    cancel_token.cancel();
    assert_eq!(
        frame::sermo_recv(&mut inf_cancel)
            .expect("cancel frame")
            .status,
        FrameStatus::Cancel
    );
    wait_for_condition(Duration::from_secs(1), "mesh cancel cleaned up", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });

    // 4. Stopping a node while parked wakes promptly; current faber_leaf::mesh
    // removes the node handle from NODES before calling handle.stop(), so
    // nonblocking_drain observes Unavailable rather than the queued shutdown event.
    let (mut stop_wait, _) = start_wait_request(
        "mesh:next_events",
        Valor::Lista(vec![
            Valor::Numerus(h1),
            Valor::Numerus(-1),
            Valor::Numerus(16),
        ]),
    );
    wait_for_condition(Duration::from_secs(1), "stop mesh wait parked", || {
        let s = global_stats();
        s.active_registrations == 1 && s.active_leases == 1
    });
    let stop_start = Instant::now();
    drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(h1)]));
    let stop_err = recv_error_facts(&mut stop_wait);
    assert_eq!(stop_err.0, "Unavailable");
    assert!(stop_start.elapsed() < Duration::from_secs(1));

    // 5. Removed-node error completes immediately on fast path.
    let (mut removed_wait, _) = start_wait_request(
        "mesh:next_events",
        Valor::Lista(vec![
            Valor::Numerus(h1),
            Valor::Numerus(5000),
            Valor::Numerus(16),
        ]),
    );
    assert_eq!(recv_error_facts(&mut removed_wait).0, "Unavailable");

    faber_leaf::mesh::reset_handles();
    wait_for_condition(Duration::from_secs(1), "mesh leases zero", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });
}

#[test]
fn process_pool_wait_delayed_timeout_infinite_cancel_and_shutdown() {
    let _guard = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    drop(faber_leaf::serve(
        "processus:pool_shutdown",
        &[Arg::Bool(true)],
    ));

    // 1. Validation delegated cleanly.
    let (mut bad_timeout, _) = start_wait_request(
        "processus:pool_next_events",
        Valor::Lista(vec![Valor::Bivalens(true)]),
    );
    assert_eq!(recv_error_facts(&mut bad_timeout).0, "InvalidArgument");

    // 2. Delayed wake on child output/exit.
    let (mut delayed, _) = start_wait_request(
        "faber:process/pool_next_events",
        Valor::Lista(vec![Valor::Numerus(5000), Valor::Numerus(16)]),
    );
    wait_for_condition(Duration::from_secs(1), "pool wait parked", || {
        let s = global_stats();
        s.active_registrations == 1 && s.active_leases == 1 && s.worker_threads == 1
    });
    let started = Instant::now();
    drop(faber_leaf::serve(
        "processus:pool_spawn",
        &[
            Arg::Str("lw-echo".to_owned()),
            Arg::Str("spec".to_owned()),
            Arg::Strs(vec![
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "sleep 0.04; echo ready".to_owned(),
            ]),
        ],
    ));
    let events = recv_event_list(&mut delayed);
    assert!(!events.is_empty(), "expected child output or exit event");
    assert!(started.elapsed() < Duration::from_secs(2));

    // Drain any remaining events from the short-lived child.
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        let Reply::List(more) =
            faber_leaf::serve("processus:pool_next_events", &[Arg::Int(0), Arg::Int(32)])
                .expect("pool_next_events route")
                .expect("drain pool")
        else {
            panic!("expected list");
        };
        if more.is_empty() {
            thread::sleep(Duration::from_millis(20));
            let Reply::List(after) =
                faber_leaf::serve("processus:pool_next_events", &[Arg::Int(0), Arg::Int(32)])
                    .expect("pool_next_events route")
                    .expect("drain pool")
            else {
                panic!("expected list");
            };
            if after.is_empty() {
                break;
            }
        }
    }

    // 3. Finite timeout returns empty list cleanly.
    let timeout_start = Instant::now();
    let (mut timed_out, _) = start_wait_request(
        "processus:pool_next_events",
        Valor::Lista(vec![Valor::Numerus(50), Valor::Numerus(16)]),
    );
    assert!(recv_event_list(&mut timed_out).is_empty());
    assert!(timeout_start.elapsed() >= Duration::from_millis(40));

    // 4. Negative infinite timeout + cancellation.
    let (mut inf_cancel, cancel_token) = start_wait_request(
        "processus:pool_next_events",
        Valor::Lista(vec![Valor::Numerus(-1), Valor::Numerus(16)]),
    );
    wait_for_condition(Duration::from_secs(1), "infinite pool wait parked", || {
        let s = global_stats();
        s.active_registrations == 1 && s.active_leases == 1
    });
    cancel_token.cancel();
    assert_eq!(
        frame::sermo_recv(&mut inf_cancel)
            .expect("cancel frame")
            .status,
        FrameStatus::Cancel
    );
    wait_for_condition(Duration::from_secs(1), "pool cancel cleaned up", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });

    // 5. pool_shutdown wakes parked infinite waiter with Ok(empty list).
    let (mut shutdown_wait, _) = start_wait_request(
        "processus:pool_next_events",
        Valor::Lista(vec![Valor::Numerus(-1), Valor::Numerus(16)]),
    );
    wait_for_condition(Duration::from_secs(1), "shutdown pool wait parked", || {
        let s = global_stats();
        s.active_registrations == 1 && s.active_leases == 1
    });
    let shutdown_start = Instant::now();
    drop(faber_leaf::serve(
        "processus:pool_shutdown",
        &[Arg::Bool(true)],
    ));
    assert!(recv_event_list(&mut shutdown_wait).is_empty());
    assert!(shutdown_start.elapsed() < Duration::from_secs(1));

    wait_for_condition(Duration::from_secs(1), "pool leases zero", || {
        let s = global_stats();
        s.active_registrations == 0 && s.active_leases == 0
    });
}

#[test]
fn mixed_five_source_waits_share_single_worker_and_drain_cleanly() {
    let _guard = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    faber_leaf::channel::reset_handles();
    faber_leaf::mesh::reset_handles();
    drop(faber_leaf::serve(
        "processus:pool_shutdown",
        &[Arg::Bool(true)],
    ));

    let driver = WaitDriver::new().expect("isolated WaitDriver");
    let (listener_id, listener_port) = bind_listener();
    let pool_id = open_pool();
    let ch_addr = channel_listen("mix_alpha", true);
    channel_connect("mix_peer", &ch_addr);
    let (m1, m1_addr) = mesh_start_node(11, "svc:mix_a");
    let (m2, m2_addr) = mesh_start_node(12, "svc:mix_b");
    mesh_add_link(m1, 12, &m2_addr);
    mesh_add_link(m2, 11, &m1_addr);
    wait_for_mesh_route(m1, "svc:mix_b");
    wait_for_mesh_route(m2, "svc:mix_a");

    let deadline = Some(Instant::now() + Duration::from_secs(5));

    let (mut http_srv, r1, c1) = frame::test_response_sender("http:server_next_events");
    driver.enqueue(QueueSource::HttpListener(listener_id), 8, deadline, r1, c1);

    let (mut http_cli, r2, c2) = frame::test_response_sender("http:client_next_events");
    driver.enqueue(QueueSource::HttpClientPool(pool_id), 8, deadline, r2, c2);

    let (mut ch_sermo, r3, c3) = frame::test_response_sender("channel:next_events");
    driver.enqueue(
        QueueSource::Channel(ChannelReadinessFilter::Listener("mix_alpha".to_owned())),
        8,
        None,
        r3,
        c3,
    );

    let (mut mesh_sermo, r4, c4) = frame::test_response_sender("mesh:next_events");
    driver.enqueue(
        QueueSource::MeshNode {
            handle_id: m1,
            filter: MeshReadinessFilter::ServerOnly,
        },
        16,
        None,
        r4,
        c4,
    );

    let (mut proc_sermo, r5, c5) = frame::test_response_sender("processus:pool_next_events");
    driver.enqueue(QueueSource::ProcessPool, 16, None, r5, c5);

    let mid = driver.stats();
    assert_eq!(mid.worker_threads, 1);
    assert_eq!(mid.active_registrations, 5);
    assert_eq!(mid.active_leases, 5);
    assert_eq!(mid.peak_registrations, 5);

    // Complete all 5 sources out of order on the single driver thread.
    drop(faber_leaf::serve(
        "mesh:call_async",
        &[
            Arg::Int(m2),
            Arg::Int(1),
            Arg::Str("svc:mix_a".to_owned()),
            Arg::Str("hi".to_owned()),
        ],
    ));
    assert_eq!(
        event_kind(&recv_event_list(&mut mesh_sermo)[0]),
        Some("request")
    );

    let _stream = channel_open("mix_peer", "svc:mix");
    assert_eq!(
        event_kind(&recv_event_list(&mut ch_sermo)[0]),
        Some("inbound_open")
    );

    drop(faber_leaf::serve(
        "processus:pool_spawn",
        &[
            Arg::Str("mix-proc".to_owned()),
            Arg::Str("spec".to_owned()),
            Arg::Strs(vec![
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "echo mix-done".to_owned(),
            ]),
        ],
    ));
    assert!(!recv_event_list(&mut proc_sermo).is_empty());

    close_pool(pool_id);
    assert_eq!(recv_error_facts(&mut http_cli).0, "Closed");

    let _req = send_http_get(listener_port, "/mixed");
    assert_eq!(recv_event_list(&mut http_srv).len(), 1);

    wait_for_condition(Duration::from_secs(1), "all mixed waits retired", || {
        let s = driver.stats();
        s.active_registrations == 0 && s.active_leases == 0
    });
    let after = driver.stats();
    assert_eq!(after.worker_threads, 1);
    assert_eq!(after.active_registrations, 0);
    assert_eq!(after.active_leases, 0);
    assert_eq!(after.peak_registrations, 5);
    assert_eq!(after.peak_leases, 5);
    assert_eq!(after.total_registered, 5);

    stop_listener(listener_id);
    faber_leaf::channel::reset_handles();
    faber_leaf::mesh::reset_handles();
    drop(faber_leaf::serve(
        "processus:pool_shutdown",
        &[Arg::Bool(true)],
    ));
}
