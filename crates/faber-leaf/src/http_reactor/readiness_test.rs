//! Integration tests for joint readiness waiting over HTTP listener and client pool queues.

use crate::error::LeafErrorKind;
use crate::http::{
    cancel_listener_readiness, cancel_pool_readiness, rearm_listener_readiness,
    rearm_pool_readiness, serve, subscribe_listener_readiness, subscribe_pool_readiness,
};
use crate::readiness::{
    ReadyEvent, RearmStatus, RegisterStatus, SourceId, SubscriptionLease, SubscriptionMode,
    WaitSet, WaitStatus, WakeReason, WakeSignal, WakeTarget,
};
use crate::value::{Arg, Reply};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const SRC_LISTENER: SourceId = SourceId(1);
const SRC_POOL: SourceId = SourceId(2);

fn call_ok(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .unwrap_or_else(|| panic!("missing route {route}"))
        .unwrap_or_else(|err| panic!("{route} failed: {err}"))
}

fn call_err_kind(route: &str, args: &[Arg]) -> LeafErrorKind {
    serve(route, args)
        .unwrap_or_else(|| panic!("missing route {route}"))
        .expect_err("expected route error")
        .kind()
}

fn bind_listener() -> (i64, u16) {
    let id = match call_ok(
        "http:server_bind",
        &[Arg::Map(vec![
            ("host".to_owned(), Arg::Str("127.0.0.1".to_owned())),
            ("port".to_owned(), Arg::Int(0)),
            ("workers".to_owned(), Arg::Int(1)),
        ])],
    ) {
        Reply::Int(v) => v,
        other => panic!("expected listener id, got {other:?}"),
    };
    let port = match call_ok("http:port", &[Arg::Int(id)]) {
        Reply::Int(p) => u16::try_from(p).unwrap(),
        other => panic!("expected port, got {other:?}"),
    };
    (id, port)
}

fn open_pool() -> i64 {
    match call_ok("http:client_open_pool", &[Arg::Nil]) {
        Reply::Int(v) => v,
        other => panic!("expected pool id, got {other:?}"),
    }
}

fn drain_events(
    route: &str,
    id: i64,
    timeout_ms: i64,
    max_events: i64,
) -> Vec<Vec<(String, Reply)>> {
    match call_ok(
        route,
        &[Arg::Int(id), Arg::Int(timeout_ms), Arg::Int(max_events)],
    ) {
        Reply::List(items) => items
            .into_iter()
            .map(|item| match item {
                Reply::Map(fields) => fields,
                other => panic!("expected event map, got {other:?}"),
            })
            .collect(),
        other => panic!("expected event list, got {other:?}"),
    }
}

fn field_str<'a>(fields: &'a [(String, Reply)], key: &str) -> &'a str {
    fields
        .iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| match v {
            Reply::Str(s) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing string field `{key}` in {fields:?}"))
}

fn field_int(fields: &[(String, Reply)], key: &str) -> i64 {
    fields
        .iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| match v {
            Reply::Int(n) => Some(*n),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing int field `{key}` in {fields:?}"))
}

fn field_bytes<'a>(fields: &'a [(String, Reply)], key: &str) -> &'a [u8] {
    fields
        .iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| match v {
            Reply::Bytes(b) => Some(b.as_slice()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing bytes field `{key}` in {fields:?}"))
}

fn read_http_request(stream: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        let n = stream.read(&mut chunk).unwrap();
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn read_http_response(stream: &mut TcpStream) -> Vec<u8> {
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut buf = Vec::new();
    let mut chunk = [0u8; 2048];
    let header_end = loop {
        let n = stream.read(&mut chunk).unwrap();
        assert!(n > 0, "unexpected EOF reading HTTP response headers");
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]);
    let content_length = head
        .lines()
        .find_map(|line| {
            let (name, val) = line.split_once(':')?;
            if name.eq_ignore_ascii_case("content-length") {
                val.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_length {
        let n = stream.read(&mut chunk).unwrap();
        assert!(n > 0, "unexpected EOF reading HTTP response body");
        buf.extend_from_slice(&chunk[..n]);
    }
    buf[header_end..header_end + content_length].to_vec()
}

fn send_http_get(port: u16, path: &str) -> TcpStream {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();
    stream
}

fn subscribe_persistent_waitset(
    wait_set: &WaitSet,
    source: SourceId,
    subscribe: impl FnOnce(WakeTarget) -> RegisterStatus,
) -> (crate::readiness::WaitKey, SubscriptionLease) {
    let (key, notifier) = wait_set
        .register_with_notifier(source)
        .expect("register wait key");
    let lease = match subscribe(WakeTarget::WaitSet(notifier)) {
        RegisterStatus::Armed(lease) => lease,
        RegisterStatus::Ready(Some(lease)) => {
            assert_eq!(wait_set.notify(key), crate::readiness::NotifyStatus::Queued);
            lease
        }
        other => panic!("unexpected register status: {other:?}"),
    };
    (key, lease)
}

#[derive(Default)]
struct RecordingSignal {
    events: Mutex<Vec<(SubscriptionLease, WakeReason)>>,
}

impl WakeSignal for RecordingSignal {
    fn wake(&self, lease: SubscriptionLease, reason: WakeReason) {
        self.events.lock().unwrap().push((lease, reason));
    }
}

#[test]
fn reverse_proxy_joint_wait_and_wakeup_comparison() {
    let _guard = crate::TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let delay = Duration::from_millis(120);

    // Spawn a controlled upstream server that replies after `delay` for /late-a and immediately for /late-b.
    let upstream = TcpListener::bind("127.0.0.1:0").unwrap();
    let upstream_port = upstream.local_addr().unwrap().port();
    let upstream_handle = thread::spawn(move || {
        for expected in 0..4 {
            let (mut sock, _) = upstream.accept().unwrap();
            let req = read_http_request(&mut sock);
            let is_delayed = req.contains("GET /late-a ");
            if is_delayed {
                thread::sleep(delay);
            }
            let body = if is_delayed {
                format!("upstream-late-{expected}")
            } else {
                format!("upstream-fast-{expected}")
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).unwrap();
            sock.flush().unwrap();
        }
    });

    // ---- Part 1: Joint WaitSet reverse proxy ----
    let (listener_id, proxy_port) = bind_listener();
    let pool_id = open_pool();
    let wait_set = WaitSet::new();
    let (listener_key, listener_lease) =
        subscribe_persistent_waitset(&wait_set, SRC_LISTENER, |target| {
            subscribe_listener_readiness(listener_id, SubscriptionMode::Persistent, target)
        });
    let (pool_key, pool_lease) = subscribe_persistent_waitset(&wait_set, SRC_POOL, |target| {
        subscribe_pool_readiness(pool_id, SubscriptionMode::Persistent, target)
    });

    let mut ready_buf: Vec<ReadyEvent> = Vec::new();
    let mut in_flight: std::collections::HashMap<i64, String> = std::collections::HashMap::new();
    let mut received_bodies: Vec<Vec<u8>> = Vec::new();
    let mut total_req_events = 0usize;
    let mut total_resp_events = 0usize;
    let mut total_closed_events = 0usize;

    // Phase A: Send downstream request immediately, upstream delays reply while listener is idle.
    let mut client_a = send_http_get(proxy_port, "/late-a");
    let mut wakeups_phase_a = 0u64;
    let mut saw_late_a_req = false;
    while received_bodies.is_empty() {
        ready_buf.clear();
        let status = wait_set.wait_timeout(Duration::from_secs(5), 8, &mut ready_buf);
        assert!(
            matches!(status, WaitStatus::Ready(_)),
            "unexpected status {status:?}"
        );
        if saw_late_a_req {
            wakeups_phase_a += 1;
        }
        for ev in ready_buf.drain(..) {
            if ev.source == SRC_LISTENER {
                let events = drain_events("http:server_next_events", listener_id, 0, 8);
                for event in events {
                    match field_str(&event, "kind") {
                        "request" => {
                            total_req_events += 1;
                            let req_id = field_str(&event, "id").to_owned();
                            let path = field_str(&event, "path").to_owned();
                            let url = format!("http://127.0.0.1:{upstream_port}{path}");
                            let upstream_id = match call_ok(
                                "http:client_start",
                                &[Arg::Int(pool_id), Arg::Str("GET".to_owned()), Arg::Str(url)],
                            ) {
                                Reply::Int(v) => v,
                                other => panic!("expected req id, got {other:?}"),
                            };
                            in_flight.insert(upstream_id, req_id);
                            saw_late_a_req = true;
                        }
                        "closed" => total_closed_events += 1,
                        other => panic!("unexpected listener event kind {other}"),
                    }
                }
                let still_ready = matches!(
                    rearm_listener_readiness(listener_id, listener_lease),
                    RearmStatus::Ready
                );
                wait_set.finish_turn(listener_key, still_ready);
            } else if ev.source == SRC_POOL {
                let events = drain_events("http:client_next_events", pool_id, 0, 8);
                for event in events {
                    match field_str(&event, "kind") {
                        "response" => {
                            total_resp_events += 1;
                            let upstream_id = field_int(&event, "req_id");
                            let status_code = field_int(&event, "status");
                            let body = field_bytes(&event, "body").to_vec();
                            let req_id = in_flight.remove(&upstream_id).expect("in-flight req");
                            call_ok(
                                "http:server_reply",
                                &[
                                    Arg::Str(req_id),
                                    Arg::Int(status_code),
                                    Arg::Nil,
                                    Arg::Bytes(body.clone()),
                                ],
                            );
                            received_bodies.push(body);
                        }
                        other => panic!("unexpected pool event kind {other}"),
                    }
                }
                let still_ready = matches!(
                    rearm_pool_readiness(pool_id, pool_lease),
                    RearmStatus::Ready
                );
                wait_set.finish_turn(pool_key, still_ready);
            }
        }
    }
    let body_a = read_http_response(&mut client_a);
    assert_eq!(body_a, b"upstream-late-0");
    assert_eq!(received_bodies[0], b"upstream-late-0");
    assert_eq!(
        wakeups_phase_a, 1,
        "expected single wakeup for late upstream reply"
    );

    // Phase B: Invert order — upstream pool is idle; delay downstream client request.
    let client_b_handle = thread::spawn(move || {
        thread::sleep(delay);
        let mut s = send_http_get(proxy_port, "/late-b");
        read_http_response(&mut s)
    });
    wait_set.reset_stats();
    let mut wakeups_until_req_b = 0u64;
    let mut saw_req_b = false;
    while received_bodies.len() < 2 {
        ready_buf.clear();
        let status = wait_set.wait_timeout(Duration::from_secs(5), 8, &mut ready_buf);
        assert!(
            matches!(status, WaitStatus::Ready(_)),
            "unexpected status {status:?}"
        );
        if !saw_req_b {
            wakeups_until_req_b += 1;
        }
        for ev in ready_buf.drain(..) {
            if ev.source == SRC_LISTENER {
                for event in drain_events("http:server_next_events", listener_id, 0, 8) {
                    match field_str(&event, "kind") {
                        "request" => {
                            total_req_events += 1;
                            saw_req_b = true;
                            let req_id = field_str(&event, "id").to_owned();
                            let path = field_str(&event, "path").to_owned();
                            let url = format!("http://127.0.0.1:{upstream_port}{path}");
                            let upstream_id = match call_ok(
                                "http:client_start",
                                &[Arg::Int(pool_id), Arg::Str("GET".to_owned()), Arg::Str(url)],
                            ) {
                                Reply::Int(v) => v,
                                other => panic!("expected req id, got {other:?}"),
                            };
                            in_flight.insert(upstream_id, req_id);
                        }
                        "closed" => total_closed_events += 1,
                        other => panic!("unexpected listener event kind {other}"),
                    }
                }
                let still_ready = matches!(
                    rearm_listener_readiness(listener_id, listener_lease),
                    RearmStatus::Ready
                );
                wait_set.finish_turn(listener_key, still_ready);
            } else if ev.source == SRC_POOL {
                for event in drain_events("http:client_next_events", pool_id, 0, 8) {
                    match field_str(&event, "kind") {
                        "response" => {
                            total_resp_events += 1;
                            let upstream_id = field_int(&event, "req_id");
                            let status_code = field_int(&event, "status");
                            let body = field_bytes(&event, "body").to_vec();
                            let req_id = in_flight.remove(&upstream_id).expect("in-flight req");
                            call_ok(
                                "http:server_reply",
                                &[
                                    Arg::Str(req_id),
                                    Arg::Int(status_code),
                                    Arg::Nil,
                                    Arg::Bytes(body.clone()),
                                ],
                            );
                            received_bodies.push(body);
                        }
                        other => panic!("unexpected pool event kind {other}"),
                    }
                }
                let still_ready = matches!(
                    rearm_pool_readiness(pool_id, pool_lease),
                    RearmStatus::Ready
                );
                wait_set.finish_turn(pool_key, still_ready);
            }
        }
    }
    let body_b = client_b_handle.join().unwrap();
    assert_eq!(body_b, b"upstream-fast-1");
    assert_eq!(received_bodies[1], b"upstream-fast-1");
    assert_eq!(
        wakeups_until_req_b, 1,
        "expected single wakeup for late downstream request"
    );
    let wait_set_idle_wakeups = (wakeups_phase_a - 1) + (wakeups_until_req_b - 1);
    assert_eq!(wait_set_idle_wakeups, 0);
    assert_eq!(total_req_events, 2);
    assert_eq!(total_resp_events, 2);
    assert!(in_flight.is_empty());

    call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
    call_ok("http:stop", &[Arg::Int(listener_id)]);

    // ---- Part 2: Baseline sequential timed polling (5ms alternating polls) ----
    let (poll_listener_id, poll_proxy_port) = bind_listener();
    let poll_pool_id = open_pool();
    let mut poll_client_a = send_http_get(poll_proxy_port, "/late-a");
    let mut poll_in_flight: std::collections::HashMap<i64, String> =
        std::collections::HashMap::new();
    let mut poll_received: Vec<Vec<u8>> = Vec::new();
    let mut poll_idle_calls = 0u64;
    let poll_start = Instant::now();
    let mut poll_req_events = 0usize;
    let mut poll_resp_events = 0usize;

    while poll_received.is_empty() && poll_start.elapsed() < Duration::from_secs(5) {
        let sev = drain_events("http:server_next_events", poll_listener_id, 5, 8);
        if sev.is_empty() {
            poll_idle_calls += 1;
        }
        for event in sev {
            if field_str(&event, "kind") == "request" {
                poll_req_events += 1;
                let req_id = field_str(&event, "id").to_owned();
                let path = field_str(&event, "path").to_owned();
                let url = format!("http://127.0.0.1:{upstream_port}{path}");
                let upstream_id = match call_ok(
                    "http:client_start",
                    &[
                        Arg::Int(poll_pool_id),
                        Arg::Str("GET".to_owned()),
                        Arg::Str(url),
                    ],
                ) {
                    Reply::Int(v) => v,
                    other => panic!("expected req id, got {other:?}"),
                };
                poll_in_flight.insert(upstream_id, req_id);
            }
        }
        let cev = drain_events("http:client_next_events", poll_pool_id, 5, 8);
        if cev.is_empty() {
            poll_idle_calls += 1;
        }
        for event in cev {
            if field_str(&event, "kind") == "response" {
                poll_resp_events += 1;
                let upstream_id = field_int(&event, "req_id");
                let status_code = field_int(&event, "status");
                let body = field_bytes(&event, "body").to_vec();
                let req_id = poll_in_flight.remove(&upstream_id).expect("in-flight req");
                call_ok(
                    "http:server_reply",
                    &[
                        Arg::Str(req_id),
                        Arg::Int(status_code),
                        Arg::Nil,
                        Arg::Bytes(body.clone()),
                    ],
                );
                poll_received.push(body);
            }
        }
    }
    assert_eq!(read_http_response(&mut poll_client_a), b"upstream-late-2");

    let poll_client_b_handle = thread::spawn(move || {
        thread::sleep(delay);
        let mut s = send_http_get(poll_proxy_port, "/late-b");
        read_http_response(&mut s)
    });
    while poll_received.len() < 2 && poll_start.elapsed() < Duration::from_secs(5) {
        let sev = drain_events("http:server_next_events", poll_listener_id, 5, 8);
        if sev.is_empty() {
            poll_idle_calls += 1;
        }
        for event in sev {
            if field_str(&event, "kind") == "request" {
                poll_req_events += 1;
                let req_id = field_str(&event, "id").to_owned();
                let path = field_str(&event, "path").to_owned();
                let url = format!("http://127.0.0.1:{upstream_port}{path}");
                let upstream_id = match call_ok(
                    "http:client_start",
                    &[
                        Arg::Int(poll_pool_id),
                        Arg::Str("GET".to_owned()),
                        Arg::Str(url),
                    ],
                ) {
                    Reply::Int(v) => v,
                    other => panic!("expected req id, got {other:?}"),
                };
                poll_in_flight.insert(upstream_id, req_id);
            }
        }
        let cev = drain_events("http:client_next_events", poll_pool_id, 5, 8);
        if cev.is_empty() {
            poll_idle_calls += 1;
        }
        for event in cev {
            if field_str(&event, "kind") == "response" {
                poll_resp_events += 1;
                let upstream_id = field_int(&event, "req_id");
                let status_code = field_int(&event, "status");
                let body = field_bytes(&event, "body").to_vec();
                let req_id = poll_in_flight.remove(&upstream_id).expect("in-flight req");
                call_ok(
                    "http:server_reply",
                    &[
                        Arg::Str(req_id),
                        Arg::Int(status_code),
                        Arg::Nil,
                        Arg::Bytes(body.clone()),
                    ],
                );
                poll_received.push(body);
            }
        }
    }
    assert_eq!(poll_client_b_handle.join().unwrap(), b"upstream-fast-3");
    assert_eq!(poll_req_events, 2);
    assert_eq!(poll_resp_events, 2);
    assert!(
        poll_idle_calls > 10,
        "expected timed polling to accumulate idle wakeups, got {poll_idle_calls}"
    );
    eprintln!(
        "reverse_proxy_comparison: waitset_idle_wakeups={wait_set_idle_wakeups} \
         waitset_phase_a_wakeups={wakeups_phase_a} waitset_phase_b_wakeups={wakeups_until_req_b} \
         waitset_bytes={} waitset_reqs={total_req_events} waitset_resps={total_resp_events} \
         waitset_closed={total_closed_events} poll_idle_wakeups={poll_idle_calls} \
         poll_bytes={} poll_reqs={poll_req_events} poll_resps={poll_resp_events}",
        body_a.len() + body_b.len(),
        poll_received[0].len() + poll_received[1].len(),
    );

    call_ok("http:client_close_pool", &[Arg::Int(poll_pool_id)]);
    call_ok("http:stop", &[Arg::Int(poll_listener_id)]);
    upstream_handle.join().unwrap();
}

#[test]
fn partial_batch_rearm_preserves_all_listener_and_pool_events() {
    let _guard = crate::TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (listener_id, port) = bind_listener();
    let pool_id = open_pool();
    let wait_set = WaitSet::new();
    let (listener_key, listener_lease) =
        subscribe_persistent_waitset(&wait_set, SRC_LISTENER, |target| {
            subscribe_listener_readiness(listener_id, SubscriptionMode::Persistent, target)
        });
    let (pool_key, pool_lease) = subscribe_persistent_waitset(&wait_set, SRC_POOL, |target| {
        subscribe_pool_readiness(pool_id, SubscriptionMode::Persistent, target)
    });

    // Burst 4 requests onto the listener while draining only 1 per turn.
    let mut clients = Vec::new();
    for i in 0..4 {
        clients.push(send_http_get(port, &format!("/item/{i}")));
    }
    thread::sleep(Duration::from_millis(50));

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut got_paths = Vec::new();
    let mut ready_buf = Vec::new();
    let mut saw_partial_listener = false;
    let mut req_ids = Vec::new();

    while got_paths.len() < 4 {
        ready_buf.clear();
        let status = wait_set.wait_until(Some(deadline), 4, &mut ready_buf);
        assert!(matches!(status, WaitStatus::Ready(_)));
        for ev in ready_buf.drain(..) {
            if ev.source == SRC_LISTENER {
                let events = drain_events("http:server_next_events", listener_id, 0, 1);
                assert!(events.len() <= 1);
                for event in events {
                    if field_str(&event, "kind") == "request" {
                        got_paths.push(field_str(&event, "path").to_owned());
                        req_ids.push(field_str(&event, "id").to_owned());
                    }
                }
                let rearm = rearm_listener_readiness(listener_id, listener_lease);
                if rearm == RearmStatus::Ready {
                    saw_partial_listener = true;
                    wait_set.finish_turn(listener_key, true);
                } else {
                    assert_eq!(rearm, RearmStatus::Armed);
                    wait_set.finish_turn(listener_key, false);
                }
            }
        }
    }
    got_paths.sort();
    assert_eq!(got_paths, vec!["/item/0", "/item/1", "/item/2", "/item/3"]);

    // Queue 4 client pool responses against a fast local upstream before draining 1 per turn.
    let upstream = TcpListener::bind("127.0.0.1:0").unwrap();
    let upstream_port = upstream.local_addr().unwrap().port();
    let up_handle = thread::spawn(move || {
        for _ in 0..4 {
            let (mut sock, _) = upstream.accept().unwrap();
            let req = read_http_request(&mut sock);
            let idx = req
                .split_whitespace()
                .nth(1)
                .unwrap_or("/?")
                .trim_start_matches("/p/");
            let body = format!("ok-{idx}");
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).unwrap();
            sock.flush().unwrap();
        }
    });

    for i in 0..4 {
        let url = format!("http://127.0.0.1:{upstream_port}/p/{i}");
        call_ok(
            "http:client_start",
            &[Arg::Int(pool_id), Arg::Str("GET".to_owned()), Arg::Str(url)],
        );
    }
    up_handle.join().unwrap();
    // Wait briefly so multiple responses accumulate before draining max_events=1.
    thread::sleep(Duration::from_millis(50));

    let mut pool_bodies = Vec::new();
    let mut saw_partial_pool = false;
    let pool_deadline = Instant::now() + Duration::from_secs(5);
    while pool_bodies.len() < 4 {
        ready_buf.clear();
        let status = wait_set.wait_until(Some(pool_deadline), 4, &mut ready_buf);
        assert!(matches!(status, WaitStatus::Ready(_)));
        for ev in ready_buf.drain(..) {
            if ev.source == SRC_POOL {
                let events = drain_events("http:client_next_events", pool_id, 0, 1);
                assert!(events.len() <= 1);
                for event in events {
                    if field_str(&event, "kind") == "response" {
                        pool_bodies
                            .push(String::from_utf8(field_bytes(&event, "body").to_vec()).unwrap());
                    }
                }
                let rearm = rearm_pool_readiness(pool_id, pool_lease);
                if rearm == RearmStatus::Ready {
                    saw_partial_pool = true;
                    wait_set.finish_turn(pool_key, true);
                } else {
                    assert_eq!(rearm, RearmStatus::Armed);
                    wait_set.finish_turn(pool_key, false);
                }
            }
        }
    }
    pool_bodies.sort();
    assert_eq!(pool_bodies, vec!["ok-0", "ok-1", "ok-2", "ok-3"]);
    // After draining all 4, both queues should be empty and rearm returns AlreadyArmed or Armed.
    assert!(matches!(
        rearm_listener_readiness(listener_id, listener_lease),
        RearmStatus::Armed | RearmStatus::AlreadyArmed
    ));
    assert!(matches!(
        rearm_pool_readiness(pool_id, pool_lease),
        RearmStatus::Armed | RearmStatus::AlreadyArmed
    ));
    assert!(
        saw_partial_pool,
        "expected partial pool batch drain to return RearmStatus::Ready"
    );
    eprintln!(
        "partial_batch: saw_partial_listener={saw_partial_listener} saw_partial_pool={saw_partial_pool} \
         listener_items={} pool_items={}",
        got_paths.len(),
        pool_bodies.len()
    );

    for (req_id, mut client) in req_ids.into_iter().zip(clients) {
        call_ok(
            "http:server_reply",
            &[
                Arg::Str(req_id),
                Arg::Int(200),
                Arg::Nil,
                Arg::Str("done".to_owned()),
            ],
        );
        assert_eq!(read_http_response(&mut client), b"done");
    }
    call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
    call_ok("http:stop", &[Arg::Int(listener_id)]);
}

#[test]
fn cancel_signal_and_close_listener_and_pool_readiness() {
    let _guard = crate::TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (listener_id, port) = bind_listener();
    let pool_id = open_pool();
    let wait_set = WaitSet::new();
    let (_listener_key, listener_lease) =
        subscribe_persistent_waitset(&wait_set, SRC_LISTENER, |target| {
            subscribe_listener_readiness(listener_id, SubscriptionMode::Persistent, target)
        });
    let (_pool_key, pool_lease) = subscribe_persistent_waitset(&wait_set, SRC_POOL, |target| {
        subscribe_pool_readiness(pool_id, SubscriptionMode::Persistent, target)
    });

    // Cancel listener subscription; second cancel and rearm must fail cleanly.
    assert!(cancel_listener_readiness(listener_id, listener_lease));
    assert!(!cancel_listener_readiness(listener_id, listener_lease));
    assert_eq!(
        rearm_listener_readiness(listener_id, listener_lease),
        RearmStatus::Rejected
    );

    // Traffic arrives on the listener while its subscription is cancelled: WaitSet must stay asleep.
    let mut client = send_http_get(port, "/after-cancel");
    let mut ready_buf = Vec::new();
    assert_eq!(
        wait_set.wait_timeout(Duration::from_millis(60), 4, &mut ready_buf),
        WaitStatus::TimedOut
    );
    // Underlying next_events contract still delivers the request.
    let events = drain_events("http:server_next_events", listener_id, 0, 8);
    assert_eq!(events.len(), 1);
    assert_eq!(field_str(&events[0], "path"), "/after-cancel");
    let req_id = field_str(&events[0], "id").to_owned();
    call_ok(
        "http:server_reply",
        &[
            Arg::Str(req_id),
            Arg::Int(200),
            Arg::Nil,
            Arg::Str("ok".to_owned()),
        ],
    );
    assert_eq!(read_http_response(&mut client), b"ok");

    // Subscribe to listener via WakeTarget::Signal (as host runtimes do) and test close notification.
    let signal = Arc::new(RecordingSignal::default());
    let signal_lease = match subscribe_listener_readiness(
        listener_id,
        SubscriptionMode::Persistent,
        WakeTarget::Signal(signal.clone()),
    ) {
        RegisterStatus::Armed(lease) => lease,
        other => panic!("expected armed signal lease, got {other:?}"),
    };
    call_ok("http:stop", &[Arg::Int(listener_id)]);
    {
        let recorded = signal.events.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0], (signal_lease, WakeReason::Closed));
    }
    assert!(matches!(
        subscribe_listener_readiness(
            listener_id,
            SubscriptionMode::OneShot,
            WakeTarget::Signal(signal),
        ),
        RegisterStatus::Closed
    ));
    assert_eq!(
        call_err_kind(
            "http:server_next_events",
            &[Arg::Int(listener_id), Arg::Int(0), Arg::Int(4)],
        ),
        LeafErrorKind::Closed
    );

    // Close the client pool and verify WaitSet wakes up cleanly and subsequent calls report Closed.
    assert!(cancel_pool_readiness(pool_id, pool_lease));
    assert!(!cancel_pool_readiness(pool_id, pool_lease));
    let (_pool_key2, _pool_lease2) = subscribe_persistent_waitset(&wait_set, SRC_POOL, |target| {
        subscribe_pool_readiness(pool_id, SubscriptionMode::Persistent, target)
    });
    call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
    ready_buf.clear();
    assert_eq!(
        wait_set.wait_timeout(Duration::from_secs(2), 4, &mut ready_buf),
        WaitStatus::Ready(1)
    );
    assert_eq!(ready_buf[0].source, SRC_POOL);
    assert!(matches!(
        subscribe_pool_readiness(
            pool_id,
            SubscriptionMode::OneShot,
            WakeTarget::WaitSet(wait_set.notifier(ready_buf[0].key)),
        ),
        RegisterStatus::Closed
    ));
    assert_eq!(
        call_err_kind(
            "http:client_next_events",
            &[Arg::Int(pool_id), Arg::Int(0), Arg::Int(4)],
        ),
        LeafErrorKind::Closed
    );

    // Verify OneShot mode on a fresh listener: immediate ready returns Ready(None).
    let (oneshot_listener, oneshot_port) = bind_listener();
    let mut os_client = send_http_get(oneshot_port, "/oneshot");
    let first_os = drain_events("http:server_next_events", oneshot_listener, 2000, 0);
    assert_eq!(first_os.len(), 1);
    call_ok(
        "http:server_reply",
        &[
            Arg::Str(field_str(&first_os[0], "id").to_owned()),
            Arg::Int(200),
            Arg::Nil,
            Arg::Str("ok1".to_owned()),
        ],
    );
    assert_eq!(read_http_response(&mut os_client), b"ok1");
    // Re-send so inbox is non-empty before registering OneShot.
    let mut os_client2 = send_http_get(oneshot_port, "/oneshot-2");
    thread::sleep(Duration::from_millis(50));
    let os_signal = Arc::new(RecordingSignal::default());
    assert_eq!(
        subscribe_listener_readiness(
            oneshot_listener,
            SubscriptionMode::OneShot,
            WakeTarget::Signal(os_signal),
        ),
        RegisterStatus::Ready(None)
    );
    let os_events = drain_events("http:server_next_events", oneshot_listener, 0, 8);
    assert_eq!(os_events.len(), 1);
    call_ok(
        "http:server_reply",
        &[
            Arg::Str(field_str(&os_events[0], "id").to_owned()),
            Arg::Int(200),
            Arg::Nil,
            Arg::Str("ok2".to_owned()),
        ],
    );
    assert_eq!(read_http_response(&mut os_client2), b"ok2");
    call_ok("http:stop", &[Arg::Int(oneshot_listener)]);
}
