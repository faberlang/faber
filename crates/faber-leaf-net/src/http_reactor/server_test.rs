//! Integration tests for the sharded non-blocking HTTP/1.1, SSE, and WebSocket server reactor.

use crate::http::{reset_handles, serve};
use crate::http_reactor::ws_codec::{Role, encode_frame};
use crate::value::{Arg, Reply};
use rustls::{ClientConfig, ClientConnection, RootCertStore};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn call_ok(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .expect("route registered")
        .unwrap_or_else(|err| panic!("{route}: {err}"))
}

fn bind(entries: Vec<(&str, Arg)>) -> (i64, u16) {
    let mut cfg = vec![
        ("host", Arg::Str("127.0.0.1".to_owned())),
        ("port", Arg::Int(0)),
        ("workers", Arg::Int(2)),
    ];
    cfg.extend(entries);
    let Reply::Int(id) = call_ok(
        "http:server_bind",
        &[Arg::Map(
            cfg.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        )],
    ) else {
        panic!("expected listener id");
    };
    let Reply::Int(port) = call_ok("http:port", &[Arg::Int(id)]) else {
        panic!("expected port");
    };
    (id, u16::try_from(port).expect("u16 port"))
}

fn connect(port: u16) -> TcpStream {
    let stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream.set_nodelay(true).expect("nodelay");
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(3)))
        .expect("write timeout");
    stream
}

fn next_events(id: i64, timeout_ms: i64, max_events: i64) -> Vec<Vec<(String, Reply)>> {
    let Reply::List(items) = call_ok(
        "http:server_next_events",
        &[Arg::Int(id), Arg::Int(timeout_ms), Arg::Int(max_events)],
    ) else {
        panic!("expected event list");
    };
    items
        .into_iter()
        .map(|item| match item {
            Reply::Map(map) => map,
            other => panic!("expected event map, got {other:?}"),
        })
        .collect()
}

fn field_str<'a>(map: &'a [(String, Reply)], key: &str) -> &'a str {
    map.iter()
        .find_map(|(k, v)| match v {
            Reply::Str(s) if k == key => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing string field `{key}` in {map:?}"))
}

fn field_int(map: &[(String, Reply)], key: &str) -> i64 {
    map.iter()
        .find_map(|(k, v)| match v {
            Reply::Int(n) if k == key => Some(*n),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing int field `{key}` in {map:?}"))
}

fn field_bytes<'a>(map: &'a [(String, Reply)], key: &str) -> &'a [u8] {
    map.iter()
        .find_map(|(k, v)| match v {
            Reply::Bytes(b) if k == key => Some(b.as_slice()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing bytes field `{key}` in {map:?}"))
}

fn stats_map(id: i64) -> Vec<(String, Reply)> {
    let Reply::Map(m) = call_ok("http:server_stats", &[Arg::Int(id)]) else {
        panic!("expected stats map");
    };
    m
}

fn wait_for_event(
    listener: i64,
    deadline: Instant,
    pred: impl Fn(&[(String, Reply)]) -> bool,
) -> Vec<(String, Reply)> {
    let mut backlog = Vec::new();
    while Instant::now() < deadline {
        for ev in next_events(listener, 50, 32) {
            if pred(&ev) {
                return ev;
            }
            backlog.push(ev);
        }
    }
    panic!("timed out waiting for event; saw {backlog:?}");
}

fn wait_for_stat(listener: i64, key: &str, expected: i64, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        let s = stats_map(listener);
        let cur = field_int(&s, key);
        if cur == expected {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "stat `{key}` stayed {cur}, expected {expected}; full={s:?}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn read_until_eof_or_len(stream: &mut impl Read, want: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    while out.len() < want {
        let n = stream.read(&mut buf).expect("read");
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
    }
    out
}

fn read_ws_frame(stream: &mut impl Read) -> (u8, Vec<u8>) {
    let mut hdr = [0u8; 2];
    stream.read_exact(&mut hdr).expect("ws header");
    let opcode = hdr[0] & 0x0f;
    let len7 = hdr[1] & 0x7f;
    let len = match len7 {
        0..=125 => usize::from(len7),
        126 => {
            let mut ext = [0u8; 2];
            stream.read_exact(&mut ext).expect("ws ext16");
            usize::from(u16::from_be_bytes(ext))
        }
        _ => {
            let mut ext = [0u8; 8];
            stream.read_exact(&mut ext).expect("ws ext64");
            usize::try_from(u64::from_be_bytes(ext)).expect("usize len")
        }
    };
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload).expect("ws payload");
    (opcode, payload)
}

#[test]
fn http_server_multiplexes_http_sse_and_ws_with_binary_bodies() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, port) = bind(vec![]);

    let mut http_client = connect(port);
    let mut sse_client = connect(port);
    let mut ws_client = connect(port);

    let bin_req: [u8; 5] = [0xff, 0x00, 0xfe, 0x80, 0x01];
    let req_head = format!(
        "POST /bin HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
        bin_req.len()
    );
    http_client
        .write_all(req_head.as_bytes())
        .expect("http head");
    http_client.write_all(&bin_req).expect("http body");
    sse_client
        .write_all(b"GET /sse HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .expect("sse req");
    ws_client
        .write_all(
            b"GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n\
              Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n\
              Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        )
        .expect("ws req");

    let mut seen_http = false;
    let mut writer_id = 0i64;
    let mut ws_id = 0i64;
    let deadline = Instant::now() + Duration::from_secs(3);
    while !(seen_http && writer_id != 0 && ws_id != 0) && Instant::now() < deadline {
        for ev in next_events(id, 100, 16) {
            if field_str(&ev, "kind") != "request" {
                continue;
            }
            let path = field_str(&ev, "path").to_owned();
            let req_id = field_str(&ev, "id").to_owned();
            match path.as_str() {
                "/bin" => {
                    assert_eq!(field_bytes(&ev, "body"), &bin_req);
                    let queued = call_ok(
                        "http:server_reply",
                        &[
                            Arg::Str(req_id),
                            Arg::Int(200),
                            Arg::Nil,
                            Arg::Bytes(bin_req.to_vec()),
                        ],
                    );
                    assert_eq!(queued, Reply::Bool(true));
                    seen_http = true;
                }
                "/sse" => {
                    let Reply::Int(w) = call_ok(
                        "http:server_open_stream",
                        &[
                            Arg::Str(req_id),
                            Arg::Int(200),
                            Arg::Map(vec![(
                                "Content-Type".to_owned(),
                                Arg::Str("text/event-stream".to_owned()),
                            )]),
                        ],
                    ) else {
                        panic!("expected writer id");
                    };
                    writer_id = w;
                    assert_eq!(
                        call_ok(
                            "http:server_push_chunk",
                            &[Arg::Int(w), Arg::Str("data: one\n\n".to_owned())],
                        ),
                        Reply::Bool(true)
                    );
                    // Empty List/Strs accepted as empty data without framing errors.
                    assert_eq!(
                        call_ok("http:server_push_chunk", &[Arg::Int(w), Arg::List(vec![])]),
                        Reply::Bool(true)
                    );
                }
                "/ws" => {
                    let Reply::Int(ws) = call_ok("http:server_upgrade_ws", &[Arg::Str(req_id)])
                    else {
                        panic!("expected ws id");
                    };
                    ws_id = ws;
                }
                other => panic!("unexpected path: {other}"),
            }
        }
    }
    assert!(seen_http && writer_id != 0 && ws_id != 0);

    // Verify exact binary HTTP response.
    let expected_http_head = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\n";
    let mut http_wire = vec![0u8; expected_http_head.len() + bin_req.len()];
    http_client.read_exact(&mut http_wire).expect("http resp");
    assert_eq!(&http_wire[..expected_http_head.len()], expected_http_head);
    assert_eq!(&http_wire[expected_http_head.len()..], &bin_req);

    // Verify WS 101 + text + binary round-trip.
    let expected_101 = b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n\
                         Connection: Upgrade\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n";
    let mut ws_101 = vec![0u8; expected_101.len()];
    ws_client.read_exact(&mut ws_101).expect("ws 101");
    assert_eq!(&ws_101, expected_101);

    let mut frame = Vec::new();
    encode_frame(&mut frame, Role::Client, 1, b"hello", true).expect("encode text");
    encode_frame(&mut frame, Role::Client, 2, &bin_req, true).expect("encode bin");
    ws_client.write_all(&frame).expect("send ws");

    let mut got_text = false;
    let mut got_bin = false;
    let ws_deadline = Instant::now() + Duration::from_secs(3);
    while !(got_text && got_bin) && Instant::now() < ws_deadline {
        for ev in next_events(id, 100, 16) {
            match field_str(&ev, "kind") {
                "ws_text" => {
                    assert_eq!(field_int(&ev, "ws_id"), ws_id);
                    assert_eq!(field_str(&ev, "text"), "hello");
                    assert_eq!(
                        call_ok(
                            "http:server_ws_send",
                            &[
                                Arg::Int(ws_id),
                                Arg::Bool(false),
                                Arg::Str("world".to_owned())
                            ],
                        ),
                        Reply::Bool(true)
                    );
                    got_text = true;
                }
                "ws_bytes" => {
                    assert_eq!(field_int(&ev, "ws_id"), ws_id);
                    assert_eq!(field_bytes(&ev, "data"), &bin_req);
                    assert_eq!(
                        call_ok(
                            "http:server_ws_send",
                            &[
                                Arg::Int(ws_id),
                                Arg::Bool(true),
                                Arg::Bytes(bin_req.to_vec())
                            ],
                        ),
                        Reply::Bool(true)
                    );
                    got_bin = true;
                }
                _ => {}
            }
        }
    }
    assert!(got_text && got_bin);
    let (op1, p1) = read_ws_frame(&mut ws_client);
    let (op2, p2) = read_ws_frame(&mut ws_client);
    assert_eq!((op1, p1.as_slice()), (1, b"world".as_slice()));
    assert_eq!((op2, p2.as_slice()), (2, &bin_req[..]));

    // Finish SSE stream and verify chunked payload.
    call_ok(
        "http:server_push_chunk",
        &[Arg::Int(writer_id), Arg::Str("data: two\n\n".to_owned())],
    );
    call_ok(
        "http:server_finish_writer",
        &[Arg::Int(writer_id), Arg::Bool(false)],
    );
    let sse_wire = read_until_eof_or_len(&mut sse_client, 256);
    let sse_text = String::from_utf8_lossy(&sse_wire);
    assert!(sse_text.contains("data: one\n\n"), "{sse_text}");
    assert!(sse_text.contains("data: two\n\n"), "{sse_text}");
    assert!(sse_text.ends_with("0\r\n\r\n"), "{sse_text}");

    // Empty List/Strs accepted as 0-byte body on server_reply.
    http_client
        .write_all(b"GET /empty HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .expect("empty req");
    let ev = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "request" && field_str(e, "path") == "/empty"
    });
    call_ok(
        "http:server_reply",
        &[
            Arg::Str(field_str(&ev, "id").to_owned()),
            Arg::Int(200),
            Arg::List(vec![]),
            Arg::Strs(vec![]),
        ],
    );
    let empty_wire = read_until_eof_or_len(&mut http_client, 128);
    assert_eq!(
        empty_wire,
        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
    );

    call_ok(
        "http:server_ws_close",
        &[Arg::Int(ws_id), Arg::Int(1000), Arg::Str("bye".to_owned())],
    );
    let s = stats_map(id);
    assert_eq!(field_int(&s, "total_accepted"), 3);
    assert_eq!(field_int(&s, "total_requests"), 4);
    assert_eq!(field_int(&s, "total_ws_messages"), 2);
    call_ok("http:stop", &[Arg::Int(id)]);
}

#[test]
fn http_server_stream_bodies_and_inbound_credit() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, port) = bind(vec![
        ("stream_bodies", Arg::Bool(true)),
        ("write_high_water", Arg::Int(4096)),
        ("write_low_water", Arg::Int(1024)),
        ("max_body_bytes", Arg::Int(1024 * 1024)),
    ]);

    // Fixed Content-Length upload exceeding the initial 4096-byte credit window.
    let mut client = connect(port);
    let payload: Vec<u8> = (0..12_000)
        .map(|i| u8::try_from(i % 251).unwrap_or(0))
        .collect();
    let head = format!(
        "POST /upload HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
        payload.len()
    );
    client.write_all(head.as_bytes()).expect("head");
    client.write_all(&payload).expect("body");

    let mut req_id = String::new();
    let mut received = Vec::new();
    let mut saw_end = false;
    let mut granted_credit = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while !saw_end && Instant::now() < deadline {
        let evs = next_events(id, 50, 32);
        if evs.is_empty() && !granted_credit && !received.is_empty() {
            // Confirm reactor paused once credit hit 0, then grant credit to resume.
            assert_eq!(received.len(), 4096);
            granted_credit = true;
            call_ok(
                "http:server_body_credit",
                &[Arg::Str(req_id.clone()), Arg::Int(16_384)],
            );
            continue;
        }
        for ev in evs {
            match field_str(&ev, "kind") {
                "request_head" => {
                    req_id = field_str(&ev, "id").to_owned();
                    assert_eq!(
                        field_int(&ev, "content_length"),
                        i64::try_from(payload.len()).expect("len")
                    );
                }
                "request_chunk" => {
                    received.extend_from_slice(field_bytes(&ev, "data"));
                }
                "request_end" => {
                    saw_end = true;
                }
                _ => {}
            }
        }
    }
    assert!(granted_credit, "credit window should pause before resuming");
    assert!(saw_end);
    assert_eq!(received, payload);
    call_ok(
        "http:server_reply",
        &[
            Arg::Str(req_id),
            Arg::Int(200),
            Arg::Nil,
            Arg::Str("ok".to_owned()),
        ],
    );

    // Chunked streaming upload.
    let mut c2 = connect(port);
    c2.write_all(
        b"POST /chunked HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n\
          5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n",
    )
    .expect("chunked");
    let mut req2 = String::new();
    let mut body2 = Vec::new();
    let mut end2 = false;
    let d2 = Instant::now() + Duration::from_secs(3);
    while !end2 && Instant::now() < d2 {
        for ev in next_events(id, 50, 32) {
            match field_str(&ev, "kind") {
                "request_head" => {
                    req2 = field_str(&ev, "id").to_owned();
                    assert_eq!(field_int(&ev, "content_length"), -1);
                }
                "request_chunk" => body2.extend_from_slice(field_bytes(&ev, "data")),
                "request_end" => end2 = true,
                _ => {}
            }
        }
    }
    assert!(end2);
    assert_eq!(body2, b"hello world");
    call_ok(
        "http:server_reply",
        &[
            Arg::Str(req2),
            Arg::Int(200),
            Arg::Nil,
            Arg::Str("done".to_owned()),
        ],
    );
    call_ok("http:stop", &[Arg::Int(id)]);
}

#[test]
fn http_server_outbound_backpressure_and_writable_without_starving_fast_peer() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, port) = bind(vec![
        ("workers", Arg::Int(1)),
        ("write_high_water", Arg::Int(4096)),
        ("write_low_water", Arg::Int(1024)),
    ]);

    let mut slow = connect(port);
    slow.write_all(b"GET /slow HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .expect("slow req");
    let slow_ev = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "request" && field_str(e, "path") == "/slow"
    });
    let Reply::Int(writer) = call_ok(
        "http:server_open_stream",
        &[
            Arg::Str(field_str(&slow_ev, "id").to_owned()),
            Arg::Int(200),
            Arg::Nil,
        ],
    ) else {
        panic!("expected writer");
    };

    // Push 32 KiB chunks until the kernel socket buffer fills and high-water triggers.
    let big_chunk = vec![b'x'; 32 * 1024];
    let mut hit_backpressure = false;
    let mut expected_payload_len = 0usize;
    for _ in 0..256 {
        let Reply::Bool(queued) = call_ok(
            "http:server_push_chunk",
            &[
                Arg::Int(writer),
                Arg::Bytes(big_chunk.clone()),
                Arg::Bool(true),
            ],
        ) else {
            panic!("expected bool");
        };
        if !queued {
            hit_backpressure = true;
            break;
        }
        expected_payload_len += big_chunk.len();
    }
    assert!(hit_backpressure, "expected backpressure on stalled reader");
    assert!(field_int(&stats_map(id), "backpressure_events") > 0);

    // Fast peer on the same single-worker shard finishes immediately!
    let mut fast = connect(port);
    fast.write_all(b"GET /fast HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .expect("fast req");
    let fast_ev = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "request" && field_str(e, "path") == "/fast"
    });
    call_ok(
        "http:server_reply",
        &[
            Arg::Str(field_str(&fast_ev, "id").to_owned()),
            Arg::Int(200),
            Arg::Nil,
            Arg::Str("fast".to_owned()),
        ],
    );
    let fast_wire = read_until_eof_or_len(&mut fast, 128);
    assert!(fast_wire.ends_with(b"\r\n\r\nfast"));

    // Drain slow reader while writer is still open so `"writable"` fires once <= low_water.
    let mut drained = Vec::new();
    let mut buf = vec![0u8; 64 * 1024];
    let drain_deadline = Instant::now() + Duration::from_secs(2);
    while drained.len() < expected_payload_len && Instant::now() < drain_deadline {
        let n = slow.read(&mut buf).expect("drain slow");
        if n == 0 {
            break;
        }
        drained.extend_from_slice(&buf[..n]);
    }
    assert!(drained.len() >= expected_payload_len);
    let writable_ev = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "writable"
    });
    assert_eq!(field_int(&writable_ev, "writer"), writer);
    call_ok(
        "http:server_finish_writer",
        &[Arg::Int(writer), Arg::Bool(false)],
    );
    call_ok("http:stop", &[Arg::Int(id)]);
}

#[test]
fn http_server_detects_peer_death_across_states() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, port) = bind(vec![("workers", Arg::Int(1))]);

    // 1. InFlight disconnect
    let mut c1 = connect(port);
    c1.write_all(b"GET /inflight HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .expect("inflight");
    let ev1 = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "request" && field_str(e, "path") == "/inflight"
    });
    drop(c1);
    let closed1 = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "closed" && field_str(e, "id") == field_str(&ev1, "id")
    });
    assert_eq!(field_str(&closed1, "reason"), "eof");

    // 2. StreamingResponse disconnect
    let mut c2 = connect(port);
    c2.write_all(b"GET /stream HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .expect("stream");
    let ev2 = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "request" && field_str(e, "path") == "/stream"
    });
    let Reply::Int(writer) = call_ok(
        "http:server_open_stream",
        &[
            Arg::Str(field_str(&ev2, "id").to_owned()),
            Arg::Int(200),
            Arg::Nil,
        ],
    ) else {
        panic!("expected writer");
    };
    drop(c2);
    let closed2 = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "closed" && field_int(e, "writer") == writer
    });
    assert!(matches!(field_str(&closed2, "reason"), "eof" | "reset"));

    // 3. WebSocket disconnect
    let mut c3 = connect(port);
    c3.write_all(
        b"GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n\
          Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n\
          Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
    )
    .expect("ws");
    let ev3 = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "request" && field_str(e, "path") == "/ws"
    });
    let Reply::Int(ws_id) = call_ok(
        "http:server_upgrade_ws",
        &[Arg::Str(field_str(&ev3, "id").to_owned())],
    ) else {
        panic!("expected ws");
    };
    drop(c3);
    let closed3 = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "closed" && field_int(e, "ws_id") == ws_id
    });
    assert!(matches!(field_str(&closed3, "reason"), "eof" | "reset"));

    wait_for_stat(id, "active_conns", 0, Duration::from_secs(2));
    assert_eq!(field_int(&stats_map(id), "in_flight_reqs"), 0);
    assert_eq!(field_int(&stats_map(id), "streaming_resps"), 0);
    assert_eq!(field_int(&stats_map(id), "ws_conns"), 0);
    call_ok("http:stop", &[Arg::Int(id)]);
}

#[test]
fn http_server_reaps_ghost_connections_on_header_timeout() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, port) = bind(vec![("header_timeout_ms", Arg::Int(120))]);

    let mut ghost_empty = connect(port);
    let mut ghost_partial = connect(port);
    ghost_partial
        .write_all(b"GET /partial HTTP/1.1\r\nHost: loc")
        .expect("partial");

    wait_for_stat(id, "timeouts_header", 2, Duration::from_secs(2));
    wait_for_stat(id, "active_conns", 0, Duration::from_secs(2));
    assert_eq!(ghost_empty.read(&mut [0u8; 1]).expect("eof1"), 0);
    assert_eq!(ghost_partial.read(&mut [0u8; 1]).expect("eof2"), 0);
    call_ok("http:stop", &[Arg::Int(id)]);
}

#[test]
fn http_server_ws_auto_pong_without_polling() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, port) = bind(vec![]);

    let mut ws = connect(port);
    ws.write_all(
        b"GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n\
          Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n\
          Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
    )
    .expect("ws req");
    let ev = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "request"
    });
    call_ok(
        "http:server_upgrade_ws",
        &[Arg::Str(field_str(&ev, "id").to_owned())],
    );
    let mut resp101 = [0u8; 129];
    ws.read_exact(&mut resp101).expect("101");

    // Deliberately do NOT call http:server_next_events at all!
    let mut ping = Vec::new();
    encode_frame(&mut ping, Role::Client, 9, b"hb42", true).expect("encode ping");
    ws.write_all(&ping).expect("send ping");

    let (opcode, payload) = read_ws_frame(&mut ws);
    assert_eq!(opcode, 10);
    assert_eq!(payload, b"hb42");
    call_ok("http:stop", &[Arg::Int(id)]);
}

#[test]
fn http_server_tls_and_mtls_concurrent_https_and_wss() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    drop(provider.clone().install_default());
    let provider = Arc::new(provider);

    let ca_key = rcgen::KeyPair::generate().expect("ca key");
    let mut ca_params = rcgen::CertificateParams::new(vec!["Test CA".to_owned()]).expect("ca p");
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let ca_cert = ca_params.self_signed(&ca_key).expect("ca cert");

    let server_key = rcgen::KeyPair::generate().expect("server key");
    let server_params =
        rcgen::CertificateParams::new(vec!["localhost".to_owned()]).expect("server p");
    let server_cert = server_params
        .signed_by(&server_key, &ca_cert, &ca_key)
        .expect("server cert");

    let client_key = rcgen::KeyPair::generate().expect("client key");
    let client_params =
        rcgen::CertificateParams::new(vec!["client.local".to_owned()]).expect("client p");
    let client_cert = client_params
        .signed_by(&client_key, &ca_cert, &ca_key)
        .expect("client cert");

    let (id, port) = bind(vec![
        ("cert", Arg::Str(server_cert.pem())),
        ("key", Arg::Str(server_key.serialize_pem())),
        ("ca", Arg::Str(ca_cert.pem())),
    ]);

    let mut roots = RootCertStore::empty();
    roots.add(ca_cert.der().clone()).expect("add ca");
    let client_cfg = Arc::new(
        ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .expect("tls versions")
            .with_root_certificates(roots)
            .with_client_auth_cert(
                vec![client_cert.der().clone()],
                rustls::pki_types::PrivateKeyDer::try_from(client_key.serialize_der())
                    .expect("client der"),
            )
            .expect("client auth"),
    );

    let make_tls = || {
        let name = rustls::pki_types::ServerName::try_from("localhost").expect("sni");
        let conn = ClientConnection::new(Arc::clone(&client_cfg), name).expect("tls conn");
        rustls::StreamOwned::new(conn, connect(port))
    };

    let mut https = make_tls();
    let mut wss = make_tls();
    https
        .write_all(b"GET /tls HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .expect("https req");
    wss.write_all(
        b"GET /wss HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n\
          Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n\
          Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
    )
    .expect("wss req");

    let mut got_https = false;
    let mut ws_id = 0i64;
    let deadline = Instant::now() + Duration::from_secs(3);
    while !(got_https && ws_id != 0) && Instant::now() < deadline {
        for ev in next_events(id, 100, 16) {
            if field_str(&ev, "kind") != "request" {
                continue;
            }
            let req_id = field_str(&ev, "id").to_owned();
            if field_str(&ev, "path") == "/tls" {
                call_ok(
                    "http:server_reply",
                    &[
                        Arg::Str(req_id),
                        Arg::Int(200),
                        Arg::Nil,
                        Arg::Str("mtls-ok".to_owned()),
                    ],
                );
                got_https = true;
            } else {
                let Reply::Int(w) = call_ok("http:server_upgrade_ws", &[Arg::Str(req_id)]) else {
                    panic!("expected ws id");
                };
                ws_id = w;
            }
        }
    }
    assert!(got_https && ws_id != 0);

    let https_wire = read_until_eof_or_len(&mut https, 128);
    assert!(https_wire.ends_with(b"\r\n\r\nmtls-ok"));

    let mut resp101 = [0u8; 129];
    wss.read_exact(&mut resp101).expect("wss 101");
    let mut frame = Vec::new();
    encode_frame(&mut frame, Role::Client, 1, b"sec", true).expect("ws enc");
    wss.write_all(&frame).expect("wss write");
    let ws_ev = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "ws_text"
    });
    assert_eq!(field_str(&ws_ev, "text"), "sec");
    call_ok(
        "http:server_ws_send",
        &[
            Arg::Int(ws_id),
            Arg::Bool(false),
            Arg::Str("pong-sec".to_owned()),
        ],
    );
    let (op, payload) = read_ws_frame(&mut wss);
    assert_eq!((op, payload.as_slice()), (1, b"pong-sec".as_slice()));

    call_ok("http:stop", &[Arg::Int(id)]);
    assert!(
        serve("http:server_stats", &[Arg::Int(id)])
            .expect("route")
            .is_err()
    );
}

#[test]
fn http_server_legacy_websocket_accept_detaches_stream() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, port) = bind(vec![]);
    let mut ws = connect(port);
    ws.write_all(
        b"GET /legacy-ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n\
          Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n\
          Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
    )
    .expect("ws req");
    let ev = wait_for_event(id, Instant::now() + Duration::from_secs(2), |e| {
        field_str(e, "kind") == "request" && field_str(e, "path") == "/legacy-ws"
    });
    let req_id = field_str(&ev, "id").to_owned();
    let Reply::Int(ws_id) = crate::websocket::serve("websocket:accept", &[Arg::Str(req_id)])
        .expect("route")
        .expect("upgrade")
    else {
        panic!("expected ws id");
    };
    let mut resp101 = [0u8; 129];
    ws.read_exact(&mut resp101).expect("101");
    crate::websocket::serve(
        "websocket:send",
        &[Arg::Int(ws_id), Arg::Str("hi".to_owned())],
    )
    .expect("route")
    .expect("send");
    let (op, payload) = read_ws_frame(&mut ws);
    assert_eq!((op, payload.as_slice()), (1, b"hi".as_slice()));
    crate::websocket::serve("websocket:close", &[Arg::Int(ws_id)])
        .expect("route")
        .expect("close");
    crate::websocket::reset_handles();
    wait_for_stat(id, "active_conns", 0, Duration::from_secs(2));
    call_ok("http:stop", &[Arg::Int(id)]);
}

#[cfg(unix)]
fn count_open_fds() -> usize {
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    const FD_DIR: &std::ffi::CStr = c"/dev/fd";
    #[cfg(target_os = "linux")]
    const FD_DIR: &std::ffi::CStr = c"/proc/self/fd";

    // SAFETY: `FD_DIR` is a static valid NUL-terminated path.
    let dir = unsafe { libc::opendir(FD_DIR.as_ptr()) };
    if dir.is_null() {
        return 0;
    }
    let mut count = 0usize;
    loop {
        // SAFETY: `dir` is an open directory stream returned by `opendir`.
        let entry = unsafe { libc::readdir(dir) };
        if entry.is_null() {
            break;
        }
        // SAFETY: `entry` is non-null from `readdir` and `d_name` is NUL-terminated.
        let name = unsafe { std::ffi::CStr::from_ptr((*entry).d_name.as_ptr()) };
        if name != c"." && name != c".." {
            count += 1;
        }
    }
    // SAFETY: `dir` is open and closed once.
    unsafe { libc::closedir(dir) };
    // Exclude the temporary directory descriptor opened by `opendir`.
    count.saturating_sub(1)
}

#[cfg(unix)]
#[test]
fn http_server_stop_unblocks_waiting_next_events_and_reclaims_fds() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let fds_before = count_open_fds();
    let (id, _port) = bind(vec![("workers", Arg::Int(2))]);
    let fds_with_server = count_open_fds();
    assert!(
        fds_with_server > fds_before,
        "expected bound server to hold open FDs ({fds_with_server} vs {fds_before})"
    );

    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let waiter = std::thread::spawn(move || {
        ready_tx.send(()).expect("ready signal");
        let start = Instant::now();
        let res = serve(
            "http:server_next_events",
            &[Arg::Int(id), Arg::Int(5_000), Arg::Int(16)],
        )
        .expect("route registered");
        (res, start.elapsed())
    });

    ready_rx.recv().expect("waiter started");
    std::thread::sleep(Duration::from_millis(50));

    let stop_start = Instant::now();
    call_ok("http:stop", &[Arg::Int(id)]);
    let stop_elapsed = stop_start.elapsed();

    let (waiter_res, waiter_elapsed) = waiter.join().expect("waiter thread must not panic");
    assert!(
        stop_elapsed < Duration::from_secs(1),
        "server_stop took too long: {stop_elapsed:?}"
    );
    assert!(
        waiter_elapsed < Duration::from_secs(1),
        "blocked next_events waiter did not unblock promptly: {waiter_elapsed:?}"
    );
    let err = waiter_res.expect_err("blocked waiter must observe listener Closed");
    assert_eq!(err.kind(), crate::error::LeafErrorKind::Closed);

    let fds_after = count_open_fds();
    assert!(
        fds_after <= fds_before,
        "server_stop leaked FDs: before={fds_before}, with_server={fds_with_server}, after={fds_after}"
    );
}

#[cfg(unix)]
#[test]
fn http_server_two_concurrent_next_events_waiters_both_wake_on_burst() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, port) = bind(vec![("workers", Arg::Int(1))]);

    let barrier = Arc::new(std::sync::Barrier::new(3));
    let mut waiters = Vec::with_capacity(2);
    for _ in 0..2 {
        let b = Arc::clone(&barrier);
        waiters.push(std::thread::spawn(move || {
            b.wait();
            let start = Instant::now();
            let events = next_events(id, 2_000, 1);
            (events, start.elapsed())
        }));
    }

    barrier.wait();
    std::thread::sleep(Duration::from_millis(50));

    let mut c1 = connect(port);
    let mut c2 = connect(port);
    c1.write_all(b"GET /a HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .expect("req a");
    c2.write_all(b"GET /b HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .expect("req b");

    let mut seen_paths = Vec::new();
    for waiter in waiters {
        let (events, elapsed) = waiter.join().expect("waiter join");
        assert!(
            elapsed < Duration::from_secs(1),
            "waiter timed out or stalled on burst: {elapsed:?}"
        );
        assert_eq!(events.len(), 1, "expected 1 event, got {events:?}");
        seen_paths.push(field_str(&events[0], "path").to_owned());
    }
    seen_paths.sort();
    assert_eq!(seen_paths, vec!["/a".to_owned(), "/b".to_owned()]);

    // Also verify deterministically that a single `push_events` batch wakes both waiters.
    let inbox: crate::http_reactor::server_types::SharedInbox = Arc::new((
        std::sync::Mutex::new(crate::http_reactor::server_types::EventInbox::default()),
        std::sync::Condvar::new(),
    ));
    let batch_barrier = Arc::new(std::sync::Barrier::new(3));
    let mut batch_waiters = Vec::with_capacity(2);
    for _ in 0..2 {
        let ib = Arc::clone(&inbox);
        let b = Arc::clone(&batch_barrier);
        batch_waiters.push(std::thread::spawn(move || {
            b.wait();
            let start = Instant::now();
            let (lock, cv) = &*ib;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let deadline = start + Duration::from_secs(2);
            while guard.events.is_empty() && !guard.closed {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                guard = match cv.wait_timeout(guard, rem) {
                    Ok((g, _)) => g,
                    Err(p) => p.into_inner().0,
                };
            }
            let ev = guard.events.pop_front();
            (ev, start.elapsed())
        }));
    }
    batch_barrier.wait();
    std::thread::sleep(Duration::from_millis(50));
    let mut burst = vec![
        crate::http_reactor::server_types::ServerEvent::RequestEnd {
            id: "r1".to_owned(),
            connection: 1,
        },
        crate::http_reactor::server_types::ServerEvent::RequestEnd {
            id: "r2".to_owned(),
            connection: 2,
        },
    ];
    crate::http_reactor::server_events::push_events(&inbox, &mut burst);
    for waiter in batch_waiters {
        let (ev, elapsed) = waiter.join().expect("batch waiter join");
        assert!(
            ev.is_some(),
            "waiter missed event from single push_events batch"
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "waiter stalled despite notify_all: {elapsed:?}"
        );
    }

    call_ok("http:stop", &[Arg::Int(id)]);
}
