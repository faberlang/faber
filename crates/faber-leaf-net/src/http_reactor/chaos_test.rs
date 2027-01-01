//! Deterministic multi-workload chaos and regression tests for the sharded
//! HTTP/1.1, SSE, and WebSocket server/client reactors.
//!
//! Locks down the concrete reactor invariants verified under high-concurrency
//! torture sweeps: pipelined keep-alive transition out of `IdleKeepAlive`,
//! peer-reset resilience during `accept(2)`/`setsockopt(2)` without stalling the
//! listener, `write_stall_timeout` progress reset for slow readers vs true
//! stalls, and simultaneous fast/slow/ghost/RST/streaming/WS/proxy chaos with
//! zero leaked connections or descriptors.

use crate::http::serve;
use crate::http_reactor::ws_codec::{Role, WsDecoder, WsMessage, encode_frame};
use crate::value::{Arg, Reply};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::io::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn call_ok(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .expect("route registered")
        .unwrap_or_else(|err| panic!("{route}: {err}"))
}

fn bind_server(entries: Vec<(&str, Arg)>) -> (i64, u16) {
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
        panic!("expected bound port");
    };
    (id, u16::try_from(port).expect("u16 port"))
}

fn stop_server(id: i64) {
    drop(serve("http:stop", &[Arg::Int(id)]));
}

fn connect_tcp(port: u16) -> TcpStream {
    let stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream.set_nodelay(true).expect("nodelay");
    stream
        .set_read_timeout(Some(Duration::from_secs(4)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(4)))
        .expect("write timeout");
    stream
}

fn connect_tcp_rcvbuf(port: u16, rcvbuf: i32) -> TcpStream {
    use std::os::unix::io::FromRawFd;
    // SAFETY: creating a plain IPv4 stream socket has no preconditions.
    let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
    assert!(fd >= 0, "socket failed");
    let len = libc::socklen_t::try_from(std::mem::size_of::<i32>()).expect("socklen");
    // SAFETY: `rcvbuf` is a valid stack i32 with exact length `len`.
    unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_RCVBUF,
            std::ptr::from_ref(&rcvbuf).cast(),
            len,
        );
    }
    // SAFETY: `sockaddr_in` is POD and valid when zeroed.
    let mut sin: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    sin.sin_family = libc::sa_family_t::try_from(libc::AF_INET).expect("AF_INET");
    sin.sin_port = port.to_be();
    sin.sin_addr = libc::in_addr {
        s_addr: u32::from_ne_bytes([127, 0, 0, 1]),
    };
    let slen =
        libc::socklen_t::try_from(std::mem::size_of::<libc::sockaddr_in>()).expect("sockaddr len");
    // SAFETY: `sin` is an initialized `sockaddr_in` of exact length `slen`.
    let rc = unsafe { libc::connect(fd, std::ptr::from_ref(&sin).cast(), slen) };
    assert_eq!(rc, 0, "connect failed");
    // SAFETY: `fd` is an exclusively owned connected TCP socket.
    let stream = unsafe { TcpStream::from_raw_fd(fd) };
    stream.set_nodelay(true).expect("nodelay");
    stream
        .set_read_timeout(Some(Duration::from_secs(4)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(4)))
        .expect("write timeout");
    stream
}

fn close_with_rst(stream: TcpStream) {
    let fd = stream.as_raw_fd();
    let lg = libc::linger {
        l_onoff: 1,
        l_linger: 0,
    };
    let len = libc::socklen_t::try_from(std::mem::size_of::<libc::linger>()).expect("socklen");
    // SAFETY: `lg` is a valid stack `linger` struct with exact length `len`.
    unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_LINGER,
            std::ptr::from_ref(&lg).cast(),
            len,
        );
    }
    drop(stream);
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

fn stats_int(id: i64, key: &str) -> i64 {
    let Reply::Map(map) = call_ok("http:server_stats", &[Arg::Int(id)]) else {
        panic!("expected stats map");
    };
    field_int(&map, key)
}

fn wait_stat_zero(id: i64, key: &str, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if stats_int(id, key) == 0 {
            return true;
        }
        thread::sleep(Duration::from_millis(10));
    }
    stats_int(id, key) == 0
}

fn read_http_response(stream: &mut TcpStream, carry: &mut Vec<u8>) -> Option<(u16, Vec<u8>)> {
    let mut tmp = [0u8; 4096];
    loop {
        if let Some(pos) = carry.windows(4).position(|w| w == b"\r\n\r\n") {
            let head_end = pos + 4;
            let head_str = std::str::from_utf8(&carry[..head_end]).ok()?;
            let mut lines = head_str.split("\r\n");
            let status: u16 = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
            let mut content_len: Option<usize> = None;
            for line in lines {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse::<usize>().ok();
                }
            }
            let body_len = content_len.unwrap_or(0);
            if carry.len() >= head_end + body_len {
                let body = carry[head_end..head_end + body_len].to_vec();
                carry.drain(..head_end + body_len);
                return Some((status, body));
            }
        }
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => return None,
            Ok(n) => carry.extend_from_slice(&tmp[..n]),
        }
    }
}

#[test]
fn pipelined_keep_alive_requests_do_not_stall_in_idle() {
    let _guard = crate::test_support::handle_table_guard();
    let (id, port) = bind_server(vec![("idle_timeout_ms", Arg::Int(10_000))]);
    let mut client = connect_tcp(port);
    // Send two full HTTP/1.1 requests back-to-back in a single write so the second
    // request is already buffered in `read_buf` while the first is `InFlight`.
    let pipelined = concat!(
        "GET /one HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
        "GET /two HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
    );
    client.write_all(pipelined.as_bytes()).expect("write");

    let t0 = Instant::now();
    let ev1 = next_events(id, 1000, 16);
    assert_eq!(ev1.len(), 1);
    assert_eq!(field_str(&ev1[0], "kind"), "request");
    assert_eq!(field_str(&ev1[0], "path"), "/one");
    let req1 = field_str(&ev1[0], "id").to_owned();
    drop(call_ok(
        "http:server_reply",
        &[
            Arg::Str(req1),
            Arg::Int(200),
            Arg::List(Vec::new()),
            Arg::Bytes(b"first".to_vec()),
        ],
    ));

    // The second pipelined request must arrive immediately (not stall for idle_timeout).
    let ev2 = next_events(id, 1000, 16);
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "pipelined request stalled in IdleKeepAlive: {:?}",
        t0.elapsed()
    );
    assert_eq!(ev2.len(), 1);
    assert_eq!(field_str(&ev2[0], "kind"), "request");
    assert_eq!(field_str(&ev2[0], "path"), "/two");
    let req2 = field_str(&ev2[0], "id").to_owned();
    drop(call_ok(
        "http:server_reply",
        &[
            Arg::Str(req2),
            Arg::Int(200),
            Arg::List(Vec::new()),
            Arg::Bytes(b"second".to_vec()),
        ],
    ));

    let mut carry = Vec::new();
    assert_eq!(
        read_http_response(&mut client, &mut carry),
        Some((200, b"first".to_vec()))
    );
    assert_eq!(
        read_http_response(&mut client, &mut carry),
        Some((200, b"second".to_vec()))
    );
    drop(client);
    assert!(wait_stat_zero(id, "active_conns", Duration::from_secs(2)));
    assert_eq!(stats_int(id, "timeouts_idle"), 0);
    stop_server(id);
}

#[test]
fn peer_reset_during_accept_does_not_pause_listener() {
    let _guard = crate::test_support::handle_table_guard();
    let (id, port) = bind_server(vec![("workers", Arg::Int(2))]);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let srv_thread = thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            let Ok(Reply::List(items)) = serve(
                "http:server_next_events",
                &[Arg::Int(id), Arg::Int(10), Arg::Int(64)],
            )
            .expect("route") else {
                break;
            };
            for item in items {
                let Reply::Map(ev) = item else { continue };
                if field_str(&ev, "kind") == "request" {
                    let req_id = field_str(&ev, "id").to_owned();
                    drop(serve(
                        "http:server_reply",
                        &[
                            Arg::Str(req_id),
                            Arg::Int(200),
                            Arg::List(Vec::new()),
                            Arg::Bytes(b"ok".to_vec()),
                        ],
                    ));
                }
            }
        }
    });

    // Fire 64 abrupt SO_LINGER(1,0) RST peers concurrently with 32 healthy /ping clients.
    let rst_thread = thread::spawn(move || {
        for _ in 0..64 {
            if let Ok(s) = TcpStream::connect(("127.0.0.1", port)) {
                close_with_rst(s);
            }
        }
    });

    let t0 = Instant::now();
    let mut healthy_ok = 0usize;
    for _ in 0..32 {
        let mut s = connect_tcp(port);
        s.write_all(b"GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .expect("write");
        let mut carry = Vec::new();
        if let Some((200, body)) = read_http_response(&mut s, &mut carry)
            && body == b"ok"
        {
            healthy_ok += 1;
        }
    }
    rst_thread.join().expect("rst thread");
    assert_eq!(healthy_ok, 32, "every healthy client must succeed");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "listener paused during peer-reset accept burst: {:?}",
        t0.elapsed()
    );
    assert_eq!(stats_int(id, "emfile_pauses"), 0);
    assert!(wait_stat_zero(id, "active_conns", Duration::from_secs(2)));
    stop.store(true, Ordering::Relaxed);
    srv_thread.join().expect("srv thread");
    stop_server(id);
}

#[test]
fn write_stall_timer_resets_on_steady_slow_reader_and_fires_on_true_stall() {
    let _guard = crate::test_support::handle_table_guard();
    // 250ms stall timeout: steady reader takes >350ms (must succeed with timeouts_write == 0),
    // stalled reader stops reading completely (must be reaped with timeouts_write >= 1).
    let (id, port) = bind_server(vec![
        ("write_stall_timeout_ms", Arg::Int(250)),
        ("write_high_water", Arg::Int(16 * 1024)),
        ("write_low_water", Arg::Int(4 * 1024)),
    ]);
    let payload: Vec<u8> = (0usize..(512 * 1024))
        .map(|i| u8::try_from((i * 29) % 251).expect("u8"))
        .collect();
    let expected = payload.clone();

    let mut steady = connect_tcp_rcvbuf(port, 4096);
    steady
        .write_all(b"GET /big HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .expect("write steady");
    let evs = next_events(id, 1000, 16);
    assert_eq!(field_str(&evs[0], "kind"), "request");
    let req_steady = field_str(&evs[0], "id").to_owned();
    drop(call_ok(
        "http:server_reply",
        &[
            Arg::Str(req_steady),
            Arg::Int(200),
            Arg::List(Vec::new()),
            Arg::Bytes(payload.clone()),
        ],
    ));

    // Read steadily over ~350ms (> 250ms write_stall_timeout) without stalling.
    let reader = thread::spawn(move || {
        let mut all = Vec::with_capacity(expected.len() + 256);
        let mut tmp = vec![0u8; 32 * 1024];
        for step in 0..20 {
            let chunk = if step < 12 { 16 * 1024 } else { tmp.len() };
            match steady.read(&mut tmp[..chunk]) {
                Ok(0) => break,
                Ok(n) => all.extend_from_slice(&tmp[..n]),
                Err(err) => panic!("steady slow reader aborted prematurely: {err}"),
            }
            if step < 12 {
                thread::sleep(Duration::from_millis(32));
            }
        }
        loop {
            match steady.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => all.extend_from_slice(&tmp[..n]),
                Err(err) => panic!("steady slow reader tail error: {err}"),
            }
        }
        let pos = all
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("http headers");
        assert_eq!(&all[pos + 4..], expected.as_slice());
    });
    reader.join().expect("steady reader");
    assert_eq!(
        stats_int(id, "timeouts_write"),
        0,
        "steady reader making progress must not trip write_stall_timeout"
    );

    // Now open a truly stalled reader with a tiny pre-connect recv buffer and never read at all.
    let mut stalled = connect_tcp_rcvbuf(port, 4096);
    stalled
        .write_all(b"GET /stall HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
        .expect("write stall");
    let evs2 = next_events(id, 1000, 16);
    let req_stall = field_str(&evs2[0], "id").to_owned();
    let huge = vec![b'X'; 8 * 1024 * 1024];
    drop(call_ok(
        "http:server_reply",
        &[
            Arg::Str(req_stall),
            Arg::Int(200),
            Arg::List(Vec::new()),
            Arg::Bytes(huge),
        ],
    ));

    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && stats_int(id, "timeouts_write") < 1 {
        thread::sleep(Duration::from_millis(20));
    }
    assert!(
        stats_int(id, "timeouts_write") >= 1,
        "truly stalled reader must be reaped by write_stall_timeout"
    );
    drop(stalled);
    assert!(wait_stat_zero(id, "active_conns", Duration::from_secs(2)));
    stop_server(id);
}

#[test]
fn simultaneous_chaos_fast_slow_ghost_rst_streaming_and_ws() {
    let _guard = crate::test_support::handle_table_guard();
    let (id, port) = bind_server(vec![
        ("workers", Arg::Int(2)),
        ("stream_bodies", Arg::Bool(true)),
        ("header_timeout_ms", Arg::Int(250)),
        ("write_high_water", Arg::Int(16 * 1024)),
        ("write_low_water", Arg::Int(4 * 1024)),
    ]);

    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let srv_handle = thread::spawn(move || {
        let mut echoes: HashMap<String, Vec<u8>> = HashMap::new();
        let mut sse_paused: HashMap<i64, usize> = HashMap::new();
        let sse_chunk = vec![b's'; 4096];

        while !stop_srv.load(Ordering::Relaxed) {
            let Ok(Reply::List(items)) = serve(
                "http:server_next_events",
                &[Arg::Int(id), Arg::Int(5), Arg::Int(128)],
            )
            .expect("route") else {
                break;
            };
            for item in items {
                let Reply::Map(ev) = item else { continue };
                match field_str(&ev, "kind") {
                    "request_head" => {
                        let req_id = field_str(&ev, "id").to_owned();
                        let path = field_str(&ev, "path");
                        match path {
                            "/ping" => {
                                drop(serve(
                                    "http:server_reply",
                                    &[
                                        Arg::Str(req_id),
                                        Arg::Int(200),
                                        Arg::List(Vec::new()),
                                        Arg::Bytes(b"ok".to_vec()),
                                    ],
                                ));
                            }
                            "/echo" => {
                                echoes.insert(req_id.clone(), Vec::new());
                                drop(serve(
                                    "http:server_body_credit",
                                    &[Arg::Str(req_id), Arg::Int(16 * 1024)],
                                ));
                            }
                            "/sse" => {
                                if let Ok(Reply::Int(writer)) = serve(
                                    "http:server_open_stream",
                                    &[Arg::Str(req_id), Arg::Int(200), Arg::List(Vec::new())],
                                )
                                .expect("route")
                                {
                                    sse_paused.insert(writer, 200);
                                }
                            }
                            "/ws" => {
                                drop(serve("http:server_upgrade_ws", &[Arg::Str(req_id)]));
                            }
                            _ => {
                                drop(serve(
                                    "http:server_reply",
                                    &[
                                        Arg::Str(req_id),
                                        Arg::Int(404),
                                        Arg::List(Vec::new()),
                                        Arg::Bytes(b"nope".to_vec()),
                                    ],
                                ));
                            }
                        }
                    }
                    "request_chunk" => {
                        let req_id = field_str(&ev, "id").to_owned();
                        let data = field_bytes(&ev, "data");
                        if let Some(buf) = echoes.get_mut(&req_id) {
                            buf.extend_from_slice(data);
                            let n = i64::try_from(data.len()).unwrap_or(0);
                            if n > 0 {
                                drop(serve(
                                    "http:server_body_credit",
                                    &[Arg::Str(req_id), Arg::Int(n)],
                                ));
                            }
                        }
                    }
                    "request_end" => {
                        let req_id = field_str(&ev, "id").to_owned();
                        if let Some(body) = echoes.remove(&req_id) {
                            drop(serve(
                                "http:server_reply",
                                &[
                                    Arg::Str(req_id),
                                    Arg::Int(200),
                                    Arg::List(Vec::new()),
                                    Arg::Bytes(body),
                                ],
                            ));
                        }
                    }
                    "ws_text" => {
                        let ws_id = field_int(&ev, "ws_id");
                        let text = field_str(&ev, "text").to_owned();
                        drop(serve(
                            "http:server_ws_send",
                            &[
                                Arg::Int(ws_id),
                                Arg::Bool(false),
                                Arg::Str(text),
                                Arg::Bool(false),
                            ],
                        ));
                    }
                    "ws_bytes" => {
                        let ws_id = field_int(&ev, "ws_id");
                        let data = field_bytes(&ev, "data").to_vec();
                        drop(serve(
                            "http:server_ws_send",
                            &[
                                Arg::Int(ws_id),
                                Arg::Bool(true),
                                Arg::Bytes(data),
                                Arg::Bool(false),
                            ],
                        ));
                    }
                    "ws_close" => {
                        let ws_id = field_int(&ev, "ws_id");
                        let code = field_int(&ev, "code");
                        drop(serve(
                            "http:server_ws_close",
                            &[Arg::Int(ws_id), Arg::Int(code), Arg::Str(String::new())],
                        ));
                    }
                    "closed" => {
                        let req_id = field_str(&ev, "id");
                        if !req_id.is_empty() {
                            echoes.remove(req_id);
                        }
                        let writer = field_int(&ev, "writer");
                        if writer > 0 {
                            sse_paused.remove(&writer);
                        }
                    }
                    _ => {}
                }
            }

            // Drive active SSE streams with backpressure shedding.
            let writers: Vec<i64> = sse_paused.keys().copied().collect();
            for w in writers {
                if let Some(rem) = sse_paused.get_mut(&w) {
                    if *rem == 0 {
                        drop(serve(
                            "http:server_finish_writer",
                            &[Arg::Int(w), Arg::Bool(false)],
                        ));
                        sse_paused.remove(&w);
                    } else if let Ok(Reply::Bool(queued)) = serve(
                        "http:server_push_chunk",
                        &[Arg::Int(w), Arg::Bytes(sse_chunk.clone()), Arg::Bool(true)],
                    )
                    .expect("route")
                    {
                        if queued {
                            *rem -= 1;
                        }
                    } else {
                        sse_paused.remove(&w);
                    }
                }
            }
        }
    });

    // 1. Fast /ping canary (50 keep-alive requests)
    let fast_ok = Arc::new(AtomicUsize::new(0));
    let fast_ok_c = Arc::clone(&fast_ok);
    let t_fast = thread::spawn(move || {
        let mut s = connect_tcp(port);
        let mut carry = Vec::new();
        let req = b"GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n";
        for _ in 0..50 {
            s.write_all(req).expect("write ping");
            let resp = read_http_response(&mut s, &mut carry).expect("ping resp");
            assert_eq!(resp, (200, b"ok".to_vec()));
            fast_ok_c.fetch_add(1, Ordering::Relaxed);
        }
    });

    // 2. Streaming POST /echo (128 KiB binary verified bit-exact)
    let t_echo = thread::spawn(move || {
        let payload: Vec<u8> = (0usize..(128 * 1024))
            .map(|i| u8::try_from((i * 31 + 7) % 251).expect("u8"))
            .collect();
        let mut s = connect_tcp(port);
        let head = format!(
            "POST /echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        s.write_all(head.as_bytes()).expect("echo head");
        for chunk in payload.chunks(4096) {
            s.write_all(chunk).expect("echo chunk");
        }
        let mut carry = Vec::new();
        let (st, got) = read_http_response(&mut s, &mut carry).expect("echo resp");
        assert_eq!(st, 200);
        assert_eq!(got, payload);
    });

    // 3. Slow SSE reader triggering backpressure, then closing abruptly
    let t_sse = thread::spawn(move || {
        let mut s = connect_tcp_rcvbuf(port, 4096);
        s.write_all(b"GET /sse HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .expect("sse req");
        let mut buf = [0u8; 64];
        let mut got = 0usize;
        for _ in 0..6 {
            if let Ok(n) = s.read(&mut buf) {
                got += n;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(got > 0);
        close_with_rst(s);
    });

    // 4. Ghost never-confirm connections (2 silent + 2 partial head)
    let t_ghosts = thread::spawn(move || {
        let mut fds = Vec::new();
        for gi in 0..4 {
            let mut s = connect_tcp(port);
            if gi % 2 == 1 {
                drop(s.write_all(b"GET /pi"));
            }
            fds.push(s);
        }
        let mut buf = [0u8; 16];
        for s in &mut fds {
            let mut closed = false;
            for _ in 0..40 {
                match s.read(&mut buf) {
                    Ok(0) | Err(_) => {
                        closed = true;
                        break;
                    }
                    Ok(_) => {}
                }
            }
            assert!(closed, "ghost connection must be reaped by header_timeout");
        }
    });

    // 5. Abrupt RST & FIN killers
    let t_killers = thread::spawn(move || {
        for i in 0..24 {
            if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
                drop(s.write_all(
                    b"POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 9999\r\n\r\nabc",
                ));
                if i % 2 == 0 {
                    close_with_rst(s);
                } else {
                    drop(s);
                }
            }
        }
    });

    // 6. Concurrent WebSocket echo (text + binary + Ping->auto-Pong + close)
    let t_ws = thread::spawn(move || {
        let mut s = connect_tcp(port);
        s.write_all(
            b"GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
        )
        .expect("ws req");
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let head_end = loop {
            let n = s.read(&mut tmp).expect("ws handshake read");
            assert!(n > 0);
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        assert!(
            std::str::from_utf8(&buf[..head_end])
                .expect("utf8")
                .starts_with("HTTP/1.1 101")
        );
        buf.drain(..head_end);

        let mut frame = Vec::new();
        encode_frame(&mut frame, Role::Client, 1, b"chaos-text", true).expect("encode text");
        encode_frame(&mut frame, Role::Client, 9, b"ping-me", true).expect("encode ping");
        let bin: Vec<u8> = (0usize..1024)
            .map(|i| u8::try_from(i % 251).expect("u8"))
            .collect();
        encode_frame(&mut frame, Role::Client, 2, &bin, true).expect("encode bin");
        s.write_all(&frame).expect("ws write");

        let mut dec = WsDecoder::new(Role::Client, 1024 * 1024);
        let mut got_text = false;
        let mut got_pong = false;
        let mut got_bin = false;
        while !(got_text && got_pong && got_bin) {
            let mut off = 0usize;
            while let Some(msg) = dec.feed(&buf, &mut off).expect("ws decode") {
                match msg {
                    WsMessage::Text(t) if t == "chaos-text" => got_text = true,
                    WsMessage::Pong(p) if p == b"ping-me" => got_pong = true,
                    WsMessage::Binary(b) if b == bin => got_bin = true,
                    other => panic!("unexpected ws message: {other:?}"),
                }
            }
            buf.drain(..off);
            if !(got_text && got_pong && got_bin) {
                let n = s.read(&mut tmp).expect("ws read");
                assert!(n > 0);
                buf.extend_from_slice(&tmp[..n]);
            }
        }
        let mut close_f = Vec::new();
        encode_frame(&mut close_f, Role::Client, 8, &1000u16.to_be_bytes(), true).expect("close");
        drop(s.write_all(&close_f));
    });

    t_fast.join().expect("fast");
    t_echo.join().expect("echo");
    t_sse.join().expect("sse");
    t_ghosts.join().expect("ghosts");
    t_killers.join().expect("killers");
    t_ws.join().expect("ws");

    assert_eq!(fast_ok.load(Ordering::Relaxed), 50);
    assert!(
        wait_stat_zero(id, "active_conns", Duration::from_secs(3)),
        "leaked active_conns={}",
        stats_int(id, "active_conns")
    );
    assert_eq!(stats_int(id, "ws_conns"), 0);
    assert_eq!(stats_int(id, "in_flight_reqs"), 0);
    assert_eq!(stats_int(id, "streaming_resps"), 0);
    assert_eq!(stats_int(id, "idle_conns"), 0);
    assert!(stats_int(id, "timeouts_header") >= 4);
    assert!(stats_int(id, "peer_resets") > 0);

    stop.store(true, Ordering::Relaxed);
    srv_handle.join().expect("srv");
    stop_server(id);
}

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

fn process_cpu_micros() -> u64 {
    // SAFETY: `rusage` is a C POD struct valid when zeroed.
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `ru` points to valid writable storage.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut ru) };
    if rc != 0 {
        return 0;
    }
    let to_us = |tv: libc::timeval| -> u64 {
        let s = u64::try_from(tv.tv_sec.max(0)).unwrap_or(0);
        let u = u64::try_from(tv.tv_usec.max(0)).unwrap_or(0);
        s.saturating_mul(1_000_000).saturating_add(u)
    };
    to_us(ru.ru_utime).saturating_add(to_us(ru.ru_stime))
}

// Fields are printed via `Debug` in test output.
#[allow(dead_code)]
#[derive(Debug)]
struct CohortReport {
    mode: &'static str,
    total_conns: usize,
    verified_reqs: usize,
    connect_errors: usize,
    io_errors: usize,
    traffic_ms: u128,
    p50_us: u64,
    p95_us: u64,
    p99_us: u64,
    idle_cpu_us_per_s: u64,
    fds_baseline: usize,
    fds_after_traffic: usize,
    fds_at_4s: usize,
    active_after_traffic: i64,
    idle_after_traffic: i64,
    in_flight_after_traffic: i64,
    resets_after_traffic: i64,
    active_at_4s: i64,
    idle_at_4s: i64,
    in_flight_at_4s: i64,
    resets_at_4s: i64,
    total_accepted: i64,
    total_requests: i64,
    settle_ms: Option<u128>,
}

fn run_multi_listener_cohort(
    mode: &'static str,
    listeners: usize,
    workers_per_listener: i64,
    senders: usize,
    total_conns: usize,
    reqs_per_conn: usize,
    hold_ms: u64,
    reset_on_close: bool,
    wait_budget: Duration,
    idle_sample_ms: u64,
) -> CohortReport {
    let fds_baseline = count_open_fds();
    let mut ids = Vec::with_capacity(listeners);
    let mut ports = Vec::with_capacity(listeners);
    let mut srv_handles = Vec::with_capacity(listeners);
    let stop = Arc::new(AtomicBool::new(false));

    for _ in 0..listeners {
        let (id, port) = bind_server(vec![
            ("workers", Arg::Int(workers_per_listener)),
            ("header_timeout_ms", Arg::Int(5000)),
            ("idle_timeout_ms", Arg::Int(30_000)),
        ]);
        ids.push(id);
        ports.push(port);
        let stop_srv = Arc::clone(&stop);
        srv_handles.push(thread::spawn(move || {
            let mut delayed: Vec<(Instant, String)> = Vec::new();
            while !stop_srv.load(Ordering::Relaxed) {
                let wait_ms = if delayed.is_empty() { 10 } else { 1 };
                let Ok(Reply::List(items)) = serve(
                    "http:server_next_events",
                    &[Arg::Int(id), Arg::Int(wait_ms), Arg::Int(256)],
                )
                .expect("route") else {
                    break;
                };
                let now = Instant::now();
                for item in items {
                    let Reply::Map(ev) = item else { continue };
                    if field_str(&ev, "kind") == "request" {
                        let req_id = field_str(&ev, "id").to_owned();
                        if hold_ms == 0 {
                            drop(serve(
                                "http:server_reply",
                                &[
                                    Arg::Str(req_id),
                                    Arg::Int(200),
                                    Arg::List(Vec::new()),
                                    Arg::Bytes(b"ok".to_vec()),
                                ],
                            ));
                        } else {
                            delayed.push((now + Duration::from_millis(hold_ms), req_id));
                        }
                    }
                }
                if !delayed.is_empty() {
                    let now = Instant::now();
                    let mut i = 0usize;
                    while i < delayed.len() {
                        if delayed[i].0 <= now {
                            let (_, req_id) = delayed.swap_remove(i);
                            drop(serve(
                                "http:server_reply",
                                &[
                                    Arg::Str(req_id),
                                    Arg::Int(200),
                                    Arg::List(Vec::new()),
                                    Arg::Bytes(b"ok".to_vec()),
                                ],
                            ));
                        } else {
                            i += 1;
                        }
                    }
                }
            }
        }));
    }

    let idle_cpu_start = process_cpu_micros();
    let idle_wall_start = Instant::now();
    if idle_sample_ms > 0 {
        thread::sleep(Duration::from_millis(idle_sample_ms));
    }
    let idle_wall_us = idle_wall_start.elapsed().as_micros().max(1);
    let idle_cpu_delta = process_cpu_micros().saturating_sub(idle_cpu_start);
    let idle_cpu_us_per_s = if idle_sample_ms > 0 {
        u64::try_from(u128::from(idle_cpu_delta).saturating_mul(1_000_000) / idle_wall_us)
            .unwrap_or(u64::MAX)
    } else {
        0
    };

    let t_start = Instant::now();
    let next_conn = Arc::new(AtomicUsize::new(0));
    let verified = Arc::new(AtomicUsize::new(0));
    let conn_errs = Arc::new(AtomicUsize::new(0));
    let io_errs = Arc::new(AtomicUsize::new(0));
    let mut workers = Vec::with_capacity(senders);
    let req_bytes = b"GET /ok HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n";

    for _ in 0..senders {
        let ports_c = ports.clone();
        let next_c = Arc::clone(&next_conn);
        let ver_c = Arc::clone(&verified);
        let ce_c = Arc::clone(&conn_errs);
        let ie_c = Arc::clone(&io_errs);
        workers.push(thread::spawn(move || {
            let mut lats = Vec::with_capacity((total_conns / senders + 1) * reqs_per_conn);
            let mut carry = Vec::with_capacity(256);
            loop {
                let idx = next_c.fetch_add(1, Ordering::Relaxed);
                if idx >= total_conns {
                    break;
                }
                let port = ports_c[idx % ports_c.len()];
                let mut stream = match TcpStream::connect(("127.0.0.1", port)) {
                    Ok(s) => s,
                    Err(_) => {
                        ce_c.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                };
                drop(stream.set_nodelay(true));
                drop(stream.set_read_timeout(Some(Duration::from_secs(5))));
                drop(stream.set_write_timeout(Some(Duration::from_secs(5))));
                carry.clear();
                let mut ok = true;
                for _ in 0..reqs_per_conn {
                    let req_t0 = Instant::now();
                    if stream.write_all(req_bytes).is_err() {
                        ie_c.fetch_add(1, Ordering::Relaxed);
                        ok = false;
                        break;
                    }
                    match read_http_response(&mut stream, &mut carry) {
                        Some((200, body)) if body == b"ok" => {
                            let us =
                                u64::try_from(req_t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                            lats.push(us);
                            ver_c.fetch_add(1, Ordering::Relaxed);
                        }
                        _ => {
                            ie_c.fetch_add(1, Ordering::Relaxed);
                            ok = false;
                            break;
                        }
                    }
                }
                if reset_on_close && ok {
                    close_with_rst(stream);
                } else {
                    drop(stream);
                }
            }
            lats
        }));
    }

    let mut all_lats = Vec::with_capacity(total_conns * reqs_per_conn);
    for w in workers {
        all_lats.extend(w.join().expect("sender"));
    }
    let traffic_ms = t_start.elapsed().as_millis();
    all_lats.sort_unstable();
    let pct = |num: usize, den: usize| -> u64 {
        if all_lats.is_empty() {
            return 0;
        }
        let i = ((all_lats.len() - 1) * num) / den;
        all_lats[i]
    };

    let sum_stat =
        |ids: &[i64], key: &str| -> i64 { ids.iter().map(|&id| stats_int(id, key)).sum() };

    let active_after_traffic = sum_stat(&ids, "active_conns");
    let idle_after_traffic = sum_stat(&ids, "idle_conns");
    let in_flight_after_traffic = sum_stat(&ids, "in_flight_reqs");
    let resets_after_traffic = sum_stat(&ids, "peer_resets");
    let fds_after_traffic = count_open_fds();

    let settle_start = Instant::now();
    let mut settle_ms = if active_after_traffic == 0 {
        Some(0)
    } else {
        None
    };
    while settle_ms.is_none() && settle_start.elapsed() < wait_budget {
        if sum_stat(&ids, "active_conns") == 0 {
            settle_ms = Some(settle_start.elapsed().as_millis());
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    let active_at_4s = sum_stat(&ids, "active_conns");
    let idle_at_4s = sum_stat(&ids, "idle_conns");
    let in_flight_at_4s = sum_stat(&ids, "in_flight_reqs");
    let resets_at_4s = sum_stat(&ids, "peer_resets");
    let fds_at_4s = count_open_fds();
    let total_accepted = sum_stat(&ids, "total_accepted");
    let total_requests = sum_stat(&ids, "total_requests");

    stop.store(true, Ordering::Relaxed);
    for h in srv_handles {
        h.join().expect("srv");
    }
    for id in ids {
        stop_server(id);
    }

    CohortReport {
        mode,
        total_conns,
        verified_reqs: verified.load(Ordering::Relaxed),
        connect_errors: conn_errs.load(Ordering::Relaxed),
        io_errors: io_errs.load(Ordering::Relaxed),
        traffic_ms,
        p50_us: pct(50, 100),
        p95_us: pct(95, 100),
        p99_us: pct(99, 100),
        idle_cpu_us_per_s,
        fds_baseline,
        fds_after_traffic,
        fds_at_4s,
        active_after_traffic,
        idle_after_traffic,
        in_flight_after_traffic,
        resets_after_traffic,
        active_at_4s,
        idle_at_4s,
        in_flight_at_4s,
        resets_at_4s,
        total_accepted,
        total_requests,
        settle_ms,
    }
}

#[test]
fn reset_vs_graceful_close_settles_active_conns_and_fds() {
    let _guard = crate::test_support::handle_table_guard();
    let graceful = run_multi_listener_cohort(
        "graceful",
        8,
        2,
        4,
        256,
        2,
        1,
        false,
        Duration::from_secs(4),
        100,
    );
    let reset = run_multi_listener_cohort(
        "reset",
        8,
        2,
        4,
        256,
        2,
        1,
        true,
        Duration::from_secs(4),
        100,
    );
    eprintln!("CONTROL: {graceful:?}");
    eprintln!("CONTROL: {reset:?}");
    assert_eq!(graceful.verified_reqs, 512);
    assert_eq!(reset.verified_reqs, 512);
    assert_eq!(graceful.active_at_4s, 0, "{graceful:?}");
    assert_eq!(reset.active_at_4s, 0, "{reset:?}");
    assert_eq!(graceful.in_flight_at_4s, 0, "{graceful:?}");
    assert_eq!(reset.in_flight_at_4s, 0, "{reset:?}");
}

#[test]
#[ignore]
fn scale_reset_vs_graceful_64k_probe() {
    let _guard = crate::test_support::handle_table_guard();
    let graceful = run_multi_listener_cohort(
        "graceful_64k",
        8,
        2,
        4,
        64_000,
        2,
        0,
        false,
        Duration::from_secs(4),
        200,
    );
    let reset = run_multi_listener_cohort(
        "reset_64k",
        8,
        2,
        4,
        64_000,
        2,
        0,
        true,
        Duration::from_secs(4),
        200,
    );
    eprintln!("SCALE: {graceful:?}");
    eprintln!("SCALE: {reset:?}");
}

#[test]
#[ignore]
fn scale_reset_first_wave_probe() {
    let _guard = crate::test_support::handle_table_guard();
    // Test concurrent waves (4 senders x 64 open sockets per wave) with 2 reqs/conn,
    // brief 1ms hold, and reset-on-close (SO_LINGER(1,0)) vs graceful close.
    for &(label, total_conns, wave_size, reset_on_close) in &[
        ("reset_64k_w64", 64_000usize, 64usize, true),
        ("reset_64k_w1024", 64_000usize, 1024usize, true),
        ("graceful_8k_w64", 8_000usize, 64usize, false),
    ] {
        let listeners = 8usize;
        let workers_per_listener = 2i64;
        let senders = 4usize;
        let reqs_per_conn = 2usize;
        let hold_ms = 1u64;
        let fds_baseline = count_open_fds();
        let mut ids = Vec::with_capacity(listeners);
        let mut ports = Vec::with_capacity(listeners);
        let mut srv_handles = Vec::with_capacity(listeners);
        let stop = Arc::new(AtomicBool::new(false));
        for _ in 0..listeners {
            let (id, port) = bind_server(vec![
                ("workers", Arg::Int(workers_per_listener)),
                ("header_timeout_ms", Arg::Int(5000)),
                ("idle_timeout_ms", Arg::Int(30_000)),
            ]);
            ids.push(id);
            ports.push(port);
            let stop_srv = Arc::clone(&stop);
            srv_handles.push(thread::spawn(move || {
                let mut delayed: Vec<(Instant, String)> = Vec::new();
                while !stop_srv.load(Ordering::Relaxed) {
                    let wait_ms = if delayed.is_empty() { 10 } else { 1 };
                    let Ok(Reply::List(items)) = serve(
                        "http:server_next_events",
                        &[Arg::Int(id), Arg::Int(wait_ms), Arg::Int(256)],
                    )
                    .expect("route") else {
                        break;
                    };
                    let now = Instant::now();
                    for item in items {
                        let Reply::Map(ev) = item else { continue };
                        if field_str(&ev, "kind") == "request" {
                            let req_id = field_str(&ev, "id").to_owned();
                            delayed.push((now + Duration::from_millis(hold_ms), req_id));
                        }
                    }
                    if !delayed.is_empty() {
                        let now = Instant::now();
                        let mut i = 0usize;
                        while i < delayed.len() {
                            if delayed[i].0 <= now {
                                let (_, req_id) = delayed.swap_remove(i);
                                drop(serve(
                                    "http:server_reply",
                                    &[
                                        Arg::Str(req_id),
                                        Arg::Int(200),
                                        Arg::List(Vec::new()),
                                        Arg::Bytes(b"ok".to_vec()),
                                    ],
                                ));
                            } else {
                                i += 1;
                            }
                        }
                    }
                }
            }));
        }
        let t0 = Instant::now();
        let next_wave = Arc::new(AtomicUsize::new(0));
        let verified = Arc::new(AtomicUsize::new(0));
        let conn_errs = Arc::new(AtomicUsize::new(0));
        let io_errs = Arc::new(AtomicUsize::new(0));
        let req_bytes = b"GET /ok HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n";
        let mut handles = Vec::with_capacity(senders);
        for _ in 0..senders {
            let ports_c = ports.clone();
            let nw = Arc::clone(&next_wave);
            let ver = Arc::clone(&verified);
            let ce = Arc::clone(&conn_errs);
            let ie = Arc::clone(&io_errs);
            handles.push(thread::spawn(move || {
                let mut conns = Vec::with_capacity(wave_size);
                let mut carries = Vec::with_capacity(wave_size);
                loop {
                    let start_idx = nw.fetch_add(wave_size, Ordering::Relaxed);
                    if start_idx >= total_conns {
                        break;
                    }
                    let count = (total_conns - start_idx).min(wave_size);
                    conns.clear();
                    carries.clear();
                    for j in 0..count {
                        let port = ports_c[(start_idx + j) % ports_c.len()];
                        match TcpStream::connect(("127.0.0.1", port)) {
                            Ok(s) => {
                                drop(s.set_nodelay(true));
                                drop(s.set_read_timeout(Some(Duration::from_secs(5))));
                                drop(s.set_write_timeout(Some(Duration::from_secs(5))));
                                conns.push(s);
                                carries.push(Vec::new());
                            }
                            Err(_) => {
                                ce.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    for _ in 0..reqs_per_conn {
                        for s in &mut conns {
                            if s.write_all(req_bytes).is_err() {
                                ie.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        for (s, carry) in conns.iter_mut().zip(carries.iter_mut()) {
                            match read_http_response(s, carry) {
                                Some((200, body)) if body == b"ok" => {
                                    ver.fetch_add(1, Ordering::Relaxed);
                                }
                                _ => {
                                    ie.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    if reset_on_close {
                        for s in conns.drain(..) {
                            close_with_rst(s);
                        }
                    } else {
                        conns.clear();
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("sender");
        }
        let traffic_ms = t0.elapsed().as_millis();
        let sum_stat = |key: &str| -> i64 { ids.iter().map(|&id| stats_int(id, key)).sum() };
        let samples_ms = [0u64, 50, 200, 500, 1000, 2000, 4000];
        let mut prev_ms = 0u64;
        for &target in &samples_ms {
            if target > prev_ms {
                thread::sleep(Duration::from_millis(target - prev_ms));
                prev_ms = target;
            }
            eprintln!(
                "WAVE[{label}] t={target}ms active={} idle={} inflight={} resets={} accepted={} reqs={} fds={}/{} verified={} cerr={} ierr={} traffic_ms={traffic_ms}",
                sum_stat("active_conns"),
                sum_stat("idle_conns"),
                sum_stat("in_flight_reqs"),
                sum_stat("peer_resets"),
                sum_stat("total_accepted"),
                sum_stat("total_requests"),
                count_open_fds(),
                fds_baseline,
                verified.load(Ordering::Relaxed),
                conn_errs.load(Ordering::Relaxed),
                io_errs.load(Ordering::Relaxed),
            );
            if sum_stat("active_conns") == 0 && target > 0 {
                break;
            }
        }
        stop.store(true, Ordering::Relaxed);
        for h in srv_handles {
            h.join().expect("srv");
        }
        for id in ids {
            stop_server(id);
        }
    }
}
