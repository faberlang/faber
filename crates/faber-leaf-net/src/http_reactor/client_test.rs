#[cfg(unix)]
mod unix_tests {
    use crate::http::{is_route, reset_handles, serve};
    use crate::http_reactor::sys::build_http_server_tls;
    use crate::http_reactor::ws_codec::{
        Role, WsDecoder, WsMessage, encode_binary, encode_close, encode_ping, encode_text,
        serialize_server_upgrade_response, validate_server_upgrade_headers,
    };
    use crate::value::{Arg, Reply};
    use rustls::{ServerConfig, ServerConnection, StreamOwned};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    fn call_ok(route: &str, args: &[Arg]) -> Reply {
        assert!(is_route(route), "route not registered: {route}");
        serve(route, args)
            .unwrap_or_else(|| panic!("missing route {route}"))
            .unwrap_or_else(|err| panic!("route {route} failed: {err}"))
    }

    fn as_int(reply: &Reply) -> i64 {
        match reply {
            Reply::Int(v) => *v,
            other => panic!("expected Int, got {other:?}"),
        }
    }

    fn as_bool(reply: &Reply) -> bool {
        match reply {
            Reply::Bool(v) => *v,
            other => panic!("expected Bool, got {other:?}"),
        }
    }

    fn field<'a>(fields: &'a [(String, Reply)], name: &str) -> &'a Reply {
        fields.iter().find(|(k, _)| k == name).map_or_else(
            || panic!("missing field `{name}` in {fields:?}"),
            |(_, v)| v,
        )
    }

    fn field_str<'a>(fields: &'a [(String, Reply)], name: &str) -> &'a str {
        match field(fields, name) {
            Reply::Str(s) => s.as_str(),
            other => panic!("expected Str for `{name}`, got {other:?}"),
        }
    }

    fn field_int(fields: &[(String, Reply)], name: &str) -> i64 {
        as_int(field(fields, name))
    }

    fn field_bytes<'a>(fields: &'a [(String, Reply)], name: &str) -> &'a [u8] {
        match field(fields, name) {
            Reply::Bytes(b) => b.as_slice(),
            other => panic!("expected Bytes for `{name}`, got {other:?}"),
        }
    }

    fn poll_events(pool_id: i64, timeout_ms: i64, max_events: i64) -> Vec<Vec<(String, Reply)>> {
        let Reply::List(items) = call_ok(
            "http:client_next_events",
            &[
                Arg::Int(pool_id),
                Arg::Int(timeout_ms),
                Arg::Int(max_events),
            ],
        ) else {
            panic!("expected List from client_next_events");
        };
        items
            .into_iter()
            .map(|item| match item {
                Reply::Map(fields) => fields,
                other => panic!("expected Map event, got {other:?}"),
            })
            .collect()
    }

    type ParsedHead = (String, Vec<(String, String)>, Vec<u8>);

    fn read_http_head<S: Read>(stream: &mut S) -> Option<ParsedHead> {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            let n = match stream.read(&mut tmp) {
                Ok(0) | Err(_) => return None,
                Ok(n) => n,
            };
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head_end = pos + 4;
                let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
                let mut lines = head.split("\r\n");
                let req_line = lines.next().unwrap_or("").to_owned();
                let headers = lines
                    .filter_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        Some((k.trim().to_owned(), v.trim().to_owned()))
                    })
                    .collect();
                let leftover = buf[head_end..].to_vec();
                return Some((req_line, headers, leftover));
            }
        }
    }

    fn read_chunked_body<S: Read>(stream: &mut S, initial: Vec<u8>) -> Vec<u8> {
        let mut raw = initial;
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut tmp = [0u8; 4096];
        loop {
            while !raw[pos..].windows(2).any(|w| w == b"\r\n") {
                let n = stream.read(&mut tmp).unwrap();
                assert!(n > 0, "unexpected EOF reading chunk size");
                raw.extend_from_slice(&tmp[..n]);
            }
            let rel = raw[pos..].windows(2).position(|w| w == b"\r\n").unwrap();
            let size_str = std::str::from_utf8(&raw[pos..pos + rel]).unwrap().trim();
            let size = usize::from_str_radix(size_str, 16).unwrap();
            pos += rel + 2;
            if size == 0 {
                break;
            }
            while raw.len() - pos < size + 2 {
                let n = stream.read(&mut tmp).unwrap();
                assert!(n > 0, "unexpected EOF reading chunk data");
                raw.extend_from_slice(&tmp[..n]);
            }
            out.extend_from_slice(&raw[pos..pos + size]);
            pos += size + 2;
        }
        out
    }

    fn stats_map(pool_id: i64) -> Vec<(String, Reply)> {
        match call_ok("http:client_stats", &[Arg::Int(pool_id)]) {
            Reply::Map(fields) => fields,
            other => panic!("expected stats Map, got {other:?}"),
        }
    }

    fn ws_server_handshake<S: Read + Write>(stream: &mut S) {
        let (_req_line, headers, _leftover) = read_http_head(stream).unwrap();
        let accept = validate_server_upgrade_headers(&headers).unwrap();
        let mut resp = Vec::new();
        serialize_server_upgrade_response(&mut resp, &accept, &[]).unwrap();
        stream.write_all(&resp).unwrap();
        stream.flush().unwrap();
    }

    fn ws_server_echo_loop<S: Read + Write>(stream: &mut S) {
        ws_server_handshake(stream);
        let mut ping_sent = false;
        let mut pong_received = false;
        let mut dec = WsDecoder::new(Role::Server, 16 * 1024 * 1024);
        let mut buf = [0u8; 4096];
        loop {
            let n = match stream.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            let mut off = 0;
            while let Some(msg) = dec.feed(&buf[..n], &mut off).unwrap() {
                match msg {
                    WsMessage::Text(text) => {
                        let mut out = Vec::new();
                        encode_text(&mut out, Role::Server, &format!("echo:{text}")).unwrap();
                        if !ping_sent {
                            encode_ping(&mut out, Role::Server, b"hb-42").unwrap();
                            ping_sent = true;
                        }
                        stream.write_all(&out).unwrap();
                        stream.flush().unwrap();
                    }
                    WsMessage::Binary(data) => {
                        let mut out = Vec::new();
                        encode_binary(&mut out, Role::Server, &data).unwrap();
                        stream.write_all(&out).unwrap();
                        stream.flush().unwrap();
                    }
                    WsMessage::Pong(payload) => {
                        assert_eq!(payload, b"hb-42");
                        pong_received = true;
                    }
                    WsMessage::Ping(payload) => {
                        let mut out = Vec::new();
                        encode_text(&mut out, Role::Server, &String::from_utf8_lossy(&payload))
                            .unwrap();
                        stream.write_all(&out).unwrap();
                        stream.flush().unwrap();
                    }
                    WsMessage::Close { code, reason } => {
                        assert!(pong_received, "client must have auto-replied Pong to Ping");
                        let mut out = Vec::new();
                        encode_close(&mut out, Role::Server, code, &reason).unwrap();
                        stream.write_all(&out).unwrap();
                        stream.flush().unwrap();
                        return;
                    }
                }
            }
        }
    }

    fn test_lock() -> std::sync::MutexGuard<'static, ()> {
        crate::test_support::handle_table_guard()
    }

    #[test]
    fn keep_alive_reuse_preserves_client_port_and_hits_pool() {
        let _guard = test_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let srv = thread::spawn(move || {
            let (mut sock, peer) = listener.accept().unwrap();
            let mut ports = Vec::new();
            for i in 0..3 {
                let Some((_line, _hdrs, _left)) = read_http_head(&mut sock) else {
                    break;
                };
                ports.push(peer.port());
                let body = format!("reply-{i}");
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
                    body.len()
                );
                sock.write_all(resp.as_bytes()).unwrap();
                sock.flush().unwrap();
            }
            // Keep the socket open until the client checks `idle_conns == 1`.
            let _wait = release_rx.recv();
            ports
        });

        let pool_id = as_int(&call_ok("http:client_open_pool", &[]));
        let url = format!("http://{addr}/ping");
        for i in 0..3 {
            let req_id = as_int(&call_ok(
                "http:client_start",
                &[
                    Arg::Int(pool_id),
                    Arg::Str("GET".to_owned()),
                    Arg::Str(url.clone()),
                    Arg::Nil,
                    Arg::List(Vec::new()),
                ],
            ));
            let events = poll_events(pool_id, 2000, 16);
            assert_eq!(events.len(), 1);
            let ev = &events[0];
            assert_eq!(field_str(ev, "kind"), "response");
            assert_eq!(field_int(ev, "req_id"), req_id);
            assert_eq!(field_int(ev, "status"), 200);
            assert_eq!(field_bytes(ev, "body"), format!("reply-{i}").as_bytes());
        }

        let stats = stats_map(pool_id);
        assert_eq!(field_int(&stats, "pool_misses"), 1);
        assert_eq!(field_int(&stats, "pool_hits"), 2);
        assert_eq!(field_int(&stats, "total_requests"), 3);
        assert_eq!(field_int(&stats, "idle_conns"), 1);
        assert_eq!(field_int(&stats, "errors"), 0);

        // Once the server closes the idle keep-alive socket, the reactor evicts it automatically.
        let _sent = release_tx.send(());
        let ports = srv.join().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while field_int(&stats_map(pool_id), "idle_conns") != 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(field_int(&stats_map(pool_id), "idle_conns"), 0);

        call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
        assert_eq!(ports.len(), 3);
        assert_eq!(ports[0], ports[1]);
        assert_eq!(ports[1], ports[2]);
    }

    #[test]
    fn concurrent_multiplexed_requests_complete_out_of_order_with_exact_bytes() {
        let _guard = test_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let accepted_srv = Arc::clone(&accepted);
        let stop_srv = Arc::clone(&stop);
        let srv = thread::spawn(move || {
            let mut handlers = Vec::new();
            while accepted_srv.load(Ordering::Relaxed) < 24 && !stop_srv.load(Ordering::Relaxed) {
                let Ok((mut sock, _)) = listener.accept() else {
                    break;
                };
                accepted_srv.fetch_add(1, Ordering::Relaxed);
                handlers.push(thread::spawn(move || {
                    let Some((line, _hdrs, _left)) = read_http_head(&mut sock) else {
                        return;
                    };
                    if line.contains("/slow/") {
                        thread::sleep(Duration::from_millis(120));
                    }
                    let payload = [0x00u8, 0xFF, 0xFE, 0x7F, 0x80];
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nX-Path: {}\r\n\r\n",
                        payload.len(),
                        line.split_whitespace().nth(1).unwrap_or("/")
                    );
                    sock.write_all(head.as_bytes()).unwrap();
                    sock.write_all(&payload).unwrap();
                    sock.flush().unwrap();
                }));
            }
            for h in handlers {
                drop(h.join());
            }
        });

        let pool_id = as_int(&call_ok("http:client_open_pool", &[]));
        let mut slow_ids = Vec::new();
        let mut fast_ids = Vec::new();
        for i in 0..24 {
            let is_slow = i < 4;
            let path = if is_slow {
                format!("/slow/{i}")
            } else {
                format!("/fast/{i}")
            };
            let req_id = as_int(&call_ok(
                "http:client_start",
                &[
                    Arg::Int(pool_id),
                    Arg::Str("GET".to_owned()),
                    Arg::Str(format!("http://{addr}{path}")),
                    Arg::Map(vec![("X-Idx".to_owned(), Arg::Str(i.to_string()))]),
                    Arg::Strs(Vec::new()),
                ],
            ));
            if is_slow {
                slow_ids.push(req_id);
            } else {
                fast_ids.push(req_id);
            }
        }

        let mut order = Vec::new();
        let mut seen = 0usize;
        let deadline = Instant::now() + Duration::from_secs(5);
        while seen < 24 && Instant::now() < deadline {
            for ev in poll_events(pool_id, 500, 64) {
                assert_eq!(field_str(&ev, "kind"), "response");
                assert_eq!(field_int(&ev, "status"), 200);
                assert_eq!(field_bytes(&ev, "body"), &[0x00, 0xFF, 0xFE, 0x7F, 0x80]);
                order.push(field_int(&ev, "req_id"));
                seen += 1;
            }
        }
        assert_eq!(seen, 24);
        let first_fast_pos = order.iter().position(|id| fast_ids.contains(id)).unwrap();
        let first_slow_pos = order.iter().position(|id| slow_ids.contains(id)).unwrap();
        assert!(
            first_fast_pos < first_slow_pos,
            "fast request should finish ahead of slow request: {order:?}"
        );

        stop.store(true, Ordering::Relaxed);
        call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
        srv.join().unwrap();
    }

    #[test]
    fn streaming_upload_and_streaming_download_sse_chunks() {
        let _guard = test_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let (_line, headers, leftover) = read_http_head(&mut sock).unwrap();
            assert!(
                headers
                    .iter()
                    .any(|(k, v)| k.eq_ignore_ascii_case("transfer-encoding")
                        && v.eq_ignore_ascii_case("chunked"))
            );
            let uploaded = read_chunked_body(&mut sock, leftover);
            assert_eq!(uploaded, b"part-one|part-two");
            sock.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
            )
            .unwrap();
            sock.flush().unwrap();
            for msg in ["data: a\n\n", "data: b\n\n"] {
                let frame = format!("{:x}\r\n{msg}\r\n", msg.len());
                sock.write_all(frame.as_bytes()).unwrap();
                sock.flush().unwrap();
                thread::sleep(Duration::from_millis(15));
            }
            sock.write_all(b"0\r\n\r\n").unwrap();
            sock.flush().unwrap();
        });

        let pool_id = as_int(&call_ok("http:client_open_pool", &[]));
        let req_id = as_int(&call_ok(
            "http:client_start_stream",
            &[
                Arg::Int(pool_id),
                Arg::Str("POST".to_owned()),
                Arg::Str(format!("http://{addr}/upload")),
                Arg::Nil,
                Arg::Bool(true),
            ],
        ));
        assert!(as_bool(&call_ok(
            "http:client_send_body",
            &[
                Arg::Int(pool_id),
                Arg::Int(req_id),
                Arg::Str("part-one".to_owned()),
            ],
        )));
        assert!(as_bool(&call_ok(
            "http:client_send_body",
            &[
                Arg::Int(pool_id),
                Arg::Int(req_id),
                Arg::Bytes(b"|part-two".to_vec()),
            ],
        )));
        call_ok(
            "http:client_finish_body",
            &[Arg::Int(pool_id), Arg::Int(req_id)],
        );

        let mut got_head = false;
        let mut body = Vec::new();
        let mut got_end = false;
        let deadline = Instant::now() + Duration::from_secs(3);
        while !got_end && Instant::now() < deadline {
            for ev in poll_events(pool_id, 500, 16) {
                match field_str(&ev, "kind") {
                    "response_head" => {
                        assert_eq!(field_int(&ev, "status"), 200);
                        got_head = true;
                    }
                    "response_chunk" => body.extend_from_slice(field_bytes(&ev, "data")),
                    "response_end" => got_end = true,
                    other => panic!("unexpected event kind: {other}"),
                }
            }
        }
        assert!(got_head);
        assert!(got_end);
        assert_eq!(body, b"data: a\n\ndata: b\n\n");

        call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
        srv.join().unwrap();
    }

    #[test]
    fn websocket_client_text_binary_auto_pong_and_close() {
        let _guard = test_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            ws_server_echo_loop(&mut sock);
        });

        let pool_id = as_int(&call_ok("http:client_open_pool", &[]));
        let ws_id = as_int(&call_ok(
            "http:client_ws_connect",
            &[Arg::Int(pool_id), Arg::Str(format!("ws://{addr}/ws"))],
        ));

        let open_evs = poll_events(pool_id, 2000, 8);
        assert_eq!(open_evs.len(), 1);
        assert_eq!(field_str(&open_evs[0], "kind"), "ws_open");
        assert_eq!(field_int(&open_evs[0], "ws_id"), ws_id);

        assert!(as_bool(&call_ok(
            "http:client_ws_send",
            &[
                Arg::Int(pool_id),
                Arg::Int(ws_id),
                Arg::Bool(false),
                Arg::Str("hello".to_owned()),
            ],
        )));
        assert!(as_bool(&call_ok(
            "http:client_ws_send",
            &[
                Arg::Int(pool_id),
                Arg::Int(ws_id),
                Arg::Bool(true),
                Arg::Bytes(vec![0x00, 0xFF, 0x01, 0xFE]),
            ],
        )));

        let mut got_text = false;
        let mut got_bin = false;
        let deadline = Instant::now() + Duration::from_secs(3);
        while (!got_text || !got_bin) && Instant::now() < deadline {
            for ev in poll_events(pool_id, 500, 16) {
                match field_str(&ev, "kind") {
                    "ws_text" => {
                        assert_eq!(field_str(&ev, "text"), "echo:hello");
                        got_text = true;
                    }
                    "ws_bytes" => {
                        assert_eq!(field_bytes(&ev, "data"), &[0x00, 0xFF, 0x01, 0xFE]);
                        got_bin = true;
                    }
                    other => panic!("unexpected ws event: {other}"),
                }
            }
        }
        assert!(got_text && got_bin);

        let stats = stats_map(pool_id);
        assert_eq!(field_int(&stats, "ws_conns"), 1);
        assert_eq!(field_int(&stats, "total_ws_messages"), 2);

        call_ok(
            "http:client_ws_close",
            &[
                Arg::Int(pool_id),
                Arg::Int(ws_id),
                Arg::Int(1000),
                Arg::Str("done".to_owned()),
            ],
        );
        let close_evs = poll_events(pool_id, 2000, 8);
        assert!(
            close_evs
                .iter()
                .any(|ev| field_str(ev, "kind") == "ws_close" && field_int(ev, "code") == 1000)
        );

        call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
        srv.join().unwrap();
    }

    #[test]
    fn https_and_wss_with_custom_rcgen_ca() {
        let _guard = test_lock();
        let cert = rcgen::generate_simple_self_signed(vec!["127.0.0.1".to_owned()]).unwrap();
        let cert_pem = cert.cert.pem();
        let key_pem = cert.key_pair.serialize_pem();
        let server_cfg: Arc<ServerConfig> =
            build_http_server_tls(&cert_pem, &key_pem, None).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            // Connection 1: HTTPS GET
            let (tcp1, _) = listener.accept().unwrap();
            let conn1 = ServerConnection::new(Arc::clone(&server_cfg)).unwrap();
            let mut tls1 = StreamOwned::new(conn1, tcp1);
            let (_line, _hdrs, _left) = read_http_head(&mut tls1).unwrap();
            tls1.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\ntls-hello")
                .unwrap();
            tls1.flush().unwrap();

            // Connection 2: WSS echo
            let (tcp2, _) = listener.accept().unwrap();
            let conn2 = ServerConnection::new(server_cfg).unwrap();
            let mut tls2 = StreamOwned::new(conn2, tcp2);
            ws_server_echo_loop(&mut tls2);
        });

        let pool_id = as_int(&call_ok(
            "http:client_open_pool",
            &[Arg::Map(vec![("ca".to_owned(), Arg::Str(cert_pem))])],
        ));
        let req_id = as_int(&call_ok(
            "http:client_start",
            &[
                Arg::Int(pool_id),
                Arg::Str("GET".to_owned()),
                Arg::Str(format!("https://127.0.0.1:{}/secure", addr.port())),
            ],
        ));
        let evs = poll_events(pool_id, 3000, 8);
        assert_eq!(field_str(&evs[0], "kind"), "response", "{:?}", evs[0]);
        assert_eq!(field_int(&evs[0], "req_id"), req_id);
        assert_eq!(field_int(&evs[0], "status"), 200);
        assert_eq!(field_bytes(&evs[0], "body"), b"tls-hello");

        let ws_id = as_int(&call_ok(
            "http:client_ws_connect",
            &[
                Arg::Int(pool_id),
                Arg::Str(format!("wss://127.0.0.1:{}/ws", addr.port())),
            ],
        ));
        let open = poll_events(pool_id, 3000, 8);
        assert_eq!(field_str(&open[0], "kind"), "ws_open", "{:?}", open[0]);
        assert_eq!(field_int(&open[0], "ws_id"), ws_id);

        assert!(as_bool(&call_ok(
            "http:client_ws_send",
            &[
                Arg::Int(pool_id),
                Arg::Int(ws_id),
                Arg::Bool(false),
                Arg::Str("secret".to_owned()),
            ],
        )));
        let msg = poll_events(pool_id, 3000, 8);
        assert_eq!(field_str(&msg[0], "kind"), "ws_text");
        assert_eq!(field_str(&msg[0], "text"), "echo:secret");

        call_ok(
            "http:client_ws_close",
            &[Arg::Int(pool_id), Arg::Int(ws_id), Arg::Int(1000)],
        );
        let _closed = poll_events(pool_id, 3000, 8);

        call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
        srv.join().unwrap();
    }

    #[test]
    fn timeout_cancel_abrupt_close_and_stale_idle_eviction() {
        let _guard = test_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let srv = thread::spawn(move || {
            let mut handlers = Vec::new();
            while !stop_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut sock, _)) => {
                        let _ = sock.set_nonblocking(false);
                        handlers.push(thread::spawn(move || {
                            let Some((line, _hdrs, _left)) = read_http_head(&mut sock) else {
                                return;
                            };
                            if line.contains("/timeout") || line.contains("/cancel") {
                                thread::sleep(Duration::from_millis(250));
                            } else if line.contains("/reset") {
                                // Drop without replying.
                            } else if line.contains("/old") {
                                sock.write_all(
                                    b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: keep-alive\r\n\r\nold1",
                                )
                                .unwrap();
                                sock.flush().unwrap();
                                thread::sleep(Duration::from_millis(25));
                            } else if line.contains("/new") {
                                sock.write_all(
                                    b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nnew2",
                                )
                                .unwrap();
                                sock.flush().unwrap();
                            }
                        }));
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
            for h in handlers {
                drop(h.join());
            }
        });

        let pool_id = as_int(&call_ok("http:client_open_pool", &[]));

        // 1. Timeout
        let r1 = as_int(&call_ok(
            "http:client_start",
            &[
                Arg::Int(pool_id),
                Arg::Str("GET".to_owned()),
                Arg::Str(format!("http://{addr}/timeout")),
                Arg::Nil,
                Arg::Nil,
                Arg::Bool(false),
                Arg::Int(60),
            ],
        ));
        let e1 = poll_events(pool_id, 2000, 8);
        assert_eq!(field_str(&e1[0], "kind"), "error", "{:?}", e1[0]);
        assert_eq!(field_int(&e1[0], "req_id"), r1);
        assert_eq!(field_str(&e1[0], "error_kind"), "TimedOut");

        // 2. Explicit cancel
        let r2 = as_int(&call_ok(
            "http:client_start",
            &[
                Arg::Int(pool_id),
                Arg::Str("GET".to_owned()),
                Arg::Str(format!("http://{addr}/cancel")),
            ],
        ));
        call_ok("http:client_cancel", &[Arg::Int(pool_id), Arg::Int(r2)]);
        let e2 = poll_events(pool_id, 2000, 8);
        assert_eq!(field_str(&e2[0], "kind"), "error", "{:?}", e2[0]);
        assert_eq!(field_int(&e2[0], "req_id"), r2);
        assert_eq!(field_str(&e2[0], "error_kind"), "Cancelled");

        // 3. Abrupt close
        let r3 = as_int(&call_ok(
            "http:client_start",
            &[
                Arg::Int(pool_id),
                Arg::Str("GET".to_owned()),
                Arg::Str(format!("http://{addr}/reset")),
            ],
        ));
        let e3 = poll_events(pool_id, 2000, 8);
        assert_eq!(field_str(&e3[0], "kind"), "error", "{:?}", e3[0]);
        assert_eq!(field_int(&e3[0], "req_id"), r3);
        assert_eq!(field_str(&e3[0], "error_kind"), "ConnectionReset");

        // 4. Keep-alive response parked idle, then server closes it
        let _r4 = as_int(&call_ok(
            "http:client_start",
            &[
                Arg::Int(pool_id),
                Arg::Str("GET".to_owned()),
                Arg::Str(format!("http://{addr}/old")),
            ],
        ));
        let e4 = poll_events(pool_id, 2000, 8);
        assert_eq!(field_str(&e4[0], "kind"), "response", "{:?}", e4[0]);
        assert_eq!(field_bytes(&e4[0], "body"), b"old1");

        thread::sleep(Duration::from_millis(80));

        // 5. Next request transparently evicts stale socket and succeeds on a fresh connection
        let _r5 = as_int(&call_ok(
            "http:client_start",
            &[
                Arg::Int(pool_id),
                Arg::Str("GET".to_owned()),
                Arg::Str(format!("http://{addr}/new")),
            ],
        ));
        let e5 = poll_events(pool_id, 2000, 8);
        assert_eq!(field_str(&e5[0], "kind"), "response", "{:?}", e5[0]);
        assert_eq!(field_bytes(&e5[0], "body"), b"new2");

        let stats = stats_map(pool_id);
        assert!(field_int(&stats, "timeouts") >= 1);
        assert!(field_int(&stats, "errors") >= 2);

        stop.store(true, Ordering::Relaxed);
        call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
        srv.join().unwrap();
    }

    fn header_list(pairs: &[(&str, &str)]) -> Arg {
        Arg::List(
            pairs
                .iter()
                .map(|(name, value)| {
                    Arg::Map(vec![
                        ("name".to_owned(), Arg::Str((*name).to_owned())),
                        ("value".to_owned(), Arg::Str((*value).to_owned())),
                    ])
                })
                .collect(),
        )
    }

    fn read_raw_http_head<S: Read>(stream: &mut S) -> (String, Vec<(String, String)>, Vec<u8>) {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            let n = stream.read(&mut tmp).unwrap();
            assert!(n > 0, "unexpected EOF reading HTTP request head");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head_end = pos + 4;
                let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
                let mut lines = head.split("\r\n");
                let req_line = lines.next().unwrap_or("").to_owned();
                let headers = lines
                    .filter_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        Some((k.to_owned(), v.trim_start().to_owned()))
                    })
                    .collect();
                return (req_line, headers, buf[head_end..].to_vec());
            }
        }
    }

    fn read_until_chunked_terminator<S: Read>(stream: &mut S, mut raw: Vec<u8>) -> Vec<u8> {
        let mut tmp = [0u8; 4096];
        while !raw.ends_with(b"0\r\n\r\n") {
            let n = stream.read(&mut tmp).unwrap();
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&tmp[..n]);
        }
        raw
    }

    #[test]
    fn encode_http_request_validates_streaming_framing() {
        use crate::http_reactor::client_io::encode_http_request;
        use crate::http_reactor::parser::ParseError;

        let mut out = Vec::new();
        encode_http_request(&mut out, "POST", "/s", "127.0.0.1", &[], &[], true).unwrap();
        let head = String::from_utf8(out).unwrap();
        assert_eq!(head.matches("Transfer-Encoding: chunked\r\n").count(), 1);
        assert!(!head.to_ascii_lowercase().contains("content-length:"));

        let mut preserved = Vec::new();
        encode_http_request(
            &mut preserved,
            "POST",
            "/s",
            "127.0.0.1",
            &[("tRaNsFeR-eNcOdInG".to_owned(), " ChUnKeD\t".to_owned())],
            &[],
            true,
        )
        .unwrap();
        let preserved_head = String::from_utf8(preserved).unwrap();
        assert_eq!(
            preserved_head
                .to_ascii_lowercase()
                .matches("transfer-encoding:")
                .count(),
            1
        );
        assert!(preserved_head.contains("tRaNsFeR-eNcOdInG:  ChUnKeD\t\r\n"));

        let bad_cases: &[&[(&str, &str)]] = &[
            &[("Content-Length", "0")],
            &[("CoNtEnT-lEnGtH", "5")],
            &[("Transfer-Encoding", "gzip")],
            &[("transfer-encoding", "chunked, gzip")],
            &[("TRANSFER-ENCODING", "chunked, chunked")],
            &[("Transfer-Encoding", "")],
            &[("Transfer-Encoding", "\rchunked")],
            &[
                ("Transfer-Encoding", "chunked"),
                ("transfer-encoding", "chunked"),
            ],
            &[("Content-Length", "5"), ("Transfer-Encoding", "chunked")],
            &[("transfer-encoding", "chunked"), ("CONTENT-LENGTH", "0")],
        ];
        for headers in bad_cases {
            let owned: Vec<(String, String)> = headers
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            let mut buf = Vec::new();
            let err = encode_http_request(&mut buf, "POST", "/s", "127.0.0.1", &owned, &[], true)
                .unwrap_err();
            assert!(
                matches!(err, ParseError::InvalidHeader(_)),
                "expected InvalidHeader for {headers:?}, got {err:?}"
            );
            assert!(buf.is_empty(), "must not serialize bytes for {headers:?}");
        }

        let mut fixed = Vec::new();
        encode_http_request(
            &mut fixed,
            "POST",
            "/f",
            "127.0.0.1",
            &[
                ("Content-Length".to_owned(), "999".to_owned()),
                ("Transfer-Encoding".to_owned(), "chunked".to_owned()),
            ],
            b"hello",
            false,
        )
        .unwrap();
        let fixed_str = String::from_utf8(fixed).unwrap();
        assert_eq!(fixed_str.matches("Content-Length: 5\r\n").count(), 1);
        assert!(
            !fixed_str
                .to_ascii_lowercase()
                .contains("transfer-encoding:")
        );
        assert!(fixed_str.ends_with("\r\n\r\nhello"));
    }

    #[test]
    fn start_stream_rejects_invalid_framing_before_queueing_or_writing() {
        let _guard = test_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let accepted_srv = Arc::clone(&accepted);
        let stop_srv = Arc::clone(&stop);
        let srv = thread::spawn(move || {
            while !stop_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut sock, _)) => {
                        accepted_srv.fetch_add(1, Ordering::Relaxed);
                        let mut sink = [0u8; 64];
                        let _ = sock.read(&mut sink);
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        let pool_id = as_int(&call_ok("http:client_open_pool", &[]));
        let url = format!("http://{addr}/stream");
        let list_cases: &[&[(&str, &str)]] = &[
            &[("Content-Length", "0")],
            &[("content-length", "5")],
            &[("CoNtEnT-lEnGtH", "1")],
            &[("Transfer-Encoding", "gzip")],
            &[("transfer-encoding", "identity")],
            &[("TRANSFER-ENCODING", "chunked, gzip")],
            &[("Transfer-Encoding", "gzip, chunked")],
            &[("Transfer-Encoding", "chunked, chunked")],
            &[("Transfer-Encoding", "")],
            &[("Transfer-Encoding", "   ")],
            &[("Transfer-Encoding", "\rchunked")],
            &[
                ("Transfer-Encoding", "chunked"),
                ("transfer-encoding", "chunked"),
            ],
            &[
                ("Transfer-Encoding", "chunked"),
                ("Transfer-Encoding", "gzip"),
            ],
            &[("Content-Length", "5"), ("Transfer-Encoding", "chunked")],
            &[("transfer-encoding", "chunked"), ("CONTENT-LENGTH", "0")],
        ];
        for headers in list_cases {
            let err = serve(
                "http:client_start_stream",
                &[
                    Arg::Int(pool_id),
                    Arg::Str("POST".to_owned()),
                    Arg::Str(url.clone()),
                    header_list(headers),
                ],
            )
            .unwrap()
            .unwrap_err();
            assert_eq!(
                err.kind(),
                crate::error::LeafErrorKind::InvalidArgument,
                "expected InvalidArgument for {headers:?}"
            );
            assert_eq!(err.route(), "http:client_start_stream");
        }

        let map_headers = Arg::Map(vec![
            ("tRaNsFeR-eNcOdInG".to_owned(), Arg::Str("gzip".to_owned())),
            ("cOnTeNt-LeNgTh".to_owned(), Arg::Str("3".to_owned())),
        ]);
        let err = serve(
            "http:client_start_stream",
            &[
                Arg::Int(pool_id),
                Arg::Str("POST".to_owned()),
                Arg::Str(url),
                map_headers,
            ],
        )
        .unwrap()
        .unwrap_err();
        assert_eq!(err.kind(), crate::error::LeafErrorKind::InvalidArgument);
        assert_eq!(err.route(), "http:client_start_stream");

        assert!(poll_events(pool_id, 50, 16).is_empty());
        let stats = stats_map(pool_id);
        assert_eq!(field_int(&stats, "total_requests"), 0);
        assert_eq!(field_int(&stats, "in_flight_reqs"), 0);
        assert_eq!(field_int(&stats, "active_conns"), 0);
        assert_eq!(field_int(&stats, "idle_conns"), 0);
        assert_eq!(field_int(&stats, "pool_misses"), 0);
        assert_eq!(field_int(&stats, "pool_hits"), 0);
        assert_eq!(field_int(&stats, "bytes_out"), 0);
        assert_eq!(field_int(&stats, "errors"), 0);
        assert_eq!(accepted.load(Ordering::Relaxed), 0);

        stop.store(true, Ordering::Relaxed);
        call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
        srv.join().unwrap();
    }

    #[test]
    fn streaming_request_wire_framing_and_fixed_body_control() {
        let _guard = test_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            let mut captured = Vec::new();
            for i in 0..3 {
                let (mut sock, _) = listener.accept().unwrap();
                sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                let (line, headers, leftover) = read_raw_http_head(&mut sock);
                let body = if i < 2 {
                    read_until_chunked_terminator(&mut sock, leftover)
                } else {
                    let mut raw = leftover;
                    let mut tmp = [0u8; 64];
                    while raw.len() < 5 {
                        let n = sock.read(&mut tmp).unwrap();
                        assert!(n > 0, "unexpected EOF reading fixed body");
                        raw.extend_from_slice(&tmp[..n]);
                    }
                    raw
                };
                captured.push((line, headers, body));
                sock.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                )
                .unwrap();
                sock.flush().unwrap();
            }
            captured
        });

        let pool_id = as_int(&call_ok("http:client_open_pool", &[]));

        // 1. Streaming request with absent framing headers emits exactly one chunked header.
        let r1 = as_int(&call_ok(
            "http:client_start_stream",
            &[
                Arg::Int(pool_id),
                Arg::Str("POST".to_owned()),
                Arg::Str(format!("http://{addr}/absent")),
                Arg::Nil,
            ],
        ));
        assert!(as_bool(&call_ok(
            "http:client_send_body",
            &[
                Arg::Int(pool_id),
                Arg::Int(r1),
                Arg::Str("part-one".to_owned()),
            ],
        )));
        assert!(as_bool(&call_ok(
            "http:client_send_body",
            &[
                Arg::Int(pool_id),
                Arg::Int(r1),
                Arg::Bytes(b"|part-two".to_vec()),
            ],
        )));
        call_ok(
            "http:client_finish_body",
            &[Arg::Int(pool_id), Arg::Int(r1)],
        );
        let ev1 = poll_events(pool_id, 2000, 8);
        assert_eq!(field_str(&ev1[0], "kind"), "response");
        assert_eq!(field_int(&ev1[0], "status"), 200);

        // 2. Streaming request with single valid mixed-case chunked header preserves it.
        let r2 = as_int(&call_ok(
            "http:client_start_stream",
            &[
                Arg::Int(pool_id),
                Arg::Str("POST".to_owned()),
                Arg::Str(format!("http://{addr}/valid-mixed")),
                header_list(&[("tRaNsFeR-eNcOdInG", "ChUnKeD")]),
            ],
        ));
        assert!(as_bool(&call_ok(
            "http:client_send_body",
            &[Arg::Int(pool_id), Arg::Int(r2), Arg::Str("ab".to_owned())],
        )));
        assert!(as_bool(&call_ok(
            "http:client_send_body",
            &[Arg::Int(pool_id), Arg::Int(r2), Arg::Bytes(b"cde".to_vec()),],
        )));
        call_ok(
            "http:client_finish_body",
            &[Arg::Int(pool_id), Arg::Int(r2)],
        );
        let ev2 = poll_events(pool_id, 2000, 8);
        assert_eq!(field_str(&ev2[0], "kind"), "response");
        assert_eq!(field_int(&ev2[0], "status"), 200);

        // 3. Fixed-body control remains Content-Length framed and unaffected.
        let _r3 = as_int(&call_ok(
            "http:client_start",
            &[
                Arg::Int(pool_id),
                Arg::Str("POST".to_owned()),
                Arg::Str(format!("http://{addr}/fixed")),
                header_list(&[("Content-Length", "999"), ("Transfer-Encoding", "chunked")]),
                Arg::Bytes(b"hello".to_vec()),
            ],
        ));
        let ev3 = poll_events(pool_id, 2000, 8);
        assert_eq!(field_str(&ev3[0], "kind"), "response");
        assert_eq!(field_int(&ev3[0], "status"), 200);

        call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);
        let captured = srv.join().unwrap();
        assert_eq!(captured.len(), 3);

        // Verify absent-header streaming request.
        assert!(captured[0].0.starts_with("POST /absent HTTP/1.1"));
        let te0: Vec<_> = captured[0]
            .1
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("transfer-encoding"))
            .collect();
        assert_eq!(
            te0,
            vec![&("Transfer-Encoding".to_owned(), "chunked".to_owned())]
        );
        assert!(
            !captured[0]
                .1
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        );
        assert_eq!(
            captured[0].2,
            b"8\r\npart-one\r\n9\r\n|part-two\r\n0\r\n\r\n"
        );

        // Verify preserved mixed-case valid chunked request.
        assert!(captured[1].0.starts_with("POST /valid-mixed HTTP/1.1"));
        let te1: Vec<_> = captured[1]
            .1
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("transfer-encoding"))
            .collect();
        assert_eq!(
            te1,
            vec![&("tRaNsFeR-eNcOdInG".to_owned(), "ChUnKeD".to_owned())]
        );
        assert!(
            !captured[1]
                .1
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        );
        assert_eq!(captured[1].2, b"2\r\nab\r\n3\r\ncde\r\n0\r\n\r\n");

        // Verify fixed-body control.
        assert!(captured[2].0.starts_with("POST /fixed HTTP/1.1"));
        let cl2: Vec<_> = captured[2]
            .1
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .collect();
        assert_eq!(cl2, vec![&("Content-Length".to_owned(), "5".to_owned())]);
        assert!(
            !captured[2]
                .1
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("transfer-encoding"))
        );
        assert_eq!(captured[2].2, b"hello");
    }

    #[test]
    fn rejected_transfer_coding_closes_reused_socket_without_pooling() {
        let _guard = test_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let srv = thread::spawn(move || {
            let mut ports = Vec::new();
            // Connection 1: serve one valid keep-alive response, then a rejected
            // transfer-coding response on the same reused socket. Keep it open
            // until the client verifies the socket was not re-pooled.
            let (mut sock1, peer1) = listener.accept().unwrap();
            let _req1 = read_http_head(&mut sock1).unwrap();
            ports.push(peer1.port());
            sock1
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok",
                )
                .unwrap();
            sock1.flush().unwrap();

            let _req2 = read_http_head(&mut sock1).unwrap();
            ports.push(peer1.port());
            sock1
                .write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, gzip\r\nContent-Length: 5\r\nConnection: keep-alive\r\n\r\n",
                )
                .unwrap();
            sock1.flush().unwrap();

            // Connection 2: must be a fresh TCP connection because connection 1 was closed.
            let (mut sock2, peer2) = listener.accept().unwrap();
            let _req3 = read_http_head(&mut sock2).unwrap();
            ports.push(peer2.port());
            sock2
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nfresh",
                )
                .unwrap();
            sock2.flush().unwrap();

            let _wait = release_rx.recv();
            ports
        });

        let pool_id = as_int(&call_ok("http:client_open_pool", &[]));
        let url = format!("http://{addr}/check");

        let req1 = as_int(&call_ok(
            "http:client_start",
            &[
                Arg::Int(pool_id),
                Arg::Str("GET".to_owned()),
                Arg::Str(url.clone()),
            ],
        ));
        let ev1 = poll_events(pool_id, 2000, 8);
        assert_eq!(ev1.len(), 1);
        assert_eq!(field_str(&ev1[0], "kind"), "response");
        assert_eq!(field_int(&ev1[0], "req_id"), req1);
        assert_eq!(field_bytes(&ev1[0], "body"), b"ok");
        assert_eq!(field_int(&stats_map(pool_id), "idle_conns"), 1);

        let req2 = as_int(&call_ok(
            "http:client_start",
            &[
                Arg::Int(pool_id),
                Arg::Str("GET".to_owned()),
                Arg::Str(url.clone()),
            ],
        ));
        let ev2 = poll_events(pool_id, 2000, 8);
        assert_eq!(ev2.len(), 1);
        assert_eq!(field_str(&ev2[0], "kind"), "error");
        assert_eq!(field_int(&ev2[0], "req_id"), req2);
        assert_eq!(field_str(&ev2[0], "error_kind"), "Protocol");

        let after_err = stats_map(pool_id);
        assert_eq!(field_int(&after_err, "idle_conns"), 0);
        assert_eq!(field_int(&after_err, "active_conns"), 0);
        assert_eq!(field_int(&after_err, "pool_hits"), 1);
        assert_eq!(field_int(&after_err, "pool_misses"), 1);
        assert_eq!(field_int(&after_err, "errors"), 1);

        let req3 = as_int(&call_ok(
            "http:client_start",
            &[Arg::Int(pool_id), Arg::Str("GET".to_owned()), Arg::Str(url)],
        ));
        let ev3 = poll_events(pool_id, 2000, 8);
        assert_eq!(ev3.len(), 1);
        assert_eq!(field_str(&ev3[0], "kind"), "response");
        assert_eq!(field_int(&ev3[0], "req_id"), req3);
        assert_eq!(field_bytes(&ev3[0], "body"), b"fresh");

        let after_ok = stats_map(pool_id);
        assert_eq!(field_int(&after_ok, "idle_conns"), 0);
        assert_eq!(field_int(&after_ok, "pool_hits"), 1);
        assert_eq!(field_int(&after_ok, "pool_misses"), 2);

        let _sent = release_tx.send(());
        let ports = srv.join().unwrap();
        call_ok("http:client_close_pool", &[Arg::Int(pool_id)]);

        assert_eq!(ports.len(), 3);
        assert_eq!(
            ports[0], ports[1],
            "second request should reuse connection 1"
        );
        assert_ne!(
            ports[2], ports[0],
            "third request must not reuse rejected socket"
        );
    }

    #[test]
    fn reset_handles_closes_open_client_pools() {
        let _guard = test_lock();
        let pool_id = as_int(&call_ok("http:client_open_pool", &[]));
        reset_handles();
        let err = serve("http:client_stats", &[Arg::Int(pool_id)])
            .unwrap()
            .unwrap_err();
        assert_eq!(err.kind(), crate::error::LeafErrorKind::Closed);
    }

    fn closed_loopback_addr() -> std::net::SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        addr
    }

    fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn dns_fallback_http_preserves_host_and_pool_key() {
        use crate::http_reactor::client_pool::ClientPool;
        use crate::http_reactor::client_types::{
            ClientCmd, ClientEvent, ClientPoolConfig, parse_client_url,
        };

        let dead_addr = closed_loopback_addr();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let live_addr = listener.local_addr().unwrap();
        let expected_host = format!("service.test:{}", live_addr.port());
        let expected_host_srv = expected_host.clone();
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);

        let srv = thread::spawn(move || {
            let (mut sock, peer) = listener.accept().unwrap();
            let mut ports = Vec::new();
            for i in 0..2 {
                let (_line, headers, _left) = read_http_head(&mut sock).unwrap();
                assert_eq!(
                    header_value(&headers, "host"),
                    Some(expected_host_srv.as_str())
                );
                ports.push(peer.port());
                let body = format!("ok-{i}");
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
                    body.len()
                );
                sock.write_all(resp.as_bytes()).unwrap();
                sock.flush().unwrap();
            }
            let _wait = done_rx.recv();
            ports
        });

        let lookup_calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&lookup_calls);
        let pool = ClientPool::open_with_lookup(
            ClientPoolConfig::default(),
            Arc::new(move |host, port| {
                assert_eq!(host, "service.test");
                assert_eq!(port, live_addr.port());
                calls_ref.fetch_add(1, Ordering::Relaxed);
                Ok(vec![dead_addr, live_addr])
            }),
        )
        .unwrap();

        let url = parse_client_url(
            "http:client_start",
            &format!("http://{expected_host}/hello"),
            false,
        )
        .unwrap();
        for (req_id, expected_body) in [(1_i64, b"ok-0".as_slice()), (2_i64, b"ok-1".as_slice())] {
            assert!(pool.send_cmd(ClientCmd::StartHttp {
                req_id,
                url: url.clone(),
                method: "GET".to_owned(),
                headers: Vec::new(),
                body: Vec::new(),
                streaming_req: false,
                stream_response: false,
                timeout_ms: Some(3_000),
            }));
            let evs = pool.next_events(3_000, 8);
            assert_eq!(evs.len(), 1, "{evs:?}");
            match &evs[0] {
                ClientEvent::Response {
                    req_id: got_id,
                    status,
                    body,
                    ..
                } => {
                    assert_eq!(*got_id, req_id);
                    assert_eq!(*status, 200);
                    assert_eq!(body.as_slice(), expected_body);
                }
                other => panic!("expected Response, got {other:?}"),
            }
        }

        let snap = pool.stats();
        assert_eq!(lookup_calls.load(Ordering::Relaxed), 1);
        assert_eq!(snap.pool_misses, 1);
        assert_eq!(snap.pool_hits, 1);
        assert_eq!(snap.idle_conns, 1);
        assert_eq!(snap.in_flight_reqs, 0);
        assert_eq!(snap.errors, 0);

        let _ = done_tx.send(());
        pool.close();
        let ports = srv.join().unwrap();
        assert_eq!(ports.len(), 2);
        assert_eq!(ports[0], ports[1]);
    }

    #[test]
    fn dns_fallback_https_preserves_tls_identity() {
        use crate::http_reactor::client_pool::ClientPool;
        use crate::http_reactor::client_types::{
            ClientCmd, ClientEvent, ClientPoolConfig, parse_client_url,
        };

        let cert = rcgen::generate_simple_self_signed(vec!["service.test".to_owned()]).unwrap();
        let cert_pem = cert.cert.pem();
        let key_pem = cert.key_pair.serialize_pem();
        let server_cfg: Arc<ServerConfig> =
            build_http_server_tls(&cert_pem, &key_pem, None).unwrap();

        let dead_addr = closed_loopback_addr();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let live_addr = listener.local_addr().unwrap();
        let expected_host = format!("service.test:{}", live_addr.port());
        let expected_host_srv = expected_host.clone();

        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let srv = thread::spawn(move || {
            let (tcp, _) = listener.accept().unwrap();
            let conn = ServerConnection::new(server_cfg).unwrap();
            let mut tls = StreamOwned::new(conn, tcp);
            let (_line, headers, _left) = read_http_head(&mut tls).unwrap();
            assert_eq!(tls.conn.server_name(), Some("service.test"));
            assert_eq!(
                header_value(&headers, "host"),
                Some(expected_host_srv.as_str())
            );
            tls.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\ntls-second")
                .unwrap();
            tls.flush().unwrap();
            let _wait = done_rx.recv();
            tls.conn.send_close_notify();
            let _ = tls.flush();
        });

        let cfg = ClientPoolConfig {
            ca_pem: Some(cert_pem),
            ..ClientPoolConfig::default()
        };
        let pool = ClientPool::open_with_lookup(
            cfg,
            Arc::new(move |host, port| {
                assert_eq!(host, "service.test");
                assert_eq!(port, live_addr.port());
                Ok(vec![dead_addr, live_addr])
            }),
        )
        .unwrap();

        let url = parse_client_url(
            "http:client_start",
            &format!("https://{expected_host}/secure"),
            false,
        )
        .unwrap();
        assert!(pool.send_cmd(ClientCmd::StartHttp {
            req_id: 10,
            url,
            method: "GET".to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
            streaming_req: false,
            stream_response: false,
            timeout_ms: Some(3_000),
        }));
        let evs = pool.next_events(3_000, 8);
        assert_eq!(evs.len(), 1, "{evs:?}");
        match &evs[0] {
            ClientEvent::Response {
                req_id,
                status,
                body,
                ..
            } => {
                assert_eq!(*req_id, 10);
                assert_eq!(*status, 200);
                assert_eq!(body.as_slice(), b"tls-second");
            }
            other => panic!("expected Response, got {other:?}"),
        }

        let _ = done_tx.send(());
        pool.close();
        srv.join().unwrap();
    }

    #[test]
    fn dns_fallback_ws_preserves_host_and_echoes() {
        use crate::http_reactor::client_pool::ClientPool;
        use crate::http_reactor::client_types::{
            ClientCmd, ClientEvent, ClientPoolConfig, parse_client_url,
        };

        let dead_addr = closed_loopback_addr();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let live_addr = listener.local_addr().unwrap();
        let expected_host = format!("ws-service.test:{}", live_addr.port());
        let expected_host_srv = expected_host.clone();

        let srv = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let (_line, headers, _left) = read_http_head(&mut sock).unwrap();
            assert_eq!(
                header_value(&headers, "host"),
                Some(expected_host_srv.as_str())
            );
            let accept = validate_server_upgrade_headers(&headers).unwrap();
            let mut resp = Vec::new();
            serialize_server_upgrade_response(&mut resp, &accept, &[]).unwrap();
            sock.write_all(&resp).unwrap();
            sock.flush().unwrap();

            let mut dec = WsDecoder::new(Role::Server, 64 * 1024);
            let mut buf = [0u8; 4096];
            loop {
                let n = sock.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                let mut off = 0;
                while let Some(msg) = dec.feed(&buf[..n], &mut off).unwrap() {
                    match msg {
                        WsMessage::Text(text) => {
                            let mut out = Vec::new();
                            encode_text(&mut out, Role::Server, &format!("echo:{text}")).unwrap();
                            sock.write_all(&out).unwrap();
                            sock.flush().unwrap();
                        }
                        WsMessage::Close { code, reason } => {
                            let mut out = Vec::new();
                            encode_close(&mut out, Role::Server, code, &reason).unwrap();
                            sock.write_all(&out).unwrap();
                            sock.flush().unwrap();
                            return;
                        }
                        _ => {}
                    }
                }
            }
        });

        let pool = ClientPool::open_with_lookup(
            ClientPoolConfig::default(),
            Arc::new(move |host, port| {
                assert_eq!(host, "ws-service.test");
                assert_eq!(port, live_addr.port());
                Ok(vec![dead_addr, live_addr])
            }),
        )
        .unwrap();

        let url = parse_client_url(
            "http:client_ws_connect",
            &format!("ws://{expected_host}/chat"),
            true,
        )
        .unwrap();
        assert!(pool.send_cmd(ClientCmd::WsConnect {
            ws_id: 21,
            url,
            headers: Vec::new(),
            timeout_ms: Some(3_000),
        }));
        let open = pool.next_events(3_000, 8);
        assert!(
            matches!(open.as_slice(), [ClientEvent::WsOpen { ws_id: 21, .. }]),
            "{open:?}"
        );

        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        assert!(pool.send_cmd(ClientCmd::WsSend {
            ws_id: 21,
            is_binary: false,
            data: b"ping".to_vec(),
            shed_on_backpressure: false,
            reply_tx,
        }));
        assert!(reply_rx.recv_timeout(Duration::from_secs(2)).unwrap());

        let msg = pool.next_events(3_000, 8);
        assert!(
            matches!(msg.as_slice(), [ClientEvent::WsText { ws_id: 21, text }] if text == "echo:ping"),
            "{msg:?}"
        );

        assert!(pool.send_cmd(ClientCmd::WsClose {
            ws_id: 21,
            code: Some(1000),
            reason: "done".to_owned(),
        }));
        let closed = pool.next_events(3_000, 8);
        assert!(
            matches!(
                closed.as_slice(),
                [ClientEvent::WsClose {
                    ws_id: 21,
                    code: 1000,
                    ..
                }]
            ),
            "{closed:?}"
        );

        let snap = pool.stats();
        assert_eq!(snap.active_conns, 0);
        assert_eq!(snap.ws_conns, 0);
        assert_eq!(snap.errors, 0);

        pool.close();
        srv.join().unwrap();
    }

    #[test]
    fn dns_fallback_exhaustion_emits_single_terminal_error_and_releases_state() {
        use crate::http_reactor::client_pool::ClientPool;
        use crate::http_reactor::client_types::{
            ClientCmd, ClientEvent, ClientPoolConfig, parse_client_url,
        };

        let dead1 = closed_loopback_addr();
        let dead2 = closed_loopback_addr();
        let pool = ClientPool::open_with_lookup(
            ClientPoolConfig::default(),
            Arc::new(move |_host, _port| Ok(vec![dead1, dead2])),
        )
        .unwrap();

        let http_url =
            parse_client_url("http:client_start", "http://dead.test:80/fail", false).unwrap();
        assert!(pool.send_cmd(ClientCmd::StartHttp {
            req_id: 31,
            url: http_url,
            method: "GET".to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
            streaming_req: false,
            stream_response: false,
            timeout_ms: Some(3_000),
        }));
        let evs = pool.next_events(3_000, 8);
        assert_eq!(evs.len(), 1, "{evs:?}");
        assert!(
            matches!(
                &evs[0],
                ClientEvent::Error {
                    req_id: 31,
                    ws_id: 0,
                    ..
                }
            ),
            "{evs:?}"
        );
        assert!(pool.next_events(50, 8).is_empty());

        let ws_url =
            parse_client_url("http:client_ws_connect", "ws://dead.test:80/fail", true).unwrap();
        assert!(pool.send_cmd(ClientCmd::WsConnect {
            ws_id: 32,
            url: ws_url,
            headers: Vec::new(),
            timeout_ms: Some(3_000),
        }));
        let ws_evs = pool.next_events(3_000, 8);
        assert_eq!(ws_evs.len(), 1, "{ws_evs:?}");
        assert!(
            matches!(
                &ws_evs[0],
                ClientEvent::Error {
                    req_id: 0,
                    ws_id: 32,
                    ..
                }
            ),
            "{ws_evs:?}"
        );
        assert!(pool.next_events(50, 8).is_empty());

        let snap = pool.stats();
        assert_eq!(snap.active_conns, 0);
        assert_eq!(snap.in_flight_reqs, 0);
        assert_eq!(snap.ws_conns, 0);
        assert_eq!(snap.errors, 2);

        pool.close();
    }

    #[test]
    fn dns_cancel_during_lookup_retains_no_socket_and_ignores_late_addrs() {
        use crate::http_reactor::client_pool::ClientPool;
        use crate::http_reactor::client_types::{
            ClientCmd, ClientEvent, ClientPoolConfig, parse_client_url,
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let live_addr = listener.local_addr().unwrap();

        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let release_rx = std::sync::Mutex::new(release_rx);

        let pool = ClientPool::open_with_lookup(
            ClientPoolConfig::default(),
            Arc::new(move |_host, _port| {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
                Ok(vec![live_addr])
            }),
        )
        .unwrap();

        let url = parse_client_url(
            "http:client_start",
            &format!("http://slow.test:{}/x", live_addr.port()),
            false,
        )
        .unwrap();
        assert!(pool.send_cmd(ClientCmd::StartHttp {
            req_id: 41,
            url,
            method: "GET".to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
            streaming_req: false,
            stream_response: false,
            timeout_ms: Some(3_000),
        }));
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        assert!(pool.send_cmd(ClientCmd::Cancel { req_id: 41 }));
        let evs = pool.next_events(2_000, 8);
        assert_eq!(evs.len(), 1, "{evs:?}");
        assert!(
            matches!(
                &evs[0],
                ClientEvent::Error {
                    req_id: 41,
                    ws_id: 0,
                    error_kind,
                    ..
                } if error_kind == "Cancelled"
            ),
            "{evs:?}"
        );

        let _ = release_tx.send(());
        assert!(pool.next_events(100, 8).is_empty());
        assert!(
            matches!(listener.accept(), Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock),
            "late DNS result must not open a socket after cancel"
        );
        let snap = pool.stats();
        assert_eq!(snap.active_conns, 0);
        assert_eq!(snap.in_flight_reqs, 0);

        pool.close();
    }

    #[test]
    fn dns_numeric_address_bypasses_lookup_and_reports_single_error() {
        use crate::http_reactor::client_pool::ClientPool;
        use crate::http_reactor::client_types::{
            ClientCmd, ClientEvent, ClientPoolConfig, parse_client_url,
        };

        let dead_addr = closed_loopback_addr();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let live_addr = listener.local_addr().unwrap();

        let srv = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let (_line, _headers, _left) = read_http_head(&mut sock).unwrap();
            sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nConnection: close\r\n\r\nnum")
                .unwrap();
            sock.flush().unwrap();
        });

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&calls);
        let pool = ClientPool::open_with_lookup(
            ClientPoolConfig::default(),
            Arc::new(move |_host, _port| {
                calls_ref.fetch_add(1, Ordering::Relaxed);
                panic!("numeric IP must not invoke DNS lookup");
            }),
        )
        .unwrap();

        let ok_url = parse_client_url(
            "http:client_start",
            &format!("http://{live_addr}/ok"),
            false,
        )
        .unwrap();
        assert!(pool.send_cmd(ClientCmd::StartHttp {
            req_id: 51,
            url: ok_url,
            method: "GET".to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
            streaming_req: false,
            stream_response: false,
            timeout_ms: Some(3_000),
        }));
        let ok_evs = pool.next_events(3_000, 8);
        assert!(
            matches!(
                ok_evs.as_slice(),
                [ClientEvent::Response {
                    req_id: 51,
                    status: 200,
                    ..
                }]
            ),
            "{ok_evs:?}"
        );

        let fail_url = parse_client_url(
            "http:client_start",
            &format!("http://{dead_addr}/bad"),
            false,
        )
        .unwrap();
        assert!(pool.send_cmd(ClientCmd::StartHttp {
            req_id: 52,
            url: fail_url,
            method: "GET".to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
            streaming_req: false,
            stream_response: false,
            timeout_ms: Some(3_000),
        }));
        let fail_evs = pool.next_events(3_000, 8);
        assert_eq!(fail_evs.len(), 1, "{fail_evs:?}");
        assert!(
            matches!(
                &fail_evs[0],
                ClientEvent::Error {
                    req_id: 52,
                    ws_id: 0,
                    ..
                }
            ),
            "{fail_evs:?}"
        );
        assert!(pool.next_events(50, 8).is_empty());

        assert_eq!(calls.load(Ordering::Relaxed), 0);
        let snap = pool.stats();
        assert_eq!(snap.active_conns, 0);
        assert_eq!(snap.in_flight_reqs, 0);
        assert_eq!(snap.errors, 1);

        pool.close();
        srv.join().unwrap();
    }

    #[test]
    fn dns_fallback_never_replays_after_request_bytes_sent() {
        use crate::http_reactor::client_pool::ClientPool;
        use crate::http_reactor::client_types::{
            ClientCmd, ClientEvent, ClientPoolConfig, parse_client_url,
        };

        let first = TcpListener::bind("127.0.0.1:0").unwrap();
        let first_addr = first.local_addr().unwrap();
        let second = TcpListener::bind("127.0.0.1:0").unwrap();
        second.set_nonblocking(true).unwrap();
        let second_addr = second.local_addr().unwrap();

        let srv = thread::spawn(move || {
            let (mut sock, _) = first.accept().unwrap();
            let (_line, _headers, _left) = read_http_head(&mut sock).unwrap();
            // Close after receiving application bytes without replying.
            drop(sock);
        });

        let pool = ClientPool::open_with_lookup(
            ClientPoolConfig::default(),
            Arc::new(move |_host, _port| Ok(vec![first_addr, second_addr])),
        )
        .unwrap();

        let url = parse_client_url(
            "http:client_start",
            &format!("http://noreplay.test:{}/post", first_addr.port()),
            false,
        )
        .unwrap();
        assert!(pool.send_cmd(ClientCmd::StartHttp {
            req_id: 61,
            url,
            method: "POST".to_owned(),
            headers: Vec::new(),
            body: b"payload".to_vec(),
            streaming_req: false,
            stream_response: false,
            timeout_ms: Some(3_000),
        }));
        let evs = pool.next_events(3_000, 8);
        assert_eq!(evs.len(), 1, "{evs:?}");
        assert!(
            matches!(
                &evs[0],
                ClientEvent::Error {
                    req_id: 61,
                    ws_id: 0,
                    error_kind,
                    ..
                } if error_kind == "ConnectionReset"
            ),
            "{evs:?}"
        );
        assert!(pool.next_events(50, 8).is_empty());
        assert!(
            matches!(second.accept(), Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock),
            "second listener must never receive a replayed request"
        );
        let snap = pool.stats();
        assert_eq!(snap.active_conns, 0);
        assert_eq!(snap.in_flight_reqs, 0);
        assert_eq!(snap.errors, 1);

        pool.close();
        srv.join().unwrap();
    }

    #[test]
    fn dns_fallback_retires_socket_ignores_stale_readiness_and_preserves_deadline() {
        use crate::http_reactor::client_dns::DnsResolver;
        use crate::http_reactor::client_pool::ClientEventQueue;
        use crate::http_reactor::client_state::{ActiveReq, ClientConn, ReactorState};
        use crate::http_reactor::client_types::{
            ClientPoolConfig, ClientStats, ConnPhase, HostKey, ResponseDelivery,
        };
        use crate::http_reactor::slab::{DeadlineHeap, Slab, TimerKind};
        use faber_channel_wire::reactor::{Event, Reactor};
        use faber_channel_wire::sys::{close_fd, make_wake_pipe};
        use std::collections::HashMap;
        use std::sync::Mutex;

        let dead_addr = closed_loopback_addr();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let live_addr = listener.local_addr().unwrap();

        let (wake_r, wake_w) = make_wake_pipe().unwrap();
        let dns = DnsResolver::new(wake_w).unwrap();
        let reactor = Reactor::new().unwrap();
        let mut state = ReactorState {
            reactor,
            conns: Slab::with_capacity(4),
            timers: DeadlineHeap::new(),
            idle_pools: HashMap::new(),
            req_index: HashMap::new(),
            ws_index: HashMap::new(),
            sock_tokens: HashMap::new(),
            next_sock_token: 1,
            dns,
            tls_config: None,
            config: ClientPoolConfig::default(),
            stats: Arc::new(ClientStats::default()),
            event_queue: Arc::new((
                Mutex::new(ClientEventQueue::default()),
                std::sync::Condvar::new(),
            )),
            pending_events: Vec::new(),
        };

        let host_key = HostKey {
            secure: true,
            host: "deadline.test".to_owned(),
            port: live_addr.port(),
        };
        let parser_cfg = ClientConn::parser_config(&state.config);
        let conn = ClientConn::new(
            host_key,
            parser_cfg,
            ActiveReq::new_http(71, "GET".to_owned(), ResponseDelivery::Buffered, false),
        );
        let key = state.conns.insert(conn).unwrap();
        state.req_index.insert(71, key);
        state.stats.active_conns.fetch_add(1, Ordering::Relaxed);
        state.stats.in_flight_reqs.fetch_add(1, Ordering::Relaxed);

        let initial_deadline = Instant::now() + Duration::from_secs(5);
        state
            .timers
            .schedule(key.pack_token(), TimerKind::Handshake, initial_deadline);

        state.begin_connect_addrs(key, vec![dead_addr, live_addr]);
        let mut seen_tokens = vec![state.conns.get(key).unwrap().fd_token.unwrap()];

        // Drive reactor until the failed first attempt retires and advances to `live_addr`.
        let mut events = Vec::new();
        let start = Instant::now();
        while state
            .conns
            .get(key)
            .is_some_and(|c| c.phase == ConnPhase::Connecting)
            && state.conns.get(key).and_then(|c| c.fd_token) == seen_tokens.first().copied()
            && start.elapsed() < Duration::from_secs(2)
        {
            if state.reactor.wait(&mut events, Some(100)).is_ok() {
                for ev in &events {
                    if let Some(&ev_key) = state.sock_tokens.get(&ev.token) {
                        state.on_conn_event(ev_key, ev.token, *ev);
                    }
                }
            }
            if let Some(tok) = state.conns.get(key).and_then(|c| c.fd_token)
                && !seen_tokens.contains(&tok)
            {
                seen_tokens.push(tok);
            }
        }

        // If `dead_addr` failed synchronously inside `begin_connect_addrs`, token 1 was already
        // retired and the live attempt started on token 1 (with `next_sock_token == 2`).
        let current_token = state.conns.get(key).unwrap().fd_token.unwrap();
        let stale_token = if seen_tokens.len() >= 2 {
            seen_tokens[0]
        } else {
            current_token.wrapping_add(1)
        };
        assert_ne!(stale_token, current_token);
        assert!(!state.sock_tokens.contains_key(&stale_token));
        assert_eq!(state.sock_tokens.get(&current_token), Some(&key));
        assert_eq!(state.timers.next_deadline(), Some(initial_deadline));

        // Stale readiness from the retired socket must be ignored cleanly.
        let phase_before = state.conns.get(key).unwrap().phase;
        state.on_conn_event(key, stale_token, Event::writable(stale_token, true));
        assert_eq!(state.conns.get(key).unwrap().phase, phase_before);
        assert_eq!(state.conns.get(key).unwrap().fd_token, Some(current_token));
        assert!(state.pending_events.is_empty());

        // Retiring the active socket evicts its token so subsequent readiness is ignored.
        state.retire_conn_socket(key);
        assert!(!state.sock_tokens.contains_key(&current_token));
        state.on_conn_event(key, current_token, Event::writable(current_token, true));
        assert!(state.pending_events.is_empty());
        assert_eq!(state.timers.next_deadline(), Some(initial_deadline));

        state.close_conn(key);
        assert!(state.conns.is_empty());
        assert!(state.sock_tokens.is_empty());
        assert!(state.req_index.is_empty());
        assert_eq!(state.stats.active_conns.load(Ordering::Relaxed), 0);
        assert_eq!(state.stats.in_flight_reqs.load(Ordering::Relaxed), 0);

        drop(state);
        close_fd(wake_r);
        close_fd(wake_w);
    }

    #[test]
    fn deadline_wait_ms_handles_zero_and_sub_millisecond_remainders() {
        let now = Instant::now();
        assert_eq!(crate::http_reactor::deadline_wait_ms(now, now), 0);
        assert_eq!(
            crate::http_reactor::deadline_wait_ms(now - Duration::from_millis(5), now),
            0
        );
        assert_eq!(
            crate::http_reactor::deadline_wait_ms(now + Duration::from_nanos(1), now),
            1
        );
        assert_eq!(
            crate::http_reactor::deadline_wait_ms(now + Duration::from_micros(999), now),
            1
        );
        assert_eq!(
            crate::http_reactor::deadline_wait_ms(now + Duration::from_millis(1), now),
            1
        );
        assert_eq!(
            crate::http_reactor::deadline_wait_ms(now + Duration::from_micros(1_001), now),
            2
        );
        assert_eq!(
            crate::http_reactor::duration_to_wait_ms_ceil(Duration::ZERO),
            0
        );
        assert_eq!(
            crate::http_reactor::duration_to_wait_ms_ceil(Duration::MAX),
            u64::MAX
        );
    }

    #[test]
    fn client_pool_next_events_shrinks_oversized_queue_when_drained() {
        use crate::http_reactor::client_pool::ClientPool;
        use crate::http_reactor::client_types::{ClientEvent, ClientPoolConfig};

        let pool = ClientPool::open(ClientPoolConfig::default()).expect("open pool");
        let mut burst: Vec<ClientEvent> = (0..5_000)
            .map(|i| ClientEvent::Error {
                req_id: i,
                ws_id: 0,
                error_kind: "Closed".to_owned(),
                message: "burst".to_owned(),
            })
            .collect();
        pool.push_events_for_test(&mut burst);
        assert!(
            pool.event_queue_capacity() > 4096,
            "expected burst capacity > 4096, got {}",
            pool.event_queue_capacity()
        );
        let drained = pool.next_events(0, 6_000);
        assert_eq!(drained.len(), 5_000);
        assert!(
            pool.event_queue_capacity() <= 1024,
            "expected drained queue capacity <= 1024, got {}",
            pool.event_queue_capacity()
        );
        pool.close();
    }
}
