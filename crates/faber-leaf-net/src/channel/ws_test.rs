#[cfg(unix)]
use super::transport::{Endpoint, parse_endpoint};
#[cfg(unix)]
use super::transport_tests::{make_test_pki, tls_map};
#[cfg(unix)]
use super::ws::MAX_WS_FRAME_PAYLOAD;
#[cfg(unix)]
use crate::http_reactor::ws_codec::{
    DEFAULT_MAX_MESSAGE_BYTES, Role, WsDecoder, WsMessage, encode_ping,
    serialize_server_upgrade_response, validate_server_upgrade_headers,
};
#[cfg(unix)]
use crate::{Arg, LeafErrorKind, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use std::io::{Read, Write};
#[cfg(unix)]
use std::net::TcpListener;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
fn field<'a>(val: &'a Reply, key: &str) -> Option<&'a Reply> {
    match val {
        Reply::Map(rows) => rows.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

#[cfg(unix)]
fn field_str<'a>(val: &'a Reply, key: &str) -> Option<&'a str> {
    match field(val, key) {
        Some(Reply::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

#[cfg(unix)]
fn field_i64(val: &Reply, key: &str) -> Option<i64> {
    match field(val, key) {
        Some(Reply::Int(n)) => Some(*n),
        _ => None,
    }
}

#[cfg(unix)]
fn headers_arg(pairs: &[(&str, &str)]) -> Arg {
    Arg::Map(
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), Arg::Str((*v).to_owned())))
            .collect(),
    )
}

#[cfg(unix)]
#[test]
fn parse_endpoint_supports_ws_wss_default_ports_paths_and_ipv6() {
    assert_eq!(
        parse_endpoint("ws://127.0.0.1:8080/v0/mesh").unwrap(),
        Endpoint::Ws {
            host: "127.0.0.1".to_owned(),
            port: 8080,
            path_and_query: "/v0/mesh".to_owned(),
            tls: false,
        }
    );
    assert_eq!(
        parse_endpoint("wss://relay.example.com/v0/mesh?org=acme").unwrap(),
        Endpoint::Ws {
            host: "relay.example.com".to_owned(),
            port: 443,
            path_and_query: "/v0/mesh?org=acme".to_owned(),
            tls: true,
        }
    );
    assert_eq!(
        parse_endpoint("ws://example.com").unwrap(),
        Endpoint::Ws {
            host: "example.com".to_owned(),
            port: 80,
            path_and_query: "/".to_owned(),
            tls: false,
        }
    );
    assert_eq!(
        parse_endpoint("wss://[::1]:8443/relay").unwrap(),
        Endpoint::Ws {
            host: "::1".to_owned(),
            port: 8443,
            path_and_query: "/relay".to_owned(),
            tls: true,
        }
    );
    assert_eq!(
        parse_endpoint("wss://[::1]/relay").unwrap(),
        Endpoint::Ws {
            host: "::1".to_owned(),
            port: 443,
            path_and_query: "/relay".to_owned(),
            tls: true,
        }
    );
    for bad in [
        "ws://",
        "wss:///no-host",
        "ws://host:99999/path",
        "wss://host/path#frag",
        "ws://host/bad path",
        "ws://user@host/path",
        "wss://[::1/bad",
    ] {
        assert!(parse_endpoint(bad).is_err(), "expected error for {bad}");
    }
}

#[cfg(unix)]
#[test]
fn channel_ws_auth_headers_rpc_stream_and_large_frame_chunking() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let auth = headers_arg(&[("Authorization", "Bearer top-secret")]);

    // Reject headers on TCP and reject TlsConfig on ws://.
    let bad_hdr_on_tcp = serve(
        "faber:channel/listen",
        &[
            Arg::Str("bad_tcp".into()),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Bool(true),
            Arg::Bool(false),
            Arg::Nil,
            auth.clone(),
        ],
    )
    .unwrap();
    assert_eq!(
        bad_hdr_on_tcp.unwrap_err().kind(),
        LeafErrorKind::InvalidArgument
    );
    let bad_tls_on_ws = serve(
        "faber:channel/listen",
        &[
            Arg::Str("bad_ws".into()),
            Arg::Str("ws://127.0.0.1:0/v0/ch".into()),
            Arg::Bool(true),
            Arg::Bool(false),
            tls_map("", "", "", "", &[]),
        ],
    )
    .unwrap();
    assert_eq!(
        bad_tls_on_ws.unwrap_err().kind(),
        LeafErrorKind::InvalidArgument
    );
    let bad_reserved = serve(
        "faber:channel/listen",
        &[
            Arg::Str("bad_reserved".into()),
            Arg::Str("ws://127.0.0.1:0/v0/ch".into()),
            Arg::Bool(true),
            Arg::Bool(false),
            Arg::Nil,
            headers_arg(&[("Upgrade", "websocket")]),
        ],
    )
    .unwrap();
    assert_eq!(
        bad_reserved.unwrap_err().kind(),
        LeafErrorKind::InvalidArgument
    );

    // Bind ws:// listener requiring Authorization header on path /v0/ch.
    assert_eq!(
        serve(
            "faber:channel/listen",
            &[
                Arg::Str("ws_srv".into()),
                Arg::Str("ws://127.0.0.1:0/v0/ch".into()),
                Arg::Bool(true),
                Arg::Bool(false),
                Arg::Nil,
                auth.clone(),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    let Reply::Str(addr) = serve("faber:channel/listener_addr", &[Arg::Str("ws_srv".into())])
        .unwrap()
        .unwrap()
    else {
        panic!("expected ws_srv addr");
    };
    assert!(addr.starts_with("ws://127.0.0.1:") && addr.ends_with("/v0/ch"));

    // Missing or wrong auth header is rejected with PermissionDenied (HTTP 401).
    let no_auth = serve(
        "faber:channel/connect",
        &[Arg::Str("unauth".into()), Arg::Str(addr.clone())],
    )
    .unwrap();
    assert_eq!(no_auth.unwrap_err().kind(), LeafErrorKind::Permission);

    let bad_auth = serve(
        "faber:channel/connect",
        &[
            Arg::Str("bad_auth".into()),
            Arg::Str(addr.clone()),
            Arg::Nil,
            headers_arg(&[("Authorization", "Bearer wrong")]),
        ],
    )
    .unwrap();
    assert_eq!(bad_auth.unwrap_err().kind(), LeafErrorKind::Permission);

    // Wrong path is rejected (HTTP 404).
    let wrong_path = addr.replace("/v0/ch", "/other");
    let bad_path = serve(
        "faber:channel/connect",
        &[
            Arg::Str("bad_path".into()),
            Arg::Str(wrong_path),
            Arg::Nil,
            auth.clone(),
        ],
    )
    .unwrap();
    assert!(bad_path.is_err());

    // Valid auth + path succeeds (query parameters allowed alongside path).
    let with_query = format!("{addr}?org=acme");
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[
                Arg::Str("ws_peer".into()),
                Arg::Str(with_query),
                Arg::Nil,
                auth,
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    // Send a 1.25 MiB binary payload across ws:// (exceeds 1 MiB edge-proxy WS frame ceiling,
    // transparently chunked into <= 512 KiB binary WS frames by NonBlockingWs).
    let big_len = 1_280 * 1024;
    let payload: Vec<u8> = (0..big_len)
        .map(|i| u8::try_from(i % 251).unwrap())
        .collect();
    let expected = payload.clone();
    let caller = std::thread::spawn(move || {
        serve(
            "faber:channel/call",
            &[
                Arg::Str("ws_peer".into()),
                Arg::Str("@ws/test:echo".into()),
                Arg::Bytes(payload),
            ],
        )
        .unwrap()
        .unwrap()
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut served = false;
    while !served && Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(16)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected event list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open")
                && field_str(&ev, "route") == Some("@ws/test:echo")
            {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let Some(Reply::Bytes(got)) = field(&ev, "data") else {
                    panic!("expected bytes payload");
                };
                assert_eq!(got.len(), expected.len());
                assert_eq!(got.as_slice(), expected.as_slice());
                serve(
                    "faber:channel/reply",
                    &[Arg::Int(in_id), Arg::Bytes(got.clone())],
                )
                .unwrap()
                .unwrap();
                served = true;
            }
        }
    }
    assert!(served, "ws:// 1.25 MiB RPC was not served in time");
    let Reply::Bytes(reply_bytes) = caller.join().unwrap() else {
        panic!("expected bytes reply");
    };
    assert_eq!(reply_bytes, expected);

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn channel_wss_mtls_pinning_and_auth_headers_roundtrip() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let pki = make_test_pki();
    let auth = headers_arg(&[("Authorization", "Bearer wss-tok")]);
    let srv_tls = tls_map(
        &pki.server_cert_pem,
        &pki.server_key_pem,
        &pki.ca_pem,
        "",
        &[&pki.client_pin],
    );
    assert_eq!(
        serve(
            "faber:channel/listen",
            &[
                Arg::Str("wss_srv".into()),
                Arg::Str("wss://127.0.0.1:0/v0/mesh".into()),
                Arg::Bool(true),
                Arg::Bool(false),
                srv_tls,
                auth.clone(),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    let Reply::Str(addr) = serve("faber:channel/listener_addr", &[Arg::Str("wss_srv".into())])
        .unwrap()
        .unwrap()
    else {
        panic!("expected wss_srv addr");
    };
    assert!(addr.starts_with("wss://127.0.0.1:") && addr.ends_with("/v0/mesh"));

    let good_cli_tls = tls_map(
        &pki.client_cert_pem,
        &pki.client_key_pem,
        &pki.ca_pem,
        "localhost",
        &[&pki.server_pin],
    );

    // Valid mTLS cert but wrong Bearer token -> rejected.
    let bad_hdr = serve(
        "faber:channel/connect",
        &[
            Arg::Str("wss_bad_hdr".into()),
            Arg::Str(addr.clone()),
            good_cli_tls.clone(),
            headers_arg(&[("Authorization", "Bearer nope")]),
        ],
    )
    .unwrap();
    assert_eq!(bad_hdr.unwrap_err().kind(), LeafErrorKind::Permission);

    // Valid mTLS + valid Bearer token -> succeeds.
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[
                Arg::Str("wss_ok".into()),
                Arg::Str(addr),
                good_cli_tls,
                auth,
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    let caller = std::thread::spawn(move || {
        serve(
            "faber:channel/call",
            &[
                Arg::Str("wss_ok".into()),
                Arg::Str("@wss/test:hi".into()),
                Arg::Str("secure-ws".into()),
            ],
        )
        .unwrap()
        .unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut served = false;
    while !served && Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(16)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected events");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open") {
                let in_id = field_i64(&ev, "in_id").unwrap();
                assert_eq!(field_str(&ev, "data"), Some("secure-ws"));
                serve(
                    "faber:channel/reply",
                    &[Arg::Int(in_id), Arg::Str("wss-ok".into())],
                )
                .unwrap()
                .unwrap();
                served = true;
            }
        }
    }
    assert!(served, "wss:// RPC timed out");
    assert_eq!(caller.join().unwrap(), Reply::Str("wss-ok".into()));

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn ws_wire_chunks_large_fch1_frames_under_512kib_and_answers_pings() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    // Raw RFC 6455 test server that inspects individual WebSocket binary frame sizes
    // and injects a WebSocket Ping frame mid-stream to verify Pong handling.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let url = format!("ws://127.0.0.1:{port}/inspect");

    let server =
        std::thread::spawn(move || {
            let (mut tcp, _) = listener.accept().unwrap();
            tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            tcp.set_write_timeout(Some(Duration::from_secs(5))).unwrap();

            // Read HTTP Upgrade request head.
            let mut head_buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let head_end = loop {
                let n = tcp.read(&mut tmp).unwrap();
                assert!(n > 0);
                head_buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = head_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let head_str = std::str::from_utf8(&head_buf[..head_end]).unwrap();
            let mut lines = head_str.split("\r\n");
            let req_line = lines.next().unwrap();
            assert_eq!(req_line, "GET /inspect HTTP/1.1");
            let mut hdrs = Vec::new();
            for line in lines {
                if let Some((k, v)) = line.split_once(':') {
                    hdrs.push((k.trim().to_owned(), v.trim().to_owned()));
                }
            }
            assert!(hdrs.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("authorization") && v == "Bearer wire-check"
            }));
            let accept = validate_server_upgrade_headers(&hdrs).unwrap();
            let mut resp = Vec::new();
            serialize_server_upgrade_response(&mut resp, &accept, &[]).unwrap();
            tcp.write_all(&resp).unwrap();

            // Send an unsolicited WS Ping frame to verify the client auto-replies with Pong.
            let mut ping = Vec::new();
            encode_ping(&mut ping, Role::Server, b"keepalive").unwrap();
            tcp.write_all(&ping).unwrap();

            // Decode client WS frames until we see >= 1.2 MiB of FCH1 bytes and the Pong.
            let mut dec = WsDecoder::new(Role::Server, DEFAULT_MAX_MESSAGE_BYTES);
            let mut wire = head_buf[head_end..].to_vec();
            let mut off = 0usize;
            let mut frame_sizes = Vec::new();
            let mut total_bytes = 0usize;
            let mut got_pong = false;
            let target_bytes = 1_200 * 1024;
            while total_bytes < target_bytes || !got_pong {
                while let Some(msg) = dec.feed(&wire, &mut off).unwrap() {
                    match msg {
                        WsMessage::Binary(b) => {
                            assert!(
                                b.len() <= MAX_WS_FRAME_PAYLOAD,
                                "WS binary frame {} exceeded 512 KiB limit",
                                b.len()
                            );
                            frame_sizes.push(b.len());
                            total_bytes += b.len();
                        }
                        WsMessage::Pong(p) => {
                            assert_eq!(p, b"keepalive");
                            got_pong = true;
                        }
                        other => panic!("unexpected WS message: {other:?}"),
                    }
                }
                if off > 0 {
                    wire.drain(..off);
                    off = 0;
                }
                if total_bytes >= target_bytes && got_pong {
                    break;
                }
                let n = tcp.read(&mut tmp).unwrap();
                assert!(n > 0, "client closed before sending all chunked WS frames");
                wire.extend_from_slice(&tmp[..n]);
            }
            assert!(
                frame_sizes.len() >= 3,
                "expected >= 3 chunked binary WS frames for 1.2 MiB payload, got {:?}",
                frame_sizes
            );
        });

    assert_eq!(
        serve(
            "faber:channel/connect",
            &[
                Arg::Str("wire_peer".into()),
                Arg::Str(url),
                Arg::Nil,
                headers_arg(&[("Authorization", "Bearer wire-check")]),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    let big = vec![0xABu8; 1_200 * 1024];
    let Reply::Int(stream_id) = serve(
        "faber:channel/open",
        &[
            Arg::Str("wire_peer".into()),
            Arg::Str("@ws/wire:big".into()),
            Arg::Bytes(big),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream_id");
    };
    server.join().unwrap();
    serve("faber:channel/close", &[Arg::Int(stream_id)])
        .unwrap()
        .unwrap();

    crate::channel::reset_handles();
}
