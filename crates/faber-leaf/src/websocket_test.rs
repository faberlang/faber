//! WebSocket leaf: HTTP upgrade, connect, echo.

use super::{
    empty_text_frame, is_route, read_response_head, reset_handles, serve, split_ws_url, wrap_tls,
};
use crate::http;
use crate::value::{Arg, Reply};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

fn serve_ok(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .expect("websocket route")
        .unwrap_or_else(|err| panic!("{route}: {err}"))
}

#[test]
fn empty_text_frame_carries_text_and_done() {
    assert_eq!(
        empty_text_frame(false),
        Reply::Map(vec![
            ("kind".to_owned(), Reply::Str("text".to_owned())),
            ("text".to_owned(), Reply::Str(String::new())),
            ("done".to_owned(), Reply::Bool(false)),
        ])
    );
    assert_eq!(
        empty_text_frame(true),
        Reply::Map(vec![
            ("kind".to_owned(), Reply::Str("close".to_owned())),
            ("text".to_owned(), Reply::Str(String::new())),
            ("done".to_owned(), Reply::Bool(true)),
        ])
    );
}

#[test]
fn response_head_rejects_oversized_header() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut peer, _) = listener.accept().unwrap();
    let writer = thread::spawn(move || {
        let mut response = b"HTTP/1.1 101 Switching Protocols\r\nX: ".to_vec();
        response.resize(65 * 1024, b'a');
        response.extend_from_slice(b"\r\n\r\n");
        peer.write_all(&response).unwrap();
    });
    assert!(read_response_head(&mut super::HttpStream::Plain(stream)).is_err());
    writer.join().unwrap();
}

fn http_ok(route: &str, args: &[Arg]) -> Reply {
    http::serve(route, args)
        .expect("http route")
        .unwrap_or_else(|err| panic!("{route}: {err}"))
}

#[test]
fn echo_round_trips() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    http::reset_handles();
    let listener = match http_ok("http:listen", &[Arg::Int(0)]) {
        Reply::Int(id) => id,
        other => panic!("listen: {other:?}"),
    };
    let port = match http_ok("http:port", &[Arg::Int(listener)]) {
        Reply::Int(port) => port,
        other => panic!("port: {other:?}"),
    };
    let server = thread::spawn(move || {
        let incoming = http_ok("http:accept", &[Arg::Int(listener)]);
        let Reply::Map(fields) = incoming else {
            panic!("accept: {incoming:?}");
        };
        let id = fields
            .iter()
            .find(|(key, _)| key == "id")
            .and_then(|(_, value)| match value {
                Reply::Str(id) => Some(id.clone()),
                _ => None,
            })
            .expect("id");
        let socket = match serve_ok("websocket:accept", &[Arg::Str(id)]) {
            Reply::Int(id) => id,
            other => panic!("accept ws: {other:?}"),
        };
        let got = serve_ok("websocket:receive", &[Arg::Int(socket)]);
        let Reply::Map(fields) = got else {
            panic!("receive: {got:?}");
        };
        let text = fields
            .iter()
            .find(|(key, _)| key == "text")
            .and_then(|(_, value)| match value {
                Reply::Str(text) => Some(text.clone()),
                _ => None,
            })
            .expect("text");
        serve_ok("websocket:send", &[Arg::Int(socket), Arg::Str(text)]);
        serve_ok("websocket:close", &[Arg::Int(socket)]);
        http_ok("http:stop", &[Arg::Int(listener)]);
    });
    let url = format!("ws://127.0.0.1:{port}/ws");
    let client = match serve_ok("websocket:connect", &[Arg::Str(url)]) {
        Reply::Int(id) => id,
        other => panic!("connect: {other:?}"),
    };
    serve_ok(
        "websocket:send",
        &[Arg::Int(client), Arg::Str("ping".to_owned())],
    );
    let got = serve_ok("websocket:receive", &[Arg::Int(client)]);
    serve_ok("websocket:close", &[Arg::Int(client)]);
    server.join().expect("server");
    let Reply::Map(fields) = got else {
        panic!("client receive: {got:?}");
    };
    assert!(fields.contains(&("text".to_owned(), Reply::Str("ping".to_owned()))));
}

#[test]
fn connect_open_writes_upgrade_request_and_pends() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let url = format!("ws://127.0.0.1:{port}/chat");
    let id = match serve_ok("websocket:connect_open", &[Arg::Str(url)]) {
        Reply::Int(id) => id,
        other => panic!("connect_open: {other:?}"),
    };
    let (mut peer, _) = listener.accept().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut request = Vec::new();
    let mut buffer = [0_u8; 512];
    while !request.windows(4).any(|window| window == b"\r\n\r\n") {
        let count = peer.read(&mut buffer).unwrap();
        assert_ne!(count, 0, "peer closed before the upgrade headers arrived");
        request.extend_from_slice(&buffer[..count]);
    }
    let request = String::from_utf8(request).unwrap();
    assert!(request.starts_with("GET /chat HTTP/1.1\r\n"));
    assert!(request.contains("Upgrade: websocket\r\n"));
    assert!(request.contains("Connection: Upgrade\r\n"));
    assert!(request.contains("Sec-WebSocket-Version: 13\r\n"));
    let key = request
        .lines()
        .find_map(|line| line.strip_prefix("Sec-WebSocket-Key:"))
        .map(str::trim)
        .unwrap_or_default();
    assert!(!key.is_empty(), "missing Sec-WebSocket-Key value");
    assert!(matches!(
        serve("websocket:send", &[Arg::Int(id), Arg::Str("x".into())]),
        Some(Err(_))
    ));
    reset_handles();
}

fn raw_client_handshake() -> (i64, std::net::TcpStream, String) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let url = format!("ws://127.0.0.1:{port}/chat");
    let id = match serve_ok("websocket:connect_open", &[Arg::Str(url)]) {
        Reply::Int(id) => id,
        other => panic!("connect_open: {other:?}"),
    };
    let (mut peer, _) = listener.accept().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    peer.set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut request = Vec::new();
    let mut buffer = [0_u8; 512];
    while !request.windows(4).any(|window| window == b"\r\n\r\n") {
        let count = peer.read(&mut buffer).unwrap();
        assert_ne!(count, 0, "peer closed before the upgrade headers arrived");
        request.extend_from_slice(&buffer[..count]);
    }
    let request = String::from_utf8_lossy(&request);
    let key = request
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("sec-websocket-key")
                .then(|| value.trim().to_owned())
        })
        .expect("Sec-WebSocket-Key");
    (id, peer, key)
}

#[test]
fn connect_finish_completes_handshake_and_echoes() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, mut peer, key) = raw_client_handshake();
    let accept = tungstenite::handshake::derive_accept_key(key.as_bytes());
    write!(
        peer,
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    )
    .unwrap();
    assert_eq!(
        serve_ok("websocket:connect_finish", &[Arg::Int(id)]),
        Reply::Unit
    );
    assert_eq!(
        serve_ok(
            "websocket:send",
            &[Arg::Int(id), Arg::Str("salve".to_owned())]
        ),
        Reply::Unit
    );
    let mut frame_head = [0_u8; 2];
    peer.read_exact(&mut frame_head).unwrap();
    assert_eq!(frame_head[0], 0x81);
    assert_eq!(frame_head[1] & 0x80, 0x80);
    assert_eq!(frame_head[1] & 0x7f, 5);
    let mut mask = [0_u8; 4];
    peer.read_exact(&mut mask).unwrap();
    let mut payload = [0_u8; 5];
    peer.read_exact(&mut payload).unwrap();
    for (index, byte) in payload.iter_mut().enumerate() {
        *byte ^= mask[index % mask.len()];
    }
    assert_eq!(&payload, b"salve");

    peer.write_all(&[0x81, 0x05, b'r', b'e', b'd', b'd', b'e'])
        .unwrap();
    assert_eq!(
        serve_ok("websocket:receive", &[Arg::Int(id)]),
        Reply::Map(vec![
            ("kind".to_owned(), Reply::Str("text".to_owned())),
            ("text".to_owned(), Reply::Str("redde".to_owned())),
            ("done".to_owned(), Reply::Bool(false)),
        ])
    );
    serve_ok("websocket:close", &[Arg::Int(id)]);
}

#[test]
fn receive_skips_controls_and_preserves_message_kind() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, mut peer, key) = raw_client_handshake();
    let accept = tungstenite::handshake::derive_accept_key(key.as_bytes());
    write!(peer, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n").unwrap();
    serve_ok("websocket:connect_finish", &[Arg::Int(id)]);
    // Ping and pong must not be exposed as empty text. Follow them with empty text,
    // binary and close frames so a single receive can advance through controls.
    peer.write_all(&[
        0x89, 1, b'p', 0x8a, 0, 0x81, 0, 0x82, 2, 0x41, 0x42, 0x88, 0,
    ])
    .unwrap();
    assert_eq!(
        serve_ok("websocket:receive", &[Arg::Int(id)]),
        Reply::Map(vec![
            ("kind".into(), Reply::Str("text".into())),
            ("text".into(), Reply::Str(String::new())),
            ("done".into(), Reply::Bool(false)),
        ])
    );
    let mut pong = [0; 7];
    peer.read_exact(&mut pong).unwrap();
    assert_eq!(&pong[..2], &[0x8a, 0x81]);
    assert_eq!(pong[6] ^ pong[2], b'p');
    assert_eq!(
        serve_ok("websocket:receive", &[Arg::Int(id)]),
        Reply::Map(vec![
            ("kind".into(), Reply::Str("binary".into())),
            ("text".into(), Reply::Str(String::new())),
            ("bytes".into(), Reply::Bytes(vec![0x41, 0x42])),
            ("done".into(), Reply::Bool(false)),
        ])
    );
    assert_eq!(
        serve_ok("websocket:receive", &[Arg::Int(id)]),
        Reply::Map(vec![
            ("kind".into(), Reply::Str("close".into())),
            ("text".into(), Reply::Str(String::new())),
            ("done".into(), Reply::Bool(true)),
        ])
    );
    serve_ok("websocket:close", &[Arg::Int(id)]);
}

#[test]
fn connect_finish_rejects_bad_accept_key() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, mut peer, _) = raw_client_handshake();
    peer.write_all(
        b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: bogus\r\n\r\n",
    )
    .unwrap();
    assert!(matches!(
        serve("websocket:connect_finish", &[Arg::Int(id)]),
        Some(Err(_))
    ));
}

#[test]
fn connect_finish_rejects_non_101() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, mut peer, _) = raw_client_handshake();
    peer.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
        .unwrap();
    assert!(matches!(
        serve("websocket:connect_finish", &[Arg::Int(id)]),
        Some(Err(_))
    ));
}

#[test]
fn route_list_matches_serve() {
    let _guard = crate::test_support::handle_table_guard();
    for route in super::ROUTES {
        assert!(is_route(route), "{route} not recognized");
        assert!(serve(route, &[]).is_some(), "{route} not served");
    }
    assert!(!is_route("websocket:nope"));
    assert!(serve("websocket:nope", &[]).is_none());
}

#[test]
fn split_ws_url_ipv6_literal_without_port_uses_default_port() {
    let (secure, host, port, target) = split_ws_url("ws://[::1]").unwrap();
    assert!(!secure);
    assert_eq!(host, "[::1]");
    assert_eq!(port, 80);
    assert_eq!(target, "/");
}

#[test]
fn split_ws_url_ipv6_literal_with_port_and_path() {
    let (secure, host, port, target) = split_ws_url("ws://[::1]:8080/chat?room=1").unwrap();
    assert!(!secure);
    assert_eq!(host, "[::1]");
    assert_eq!(port, 8080);
    assert_eq!(target, "/chat?room=1");
}

#[test]
fn split_ws_url_wss_ipv6_literal_defaults_to_443() {
    let (secure, host, port, target) = split_ws_url("wss://[2001:db8::1]/").unwrap();
    assert!(secure);
    assert_eq!(host, "[2001:db8::1]");
    assert_eq!(port, 443);
    assert_eq!(target, "/");
}

#[test]
fn split_ws_url_ipv6_literal_tls_server_name_drops_brackets() {
    let _guard = crate::test_support::handle_table_guard();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    assert!(wrap_tls(stream, "[::1]", None).is_ok());
}
