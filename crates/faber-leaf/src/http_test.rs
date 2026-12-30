//! HTTP/1.1 leaf: listen, accept, respond, client get/post.

use super::{is_route, reset_handles, serve, split_url};
use crate::value::{Arg, Reply};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

fn serve_ok(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .expect("http route")
        .unwrap_or_else(|err| panic!("{route}: {err}"))
}

#[test]
fn plaintext_get_round_trips() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = match serve_ok("http:listen", &[Arg::Int(0)]) {
        Reply::Int(id) => id,
        other => panic!("listen: {other:?}"),
    };
    let port = match serve_ok("http:port", &[Arg::Int(listener)]) {
        Reply::Int(port) => port,
        other => panic!("port: {other:?}"),
    };
    let server = thread::spawn(move || {
        let incoming = serve_ok("http:accept", &[Arg::Int(listener)]);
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
        let method = fields
            .iter()
            .find(|(key, _)| key == "method")
            .and_then(|(_, value)| match value {
                Reply::Str(method) => Some(method.clone()),
                _ => None,
            })
            .expect("method");
        assert_eq!(method, "GET");
        serve_ok(
            "http:respond",
            &[
                Arg::Str(id),
                Arg::Int(200),
                Arg::List(Vec::new()),
                Arg::Str("ok GET /health".to_owned()),
            ],
        );
        serve_ok("http:stop", &[Arg::Int(listener)]);
    });
    let mut client =
        TcpStream::connect(("127.0.0.1", u16::try_from(port).unwrap())).expect("connect");
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    client
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("write timeout");
    client
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .expect("write");
    let mut reply = String::new();
    client.read_to_string(&mut reply).expect("read");
    server.join().expect("server");
    assert!(reply.starts_with("HTTP/1.1 200 OK\r\n"), "{reply}");
    assert!(reply.ends_with("\r\n\r\nok GET /health"), "{reply}");
}

#[test]
fn client_posts_to_local_listener() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = match serve_ok("http:listen", &[Arg::Int(0)]) {
        Reply::Int(id) => id,
        other => panic!("listen: {other:?}"),
    };
    let port = match serve_ok("http:port", &[Arg::Int(listener)]) {
        Reply::Int(port) => port,
        other => panic!("port: {other:?}"),
    };
    let server = thread::spawn(move || {
        let incoming = serve_ok("http:accept", &[Arg::Int(listener)]);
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
        let body = fields
            .iter()
            .find(|(key, _)| key == "body")
            .and_then(|(_, value)| match value {
                Reply::Str(body) => Some(body.clone()),
                _ => None,
            })
            .expect("body");
        assert_eq!(body, "hello");
        serve_ok(
            "http:respond",
            &[
                Arg::Str(id),
                Arg::Int(200),
                Arg::List(Vec::new()),
                Arg::Str("posted".to_owned()),
            ],
        );
        serve_ok("http:stop", &[Arg::Int(listener)]);
    });
    let url = format!("http://127.0.0.1:{port}/post");
    let reply = serve_ok("http:post", &[Arg::Str(url), Arg::Str("hello".to_owned())]);
    server.join().expect("server");
    let Reply::Map(fields) = reply else {
        panic!("post: {reply:?}");
    };
    assert!(fields.contains(&("status".to_owned(), Reply::Int(200))));
    assert!(fields.contains(&("body".to_owned(), Reply::Str("posted".to_owned()))));
}

#[test]
fn client_reports_a_closed_peer_on_its_own_route() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().expect("accept");
        let mut request = [0_u8; 1024];
        let _ = socket.read(&mut request);
    });
    let url = format!("http://127.0.0.1:{port}/gone");
    let error = serve("http:get", &[Arg::Str(url)])
        .expect("route")
        .expect_err("peer closed");
    server.join().expect("server");
    assert!(error.to_string().starts_with("http:request:"), "{error}");
}

#[test]
fn oversize_body_is_refused() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = match serve_ok("http:listen", &[Arg::Int(0), Arg::Int(4)]) {
        Reply::Int(id) => id,
        other => panic!("listen: {other:?}"),
    };
    let port = match serve_ok("http:port", &[Arg::Int(listener)]) {
        Reply::Int(port) => port,
        other => panic!("port: {other:?}"),
    };
    let server = thread::spawn(move || {
        let error = serve("http:accept", &[Arg::Int(listener)])
            .expect("route")
            .expect_err("oversize body");
        let _ = serve("http:stop", &[Arg::Int(listener)]);
        error.to_string()
    });
    let mut client =
        TcpStream::connect(("127.0.0.1", u16::try_from(port).unwrap())).expect("connect");
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    client
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("write timeout");
    client
        .write_all(b"POST /big HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\n\r\n123456789")
        .expect("write");
    let message = server.join().expect("server");
    assert!(message.contains("max_body_bytes"), "{message}");
}

#[test]
fn request_open_reads_chunked_body_incrementally() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = match serve_ok("http:listen", &[Arg::Int(0)]) {
        Reply::Int(id) => id,
        other => panic!("listen: {other:?}"),
    };
    let port = match serve_ok("http:port", &[Arg::Int(listener)]) {
        Reply::Int(port) => port,
        other => panic!("port: {other:?}"),
    };
    let server = thread::spawn(move || {
        let incoming = serve_ok("http:accept", &[Arg::Int(listener)]);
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
        let writer = match serve_ok(
            "http:respond_open",
            &[
                Arg::Str(id),
                Arg::Int(200),
                Arg::List(vec![Arg::Map(vec![
                    ("name".to_owned(), Arg::Str("Content-Type".to_owned())),
                    ("value".to_owned(), Arg::Str("text/event-stream".to_owned())),
                ])]),
            ],
        ) {
            Reply::Int(writer) => writer,
            other => panic!("respond_open: {other:?}"),
        };
        serve_ok(
            "http:respond_chunk",
            &[Arg::Int(writer), Arg::Str("one".to_owned())],
        );
        serve_ok(
            "http:respond_chunk",
            &[Arg::Int(writer), Arg::Str("two".to_owned())],
        );
        serve_ok("http:respond_finish", &[Arg::Int(writer), Arg::Bool(false)]);
        serve_ok("http:stop", &[Arg::Int(listener)]);
    });
    let url = format!("http://127.0.0.1:{port}/sse");
    let opened = serve_ok(
        "http:request_open",
        &[
            Arg::Str("GET".to_owned()),
            Arg::Str(url),
            Arg::List(Vec::new()),
            Arg::Str(String::new()),
        ],
    );
    let Reply::Map(fields) = opened else {
        panic!("open: {opened:?}");
    };
    let reader = fields
        .iter()
        .find(|(key, _)| key == "reader")
        .and_then(|(_, value)| match value {
            Reply::Int(reader) => Some(*reader),
            _ => None,
        })
        .expect("reader");
    let mut body = Vec::new();
    loop {
        let chunk = serve_ok("http:read", &[Arg::Int(reader)]);
        let Reply::Map(fields) = chunk else {
            panic!("read: {chunk:?}");
        };
        let bytes = fields
            .iter()
            .find(|(key, _)| key == "bytes")
            .and_then(|(_, value)| match value {
                Reply::Bytes(bytes) => Some(bytes.clone()),
                Reply::Str(text) => Some(text.as_bytes().to_vec()),
                _ => None,
            })
            .expect("bytes");
        let done = fields
            .iter()
            .find(|(key, _)| key == "done")
            .and_then(|(_, value)| match value {
                Reply::Bool(done) => Some(*done),
                _ => None,
            })
            .expect("done");
        body.extend(bytes);
        if done {
            break;
        }
    }
    server.join().expect("server");
    assert_eq!(String::from_utf8_lossy(&body), "onetwo");
}

#[test]
fn request_open_reassembles_content_length_body_across_segments() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().expect("accept");
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        socket
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("write timeout");
        let mut request = [0_u8; 1024];
        let _ = socket.read(&mut request);
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\n")
            .expect("head");
        socket.flush().expect("flush head");
        thread::sleep(std::time::Duration::from_millis(100));
        socket.write_all(b"12345").expect("first half");
        socket.flush().expect("flush first");
        thread::sleep(std::time::Duration::from_millis(100));
        socket.write_all(b"67890").expect("second half");
        socket.flush().expect("flush second");
    });
    let url = format!("http://127.0.0.1:{port}/body");
    let opened = serve_ok(
        "http:request_open",
        &[
            Arg::Str("GET".to_owned()),
            Arg::Str(url),
            Arg::List(Vec::new()),
            Arg::Str(String::new()),
        ],
    );
    let Reply::Map(fields) = opened else {
        panic!("open: {opened:?}");
    };
    let reader = fields
        .iter()
        .find(|(key, _)| key == "reader")
        .and_then(|(_, value)| match value {
            Reply::Int(reader) => Some(*reader),
            _ => None,
        })
        .expect("reader");
    let mut body = Vec::new();
    loop {
        let chunk = serve_ok("http:read", &[Arg::Int(reader)]);
        let Reply::Map(fields) = chunk else {
            panic!("read: {chunk:?}");
        };
        let bytes = fields
            .iter()
            .find(|(key, _)| key == "bytes")
            .and_then(|(_, value)| match value {
                Reply::Bytes(bytes) => Some(bytes.clone()),
                Reply::Str(text) => Some(text.as_bytes().to_vec()),
                _ => None,
            })
            .expect("bytes");
        let done = fields
            .iter()
            .find(|(key, _)| key == "done")
            .and_then(|(_, value)| match value {
                Reply::Bool(done) => Some(*done),
                _ => None,
            })
            .expect("done");
        body.extend(bytes);
        if done {
            break;
        }
    }
    server.join().expect("server");
    assert_eq!(body, b"1234567890");
}

#[test]
fn request_send_writes_request_and_pends() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().expect("accept");
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        read_request_head(&mut socket)
    });
    let url = format!("http://127.0.0.1:{port}/send");
    let id = match serve_ok(
        "http:request_send",
        &[
            Arg::Str("GET".to_owned()),
            Arg::Str(url),
            Arg::List(vec![Arg::Map(vec![
                ("name".to_owned(), Arg::Str("x-split".to_owned())),
                ("value".to_owned(), Arg::Str("yes".to_owned())),
            ])]),
            Arg::Str(String::new()),
        ],
    ) {
        Reply::Int(id) => id,
        other => panic!("request_send: {other:?}"),
    };
    let request = server.join().expect("server");
    assert!(request.starts_with("GET /send HTTP/1.1"), "{request}");
    assert!(request.contains("Host: 127.0.0.1:"), "{request}");
    assert!(request.contains("Connection: close"), "{request}");
    assert!(request.contains("x-split: yes"), "{request}");
    // A pending request is not a reader.
    let read = serve("http:read", &[Arg::Int(id)]).expect("route");
    assert!(read.is_err(), "{read:?}");
}

#[test]
fn request_head_completes_split_exchange() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().expect("accept");
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        let request = read_request_head(&mut socket);
        let body = read_request_body(&mut socket, &request, 7);
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nx-split: yes\r\n\r\nhello")
            .expect("write response");
        socket.flush().expect("flush response");
        (request, body)
    });
    let url = format!("http://127.0.0.1:{port}/split");
    let id = match serve_ok(
        "http:request_send",
        &[
            Arg::Str("POST".to_owned()),
            Arg::Str(url),
            Arg::List(Vec::new()),
            Arg::Str("payload".to_owned()),
        ],
    ) {
        Reply::Int(id) => id,
        other => panic!("request_send: {other:?}"),
    };
    let opened = serve_ok("http:request_head", &[Arg::Int(id)]);
    let (request, body) = server.join().expect("server");
    assert!(request.contains("Content-Length: 7"), "{request}");
    assert_eq!(body, b"payload");
    let Reply::Map(fields) = opened else {
        panic!("request_head: {opened:?}");
    };
    assert!(fields.contains(&("status".to_owned(), Reply::Int(200))));
    let headers = fields
        .iter()
        .find(|(key, _)| key == "headers")
        .map(|(_, value)| value)
        .expect("headers");
    let Reply::List(entries) = headers else {
        panic!("headers: {headers:?}");
    };
    assert!(entries.contains(&Reply::Map(vec![
        ("name".to_owned(), Reply::Str("x-split".to_owned())),
        ("value".to_owned(), Reply::Str("yes".to_owned())),
    ])));
    let reader = fields
        .iter()
        .find(|(key, _)| key == "reader")
        .and_then(|(_, value)| match value {
            Reply::Int(reader) => Some(*reader),
            _ => None,
        })
        .expect("reader");
    let chunk = serve_ok("http:read", &[Arg::Int(reader)]);
    let Reply::Map(chunk_fields) = chunk else {
        panic!("read: {chunk:?}");
    };
    let bytes = chunk_fields
        .iter()
        .find(|(key, _)| key == "bytes")
        .and_then(|(_, value)| match value {
            Reply::Bytes(bytes) => Some(bytes.clone()),
            Reply::Str(text) => Some(text.as_bytes().to_vec()),
            _ => None,
        })
        .expect("bytes");
    let done = chunk_fields
        .iter()
        .find(|(key, _)| key == "done")
        .and_then(|(_, value)| match value {
            Reply::Bool(done) => Some(*done),
            _ => None,
        })
        .expect("done");
    assert_eq!(bytes, b"hello");
    assert!(done);
}

/// Read raw bytes up to and including the request head terminator.
fn read_request_head(socket: &mut TcpStream) -> String {
    let mut request = Vec::new();
    let mut buf = [0_u8; 1024];
    while !request.windows(4).any(|window| window == b"\r\n\r\n") {
        let n = socket.read(&mut buf).expect("read head");
        if n == 0 {
            break;
        }
        request.extend_from_slice(&buf[..n]);
    }
    String::from_utf8_lossy(&request).into_owned()
}

/// Read the declared request body after `head`, including bytes already read.
fn read_request_body(socket: &mut TcpStream, head: &str, want: usize) -> Vec<u8> {
    let header_end = head.find("\r\n\r\n").map_or(head.len(), |index| index + 4);
    let mut body = head.as_bytes()[header_end..].to_vec();
    let mut buf = [0_u8; 1024];
    while body.len() < want {
        let n = socket.read(&mut buf).expect("read body");
        if n == 0 {
            break;
        }
        body.extend_from_slice(&buf[..n]);
    }
    body.truncate(want);
    body
}

#[test]
fn bracketed_ipv6_authority_keeps_host_and_port_apart() {
    let parts = split_url("http://[::1]:8080/path?q=1").expect("url");
    assert_eq!(parts.host, "[::1]");
    assert_eq!(parts.port, 8080);
    assert_eq!(parts.target, "/path?q=1");
    assert!(!parts.https);

    let literal = split_url("https://[::1]").expect("url");
    assert_eq!(literal.host, "[::1]");
    assert_eq!(literal.port, 443);
    assert_eq!(literal.target, "/");
    assert!(literal.https);

    let named = split_url("http://example.com:8000/p").expect("url");
    assert_eq!(named.host, "example.com");
    assert_eq!(named.port, 8000);

    let bare = split_url("http://example.com/p").expect("url");
    assert_eq!(bare.host, "example.com");
    assert_eq!(bare.port, 80);
}

#[test]
fn route_list_matches_serve() {
    let _guard = crate::test_support::handle_table_guard();
    for route in super::ROUTES {
        assert!(is_route(route), "{route} not recognized");
        assert!(serve(route, &[]).is_some(), "{route} not served");
    }
    assert!(!is_route("http:nope"));
    assert!(serve("http:nope", &[]).is_none());
    reset_handles();
}

fn hostile_chunk_case_server(side_body: &[u8]) -> String {
    reset_handles();
    let listener = match serve_ok("http:listen", &[Arg::Int(0)]) {
        Reply::Int(id) => id,
        other => panic!("listen: {other:?}"),
    };
    let port = match serve_ok("http:port", &[Arg::Int(listener)]) {
        Reply::Int(port) => port,
        other => panic!("port: {other:?}"),
    };
    let server = thread::spawn(move || {
        let error = serve("http:accept", &[Arg::Int(listener)])
            .expect("route")
            .expect_err("hostile chunk size");
        let _ = serve("http:stop", &[Arg::Int(listener)]);
        error.to_string()
    });
    let mut client =
        TcpStream::connect(("127.0.0.1", u16::try_from(port).unwrap())).expect("connect");
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    client
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("write timeout");
    client.write_all(side_body).expect("write");
    let message = server.join().expect("server");
    assert_ne!(message, "");
    message
}

fn hostile_chunk_request(chunk_header: &str) -> String {
    let request = format!(
        "POST /chunked HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n{chunk_header}\r\n"
    );
    hostile_chunk_case_server(request.as_bytes())
}

#[test]
fn server_rejects_overflowing_chunk_size() {
    let _guard = crate::test_support::handle_table_guard();
    let message = hostile_chunk_request("ffffffffffffffff");
    assert!(
        message.contains("chunk") || message.contains("body"),
        "{message}"
    );
}

#[test]
fn server_rejects_huge_chunk_size_without_unbounded_buffering() {
    let _guard = crate::test_support::handle_table_guard();
    let message = hostile_chunk_request("7fffffffffffffff");
    assert!(
        message.contains("chunk") || message.contains("body"),
        "{message}"
    );
}

#[test]
fn server_rejects_non_hex_chunk_size() {
    let _guard = crate::test_support::handle_table_guard();
    let message = hostile_chunk_request("zzzz");
    assert!(message.contains("invalid chunk size"), "{message}");
}

#[test]
fn server_rejects_chunk_size_line_over_limit_even_when_terminated() {
    let _guard = crate::test_support::handle_table_guard();
    let message = hostile_chunk_request(&"0".repeat(super::MAX_CHUNK_LINE));
    assert!(message.contains("chunk size line too long"), "{message}");
}

#[test]
fn server_rejects_a_chunk_size_line_that_never_ends() {
    let _guard = crate::test_support::handle_table_guard();
    let mut request =
        b"POST /chunked HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    request.extend_from_slice(&[b'a'; 4096]);
    let message = hostile_chunk_case_server(&request);
    assert!(message.contains("chunk size line too long"), "{message}");
}

fn hostile_chunked_response(chunk_header: &str) -> String {
    let chunk_header = chunk_header.to_owned();
    reset_handles();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = thread::spawn(move || {
        let (mut conn, _) = listener.accept().expect("accept");
        conn.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        conn.set_write_timeout(Some(Duration::from_secs(5)))
            .expect("write timeout");
        let mut request = Vec::new();
        let _ = conn.read(&mut request);
        let response =
            format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{chunk_header}\r\n");
        let _ = conn.write_all(response.as_bytes());
        let _ = conn.flush();
        thread::sleep(std::time::Duration::from_millis(200));
    });
    let url = format!("http://127.0.0.1:{port}/hostile");
    let opened = serve_ok(
        "http:request_open",
        &[
            Arg::Str("GET".to_owned()),
            Arg::Str(url),
            Arg::List(Vec::new()),
            Arg::Str(String::new()),
        ],
    );
    let Reply::Map(fields) = opened else {
        panic!("open: {opened:?}");
    };
    let reader = fields
        .iter()
        .find(|(key, _)| key == "reader")
        .and_then(|(_, value)| match value {
            Reply::Int(reader) => Some(*reader),
            _ => None,
        })
        .expect("reader");
    let error = serve("http:read", &[Arg::Int(reader), Arg::Int(65_536)])
        .expect("route")
        .expect_err("hostile chunk size");
    server.join().expect("server");
    error.to_string()
}

#[test]
fn client_rejects_overflowing_chunk_size() {
    let _guard = crate::test_support::handle_table_guard();
    let message = hostile_chunked_response("ffffffffffffffff");
    assert!(!message.is_empty(), "{message}");
}

#[test]
fn client_rejects_huge_chunk_size() {
    let _guard = crate::test_support::handle_table_guard();
    let message = hostile_chunked_response("7fffffffffffffff");
    assert!(!message.is_empty(), "{message}");
}

#[test]
fn client_rejects_non_hex_chunk_size() {
    let _guard = crate::test_support::handle_table_guard();
    let message = hostile_chunked_response("zzzz");
    assert!(message.contains("invalid chunk size"), "{message}");
}

/// Serve one raw HTTP exchange: read the request head, then write `response`
/// followed by `body`. Returns the request head text so tests can assert on
/// what the client sent.
fn serve_raw_response(
    listener: TcpListener,
    response: String,
    body: Vec<u8>,
) -> thread::JoinHandle<String> {
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let mut head = Vec::new();
        let mut byte = [0_u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            stream.read_exact(&mut byte).expect("request head");
            head.push(byte[0]);
        }
        stream
            .write_all(response.as_bytes())
            .expect("write response");
        stream.write_all(&body).expect("write body");
        String::from_utf8_lossy(&head).into_owned()
    })
}

#[test]
fn fetch_follows_redirect_and_returns_binary_body() {
    let payload: Vec<u8> = (0_u8..=255).cycle().take(700).collect();
    let final_listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let final_port = final_listener.local_addr().expect("addr").port();
    let redirect_listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let redirect_port = redirect_listener.local_addr().expect("addr").port();

    let final_response = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let final_server = serve_raw_response(final_listener, final_response, payload.clone());
    let redirect_server = serve_raw_response(
        redirect_listener,
        format!(
            "HTTP/1.1 302 Found\r\nLocation: http://localhost:{final_port}/asset\r\n\
             Content-Length: 0\r\nConnection: close\r\n\r\n"
        ),
        Vec::new(),
    );

    let fetched = super::fetch(
        &format!("http://127.0.0.1:{redirect_port}/asset"),
        &[("Authorization".to_owned(), "Bearer token".to_owned())],
        1 << 20,
    )
    .expect("fetch");

    let redirect_head = redirect_server.join().expect("redirect server");
    let final_head = final_server.join().expect("final server");
    assert_eq!(fetched.status, 200);
    assert_eq!(fetched.body, payload, "binary body must survive verbatim");
    assert!(
        redirect_head
            .to_ascii_lowercase()
            .contains("authorization:"),
        "first hop carries credentials: {redirect_head}"
    );
    assert!(
        !final_head.to_ascii_lowercase().contains("authorization:"),
        "cross-host redirect must drop credentials: {final_head}"
    );
}

#[test]
fn fetch_rejects_eof_before_next_chunk_size() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = serve_raw_response(
        listener,
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_owned(),
        b"4\r\ntest\r\n".to_vec(),
    );
    let error = super::fetch(&format!("http://127.0.0.1:{port}/asset"), &[], 1024)
        .expect_err("truncated chunked body");
    server.join().expect("server");
    assert!(
        error.to_string().contains("truncated chunk size"),
        "{error}"
    );
}

#[test]
fn fetch_refuses_a_redirect_without_location() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = serve_raw_response(
        listener,
        "HTTP/1.1 302 Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_owned(),
        Vec::new(),
    );
    let error = super::fetch(&format!("http://127.0.0.1:{port}/asset"), &[], 1 << 20)
        .expect_err("location-less redirect");
    server.join().expect("server");
    assert!(error.to_string().contains("Location"), "{error}");
}

#[test]
fn fetch_https_rejects_plaintext_before_connecting() {
    let err = super::fetch_https(
        "http://127.0.0.1:1/",
        &[("Authorization".into(), "Bearer secret".into())],
        1024,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("HTTPS required"));
    assert!(!format!("{err}").contains("secret"));
}

#[test]
fn respond_chunk_ignores_empty_payload_before_nonempty_chunk() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = match serve_ok("http:listen", &[Arg::Int(0)]) {
        Reply::Int(id) => id,
        other => panic!("listen: {other:?}"),
    };
    let port = match serve_ok("http:port", &[Arg::Int(listener)]) {
        Reply::Int(port) => port,
        other => panic!("port: {other:?}"),
    };
    let server = thread::spawn(move || {
        let incoming = serve_ok("http:accept", &[Arg::Int(listener)]);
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
        let writer = match serve_ok(
            "http:respond_open",
            &[Arg::Str(id), Arg::Int(200), Arg::List(Vec::new())],
        ) {
            Reply::Int(writer) => writer,
            other => panic!("respond_open: {other:?}"),
        };
        serve_ok(
            "http:respond_chunk",
            &[Arg::Int(writer), Arg::Bytes(Vec::new())],
        );
        serve_ok(
            "http:respond_chunk",
            &[Arg::Int(writer), Arg::Str(String::new())],
        );
        serve_ok(
            "http:respond_chunk",
            &[Arg::Int(writer), Arg::Bytes(vec![b'A'])],
        );
        serve_ok("http:respond_finish", &[Arg::Int(writer), Arg::Bool(false)]);
        serve_ok("http:stop", &[Arg::Int(listener)]);
    });

    let mut client =
        TcpStream::connect(("127.0.0.1", u16::try_from(port).unwrap())).expect("connect");
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(b"GET /empty-chunk HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .expect("write");
    let mut raw = Vec::new();
    client.read_to_end(&mut raw).expect("read");
    server.join().expect("server");

    let wire = String::from_utf8(raw).expect("utf8");
    let (_, body) = wire.split_once("\r\n\r\n").expect("response head");
    assert_eq!(body, "1\r\nA\r\n0\r\n\r\n");
}

#[test]
fn client_reader_checks_response_framing_on_close() {
    let _guard = crate::test_support::handle_table_guard();
    for (response, expected, fails) in [
        (&b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nhi"[..], &b"hi"[..], true),
        (&b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n"[..], &b"hi"[..], true),
        (&b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nh"[..], &b""[..], true),
        (&b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n"[..], &b""[..], true),
        (&b"HTTP/1.1 200 OK\r\n\r\nhi"[..], &b"hi"[..], false),
        (&b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n2\r\nhi\r\n0\r\n\r\n"[..], &b"hi"[..], false),
    ] {
        reset_handles();
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = thread::spawn(move || {
            let (mut socket, _) = listener.accept().expect("accept");
            let mut request = [0; 1024];
            socket.read(&mut request).expect("request");
            socket.write_all(response).expect("response");
        });
        let opened = serve_ok("http:request_open", &[
            Arg::Str("GET".into()), Arg::Str(format!("http://127.0.0.1:{port}/")),
            Arg::List(Vec::new()), Arg::Str(String::new()),
        ]);
        let Reply::Map(fields) = opened else { panic!("open: {opened:?}") };
        let reader = fields.iter().find_map(|(key, value)| match (key.as_str(), value) {
            ("reader", Reply::Int(id)) => Some(*id), _ => None,
        }).expect("reader");
        let mut body = Vec::new();
        'drain: loop {
            match serve("http:read", &[Arg::Int(reader), Arg::Int(2)]).expect("route") {
                Err(_) if fails => break,
                Err(err) => panic!("unexpected error: {err}"),
                Ok(Reply::Map(fields)) => {
                    for (key, value) in fields {
                        match (key.as_str(), value) {
                            ("bytes", Reply::Bytes(bytes)) => body.extend(bytes),
                            ("done", Reply::Bool(true)) => {
                                assert!(!fails, "truncated body completed cleanly");
                                assert_eq!(body, expected);
                                break 'drain;
                            }
                            _ => {}
                        }
                    }
                }
                Ok(other) => panic!("read: {other:?}"),
            }
        }
        server.join().expect("server");
        assert_eq!(body, expected);
    }
}

fn keep_listener() -> (i64, u16) {
    let Reply::Int(id) = serve_ok("http:listen", &[Arg::Int(0)]) else {
        panic!("listen")
    };
    let Reply::Int(port) = serve_ok("http:port", &[Arg::Int(id)]) else {
        panic!("port")
    };
    (id, u16::try_from(port).unwrap())
}

fn keep_client(port: u16) -> TcpStream {
    let client = TcpStream::connect(("127.0.0.1", port)).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    client
        .set_write_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    client
}

fn keep_accept(listener: i64, path: &str, body: &str) -> i64 {
    let Reply::Map(fields) = serve_ok("http:accept", &[Arg::Int(listener)]) else {
        panic!("accept")
    };
    assert!(fields.contains(&("path".into(), Reply::Str(path.into()))));
    assert!(fields.contains(&("body".into(), Reply::Str(body.into()))));
    let id = fields
        .into_iter()
        .find_map(|(key, val)| match (key.as_str(), val) {
            ("id", Reply::Str(id)) => Some(id),
            _ => None,
        })
        .unwrap();
    let Reply::Int(writer) = serve_ok(
        "http:respond_open",
        &[Arg::Str(id), Arg::Int(200), Arg::List(vec![])],
    ) else {
        panic!("open")
    };
    writer
}

fn keep_finish(writer: i64, body: &str, keep: bool) {
    serve_ok(
        "http:respond_chunk",
        &[Arg::Int(writer), Arg::Str(body.into())],
    );
    serve_ok("http:respond_finish", &[Arg::Int(writer), Arg::Bool(keep)]);
    assert!(
        serve(
            "http:respond_chunk",
            &[Arg::Int(writer), Arg::Str("x".into())]
        )
        .unwrap()
        .is_err()
    );
}

fn read_wire(client: &mut TcpStream, expected: &str) {
    let mut data = vec![0; expected.len()];
    client.read_exact(&mut data).unwrap();
    assert_eq!(data, expected.as_bytes());
}

const FIRST_WIRE: &str =
    "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n3\r\none\r\n0\r\n\r\n";
const SECOND_WIRE: &str =
    "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n3\r\ntwo\r\n0\r\n\r\n";

#[test]
fn keep_alive_sequential_and_pipelined() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    for pipelined in [false, true] {
        let (listener, port) = keep_listener();
        let mut client = keep_client(port);
        let first = b"POST /first HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\n\r\nabc";
        let second = b"GET /second HTTP/1.1\r\nHost: x\r\n\r\n";
        if pipelined {
            client
                .write_all(&[first.as_slice(), second.as_slice()].concat())
                .unwrap();
        } else {
            client.write_all(first).unwrap();
        }
        let writer = keep_accept(listener, "/first", "abc");
        keep_finish(writer, "one", true);
        read_wire(&mut client, FIRST_WIRE);
        if !pipelined {
            client.write_all(second).unwrap();
        }
        let writer = keep_accept(listener, "/second", "");
        keep_finish(writer, "two", false);
        read_wire(&mut client, SECOND_WIRE);
        assert_eq!(client.read(&mut [0; 1]).unwrap(), 0);
        serve_ok("http:stop", &[Arg::Int(listener)]);
    }
}

#[test]
fn keep_alive_cleanup_and_fallback() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (listener, port) = keep_listener();
    let mut client = keep_client(port);
    client
        .write_all(b"GET /first HTTP/1.1\r\nHost: x\r\n\r\n")
        .unwrap();
    let writer = keep_accept(listener, "/first", "");
    keep_finish(writer, "one", true);
    read_wire(&mut client, FIRST_WIRE);
    drop(client);
    let mut next = keep_client(port);
    next.write_all(b"GET /next HTTP/1.1\r\nHost: x\r\n\r\n")
        .unwrap();
    let writer = keep_accept(listener, "/next", "");
    keep_finish(writer, "two", true);
    read_wire(&mut next, SECOND_WIRE);
    serve_ok("http:stop", &[Arg::Int(listener)]);
    assert_eq!(next.read(&mut [0; 1]).unwrap(), 0);

    // Force a finish write failure without relying on platform-specific TCP reset timing.
    let (listener, port) = keep_listener();
    let mut client = keep_client(port);
    client
        .write_all(b"GET /fail HTTP/1.1\r\nHost: x\r\n\r\n")
        .unwrap();
    let writer = keep_accept(listener, "/fail", "");
    super::with_handles(|map| match map.get_mut(&writer).unwrap() {
        super::Handle::Writer { connection } => match &connection.stream {
            super::IoStream::Plain(tcp) => tcp.shutdown(std::net::Shutdown::Both).unwrap(),
            _ => panic!("plain"),
        },
        _ => panic!("writer"),
    });
    assert!(
        serve("http:respond_finish", &[Arg::Int(writer), Arg::Bool(true)])
            .unwrap()
            .is_err()
    );
    super::with_handles(|map| match map.get(&listener).unwrap() {
        super::Handle::Listener { idle, .. } => assert!(idle.is_empty()),
        _ => panic!("listener"),
    });
    serve_ok("http:stop", &[Arg::Int(listener)]);
}

#[test]
fn client_handles_release_transports_and_close_idempotently() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let initial = (
        super::with_handles(|m| m.len()),
        super::with_requests(|m| m.len()),
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (closed_tx, closed_rx) = std::sync::mpsc::channel();
    let server = thread::spawn(move || {
        for _ in 0..100 {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut buf = [0; 1024];
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                let n = socket.read(&mut buf).unwrap();
                assert!(n > 0);
                request.extend_from_slice(&buf[..n]);
            }
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .unwrap();
            // A completed or explicitly closed reader must close the transport now.
            assert_eq!(socket.read(&mut buf).unwrap(), 0);
            closed_tx.send(()).unwrap();
        }
    });
    for i in 0..100 {
        let args = [
            Arg::Str("GET".into()),
            Arg::Str(format!("http://127.0.0.1:{port}/")),
            Arg::List(vec![]),
            Arg::Str(String::new()),
        ];
        let Reply::Int(pending) = serve_ok("http:request_send", &args) else {
            panic!("pending")
        };
        let Reply::Map(fields) = serve_ok("http:request_head", &[Arg::Int(pending)]) else {
            panic!("head")
        };
        serve_ok("http:stop", &[Arg::Int(pending)]);
        let reader = fields
            .iter()
            .find_map(|(key, value)| match (key.as_str(), value) {
                ("reader", Reply::Int(id)) => Some(*id),
                _ => None,
            })
            .unwrap();
        if i % 2 == 0 {
            let mut body = Vec::new();
            loop {
                let Reply::Map(fields) = serve_ok("http:read", &[Arg::Int(reader)]) else {
                    panic!("chunk")
                };
                let [
                    (bytes_key, Reply::Bytes(bytes)),
                    (done_key, Reply::Bool(done)),
                ] = fields.as_slice()
                else {
                    panic!("chunk fields")
                };
                assert_eq!(bytes_key, "bytes");
                assert_eq!(done_key, "done");
                body.extend_from_slice(bytes);
                if *done {
                    break;
                }
            }
            assert_eq!(body, b"ok");
            assert_eq!(
                serve_ok("http:read", &[Arg::Int(reader)]),
                Reply::Map(vec![
                    ("bytes".into(), Reply::Bytes(vec![])),
                    ("done".into(), Reply::Bool(true))
                ])
            );
        }
        if i % 2 == 0 {
            closed_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("completion closes transport before stop");
        }
        serve_ok("http:stop", &[Arg::Int(reader)]);
        serve_ok("http:stop", &[Arg::Int(reader)]);
        if i % 2 != 0 {
            closed_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("early close closes transport");
        }
    }
    server.join().unwrap();

    // Cancelling a pending request closes its stream without consuming a response head.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut buf = [0; 1024];
        let mut request = Vec::new();
        while !request.ends_with(b"\r\n\r\n") {
            let n = socket.read(&mut buf).unwrap();
            assert!(n > 0);
            request.extend_from_slice(&buf[..n]);
        }
        assert_eq!(socket.read(&mut buf).unwrap(), 0);
    });
    let args = [
        Arg::Str("GET".into()),
        Arg::Str(format!("http://127.0.0.1:{port}/")),
        Arg::List(vec![]),
        Arg::Str(String::new()),
    ];
    let Reply::Int(pending) = serve_ok("http:request_send", &args) else {
        panic!("pending")
    };
    serve_ok("http:stop", &[Arg::Int(pending)]);
    serve_ok("http:stop", &[Arg::Int(pending)]);
    assert!(
        serve("http:request_head", &[Arg::Int(pending)])
            .unwrap()
            .is_err()
    );
    server.join().unwrap();
    assert_eq!(
        (
            super::with_handles(|m| m.len()),
            super::with_requests(|m| m.len())
        ),
        initial
    );
}

#[test]
fn fetch_with_progress_reports_final_2xx_and_skips_redirect_body() {
    let payload: Vec<u8> = (0_u8..=255).cycle().take(48 * 1024 + 37).collect();
    let final_listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let final_port = final_listener.local_addr().expect("addr").port();
    let redirect_listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let redirect_port = redirect_listener.local_addr().expect("addr").port();

    let final_head = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let final_server = serve_raw_response(final_listener, final_head, payload.clone());
    let redirect_body = b"redirecting...".to_vec();
    let redirect_server = serve_raw_response(
        redirect_listener,
        format!(
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{final_port}/asset\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n",
            redirect_body.len()
        ),
        redirect_body,
    );

    let mut events = Vec::new();
    let fetched = super::fetch_with_progress(
        &format!("http://127.0.0.1:{redirect_port}/asset"),
        &[],
        1 << 20,
        &mut |received, total| events.push((received, total)),
    )
    .expect("fetch_with_progress");

    redirect_server.join().expect("redirect server");
    final_server.join().expect("final server");

    let expected_total = u64::try_from(payload.len()).expect("len");
    assert_eq!(fetched.status, 200);
    assert_eq!(fetched.body, payload);
    assert!(!events.is_empty(), "expected at least one progress event");
    assert!(
        events
            .iter()
            .all(|(_, total)| *total == Some(expected_total)),
        "redirect body must not emit progress events: {events:?}"
    );
    assert!(
        events.windows(2).all(|w| w[0].0 <= w[1].0),
        "progress must be monotonic: {events:?}"
    );
    assert_eq!(
        events.last().copied(),
        Some((expected_total, Some(expected_total)))
    );
}

#[test]
fn fetch_with_progress_supports_chunked_and_skips_non_2xx() {
    let chunked_listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let chunked_port = chunked_listener.local_addr().expect("addr").port();
    let chunked_body = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n".to_vec();
    let chunked_server = serve_raw_response(
        chunked_listener,
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_owned(),
        chunked_body,
    );

    let mut chunked_events = Vec::new();
    let fetched = super::fetch_with_progress(
        &format!("http://127.0.0.1:{chunked_port}/chunked"),
        &[],
        1 << 20,
        &mut |received, total| chunked_events.push((received, total)),
    )
    .expect("chunked fetch");
    chunked_server.join().expect("chunked server");
    assert_eq!(fetched.body, b"hello world");
    assert!(chunked_events.iter().all(|(_, total)| total.is_none()));
    assert_eq!(chunked_events.last().copied(), Some((11, None)));

    let err_listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let err_port = err_listener.local_addr().expect("addr").port();
    let err_server = serve_raw_response(
        err_listener,
        "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\n".to_owned(),
        b"not found".to_vec(),
    );
    let mut err_events = Vec::new();
    let fetched = super::fetch_with_progress(
        &format!("http://127.0.0.1:{err_port}/missing"),
        &[],
        1 << 20,
        &mut |received, total| err_events.push((received, total)),
    )
    .expect("404 fetch");
    err_server.join().expect("err server");
    assert_eq!(fetched.status, 404);
    assert!(
        err_events.is_empty(),
        "non-2xx responses must not emit progress events: {err_events:?}"
    );
}

#[test]
fn headers_from_arg_enforces_string_values() {
    let flat_ok = super::headers_from_arg(&Arg::Map(vec![
        ("X-One".to_owned(), Arg::Str("1".to_owned())),
        ("X-Two".to_owned(), Arg::Str("2".to_owned())),
    ]))
    .expect("string header map must succeed");
    assert_eq!(
        flat_ok,
        vec![
            ("X-One".to_owned(), "1".to_owned()),
            ("X-Two".to_owned(), "2".to_owned()),
        ]
    );

    for bad_value in [
        Arg::Int(123),
        Arg::Bool(true),
        Arg::Nil,
        Arg::Map(vec![("nested".to_owned(), Arg::Str("v".to_owned()))]),
    ] {
        let err = super::headers_from_arg(&Arg::Map(vec![
            ("X-Ok".to_owned(), Arg::Str("ok".to_owned())),
            ("X-Bad".to_owned(), bad_value),
        ]))
        .expect_err("non-string value in header map must be rejected");
        assert_eq!(err.kind(), crate::LeafErrorKind::InvalidArgument);
    }

    // List-of-maps header rows keep valid string rows and skip malformed non-string rows.
    let rows = super::headers_from_arg(&Arg::List(vec![
        Arg::Map(vec![
            ("name".to_owned(), Arg::Str("X-Good".to_owned())),
            ("value".to_owned(), Arg::Str("yes".to_owned())),
        ]),
        Arg::Map(vec![
            ("name".to_owned(), Arg::Str("X-Bad".to_owned())),
            ("value".to_owned(), Arg::Int(99)),
        ]),
    ]))
    .expect("list-of-maps headers");
    assert_eq!(rows, vec![("X-Good".to_owned(), "yes".to_owned())]);
}

#[test]
fn fetch_and_fetch_with_progress_report_truncated_length_body() {
    let url_for_truncated = || {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = serve_raw_response(
            listener,
            "HTTP/1.1 200 OK\r\nContent-Length: 1000\r\nConnection: close\r\n\r\n".to_owned(),
            vec![b'x'; 10],
        );
        (format!("http://127.0.0.1:{port}/truncated"), server)
    };

    let (fetch_url, fetch_server) = url_for_truncated();
    let err = super::fetch(&fetch_url, &[], 1 << 20).expect_err("truncated fetch");
    fetch_server.join().expect("fetch server");
    assert_eq!(err.route(), super::TRUNCATED_BODY_ROUTE);
    assert_eq!(err.kind(), crate::LeafErrorKind::Io);
    assert_eq!(err.path(), "");
    assert_eq!(err.facts(), ("Io", ""));
    let text = err.to_string();
    assert!(
        text.contains("connection closed after 10 of 1000 bytes"),
        "{text}"
    );
    assert!(!text.contains("failed to fill whole buffer"), "{text}");

    let (progress_url, progress_server) = url_for_truncated();
    let mut events = Vec::new();
    let err = super::fetch_with_progress(&progress_url, &[], 1 << 20, &mut |received, total| {
        events.push((received, total))
    })
    .expect_err("truncated fetch_with_progress");
    progress_server.join().expect("progress server");
    assert_eq!(err.route(), super::TRUNCATED_BODY_ROUTE);
    assert_eq!(err.kind(), crate::LeafErrorKind::Io);
    assert_eq!(err.path(), "");
    assert_eq!(err.facts(), ("Io", ""));
    let text = err.to_string();
    assert!(
        text.contains("connection closed after 10 of 1000 bytes"),
        "{text}"
    );
    assert!(!text.contains("failed to fill whole buffer"), "{text}");
    assert_eq!(events.last().copied(), Some((10, Some(1000))));
}

#[test]
fn truncated_body_error_is_distinct_from_refused_port_and_head_eof() {
    let body_listener = TcpListener::bind("127.0.0.1:0").expect("bind body");
    let body_port = body_listener.local_addr().expect("addr").port();
    let body_server = serve_raw_response(
        body_listener,
        "HTTP/1.1 200 OK\r\nContent-Length: 1000\r\nConnection: close\r\n\r\n".to_owned(),
        vec![b'x'; 10],
    );
    let truncated = super::fetch(&format!("http://127.0.0.1:{body_port}/asset"), &[], 1 << 20)
        .expect_err("truncated body");
    body_server.join().expect("body server");

    let refused_port = {
        let probe = TcpListener::bind("127.0.0.1:0").expect("bind probe");
        probe.local_addr().expect("addr").port()
    };
    let refused = super::fetch(
        &format!("http://127.0.0.1:{refused_port}/asset"),
        &[],
        1 << 20,
    )
    .expect_err("refused port");

    let head_listener = TcpListener::bind("127.0.0.1:0").expect("bind head");
    let head_port = head_listener.local_addr().expect("addr").port();
    let head_server = thread::spawn(move || {
        let (mut socket, _) = head_listener.accept().expect("accept");
        let mut request = [0_u8; 1024];
        let _ = socket.read(&mut request);
    });
    let head_eof = super::fetch(&format!("http://127.0.0.1:{head_port}/asset"), &[], 1 << 20)
        .expect_err("head eof");
    head_server.join().expect("head server");

    assert_eq!(truncated.route(), super::TRUNCATED_BODY_ROUTE);
    assert_eq!(truncated.kind(), crate::LeafErrorKind::Io);
    assert_eq!(truncated.path(), "");

    assert_ne!(refused.route(), super::TRUNCATED_BODY_ROUTE);
    assert_eq!(refused.route(), "http:request");
    assert_eq!(refused.kind(), crate::LeafErrorKind::ConnectionRefused);

    assert_ne!(head_eof.route(), super::TRUNCATED_BODY_ROUTE);
    assert_eq!(head_eof.route(), "http:request");
    assert_eq!(head_eof.kind(), crate::LeafErrorKind::Closed);
    assert_eq!(head_eof.to_string(), "http:request: peer closed");
}
