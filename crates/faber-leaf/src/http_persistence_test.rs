use super::{reset_handles, serve};
use crate::value::{Arg, Reply};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

fn call(route: &str, args: &[Arg]) -> Reply {
    serve(route, args).unwrap().unwrap()
}
fn listener() -> (i64, TcpStream) {
    let Reply::Int(id) = call("http:listen", &[Arg::Int(0)]) else {
        panic!()
    };
    let Reply::Int(port) = call("http:port", &[Arg::Int(id)]) else {
        panic!()
    };
    let tcp = TcpStream::connect(("127.0.0.1", port as u16)).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    (id, tcp)
}
fn accept(listener: i64) -> (String, i64) {
    let Reply::Map(fields) = call("http:accept", &[Arg::Int(listener)]) else {
        panic!()
    };
    let id = fields
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("id", Reply::Str(s)) => Some(s.clone()),
            _ => None,
        })
        .unwrap();
    let connection = fields
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("connection", Reply::Int(n)) => Some(*n),
            _ => None,
        })
        .unwrap();
    (id, connection)
}
fn reply(id: &str, body: &str) {
    call(
        "http:respond",
        &[
            Arg::Str(id.into()),
            Arg::Int(200),
            Arg::List(vec![]),
            Arg::Str(body.into()),
        ],
    );
}
fn wire(tcp: &mut TcpStream, expected: &str) {
    let mut bytes = vec![0; expected.len()];
    tcp.read_exact(&mut bytes).unwrap();
    assert_eq!(bytes, expected.as_bytes());
}

#[test]
fn oneshot_reuse_policy_and_identity() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    for version in ["1.1", "1.0"] {
        let (listener, mut tcp) = listener();
        let keep = if version == "1.0" {
            "Connection: keep-alive\r\n"
        } else {
            ""
        };
        write!(
            tcp,
            "GET /1 HTTP/{version}\r\n{keep}\r\nGET /2 HTTP/{version}\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let (first, conn) = accept(listener);
        reply(&first, "one");
        let extra = if version == "1.0" {
            "Connection: keep-alive\r\n"
        } else {
            ""
        };
        wire(
            &mut tcp,
            &format!("HTTP/{version} 200 OK\r\n{extra}Content-Length: 3\r\n\r\none"),
        );
        let (second, conn2) = accept(listener);
        assert_eq!(conn, conn2);
        assert_ne!(first, second);
        assert!(
            serve("http:respond", &[Arg::Str(first), Arg::Int(200)])
                .unwrap()
                .is_err()
        );
        reply(&second, "two");
        wire(
            &mut tcp,
            &format!("HTTP/{version} 200 OK\r\nConnection: close\r\nContent-Length: 3\r\n\r\ntwo"),
        );
        assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
        call("http:stop", &[Arg::Int(listener)]);
    }
}

#[test]
fn framing_and_response_boundaries() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    for request in [
        "POST / HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nxx",
        "POST / HTTP/1.1\r\nContent-Length: x\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n",
        "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nx!!0\r\n\r\n",
        "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\ninvalid trailer\r\n\r\n",
        "POST / HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    ] {
        let (listener, mut tcp) = listener();
        tcp.write_all(request.as_bytes()).unwrap();
        assert!(
            serve("http:accept", &[Arg::Int(listener)])
                .unwrap()
                .is_err()
        );
        call("http:stop", &[Arg::Int(listener)]);
    }
    let (listener, mut tcp) = listener();
    tcp.write_all(b"HEAD / HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\nConnection: close\r\n\r\n")
        .unwrap();
    let (id, conn) = accept(listener);
    reply(&id, "hello");
    wire(&mut tcp, "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\n");
    let (id, conn2) = accept(listener);
    assert_eq!(conn, conn2);
    reply(&id, "ok");
    wire(
        &mut tcp,
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 2\r\n\r\nok",
    );
    call("http:stop", &[Arg::Int(listener)]);
}

#[test]
fn streaming_policy_and_failed_chunk() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (listener_id, mut tcp) = listener();
    tcp.write_all(b"GET / HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\n\r\n")
        .unwrap();
    let (id, connection) = accept(listener_id);
    reply(&id, "a");
    wire(&mut tcp, "HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\na");
    let (id, connection2) = accept(listener_id);
    assert_eq!(connection, connection2);
    let Reply::Int(writer) = call("http:respond_open", &[Arg::Str(id), Arg::Int(200)]) else {
        panic!()
    };
    wire(
        &mut tcp,
        "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n",
    );
    super::with_handles(|map| match map.get_mut(&writer).unwrap() {
        super::Handle::Writer { connection } => match &connection.stream {
            super::IoStream::Plain(tcp) => tcp.shutdown(std::net::Shutdown::Write).unwrap(),
            _ => panic!(),
        },
        _ => panic!(),
    });
    assert!(
        serve(
            "http:respond_chunk",
            &[Arg::Int(writer), Arg::Str("x".into())]
        )
        .unwrap()
        .is_err()
    );
    super::with_handles(|map| match map.get(&writer).unwrap() {
        super::Handle::Writer { connection } => assert!(!connection.reusable),
        _ => panic!(),
    });
    assert!(
        serve("http:respond_finish", &[Arg::Int(writer), Arg::Bool(true)])
            .unwrap()
            .is_err()
    );
    call("http:stop", &[Arg::Int(listener_id)]);

    for request in [
        "GET / HTTP/1.0\r\n\r\n",
        "GET / HTTP/1.1\r\nConnection: keep-alive, CLOSE\r\n\r\n",
    ] {
        let (listener_id, mut tcp) = listener();
        tcp.write_all(request.as_bytes()).unwrap();
        let (id, _) = accept(listener_id);
        reply(&id, "x");
        let version = if request.contains("1.0") {
            "1.0"
        } else {
            "1.1"
        };
        wire(
            &mut tcp,
            &format!("HTTP/{version} 200 OK\r\nConnection: close\r\nContent-Length: 1\r\n\r\nx"),
        );
        assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
        call("http:stop", &[Arg::Int(listener_id)]);
    }
}

#[test]
fn streaming_http10_is_close_delimited() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (listener_id, mut tcp) = listener();
    tcp.write_all(b"GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n")
        .unwrap();
    let (id, _) = accept(listener_id);
    let Reply::Int(writer) = call(
        "http:respond_open",
        &[
            Arg::Str(id),
            Arg::Int(200),
            Arg::Map(vec![("Connection".into(), Arg::Str("keep-alive".into()))]),
        ],
    ) else {
        panic!()
    };
    call(
        "http:respond_chunk",
        &[Arg::Int(writer), Arg::Str("abc".into())],
    );
    call("http:respond_finish", &[Arg::Int(writer), Arg::Bool(true)]);
    wire(&mut tcp, "HTTP/1.0 200 OK\r\nConnection: close\r\n\r\nabc");
    assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
    call("http:stop", &[Arg::Int(listener_id)]);
}

#[test]
fn response_framing_and_close() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (listener, mut tcp) = listener();
    tcp.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
    let (id, _) = accept(listener);
    call(
        "http:respond",
        &[
            Arg::Str(id),
            Arg::Int(200),
            Arg::Map(vec![
                ("Content-Length".into(), Arg::Str("999".into())),
                ("Transfer-Encoding".into(), Arg::Str("chunked".into())),
                ("Connection".into(), Arg::Str("keep-alive, cLoSe".into())),
            ]),
            Arg::Str("ok".into()),
        ],
    );
    wire(
        &mut tcp,
        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive, cLoSe\r\n\r\nok",
    );
    assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
    call("http:stop", &[Arg::Int(listener)]);
}

#[test]
fn response_bodyless_status_reuses() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (listener_id, mut tcp) = listener();
    tcp.write_all(b"GET / HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\nConnection: close\r\n\r\n")
        .unwrap();
    let (id, first) = accept(listener_id);
    call(
        "http:respond",
        &[
            Arg::Str(id),
            Arg::Int(205),
            Arg::List(vec![]),
            Arg::Str("discard".into()),
        ],
    );
    wire(
        &mut tcp,
        "HTTP/1.1 205 Reset Content\r\nContent-Length: 0\r\n\r\n",
    );
    let (id, second) = accept(listener_id);
    assert_eq!(first, second);
    reply(&id, "ok");
    wire(
        &mut tcp,
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 2\r\n\r\nok",
    );
    call("http:stop", &[Arg::Int(listener_id)]);
}

#[test]
fn response_after_stop_does_not_rejoin() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (listener_id, mut tcp) = listener();
    tcp.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
    let (id, _) = accept(listener_id);
    call("http:stop", &[Arg::Int(listener_id)]);
    reply(&id, "ok");
    wire(&mut tcp, "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
    assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
    assert!(
        serve("http:accept", &[Arg::Int(listener_id)])
            .unwrap()
            .is_err()
    );
}

#[test]
fn streaming_finish_then_oneshot() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (listener_id, mut tcp) = listener();
    tcp.write_all(b"GET / HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\nConnection: close\r\n\r\n")
        .unwrap();
    let (id, first) = accept(listener_id);
    let Reply::Int(writer) = call("http:respond_open", &[Arg::Str(id), Arg::Int(200)]) else {
        panic!()
    };
    call(
        "http:respond_chunk",
        &[Arg::Int(writer), Arg::Str("hi".into())],
    );
    call("http:respond_finish", &[Arg::Int(writer), Arg::Bool(true)]);
    wire(
        &mut tcp,
        "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n2\r\nhi\r\n0\r\n\r\n",
    );
    let (id, second) = accept(listener_id);
    assert_eq!(first, second);
    reply(&id, "ok");
    wire(
        &mut tcp,
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 2\r\n\r\nok",
    );
    call("http:stop", &[Arg::Int(listener_id)]);
}

#[test]
fn framing_limits_include_complete_oversized_sections() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    // Feed already-buffered bytes just as the parser does after a pipelined request.
    // The terminator must not bypass the limit merely because it is present already.
    let (listener_id, tcp) = listener();
    let (server, _) = match super::with_handles(|map| match map.get(&listener_id).unwrap() {
        super::Handle::Listener { listener, .. } => listener.try_clone().unwrap(),
        _ => panic!(),
    })
    .accept()
    {
        Ok(pair) => pair,
        Err(err) => panic!("{err}"),
    };
    let mut stream = super::IoStream::Plain(server);
    let mut header = b"GET / HTTP/1.1\r\nX: ".to_vec();
    header.extend(std::iter::repeat_n(b'a', 65536));
    header.extend_from_slice(b"\r\n\r\n");
    assert!(
        super::read_http_message_pending(&mut stream, 1048576, false, true, &mut header).is_err()
    );

    let mut trailer = b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX: ".to_vec();
    trailer.extend(std::iter::repeat_n(b'a', 65536));
    trailer.extend_from_slice(b"\r\n\r\n");
    assert!(
        super::read_http_message_pending(&mut stream, 1048576, false, true, &mut trailer).is_err()
    );
    drop(tcp);
    call("http:stop", &[Arg::Int(listener_id)]);
}

#[test]
fn invalid_status_and_failed_oneshot_close_transport() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    for status in [-1, 99, 600, 1000] {
        let (listener_id, mut tcp) = listener();
        tcp.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
        let (id, _) = accept(listener_id);
        assert!(
            serve("http:respond", &[Arg::Str(id.clone()), Arg::Int(status)])
                .unwrap()
                .is_err()
        );
        assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
        assert!(
            serve("http:respond", &[Arg::Str(id), Arg::Int(200)])
                .unwrap()
                .is_err()
        );
        call("http:stop", &[Arg::Int(listener_id)]);
    }
    let (listener_id, mut tcp) = listener();
    tcp.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
    let (id, _) = accept(listener_id);
    super::with_requests(|map| match &map.get(&id).unwrap().connection.stream {
        super::IoStream::Plain(tcp) => tcp.shutdown(std::net::Shutdown::Write).unwrap(),
        _ => panic!(),
    });
    assert!(
        serve("http:respond", &[Arg::Str(id.clone()), Arg::Int(200)])
            .unwrap()
            .is_err()
    );
    assert!(
        serve("http:respond", &[Arg::Str(id), Arg::Int(200)])
            .unwrap()
            .is_err()
    );
    super::with_handles(|map| match map.get(&listener_id).unwrap() {
        super::Handle::Listener { idle, .. } => assert!(idle.is_empty()),
        _ => panic!(),
    });
    assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
    call("http:stop", &[Arg::Int(listener_id)]);
}

#[test]
fn closing_response_preserves_other_connection_tokens() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (listener_id, mut tcp) = listener();
    tcp.write_all(b"GET / HTTP/1.1\r\nConnection: close\r\n\r\n")
        .unwrap();
    let (id, _) = accept(listener_id);
    call(
        "http:respond",
        &[
            Arg::Str(id),
            Arg::Int(200),
            Arg::Map(vec![
                ("Connection".into(), Arg::Str("Example, KEEP-ALIVE".into())),
                ("connection".into(), Arg::Str("keep-alive, Other".into())),
            ]),
            Arg::Str("ok".into()),
        ],
    );
    wire(
        &mut tcp,
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 2\r\nConnection: Example\r\nconnection: Other\r\n\r\nok",
    );
    assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
    call("http:stop", &[Arg::Int(listener_id)]);
}

#[test]
fn chunk_extensions_must_be_well_formed_before_reuse() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    for extension in [
        ";",
        ";=x",
        ";x=",
        ";x=\"unterminated",
        ";x=bad value",
        ";x=\"bad\u{1}\"",
    ] {
        let (listener, mut tcp) = listener();
        write!(tcp, "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1{extension}\r\nx\r\n0\r\n\r\nGET / HTTP/1.1\r\n\r\n").unwrap();
        assert!(
            serve("http:accept", &[Arg::Int(listener)])
                .unwrap()
                .is_err()
        );
        assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
        call("http:stop", &[Arg::Int(listener)]);
    }
    let (listener, mut tcp) = listener();
    tcp.write_all(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1;name=\"a\\\"b\";flag\r\nx\r\n0\r\n\r\nGET / HTTP/1.1\r\nConnection: close\r\n\r\n").unwrap();
    let (id, connection) = accept(listener);
    reply(&id, "one");
    wire(&mut tcp, "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\none");
    let (id, next_connection) = accept(listener);
    assert_eq!(connection, next_connection);
    reply(&id, "two");
    wire(
        &mut tcp,
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 3\r\n\r\ntwo",
    );
    call("http:stop", &[Arg::Int(listener)]);
}

#[test]
fn server_rejects_mixed_line_endings_before_reuse() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    for request in [
        "GET / HTTP/1.1\nX: y\r\n\r\nGET /next HTTP/1.1\r\n\r\n",
        "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX: y\nZ: z\r\n\r\nGET /next HTTP/1.1\r\n\r\n",
    ] {
        let (listener_id, mut tcp) = listener();
        tcp.write_all(request.as_bytes()).unwrap();
        assert!(
            serve("http:accept", &[Arg::Int(listener_id)])
                .unwrap()
                .is_err()
        );
        assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
        call("http:stop", &[Arg::Int(listener_id)]);
    }
}

#[test]
fn idle_pool_is_bounded_and_evicts_oldest() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (listener_id, first) = listener();
    let Reply::Int(port) = call("http:port", &[Arg::Int(listener_id)]) else {
        panic!()
    };
    let mut clients = vec![first];
    let mut requests = Vec::new();
    for index in 0..=super::MAX_IDLE_CONNECTIONS {
        if index != 0 {
            let tcp = TcpStream::connect(("127.0.0.1", port as u16)).unwrap();
            tcp.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            clients.push(tcp);
        }
        clients[index].write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
        requests.push(accept(listener_id).0);
    }
    for id in requests {
        reply(&id, "x");
    }
    for tcp in &mut clients {
        wire(tcp, "HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nx");
    }
    assert_eq!(clients[0].read(&mut [0; 1]).unwrap(), 0);
    super::with_handles(|map| match map.get(&listener_id).unwrap() {
        super::Handle::Listener { idle, .. } => assert_eq!(idle.len(), super::MAX_IDLE_CONNECTIONS),
        _ => panic!(),
    });
    // The newest retained transport still accepts another pipelined request.
    clients
        .last_mut()
        .unwrap()
        .write_all(b"GET /again HTTP/1.1\r\nConnection: close\r\n\r\n")
        .unwrap();
    // Earlier idle peers would block this sequential intake, so release them first.
    for tcp in &clients[1..clients.len() - 1] {
        tcp.shutdown(std::net::Shutdown::Both).unwrap();
    }
    let (id, _) = accept(listener_id);
    reply(&id, "y");
    wire(
        clients.last_mut().unwrap(),
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 1\r\n\r\ny",
    );
    call("http:stop", &[Arg::Int(listener_id)]);
}

#[test]
fn streaming_nonreusable_response_advertises_close() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    for request in [
        "GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n",
        "GET / HTTP/1.1\r\nConnection: close\r\n\r\n",
    ] {
        let (listener_id, mut tcp) = listener();
        tcp.write_all(request.as_bytes()).unwrap();
        let (id, _) = accept(listener_id);
        let Reply::Int(writer) = call("http:respond_open", &[Arg::Str(id), Arg::Int(200)]) else {
            panic!()
        };
        call("http:respond_finish", &[Arg::Int(writer), Arg::Bool(true)]);
        if request.contains("1.0") {
            wire(&mut tcp, "HTTP/1.0 200 OK\r\nConnection: close\r\n\r\n");
        } else {
            wire(
                &mut tcp,
                "HTTP/1.1 200 OK\r\nConnection: close\r\ntransfer-encoding: chunked\r\n\r\n0\r\n\r\n",
            );
        }
        assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
        call("http:stop", &[Arg::Int(listener_id)]);
    }
}
