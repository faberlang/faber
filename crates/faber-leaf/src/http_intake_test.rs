use super::*;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::mpsc;
use std::thread;

fn call(route: &str, args: &[Arg]) -> Reply {
    serve(route, args).unwrap().unwrap()
}
fn listen() -> (i64, u16) {
    let Reply::Int(id) = call("http:listen", &[Arg::Int(0)]) else {
        panic!()
    };
    let Reply::Int(port) = call("http:port", &[Arg::Int(id)]) else {
        panic!()
    };
    (id, port as u16)
}
fn connect(port: u16) -> TcpStream {
    let tcp = TcpStream::connect(("127.0.0.1", port)).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    tcp.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
    tcp
}
fn accepted(id: i64) -> (String, i64, String) {
    let Reply::Map(fields) = call("http:accept", &[Arg::Int(id)]) else {
        panic!()
    };
    let string = |key| {
        fields
            .iter()
            .find_map(|(k, v)| match v {
                Reply::Str(s) if k == key => Some(s.clone()),
                _ => None,
            })
            .unwrap()
    };
    let conn = fields
        .iter()
        .find_map(|(k, v)| match v {
            Reply::Int(n) if k == "connection" => Some(*n),
            _ => None,
        })
        .unwrap();
    (string("id"), conn, string("path"))
}
fn respond(id: &str, body: &str) {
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
fn response(tcp: &mut TcpStream, body: &str) {
    let expected = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut bytes = vec![0; expected.len()];
    tcp.read_exact(&mut bytes).unwrap();
    assert_eq!(bytes, expected.as_bytes());
}
fn async_accept(
    id: i64,
) -> (
    thread::JoinHandle<()>,
    mpsc::Receiver<(String, i64, String)>,
) {
    let (tx, rx) = mpsc::channel();
    (
        thread::spawn(move || {
            let _ = tx.send(accepted(id));
        }),
        rx,
    )
}

#[test]
fn independent_progress_and_pipeline() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, port) = listen();
    let mut a = connect(port);
    a.write_all(b"GET /a0 HTTP/1.1\r\n\r\n").unwrap();
    let (a0, aid, _) = accepted(id);
    respond(&a0, "0");
    response(&mut a, "0");
    // A has a partial head; B is another reused connection with no bytes.
    a.write_all(b"POST /a1 HTTP/1.1\r\nContent-Len").unwrap();
    let mut b = connect(port);
    b.write_all(b"GET /b0 HTTP/1.1\r\n\r\n").unwrap();
    let (b0, bid, _) = accepted(id);
    respond(&b0, "0");
    response(&mut b, "0");
    let mut c = connect(port);
    c.write_all(b"GET /c HTTP/1.1\r\n\r\n").unwrap();
    let (c1, _, path) = accepted(id);
    assert_eq!(path, "/c");
    b.write_all(b"GET /b1 HTTP/1.1\r\n\r\nGET /b2 HTTP/1.1\r\n\r\n")
        .unwrap();
    let (b1, bconn, path) = accepted(id);
    assert_eq!((bconn, path.as_str()), (bid, "/b1"));
    a.write_all(b"gth: 5\r\n\r\nhello").unwrap();
    let (a1, aconn, path) = accepted(id);
    assert_eq!((aconn, path.as_str()), (aid, "/a1"));
    respond(&a1, "a");
    response(&mut a, "a");
    respond(&c1, "c");
    response(&mut c, "c");
    // The pipeline cannot dispatch while b1 remains outstanding.
    let (join, rx) = async_accept(id);
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
    respond(&b1, "b");
    response(&mut b, "b");
    let (b2, bconn2, path) = rx.recv_timeout(Duration::from_secs(2)).unwrap();
    join.join().unwrap();
    assert_eq!((bconn2, path.as_str()), (bid, "/b2"));
    assert_ne!(b1, b2);
    assert!(
        serve("http:respond", &[Arg::Str(b1), Arg::Int(200)])
            .unwrap()
            .is_err()
    );
    respond(&b2, "2");
    response(&mut b, "2");
    a.write_all(b"GET /after-idle HTTP/1.1\r\n\r\n").unwrap();
    let (a2, conn, path) = accepted(id);
    assert_eq!((conn, path.as_str()), (aid, "/after-idle"));
    respond(&a2, "a");
    response(&mut a, "a");
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();
    ready_precedes_fresh_error();
    busy_reuse_does_not_starve_fresh();
    bounded_body_reads();
    framing_and_streaming();
}

// A perpetually ready reused connection must not monopolize the scheduler.
fn busy_reuse_does_not_starve_fresh() {
    let (id, port) = listen();
    let mut busy = connect(port);
    busy.write_all(b"GET /init HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, _) = accepted(id);
    respond(&req, "x");
    response(&mut busy, "x");
    for _ in 0..8 {
        busy.write_all(b"GET /busy HTTP/1.1\r\n\r\n").unwrap();
    }
    let mut fresh = connect(port);
    fresh.write_all(b"GET /fresh HTTP/1.1\r\n\r\n").unwrap();
    let mut found = false;
    for _ in 0..4 {
        let (req, _, path) = accepted(id);
        respond(&req, "x");
        if path == "/fresh" {
            response(&mut fresh, "x");
            found = true;
            break;
        }
        assert_eq!(path, "/busy");
        response(&mut busy, "x");
    }
    assert!(found, "ready reused traffic starved fresh intake");
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();
}

// A malformed fresh peer must not overtake an earlier parsed request.
fn ready_precedes_fresh_error() {
    let (id, port) = listen();
    let mut good = connect(port);
    let mut bad = connect(port);
    good.write_all(b"GET /good HTTP/1.1\r\n").unwrap();
    bad.write_all(b"POST /bad HTTP/1.1\r\n").unwrap();
    let count = with_handles(|map| match map.get(&id).unwrap() {
        Handle::Listener { intake_count, .. } => intake_count.clone(),
        _ => panic!(),
    });
    let (join, rx) = async_accept(id);
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while count.load(Ordering::Relaxed) != 2 {
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
    // Park the scheduler at the registry between retries before completing both.
    with_handles(|_| {
        thread::sleep(Duration::from_millis(30));
        good.write_all(b"\r\n").unwrap();
        bad.write_all(b"Content-Length: nope\r\n\r\n").unwrap();
    });
    let (req, _, path) = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    join.join().unwrap();
    assert_eq!(path, "/good");
    assert!(serve("http:accept", &[Arg::Int(id)]).unwrap().is_err());
    respond(&req, "ok");
    response(&mut good, "ok");
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();
}

fn test_interrupted_reads() {
    struct Interrupted<R> {
        inner: R,
        interrupt: bool,
    }
    impl<R: Read> Read for Interrupted<R> {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            self.interrupt = !self.interrupt;
            if self.interrupt {
                Err(std::io::ErrorKind::Interrupted.into())
            } else {
                self.inner.read(out)
            }
        }
    }
    let mut source = Interrupted {
        inner: &b"POST / HTTP/1.1\r\nContent-Length: 4\r\n\r\ndata"[..],
        interrupt: false,
    };
    let mut replay = intake::Replay {
        bytes: Vec::new(),
        offset: 0,
        stream: &mut source,
        blocked: false,
    };
    let Ok(parsed) = read_http_message_pending(&mut replay, 64, false, true, &mut Vec::new())
    else {
        panic!("interrupted reads must be retried");
    };
    assert_eq!(parsed.body, b"data");
    assert!(!replay.blocked);
}

fn bounded_body_reads() {
    test_interrupted_reads();
    struct LimitedRead(bool);
    impl Read for LimitedRead {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            assert!(
                out.len() <= 16 * 1024,
                "declared length must not dictate read size"
            );
            if !self.0 {
                self.0 = true;
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            Err(std::io::ErrorKind::WouldBlock.into())
        }
    }
    let result = read_length_body(
        &mut LimitedRead(false),
        Vec::new(),
        Some(1_000_000),
        1_000_000,
        "http:accept",
    );
    assert!(result.is_err());

    let (id, port) = listen();
    let mut stalled = connect(port);
    stalled
        .write_all(b"POST /large HTTP/1.1\r\nContent-Length: 1000000\r\n\r\nx")
        .unwrap();
    let count = with_handles(|map| match map.get(&id).unwrap() {
        Handle::Listener { intake_count, .. } => intake_count.clone(),
        _ => panic!(),
    });
    let (join, rx) = async_accept(id);
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while count.load(Ordering::Relaxed) == 0 {
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
    let mut peer = connect(port);
    peer.write_all(b"GET /peer HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, path) = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    join.join().unwrap();
    assert_eq!(path, "/peer");
    respond(&req, "x");
    response(&mut peer, "x");
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();
}

fn framing_and_streaming() {
    let (id, port) = listen();
    let mut a = connect(port);
    let mut b = connect(port);
    a.write_all(b"POST /chunk HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nab")
        .unwrap();
    let count = with_handles(|map| match map.get(&id).unwrap() {
        Handle::Listener { intake_count, .. } => intake_count.clone(),
        _ => panic!(),
    });
    let (join, rx) = async_accept(id);
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while count.load(Ordering::Relaxed) == 0 {
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
    b.write_all(b"GET /other HTTP/1.1\r\n\r\n").unwrap();
    let (other, _, _) = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    join.join().unwrap();
    a.write_all(b"c\r\n0\r\n\r\n").unwrap();
    let Reply::Map(fields) = call("http:accept", &[Arg::Int(id)]) else {
        panic!()
    };
    let req = fields
        .iter()
        .find_map(|(k, v)| match v {
            Reply::Str(s) if k == "id" => Some(s.clone()),
            _ => None,
        })
        .unwrap();
    assert!(
        fields
            .iter()
            .any(|(k, v)| k == "body" && matches!(v, Reply::Str(s) if s == "abc"))
    );
    let Reply::Int(writer) = call(
        "http:respond_open",
        &[Arg::Str(req), Arg::Int(200), Arg::List(vec![])],
    ) else {
        panic!()
    };
    respond(&other, "o");
    response(&mut b, "o");
    call(
        "http:respond_chunk",
        &[Arg::Int(writer), Arg::Str("x".into())],
    );
    call("http:respond_finish", &[Arg::Int(writer), Arg::Bool(true)]);
    let expected = b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n1\r\nx\r\n0\r\n\r\n";
    let mut wire = vec![0; expected.len()];
    a.read_exact(&mut wire).unwrap();
    assert_eq!(&wire, expected);
    a.write_all(b"GET /again HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, path) = accepted(id);
    assert_eq!(path, "/again");
    respond(&req, "z");
    response(&mut a, "z");
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();

    let (id, port) = listen();
    let mut fixed = connect(port);
    let mut peer = connect(port);
    fixed
        .write_all(b"POST /fixed HTTP/1.1\r\nContent-Length: 5\r\n\r\nhe")
        .unwrap();
    let count = with_handles(|map| match map.get(&id).unwrap() {
        Handle::Listener { intake_count, .. } => intake_count.clone(),
        _ => panic!(),
    });
    let (join, rx) = async_accept(id);
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while count.load(Ordering::Relaxed) == 0 {
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
    peer.write_all(b"GET /peer HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, _) = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    join.join().unwrap();
    respond(&req, "p");
    response(&mut peer, "p");
    fixed.write_all(b"llo").unwrap();
    let Reply::Map(fields) = call("http:accept", &[Arg::Int(id)]) else {
        panic!()
    };
    assert!(
        fields
            .iter()
            .any(|(k, v)| k == "body" && matches!(v, Reply::Str(s) if s == "hello"))
    );
    let req = fields
        .into_iter()
        .find_map(|(k, v)| match v {
            Reply::Str(s) if k == "id" => Some(s),
            _ => None,
        })
        .unwrap();
    respond(&req, "f");
    response(&mut fixed, "f");
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();
    for wire in [
        &b"POST / HTTP/1.1\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n"[..],
        &b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1;=bad\r\nx\r\n0\r\n\r\n"[..],
        &b"GET / HTTP/1.1\nX: y\r\n\r\n"[..],
    ] {
        let (id, port) = listen();
        let mut tcp = connect(port);
        tcp.write_all(wire).unwrap();
        assert!(serve("http:accept", &[Arg::Int(id)]).unwrap().is_err());
        call("http:stop", &[Arg::Int(id)]);
    }
    reset_handles();
    let (id, port) = listen();
    let mut reused = connect(port);
    reused.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, _) = accepted(id);
    respond(&req, "x");
    response(&mut reused, "x");
    reused
        .write_all(b"POST / HTTP/1.1\r\nContent-Length: x\r\n\r\n")
        .unwrap();
    let mut fresh = connect(port);
    fresh.write_all(b"GET /good HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, path) = accepted(id);
    assert_eq!(path, "/good");
    respond(&req, "x");
    response(&mut fresh, "x");
    assert_eq!(reused.read(&mut [0; 1]).unwrap(), 0);
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();
    // Failed one-shot writes consume the slot and cannot return a transport to idle.
    let (id, port) = listen();
    let mut tcp = connect(port);
    tcp.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, _) = accepted(id);
    with_requests(|map| match &map.get(&req).unwrap().connection.stream {
        IoStream::Plain(tcp) => tcp.shutdown(Shutdown::Write).unwrap(),
        _ => panic!(),
    });
    assert!(
        serve("http:respond", &[Arg::Str(req.clone()), Arg::Int(200)])
            .unwrap()
            .is_err()
    );
    assert!(
        serve("http:respond", &[Arg::Str(req), Arg::Int(200)])
            .unwrap()
            .is_err()
    );
    assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();
    // A later fresh framing failure must not discard an earlier ready request.
    let (id, port) = listen();
    let mut idle = connect(port);
    idle.write_all(b"GET /init HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, _) = accepted(id);
    respond(&req, "x");
    response(&mut idle, "x");
    let mut bad = connect(port);
    bad.write_all(b"POST /bad HTTP/1.1\r\nContent-Length: ")
        .unwrap();
    let count = with_handles(|map| match map.get(&id).unwrap() {
        Handle::Listener { intake_count, .. } => intake_count.clone(),
        _ => panic!(),
    });
    let (tx, rx) = mpsc::channel();
    let join = thread::spawn(move || {
        tx.send(serve("http:accept", &[Arg::Int(id)]).unwrap())
            .unwrap()
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while count.load(Ordering::Relaxed) == 0 {
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
    idle.write_all(b"GET /ready HTTP/1.1\r\n\r\n").unwrap();
    bad.write_all(b"bad\r\n\r\n").unwrap();
    let result = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    join.join().unwrap();
    // Depending on arrival timing, ready work can dispatch before the error.
    let req = match result {
        Err(_) => accepted(id).0,
        Ok(Reply::Map(fields)) => fields
            .into_iter()
            .find_map(|(k, v)| match v {
                Reply::Str(s) if k == "id" => Some(s),
                _ => None,
            })
            .unwrap(),
        _ => panic!(),
    };
    respond(&req, "r");
    response(&mut idle, "r");
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();
    for prefix in [
        &b"GET / HTTP/1.1\r\nX: "[..],
        &b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX: "[..],
    ] {
        let (id, port) = listen();
        let mut tcp = connect(port);
        let mut bytes = prefix.to_vec();
        bytes.extend(std::iter::repeat_n(b'a', 65536));
        bytes.extend_from_slice(b"\r\n\r\n");
        tcp.write_all(&bytes).unwrap();
        assert!(serve("http:accept", &[Arg::Int(id)]).unwrap().is_err());
        call("http:stop", &[Arg::Int(id)]);
    }
    reset_handles();
    // Existing HTTP/1.0 keep-alive and bodyless response boundaries remain intact.
    let (id, port) = listen();
    let mut tcp = connect(port);
    tcp.write_all(b"HEAD / HTTP/1.0\r\nConnection: keep-alive\r\n\r\nGET /next HTTP/1.0\r\nConnection: close\r\n\r\n").unwrap();
    let (req, conn, _) = accepted(id);
    respond(&req, "hello");
    let expected = b"HTTP/1.0 200 OK\r\nConnection: keep-alive\r\nContent-Length: 5\r\n\r\n";
    let mut wire = vec![0; expected.len()];
    tcp.read_exact(&mut wire).unwrap();
    assert_eq!(&wire, expected);
    let (req, conn2, path) = accepted(id);
    assert_eq!((conn2, path.as_str()), (conn, "/next"));
    respond(&req, "x");
    let expected = b"HTTP/1.0 200 OK\r\nConnection: close\r\nContent-Length: 1\r\n\r\nx";
    let mut wire = vec![0; expected.len()];
    tcp.read_exact(&mut wire).unwrap();
    assert_eq!(&wire, expected);
    assert_eq!(tcp.read(&mut [0; 1]).unwrap(), 0);
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();
    upgrade_and_failed_writer();
}

fn upgrade_and_failed_writer() {
    let (id, port) = listen();
    let mut tcp = connect(port);
    tcp.write_all(b"GET /ws HTTP/1.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n").unwrap();
    let (req, _, _) = accepted(id);
    let Reply::Int(ws) = crate::websocket::serve("websocket:accept", &[Arg::Str(req)])
        .unwrap()
        .unwrap()
    else {
        panic!()
    };
    let expected = b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n";
    let mut data = vec![0; expected.len()];
    tcp.read_exact(&mut data).unwrap();
    assert_eq!(&data, expected);
    call("http:stop", &[Arg::Int(id)]);
    crate::websocket::serve("websocket:send", &[Arg::Int(ws), Arg::Str("ok".into())])
        .unwrap()
        .unwrap();
    let mut frame = [0; 4];
    tcp.read_exact(&mut frame).unwrap();
    assert_eq!(frame, [0x81, 2, b'o', b'k']);
    crate::websocket::serve("websocket:close", &[Arg::Int(ws)])
        .unwrap()
        .unwrap();
    crate::websocket::reset_handles();

    let (id, port) = listen();
    let mut tcp = connect(port);
    tcp.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, _) = accepted(id);
    let Reply::Int(writer) = call("http:respond_open", &[Arg::Str(req), Arg::Int(200)]) else {
        panic!()
    };
    with_handles(|map| match map.get_mut(&writer).unwrap() {
        Handle::Writer { connection } => match &connection.stream {
            IoStream::Plain(tcp) => tcp.shutdown(Shutdown::Write).unwrap(),
            _ => panic!(),
        },
        _ => panic!(),
    });
    assert!(
        serve("http:respond_finish", &[Arg::Int(writer), Arg::Bool(true)])
            .unwrap()
            .is_err()
    );
    call("http:stop", &[Arg::Int(id)]);
    reset_handles();
}

#[test]
fn bounded_admission_and_lifecycle() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, port) = listen();
    let count = with_handles(|map| match map.get(&id).unwrap() {
        Handle::Listener { intake_count, .. } => intake_count.clone(),
        _ => panic!(),
    });
    let mut stalled: Vec<_> = (0..intake::MAX_INTAKE_CONNECTIONS)
        .map(|_| {
            let mut c = connect(port);
            c.write_all(b"GET /partial").unwrap();
            c
        })
        .collect();
    let (join, rx) = async_accept(id);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while count.load(Ordering::Relaxed) != intake::MAX_INTAKE_CONNECTIONS {
        assert!(std::time::Instant::now() < deadline, "intake never filled");
        thread::sleep(Duration::from_millis(5));
    }
    let mut backlog = connect(port);
    backlog.write_all(b"GET /backlog HTTP/1.1\r\n\r\n").unwrap();
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
    assert_eq!(
        count.load(Ordering::Relaxed),
        intake::MAX_INTAKE_CONNECTIONS
    );
    stalled[0].write_all(b" HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, path) = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    join.join().unwrap();
    assert_eq!(path, "/partial");
    let (backlog_req, _, path) = accepted(id);
    assert_eq!(path, "/backlog");
    // Dispatched work survives stop; all other tracked sockets are reclaimed.
    call("http:stop", &[Arg::Int(id)]);
    respond(&req, "x");
    response(&mut stalled[0], "x");
    respond(&backlog_req, "y");
    response(&mut backlog, "y");
    assert_eq!(stalled[1].read(&mut [0; 1]).unwrap(), 0);
    assert!(serve("http:accept", &[Arg::Int(id)]).unwrap().is_err());
    reset_handles();

    // Fill the idle pool and the remaining intake capacity, then admit fresh work
    // by evicting the oldest idle socket instead of starving the listen backlog.
    let (id, port) = listen();
    let mut idle = Vec::new();
    for _ in 0..MAX_IDLE_CONNECTIONS {
        let mut c = connect(port);
        c.write_all(b"GET /idle HTTP/1.1\r\n\r\n").unwrap();
        let (req, _, _) = accepted(id);
        respond(&req, "i");
        response(&mut c, "i");
        idle.push(c);
    }
    // A 65th successful response must evict the oldest of the 64 idle peers.
    let mut newest = connect(port);
    newest.write_all(b"GET /newest HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, _) = accepted(id);
    respond(&req, "i");
    response(&mut newest, "i");
    assert_eq!(idle[0].read(&mut [0; 1]).unwrap(), 0);
    idle.remove(0);
    idle.push(newest);
    let active = intake::MAX_INTAKE_CONNECTIONS - MAX_IDLE_CONNECTIONS;
    let mut partial = Vec::new();
    for _ in 0..active {
        let mut c = connect(port);
        c.write_all(b"GET /wait").unwrap();
        partial.push(c);
    }
    let (join, rx) = async_accept(id);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let (idle_len, in_count) = with_handles(|map| match map.get(&id).unwrap() {
            Handle::Listener {
                idle, intake_count, ..
            } => (idle.len(), intake_count.load(Ordering::Relaxed)),
            _ => panic!(),
        });
        if idle_len + in_count == intake::MAX_INTAKE_CONNECTIONS {
            break;
        }
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
    let mut fresh = connect(port);
    fresh.write_all(b"GET /fresh HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, path) = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    join.join().unwrap();
    assert_eq!(path, "/fresh");
    assert_eq!(idle[0].read(&mut [0; 1]).unwrap(), 0);
    respond(&req, "f");
    response(&mut fresh, "f");
    reset_handles();
    assert_eq!(partial[0].read(&mut [0; 1]).unwrap(), 0);
    assert!(serve("http:accept", &[Arg::Int(id)]).unwrap().is_err());
    ready_and_reset();
    tls_intake();
}

fn ready_and_reset() {
    let (id, port) = listen();
    let mut a = connect(port);
    let mut b = connect(port);
    for tcp in [&mut a, &mut b] {
        tcp.write_all(b"GET /init HTTP/1.1\r\n\r\n").unwrap();
        let (req, _, _) = accepted(id);
        respond(&req, "x");
        response(tcp, "x");
    }
    a.write_all(b"GET /ready-a HTTP/1.1\r\n\r\n").unwrap();
    b.write_all(b"GET /ready-b HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, path) = accepted(id);
    assert_eq!(path, "/ready-a");
    let queued = with_handles(|map| match map.get(&id).unwrap() {
        Handle::Listener { intake_count, .. } => intake_count.load(Ordering::Relaxed),
        _ => panic!(),
    });
    assert_eq!(queued, 1);
    call("http:stop", &[Arg::Int(id)]);
    assert_eq!(b.read(&mut [0; 1]).unwrap(), 0);
    respond(&req, "x");
    response(&mut a, "x");
    assert_eq!(a.read(&mut [0; 1]).unwrap(), 0);

    // Reset must also allow a dispatched upgrade to transfer its transport.
    let (id, port) = listen();
    let mut ws_tcp = connect(port);
    ws_tcp
        .write_all(b"GET / HTTP/1.1\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n")
        .unwrap();
    let (req, _, _) = accepted(id);
    reset_handles();
    let Reply::Int(ws) = crate::websocket::serve("websocket:accept", &[Arg::Str(req)])
        .unwrap()
        .unwrap()
    else {
        panic!()
    };
    let handshake = b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n";
    let mut wire = vec![0; handshake.len()];
    ws_tcp.read_exact(&mut wire).unwrap();
    assert_eq!(&wire, handshake);
    crate::websocket::serve("websocket:close", &[Arg::Int(ws)])
        .unwrap()
        .unwrap();
    crate::websocket::reset_handles();

    // Reset closes ready-undispatched work while leaving the dispatched request usable.
    let (id, port) = listen();
    let mut a = connect(port);
    let mut b = connect(port);
    for tcp in [&mut a, &mut b] {
        tcp.write_all(b"GET /init HTTP/1.1\r\n\r\n").unwrap();
        let (req, _, _) = accepted(id);
        respond(&req, "x");
        response(tcp, "x");
    }
    a.write_all(b"GET /a HTTP/1.1\r\n\r\n").unwrap();
    b.write_all(b"GET /b HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, _) = accepted(id);
    reset_handles();
    assert_eq!(b.read(&mut [0; 1]).unwrap(), 0);
    respond(&req, "x");
    response(&mut a, "x");
    assert_eq!(a.read(&mut [0; 1]).unwrap(), 0);

    let (id, port) = listen();
    let mut stalled = connect(port);
    stalled
        .write_all(b"POST /reset HTTP/1.1\r\nContent-Length: 4\r\n\r\nx")
        .unwrap();
    let count = with_handles(|map| match map.get(&id).unwrap() {
        Handle::Listener { intake_count, .. } => intake_count.clone(),
        _ => panic!(),
    });
    let join = thread::spawn(move || serve("http:accept", &[Arg::Int(id)]).unwrap());
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while count.load(Ordering::Relaxed) == 0 {
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
    reset_handles();
    assert!(join.join().unwrap().is_err());
    assert_eq!(stalled.read(&mut [0; 1]).unwrap(), 0);
    assert!(serve("http:accept", &[Arg::Int(id)]).unwrap().is_err());
    // Dispatched requests remain usable after reset, but cannot rejoin.
    let (old_id, old_port) = listen();
    let mut outstanding = connect(old_port);
    outstanding
        .write_all(b"GET /outstanding HTTP/1.1\r\n\r\n")
        .unwrap();
    let (req, _, _) = accepted(old_id);
    reset_handles();
    respond(&req, "r");
    response(&mut outstanding, "r");
    assert_eq!(outstanding.read(&mut [0; 1]).unwrap(), 0);
    // A new listener on the same port must not inherit the old scheduler.
    let Reply::Int(new_id) = call(
        "http:listen",
        &[Arg::Int(i64::from(port)), Arg::Str("127.0.0.1".into())],
    ) else {
        panic!()
    };
    let mut fresh = connect(port);
    fresh.write_all(b"GET /new HTTP/1.1\r\n\r\n").unwrap();
    let (req, _, path) = accepted(new_id);
    assert_eq!(path, "/new");
    respond(&req, "n");
    response(&mut fresh, "n");
    call("http:stop", &[Arg::Int(new_id)]);
    reset_handles();
}

fn tls_intake() {
    install_ring();
    let key = rcgen::KeyPair::generate().unwrap();
    let cert = rcgen::CertificateParams::new(vec!["localhost".into()])
        .unwrap()
        .self_signed(&key)
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let cert_path = dir.path().join("cert.pem");
    let key_path = dir.path().join("key.pem");
    std::fs::write(&cert_path, cert.pem()).unwrap();
    std::fs::write(&key_path, key.serialize_pem()).unwrap();
    let Reply::Int(id) = call(
        "http:listen_tls",
        &[
            Arg::Int(0),
            Arg::Str(cert_path.to_str().unwrap().into()),
            Arg::Str(key_path.to_str().unwrap().into()),
        ],
    ) else {
        panic!()
    };
    let Reply::Int(port) = call("http:port", &[Arg::Int(id)]) else {
        panic!()
    };
    let mut roots = rustls::RootCertStore::empty();
    roots.add(cert.der().clone()).unwrap();
    let config = Arc::new(
        ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let make_client = || {
        let conn =
            ClientConnection::new(config.clone(), ServerName::try_from("localhost").unwrap())
                .unwrap();
        rustls::StreamOwned::new(conn, connect(port as u16))
    };
    let mut stalled = connect(port as u16); // no TLS handshake
    let count = with_handles(|map| match map.get(&id).unwrap() {
        Handle::Listener { intake_count, .. } => intake_count.clone(),
        _ => panic!(),
    });
    let (join, rx) = async_accept(id);
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while count.load(Ordering::Relaxed) == 0 {
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
    let mut client = make_client();
    client
        .write_all(b"GET /tls1 HTTP/1.1\r\n\r\nGET /tls2 HTTP/1.1\r\n\r\n")
        .unwrap();
    let (first, conn, path) = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    join.join().unwrap();
    assert_eq!(path, "/tls1");
    respond(&first, "x");
    let mut response = vec![0; b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nx".len()];
    client.read_exact(&mut response).unwrap();
    let (second, conn2, path) = accepted(id);
    assert_eq!((conn2, path.as_str()), (conn, "/tls2"));
    respond(&second, "y");
    client.read_exact(&mut response).unwrap();
    call("http:stop", &[Arg::Int(id)]);
    assert_eq!(stalled.read(&mut [0; 1]).unwrap(), 0);
    reset_handles();
}
