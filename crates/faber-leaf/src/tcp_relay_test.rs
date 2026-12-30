use crate::tcp::{connect_with_roots, is_route, reset_handles, serve};
use crate::{Arg, LeafErrorKind, Reply};
use std::thread;

fn serve_ok(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .expect("tcp route")
        .unwrap_or_else(|err| panic!("{route} failed: {err}"))
}

fn read_to_eof(id: i64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let Reply::Bytes(chunk) = serve_ok("caelum:hauri", &[Arg::Int(id), Arg::Int(16_384)])
        else {
            panic!("expected bytes reply");
        };
        if chunk.is_empty() {
            return out;
        }
        out.extend_from_slice(&chunk);
    }
}

fn stat_i64(fields: &[(String, Reply)], key: &str) -> i64 {
    fields
        .iter()
        .find_map(|(k, v)| match v {
            Reply::Int(n) if k == key => Some(*n),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing integer field `{key}`"))
}

fn listen_tcp_loopback() -> (i64, i64) {
    let Reply::Int(listener) = serve_ok(
        "caelum:ausculta",
        &[Arg::Int(0), Arg::Str("127.0.0.1".to_owned())],
    ) else {
        panic!("expected listener id");
    };
    let Reply::Int(port) = serve_ok("caelum:portus", &[Arg::Int(listener)]) else {
        panic!("expected port");
    };
    (listener, port)
}

#[test]
fn relay_routes_are_registered_and_normalized() {
    let _guard = crate::test_support::handle_table_guard();
    for op in ["claude_scribe", "relay", "relay_start", "relay_wait"] {
        let legacy = format!("caelum:{op}");
        let canonical = format!("faber:tcp/{op}");
        assert!(is_route(&legacy), "{legacy} missing");
        assert!(crate::is_route(&canonical), "{canonical} missing");
        assert_eq!(crate::normalize_route(&canonical), legacy);
    }
}

#[test]
fn tcp_half_close_delivers_eof_and_keeps_read_side_open() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (listener, port) = listen_tcp_loopback();

    let bad_listener = serve("caelum:claude_scribe", &[Arg::Int(listener)])
        .expect("route")
        .expect_err("listener must be rejected");
    assert_eq!(bad_listener.kind(), LeafErrorKind::InvalidArgument);

    let server = thread::spawn(move || {
        let Reply::Int(peer) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
            panic!("expected accepted peer");
        };
        assert_eq!(read_to_eof(peer), b"ping");
        serve_ok(
            "caelum:funde",
            &[Arg::Int(peer), Arg::Bytes(b"pong".to_vec())],
        );
        serve_ok("caelum:claude_scribe", &[Arg::Int(peer)]);
        serve_ok("caelum:claude", &[Arg::Int(peer)]);
        serve_ok("caelum:claude", &[Arg::Int(listener)]);
    });

    let Reply::Int(client) = serve_ok(
        "caelum:necte",
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(port),
            Arg::Bool(false),
        ],
    ) else {
        panic!("expected client id");
    };
    serve_ok(
        "caelum:funde",
        &[Arg::Int(client), Arg::Bytes(b"ping".to_vec())],
    );
    serve_ok("caelum:claude_scribe", &[Arg::Int(client)]);
    // Repeat half-close while open is an idempotent no-op.
    serve_ok("caelum:claude_scribe", &[Arg::Int(client)]);

    assert_eq!(read_to_eof(client), b"pong");
    serve_ok("caelum:claude", &[Arg::Int(client)]);
    server.join().expect("server");

    let closed = serve("caelum:claude_scribe", &[Arg::Int(client)])
        .expect("route")
        .expect_err("closed handle must error");
    assert_eq!(closed.kind(), LeafErrorKind::Closed);
    reset_handles();
}

#[cfg(unix)]
#[test]
fn unix_half_close_delivers_eof_and_is_idempotent() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir
        .path()
        .join("half-close.sock")
        .to_str()
        .expect("utf8 path")
        .to_owned();
    let Reply::Int(listener) = serve_ok("caelum:ausculta_unix", &[Arg::Str(path.clone())]) else {
        panic!("expected unix listener");
    };

    let server = thread::spawn(move || {
        let Reply::Int(peer) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
            panic!("expected unix peer");
        };
        assert_eq!(read_to_eof(peer), b"hello-unix");
        serve_ok(
            "caelum:funde",
            &[Arg::Int(peer), Arg::Bytes(b"world-unix".to_vec())],
        );
        serve_ok("caelum:claude_scribe", &[Arg::Int(peer)]);
        serve_ok("caelum:claude_scribe", &[Arg::Int(peer)]);
        serve_ok("caelum:claude", &[Arg::Int(peer)]);
        serve_ok("caelum:claude", &[Arg::Int(listener)]);
    });

    let Reply::Int(client) = serve_ok("caelum:necte_unix", &[Arg::Str(path)]) else {
        panic!("expected unix client");
    };
    serve_ok(
        "caelum:funde",
        &[Arg::Int(client), Arg::Bytes(b"hello-unix".to_vec())],
    );
    serve_ok("caelum:claude_scribe", &[Arg::Int(client)]);
    serve_ok("caelum:claude_scribe", &[Arg::Int(client)]);

    assert_eq!(read_to_eof(client), b"world-unix");
    serve_ok("caelum:claude", &[Arg::Int(client)]);
    server.join().expect("server");
    reset_handles();
}

#[test]
fn tls_half_close_sends_close_notify_without_dropping_read_side() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();

    let dir = tempfile::tempdir().expect("tempdir");
    let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).expect("ca params");
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    ca_params.key_usages = vec![rcgen::KeyUsagePurpose::KeyCertSign];
    let ca_key = rcgen::KeyPair::generate().expect("ca key");
    let ca = ca_params.self_signed(&ca_key).expect("ca cert");

    let server_key = rcgen::KeyPair::generate().expect("server key");
    let server_params =
        rcgen::CertificateParams::new(vec!["relay.example".to_owned()]).expect("server params");
    let server_cert = server_params
        .signed_by(&server_key, &ca, &ca_key)
        .expect("server cert");

    let cert_path = dir.path().join("server.pem");
    let key_path = dir.path().join("server.key");
    std::fs::write(&cert_path, server_cert.pem()).expect("write cert");
    std::fs::write(&key_path, server_key.serialize_pem()).expect("write key");

    let mut roots = rustls::RootCertStore::empty();
    roots.add(ca.der().clone()).expect("add ca root");

    let Reply::Int(listener) = serve_ok(
        "caelum:ausculta",
        &[
            Arg::Int(0),
            Arg::Str(cert_path.to_str().expect("utf8 cert path").to_owned()),
            Arg::Str(key_path.to_str().expect("utf8 key path").to_owned()),
            Arg::Str("127.0.0.1".to_owned()),
        ],
    ) else {
        panic!("expected tls listener");
    };
    let Reply::Int(port) = serve_ok("caelum:portus", &[Arg::Int(listener)]) else {
        panic!("expected port");
    };

    let (writes_rejected_tx, writes_rejected_rx) = std::sync::mpsc::channel();
    let (client_drained_tx, client_drained_rx) = std::sync::mpsc::channel();
    let wait_limit = std::time::Duration::from_secs(5);

    let server = thread::spawn(move || {
        let Reply::Int(peer) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
            panic!("expected tls peer");
        };
        assert_eq!(read_to_eof(peer), b"tls-req");
        writes_rejected_rx
            .recv_timeout(wait_limit)
            .expect("client must reject post-shutdown writes while peer stays open");
        serve_ok(
            "caelum:funde",
            &[Arg::Int(peer), Arg::Bytes(b"tls-res".to_vec())],
        );
        serve_ok("caelum:claude_scribe", &[Arg::Int(peer)]);
        for route in ["caelum:funde", "caelum:fundet"] {
            let err = serve(route, &[Arg::Int(peer), Arg::Bytes(b"late-srv".to_vec())])
                .expect("write route")
                .expect_err("server write after TLS shutdown_write must fail");
            assert_eq!(err.kind(), LeafErrorKind::Closed);
            assert_eq!(err.route(), "caelum:funde");
        }
        client_drained_rx
            .recv_timeout(wait_limit)
            .expect("client must drain response before server closes");
        serve_ok("caelum:claude", &[Arg::Int(peer)]);
        serve_ok("caelum:claude", &[Arg::Int(listener)]);
    });

    let Reply::Int(client) = connect_with_roots(
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(port),
            Arg::Bool(true),
            Arg::Str("relay.example".to_owned()),
        ],
        || roots.clone(),
    )
    .expect("tls connect") else {
        panic!("expected tls client");
    };
    serve_ok(
        "caelum:funde",
        &[Arg::Int(client), Arg::Bytes(b"tls-req".to_vec())],
    );
    serve_ok("caelum:claude_scribe", &[Arg::Int(client)]);
    // Repeat half-close is idempotent and must not disturb the read side.
    serve_ok("caelum:claude_scribe", &[Arg::Int(client)]);
    for route in ["caelum:funde", "caelum:fundet"] {
        let err = serve(route, &[Arg::Int(client), Arg::Bytes(b"late-cli".to_vec())])
            .expect("write route")
            .expect_err("client write after TLS shutdown_write must fail");
        assert_eq!(err.kind(), LeafErrorKind::Closed);
        assert_eq!(err.route(), "caelum:funde");
    }
    writes_rejected_tx
        .send(())
        .expect("notify peer that writes were rejected");
    assert_eq!(read_to_eof(client), b"tls-res");
    client_drained_tx
        .send(())
        .expect("notify peer that response drained");
    serve_ok("caelum:claude", &[Arg::Int(client)]);
    server.join().expect("server");
    reset_handles();
}

struct TlsTestFixture {
    _dir: tempfile::TempDir,
    listener: i64,
    port: i64,
    roots: rustls::RootCertStore,
}

fn tls_test_fixture(server_name: &str) -> TlsTestFixture {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).expect("ca params");
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    ca_params.key_usages = vec![rcgen::KeyUsagePurpose::KeyCertSign];
    let ca_key = rcgen::KeyPair::generate().expect("ca key");
    let ca = ca_params.self_signed(&ca_key).expect("ca cert");

    let server_key = rcgen::KeyPair::generate().expect("server key");
    let server_params =
        rcgen::CertificateParams::new(vec![server_name.to_owned()]).expect("server params");
    let server_cert = server_params
        .signed_by(&server_key, &ca, &ca_key)
        .expect("server cert");

    let cert_path = dir.path().join("server.pem");
    let key_path = dir.path().join("server.key");
    std::fs::write(&cert_path, server_cert.pem()).expect("write cert");
    std::fs::write(&key_path, server_key.serialize_pem()).expect("write key");

    let mut roots = rustls::RootCertStore::empty();
    roots.add(ca.der().clone()).expect("add ca root");

    let Reply::Int(listener) = serve_ok(
        "caelum:ausculta",
        &[
            Arg::Int(0),
            Arg::Str(cert_path.to_str().expect("utf8 cert path").to_owned()),
            Arg::Str(key_path.to_str().expect("utf8 key path").to_owned()),
            Arg::Str("127.0.0.1".to_owned()),
        ],
    ) else {
        panic!("expected tls listener");
    };
    let Reply::Int(port) = serve_ok("caelum:portus", &[Arg::Int(listener)]) else {
        panic!("expected port");
    };
    TlsTestFixture {
        _dir: dir,
        listener,
        port,
        roots,
    }
}

fn set_tls_timeout(id: i64, timeout: std::time::Duration) {
    super::super::with_handles(|map| match map.get(&id) {
        Some(super::super::Handle::TlsClient(stream)) => {
            stream
                .sock
                .set_read_timeout(Some(timeout))
                .expect("set read timeout");
            stream
                .sock
                .set_write_timeout(Some(timeout))
                .expect("set write timeout");
        }
        Some(super::super::Handle::TlsServer(stream)) => {
            stream
                .sock
                .set_read_timeout(Some(timeout))
                .expect("set read timeout");
            stream
                .sock
                .set_write_timeout(Some(timeout))
                .expect("set write timeout");
        }
        _ => panic!("expected TLS stream handle {id}"),
    });
}

#[test]
fn tls_client_first_shutdown_write_completes_handshake() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();

    let wait_limit = std::time::Duration::from_secs(5);
    let fixture = tls_test_fixture("relay.example");
    let listener = fixture.listener;
    let (client_drained_tx, client_drained_rx) = std::sync::mpsc::channel();

    let server = thread::spawn(move || {
        let Reply::Int(peer) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
            panic!("expected tls peer");
        };
        set_tls_timeout(peer, wait_limit);
        assert_eq!(read_to_eof(peer), b"");
        serve_ok(
            "caelum:funde",
            &[Arg::Int(peer), Arg::Bytes(b"client-first-res".to_vec())],
        );
        serve_ok("caelum:claude_scribe", &[Arg::Int(peer)]);
        client_drained_rx
            .recv_timeout(wait_limit)
            .expect("client must drain reverse response before server closes");
        serve_ok("caelum:claude", &[Arg::Int(peer)]);
        serve_ok("caelum:claude", &[Arg::Int(listener)]);
    });

    let roots = fixture.roots.clone();
    let Reply::Int(client) = connect_with_roots(
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(fixture.port),
            Arg::Bool(true),
            Arg::Str("relay.example".to_owned()),
        ],
        || roots,
    )
    .expect("tls connect") else {
        panic!("expected tls client");
    };
    set_tls_timeout(client, wait_limit);
    serve_ok("caelum:claude_scribe", &[Arg::Int(client)]);
    // Repeat half-close is idempotent and must not disturb the read side.
    serve_ok("caelum:claude_scribe", &[Arg::Int(client)]);
    assert_eq!(read_to_eof(client), b"client-first-res");
    client_drained_tx
        .send(())
        .expect("notify server that response drained");
    serve_ok("caelum:claude", &[Arg::Int(client)]);
    server.join().expect("server");
    reset_handles();
}

#[test]
fn tls_server_first_shutdown_write_completes_handshake() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();

    let wait_limit = std::time::Duration::from_secs(5);
    let fixture = tls_test_fixture("relay.example");
    let listener = fixture.listener;

    let server = thread::spawn(move || {
        let Reply::Int(peer) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
            panic!("expected tls peer");
        };
        set_tls_timeout(peer, wait_limit);
        serve_ok("caelum:claude_scribe", &[Arg::Int(peer)]);
        // Repeat half-close is idempotent and must not disturb the read side.
        serve_ok("caelum:claude_scribe", &[Arg::Int(peer)]);
        assert_eq!(read_to_eof(peer), b"server-first-res");
        serve_ok("caelum:claude", &[Arg::Int(peer)]);
        serve_ok("caelum:claude", &[Arg::Int(listener)]);
    });

    let roots = fixture.roots.clone();
    let Reply::Int(client) = connect_with_roots(
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(fixture.port),
            Arg::Bool(true),
            Arg::Str("relay.example".to_owned()),
        ],
        || roots,
    )
    .expect("tls connect") else {
        panic!("expected tls client");
    };
    set_tls_timeout(client, wait_limit);
    assert_eq!(read_to_eof(client), b"");
    serve_ok(
        "caelum:funde",
        &[Arg::Int(client), Arg::Bytes(b"server-first-res".to_vec())],
    );
    serve_ok("caelum:claude_scribe", &[Arg::Int(client)]);
    serve_ok("caelum:claude", &[Arg::Int(client)]);
    server.join().expect("server");
    reset_handles();
}

#[test]
fn tls_shutdown_write_propagates_failed_handshake_without_marking_half_closed() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();

    let wait_limit = std::time::Duration::from_secs(5);
    let fixture = tls_test_fixture("relay.example");
    let listener = fixture.listener;

    let server = thread::spawn(move || {
        let Reply::Int(peer) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
            panic!("expected tls peer");
        };
        set_tls_timeout(peer, wait_limit);
        let _ = serve("caelum:hauri", &[Arg::Int(peer), Arg::Int(1024)]);
        serve_ok("caelum:claude", &[Arg::Int(peer)]);
        serve_ok("caelum:claude", &[Arg::Int(listener)]);
    });

    let roots = fixture.roots.clone();
    let Reply::Int(client) = connect_with_roots(
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(fixture.port),
            Arg::Bool(true),
            Arg::Str("wrong.example".to_owned()),
        ],
        || roots,
    )
    .expect("tls connect") else {
        panic!("expected tls client");
    };
    set_tls_timeout(client, wait_limit);

    let first_err = serve("caelum:claude_scribe", &[Arg::Int(client)])
        .expect("route")
        .expect_err("failed TLS handshake must not report shutdown_write success");
    assert_eq!(first_err.route(), "caelum:claude_scribe");
    assert!(!super::is_write_closed(client));

    // Repeating shutdown_write must still fail rather than becoming an idempotent no-op.
    let second_err = serve("caelum:claude_scribe", &[Arg::Int(client)])
        .expect("route")
        .expect_err("repeat shutdown_write after failed handshake must still fail");
    assert_eq!(second_err.route(), "caelum:claude_scribe");
    assert!(!super::is_write_closed(client));

    // Handle remains owned and closeable in the handle table after the error.
    serve_ok("caelum:claude", &[Arg::Int(client)]);
    server.join().expect("server");
    reset_handles();
}

#[cfg(unix)]
#[test]
fn blocking_relay_moves_large_bidirectional_payloads_without_deadlock() {
    use std::io::{Read, Write};
    use std::net::{Shutdown, TcpStream};
    use std::os::unix::net::UnixListener;

    let _guard = crate::test_support::handle_table_guard();
    reset_handles();

    let dir = tempfile::tempdir().expect("tempdir");
    let sock_path = dir
        .path()
        .join("relay-full-duplex.sock")
        .to_str()
        .expect("utf8 path")
        .to_owned();
    let unix_listener = UnixListener::bind(&sock_path).expect("bind unix");

    let payload_size = 512 * 1024_usize;
    let payload_a: Vec<u8> = (0..payload_size)
        .map(|i| u8::try_from(i % 251).expect("mod 251 fits u8"))
        .collect();
    let payload_b: Vec<u8> = (0..payload_size)
        .map(|i| u8::try_from((i * 7 + 3) % 251).expect("mod 251 fits u8"))
        .collect();
    let expected_a = payload_a.clone();
    let expected_b = payload_b.clone();

    let (proxy_tcp_listener, proxy_port) = listen_tcp_loopback();

    let mut client =
        TcpStream::connect(("127.0.0.1", u16::try_from(proxy_port).expect("u16 port")))
            .expect("client connect");
    let Reply::Int(proxy_tcp) = serve_ok("caelum:accipe", &[Arg::Int(proxy_tcp_listener)]) else {
        panic!("expected proxy tcp");
    };
    let Reply::Int(proxy_unix) = serve_ok("caelum:necte_unix", &[Arg::Str(sock_path)]) else {
        panic!("expected proxy unix");
    };
    let (mut backend, _) = unix_listener.accept().expect("accept unix");

    let same_id = serve("caelum:relay", &[Arg::Int(proxy_tcp), Arg::Int(proxy_tcp)])
        .expect("route")
        .expect_err("self-relay must fail");
    assert_eq!(same_id.kind(), LeafErrorKind::InvalidArgument);

    let mut client_reader = client.try_clone().expect("clone client");
    let mut backend_reader = backend.try_clone().expect("clone backend");

    let t_client_w = thread::spawn(move || {
        client.write_all(&payload_a).expect("client write");
        client.shutdown(Shutdown::Write).expect("client shutdown");
    });
    let t_client_r = thread::spawn(move || {
        let mut got = Vec::new();
        client_reader.read_to_end(&mut got).expect("client read");
        assert_eq!(got, expected_b);
    });
    let t_backend_w = thread::spawn(move || {
        backend.write_all(&payload_b).expect("backend write");
        backend.shutdown(Shutdown::Write).expect("backend shutdown");
    });
    let t_backend_r = thread::spawn(move || {
        let mut got = Vec::new();
        backend_reader.read_to_end(&mut got).expect("backend read");
        assert_eq!(got, expected_a);
    });

    let Reply::Map(stats) = serve_ok("caelum:relay", &[Arg::Int(proxy_tcp), Arg::Int(proxy_unix)])
    else {
        panic!("expected stats map");
    };
    assert_eq!(
        stat_i64(&stats, "a_to_b"),
        i64::try_from(payload_size).expect("i64 len")
    );
    assert_eq!(
        stat_i64(&stats, "b_to_a"),
        i64::try_from(payload_size).expect("i64 len")
    );

    t_client_w.join().expect("client writer");
    t_client_r.join().expect("client reader");
    t_backend_w.join().expect("backend writer");
    t_backend_r.join().expect("backend reader");

    // Blocking relay restores both handles so callers can inspect or close them afterward.
    serve_ok("caelum:claude_scribe", &[Arg::Int(proxy_tcp)]);
    serve_ok("caelum:claude_scribe", &[Arg::Int(proxy_unix)]);
    serve_ok("caelum:claude", &[Arg::Int(proxy_tcp)]);
    serve_ok("caelum:claude", &[Arg::Int(proxy_unix)]);
    serve_ok("caelum:claude", &[Arg::Int(proxy_tcp_listener)]);
    reset_handles();
}

#[cfg(unix)]
#[test]
fn tls_blocking_relay_moves_bidirectional_payloads() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();

    let dir = tempfile::tempdir().expect("tempdir");
    let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).expect("ca params");
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    ca_params.key_usages = vec![rcgen::KeyUsagePurpose::KeyCertSign];
    let ca_key = rcgen::KeyPair::generate().expect("ca key");
    let ca = ca_params.self_signed(&ca_key).expect("ca cert");

    let server_key = rcgen::KeyPair::generate().expect("server key");
    let server_params =
        rcgen::CertificateParams::new(vec!["proxy.example".to_owned()]).expect("server params");
    let server_cert = server_params
        .signed_by(&server_key, &ca, &ca_key)
        .expect("server cert");

    let cert_path = dir.path().join("server.pem");
    let key_path = dir.path().join("server.key");
    std::fs::write(&cert_path, server_cert.pem()).expect("write cert");
    std::fs::write(&key_path, server_key.serialize_pem()).expect("write key");

    let mut roots = rustls::RootCertStore::empty();
    roots.add(ca.der().clone()).expect("add ca root");

    let (front_listener, front_port) = listen_tcp_loopback();
    let Reply::Int(tls_listener) = serve_ok(
        "caelum:ausculta",
        &[
            Arg::Int(0),
            Arg::Str(cert_path.to_str().expect("utf8 cert path").to_owned()),
            Arg::Str(key_path.to_str().expect("utf8 key path").to_owned()),
            Arg::Str("127.0.0.1".to_owned()),
        ],
    ) else {
        panic!("expected tls listener");
    };
    let Reply::Int(tls_port) = serve_ok("caelum:portus", &[Arg::Int(tls_listener)]) else {
        panic!("expected tls port");
    };

    let Reply::Int(front_client) = serve_ok(
        "caelum:necte",
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(front_port),
            Arg::Bool(false),
        ],
    ) else {
        panic!("expected front client");
    };
    let Reply::Int(proxy_front) = serve_ok("caelum:accipe", &[Arg::Int(front_listener)]) else {
        panic!("expected proxy front");
    };
    let Reply::Int(proxy_tls) = connect_with_roots(
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(tls_port),
            Arg::Bool(true),
            Arg::Str("proxy.example".to_owned()),
        ],
        || roots.clone(),
    )
    .expect("proxy tls connect") else {
        panic!("expected proxy tls");
    };
    let Reply::Int(tls_server) = serve_ok("caelum:accipe", &[Arg::Int(tls_listener)]) else {
        panic!("expected tls server");
    };

    let relay_thread = thread::spawn(move || {
        serve_ok(
            "caelum:relay",
            &[Arg::Int(proxy_front), Arg::Int(proxy_tls)],
        )
    });

    let backend_thread = thread::spawn(move || {
        assert_eq!(read_to_eof(tls_server), b"hello-over-tls");
        serve_ok(
            "caelum:funde",
            &[Arg::Int(tls_server), Arg::Bytes(b"reply-from-tls".to_vec())],
        );
        serve_ok("caelum:claude_scribe", &[Arg::Int(tls_server)]);
        serve_ok("caelum:claude", &[Arg::Int(tls_server)]);
    });

    serve_ok(
        "caelum:funde",
        &[
            Arg::Int(front_client),
            Arg::Bytes(b"hello-over-tls".to_vec()),
        ],
    );
    serve_ok("caelum:claude_scribe", &[Arg::Int(front_client)]);
    assert_eq!(read_to_eof(front_client), b"reply-from-tls");
    serve_ok("caelum:claude", &[Arg::Int(front_client)]);

    backend_thread.join().expect("backend");
    let Reply::Map(stats) = relay_thread.join().expect("relay") else {
        panic!("expected stats map");
    };
    assert_eq!(stat_i64(&stats, "a_to_b"), 14);
    assert_eq!(stat_i64(&stats, "b_to_a"), 14);

    serve_ok("caelum:claude", &[Arg::Int(proxy_front)]);
    serve_ok("caelum:claude", &[Arg::Int(proxy_tls)]);
    serve_ok("caelum:claude", &[Arg::Int(front_listener)]);
    serve_ok("caelum:claude", &[Arg::Int(tls_listener)]);
    reset_handles();
}

#[cfg(unix)]
#[test]
fn background_relay_serves_second_connection_concurrently() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();

    let dir = tempfile::tempdir().expect("tempdir");
    let sock_path = dir
        .path()
        .join("relay-concurrent.sock")
        .to_str()
        .expect("utf8 path")
        .to_owned();
    let (tcp_listener, tcp_port) = listen_tcp_loopback();
    let Reply::Int(unix_listener) =
        serve_ok("caelum:ausculta_unix", &[Arg::Str(sock_path.clone())])
    else {
        panic!("expected unix listener");
    };

    // Connection 1 starts relaying and stays open with partial data.
    let Reply::Int(c1) = serve_ok(
        "caelum:necte",
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(tcp_port),
            Arg::Bool(false),
        ],
    ) else {
        panic!("expected c1");
    };
    let Reply::Int(p1) = serve_ok("caelum:accipe", &[Arg::Int(tcp_listener)]) else {
        panic!("expected p1");
    };
    let Reply::Int(u1_client) = serve_ok("caelum:necte_unix", &[Arg::Str(sock_path.clone())])
    else {
        panic!("expected u1_client");
    };
    let Reply::Int(u1_server) = serve_ok("caelum:accipe", &[Arg::Int(unix_listener)]) else {
        panic!("expected u1_server");
    };
    let Reply::Int(r1) = serve_ok("caelum:relay_start", &[Arg::Int(p1), Arg::Int(u1_client)])
    else {
        panic!("expected r1");
    };
    serve_ok(
        "caelum:funde",
        &[Arg::Int(c1), Arg::Bytes(b"first-part-1:".to_vec())],
    );

    // Connection 2 connects, relays full request/EOF/response/EOF, and completes BEFORE c1 closes.
    let Reply::Int(c2) = serve_ok(
        "caelum:necte",
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(tcp_port),
            Arg::Bool(false),
        ],
    ) else {
        panic!("expected c2");
    };
    let Reply::Int(p2) = serve_ok("caelum:accipe", &[Arg::Int(tcp_listener)]) else {
        panic!("expected p2");
    };
    let Reply::Int(u2_client) = serve_ok("caelum:necte_unix", &[Arg::Str(sock_path)]) else {
        panic!("expected u2_client");
    };
    let Reply::Int(u2_server) = serve_ok("caelum:accipe", &[Arg::Int(unix_listener)]) else {
        panic!("expected u2_server");
    };
    let Reply::Int(r2) = serve_ok("caelum:relay_start", &[Arg::Int(p2), Arg::Int(u2_client)])
    else {
        panic!("expected r2");
    };

    serve_ok(
        "caelum:funde",
        &[Arg::Int(c2), Arg::Bytes(b"second-req".to_vec())],
    );
    serve_ok("caelum:claude_scribe", &[Arg::Int(c2)]);
    assert_eq!(read_to_eof(u2_server), b"second-req");
    serve_ok(
        "caelum:funde",
        &[Arg::Int(u2_server), Arg::Bytes(b"second-res".to_vec())],
    );
    serve_ok("caelum:claude_scribe", &[Arg::Int(u2_server)]);
    assert_eq!(read_to_eof(c2), b"second-res");

    let Reply::Map(stats2) = serve_ok("caelum:relay_wait", &[Arg::Int(r2)]) else {
        panic!("expected stats2");
    };
    assert_eq!(stat_i64(&stats2, "a_to_b"), 10);
    assert_eq!(stat_i64(&stats2, "b_to_a"), 10);
    serve_ok("caelum:claude", &[Arg::Int(c2)]);
    serve_ok("caelum:claude", &[Arg::Int(u2_server)]);

    // Now finish connection 1 and verify all bytes were preserved across the concurrent relay.
    serve_ok(
        "caelum:funde",
        &[Arg::Int(c1), Arg::Bytes(b"part-2".to_vec())],
    );
    serve_ok("caelum:claude_scribe", &[Arg::Int(c1)]);
    assert_eq!(read_to_eof(u1_server), b"first-part-1:part-2");
    serve_ok(
        "caelum:funde",
        &[Arg::Int(u1_server), Arg::Bytes(b"first-res".to_vec())],
    );
    serve_ok("caelum:claude_scribe", &[Arg::Int(u1_server)]);
    assert_eq!(read_to_eof(c1), b"first-res");

    let Reply::Map(stats1) = serve_ok("caelum:relay_wait", &[Arg::Int(r1)]) else {
        panic!("expected stats1");
    };
    assert_eq!(stat_i64(&stats1, "a_to_b"), 19);
    assert_eq!(stat_i64(&stats1, "b_to_a"), 9);

    serve_ok("caelum:claude", &[Arg::Int(c1)]);
    serve_ok("caelum:claude", &[Arg::Int(u1_server)]);
    serve_ok("caelum:claude", &[Arg::Int(tcp_listener)]);
    serve_ok("caelum:claude", &[Arg::Int(unix_listener)]);
    reset_handles();
}

fn tcp_loopback_pair() -> (std::net::TcpStream, std::net::TcpStream) {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let client = std::net::TcpStream::connect(addr).expect("connect loopback");
    let (server, _) = listener.accept().expect("accept loopback");
    (client, server)
}

#[cfg(unix)]
fn reset_tcp_peer(stream: std::net::TcpStream) {
    use std::os::unix::io::AsRawFd;

    let linger = libc::linger {
        l_onoff: 1,
        l_linger: 0,
    };
    // SAFETY: `stream` owns a valid socket fd for the duration of `setsockopt`,
    // and `linger` is an initialized `libc::linger` matching `optlen`.
    let rc = unsafe {
        libc::setsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_LINGER,
            (&raw const linger).cast::<libc::c_void>(),
            u32::try_from(std::mem::size_of::<libc::linger>()).expect("linger size fits socklen_t"),
        )
    };
    assert_eq!(
        rc,
        0,
        "setsockopt SO_LINGER failed: {}",
        std::io::Error::last_os_error()
    );
    drop(stream);
}

#[cfg(unix)]
fn assert_blocking_relay_reset_unblocks_idle_peer(reset_side_a: bool) {
    use std::net::Shutdown;
    use std::time::Duration;

    let _guard = crate::test_support::handle_table_guard();
    let (peer_a, relay_a) = tcp_loopback_pair();
    let (peer_b, relay_b) = tcp_loopback_pair();

    // Retain raw cleanup handles without setting timeouts on the relay sockets.
    let cleanup_a = relay_a.try_clone().expect("clone cleanup_a");
    let cleanup_b = relay_b.try_clone().expect("clone cleanup_b");
    let (tx, rx) = std::sync::mpsc::channel();

    let worker = thread::spawn(move || {
        let mut handle_a = super::super::Handle::Stream(relay_a);
        let mut handle_b = super::super::Handle::Stream(relay_b);
        let outcome = super::run_relay_blocking(&mut handle_a, &mut handle_b, "caelum:relay");
        drop(tx.send(outcome));
    });

    let idle_peer = if reset_side_a {
        reset_tcp_peer(peer_a);
        peer_b
    } else {
        reset_tcp_peer(peer_b);
        peer_a
    };

    // Must complete with error BEFORE the idle peer is shut down or dropped.
    let outcome = rx.recv_timeout(Duration::from_secs(2));
    let Ok((result, a_closed, b_closed)) = outcome else {
        drop(idle_peer.shutdown(Shutdown::Both));
        drop(cleanup_a.shutdown(Shutdown::Both));
        drop(cleanup_b.shutdown(Shutdown::Both));
        drop(idle_peer);
        let _ = worker.join();
        panic!(
            "blocking relay hung when side {} reset while opposite peer stayed idle",
            if reset_side_a { "A" } else { "B" }
        );
    };

    drop(idle_peer);
    worker.join().expect("relay worker");

    let err = result.expect_err("peer reset must propagate an error");
    assert_eq!(err.route(), "caelum:relay");
    assert_eq!(err.kind(), LeafErrorKind::ConnectionReset);
    assert!(!a_closed);
    assert!(!b_closed);
}

#[cfg(unix)]
#[test]
fn blocking_relay_a_reset_unblocks_idle_b_promptly() {
    assert_blocking_relay_reset_unblocks_idle_peer(true);
}

#[cfg(unix)]
#[test]
fn blocking_relay_b_reset_unblocks_idle_a_promptly() {
    assert_blocking_relay_reset_unblocks_idle_peer(false);
}

#[test]
fn blocking_relay_half_close_drains_delayed_reverse_response() {
    use std::io::{Read, Write};
    use std::net::Shutdown;
    use std::time::Duration;

    let _guard = crate::test_support::handle_table_guard();
    let timeout = Duration::from_secs(5);
    let (mut peer_a, relay_a) = tcp_loopback_pair();
    let (mut peer_b, relay_b) = tcp_loopback_pair();
    peer_a
        .set_read_timeout(Some(timeout))
        .expect("peer_a read timeout");
    peer_b
        .set_read_timeout(Some(timeout))
        .expect("peer_b read timeout");

    let cleanup_a = relay_a.try_clone().expect("clone cleanup_a");
    let cleanup_b = relay_b.try_clone().expect("clone cleanup_b");
    let (tx, rx) = std::sync::mpsc::channel();

    let worker = thread::spawn(move || {
        let mut handle_a = super::super::Handle::Stream(relay_a);
        let mut handle_b = super::super::Handle::Stream(relay_b);
        let outcome = super::run_relay_blocking(&mut handle_a, &mut handle_b, "caelum:relay");
        drop(tx.send(outcome));
    });

    let server = thread::spawn(move || {
        let mut req = Vec::new();
        peer_b.read_to_end(&mut req).expect("server read to eof");
        assert_eq!(req, b"req-half-close");
        peer_b.write_all(b"delayed-res").expect("server write");
        peer_b.shutdown(Shutdown::Write).expect("server half-close");
    });

    peer_a.write_all(b"req-half-close").expect("client write");
    peer_a.shutdown(Shutdown::Write).expect("client half-close");
    let mut res = Vec::new();
    peer_a.read_to_end(&mut res).expect("client read to eof");
    assert_eq!(res, b"delayed-res");

    let Ok((result, a_closed, b_closed)) = rx.recv_timeout(timeout) else {
        drop(cleanup_a.shutdown(Shutdown::Both));
        drop(cleanup_b.shutdown(Shutdown::Both));
        let _ = worker.join();
        let _ = server.join();
        panic!("blocking relay hung during clean half-close exchange");
    };

    server.join().expect("server");
    worker.join().expect("relay worker");

    assert_eq!(result.expect("clean half-close must succeed"), (14, 11));
    assert!(a_closed);
    assert!(b_closed);
}
