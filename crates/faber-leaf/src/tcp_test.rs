use super::{Arg, Reply, connect_with_roots, is_route, reset_handles, serve};
use crate::LeafErrorKind;
use std::thread;

#[test]
fn route_list_matches_serve() {
    let _guard = crate::test_support::handle_table_guard();
    for route in super::ROUTES {
        assert!(is_route(route), "{route} not recognized");
        assert!(serve(route, &[]).is_some(), "{route} not served");
    }
    assert!(!is_route("caelum:nope"));
    assert!(serve("caelum:nope", &[]).is_none());
    reset_handles();
}

fn serve_ok(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .expect("tcp route")
        .unwrap_or_else(|err| panic!("{route} failed: {err}"))
}

#[test]
fn unknown_route_is_not_this_leaf() {
    let _guard = crate::test_support::handle_table_guard();
    assert!(serve("solum:lege", &[]).is_none());
}

#[test]
fn listen_rejects_out_of_range_port() {
    let _guard = crate::test_support::handle_table_guard();
    for port in [-1, 65_536] {
        let error = serve("caelum:ausculta", &[Arg::Int(port)])
            .expect("tcp route")
            .expect_err("port out of range");
        assert_eq!(error.kind(), LeafErrorKind::InvalidArgument, "{port}");
    }
}

#[test]
fn plaintext_echo_round_trips() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let listener = match serve_ok("caelum:ausculta", &[Arg::Int(0)]) {
        Reply::Int(id) => id,
        other => panic!("unexpected {other:?}"),
    };
    let port = match serve_ok("caelum:portus", &[Arg::Int(listener)]) {
        Reply::Int(port) => port,
        other => panic!("unexpected {other:?}"),
    };
    let server = thread::spawn(move || {
        let client = match serve_ok("caelum:accipe", &[Arg::Int(listener)]) {
            Reply::Int(id) => id,
            other => panic!("unexpected {other:?}"),
        };
        let got = match serve_ok("caelum:hauri", &[Arg::Int(client), Arg::Int(5)]) {
            Reply::Bytes(bytes) => bytes,
            other => panic!("unexpected {other:?}"),
        };
        assert_eq!(got, b"hello");
        assert!(matches!(
            serve_ok(
                "caelum:funde",
                &[Arg::Int(client), Arg::Bytes(b"world".to_vec())],
            ),
            Reply::Unit
        ));
        assert!(matches!(
            serve_ok("caelum:claude", &[Arg::Int(client)]),
            Reply::Unit
        ));
    });
    let socket = match serve_ok(
        "caelum:necte",
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(port),
            Arg::Bool(false),
        ],
    ) {
        Reply::Int(id) => id,
        other => panic!("unexpected {other:?}"),
    };
    let Reply::Map(fields) = serve_ok("caelum:remotus", &[Arg::Int(socket)]) else {
        panic!("expected endpoint map");
    };
    assert!(fields.contains(&("host".to_owned(), Reply::Str("127.0.0.1".to_owned()))));
    assert!(fields.contains(&("port".to_owned(), Reply::Int(port))));
    let Reply::Map(fields) = serve_ok("caelum:locus", &[Arg::Int(socket)]) else {
        panic!("expected endpoint map");
    };
    assert!(fields.contains(&("host".to_owned(), Reply::Str("127.0.0.1".to_owned()))));
    assert!(matches!(
        serve_ok(
            "caelum:funde",
            &[Arg::Int(socket), Arg::Bytes(b"hello".to_vec())],
        ),
        Reply::Unit
    ));
    let got = match serve_ok("caelum:hauri", &[Arg::Int(socket), Arg::Int(5)]) {
        Reply::Bytes(bytes) => bytes,
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(got, b"world");
    assert!(matches!(
        serve_ok("caelum:claude", &[Arg::Int(socket)]),
        Reply::Unit
    ));
    server.join().expect("server");
    reset_handles();
}

fn hold_guard_and_bump(counter: &std::sync::atomic::AtomicUsize) {
    let _guard = crate::test_support::handle_table_guard();
    assert!(
        counter
            .load(std::sync::atomic::Ordering::SeqCst)
            .is_multiple_of(2),
        "another test held the guard concurrently"
    );
    thread::yield_now();
    counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    thread::yield_now();
    counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

#[test]
fn handle_table_guard_serializes_tests() {
    let counter = std::sync::atomic::AtomicUsize::new(0);
    thread::scope(|scope| {
        scope.spawn(|| hold_guard_and_bump(&counter));
        scope.spawn(|| hold_guard_and_bump(&counter));
    });
    assert_eq!(
        counter.load(std::sync::atomic::Ordering::SeqCst),
        4,
        "both guarded bodies must finish"
    );
}

#[cfg(unix)]
#[test]
fn unix_round_trip_and_path_failures() {
    let _guard = crate::test_support::handle_table_guard();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("socket").to_str().unwrap().to_owned();
    let arg = Arg::Str(path.clone());
    let error = serve("caelum:necte_unix", &[arg.clone()])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind(), LeafErrorKind::NotFound);
    assert_eq!(error.path(), path);
    assert_eq!(error.route(), "caelum:necte_unix");
    let Reply::Int(listener) = serve_ok("caelum:ausculta_unix", &[arg.clone()]) else {
        panic!()
    };
    let occupied = serve("caelum:ausculta_unix", &[arg.clone()])
        .unwrap()
        .unwrap_err();
    assert_eq!(occupied.kind(), LeafErrorKind::AddrInUse);
    assert_eq!(occupied.path(), path);
    assert_eq!(occupied.route(), "caelum:ausculta_unix");
    let server = thread::spawn(move || {
        let Reply::Int(id) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
            panic!()
        };
        assert_eq!(
            serve_ok("caelum:hauri", &[Arg::Int(id), Arg::Int(4)]),
            Reply::Bytes(b"ping".to_vec())
        );
        serve_ok(
            "caelum:funde",
            &[Arg::Int(id), Arg::Bytes(b"pong".to_vec())],
        );
        serve_ok("caelum:claude", &[Arg::Int(id)]);
        serve_ok("caelum:claude", &[Arg::Int(listener)]);
    });
    let Reply::Int(client) = serve_ok("caelum:necte_unix", &[arg.clone()]) else {
        panic!()
    };
    serve_ok(
        "caelum:funde",
        &[Arg::Int(client), Arg::Bytes(b"ping".to_vec())],
    );
    assert_eq!(
        serve_ok("caelum:hauri", &[Arg::Int(client), Arg::Int(4)]),
        Reply::Bytes(b"pong".to_vec())
    );
    serve_ok("caelum:claude", &[Arg::Int(client)]);
    server.join().unwrap();
    let stale = serve("caelum:ausculta_unix", &[arg]).unwrap().unwrap_err();
    assert_eq!(
        stale.kind(),
        LeafErrorKind::AddrInUse,
        "stale pathname must not be unlinked"
    );
    assert_eq!(stale.path(), path);
    assert_eq!(stale.route(), "caelum:ausculta_unix");
}

#[test]
fn listen_bind_host_honors_loopback_default_and_unowned_address() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    for args in [
        vec![Arg::Int(0)],
        vec![Arg::Int(0), Arg::Str("127.0.0.1".to_owned())],
        vec![Arg::Int(0), Arg::Str(String::new())],
        vec![
            Arg::Int(0),
            Arg::Nil,
            Arg::Nil,
            Arg::Str("127.0.0.1".to_owned()),
        ],
    ] {
        let Reply::Int(listener) = serve_ok("caelum:ausculta", &args) else {
            panic!("expected listener id");
        };
        let Reply::Int(port) = serve_ok("caelum:portus", &[Arg::Int(listener)]) else {
            panic!("expected port");
        };
        let server = thread::spawn(move || {
            let Reply::Int(peer) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
                panic!("expected accepted peer");
            };
            let Reply::Map(fields) = serve_ok("caelum:locus", &[Arg::Int(peer)]) else {
                panic!("expected local endpoint map");
            };
            assert!(fields.contains(&("host".to_owned(), Reply::Str("127.0.0.1".to_owned()))));
            assert!(fields.contains(&("port".to_owned(), Reply::Int(port))));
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
        serve_ok("caelum:claude", &[Arg::Int(client)]);
        server.join().expect("server");
    }

    for args in [
        vec![Arg::Int(0), Arg::Str("cert.pem".to_owned()), Arg::Nil],
        vec![Arg::Int(0), Arg::Nil, Arg::Str("key.pem".to_owned())],
    ] {
        let error = serve("caelum:ausculta", &args)
            .expect("tcp route")
            .expect_err("partial TLS args must fail");
        assert_eq!(error.kind(), LeafErrorKind::InvalidArgument);
    }

    // RFC 5737 TEST-NET-1 should not be assigned locally; bind must fail instead of falling back.
    let error = serve(
        "caelum:ausculta",
        &[Arg::Int(0), Arg::Str("192.0.2.1".to_owned())],
    )
    .expect("tcp route")
    .expect_err("unowned bind address must fail");
    assert_eq!(error.route(), "caelum:ausculta");
    assert_eq!(error.kind(), LeafErrorKind::Io);
    reset_handles();
}

#[test]
fn tls_connect_server_name_override_verifies_cert() {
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
        rcgen::CertificateParams::new(vec!["tunnel.example".to_owned()]).expect("server params");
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
        panic!("expected tls listener id");
    };
    let Reply::Int(port) = serve_ok("caelum:portus", &[Arg::Int(listener)]) else {
        panic!("expected port");
    };

    // Matching SNI override succeeds when dialing the numeric loopback IP.
    let ok_server = thread::spawn(move || {
        let Reply::Int(peer) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
            panic!("expected accepted tls peer");
        };
        assert_eq!(
            serve_ok("caelum:hauri", &[Arg::Int(peer), Arg::Int(4)]),
            Reply::Bytes(b"ping".to_vec())
        );
        serve_ok(
            "caelum:funde",
            &[Arg::Int(peer), Arg::Bytes(b"pong".to_vec())],
        );
        serve_ok("caelum:claude", &[Arg::Int(peer)]);
    });
    let Reply::Int(client) = connect_with_roots(
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(port),
            Arg::Bool(true),
            Arg::Str("tunnel.example".to_owned()),
        ],
        || roots.clone(),
    )
    .expect("tls connect with matching server_name") else {
        panic!("expected client id");
    };
    serve_ok(
        "caelum:funde",
        &[Arg::Int(client), Arg::Bytes(b"ping".to_vec())],
    );
    assert_eq!(
        serve_ok("caelum:hauri", &[Arg::Int(client), Arg::Int(4)]),
        Reply::Bytes(b"pong".to_vec())
    );
    serve_ok("caelum:claude", &[Arg::Int(client)]);
    ok_server.join().expect("ok server");

    // Absent, empty, and mismatched server_name all fail verification on first I/O.
    for extra in [
        None,
        Some(Arg::Str(String::new())),
        Some(Arg::Str("other.example".to_owned())),
    ] {
        let fail_server = thread::spawn(move || {
            let Reply::Int(peer) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
                panic!("expected accepted tls peer");
            };
            drop(serve("caelum:hauri", &[Arg::Int(peer), Arg::Int(4)]));
            serve_ok("caelum:claude", &[Arg::Int(peer)]);
        });
        let mut args = vec![
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(port),
            Arg::Bool(true),
        ];
        if let Some(name) = extra {
            args.push(name);
        }
        let Reply::Int(client) =
            connect_with_roots(&args, || roots.clone()).expect("deferred tls connect")
        else {
            panic!("expected client id");
        };
        assert!(
            serve(
                "caelum:funde",
                &[Arg::Int(client), Arg::Bytes(b"ping".to_vec())]
            )
            .expect("tcp route")
            .is_err(),
            "verification must fail when server_name does not match cert SAN"
        );
        serve_ok("caelum:claude", &[Arg::Int(client)]);
        fail_server.join().expect("fail server");
    }

    // Invalid server_name is rejected as InvalidArgument.
    let invalid_server = thread::spawn(move || {
        let Reply::Int(peer) = serve_ok("caelum:accipe", &[Arg::Int(listener)]) else {
            panic!("expected accepted tls peer");
        };
        serve_ok("caelum:claude", &[Arg::Int(peer)]);
    });
    let invalid = connect_with_roots(
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(port),
            Arg::Bool(true),
            Arg::Str("bad name\0".to_owned()),
        ],
        || roots.clone(),
    )
    .expect_err("invalid server_name must fail");
    assert_eq!(invalid.kind(), LeafErrorKind::InvalidArgument);
    invalid_server.join().expect("invalid server");

    serve_ok("caelum:claude", &[Arg::Int(listener)]);
    reset_handles();
}

#[cfg(unix)]
#[test]
fn unix_socket_set_mode_updates_permissions() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir
        .path()
        .join("mode.sock")
        .to_str()
        .expect("utf8 path")
        .to_owned();
    let Reply::Int(listener) = serve_ok("caelum:ausculta_unix", &[Arg::Str(path.clone())]) else {
        panic!("expected unix listener id");
    };
    let set_reply = crate::fs::serve("solum:modum", &[Arg::Str(path.clone()), Arg::Int(0o666)])
        .expect("fs route")
        .expect("set_mode on unix socket");
    assert_eq!(set_reply, Reply::Unit);
    let mode_reply = crate::fs::serve("solum:modus", &[Arg::Str(path)])
        .expect("fs route")
        .expect("mode on unix socket");
    assert_eq!(mode_reply, Reply::Int(0o666));
    serve_ok("caelum:claude", &[Arg::Int(listener)]);
    reset_handles();
}
