use super::{Arg, Reply, is_route, reset_handles, serve};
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
    crate::fs::serve("solum:modum", &[arg.clone(), Arg::Int(0o666)])
        .unwrap()
        .unwrap();
    let mode = crate::fs::serve("solum:modus", &[arg.clone()])
        .unwrap()
        .unwrap();
    let Reply::Int(mode) = mode else { panic!() };
    assert_eq!(mode & 0o777, 0o666);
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
fn explicit_bind_host_is_honored() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let args = |host: &str| {
        [
            Arg::Int(0),
            Arg::Bool(false),
            Arg::Bool(false),
            Arg::Str(host.into()),
        ]
    };
    let Reply::Int(id) = serve_ok("caelum:ausculta", &args("127.0.0.1")) else {
        panic!()
    };
    let Reply::Int(port) = serve_ok("caelum:portus", &[Arg::Int(id)]) else {
        panic!()
    };
    let stream = std::net::TcpStream::connect(("127.0.0.1", port as u16)).unwrap();
    let Reply::Int(accepted) = serve_ok("caelum:accipe", &[Arg::Int(id)]) else {
        panic!()
    };
    let Reply::Map(fields) = serve_ok("caelum:locus", &[Arg::Int(accepted)]) else {
        panic!()
    };
    assert!(fields.contains(&("host".into(), Reply::Str("127.0.0.1".into()))));
    drop(stream);
    assert!(
        serve("caelum:ausculta", &args("192.0.2.1"))
            .unwrap()
            .is_err()
    );
    reset_handles();
}
