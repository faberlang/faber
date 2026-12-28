use crate::tcp::{is_route, reset_handles, serve};
use crate::{Arg, LeafErrorKind, Reply};
use std::net::UdpSocket;

fn serve_ok(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .expect("udp route")
        .unwrap_or_else(|err| panic!("{route} failed: {err}"))
}

fn bind_loopback() -> (i64, i64) {
    let Reply::Int(id) = serve_ok(
        "caelum:udp_bind",
        &[Arg::Str("127.0.0.1".to_owned()), Arg::Int(0)],
    ) else {
        panic!("expected socket id");
    };
    let Reply::Int(port) = serve_ok("caelum:portus", &[Arg::Int(id)]) else {
        panic!("expected bound port");
    };
    assert!(port > 0);
    (id, port)
}

#[test]
fn udp_routes_are_registered_and_normalized() {
    let _guard = crate::test_support::handle_table_guard();
    for op in [
        "udp_bind",
        "udp_send_to",
        "udp_recv_from",
        "udp_connect",
        "udp_send",
        "udp_recv",
        "udp_set_timeout",
        "udp_set_broadcast",
    ] {
        let legacy = format!("caelum:{op}");
        let canonical = format!("faber:tcp/{op}");
        assert!(is_route(&legacy), "{legacy} missing");
        assert!(crate::is_route(&canonical), "{canonical} missing");
        assert_eq!(crate::normalize_route(&canonical), legacy);
    }
}

#[test]
fn unconnected_send_to_recv_from_and_zero_byte_datagram() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (a_id, a_port) = bind_loopback();
    let (b_id, b_port) = bind_loopback();

    let Reply::Map(local) = serve_ok("caelum:locus", &[Arg::Int(a_id)]) else {
        panic!("expected local endpoint map");
    };
    assert!(local.contains(&("host".to_owned(), Reply::Str("127.0.0.1".to_owned()))));
    assert!(local.contains(&("port".to_owned(), Reply::Int(a_port))));
    assert_eq!(serve_ok("caelum:remotus", &[Arg::Int(a_id)]), Reply::Nil);

    let Reply::Int(sent) = serve_ok(
        "caelum:udp_send_to",
        &[
            Arg::Int(a_id),
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(b_port),
            Arg::Bytes(b"ping".to_vec()),
        ],
    ) else {
        panic!("expected byte count");
    };
    assert_eq!(sent, 4);

    let Reply::Map(dgram) = serve_ok("caelum:udp_recv_from", &[Arg::Int(b_id), Arg::Int(64)])
    else {
        panic!("expected datagram map");
    };
    assert!(dgram.contains(&("data".to_owned(), Reply::Bytes(b"ping".to_vec()))));
    assert!(dgram.contains(&("host".to_owned(), Reply::Str("127.0.0.1".to_owned()))));
    assert!(dgram.contains(&("port".to_owned(), Reply::Int(a_port))));

    // Empty byte lists (both Arg::Bytes and untyped Arg::List) transmit 0-byte datagrams.
    let Reply::Int(zero_sent) = serve_ok(
        "caelum:udp_send_to",
        &[
            Arg::Int(b_id),
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(a_port),
            Arg::List(vec![]),
        ],
    ) else {
        panic!("expected zero byte count");
    };
    assert_eq!(zero_sent, 0);

    let Reply::Map(empty_dgram) = serve_ok("caelum:udp_recv_from", &[Arg::Int(a_id)]) else {
        panic!("expected empty datagram map");
    };
    assert!(empty_dgram.contains(&("data".to_owned(), Reply::Bytes(Vec::new()))));
    assert!(empty_dgram.contains(&("port".to_owned(), Reply::Int(b_port))));

    serve_ok("caelum:claude", &[Arg::Int(a_id)]);
    serve_ok("caelum:claude", &[Arg::Int(b_id)]);
    reset_handles();
}

#[test]
fn connected_udp_send_recv_and_remote_endpoint() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (a_id, a_port) = bind_loopback();
    let (b_id, b_port) = bind_loopback();

    serve_ok(
        "caelum:udp_connect",
        &[
            Arg::Int(a_id),
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(b_port),
        ],
    );
    serve_ok(
        "caelum:udp_connect",
        &[
            Arg::Int(b_id),
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(a_port),
        ],
    );

    let Reply::Map(remote) = serve_ok("caelum:remotus", &[Arg::Int(a_id)]) else {
        panic!("expected remote endpoint map");
    };
    assert!(remote.contains(&("host".to_owned(), Reply::Str("127.0.0.1".to_owned()))));
    assert!(remote.contains(&("port".to_owned(), Reply::Int(b_port))));

    assert_eq!(
        serve_ok(
            "caelum:udp_send",
            &[Arg::Int(a_id), Arg::Bytes(b"hello-udp".to_vec())],
        ),
        Reply::Int(9)
    );
    assert_eq!(
        serve_ok("caelum:udp_recv", &[Arg::Int(b_id), Arg::Int(64)]),
        Reply::Bytes(b"hello-udp".to_vec())
    );
    assert_eq!(
        serve_ok("caelum:udp_send", &[Arg::Int(b_id), Arg::Bytes(vec![])]),
        Reply::Int(0)
    );
    assert_eq!(
        serve_ok("caelum:udp_recv", &[Arg::Int(a_id)]),
        Reply::Bytes(Vec::new())
    );

    reset_handles();
}

#[test]
fn recv_timeout_classifies_as_timed_out_and_can_clear() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let (id, _) = bind_loopback();

    serve_ok("caelum:udp_set_timeout", &[Arg::Int(id), Arg::Int(25)]);
    let err = serve("caelum:udp_recv_from", &[Arg::Int(id), Arg::Int(64)])
        .expect("udp route")
        .expect_err("expected recv timeout");
    assert_eq!(err.kind(), LeafErrorKind::TimedOut);

    // Clearing timeout (`0` or `Nil`) succeeds cleanly.
    serve_ok("caelum:udp_set_timeout", &[Arg::Int(id), Arg::Int(0)]);
    serve_ok("caelum:udp_set_timeout", &[Arg::Int(id), Arg::Nil]);

    // Enabling and disabling broadcast succeeds on IPv4 sockets.
    serve_ok("caelum:udp_set_broadcast", &[Arg::Int(id), Arg::Bool(true)]);
    serve_ok(
        "caelum:udp_set_broadcast",
        &[Arg::Int(id), Arg::Bool(false)],
    );

    reset_handles();
}

#[test]
fn ipv6_loopback_round_trips_when_available() {
    let _guard = crate::test_support::handle_table_guard();
    if UdpSocket::bind(("::1", 0)).is_err() {
        return;
    }
    reset_handles();
    let Reply::Int(a_id) = serve_ok(
        "caelum:udp_bind",
        &[Arg::Str("[::1]".to_owned()), Arg::Int(0)],
    ) else {
        panic!("expected v6 socket id");
    };
    let Reply::Int(b_id) = serve_ok(
        "caelum:udp_bind",
        &[Arg::Str("::1".to_owned()), Arg::Int(0)],
    ) else {
        panic!("expected v6 socket id");
    };
    let Reply::Int(b_port) = serve_ok("caelum:portus", &[Arg::Int(b_id)]) else {
        panic!("expected v6 port");
    };
    serve_ok(
        "caelum:udp_send_to",
        &[
            Arg::Int(a_id),
            Arg::Str("::1".to_owned()),
            Arg::Int(b_port),
            Arg::Bytes(b"v6".to_vec()),
        ],
    );
    let Reply::Map(dgram) = serve_ok("caelum:udp_recv_from", &[Arg::Int(b_id), Arg::Int(16)])
    else {
        panic!("expected v6 datagram");
    };
    assert!(dgram.contains(&("data".to_owned(), Reply::Bytes(b"v6".to_vec()))));
    assert!(dgram.contains(&("host".to_owned(), Reply::Str("::1".to_owned()))));
    reset_handles();
}

#[test]
fn validation_wrong_kind_and_closed_handle_errors() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();

    for port in [-1, 65_536] {
        let err = serve(
            "caelum:udp_bind",
            &[Arg::Str("127.0.0.1".to_owned()), Arg::Int(port)],
        )
        .expect("udp route")
        .expect_err("port out of range");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
    }

    let empty_host = serve("caelum:udp_bind", &[Arg::Str(String::new()), Arg::Int(0)])
        .expect("udp route")
        .expect_err("empty host");
    assert_eq!(empty_host.kind(), LeafErrorKind::InvalidArgument);

    let (udp_id, port) = bind_loopback();
    let occupied = serve(
        "caelum:udp_bind",
        &[Arg::Str("127.0.0.1".to_owned()), Arg::Int(port)],
    )
    .expect("udp route")
    .expect_err("duplicate bind must fail AddrInUse");
    assert_eq!(occupied.kind(), LeafErrorKind::AddrInUse);

    let bad_dst = serve(
        "caelum:udp_send_to",
        &[
            Arg::Int(udp_id),
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(0),
            Arg::Bytes(b"x".to_vec()),
        ],
    )
    .expect("udp route")
    .expect_err("send_to port 0");
    assert_eq!(bad_dst.kind(), LeafErrorKind::InvalidArgument);

    let bad_max = serve("caelum:udp_recv_from", &[Arg::Int(udp_id), Arg::Int(0)])
        .expect("udp route")
        .expect_err("zero max_bytes");
    assert_eq!(bad_max.kind(), LeafErrorKind::InvalidArgument);

    let neg_timeout = serve("caelum:udp_set_timeout", &[Arg::Int(udp_id), Arg::Int(-5)])
        .expect("udp route")
        .expect_err("negative timeout");
    assert_eq!(neg_timeout.kind(), LeafErrorKind::InvalidArgument);

    // TCP routes reject UDP handles, and UDP routes reject TCP handles.
    let tcp_read_on_udp = serve("caelum:hauri", &[Arg::Int(udp_id), Arg::Int(16)])
        .expect("tcp route")
        .expect_err("hauri on udp handle");
    assert_eq!(tcp_read_on_udp.kind(), LeafErrorKind::InvalidArgument);

    let Reply::Int(listener_id) = serve_ok("caelum:ausculta", &[Arg::Int(0)]) else {
        panic!("expected listener id");
    };
    let udp_recv_on_tcp = serve("caelum:udp_recv_from", &[Arg::Int(listener_id)])
        .expect("udp route")
        .expect_err("udp_recv_from on tcp listener");
    assert_eq!(udp_recv_on_tcp.kind(), LeafErrorKind::InvalidArgument);

    // Closed UDP handles fail Closed on all UDP operations.
    serve_ok("caelum:claude", &[Arg::Int(udp_id)]);
    let closed = serve("caelum:udp_recv", &[Arg::Int(udp_id), Arg::Int(16)])
        .expect("udp route")
        .expect_err("recv after close");
    assert_eq!(closed.kind(), LeafErrorKind::Closed);

    reset_handles();
}
