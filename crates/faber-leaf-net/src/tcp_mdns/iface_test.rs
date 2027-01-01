use super::{CHECK_LISTENER_ROUTE, InterfaceAddress, check_listener_against_addrs};
use crate::tcp::mdns::system_load_count;
use crate::{Arg, LeafErrorKind, Reply, tcp};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

fn addr(interface_index: u32, is_up: bool, is_loopback: bool, ip: IpAddr) -> InterfaceAddress {
    InterfaceAddress {
        interface_index,
        is_up,
        is_loopback,
        ip,
    }
}

fn sample_addrs() -> Vec<InterfaceAddress> {
    vec![
        // Interface 1: loopback
        addr(1, true, true, IpAddr::V4(Ipv4Addr::LOCALHOST)),
        addr(1, true, true, IpAddr::V6(Ipv6Addr::LOCALHOST)),
        // Interface 2: active LAN interface with IPv4 only
        addr(2, true, false, IpAddr::V4(Ipv4Addr::new(192, 168, 1, 20))),
        // Interface 3: active LAN interface with IPv6 only
        addr(
            3,
            true,
            false,
            IpAddr::V6("fe80::1234".parse().expect("ipv6")),
        ),
        // Interface 4: active dual-stack LAN interface
        addr(4, true, false, IpAddr::V4(Ipv4Addr::new(10, 0, 0, 42))),
        addr(
            4,
            true,
            false,
            IpAddr::V6("fd00::42".parse().expect("ipv6")),
        ),
        // Interface 5: down interface with an IPv4 address
        addr(5, false, false, IpAddr::V4(Ipv4Addr::new(192, 168, 2, 50))),
    ]
}

#[test]
fn concrete_ipv4_and_ipv6_match_selected_active_non_loopback_interface() {
    let addrs = sample_addrs();
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tcp://192.168.1.20:7001", 2, &addrs)
            .expect("concrete ipv4"),
        7001
    );
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tls://10.0.0.42:8443", 4, &addrs)
            .expect("tls concrete ipv4"),
        8443
    );
    assert_eq!(
        check_listener_against_addrs(
            CHECK_LISTENER_ROUTE,
            "ws://[fe80::1234]:8080/mesh",
            3,
            &addrs
        )
        .expect("ws concrete ipv6"),
        8080
    );
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "wss://[fd00::42]:9443/", 4, &addrs)
            .expect("wss concrete ipv6"),
        9443
    );
}

#[test]
fn wildcard_listeners_require_matching_address_family_on_selected_interface() {
    let addrs = sample_addrs();

    // 0.0.0.0 matches IPv4-active interface 2 and dual-stack interface 4, rejects IPv6-only 3.
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tcp://0.0.0.0:9000", 2, &addrs)
            .expect("ipv4 wildcard on ipv4 iface"),
        9000
    );
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "ws://0.0.0.0:9001/ws", 4, &addrs)
            .expect("ipv4 wildcard on dual-stack iface"),
        9001
    );
    let err_v4_on_v6 =
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tcp://0.0.0.0:9000", 3, &addrs)
            .expect_err("0.0.0.0 on ipv6-only iface must fail");
    assert_eq!(err_v4_on_v6.kind(), LeafErrorKind::InvalidArgument);

    // :: matches IPv6-active interface 3 and dual-stack interface 4, rejects IPv4-only 2.
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tls://[::]:9002", 3, &addrs)
            .expect("ipv6 wildcard on ipv6 iface"),
        9002
    );
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "wss://[::]:9003/", 4, &addrs)
            .expect("ipv6 wildcard on dual-stack iface"),
        9003
    );
    let err_v6_on_v4 =
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tcp://[::]:9002", 2, &addrs)
            .expect_err(":: on ipv4-only iface must fail");
    assert_eq!(err_v6_on_v4.kind(), LeafErrorKind::InvalidArgument);
}

#[test]
fn rejects_loopback_unix_hostnames_ports_down_and_mismatched_interfaces() {
    let addrs = sample_addrs();
    let bad_addrs = [
        "",
        "tcp://127.0.0.1:8080",
        "tls://127.0.1.1:8080",
        "ws://[::1]:8080/",
        "wss://[::ffff:127.0.0.1]:8080/",
        "unix:///tmp/mesh.sock",
        "/tmp/mesh.sock",
        "http://192.168.1.20:8080",
        "192.168.1.20:8080",
        "tcp://host.local:8080",
        "tcp://example.com:8080",
        "ws://localhost:8080/mesh",
        "tcp://192.168.1.20:0",
        "ws://192.168.1.20:0/",
        "tcp://192.168.1.20",
        "ws://192.168.1.20/mesh",
        "tcp://192.168.1.20:+8080",
        "tcp://192.168.1.20:65536",
        "tcp://192.168.1.20:8080/extra",
        "tcp://fe80::1234:8080",
        "tcp://[192.168.1.20]:8080",
    ];
    for bad in bad_addrs {
        let err = check_listener_against_addrs(CHECK_LISTENER_ROUTE, bad, 2, &addrs)
            .expect_err("invalid or loopback listener must fail");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument, "addr={bad}");
    }

    // Loopback interface (even if an address on it were queried)
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tcp://0.0.0.0:8080", 1, &addrs)
            .expect_err("loopback iface must fail")
            .kind(),
        LeafErrorKind::InvalidArgument
    );
    // Down interface
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tcp://192.168.2.50:8080", 5, &addrs)
            .expect_err("down iface must fail")
            .kind(),
        LeafErrorKind::InvalidArgument
    );
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tcp://0.0.0.0:8080", 5, &addrs)
            .expect_err("down iface wildcard must fail")
            .kind(),
        LeafErrorKind::InvalidArgument
    );
    // IP owned by another interface (10.0.0.42 is on iface 4, not iface 2)
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tcp://10.0.0.42:8080", 2, &addrs)
            .expect_err("mismatched iface must fail")
            .kind(),
        LeafErrorKind::InvalidArgument
    );
    // Non-existent interface index
    assert_eq!(
        check_listener_against_addrs(CHECK_LISTENER_ROUTE, "tcp://0.0.0.0:8080", 99, &addrs)
            .expect_err("non-existent iface must fail")
            .kind(),
        LeafErrorKind::InvalidArgument
    );
    // Invalid interface indices
    for bad_iface in [0, -1, i64::from(u32::MAX) + 1] {
        assert_eq!(
            check_listener_against_addrs(
                CHECK_LISTENER_ROUTE,
                "tcp://192.168.1.20:8080",
                bad_iface,
                &addrs,
            )
            .expect_err("invalid iface index")
            .kind(),
            LeafErrorKind::InvalidArgument
        );
    }
}

#[test]
fn route_never_loads_dnssd_provider() {
    let _guard = crate::test_support::handle_table_guard();
    let loads_before = system_load_count();

    for bad in [
        vec![Arg::Str("tcp://127.0.0.1:8080".to_owned()), Arg::Int(1)],
        vec![Arg::Str("unix:///tmp/mesh.sock".to_owned()), Arg::Int(1)],
        vec![Arg::Str("tcp://host.local:8080".to_owned()), Arg::Int(1)],
        vec![Arg::Str("tcp://0.0.0.0:8080".to_owned()), Arg::Int(0)],
    ] {
        let err = tcp::serve(CHECK_LISTENER_ROUTE, &bad)
            .expect("route claimed")
            .expect_err("expected invalid argument");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
    }

    // Even a valid-looking query against a non-existent large interface index never loads DNS-SD.
    let res = tcp::serve(
        CHECK_LISTENER_ROUTE,
        &[Arg::Str("tcp://0.0.0.0:8080".to_owned()), Arg::Int(999_999)],
    )
    .expect("route claimed");
    if let Ok(Reply::Int(_)) = res {
        panic!("unexpected match on interface 999999");
    }

    assert_eq!(system_load_count(), loads_before);
}
