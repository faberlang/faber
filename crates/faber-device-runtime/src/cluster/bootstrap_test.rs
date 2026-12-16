use super::*;
use std::net::{Ipv4Addr, Ipv6Addr};

fn write_token(dir: &Path, name: &str, bytes: &[u8], mode: u32) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).expect("write test token");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode))
            .expect("chmod test token");
    }
    #[cfg(not(unix))]
    let _ = mode;
    path
}

#[test]
fn resolve_host_ip_accepts_ipv4_bare_ipv6_and_bracketed_ipv6() {
    assert_eq!(
        resolve_host_ip("127.0.0.1", 29500).expect("ipv4"),
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    );
    assert_eq!(
        resolve_host_ip("::1", 29500).expect("bare ipv6"),
        IpAddr::V6(Ipv6Addr::LOCALHOST)
    );
    assert_eq!(
        resolve_host_ip("[::1]", 29500).expect("bracketed ipv6"),
        IpAddr::V6(Ipv6Addr::LOCALHOST)
    );
    assert_eq!(
        resolve_host_ip("[::]", 29500).expect("bracketed unspecified ipv6"),
        IpAddr::V6(Ipv6Addr::UNSPECIFIED)
    );
}

#[test]
fn format_host_port_brackets_ipv6_addresses() {
    assert_eq!(format_host_port("127.0.0.1", 29500), "127.0.0.1:29500");
    assert_eq!(format_host_port("node0.local", 29500), "node0.local:29500");
    assert_eq!(format_host_port("::1", 29500), "[::1]:29500");
    assert_eq!(format_host_port("[::1]", 29500), "[::1]:29500");
    assert_eq!(
        format_host_port("2001:db8::1", 29500),
        "[2001:db8::1]:29500"
    );
}

#[test]
fn load_bootstrap_token_enforces_size_limit_and_unix_permissions() {
    let dir = tempfile::tempdir().expect("tempdir");

    let ok_bytes = vec![b'a'; usize::try_from(MAX_TOKEN_FILE_BYTES).expect("usize")];
    let ok_path = write_token(dir.path(), "ok.token", &ok_bytes, 0o600);
    assert!(load_bootstrap_token(Some(&ok_path)).is_ok());

    let big_bytes = vec![b'a'; usize::try_from(MAX_TOKEN_FILE_BYTES + 1).expect("usize")];
    let big_path = write_token(dir.path(), "big.token", &big_bytes, 0o600);
    let err = load_bootstrap_token(Some(&big_path)).expect_err("oversize token must fail");
    assert!(
        err.contains("exceeds maximum size"),
        "unexpected oversize error: {err}"
    );

    #[cfg(unix)]
    {
        let broad_path = write_token(dir.path(), "broad.token", b"secret-token-12345678\n", 0o644);
        let perm_err =
            load_bootstrap_token(Some(&broad_path)).expect_err("world-readable token must fail");
        assert!(
            perm_err.contains("overly broad permissions"),
            "unexpected permission error: {perm_err}"
        );
        assert!(
            !perm_err.contains("secret-token-12345678"),
            "token secret leaked into error: {perm_err}"
        );
    }
}

#[test]
fn resolve_node0_endpoint_config_handles_port_pinning_advertise_addr_and_conflicts() {
    let master_ip = IpAddr::V4(Ipv4Addr::LOCALHOST);

    assert_eq!(
        resolve_node0_endpoint_config(master_ip, 29500, 2, None, None).expect("default"),
        (master_ip, 0, false)
    );
    assert_eq!(
        resolve_node0_endpoint_config(master_ip, 29500, 2, Some(29501), None).expect("pinned port"),
        (master_ip, 29501, false)
    );
    assert_eq!(
        resolve_node0_endpoint_config(master_ip, 29500, 2, Some(0), None)
            .expect("explicit ephemeral port"),
        (master_ip, 0, false)
    );
    assert_eq!(
        resolve_node0_endpoint_config(master_ip, 29500, 2, None, Some("10.0.0.8:29510"))
            .expect("advertise ip:port"),
        (IpAddr::V4(Ipv4Addr::new(10, 0, 0, 8)), 29510, true)
    );
    assert_eq!(
        resolve_node0_endpoint_config(master_ip, 29500, 2, Some(29511), Some("[::1]"))
            .expect("advertise bracketed ipv6 + port"),
        (IpAddr::V6(Ipv6Addr::LOCALHOST), 29511, true)
    );

    let unspec_err =
        resolve_node0_endpoint_config(master_ip, 29500, 2, None, Some("0.0.0.0:29510"))
            .expect_err("unspecified advertise addr must fail");
    assert!(unspec_err.contains("unspecified"), "got: {unspec_err}");

    let unspec_v6_err = resolve_node0_endpoint_config(master_ip, 29500, 2, None, Some("[::]"))
        .expect_err("unspecified ipv6 advertise addr must fail");
    assert!(
        unspec_v6_err.contains("unspecified"),
        "got: {unspec_v6_err}"
    );

    let conflict_err =
        resolve_node0_endpoint_config(master_ip, 29500, 2, Some(29502), Some("10.0.0.8:29501"))
            .expect_err("conflicting ports must fail");
    assert!(conflict_err.contains("conflicts"), "got: {conflict_err}");

    let master_port_err = resolve_node0_endpoint_config(master_ip, 29500, 2, Some(29500), None)
        .expect_err("worker port colliding with MASTER_PORT must fail");
    assert!(
        master_port_err.contains("MASTER_PORT"),
        "got: {master_port_err}"
    );
}

#[test]
fn bind_worker_listener_enforces_wildcard_address_family_match() {
    let err_v4_with_v6_route =
        bind_worker_listener(Some("0.0.0.0:0"), IpAddr::V6(Ipv6Addr::LOCALHOST))
            .expect_err("IPv4 wildcard with IPv6 routed local IP must fail");
    assert!(
        err_v4_with_v6_route.contains("address family"),
        "unexpected error: {err_v4_with_v6_route}"
    );

    // Also test IPv6 wildcard with IPv4 routed local IP when IPv6 loopback is enabled.
    if TcpListener::bind("[::]:0").is_ok() {
        let err_v6_with_v4_route =
            bind_worker_listener(Some("[::]:0"), IpAddr::V4(Ipv4Addr::LOCALHOST))
                .expect_err("IPv6 wildcard with IPv4 routed local IP must fail");
        assert!(
            err_v6_with_v4_route.contains("address family"),
            "unexpected error: {err_v6_with_v4_route}"
        );
    }

    // Matching family succeeds and advertises the routed local IP with the bound port.
    let (_listener, advertised, allows_non_loopback, _server_name) =
        bind_worker_listener(Some("0.0.0.0:0"), IpAddr::V4(Ipv4Addr::LOCALHOST))
            .expect("matching IPv4 wildcard bind");
    assert_eq!(advertised.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_ne!(advertised.port(), 0);
    assert!(allows_non_loopback);
}
