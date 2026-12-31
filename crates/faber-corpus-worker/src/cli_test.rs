use super::*;

#[test]
fn parse_header_pair_supports_equals_and_colon() {
    assert_eq!(
        parse_header_pair("Authorization=Bearer tok==").unwrap(),
        ("Authorization".to_owned(), "Bearer tok==".to_owned())
    );
    assert_eq!(
        parse_header_pair("X-Worker-Token: abc=123").unwrap(),
        ("X-Worker-Token".to_owned(), "abc=123".to_owned())
    );
    assert!(parse_header_pair("missing-separator").is_err());
    assert!(parse_header_pair("=value").is_err());
    assert!(parse_header_pair(":value").is_err());
}

#[test]
fn parse_targets_trims_and_skips_empty_entries() {
    assert_eq!(
        parse_targets(Some(" c, rust , ,go ")),
        vec!["c".to_owned(), "rust".to_owned(), "go".to_owned()]
    );
    assert!(parse_targets(None).is_empty());
}

#[test]
fn build_connect_config_populates_tls_and_headers() {
    let cli = Cli::try_parse_from([
        "faber-corpus-worker",
        "--connect",
        "wss://mesh.example:443/fch1",
        "--worker-id",
        "w-fly-1",
        "--node-id",
        "7",
        "--slots",
        "3",
        "--tls-ca",
        "/etc/certs/ca.pem",
        "--tls-cert",
        "/etc/certs/client.pem",
        "--tls-key",
        "/etc/certs/client.key",
        "--tls-server-name",
        "mesh.example",
        "--tls-pinned-peer",
        "abcd",
        "--ws-header",
        "Authorization=Bearer secret",
        "--reconnect-base-ms",
        "50",
        "--reconnect-max-ms",
        "800",
    ])
    .unwrap();
    let cfg = build_connect_config(&cli).unwrap();
    assert_eq!(cfg.worker_id, "w-fly-1");
    assert_eq!(cfg.node_id, 7);
    assert_eq!(cfg.slots, 3);
    assert_eq!(cfg.reconnect_base_delay, Duration::from_millis(50));
    assert_eq!(cfg.reconnect_max_delay, Duration::from_millis(800));
    assert_eq!(
        cfg.ws_headers.get("Authorization").map(String::as_str),
        Some("Bearer secret")
    );
    let tls = cfg.tls.unwrap();
    assert_eq!(tls.ca.as_deref(), Some("/etc/certs/ca.pem"));
    assert_eq!(tls.cert.as_deref(), Some("/etc/certs/client.pem"));
    assert_eq!(tls.key.as_deref(), Some("/etc/certs/client.key"));
    assert_eq!(tls.server_name.as_deref(), Some("mesh.example"));
    assert_eq!(tls.pinned_peers, vec!["abcd".to_owned()]);
}

#[test]
fn build_connect_config_requires_connect_flag() {
    let cli = Cli::try_parse_from(["faber-corpus-worker"]).unwrap();
    assert!(build_connect_config(&cli).is_err());
}
