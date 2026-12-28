#[cfg(unix)]
use super::tests::{field_i64, field_str};
#[cfg(unix)]
use super::transport::{Endpoint, parse_endpoint};
#[cfg(unix)]
use crate::sha256::{Sha256, hex};
#[cfg(unix)]
use crate::{Arg, LeafErrorKind, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, KeyPair, SanType};
#[cfg(unix)]
use std::net::IpAddr;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
pub(crate) struct TestPki {
    pub ca_pem: String,
    pub server_cert_pem: String,
    pub server_key_pem: String,
    pub server_pin: String,
    pub client_cert_pem: String,
    pub client_key_pem: String,
    pub client_pin: String,
    pub rogue_cert_pem: String,
    pub rogue_key_pem: String,
}

#[cfg(unix)]
fn sha256_der_hex(der: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(der);
    hex(&h.finalize())
}

#[cfg(unix)]
fn issue_leaf(
    cn: &str,
    ca_cert: &rcgen::Certificate,
    ca_key: &KeyPair,
) -> (String, String, String) {
    let key = KeyPair::generate().unwrap();
    let mut params = CertificateParams::new(vec!["localhost".to_owned(), cn.to_owned()]).unwrap();
    params.distinguished_name.push(DnType::CommonName, cn);
    params
        .subject_alt_names
        .push(SanType::IpAddress(IpAddr::from([127, 0, 0, 1])));
    params
        .subject_alt_names
        .push(SanType::IpAddress(IpAddr::from([0, 0, 0, 0, 0, 0, 0, 1])));
    let cert = params.signed_by(&key, ca_cert, ca_key).unwrap();
    let pin = sha256_der_hex(cert.der().as_ref());
    (cert.pem(), key.serialize_pem(), pin)
}

#[cfg(unix)]
pub(crate) fn make_test_pki() -> TestPki {
    let ca_key = KeyPair::generate().unwrap();
    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca_params
        .distinguished_name
        .push(DnType::CommonName, "faber-test-ca");
    let ca_cert = ca_params.self_signed(&ca_key).unwrap();

    let (server_cert_pem, server_key_pem, server_pin) =
        issue_leaf("server.faber.test", &ca_cert, &ca_key);
    let (client_cert_pem, client_key_pem, client_pin) =
        issue_leaf("client.faber.test", &ca_cert, &ca_key);

    // Separate untrusted CA for negative authentication tests.
    let rogue_ca_key = KeyPair::generate().unwrap();
    let mut rogue_ca_params = CertificateParams::default();
    rogue_ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    rogue_ca_params
        .distinguished_name
        .push(DnType::CommonName, "rogue-ca");
    let rogue_ca = rogue_ca_params.self_signed(&rogue_ca_key).unwrap();
    let (rogue_cert_pem, rogue_key_pem, _) =
        issue_leaf("rogue.faber.test", &rogue_ca, &rogue_ca_key);

    TestPki {
        ca_pem: ca_cert.pem(),
        server_cert_pem,
        server_key_pem,
        server_pin,
        client_cert_pem,
        client_key_pem,
        client_pin,
        rogue_cert_pem,
        rogue_key_pem,
    }
}

#[cfg(unix)]
pub(crate) fn tls_map(cert: &str, key: &str, ca: &str, server_name: &str, pins: &[&str]) -> Arg {
    Arg::Map(vec![
        ("cert".to_owned(), Arg::Str(cert.to_owned())),
        ("key".to_owned(), Arg::Str(key.to_owned())),
        ("ca".to_owned(), Arg::Str(ca.to_owned())),
        ("server_name".to_owned(), Arg::Str(server_name.to_owned())),
        (
            "pinned_peers".to_owned(),
            Arg::Strs(pins.iter().map(|s| (*s).to_owned()).collect()),
        ),
    ])
}

#[cfg(unix)]
#[test]
fn parse_endpoint_accepts_unix_tcp_tls_ipv6_and_rejects_bad_inputs() {
    assert_eq!(
        parse_endpoint("/tmp/foo.sock").unwrap(),
        Endpoint::Unix("/tmp/foo.sock".to_owned())
    );
    assert_eq!(
        parse_endpoint("unix:///tmp/foo.sock").unwrap(),
        Endpoint::Unix("/tmp/foo.sock".to_owned())
    );
    assert_eq!(
        parse_endpoint("tcp://127.0.0.1:9000").unwrap(),
        Endpoint::Tcp {
            host: "127.0.0.1".to_owned(),
            port: 9000,
        }
    );
    assert_eq!(
        parse_endpoint("tcp://[::1]:0").unwrap(),
        Endpoint::Tcp {
            host: "::1".to_owned(),
            port: 0,
        }
    );
    assert_eq!(
        parse_endpoint("tls://node1.internal:7443").unwrap(),
        Endpoint::Tls {
            host: "node1.internal".to_owned(),
            port: 7443,
        }
    );
    assert!(parse_endpoint("").is_err());
    assert!(parse_endpoint("unix://").is_err());
    assert!(parse_endpoint("http://127.0.0.1:80").is_err());
    assert!(parse_endpoint("tcp://127.0.0.1").is_err());
    assert!(parse_endpoint("tcp://::1:9000").is_err());
    assert!(parse_endpoint("tcp://127.0.0.1:99999").is_err());
    assert!(parse_endpoint("tls://127.0.0.1:9000/extra").is_err());
}

#[cfg(unix)]
#[test]
fn channel_tcp_ephemeral_call_and_bidirectional_stream_roundtrip() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    assert_eq!(
        serve(
            "faber:channel/listen",
            &[
                Arg::Str("tcp_echo".into()),
                Arg::Str("tcp://127.0.0.1:0".into()),
                Arg::Bool(true),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    let Reply::Str(addr) = serve(
        "faber:channel/listener_addr",
        &[Arg::Str("tcp_echo".into())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected listener_addr string");
    };
    assert!(addr.starts_with("tcp://127.0.0.1:"));
    assert!(!addr.ends_with(":0"));

    assert_eq!(
        serve(
            "faber:channel/connect",
            &[Arg::Str("tcp_echo".into()), Arg::Str(addr.clone())],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    let caller = std::thread::spawn(move || {
        serve(
            "faber:channel/call",
            &[
                Arg::Str("tcp_echo".into()),
                Arg::Str("@tcp/svc:mul".into()),
                Arg::Int(21),
            ],
        )
        .unwrap()
        .unwrap()
    });

    let deadline = Instant::now() + Duration::from_secs(3);
    let mut handled = false;
    while !handled && Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(16)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected event list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open") {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let n = field_i64(&ev, "data").unwrap();
                serve("faber:channel/reply", &[Arg::Int(in_id), Arg::Int(n * 2)])
                    .unwrap()
                    .unwrap();
                handled = true;
            }
        }
    }
    assert!(handled);
    assert_eq!(caller.join().unwrap(), Reply::Int(42));

    // Also verify localhost multi-address resolution connects cleanly to IPv4 loopback.
    let port_str = addr.rsplit(':').next().unwrap();
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[
                Arg::Str("tcp_local".into()),
                Arg::Str(format!("tcp://localhost:{port_str}")),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    // Verify default_peer external-route fallback works transparently over TCP.
    serve(
        "faber:channel/set_default_peer",
        &[Arg::Str("tcp_echo".into())],
    )
    .unwrap()
    .unwrap();
    let fb_caller = std::thread::spawn(move || {
        crate::channel::call_default_peer("@tcp/svc:inc", &[Arg::Int(99)])
            .unwrap()
            .unwrap()
    });
    let fb_deadline = Instant::now() + Duration::from_secs(3);
    let mut fb_handled = false;
    while !fb_handled && Instant::now() < fb_deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(16)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected event list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open")
                && field_str(&ev, "route") == Some("@tcp/svc:inc")
            {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let n = field_i64(&ev, "data").unwrap();
                serve("faber:channel/reply", &[Arg::Int(in_id), Arg::Int(n + 1)])
                    .unwrap()
                    .unwrap();
                fb_handled = true;
            }
        }
    }
    assert!(fb_handled);
    assert_eq!(fb_caller.join().unwrap(), Reply::Int(100));

    // Verify IPv6 loopback listener bind + addr() + connect when host supports ::1.
    if let Some(Ok(Reply::Bool(true))) = serve(
        "faber:channel/listen",
        &[
            Arg::Str("tcp6".into()),
            Arg::Str("tcp://[::1]:0".into()),
            Arg::Bool(true),
        ],
    ) {
        let Reply::Str(v6_addr) = serve("faber:channel/listener_addr", &[Arg::Str("tcp6".into())])
            .unwrap()
            .unwrap()
        else {
            panic!("expected IPv6 listener_addr");
        };
        assert!(v6_addr.starts_with("tcp://[::1]:"));
        assert_eq!(
            serve(
                "faber:channel/connect",
                &[Arg::Str("tcp6".into()), Arg::Str(v6_addr)],
            )
            .unwrap()
            .unwrap(),
            Reply::Bool(true)
        );
    }

    assert_eq!(
        serve("faber:channel/stop_listen", &[Arg::Str("tcp_echo".into())])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );
    let missing = serve(
        "faber:channel/listener_addr",
        &[Arg::Str("tcp_echo".into())],
    )
    .unwrap();
    assert_eq!(missing.unwrap_err().kind(), LeafErrorKind::NotFound);

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn channel_tls_and_mtls_with_pinning_and_fail_closed_validation() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let pki = make_test_pki();

    // Fail-closed: TLS config on tcp:// must be rejected.
    let bad_listen = serve(
        "faber:channel/listen",
        &[
            Arg::Str("bad".into()),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Bool(true),
            Arg::Bool(false),
            tls_map(&pki.server_cert_pem, &pki.server_key_pem, "", "", &[]),
        ],
    )
    .unwrap();
    assert_eq!(
        bad_listen.unwrap_err().kind(),
        LeafErrorKind::InvalidArgument
    );

    // Fail-closed: tls:// listener without TlsConfig must be rejected.
    let missing_tls = serve(
        "faber:channel/listen",
        &[
            Arg::Str("bad2".into()),
            Arg::Str("tls://127.0.0.1:0".into()),
            Arg::Bool(true),
        ],
    )
    .unwrap();
    assert_eq!(
        missing_tls.unwrap_err().kind(),
        LeafErrorKind::InvalidArgument
    );

    // Bind an mTLS listener with inline PEM credentials + client cert pinning.
    let server_tls = tls_map(
        &pki.server_cert_pem,
        &pki.server_key_pem,
        &pki.ca_pem,
        "",
        &[&pki.client_pin],
    );
    assert_eq!(
        serve(
            "faber:channel/listen",
            &[
                Arg::Str("mtls_svc".into()),
                Arg::Str("tls://127.0.0.1:0".into()),
                Arg::Bool(true),
                Arg::Bool(false),
                server_tls,
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    let Reply::Str(addr) = serve(
        "faber:channel/listener_addr",
        &[Arg::Str("mtls_svc".into())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected tls:// bound addr");
    };
    assert!(addr.starts_with("tls://127.0.0.1:"));

    // 1. Valid mTLS client with matching server_name + server pin succeeds and completes RPC.
    let good_client_tls = tls_map(
        &pki.client_cert_pem,
        &pki.client_key_pem,
        &pki.ca_pem,
        "server.faber.test",
        &[&pki.server_pin],
    );
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[
                Arg::Str("mtls_peer".into()),
                Arg::Str(addr.clone()),
                good_client_tls,
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    let big_payload = vec![0x5Au8; 192 * 1024];
    let payload_for_caller = big_payload.clone();
    let caller = std::thread::spawn(move || {
        serve(
            "faber:channel/call",
            &[
                Arg::Str("mtls_peer".into()),
                Arg::Str("@mtls/svc:echo".into()),
                Arg::Bytes(payload_for_caller),
            ],
        )
        .unwrap()
        .unwrap()
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut handled = false;
    while !handled && Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(16)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected event list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open") {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let Reply::Map(rows) = &ev else {
                    panic!("expected map");
                };
                let Reply::Bytes(data) = rows
                    .iter()
                    .find(|(k, _)| k == "data")
                    .map(|(_, v)| v)
                    .unwrap()
                else {
                    panic!("expected bytes payload");
                };
                assert_eq!(data.len(), big_payload.len());
                serve(
                    "faber:channel/reply",
                    &[Arg::Int(in_id), Arg::Bytes(data.clone())],
                )
                .unwrap()
                .unwrap();
                handled = true;
            }
        }
    }
    assert!(handled, "mTLS server never received inbound_open");
    assert_eq!(caller.join().unwrap(), Reply::Bytes(big_payload));

    // 2. Client with wrong server pin fails synchronously during connect.
    let bad_pin = "0".repeat(64);
    let wrong_pin_tls = tls_map(
        &pki.client_cert_pem,
        &pki.client_key_pem,
        &pki.ca_pem,
        "server.faber.test",
        &[&bad_pin],
    );
    let pin_err = serve(
        "faber:channel/connect",
        &[
            Arg::Str("wrong_pin".into()),
            Arg::Str(addr.clone()),
            wrong_pin_tls,
        ],
    )
    .unwrap();
    assert!(pin_err.is_err(), "mismatched server pin must fail connect");

    // 3. Client trusting wrong CA fails synchronously during connect.
    let rogue_tls = tls_map(
        &pki.rogue_cert_pem,
        &pki.rogue_key_pem,
        &pki.rogue_cert_pem,
        "server.faber.test",
        &[],
    );
    let ca_err = serve(
        "faber:channel/connect",
        &[Arg::Str("rogue".into()), Arg::Str(addr.clone()), rogue_tls],
    )
    .unwrap();
    assert!(ca_err.is_err(), "untrusted CA must fail connect");

    // 4. Client with valid server CA but NO client cert is rejected by mTLS server.
    let no_client_cert_tls = tls_map("", "", &pki.ca_pem, "server.faber.test", &[]);
    let connect_res = serve(
        "faber:channel/connect",
        &[
            Arg::Str("no_cert".into()),
            Arg::Str(addr),
            no_client_cert_tls,
        ],
    )
    .unwrap();
    if connect_res.is_ok() {
        // In TLS 1.3 the client finishes its flight before receiving the server's
        // certificate_required alert, so the very first RPC must fail cleanly.
        let rpc_err = serve(
            "faber:channel/call",
            &[
                Arg::Str("no_cert".into()),
                Arg::Str("@mtls/svc:echo".into()),
                Arg::Int(1),
            ],
        )
        .unwrap();
        assert!(
            rpc_err.is_err(),
            "mTLS server must reject client without certificate"
        );
    }

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn stalled_listener_dns_resolver_does_not_block_existing_channel_traffic() {
    use super::dispatch::serve_listen_with_resolver;
    use super::transport::resolve_bind_endpoint;
    use std::sync::mpsc;

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    // Establish an active TCP channel connection before starting the slow listener resolve.
    assert_eq!(
        serve(
            "faber:channel/listen",
            &[
                Arg::Str("live".into()),
                Arg::Str("tcp://127.0.0.1:0".into()),
                Arg::Bool(true),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    let Reply::Str(live_addr) = serve("faber:channel/listener_addr", &[Arg::Str("live".into())])
        .unwrap()
        .unwrap()
    else {
        panic!("expected bound live_addr");
    };
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[Arg::Str("live".into()), Arg::Str(live_addr)],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    // Launch a concurrent listen whose resolver blocks until explicitly released.
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let slow_listener = std::thread::spawn(move || {
        serve_listen_with_resolver(
            &[
                Arg::Str("slow_dns".into()),
                Arg::Str("tcp://127.0.0.1:0".into()),
                Arg::Bool(true),
            ],
            |raw| {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                resolve_bind_endpoint(raw)
            },
        )
    });
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("slow resolver never entered");

    // While the slow listener resolver is stalled, existing channel RPC traffic must proceed
    // immediately on the shared reactor thread.
    let caller = std::thread::spawn(move || {
        serve(
            "faber:channel/call",
            &[
                Arg::Str("live".into()),
                Arg::Str("@tcp/live:ping".into()),
                Arg::Int(7),
            ],
        )
        .unwrap()
        .unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut served_live = false;
    while !served_live && Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(16)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected event list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open")
                && field_str(&ev, "route") == Some("@tcp/live:ping")
            {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let n = field_i64(&ev, "data").unwrap();
                serve("faber:channel/reply", &[Arg::Int(in_id), Arg::Int(n * 6)])
                    .unwrap()
                    .unwrap();
                served_live = true;
            }
        }
    }
    assert!(
        served_live,
        "stalled listener DNS resolution blocked existing channel traffic"
    );
    assert_eq!(caller.join().unwrap(), Reply::Int(42));

    // Unblock the slow resolver and verify the second listener binds cleanly afterward.
    release_tx.send(()).unwrap();
    assert_eq!(slow_listener.join().unwrap().unwrap(), Reply::Bool(true));
    let Reply::Str(slow_addr) = serve(
        "faber:channel/listener_addr",
        &[Arg::Str("slow_dns".into())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected slow_dns addr");
    };
    assert!(slow_addr.starts_with("tcp://127.0.0.1:"));

    crate::channel::reset_handles();
}
