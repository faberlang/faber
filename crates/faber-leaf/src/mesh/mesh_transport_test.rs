#[cfg(unix)]
use super::tests::{field, field_i64, field_str};
#[cfg(unix)]
use crate::channel::transport_tests::{make_test_pki, tls_map};
#[cfg(unix)]
use crate::{Arg, LeafErrorKind, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
fn wait_mesh_route(handle: i64, route: &str, want_hops: i64, want_nh: i64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Some(Ok(Reply::Map(doc))) = serve("faber:mesh/routes", &[Arg::Int(handle)])
            && let Some((_, Reply::List(rows))) = doc.iter().find(|(k, _)| k == "routes")
        {
            for row in rows {
                if field_str(row, "route") == Some(route)
                    && field_i64(row, "hops") == Some(want_hops)
                    && field_i64(row, "next_hop") == Some(want_nh)
                {
                    return true;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    false
}

#[cfg(unix)]
fn start_and_addr(id: i64, endpoint: &str, route: &str, tls: Option<Arg>) -> (i64, String) {
    let mut args = vec![
        Arg::Int(id),
        Arg::Str(endpoint.to_owned()),
        Arg::Str(route.to_owned()),
    ];
    if let Some(cfg) = tls {
        args.push(cfg);
    }
    let Reply::Int(handle) = serve("faber:mesh/start_node", &args).unwrap().unwrap() else {
        panic!("expected node handle");
    };
    let Reply::Str(addr) = serve("faber:mesh/addr", &[Arg::Int(handle)])
        .unwrap()
        .unwrap()
    else {
        panic!("expected bound addr");
    };
    (handle, addr)
}

#[cfg(unix)]
fn link_nodes(h_a: i64, id_a: i64, addr_a: &str, h_b: i64, id_b: i64, addr_b: &str) {
    assert_eq!(
        serve(
            "faber:mesh/add_link",
            &[Arg::Int(h_a), Arg::Int(id_b), Arg::Str(addr_b.to_owned())],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    assert_eq!(
        serve(
            "faber:mesh/add_link",
            &[Arg::Int(h_b), Arg::Int(id_a), Arg::Str(addr_a.to_owned())],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
}

#[cfg(unix)]
#[test]
fn three_node_tcp_mesh_converges_splices_and_heals() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    // Diamond over ephemeral TCP loopback ports: n0 -- n1 -- n3 and n0 -- n2 -- n3.
    let (h0, a0) = start_and_addr(0, "tcp://127.0.0.1:0", "@tcp/n-0:work", None);
    let (h1, a1) = start_and_addr(1, "tcp://127.0.0.1:0", "@tcp/n-1:work", None);
    let (h2, a2) = start_and_addr(2, "tcp://127.0.0.1:0", "@tcp/n-2:work", None);
    let (h3, a3) = start_and_addr(3, "tcp://127.0.0.1:0", "@tcp/n-3:work", None);
    assert!(a0.starts_with("tcp://127.0.0.1:") && !a0.ends_with(":0"));

    link_nodes(h0, 0, &a0, h1, 1, &a1);
    link_nodes(h1, 1, &a1, h3, 3, &a3);
    link_nodes(h0, 0, &a0, h2, 2, &a2);
    link_nodes(h2, 2, &a2, h3, 3, &a3);

    assert!(wait_mesh_route(h0, "@tcp/n-3:work", 2, 1));

    // Send 128 KiB payload across n0 -> n1 -> n3.
    let blob: Vec<u8> = (0..(128 * 1024))
        .map(|i| u8::try_from(i % 239).unwrap())
        .collect();
    serve(
        "faber:mesh/call_async",
        &[
            Arg::Int(h0),
            Arg::Int(11),
            Arg::Str("@tcp/n-3:work".into()),
            Arg::Bytes(blob.clone()),
        ],
    )
    .unwrap()
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut got_ok = false;
    while !got_ok && Instant::now() < deadline {
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h3), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                if field_str(&ev, "kind") == Some("request") {
                    let in_id = field_i64(&ev, "in_id").unwrap();
                    let Reply::Bytes(body) = field(&ev, "payload").unwrap() else {
                        panic!("expected bytes payload");
                    };
                    serve(
                        "faber:mesh/reply",
                        &[Arg::Int(h3), Arg::Int(in_id), Arg::Bytes(body.clone())],
                    )
                    .unwrap()
                    .unwrap();
                }
            }
        }
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h0), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                if field_str(&ev, "kind") == Some("reply") && field_i64(&ev, "req_id") == Some(11) {
                    assert_eq!(field(&ev, "ok"), Some(&Reply::Bool(true)));
                    assert_eq!(field_i64(&ev, "hops"), Some(2));
                    assert_eq!(field(&ev, "data"), Some(&Reply::Bytes(blob.clone())));
                    got_ok = true;
                }
            }
        }
    }
    assert!(got_ok, "TCP 2-hop RPC timed out");

    // Transit router n1 forwarded both directions without waking application events.
    let st1 = serve("faber:mesh/stats", &[Arg::Int(h1)]).unwrap().unwrap();
    assert!(field_i64(&st1, "transit_forwarded").unwrap_or(0) >= 2);
    assert_eq!(field_i64(&st1, "local_served"), Some(0));

    // Drop n1-n3 link -> mesh heals onto n2.
    serve("faber:mesh/drop_link", &[Arg::Int(h1), Arg::Int(3)])
        .unwrap()
        .unwrap();
    serve("faber:mesh/drop_link", &[Arg::Int(h3), Arg::Int(1)])
        .unwrap()
        .unwrap();
    assert!(wait_mesh_route(h0, "@tcp/n-3:work", 2, 2));

    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn three_node_mtls_mesh_with_pinned_certs_splices_and_rejects_untrusted_peer() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let pki = make_test_pki();

    // Fail-closed checks: tls:// without TlsConfig, and TlsConfig on tcp://.
    let no_tls_err = serve(
        "faber:mesh/start_node",
        &[Arg::Int(0), Arg::Str("tls://127.0.0.1:0".into())],
    )
    .unwrap();
    assert_eq!(
        no_tls_err.unwrap_err().kind(),
        LeafErrorKind::InvalidArgument
    );

    let tls_on_tcp_err = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(0),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Nil,
            tls_map(
                &pki.server_cert_pem,
                &pki.server_key_pem,
                &pki.ca_pem,
                "",
                &[],
            ),
        ],
    )
    .unwrap();
    assert_eq!(
        tls_on_tcp_err.unwrap_err().kind(),
        LeafErrorKind::InvalidArgument
    );

    // 3-node chain over mTLS with SHA-256 certificate pinning + PEM files on disk for n0
    // and inline PEM in memory for n1 and n2 (verifying both loading paths).
    let dir = tempfile::Builder::new()
        .prefix("fmesh-mtls-")
        .tempdir_in("/tmp")
        .unwrap();
    let cert_file = dir.path().join("node.pem");
    let key_file = dir.path().join("node.key");
    let ca_file = dir.path().join("ca.pem");
    std::fs::write(&cert_file, &pki.server_cert_pem).unwrap();
    std::fs::write(&key_file, &pki.server_key_pem).unwrap();
    std::fs::write(&ca_file, &pki.ca_pem).unwrap();

    let all_pins = [pki.server_pin.as_str(), pki.client_pin.as_str()];
    // n0 dials n1 (`tls://127.0.0.1:...`) using automatic IP SAN matching (empty server_name);
    // n1 dials n2 using explicit DNS `server_name = "server.faber.test"` matching n2's DNS SAN.
    let tls_from_files = tls_map(
        &cert_file.to_string_lossy(),
        &key_file.to_string_lossy(),
        &ca_file.to_string_lossy(),
        "",
        &all_pins,
    );
    let tls_inline_1 = tls_map(
        &pki.client_cert_pem,
        &pki.client_key_pem,
        &pki.ca_pem,
        "server.faber.test",
        &all_pins,
    );
    let tls_inline_2 = tls_map(
        &pki.server_cert_pem,
        &pki.server_key_pem,
        &pki.ca_pem,
        "",
        &all_pins,
    );

    let (h0, a0) = start_and_addr(0, "tls://127.0.0.1:0", "@mtls/n-0:op", Some(tls_from_files));
    let (h1, a1) = start_and_addr(1, "tls://127.0.0.1:0", "@mtls/n-1:op", Some(tls_inline_1));
    let (h2, a2) = start_and_addr(2, "tls://127.0.0.1:0", "@mtls/n-2:op", Some(tls_inline_2));
    assert!(a0.starts_with("tls://127.0.0.1:"));

    // Also start a rogue node with a cert from a different CA; it must NEVER converge into n2.
    let rogue_tls = tls_map(
        &pki.rogue_cert_pem,
        &pki.rogue_key_pem,
        &pki.ca_pem,
        "server.faber.test",
        &[],
    );
    let (h_rogue, a_rogue) =
        start_and_addr(9, "tls://127.0.0.1:0", "@mtls/rogue:op", Some(rogue_tls));

    link_nodes(h0, 0, &a0, h1, 1, &a1);
    link_nodes(h1, 1, &a1, h2, 2, &a2);
    // Even if n2 mistakenly adds rogue as a desired peer, mTLS must block the rogue handshake.
    link_nodes(h2, 2, &a2, h_rogue, 9, &a_rogue);

    assert!(
        wait_mesh_route(h0, "@mtls/n-2:op", 2, 1),
        "mTLS 3-node chain failed to converge"
    );

    // Send an RPC across 2 mTLS hops (n0 -> n1 -> n2).
    serve(
        "faber:mesh/call_async",
        &[
            Arg::Int(h0),
            Arg::Int(77),
            Arg::Str("@mtls/n-2:op".into()),
            Arg::Str("secret-tensor-job".into()),
        ],
    )
    .unwrap()
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut got_reply = false;
    while !got_reply && Instant::now() < deadline {
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h2), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                if field_str(&ev, "kind") == Some("request") {
                    let in_id = field_i64(&ev, "in_id").unwrap();
                    assert_eq!(field_str(&ev, "payload"), Some("secret-tensor-job"));
                    serve(
                        "faber:mesh/reply",
                        &[
                            Arg::Int(h2),
                            Arg::Int(in_id),
                            Arg::Str("mtls-verified-ok".into()),
                        ],
                    )
                    .unwrap()
                    .unwrap();
                }
            }
        }
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h0), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                if field_str(&ev, "kind") == Some("reply") && field_i64(&ev, "req_id") == Some(77) {
                    assert_eq!(field(&ev, "ok"), Some(&Reply::Bool(true)));
                    assert_eq!(field_i64(&ev, "hops"), Some(2));
                    assert_eq!(field_str(&ev, "data"), Some("mtls-verified-ok"));
                    got_reply = true;
                }
            }
        }
    }
    assert!(got_reply, "mTLS 2-hop RPC timed out");

    // Verify transit node n1 forwarded both frames and rogue node 9 never joined the routing table.
    let st1 = serve("faber:mesh/stats", &[Arg::Int(h1)]).unwrap().unwrap();
    assert!(field_i64(&st1, "transit_forwarded").unwrap_or(0) >= 2);
    assert_eq!(field_i64(&st1, "local_served"), Some(0));

    let Reply::Map(r0) = serve("faber:mesh/routes", &[Arg::Int(h0)])
        .unwrap()
        .unwrap()
    else {
        panic!("expected routes map");
    };
    let Reply::List(rows) = r0
        .iter()
        .find(|(k, _)| k == "routes")
        .map(|(_, v)| v)
        .unwrap()
    else {
        panic!("expected routes list");
    };
    assert!(
        rows.iter()
            .all(|row| field_str(row, "route") != Some("@mtls/rogue:op")),
        "rogue CA node must never appear in mTLS mesh routing table"
    );

    crate::mesh::reset_handles();
}
