#[cfg(unix)]
use super::tests::{field, field_i64, field_str};
#[cfg(unix)]
use crate::channel::transport_tests::{make_test_pki, tls_map};
#[cfg(unix)]
use crate::{Arg, Reply, TEST_LOCK, serve};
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
#[test]
fn multihop_wss_bidirectional_stream_half_close_and_zero_copy_splice() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let pki = make_test_pki();
    let dir = tempfile::Builder::new()
        .prefix("fmesh-stream-wss-")
        .tempdir_in("/tmp")
        .unwrap();
    let auth = Arg::Map(vec![(
        "Authorization".to_owned(),
        Arg::Str("Bearer stream-secret".to_owned()),
    )]);

    // Node 0: wss:// relay hub with accept_peers = true.
    let relay_tls = tls_map(&pki.server_cert_pem, &pki.server_key_pem, "", "", &[]);
    let Reply::Int(h_relay) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(0),
            Arg::Str("wss://127.0.0.1:0/v0/mesh".into()),
            Arg::Str(String::new()),
            relay_tls,
            auth.clone(),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected relay handle");
    };
    let Reply::Str(relay_addr) = serve("faber:mesh/addr", &[Arg::Int(h_relay)])
        .unwrap()
        .unwrap()
    else {
        panic!("expected relay addr");
    };

    // Node 1 (worker) & Node 2 (caller) behind NAT on local Unix sockets, dialing Node 0 over wss://.
    let s1 = dir.path().join("n1.sock").to_string_lossy().into_owned();
    let s2 = dir.path().join("n2.sock").to_string_lossy().into_owned();
    let Reply::Int(h1) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(1),
            Arg::Str(s1),
            Arg::Str("@acme/svc:stream".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected h1");
    };
    let Reply::Int(h2) = serve(
        "faber:mesh/start_node",
        &[Arg::Int(2), Arg::Str(s2), Arg::Str(String::new())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected h2");
    };

    let cli_tls = tls_map("", "", &pki.ca_pem, "localhost", &[&pki.server_pin]);
    for h in [h1, h2] {
        assert_eq!(
            serve(
                "faber:mesh/add_link",
                &[
                    Arg::Int(h),
                    Arg::Int(0),
                    Arg::Str(relay_addr.clone()),
                    cli_tls.clone(),
                    auth.clone(),
                ],
            )
            .unwrap()
            .unwrap(),
            Reply::Bool(true)
        );
    }
    assert!(wait_mesh_route(h2, "@acme/svc:stream", 2, 0));

    // Caller opens a bidirectional stream, sends 2 follow-up chunks, then half-closes (`finish_send`).
    let Reply::Int(stream_id) = serve(
        "faber:mesh/open",
        &[
            Arg::Int(h2),
            Arg::Str("@acme/svc:stream".into()),
            Arg::Str("open-payload".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream_id");
    };
    serve(
        "faber:mesh/send",
        &[
            Arg::Int(h2),
            Arg::Int(stream_id),
            Arg::Str("chunk-a".into()),
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/send",
        &[
            Arg::Int(h2),
            Arg::Int(stream_id),
            Arg::Str("chunk-b".into()),
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/finish_send",
        &[Arg::Int(h2), Arg::Int(stream_id)],
    )
    .unwrap()
    .unwrap();

    // Sending after finish_send must fail cleanly.
    assert!(
        serve(
            "faber:mesh/send",
            &[Arg::Int(h2), Arg::Int(stream_id), Arg::Str("late".into())],
        )
        .unwrap()
        .is_err()
    );

    // Worker receives request (single_reply=false), both sends, and inbound_done.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut in_id: Option<i64> = None;
    let mut got_sends = Vec::new();
    let mut got_in_done = false;
    while !got_in_done && Instant::now() < deadline {
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h1), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                match field_str(&ev, "kind") {
                    Some("request") => {
                        assert_eq!(field(&ev, "single_reply"), Some(&Reply::Bool(false)));
                        assert_eq!(field_str(&ev, "payload"), Some("open-payload"));
                        assert_eq!(field_i64(&ev, "hops"), Some(2));
                        in_id = field_i64(&ev, "in_id");
                    }
                    Some("inbound_send") => {
                        assert_eq!(field_i64(&ev, "in_id"), in_id);
                        got_sends.push(field_str(&ev, "payload").unwrap().to_owned());
                    }
                    Some("inbound_done") => {
                        assert_eq!(field_i64(&ev, "in_id"), in_id);
                        got_in_done = true;
                    }
                    _ => {}
                }
            }
        }
    }
    let in_id = in_id.expect("worker never received stream open");
    assert_eq!(got_sends, vec!["chunk-a".to_owned(), "chunk-b".to_owned()]);
    assert!(got_in_done, "worker never received client half-close Done");

    // Critical check: Node 0 MUST still hold the splice alive after client half-close Done.
    let mid_stats = serve("faber:mesh/stats", &[Arg::Int(h_relay)])
        .unwrap()
        .unwrap();
    assert_eq!(field_i64(&mid_stats, "active_splices"), Some(1));

    // Worker streams 5 chunks back and finishes the stream.
    for i in 1..=5 {
        let tok = format!("tok-{i}");
        assert_eq!(
            serve(
                "faber:mesh/push_item",
                &[Arg::Int(h1), Arg::Int(in_id), Arg::Str(tok)],
            )
            .unwrap()
            .unwrap(),
            Reply::Bool(true)
        );
    }
    serve("faber:mesh/finish", &[Arg::Int(h1), Arg::Int(in_id)])
        .unwrap()
        .unwrap();

    // Caller receives all 5 chunks in order followed by terminal `done`.
    let mut got_items = Vec::new();
    let mut got_done = false;
    while !got_done && Instant::now() < deadline {
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h2), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                match field_str(&ev, "kind") {
                    Some("item") if field_i64(&ev, "stream_id") == Some(stream_id) => {
                        assert_eq!(field_i64(&ev, "hops"), Some(2));
                        got_items.push(field_str(&ev, "data").unwrap().to_owned());
                    }
                    Some("done") if field_i64(&ev, "stream_id") == Some(stream_id) => {
                        assert_eq!(field_i64(&ev, "hops"), Some(2));
                        got_done = true;
                    }
                    _ => {}
                }
            }
        }
    }
    assert_eq!(got_items, vec!["tok-1", "tok-2", "tok-3", "tok-4", "tok-5"]);
    assert!(got_done, "caller never received terminal stream done");

    // Verify Node 0 released the splice cleanly after responder Done.
    let end_stats = serve("faber:mesh/stats", &[Arg::Int(h_relay)])
        .unwrap()
        .unwrap();
    assert_eq!(field_i64(&end_stats, "active_splices"), Some(0));
    assert_eq!(field_i64(&end_stats, "local_served"), Some(0));
    assert!(field_i64(&end_stats, "transit_forwarded").unwrap_or(0) >= 10);

    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn multihop_ws_stream_window_update_flow_control_and_cancel_cleanup() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-stream-fc-")
        .tempdir_in("/tmp")
        .unwrap();

    // Node 0: ws:// relay with accept_peers = true.
    let Reply::Int(h_relay) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(0),
            Arg::Str("ws://127.0.0.1:0/relay".into()),
            Arg::Str(String::new()),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected relay");
    };
    let Reply::Str(relay_addr) = serve("faber:mesh/addr", &[Arg::Int(h_relay)])
        .unwrap()
        .unwrap()
    else {
        panic!("expected addr");
    };

    let s1 = dir.path().join("p1.sock").to_string_lossy().into_owned();
    let s2 = dir.path().join("p2.sock").to_string_lossy().into_owned();
    let Reply::Int(h1) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(1),
            Arg::Str(s1),
            Arg::Str("@fc/bulk:stream".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected h1");
    };
    let Reply::Int(h2) = serve(
        "faber:mesh/start_node",
        &[Arg::Int(2), Arg::Str(s2), Arg::Str(String::new())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected h2");
    };
    for h in [h1, h2] {
        serve(
            "faber:mesh/add_link",
            &[Arg::Int(h), Arg::Int(0), Arg::Str(relay_addr.clone())],
        )
        .unwrap()
        .unwrap();
    }
    assert!(wait_mesh_route(h2, "@fc/bulk:stream", 2, 0));

    // Stream 24 x 64 KiB = 1.5 MiB (> 1 MiB initial credit window), forcing multi-hop
    // WindowUpdate credit grants across transit Node 0.
    let Reply::Int(sid) = serve(
        "faber:mesh/open",
        &[Arg::Int(h2), Arg::Str("@fc/bulk:stream".into()), Arg::Nil],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream_id");
    };

    let deadline = Instant::now() + Duration::from_secs(6);
    let mut in_id: Option<i64> = None;
    while in_id.is_none() && Instant::now() < deadline {
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h1), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                if field_str(&ev, "kind") == Some("request") {
                    in_id = field_i64(&ev, "in_id");
                }
            }
        }
    }
    let in_id = in_id.expect("server never saw bulk stream open");

    let total_chunks = 24usize;
    let chunk_bytes = 64 * 1024;
    let mut sent = 0usize;
    let mut saw_backpressure = false;
    let mut received = 0usize;
    let mut got_done = false;

    while !got_done && Instant::now() < deadline {
        if sent < total_chunks {
            let marker = u8::try_from(sent).unwrap();
            let buf = vec![marker; chunk_bytes];
            let Reply::Bool(ok) = serve(
                "faber:mesh/push_item",
                &[Arg::Int(h1), Arg::Int(in_id), Arg::Bytes(buf)],
            )
            .unwrap()
            .unwrap() else {
                panic!("expected bool");
            };
            if ok {
                sent += 1;
                if sent == total_chunks {
                    serve("faber:mesh/finish", &[Arg::Int(h1), Arg::Int(in_id)])
                        .unwrap()
                        .unwrap();
                }
                continue;
            }
            saw_backpressure = true;
        }
        // Drain client events so WindowUpdate grants flow back across Node 0 to Node 1.
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h2), Arg::Int(20), Arg::Int(8)],
        ) {
            for ev in evs {
                match field_str(&ev, "kind") {
                    Some("item") if field_i64(&ev, "stream_id") == Some(sid) => {
                        let Some(Reply::Bytes(b)) = field(&ev, "data") else {
                            panic!("expected bytes item");
                        };
                        assert_eq!(b.len(), chunk_bytes);
                        assert_eq!(b[0], u8::try_from(received).unwrap());
                        received += 1;
                    }
                    Some("done") if field_i64(&ev, "stream_id") == Some(sid) => {
                        got_done = true;
                    }
                    _ => {}
                }
            }
        }
    }
    assert!(
        saw_backpressure,
        "expected credit backpressure past 1 MiB window"
    );
    assert_eq!(sent, total_chunks);
    assert_eq!(received, total_chunks);
    assert!(got_done);

    // Mid-stream client cancel tears down transit splice and delivers inbound_cancel.
    let Reply::Int(sid2) = serve(
        "faber:mesh/open",
        &[Arg::Int(h2), Arg::Str("@fc/bulk:stream".into()), Arg::Nil],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected sid2");
    };
    let mut in_id2: Option<i64> = None;
    while in_id2.is_none() && Instant::now() < deadline {
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h1), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                if field_str(&ev, "kind") == Some("request") {
                    in_id2 = field_i64(&ev, "in_id");
                }
            }
        }
    }
    let in_id2 = in_id2.expect("server never saw second stream open");
    serve("faber:mesh/close", &[Arg::Int(h2), Arg::Int(sid2)])
        .unwrap()
        .unwrap();
    let mut got_cancel = false;
    while !got_cancel && Instant::now() < deadline {
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h1), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                if field_str(&ev, "kind") == Some("inbound_cancel")
                    && field_i64(&ev, "in_id") == Some(in_id2)
                {
                    got_cancel = true;
                }
            }
        }
    }
    assert!(
        got_cancel,
        "server never received inbound_cancel after client close"
    );
    let st = serve("faber:mesh/stats", &[Arg::Int(h_relay)])
        .unwrap()
        .unwrap();
    assert_eq!(field_i64(&st, "active_splices"), Some(0));

    // Link drop mid-stream notifies client with `error` (`peer_disconnected`) and clears splice.
    let Reply::Int(sid3) = serve(
        "faber:mesh/open",
        &[Arg::Int(h2), Arg::Str("@fc/bulk:stream".into()), Arg::Nil],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected sid3");
    };
    let mut saw_open3 = false;
    while !saw_open3 && Instant::now() < deadline {
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h1), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                if field_str(&ev, "kind") == Some("request") {
                    saw_open3 = true;
                }
            }
        }
    }
    assert!(saw_open3);
    serve("faber:mesh/drop_link", &[Arg::Int(h1), Arg::Int(0)])
        .unwrap()
        .unwrap();
    let mut got_disc_err = false;
    while !got_disc_err && Instant::now() < deadline {
        if let Some(Ok(Reply::List(evs))) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h2), Arg::Int(20), Arg::Int(16)],
        ) {
            for ev in evs {
                if field_str(&ev, "kind") == Some("error")
                    && field_i64(&ev, "stream_id") == Some(sid3)
                    && field_str(&ev, "error") == Some("peer_disconnected")
                {
                    got_disc_err = true;
                }
            }
        }
    }
    assert!(
        got_disc_err,
        "client never received peer_disconnected on mid-stream drop"
    );

    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn local_loopback_mesh_streaming_roundtrip() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let Reply::Int(h) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(7),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Str("@local/echo:stream".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected handle");
    };

    let Reply::Int(sid) = serve(
        "faber:mesh/open",
        &[
            Arg::Int(h),
            Arg::Str("@local/echo:stream".into()),
            Arg::Str("open-0".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected sid");
    };
    serve(
        "faber:mesh/send",
        &[Arg::Int(h), Arg::Int(sid), Arg::Str("msg-1".into())],
    )
    .unwrap()
    .unwrap();
    serve("faber:mesh/finish_send", &[Arg::Int(h), Arg::Int(sid)])
        .unwrap()
        .unwrap();

    let Reply::List(evs) = serve(
        "faber:mesh/next_events",
        &[Arg::Int(h), Arg::Int(50), Arg::Int(16)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected evs");
    };
    let in_id = evs
        .iter()
        .find(|e| field_str(e, "kind") == Some("request"))
        .and_then(|e| field_i64(e, "in_id"))
        .unwrap();
    assert!(evs.iter().any(|e| {
        field_str(e, "kind") == Some("inbound_send") && field_str(e, "payload") == Some("msg-1")
    }));
    assert!(
        evs.iter()
            .any(|e| field_str(e, "kind") == Some("inbound_done"))
    );

    assert_eq!(
        serve(
            "faber:mesh/push_item",
            &[Arg::Int(h), Arg::Int(in_id), Arg::Str("out-1".into())],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    serve("faber:mesh/finish", &[Arg::Int(h), Arg::Int(in_id)])
        .unwrap()
        .unwrap();

    let Reply::List(evs2) = serve(
        "faber:mesh/next_events",
        &[Arg::Int(h), Arg::Int(50), Arg::Int(16)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected evs2");
    };
    assert!(evs2.iter().any(|e| {
        field_str(e, "kind") == Some("item")
            && field_i64(e, "stream_id") == Some(sid)
            && field_str(e, "data") == Some("out-1")
    }));
    assert!(evs2.iter().any(|e| {
        field_str(e, "kind") == Some("done") && field_i64(e, "stream_id") == Some(sid)
    }));

    crate::mesh::reset_handles();
}
