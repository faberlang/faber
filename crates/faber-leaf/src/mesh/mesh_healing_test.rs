#[cfg(unix)]
use super::node::spawn_node_instance;
#[cfg(unix)]
use super::tests::{
    add_bidirectional_link, drop_bidirectional_link, field_i64, field_str, find_route_entry,
    query_routes, query_stats,
};
#[cfg(unix)]
use super::types::NodeCmd;
#[cfg(unix)]
use crate::channel::transport::ResolvedEndpoint;
#[cfg(unix)]
use crate::{Arg, LeafErrorKind, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use faber_channel_wire::Value;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
#[test]
fn link_erasure_tears_down_inflight_splice_without_leaks_and_heals_via_alternate_path() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-heal-")
        .tempdir_in("/tmp")
        .unwrap();
    // Diamond topology:
    //   n0 -- n1 -- n3  (primary 2-hop path; n1 < n2 tie-break picks n1 first)
    //   n0 -- n2 -- n3  (alternate 2-hop path)
    let mut nodes = Vec::new();
    let mut socks = Vec::new();
    for id in 0..4usize {
        let sock = dir
            .path()
            .join(format!("d-{id}.sock"))
            .to_string_lossy()
            .into_owned();
        let route = format!("@mesh/n-{id}:compute");
        let handle = spawn_node_instance(
            u16::try_from(id).unwrap(),
            ResolvedEndpoint::Unix(sock.clone()),
            vec![route],
            None,
            None,
        )
        .unwrap();
        nodes.push(handle);
        socks.push(sock);
    }

    add_bidirectional_link(&nodes, &socks, 0, 1);
    add_bidirectional_link(&nodes, &socks, 1, 3);
    add_bidirectional_link(&nodes, &socks, 0, 2);
    add_bidirectional_link(&nodes, &socks, 2, 3);

    // Wait for n0 -> n3 to converge with next_hop == n1 (2 hops).
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut initial_ready = false;
    while Instant::now() < deadline {
        let r0 = query_routes(&nodes[0]);
        if let Some(entry) = find_route_entry(&r0, "@mesh/n-3:compute")
            && entry.get_i64("hops") == Some(2)
            && entry.get_i64("next_hop") == Some(1)
        {
            initial_ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(initial_ready, "diamond initial convergence failed");

    // Start an in-flight call n0 -> n1 -> n3 and hold it on n3 (do not reply yet).
    assert!(nodes[0].send_cmd(NodeCmd::CallAsync {
        req_id: 101,
        route: "@mesh/n-3:compute".to_owned(),
        payload: Value::Str("hold".to_owned()),
    }));
    let mut n3_saw_req = false;
    let req_deadline = Instant::now() + Duration::from_secs(3);
    while !n3_saw_req && Instant::now() < req_deadline {
        for ev in nodes[3].next_events(20, 8) {
            if ev.get_str("kind") == Some("request") {
                n3_saw_req = true;
            }
        }
    }
    assert!(n3_saw_req, "n3 did not receive held request");
    assert_eq!(query_stats(&nodes[1]).get_i64("active_splices"), Some(1));

    // Sever link n1 -- n3 while the splice is live.
    drop_bidirectional_link(&nodes, 1, 3);

    // In-flight caller n0 must receive `peer_disconnected` cleanly, and n1 must have 0 leaked splices.
    let mut saw_disconnect = false;
    let err_deadline = Instant::now() + Duration::from_secs(3);
    while !saw_disconnect && Instant::now() < err_deadline {
        for ev in nodes[0].next_events(20, 8) {
            if ev.get_str("kind") == Some("reply")
                && ev.get_i64("req_id") == Some(101)
                && ev.get_bool("ok") == Some(false)
                && ev.get_str("error") == Some("peer_disconnected")
            {
                saw_disconnect = true;
            }
        }
    }
    assert!(
        saw_disconnect,
        "in-flight call was not notified of link drop"
    );
    assert_eq!(query_stats(&nodes[1]).get_i64("active_splices"), Some(0));

    // Wait for LSDB healing: n0 must automatically reroute `@mesh/n-3:compute` via n2!
    let heal_deadline = Instant::now() + Duration::from_secs(5);
    let mut healed = false;
    while Instant::now() < heal_deadline {
        let r0 = query_routes(&nodes[0]);
        if let Some(entry) = find_route_entry(&r0, "@mesh/n-3:compute")
            && entry.get_i64("hops") == Some(2)
            && entry.get_i64("next_hop") == Some(2)
        {
            healed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(healed, "mesh failed to heal via alternate n2 path");

    // Verify a follow-up RPC succeeds over the healed path n0 -> n2 -> n3.
    assert!(nodes[0].send_cmd(NodeCmd::CallAsync {
        req_id: 102,
        route: "@mesh/n-3:compute".to_owned(),
        payload: Value::Str("after-heal".to_owned()),
    }));
    let mut healed_reply = None;
    let follow_deadline = Instant::now() + Duration::from_secs(5);
    while healed_reply.is_none() && Instant::now() < follow_deadline {
        for ev in nodes[3].next_events(20, 8) {
            if ev.get_str("kind") == Some("request") {
                let in_id = ev.get_i64("in_id").unwrap();
                let (tx, rx) = std::sync::mpsc::channel();
                assert!(nodes[3].send_cmd(NodeCmd::Reply {
                    in_id,
                    payload: Value::Str("healed-ok".to_owned()),
                    tx,
                }));
                assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Ok(())));
            }
        }
        for ev in nodes[0].next_events(20, 8) {
            if ev.get_str("kind") == Some("reply") && ev.get_i64("req_id") == Some(102) {
                healed_reply = Some(ev);
            }
        }
    }
    let reply = healed_reply.expect("healed call did not complete");
    assert_eq!(reply.get_bool("ok"), Some(true));
    assert_eq!(reply.get_i64("hops"), Some(2));
    assert_eq!(reply.get_str("data"), Some("healed-ok"));
    assert_eq!(query_stats(&nodes[2]).get_i64("active_splices"), Some(0));

    for node in &nodes {
        node.stop();
    }
    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn leaf_dispatch_roundtrip_and_safe_socket_bind() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-leaf-")
        .tempdir_in("/tmp")
        .unwrap();

    // Refuse binding over an existing regular file.
    let regular = dir.path().join("keep.sock");
    std::fs::write(&regular, b"do-not-delete").unwrap();
    let err = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(0),
            Arg::Str(regular.to_string_lossy().into_owned()),
            Arg::Str("@mesh/local:echo".into()),
        ],
    )
    .unwrap()
    .unwrap_err();
    assert_eq!(err.kind(), LeafErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(&regular).unwrap(), b"do-not-delete");

    // Start local node via handle-based leaf routes and verify loopback + reply + reply_error + stats + admin.
    let sock = dir.path().join("node0.sock");
    let sock_str = sock.to_string_lossy().into_owned();
    let Reply::Int(handle) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(0),
            Arg::Str(sock_str.clone()),
            Arg::Str("@mesh/local:echo,@mesh/local:fail".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected Reply::Int handle from start_node");
    };
    assert!(handle > 0);

    serve(
        "faber:mesh/call_async",
        &[
            Arg::Int(handle),
            Arg::Int(1),
            Arg::Str("@mesh/local:echo".into()),
            Arg::Str("ping".into()),
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/call_async",
        &[
            Arg::Int(handle),
            Arg::Int(2),
            Arg::Str("@mesh/local:fail".into()),
            Arg::Nil,
        ],
    )
    .unwrap()
    .unwrap();

    let mut saw_ok = false;
    let mut saw_err = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while (!saw_ok || !saw_err) && Instant::now() < deadline {
        let Reply::List(evs) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(handle), Arg::Int(50), Arg::Int(32)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected list");
        };
        for ev in evs {
            match field_str(&ev, "kind") {
                Some("request") => {
                    let in_id = field_i64(&ev, "in_id").unwrap();
                    if field_str(&ev, "route") == Some("@mesh/local:echo") {
                        serve(
                            "faber:mesh/reply",
                            &[Arg::Int(handle), Arg::Int(in_id), Arg::Str("pong".into())],
                        )
                        .unwrap()
                        .unwrap();
                    } else {
                        serve(
                            "faber:mesh/reply_error",
                            &[Arg::Int(handle), Arg::Int(in_id), Arg::Str("boom".into())],
                        )
                        .unwrap()
                        .unwrap();
                    }
                }
                Some("reply") if field_i64(&ev, "req_id") == Some(1) => {
                    assert_eq!(field_str(&ev, "data"), Some("pong"));
                    saw_ok = true;
                }
                Some("reply") if field_i64(&ev, "req_id") == Some(2) => {
                    assert_eq!(field_str(&ev, "error"), Some("boom"));
                    saw_err = true;
                }
                _ => {}
            }
        }
    }
    assert!(saw_ok && saw_err);

    let stats = serve("faber:mesh/stats", &[Arg::Int(handle)])
        .unwrap()
        .unwrap();
    assert_eq!(field_i64(&stats, "routes_count"), Some(2));
    assert_eq!(
        serve("faber:mesh/addr", &[Arg::Int(handle)])
            .unwrap()
            .unwrap(),
        Reply::Str(sock_str)
    );
    assert_eq!(
        serve("faber:mesh/stop_node", &[Arg::Int(handle)])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );
    assert!(!sock.exists());

    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn uturn_guard_and_ttl_zero_reject_loops_cleanly() {
    use faber_channel_wire::protocol::{
        FLAG_END_STREAM, FrameDecoder, FrameKind, RawFrame, decode_value, encode_raw_frame,
        encode_value_vec,
    };
    use faber_channel_wire::routing::encode_lsa;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::mpsc;

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-loop-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("n-1.sock").to_string_lossy().into_owned();
    let node = spawn_node_instance(
        1,
        ResolvedEndpoint::Unix(sock.clone()),
        vec!["@mesh/n-1:local".to_owned()],
        None,
        None,
    )
    .unwrap();

    // Register peer 0 as desired on node 1 so our raw peer 0 socket is admitted.
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::AddLink {
        peer_id: 0,
        target: ResolvedEndpoint::Unix(dir.path().join("n-0.sock").to_string_lossy().into_owned(),),
        tls: None,
        headers: Vec::new(),
        tx,
    }));
    assert!(rx.recv().unwrap().unwrap());

    let mut raw = UnixStream::connect(&sock).unwrap();
    raw.set_read_timeout(Some(Duration::from_secs(3))).unwrap();

    let send_frame = |stream: &mut UnixStream, frame: &RawFrame| {
        let mut wire = Vec::new();
        encode_raw_frame(frame, &mut wire).unwrap();
        stream.write_all(&wire).unwrap();
    };

    // Complete mesh handshake as peer 0 and advertise `@mesh/n-0:back` with symmetric edge [1].
    send_frame(
        &mut raw,
        &RawFrame::with_value(
            FrameKind::Hello,
            0,
            1,
            0,
            0,
            "",
            &Value::Map(vec![
                ("kind".to_owned(), Value::Str("mesh".to_owned())),
                ("node_id".to_owned(), Value::Int(0)),
            ]),
        ),
    );
    let lsa = RawFrame {
        kind: FrameKind::Lsa,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: 0,
        deadline_ms: 0,
        route: String::new(),
        payload: encode_lsa(0, 1, 1, &[1], &["@mesh/n-0:back".to_owned()]),
    };
    send_frame(&mut raw, &lsa);

    // Wait for node 1 to learn `@mesh/n-0:back` via peer 0.
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if find_route_entry(&query_routes(&node), "@mesh/n-0:back").is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }

    // 1. Send Open for `@mesh/n-0:back` FROM peer 0 -> best route exits via peer 0 -> U-turn guard -> `no_route`.
    send_frame(
        &mut raw,
        &RawFrame {
            kind: FrameKind::Open,
            flags: FLAG_END_STREAM,
            ttl: 8,
            hops: 1,
            conv_id: 1,
            seq: 0,
            deadline_ms: 0,
            route: "@mesh/n-0:back".to_owned(),
            payload: encode_value_vec(&Value::Nil),
        },
    );
    // 2. Send Open with ttl == 0 -> `ttl_exceeded`.
    send_frame(
        &mut raw,
        &RawFrame {
            kind: FrameKind::Open,
            flags: FLAG_END_STREAM,
            ttl: 0,
            hops: 1,
            conv_id: 3,
            seq: 0,
            deadline_ms: 0,
            route: "@mesh/n-0:back".to_owned(),
            payload: encode_value_vec(&Value::Nil),
        },
    );

    let mut dec = FrameDecoder::default();
    let mut buf = [0u8; 4096];
    let mut err_uturn = None;
    let mut err_ttl = None;
    let rx_deadline = Instant::now() + Duration::from_secs(3);
    while (err_uturn.is_none() || err_ttl.is_none()) && Instant::now() < rx_deadline {
        let n = raw.read(&mut buf).unwrap();
        assert!(n > 0);
        dec.push(&buf[..n]);
        while let Some(frame) = dec.next_frame().unwrap() {
            if frame.kind == FrameKind::Error {
                let msg = decode_value(&frame.payload)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned));
                if frame.conv_id == 1 {
                    err_uturn = msg;
                } else if frame.conv_id == 3 {
                    err_ttl = msg;
                }
            }
        }
    }
    assert_eq!(err_uturn.as_deref(), Some("no_route"));
    assert_eq!(err_ttl.as_deref(), Some("ttl_exceeded"));
    assert_eq!(query_stats(&node).get_i64("ttl_exceeded"), Some(1));

    node.stop();
    crate::mesh::reset_handles();
}
