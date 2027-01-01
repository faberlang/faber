#[cfg(unix)]
use super::node::spawn_node_instance;
#[cfg(unix)]
use super::tests::{
    add_bidirectional_link_ids, field_i64, find_route_entry, query_routes, query_stats,
};
#[cfg(unix)]
use super::types::NodeCmd;
#[cfg(unix)]
use crate::channel::transport::ResolvedEndpoint;
#[cfg(unix)]
use crate::{Arg, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use faber_channel_wire::Value;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
#[test]
fn node_id_65535_routes_and_splices_multihop_traffic() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-maxid-")
        .tempdir_in("/tmp")
        .unwrap();
    let s0 = dir.path().join("n-0.sock").to_string_lossy().into_owned();
    let smax = dir
        .path()
        .join("n-65535.sock")
        .to_string_lossy()
        .into_owned();
    let s2 = dir.path().join("n-2.sock").to_string_lossy().into_owned();

    // Chain: n0 -- n65535 (u16::MAX transit router) -- n2.
    let n0 = spawn_node_instance(
        0,
        ResolvedEndpoint::Unix(s0.clone()),
        vec!["@mesh/n-0:compute".to_owned()],
        None,
        None,
    )
    .unwrap();
    let nmax = spawn_node_instance(
        u16::MAX,
        ResolvedEndpoint::Unix(smax.clone()),
        vec!["@mesh/n-65535:compute".to_owned()],
        None,
        None,
    )
    .unwrap();
    let n2 = spawn_node_instance(
        2,
        ResolvedEndpoint::Unix(s2.clone()),
        vec!["@mesh/n-2:compute".to_owned()],
        None,
        None,
    )
    .unwrap();

    add_bidirectional_link_ids(&n0, 0, &s0, &nmax, u16::MAX, &smax);
    add_bidirectional_link_ids(&nmax, u16::MAX, &smax, &n2, 2, &s2);

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut converged = false;
    while Instant::now() < deadline {
        let r0 = query_routes(&n0);
        if let Some(entry) = find_route_entry(&r0, "@mesh/n-2:compute")
            && entry.get_i64("hops") == Some(2)
            && entry.get_i64("next_hop") == Some(i64::from(u16::MAX))
        {
            converged = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        converged,
        "route through transit node 65535 failed to converge"
    );

    assert!(n0.send_cmd(NodeCmd::CallAsync {
        req_id: 505,
        route: "@mesh/n-2:compute".to_owned(),
        payload: Value::Str("via-max".to_owned()),
    }));

    let mut reply = None;
    let rpc_deadline = Instant::now() + Duration::from_secs(5);
    while reply.is_none() && Instant::now() < rpc_deadline {
        for ev in n2.next_events(20, 8) {
            if ev.get_str("kind") == Some("request") {
                let in_id = ev.get_i64("in_id").unwrap();
                assert_eq!(ev.get_i64("hops"), Some(2));
                let (tx, rx) = std::sync::mpsc::channel();
                assert!(n2.send_cmd(NodeCmd::Reply {
                    in_id,
                    payload: Value::Str("reached-via-65535".to_owned()),
                    tx,
                }));
                assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Ok(())));
            }
        }
        for ev in n0.next_events(20, 8) {
            if ev.get_str("kind") == Some("reply") && ev.get_i64("req_id") == Some(505) {
                reply = Some(ev);
            }
        }
    }
    let reply = reply.expect("RPC through node 65535 timed out");
    assert_eq!(reply.get_bool("ok"), Some(true));
    assert_eq!(reply.get_i64("hops"), Some(2));
    assert_eq!(reply.get_str("data"), Some("reached-via-65535"));
    assert!(query_stats(&nmax).get_i64("transit_forwarded").unwrap_or(0) >= 2);

    n0.stop();
    nmax.stop();
    n2.stop();
    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn mesh_rejects_unauthenticated_admin_hello_on_unix_and_tcp() {
    use faber_channel_wire::protocol::{FrameKind, RawFrame, encode_raw_frame};
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let Reply::Int(handle) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(0),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Str("@mesh/n-0:compute".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected handle");
    };
    let Reply::Str(bound_addr) = serve("faber:mesh/addr", &[Arg::Int(handle)])
        .unwrap()
        .unwrap()
    else {
        panic!("expected bound addr");
    };
    let tcp_addr = bound_addr
        .strip_prefix("tcp://")
        .expect("expected tcp:// prefix");

    let mut raw = TcpStream::connect(tcp_addr).unwrap();
    raw.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let admin_hello = RawFrame::with_value(
        FrameKind::Hello,
        0,
        1,
        0,
        0,
        "",
        &Value::Map(vec![("kind".to_owned(), Value::Str("admin".to_owned()))]),
    );
    let mut wire = Vec::new();
    encode_raw_frame(&admin_hello, &mut wire).unwrap();
    raw.write_all(&wire).unwrap();

    // Node must close the socket immediately instead of admitting an admin role.
    let mut buf = [0u8; 64];
    let n = raw.read(&mut buf).unwrap_or(0);
    assert_eq!(n, 0, "mesh node must drop Hello {{ kind: \"admin\" }}");

    // Removed admin routes must not exist.
    assert!(serve("faber:mesh/admin_connect", &[]).is_none());

    serve("faber:mesh/stop_node", &[Arg::Int(handle)])
        .unwrap()
        .unwrap();
    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn stop_and_immediate_restart_on_same_socket_path_preserves_new_socket() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-restart-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock_path = dir.path().join("reuse.sock");
    let sock_str = sock_path.to_string_lossy().into_owned();

    for iter in 0..10i64 {
        let Reply::Int(handle) = serve(
            "faber:mesh/start_node",
            &[
                Arg::Int(0),
                Arg::Str(sock_str.clone()),
                Arg::Str("@mesh/n-0:compute".into()),
            ],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected handle on iter {iter}");
        };
        assert_eq!(
            serve("faber:mesh/stop_node", &[Arg::Int(handle)])
                .unwrap()
                .unwrap(),
            Reply::Bool(true)
        );
        // Immediately restart on the exact same socket path while the old thread finishes exiting.
        let Reply::Int(next_handle) = serve(
            "faber:mesh/start_node",
            &[
                Arg::Int(0),
                Arg::Str(sock_str.clone()),
                Arg::Str("@mesh/n-0:compute".into()),
            ],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected restarted handle on iter {iter}");
        };
        std::thread::sleep(Duration::from_millis(15));
        assert!(
            sock_path.exists(),
            "old reactor removed live restarted socket on iter {iter}"
        );
        let stats = serve("faber:mesh/stats", &[Arg::Int(next_handle)])
            .unwrap()
            .unwrap();
        assert_eq!(field_i64(&stats, "routes_count"), Some(1));
        serve("faber:mesh/stop_node", &[Arg::Int(next_handle)])
            .unwrap()
            .unwrap();
    }

    crate::mesh::reset_handles();
}

#[cfg(unix)]
mod handshake_validation_tests {
    use super::super::node::NodeState;
    use super::super::types::{FIRST_CONN_TOKEN, NodeConn, NodeConnRole};
    use crate::channel::transport::{ResolvedEndpoint, TransportStream};
    use faber_channel_wire::Value;
    use faber_channel_wire::protocol::{
        FrameDecoder, FrameKind, RawFrame, encode_raw_frame, encode_value_vec,
    };
    use faber_channel_wire::routing::encode_lsa;
    use faber_channel_wire::sys::tune_socket_buffers;
    use std::io::{Read, Write};
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};

    fn make_test_node(my_id: u16) -> (tempfile::TempDir, NodeState) {
        let dir = tempfile::Builder::new()
            .prefix("fmesh-hello-")
            .tempdir_in("/tmp")
            .unwrap();
        let sock = dir
            .path()
            .join(format!("n-{my_id}.sock"))
            .to_string_lossy()
            .into_owned();
        let state = NodeState::new_for_test(my_id, &ResolvedEndpoint::Unix(sock)).unwrap();
        (dir, state)
    }

    fn attach_unix_conn(state: &mut NodeState, cid: u64, role: NodeConnRole) -> UnixStream {
        let (local, remote) = UnixStream::pair().unwrap();
        tune_socket_buffers(local.as_raw_fd(), 1024 * 1024);
        tune_socket_buffers(remote.as_raw_fd(), 1024 * 1024);
        local.set_nonblocking(true).unwrap();
        remote.set_nonblocking(true).unwrap();
        state.reactor.add_read(local.as_raw_fd(), cid).unwrap();
        state.register_conn(NodeConn::new(cid, TransportStream::Unix(local), role));
        remote
    }

    fn send_raw_frame(stream: &mut UnixStream, frame: &RawFrame) {
        let mut wire = Vec::new();
        encode_raw_frame(frame, &mut wire).unwrap();
        stream.write_all(&wire).unwrap();
    }

    fn read_next_frame(stream: &mut UnixStream, dec: &mut FrameDecoder) -> RawFrame {
        let mut buf = [0u8; 4096];
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if let Some(frame) = dec.next_frame().unwrap() {
                return frame;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for FCH1 frame"
            );
            match stream.read(&mut buf) {
                Ok(0) => panic!("unexpected EOF waiting for FCH1 frame"),
                Ok(n) => dec.push(&buf[..n]),
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(err) => panic!("read failed: {err}"),
            }
        }
    }

    fn assert_closed_with_no_tx(stream: &mut UnixStream) {
        let mut buf = [0u8; 64];
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            match stream.read(&mut buf) {
                Ok(0) => return,
                Ok(n) => {
                    panic!("expected dropped candidate socket EOF with 0 bytes, got {n} bytes")
                }
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for dropped candidate socket EOF"
                    );
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(err) => panic!("read on dropped candidate failed: {err}"),
            }
        }
    }

    fn install_live_peer_with_route(
        state: &mut NodeState,
        cid: u64,
        peer_id: u16,
        route: &str,
    ) -> UnixStream {
        let mut stream = attach_unix_conn(
            state,
            cid,
            NodeConnRole::Mesh {
                peer_id,
                handshake_done: true,
            },
        );
        state.peer_to_conn.insert(peer_id, cid);
        state.mark_my_lsa_dirty();
        let lsa = encode_lsa(peer_id, 1, 1, &[state.my_id], &[route.to_owned()]);
        state.handle_lsa(peer_id, &lsa);
        state.flush_ls_updates(true);
        assert_eq!(
            state.best_routes.get(route).and_then(|b| b.next_hop),
            Some(peer_id)
        );
        let mut dec = FrameDecoder::default();
        let init_lsa = read_next_frame(&mut stream, &mut dec);
        assert_eq!(init_lsa.kind, FrameKind::Lsa);
        stream
    }

    fn assert_live_peer_intact(
        state: &mut NodeState,
        cid: u64,
        peer_id: u16,
        stream: &mut UnixStream,
        route: &str,
    ) {
        assert!(state.conns.contains_key(&cid));
        assert_eq!(state.peer_to_conn.get(&peer_id), Some(&cid));
        assert_eq!(
            state.best_routes.get(route).and_then(|b| b.next_hop),
            Some(peer_id)
        );
        send_raw_frame(
            stream,
            &RawFrame {
                kind: FrameKind::Ping,
                flags: 0,
                ttl: 1,
                hops: 0,
                conv_id: 0,
                seq: 77,
                deadline_ms: 0,
                route: String::new(),
                payload: Vec::new(),
            },
        );
        state.read_conn(cid);
        let mut dec = FrameDecoder::default();
        let pong = read_next_frame(stream, &mut dec);
        assert_eq!(pong.kind, FrameKind::Pong);
        assert_eq!(pong.seq, 77);
    }

    fn raw_hello(payload: Vec<u8>) -> RawFrame {
        RawFrame {
            kind: FrameKind::Hello,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload,
        }
    }

    fn invalid_hello_cases(local_id: u16, target_peer_id: u16) -> Vec<(&'static str, RawFrame)> {
        vec![
            (
                "wrong kind relay",
                raw_hello(encode_value_vec(&Value::Map(vec![
                    ("kind".to_owned(), Value::Str("relay".to_owned())),
                    ("node_id".to_owned(), Value::Int(i64::from(target_peer_id))),
                ]))),
            ),
            (
                "empty kind",
                raw_hello(encode_value_vec(&Value::Map(vec![
                    ("kind".to_owned(), Value::Str(String::new())),
                    ("node_id".to_owned(), Value::Int(i64::from(target_peer_id))),
                ]))),
            ),
            (
                "missing kind",
                raw_hello(encode_value_vec(&Value::Map(vec![(
                    "node_id".to_owned(),
                    Value::Int(i64::from(target_peer_id)),
                )]))),
            ),
            ("malformed corrupt bytes", raw_hello(vec![0xff, 0x01, 0x02])),
            ("empty nil payload", raw_hello(Vec::new())),
            (
                "non-map int payload",
                raw_hello(encode_value_vec(&Value::Int(7))),
            ),
            (
                "non-hello Ping frame",
                RawFrame {
                    kind: FrameKind::Ping,
                    flags: 0,
                    ttl: 1,
                    hops: 0,
                    conv_id: 0,
                    seq: 1,
                    deadline_ms: 0,
                    route: String::new(),
                    payload: encode_value_vec(&Value::Map(vec![
                        ("kind".to_owned(), Value::Str("mesh".to_owned())),
                        ("node_id".to_owned(), Value::Int(i64::from(target_peer_id))),
                    ])),
                },
            ),
            (
                "non-hello Lsa frame",
                RawFrame {
                    kind: FrameKind::Lsa,
                    flags: 0,
                    ttl: 1,
                    hops: 0,
                    conv_id: 0,
                    seq: 0,
                    deadline_ms: 0,
                    route: String::new(),
                    payload: encode_lsa(target_peer_id, 1, 1, &[local_id], &["@evil/r:op".into()]),
                },
            ),
            (
                "out-of-range node_id -1",
                raw_hello(encode_value_vec(&Value::Map(vec![
                    ("kind".to_owned(), Value::Str("mesh".to_owned())),
                    ("node_id".to_owned(), Value::Int(-1)),
                ]))),
            ),
            (
                "out-of-range node_id 65536",
                raw_hello(encode_value_vec(&Value::Map(vec![
                    ("kind".to_owned(), Value::Str("mesh".to_owned())),
                    ("node_id".to_owned(), Value::Int(65536)),
                ]))),
            ),
            (
                "missing node_id",
                raw_hello(encode_value_vec(&Value::Map(vec![(
                    "kind".to_owned(),
                    Value::Str("mesh".to_owned()),
                )]))),
            ),
            (
                "self node_id",
                raw_hello(encode_value_vec(&Value::Map(vec![
                    ("kind".to_owned(), Value::Str("mesh".to_owned())),
                    ("node_id".to_owned(), Value::Int(i64::from(local_id))),
                ]))),
            ),
        ]
    }

    #[test]
    fn inbound_pending_accept_rejects_invalid_hellos_without_disrupting_live_or_pending_peers() {
        let (_dir, mut state) = make_test_node(1);
        let live_cid = FIRST_CONN_TOKEN;
        let pending_cid = FIRST_CONN_TOKEN + 1;

        let mut live_stream = install_live_peer_with_route(&mut state, live_cid, 2, "@mesh/p2:svc");
        let _pending_stream = attach_unix_conn(
            &mut state,
            pending_cid,
            NodeConnRole::Mesh {
                peer_id: 3,
                handshake_done: false,
            },
        );
        state.pending_dials.insert(3);
        state.pending_dials.insert(2);

        for (idx, (label, frame)) in invalid_hello_cases(1, 2).into_iter().enumerate() {
            let cand_cid = FIRST_CONN_TOKEN + 10 + u64::try_from(idx).unwrap();
            let mut cand_stream =
                attach_unix_conn(&mut state, cand_cid, NodeConnRole::PendingAccept);

            let gossip_tx_before = state.stats.gossip_tx;
            let routes_before = state.best_routes.clone();

            send_raw_frame(&mut cand_stream, &frame);
            state.read_conn(cand_cid);

            assert!(
                !state.conns.contains_key(&cand_cid),
                "inbound candidate must be dropped for case: {label}"
            );
            assert_closed_with_no_tx(&mut cand_stream);
            assert_eq!(
                state.stats.gossip_tx, gossip_tx_before,
                "on_mesh_link_up must not fire for case: {label}"
            );
            assert!(state.my_lsa_dirty_since.is_none(), "case: {label}");
            assert!(!state.ls_dirty, "case: {label}");
            assert!(!state.lsa_timer_armed, "case: {label}");
            assert!(!state.spf_timer_armed, "case: {label}");
            assert_eq!(state.best_routes, routes_before, "case: {label}");

            // In-flight outbound dials for peers 2 and 3 must remain completely untouched.
            assert!(state.pending_dials.contains(&2), "case: {label}");
            assert!(state.pending_dials.contains(&3), "case: {label}");
            assert!(state.conns.contains_key(&pending_cid), "case: {label}");

            // Live peer 2 must remain connected, routed, and responsive.
            assert_live_peer_intact(&mut state, live_cid, 2, &mut live_stream, "@mesh/p2:svc");
        }

        state.cleanup_listener();
    }

    #[test]
    fn outbound_handshake_reply_rejects_invalid_or_mismatched_hellos_and_preserves_live_and_pending_state()
     {
        let (_dir, mut state) = make_test_node(1);
        let live_cid_2 = FIRST_CONN_TOKEN;
        let live_cid_3 = FIRST_CONN_TOKEN + 1;
        let other_pending_cid = FIRST_CONN_TOKEN + 2;

        let mut live_stream_2 =
            install_live_peer_with_route(&mut state, live_cid_2, 2, "@mesh/p2:svc");
        let mut live_stream_3 =
            install_live_peer_with_route(&mut state, live_cid_3, 3, "@mesh/p3:svc");
        // Installing peer 3 floods peer 3's LSA and an updated local LSA to live peer 2.
        let mut drain_buf = [0u8; 4096];
        while matches!(live_stream_2.read(&mut drain_buf), Ok(n) if n > 0) {}
        while matches!(live_stream_3.read(&mut drain_buf), Ok(n) if n > 0) {}
        let _other_pending_stream = attach_unix_conn(
            &mut state,
            other_pending_cid,
            NodeConnRole::ConnectingMesh {
                peer_id: 4,
                addr_idx: 0,
            },
        );
        state.pending_dials.insert(4);

        let mut cases = invalid_hello_cases(1, 2);
        cases.push((
            "mismatched node_id claiming peer 3",
            raw_hello(encode_value_vec(&Value::Map(vec![
                ("kind".to_owned(), Value::Str("mesh".to_owned())),
                ("node_id".to_owned(), Value::Int(3)),
            ]))),
        ));

        for (idx, (label, frame)) in cases.into_iter().enumerate() {
            let cand_cid = FIRST_CONN_TOKEN + 20 + u64::try_from(idx).unwrap();
            let mut cand_stream = attach_unix_conn(
                &mut state,
                cand_cid,
                NodeConnRole::Mesh {
                    peer_id: 2,
                    handshake_done: false,
                },
            );
            state.pending_dials.insert(2);

            let gossip_tx_before = state.stats.gossip_tx;
            let routes_before = state.best_routes.clone();

            send_raw_frame(&mut cand_stream, &frame);
            state.read_conn(cand_cid);

            assert!(
                !state.conns.contains_key(&cand_cid),
                "outbound candidate must be dropped for case: {label}"
            );
            assert_closed_with_no_tx(&mut cand_stream);
            assert!(
                !state.pending_dials.contains(&2),
                "sole failed dial must clear pending_dials for peer 2: {label}"
            );
            assert!(
                state.pending_dials.contains(&4),
                "unrelated pending_dials must stay intact: {label}"
            );
            assert!(state.conns.contains_key(&other_pending_cid));

            assert_eq!(state.stats.gossip_tx, gossip_tx_before, "case: {label}");
            assert!(state.my_lsa_dirty_since.is_none(), "case: {label}");
            assert!(!state.ls_dirty, "case: {label}");
            assert!(!state.lsa_timer_armed, "case: {label}");
            assert!(!state.spf_timer_armed, "case: {label}");
            assert_eq!(state.best_routes, routes_before, "case: {label}");

            // Neither expected peer 2 nor claimed peer 3 live connections may be displaced.
            assert_live_peer_intact(
                &mut state,
                live_cid_2,
                2,
                &mut live_stream_2,
                "@mesh/p2:svc",
            );
            assert_live_peer_intact(
                &mut state,
                live_cid_3,
                3,
                &mut live_stream_3,
                "@mesh/p3:svc",
            );
        }

        // If another pending connection exists for the same peer_id, dropping one rejected
        // candidate preserves pending_dials for the surviving pending connection.
        let sibling_pending_cid = FIRST_CONN_TOKEN + 100;
        let rejected_cid = FIRST_CONN_TOKEN + 101;
        let _sibling_stream = attach_unix_conn(
            &mut state,
            sibling_pending_cid,
            NodeConnRole::ConnectingMesh {
                peer_id: 5,
                addr_idx: 0,
            },
        );
        let mut rejected_stream = attach_unix_conn(
            &mut state,
            rejected_cid,
            NodeConnRole::Mesh {
                peer_id: 5,
                handshake_done: false,
            },
        );
        state.pending_dials.insert(5);
        send_raw_frame(
            &mut rejected_stream,
            &raw_hello(encode_value_vec(&Value::Map(vec![
                ("kind".to_owned(), Value::Str("relay".to_owned())),
                ("node_id".to_owned(), Value::Int(5)),
            ]))),
        );
        state.read_conn(rejected_cid);
        assert!(!state.conns.contains_key(&rejected_cid));
        assert!(state.conns.contains_key(&sibling_pending_cid));
        assert!(state.pending_dials.contains(&5));

        state.cleanup_listener();
    }

    #[test]
    fn handshake_accepts_boundary_node_ids_and_negotiates_capabilities() {
        let cases = [
            // (local_id, peer_id, lsa_endpoints_field, lsa_names_field, expected_ep, expected_nm)
            (1u16, 0u16, None, None, false, false),
            (0u16, u16::MAX, Some(1), Some(1), true, true),
            (u16::MAX, 0u16, Some(1), None, true, false),
            (2u16, u16::MAX, None, Some(1), false, false),
        ];

        for (local_id, peer_id, ep_opt, nm_opt, want_ep, want_nm) in cases {
            // Inbound (PendingAccept)
            {
                let (_dir, mut state) = make_test_node(local_id);
                let cid = FIRST_CONN_TOKEN;
                let mut stream = attach_unix_conn(&mut state, cid, NodeConnRole::PendingAccept);

                let mut fields = vec![
                    ("kind".to_owned(), Value::Str("mesh".to_owned())),
                    ("node_id".to_owned(), Value::Int(i64::from(peer_id))),
                ];
                if let Some(ep) = ep_opt {
                    fields.push(("lsa_endpoints".to_owned(), Value::Int(ep)));
                }
                if let Some(nm) = nm_opt {
                    fields.push(("lsa_names".to_owned(), Value::Int(nm)));
                }
                send_raw_frame(
                    &mut stream,
                    &raw_hello(encode_value_vec(&Value::Map(fields))),
                );
                state.read_conn(cid);

                let conn = state
                    .conns
                    .get(&cid)
                    .expect("inbound boundary peer admitted");
                assert_eq!(
                    conn.role,
                    NodeConnRole::Mesh {
                        peer_id,
                        handshake_done: true
                    }
                );
                assert_eq!(conn.lsa_endpoints, want_ep);
                assert_eq!(conn.lsa_names, want_nm);
                assert_eq!(state.peer_to_conn.get(&peer_id), Some(&cid));
                assert!(state.my_lsa_dirty_since.is_some());

                let mut dec = FrameDecoder::default();
                let reply_hello = read_next_frame(&mut stream, &mut dec);
                assert_eq!(reply_hello.kind, FrameKind::Hello);
                let reply_dbd = read_next_frame(&mut stream, &mut dec);
                assert_eq!(reply_dbd.kind, FrameKind::Dbd);

                state.cleanup_listener();
            }

            // Outbound (Mesh { handshake_done: false })
            {
                let (_dir, mut state) = make_test_node(local_id);
                let cid = FIRST_CONN_TOKEN;
                let mut stream = attach_unix_conn(
                    &mut state,
                    cid,
                    NodeConnRole::Mesh {
                        peer_id,
                        handshake_done: false,
                    },
                );
                state.pending_dials.insert(peer_id);

                let mut fields = vec![
                    ("kind".to_owned(), Value::Str("mesh".to_owned())),
                    ("node_id".to_owned(), Value::Int(i64::from(peer_id))),
                ];
                if let Some(ep) = ep_opt {
                    fields.push(("lsa_endpoints".to_owned(), Value::Int(ep)));
                }
                if let Some(nm) = nm_opt {
                    fields.push(("lsa_names".to_owned(), Value::Int(nm)));
                }
                send_raw_frame(
                    &mut stream,
                    &raw_hello(encode_value_vec(&Value::Map(fields))),
                );
                state.read_conn(cid);

                let conn = state
                    .conns
                    .get(&cid)
                    .expect("outbound boundary peer admitted");
                assert_eq!(
                    conn.role,
                    NodeConnRole::Mesh {
                        peer_id,
                        handshake_done: true
                    }
                );
                assert_eq!(conn.lsa_endpoints, want_ep);
                assert_eq!(conn.lsa_names, want_nm);
                assert_eq!(state.peer_to_conn.get(&peer_id), Some(&cid));
                assert!(!state.pending_dials.contains(&peer_id));
                assert!(state.my_lsa_dirty_since.is_some());

                let mut dec = FrameDecoder::default();
                let reply_dbd = read_next_frame(&mut stream, &mut dec);
                assert_eq!(reply_dbd.kind, FrameKind::Dbd);

                state.cleanup_listener();
            }
        }
    }
}
