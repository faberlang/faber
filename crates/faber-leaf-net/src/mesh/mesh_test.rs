#[cfg(unix)]
use super::node::spawn_node_instance;
#[cfg(unix)]
use super::types::{NodeCmd, NodeHandle};
#[cfg(unix)]
use crate::channel::transport::ResolvedEndpoint;
#[cfg(unix)]
use crate::{Reply, TEST_LOCK};
#[cfg(unix)]
use faber_channel_wire::Value;
#[cfg(unix)]
use std::sync::{Arc, mpsc};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
pub(super) fn field<'a>(reply: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

#[cfg(unix)]
pub(super) fn field_str<'a>(reply: &'a Reply, key: &str) -> Option<&'a str> {
    match field(reply, key)? {
        Reply::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

#[cfg(unix)]
pub(super) fn field_i64(reply: &Reply, key: &str) -> Option<i64> {
    match field(reply, key)? {
        Reply::Int(v) => Some(*v),
        _ => None,
    }
}

#[cfg(unix)]
pub(super) fn add_bidirectional_link(
    nodes: &[Arc<NodeHandle>],
    socks: &[String],
    a: usize,
    b: usize,
) {
    add_bidirectional_link_ids(
        &nodes[a],
        u16::try_from(a).unwrap(),
        &socks[a],
        &nodes[b],
        u16::try_from(b).unwrap(),
        &socks[b],
    );
}

#[cfg(unix)]
pub(super) fn add_bidirectional_link_ids(
    node_a: &Arc<NodeHandle>,
    id_a: u16,
    sock_a: &str,
    node_b: &Arc<NodeHandle>,
    id_b: u16,
    sock_b: &str,
) {
    let (tx_a, rx_a) = mpsc::channel();
    assert!(node_a.send_cmd(NodeCmd::AddLink {
        peer_id: id_b,
        target: ResolvedEndpoint::Unix(sock_b.to_owned()),
        tls: None,
        headers: Vec::new(),
        tx: tx_a,
    }));
    assert!(rx_a.recv().unwrap().unwrap());

    let (tx_b, rx_b) = mpsc::channel();
    assert!(node_b.send_cmd(NodeCmd::AddLink {
        peer_id: id_a,
        target: ResolvedEndpoint::Unix(sock_a.to_owned()),
        tls: None,
        headers: Vec::new(),
        tx: tx_b,
    }));
    assert!(rx_b.recv().unwrap().unwrap());
}

#[cfg(unix)]
pub(super) fn drop_bidirectional_link(nodes: &[Arc<NodeHandle>], a: usize, b: usize) {
    let (tx_a, rx_a) = mpsc::channel();
    assert!(nodes[a].send_cmd(NodeCmd::DropLink {
        peer_id: u16::try_from(b).unwrap(),
        tx: tx_a,
    }));
    rx_a.recv().ok();

    let (tx_b, rx_b) = mpsc::channel();
    assert!(nodes[b].send_cmd(NodeCmd::DropLink {
        peer_id: u16::try_from(a).unwrap(),
        tx: tx_b,
    }));
    rx_b.recv().ok();
}

#[cfg(unix)]
pub(super) fn query_routes(node: &NodeHandle) -> Value {
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::Routes { tx }));
    rx.recv().unwrap()
}

#[cfg(unix)]
pub(super) fn query_stats(node: &NodeHandle) -> Value {
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::Stats { tx }));
    rx.recv().unwrap()
}

#[cfg(unix)]
pub(super) fn find_route_entry<'a>(routes_val: &'a Value, route: &str) -> Option<&'a Value> {
    routes_val
        .get("routes")?
        .as_list()?
        .iter()
        .find(|row| row.get_str("route") == Some(route))
}

#[cfg(unix)]
#[test]
fn four_node_chain_converges_and_zero_copy_splices_large_payload() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-chain-")
        .tempdir_in("/tmp")
        .unwrap();
    let mut nodes = Vec::new();
    let mut socks = Vec::new();
    for id in 0..4usize {
        let sock = dir
            .path()
            .join(format!("n-{id}.sock"))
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
    add_bidirectional_link(&nodes, &socks, 1, 2);
    add_bidirectional_link(&nodes, &socks, 2, 3);

    // Wait for all 4 nodes to converge to exact chain topology.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut converged = false;
    while Instant::now() < deadline {
        let all_ready = (0..4).all(|id| {
            let r = query_routes(&nodes[id]);
            (0..4).all(|dst| {
                let want = i64::try_from(id.abs_diff(dst)).unwrap();
                find_route_entry(&r, &format!("@mesh/n-{dst}:compute"))
                    .and_then(|e| e.get_i64("hops"))
                    == Some(want)
            })
        });
        if all_ready {
            converged = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(converged, "4-node chain failed to converge");

    // Verify local stats/routes snapshot parity across every node in the chain.
    for (id, node) in nodes.iter().enumerate() {
        let st = query_stats(node);
        let expected_links = i64::from(u8::from(id > 0) + u8::from(id + 1 < 4));
        assert_eq!(st.get_i64("node_id"), Some(i64::try_from(id).unwrap()));
        assert_eq!(st.get_i64("routes_count"), Some(4));
        assert_eq!(st.get_i64("link_count"), Some(expected_links));
        assert_eq!(st.get_str("addr"), Some(socks[id].as_str()));
    }

    // Send a 128 KiB binary payload from n0 -> n3 across transit routers n1 and n2.
    let blob: Vec<u8> = (0..(128 * 1024))
        .map(|i| u8::try_from(i % 251).unwrap())
        .collect();
    assert!(nodes[0].send_cmd(NodeCmd::CallAsync {
        req_id: 77,
        route: "@mesh/n-3:compute".to_owned(),
        payload: Value::Bytes(blob.clone()),
    }));

    let mut served = false;
    let mut got_reply = None;
    let rpc_deadline = Instant::now() + Duration::from_secs(5);
    while got_reply.is_none() && Instant::now() < rpc_deadline {
        if !served {
            for ev in nodes[3].next_events(20, 16) {
                if ev.get_str("kind") == Some("request") {
                    let in_id = ev.get_i64("in_id").unwrap();
                    assert_eq!(ev.get_i64("hops"), Some(3));
                    let payload = ev.get("payload").cloned().unwrap();
                    assert_eq!(payload, Value::Bytes(blob.clone()));
                    let (tx, rx) = std::sync::mpsc::channel();
                    assert!(nodes[3].send_cmd(NodeCmd::Reply { in_id, payload, tx }));
                    assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Ok(())));
                    served = true;
                }
            }
        }
        for ev in nodes[0].next_events(20, 16) {
            if ev.get_str("kind") == Some("reply") && ev.get_i64("req_id") == Some(77) {
                got_reply = Some(ev);
            }
        }
    }
    assert!(served, "destination n3 never received 3-hop request");
    let reply = got_reply.expect("caller n0 never received 3-hop reply");
    assert_eq!(reply.get_bool("ok"), Some(true));
    assert_eq!(reply.get_i64("hops"), Some(3));
    assert_eq!(reply.get("data"), Some(&Value::Bytes(blob)));

    assert_eq!(nodes[1].next_events(0, 16), []);
    assert_eq!(nodes[2].next_events(0, 16), []);
    let s1 = query_stats(&nodes[1]);
    let s2 = query_stats(&nodes[2]);
    assert!(s1.get_i64("transit_forwarded").unwrap_or(0) >= 2);
    assert!(s2.get_i64("transit_forwarded").unwrap_or(0) >= 2);
    assert_eq!(s1.get_i64("local_served"), Some(0));
    assert_eq!(s2.get_i64("local_served"), Some(0));
    assert_eq!(s1.get_i64("active_splices"), Some(0));
    assert_eq!(s2.get_i64("active_splices"), Some(0));

    for node in &nodes {
        node.stop();
    }
    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn zero_copy_transit_mutates_header_in_place_without_copying_payload() {
    use super::wire::{MeshConn, ReadOutcome};
    use crate::channel::transport::TransportStream;
    use faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, RawFrame, encode_raw_frame};
    use faber_channel_wire::reactor::Reactor;
    use faber_channel_wire::sys::{set_nonblocking, tune_socket_buffers};
    use std::io::Write;
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixStream;

    // 1. Write 3 coalesced frames in a single write_all() syscall over an inbound socket pair.
    let (mut sender, receiver) = UnixStream::pair().unwrap();
    set_nonblocking(receiver.as_raw_fd()).unwrap();
    let mut rx_conn = MeshConn::new(1, TransportStream::Unix(receiver));

    let payloads = [
        vec![0xFF, 0xFE, 0xFD, 0x01, 0x02, 0x03],
        vec![0xAA; 1024],
        vec![0xDE, 0xAD, 0xBE, 0xEF, 0x42],
    ];
    let mut coalesced = Vec::new();
    for (idx, body) in payloads.iter().enumerate() {
        let frame = RawFrame {
            kind: FrameKind::Open,
            flags: FLAG_END_STREAM,
            ttl: 16,
            hops: 1,
            conv_id: u32::try_from(idx + 1).unwrap(),
            seq: 0,
            deadline_ms: 0,
            route: format!("@mesh/n-{idx}:raw"),
            payload: body.clone(),
        };
        encode_raw_frame(&frame, &mut coalesced).unwrap();
    }
    sender.write_all(&coalesced).unwrap();

    let mut packets = Vec::new();
    assert_eq!(
        rx_conn.read_packets_bounded(64 * 1024, &mut packets),
        ReadOutcome::Drained
    );
    assert_eq!(packets.len(), 3);

    // 2. Backpressure an outbound MeshConn so all 3 forwarded packets sit in `outbound`.
    let (writer, _peer) = UnixStream::pair().unwrap();
    set_nonblocking(writer.as_raw_fd()).unwrap();
    tune_socket_buffers(writer.as_raw_fd(), 4096);
    let mut reactor = Reactor::new().unwrap();
    let mut tx_conn = MeshConn::new(7, TransportStream::Unix(writer));

    let filler = RawFrame {
        kind: FrameKind::Item,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 999,
        seq: 0,
        deadline_ms: 0,
        route: String::new(),
        payload: vec![0xBB; 64 * 1024],
    };
    while tx_conn.pending_bytes() == 0 {
        assert!(tx_conn.queue_frame(&filler, &mut reactor));
    }

    // 3. Mutate each coalesced packet's header in-place and move its exact buffer into `tx_conn`.
    let mut expected_ptrs = Vec::new();
    for (idx, mut pkt) in packets.into_iter().enumerate() {
        let ptr_before = pkt.buffer_ptr();
        let next_conv = u32::try_from(100 + idx).unwrap();
        pkt.set_conv_id(next_conv);
        pkt.set_ttl(15);
        pkt.set_hops(2);
        assert_eq!(pkt.conv_id(), next_conv);
        assert_eq!(pkt.ttl(), 15);
        assert_eq!(pkt.hops(), 2);
        assert_eq!(pkt.payload(), payloads[idx].as_slice());
        assert_eq!(pkt.buffer_ptr(), ptr_before);
        expected_ptrs.push(ptr_before);
        assert!(tx_conn.queue_packet(pkt.into_bytes(), &mut reactor));
    }

    let queued_ptrs = tx_conn.queued_packet_ptrs();
    assert!(queued_ptrs.len() >= 3);
    assert_eq!(
        &queued_ptrs[queued_ptrs.len() - 3..],
        expected_ptrs.as_slice(),
        "every coalesced transit packet must forward with exact heap buffer ownership (zero copy)"
    );
}

#[cfg(unix)]
#[test]
fn anycast_selects_shortest_path_and_deterministic_lowest_origin_tiebreak() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-any-")
        .tempdir_in("/tmp")
        .unwrap();
    let mut nodes = Vec::new();
    let mut socks = Vec::new();
    for id in 0..4usize {
        let sock = dir
            .path()
            .join(format!("a-{id}.sock"))
            .to_string_lossy()
            .into_owned();
        let mut routes = vec![format!("@mesh/n-{id}:compute")];
        if id == 1 || id == 2 {
            routes.push("@mesh/pool:work".to_owned());
        }
        let handle = spawn_node_instance(
            u16::try_from(id).unwrap(),
            ResolvedEndpoint::Unix(sock.clone()),
            routes,
            None,
            None,
        )
        .unwrap();
        nodes.push(handle);
        socks.push(sock);
    }

    add_bidirectional_link(&nodes, &socks, 0, 1);
    add_bidirectional_link(&nodes, &socks, 0, 2);
    add_bidirectional_link(&nodes, &socks, 2, 3);

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut ok = false;
    while Instant::now() < deadline {
        let r0 = query_routes(&nodes[0]);
        let r3 = query_routes(&nodes[3]);
        let a0 = find_route_entry(&r0, "@mesh/pool:work");
        let a3 = find_route_entry(&r3, "@mesh/pool:work");
        if a0.and_then(|e| e.get_i64("origin")) == Some(1)
            && a0.and_then(|e| e.get_i64("hops")) == Some(1)
            && a3.and_then(|e| e.get_i64("origin")) == Some(2)
            && a3.and_then(|e| e.get_i64("hops")) == Some(1)
        {
            ok = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(ok, "anycast shortest-path / tie-break failed to converge");

    for node in &nodes {
        node.stop();
    }
    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn reply_ack_covers_loopback_stream_remote_rejects_and_race() {
    use crate::{Arg, Reply, serve};
    use std::sync::{Arc, Barrier};

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let mut buffered: std::collections::HashMap<i64, std::collections::VecDeque<Reply>> =
        std::collections::HashMap::new();
    let take_matching =
        |h: i64,
         buffered: &mut std::collections::HashMap<i64, std::collections::VecDeque<Reply>>,
         mut pred: &mut dyn FnMut(&Reply) -> bool|
         -> Reply {
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                let q = buffered.entry(h).or_default();
                if let Some(pos) = q.iter().position(&mut pred) {
                    return q.remove(pos).unwrap();
                }
                let Reply::List(evs) = serve(
                    "mesh:next_events",
                    &[Arg::Int(h), Arg::Int(25), Arg::Int(64)],
                )
                .unwrap()
                .unwrap() else {
                    panic!("expected event list");
                };
                q.extend(evs);
            }
            panic!("timed out waiting for matching event on node {h}");
        };
    let wait_request_in_id =
        |h: i64,
         expected_route: &str,
         buffered: &mut std::collections::HashMap<i64, std::collections::VecDeque<Reply>>|
         -> i64 {
            let ev = take_matching(h, buffered, &mut |ev| {
                field_str(ev, "kind") == Some("request")
                    && field_str(ev, "route") == Some(expected_route)
            });
            field_i64(&ev, "in_id").unwrap()
        };
    let wait_reply =
        |h: i64,
         req_id: i64,
         buffered: &mut std::collections::HashMap<i64, std::collections::VecDeque<Reply>>|
         -> Reply {
            take_matching(h, buffered, &mut |ev| {
                field_str(ev, "kind") == Some("reply") && field_i64(ev, "req_id") == Some(req_id)
            })
        };
    let wait_event_kind =
        |h: i64,
         kind: &str,
         stream_id: Option<i64>,
         buffered: &mut std::collections::HashMap<i64, std::collections::VecDeque<Reply>>|
         -> Reply {
            take_matching(h, buffered, &mut |ev| {
                field_str(ev, "kind") == Some(kind)
                    && stream_id.is_none_or(|sid| field_i64(ev, "stream_id") == Some(sid))
            })
        };
    let field_bool = |ev: &Reply, name: &str| -> Option<bool> {
        let Reply::Map(entries) = ev else {
            return None;
        };
        entries.iter().find_map(|(k, v)| match v {
            Reply::Bool(b) if k == name => Some(*b),
            _ => None,
        })
    };

    let Reply::Int(n1) = serve(
        "mesh:start_node",
        &[
            Arg::Int(1),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Strs(vec!["@local/rpc".into(), "@local/stream".into()]),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected handle");
    };
    let Reply::Str(addr1) = serve("mesh:addr", &[Arg::Int(n1)]).unwrap().unwrap() else {
        panic!("expected addr");
    };
    let Reply::Int(n2) = serve(
        "mesh:start_node",
        &[
            Arg::Int(2),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Strs(vec!["@remote/rpc".into(), "@remote/stream".into()]),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected handle");
    };
    let Reply::Str(addr2) = serve("mesh:addr", &[Arg::Int(n2)]).unwrap().unwrap() else {
        panic!("expected addr");
    };

    // 1. Unknown IDs reject for both reply and reply_error.
    assert!(
        serve(
            "mesh:reply",
            &[Arg::Int(n1), Arg::Int(9999), Arg::Str("x".into())]
        )
        .unwrap()
        .is_err()
    );
    assert!(
        serve(
            "mesh:reply_error",
            &[Arg::Int(n1), Arg::Int(9999), Arg::Str("bad".into())],
        )
        .unwrap()
        .is_err()
    );

    // 2. Loopback RPC success/error + duplicate rejection.
    serve(
        "mesh:call_async",
        &[
            Arg::Int(n1),
            Arg::Int(1),
            Arg::Str("@local/rpc".into()),
            Arg::Int(1),
        ],
    )
    .unwrap()
    .unwrap();
    let lb_ok_id = wait_request_in_id(n1, "@local/rpc", &mut buffered);
    assert_eq!(
        serve(
            "mesh:reply",
            &[Arg::Int(n1), Arg::Int(lb_ok_id), Arg::Str("lb-ok".into())],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );
    assert!(
        serve(
            "mesh:reply",
            &[Arg::Int(n1), Arg::Int(lb_ok_id), Arg::Str("dup".into())],
        )
        .unwrap()
        .is_err()
    );
    assert!(
        serve(
            "mesh:reply_error",
            &[Arg::Int(n1), Arg::Int(lb_ok_id), Arg::Str("dup-err".into())],
        )
        .unwrap()
        .is_err()
    );
    let rep = wait_reply(n1, 1, &mut buffered);
    assert_eq!(field_bool(&rep, "ok"), Some(true));
    assert_eq!(field_str(&rep, "data"), Some("lb-ok"));

    serve(
        "mesh:call_async",
        &[
            Arg::Int(n1),
            Arg::Int(2),
            Arg::Str("@local/rpc".into()),
            Arg::Int(2),
        ],
    )
    .unwrap()
    .unwrap();
    let lb_err_id = wait_request_in_id(n1, "@local/rpc", &mut buffered);
    assert_eq!(
        serve(
            "mesh:reply_error",
            &[Arg::Int(n1), Arg::Int(lb_err_id), Arg::Str("lb-err".into())],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );
    assert!(
        serve(
            "mesh:reply_error",
            &[Arg::Int(n1), Arg::Int(lb_err_id), Arg::Str("dup".into())],
        )
        .unwrap()
        .is_err()
    );
    let rep = wait_reply(n1, 2, &mut buffered);
    assert_eq!(field_bool(&rep, "ok"), Some(false));
    assert_eq!(field_str(&rep, "error"), Some("lb-err"));

    // 3. Cancelled loopback RPC rejects reply and reply_error.
    serve(
        "mesh:call_async",
        &[
            Arg::Int(n1),
            Arg::Int(3),
            Arg::Str("@local/rpc".into()),
            Arg::Int(3),
        ],
    )
    .unwrap()
    .unwrap();
    let lb_cancel_id = wait_request_in_id(n1, "@local/rpc", &mut buffered);
    assert_eq!(
        serve("mesh:cancel_call", &[Arg::Int(n1), Arg::Int(3)])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );
    assert!(
        serve(
            "mesh:reply",
            &[
                Arg::Int(n1),
                Arg::Int(lb_cancel_id),
                Arg::Str("late".into())
            ],
        )
        .unwrap()
        .is_err()
    );
    assert!(
        serve(
            "mesh:reply_error",
            &[
                Arg::Int(n1),
                Arg::Int(lb_cancel_id),
                Arg::Str("late".into())
            ],
        )
        .unwrap()
        .is_err()
    );

    // 4. Loopback stream success/error + duplicate + close rejection.
    let Reply::Int(ls_ok) = serve(
        "mesh:open",
        &[Arg::Int(n1), Arg::Str("@local/stream".into())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream id");
    };
    let ls_ok_in = wait_request_in_id(n1, "@local/stream", &mut buffered);
    assert_eq!(
        serve(
            "mesh:reply",
            &[Arg::Int(n1), Arg::Int(ls_ok_in), Arg::Str("s-ok".into())],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );
    assert!(
        serve(
            "mesh:reply",
            &[Arg::Int(n1), Arg::Int(ls_ok_in), Arg::Str("dup".into())],
        )
        .unwrap()
        .is_err()
    );
    let item = wait_event_kind(n1, "item", Some(ls_ok), &mut buffered);
    assert_eq!(field_str(&item, "data"), Some("s-ok"));
    let _ = wait_event_kind(n1, "done", Some(ls_ok), &mut buffered);

    let Reply::Int(ls_err) = serve(
        "mesh:open",
        &[Arg::Int(n1), Arg::Str("@local/stream".into())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream id");
    };
    let ls_err_in = wait_request_in_id(n1, "@local/stream", &mut buffered);
    assert_eq!(
        serve(
            "mesh:reply_error",
            &[Arg::Int(n1), Arg::Int(ls_err_in), Arg::Str("s-err".into())],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );
    assert!(
        serve(
            "mesh:reply",
            &[Arg::Int(n1), Arg::Int(ls_err_in), Arg::Str("dup".into())],
        )
        .unwrap()
        .is_err()
    );
    let err_ev = wait_event_kind(n1, "error", Some(ls_err), &mut buffered);
    assert_eq!(field_str(&err_ev, "error"), Some("s-err"));

    let Reply::Int(ls_closed) = serve(
        "mesh:open",
        &[Arg::Int(n1), Arg::Str("@local/stream".into())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream id");
    };
    let ls_closed_in = wait_request_in_id(n1, "@local/stream", &mut buffered);
    serve("mesh:close", &[Arg::Int(n1), Arg::Int(ls_closed)])
        .unwrap()
        .unwrap();
    assert!(
        serve(
            "mesh:reply",
            &[
                Arg::Int(n1),
                Arg::Int(ls_closed_in),
                Arg::Str("late".into())
            ],
        )
        .unwrap()
        .is_err()
    );

    // 5. Link n1 <-> n2 for remote single-reply, remote stream, cancel, and race checks.
    serve(
        "mesh:add_link",
        &[
            Arg::Int(n1),
            Arg::Int(2),
            Arg::Str(addr2),
            Arg::Nil,
            Arg::Nil,
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "mesh:add_link",
        &[
            Arg::Int(n2),
            Arg::Int(1),
            Arg::Str(addr1),
            Arg::Nil,
            Arg::Nil,
        ],
    )
    .unwrap()
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let Reply::Map(entries) = serve("mesh:routes", &[Arg::Int(n1)]).unwrap().unwrap() else {
            panic!("expected routes map");
        };
        let has_remote = entries.iter().any(|(k, v)| {
            k == "routes"
                && matches!(v, Reply::List(rows) if rows.iter().any(|r| field_str(r, "route") == Some("@remote/rpc")))
        });
        if has_remote {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for @remote/rpc"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    // Remote RPC success + duplicate rejection.
    serve(
        "mesh:call_async",
        &[
            Arg::Int(n1),
            Arg::Int(10),
            Arg::Str("@remote/rpc".into()),
            Arg::Int(10),
        ],
    )
    .unwrap()
    .unwrap();
    let rem_ok_in = wait_request_in_id(n2, "@remote/rpc", &mut buffered);
    assert_eq!(
        serve(
            "mesh:reply",
            &[Arg::Int(n2), Arg::Int(rem_ok_in), Arg::Str("r-ok".into())],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );
    assert!(
        serve(
            "mesh:reply",
            &[Arg::Int(n2), Arg::Int(rem_ok_in), Arg::Str("dup".into())],
        )
        .unwrap()
        .is_err()
    );
    let rep = wait_reply(n1, 10, &mut buffered);
    assert_eq!(field_bool(&rep, "ok"), Some(true));
    assert_eq!(field_str(&rep, "data"), Some("r-ok"));

    // Remote RPC error + duplicate rejection.
    serve(
        "mesh:call_async",
        &[
            Arg::Int(n1),
            Arg::Int(11),
            Arg::Str("@remote/rpc".into()),
            Arg::Int(11),
        ],
    )
    .unwrap()
    .unwrap();
    let rem_err_in = wait_request_in_id(n2, "@remote/rpc", &mut buffered);
    assert_eq!(
        serve(
            "mesh:reply_error",
            &[Arg::Int(n2), Arg::Int(rem_err_in), Arg::Str("r-err".into())],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );
    assert!(
        serve(
            "mesh:reply_error",
            &[Arg::Int(n2), Arg::Int(rem_err_in), Arg::Str("dup".into())],
        )
        .unwrap()
        .is_err()
    );
    let rep = wait_reply(n1, 11, &mut buffered);
    assert_eq!(field_bool(&rep, "ok"), Some(false));
    assert_eq!(field_str(&rep, "error"), Some("r-err"));

    // Remote stream success and error + duplicate rejection.
    let Reply::Int(rs_ok) = serve(
        "mesh:open",
        &[Arg::Int(n1), Arg::Str("@remote/stream".into())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream id");
    };
    let rs_ok_in = wait_request_in_id(n2, "@remote/stream", &mut buffered);
    assert_eq!(
        serve(
            "mesh:reply",
            &[Arg::Int(n2), Arg::Int(rs_ok_in), Arg::Str("rs-ok".into())],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );
    assert!(
        serve(
            "mesh:reply",
            &[Arg::Int(n2), Arg::Int(rs_ok_in), Arg::Str("dup".into())],
        )
        .unwrap()
        .is_err()
    );
    assert_eq!(
        field_str(
            &wait_event_kind(n1, "item", Some(rs_ok), &mut buffered),
            "data"
        ),
        Some("rs-ok")
    );
    let _ = wait_event_kind(n1, "done", Some(rs_ok), &mut buffered);

    let Reply::Int(rs_err) = serve(
        "mesh:open",
        &[Arg::Int(n1), Arg::Str("@remote/stream".into())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream id");
    };
    let rs_err_in = wait_request_in_id(n2, "@remote/stream", &mut buffered);
    assert_eq!(
        serve(
            "mesh:reply_error",
            &[Arg::Int(n2), Arg::Int(rs_err_in), Arg::Str("rs-err".into())],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );
    assert!(
        serve(
            "mesh:reply_error",
            &[Arg::Int(n2), Arg::Int(rs_err_in), Arg::Str("dup".into())],
        )
        .unwrap()
        .is_err()
    );
    assert_eq!(
        field_str(
            &wait_event_kind(n1, "error", Some(rs_err), &mut buffered),
            "error"
        ),
        Some("rs-err")
    );

    // Remote cancel rejects subsequent reply and reply_error.
    serve(
        "mesh:call_async",
        &[
            Arg::Int(n1),
            Arg::Int(12),
            Arg::Str("@remote/rpc".into()),
            Arg::Int(12),
        ],
    )
    .unwrap()
    .unwrap();
    let rem_cancel_in = wait_request_in_id(n2, "@remote/rpc", &mut buffered);
    assert_eq!(
        serve("mesh:cancel_call", &[Arg::Int(n1), Arg::Int(12)])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );
    let cancel_ev = wait_event_kind(n2, "inbound_cancel", None, &mut buffered);
    assert_eq!(field_i64(&cancel_ev, "in_id"), Some(rem_cancel_in));
    assert!(
        serve(
            "mesh:reply",
            &[
                Arg::Int(n2),
                Arg::Int(rem_cancel_in),
                Arg::Str("late".into())
            ],
        )
        .unwrap()
        .is_err()
    );
    assert!(
        serve(
            "mesh:reply_error",
            &[
                Arg::Int(n2),
                Arg::Int(rem_cancel_in),
                Arg::Str("late".into())
            ],
        )
        .unwrap()
        .is_err()
    );

    // Race two concurrent replies for the same live inbound request: exactly one wins.
    serve(
        "mesh:call_async",
        &[
            Arg::Int(n1),
            Arg::Int(13),
            Arg::Str("@remote/rpc".into()),
            Arg::Int(13),
        ],
    )
    .unwrap()
    .unwrap();
    let race_in = wait_request_in_id(n2, "@remote/rpc", &mut buffered);
    let barrier = Arc::new(Barrier::new(2));
    let b1 = Arc::clone(&barrier);
    let t1 = std::thread::spawn(move || {
        b1.wait();
        serve(
            "mesh:reply",
            &[
                Arg::Int(n2),
                Arg::Int(race_in),
                Arg::Str("winner-ok".into()),
            ],
        )
        .unwrap()
        .is_ok()
    });
    let b2 = Arc::clone(&barrier);
    let t2 = std::thread::spawn(move || {
        b2.wait();
        serve(
            "mesh:reply_error",
            &[
                Arg::Int(n2),
                Arg::Int(race_in),
                Arg::Str("winner-err".into()),
            ],
        )
        .unwrap()
        .is_ok()
    });
    let r1 = t1.join().unwrap();
    let r2 = t2.join().unwrap();
    assert_eq!(usize::from(r1) + usize::from(r2), 1);
    let race_rep = wait_reply(n1, 13, &mut buffered);
    assert_eq!(field_bool(&race_rep, "ok"), Some(r1));

    // Stopped node rejects replies promptly without hanging.
    serve("mesh:stop_node", &[Arg::Int(n1)]).unwrap().unwrap();
    serve("mesh:stop_node", &[Arg::Int(n2)]).unwrap().unwrap();
    assert!(
        serve(
            "mesh:reply",
            &[
                Arg::Int(n2),
                Arg::Int(race_in),
                Arg::Str("after-stop".into())
            ],
        )
        .unwrap()
        .is_err()
    );
    assert!(
        serve(
            "mesh:reply_error",
            &[
                Arg::Int(n2),
                Arg::Int(race_in),
                Arg::Str("after-stop".into())
            ],
        )
        .unwrap()
        .is_err()
    );
    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn stop_node_leaves_zero_residual_fds_immediately() {
    use super::node::spawn_node_instance;
    use crate::channel::transport::ResolvedEndpoint;

    let dir = tempfile::Builder::new()
        .prefix("fmesh-fd-")
        .tempdir_in("/tmp")
        .unwrap();
    for i in 0..5u16 {
        let sock = dir.path().join(format!("n{i}.sock"));
        let sock_str = sock.to_string_lossy().into_owned();
        let handle =
            spawn_node_instance(i, ResolvedEndpoint::Unix(sock_str), Vec::new(), None, None)
                .unwrap();
        assert!(
            !handle.is_worker_joined(),
            "cycle {i}: worker handle should be active before stop"
        );
        handle.stop();
        assert!(
            handle.is_worker_joined(),
            "cycle {i}: worker thread must be joined synchronously before stop returns"
        );
        assert!(
            !sock.exists(),
            "cycle {i}: listener socket path must be removed before stop returns"
        );
        // Repeated stop() is idempotent.
        handle.stop();
    }
}

#[test]
fn mesh_route_catalog_matches_faber_leaf_routes() {
    assert_eq!(super::ROUTES, faber_leaf_routes::MESH_ROUTES);
    for op in [
        "add_link_ssh",
        "accept_link_ssh",
        "configure_names",
        "set_names",
        "clear_names",
        "resolve_name",
    ] {
        let canonical = format!("faber:mesh/{op}");
        let legacy = format!("mesh:{op}");
        assert_eq!(faber_leaf_routes::normalize_route(&canonical), legacy);
        assert!(super::is_route(&legacy));
        assert!(faber_leaf_routes::is_route(&canonical));
    }
}

#[cfg(unix)]
#[test]
fn dispatch_machine_names_validation_errors_resolution_and_teardown() {
    use crate::{Arg, LeafErrorKind, serve};
    use ring::rand::{SecureRandom, SystemRandom};
    use ring::signature::{self, KeyPair};

    fn rand_32() -> Vec<u8> {
        let mut out = vec![0u8; 32];
        SystemRandom::new().fill(&mut out).unwrap();
        out
    }

    fn rand_nonzero_32() -> Vec<u8> {
        loop {
            let v = rand_32();
            if v.iter().any(|&b| b != 0) {
                return v;
            }
        }
    }

    fn gen_id() -> (Vec<u8>, Vec<u8>) {
        let seed = rand_32();
        let kp = signature::Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
        (seed, kp.public_key().as_ref().to_vec())
    }

    fn start_tcp(id: i64) -> (i64, String) {
        let Reply::Int(handle) = serve(
            "faber:mesh/start_node",
            &[Arg::Int(id), Arg::Str("tcp://127.0.0.1:0".into())],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected handle");
        };
        let Reply::Str(addr) = serve("faber:mesh/addr", &[Arg::Int(handle)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected addr");
        };
        (handle, addr)
    }

    fn valid_cfg(
        scope: &str,
        epoch: i64,
        seed: &[u8],
        dir_key: &[u8],
        pins: Vec<(String, Arg)>,
    ) -> Arg {
        Arg::Map(vec![
            ("scope".into(), Arg::Str(scope.into())),
            ("epoch".into(), Arg::Int(epoch)),
            ("signing_key".into(), Arg::Bytes(seed.to_vec())),
            ("directory_key".into(), Arg::Bytes(dir_key.to_vec())),
            ("pins".into(), Arg::Map(pins)),
        ])
    }

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let (n0, a0) = start_tcp(0);
    let (n1, a1) = start_tcp(1);
    let (n2, a2) = start_tcp(2);
    serve(
        "faber:mesh/add_link",
        &[Arg::Int(n0), Arg::Int(1), Arg::Str(a1.clone())],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/add_link",
        &[Arg::Int(n1), Arg::Int(0), Arg::Str(a0)],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/add_link",
        &[Arg::Int(n1), Arg::Int(2), Arg::Str(a2)],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/add_link",
        &[Arg::Int(n2), Arg::Int(1), Arg::Str(a1)],
    )
    .unwrap()
    .unwrap();

    // Unconfigured nodes deny set_names, clear_names, and resolve_name with Permission.
    assert_eq!(
        serve(
            "faber:mesh/set_names",
            &[Arg::Int(n0), Arg::Str("edge-zero".into())],
        )
        .unwrap()
        .unwrap_err()
        .kind(),
        LeafErrorKind::Permission
    );
    assert_eq!(
        serve("faber:mesh/clear_names", &[Arg::Int(n0)])
            .unwrap()
            .unwrap_err()
            .kind(),
        LeafErrorKind::Permission
    );
    assert_eq!(
        serve(
            "faber:mesh/resolve_name",
            &[Arg::Int(n0), Arg::Str("edge-zero".into())],
        )
        .unwrap()
        .unwrap_err()
        .kind(),
        LeafErrorKind::Permission
    );

    let (seed0, pk0) = gen_id();
    let (seed2, pk2) = gen_id();
    let dir_key = rand_nonzero_32();
    let pins = vec![
        ("0".into(), Arg::Bytes(pk0.clone())),
        ("2".into(), Arg::Bytes(pk2.clone())),
    ];

    // Strict validation: wrong key sizes, non-canonical pins keys, missing/extra fields,
    // and ensure secret bytes never appear in error strings.
    let mut bad_configs = vec![
        Arg::Int(7),
        Arg::Map(vec![("scope".into(), Arg::Str("s".into()))]),
        valid_cfg("", 1, &seed0, &dir_key, pins.clone()),
        valid_cfg("s", -1, &seed0, &dir_key, pins.clone()),
        valid_cfg("s", 1, &seed0[..31], &dir_key, pins.clone()),
        valid_cfg("s", 1, &seed0, &dir_key[..31], pins.clone()),
        valid_cfg("s", 1, &seed0, &[0u8; 32], pins.clone()),
        valid_cfg(
            "s",
            1,
            &seed0,
            &dir_key,
            vec![("2".into(), Arg::Bytes(pk2.clone()))],
        ),
    ];
    for bad_pin_key in ["", "+0", "00", "01", " 2", "2 ", "65536", "-1"] {
        bad_configs.push(valid_cfg(
            "s",
            1,
            &seed0,
            &dir_key,
            vec![
                ("0".into(), Arg::Bytes(pk0.clone())),
                (bad_pin_key.into(), Arg::Bytes(pk2.clone())),
            ],
        ));
    }
    bad_configs.push(valid_cfg(
        "s",
        1,
        &seed0,
        &dir_key,
        vec![
            ("0".into(), Arg::Bytes(pk0.clone())),
            ("0".into(), Arg::Bytes(pk0.clone())),
        ],
    ));
    bad_configs.push(valid_cfg(
        "s",
        1,
        &seed0,
        &dir_key,
        vec![
            ("0".into(), Arg::Bytes(pk0)),
            ("2".into(), Arg::Bytes(vec![1u8; 31])),
        ],
    ));
    bad_configs.push(Arg::Map(vec![
        ("scope".into(), Arg::Str("s".into())),
        ("epoch".into(), Arg::Int(1)),
        ("signing_key".into(), Arg::Bytes(seed0.clone())),
        ("directory_key".into(), Arg::Bytes(dir_key.clone())),
        ("pins".into(), Arg::Map(pins.clone())),
        ("extra".into(), Arg::Int(1)),
    ]));

    let secret_hex = format!("{:02x}{:02x}", seed0[0], seed0[1]);
    let dir_debug = format!("{:?}", &dir_key[..4]);
    for bad in bad_configs {
        let err = serve("faber:mesh/configure_names", &[Arg::Int(n0), bad])
            .unwrap()
            .unwrap_err();
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
        let msg = err.to_string();
        assert!(!msg.contains(&dir_debug));
        assert!(!msg.contains(&format!("{:?}", &seed0[..4])));
        let _ = &secret_hex;
    }

    // Configure node 0 and node 2 (leaving relay node 1 unconfigured).
    assert_eq!(
        serve(
            "faber:mesh/configure_names",
            &[
                Arg::Int(n0),
                valid_cfg("mesh-scope", 1, &seed0, &dir_key, pins.clone()),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );
    assert_eq!(
        serve(
            "faber:mesh/configure_names",
            &[
                Arg::Int(n2),
                valid_cfg("mesh-scope", 1, &seed2, &dir_key, pins)
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );

    assert_eq!(
        serve(
            "faber:mesh/set_names",
            &[
                Arg::Int(n0),
                Arg::Str("edge-zero".into()),
                Arg::Strs(vec!["alpha".into()]),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );
    assert_eq!(
        serve(
            "faber:mesh/set_names",
            &[
                Arg::Int(n2),
                Arg::Str("worker-2".into()),
                Arg::List(vec![Arg::Str("builder".into()), Arg::Str("compile".into())]),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Unit
    );

    // Invalid aliases / labels map to InvalidArgument.
    assert_eq!(
        serve(
            "faber:mesh/set_names",
            &[
                Arg::Int(n0),
                Arg::Str("edge-zero".into()),
                Arg::List(vec![Arg::Int(1)]),
            ],
        )
        .unwrap()
        .unwrap_err()
        .kind(),
        LeafErrorKind::InvalidArgument
    );
    assert_eq!(
        serve(
            "faber:mesh/resolve_name",
            &[Arg::Int(n0), Arg::Str("bad.local".into())],
        )
        .unwrap()
        .unwrap_err()
        .kind(),
        LeafErrorKind::InvalidArgument
    );

    // Poll boundedly on node 0 for worker-2 across unconfigured relay node 1.
    let deadline = Instant::now() + Duration::from_secs(5);
    let resolved = loop {
        match serve(
            "faber:mesh/resolve_name",
            &[Arg::Int(n0), Arg::Str("COMPILE.".into())],
        )
        .unwrap()
        {
            Ok(reply) => break reply,
            Err(err) => {
                assert_eq!(err.kind(), LeafErrorKind::NotFound);
                assert!(Instant::now() < deadline, "timed out resolving worker-2");
                std::thread::sleep(Duration::from_millis(15));
            }
        }
    };
    assert_eq!(field_i64(&resolved, "node_id"), Some(2));
    assert_eq!(field_str(&resolved, "primary"), Some("worker-2"));
    let inc = field_str(&resolved, "incarnation").unwrap();
    assert!(!inc.is_empty() && inc.parse::<u64>().is_ok());
    assert_eq!(
        field(&resolved, "aliases"),
        Some(&Reply::List(vec![
            Reply::Str("builder".into()),
            Reply::Str("compile".into()),
        ]))
    );

    // Conflict -> AlreadyExists, withdrawal -> true then false + recovery.
    serve(
        "faber:mesh/set_names",
        &[
            Arg::Int(n0),
            Arg::Str("edge-zero".into()),
            Arg::Strs(vec!["builder".into()]),
        ],
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        serve(
            "faber:mesh/resolve_name",
            &[Arg::Int(n0), Arg::Str("builder".into())],
        )
        .unwrap()
        .unwrap_err()
        .kind(),
        LeafErrorKind::AlreadyExists
    );

    assert_eq!(
        serve("faber:mesh/clear_names", &[Arg::Int(n2)])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );
    assert_eq!(
        serve("faber:mesh/clear_names", &[Arg::Int(n2)])
            .unwrap()
            .unwrap(),
        Reply::Bool(false)
    );

    let recover_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match serve(
            "faber:mesh/resolve_name",
            &[Arg::Int(n0), Arg::Str("builder".into())],
        )
        .unwrap()
        {
            Ok(reply) if field_i64(&reply, "node_id") == Some(0) => break,
            Ok(_) | Err(_) => {
                assert!(
                    Instant::now() < recover_deadline,
                    "timed out recovering conflict"
                );
                std::thread::sleep(Duration::from_millis(15));
            }
        }
    }
    assert_eq!(
        serve(
            "faber:mesh/resolve_name",
            &[Arg::Int(n0), Arg::Str("worker-2".into())],
        )
        .unwrap()
        .unwrap_err()
        .kind(),
        LeafErrorKind::NotFound
    );

    // Disable with Nil -> Permission.
    assert_eq!(
        serve("faber:mesh/configure_names", &[Arg::Int(n0), Arg::Nil])
            .unwrap()
            .unwrap(),
        Reply::Unit
    );
    assert_eq!(
        serve(
            "faber:mesh/resolve_name",
            &[Arg::Int(n0), Arg::Str("edge-zero".into())],
        )
        .unwrap()
        .unwrap_err()
        .kind(),
        LeafErrorKind::Permission
    );

    crate::mesh::reset_handles();
}
