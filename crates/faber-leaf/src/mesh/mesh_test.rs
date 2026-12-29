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
                    assert!(nodes[3].send_cmd(NodeCmd::Reply { in_id, payload }));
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
