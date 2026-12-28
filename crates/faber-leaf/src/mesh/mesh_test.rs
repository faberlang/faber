#[cfg(unix)]
use super::node::spawn_node_instance;
#[cfg(unix)]
use super::types::{NodeCmd, NodeHandle};
#[cfg(unix)]
use crate::{Arg, Reply, TEST_LOCK, serve};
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
pub(super) fn field_bool(reply: &Reply, key: &str) -> Option<bool> {
    match field(reply, key)? {
        Reply::Bool(v) => Some(*v),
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
    let (tx_a, rx_a) = mpsc::channel();
    assert!(nodes[a].send_cmd(NodeCmd::AddLink {
        peer_id: u16::try_from(b).unwrap(),
        sock_path: socks[b].clone(),
        tx: tx_a,
    }));
    assert!(rx_a.recv().unwrap().unwrap());

    let (tx_b, rx_b) = mpsc::channel();
    assert!(nodes[b].send_cmd(NodeCmd::AddLink {
        peer_id: u16::try_from(a).unwrap(),
        sock_path: socks[a].clone(),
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
        let handle =
            spawn_node_instance(u16::try_from(id).unwrap(), sock.clone(), vec![route]).unwrap();
        nodes.push(handle);
        socks.push(sock);
    }

    // Wire a 4-node linear chain: n0 -- n1 -- n2 -- n3.
    add_bidirectional_link(&nodes, &socks, 0, 1);
    add_bidirectional_link(&nodes, &socks, 1, 2);
    add_bidirectional_link(&nodes, &socks, 2, 3);

    // Wait for OSPF-lite Link-State + DBD convergence across all 4 nodes.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut converged = false;
    while Instant::now() < deadline {
        let r0 = query_routes(&nodes[0]);
        let r3 = query_routes(&nodes[3]);
        let h03 = find_route_entry(&r0, "@mesh/n-3:compute").and_then(|e| e.get_i64("hops"));
        let h30 = find_route_entry(&r3, "@mesh/n-0:compute").and_then(|e| e.get_i64("hops"));
        if h03 == Some(3) && h30 == Some(3) {
            converged = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(converged, "4-node chain failed to converge to 3-hop paths");

    // Verify parallel admin_call_many route_digest parity across all 4 nodes.
    for (id, sock) in socks.iter().enumerate() {
        assert_eq!(
            serve(
                "faber:mesh/admin_connect",
                &[Arg::Str(format!("n-{id}")), Arg::Str(sock.clone())],
            )
            .unwrap()
            .unwrap(),
            Reply::Bool(true)
        );
    }
    let batch: Vec<Arg> = (0..4)
        .map(|id| {
            Arg::List(vec![
                Arg::Str(format!("n-{id}")),
                Arg::Str("admin:route_digest".into()),
                Arg::Map(vec![("node_count".into(), Arg::Int(4))]),
            ])
        })
        .collect();
    let Reply::List(digests) = serve("faber:mesh/admin_call_many", &batch)
        .unwrap()
        .unwrap()
    else {
        panic!("expected Reply::List from admin_call_many");
    };
    assert_eq!(digests.len(), 4);
    for row in &digests {
        assert_eq!(field_bool(row, "ok"), Some(true));
        let data = field(row, "data").unwrap();
        assert_eq!(field_i64(data, "routes_count"), Some(4));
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

    // Serve request on n3 and collect reply on n0.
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

    // Verify transit nodes n1 & n2 spliced without waking their event queues or leaking splices.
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
fn anycast_selects_shortest_path_and_deterministic_lowest_origin_tiebreak() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-any-")
        .tempdir_in("/tmp")
        .unwrap();
    // Topology: n1 (anycast) -- n0 (caller) -- n2 (anycast)
    // Both n1 and n2 are 1 hop from n0 -> deterministic tie-break selects lowest origin (n1).
    // Also n3 -- n2 -> n3 is 1 hop from n2 and 3 hops from n1 -> n3 selects nearest (n2).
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
        let handle = spawn_node_instance(u16::try_from(id).unwrap(), sock.clone(), routes).unwrap();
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
