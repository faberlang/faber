#[cfg(unix)]
use super::node::{NodeState, ceiling_wait_ms, spawn_node_instance};
#[cfg(unix)]
use super::tests::{
    add_bidirectional_link, add_bidirectional_link_ids, drop_bidirectional_link, find_route_entry,
    query_routes, query_stats,
};
#[cfg(unix)]
use super::types::{
    FIRST_CONN_TOKEN, MAX_READ_BYTES_PER_TURN, NodeCmd, NodeConn, NodeConnRole, SplicePeer,
};
#[cfg(unix)]
use crate::TEST_LOCK;
#[cfg(unix)]
use crate::channel::transport::{ResolvedEndpoint, TransportStream};
#[cfg(unix)]
use crate::channel::ws::{NonBlockingWs, WsCarrier};
#[cfg(unix)]
use crate::http_reactor::ws_codec::{
    serialize_server_upgrade_response, validate_server_upgrade_headers,
};
#[cfg(unix)]
use faber_channel_wire::Value;
#[cfg(unix)]
use faber_channel_wire::protocol::{
    FrameDecoder, FrameKind, RawFrame, decode_value, encode_raw_frame, encode_value_vec,
};
#[cfg(unix)]
use faber_channel_wire::sys::tune_socket_buffers;
#[cfg(unix)]
use std::io::{Read, Write};
#[cfg(unix)]
use std::net::{TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
fn write_frame<W: Write>(stream: &mut W, frame: &RawFrame) {
    let mut wire = Vec::new();
    encode_raw_frame(frame, &mut wire).unwrap();
    stream.write_all(&wire).unwrap();
}

#[cfg(unix)]
fn read_next_frame<R: Read>(stream: &mut R, dec: &mut FrameDecoder) -> RawFrame {
    let mut buf = [0u8; 4096];
    let deadline = Instant::now() + Duration::from_secs(3);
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

#[cfg(unix)]
fn encode_ws_server_frame(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(10 + payload.len());
    out.push(0x82); // FIN + Binary
    if payload.len() <= 125 {
        out.push(u8::try_from(payload.len()).unwrap());
    } else if payload.len() <= usize::from(u16::MAX) {
        out.push(126);
        out.extend_from_slice(&u16::try_from(payload.len()).unwrap().to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&u64::try_from(payload.len()).unwrap().to_be_bytes());
    }
    out.extend_from_slice(payload);
    out
}

#[cfg(unix)]
fn accept_ws_upgrade_response(server: &mut TcpStream) -> Vec<u8> {
    let mut req = Vec::new();
    let mut buf = [0u8; 1024];
    loop {
        let n = server.read(&mut buf).unwrap();
        assert!(n > 0);
        req.extend_from_slice(&buf[..n]);
        if req.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let text = String::from_utf8(req).unwrap();
    let headers: Vec<(String, String)> = text
        .lines()
        .skip(1)
        .filter_map(|line| {
            let (name, val) = line.split_once(':')?;
            Some((name.trim().to_owned(), val.trim().to_owned()))
        })
        .collect();
    let accept_key = validate_server_upgrade_headers(&headers).unwrap();
    let mut resp = Vec::new();
    serialize_server_upgrade_response(&mut resp, &accept_key, &[]).unwrap();
    resp
}

#[cfg(unix)]
fn read_ws_client_frame(server: &mut TcpStream) -> Vec<u8> {
    let mut hdr = [0u8; 2];
    server.read_exact(&mut hdr).unwrap();
    let masked = (hdr[1] & 0x80) != 0;
    let len_code = hdr[1] & 0x7f;
    let len = match len_code {
        126 => {
            let mut ext = [0u8; 2];
            server.read_exact(&mut ext).unwrap();
            usize::from(u16::from_be_bytes(ext))
        }
        127 => {
            let mut ext = [0u8; 8];
            server.read_exact(&mut ext).unwrap();
            usize::try_from(u64::from_be_bytes(ext)).unwrap()
        }
        n => usize::from(n),
    };
    let mut mask = [0u8; 4];
    if masked {
        server.read_exact(&mut mask).unwrap();
    }
    let mut payload = vec![0u8; len];
    server.read_exact(&mut payload).unwrap();
    if masked {
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte ^= mask[i % 4];
        }
    }
    payload
}

#[cfg(unix)]
fn make_unix_conn(cid: u64, peer_id: u16) -> (NodeConn, UnixStream) {
    let (a, b) = UnixStream::pair().unwrap();
    tune_socket_buffers(a.as_raw_fd(), 1024 * 1024);
    tune_socket_buffers(b.as_raw_fd(), 1024 * 1024);
    a.set_nonblocking(true).unwrap();
    b.set_nonblocking(true).unwrap();
    let conn = NodeConn::new(
        cid,
        TransportStream::Unix(a),
        NodeConnRole::Mesh {
            peer_id,
            handshake_done: true,
        },
    );
    (conn, b)
}

#[cfg(unix)]
fn register_mesh_peer(state: &mut NodeState, cid: u64, peer_id: u16) -> UnixStream {
    let (conn, peer_end) = make_unix_conn(cid, peer_id);
    state.register_conn(conn);
    state.peer_to_conn.insert(peer_id, cid);
    peer_end
}

#[cfg(unix)]
#[test]
fn sparse_topology_buffered_reads_visit_only_ready_connections() {
    let dir = tempfile::Builder::new()
        .prefix("fmesh-rq-sparse-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("n0.sock").to_string_lossy().into_owned();
    let mut state = NodeState::new_for_test(0, &ResolvedEndpoint::Unix(sock)).unwrap();

    // Register 64 idle peer connections that must never be scanned or visited.
    let mut _idle_ends = Vec::with_capacity(64);
    for idx in 0..64u16 {
        let cid = FIRST_CONN_TOKEN + u64::from(idx);
        _idle_ends.push(register_mesh_peer(&mut state, cid, idx + 1));
    }

    // Calling drain_buffered_reads on an idle sparse topology performs zero visits.
    state.drain_buffered_reads();
    let idle_stats = state.buffered_reads.stats();
    assert_eq!(idle_stats.visited, 0);
    assert_eq!(idle_stats.popped, 0);
    assert_eq!(state.conns.len(), 64);

    // Register 1 active connection whose queued bytes exceed 2x MAX_READ_BYTES_PER_TURN.
    let active_cid = FIRST_CONN_TOKEN + 100;
    let mut peer_end = register_mesh_peer(&mut state, active_cid, 200);
    let payload_len = MAX_READ_BYTES_PER_TURN + 32 * 1024;
    let big_ping = RawFrame {
        kind: FrameKind::Ping,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: 77,
        deadline_ms: 0,
        route: String::new(),
        payload: vec![0xAB; payload_len],
    };
    let mut wire = Vec::new();
    encode_raw_frame(&big_ping, &mut wire).unwrap();
    peer_end.set_nonblocking(false).unwrap();
    peer_end
        .set_write_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    peer_end
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();

    // Feed one read budget, let the node consume it, then provide the tail before
    // its buffered continuation. This keeps the writer bounded by Linux UDS caps.
    peer_end
        .write_all(&wire[..MAX_READ_BYTES_PER_TURN])
        .unwrap();

    // Initial OS-edge read hits BudgetHit and enqueues only the active connection.
    state.read_conn(active_cid);
    assert_eq!(state.buffered_reads.ready_len(), 1);
    peer_end
        .write_all(&wire[MAX_READ_BYTES_PER_TURN..])
        .unwrap();

    // Duplicate notifications coalesce into a single ready-queue entry.
    assert!(!state.mark_buffered_read_ready(active_cid));
    assert_eq!(state.buffered_reads.ready_len(), 1);
    assert_eq!(state.buffered_reads.stats().coalesced, 1);

    // Drain continuations until complete.
    let mut turns = 0usize;
    while state.buffered_reads.has_ready() {
        state.drain_buffered_reads();
        turns += 1;
        assert!(turns < 16, "buffered read continuation did not converge");
    }

    let stats = state.buffered_reads.stats();
    assert_eq!(
        stats.visited, 1,
        "expected 1 visit across 65 conns, got {stats:?}"
    );
    assert_eq!(stats.popped, 1);
    assert_eq!(stats.rejected, 0);
    assert_eq!(stats.requeued, 0);
    assert!(state.splices.is_empty());

    // Confirm the full oversized Ping produced a matching Pong.
    let mut dec = FrameDecoder::default();
    let pong = read_next_frame(&mut peer_end, &mut dec);
    assert_eq!(pong.kind, FrameKind::Pong);
    assert_eq!(pong.seq, 77);

    // Triggering 3 queued turns across a 600 KiB burst on 65 connections visits only the active entry.
    state.buffered_reads.reset_stats();
    let burst_ping = RawFrame {
        kind: FrameKind::Ping,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: 88,
        deadline_ms: 0,
        route: String::new(),
        payload: vec![0xCD; MAX_READ_BYTES_PER_TURN * 2 + 16 * 1024],
    };
    wire.clear();
    encode_raw_frame(&burst_ping, &mut wire).unwrap();
    peer_end
        .write_all(&wire[..MAX_READ_BYTES_PER_TURN])
        .unwrap();
    state.read_conn(active_cid);
    peer_end
        .write_all(&wire[MAX_READ_BYTES_PER_TURN..])
        .unwrap();
    while state.buffered_reads.has_ready() {
        state.drain_buffered_reads();
    }
    let burst_stats = state.buffered_reads.stats();
    assert_eq!(burst_stats.visited, 2);
    assert_eq!(burst_stats.popped, 2);
    assert_eq!(burst_stats.requeued, 1);
    assert_eq!(burst_stats.rejected, 0);
    let pong2 = read_next_frame(&mut peer_end, &mut dec);
    assert_eq!(pong2.kind, FrameKind::Pong);
    assert_eq!(pong2.seq, 88);
    assert!(state.splices.is_empty());

    state.cleanup_listener();
}

#[cfg(unix)]
#[test]
fn buffered_websocket_reads_complete_without_another_os_edge() {
    let dir = tempfile::Builder::new()
        .prefix("fmesh-rq-ws-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("n0.sock").to_string_lossy().into_owned();
    let mut state = NodeState::new_for_test(0, &ResolvedEndpoint::Unix(sock)).unwrap();

    let tcp_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = tcp_listener.local_addr().unwrap();
    let client_tcp = TcpStream::connect(addr).unwrap();
    let (mut server_tcp, _) = tcp_listener.accept().unwrap();
    client_tcp.set_nonblocking(true).unwrap();
    server_tcp
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();

    let host_header = format!("127.0.0.1:{}", addr.port());
    let ws = NonBlockingWs::new_client(WsCarrier::Tcp(client_tcp), &host_header, "/", &[]).unwrap();
    let cid = FIRST_CONN_TOKEN;
    let conn = NodeConn::new(
        cid,
        TransportStream::Ws(Box::new(ws)),
        NodeConnRole::Mesh {
            peer_id: 1,
            handshake_done: true,
        },
    );
    state.register_conn(conn);
    state.peer_to_conn.insert(1, cid);

    // Send the client's HTTP upgrade request via flush_conn (simulating writable edge).
    state.flush_conn(cid);
    assert!(!state.conns.get(&cid).unwrap().raw.stream.is_ready());

    // Server replies with 101 Switching Protocols; client completes the WS handshake via read_conn.
    let upgrade_resp = accept_ws_upgrade_response(&mut server_tcp);
    server_tcp.write_all(&upgrade_resp).unwrap();
    let hs_deadline = Instant::now() + Duration::from_secs(2);
    while !state.conns.get(&cid).unwrap().raw.stream.is_ready() {
        assert!(
            Instant::now() < hs_deadline,
            "WS handshake did not complete"
        );
        state.read_conn(cid);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(state.buffered_reads.ready_len(), 0);

    // Send a single 300 KiB WebSocket binary frame containing two FCH1 Ping frames (> 256 KiB budget).
    // NonBlockingWs must decode the entire WS frame into rx_app before returning byte 0, so after the
    // first bounded read_conn turn the remaining bytes live solely in userspace with no OS edge left.
    let ping1 = RawFrame {
        kind: FrameKind::Ping,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: 41,
        deadline_ms: 0,
        route: String::new(),
        payload: vec![0x11; 160 * 1024],
    };
    let ping2 = RawFrame {
        kind: FrameKind::Ping,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: 42,
        deadline_ms: 0,
        route: String::new(),
        payload: vec![0x22; 140 * 1024],
    };
    let mut fch_bytes = Vec::new();
    encode_raw_frame(&ping1, &mut fch_bytes).unwrap();
    encode_raw_frame(&ping2, &mut fch_bytes).unwrap();
    let ws_frame = encode_ws_server_frame(&fch_bytes);
    let writer = std::thread::spawn(move || {
        server_tcp.write_all(&ws_frame).unwrap();
        server_tcp
    });

    // Wait for the single OS-readable turn to pull the entire WS frame and hit BudgetHit.
    let rd_deadline = Instant::now() + Duration::from_secs(3);
    while state.buffered_reads.ready_len() == 0 {
        assert!(
            Instant::now() < rd_deadline,
            "WS buffered read was not queued"
        );
        state.read_conn(cid);
        if state.buffered_reads.ready_len() == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let mut server_tcp = writer.join().unwrap();
    let stream = &state.conns.get(&cid).unwrap().raw.stream;
    assert!(stream.is_ready());
    assert!(stream.has_buffered_read());
    assert_eq!(state.buffered_reads.ready_len(), 1);

    // No second OS read event is dispatched: drain_buffered_reads alone must consume the buffered Ping.
    state.drain_buffered_reads();
    assert_eq!(state.buffered_reads.ready_len(), 0);
    assert_eq!(state.buffered_reads.stats().visited, 1);
    assert_eq!(state.buffered_reads.stats().popped, 1);
    assert!(
        !state
            .conns
            .get(&cid)
            .unwrap()
            .raw
            .stream
            .has_buffered_read()
    );
    assert!(state.splices.is_empty());

    // Both Pings (seq 41 from the initial turn, seq 42 from the buffered continuation) replied with Pong.
    let mut dec = FrameDecoder::default();
    let mut seen_seqs = Vec::new();
    while seen_seqs.len() < 2 {
        let ws_payload = read_ws_client_frame(&mut server_tcp);
        dec.push(&ws_payload);
        while let Some(frame) = dec.next_frame().unwrap() {
            assert_eq!(frame.kind, FrameKind::Pong);
            seen_seqs.push(frame.seq);
        }
    }
    assert_eq!(seen_seqs, vec![41, 42]);

    state.cleanup_listener();
}

#[cfg(unix)]
#[test]
fn cancellation_during_queued_continuation_rejects_stale_token_and_clears_splice() {
    let dir = tempfile::Builder::new()
        .prefix("fmesh-rq-cancel-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("n0.sock").to_string_lossy().into_owned();
    let mut state = NodeState::new_for_test(0, &ResolvedEndpoint::Unix(sock)).unwrap();

    let cid_a = FIRST_CONN_TOKEN;
    let cid_b = FIRST_CONN_TOKEN + 1;
    let cid_c = FIRST_CONN_TOKEN + 2;

    // cid_a arrives as PendingAccept and will claim peer_id 42 (evicting cid_b).
    let (conn_a, mut peer_a) = make_unix_conn(cid_a, 99);
    let mut conn_a = conn_a;
    conn_a.role = NodeConnRole::PendingAccept;
    state.register_conn(conn_a);

    let mut _peer_b = register_mesh_peer(&mut state, cid_b, 42);
    let mut peer_c = register_mesh_peer(&mut state, cid_c, 43);
    peer_c
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();

    let token_b = state
        .conns
        .get(&cid_b)
        .unwrap()
        .buffered_read_token
        .unwrap();

    // Install a live transit splice between cid_b and cid_c.
    state.splices.insert(
        (cid_b, 1),
        SplicePeer {
            peer_cid: cid_c,
            peer_conv: 2,
            is_initiator: true,
        },
    );
    state.splices.insert(
        (cid_c, 2),
        SplicePeer {
            peer_cid: cid_b,
            peer_conv: 1,
            is_initiator: false,
        },
    );
    state
        .conns
        .get_mut(&cid_b)
        .unwrap()
        .active_splices
        .insert(1);
    state
        .conns
        .get_mut(&cid_c)
        .unwrap()
        .active_splices
        .insert(2);

    // Queue cid_a then cid_b as continuations.
    assert!(state.mark_buffered_read_ready(cid_a));
    assert!(state.mark_buffered_read_ready(cid_b));
    assert_eq!(state.buffered_reads.ready_len(), 2);

    // cid_a sends Hello for peer_id 42, dropping cid_b while token_b is already popped in the batch.
    peer_a.set_nonblocking(false).unwrap();
    write_frame(
        &mut peer_a,
        &RawFrame {
            kind: FrameKind::Hello,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: encode_value_vec(&Value::Map(vec![
                ("kind".to_owned(), Value::Str("mesh".to_owned())),
                ("node_id".to_owned(), Value::Int(42)),
            ])),
        },
    );

    state.drain_buffered_reads();

    assert!(!state.conns.contains_key(&cid_b));
    assert_eq!(state.peer_to_conn.get(&42), Some(&cid_a));
    assert!(state.splices.is_empty(), "splice leaked after eviction");
    assert!(state.conns.get(&cid_c).unwrap().active_splices.is_empty());
    assert_eq!(state.buffered_reads.ready_len(), 0);

    // Stale token_b is rejected cleanly by the ready queue.
    assert!(!state.buffered_reads.mark_ready(token_b));
    assert!(!state.buffered_reads.finish_turn(token_b, true));
    assert_eq!(state.buffered_reads.stats().rejected, 2);

    // Surviving splice peer cid_c must receive peer_disconnected.
    let mut dec = FrameDecoder::default();
    let err_frame = read_next_frame(&mut peer_c, &mut dec);
    assert_eq!(err_frame.kind, FrameKind::Error);
    assert_eq!(err_frame.conv_id, 2);
    assert_eq!(
        decode_value(&err_frame.payload).unwrap().as_str(),
        Some("peer_disconnected")
    );

    state.cleanup_listener();
}

#[cfg(unix)]
#[test]
fn two_hop_reversed_replies_leave_zero_splices() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-rq-rev-")
        .tempdir_in("/tmp")
        .unwrap();
    let s0 = dir.path().join("n-0.sock").to_string_lossy().into_owned();
    let s1 = dir.path().join("n-1.sock").to_string_lossy().into_owned();
    let s2 = dir.path().join("n-2.sock").to_string_lossy().into_owned();

    let n0 = spawn_node_instance(
        0,
        ResolvedEndpoint::Unix(s0.clone()),
        vec!["@mesh/n-0:op".to_owned()],
        None,
        None,
    )
    .unwrap();
    let n1 = spawn_node_instance(
        1,
        ResolvedEndpoint::Unix(s1.clone()),
        vec!["@mesh/n-1:op".to_owned()],
        None,
        None,
    )
    .unwrap();
    let n2 = spawn_node_instance(
        2,
        ResolvedEndpoint::Unix(s2.clone()),
        vec!["@mesh/n-2:op".to_owned()],
        None,
        None,
    )
    .unwrap();

    add_bidirectional_link_ids(&n0, 0, &s0, &n1, 1, &s1);
    add_bidirectional_link_ids(&n1, 1, &s1, &n2, 2, &s2);

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut converged = false;
    while Instant::now() < deadline {
        if let Some(entry) = find_route_entry(&query_routes(&n0), "@mesh/n-2:op")
            && entry.get_i64("hops") == Some(2)
            && entry.get_i64("next_hop") == Some(1)
        {
            converged = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(converged, "3-node chain failed to converge");

    // Issue two concurrent two-hop calls.
    assert!(n0.send_cmd(NodeCmd::CallAsync {
        req_id: 1,
        route: "@mesh/n-2:op".to_owned(),
        payload: Value::Str("first".to_owned()),
    }));
    assert!(n0.send_cmd(NodeCmd::CallAsync {
        req_id: 2,
        route: "@mesh/n-2:op".to_owned(),
        payload: Value::Str("second".to_owned()),
    }));

    // Hold both requests on n2 before replying in reverse order.
    let mut first_in_id = None;
    let mut second_in_id = None;
    let req_deadline = Instant::now() + Duration::from_secs(5);
    while (first_in_id.is_none() || second_in_id.is_none()) && Instant::now() < req_deadline {
        for ev in n2.next_events(20, 8) {
            if ev.get_str("kind") == Some("request") {
                let in_id = ev.get_i64("in_id").unwrap();
                match ev.get_str("payload") {
                    Some("first") => first_in_id = Some(in_id),
                    Some("second") => second_in_id = Some(in_id),
                    other => panic!("unexpected payload: {other:?}"),
                }
            }
        }
    }
    let first_in_id = first_in_id.expect("missing first request");
    let second_in_id = second_in_id.expect("missing second request");
    assert_eq!(query_stats(&n1).get_i64("active_splices"), Some(2));

    // Reply second first, then first.
    let (tx, rx) = std::sync::mpsc::channel();
    assert!(n2.send_cmd(NodeCmd::Reply {
        in_id: second_in_id,
        payload: Value::Str("reply-2".to_owned()),
        tx,
    }));
    assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Ok(())));
    let mut got_second = false;
    let mut got_first = false;
    let rep_deadline = Instant::now() + Duration::from_secs(5);
    while !got_second && Instant::now() < rep_deadline {
        for ev in n0.next_events(20, 8) {
            if ev.get_str("kind") == Some("reply") && ev.get_i64("req_id") == Some(2) {
                assert_eq!(ev.get_bool("ok"), Some(true));
                assert_eq!(ev.get_i64("hops"), Some(2));
                assert_eq!(ev.get_str("data"), Some("reply-2"));
                got_second = true;
            }
        }
    }
    assert!(got_second, "second (reversed) reply timed out");
    assert_eq!(query_stats(&n1).get_i64("active_splices"), Some(1));

    let (tx, rx) = std::sync::mpsc::channel();
    assert!(n2.send_cmd(NodeCmd::Reply {
        in_id: first_in_id,
        payload: Value::Str("reply-1".to_owned()),
        tx,
    }));
    assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Ok(())));
    while !got_first && Instant::now() < rep_deadline {
        for ev in n0.next_events(20, 8) {
            if ev.get_str("kind") == Some("reply") && ev.get_i64("req_id") == Some(1) {
                assert_eq!(ev.get_bool("ok"), Some(true));
                assert_eq!(ev.get_i64("hops"), Some(2));
                assert_eq!(ev.get_str("data"), Some("reply-1"));
                got_first = true;
            }
        }
    }
    assert!(got_first, "first reply timed out");
    assert_eq!(query_stats(&n0).get_i64("active_splices"), Some(0));
    assert_eq!(query_stats(&n1).get_i64("active_splices"), Some(0));
    assert_eq!(query_stats(&n2).get_i64("active_splices"), Some(0));

    n0.stop();
    n1.stop();
    n2.stop();
    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn forwarding_after_dropped_link_succeeds_without_leaked_splices() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-rq-dropfwd-")
        .tempdir_in("/tmp")
        .unwrap();
    let mut nodes = Vec::new();
    let mut socks = Vec::new();
    for id in 0..4usize {
        let sock = dir
            .path()
            .join(format!("df-{id}.sock"))
            .to_string_lossy()
            .into_owned();
        let route = format!("@mesh/n-{id}:svc");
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

    // Wait for initial path n0 -> n1 -> n3.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut ready = false;
    while Instant::now() < deadline {
        if let Some(entry) = find_route_entry(&query_routes(&nodes[0]), "@mesh/n-3:svc")
            && entry.get_i64("hops") == Some(2)
            && entry.get_i64("next_hop") == Some(1)
        {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(ready, "initial diamond convergence failed");

    // Drop link n1 -- n3 and wait for alternate forwarding path n0 -> n2 -> n3.
    drop_bidirectional_link(&nodes, 1, 3);
    let heal_deadline = Instant::now() + Duration::from_secs(5);
    let mut healed = false;
    while Instant::now() < heal_deadline {
        if let Some(entry) = find_route_entry(&query_routes(&nodes[0]), "@mesh/n-3:svc")
            && entry.get_i64("hops") == Some(2)
            && entry.get_i64("next_hop") == Some(2)
        {
            healed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(healed, "diamond failed to reroute via n2");

    // Forward traffic both n0 -> n2 -> n3 and n1 -> n0 -> n2 -> n3 after the drop.
    assert!(nodes[0].send_cmd(NodeCmd::CallAsync {
        req_id: 21,
        route: "@mesh/n-3:svc".to_owned(),
        payload: Value::Str("from-n0".to_owned()),
    }));
    assert!(nodes[1].send_cmd(NodeCmd::CallAsync {
        req_id: 22,
        route: "@mesh/n-3:svc".to_owned(),
        payload: Value::Str("from-n1".to_owned()),
    }));

    let mut got_n0 = false;
    let mut got_n1 = false;
    let fwd_deadline = Instant::now() + Duration::from_secs(5);
    while (!got_n0 || !got_n1) && Instant::now() < fwd_deadline {
        for ev in nodes[3].next_events(20, 8) {
            if ev.get_str("kind") == Some("request") {
                let in_id = ev.get_i64("in_id").unwrap();
                let payload = ev.get_str("payload").unwrap_or("").to_owned();
                let (tx, rx) = std::sync::mpsc::channel();
                assert!(nodes[3].send_cmd(NodeCmd::Reply {
                    in_id,
                    payload: Value::Str(format!("ack:{payload}")),
                    tx,
                }));
                assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Ok(())));
            }
        }
        for ev in nodes[0].next_events(10, 8) {
            if ev.get_str("kind") == Some("reply") && ev.get_i64("req_id") == Some(21) {
                assert_eq!(ev.get_bool("ok"), Some(true));
                assert_eq!(ev.get_i64("hops"), Some(2));
                assert_eq!(ev.get_str("data"), Some("ack:from-n0"));
                got_n0 = true;
            }
        }
        for ev in nodes[1].next_events(10, 8) {
            if ev.get_str("kind") == Some("reply") && ev.get_i64("req_id") == Some(22) {
                assert_eq!(ev.get_bool("ok"), Some(true));
                assert_eq!(ev.get_i64("hops"), Some(3));
                assert_eq!(ev.get_str("data"), Some("ack:from-n1"));
                got_n1 = true;
            }
        }
    }
    assert!(got_n0 && got_n1, "post-drop forwarding failed");

    for node in &nodes {
        assert_eq!(query_stats(node).get_i64("active_splices"), Some(0));
    }
    for node in &nodes {
        node.stop();
    }
    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn idle_converged_node_has_no_deadline_and_arms_exact_timers() {
    use super::types::{DesiredPeer, LSA_COALESCE_MS, SPF_COALESCE_MS};

    assert_eq!(ceiling_wait_ms(Duration::ZERO), 0);
    assert_eq!(ceiling_wait_ms(Duration::from_nanos(1)), 1);
    assert_eq!(ceiling_wait_ms(Duration::from_millis(1)), 1);
    assert_eq!(ceiling_wait_ms(Duration::from_micros(1500)), 2);
    assert_eq!(ceiling_wait_ms(Duration::from_millis(5)), 5);

    let dir = tempfile::Builder::new()
        .prefix("fmesh-rq-timers-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("n0.sock").to_string_lossy().into_owned();
    let peer_sock = dir.path().join("n1.sock").to_string_lossy().into_owned();
    let mut state = NodeState::new_for_test(0, &ResolvedEndpoint::Unix(sock)).unwrap();

    let now = Instant::now();
    // Fresh idle node has zero armed timers (blocks indefinitely until IO/command).
    assert_eq!(state.next_wait_ms(now), None);

    // Dirtying local LSA with a recent last_spf arms LsaFlush (5 ms) before SpfRecompute (15 ms).
    state.last_spf = Instant::now();
    state.mark_my_lsa_dirty();
    let wait_lsa = state
        .next_wait_ms(Instant::now())
        .expect("expected LSA timer");
    assert!((1..=LSA_COALESCE_MS).contains(&wait_lsa));

    // Flushing cancels both timers and returns to None.
    state.flush_ls_updates(true);
    assert_eq!(state.next_wait_ms(Instant::now()), None);

    // Dirtying local LSA with an expired last_spf makes SpfRecompute due immediately (0 ms);
    // firing it leaves only LsaFlush armed, and firing after LSA_COALESCE_MS settles to None.
    state.last_spf = Instant::now() - Duration::from_secs(1);
    state.mark_my_lsa_dirty();
    assert_eq!(state.next_wait_ms(Instant::now()), Some(0));
    state.fire_expired_timers(Instant::now());
    let wait_after_spf = state
        .next_wait_ms(Instant::now())
        .expect("expected LsaFlush timer after immediate SPF");
    assert!((1..=LSA_COALESCE_MS).contains(&wait_after_spf));
    state.my_lsa_dirty_since = Some(Instant::now() - Duration::from_millis(LSA_COALESCE_MS + 1));
    state.fire_expired_timers(Instant::now() + Duration::from_millis(LSA_COALESCE_MS + 1));
    // originate_my_lsa marks ls_dirty=true, so SpfRecompute is now armed until SPF_COALESCE_MS.
    let wait_after_lsa = state
        .next_wait_ms(Instant::now())
        .expect("expected SpfRecompute timer after LSA origination");
    assert!((1..=SPF_COALESCE_MS).contains(&wait_after_lsa));
    state.last_spf = Instant::now() - Duration::from_millis(SPF_COALESCE_MS + 1);
    state.fire_expired_timers(Instant::now() + Duration::from_millis(SPF_COALESCE_MS + 1));
    assert_eq!(state.next_wait_ms(Instant::now()), None);

    // Dirty remote LSA with recent last_spf arms SpfRecompute <= SPF_COALESCE_MS.
    state.last_spf = Instant::now();
    state.ls_dirty = true;
    state.sync_ls_timers();
    let wait_spf = state
        .next_wait_ms(Instant::now())
        .expect("expected SPF timer");
    assert!((1..=SPF_COALESCE_MS).contains(&wait_spf));
    state.recompute_ls_routes();
    assert_eq!(state.next_wait_ms(Instant::now()), None);

    // Disconnected desired peer (my_id 0 < peer_id 1) arms RetryPeers at 10 ms.
    let base = Instant::now();
    state.desired_peers.insert(
        1,
        DesiredPeer {
            target: ResolvedEndpoint::Unix(peer_sock),
            tls: None,
            headers: Vec::new(),
        },
    );
    state.sync_retry_timer(base);
    assert_eq!(state.next_wait_ms(base), Some(10));

    // While dial is in flight, RetryPeers is disarmed.
    state.pending_dials.insert(1);
    state.sync_retry_timer(base);
    assert_eq!(state.next_wait_ms(base), None);

    // Once connected, RetryPeers remains disarmed.
    state.pending_dials.remove(&1);
    let _peer_end = register_mesh_peer(&mut state, FIRST_CONN_TOKEN, 1);
    state.sync_retry_timer(base);
    assert_eq!(state.next_wait_ms(base), None);

    // Dropping the link re-arms RetryPeers (and marks LSA dirty).
    state.drop_conn(FIRST_CONN_TOKEN);
    assert!(state.retry_timer_armed);
    assert!(state.next_wait_ms(Instant::now()).is_some());

    // Removing the desired peer cancels RetryPeers; flushing LSA returns to None.
    state.desired_peers.remove(&1);
    state.sync_retry_timer(Instant::now());
    assert!(!state.retry_timer_armed);
    state.flush_ls_updates(true);
    assert_eq!(state.next_wait_ms(Instant::now()), None);

    state.cleanup_listener();
}
