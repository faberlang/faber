#[cfg(unix)]
use super::engine::{ChannelEngine, run_channel_thread};
#[cfg(unix)]
use super::tests::{field_i64, field_str};
#[cfg(unix)]
use super::transport::TransportStream;
#[cfg(unix)]
use super::types::{CallWaiter, ChannelCmd, EventInbox, MAX_READ_BYTES_PER_TURN};
#[cfg(unix)]
use super::ws::{NonBlockingWs, WsCarrier};
#[cfg(unix)]
use crate::http_reactor::parser::{HttpHeadParser, HttpParserConfig};
#[cfg(unix)]
use crate::http_reactor::ws_codec::{
    Role, encode_binary, serialize_server_upgrade_response, validate_server_upgrade_headers,
};
#[cfg(unix)]
use crate::reactor_wake::wake_channel;
#[cfg(unix)]
use crate::{Arg, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, RawFrame, Value, encode_raw_frame};
#[cfg(unix)]
use faber_channel_wire::sys::{set_nonblocking, tune_socket_buffers};
#[cfg(unix)]
use std::io::{Read, Write};
#[cfg(unix)]
use std::net::{TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(unix)]
use std::sync::{Arc, Condvar, Mutex, mpsc};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
struct TestEngine {
    engine: ChannelEngine,
    cmd_sender: crate::reactor_wake::CommandSender<ChannelCmd>,
    cmd_receiver: crate::reactor_wake::CommandReceiver<ChannelCmd>,
}

#[cfg(unix)]
impl TestEngine {
    fn new() -> Self {
        let (cmd_sender, cmd_receiver) = wake_channel::<ChannelCmd>().unwrap();
        let wake_rx = cmd_receiver.read_fd().unwrap();
        let events = Arc::new((Mutex::new(EventInbox::default()), Condvar::new()));
        let engine = ChannelEngine::new(wake_rx, events).unwrap();
        Self {
            engine,
            cmd_sender,
            cmd_receiver,
        }
    }

    fn events(&self) -> Vec<Value> {
        let (lock, _) = &*self.engine.events;
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.pop_batch(usize::MAX).0
    }
}

#[cfg(unix)]
impl Drop for TestEngine {
    fn drop(&mut self) {
        self.cmd_sender.close_write_fd();
        if let Some(fd) = self.cmd_receiver.read_fd() {
            self.engine.reactor.del_read(fd);
        }
        self.cmd_receiver.close_read_fd();
    }
}

/// Complete a client-side `NonBlockingWs` handshake where the server appends
/// `trailing_ws_wire` bytes directly onto the HTTP 101 response in one write so
/// `NonBlockingWs::rx_wire` retains them before `activate_client_peer`.
#[cfg(unix)]
fn ws_client_with_retained_bytes(trailing_ws_wire: &[u8]) -> (TransportStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let client_tcp = TcpStream::connect(addr).unwrap();
    client_tcp.set_nodelay(true).unwrap();
    set_nonblocking(client_tcp.as_raw_fd()).unwrap();
    let (mut server_tcp, _) = listener.accept().unwrap();
    server_tcp.set_nodelay(true).unwrap();

    let mut ws = NonBlockingWs::new_client(
        WsCarrier::Tcp(client_tcp),
        &format!("127.0.0.1:{}", addr.port()),
        "/chan",
        &[],
    )
    .unwrap();
    assert!(!ws.step_handshake().unwrap());

    let mut parser = HttpHeadParser::new(HttpParserConfig::default());
    let mut req_buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let head = loop {
        let n = server_tcp.read(&mut chunk).unwrap();
        assert!(n > 0);
        req_buf.extend_from_slice(&chunk[..n]);
        if let Some((h, _)) = parser.parse_request(&req_buf).unwrap() {
            break h;
        }
    };
    let headers: Vec<(String, String)> = head
        .headers
        .iter()
        .map(|(k, v)| (k.clone(), String::from_utf8_lossy(v).into_owned()))
        .collect();
    let accept = validate_server_upgrade_headers(&headers).unwrap();

    let mut wire = Vec::with_capacity(256 + trailing_ws_wire.len());
    serialize_server_upgrade_response(&mut wire, &accept, &[]).unwrap();
    wire.extend_from_slice(trailing_ws_wire);
    server_tcp.write_all(&wire).unwrap();

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match ws.step_handshake() {
            Ok(true) => break,
            Ok(false) => {
                assert!(Instant::now() < deadline, "ws client handshake timed out");
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(err) => panic!("ws handshake failed: {err}"),
        }
    }
    assert!(
        ws.has_buffered_read(),
        "expected trailing WebSocket bytes to remain buffered after HTTP 101"
    );
    (TransportStream::Ws(Box::new(ws)), server_tcp)
}

#[cfg(unix)]
fn attach_call_waiter(
    engine: &mut ChannelEngine,
    name: &str,
    conv_id: u32,
) -> mpsc::Receiver<Result<Value, String>> {
    let pid = *engine.name_to_peer.get(name).unwrap();
    let (tx, rx) = mpsc::channel();
    engine
        .peers
        .get_mut(&pid)
        .unwrap()
        .calls
        .insert(conv_id, CallWaiter { item: None, tx });
    rx
}

#[cfg(unix)]
fn encode_item_frame(conv_id: u32, seq: u32, val: &Value, end_stream: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let flags = if end_stream { FLAG_END_STREAM } else { 0 };
    let frame = RawFrame::with_value(FrameKind::Item, flags, 1, conv_id, seq, "", val);
    encode_raw_frame(&frame, &mut out).unwrap();
    out
}

#[cfg(unix)]
#[test]
fn fragmented_ws_trailing_bytes_drain_without_second_os_readiness_edge() {
    let mut t = TestEngine::new();

    // Split one FCH1 Item frame across two binary WebSocket frames and coalesce
    // both directly behind the HTTP 101 response so no second OS edge arrives.
    let expected = Value::Str("reassembled-across-two-ws-frames".to_owned());
    let fch_bytes = encode_item_frame(1, 1, &expected, true);
    let mid = fch_bytes.len() / 2;
    let mut trailing_ws = Vec::new();
    encode_binary(&mut trailing_ws, Role::Server, &fch_bytes[..mid]).unwrap();
    encode_binary(&mut trailing_ws, Role::Server, &fch_bytes[mid..]).unwrap();

    let (ws_stream, _server_tcp) = ws_client_with_retained_bytes(&trailing_ws);
    t.engine
        .activate_client_peer(
            "frag".to_owned(),
            "ws://127.0.0.1/chan".to_owned(),
            ws_stream,
        )
        .unwrap();
    let call_rx = attach_call_waiter(&mut t.engine, "frag", 1);

    assert_eq!(t.engine.ready_read_len(), 1);
    t.engine.reset_read_queue_stats();

    // Drain purely from the explicit ready queue without calling reactor.wait().
    t.engine.drain_buffered_reads();

    assert_eq!(call_rx.try_recv().unwrap(), Ok(expected));
    assert_eq!(t.engine.ready_read_len(), 0);
    let stats = t.engine.read_queue_stats();
    assert_eq!(stats.visited, 1);
    assert_eq!(stats.popped, 1);
    assert_eq!(stats.rejected, 0);
}

#[cfg(unix)]
#[test]
fn drain_buffered_reads_skips_idle_peers_and_counts_visits() {
    const IDLE_PEERS: usize = 64;
    let mut t = TestEngine::new();
    let mut _idle_ends = Vec::with_capacity(IDLE_PEERS);

    for i in 0..IDLE_PEERS {
        let (a, b) = UnixStream::pair().unwrap();
        set_nonblocking(a.as_raw_fd()).unwrap();
        set_nonblocking(b.as_raw_fd()).unwrap();
        t.engine
            .activate_client_peer(
                format!("idle-{i}"),
                format!("unix:///idle-{i}"),
                TransportStream::Unix(a),
            )
            .unwrap();
        _idle_ends.push(b);
    }

    let expected = Value::Str("only-ready-peer".to_owned());
    let fch_bytes = encode_item_frame(7, 1, &expected, true);
    let mut trailing_ws = Vec::new();
    encode_binary(&mut trailing_ws, Role::Server, &fch_bytes).unwrap();
    let (ws_stream, _server_tcp) = ws_client_with_retained_bytes(&trailing_ws);
    t.engine
        .activate_client_peer(
            "hot".to_owned(),
            "ws://127.0.0.1/chan".to_owned(),
            ws_stream,
        )
        .unwrap();
    let call_rx = attach_call_waiter(&mut t.engine, "hot", 7);

    assert_eq!(t.engine.read_queue_len(), IDLE_PEERS + 1);
    assert_eq!(t.engine.ready_read_len(), 1);
    t.engine.reset_read_queue_stats();

    t.engine.drain_buffered_reads();

    assert_eq!(call_rx.try_recv().unwrap(), Ok(expected));
    let after_first = t.engine.read_queue_stats();
    assert_eq!(
        after_first.visited, 1,
        "must visit only the 1 ready peer, skipping all {IDLE_PEERS} idle peers"
    );
    assert_eq!(after_first.popped, 1);
    assert_eq!(t.engine.ready_read_len(), 0);

    // Calling drain again when idle must inspect zero entries.
    t.engine.drain_buffered_reads();
    let after_idle = t.engine.read_queue_stats();
    assert_eq!(after_idle.visited, 1);
    assert_eq!(after_idle.popped, 1);
}

#[cfg(unix)]
#[test]
fn busy_peer_requeues_fairly_without_starving_cold_peer() {
    let mut t = TestEngine::new();

    // Build > 3x MAX_READ_BYTES_PER_TURN of framed chunks on the busy peer.
    let chunk_size = 32 * 1024;
    let total_chunks = (MAX_READ_BYTES_PER_TURN * 3) / chunk_size + 4;
    let (busy_reader, mut busy_writer) = UnixStream::pair().unwrap();
    set_nonblocking(busy_reader.as_raw_fd()).unwrap();
    tune_socket_buffers(busy_reader.as_raw_fd(), 2 * 1024 * 1024);
    tune_socket_buffers(busy_writer.as_raw_fd(), 2 * 1024 * 1024);

    let writer_thread = std::thread::spawn(move || {
        let mut wire = Vec::with_capacity(chunk_size + 64);
        for seq in 1..=u32::try_from(total_chunks).unwrap() {
            wire.clear();
            let payload = Value::Bytes(vec![u8::try_from(seq & 0xFF).unwrap(); chunk_size]);
            let frame = RawFrame::with_value(FrameKind::Item, 0, 1, 1, seq, "", &payload);
            encode_raw_frame(&frame, &mut wire).unwrap();
            busy_writer.write_all(&wire).unwrap();
        }
        busy_writer
    });

    // Cold peer sends a single small reply.
    let (cold_reader, mut cold_writer) = UnixStream::pair().unwrap();
    set_nonblocking(cold_reader.as_raw_fd()).unwrap();
    let cold_expected = Value::Str("cold-reply".to_owned());
    cold_writer
        .write_all(&encode_item_frame(99, 1, &cold_expected, true))
        .unwrap();

    t.engine
        .activate_client_peer(
            "busy".to_owned(),
            "unix:///busy".to_owned(),
            TransportStream::Unix(busy_reader),
        )
        .unwrap();
    t.engine
        .activate_client_peer(
            "cold".to_owned(),
            "unix:///cold".to_owned(),
            TransportStream::Unix(cold_reader),
        )
        .unwrap();

    // Wait briefly so the writer thread fills at least one read budget before turn 1.
    std::thread::sleep(Duration::from_millis(20));

    let busy_pid = *t.engine.name_to_peer.get("busy").unwrap();
    let cold_pid = *t.engine.name_to_peer.get("cold").unwrap();
    let busy_stream_id = 500i64;
    t.engine.peers.get_mut(&busy_pid).unwrap().streams.insert(
        1,
        super::types::ClientStreamMeta {
            stream_id: busy_stream_id,
            peer_name: "busy".to_owned(),
            unacked_bytes: 0,
            send_finished: false,
            sink: None,
        },
    );
    t.engine
        .stream_to_peer
        .insert(busy_stream_id, (busy_pid, 1));
    let cold_rx = attach_call_waiter(&mut t.engine, "cold", 99);

    // Enqueue busy BEFORE cold to verify busy cannot starve cold on turn 1.
    t.engine.mark_client_ready(busy_pid);
    t.engine.mark_client_ready(cold_pid);
    t.engine.reset_read_queue_stats();

    t.engine.drain_buffered_reads();

    assert_eq!(
        cold_rx.try_recv().unwrap(),
        Ok(cold_expected),
        "cold peer must be serviced on the very first turn behind a busy peer"
    );
    let turn1 = t.engine.read_queue_stats();
    assert_eq!(turn1.visited, 2);
    assert_eq!(turn1.popped, 2);
    assert_eq!(turn1.requeued, 1, "busy peer must requeue at FIFO tail");

    // Continue draining until all chunks from busy arrive in strict sequence order.
    let mut seqs = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while seqs.len() < total_chunks && Instant::now() < deadline {
        for ev in t.events() {
            if ev.get_str("kind") == Some("item")
                && let Some(seq) = ev.get_i64("seq")
            {
                seqs.push(u32::try_from(seq).unwrap());
            }
        }
        if seqs.len() < total_chunks {
            if t.engine.ready_read_len() == 0 {
                t.engine.mark_client_ready(busy_pid);
            }
            t.engine.drain_buffered_reads();
        }
    }
    drop(writer_thread.join().unwrap());
    let expected_seqs: Vec<u32> = (1..=u32::try_from(total_chunks).unwrap()).collect();
    assert_eq!(seqs, expected_seqs);
}

#[cfg(unix)]
#[test]
fn disconnect_during_queued_read_rejects_stale_token_cleanly() {
    let mut t = TestEngine::new();

    // Case 1: Disconnect before drain unlinks the queued peer so drain skips it.
    let fch_bytes = encode_item_frame(1, 1, &Value::Str("dropped".to_owned()), true);
    let mut trailing_ws = Vec::new();
    encode_binary(&mut trailing_ws, Role::Server, &fch_bytes).unwrap();
    let (ws1, _srv1) = ws_client_with_retained_bytes(&trailing_ws);
    t.engine
        .activate_client_peer("gone-early".to_owned(), "ws://127.0.0.1/1".to_owned(), ws1)
        .unwrap();
    let early_pid = *t.engine.name_to_peer.get("gone-early").unwrap();
    let stale_early = t.engine.peers.get(&early_pid).unwrap().ready_token;
    assert_eq!(t.engine.ready_read_len(), 1);

    t.engine.drop_peer(early_pid, false);
    assert_eq!(t.engine.ready_read_len(), 0);
    assert_eq!(t.engine.read_queue_len(), 0);

    t.engine.reset_read_queue_stats();
    t.engine.drain_buffered_reads();
    assert_eq!(t.engine.read_queue_stats().visited, 0);
    assert!(!t.engine.read_queue.mark_ready(stale_early));
    assert_eq!(t.engine.read_queue_stats().rejected, 1);

    // Case 2: Reconnect reuses the freed slot with an incremented generation.
    let (a, _b) = UnixStream::pair().unwrap();
    set_nonblocking(a.as_raw_fd()).unwrap();
    t.engine
        .activate_client_peer(
            "reconnected".to_owned(),
            "unix:///reconnected".to_owned(),
            TransportStream::Unix(a),
        )
        .unwrap();
    let reconn_pid = *t.engine.name_to_peer.get("reconnected").unwrap();
    let new_token = t.engine.peers.get(&reconn_pid).unwrap().ready_token;
    assert_eq!(new_token.index, stale_early.index);
    assert_ne!(new_token.generation, stale_early.generation);
    assert!(!t.engine.read_queue.mark_ready(stale_early));
    assert_eq!(t.engine.read_queue_stats().rejected, 2);

    // Case 3: Disconnect triggered mid-turn by a corrupt FCH1 frame after a valid frame.
    let mut mixed_fch = encode_item_frame(5, 1, &Value::Str("before-corrupt".to_owned()), true);
    mixed_fch.extend_from_slice(b"NOT_VALID_FCH1_FRAME_HEADER_00000000");
    let mut mixed_ws = Vec::new();
    encode_binary(&mut mixed_ws, Role::Server, &mixed_fch).unwrap();
    let (ws2, _srv2) = ws_client_with_retained_bytes(&mixed_ws);
    t.engine
        .activate_client_peer("mid-drop".to_owned(), "ws://127.0.0.1/2".to_owned(), ws2)
        .unwrap();
    let mid_pid = *t.engine.name_to_peer.get("mid-drop").unwrap();
    let stale_mid = t.engine.peers.get(&mid_pid).unwrap().ready_token;
    let mid_rx = attach_call_waiter(&mut t.engine, "mid-drop", 5);

    t.engine.drain_buffered_reads();

    assert_eq!(
        mid_rx.try_recv().unwrap(),
        Ok(Value::Str("before-corrupt".to_owned()))
    );
    assert!(!t.engine.peers.contains_key(&mid_pid));
    assert_eq!(t.engine.ready_read_len(), 0);
    assert!(!t.engine.read_queue.finish_turn(stale_mid, true));
    assert_eq!(t.engine.read_queue_stats().rejected, 3);
    assert!(
        t.events()
            .iter()
            .any(|ev| ev.get_str("kind") == Some("peer_disconnected")
                && ev.get_str("peer") == Some("mid-drop"))
    );
}

#[cfg(unix)]
#[test]
fn reverse_order_reply_control_preserves_correlation() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-rev-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("rev.sock").to_string_lossy().into_owned();
    serve(
        "faber:channel/listen",
        &[
            Arg::Str("rev".into()),
            Arg::Str(sock.clone()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:channel/connect",
        &[Arg::Str("rev".into()), Arg::Str(sock)],
    )
    .unwrap()
    .unwrap();

    let call_a = std::thread::spawn(|| {
        serve(
            "faber:channel/call",
            &[
                Arg::Str("rev".into()),
                Arg::Str("@test/rev:a".into()),
                Arg::Str("req-a".into()),
            ],
        )
        .unwrap()
        .unwrap()
    });
    let call_b = std::thread::spawn(|| {
        serve(
            "faber:channel/call",
            &[
                Arg::Str("rev".into()),
                Arg::Str("@test/rev:b".into()),
                Arg::Str("req-b".into()),
            ],
        )
        .unwrap()
        .unwrap()
    });

    let mut in_a = None;
    let mut in_b = None;
    let deadline = Instant::now() + Duration::from_secs(5);
    while (in_a.is_none() || in_b.is_none()) && Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(16)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open") {
                match field_str(&ev, "route") {
                    Some("@test/rev:a") => in_a = field_i64(&ev, "in_id"),
                    Some("@test/rev:b") => in_b = field_i64(&ev, "in_id"),
                    _ => {}
                }
            }
        }
    }
    let in_a = in_a.expect("missing inbound_open for call_a");
    let in_b = in_b.expect("missing inbound_open for call_b");

    // Reply in reverse order: B first, then A.
    serve(
        "faber:channel/reply",
        &[Arg::Int(in_b), Arg::Str("reply-b".into())],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:channel/reply",
        &[Arg::Int(in_a), Arg::Str("reply-a".into())],
    )
    .unwrap()
    .unwrap();

    assert_eq!(call_b.join().unwrap(), Reply::Str("reply-b".into()));
    assert_eq!(call_a.join().unwrap(), Reply::Str("reply-a".into()));

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn command_wake_helper_handles_reset_and_closed_sender_cleanly() {
    let (cmd_sender, mut cmd_receiver) = wake_channel::<ChannelCmd>().unwrap();
    let events = Arc::new((Mutex::new(EventInbox::default()), Condvar::new()));
    let worker = std::thread::spawn(move || run_channel_thread(&mut cmd_receiver, events));

    let (tx, rx) = mpsc::channel();
    assert!(cmd_sender.send(ChannelCmd::Reset { tx }).is_accepted());
    assert_eq!(rx.recv_timeout(Duration::from_secs(3)), Ok(()));

    cmd_sender.begin_shutdown(None);
    worker.join().unwrap();
    cmd_sender.close_write_fd();
}

#[cfg(unix)]
#[test]
fn idle_engine_waits_indefinitely_and_retry_deadlines_bound_wait() {
    use super::transport::ResolvedEndpoint;
    use super::types::RetryConnect;

    let mut t = TestEngine::new();
    let now = Instant::now();

    // Completely idle engine has zero periodic wakeups.
    assert_eq!(t.engine.next_wait_ms(now), None);

    let make_retry = |name: &str, path: &str, deadline: Instant| {
        let (tx, rx) = mpsc::channel();
        (
            RetryConnect {
                name: name.to_owned(),
                endpoint: format!("unix://{path}"),
                target: ResolvedEndpoint::Unix(path.to_owned()),
                addr_idx: 0,
                tls: None,
                headers: Vec::new(),
                deadline,
                tx,
            },
            rx,
        )
    };

    // Armed retry schedules min(now + 10ms, deadline) and uses ceiling ms wait.
    let (r1, rx1) = make_retry(
        "r1",
        "/tmp/fch-nonexistent-r1.sock",
        now + Duration::from_millis(50),
    );
    t.engine.schedule_retry_connect(r1, now);
    assert_eq!(t.engine.next_wait_ms(now), Some(10));
    assert_eq!(
        t.engine.next_wait_ms(now + Duration::from_micros(8_500)),
        Some(2)
    );
    assert_eq!(
        t.engine.next_wait_ms(now + Duration::from_micros(9_500)),
        Some(1)
    );
    assert_eq!(
        t.engine.next_wait_ms(now + Duration::from_millis(10)),
        Some(0)
    );

    // Polling before due time leaves the retry armed.
    t.engine.poll_retry_connects(now + Duration::from_millis(5));
    assert!(matches!(rx1.try_recv(), Err(mpsc::TryRecvError::Empty)));
    assert_eq!(
        t.engine.next_wait_ms(now + Duration::from_millis(5)),
        Some(5)
    );

    // Cancellation removes both map entry and heap deadline, returning wait to None.
    t.engine.cancel_connecting_by_name("r1");
    let err = rx1.try_recv().unwrap().unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::ConnectionAborted);
    assert!(t.engine.retry_connects.is_empty());
    assert!(t.engine.retry_deadlines.is_empty());
    assert_eq!(t.engine.next_wait_ms(now), None);

    // Deadline shorter than 10ms caps the scheduled wake and expires cleanly.
    let (r2, rx2) = make_retry(
        "r2",
        "/tmp/fch-nonexistent-r2.sock",
        now + Duration::from_millis(4),
    );
    t.engine.schedule_retry_connect(r2, now);
    assert_eq!(t.engine.next_wait_ms(now), Some(4));
    t.engine.poll_retry_connects(now + Duration::from_millis(4));
    let err = rx2.try_recv().unwrap().unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::WouldBlock);
    assert!(t.engine.retry_connects.is_empty());
    assert!(t.engine.retry_deadlines.is_empty());
    assert_eq!(t.engine.next_wait_ms(now), None);

    // Only due retry entries fire while later entries stay scheduled.
    let (early, rx_early) = make_retry(
        "early",
        "/tmp/fch-nonexistent-early.sock",
        now + Duration::from_millis(100),
    );
    let (late, rx_late) = make_retry(
        "late",
        "/tmp/fch-nonexistent-late.sock",
        now + Duration::from_millis(100),
    );
    t.engine.schedule_retry_connect(early, now);
    t.engine
        .schedule_retry_connect(late, now + Duration::from_millis(5));
    t.engine
        .poll_retry_connects(now + Duration::from_millis(10));
    assert!(rx_early.try_recv().unwrap().is_err());
    assert!(matches!(rx_late.try_recv(), Err(mpsc::TryRecvError::Empty)));
    assert_eq!(
        t.engine.next_wait_ms(now + Duration::from_millis(10)),
        Some(5)
    );

    // Reset clears remaining retries and returns wait to None.
    t.engine.reset_all();
    let err = rx_late.try_recv().unwrap().unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::ConnectionAborted);
    assert!(t.engine.retry_connects.is_empty());
    assert!(t.engine.retry_deadlines.is_empty());
    assert_eq!(t.engine.next_wait_ms(now), None);

    // Ready reads override scheduled retry deadline with immediate poll (Some(0)).
    let (later, _rx_later) = make_retry(
        "later",
        "/tmp/fch-nonexistent-later.sock",
        now + Duration::from_secs(5),
    );
    t.engine.schedule_retry_connect(later, now);
    assert_eq!(t.engine.next_wait_ms(now), Some(10));
    let (a, _b) = UnixStream::pair().unwrap();
    set_nonblocking(a.as_raw_fd()).unwrap();
    t.engine
        .activate_client_peer(
            "ready-peer".to_owned(),
            "unix:///ready".to_owned(),
            TransportStream::Unix(a),
        )
        .unwrap();
    let pid = *t.engine.name_to_peer.get("ready-peer").unwrap();
    t.engine.mark_client_ready(pid);
    assert_eq!(t.engine.next_wait_ms(now), Some(0));
}
