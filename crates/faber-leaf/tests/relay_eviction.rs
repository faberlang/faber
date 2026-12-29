#![cfg(unix)]

use faber_channel_wire::relay::{Action, ConnectionId, Relay};
use faber_leaf::{Arg, Reply, mesh};
use std::collections::{HashMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};

const ROUTE: &str = "@test/relay:echo";
fn call(op: &str, args: &[Arg]) -> Reply {
    mesh::serve(&format!("mesh:{op}"), args).unwrap().unwrap()
}
fn int(value: Reply) -> i64 {
    if let Reply::Int(n) = value {
        n
    } else {
        panic!("expected integer: {value:?}")
    }
}
fn field<'a>(value: &'a Reply, key: &str) -> Option<&'a Reply> {
    if let Reply::Map(fields) = value {
        fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    } else {
        None
    }
}
fn text<'a>(value: &'a Reply, key: &str) -> Option<&'a str> {
    if let Some(Reply::Str(s)) = field(value, key) {
        Some(s)
    } else {
        None
    }
}
fn number(value: &Reply, key: &str) -> Option<i64> {
    if let Some(Reply::Int(n)) = field(value, key) {
        Some(*n)
    } else {
        None
    }
}
fn events(node: i64) -> Vec<Reply> {
    if let Reply::List(events) = call("next_events", &[Arg::Int(node), Arg::Int(20), Arg::Int(32)])
    {
        events
    } else {
        panic!("expected events")
    }
}
fn await_event(node: i64, kind: &str) -> Reply {
    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline {
        if let Some(event) = events(node)
            .into_iter()
            .find(|e| text(e, "kind") == Some(kind))
        {
            return event;
        }
    }
    panic!("timed out waiting for {kind}")
}
struct Peer {
    socket: TcpStream,
    queue: VecDeque<u8>,
}
fn actions(actions: Vec<Action>, peers: &mut HashMap<ConnectionId, Peer>) {
    for action in actions {
        match action {
            Action::Send { connection, bytes } => peers
                .get_mut(&connection)
                .expect("unknown send target")
                .queue
                .extend(bytes),
            Action::Close { connection } => {
                peers.remove(&connection);
            }
        }
    }
}
fn host(listener: TcpListener, stop: Arc<AtomicBool>) -> (usize, usize, usize) {
    listener.set_nonblocking(true).unwrap();
    let mut bytes = Relay::new(3, 1).checkpoint().unwrap();
    let mut peers: HashMap<ConnectionId, Peer> = HashMap::new();
    let mut next = 1;
    let mut callbacks = 0;
    let mut max_snapshot = bytes.len();
    let mut split = 0;
    while !stop.load(Ordering::Relaxed) {
        if let Ok((socket, _)) = listener.accept() {
            assert!(next <= 2, "unexpected reconnect");
            socket.set_nonblocking(true).unwrap();
            let id = ConnectionId {
                slot: next,
                generation: 1,
            };
            next += 1;
            let mut relay = Relay::restore(&bytes).unwrap();
            relay.connect(id, None).unwrap();
            peers.insert(
                id,
                Peer {
                    socket,
                    queue: VecDeque::new(),
                },
            );
            actions(relay.take_actions(), &mut peers);
            bytes = relay.checkpoint().unwrap();
        }
        for id in peers.keys().copied().collect::<Vec<_>>() {
            let mut buffer = vec![0; 131072];
            let n = match peers.get_mut(&id).unwrap().socket.read(&mut buffer) {
                Ok(0) => {
                    let mut relay = Relay::restore(&bytes).unwrap();
                    relay.close(id).unwrap();
                    peers.remove(&id);
                    actions(relay.take_actions(), &mut peers);
                    bytes = relay.checkpoint().unwrap();
                    continue;
                }
                Ok(n) => n,
                Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                Err(e) => panic!("read: {e}"),
            };
            // Split every read, including headers and large payloads, across reconstructions.
            let cut = if n > 5 {
                if n > 8192 {
                    split += 1;
                    n / 2
                } else {
                    5
                }
            } else {
                n
            };
            for fragment in [&buffer[..cut], &buffer[cut..n]] {
                if fragment.is_empty() {
                    continue;
                }
                let mut relay = Relay::restore(&bytes).unwrap();
                relay.input(id, fragment).unwrap();
                actions(relay.take_actions(), &mut peers);
                bytes = relay.checkpoint().unwrap();
                max_snapshot = max_snapshot.max(bytes.len());
                callbacks += 1;
            }
        }
        for peer in peers.values_mut() {
            while !peer.queue.is_empty() {
                let (first, _) = peer.queue.as_slices();
                match peer.socket.write(first) {
                    Ok(0) => panic!("short write"),
                    Ok(n) => {
                        peer.queue.drain(..n);
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(e) => panic!("write: {e}"),
                }
            }
        }
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(next, 3, "expected exactly two lifetime connections");
    assert_eq!(Relay::restore(&bytes).unwrap().active_splices(), 0);
    (callbacks, max_snapshot, split)
}

#[test]
fn native_peers_survive_relay_eviction() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("tcp://{}", listener.local_addr().unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let task = {
        let stop = stop.clone();
        thread::spawn(move || host(listener, stop))
    };
    let server = int(call(
        "start_node",
        &[
            Arg::Int(1),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Str(ROUTE.into()),
        ],
    ));
    let client = int(call(
        "start_node",
        &[
            Arg::Int(2),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Str(String::new()),
        ],
    ));
    for node in [server, client] {
        assert_eq!(
            call(
                "add_link",
                &[Arg::Int(node), Arg::Int(3), Arg::Str(address.clone())]
            ),
            Reply::Bool(true)
        );
    }
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        let routes = call("routes", &[Arg::Int(client)]);
        if let Some(Reply::List(rows)) = field(&routes, "routes") {
            if rows
                .iter()
                .any(|r| text(r, "route") == Some(ROUTE) && number(r, "hops") == Some(2))
            {
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "route discovery timeout: {routes:?}"
        );
        thread::sleep(Duration::from_millis(10));
    }
    for id in 0..4 {
        call(
            "call_async",
            &[
                Arg::Int(client),
                Arg::Int(id),
                Arg::Str(ROUTE.into()),
                Arg::Str(format!("call-{id}")),
            ],
        );
    }
    let mut incoming = Vec::new();
    while incoming.len() < 4 {
        for event in events(server) {
            if text(&event, "kind") == Some("request") {
                incoming.push(event);
            }
        }
        assert!(Instant::now() < deadline);
    }
    for event in incoming.iter().rev() {
        call(
            "reply",
            &[
                Arg::Int(server),
                Arg::Int(number(event, "in_id").unwrap()),
                Arg::Str(text(event, "payload").unwrap().into()),
            ],
        );
    }
    let mut replies = Vec::new();
    while replies.len() < 4 {
        for event in events(client) {
            if text(&event, "kind") == Some("reply") {
                let id = number(&event, "req_id").unwrap();
                assert_eq!(text(&event, "data"), Some(format!("call-{id}").as_str()));
                replies.push(id);
            }
        }
        assert!(Instant::now() < deadline);
    }
    assert_eq!(replies, vec![3, 2, 1, 0]);
    let sid = int(call(
        "open",
        &[Arg::Int(client), Arg::Str(ROUTE.into()), Arg::Nil],
    ));
    call(
        "send",
        &[Arg::Int(client), Arg::Int(sid), Arg::Str("chunk".into())],
    );
    call("finish_send", &[Arg::Int(client), Arg::Int(sid)]);
    let mut incoming = None;
    let mut got_send = false;
    let mut half_closed = false;
    while !half_closed {
        for event in events(server) {
            match text(&event, "kind") {
                Some("request") => incoming = number(&event, "in_id"),
                Some("inbound_send") => {
                    assert_eq!(number(&event, "in_id"), incoming);
                    assert_eq!(text(&event, "payload"), Some("chunk"));
                    got_send = true;
                }
                Some("inbound_done") => {
                    assert_eq!(number(&event, "in_id"), incoming);
                    half_closed = true;
                }
                _ => {}
            }
        }
        assert!(Instant::now() < deadline, "half-close timeout");
    }
    assert!(got_send);
    let incoming = incoming.unwrap();
    let mut sent = 0usize;
    let mut received = 0usize;
    let mut done = false;
    let mut backpressured = false;
    let deadline = Instant::now() + Duration::from_secs(8);
    while !done && Instant::now() < deadline {
        if sent < 24
            && call(
                "push_item",
                &[
                    Arg::Int(server),
                    Arg::Int(incoming),
                    Arg::Bytes(vec![sent as u8; 65536]),
                ],
            ) == Reply::Bool(true)
        {
            sent += 1;
            if sent == 24 {
                call("finish", &[Arg::Int(server), Arg::Int(incoming)]);
            }
            continue;
        }
        if sent < 24 {
            backpressured = true;
        }
        for event in events(client) {
            match text(&event, "kind") {
                Some("item") => {
                    if let Some(Reply::Bytes(data)) = field(&event, "data") {
                        assert_eq!(data, &vec![received as u8; 65536]);
                        received += 1;
                    } else {
                        panic!("missing bytes");
                    }
                }
                Some("done") => done = true,
                _ => {}
            }
        }
    }
    assert_eq!((sent, received, done), (24, 24, true));
    assert!(backpressured, "expected the initial credit to be exhausted");
    let sid = int(call(
        "open",
        &[Arg::Int(client), Arg::Str(ROUTE.into()), Arg::Nil],
    ));
    let request = await_event(server, "request");
    call("close", &[Arg::Int(client), Arg::Int(sid)]);
    let cancelled = await_event(server, "inbound_cancel");
    assert_eq!(number(&cancelled, "in_id"), number(&request, "in_id"));
    stop.store(true, Ordering::Relaxed);
    let (callbacks, max_snapshot, split) = task.join().unwrap();
    for node in [client, server] {
        call("stop_node", &[Arg::Int(node)]);
    }
    assert!(callbacks > 10 && split > 0);
    eprintln!(
        "relay callbacks={callbacks}, maximum snapshot={max_snapshot} bytes, large reads split={split}"
    );
}

#[test]
fn stale_sessions_and_interrupted_delivery_are_not_replayed_implicitly() {
    use faber_channel_wire::relay::{CheckpointError, RelayError};
    let id = ConnectionId {
        slot: 7,
        generation: 1,
    };
    let mut relay = Relay::new(0, 1);
    relay.connect(id, Some(1)).unwrap();
    assert_eq!(relay.checkpoint(), Err(CheckpointError::PendingActions));
    let sends = relay.take_actions();
    assert!(
        sends
            .iter()
            .any(|action| matches!(action, Action::Send { .. }))
    );
    let checkpoint = relay.checkpoint().unwrap();
    let Action::Send { bytes: frame, .. } = &sends[0] else {
        panic!("expected send")
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut writer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut reader, _) = listener.accept().unwrap();
    let partial = frame.len() / 2;
    writer.write_all(&frame[..partial]).unwrap();
    writer.shutdown(std::net::Shutdown::Both).unwrap();
    let mut delivered = Vec::new();
    reader.read_to_end(&mut delivered).unwrap();
    assert_eq!(delivered, frame[..partial]);
    assert_eq!(
        Relay::new(0, 2).input(id, &[]),
        Err(RelayError::UnknownConnection)
    );
    let mut restored = Relay::restore(&checkpoint).unwrap();
    // The host cannot infer whether a drained send reached the socket.
    assert!(restored.take_actions().is_empty());
    restored.close(id).unwrap();
    restored.take_actions();
    let checkpoint = restored.checkpoint().unwrap();
    let mut restored = Relay::restore(&checkpoint).unwrap();
    assert_eq!(restored.input(id, &[]), Err(RelayError::UnknownConnection));
    assert_eq!(restored.connect(id, None), Err(RelayError::StaleGeneration));
    let fresh = ConnectionId {
        slot: 7,
        generation: 2,
    };
    restored.connect(fresh, None).unwrap();
    assert_eq!(restored.input(id, &[]), Err(RelayError::UnknownConnection));
    restored.close(fresh).unwrap();
    assert_eq!(restored.active_splices(), 0);
}
