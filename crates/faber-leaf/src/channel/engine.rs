//! Single-reactor non-blocking UDS client and server multiplexing engine for `faber:channel`.

use super::conn::{EventInbox, INITIAL_STREAM_WINDOW, WINDOW_UPDATE_THRESHOLD, WireConn};
use faber_channel_wire::protocol::{
    FLAG_END_STREAM, FrameKind, RawFrame, Value, decode_value, decode_window_update,
    encode_value_vec, encode_window_update,
};
use faber_channel_wire::reactor::{Event, Reactor};
use faber_channel_wire::sys::{
    DEFAULT_UDS_BUF_BYTES, close_fd, current_uid, drain_wake, ignore_sigpipe, peer_uid,
    set_nonblocking, tune_socket_buffers,
};

use std::collections::HashMap;
use std::io::{self, Read};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, mpsc};

const TOKEN_WAKE: u64 = 0;
const KIND_SHIFT: u32 = 56;
const KIND_CLIENT_PEER: u64 = 1;
const KIND_LISTENER: u64 = 2;
const KIND_SERVER_CLIENT: u64 = 3;

const fn make_token(kind: u64, id: u64) -> u64 {
    (kind << KIND_SHIFT) | (id & ((1u64 << KIND_SHIFT) - 1))
}

const fn split_token(token: u64) -> (u64, u64) {
    (token >> KIND_SHIFT, token & ((1u64 << KIND_SHIFT) - 1))
}

/// Commands dispatched from calling threads to the channel reactor thread.
pub(super) enum ChannelCmd {
    Connect {
        name: String,
        sock_path: String,
        tx: mpsc::Sender<Result<bool, String>>,
    },
    Disconnect {
        name: String,
        tx: mpsc::Sender<bool>,
    },
    Call {
        peer_name: String,
        route: String,
        payload: Value,
        tx: mpsc::Sender<Result<Value, String>>,
    },
    Open {
        peer_name: String,
        route: String,
        payload: Value,
        tx: mpsc::Sender<Result<i64, String>>,
    },
    Send {
        stream_id: i64,
        payload: Value,
        tx: mpsc::Sender<Result<(), String>>,
    },
    Close {
        stream_id: i64,
        tx: mpsc::Sender<Result<(), String>>,
    },
    GrantCredit {
        grants: Vec<(i64, u32)>,
    },
    Listen {
        name: String,
        sock_path: String,
        same_uid_only: bool,
        tx: mpsc::Sender<Result<bool, String>>,
    },
    StopListen {
        name: String,
        tx: mpsc::Sender<bool>,
    },
    Reply {
        in_id: i64,
        payload: Value,
        tx: mpsc::Sender<Result<(), String>>,
    },
    ReplyError {
        in_id: i64,
        message: String,
        tx: mpsc::Sender<Result<(), String>>,
    },
    PushItem {
        in_id: i64,
        payload: Value,
        tx: mpsc::Sender<Result<bool, String>>,
    },
    Finish {
        in_id: i64,
        tx: mpsc::Sender<Result<(), String>>,
    },
    Reset {
        tx: mpsc::Sender<()>,
    },
}

struct CallWaiter {
    item: Option<Value>,
    tx: mpsc::Sender<Result<Value, String>>,
}

struct ClientStreamMeta {
    stream_id: i64,
    peer_name: String,
    unacked_bytes: u32,
}

struct ClientPeer {
    name: String,
    sock_path: String,
    conn: WireConn,
    next_conv_id: u32,
    calls: HashMap<u32, CallWaiter>,
    streams: HashMap<u32, ClientStreamMeta>,
}

impl ClientPeer {
    fn new(id: u64, name: String, sock_path: String, stream: UnixStream) -> Self {
        Self {
            name,
            sock_path,
            conn: WireConn::new(make_token(KIND_CLIENT_PEER, id), stream),
            next_conv_id: 1,
            calls: HashMap::new(),
            streams: HashMap::new(),
        }
    }

    fn alloc_conv(&mut self) -> u32 {
        let id = self.next_conv_id;
        let next = id.wrapping_add(1);
        self.next_conv_id = if next == 0 { 1 } else { next };
        id
    }
}

struct ListenerEntry {
    name: String,
    sock_path: PathBuf,
    same_uid_only: bool,
    listener: UnixListener,
}

struct InboundConv {
    scid: u64,
    conv_id: u32,
    seq: u32,
    peer_credit: u32,
    lagged_bytes: u64,
    lagged_chunks: u64,
}

struct ServerClient {
    listener_name: String,
    conn: WireConn,
    convs: HashMap<u32, i64>,
}

struct ChannelEngine {
    reactor: Reactor,
    events: Arc<(Mutex<EventInbox>, Condvar)>,
    my_uid: u32,
    // Client side
    peers: HashMap<u64, ClientPeer>,
    name_to_peer: HashMap<String, u64>,
    stream_to_peer: HashMap<i64, (u64, u32)>,
    next_peer_id: u64,
    next_stream_id: i64,
    // Server side
    listeners: HashMap<u64, ListenerEntry>,
    name_to_listener: HashMap<String, u64>,
    server_clients: HashMap<u64, ServerClient>,
    inbound_convs: HashMap<i64, InboundConv>,
    next_listener_id: u64,
    next_scid: u64,
    next_in_id: i64,
    read_scratch: Vec<u8>,
}

impl ChannelEngine {
    fn new(wake_rx: RawFd, events: Arc<(Mutex<EventInbox>, Condvar)>) -> io::Result<Self> {
        let mut reactor = Reactor::new()?;
        reactor.add_read(wake_rx, TOKEN_WAKE)?;
        Ok(Self {
            reactor,
            events,
            my_uid: current_uid(),
            peers: HashMap::new(),
            name_to_peer: HashMap::new(),
            stream_to_peer: HashMap::new(),
            next_peer_id: 1,
            next_stream_id: 1,
            listeners: HashMap::new(),
            name_to_listener: HashMap::new(),
            server_clients: HashMap::new(),
            inbound_convs: HashMap::new(),
            next_listener_id: 1,
            next_scid: 1,
            next_in_id: 1,
            read_scratch: vec![0u8; 64 * 1024],
        })
    }

    fn push_event(&self, value: Value, credit: Option<(i64, u32)>) {
        let (lock, cvar) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(value, credit);
        cvar.notify_all();
    }

    fn drop_peer(&mut self, pid: u64, notify_events: bool) {
        let Some(mut peer) = self.peers.remove(&pid) else {
            return;
        };
        self.reactor.del_read(peer.conn.stream.as_raw_fd());
        drop(
            self.reactor
                .set_write(peer.conn.stream.as_raw_fd(), peer.conn.token, false),
        );
        if self.name_to_peer.get(&peer.name).copied() == Some(pid) {
            self.name_to_peer.remove(&peer.name);
        }
        for (_, waiter) in peer.calls.drain() {
            drop(
                waiter
                    .tx
                    .send(Err(format!("peer_disconnected: {}", peer.name))),
            );
        }
        for (_, meta) in peer.streams.drain() {
            self.stream_to_peer.remove(&meta.stream_id);
        }
        if notify_events {
            self.push_event(
                Value::Map(vec![
                    (
                        "kind".to_owned(),
                        Value::Str("peer_disconnected".to_owned()),
                    ),
                    ("peer".to_owned(), Value::Str(peer.name)),
                ]),
                None,
            );
        }
    }

    fn drop_server_client(&mut self, scid: u64) {
        let Some(mut sc) = self.server_clients.remove(&scid) else {
            return;
        };
        self.reactor.del_read(sc.conn.stream.as_raw_fd());
        drop(
            self.reactor
                .set_write(sc.conn.stream.as_raw_fd(), sc.conn.token, false),
        );
        for (_, in_id) in sc.convs.drain() {
            self.inbound_convs.remove(&in_id);
            self.push_event(
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("inbound_cancel".to_owned())),
                    ("listener".to_owned(), Value::Str(sc.listener_name.clone())),
                    ("in_id".to_owned(), Value::Int(in_id)),
                ]),
                None,
            );
        }
    }

    fn handle_cmd(&mut self, cmd: ChannelCmd) {
        match cmd {
            ChannelCmd::Connect {
                name,
                sock_path,
                tx,
            } => self.cmd_connect(name, sock_path, &tx),
            ChannelCmd::Disconnect { name, tx } => {
                let removed = self.name_to_peer.get(&name).copied().is_some_and(|pid| {
                    self.drop_peer(pid, false);
                    true
                });
                tx.send(removed).ok();
            }
            ChannelCmd::Call {
                peer_name,
                route,
                payload,
                tx,
            } => self.cmd_call(&peer_name, route, &payload, tx),
            ChannelCmd::Open {
                peer_name,
                route,
                payload,
                tx,
            } => self.cmd_open(&peer_name, route, &payload, &tx),
            ChannelCmd::Send {
                stream_id,
                payload,
                tx,
            } => self.cmd_send(stream_id, &payload, &tx),
            ChannelCmd::Close { stream_id, tx } => {
                if let Some((pid, conv_id)) = self.stream_to_peer.remove(&stream_id)
                    && let Some(peer) = self.peers.get_mut(&pid)
                {
                    peer.streams.remove(&conv_id);
                    let frame =
                        RawFrame::with_value(FrameKind::Cancel, 0, 1, conv_id, 0, "", &Value::Nil);
                    if !peer.conn.queue_control_frame(&frame, &mut self.reactor) {
                        self.drop_peer(pid, true);
                    }
                }
                drop(tx.send(Ok(())));
            }
            ChannelCmd::GrantCredit { grants } => self.cmd_grant_credit(grants),
            ChannelCmd::Listen {
                name,
                sock_path,
                same_uid_only,
                tx,
            } => self.cmd_listen(name, &sock_path, same_uid_only, &tx),
            ChannelCmd::StopListen { name, tx } => {
                let stopped = self.stop_listener_by_name(&name);
                tx.send(stopped).ok();
            }
            ChannelCmd::Reply { in_id, payload, tx } => self.cmd_reply(in_id, &payload, &tx),
            ChannelCmd::ReplyError { in_id, message, tx } => {
                self.cmd_reply_error(in_id, message, &tx);
            }
            ChannelCmd::PushItem { in_id, payload, tx } => {
                self.cmd_push_item(in_id, &payload, &tx);
            }
            ChannelCmd::Finish { in_id, tx } => self.cmd_finish(in_id, &tx),
            ChannelCmd::Reset { tx } => {
                self.reset_all();
                tx.send(()).ok();
            }
        }
    }

    fn cmd_connect(
        &mut self,
        name: String,
        sock_path: String,
        tx: &mpsc::Sender<Result<bool, String>>,
    ) {
        if let Some(&old_id) = self.name_to_peer.get(&name) {
            if self
                .peers
                .get(&old_id)
                .is_some_and(|p| p.sock_path == sock_path && !p.conn.closing)
            {
                drop(tx.send(Ok(true)));
                return;
            }
            self.drop_peer(old_id, false);
        }
        let stream = match UnixStream::connect(&sock_path) {
            Ok(s) => s,
            Err(err) => {
                drop(tx.send(Err(format!("connect {sock_path}: {err}"))));
                return;
            }
        };
        let fd = stream.as_raw_fd();
        if let Err(err) = set_nonblocking(fd) {
            drop(tx.send(Err(format!("nonblocking {sock_path}: {err}"))));
            return;
        }
        tune_socket_buffers(fd, DEFAULT_UDS_BUF_BYTES);
        let pid = self.next_peer_id;
        self.next_peer_id = self.next_peer_id.saturating_add(1);
        if let Err(err) = self.reactor.add_read(fd, make_token(KIND_CLIENT_PEER, pid)) {
            drop(tx.send(Err(format!("reactor add {sock_path}: {err}"))));
            return;
        }
        self.name_to_peer.insert(name.clone(), pid);
        self.peers
            .insert(pid, ClientPeer::new(pid, name, sock_path, stream));
        drop(tx.send(Ok(true)));
    }

    fn cmd_call(
        &mut self,
        peer_name: &str,
        route: String,
        payload: &Value,
        tx: mpsc::Sender<Result<Value, String>>,
    ) {
        let Some(&pid) = self.name_to_peer.get(peer_name) else {
            drop(tx.send(Err(format!("unknown_peer: {peer_name}"))));
            return;
        };
        let Some(peer) = self.peers.get_mut(&pid) else {
            drop(tx.send(Err(format!("unknown_peer: {peer_name}"))));
            return;
        };
        let conv_id = peer.alloc_conv();
        peer.calls.insert(conv_id, CallWaiter { item: None, tx });
        let frame = RawFrame::with_value(
            FrameKind::Open,
            FLAG_END_STREAM,
            1,
            conv_id,
            0,
            route,
            payload,
        );
        if !peer.conn.queue_control_frame(&frame, &mut self.reactor) {
            self.drop_peer(pid, true);
        }
    }

    fn cmd_open(
        &mut self,
        peer_name: &str,
        route: String,
        payload: &Value,
        tx: &mpsc::Sender<Result<i64, String>>,
    ) {
        let Some(&pid) = self.name_to_peer.get(peer_name) else {
            drop(tx.send(Err(format!("unknown_peer: {peer_name}"))));
            return;
        };
        let Some(peer) = self.peers.get_mut(&pid) else {
            drop(tx.send(Err(format!("unknown_peer: {peer_name}"))));
            return;
        };
        let conv_id = peer.alloc_conv();
        let stream_id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.saturating_add(1);
        peer.streams.insert(
            conv_id,
            ClientStreamMeta {
                stream_id,
                peer_name: peer.name.clone(),
                unacked_bytes: 0,
            },
        );
        self.stream_to_peer.insert(stream_id, (pid, conv_id));
        let frame = RawFrame::with_value(FrameKind::Open, 0, 1, conv_id, 0, route, payload);
        if peer.conn.queue_control_frame(&frame, &mut self.reactor) {
            drop(tx.send(Ok(stream_id)));
        } else {
            self.drop_peer(pid, true);
            drop(tx.send(Err(format!("peer_disconnected: {peer_name}"))));
        }
    }

    fn cmd_send(&mut self, stream_id: i64, payload: &Value, tx: &mpsc::Sender<Result<(), String>>) {
        let Some(&(pid, conv_id)) = self.stream_to_peer.get(&stream_id) else {
            drop(tx.send(Err(format!("unknown_stream: {stream_id}"))));
            return;
        };
        let Some(peer) = self.peers.get_mut(&pid) else {
            drop(tx.send(Err(format!("peer_gone: {stream_id}"))));
            return;
        };
        let frame = RawFrame::with_value(FrameKind::Send, 0, 1, conv_id, 0, "", payload);
        if peer.conn.queue_control_frame(&frame, &mut self.reactor) {
            drop(tx.send(Ok(())));
        } else {
            self.drop_peer(pid, true);
            drop(tx.send(Err("peer_disconnected".to_owned())));
        }
    }

    fn cmd_grant_credit(&mut self, grants: Vec<(i64, u32)>) {
        let mut drops = Vec::new();
        for (stream_id, consumed) in grants {
            let Some(&(pid, conv_id)) = self.stream_to_peer.get(&stream_id) else {
                continue;
            };
            let Some(peer) = self.peers.get_mut(&pid) else {
                continue;
            };
            let Some(meta) = peer.streams.get_mut(&conv_id) else {
                continue;
            };
            meta.unacked_bytes = meta.unacked_bytes.saturating_add(consumed);
            if meta.unacked_bytes >= WINDOW_UPDATE_THRESHOLD {
                let grant = meta.unacked_bytes;
                meta.unacked_bytes = 0;
                let frame = RawFrame {
                    kind: FrameKind::WindowUpdate,
                    flags: 0,
                    ttl: 1,
                    hops: 0,
                    conv_id,
                    seq: 0,
                    deadline_ms: 0,
                    route: String::new(),
                    payload: encode_window_update(grant),
                };
                if !peer.conn.queue_control_frame(&frame, &mut self.reactor) {
                    drops.push(pid);
                }
            }
        }
        for pid in drops {
            self.drop_peer(pid, true);
        }
    }

    fn cmd_listen(
        &mut self,
        name: String,
        sock_path: &str,
        same_uid_only: bool,
        tx: &mpsc::Sender<Result<bool, String>>,
    ) {
        if self.name_to_listener.contains_key(&name) {
            self.stop_listener_by_name(&name);
        }
        let path = PathBuf::from(sock_path);
        if path.exists() {
            drop(std::fs::remove_file(&path));
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            drop(std::fs::create_dir_all(parent));
        }
        let listener = match UnixListener::bind(&path) {
            Ok(l) => l,
            Err(err) => {
                drop(tx.send(Err(format!("bind {sock_path}: {err}"))));
                return;
            }
        };
        drop(std::fs::set_permissions(
            &path,
            std::fs::Permissions::from_mode(0o600),
        ));
        let fd = listener.as_raw_fd();
        if let Err(err) = set_nonblocking(fd) {
            drop(std::fs::remove_file(&path));
            drop(tx.send(Err(format!("nonblocking {sock_path}: {err}"))));
            return;
        }
        let lid = self.next_listener_id;
        self.next_listener_id = self.next_listener_id.saturating_add(1);
        if let Err(err) = self.reactor.add_read(fd, make_token(KIND_LISTENER, lid)) {
            drop(std::fs::remove_file(&path));
            drop(tx.send(Err(format!("reactor add {sock_path}: {err}"))));
            return;
        }
        self.name_to_listener.insert(name.clone(), lid);
        self.listeners.insert(
            lid,
            ListenerEntry {
                name,
                sock_path: path,
                same_uid_only,
                listener,
            },
        );
        drop(tx.send(Ok(true)));
    }

    fn stop_listener_by_name(&mut self, name: &str) -> bool {
        let Some(lid) = self.name_to_listener.remove(name) else {
            return false;
        };
        if let Some(entry) = self.listeners.remove(&lid) {
            self.reactor.del_read(entry.listener.as_raw_fd());
            drop(std::fs::remove_file(&entry.sock_path));
        }
        true
    }

    fn cmd_reply(&mut self, in_id: i64, payload: &Value, tx: &mpsc::Sender<Result<(), String>>) {
        let Some(conv) = self.inbound_convs.remove(&in_id) else {
            drop(tx.send(Err(format!("unknown_inbound: {in_id}"))));
            return;
        };
        let Some(sc) = self.server_clients.get_mut(&conv.scid) else {
            drop(tx.send(Err("client_disconnected".to_owned())));
            return;
        };
        sc.convs.remove(&conv.conv_id);
        let frame = RawFrame::with_value(
            FrameKind::Item,
            FLAG_END_STREAM,
            1,
            conv.conv_id,
            conv.seq.wrapping_add(1),
            "",
            payload,
        );
        if sc.conn.queue_control_frame(&frame, &mut self.reactor) {
            drop(tx.send(Ok(())));
        } else {
            self.drop_server_client(conv.scid);
            drop(tx.send(Err("client_disconnected".to_owned())));
        }
    }

    fn cmd_reply_error(
        &mut self,
        in_id: i64,
        message: String,
        tx: &mpsc::Sender<Result<(), String>>,
    ) {
        let Some(conv) = self.inbound_convs.remove(&in_id) else {
            drop(tx.send(Err(format!("unknown_inbound: {in_id}"))));
            return;
        };
        let Some(sc) = self.server_clients.get_mut(&conv.scid) else {
            drop(tx.send(Err("client_disconnected".to_owned())));
            return;
        };
        sc.convs.remove(&conv.conv_id);
        let frame = RawFrame::with_value(
            FrameKind::Error,
            0,
            1,
            conv.conv_id,
            conv.seq.wrapping_add(1),
            "",
            &Value::Str(message),
        );
        if sc.conn.queue_control_frame(&frame, &mut self.reactor) {
            drop(tx.send(Ok(())));
        } else {
            self.drop_server_client(conv.scid);
            drop(tx.send(Err("client_disconnected".to_owned())));
        }
    }

    fn cmd_push_item(
        &mut self,
        in_id: i64,
        payload: &Value,
        tx: &mpsc::Sender<Result<bool, String>>,
    ) {
        let Some(conv) = self.inbound_convs.get_mut(&in_id) else {
            drop(tx.send(Err(format!("unknown_inbound: {in_id}"))));
            return;
        };
        let scid = conv.scid;
        let conv_id = conv.conv_id;
        let encoded = encode_value_vec(payload);
        let payload_len = u32::try_from(encoded.len()).unwrap_or(u32::MAX);
        let Some(sc) = self.server_clients.get_mut(&scid) else {
            self.inbound_convs.remove(&in_id);
            drop(tx.send(Err("client_disconnected".to_owned())));
            return;
        };
        if !sc.conn.can_accept_stream_chunk() || conv.peer_credit < payload_len {
            conv.lagged_bytes = conv.lagged_bytes.saturating_add(u64::from(payload_len));
            conv.lagged_chunks = conv.lagged_chunks.saturating_add(1);
            drop(tx.send(Ok(false)));
            return;
        }
        if conv.lagged_bytes > 0 {
            conv.seq = conv.seq.wrapping_add(1);
            let lag = RawFrame::with_value(
                FrameKind::Item,
                0,
                1,
                conv_id,
                conv.seq,
                "",
                &Value::Map(vec![
                    ("stream".to_owned(), Value::Str("lagged".to_owned())),
                    (
                        "dropped_bytes".to_owned(),
                        Value::Int(i64::try_from(conv.lagged_bytes).unwrap_or(i64::MAX)),
                    ),
                    (
                        "dropped_chunks".to_owned(),
                        Value::Int(i64::try_from(conv.lagged_chunks).unwrap_or(i64::MAX)),
                    ),
                ]),
            );
            if sc.conn.queue_control_frame(&lag, &mut self.reactor) {
                conv.lagged_bytes = 0;
                conv.lagged_chunks = 0;
            }
        }
        conv.seq = conv.seq.wrapping_add(1);
        let frame = RawFrame {
            kind: FrameKind::Item,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id,
            seq: conv.seq,
            deadline_ms: 0,
            route: String::new(),
            payload: encoded,
        };
        if sc.conn.queue_stream_frame(&frame, &mut self.reactor) {
            conv.peer_credit = conv.peer_credit.saturating_sub(payload_len);
            drop(tx.send(Ok(true)));
        } else {
            conv.lagged_bytes = conv.lagged_bytes.saturating_add(u64::from(payload_len));
            conv.lagged_chunks = conv.lagged_chunks.saturating_add(1);
            drop(tx.send(Ok(false)));
        }
    }

    fn cmd_finish(&mut self, in_id: i64, tx: &mpsc::Sender<Result<(), String>>) {
        let Some(mut conv) = self.inbound_convs.remove(&in_id) else {
            drop(tx.send(Err(format!("unknown_inbound: {in_id}"))));
            return;
        };
        let Some(sc) = self.server_clients.get_mut(&conv.scid) else {
            drop(tx.send(Err("client_disconnected".to_owned())));
            return;
        };
        sc.convs.remove(&conv.conv_id);
        if conv.lagged_bytes > 0 {
            conv.seq = conv.seq.wrapping_add(1);
            let lag = RawFrame::with_value(
                FrameKind::Item,
                0,
                1,
                conv.conv_id,
                conv.seq,
                "",
                &Value::Map(vec![
                    ("stream".to_owned(), Value::Str("lagged".to_owned())),
                    (
                        "dropped_bytes".to_owned(),
                        Value::Int(i64::try_from(conv.lagged_bytes).unwrap_or(i64::MAX)),
                    ),
                    (
                        "dropped_chunks".to_owned(),
                        Value::Int(i64::try_from(conv.lagged_chunks).unwrap_or(i64::MAX)),
                    ),
                ]),
            );
            sc.conn.queue_control_frame(&lag, &mut self.reactor);
        }
        let done = RawFrame::with_value(
            FrameKind::Done,
            0,
            1,
            conv.conv_id,
            conv.seq.wrapping_add(1),
            "",
            &Value::Nil,
        );
        if sc.conn.queue_control_frame(&done, &mut self.reactor) {
            drop(tx.send(Ok(())));
        } else {
            self.drop_server_client(conv.scid);
            drop(tx.send(Err("client_disconnected".to_owned())));
        }
    }

    fn accept_listener(&mut self, lid: u64) {
        let mut accepted = Vec::new();
        {
            let Some(entry) = self.listeners.get(&lid) else {
                return;
            };
            loop {
                match entry.listener.accept() {
                    Ok((stream, _)) => {
                        accepted.push((stream, entry.name.clone(), entry.same_uid_only));
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(_) => break,
                }
            }
        }
        for (stream, listener_name, same_uid_only) in accepted {
            let fd = stream.as_raw_fd();
            if same_uid_only && peer_uid(fd).ok() != Some(self.my_uid) {
                continue;
            }
            if set_nonblocking(fd).is_err() {
                continue;
            }
            tune_socket_buffers(fd, DEFAULT_UDS_BUF_BYTES);
            let scid = self.next_scid;
            self.next_scid = self.next_scid.saturating_add(1);
            let token = make_token(KIND_SERVER_CLIENT, scid);
            if self.reactor.add_read(fd, token).is_err() {
                continue;
            }
            self.server_clients.insert(
                scid,
                ServerClient {
                    listener_name,
                    conn: WireConn::new(token, stream),
                    convs: HashMap::new(),
                },
            );
        }
    }

    fn read_client_peer(&mut self, pid: u64) {
        let mut frames = Vec::new();
        let mut dead = false;
        {
            let Some(peer) = self.peers.get_mut(&pid) else {
                return;
            };
            let buf = &mut self.read_scratch;
            loop {
                match peer.conn.stream.read(buf) {
                    Ok(0) => {
                        dead = true;
                        break;
                    }
                    Ok(n) => peer.conn.decoder.push(&buf[..n]),
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => {
                        dead = true;
                        break;
                    }
                }
            }
            loop {
                match peer.conn.decoder.next_frame() {
                    Ok(Some(frame)) => frames.push(frame),
                    Ok(None) => break,
                    Err(_) => {
                        dead = true;
                        break;
                    }
                }
            }
        }
        for frame in frames {
            self.handle_client_peer_frame(pid, frame);
        }
        if dead {
            self.drop_peer(pid, true);
        }
    }

    fn handle_client_peer_frame(&mut self, pid: u64, frame: RawFrame) {
        let payload_len = u32::try_from(frame.payload.len()).unwrap_or(u32::MAX);
        match frame.kind {
            FrameKind::Ping => {
                if let Some(peer) = self.peers.get_mut(&pid) {
                    let pong = RawFrame {
                        kind: FrameKind::Pong,
                        flags: 0,
                        ttl: 1,
                        hops: 0,
                        conv_id: frame.conv_id,
                        seq: frame.seq,
                        deadline_ms: 0,
                        route: String::new(),
                        payload: frame.payload,
                    };
                    if !peer.conn.queue_control_frame(&pong, &mut self.reactor) {
                        self.drop_peer(pid, true);
                    }
                }
            }
            FrameKind::Item => {
                let val = decode_value(&frame.payload).unwrap_or(Value::Nil);
                let end_stream = (frame.flags & FLAG_END_STREAM) != 0;
                if let Some(peer) = self.peers.get_mut(&pid) {
                    if let Some(waiter) = peer.calls.get_mut(&frame.conv_id) {
                        if end_stream {
                            if let Some(done) = peer.calls.remove(&frame.conv_id) {
                                drop(done.tx.send(Ok(val)));
                            }
                        } else {
                            waiter.item = Some(val);
                        }
                        return;
                    }
                    if let Some(meta) = peer.streams.get(&frame.conv_id) {
                        let stream_id = meta.stream_id;
                        let peer_name = meta.peer_name.clone();
                        if end_stream {
                            peer.streams.remove(&frame.conv_id);
                            self.stream_to_peer.remove(&stream_id);
                        }
                        self.push_event(
                            Value::Map(vec![
                                ("kind".to_owned(), Value::Str("item".to_owned())),
                                ("peer".to_owned(), Value::Str(peer_name.clone())),
                                ("stream_id".to_owned(), Value::Int(stream_id)),
                                ("conv_id".to_owned(), Value::Int(i64::from(frame.conv_id))),
                                ("seq".to_owned(), Value::Int(i64::from(frame.seq))),
                                ("data".to_owned(), val),
                            ]),
                            if end_stream {
                                None
                            } else {
                                Some((stream_id, payload_len))
                            },
                        );
                        if end_stream {
                            self.push_event(
                                Value::Map(vec![
                                    ("kind".to_owned(), Value::Str("done".to_owned())),
                                    ("peer".to_owned(), Value::Str(peer_name)),
                                    ("stream_id".to_owned(), Value::Int(stream_id)),
                                    ("conv_id".to_owned(), Value::Int(i64::from(frame.conv_id))),
                                ]),
                                None,
                            );
                        }
                    }
                }
            }
            FrameKind::Done => {
                if let Some(peer) = self.peers.get_mut(&pid) {
                    if let Some(waiter) = peer.calls.remove(&frame.conv_id) {
                        drop(waiter.tx.send(Ok(waiter.item.unwrap_or(Value::Nil))));
                        return;
                    }
                    if let Some(meta) = peer.streams.remove(&frame.conv_id) {
                        self.stream_to_peer.remove(&meta.stream_id);
                        self.push_event(
                            Value::Map(vec![
                                ("kind".to_owned(), Value::Str("done".to_owned())),
                                ("peer".to_owned(), Value::Str(meta.peer_name)),
                                ("stream_id".to_owned(), Value::Int(meta.stream_id)),
                                ("conv_id".to_owned(), Value::Int(i64::from(frame.conv_id))),
                            ]),
                            None,
                        );
                    }
                }
            }
            FrameKind::Error => {
                let err_msg = decode_value(&frame.payload)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_else(|| "remote_error".to_owned());
                if let Some(peer) = self.peers.get_mut(&pid) {
                    if let Some(waiter) = peer.calls.remove(&frame.conv_id) {
                        drop(waiter.tx.send(Err(err_msg)));
                        return;
                    }
                    if let Some(meta) = peer.streams.remove(&frame.conv_id) {
                        self.stream_to_peer.remove(&meta.stream_id);
                        self.push_event(
                            Value::Map(vec![
                                ("kind".to_owned(), Value::Str("error".to_owned())),
                                ("peer".to_owned(), Value::Str(meta.peer_name)),
                                ("stream_id".to_owned(), Value::Int(meta.stream_id)),
                                ("conv_id".to_owned(), Value::Int(i64::from(frame.conv_id))),
                                ("error".to_owned(), Value::Str(err_msg)),
                            ]),
                            None,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    fn read_server_client(&mut self, scid: u64) {
        let mut frames = Vec::new();
        let mut dead = false;
        {
            let Some(sc) = self.server_clients.get_mut(&scid) else {
                return;
            };
            let buf = &mut self.read_scratch;
            loop {
                match sc.conn.stream.read(buf) {
                    Ok(0) => {
                        dead = true;
                        break;
                    }
                    Ok(n) => sc.conn.decoder.push(&buf[..n]),
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => {
                        dead = true;
                        break;
                    }
                }
            }
            loop {
                match sc.conn.decoder.next_frame() {
                    Ok(Some(frame)) => frames.push(frame),
                    Ok(None) => break,
                    Err(_) => {
                        dead = true;
                        break;
                    }
                }
            }
        }
        for frame in frames {
            self.handle_server_client_frame(scid, frame);
        }
        if dead {
            self.drop_server_client(scid);
        }
    }

    fn handle_server_client_frame(&mut self, scid: u64, frame: RawFrame) {
        match frame.kind {
            FrameKind::Ping => {
                if let Some(sc) = self.server_clients.get_mut(&scid) {
                    let pong = RawFrame {
                        kind: FrameKind::Pong,
                        flags: 0,
                        ttl: 1,
                        hops: 0,
                        conv_id: frame.conv_id,
                        seq: frame.seq,
                        deadline_ms: 0,
                        route: String::new(),
                        payload: frame.payload,
                    };
                    if !sc.conn.queue_control_frame(&pong, &mut self.reactor) {
                        self.drop_server_client(scid);
                    }
                }
            }
            FrameKind::Open => {
                let val = decode_value(&frame.payload).unwrap_or(Value::Nil);
                let single_reply = (frame.flags & FLAG_END_STREAM) != 0;
                let in_id = self.next_in_id;
                self.next_in_id = self.next_in_id.saturating_add(1);
                let listener_name = match self.server_clients.get_mut(&scid) {
                    Some(sc) => {
                        sc.convs.insert(frame.conv_id, in_id);
                        sc.listener_name.clone()
                    }
                    None => return,
                };
                self.inbound_convs.insert(
                    in_id,
                    InboundConv {
                        scid,
                        conv_id: frame.conv_id,
                        seq: 0,
                        peer_credit: INITIAL_STREAM_WINDOW,
                        lagged_bytes: 0,
                        lagged_chunks: 0,
                    },
                );
                self.push_event(
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("inbound_open".to_owned())),
                        ("listener".to_owned(), Value::Str(listener_name)),
                        ("in_id".to_owned(), Value::Int(in_id)),
                        ("route".to_owned(), Value::Str(frame.route)),
                        ("single_reply".to_owned(), Value::Bool(single_reply)),
                        ("data".to_owned(), val),
                    ]),
                    None,
                );
            }
            FrameKind::Send => {
                let val = decode_value(&frame.payload).unwrap_or(Value::Nil);
                let info = self.server_clients.get(&scid).and_then(|sc| {
                    sc.convs
                        .get(&frame.conv_id)
                        .copied()
                        .map(|in_id| (in_id, sc.listener_name.clone()))
                });
                if let Some((in_id, listener_name)) = info {
                    self.push_event(
                        Value::Map(vec![
                            ("kind".to_owned(), Value::Str("inbound_send".to_owned())),
                            ("listener".to_owned(), Value::Str(listener_name)),
                            ("in_id".to_owned(), Value::Int(in_id)),
                            ("seq".to_owned(), Value::Int(i64::from(frame.seq))),
                            ("data".to_owned(), val),
                        ]),
                        None,
                    );
                }
            }
            FrameKind::Cancel => {
                let removed = self.server_clients.get_mut(&scid).and_then(|sc| {
                    sc.convs
                        .remove(&frame.conv_id)
                        .map(|in_id| (in_id, sc.listener_name.clone()))
                });
                if let Some((in_id, listener_name)) = removed {
                    self.inbound_convs.remove(&in_id);
                    self.push_event(
                        Value::Map(vec![
                            ("kind".to_owned(), Value::Str("inbound_cancel".to_owned())),
                            ("listener".to_owned(), Value::Str(listener_name)),
                            ("in_id".to_owned(), Value::Int(in_id)),
                        ]),
                        None,
                    );
                }
            }
            FrameKind::WindowUpdate => {
                if let Some(grant) = decode_window_update(&frame.payload)
                    && let Some(in_id) = self
                        .server_clients
                        .get(&scid)
                        .and_then(|sc| sc.convs.get(&frame.conv_id).copied())
                    && let Some(conv) = self.inbound_convs.get_mut(&in_id)
                {
                    conv.peer_credit = conv.peer_credit.saturating_add(grant);
                }
            }
            _ => {}
        }
    }

    fn reset_all(&mut self) {
        let peer_ids: Vec<u64> = self.peers.keys().copied().collect();
        for pid in peer_ids {
            self.drop_peer(pid, false);
        }
        let scids: Vec<u64> = self.server_clients.keys().copied().collect();
        for scid in scids {
            self.drop_server_client(scid);
        }
        let lnames: Vec<String> = self.name_to_listener.keys().cloned().collect();
        for name in lnames {
            self.stop_listener_by_name(&name);
        }
        self.inbound_convs.clear();
        let (lock, cvar) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clear();
        cvar.notify_all();
    }

    fn run(mut self, wake_rx: RawFd, cmd_rx: mpsc::Receiver<ChannelCmd>) {
        let cmd_rx = cmd_rx;
        ignore_sigpipe();
        let mut os_events: Vec<Event> = Vec::with_capacity(256);
        loop {
            while let Ok(cmd) = cmd_rx.try_recv() {
                self.handle_cmd(cmd);
            }
            if self.reactor.wait(&mut os_events, Some(50)).is_err() {
                continue;
            }
            for ev in &os_events {
                if ev.token == TOKEN_WAKE {
                    drain_wake(wake_rx);
                    continue;
                }
                let (kind, id) = split_token(ev.token);
                match kind {
                    KIND_CLIENT_PEER => {
                        if ev.is_readable() {
                            self.read_client_peer(id);
                        }
                        if ev.is_writable()
                            && let Some(peer) = self.peers.get_mut(&id)
                            && !peer.conn.flush_nonblocking(&mut self.reactor)
                        {
                            self.drop_peer(id, true);
                        }
                        if ev.is_hup() && !ev.is_readable() {
                            self.drop_peer(id, true);
                        }
                    }
                    KIND_LISTENER => {
                        if ev.is_readable() {
                            self.accept_listener(id);
                        }
                    }
                    KIND_SERVER_CLIENT => {
                        if ev.is_readable() {
                            self.read_server_client(id);
                        }
                        if ev.is_writable()
                            && let Some(sc) = self.server_clients.get_mut(&id)
                            && !sc.conn.flush_nonblocking(&mut self.reactor)
                        {
                            self.drop_server_client(id);
                        }
                        if ev.is_hup() && !ev.is_readable() {
                            self.drop_server_client(id);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Remove a stale socket path if `connect` fails (self-healing directory discovery).
pub(super) fn remove_stale_socket(path: &Path) {
    drop(std::fs::remove_file(path));
}

/// Entry point spawned on the background `faber-channel` reactor thread.
pub(super) fn run_channel_thread(
    wake_rx: RawFd,
    cmd_rx: mpsc::Receiver<ChannelCmd>,
    events: Arc<(Mutex<EventInbox>, Condvar)>,
) {
    if let Ok(engine) = ChannelEngine::new(wake_rx, events) {
        engine.run(wake_rx, cmd_rx);
    }
    close_fd(wake_rx);
}
