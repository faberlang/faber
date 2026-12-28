//! Persistent non-blocking admin controller client supporting parallel batched
//! RPCs (`admin_call_many`) over one shared `kqueue`/`epoll` background reactor.

use super::types::{
    FIRST_CONN_TOKEN, MAX_READ_BYTES_PER_TURN, MeshConn, READ_CHUNK_BYTES, TOKEN_WAKE,
};
use crate::channel::conn::{NonBlockingConnect, start_nonblocking_connect, take_socket_error};
use faber_channel_wire::protocol::{
    FLAG_END_STREAM, FrameKind, RawFrame, Value, decode_value, encode_value_vec,
};
use faber_channel_wire::reactor::{Event, Reactor};
use faber_channel_wire::sys::{close_fd, drain_wake, ignore_sigpipe, make_wake_pipe, trigger_wake};
use std::collections::HashMap;
use std::io::{self, Read};
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

struct AdminWaiter {
    item: Option<Value>,
    tx: mpsc::Sender<Result<Value, String>>,
}

struct AdminPeer {
    name: String,
    raw: MeshConn,
    next_conv_id: u32,
    calls: HashMap<u32, AdminWaiter>,
}

impl AdminPeer {
    fn alloc_conv(&mut self) -> u32 {
        let id = self.next_conv_id;
        let next = id.wrapping_add(1);
        self.next_conv_id = if next == 0 { 1 } else { next };
        id
    }
}

struct ConnectingAdmin {
    name: String,
    stream: UnixStream,
    tx: mpsc::Sender<io::Result<bool>>,
}

struct RetryAdminConnect {
    name: String,
    sock_path: String,
    deadline: Instant,
    tx: mpsc::Sender<io::Result<bool>>,
}

pub(super) enum AdminCmd {
    Connect {
        name: String,
        sock_path: String,
        tx: mpsc::Sender<io::Result<bool>>,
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
    Reset {
        tx: mpsc::Sender<()>,
    },
}

pub(super) struct AdminHandle {
    cmd_tx: Mutex<mpsc::Sender<AdminCmd>>,
    wake_tx: RawFd,
}

static ADMIN: OnceLock<Result<AdminHandle, String>> = OnceLock::new();

impl AdminHandle {
    fn start() -> Result<Self, String> {
        ignore_sigpipe();
        let (wake_rx, wake_tx) =
            make_wake_pipe().map_err(|err| format!("mesh admin wake pipe: {err}"))?;
        let (cmd_tx, cmd_rx) = mpsc::channel::<AdminCmd>();

        std::thread::Builder::new()
            .name("faber-mesh-admin".to_owned())
            .spawn(move || {
                if let Ok(engine) = AdminEngine::new(wake_rx) {
                    engine.run(wake_rx, cmd_rx);
                }
                close_fd(wake_rx);
            })
            .map_err(|err| format!("spawn faber-mesh-admin: {err}"))?;

        Ok(Self {
            cmd_tx: Mutex::new(cmd_tx),
            wake_tx,
        })
    }

    pub(super) fn send_cmd(&self, cmd: AdminCmd) -> Result<(), String> {
        let guard = match self.cmd_tx.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .send(cmd)
            .map_err(|_| "mesh admin reactor stopped".to_owned())?;
        drop(guard);
        trigger_wake(self.wake_tx);
        Ok(())
    }
}

pub(super) fn admin_client() -> Result<&'static AdminHandle, String> {
    match ADMIN.get_or_init(AdminHandle::start) {
        Ok(h) => Ok(h),
        Err(msg) => Err(msg.clone()),
    }
}

pub(super) fn reset_admin_handles() {
    if let Some(Ok(handle)) = ADMIN.get() {
        let (tx, rx) = mpsc::channel();
        if handle.send_cmd(AdminCmd::Reset { tx }).is_ok() {
            rx.recv_timeout(Duration::from_secs(5)).ok();
        }
    }
}

struct AdminEngine {
    reactor: Reactor,
    next_cid: u64,
    peers: HashMap<u64, AdminPeer>,
    connecting: HashMap<u64, ConnectingAdmin>,
    retries: Vec<RetryAdminConnect>,
    name_to_cid: HashMap<String, u64>,
    read_scratch: Vec<u8>,
    more_reads_pending: bool,
}

impl AdminEngine {
    fn new(wake_rx: RawFd) -> io::Result<Self> {
        let mut reactor = Reactor::new()?;
        reactor.add_read(wake_rx, TOKEN_WAKE)?;
        Ok(Self {
            reactor,
            next_cid: FIRST_CONN_TOKEN,
            peers: HashMap::new(),
            connecting: HashMap::new(),
            retries: Vec::new(),
            name_to_cid: HashMap::new(),
            read_scratch: vec![0u8; READ_CHUNK_BYTES],
            more_reads_pending: false,
        })
    }

    fn drop_peer(&mut self, cid: u64) {
        let Some(peer) = self.peers.remove(&cid) else {
            return;
        };
        if self.name_to_cid.get(&peer.name) == Some(&cid) {
            self.name_to_cid.remove(&peer.name);
        }
        let fd = peer.raw.stream.as_raw_fd();
        self.reactor.del_read(fd);
        if peer.raw.write_armed {
            drop(self.reactor.set_write(fd, cid, false));
        }
        for (_, waiter) in peer.calls {
            drop(
                waiter
                    .tx
                    .send(Err(format!("admin_disconnected: {}", peer.name))),
            );
        }
    }

    fn activate_peer(&mut self, name: String, stream: UnixStream) -> io::Result<()> {
        if let Some(&old) = self.name_to_cid.get(&name) {
            self.drop_peer(old);
        }
        let cid = self.next_cid;
        self.next_cid = self.next_cid.saturating_add(1);
        self.reactor.add_read(stream.as_raw_fd(), cid)?;
        let mut peer = AdminPeer {
            name: name.clone(),
            raw: MeshConn::new(cid, stream),
            next_conv_id: 1,
            calls: HashMap::new(),
        };
        let hello = RawFrame {
            kind: FrameKind::Hello,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: encode_value_vec(&Value::Map(vec![(
                "kind".to_owned(),
                Value::Str("admin".to_owned()),
            )])),
        };
        if !peer.raw.queue_frame(&hello, &mut self.reactor) {
            self.reactor.del_read(peer.raw.stream.as_raw_fd());
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "admin hello write failed",
            ));
        }
        self.name_to_cid.insert(name, cid);
        self.peers.insert(cid, peer);
        Ok(())
    }

    fn begin_connect(
        &mut self,
        name: String,
        sock_path: String,
        deadline: Option<Instant>,
        tx: mpsc::Sender<io::Result<bool>>,
    ) {
        match start_nonblocking_connect(&sock_path) {
            Ok(NonBlockingConnect::Connected(stream)) => {
                let res = self.activate_peer(name, stream);
                drop(tx.send(res.map(|()| true)));
            }
            Ok(NonBlockingConnect::InProgress(stream)) => {
                let cid = self.next_cid;
                self.next_cid = self.next_cid.saturating_add(1);
                if let Err(err) = self.reactor.set_write(stream.as_raw_fd(), cid, true) {
                    drop(tx.send(Err(err)));
                    return;
                }
                self.connecting
                    .insert(cid, ConnectingAdmin { name, stream, tx });
            }
            Ok(NonBlockingConnect::BacklogFull) => {
                let dl = deadline.unwrap_or_else(|| Instant::now() + Duration::from_secs(5));
                if Instant::now() >= dl {
                    drop(tx.send(Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "admin listener backlog saturated",
                    ))));
                } else {
                    self.retries.push(RetryAdminConnect {
                        name,
                        sock_path,
                        deadline: dl,
                        tx,
                    });
                }
            }
            Err(err) => {
                drop(tx.send(Err(err)));
            }
        }
    }

    fn finish_connecting(&mut self, cid: u64) {
        let Some(pending) = self.connecting.remove(&cid) else {
            return;
        };
        let fd = pending.stream.as_raw_fd();
        drop(self.reactor.set_write(fd, cid, false));
        match take_socket_error(fd) {
            Ok(()) => {
                let res = self.activate_peer(pending.name, pending.stream);
                drop(pending.tx.send(res.map(|()| true)));
            }
            Err(err) => {
                drop(pending.tx.send(Err(err)));
            }
        }
    }

    fn handle_cmd(&mut self, cmd: AdminCmd) {
        match cmd {
            AdminCmd::Connect {
                name,
                sock_path,
                tx,
            } => {
                if let Some(&old) = self.name_to_cid.get(&name) {
                    self.drop_peer(old);
                }
                self.begin_connect(name, sock_path, None, tx);
            }
            AdminCmd::Disconnect { name, tx } => {
                let removed = self.name_to_cid.get(&name).copied().is_some_and(|cid| {
                    self.drop_peer(cid);
                    true
                });
                tx.send(removed).ok();
            }
            AdminCmd::Call {
                peer_name,
                route,
                payload,
                tx,
            } => {
                let Some(&cid) = self.name_to_cid.get(&peer_name) else {
                    drop(tx.send(Err(format!("unknown admin peer: {peer_name}"))));
                    return;
                };
                let ok = if let Some(peer) = self.peers.get_mut(&cid) {
                    let conv_id = peer.alloc_conv();
                    peer.calls.insert(conv_id, AdminWaiter { item: None, tx });
                    let frame = RawFrame {
                        kind: FrameKind::Open,
                        flags: FLAG_END_STREAM,
                        ttl: 1,
                        hops: 0,
                        conv_id,
                        seq: 0,
                        deadline_ms: 0,
                        route,
                        payload: encode_value_vec(&payload),
                    };
                    peer.raw.queue_frame(&frame, &mut self.reactor)
                } else {
                    false
                };
                if !ok {
                    self.drop_peer(cid);
                }
            }
            AdminCmd::Reset { tx } => {
                let cids: Vec<u64> = self.peers.keys().copied().collect();
                for cid in cids {
                    self.drop_peer(cid);
                }
                let pending: Vec<u64> = self.connecting.keys().copied().collect();
                for cid in pending {
                    if let Some(p) = self.connecting.remove(&cid) {
                        drop(self.reactor.set_write(p.stream.as_raw_fd(), cid, false));
                        drop(p.tx.send(Err(io::Error::new(
                            io::ErrorKind::ConnectionAborted,
                            "admin reset",
                        ))));
                    }
                }
                for retry in self.retries.drain(..) {
                    drop(retry.tx.send(Err(io::Error::new(
                        io::ErrorKind::ConnectionAborted,
                        "admin reset",
                    ))));
                }
                tx.send(()).ok();
            }
        }
    }

    fn read_peer(&mut self, cid: u64) {
        let mut bytes_read = 0usize;
        let mut should_drop = false;

        while bytes_read < MAX_READ_BYTES_PER_TURN {
            let mut hit_would_block = false;
            let Some(peer) = self.peers.get_mut(&cid) else {
                return;
            };
            loop {
                match peer.raw.stream.read(&mut self.read_scratch) {
                    Ok(0) => {
                        should_drop = true;
                        break;
                    }
                    Ok(n) => {
                        peer.raw.push_rx(&self.read_scratch[..n]);
                        bytes_read = bytes_read.saturating_add(n);
                        break;
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        hit_would_block = true;
                        break;
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => {
                        should_drop = true;
                        break;
                    }
                }
            }
            while !should_drop {
                match peer.raw.next_packet() {
                    Ok(Some(pkt)) => match pkt.kind() {
                        FrameKind::Item => {
                            let val = decode_value(pkt.payload()).unwrap_or(Value::Nil);
                            let conv_id = pkt.conv_id();
                            if (pkt.flags() & FLAG_END_STREAM) != 0 {
                                if let Some(w) = peer.calls.remove(&conv_id) {
                                    drop(w.tx.send(Ok(val)));
                                }
                            } else if let Some(w) = peer.calls.get_mut(&conv_id) {
                                w.item = Some(val);
                            }
                        }
                        FrameKind::Done => {
                            if let Some(w) = peer.calls.remove(&pkt.conv_id()) {
                                drop(w.tx.send(Ok(w.item.unwrap_or(Value::Nil))));
                            }
                        }
                        FrameKind::Error => {
                            if let Some(w) = peer.calls.remove(&pkt.conv_id()) {
                                let msg = decode_value(pkt.payload())
                                    .ok()
                                    .and_then(|v| v.as_str().map(str::to_owned))
                                    .unwrap_or_else(|| "remote_error".to_owned());
                                drop(w.tx.send(Err(msg)));
                            }
                        }
                        _ => {}
                    },
                    Ok(None) => break,
                    Err(_) => {
                        should_drop = true;
                        break;
                    }
                }
            }
            if should_drop || hit_would_block {
                break;
            }
        }
        if should_drop {
            self.drop_peer(cid);
        } else if bytes_read >= MAX_READ_BYTES_PER_TURN {
            self.more_reads_pending = true;
        }
    }

    fn run(mut self, wake_rx: RawFd, cmd_rx: mpsc::Receiver<AdminCmd>) {
        let cmd_rx = cmd_rx;
        let mut evs: Vec<Event> = Vec::with_capacity(256);
        loop {
            while let Ok(cmd) = cmd_rx.try_recv() {
                self.handle_cmd(cmd);
            }
            let retries = std::mem::take(&mut self.retries);
            for item in retries {
                self.begin_connect(item.name, item.sock_path, Some(item.deadline), item.tx);
            }
            let wait_ms = if self.more_reads_pending {
                0
            } else if !self.retries.is_empty() {
                10
            } else {
                50
            };
            self.more_reads_pending = false;
            if self.reactor.wait(&mut evs, Some(wait_ms)).is_err() {
                break;
            }
            for ev in &evs {
                if ev.token == TOKEN_WAKE {
                    drain_wake(wake_rx);
                    continue;
                }
                let cid = ev.token;
                if self.connecting.contains_key(&cid) {
                    if ev.is_writable() || ev.is_hup() || ev.is_readable() {
                        self.finish_connecting(cid);
                    }
                    continue;
                }
                if !self.peers.contains_key(&cid) {
                    continue;
                }
                if ev.is_readable() {
                    self.read_peer(cid);
                }
                if ev.is_writable() && self.peers.contains_key(&cid) {
                    let ok = self
                        .peers
                        .get_mut(&cid)
                        .is_none_or(|p| p.raw.flush_nonblocking(&mut self.reactor));
                    if !ok {
                        self.drop_peer(cid);
                        continue;
                    }
                }
                if ev.is_hup() && self.peers.contains_key(&cid) {
                    self.drop_peer(cid);
                }
            }
        }
    }
}
