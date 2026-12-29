//! Single-thread `kqueue`/`epoll` background reactor loop coordinating both
//! client peers and server listeners for `faber:channel`.

use super::server::ListenSpec;
use super::types::{
    ChannelCmd, ClientPeer, ConnectingPeer, EventInbox, InboundConv, KIND_CLIENT_PEER,
    KIND_CONNECTING_PEER, KIND_LISTENER, KIND_SERVER_CLIENT, ListenerEntry, READ_CHUNK_BYTES,
    RetryConnect, ServerClient, TOKEN_WAKE, split_token,
};
use faber_channel_wire::Value;
use faber_channel_wire::reactor::{Event, Reactor};
use faber_channel_wire::sys::{close_fd, current_uid, drain_wake, ignore_sigpipe};
use std::collections::HashMap;
use std::io;
use std::os::unix::io::RawFd;
use std::sync::{Arc, Condvar, Mutex, mpsc};

/// Reactor state owned exclusively by the `faber-channel` background thread.
pub(super) struct ChannelEngine {
    pub(super) reactor: Reactor,
    pub(super) events: Arc<(Mutex<EventInbox>, Condvar)>,
    pub(super) my_uid: u32,
    // Client side
    pub(super) peers: HashMap<u64, ClientPeer>,
    pub(super) connecting_peers: HashMap<u64, ConnectingPeer>,
    pub(super) retry_connects: Vec<RetryConnect>,
    pub(super) name_to_peer: HashMap<String, u64>,
    pub(super) stream_to_peer: HashMap<i64, (u64, u32)>,
    pub(super) next_peer_id: u64,
    pub(super) next_stream_id: i64,
    // Server side
    pub(super) listeners: HashMap<u64, ListenerEntry>,
    pub(super) name_to_listener: HashMap<String, u64>,
    pub(super) server_clients: HashMap<u64, ServerClient>,
    pub(super) inbound_convs: HashMap<i64, InboundConv>,
    pub(super) next_listener_id: u64,
    pub(super) next_scid: u64,
    pub(super) next_in_id: i64,
    // Reusable scratch buffer and fairness flag
    pub(super) read_scratch: Vec<u8>,
    pub(super) more_reads_pending: bool,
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
            connecting_peers: HashMap::new(),
            retry_connects: Vec::new(),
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
            read_scratch: vec![0u8; READ_CHUNK_BYTES],
            more_reads_pending: false,
        })
    }

    pub(super) fn push_event(&self, value: Value, credit: Option<(i64, u32)>) {
        let (lock, cvar) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(value, credit);
        cvar.notify_all();
    }

    fn handle_cmd(&mut self, cmd: ChannelCmd) {
        match cmd {
            ChannelCmd::Connect {
                name,
                endpoint,
                target,
                tls,
                headers,
                tx,
            } => self.cmd_connect(name, endpoint, target, tls, headers, tx),
            ChannelCmd::Disconnect { name, tx } => {
                self.cancel_connecting_by_name(&name);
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
                sink,
                tx,
            } => self.cmd_open(&peer_name, route, &payload, sink, &tx),
            ChannelCmd::Send {
                stream_id,
                payload,
                tx,
            } => self.cmd_send(stream_id, &payload, &tx),
            ChannelCmd::FinishSend { stream_id, tx } => self.cmd_finish_send(stream_id, &tx),
            ChannelCmd::Close { stream_id, tx } => self.cmd_close(stream_id, &tx),
            ChannelCmd::GrantCredit { grants } => self.cmd_grant_credit(grants),
            ChannelCmd::Listen {
                name,
                target,
                same_uid_only,
                managed,
                tls,
                headers,
                tx,
            } => self.cmd_listen(
                ListenSpec {
                    name,
                    target,
                    same_uid_only,
                    managed,
                    tls,
                    headers,
                },
                &tx,
            ),
            ChannelCmd::ListenerAddr { name, tx } => {
                tx.send(self.listener_addr(&name)).ok();
            }
            ChannelCmd::StopListen { name, tx } => {
                let stopped = self.stop_listener_by_name(&name);
                tx.send(stopped).ok();
            }
            ChannelCmd::Reply { in_id, payload, tx } => self.cmd_reply(in_id, &payload, &tx),
            ChannelCmd::ReplyError { in_id, message, tx } => {
                self.cmd_reply_error(in_id, message, &tx);
            }
            ChannelCmd::PushItem {
                in_id,
                payload,
                shed_on_backpressure,
                tx,
            } => {
                self.cmd_push_item(in_id, &payload, shed_on_backpressure, &tx);
            }
            ChannelCmd::Finish { in_id, tx } => self.cmd_finish(in_id, &tx),
            ChannelCmd::Reset { tx } => {
                self.reset_all();
                tx.send(()).ok();
            }
        }
    }

    fn reset_all(&mut self) {
        let peer_ids: Vec<u64> = self.peers.keys().copied().collect();
        for pid in peer_ids {
            self.drop_peer(pid, false);
        }
        let pending_ids: Vec<u64> = self.connecting_peers.keys().copied().collect();
        for cid in pending_ids {
            if let Some(pending) = self.connecting_peers.remove(&cid) {
                self.disarm_connecting(cid, &pending);
                drop(pending.tx.send(Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "channel reset",
                ))));
            }
        }
        for retry in self.retry_connects.drain(..) {
            drop(retry.tx.send(Err(io::Error::new(
                io::ErrorKind::ConnectionAborted,
                "channel reset",
            ))));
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

    fn dispatch_event(&mut self, ev: &Event, wake_rx: RawFd) {
        if ev.token == TOKEN_WAKE {
            drain_wake(wake_rx);
            return;
        }
        let (kind, id) = split_token(ev.token);
        match kind {
            KIND_CONNECTING_PEER => {
                if ev.is_writable() || ev.is_hup() || ev.is_readable() {
                    self.finish_connecting_peer(id);
                }
            }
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

    fn run(mut self, wake_rx: RawFd, cmd_rx: mpsc::Receiver<ChannelCmd>) {
        let cmd_rx = cmd_rx;
        ignore_sigpipe();
        let mut os_events: Vec<Event> = Vec::with_capacity(256);
        loop {
            while let Ok(cmd) = cmd_rx.try_recv() {
                self.handle_cmd(cmd);
            }
            self.poll_retry_connects();
            let timeout_ms = if self.more_reads_pending {
                0
            } else if !self.retry_connects.is_empty() {
                10
            } else {
                50
            };
            self.more_reads_pending = false;
            if self.reactor.wait(&mut os_events, Some(timeout_ms)).is_err() {
                continue;
            }
            for ev in &os_events {
                self.dispatch_event(ev, wake_rx);
            }
            self.drain_buffered_reads();
        }
    }

    fn drain_buffered_reads(&mut self) {
        let client_ids: Vec<u64> = self
            .peers
            .iter()
            .filter(|(_, p)| p.conn.stream.has_buffered_read())
            .map(|(&id, _)| id)
            .collect();
        for pid in client_ids {
            if self.peers.contains_key(&pid) {
                self.read_client_peer(pid);
            }
        }
        let server_ids: Vec<u64> = self
            .server_clients
            .iter()
            .filter(|(_, sc)| sc.conn.stream.has_buffered_read())
            .map(|(&id, _)| id)
            .collect();
        for scid in server_ids {
            if self.server_clients.contains_key(&scid) {
                self.read_server_client(scid);
            }
        }
    }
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
