//! Single-thread `kqueue`/`epoll` background reactor loop coordinating both
//! client peers and server listeners for `faber:channel`.

use super::server::ListenSpec;
use super::types::{
    ChannelCmd, ClientPeer, ConnectingPeer, EventInbox, InboundConv, KIND_CLIENT_PEER,
    KIND_CONNECTING_PEER, KIND_LISTENER, KIND_SERVER_CLIENT, ListenerEntry, READ_CHUNK_BYTES,
    ReadPeer, RetryConnect, ServerClient, TOKEN_WAKE, split_token,
};
use crate::deadline_heap::DeadlineHeap;
use crate::reactor_wake::{CommandReceiver, DrainOutcome};
use crate::readiness::WakeBatch;
#[cfg(test)]
use crate::ready_queue::QueueStats;
use crate::ready_queue::ReadyQueue;
use faber_channel_wire::Value;
use faber_channel_wire::reactor::{Event, Reactor};
use faber_channel_wire::sys::{current_uid, ignore_sigpipe};
use std::collections::HashMap;
use std::io;
use std::os::unix::io::RawFd;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

fn ceiling_wait_ms(wait: Duration) -> u64 {
    if wait.is_zero() {
        return 0;
    }
    let ms = wait.as_millis();
    let ceil_ms = if wait.subsec_nanos() % 1_000_000 != 0 {
        ms.saturating_add(1)
    } else {
        ms
    };
    u64::try_from(ceil_ms).unwrap_or(u64::MAX).max(1)
}

/// Reactor state owned exclusively by the `faber-channel` background thread.
pub(super) struct ChannelEngine {
    pub(super) reactor: Reactor,
    pub(super) events: Arc<(Mutex<EventInbox>, Condvar)>,
    pub(super) my_uid: u32,
    // Client side
    pub(super) peers: HashMap<u64, ClientPeer>,
    pub(super) connecting_peers: HashMap<u64, ConnectingPeer>,
    pub(super) retry_connects: HashMap<u64, RetryConnect>,
    pub(super) retry_deadlines: DeadlineHeap<u64, ()>,
    pub(super) next_retry_id: u64,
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
    // Reusable scratch buffer, wake batch, and explicit ready-read continuation queue
    pub(super) read_scratch: Vec<u8>,
    pub(super) read_queue: ReadyQueue<ReadPeer>,
    pub(super) wake_batch: WakeBatch,
}

impl ChannelEngine {
    pub(super) fn new(
        wake_rx: RawFd,
        events: Arc<(Mutex<EventInbox>, Condvar)>,
    ) -> io::Result<Self> {
        let mut reactor = Reactor::new()?;
        reactor.add_read(wake_rx, TOKEN_WAKE)?;
        Ok(Self {
            reactor,
            events,
            my_uid: current_uid(),
            peers: HashMap::new(),
            connecting_peers: HashMap::new(),
            retry_connects: HashMap::new(),
            retry_deadlines: DeadlineHeap::new(),
            next_retry_id: 1,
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
            read_queue: ReadyQueue::new(),
            wake_batch: WakeBatch::new(),
        })
    }

    pub(super) fn mark_client_ready(&mut self, pid: u64) {
        if let Some(peer) = self.peers.get(&pid) {
            self.read_queue.mark_ready(peer.ready_token);
        }
    }

    pub(super) fn mark_server_client_ready(&mut self, scid: u64) {
        if let Some(sc) = self.server_clients.get(&scid) {
            self.read_queue.mark_ready(sc.ready_token);
        }
    }

    fn client_has_queued_read(&self, pid: u64) -> bool {
        self.peers
            .get(&pid)
            .is_some_and(|peer| self.read_queue.is_queued(peer.ready_token))
    }

    fn server_client_has_queued_read(&self, scid: u64) -> bool {
        self.server_clients
            .get(&scid)
            .is_some_and(|sc| self.read_queue.is_queued(sc.ready_token))
    }

    #[cfg(test)]
    pub(super) const fn read_queue_stats(&self) -> QueueStats {
        self.read_queue.stats()
    }

    #[cfg(test)]
    pub(super) const fn reset_read_queue_stats(&mut self) {
        self.read_queue.reset_stats();
    }

    #[cfg(test)]
    pub(super) const fn read_queue_len(&self) -> usize {
        self.read_queue.len()
    }

    #[cfg(test)]
    pub(super) const fn ready_read_len(&self) -> usize {
        self.read_queue.ready_len()
    }

    pub(super) fn push_event(&mut self, value: Value, credit: Option<(i64, u32)>) {
        let (lock, cvar) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push_with_wakes(value, credit, &mut self.wake_batch);
        cvar.notify_all();
        drop(guard);
        self.wake_batch.flush();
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

    pub(super) fn reset_all(&mut self) {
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
        self.retry_deadlines = DeadlineHeap::new();
        for (_, retry) in self.retry_connects.drain() {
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
        guard.clear_with_wakes(&mut self.wake_batch);
        cvar.notify_all();
        drop(guard);
        self.wake_batch.flush();
    }

    fn dispatch_event(&mut self, ev: &Event) {
        let (kind, id) = split_token(ev.token);
        match kind {
            KIND_CONNECTING_PEER => {
                if ev.is_writable() || ev.is_hup() || ev.is_readable() {
                    self.finish_connecting_peer(id);
                }
            }
            KIND_CLIENT_PEER => {
                if ev.is_readable() && !self.client_has_queued_read(id) && self.read_client_peer(id)
                {
                    self.mark_client_ready(id);
                }
                if ev.is_writable()
                    && let Some(peer) = self.peers.get_mut(&id)
                    && !peer.conn.flush_nonblocking(&mut self.reactor)
                {
                    self.drop_peer(id, true);
                }
                if ev.is_hup() && !ev.is_readable() && !self.client_has_queued_read(id) {
                    self.drop_peer(id, true);
                }
            }
            KIND_LISTENER => {
                if ev.is_readable() {
                    self.accept_listener(id);
                }
            }
            KIND_SERVER_CLIENT => {
                if ev.is_readable()
                    && !self.server_client_has_queued_read(id)
                    && self.read_server_client(id)
                {
                    self.mark_server_client_ready(id);
                }
                if ev.is_writable()
                    && let Some(sc) = self.server_clients.get_mut(&id)
                    && !sc.conn.flush_nonblocking(&mut self.reactor)
                {
                    self.drop_server_client(id);
                }
                if ev.is_hup() && !ev.is_readable() && !self.server_client_has_queued_read(id) {
                    self.drop_server_client(id);
                }
            }
            _ => {}
        }
    }

    pub(super) fn next_wait_ms(&mut self, now: Instant) -> Option<u64> {
        if self.read_queue.has_ready() {
            return Some(0);
        }
        self.retry_deadlines
            .next_deadline()
            .map(|dl| ceiling_wait_ms(dl.saturating_duration_since(now)))
    }

    pub(super) fn run(mut self, cmd_rx: &mut CommandReceiver<ChannelCmd>) {
        ignore_sigpipe();
        let mut os_events: Vec<Event> = Vec::with_capacity(256);
        let mut saw_wake = false;
        let mut wake_registered = true;
        loop {
            let outcome = cmd_rx.drain_commands(saw_wake, |cmd| {
                self.handle_cmd(cmd);
            });
            saw_wake = false;
            if outcome == DrainOutcome::WakePipeClosed && wake_registered {
                if let Some(fd) = cmd_rx.read_fd() {
                    self.reactor.del_read(fd);
                }
                wake_registered = false;
            }
            if outcome == DrainOutcome::Closed {
                break;
            }
            let now = Instant::now();
            self.poll_retry_connects(now);
            if cmd_rx.is_pending() {
                continue;
            }
            let timeout_ms = self.next_wait_ms(now);
            if self.reactor.wait(&mut os_events, timeout_ms).is_err() {
                continue;
            }
            for ev in &os_events {
                if ev.token == TOKEN_WAKE {
                    saw_wake = true;
                } else {
                    self.dispatch_event(ev);
                }
            }
            self.drain_buffered_reads();
        }
        if wake_registered && let Some(fd) = cmd_rx.read_fd() {
            self.reactor.del_read(fd);
        }
        cmd_rx.close_read_fd();
    }

    pub(super) fn drain_buffered_reads(&mut self) {
        let budget = self.read_queue.ready_len();
        for _ in 0..budget {
            let Some(token) = self.read_queue.pop_ready() else {
                break;
            };
            let Some(&peer_ref) = self.read_queue.get(token) else {
                continue;
            };
            let still_ready = match peer_ref {
                ReadPeer::ClientPeer(pid) => self.read_client_peer(pid),
                ReadPeer::ServerClient(scid) => self.read_server_client(scid),
            };
            self.read_queue.finish_turn(token, still_ready);
        }
    }
}

/// Entry point spawned on the background `faber-channel` reactor thread.
pub(super) fn run_channel_thread(
    cmd_rx: &mut CommandReceiver<ChannelCmd>,
    events: Arc<(Mutex<EventInbox>, Condvar)>,
) {
    let Some(wake_rx) = cmd_rx.read_fd() else {
        cmd_rx.close_read_fd();
        return;
    };
    if let Ok(engine) = ChannelEngine::new(wake_rx, events) {
        engine.run(cmd_rx);
    } else {
        cmd_rx.close_read_fd();
    }
}
