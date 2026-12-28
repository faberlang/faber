//! Client-side peer lifecycle, non-blocking connection completion, RPC/stream
//! commands, and credit window grants for `ChannelEngine`.

use super::conn::{
    NonBlockingConnect, WINDOW_UPDATE_THRESHOLD, start_nonblocking_connect, take_socket_error,
};
use super::engine::ChannelEngine;
use super::types::{
    CONNECT_RETRY_TIMEOUT_MS, CallWaiter, ClientPeer, ClientStreamMeta, ConnectingPeer,
    KIND_CLIENT_PEER, KIND_CONNECTING_PEER, RetryConnect, SinkEvent, make_token,
};
use faber_channel_wire::protocol::{
    FLAG_END_STREAM, FrameKind, RawFrame, Value, encode_window_update,
};
use std::io;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;
use std::sync::mpsc;
use std::time::{Duration, Instant};

impl ChannelEngine {
    pub(super) fn drop_peer(&mut self, pid: u64, notify_events: bool) {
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
            if let Some(sink) = meta.sink {
                drop(sink.send(SinkEvent::Error(format!(
                    "peer_disconnected: {}",
                    peer.name
                ))));
            }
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

    pub(super) fn cancel_connecting_by_name(&mut self, name: &str) {
        let ids: Vec<u64> = self
            .connecting_peers
            .iter()
            .filter(|(_, c)| c.name == name)
            .map(|(&id, _)| id)
            .collect();
        for cid in ids {
            if let Some(pending) = self.connecting_peers.remove(&cid) {
                let fd = pending.stream.as_raw_fd();
                drop(
                    self.reactor
                        .set_write(fd, make_token(KIND_CONNECTING_PEER, cid), false),
                );
                drop(pending.tx.send(Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "connect replaced",
                ))));
            }
        }
        let mut remaining = Vec::with_capacity(self.retry_connects.len());
        for retry in self.retry_connects.drain(..) {
            if retry.name == name {
                drop(retry.tx.send(Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "connect replaced",
                ))));
            } else {
                remaining.push(retry);
            }
        }
        self.retry_connects = remaining;
    }

    fn activate_client_peer(
        &mut self,
        name: String,
        sock_path: String,
        stream: UnixStream,
    ) -> io::Result<()> {
        if let Some(&old_id) = self.name_to_peer.get(&name) {
            self.drop_peer(old_id, false);
        }
        let fd = stream.as_raw_fd();
        let pid = self.next_peer_id;
        self.next_peer_id = self.next_peer_id.saturating_add(1);
        self.reactor
            .add_read(fd, make_token(KIND_CLIENT_PEER, pid))?;
        self.name_to_peer.insert(name.clone(), pid);
        self.peers
            .insert(pid, ClientPeer::new(pid, name, sock_path, stream));
        Ok(())
    }

    pub(super) fn cmd_connect(
        &mut self,
        name: String,
        sock_path: String,
        tx: mpsc::Sender<io::Result<bool>>,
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
        self.cancel_connecting_by_name(&name);
        self.begin_connect(name, sock_path, None, tx);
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
                let res = self.activate_client_peer(name, sock_path, stream);
                drop(tx.send(res.map(|()| true)));
            }
            Ok(NonBlockingConnect::InProgress(stream)) => {
                let cid = self.next_peer_id;
                self.next_peer_id = self.next_peer_id.saturating_add(1);
                let token = make_token(KIND_CONNECTING_PEER, cid);
                if let Err(err) = self.reactor.set_write(stream.as_raw_fd(), token, true) {
                    drop(tx.send(Err(err)));
                    return;
                }
                self.connecting_peers.insert(
                    cid,
                    ConnectingPeer {
                        name,
                        sock_path,
                        stream,
                        tx,
                    },
                );
            }
            Ok(NonBlockingConnect::BacklogFull) => {
                let dl = deadline.unwrap_or_else(|| {
                    Instant::now() + Duration::from_millis(CONNECT_RETRY_TIMEOUT_MS)
                });
                if Instant::now() >= dl {
                    drop(tx.send(Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "listener accept queue saturated",
                    ))));
                } else {
                    self.retry_connects.push(RetryConnect {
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

    pub(super) fn finish_connecting_peer(&mut self, cid: u64) {
        let Some(pending) = self.connecting_peers.remove(&cid) else {
            return;
        };
        let fd = pending.stream.as_raw_fd();
        drop(
            self.reactor
                .set_write(fd, make_token(KIND_CONNECTING_PEER, cid), false),
        );
        match take_socket_error(fd) {
            Ok(()) => {
                let res =
                    self.activate_client_peer(pending.name, pending.sock_path, pending.stream);
                drop(pending.tx.send(res.map(|()| true)));
            }
            Err(err) => {
                drop(pending.tx.send(Err(err)));
            }
        }
    }

    pub(super) fn poll_retry_connects(&mut self) {
        if self.retry_connects.is_empty() {
            return;
        }
        let batch = std::mem::take(&mut self.retry_connects);
        for item in batch {
            self.begin_connect(item.name, item.sock_path, Some(item.deadline), item.tx);
        }
    }

    pub(super) fn cmd_call(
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

    pub(super) fn cmd_open(
        &mut self,
        peer_name: &str,
        route: String,
        payload: &Value,
        sink: Option<mpsc::Sender<SinkEvent>>,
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
                send_finished: false,
                sink,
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

    pub(super) fn cmd_send(
        &mut self,
        stream_id: i64,
        payload: &Value,
        tx: &mpsc::Sender<Result<(), String>>,
    ) {
        let Some(&(pid, conv_id)) = self.stream_to_peer.get(&stream_id) else {
            drop(tx.send(Err(format!("unknown_stream: {stream_id}"))));
            return;
        };
        let Some(peer) = self.peers.get_mut(&pid) else {
            drop(tx.send(Err(format!("peer_gone: {stream_id}"))));
            return;
        };
        if peer
            .streams
            .get(&conv_id)
            .is_some_and(|meta| meta.send_finished)
        {
            drop(tx.send(Err("send_closed".to_owned())));
            return;
        }
        let frame = RawFrame::with_value(FrameKind::Send, 0, 1, conv_id, 0, "", payload);
        if peer.conn.queue_control_frame(&frame, &mut self.reactor) {
            drop(tx.send(Ok(())));
        } else {
            self.drop_peer(pid, true);
            drop(tx.send(Err("peer_disconnected".to_owned())));
        }
    }

    pub(super) fn cmd_finish_send(
        &mut self,
        stream_id: i64,
        tx: &mpsc::Sender<Result<(), String>>,
    ) {
        let Some(&(pid, conv_id)) = self.stream_to_peer.get(&stream_id) else {
            // Stream already reached a terminal frame or was closed; half-close is a no-op.
            drop(tx.send(Ok(())));
            return;
        };
        let Some(peer) = self.peers.get_mut(&pid) else {
            drop(tx.send(Ok(())));
            return;
        };
        if let Some(meta) = peer.streams.get_mut(&conv_id) {
            if meta.send_finished {
                drop(tx.send(Ok(())));
                return;
            }
            meta.send_finished = true;
        }
        let frame = RawFrame::with_value(FrameKind::Done, 0, 1, conv_id, 0, "", &Value::Nil);
        if peer.conn.queue_control_frame(&frame, &mut self.reactor) {
            drop(tx.send(Ok(())));
        } else {
            self.drop_peer(pid, true);
            drop(tx.send(Err("peer_disconnected".to_owned())));
        }
    }

    pub(super) fn cmd_close(&mut self, stream_id: i64, tx: &mpsc::Sender<Result<(), String>>) {
        if let Some((pid, conv_id)) = self.stream_to_peer.remove(&stream_id)
            && let Some(peer) = self.peers.get_mut(&pid)
        {
            peer.streams.remove(&conv_id);
            let frame = RawFrame::with_value(FrameKind::Cancel, 0, 1, conv_id, 0, "", &Value::Nil);
            if !peer.conn.queue_control_frame(&frame, &mut self.reactor) {
                self.drop_peer(pid, true);
            }
        }
        drop(tx.send(Ok(())));
    }

    pub(super) fn cmd_grant_credit(&mut self, grants: Vec<(i64, u32)>) {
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
}
