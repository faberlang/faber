//! Client-side peer lifecycle, non-blocking Unix/TCP/TLS/WebSocket connection completion,
//! RPC/stream commands, and credit window grants for `ChannelEngine`.

use super::conn::{
    NonBlockingConnect, WINDOW_UPDATE_THRESHOLD, start_nonblocking_connect, take_socket_error,
};
use super::engine::ChannelEngine;
use super::tls::TlsClientBundle;
use super::transport::{ResolvedEndpoint, TransportStream, start_nonblocking_tcp_connect};
use super::types::{
    CONNECT_RETRY_INTERVAL_MS, CONNECT_RETRY_TIMEOUT_MS, CallWaiter, ClientPeer, ClientStreamMeta,
    ConnectStage, ConnectingPeer, KIND_CLIENT_PEER, KIND_CONNECTING_PEER, ReadPeer, RetryConnect,
    SinkEvent, make_token,
};
use faber_channel_wire::protocol::{
    FLAG_END_STREAM, FrameKind, RawFrame, Value, encode_window_update,
};
use std::io;
use std::sync::mpsc;
use std::time::{Duration, Instant};

struct ConnectSpec {
    name: String,
    endpoint: String,
    target: ResolvedEndpoint,
    addr_idx: usize,
    tls: Option<TlsClientBundle>,
    headers: Vec<(String, String)>,
    deadline: Option<Instant>,
    tx: mpsc::Sender<io::Result<bool>>,
}

impl ChannelEngine {
    pub(super) fn drop_peer(&mut self, pid: u64, notify_events: bool) {
        let Some(mut peer) = self.peers.remove(&pid) else {
            return;
        };
        self.read_queue.unregister(peer.ready_token);
        let fd = peer.conn.stream.as_raw_fd();
        self.reactor.del_read(fd);
        drop(self.reactor.set_write(fd, peer.conn.token, false));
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

    pub(super) fn disarm_connecting(&mut self, cid: u64, pending: &ConnectingPeer) {
        let fd = pending.stream.as_raw_fd();
        if pending.read_armed {
            self.reactor.del_read(fd);
        }
        if pending.write_armed {
            drop(
                self.reactor
                    .set_write(fd, make_token(KIND_CONNECTING_PEER, cid), false),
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
                self.disarm_connecting(cid, &pending);
                drop(pending.tx.send(Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "connect replaced",
                ))));
            }
        }
        let retry_ids: Vec<u64> = self
            .retry_connects
            .iter()
            .filter(|(_, r)| r.name == name)
            .map(|(&id, _)| id)
            .collect();
        for retry_id in retry_ids {
            self.retry_deadlines.cancel(retry_id, ());
            if let Some(retry) = self.retry_connects.remove(&retry_id) {
                drop(retry.tx.send(Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "connect replaced",
                ))));
            }
        }
    }

    pub(super) fn activate_client_peer(
        &mut self,
        name: String,
        endpoint: String,
        stream: TransportStream,
    ) -> io::Result<()> {
        if let Some(&old_id) = self.name_to_peer.get(&name) {
            self.drop_peer(old_id, false);
        }
        let fd = stream.as_raw_fd();
        let has_buffered = stream.has_buffered_read();
        let pid = self.next_peer_id;
        self.next_peer_id = self.next_peer_id.saturating_add(1);
        let Some(ready_token) = self.read_queue.register(ReadPeer::ClientPeer(pid)) else {
            return Err(io::Error::other("channel ready queue full"));
        };
        if let Err(err) = self.reactor.add_read(fd, make_token(KIND_CLIENT_PEER, pid)) {
            self.read_queue.unregister(ready_token);
            return Err(err);
        }
        if has_buffered {
            self.read_queue.mark_ready(ready_token);
        }
        self.name_to_peer.insert(name.clone(), pid);
        self.peers.insert(
            pid,
            ClientPeer::new(pid, ready_token, name, endpoint, stream),
        );
        Ok(())
    }

    pub(super) fn cmd_connect(
        &mut self,
        name: String,
        endpoint: String,
        target: ResolvedEndpoint,
        tls: Option<TlsClientBundle>,
        headers: Vec<(String, String)>,
        tx: mpsc::Sender<io::Result<bool>>,
    ) {
        if let Some(&old_id) = self.name_to_peer.get(&name) {
            if tls.is_none()
                && headers.is_empty()
                && self
                    .peers
                    .get(&old_id)
                    .is_some_and(|p| p.endpoint == endpoint && !p.conn.closing)
            {
                drop(tx.send(Ok(true)));
                return;
            }
            self.drop_peer(old_id, false);
        }
        self.cancel_connecting_by_name(&name);
        self.begin_connect(
            ConnectSpec {
                name,
                endpoint,
                target,
                addr_idx: 0,
                tls,
                headers,
                deadline: None,
                tx,
            },
            Instant::now(),
        );
    }

    pub(super) fn schedule_retry_connect(&mut self, retry: RetryConnect, now: Instant) -> u64 {
        let retry_id = self.next_retry_id;
        self.next_retry_id = self.next_retry_id.saturating_add(1);
        let next_attempt =
            (now + Duration::from_millis(CONNECT_RETRY_INTERVAL_MS)).min(retry.deadline);
        self.retry_connects.insert(retry_id, retry);
        self.retry_deadlines.schedule(retry_id, (), next_attempt);
        retry_id
    }

    fn begin_connect(&mut self, mut spec: ConnectSpec, now: Instant) {
        loop {
            let attempt = match &spec.target {
                ResolvedEndpoint::Unix(path) => start_nonblocking_connect(path),
                ResolvedEndpoint::Tcp { addrs, .. } | ResolvedEndpoint::Ws { addrs, .. } => {
                    let Some(&addr) = addrs.get(spec.addr_idx) else {
                        drop(spec.tx.send(Err(io::Error::new(
                            io::ErrorKind::AddrNotAvailable,
                            "no resolved addresses remaining",
                        ))));
                        return;
                    };
                    start_nonblocking_tcp_connect(addr)
                }
            };
            match attempt {
                Ok(NonBlockingConnect::Connected(stream)) => {
                    self.on_socket_connected(spec, stream);
                    return;
                }
                Ok(NonBlockingConnect::InProgress(stream)) => {
                    let cid = self.next_peer_id;
                    self.next_peer_id = self.next_peer_id.saturating_add(1);
                    let token = make_token(KIND_CONNECTING_PEER, cid);
                    if let Err(err) = self.reactor.set_write(stream.as_raw_fd(), token, true) {
                        drop(spec.tx.send(Err(err)));
                        return;
                    }
                    self.connecting_peers.insert(
                        cid,
                        ConnectingPeer {
                            name: spec.name,
                            endpoint: spec.endpoint,
                            target: spec.target,
                            addr_idx: spec.addr_idx,
                            tls: spec.tls,
                            headers: spec.headers,
                            stage: ConnectStage::SocketConnect,
                            stream,
                            read_armed: false,
                            write_armed: true,
                            tx: spec.tx,
                        },
                    );
                    return;
                }
                Ok(NonBlockingConnect::BacklogFull) => {
                    let dl = spec
                        .deadline
                        .unwrap_or_else(|| now + Duration::from_millis(CONNECT_RETRY_TIMEOUT_MS));
                    if now >= dl {
                        drop(spec.tx.send(Err(io::Error::new(
                            io::ErrorKind::WouldBlock,
                            "listener accept queue saturated",
                        ))));
                    } else {
                        self.schedule_retry_connect(
                            RetryConnect {
                                name: spec.name,
                                endpoint: spec.endpoint,
                                target: spec.target,
                                addr_idx: spec.addr_idx,
                                tls: spec.tls,
                                headers: spec.headers,
                                deadline: dl,
                                tx: spec.tx,
                            },
                            now,
                        );
                    }
                    return;
                }
                Err(err) => {
                    if spec
                        .target
                        .tcp_addrs()
                        .is_some_and(|addrs| spec.addr_idx + 1 < addrs.len())
                    {
                        spec.addr_idx += 1;
                        continue;
                    }
                    drop(spec.tx.send(Err(err)));
                    return;
                }
            }
        }
    }

    fn on_socket_connected(&mut self, spec: ConnectSpec, stream: TransportStream) {
        let mut upgraded = match &spec.target {
            ResolvedEndpoint::Ws {
                host,
                port,
                path_and_query,
                ..
            } => match stream.into_ws_client(
                spec.tls.as_ref(),
                host,
                *port,
                path_and_query,
                &spec.headers,
            ) {
                Ok(s) => s,
                Err(err) => {
                    drop(spec.tx.send(Err(err)));
                    return;
                }
            },
            ResolvedEndpoint::Tcp {
                host, tls: true, ..
            } => {
                let Some(bundle) = spec.tls.as_ref() else {
                    drop(spec.tx.send(Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "missing TLS client bundle for tls:// endpoint",
                    ))));
                    return;
                };
                match stream.into_tls_client(bundle, host) {
                    Ok(s) => s,
                    Err(err) => {
                        drop(spec.tx.send(Err(err)));
                        return;
                    }
                }
            }
            ResolvedEndpoint::Unix(_) | ResolvedEndpoint::Tcp { tls: false, .. } => {
                let res = self.activate_client_peer(spec.name, spec.endpoint, stream);
                drop(spec.tx.send(res.map(|()| true)));
                return;
            }
        };
        match upgraded.step_handshake() {
            Ok(true) => {
                let res = self.activate_client_peer(spec.name, spec.endpoint, upgraded);
                drop(spec.tx.send(res.map(|()| true)));
            }
            Ok(false) => {
                let cid = self.next_peer_id;
                self.next_peer_id = self.next_peer_id.saturating_add(1);
                let token = make_token(KIND_CONNECTING_PEER, cid);
                let fd = upgraded.as_raw_fd();
                if let Err(err) = self.reactor.add_read(fd, token) {
                    drop(spec.tx.send(Err(err)));
                    return;
                }
                let want_write = upgraded.wants_write();
                if want_write && let Err(err) = self.reactor.set_write(fd, token, true) {
                    self.reactor.del_read(fd);
                    drop(spec.tx.send(Err(err)));
                    return;
                }
                self.connecting_peers.insert(
                    cid,
                    ConnectingPeer {
                        name: spec.name,
                        endpoint: spec.endpoint,
                        target: spec.target,
                        addr_idx: spec.addr_idx,
                        tls: spec.tls,
                        headers: spec.headers,
                        stage: ConnectStage::TransportHandshake,
                        stream: upgraded,
                        read_armed: true,
                        write_armed: want_write,
                        tx: spec.tx,
                    },
                );
            }
            Err(err) => {
                drop(spec.tx.send(Err(err)));
            }
        }
    }

    pub(super) fn finish_connecting_peer(&mut self, cid: u64) {
        let Some(mut pending) = self.connecting_peers.remove(&cid) else {
            return;
        };
        match pending.stage {
            ConnectStage::SocketConnect => {
                self.disarm_connecting(cid, &pending);
                let fd = pending.stream.as_raw_fd();
                match take_socket_error(fd) {
                    Ok(()) => {
                        let spec = ConnectSpec {
                            name: pending.name,
                            endpoint: pending.endpoint,
                            target: pending.target,
                            addr_idx: pending.addr_idx,
                            tls: pending.tls,
                            headers: pending.headers,
                            deadline: None,
                            tx: pending.tx,
                        };
                        self.on_socket_connected(spec, pending.stream);
                    }
                    Err(err) => {
                        if pending
                            .target
                            .tcp_addrs()
                            .is_some_and(|addrs| pending.addr_idx + 1 < addrs.len())
                        {
                            self.begin_connect(
                                ConnectSpec {
                                    name: pending.name,
                                    endpoint: pending.endpoint,
                                    target: pending.target,
                                    addr_idx: pending.addr_idx + 1,
                                    tls: pending.tls,
                                    headers: pending.headers,
                                    deadline: None,
                                    tx: pending.tx,
                                },
                                Instant::now(),
                            );
                        } else {
                            drop(pending.tx.send(Err(err)));
                        }
                    }
                }
            }
            ConnectStage::TransportHandshake => match pending.stream.step_handshake() {
                Ok(true) => {
                    self.disarm_connecting(cid, &pending);
                    let res =
                        self.activate_client_peer(pending.name, pending.endpoint, pending.stream);
                    drop(pending.tx.send(res.map(|()| true)));
                }
                Ok(false) => {
                    let want_write = pending.stream.wants_write();
                    let token = make_token(KIND_CONNECTING_PEER, cid);
                    let fd = pending.stream.as_raw_fd();
                    if want_write != pending.write_armed {
                        if let Err(err) = self.reactor.set_write(fd, token, want_write) {
                            self.disarm_connecting(cid, &pending);
                            drop(pending.tx.send(Err(err)));
                            return;
                        }
                        pending.write_armed = want_write;
                    }
                    self.connecting_peers.insert(cid, pending);
                }
                Err(err) => {
                    self.disarm_connecting(cid, &pending);
                    drop(pending.tx.send(Err(err)));
                }
            },
        }
    }

    pub(super) fn poll_retry_connects(&mut self, now: Instant) {
        let due = self.retry_deadlines.pop_expired(now);
        for (retry_id, ()) in due {
            let Some(item) = self.retry_connects.remove(&retry_id) else {
                continue;
            };
            if now >= item.deadline {
                drop(item.tx.send(Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "listener accept queue saturated",
                ))));
                continue;
            }
            self.begin_connect(
                ConnectSpec {
                    name: item.name,
                    endpoint: item.endpoint,
                    target: item.target,
                    addr_idx: item.addr_idx,
                    tls: item.tls,
                    headers: item.headers,
                    deadline: Some(item.deadline),
                    tx: item.tx,
                },
                now,
            );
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
