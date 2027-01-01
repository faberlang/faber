//! Server-side listener lifecycle (Unix, TCP, TLS 1.3 / mTLS), safe socket binding,
//! inbound accept, and reply/stream pushing with credit backpressure and lag accounting.

use super::conn::{INITIAL_STREAM_WINDOW, WINDOW_UPDATE_THRESHOLD, WireConn};
use super::engine::ChannelEngine;
use super::tls::TlsServerBundle;
use super::transport::{ResolvedEndpoint, TransportListener};
use super::types::{
    KIND_LISTENER, KIND_SERVER_CLIENT, ListenerEntry, ReadPeer, ServerClient, make_token,
};
use faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, RawFrame, Value, encode_value_vec};
use faber_channel_wire::sys::{
    DEFAULT_UDS_BUF_BYTES, peer_uid, set_nonblocking, tune_socket_buffers,
};
use std::collections::HashMap;
use std::io;
use std::sync::mpsc;

/// Pre-resolved listener bind parameters passed into `ChannelEngine::cmd_listen`.
pub(super) struct ListenSpec {
    pub name: String,
    pub target: ResolvedEndpoint,
    pub same_uid_only: bool,
    pub managed: bool,
    pub tls: Option<TlsServerBundle>,
    pub headers: Vec<(String, String)>,
}

impl ChannelEngine {
    pub(super) fn drop_server_client(&mut self, scid: u64) {
        self.drop_server_client_with_notify(scid, true);
    }

    pub(super) fn drop_server_client_with_notify(&mut self, scid: u64, notify_events: bool) {
        let Some(mut sc) = self.server_clients.remove(&scid) else {
            return;
        };
        self.read_queue.unregister(sc.ready_token);
        let fd = sc.conn.stream.as_raw_fd();
        self.reactor.del_read(fd);
        drop(self.reactor.set_write(fd, sc.conn.token, false));
        for (_, in_id) in sc.convs.drain() {
            self.inbound_convs.remove(&in_id);
            if notify_events {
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
    }

    pub(super) fn cmd_listen(&mut self, spec: ListenSpec, tx: &mpsc::Sender<io::Result<bool>>) {
        let ListenSpec {
            name,
            target,
            same_uid_only,
            managed,
            tls,
            headers,
        } = spec;
        if self.name_to_listener.contains_key(&name) {
            self.stop_listener_by_name(&name);
        }
        let mut listener = match TransportListener::bind(&target, tls, headers) {
            Ok(l) => l,
            Err(err) => {
                drop(tx.send(Err(err)));
                return;
            }
        };
        let fd = listener.as_raw_fd();
        let lid = self.next_listener_id;
        self.next_listener_id = self.next_listener_id.saturating_add(1);
        if let Err(err) = self.reactor.add_read(fd, make_token(KIND_LISTENER, lid)) {
            listener.cleanup();
            drop(tx.send(Err(err)));
            return;
        }
        self.name_to_listener.insert(name.clone(), lid);
        {
            let (lock, _) = &*self.events;
            let mut inbox = match lock.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inbox.set_managed_listener_with_wakes(name.clone(), managed, &mut self.wake_batch);
            inbox.register_listener_identity(&name);
            let (_, cvar) = &*self.events;
            cvar.notify_all();
        }
        self.wake_batch.flush();
        self.listeners.insert(
            lid,
            ListenerEntry {
                name,
                same_uid_only,
                listener,
            },
        );
        drop(tx.send(Ok(true)));
    }

    pub(super) fn listener_addr(&self, name: &str) -> Option<String> {
        let lid = self.name_to_listener.get(name)?;
        self.listeners
            .get(lid)
            .map(|entry| entry.listener.bound_addr().to_owned())
    }

    pub(super) fn stop_listener_by_name(&mut self, name: &str) -> bool {
        let Some(lid) = self.name_to_listener.remove(name) else {
            return false;
        };
        {
            let (lock, _) = &*self.events;
            let mut inbox = match lock.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inbox.stop_listener_with_wakes(name, &mut self.wake_batch);
            inbox.remove_listener_identity(name);
            let (_, cvar) = &*self.events;
            cvar.notify_all();
        }
        self.wake_batch.flush();
        if let Some(mut entry) = self.listeners.remove(&lid) {
            self.reactor.del_read(entry.listener.as_raw_fd());
            entry.listener.cleanup();
        }
        true
    }

    pub(super) fn cmd_reply(
        &mut self,
        in_id: i64,
        payload: &Value,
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

    pub(super) fn cmd_reply_error(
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

    pub(super) fn cmd_push_item(
        &mut self,
        in_id: i64,
        payload: &Value,
        shed_on_backpressure: bool,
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
        if sc.conn.closing {
            self.drop_server_client(scid);
            drop(tx.send(Err("client_disconnected".to_owned())));
            return;
        }
        // When a stream is otherwise idle, the peer can hold up to `WINDOW_UPDATE_THRESHOLD - 1`
        // consumed bytes without emitting a `WindowUpdate`, so an oversized item (> window) must
        // be allowed to make forward progress once outstanding unacknowledged credit is below the
        // receiver's update threshold.
        let oversized_ready = !shed_on_backpressure
            && payload_len > INITIAL_STREAM_WINDOW
            && conv.peer_credit > INITIAL_STREAM_WINDOW.saturating_sub(WINDOW_UPDATE_THRESHOLD)
            && sc.conn.pending_bytes() == 0;
        let has_credit = conv.peer_credit >= payload_len || oversized_ready;
        if !sc.conn.can_accept_stream_chunk() || !has_credit {
            if shed_on_backpressure {
                conv.lagged_bytes = conv.lagged_bytes.saturating_add(u64::from(payload_len));
                conv.lagged_chunks = conv.lagged_chunks.saturating_add(1);
            }
            drop(tx.send(Ok(false)));
            return;
        }
        if conv.lagged_bytes > 0 {
            conv.seq = conv.seq.wrapping_add(1);
            let lag = make_lagged_frame(conv_id, conv.seq, conv.lagged_bytes, conv.lagged_chunks);
            if sc
                .conn
                .queue_ordered_control_frame(conv_id, &lag, &mut self.reactor)
            {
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
        } else if sc.conn.closing {
            self.drop_server_client(scid);
            drop(tx.send(Err("client_disconnected".to_owned())));
        } else {
            if shed_on_backpressure {
                conv.lagged_bytes = conv.lagged_bytes.saturating_add(u64::from(payload_len));
                conv.lagged_chunks = conv.lagged_chunks.saturating_add(1);
            }
            drop(tx.send(Ok(false)));
        }
    }

    pub(super) fn cmd_finish(&mut self, in_id: i64, tx: &mpsc::Sender<Result<(), String>>) {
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
            let lag = make_lagged_frame(
                conv.conv_id,
                conv.seq,
                conv.lagged_bytes,
                conv.lagged_chunks,
            );
            sc.conn
                .queue_ordered_control_frame(conv.conv_id, &lag, &mut self.reactor);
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
        if sc
            .conn
            .queue_ordered_control_frame(conv.conv_id, &done, &mut self.reactor)
        {
            drop(tx.send(Ok(())));
        } else {
            self.drop_server_client(conv.scid);
            drop(tx.send(Err("client_disconnected".to_owned())));
        }
    }

    pub(super) fn accept_listener(&mut self, lid: u64) {
        let mut accepted = Vec::new();
        {
            let Some(entry) = self.listeners.get(&lid) else {
                return;
            };
            loop {
                match entry.listener.accept() {
                    Ok(stream) => {
                        accepted.push((stream, entry.name.clone(), entry.same_uid_only));
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(_) => break,
                }
            }
        }
        for (stream, listener_name, same_uid_only) in accepted {
            let fd = stream.as_raw_fd();
            if stream.is_unix() {
                if same_uid_only && peer_uid(fd).ok() != Some(self.my_uid) {
                    continue;
                }
                if set_nonblocking(fd).is_err() {
                    continue;
                }
                tune_socket_buffers(fd, DEFAULT_UDS_BUF_BYTES);
            }
            let has_buffered = stream.has_buffered_read();
            let scid = self.next_scid;
            self.next_scid = self.next_scid.saturating_add(1);
            let Some(ready_token) = self.read_queue.register(ReadPeer::ServerClient(scid)) else {
                continue;
            };
            let token = make_token(KIND_SERVER_CLIENT, scid);
            if self.reactor.add_read(fd, token).is_err() {
                self.read_queue.unregister(ready_token);
                continue;
            }
            if has_buffered {
                self.read_queue.mark_ready(ready_token);
            }
            self.server_clients.insert(
                scid,
                ServerClient {
                    listener_name,
                    conn: WireConn::new(token, stream),
                    ready_token,
                    convs: HashMap::new(),
                },
            );
        }
    }
}

fn make_lagged_frame(conv_id: u32, seq: u32, dropped_bytes: u64, dropped_chunks: u64) -> RawFrame {
    RawFrame::with_value(
        FrameKind::Item,
        0,
        1,
        conv_id,
        seq,
        "",
        &Value::Map(vec![
            ("stream".to_owned(), Value::Str("lagged".to_owned())),
            (
                "dropped_bytes".to_owned(),
                Value::Int(i64::try_from(dropped_bytes).unwrap_or(i64::MAX)),
            ),
            (
                "dropped_chunks".to_owned(),
                Value::Int(i64::try_from(dropped_chunks).unwrap_or(i64::MAX)),
            ),
        ]),
    )
}
