//! Bounded incremental socket reads and inbound/outbound `FCH1` frame
//! handlers for `ChannelEngine`.

use super::conn::{INITIAL_STREAM_WINDOW, WireConn};
use super::engine::ChannelEngine;
use super::types::{InboundConv, MAX_READ_BYTES_PER_TURN, SinkEvent};
use faber_channel_wire::protocol::{
    FLAG_END_STREAM, FrameKind, RawFrame, Value, decode_value, decode_window_update,
};
use std::io::{self, Read};

enum ChunkRead {
    Bytes(usize),
    WouldBlock,
    Closed,
}

fn read_chunk(conn: &mut WireConn, scratch: &mut [u8]) -> ChunkRead {
    loop {
        match conn.stream.read(scratch) {
            Ok(0) => return ChunkRead::Closed,
            Ok(n) => {
                conn.decoder.push(&scratch[..n]);
                return ChunkRead::Bytes(n);
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => return ChunkRead::WouldBlock,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return ChunkRead::Closed,
        }
    }
}

impl ChannelEngine {
    /// Bounded incremental read from a connected client peer so a sustained sender
    /// cannot exhaust decoder memory or monopolize the reactor loop.
    ///
    /// Returns `true` when unfinished buffered data or an exhausted read budget
    /// remains and the peer should be queued for continuation without waiting for
    /// another OS readiness edge.
    pub(super) fn read_client_peer(&mut self, pid: u64) -> bool {
        let mut bytes_read = 0usize;
        let mut dead = false;
        let mut hit_would_block = false;
        let mut frames = Vec::new();

        while bytes_read < MAX_READ_BYTES_PER_TURN {
            {
                let Some(peer) = self.peers.get_mut(&pid) else {
                    return false;
                };
                match read_chunk(&mut peer.conn, &mut self.read_scratch) {
                    ChunkRead::Bytes(n) => bytes_read = bytes_read.saturating_add(n),
                    ChunkRead::WouldBlock => hit_would_block = true,
                    ChunkRead::Closed => dead = true,
                }
                while !dead {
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
            for frame in frames.drain(..) {
                self.handle_client_peer_frame(pid, frame);
                if !self.peers.contains_key(&pid) {
                    return false;
                }
            }
            if dead || hit_would_block {
                break;
            }
        }
        if dead {
            self.drop_peer(pid, true);
            return false;
        }
        let Some((needs_flush, has_buffered)) = self.peers.get(&pid).map(|peer| {
            (
                peer.conn.needs_flush(),
                peer.conn.stream.has_buffered_read(),
            )
        }) else {
            return false;
        };
        if needs_flush
            && let Some(peer) = self.peers.get_mut(&pid)
            && !peer.conn.flush_nonblocking(&mut self.reactor)
        {
            self.drop_peer(pid, true);
            return false;
        }
        bytes_read >= MAX_READ_BYTES_PER_TURN || (!hit_would_block && has_buffered)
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
            FrameKind::Item => self.handle_client_item(pid, &frame, payload_len),
            FrameKind::Done => self.handle_client_done(pid, frame.conv_id),
            FrameKind::Error => self.handle_client_error(pid, &frame),
            _ => {}
        }
    }

    fn handle_client_item(&mut self, pid: u64, frame: &RawFrame, payload_len: u32) {
        let val = decode_value(&frame.payload).unwrap_or(Value::Nil);
        let end_stream = (frame.flags & FLAG_END_STREAM) != 0;
        let Some(peer) = self.peers.get_mut(&pid) else {
            return;
        };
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
            let sink = meta.sink.clone();
            if end_stream {
                peer.streams.remove(&frame.conv_id);
                self.stream_to_peer.remove(&stream_id);
            }
            if let Some(sink) = sink {
                let credit = if end_stream { 0 } else { payload_len };
                drop(sink.send(SinkEvent::Item(val, credit)));
                if end_stream {
                    drop(sink.send(SinkEvent::Done));
                }
                return;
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

    fn handle_client_done(&mut self, pid: u64, conv_id: u32) {
        let Some(peer) = self.peers.get_mut(&pid) else {
            return;
        };
        if let Some(waiter) = peer.calls.remove(&conv_id) {
            drop(waiter.tx.send(Ok(waiter.item.unwrap_or(Value::Nil))));
            return;
        }
        if let Some(meta) = peer.streams.remove(&conv_id) {
            self.stream_to_peer.remove(&meta.stream_id);
            if let Some(sink) = meta.sink {
                drop(sink.send(SinkEvent::Done));
                return;
            }
            self.push_event(
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("done".to_owned())),
                    ("peer".to_owned(), Value::Str(meta.peer_name)),
                    ("stream_id".to_owned(), Value::Int(meta.stream_id)),
                    ("conv_id".to_owned(), Value::Int(i64::from(conv_id))),
                ]),
                None,
            );
        }
    }

    fn handle_client_error(&mut self, pid: u64, frame: &RawFrame) {
        let err_msg = decode_value(&frame.payload)
            .ok()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_else(|| "remote_error".to_owned());
        let Some(peer) = self.peers.get_mut(&pid) else {
            return;
        };
        if let Some(waiter) = peer.calls.remove(&frame.conv_id) {
            drop(waiter.tx.send(Err(err_msg)));
            return;
        }
        if let Some(meta) = peer.streams.remove(&frame.conv_id) {
            self.stream_to_peer.remove(&meta.stream_id);
            if let Some(sink) = meta.sink {
                drop(sink.send(SinkEvent::Error(err_msg)));
                return;
            }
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

    /// Bounded incremental read from an inbound server-side client socket.
    ///
    /// Returns `true` when unfinished buffered data or an exhausted read budget
    /// remains and the client should be queued for continuation without waiting
    /// for another OS readiness edge.
    pub(super) fn read_server_client(&mut self, scid: u64) -> bool {
        let mut bytes_read = 0usize;
        let mut dead = false;
        let mut hit_would_block = false;
        let mut frames = Vec::new();

        while bytes_read < MAX_READ_BYTES_PER_TURN {
            {
                let Some(sc) = self.server_clients.get_mut(&scid) else {
                    return false;
                };
                match read_chunk(&mut sc.conn, &mut self.read_scratch) {
                    ChunkRead::Bytes(n) => bytes_read = bytes_read.saturating_add(n),
                    ChunkRead::WouldBlock => hit_would_block = true,
                    ChunkRead::Closed => dead = true,
                }
                while !dead {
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
            for frame in frames.drain(..) {
                self.handle_server_client_frame(scid, frame);
                if !self.server_clients.contains_key(&scid) {
                    return false;
                }
            }
            if dead || hit_would_block {
                break;
            }
        }
        if dead {
            self.drop_server_client(scid);
            return false;
        }
        let Some((needs_flush, has_buffered)) = self
            .server_clients
            .get(&scid)
            .map(|sc| (sc.conn.needs_flush(), sc.conn.stream.has_buffered_read()))
        else {
            return false;
        };
        if needs_flush
            && let Some(sc) = self.server_clients.get_mut(&scid)
            && !sc.conn.flush_nonblocking(&mut self.reactor)
        {
            self.drop_server_client(scid);
            return false;
        }
        bytes_read >= MAX_READ_BYTES_PER_TURN || (!hit_would_block && has_buffered)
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
            FrameKind::Open => self.handle_inbound_open(scid, frame),
            FrameKind::Send => self.handle_inbound_send(scid, &frame),
            FrameKind::Done => self.handle_inbound_done(scid, frame.conv_id),
            FrameKind::Cancel => self.handle_inbound_cancel(scid, frame.conv_id),
            FrameKind::WindowUpdate => {
                if let Some(grant) = decode_window_update(&frame.payload)
                    && let Some(in_id) = self
                        .server_clients
                        .get(&scid)
                        .and_then(|sc| sc.convs.get(&frame.conv_id).copied())
                    && let Some(conv) = self.inbound_convs.get_mut(&in_id)
                {
                    conv.peer_credit = conv
                        .peer_credit
                        .saturating_add(grant)
                        .min(INITIAL_STREAM_WINDOW);
                }
            }
            _ => {}
        }
    }

    fn handle_inbound_open(&mut self, scid: u64, frame: RawFrame) {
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

    fn handle_inbound_send(&mut self, scid: u64, frame: &RawFrame) {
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

    fn handle_inbound_done(&mut self, scid: u64, conv_id: u32) {
        let info = self.server_clients.get(&scid).and_then(|sc| {
            sc.convs
                .get(&conv_id)
                .copied()
                .map(|in_id| (in_id, sc.listener_name.clone()))
        });
        if let Some((in_id, listener_name)) = info {
            self.push_event(
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("inbound_done".to_owned())),
                    ("listener".to_owned(), Value::Str(listener_name)),
                    ("in_id".to_owned(), Value::Int(in_id)),
                ]),
                None,
            );
        }
    }

    fn handle_inbound_cancel(&mut self, scid: u64, conv_id: u32) {
        let removed = self.server_clients.get_mut(&scid).and_then(|sc| {
            sc.convs
                .remove(&conv_id)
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
}
