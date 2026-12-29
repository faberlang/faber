//! Bidirectional multi-hop and local-loopback streaming (`open`, `send`,
//! `finish_send`, `close`, `push_item`, `finish`, and `WindowUpdate` flow control)
//! for `NodeState`.

use super::node::NodeState;
use super::types::{
    CALL_TTL, INITIAL_STREAM_WINDOW, LocalLoopbackStream, OutboundStream, StreamTarget,
    WINDOW_UPDATE_THRESHOLD, WirePacket, push_node_event, push_node_event_with_credit,
};
use faber_channel_wire::protocol::{
    FLAG_END_STREAM, FrameKind, RawFrame, Value, decode_value, decode_window_update,
    encode_value_vec, encode_window_update,
};
use std::sync::mpsc;

impl NodeState {
    pub(super) fn cmd_open(
        &mut self,
        route: String,
        payload: Value,
        tx: &mpsc::Sender<Result<i64, String>>,
    ) {
        if !self.best_routes.contains_key(&route) && self.ls_dirty {
            self.flush_ls_updates(true);
        } else {
            self.flush_ls_updates(false);
        }
        let Some(best) = self.best_routes.get(&route).cloned() else {
            drop(tx.send(Err("no_route".to_owned())));
            return;
        };
        let stream_id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.saturating_add(1);

        match best.next_hop {
            None => {
                let in_id = self.next_in_id;
                self.next_in_id = self.next_in_id.saturating_add(1);
                self.stats.local_served = self.stats.local_served.saturating_add(1);
                self.stream_to_target
                    .insert(stream_id, StreamTarget::Local { in_id });
                self.local_loopback_streams.insert(
                    in_id,
                    LocalLoopbackStream {
                        stream_id,
                        send_seq: 0,
                        item_seq: 0,
                        send_finished: false,
                    },
                );
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("request".to_owned())),
                        ("in_id".to_owned(), Value::Int(in_id)),
                        ("route".to_owned(), Value::Str(route)),
                        ("hops".to_owned(), Value::Int(0)),
                        ("single_reply".to_owned(), Value::Bool(false)),
                        ("payload".to_owned(), payload),
                    ]),
                );
                drop(tx.send(Ok(stream_id)));
            }
            Some(next_peer) => {
                let Some(&cid) = self.peer_to_conn.get(&next_peer) else {
                    drop(tx.send(Err("no_route".to_owned())));
                    return;
                };
                let Some(conv_id) = self
                    .conns
                    .get_mut(&cid)
                    .map(|c| c.alloc_conv(self.my_id, next_peer))
                else {
                    drop(tx.send(Err("no_route".to_owned())));
                    return;
                };
                self.outbound_streams.insert(
                    (cid, conv_id),
                    OutboundStream {
                        stream_id,
                        send_seq: 0,
                        unacked_bytes: 0,
                        send_finished: false,
                    },
                );
                self.stream_to_target
                    .insert(stream_id, StreamTarget::Remote { cid, conv_id });
                if let Some(c) = self.conns.get_mut(&cid) {
                    c.active_outbound_streams.insert(conv_id);
                }
                let frame = RawFrame {
                    kind: FrameKind::Open,
                    flags: 0,
                    ttl: CALL_TTL,
                    hops: 1,
                    conv_id,
                    seq: 0,
                    deadline_ms: 0,
                    route,
                    payload: encode_value_vec(&payload),
                };
                self.send_frame_to_cid(cid, &frame);
                drop(tx.send(Ok(stream_id)));
            }
        }
    }

    pub(super) fn cmd_send(
        &mut self,
        stream_id: i64,
        payload: Value,
        tx: &mpsc::Sender<Result<(), String>>,
    ) {
        let Some(&target) = self.stream_to_target.get(&stream_id) else {
            drop(tx.send(Err(format!("unknown_stream: {stream_id}"))));
            return;
        };
        match target {
            StreamTarget::Local { in_id } => {
                let Some(ls) = self.local_loopback_streams.get_mut(&in_id) else {
                    self.stream_to_target.remove(&stream_id);
                    drop(tx.send(Err(format!("unknown_stream: {stream_id}"))));
                    return;
                };
                if ls.send_finished {
                    drop(tx.send(Err("send_closed".to_owned())));
                    return;
                }
                ls.send_seq = ls.send_seq.saturating_add(1);
                let seq = ls.send_seq;
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("inbound_send".to_owned())),
                        ("in_id".to_owned(), Value::Int(in_id)),
                        ("seq".to_owned(), Value::Int(i64::from(seq))),
                        ("hops".to_owned(), Value::Int(0)),
                        ("payload".to_owned(), payload),
                    ]),
                );
                drop(tx.send(Ok(())));
            }
            StreamTarget::Remote { cid, conv_id } => {
                let Some(st) = self.outbound_streams.get_mut(&(cid, conv_id)) else {
                    self.stream_to_target.remove(&stream_id);
                    drop(tx.send(Err(format!("unknown_stream: {stream_id}"))));
                    return;
                };
                if st.send_finished {
                    drop(tx.send(Err("send_closed".to_owned())));
                    return;
                }
                st.send_seq = st.send_seq.saturating_add(1);
                let seq = st.send_seq;
                let frame = RawFrame {
                    kind: FrameKind::Send,
                    flags: 0,
                    ttl: CALL_TTL,
                    hops: 1,
                    conv_id,
                    seq,
                    deadline_ms: 0,
                    route: String::new(),
                    payload: encode_value_vec(&payload),
                };
                self.send_frame_to_cid(cid, &frame);
                drop(tx.send(Ok(())));
            }
        }
    }

    pub(super) fn cmd_finish_send(
        &mut self,
        stream_id: i64,
        tx: &mpsc::Sender<Result<(), String>>,
    ) {
        let Some(&target) = self.stream_to_target.get(&stream_id) else {
            // Stream already completed or closed; half-close is an idempotent no-op.
            drop(tx.send(Ok(())));
            return;
        };
        match target {
            StreamTarget::Local { in_id } => {
                if let Some(ls) = self.local_loopback_streams.get_mut(&in_id) {
                    if ls.send_finished {
                        drop(tx.send(Ok(())));
                        return;
                    }
                    ls.send_finished = true;
                    push_node_event(
                        &self.events,
                        Value::Map(vec![
                            ("kind".to_owned(), Value::Str("inbound_done".to_owned())),
                            ("in_id".to_owned(), Value::Int(in_id)),
                        ]),
                    );
                }
                drop(tx.send(Ok(())));
            }
            StreamTarget::Remote { cid, conv_id } => {
                if let Some(st) = self.outbound_streams.get_mut(&(cid, conv_id)) {
                    if st.send_finished {
                        drop(tx.send(Ok(())));
                        return;
                    }
                    st.send_finished = true;
                    let frame = RawFrame {
                        kind: FrameKind::Done,
                        flags: 0,
                        ttl: CALL_TTL,
                        hops: 1,
                        conv_id,
                        seq: st.send_seq.saturating_add(1),
                        deadline_ms: 0,
                        route: String::new(),
                        payload: Vec::new(),
                    };
                    self.send_frame_to_cid(cid, &frame);
                }
                drop(tx.send(Ok(())));
            }
        }
    }

    pub(super) fn cmd_close(&mut self, stream_id: i64, tx: &mpsc::Sender<Result<(), String>>) {
        if let Some(target) = self.stream_to_target.remove(&stream_id) {
            match target {
                StreamTarget::Local { in_id } => {
                    if self.local_loopback_streams.remove(&in_id).is_some() {
                        push_node_event(
                            &self.events,
                            Value::Map(vec![
                                ("kind".to_owned(), Value::Str("inbound_cancel".to_owned())),
                                ("in_id".to_owned(), Value::Int(in_id)),
                            ]),
                        );
                    }
                }
                StreamTarget::Remote { cid, conv_id } => {
                    self.outbound_streams.remove(&(cid, conv_id));
                    if let Some(c) = self.conns.get_mut(&cid) {
                        c.active_outbound_streams.remove(&conv_id);
                    }
                    let frame = RawFrame {
                        kind: FrameKind::Cancel,
                        flags: 0,
                        ttl: CALL_TTL,
                        hops: 1,
                        conv_id,
                        seq: 0,
                        deadline_ms: 0,
                        route: String::new(),
                        payload: Vec::new(),
                    };
                    self.send_frame_to_cid(cid, &frame);
                }
            }
        }
        drop(tx.send(Ok(())));
    }

    pub(super) fn cmd_push_item(
        &mut self,
        in_id: i64,
        payload: Value,
        tx: &mpsc::Sender<Result<bool, String>>,
    ) {
        if let Some(ls) = self.local_loopback_streams.get_mut(&in_id) {
            ls.item_seq = ls.item_seq.saturating_add(1);
            let stream_id = ls.stream_id;
            let seq = ls.item_seq;
            push_node_event(
                &self.events,
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("item".to_owned())),
                    ("stream_id".to_owned(), Value::Int(stream_id)),
                    ("seq".to_owned(), Value::Int(i64::from(seq))),
                    ("hops".to_owned(), Value::Int(0)),
                    ("data".to_owned(), payload),
                ]),
            );
            drop(tx.send(Ok(true)));
            return;
        }
        let Some(req) = self.inbound_reqs.get_mut(&in_id) else {
            drop(tx.send(Err(format!("unknown_inbound: {in_id}"))));
            return;
        };
        let cid = req.cid;
        let conv_id = req.conv_id;
        let hops = req.hops;
        let encoded = encode_value_vec(&payload);
        let payload_len = u32::try_from(encoded.len()).unwrap_or(u32::MAX);
        let Some(conn) = self.conns.get(&cid) else {
            self.inbound_reqs.remove(&in_id);
            drop(tx.send(Err("peer_disconnected".to_owned())));
            return;
        };
        if conn.raw.closing {
            drop(tx.send(Err("peer_disconnected".to_owned())));
            return;
        }
        // Allow oversized single items (> window) forward progress once outstanding unacked
        // credit is below the receiver's `WindowUpdate` threshold and the link is idle.
        let oversized_ready = payload_len > INITIAL_STREAM_WINDOW
            && req.peer_credit > INITIAL_STREAM_WINDOW.saturating_sub(WINDOW_UPDATE_THRESHOLD)
            && conn.raw.pending_bytes() == 0;
        let has_credit = req.peer_credit >= payload_len || oversized_ready;
        if !conn.raw.can_accept_stream_chunk() || !has_credit {
            drop(tx.send(Ok(false)));
            return;
        }
        req.seq = req.seq.saturating_add(1);
        req.peer_credit = req.peer_credit.saturating_sub(payload_len);
        let seq = req.seq;
        let frame = RawFrame {
            kind: FrameKind::Item,
            flags: 0,
            ttl: CALL_TTL,
            hops,
            conv_id,
            seq,
            deadline_ms: 0,
            route: String::new(),
            payload: encoded,
        };
        self.send_frame_to_cid(cid, &frame);
        drop(tx.send(Ok(true)));
    }

    pub(super) fn cmd_finish(&mut self, in_id: i64, tx: &mpsc::Sender<Result<(), String>>) {
        if let Some(ls) = self.local_loopback_streams.remove(&in_id) {
            self.stream_to_target.remove(&ls.stream_id);
            push_node_event(
                &self.events,
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("done".to_owned())),
                    ("stream_id".to_owned(), Value::Int(ls.stream_id)),
                    ("hops".to_owned(), Value::Int(0)),
                ]),
            );
            drop(tx.send(Ok(())));
            return;
        }
        let Some(req) = self.inbound_reqs.remove(&in_id) else {
            drop(tx.send(Err(format!("unknown_inbound: {in_id}"))));
            return;
        };
        if let Some(c) = self.conns.get_mut(&req.cid) {
            c.active_inbound.remove(&req.conv_id);
        }
        let frame = RawFrame {
            kind: FrameKind::Done,
            flags: 0,
            ttl: CALL_TTL,
            hops: req.hops,
            conv_id: req.conv_id,
            seq: req.seq.saturating_add(1),
            deadline_ms: 0,
            route: String::new(),
            payload: Vec::new(),
        };
        self.send_frame_to_cid(req.cid, &frame);
        drop(tx.send(Ok(())));
    }

    pub(super) fn cmd_grant_credit(&mut self, grants: Vec<(i64, u32)>) {
        for (stream_id, consumed) in grants {
            let Some(&StreamTarget::Remote { cid, conv_id }) =
                self.stream_to_target.get(&stream_id)
            else {
                continue;
            };
            let Some(st) = self.outbound_streams.get_mut(&(cid, conv_id)) else {
                continue;
            };
            st.unacked_bytes = st.unacked_bytes.saturating_add(consumed);
            if st.unacked_bytes >= WINDOW_UPDATE_THRESHOLD {
                let grant = st.unacked_bytes;
                st.unacked_bytes = 0;
                let frame = RawFrame {
                    kind: FrameKind::WindowUpdate,
                    flags: 0,
                    ttl: CALL_TTL,
                    hops: 1,
                    conv_id,
                    seq: 0,
                    deadline_ms: 0,
                    route: String::new(),
                    payload: encode_window_update(grant),
                };
                self.send_frame_to_cid(cid, &frame);
            }
        }
    }

    pub(super) fn handle_outbound_stream_packet(
        &mut self,
        cid: u64,
        conv_id: u32,
        packet: &WirePacket,
    ) {
        let hops = i64::from(packet.hops());
        match packet.kind() {
            FrameKind::Item => {
                let Some(stream_id) = self
                    .outbound_streams
                    .get(&(cid, conv_id))
                    .map(|s| s.stream_id)
                else {
                    return;
                };
                let payload_len = u32::try_from(packet.payload().len()).unwrap_or(u32::MAX);
                let val = decode_value(packet.payload()).unwrap_or(Value::Nil);
                let end_stream = (packet.flags() & FLAG_END_STREAM) != 0;
                if end_stream {
                    self.outbound_streams.remove(&(cid, conv_id));
                    self.stream_to_target.remove(&stream_id);
                    if let Some(c) = self.conns.get_mut(&cid) {
                        c.active_outbound_streams.remove(&conv_id);
                    }
                }
                push_node_event_with_credit(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("item".to_owned())),
                        ("stream_id".to_owned(), Value::Int(stream_id)),
                        ("seq".to_owned(), Value::Int(i64::from(packet.seq()))),
                        ("hops".to_owned(), Value::Int(hops)),
                        ("data".to_owned(), val),
                    ]),
                    if end_stream {
                        None
                    } else {
                        Some((stream_id, payload_len))
                    },
                );
                if end_stream {
                    push_node_event(
                        &self.events,
                        Value::Map(vec![
                            ("kind".to_owned(), Value::Str("done".to_owned())),
                            ("stream_id".to_owned(), Value::Int(stream_id)),
                            ("hops".to_owned(), Value::Int(hops)),
                        ]),
                    );
                }
            }
            FrameKind::Done => {
                if let Some(st) = self.outbound_streams.remove(&(cid, conv_id)) {
                    self.stream_to_target.remove(&st.stream_id);
                    if let Some(c) = self.conns.get_mut(&cid) {
                        c.active_outbound_streams.remove(&conv_id);
                    }
                    push_node_event(
                        &self.events,
                        Value::Map(vec![
                            ("kind".to_owned(), Value::Str("done".to_owned())),
                            ("stream_id".to_owned(), Value::Int(st.stream_id)),
                            ("hops".to_owned(), Value::Int(hops)),
                        ]),
                    );
                }
            }
            FrameKind::Error => {
                if let Some(st) = self.outbound_streams.remove(&(cid, conv_id)) {
                    self.stream_to_target.remove(&st.stream_id);
                    if let Some(c) = self.conns.get_mut(&cid) {
                        c.active_outbound_streams.remove(&conv_id);
                    }
                    let msg = decode_value(packet.payload())
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_else(|| "remote_error".to_owned());
                    push_node_event(
                        &self.events,
                        Value::Map(vec![
                            ("kind".to_owned(), Value::Str("error".to_owned())),
                            ("stream_id".to_owned(), Value::Int(st.stream_id)),
                            ("hops".to_owned(), Value::Int(hops)),
                            ("error".to_owned(), Value::Str(msg)),
                        ]),
                    );
                }
            }
            _ => {}
        }
    }

    pub(super) fn handle_inbound_conv_packet(
        &mut self,
        cid: u64,
        conv_id: u32,
        packet: &WirePacket,
    ) {
        let Some(in_id) = self
            .conns
            .get(&cid)
            .and_then(|c| c.active_inbound.get(&conv_id).copied())
        else {
            return;
        };
        match packet.kind() {
            FrameKind::Send => {
                let payload = decode_value(packet.payload()).unwrap_or(Value::Nil);
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("inbound_send".to_owned())),
                        ("in_id".to_owned(), Value::Int(in_id)),
                        ("seq".to_owned(), Value::Int(i64::from(packet.seq()))),
                        ("hops".to_owned(), Value::Int(i64::from(packet.hops()))),
                        ("payload".to_owned(), payload),
                    ]),
                );
            }
            FrameKind::Done => {
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("inbound_done".to_owned())),
                        ("in_id".to_owned(), Value::Int(in_id)),
                    ]),
                );
            }
            FrameKind::Cancel => {
                if let Some(c) = self.conns.get_mut(&cid) {
                    c.active_inbound.remove(&conv_id);
                }
                self.inbound_reqs.remove(&in_id);
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("inbound_cancel".to_owned())),
                        ("in_id".to_owned(), Value::Int(in_id)),
                    ]),
                );
            }
            FrameKind::WindowUpdate => {
                if let Some(grant) = decode_window_update(packet.payload())
                    && let Some(req) = self.inbound_reqs.get_mut(&in_id)
                {
                    req.peer_credit = req
                        .peer_credit
                        .saturating_add(grant)
                        .min(INITIAL_STREAM_WINDOW);
                }
            }
            _ => {}
        }
    }
}
