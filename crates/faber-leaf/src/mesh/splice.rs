//! Zero-copy multi-hop conversation splicing and inbound `FCH1` packet dispatch
//! for `NodeState`. Transit hops mutate only `conv_id`, `ttl`, and `hops` in-place
//! on the owned [`WirePacket`] buffer without copying or decoding payload bytes.

use super::node::NodeState;
use super::types::{InboundReq, NodeConnRole, SplicePeer, WirePacket, push_node_event};
use faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, RawFrame, Value, decode_value};

impl NodeState {
    pub(super) fn handle_packet(&mut self, cid: u64, packet: WirePacket) {
        let Some(role) = self.conns.get(&cid).map(|c| c.role.clone()) else {
            return;
        };

        match role {
            NodeConnRole::PendingAccept => self.handle_pending_accept(cid, &packet),
            NodeConnRole::ConnectingMesh { .. } => {}
            NodeConnRole::Admin => {
                if packet.kind() == FrameKind::Open {
                    self.handle_admin_open(cid, &packet);
                }
            }
            NodeConnRole::Mesh {
                peer_id,
                handshake_done,
            } => {
                if !handshake_done {
                    self.handle_mesh_handshake_reply(cid, peer_id, &packet);
                    return;
                }
                match packet.kind() {
                    FrameKind::Dbd => self.handle_dbd_summary(cid, packet.payload()),
                    FrameKind::Lsa => self.handle_lsa(peer_id, packet.payload()),
                    FrameKind::Open => self.handle_mesh_open(cid, packet),
                    FrameKind::Send
                    | FrameKind::Item
                    | FrameKind::Done
                    | FrameKind::Error
                    | FrameKind::Cancel => self.handle_mesh_conv_packet(cid, packet),
                    FrameKind::Ping => {
                        let pong = RawFrame {
                            kind: FrameKind::Pong,
                            flags: 0,
                            ttl: 1,
                            hops: 0,
                            conv_id: 0,
                            seq: packet.seq(),
                            deadline_ms: 0,
                            route: String::new(),
                            payload: Vec::new(),
                        };
                        self.send_frame_to_cid(cid, &pong);
                    }
                    FrameKind::Hello | FrameKind::Pong | FrameKind::WindowUpdate => {}
                }
            }
        }
    }

    fn handle_pending_accept(&mut self, cid: u64, packet: &WirePacket) {
        if packet.kind() != FrameKind::Hello {
            self.drop_conn(cid);
            return;
        }
        let val = decode_value(packet.payload()).unwrap_or(Value::Nil);
        match val.get_str("kind") {
            Some("admin") => {
                if let Some(c) = self.conns.get_mut(&cid) {
                    c.role = NodeConnRole::Admin;
                }
                self.send_hello_admin_ack(cid);
            }
            Some("mesh") => {
                let Some(peer_id) = val
                    .get_i64("node_id")
                    .and_then(|v| u16::try_from(v).ok())
                    .filter(|&pid| pid != self.my_id)
                else {
                    self.drop_conn(cid);
                    return;
                };
                if !self.desired_peers.contains_key(&peer_id) {
                    self.drop_conn(cid);
                    return;
                }
                if let Some(old_cid) = self.peer_to_conn.get(&peer_id).copied()
                    && old_cid != cid
                {
                    self.drop_conn(old_cid);
                }
                if let Some(c) = self.conns.get_mut(&cid) {
                    c.role = NodeConnRole::Mesh {
                        peer_id,
                        handshake_done: true,
                    };
                    c.init_parity(self.my_id, peer_id);
                }
                self.peer_to_conn.insert(peer_id, cid);
                self.send_hello_mesh(cid);
                self.on_mesh_link_up(cid);
            }
            _ => self.drop_conn(cid),
        }
    }

    fn handle_mesh_handshake_reply(&mut self, cid: u64, peer_id: u16, packet: &WirePacket) {
        if packet.kind() != FrameKind::Hello {
            self.drop_conn(cid);
            return;
        }
        self.pending_dials.remove(&peer_id);
        if let Some(old_cid) = self.peer_to_conn.get(&peer_id).copied()
            && old_cid != cid
        {
            self.drop_conn(old_cid);
        }
        if let Some(c) = self.conns.get_mut(&cid) {
            c.role = NodeConnRole::Mesh {
                peer_id,
                handshake_done: true,
            };
        }
        self.peer_to_conn.insert(peer_id, cid);
        self.on_mesh_link_up(cid);
    }

    fn handle_mesh_open(&mut self, in_cid: u64, mut packet: WirePacket) {
        let in_conv = packet.conv_id();
        let hops = packet.hops();
        let route = packet.route();

        // 1. Local route delivery.
        if self.local_routes.contains_key(route) {
            let Ok(payload) = decode_value(packet.payload()) else {
                self.send_error_frame(in_cid, in_conv, hops, "bad_payload");
                return;
            };
            let route_owned = route.to_owned();
            let req_in_id = self.next_in_id;
            self.next_in_id = self.next_in_id.saturating_add(1);
            self.stats.local_served = self.stats.local_served.saturating_add(1);
            self.inbound_reqs.insert(
                req_in_id,
                InboundReq {
                    cid: in_cid,
                    conv_id: in_conv,
                    hops,
                },
            );
            if let Some(conn) = self.conns.get_mut(&in_cid) {
                conn.active_inbound.insert(in_conv, req_in_id);
            }
            push_node_event(
                &self.events,
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("request".to_owned())),
                    ("in_id".to_owned(), Value::Int(req_in_id)),
                    ("route".to_owned(), Value::Str(route_owned)),
                    ("hops".to_owned(), Value::Int(i64::from(hops))),
                    ("payload".to_owned(), payload),
                ]),
            );
            return;
        }

        // 2. Zero-copy multi-hop transit splice: mutate only 28-byte header in-place.
        let ttl = packet.ttl();
        if ttl == 0 {
            self.stats.ttl_exceeded = self.stats.ttl_exceeded.saturating_add(1);
            self.send_error_frame(in_cid, in_conv, hops, "ttl_exceeded");
            return;
        }
        if !self.best_routes.contains_key(route) && self.ls_dirty {
            self.flush_ls_updates(true);
        }
        let Some(next_peer) = self
            .best_routes
            .get(packet.route())
            .and_then(|b| b.next_hop)
        else {
            self.send_error_frame(in_cid, in_conv, hops, "no_route");
            return;
        };
        let Some(&out_cid) = self.peer_to_conn.get(&next_peer) else {
            self.send_error_frame(in_cid, in_conv, hops, "no_route");
            return;
        };
        if out_cid == in_cid {
            // U-turn guard: never bounce back out the incoming link during transient convergence.
            self.send_error_frame(in_cid, in_conv, hops, "no_route");
            return;
        }
        let Some(out_conv) = self
            .conns
            .get_mut(&out_cid)
            .map(|c| c.alloc_conv(self.my_id, next_peer))
        else {
            self.send_error_frame(in_cid, in_conv, hops, "no_route");
            return;
        };

        self.splices.insert(
            (in_cid, in_conv),
            SplicePeer {
                peer_cid: out_cid,
                peer_conv: out_conv,
            },
        );
        self.splices.insert(
            (out_cid, out_conv),
            SplicePeer {
                peer_cid: in_cid,
                peer_conv: in_conv,
            },
        );
        if let Some(c) = self.conns.get_mut(&in_cid) {
            c.active_splices.insert(in_conv);
        }
        if let Some(c) = self.conns.get_mut(&out_cid) {
            c.active_splices.insert(out_conv);
        }

        packet.set_conv_id(out_conv);
        packet.set_ttl(ttl - 1);
        packet.set_hops(hops.saturating_add(1));
        self.stats.transit_forwarded = self.stats.transit_forwarded.saturating_add(1);
        self.send_packet_to_cid(out_cid, packet.into_bytes());
    }

    fn handle_mesh_conv_packet(&mut self, cid: u64, mut packet: WirePacket) {
        let conv_id = packet.conv_id();
        // 1. Transit zero-copy splice: mutate only `conv_id` in-place and hand off owned bytes.
        if let Some(&sp) = self.splices.get(&(cid, conv_id)) {
            let terminal = matches!(
                packet.kind(),
                FrameKind::Done | FrameKind::Error | FrameKind::Cancel
            ) || (packet.kind() == FrameKind::Item
                && (packet.flags() & FLAG_END_STREAM) != 0);

            if terminal {
                self.splices.remove(&(cid, conv_id));
                self.splices.remove(&(sp.peer_cid, sp.peer_conv));
                if let Some(c) = self.conns.get_mut(&cid) {
                    c.active_splices.remove(&conv_id);
                }
                if let Some(c) = self.conns.get_mut(&sp.peer_cid) {
                    c.active_splices.remove(&sp.peer_conv);
                }
            }
            packet.set_conv_id(sp.peer_conv);
            self.stats.transit_forwarded = self.stats.transit_forwarded.saturating_add(1);
            self.send_packet_to_cid(sp.peer_cid, packet.into_bytes());
            return;
        }

        // 2. Reply to our outbound call.
        if self.outbound_calls.contains_key(&(cid, conv_id)) {
            self.handle_outbound_reply(cid, conv_id, &packet);
            return;
        }

        // 3. Cancel for an inbound local request.
        if packet.kind() == FrameKind::Cancel
            && let Some(in_id) = self
                .conns
                .get_mut(&cid)
                .and_then(|c| c.active_inbound.remove(&conv_id))
        {
            self.inbound_reqs.remove(&in_id);
        }
    }

    fn handle_outbound_reply(&mut self, cid: u64, conv_id: u32, packet: &WirePacket) {
        match packet.kind() {
            FrameKind::Item => {
                let val = decode_value(packet.payload()).unwrap_or(Value::Nil);
                if (packet.flags() & FLAG_END_STREAM) != 0 {
                    if let Some(call) = self.outbound_calls.remove(&(cid, conv_id)) {
                        if let Some(c) = self.conns.get_mut(&cid) {
                            c.active_outbound.remove(&conv_id);
                        }
                        push_node_event(
                            &self.events,
                            Value::Map(vec![
                                ("kind".to_owned(), Value::Str("reply".to_owned())),
                                ("req_id".to_owned(), Value::Int(call.req_id)),
                                ("ok".to_owned(), Value::Bool(true)),
                                ("hops".to_owned(), Value::Int(i64::from(packet.hops()))),
                                ("data".to_owned(), val),
                            ]),
                        );
                    }
                } else if let Some(call) = self.outbound_calls.get_mut(&(cid, conv_id)) {
                    call.item = Some(val);
                    call.hops = packet.hops();
                }
            }
            FrameKind::Done => {
                if let Some(call) = self.outbound_calls.remove(&(cid, conv_id)) {
                    if let Some(c) = self.conns.get_mut(&cid) {
                        c.active_outbound.remove(&conv_id);
                    }
                    let hops = if call.hops > 0 {
                        call.hops
                    } else {
                        packet.hops()
                    };
                    push_node_event(
                        &self.events,
                        Value::Map(vec![
                            ("kind".to_owned(), Value::Str("reply".to_owned())),
                            ("req_id".to_owned(), Value::Int(call.req_id)),
                            ("ok".to_owned(), Value::Bool(true)),
                            ("hops".to_owned(), Value::Int(i64::from(hops))),
                            ("data".to_owned(), call.item.unwrap_or(Value::Nil)),
                        ]),
                    );
                }
            }
            FrameKind::Error => {
                if let Some(call) = self.outbound_calls.remove(&(cid, conv_id)) {
                    if let Some(c) = self.conns.get_mut(&cid) {
                        c.active_outbound.remove(&conv_id);
                    }
                    let msg = decode_value(packet.payload())
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_else(|| "remote_error".to_owned());
                    push_node_event(
                        &self.events,
                        Value::Map(vec![
                            ("kind".to_owned(), Value::Str("reply".to_owned())),
                            ("req_id".to_owned(), Value::Int(call.req_id)),
                            ("ok".to_owned(), Value::Bool(false)),
                            ("hops".to_owned(), Value::Int(i64::from(packet.hops()))),
                            ("error".to_owned(), Value::Str(msg)),
                        ]),
                    );
                }
            }
            _ => {}
        }
    }
}
