//! Zero-copy multi-hop conversation splicing and inbound `FCH1` packet dispatch
//! for `NodeState`. Transit hops mutate only `conv_id`, `ttl`, and `hops` in-place
//! on the owned [`WirePacket`] buffer without copying or decoding payload bytes.

use super::names::delivery::{
    DeliveryError, is_reserved_internal_delivery_route, parse_internal_delivery_route,
    unwrap_named_open,
};
use super::node::{NodeState, PeerAdmission};
use super::types::{
    ConnProvenance, INITIAL_STREAM_WINDOW, InboundReq, NodeConnRole, SplicePeer, WirePacket,
    push_node_event,
};
use faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, RawFrame, Value, decode_value};

struct ParsedMeshHello {
    peer_id: u16,
    lsa_endpoints: bool,
    lsa_names: bool,
}

fn decode_mesh_hello(packet: &WirePacket, local_id: u16) -> Option<ParsedMeshHello> {
    if packet.kind() != FrameKind::Hello {
        return None;
    }
    let Ok(val @ Value::Map(_)) = decode_value(packet.payload()) else {
        return None;
    };
    if val.get_str("kind") != Some("mesh") {
        return None;
    }
    let peer_id = val
        .get_i64("node_id")
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&pid| pid != local_id)?;
    let lsa_endpoints = val.get_i64("lsa_endpoints") == Some(1);
    let lsa_names = lsa_endpoints && val.get_i64("lsa_names") == Some(1);
    Some(ParsedMeshHello {
        peer_id,
        lsa_endpoints,
        lsa_names,
    })
}

impl NodeState {
    pub(super) fn handle_packet(&mut self, cid: u64, packet: WirePacket) {
        let Some(role) = self.conns.get(&cid).map(|c| c.role.clone()) else {
            return;
        };

        match role {
            NodeConnRole::PendingAccept => self.handle_pending_accept(cid, &packet),
            NodeConnRole::ConnectingMesh { .. } => {}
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
                    | FrameKind::Cancel
                    | FrameKind::WindowUpdate => self.handle_mesh_conv_packet(cid, packet),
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
                    FrameKind::Hello | FrameKind::Pong => {}
                }
            }
        }
    }

    fn handle_pending_accept(&mut self, cid: u64, packet: &WirePacket) {
        let Some(hello) = decode_mesh_hello(packet, self.my_id) else {
            self.drop_conn(cid);
            return;
        };
        let peer_id = hello.peer_id;
        let Some(provenance) = self.conns.get(&cid).map(|c| c.provenance) else {
            return;
        };
        if matches!(provenance, ConnProvenance::SshDial { .. })
            || !self.is_hello_authorized(peer_id, provenance)
        {
            self.drop_conn(cid);
            return;
        }
        if provenance == ConnProvenance::Ordinary
            && self.peer_admission == PeerAdmission::DesiredOnly
            && !self.desired_peers.contains_key(&peer_id)
        {
            self.drop_conn(cid);
            return;
        }
        // RFC 4271 §6.8 collision resolution when both peers dialed simultaneously:
        // the lower `node_id` keeps its outbound dial; the higher `node_id` keeps inbound.
        if self.pending_dials.contains(&peer_id) {
            if self.my_id < peer_id {
                self.drop_conn(cid);
                return;
            }
            self.drop_pending_dial_conn(peer_id);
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
            c.lsa_endpoints = hello.lsa_endpoints;
            c.lsa_names = hello.lsa_names;
            c.init_parity(self.my_id, peer_id);
        }
        self.peer_to_conn.insert(peer_id, cid);
        if matches!(provenance, ConnProvenance::SshIngress { .. })
            && self.ssh_lifecycle.on_ingress_established(cid)
        {
            self.sync_ssh_lifecycle_timer();
        }
        self.sync_retry_timer(std::time::Instant::now());
        self.send_hello_mesh(cid);
        self.on_mesh_link_up(cid);
    }

    fn handle_mesh_handshake_reply(&mut self, cid: u64, peer_id: u16, packet: &WirePacket) {
        let Some(hello) = decode_mesh_hello(packet, self.my_id) else {
            self.drop_conn(cid);
            return;
        };
        if hello.peer_id != peer_id {
            self.drop_conn(cid);
            return;
        }
        let Some(provenance) = self.conns.get(&cid).map(|c| c.provenance) else {
            return;
        };
        if matches!(provenance, ConnProvenance::SshIngress { .. })
            || !self.is_hello_authorized(peer_id, provenance)
        {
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
            c.lsa_endpoints = hello.lsa_endpoints;
            c.lsa_names = hello.lsa_names;
        }
        self.peer_to_conn.insert(peer_id, cid);
        let now = std::time::Instant::now();
        if let ConnProvenance::SshDial {
            peer_id: prov_peer,
            generation,
            attempt_id,
        } = provenance
            && self
                .ssh_lifecycle
                .on_dial_established(prov_peer, generation, attempt_id, cid, now)
        {
            self.sync_ssh_lifecycle_timer();
        }
        self.sync_retry_timer(now);
        self.on_mesh_link_up(cid);
    }

    fn check_inbound_limits(
        &self,
        in_cid: u64,
        flags: u8,
        payload_len: usize,
    ) -> Option<&'static str> {
        let limits = self.inbound_limits?;
        if (flags & FLAG_END_STREAM) == 0 || payload_len > limits.payload_bytes {
            return Some("hosted_payload_or_stream_refused");
        }
        let (global, peer) = {
            let events = self
                .events
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut global = self.inbound_reqs.len();
            let mut peer = self
                .inbound_reqs
                .values()
                .filter(|req| req.cid == in_cid)
                .count();
            for queued in events.iter_items() {
                if queued.value.get_str("kind") != Some("request")
                    || queued.value.get_i64("hosted_connection").is_none()
                {
                    continue;
                }
                let id = queued.value.get_i64("in_id");
                if id.is_some_and(|id| self.inbound_reqs.contains_key(&id)) {
                    continue;
                }
                global += 1;
                if queued.value.get_i64("hosted_connection") == i64::try_from(in_cid).ok() {
                    peer += 1;
                }
            }
            (global, peer)
        };
        if global >= limits.global || peer >= limits.per_connection {
            return Some("hosted_inbound_limit");
        }
        None
    }

    fn enqueue_inbound_open(
        &mut self,
        in_cid: u64,
        in_conv: u32,
        hops: u8,
        single_reply: bool,
        route: String,
        payload: Value,
    ) {
        let req_in_id = self.next_in_id;
        self.next_in_id = self.next_in_id.saturating_add(1);
        self.stats.local_served = self.stats.local_served.saturating_add(1);
        self.inbound_reqs.insert(
            req_in_id,
            InboundReq {
                cid: in_cid,
                conv_id: in_conv,
                hops,
                seq: 0,
                peer_credit: INITIAL_STREAM_WINDOW,
            },
        );
        if let Some(conn) = self.conns.get_mut(&in_cid) {
            conn.active_inbound.insert(in_conv, req_in_id);
        }
        let mut event = vec![
            ("kind".to_owned(), Value::Str("request".to_owned())),
            ("in_id".to_owned(), Value::Int(req_in_id)),
            ("route".to_owned(), Value::Str(route)),
            ("hops".to_owned(), Value::Int(i64::from(hops))),
            ("single_reply".to_owned(), Value::Bool(single_reply)),
            ("payload".to_owned(), payload),
        ];
        if self.inbound_limits.is_some() {
            event.push((
                "hosted_connection".to_owned(),
                Value::Int(i64::try_from(in_cid).unwrap_or(i64::MAX)),
            ));
        }
        push_node_event(&self.events, Value::Map(event));
    }

    fn handle_local_named_open(
        &mut self,
        in_cid: u64,
        in_conv: u32,
        hops: u8,
        dest_inc: u64,
        packet: &WirePacket,
    ) {
        if !self.names.is_enabled() {
            self.send_error_frame(
                in_cid,
                in_conv,
                hops,
                DeliveryError::NamingDisabled.as_error_str(),
            );
            return;
        }
        if dest_inc != self.my_incarnation {
            self.send_error_frame(
                in_cid,
                in_conv,
                hops,
                DeliveryError::StaleIncarnation.as_error_str(),
            );
            return;
        }
        if let Some(reason) =
            self.check_inbound_limits(in_cid, packet.flags(), packet.payload().len())
        {
            self.send_error_frame(in_cid, in_conv, hops, reason);
            return;
        }
        let Ok(outer_val) = decode_value(packet.payload()) else {
            self.send_error_frame(
                in_cid,
                in_conv,
                hops,
                DeliveryError::Malformed.as_error_str(),
            );
            return;
        };
        let (inner_route, inner_payload) =
            match unwrap_named_open(&outer_val, self.my_id, self.my_incarnation) {
                Ok(parts) => parts,
                Err(err) => {
                    self.send_error_frame(in_cid, in_conv, hops, err.as_error_str());
                    return;
                }
            };
        if !self.local_routes.contains_key(&inner_route) {
            self.send_error_frame(
                in_cid,
                in_conv,
                hops,
                DeliveryError::MissingLocalOperation.as_error_str(),
            );
            return;
        }
        let single_reply = (packet.flags() & FLAG_END_STREAM) != 0;
        self.enqueue_inbound_open(
            in_cid,
            in_conv,
            hops,
            single_reply,
            inner_route,
            inner_payload,
        );
    }

    fn handle_mesh_open(&mut self, in_cid: u64, mut packet: WirePacket) {
        let in_conv = packet.conv_id();
        let hops = packet.hops();
        let route = packet.route();

        // 0. Internal single-destination delivery route check (before local_routes or transit).
        if is_reserved_internal_delivery_route(route) {
            let Some((dest_id, dest_inc)) = parse_internal_delivery_route(route) else {
                self.send_error_frame(
                    in_cid,
                    in_conv,
                    hops,
                    DeliveryError::Malformed.as_error_str(),
                );
                return;
            };
            if dest_id == self.my_id {
                self.handle_local_named_open(in_cid, in_conv, hops, dest_inc, &packet);
                return;
            }
            // dest_id != self.my_id: transit hop; proceed straight to zero-copy splice.
        } else if self.local_routes.contains_key(route) {
            // 1. Local route delivery.
            if let Some(reason) =
                self.check_inbound_limits(in_cid, packet.flags(), packet.payload().len())
            {
                self.send_error_frame(in_cid, in_conv, hops, reason);
                return;
            }
            let Ok(payload) = decode_value(packet.payload()) else {
                self.send_error_frame(in_cid, in_conv, hops, "bad_payload");
                return;
            };
            let single_reply = (packet.flags() & FLAG_END_STREAM) != 0;
            let route_owned = route.to_owned();
            self.enqueue_inbound_open(in_cid, in_conv, hops, single_reply, route_owned, payload);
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
                is_initiator: true,
            },
        );
        self.splices.insert(
            (out_cid, out_conv),
            SplicePeer {
                peer_cid: in_cid,
                peer_conv: in_conv,
                is_initiator: false,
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
        //    `Done` from the initiator half-closes only the send side; keep the splice alive
        //    until the responder emits terminal `Done`, `Item(END_STREAM)`, `Error`, or either
        //    side emits `Error`/`Cancel`.
        if let Some(&sp) = self.splices.get(&(cid, conv_id)) {
            let terminal = faber_channel_wire::routing::splice_terminal(
                packet.kind(),
                packet.flags(),
                sp.is_initiator,
            );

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

        // 2. Reply to our single-turn outbound call.
        if self.outbound_calls.contains_key(&(cid, conv_id)) {
            self.handle_outbound_reply(cid, conv_id, &packet);
            return;
        }

        // 3. Streaming item/done/error for an open outbound client stream.
        if self.outbound_streams.contains_key(&(cid, conv_id)) {
            self.handle_outbound_stream_packet(cid, conv_id, &packet);
            return;
        }

        // 4. Send/Done/Cancel/WindowUpdate for an inbound local conversation.
        self.handle_inbound_conv_packet(cid, conv_id, &packet);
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
                        self.deliver_outbound_ok(call.sink, packet.hops(), val);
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
                    self.deliver_outbound_ok(call.sink, hops, call.item.unwrap_or(Value::Nil));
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
                    self.deliver_outbound_err(call.sink, packet.hops(), &msg);
                }
            }
            _ => {}
        }
    }
}
