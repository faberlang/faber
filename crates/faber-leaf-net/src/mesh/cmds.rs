//! Local node command handling (`AddLink`, `DropLink`, `CallAsync`, `CallSync`,
//! `Reply`, `ReplyError`, `Routes`, `Stats`, `Stop`) for `NodeState`.

use super::names::auth::NameTrustConfig;
use super::names::publish::NamePublishError;
use super::node::{NodeState, current_wall_ms};
use super::types::{
    BestRoute, CALL_TTL, DesiredPeer, NodeCmd, OutboundCall, OutboundReplySink, push_node_event,
    push_shutdown_and_close_events,
};
use faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, RawFrame, Value, encode_value_vec};
use faber_channel_wire::routing::fnv1a_64;

impl NodeState {
    pub(super) fn handle_cmd(&mut self, cmd: NodeCmd) {
        match cmd {
            NodeCmd::AddLink {
                peer_id,
                target,
                tls,
                headers,
                tx,
            } => {
                if peer_id != self.my_id {
                    let dial = self.should_dial(peer_id, &target);
                    self.desired_peers.insert(
                        peer_id,
                        DesiredPeer {
                            target,
                            tls,
                            headers,
                        },
                    );
                    if dial {
                        self.dial_peer(peer_id);
                    }
                    self.sync_retry_timer(std::time::Instant::now());
                }
                drop(tx.send(Ok(true)));
            }
            NodeCmd::DropLink { peer_id, tx } => {
                let existed = self.desired_peers.remove(&peer_id).is_some()
                    | self.pending_dials.contains(&peer_id);
                self.drop_pending_dial_conn(peer_id);
                let dropped = self.peer_to_conn.get(&peer_id).copied().is_some_and(|cid| {
                    self.drop_conn(cid);
                    true
                });
                self.sync_retry_timer(std::time::Instant::now());
                tx.send(existed || dropped).ok();
            }
            NodeCmd::AddRoute { route, tx } => {
                let sig = fnv1a_64(&route);
                let inserted = self.local_routes.insert(route.clone(), sig).is_none();
                if inserted {
                    if let Err(pos) = self.local_routes_sorted.binary_search(&route) {
                        self.local_routes_sorted.insert(pos, route.clone());
                    }
                    self.best_routes.insert(
                        route,
                        BestRoute {
                            next_hop: None,
                            origin: self.my_id,
                            sig_hash: sig,
                            hops: 0,
                            route_gen: self.route_gen,
                        },
                    );
                    self.mark_my_lsa_dirty();
                }
                tx.send(inserted).ok();
            }
            NodeCmd::RemoveRoute { route, tx } => {
                let removed = self.local_routes.remove(&route).is_some();
                if removed {
                    if let Ok(pos) = self.local_routes_sorted.binary_search(&route) {
                        self.local_routes_sorted.remove(pos);
                    }
                    self.mark_my_lsa_dirty();
                    // Recompute local best_routes immediately so loopback calls withdraw or
                    // switch to a remote anycast origin right away while preserving LSA
                    // coalescing via `my_lsa_dirty_since`.
                    self.recompute_ls_routes();
                }
                tx.send(removed).ok();
            }
            NodeCmd::CallAsync {
                req_id,
                route,
                payload,
            } => self.cmd_call(OutboundReplySink::Event { req_id }, route, payload),
            NodeCmd::CancelCall { req_id, tx } => {
                let cancelled = self.cancel_call(req_id);
                tx.send(cancelled).ok();
            }
            NodeCmd::CallSync { route, payload, tx } => {
                self.cmd_call(OutboundReplySink::Sync { tx }, route, payload);
            }
            NodeCmd::Open { route, payload, tx } => self.cmd_open(route, payload, &tx),
            NodeCmd::Send {
                stream_id,
                payload,
                tx,
            } => self.cmd_send(stream_id, payload, &tx),
            NodeCmd::FinishSend { stream_id, tx } => self.cmd_finish_send(stream_id, &tx),
            NodeCmd::Close { stream_id, tx } => self.cmd_close(stream_id, &tx),
            NodeCmd::Reply { in_id, payload, tx } => {
                drop(tx.send(self.cmd_reply(in_id, payload)));
            }
            NodeCmd::ReplyError { in_id, message, tx } => {
                drop(tx.send(self.cmd_reply_error(in_id, &message)));
            }
            NodeCmd::PushItem { in_id, payload, tx } => self.cmd_push_item(in_id, payload, &tx),
            NodeCmd::Finish { in_id, tx } => self.cmd_finish(in_id, &tx),
            NodeCmd::GrantCredit { grants } => self.cmd_grant_credit(grants),
            NodeCmd::SetEndpoints { endpoints, tx } => {
                let changed = self.local_endpoints != endpoints;
                if changed {
                    self.local_endpoints = endpoints;
                    self.mark_my_lsa_dirty();
                }
                tx.send(changed).ok();
            }
            NodeCmd::ConfigureNames { config, tx } => {
                drop(tx.send(self.configure_names_at(config, current_wall_ms())));
            }
            NodeCmd::SetNames {
                primary,
                aliases,
                tx,
            } => {
                let res = self.names.set(&primary, &aliases);
                if res.is_ok() {
                    self.mark_my_lsa_dirty();
                }
                tx.send(res).ok();
            }
            NodeCmd::ClearNames { tx } => {
                let res = self.names.clear();
                if matches!(res, Ok(true)) {
                    self.mark_my_lsa_dirty();
                    self.sync_name_renew_timer();
                }
                tx.send(res).ok();
            }
            NodeCmd::DisableNames { tx } => {
                let changed = self.names.disable();
                if changed {
                    self.mark_my_lsa_dirty();
                    self.sync_name_renew_timer();
                }
                tx.send(changed).ok();
            }
            NodeCmd::ResolveName { name, tx } => {
                drop(tx.send(self.resolve_name(&name)));
            }
            NodeCmd::Endpoints { tx } => {
                let val = self.build_endpoints_value();
                drop(tx.send(val));
            }
            NodeCmd::Routes { tx } => {
                let val = self.build_routes_value();
                drop(tx.send(val));
            }
            NodeCmd::Stats { tx } => {
                let val = self.build_stats_value();
                drop(tx.send(val));
            }
            NodeCmd::Stop { tx } => self.cmd_stop(&tx),
        }
    }

    pub(super) fn configure_names_at(
        &mut self,
        config: NameTrustConfig,
        now_wall_ms: u64,
    ) -> Result<(), NamePublishError> {
        let needs_lsa = self.names.configure(self.my_id, config)?;
        if needs_lsa {
            self.mark_my_lsa_dirty();
        }
        self.reconcile_names_at(now_wall_ms);
        self.sync_name_renew_timer();
        Ok(())
    }

    // A true result confirms only local removal and a cancellation request,
    // not that the remote application observed or honored cancellation.
    fn cancel_call(&mut self, req_id: i64) -> bool {
        let local = self.local_loopback.iter().find_map(|(&id, sink)| {
            matches!(sink, OutboundReplySink::Event { req_id: n } if *n == req_id).then_some(id)
        });
        if let Some(id) = local {
            self.local_loopback.remove(&id);
            let mut events = self
                .events
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            events.retain_items(|event| {
                !(event.value.get_str("kind") == Some("request")
                    && event.value.get_i64("in_id") == Some(id))
            });
            return true;
        }
        let key = self.outbound_calls.iter().find_map(|(&key, call)| {
            matches!(&call.sink, OutboundReplySink::Event { req_id: n } if *n == req_id)
                .then_some(key)
        });
        let Some((cid, conv_id)) = key else {
            return false;
        };
        self.outbound_calls.remove(&(cid, conv_id));
        if let Some(conn) = self.conns.get_mut(&cid) {
            conn.active_outbound.remove(&conv_id);
        }
        self.send_frame_to_cid(
            cid,
            &RawFrame {
                kind: FrameKind::Cancel,
                flags: 0,
                ttl: CALL_TTL,
                hops: 1,
                conv_id,
                seq: 0,
                deadline_ms: 0,
                route: String::new(),
                payload: Vec::new(),
            },
        );
        true
    }

    fn cmd_stop(&mut self, tx: &std::sync::mpsc::Sender<()>) {
        let cids: Vec<u64> = self.conns.keys().copied().collect();
        for cid in cids {
            self.drop_conn(cid);
        }
        let pending_local: Vec<OutboundReplySink> =
            self.local_loopback.drain().map(|(_, sink)| sink).collect();
        for sink in pending_local {
            self.deliver_outbound_err(sink, 0, "peer_disconnected");
        }
        let pending_streams: Vec<i64> = self
            .local_loopback_streams
            .drain()
            .map(|(_, ls)| ls.stream_id)
            .collect();
        for stream_id in pending_streams {
            self.stream_to_target.remove(&stream_id);
            push_node_event(
                &self.events,
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("error".to_owned())),
                    ("stream_id".to_owned(), Value::Int(stream_id)),
                    ("hops".to_owned(), Value::Int(0)),
                    (
                        "error".to_owned(),
                        Value::Str("peer_disconnected".to_owned()),
                    ),
                ]),
            );
        }
        self.names.disable();
        self.sync_name_renew_timer();
        push_shutdown_and_close_events(
            &self.events,
            Value::Map(vec![("kind".to_owned(), Value::Str("shutdown".to_owned()))]),
        );
        self.cleanup_listener();
        self.stopping = true;
        tx.send(()).ok();
    }

    pub(super) fn deliver_outbound_ok(
        &self,
        sink: OutboundReplySink,
        hops: u8,
        data: Value,
    ) -> bool {
        match sink {
            OutboundReplySink::Event { req_id } => {
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("reply".to_owned())),
                        ("req_id".to_owned(), Value::Int(req_id)),
                        ("ok".to_owned(), Value::Bool(true)),
                        ("hops".to_owned(), Value::Int(i64::from(hops))),
                        ("data".to_owned(), data),
                    ]),
                );
                true
            }
            OutboundReplySink::Sync { tx } => tx.send(Ok(data)).is_ok(),
        }
    }

    pub(super) fn deliver_outbound_err(
        &self,
        sink: OutboundReplySink,
        hops: u8,
        msg: &str,
    ) -> bool {
        match sink {
            OutboundReplySink::Event { req_id } => {
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("reply".to_owned())),
                        ("req_id".to_owned(), Value::Int(req_id)),
                        ("ok".to_owned(), Value::Bool(false)),
                        ("hops".to_owned(), Value::Int(i64::from(hops))),
                        ("error".to_owned(), Value::Str(msg.to_owned())),
                    ]),
                );
                true
            }
            OutboundReplySink::Sync { tx } => tx.send(Err(msg.to_owned())).is_ok(),
        }
    }

    fn cmd_call(&mut self, sink: OutboundReplySink, route: String, payload: Value) {
        if !self.best_routes.contains_key(&route) && self.ls_dirty {
            self.flush_ls_updates(true);
        } else {
            self.flush_ls_updates(false);
        }
        let Some(best) = self.best_routes.get(&route).cloned() else {
            self.deliver_outbound_err(sink, 0, "no_route");
            return;
        };
        match best.next_hop {
            None => {
                let in_id = self.next_in_id;
                self.next_in_id = self.next_in_id.saturating_add(1);
                self.stats.local_served = self.stats.local_served.saturating_add(1);
                self.local_loopback.insert(in_id, sink);
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("request".to_owned())),
                        ("in_id".to_owned(), Value::Int(in_id)),
                        ("route".to_owned(), Value::Str(route)),
                        ("hops".to_owned(), Value::Int(0)),
                        ("single_reply".to_owned(), Value::Bool(true)),
                        ("payload".to_owned(), payload),
                    ]),
                );
            }
            Some(next_peer) => {
                let Some(&cid) = self.peer_to_conn.get(&next_peer) else {
                    self.deliver_outbound_err(sink, 0, "no_route");
                    return;
                };
                let Some(conv_id) = self
                    .conns
                    .get_mut(&cid)
                    .map(|c| c.alloc_conv(self.my_id, next_peer))
                else {
                    self.deliver_outbound_err(sink, 0, "no_route");
                    return;
                };
                self.outbound_calls.insert(
                    (cid, conv_id),
                    OutboundCall {
                        sink,
                        item: None,
                        hops: 0,
                    },
                );
                if let Some(c) = self.conns.get_mut(&cid) {
                    c.active_outbound.insert(conv_id);
                }
                let frame = RawFrame {
                    kind: FrameKind::Open,
                    flags: FLAG_END_STREAM,
                    ttl: CALL_TTL,
                    hops: 1,
                    conv_id,
                    seq: 0,
                    deadline_ms: 0,
                    route,
                    payload: encode_value_vec(&payload),
                };
                self.send_frame_to_cid(cid, &frame);
            }
        }
    }

    // Ok(()) confirms only local acceptance into the reactor queue/outbound buffer,
    // not that the remote peer received the reply.
    fn cmd_reply(&mut self, in_id: i64, payload: Value) -> Result<(), String> {
        if let Some(sink) = self.local_loopback.remove(&in_id) {
            return if self.deliver_outbound_ok(sink, 0, payload) {
                Ok(())
            } else {
                Err("peer_disconnected".to_owned())
            };
        }
        if let Some(ls) = self.local_loopback_streams.remove(&in_id) {
            self.stream_to_target.remove(&ls.stream_id);
            push_node_event(
                &self.events,
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("item".to_owned())),
                    ("stream_id".to_owned(), Value::Int(ls.stream_id)),
                    (
                        "seq".to_owned(),
                        Value::Int(i64::from(ls.item_seq.saturating_add(1))),
                    ),
                    ("hops".to_owned(), Value::Int(0)),
                    ("data".to_owned(), payload),
                ]),
            );
            push_node_event(
                &self.events,
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("done".to_owned())),
                    ("stream_id".to_owned(), Value::Int(ls.stream_id)),
                    ("hops".to_owned(), Value::Int(0)),
                ]),
            );
            return Ok(());
        }
        let Some(req) = self.inbound_reqs.remove(&in_id) else {
            return Err(format!("unknown_inbound: {in_id}"));
        };
        if let Some(c) = self.conns.get_mut(&req.cid) {
            c.active_inbound.remove(&req.conv_id);
        }
        let frame = RawFrame {
            kind: FrameKind::Item,
            flags: FLAG_END_STREAM,
            ttl: CALL_TTL,
            hops: req.hops,
            conv_id: req.conv_id,
            seq: req.seq.saturating_add(1),
            deadline_ms: 0,
            route: String::new(),
            payload: encode_value_vec(&payload),
        };
        if self.try_send_frame_to_cid(req.cid, &frame) {
            Ok(())
        } else {
            Err("peer_disconnected".to_owned())
        }
    }

    fn cmd_reply_error(&mut self, in_id: i64, message: &str) -> Result<(), String> {
        if let Some(sink) = self.local_loopback.remove(&in_id) {
            return if self.deliver_outbound_err(sink, 0, message) {
                Ok(())
            } else {
                Err("peer_disconnected".to_owned())
            };
        }
        if let Some(ls) = self.local_loopback_streams.remove(&in_id) {
            self.stream_to_target.remove(&ls.stream_id);
            push_node_event(
                &self.events,
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("error".to_owned())),
                    ("stream_id".to_owned(), Value::Int(ls.stream_id)),
                    ("hops".to_owned(), Value::Int(0)),
                    ("error".to_owned(), Value::Str(message.to_owned())),
                ]),
            );
            return Ok(());
        }
        let Some(req) = self.inbound_reqs.remove(&in_id) else {
            return Err(format!("unknown_inbound: {in_id}"));
        };
        if let Some(c) = self.conns.get_mut(&req.cid) {
            c.active_inbound.remove(&req.conv_id);
        }
        if self.try_send_error_frame(req.cid, req.conv_id, req.hops, message) {
            Ok(())
        } else {
            Err("peer_disconnected".to_owned())
        }
    }
}
