//! Local node command handling (`AddLink`, `DropLink`, `CallAsync`, `CallSync`,
//! `Reply`, `ReplyError`, `Routes`, `Stats`, `Stop`) for `NodeState`.

use super::names::auth::NameTrustConfig;
use super::names::delivery::{
    DeliveryError, internal_delivery_route, is_reserved_internal_delivery_route,
    validate_named_open_parts, wrap_named_open,
};
use super::names::publish::NamePublishError;
use super::names::resolve::ResolveError;
use super::node::{NodeState, current_wall_ms};
use super::ssh::{
    SshConfigureOutcome, SshDialProfile, SshIngressError, SshLinkRole, SshPeerTarget,
    SshPolicyError,
};
use super::types::{
    BestRoute, CALL_TTL, ConnProvenance, DesiredPeer, LocalLoopbackStream, NodeCmd, NodeConnRole,
    OpenNamedError, OutboundCall, OutboundReplySink, OutboundStream, StreamTarget, push_node_event,
    push_shutdown_and_close_events,
};
use faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, RawFrame, Value, encode_value_vec};
use faber_channel_wire::routing::fnv1a_64;
use std::path::PathBuf;
use std::sync::mpsc;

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
                if self.ssh_policies.is_protected(peer_id) {
                    drop(tx.send(Err(
                        "peer requires SSH; drop link before changing transport".to_owned(),
                    )));
                    return;
                }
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
            NodeCmd::AddLinkSsh {
                peer_id,
                profile,
                tx,
            } => {
                drop(tx.send(self.cmd_add_link_ssh(peer_id, profile)));
            }
            NodeCmd::AcceptLinkSsh {
                peer_id,
                socket_path,
                tx,
            } => {
                drop(tx.send(self.cmd_accept_link_ssh(peer_id, socket_path)));
            }
            NodeCmd::DropLink { peer_id, tx } => {
                let had_ingress = self
                    .ssh_ingress
                    .unregister_and_remove(peer_id, &mut self.reactor);
                let removed_policy = self.ssh_policies.remove(peer_id);
                let had_ssh = removed_policy.is_some();
                if let Some(policy) = removed_policy
                    && policy.role() == SshLinkRole::Dial
                {
                    let _cancelled = self.ssh_supervisor.cancel_peer(peer_id);
                }
                let existed = self.desired_peers.remove(&peer_id).is_some()
                    | self.pending_dials.contains(&peer_id);
                self.drop_pending_dial_conn(peer_id);
                let dropped_live = self.peer_to_conn.get(&peer_id).copied().is_some_and(|cid| {
                    self.drop_conn(cid);
                    true
                });
                let dropped_ssh = self.drop_ssh_conns_for_peer(peer_id);
                self.sync_retry_timer(std::time::Instant::now());
                tx.send(existed || had_ssh || had_ingress || dropped_live || dropped_ssh)
                    .ok();
            }
            NodeCmd::AddRoute { route, tx } => {
                if is_reserved_internal_delivery_route(&route) {
                    tx.send(false).ok();
                    return;
                }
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
                if is_reserved_internal_delivery_route(&route) {
                    tx.send(false).ok();
                    return;
                }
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
            } => {
                if is_reserved_internal_delivery_route(&route) {
                    self.deliver_outbound_err(OutboundReplySink::Event { req_id }, 0, "no_route");
                } else {
                    self.cmd_call(OutboundReplySink::Event { req_id }, route, payload);
                }
            }
            NodeCmd::CallNamed {
                req_id,
                name,
                route,
                payload,
            } => self.cmd_call_named(req_id, &name, route, payload),
            NodeCmd::CancelCall { req_id, tx } => {
                let cancelled = self.cancel_call(req_id);
                tx.send(cancelled).ok();
            }
            NodeCmd::CallSync { route, payload, tx } => {
                if is_reserved_internal_delivery_route(&route) {
                    self.deliver_outbound_err(OutboundReplySink::Sync { tx }, 0, "no_route");
                } else {
                    self.cmd_call(OutboundReplySink::Sync { tx }, route, payload);
                }
            }
            NodeCmd::Open { route, payload, tx } => {
                if is_reserved_internal_delivery_route(&route) {
                    drop(tx.send(Err("no_route".to_owned())));
                } else {
                    self.cmd_open(route, payload, &tx);
                }
            }
            NodeCmd::OpenNamed {
                name,
                route,
                payload,
                tx,
            } => self.cmd_open_named(&name, route, payload, &tx),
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
                    self.recompute_ls_routes();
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
        let internal_route = internal_delivery_route(self.my_id, self.my_incarnation);
        if self
            .local_routes
            .keys()
            .any(|route| is_reserved_internal_delivery_route(route))
            || self
                .best_routes
                .get(&internal_route)
                .is_some_and(|best| best.origin != self.my_id)
            || self.lsdb.iter().any(|(&origin, entry)| {
                origin != self.my_id && entry.routes.iter().any(|route| route == &internal_route)
            })
        {
            return Err(NamePublishError::InvalidConfig(
                "internal delivery destination collision",
            ));
        }
        let was_enabled = self.names.is_enabled();
        let needs_lsa = self.names.configure(self.my_id, config)?;
        if !was_enabled || needs_lsa {
            self.mark_my_lsa_dirty();
        }
        self.recompute_ls_routes_at(now_wall_ms);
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
        self.ssh_supervisor.shutdown();
        self.ssh_ingress.unregister_and_clear(&mut self.reactor);
        self.ssh_policies.clear();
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

    fn enqueue_local_loopback_call(
        &mut self,
        sink: OutboundReplySink,
        route: String,
        payload: Value,
    ) {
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

    fn send_outbound_open_call(
        &mut self,
        sink: OutboundReplySink,
        next_peer: u16,
        route: String,
        payload: &Value,
    ) {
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
            payload: encode_value_vec(payload),
        };
        self.send_frame_to_cid(cid, &frame);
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
            None => self.enqueue_local_loopback_call(sink, route, payload),
            Some(next_peer) => self.send_outbound_open_call(sink, next_peer, route, &payload),
        }
    }

    fn resolve_error_code(err: &ResolveError) -> &'static str {
        match err {
            ResolveError::Denied => "naming_disabled",
            ResolveError::Invalid(_) => "invalid_name",
            ResolveError::Missing => "name_not_found",
            ResolveError::Ambiguous(_) => "name_ambiguous",
        }
    }

    fn cmd_call_named(&mut self, req_id: i64, name: &str, route: String, payload: Value) {
        let sink = OutboundReplySink::Event { req_id };
        match self.resolve_name(name) {
            Ok(resolved) => {
                self.deliver_named_call(
                    sink,
                    resolved.node_id,
                    resolved.incarnation,
                    route,
                    payload,
                );
            }
            Err(err) => {
                self.deliver_outbound_err(sink, 0, Self::resolve_error_code(&err));
            }
        }
    }

    /// Deliver a single-reply opening call directly to one resolved `(target_origin, target_incarnation)`.
    ///
    /// Local loopback validates local naming enablement, matching incarnation,
    /// operation syntax/nesting, and local operation registration without ever
    /// forwarding elsewhere. Remote delivery wraps `(operation, payload)` into a
    /// version-1 opening envelope and sends a normal `FrameKind::Open` frame to
    /// `@faber/mesh-node-<target_origin>:i<target_incarnation>`.
    pub(in crate::mesh) fn deliver_named_call(
        &mut self,
        sink: OutboundReplySink,
        target_origin: u16,
        target_incarnation: u64,
        operation: String,
        payload: Value,
    ) {
        if !self.names.is_enabled() {
            self.deliver_outbound_err(sink, 0, DeliveryError::NamingDisabled.as_error_str());
            return;
        }
        if let Err(err) = validate_named_open_parts(&operation, &payload) {
            self.deliver_outbound_err(sink, 0, err.as_error_str());
            return;
        }
        if target_origin == self.my_id {
            if target_incarnation != self.my_incarnation {
                self.deliver_outbound_err(sink, 0, DeliveryError::StaleIncarnation.as_error_str());
                return;
            }
            if !self.local_routes.contains_key(&operation) {
                self.deliver_outbound_err(
                    sink,
                    0,
                    DeliveryError::MissingLocalOperation.as_error_str(),
                );
                return;
            }
            self.enqueue_local_loopback_call(sink, operation, payload);
            return;
        }

        let wrapped = match wrap_named_open(target_origin, target_incarnation, &operation, payload)
        {
            Ok(val) => val,
            Err(err) => {
                self.deliver_outbound_err(sink, 0, err.as_error_str());
                return;
            }
        };
        let dest_route = internal_delivery_route(target_origin, target_incarnation);
        if !self.best_routes.contains_key(&dest_route) && self.ls_dirty {
            self.flush_ls_updates(true);
        } else {
            self.flush_ls_updates(false);
        }
        let Some(best) = self.best_routes.get(&dest_route).cloned() else {
            self.deliver_outbound_err(sink, 0, DeliveryError::NoRoute.as_error_str());
            return;
        };
        let Some(next_peer) = best.next_hop.filter(|_| best.origin == target_origin) else {
            self.deliver_outbound_err(sink, 0, DeliveryError::NoRoute.as_error_str());
            return;
        };
        self.send_outbound_open_call(sink, next_peer, dest_route, &wrapped);
    }

    fn cmd_open_named(
        &mut self,
        name: &str,
        route: String,
        payload: Value,
        tx: &mpsc::Sender<Result<i64, OpenNamedError>>,
    ) {
        let res = match self.resolve_name(name) {
            Ok(resolved) => self
                .open_named_stream(resolved.node_id, resolved.incarnation, route, payload)
                .map_err(OpenNamedError::Delivery),
            Err(err) => Err(OpenNamedError::Resolve(err)),
        };
        drop(tx.send(res));
    }

    /// Open a bidirectional stream directly to one resolved `(target_origin, target_incarnation)`.
    pub(in crate::mesh) fn open_named_stream(
        &mut self,
        target_origin: u16,
        target_incarnation: u64,
        operation: String,
        payload: Value,
    ) -> Result<i64, String> {
        if !self.names.is_enabled() {
            return Err(DeliveryError::NamingDisabled.as_error_str().to_owned());
        }
        if let Err(err) = validate_named_open_parts(&operation, &payload) {
            return Err(err.as_error_str().to_owned());
        }
        if target_origin == self.my_id {
            if target_incarnation != self.my_incarnation {
                return Err(DeliveryError::StaleIncarnation.as_error_str().to_owned());
            }
            if !self.local_routes.contains_key(&operation) {
                return Err(DeliveryError::MissingLocalOperation
                    .as_error_str()
                    .to_owned());
            }
            let stream_id = self.next_stream_id;
            self.next_stream_id = self.next_stream_id.saturating_add(1);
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
                    ("route".to_owned(), Value::Str(operation)),
                    ("hops".to_owned(), Value::Int(0)),
                    ("single_reply".to_owned(), Value::Bool(false)),
                    ("payload".to_owned(), payload),
                ]),
            );
            return Ok(stream_id);
        }

        let wrapped = wrap_named_open(target_origin, target_incarnation, &operation, payload)
            .map_err(|err| err.as_error_str().to_owned())?;
        let dest_route = internal_delivery_route(target_origin, target_incarnation);
        if !self.best_routes.contains_key(&dest_route) && self.ls_dirty {
            self.flush_ls_updates(true);
        } else {
            self.flush_ls_updates(false);
        }
        let Some(best) = self.best_routes.get(&dest_route).cloned() else {
            return Err(DeliveryError::NoRoute.as_error_str().to_owned());
        };
        let Some(next_peer) = best.next_hop.filter(|_| best.origin == target_origin) else {
            return Err(DeliveryError::NoRoute.as_error_str().to_owned());
        };
        let Some(&cid) = self.peer_to_conn.get(&next_peer) else {
            return Err(DeliveryError::NoRoute.as_error_str().to_owned());
        };
        let Some(conv_id) = self
            .conns
            .get_mut(&cid)
            .map(|c| c.alloc_conv(self.my_id, next_peer))
        else {
            return Err(DeliveryError::NoRoute.as_error_str().to_owned());
        };
        let stream_id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.saturating_add(1);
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
            route: dest_route,
            payload: encode_value_vec(&wrapped),
        };
        self.send_frame_to_cid(cid, &frame);
        Ok(stream_id)
    }

    fn cmd_add_link_ssh(&mut self, peer_id: u16, profile: SshDialProfile) -> Result<bool, String> {
        if peer_id == self.my_id {
            return Err(SshPolicyError::SelfPeer.to_string());
        }
        let target = SshPeerTarget::Dial(profile.clone());
        if let Some(existing) = self.ssh_policies.get(peer_id) {
            if existing.target == target {
                return Ok(false);
            }
            return Err(SshPolicyError::RoleConflict.to_string());
        }
        let outcome = self
            .ssh_policies
            .configure(peer_id, target)
            .map_err(|err| err.to_string())?;
        let generation = outcome.generation();
        let Some((alloc_gen, attempt_id)) = self.ssh_policies.allocate_attempt(peer_id) else {
            self.ssh_policies.remove(peer_id);
            return Err("failed to allocate ssh dial attempt".to_owned());
        };
        if alloc_gen != generation {
            self.ssh_policies.remove(peer_id);
            return Err("ssh dial generation mismatch".to_owned());
        }
        if let Err(err) = self
            .ssh_supervisor
            .launch(peer_id, generation, attempt_id, profile)
        {
            self.ssh_policies.remove(peer_id);
            return Err(err.to_string());
        }
        self.retire_ordinary_peer_state(peer_id);
        self.sync_retry_timer(std::time::Instant::now());
        Ok(true)
    }

    fn cmd_accept_link_ssh(&mut self, peer_id: u16, socket_path: PathBuf) -> Result<bool, String> {
        if peer_id == self.my_id {
            return Err(SshPolicyError::SelfPeer.to_string());
        }
        let validated = SshPeerTarget::validate_ingress_socket_path(&socket_path)
            .map_err(|err| err.to_string())?;
        if let Some(existing) = self.ssh_policies.get(peer_id) {
            if matches!(
                &existing.target,
                SshPeerTarget::Ingress { socket_path: p } if p == &validated
            ) && self.ssh_ingress.has_peer(peer_id)
            {
                return Ok(false);
            }
            return Err(SshPolicyError::RoleConflict.to_string());
        }
        if self.ssh_ingress.is_raw_path_occupied(&validated) {
            return Err(SshIngressError::PathAlreadyBound.to_string());
        }

        let prepared = self
            .ssh_ingress
            .prepare_bind(peer_id, &validated)
            .map_err(|err| err.to_string())?;
        let fd = prepared.as_raw_fd();
        let token = prepared.token();
        if self.reactor.add_read(fd, token).is_err() {
            drop(prepared);
            return Err("failed to register ssh ingress listener with reactor".to_owned());
        }

        let outcome = match self.configure_ssh_ingress(peer_id, validated) {
            Ok(outcome) => outcome,
            Err(err) => {
                self.reactor.del_read(fd);
                drop(prepared);
                return Err(err.to_string());
            }
        };
        self.ssh_ingress.commit(prepared, outcome.generation());
        Ok(true)
    }

    /// Pin `peer_id` to an outbound SSH dial profile, replacing any prior
    /// ordinary peer configuration atomically without leaving parallel plaintext
    /// dials or links active.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::mesh) fn configure_ssh_dial(
        &mut self,
        peer_id: u16,
        profile: SshDialProfile,
    ) -> Result<SshConfigureOutcome, SshPolicyError> {
        self.configure_ssh_target(peer_id, SshPeerTarget::Dial(profile))
    }

    /// Pin `peer_id` to an inbound peer-specific SSH ingress Unix socket,
    /// replacing any prior ordinary peer configuration atomically.
    pub(in crate::mesh) fn configure_ssh_ingress(
        &mut self,
        peer_id: u16,
        socket_path: PathBuf,
    ) -> Result<SshConfigureOutcome, SshPolicyError> {
        self.configure_ssh_target(peer_id, SshPeerTarget::Ingress { socket_path })
    }

    fn configure_ssh_target(
        &mut self,
        peer_id: u16,
        target: SshPeerTarget,
    ) -> Result<SshConfigureOutcome, SshPolicyError> {
        if peer_id == self.my_id {
            return Err(SshPolicyError::SelfPeer);
        }
        let outcome = self.ssh_policies.configure(peer_id, target)?;
        if matches!(outcome, SshConfigureOutcome::Installed { .. }) {
            self.retire_ordinary_peer_state(peer_id);
            self.sync_retry_timer(std::time::Instant::now());
        }
        Ok(outcome)
    }

    fn retire_ordinary_peer_state(&mut self, peer_id: u16) {
        self.desired_peers.remove(&peer_id);
        let ordinary_pending: Vec<u64> = self
            .conns
            .iter()
            .filter_map(|(&cid, conn)| {
                if conn.provenance != ConnProvenance::Ordinary {
                    return None;
                }
                match conn.role {
                    NodeConnRole::ConnectingMesh { peer_id: p, .. }
                    | NodeConnRole::Mesh {
                        peer_id: p,
                        handshake_done: false,
                    } if p == peer_id => Some(cid),
                    _ => None,
                }
            })
            .collect();
        for cid in ordinary_pending {
            self.drop_conn(cid);
        }
        if !self.conns.values().any(|conn| {
            matches!(
                conn.role,
                NodeConnRole::ConnectingMesh { peer_id: p, .. }
                    | NodeConnRole::Mesh {
                        peer_id: p,
                        handshake_done: false,
                    } if p == peer_id
            )
        }) {
            self.pending_dials.remove(&peer_id);
        }
        if let Some(cid) = self.peer_to_conn.get(&peer_id).copied()
            && self
                .conns
                .get(&cid)
                .is_some_and(|conn| conn.provenance == ConnProvenance::Ordinary)
        {
            self.drop_conn(cid);
        }
    }

    fn drop_ssh_conns_for_peer(&mut self, peer_id: u16) -> bool {
        let stale: Vec<u64> = self
            .conns
            .iter()
            .filter_map(|(&cid, conn)| match conn.provenance {
                ConnProvenance::SshDial { peer_id: p, .. }
                | ConnProvenance::SshIngress { peer_id: p, .. }
                    if p == peer_id =>
                {
                    Some(cid)
                }
                _ => None,
            })
            .collect();
        let dropped = !stale.is_empty();
        for cid in stale {
            self.drop_conn(cid);
        }
        dropped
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
