//! OSPF-lite Link-State control plane (`LSA` + `DBD` sync), symmetric adjacency
//! validation, zero-alloc reusable BFS SPF, coalescing timers, and live snapshots.

use super::names::auth::EnclosingLsa;
use super::names::delivery::{is_reserved_internal_delivery_route, parse_internal_delivery_route};
use super::node::{MeshTimerKind, NodeState, current_wall_ms};
use super::types::{BestRoute, LSA_COALESCE_MS, LsaEntry, SPF_COALESCE_MS};
use faber_channel_wire::protocol::{FrameKind, RawFrame, Value};
use faber_channel_wire::routing::{
    ExtendedDbdEntry, ExtendedLsaData, LsaData, decode_dbd_summary, decode_endpoint_dbd,
    decode_extended_dbd, decode_extended_lsa, encode_extended_lsa, encode_lsa,
    encode_lsa_with_endpoints, fnv1a_64, merge_extended_lsa, peer_needs_extended_lsa,
    project_extended_dbd, project_extended_lsa,
};
use faber_channel_wire::sys::current_rss_bytes;
use std::collections::HashMap;
use std::time::{Duration, Instant};

#[cfg(test)]
#[path = "mesh_endpoint_compat_test.rs"]
mod endpoint_compat_tests;

pub(super) fn lsa_payload_for_peer(
    entry: &LsaEntry,
    supports_endpoints: bool,
    supports_names: bool,
) -> Vec<u8> {
    let allow_names = supports_endpoints && supports_names;
    if supports_endpoints && allow_names {
        entry.raw_payload.clone()
    } else {
        project_extended_lsa(&entry.to_extended_lsa(), supports_endpoints, allow_names)
            .unwrap_or_else(|| {
                encode_lsa(
                    entry.origin,
                    entry.incarnation,
                    entry.seq,
                    &entry.neighbors,
                    &entry.routes,
                )
            })
    }
}

fn lsa_frame(payload: Vec<u8>) -> RawFrame {
    RawFrame {
        kind: FrameKind::Lsa,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: 0,
        deadline_ms: 0,
        route: String::new(),
        payload,
    }
}

/// Sentinel for unvisited nodes in `bfs_dist` (disjoint from all `u16` hop counts).
pub(super) const BFS_UNVISITED: u32 = u32::MAX;
/// Sentinel for "no first hop yet" in `bfs_fh` (disjoint from all valid `u16` node IDs `0..=65535`).
pub(super) const BFS_NO_FIRST_HOP: u32 = u32::MAX;

impl NodeState {
    pub(super) fn active_mesh_peers(&self) -> Vec<(u16, u64)> {
        let mut out: Vec<(u16, u64)> = self.peer_to_conn.iter().map(|(&p, &c)| (p, c)).collect();
        out.sort_unstable_by_key(|&(p, _)| p);
        out
    }

    pub(super) fn sync_ls_timers(&mut self) {
        if let Some(since) = self.my_lsa_dirty_since {
            if !self.lsa_timer_armed {
                self.deadlines.schedule(
                    0u8,
                    MeshTimerKind::LsaFlush,
                    since + Duration::from_millis(LSA_COALESCE_MS),
                );
                self.lsa_timer_armed = true;
            }
        } else if self.lsa_timer_armed {
            self.deadlines.cancel(0u8, MeshTimerKind::LsaFlush);
            self.lsa_timer_armed = false;
        }
        if self.ls_dirty {
            if !self.spf_timer_armed {
                self.deadlines.schedule(
                    0u8,
                    MeshTimerKind::SpfRecompute,
                    self.last_spf + Duration::from_millis(SPF_COALESCE_MS),
                );
                self.spf_timer_armed = true;
            }
        } else if self.spf_timer_armed {
            self.deadlines.cancel(0u8, MeshTimerKind::SpfRecompute);
            self.spf_timer_armed = false;
        }
    }

    pub(super) fn mark_my_lsa_dirty(&mut self) {
        if self.my_lsa_dirty_since.is_none() {
            self.my_lsa_dirty_since = Some(Instant::now());
        }
        self.ls_dirty = true;
        self.sync_ls_timers();
    }

    pub(super) fn on_mesh_link_up(&mut self, cid: u64) {
        // Coalesce bursts of link-ups via `MinLSInterval` (5 ms) and exchange one compact
        // OSPF DBD summary so only missing or newer LSAs cross the wire.
        self.mark_my_lsa_dirty();
        self.send_dbd_summary_to(cid);
    }

    pub(super) fn originate_my_lsa(&mut self, skip_peer: Option<u16>) {
        self.originate_my_lsa_at(skip_peer, Instant::now(), current_wall_ms());
    }

    pub(super) fn originate_my_lsa_at(
        &mut self,
        skip_peer: Option<u16>,
        now_mono: Instant,
        now_wall_ms: u64,
    ) {
        let mut neighbors: Vec<u16> = self.peer_to_conn.keys().copied().collect();
        neighbors.sort_unstable();
        self.my_lsa_seq = self.my_lsa_seq.saturating_add(1);
        let mut names_record = self.names.seal_for_lsa(
            self.my_id,
            self.my_incarnation,
            self.my_lsa_seq,
            now_wall_ms,
            now_mono,
        );
        let mut routes = self.local_routes_sorted.clone();
        if let Some(internal_route) = self.local_internal_delivery_route() {
            routes.push(internal_route);
            routes.sort();
            routes.dedup();
        }
        let base = LsaData {
            origin: self.my_id,
            incarnation: self.my_incarnation,
            seq: self.my_lsa_seq,
            neighbors,
            routes,
            endpoints: self.local_endpoints.clone(),
        };
        let raw_payload = if let Some(encoded) = encode_extended_lsa(&ExtendedLsaData {
            base: base.clone(),
            names_record: names_record.clone(),
        }) {
            encoded
        } else {
            names_record = None;
            encode_lsa_with_endpoints(
                self.my_id,
                self.my_incarnation,
                self.my_lsa_seq,
                &base.neighbors,
                &base.routes,
                &base.endpoints,
            )
            .unwrap_or_else(|| {
                encode_lsa(
                    self.my_id,
                    self.my_incarnation,
                    self.my_lsa_seq,
                    &base.neighbors,
                    &base.routes,
                )
            })
        };
        self.lsdb.insert(
            self.my_id,
            LsaEntry {
                origin: self.my_id,
                incarnation: self.my_incarnation,
                seq: self.my_lsa_seq,
                neighbors: base.neighbors,
                routes: base.routes,
                endpoints: base.endpoints,
                names_record,
                raw_payload,
            },
        );
        self.my_lsa_dirty_since = None;
        self.ls_dirty = true;
        self.sync_ls_timers();
        self.sync_name_renew_timer();

        self.flood_lsa(self.my_id, skip_peer);
    }

    fn peer_supports_endpoints(&self, cid: u64) -> bool {
        self.conns.get(&cid).is_some_and(|c| c.lsa_endpoints)
    }

    fn peer_supports_names(&self, cid: u64) -> bool {
        self.conns
            .get(&cid)
            .is_some_and(|c| c.lsa_endpoints && c.lsa_names)
    }

    fn payload_for_peer(&self, entry: &LsaEntry, cid: u64) -> Vec<u8> {
        lsa_payload_for_peer(
            entry,
            self.peer_supports_endpoints(cid),
            self.peer_supports_names(cid),
        )
    }

    fn flood_lsa(&mut self, origin: u16, skip_peer: Option<u16>) {
        if !self.lsdb.contains_key(&origin) {
            return;
        }
        let mut full: Option<RawFrame> = None;
        let mut ep_only: Option<RawFrame> = None;
        let mut legacy: Option<RawFrame> = None;
        for (peer_id, cid) in self.active_mesh_peers() {
            if Some(peer_id) == skip_peer {
                continue;
            }
            let ep = self.peer_supports_endpoints(cid);
            let nm = self.peer_supports_names(cid);
            let slot = match (ep, nm) {
                (true, true) => &mut full,
                (true, false) => &mut ep_only,
                (false, _) => &mut legacy,
            };
            if slot.is_none() {
                let Some(entry) = self.lsdb.get(&origin) else {
                    return;
                };
                *slot = Some(lsa_frame(lsa_payload_for_peer(entry, ep, nm)));
            }
            if let Some(frame) = slot.as_ref() {
                self.stats.gossip_tx = self.stats.gossip_tx.saturating_add(1);
                self.send_frame_to_cid(cid, frame);
            }
        }
    }

    fn send_dbd_summary_to(&mut self, cid: u64) {
        let ep = self.peer_supports_endpoints(cid);
        let nm = self.peer_supports_names(cid);
        let summary: Vec<ExtendedDbdEntry> = self
            .lsdb
            .values()
            .map(|e| ExtendedDbdEntry {
                origin: e.origin,
                incarnation: e.incarnation,
                seq: e.seq,
                has_endpoints: !e.endpoints.is_empty(),
                has_names: e.names_record.is_some(),
            })
            .collect();
        let payload = project_extended_dbd(&summary, ep, nm);
        let frame = RawFrame {
            kind: FrameKind::Dbd,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload,
        };
        self.stats.gossip_tx = self.stats.gossip_tx.saturating_add(1);
        self.send_frame_to_cid(cid, &frame);
    }

    pub(super) fn handle_dbd_summary(&mut self, cid: u64, payload: &[u8]) {
        self.stats.gossip_rx = self.stats.gossip_rx.saturating_add(1);
        if self.my_lsa_dirty_since.is_some() {
            self.originate_my_lsa(None);
        }
        let ep = self.peer_supports_endpoints(cid);
        let nm = self.peer_supports_names(cid);
        let peer_list: Vec<ExtendedDbdEntry> = match (ep, nm) {
            (true, true) => {
                let Some(list) = decode_extended_dbd(payload) else {
                    return;
                };
                list
            }
            (true, false) => {
                let Some(list) = decode_endpoint_dbd(payload) else {
                    return;
                };
                list.into_iter()
                    .map(
                        |(origin, incarnation, seq, has_endpoints)| ExtendedDbdEntry {
                            origin,
                            incarnation,
                            seq,
                            has_endpoints,
                            has_names: false,
                        },
                    )
                    .collect()
            }
            (false, _) => {
                let Some(list) = decode_dbd_summary(payload) else {
                    return;
                };
                list.into_iter()
                    .map(|(origin, incarnation, seq)| ExtendedDbdEntry {
                        origin,
                        incarnation,
                        seq,
                        has_endpoints: false,
                        has_names: false,
                    })
                    .collect()
            }
        };
        let peer_map: HashMap<u16, ExtendedDbdEntry> =
            peer_list.into_iter().map(|e| (e.origin, e)).collect();
        let to_send: Vec<Vec<u8>> = self
            .lsdb
            .values()
            .filter(|e| {
                peer_needs_extended_lsa(
                    &e.to_extended_lsa(),
                    peer_map.get(&e.origin).copied(),
                    ep,
                    nm,
                )
            })
            .map(|e| self.payload_for_peer(e, cid))
            .collect();
        for raw in to_send {
            self.stats.gossip_tx = self.stats.gossip_tx.saturating_add(1);
            self.send_frame_to_cid(cid, &lsa_frame(raw));
        }
    }

    pub(super) fn handle_lsa(&mut self, from_peer: u16, payload: &[u8]) {
        self.handle_lsa_at(from_peer, payload, current_wall_ms());
    }

    pub(super) fn handle_lsa_at(&mut self, from_peer: u16, payload: &[u8], now_wall_ms: u64) {
        self.stats.gossip_rx = self.stats.gossip_rx.saturating_add(1);
        let Some(mut decoded) = decode_extended_lsa(payload) else {
            return;
        };
        let (ep, nm) = self
            .peer_to_conn
            .get(&from_peer)
            .map_or((false, false), |&cid| {
                (
                    self.peer_supports_endpoints(cid),
                    self.peer_supports_names(cid),
                )
            });
        if (!decoded.base.endpoints.is_empty() && !ep) || (decoded.names_record.is_some() && !nm) {
            return;
        }
        if decoded.base.origin == self.my_id {
            if (decoded.base.incarnation, decoded.base.seq) > (self.my_incarnation, self.my_lsa_seq)
            {
                self.my_incarnation = decoded.base.incarnation.saturating_add(1);
                self.mark_my_lsa_dirty();
                self.recompute_ls_routes_at(now_wall_ms);
            }
            return;
        }
        decoded.base.neighbors.sort_unstable();
        decoded.base.neighbors.dedup();
        decoded.base.endpoints.sort();
        decoded.base.endpoints.dedup();
        let origin = decoded.base.origin;
        let stored = if let Some(prev) = self.lsdb.get(&origin) {
            let Some(merged) = merge_extended_lsa(&prev.to_extended_lsa(), &decoded) else {
                return;
            };
            merged
        } else {
            decoded
        };
        let Some(raw_payload) = encode_extended_lsa(&stored) else {
            return;
        };
        let incarnation = stored.base.incarnation;
        let seq = stored.base.seq;
        self.lsdb.insert(
            origin,
            LsaEntry {
                origin,
                incarnation,
                seq,
                neighbors: stored.base.neighbors,
                routes: stored.base.routes,
                endpoints: stored.base.endpoints,
                names_record: stored.names_record,
                raw_payload,
            },
        );
        if let Some(wire) = self
            .lsdb
            .get(&origin)
            .and_then(|entry| entry.names_record.as_deref())
        {
            drop(self.names.verify_and_apply_remote(
                EnclosingLsa {
                    origin,
                    incarnation,
                    seq,
                },
                wire,
                now_wall_ms,
            ));
        } else if self
            .names
            .index()
            .get(origin)
            .is_some_and(|record| record.incarnation < incarnation)
        {
            self.names.index_mut().evict_origin(origin);
        }
        self.ls_dirty = true;
        self.sync_ls_timers();
        self.flood_lsa(origin, Some(from_peer));
    }

    pub(super) fn build_endpoints_value(&mut self) -> Value {
        self.flush_ls_updates(true);
        let mut rows = Vec::new();
        for (&origin, entry) in &self.lsdb {
            let idx = usize::from(origin);
            if origin == self.my_id
                || idx >= self.bfs_dist.len()
                || self.bfs_dist[idx] == BFS_UNVISITED
                || self.bfs_fh[idx] == BFS_NO_FIRST_HOP
            {
                continue;
            }
            for endpoint in &entry.endpoints {
                rows.push((
                    origin,
                    endpoint.clone(),
                    self.bfs_dist[idx],
                    self.bfs_fh[idx],
                ));
            }
        }
        rows.sort();
        Value::List(
            rows.into_iter()
                .map(|(origin, endpoint, hops, next_hop)| {
                    Value::Map(vec![
                        ("node_id".to_owned(), Value::Int(i64::from(origin))),
                        ("endpoint".to_owned(), Value::Str(endpoint)),
                        ("hops".to_owned(), Value::Int(i64::from(hops))),
                        ("next_hop".to_owned(), Value::Int(i64::from(next_hop))),
                    ])
                })
                .collect(),
        )
    }

    /// Recompute shortest-path next hops in-place using reusable flat-`Vec<u32>` BFS scratch buffers.
    /// Uses `u32::MAX` sentinels so all `u16` node IDs (`0..=65535`) remain valid transit routers.
    pub(super) fn recompute_ls_routes(&mut self) {
        self.recompute_ls_routes_at(current_wall_ms());
    }

    /// Recompute shortest-path next hops and reconcile private machine names at `now_wall_ms`.
    pub(super) fn recompute_ls_routes_at(&mut self, now_wall_ms: u64) {
        self.ls_dirty = false;
        self.last_spf = Instant::now();
        self.sync_ls_timers();

        let max_id = usize::from(
            self.lsdb
                .keys()
                .copied()
                .max()
                .unwrap_or(self.my_id)
                .max(self.my_id),
        );
        let cap = max_id + 1;
        if self.bfs_dist.len() < cap {
            self.bfs_dist.resize(cap, BFS_UNVISITED);
            self.bfs_fh.resize(cap, BFS_NO_FIRST_HOP);
        }

        faber_channel_wire::routing::shortest_paths(
            self.my_id,
            |id| self.lsdb.get(&id).map(|lsa| lsa.neighbors.as_slice()),
            |id| self.peer_to_conn.contains_key(&id),
            &mut self.bfs_dist,
            &mut self.bfs_fh,
            &mut self.bfs_visited,
            &mut self.bfs_queue,
        );

        self.route_gen = self.route_gen.saturating_add(1);
        let cur_gen = self.route_gen;

        for (r, &sig) in &self.local_routes {
            if let Some(existing) = self.best_routes.get_mut(r) {
                existing.next_hop = None;
                existing.origin = self.my_id;
                existing.sig_hash = sig;
                existing.hops = 0;
                existing.route_gen = cur_gen;
            } else {
                self.best_routes.insert(
                    r.clone(),
                    BestRoute {
                        next_hop: None,
                        origin: self.my_id,
                        sig_hash: sig,
                        hops: 0,
                        route_gen: cur_gen,
                    },
                );
            }
        }
        if let Some(internal_route) = self.local_internal_delivery_route() {
            let sig = fnv1a_64(&internal_route);
            if let Some(existing) = self.best_routes.get_mut(&internal_route) {
                existing.next_hop = None;
                existing.origin = self.my_id;
                existing.sig_hash = sig;
                existing.hops = 0;
                existing.route_gen = cur_gen;
            } else {
                self.best_routes.insert(
                    internal_route,
                    BestRoute {
                        next_hop: None,
                        origin: self.my_id,
                        sig_hash: sig,
                        hops: 0,
                        route_gen: cur_gen,
                    },
                );
            }
        }

        // Sort visited remote nodes by `(dist, origin_id)` for deterministic anycast tie-breaks.
        let mut nodes: Vec<(u16, u16, u32)> = Vec::with_capacity(self.bfs_visited.len());
        for &v in &self.bfs_visited {
            if v != self.my_id {
                let idx = usize::from(v);
                let hops = u16::try_from(self.bfs_dist[idx]).unwrap_or(u16::MAX);
                nodes.push((hops, v, self.bfs_fh[idx]));
            }
        }
        nodes.sort_unstable_by_key(|&(d, v, _)| (d, v));

        for (d, v, fh) in nodes {
            if let Some(lsa) = self.lsdb.get(&v) {
                let nh = if fh == BFS_NO_FIRST_HOP {
                    None
                } else {
                    u16::try_from(fh).ok()
                };
                for r in &lsa.routes {
                    if is_reserved_internal_delivery_route(r)
                        && parse_internal_delivery_route(r) != Some((v, lsa.incarnation))
                    {
                        continue;
                    }
                    if let Some(existing) = self.best_routes.get_mut(r) {
                        if existing.route_gen != cur_gen {
                            existing.next_hop = nh;
                            existing.origin = v;
                            existing.hops = d;
                            existing.route_gen = cur_gen;
                        }
                    } else {
                        self.best_routes.insert(
                            r.clone(),
                            BestRoute {
                                next_hop: nh,
                                origin: v,
                                sig_hash: fnv1a_64(r),
                                hops: d,
                                route_gen: cur_gen,
                            },
                        );
                    }
                }
            }
        }
        self.best_routes.retain(|_, b| b.route_gen == cur_gen);
        self.reconcile_names_at(now_wall_ms);
    }

    pub(super) fn flush_ls_updates(&mut self, force: bool) {
        self.flush_ls_updates_at(force, Instant::now(), current_wall_ms());
    }

    pub(super) fn flush_ls_updates_at(&mut self, force: bool, now_mono: Instant, now_wall_ms: u64) {
        if let Some(since) = self.my_lsa_dirty_since
            && (force
                || now_mono.saturating_duration_since(since)
                    >= Duration::from_millis(LSA_COALESCE_MS))
        {
            self.originate_my_lsa_at(None, now_mono, now_wall_ms);
        }
        if self.ls_dirty {
            let spf_ready = force
                || now_mono.saturating_duration_since(self.last_spf)
                    >= Duration::from_millis(SPF_COALESCE_MS);
            if spf_ready {
                self.recompute_ls_routes_at(now_wall_ms);
            }
        }
    }

    /// Build a live node statistics snapshot returned by `faber:mesh/stats`.
    pub(super) fn build_stats_value(&mut self) -> Value {
        self.flush_ls_updates(true);
        let mut links: Vec<u16> = self.peer_to_conn.keys().copied().collect();
        links.sort_unstable();
        let link_vals: Vec<Value> = links.iter().map(|&p| Value::Int(i64::from(p))).collect();
        Value::Map(vec![
            ("node_id".to_owned(), Value::Int(i64::from(self.my_id))),
            (
                "addr".to_owned(),
                Value::Str(self.listener.bound_addr().to_owned()),
            ),
            ("pid".to_owned(), Value::Int(i64::from(std::process::id()))),
            ("links".to_owned(), Value::List(link_vals)),
            (
                "link_count".to_owned(),
                Value::Int(i64::try_from(links.len()).unwrap_or(i64::MAX)),
            ),
            (
                "desired_count".to_owned(),
                Value::Int(i64::try_from(self.desired_peers.len()).unwrap_or(i64::MAX)),
            ),
            (
                "routes_count".to_owned(),
                Value::Int(
                    i64::try_from(
                        self.best_routes
                            .keys()
                            .filter(|route| !is_reserved_internal_delivery_route(route))
                            .count(),
                    )
                    .unwrap_or(i64::MAX),
                ),
            ),
            (
                "gossip_tx".to_owned(),
                Value::Int(i64::try_from(self.stats.gossip_tx).unwrap_or(i64::MAX)),
            ),
            (
                "gossip_rx".to_owned(),
                Value::Int(i64::try_from(self.stats.gossip_rx).unwrap_or(i64::MAX)),
            ),
            (
                "transit_forwarded".to_owned(),
                Value::Int(i64::try_from(self.stats.transit_forwarded).unwrap_or(i64::MAX)),
            ),
            (
                "ttl_exceeded".to_owned(),
                Value::Int(i64::try_from(self.stats.ttl_exceeded).unwrap_or(i64::MAX)),
            ),
            (
                "local_served".to_owned(),
                Value::Int(i64::try_from(self.stats.local_served).unwrap_or(i64::MAX)),
            ),
            (
                "active_splices".to_owned(),
                Value::Int(i64::try_from(self.splices.len() / 2).unwrap_or(i64::MAX)),
            ),
            ("rss_bytes".to_owned(), Value::Int(current_rss_bytes())),
        ])
    }

    /// Build a live routing-table snapshot returned by `faber:mesh/routes`.
    pub(super) fn build_routes_value(&mut self) -> Value {
        self.flush_ls_updates(true);
        let mut rows: Vec<(&String, &BestRoute)> = self
            .best_routes
            .iter()
            .filter(|(route, _)| !is_reserved_internal_delivery_route(route))
            .collect();
        rows.sort_by(|a, b| a.0.cmp(b.0));
        let mut list = Vec::with_capacity(rows.len());
        for (route, best) in rows {
            let nh = best.next_hop.map_or(-1i64, i64::from);
            list.push(Value::Map(vec![
                ("route".to_owned(), Value::Str(route.clone())),
                ("hops".to_owned(), Value::Int(i64::from(best.hops))),
                ("next_hop".to_owned(), Value::Int(nh)),
                ("origin".to_owned(), Value::Int(i64::from(best.origin))),
            ]));
        }
        let mut links: Vec<u16> = self.peer_to_conn.keys().copied().collect();
        links.sort_unstable();
        let link_vals: Vec<Value> = links
            .into_iter()
            .map(|p| Value::Int(i64::from(p)))
            .collect();
        Value::Map(vec![
            ("node_id".to_owned(), Value::Int(i64::from(self.my_id))),
            ("links".to_owned(), Value::List(link_vals)),
            ("routes".to_owned(), Value::List(list)),
            (
                "gossip_tx".to_owned(),
                Value::Int(i64::try_from(self.stats.gossip_tx).unwrap_or(i64::MAX)),
            ),
            (
                "gossip_rx".to_owned(),
                Value::Int(i64::try_from(self.stats.gossip_rx).unwrap_or(i64::MAX)),
            ),
        ])
    }
}
