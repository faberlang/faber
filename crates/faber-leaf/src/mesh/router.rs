//! OSPF-lite Link-State control plane (`LSA` + `DBD` sync), symmetric adjacency
//! validation, zero-alloc reusable BFS SPF, coalescing timers, and live snapshots.

use super::node::NodeState;
use super::types::{BestRoute, LSA_COALESCE_MS, LsaEntry, SPF_COALESCE_MS};
use faber_channel_wire::protocol::{FrameKind, RawFrame, Value};
use faber_channel_wire::routing::{
    decode_dbd_summary, decode_endpoint_dbd, decode_lsa, encode_dbd_summary, encode_endpoint_dbd,
    encode_lsa, encode_lsa_with_endpoints, fnv1a_64,
};
use faber_channel_wire::sys::current_rss_bytes;
use std::collections::HashMap;
use std::time::{Duration, Instant};

#[cfg(test)]
#[path = "mesh_endpoint_compat_test.rs"]
mod endpoint_compat_tests;

fn lsa_payload_for_peer(entry: &LsaEntry, supports_endpoints: bool) -> Vec<u8> {
    if supports_endpoints {
        entry.raw_payload.clone()
    } else {
        encode_lsa(
            entry.origin,
            entry.incarnation,
            entry.seq,
            &entry.neighbors,
            &entry.routes,
        )
    }
}

fn should_accept_lsa(prev: &LsaEntry, decoded: &faber_channel_wire::routing::LsaData) -> bool {
    let previous = (prev.incarnation, prev.seq);
    let incoming = (decoded.incarnation, decoded.seq);
    incoming > previous
        || (incoming == previous
            && prev.endpoints.is_empty()
            && !decoded.endpoints.is_empty()
            && prev.neighbors == decoded.neighbors
            && prev.routes == decoded.routes)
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

    pub(super) fn mark_my_lsa_dirty(&mut self) {
        if self.my_lsa_dirty_since.is_none() {
            self.my_lsa_dirty_since = Some(Instant::now());
        }
        self.ls_dirty = true;
    }

    pub(super) fn on_mesh_link_up(&mut self, cid: u64) {
        // Coalesce bursts of link-ups via `MinLSInterval` (5 ms) and exchange one compact
        // OSPF DBD summary so only missing or newer LSAs cross the wire.
        self.mark_my_lsa_dirty();
        self.send_dbd_summary_to(cid);
    }

    pub(super) fn originate_my_lsa(&mut self, skip_peer: Option<u16>) {
        let mut neighbors: Vec<u16> = self.peer_to_conn.keys().copied().collect();
        neighbors.sort_unstable();
        self.my_lsa_seq = self.my_lsa_seq.saturating_add(1);
        let raw_payload = encode_lsa_with_endpoints(
            self.my_id,
            self.my_incarnation,
            self.my_lsa_seq,
            &neighbors,
            &self.local_routes_sorted,
            &self.local_endpoints,
        )
        .unwrap_or_else(|| {
            encode_lsa(
                self.my_id,
                self.my_incarnation,
                self.my_lsa_seq,
                &neighbors,
                &self.local_routes_sorted,
            )
        });
        self.lsdb.insert(
            self.my_id,
            LsaEntry {
                origin: self.my_id,
                incarnation: self.my_incarnation,
                seq: self.my_lsa_seq,
                neighbors,
                routes: self.local_routes_sorted.clone(),
                endpoints: self.local_endpoints.clone(),
                raw_payload,
            },
        );
        self.my_lsa_dirty_since = None;
        self.ls_dirty = true;

        self.flood_lsa(self.my_id, skip_peer);
    }

    fn peer_supports_endpoints(&self, cid: u64) -> bool {
        self.conns.get(&cid).is_some_and(|c| c.lsa_endpoints)
    }

    fn payload_for_peer(&self, entry: &LsaEntry, cid: u64) -> Vec<u8> {
        lsa_payload_for_peer(entry, self.peer_supports_endpoints(cid))
    }

    fn flood_lsa(&mut self, origin: u16, skip_peer: Option<u16>) {
        let Some(entry) = self.lsdb.get(&origin) else {
            return;
        };
        let frame = RawFrame {
            kind: FrameKind::Lsa,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: entry.raw_payload.clone(),
        };
        let has_endpoints = !entry.endpoints.is_empty();
        let mut legacy = None;
        for (peer_id, cid) in self.active_mesh_peers() {
            if Some(peer_id) == skip_peer {
                continue;
            }
            let downgrade = has_endpoints && !self.peer_supports_endpoints(cid);
            if downgrade
                && legacy.is_none()
                && let Some(entry) = self.lsdb.get(&origin)
            {
                let mut downgraded = frame.clone();
                downgraded.payload = lsa_payload_for_peer(entry, false);
                legacy = Some(downgraded);
            }
            self.stats.gossip_tx = self.stats.gossip_tx.saturating_add(1);
            self.send_frame_to_cid(
                cid,
                if downgrade {
                    legacy.as_ref().unwrap_or(&frame)
                } else {
                    &frame
                },
            );
        }
    }

    fn send_dbd_summary_to(&mut self, cid: u64) {
        let payload = if self.peer_supports_endpoints(cid) {
            let summary: Vec<_> = self
                .lsdb
                .values()
                .map(|e| (e.origin, e.incarnation, e.seq, !e.endpoints.is_empty()))
                .collect();
            encode_endpoint_dbd(&summary)
        } else {
            let summary: Vec<_> = self
                .lsdb
                .values()
                .map(|e| (e.origin, e.incarnation, e.seq))
                .collect();
            encode_dbd_summary(&summary)
        };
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
        let supports = self.peer_supports_endpoints(cid);
        let peer_list = if supports {
            let Some(list) = decode_endpoint_dbd(payload) else {
                return;
            };
            list
        } else {
            let Some(list) = decode_dbd_summary(payload) else {
                return;
            };
            list.into_iter().map(|(o, i, s)| (o, i, s, false)).collect()
        };
        let peer_map: HashMap<_, _> = peer_list
            .into_iter()
            .map(|(o, i, s, has)| (o, (i, s, has)))
            .collect();
        let to_send: Vec<_> = self
            .lsdb
            .values()
            .filter(|e| {
                peer_map.get(&e.origin).is_none_or(|&(i, s, has)| {
                    (e.incarnation, e.seq) > (i, s)
                        || (supports
                            && (e.incarnation, e.seq) == (i, s)
                            && !e.endpoints.is_empty()
                            && !has)
                })
            })
            .map(|e| self.payload_for_peer(e, cid))
            .collect();
        for raw in to_send {
            let frame = RawFrame {
                kind: FrameKind::Lsa,
                flags: 0,
                ttl: 1,
                hops: 0,
                conv_id: 0,
                seq: 0,
                deadline_ms: 0,
                route: String::new(),
                payload: raw,
            };
            self.stats.gossip_tx = self.stats.gossip_tx.saturating_add(1);
            self.send_frame_to_cid(cid, &frame);
        }
    }

    pub(super) fn handle_lsa(&mut self, from_peer: u16, payload: &[u8]) {
        self.stats.gossip_rx = self.stats.gossip_rx.saturating_add(1);
        let Some(mut decoded) = decode_lsa(payload) else {
            return;
        };
        if !decoded.endpoints.is_empty()
            && !self
                .peer_to_conn
                .get(&from_peer)
                .is_some_and(|&cid| self.peer_supports_endpoints(cid))
        {
            return;
        }
        if decoded.origin == self.my_id {
            if (decoded.incarnation, decoded.seq) > (self.my_incarnation, self.my_lsa_seq) {
                self.my_incarnation = decoded.incarnation.saturating_add(1);
                self.mark_my_lsa_dirty();
            }
            return;
        }
        decoded.neighbors.sort_unstable();
        decoded.neighbors.dedup();
        if let Some(prev) = self.lsdb.get(&decoded.origin)
            && !should_accept_lsa(prev, &decoded)
        {
            return;
        }
        decoded.endpoints.sort();
        decoded.endpoints.dedup();
        let origin = decoded.origin;
        self.lsdb.insert(
            origin,
            LsaEntry {
                origin,
                incarnation: decoded.incarnation,
                seq: decoded.seq,
                neighbors: decoded.neighbors,
                routes: decoded.routes,
                endpoints: decoded.endpoints,
                raw_payload: payload.to_vec(),
            },
        );
        self.ls_dirty = true;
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
        self.ls_dirty = false;
        self.last_spf = Instant::now();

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

        // Clear only previously visited slots in O(visited).
        for &v in &self.bfs_visited {
            let idx = usize::from(v);
            if idx < self.bfs_dist.len() {
                self.bfs_dist[idx] = BFS_UNVISITED;
                self.bfs_fh[idx] = BFS_NO_FIRST_HOP;
            }
        }
        self.bfs_visited.clear();
        self.bfs_queue.clear();

        let me = usize::from(self.my_id);
        self.bfs_dist[me] = 0;
        self.bfs_fh[me] = BFS_NO_FIRST_HOP;
        self.bfs_visited.push(self.my_id);
        self.bfs_queue.push_back(self.my_id);

        while let Some(u) = self.bfs_queue.pop_front() {
            let u_idx = usize::from(u);
            let d = self.bfs_dist[u_idx];
            let fh = self.bfs_fh[u_idx];
            let Some(lsa_u) = self.lsdb.get(&u) else {
                continue;
            };
            for &v in &lsa_u.neighbors {
                let v_idx = usize::from(v);
                if v_idx >= self.bfs_dist.len() || self.bfs_dist[v_idx] != BFS_UNVISITED {
                    continue;
                }
                if u == self.my_id && !self.peer_to_conn.contains_key(&v) {
                    continue;
                }
                let symmetric = self
                    .lsdb
                    .get(&v)
                    .is_some_and(|lv| lv.neighbors.binary_search(&u).is_ok());
                if !symmetric {
                    continue;
                }
                self.bfs_dist[v_idx] = d.saturating_add(1);
                self.bfs_fh[v_idx] = if fh == BFS_NO_FIRST_HOP {
                    u32::from(v)
                } else {
                    fh
                };
                self.bfs_visited.push(v);
                self.bfs_queue.push_back(v);
            }
        }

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
    }

    pub(super) fn flush_ls_updates(&mut self, force: bool) {
        if let Some(since) = self.my_lsa_dirty_since
            && (force || since.elapsed() >= Duration::from_millis(LSA_COALESCE_MS))
        {
            self.originate_my_lsa(None);
        }
        if self.ls_dirty {
            let spf_ready =
                force || self.last_spf.elapsed() >= Duration::from_millis(SPF_COALESCE_MS);
            if spf_ready {
                self.recompute_ls_routes();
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
                Value::Int(i64::try_from(self.best_routes.len()).unwrap_or(i64::MAX)),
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
        let mut rows: Vec<(&String, &BestRoute)> = self.best_routes.iter().collect();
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
