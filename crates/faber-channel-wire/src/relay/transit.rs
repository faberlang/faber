use super::{ConnectionId, Relay, Role, Splice};
use crate::protocol::{DEFAULT_TTL, FLAG_END_STREAM, FrameKind, RawFrame, Value, encode_value_vec};
use crate::routing::splice_terminal;
use std::collections::{HashMap, VecDeque};

impl Relay {
    fn reachable(&self) -> HashMap<u16, (u32, Option<u16>)> {
        let cap = usize::from(
            self.lsdb
                .keys()
                .copied()
                .max()
                .unwrap_or(self.node_id)
                .max(self.node_id),
        ) + 1;
        let mut dist = vec![u32::MAX; cap];
        let mut first = vec![u32::MAX; cap];
        let mut visited = Vec::new();
        let mut queue = VecDeque::new();
        crate::routing::shortest_paths(
            self.node_id,
            |id| self.lsdb.get(&id).map(|lsa| lsa.base.neighbors.as_slice()),
            |id| self.peers.contains_key(&id),
            &mut dist,
            &mut first,
            &mut visited,
            &mut queue,
        );
        visited
            .into_iter()
            .map(|id| {
                let i = usize::from(id);
                (id, (dist[i], u16::try_from(first[i]).ok()))
            })
            .collect()
    }

    /// Reachable advertised endpoints as (origin, endpoint, hops, first hop).
    pub fn endpoints(&self) -> Vec<(u16, String, u32, u16)> {
        let reachable = self.reachable();
        let mut endpoints = Vec::new();
        for lsa in self.lsdb.values() {
            if let Some(&(hops, Some(first))) = reachable.get(&lsa.base.origin) {
                endpoints.extend(
                    lsa.base
                        .endpoints
                        .iter()
                        .map(|endpoint| (lsa.base.origin, endpoint.clone(), hops, first)),
                );
            }
        }
        endpoints.sort();
        endpoints
    }

    fn next_hop(&self, route: &str) -> Option<u16> {
        if self.route_cache.borrow().is_none() {
            let seen = self.reachable();
            let mut nodes: Vec<_> = self
                .lsdb
                .values()
                .filter_map(|lsa| {
                    let &(distance, Some(first)) = seen.get(&lsa.base.origin)? else {
                        return None;
                    };
                    Some((distance, lsa.base.origin, first, lsa))
                })
                .collect();
            nodes.sort_unstable_by_key(|&(distance, origin, _, _)| (distance, origin));
            let mut routes = HashMap::new();
            for (_, _, first, lsa) in nodes {
                for name in &lsa.base.routes {
                    routes.entry(name.clone()).or_insert(first);
                }
            }
            *self.route_cache.borrow_mut() = Some(routes);
        }
        self.route_cache
            .borrow()
            .as_ref()
            .and_then(|routes| routes.get(route).copied())
    }
    pub(super) fn error(&mut self, id: ConnectionId, conv: u32, hops: u8, msg: &str) {
        let mut frame = Self::frame(FrameKind::Error, encode_value_vec(&Value::Str(msg.into())));
        frame.flags = FLAG_END_STREAM;
        frame.ttl = DEFAULT_TTL;
        frame.conv_id = conv;
        frame.hops = hops;
        self.send(id, &frame);
    }
    pub(super) fn open(&mut self, id: ConnectionId, mut frame: RawFrame) {
        if frame.conv_id == 0 || self.splices.contains_key(&(id, frame.conv_id)) {
            // A duplicate cannot be rejected on the wire without terminating the old call.
            self.drop_connection(id, true);
            return;
        }
        if frame.ttl == 0 {
            self.error(id, frame.conv_id, frame.hops, "ttl_exceeded");
            return;
        }
        let Some(other) = self
            .next_hop(&frame.route)
            .and_then(|p| self.peers.get(&p).copied())
            .filter(|other| *other != id)
        else {
            self.error(id, frame.conv_id, frame.hops, "no_route");
            return;
        };
        let Some(connection) = self.conns.get_mut(&other) else {
            return;
        };
        let Role::Mesh(peer) = connection.role else {
            return;
        };
        let start = connection.next_conv;
        let mut conv = start;
        while self.splices.contains_key(&(other, conv)) {
            let next = conv.wrapping_add(2);
            conv = if next == 0 {
                if self.node_id < peer { 1 } else { 2 }
            } else {
                next
            };
            if conv == start {
                self.error(id, frame.conv_id, frame.hops, "no_route");
                return;
            }
        }
        let next = conv.wrapping_add(2);
        connection.next_conv = if next == 0 {
            if self.node_id < peer { 1 } else { 2 }
        } else {
            next
        };
        let incoming = frame.conv_id;
        self.splices.insert(
            (id, incoming),
            Splice {
                other,
                conv,
                initiator: true,
            },
        );
        self.splices.insert(
            (other, conv),
            Splice {
                other: id,
                conv: incoming,
                initiator: false,
            },
        );
        frame.conv_id = conv;
        frame.ttl -= 1;
        frame.hops = frame.hops.saturating_add(1);
        self.send(other, &frame);
    }
    pub(super) fn forward(&mut self, id: ConnectionId, mut frame: RawFrame) {
        let key = (id, frame.conv_id);
        let Some(sp) = self.splices.get(&key).copied() else {
            return;
        };
        if splice_terminal(frame.kind, frame.flags, sp.initiator) {
            self.splices.remove(&key);
            self.splices.remove(&(sp.other, sp.conv));
        }
        frame.conv_id = sp.conv;
        self.send(sp.other, &frame);
    }
}
