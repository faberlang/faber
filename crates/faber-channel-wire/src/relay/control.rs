use super::{ConnectionId, Relay, Role};
use crate::protocol::{FrameKind, RawFrame, Value, decode_value, encode_value_vec};
use crate::routing::{
    decode_dbd_summary, decode_endpoint_dbd, decode_lsa, encode_dbd_summary, encode_endpoint_dbd,
    encode_lsa, encode_lsa_with_endpoints, should_accept_lsa,
};
use std::collections::HashMap;

impl Relay {
    pub(super) fn hello(&mut self, id: ConnectionId) {
        let payload = encode_value_vec(&Value::Map(vec![
            ("kind".into(), Value::Str("mesh".into())),
            ("lsa_endpoints".into(), Value::Int(1)),
            ("node_id".into(), Value::Int(i64::from(self.node_id))),
        ]));
        self.send(id, &Self::frame(FrameKind::Hello, payload));
    }
    pub(super) fn handshake(&mut self, id: ConnectionId, role: Role, frame: &RawFrame) {
        let value = decode_value(&frame.payload).unwrap_or(Value::Nil);
        let peer = value.get_i64("node_id").and_then(|n| u16::try_from(n).ok());
        if frame.kind != FrameKind::Hello
            || value.get_str("kind") != Some("mesh")
            || peer.is_none()
            || peer == Some(self.node_id)
            || matches!(role, Role::Dialing(expected) if Some(expected) != peer)
        {
            self.drop_connection(id, true);
            return;
        }
        let Some(peer) = peer else {
            return;
        };
        // Resolve simultaneous dials by node ID, matching native collision handling.
        if matches!(role, Role::Pending) {
            let dialing = self.conns.iter().find_map(|(&other, c)| {
                matches!(c.role, Role::Dialing(p) if p == peer).then_some(other)
            });
            if let Some(other) = dialing {
                if self.node_id < peer {
                    self.drop_connection(id, true);
                    return;
                }
                self.drop_connection(other, true);
            }
        }
        if let Some(old) = self.peers.get(&peer).copied().filter(|&old| old != id) {
            self.drop_connection(old, true);
        }
        if let Some(conn) = self.conns.get_mut(&id) {
            conn.role = Role::Mesh(peer);
            conn.endpoints = value.get_i64("lsa_endpoints") == Some(1);
            conn.next_conv = if self.node_id < peer { 1 } else { 2 };
        }
        self.peers.insert(peer, id);
        if matches!(role, Role::Pending) {
            self.hello(id);
        }
        self.originate();
        self.send_dbd(id);
    }
    pub(super) fn originate(&mut self) {
        self.route_cache.get_mut().take();
        self.seq = self.seq.saturating_add(1);
        let mut neighbors: Vec<_> = self.peers.keys().copied().collect();
        neighbors.sort_unstable();
        let payload = encode_lsa_with_endpoints(
            self.node_id,
            self.incarnation,
            self.seq,
            &neighbors,
            &[],
            &self.endpoints,
        )
        .unwrap_or_default();
        if let Some(lsa) = decode_lsa(&payload) {
            self.lsdb.insert(self.node_id, lsa);
            self.flood(self.node_id, None);
        }
    }
    fn payload(&self, origin: u16, id: ConnectionId) -> Option<Vec<u8>> {
        let lsa = self.lsdb.get(&origin)?;
        if self.conns.get(&id).is_some_and(|c| c.endpoints) {
            encode_lsa_with_endpoints(
                lsa.origin,
                lsa.incarnation,
                lsa.seq,
                &lsa.neighbors,
                &lsa.routes,
                &lsa.endpoints,
            )
        } else {
            Some(encode_lsa(
                lsa.origin,
                lsa.incarnation,
                lsa.seq,
                &lsa.neighbors,
                &lsa.routes,
            ))
        }
    }
    fn flood(&mut self, origin: u16, skip: Option<ConnectionId>) {
        let ids: Vec<_> = self
            .peers
            .values()
            .copied()
            .filter(|id| Some(*id) != skip)
            .collect();
        for id in ids {
            if let Some(payload) = self.payload(origin, id) {
                self.send(id, &Self::frame(FrameKind::Lsa, payload));
            }
        }
    }
    fn send_dbd(&mut self, id: ConnectionId) {
        let entries: Vec<_> = self
            .lsdb
            .values()
            .map(|e| (e.origin, e.incarnation, e.seq, !e.endpoints.is_empty()))
            .collect();
        let payload = if self.conns.get(&id).is_some_and(|c| c.endpoints) {
            encode_endpoint_dbd(&entries)
        } else {
            encode_dbd_summary(
                &entries
                    .iter()
                    .map(|&(o, i, s, _)| (o, i, s))
                    .collect::<Vec<_>>(),
            )
        };
        self.send(id, &Self::frame(FrameKind::Dbd, payload));
    }
    pub(super) fn dbd(&mut self, id: ConnectionId, payload: &[u8]) {
        let supports = self.conns.get(&id).is_some_and(|c| c.endpoints);
        let entries = if supports {
            decode_endpoint_dbd(payload)
        } else {
            decode_dbd_summary(payload)
                .map(|v| v.into_iter().map(|(o, i, s)| (o, i, s, false)).collect())
        };
        let Some(entries) = entries else {
            return;
        };
        let known: HashMap<_, _> = entries
            .into_iter()
            .map(|(o, i, s, e)| (o, (i, s, e)))
            .collect();
        let origins: Vec<_> = self
            .lsdb
            .values()
            .filter(|e| {
                known.get(&e.origin).is_none_or(|&(i, s, has)| {
                    (e.incarnation, e.seq) > (i, s)
                        || (supports
                            && (e.incarnation, e.seq) == (i, s)
                            && !e.endpoints.is_empty()
                            && !has)
                })
            })
            .map(|e| e.origin)
            .collect();
        for origin in origins {
            if let Some(payload) = self.payload(origin, id) {
                self.send(id, &Self::frame(FrameKind::Lsa, payload));
            }
        }
    }
    pub(super) fn lsa(&mut self, id: ConnectionId, _peer: u16, payload: &[u8]) {
        let Some(mut incoming) = decode_lsa(payload) else {
            return;
        };
        if !incoming.endpoints.is_empty() && !self.conns.get(&id).is_some_and(|c| c.endpoints) {
            return;
        }
        if incoming.origin == self.node_id {
            if (incoming.incarnation, incoming.seq) > (self.incarnation, self.seq) {
                self.incarnation = incoming.incarnation.saturating_add(1);
                self.originate();
            }
            return;
        }
        incoming.neighbors.sort_unstable();
        incoming.neighbors.dedup();
        if self
            .lsdb
            .get(&incoming.origin)
            .is_some_and(|old| !should_accept_lsa(old, &incoming))
        {
            return;
        }
        incoming.endpoints.sort();
        incoming.endpoints.dedup();
        let origin = incoming.origin;
        self.lsdb.insert(origin, incoming);
        self.route_cache.get_mut().take();
        self.flood(origin, Some(id));
    }
}
