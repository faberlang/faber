use super::{ConnectionId, Relay, Role};
use crate::protocol::{FrameKind, RawFrame, Value, decode_value, encode_value_vec};
use crate::routing::{
    ExtendedDbdEntry, ExtendedLsaData, LsaData, decode_dbd_summary, decode_endpoint_dbd,
    decode_extended_dbd, decode_extended_lsa, encode_extended_lsa, merge_extended_lsa,
    peer_needs_extended_lsa, project_extended_dbd, project_extended_lsa,
};
use std::collections::HashMap;

impl Relay {
    pub(super) fn hello(&mut self, id: ConnectionId) {
        let payload = encode_value_vec(&Value::Map(vec![
            ("kind".into(), Value::Str("mesh".into())),
            ("lsa_endpoints".into(), Value::Int(1)),
            ("lsa_names".into(), Value::Int(1)),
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
            let endpoints = value.get_i64("lsa_endpoints") == Some(1);
            conn.role = Role::Mesh(peer);
            conn.endpoints = endpoints;
            conn.names = endpoints && value.get_i64("lsa_names") == Some(1);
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
        let lsa = ExtendedLsaData {
            base: LsaData {
                origin: self.node_id,
                incarnation: self.incarnation,
                seq: self.seq,
                neighbors,
                routes: Vec::new(),
                endpoints: self.endpoints.clone(),
            },
            names_record: None,
        };
        if encode_extended_lsa(&lsa).is_some() {
            self.lsdb.insert(self.node_id, lsa);
            self.flood(self.node_id, None);
        }
    }
    fn payload(&self, origin: u16, id: ConnectionId) -> Option<Vec<u8>> {
        let lsa = self.lsdb.get(&origin)?;
        let (endpoints, names) = self
            .conns
            .get(&id)
            .map_or((false, false), |c| (c.endpoints, c.names));
        project_extended_lsa(lsa, endpoints, names)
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
        let (endpoints, names) = self
            .conns
            .get(&id)
            .map_or((false, false), |c| (c.endpoints, c.names));
        let entries: Vec<_> = self
            .lsdb
            .values()
            .map(|e| ExtendedDbdEntry {
                origin: e.base.origin,
                incarnation: e.base.incarnation,
                seq: e.base.seq,
                has_endpoints: !e.base.endpoints.is_empty(),
                has_names: e.names_record.is_some(),
            })
            .collect();
        let payload = project_extended_dbd(&entries, endpoints, names);
        self.send(id, &Self::frame(FrameKind::Dbd, payload));
    }
    pub(super) fn dbd(&mut self, id: ConnectionId, payload: &[u8]) {
        let (endpoints, names) = self
            .conns
            .get(&id)
            .map_or((false, false), |c| (c.endpoints, c.names));
        let entries = if endpoints && names {
            decode_extended_dbd(payload)
        } else if endpoints {
            decode_endpoint_dbd(payload).map(|v| {
                v.into_iter()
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
            })
        } else {
            decode_dbd_summary(payload).map(|v| {
                v.into_iter()
                    .map(|(origin, incarnation, seq)| ExtendedDbdEntry {
                        origin,
                        incarnation,
                        seq,
                        has_endpoints: false,
                        has_names: false,
                    })
                    .collect()
            })
        };
        let Some(entries) = entries else {
            return;
        };
        let known: HashMap<u16, ExtendedDbdEntry> =
            entries.into_iter().map(|e| (e.origin, e)).collect();
        let origins: Vec<_> = self
            .lsdb
            .values()
            .filter(|entry| {
                peer_needs_extended_lsa(
                    entry,
                    known.get(&entry.base.origin).copied(),
                    endpoints,
                    names,
                )
            })
            .map(|entry| entry.base.origin)
            .collect();
        for origin in origins {
            if let Some(payload) = self.payload(origin, id) {
                self.send(id, &Self::frame(FrameKind::Lsa, payload));
            }
        }
    }
    pub(super) fn lsa(&mut self, id: ConnectionId, _peer: u16, payload: &[u8]) {
        let Some(mut incoming) = decode_extended_lsa(payload) else {
            return;
        };
        let (endpoints, names) = self
            .conns
            .get(&id)
            .map_or((false, false), |c| (c.endpoints, c.names));
        if (!incoming.base.endpoints.is_empty() && !endpoints)
            || (incoming.names_record.is_some() && !names)
        {
            return;
        }
        if incoming.base.origin == self.node_id {
            if (incoming.base.incarnation, incoming.base.seq) > (self.incarnation, self.seq) {
                self.incarnation = incoming.base.incarnation.saturating_add(1);
                self.originate();
            }
            return;
        }
        incoming.base.neighbors.sort_unstable();
        incoming.base.neighbors.dedup();
        incoming.base.endpoints.sort();
        incoming.base.endpoints.dedup();
        let origin = incoming.base.origin;
        let accepted = match self.lsdb.get(&origin) {
            Some(old) => {
                let Some(merged) = merge_extended_lsa(old, &incoming) else {
                    return;
                };
                merged
            }
            None => incoming,
        };
        self.lsdb.insert(origin, accepted);
        self.route_cache.get_mut().take();
        self.flood(origin, Some(id));
    }
}
