//! Transport-neutral mesh transit engine. The host owns all connections and I/O.

mod checkpoint;
mod control;
mod transit;

pub use checkpoint::CheckpointError;

use crate::protocol::{FrameDecoder, FrameKind, ProtoError, RawFrame, encode_raw_frame};
use crate::routing::ExtendedLsaData;
use std::cell::RefCell;
use std::collections::HashMap;

#[cfg(test)]
#[path = "relay_test.rs"]
mod tests;

/// A host connection identity. Increment `generation` whenever a slot is reused.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub struct ConnectionId {
    pub slot: u64,
    pub generation: u64,
}

/// A request for the host to write a complete binary frame or close a connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Send {
        connection: ConnectionId,
        bytes: Vec<u8>,
    },
    Close {
        connection: ConnectionId,
    },
}

/// Error from a host lifecycle or frame operation.
#[derive(Debug, PartialEq, Eq)]
pub enum RelayError {
    UnknownConnection,
    SlotInUse,
    StaleGeneration,
    InvalidPeer,
    Protocol(ProtoError),
}
impl From<ProtoError> for RelayError {
    fn from(value: ProtoError) -> Self {
        Self::Protocol(value)
    }
}

#[derive(Clone, Copy)]
enum Role {
    Pending,
    Dialing(u16),
    Mesh(u16),
}
struct Connection {
    decoder: FrameDecoder,
    role: Role,
    endpoints: bool,
    names: bool,
    next_conv: u32,
}
#[derive(Clone, Copy)]
struct Splice {
    other: ConnectionId,
    conv: u32,
    initiator: bool,
}

/// Stateful relay; `incarnation` must increase when a node starts afresh.
pub struct Relay {
    node_id: u16,
    incarnation: u64,
    seq: u64,
    conns: HashMap<ConnectionId, Connection>,
    generations: HashMap<u64, u64>,
    peers: HashMap<u16, ConnectionId>,
    lsdb: HashMap<u16, ExtendedLsaData>,
    splices: HashMap<(ConnectionId, u32), Splice>,
    actions: Vec<Action>,
    endpoints: Vec<String>,
    route_cache: RefCell<Option<HashMap<String, u16>>>,
}
impl Relay {
    pub fn new(node_id: u16, incarnation: u64) -> Self {
        let mut relay = Self {
            node_id,
            incarnation,
            seq: 0,
            conns: HashMap::new(),
            generations: HashMap::new(),
            peers: HashMap::new(),
            lsdb: HashMap::new(),
            splices: HashMap::new(),
            actions: Vec::new(),
            endpoints: Vec::new(),
            route_cache: RefCell::new(None),
        };
        relay.originate();
        relay
    }
    /// Register an accepted connection (`None`) or an outgoing connection to a known peer.
    ///
    /// # Errors
    /// Returns an error if the slot is occupied, the generation is stale, or the peer is this node.
    pub fn connect(&mut self, id: ConnectionId, peer: Option<u16>) -> Result<(), RelayError> {
        if self.conns.keys().any(|existing| existing.slot == id.slot) {
            return Err(RelayError::SlotInUse);
        }
        if self
            .generations
            .get(&id.slot)
            .is_some_and(|&g| id.generation <= g)
        {
            return Err(RelayError::StaleGeneration);
        }
        if peer == Some(self.node_id) {
            return Err(RelayError::InvalidPeer);
        }
        self.generations.insert(id.slot, id.generation);
        self.conns.insert(
            id,
            Connection {
                decoder: FrameDecoder::default(),
                role: peer.map_or(Role::Pending, Role::Dialing),
                endpoints: false,
                names: false,
                next_conv: peer.map_or(1, |p| if self.node_id < p { 1 } else { 2 }),
            },
        );
        if peer.is_some() {
            self.hello(id);
        }
        Ok(())
    }
    /// Deliver arbitrary binary fragments. Protocol errors close the offending connection.
    ///
    /// # Errors
    /// Returns an error for an unknown connection or malformed wire frame.
    pub fn input(&mut self, id: ConnectionId, bytes: &[u8]) -> Result<(), RelayError> {
        self.conns
            .get_mut(&id)
            .ok_or(RelayError::UnknownConnection)?
            .decoder
            .push(bytes);
        while let Some(c) = self.conns.get_mut(&id) {
            let frame = c.decoder.next_frame();
            match frame {
                Ok(Some(frame)) => self.handle(id, frame),
                Ok(None) => {
                    if let Err(error) = c.decoder.validate_partial() {
                        self.drop_connection(id, true);
                        return Err(error.into());
                    }
                    break;
                }
                Err(error) => {
                    self.drop_connection(id, true);
                    return Err(error.into());
                }
            }
        }
        Ok(())
    }
    /// Notify the relay that the host connection has closed.
    ///
    /// # Errors
    /// Returns an error if the connection is unknown.
    pub fn close(&mut self, id: ConnectionId) -> Result<(), RelayError> {
        if !self.conns.contains_key(&id) {
            return Err(RelayError::UnknownConnection);
        }
        self.drop_connection(id, false);
        Ok(())
    }
    /// Drain actions in wire order. The host must deliver each send before a later close.
    pub fn take_actions(&mut self) -> Vec<Action> {
        std::mem::take(&mut self.actions)
    }
    /// Number of active bidirectional transit conversations.
    pub fn active_splices(&self) -> usize {
        self.splices.len() / 2
    }
    /// Set locally advertised endpoints, validating the production wire constraints.
    ///
    /// # Errors
    /// Returns an error if the endpoints exceed the wire limit or are invalid.
    pub fn set_endpoints(&mut self, mut endpoints: Vec<String>) -> Result<(), RelayError> {
        if endpoints.len() > crate::routing::MAX_LSA_ENDPOINTS
            || !endpoints
                .iter()
                .all(|e| crate::routing::valid_mesh_endpoint(e))
        {
            return Err(RelayError::InvalidPeer);
        }
        endpoints.sort();
        endpoints.dedup();
        if endpoints != self.endpoints {
            self.endpoints = endpoints;
            self.originate();
        }
        Ok(())
    }
    fn send(&mut self, id: ConnectionId, frame: &RawFrame) {
        let mut bytes = Vec::new();
        if encode_raw_frame(frame, &mut bytes).is_ok() {
            self.actions.push(Action::Send {
                connection: id,
                bytes,
            });
        }
    }
    fn frame(kind: FrameKind, payload: Vec<u8>) -> RawFrame {
        RawFrame {
            kind,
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
    fn drop_connection(&mut self, id: ConnectionId, request_close: bool) {
        let Some(conn) = self.conns.remove(&id) else {
            return;
        };
        if !request_close {
            // The host has already lost this connection; writes queued for it cannot be delivered.
            self.actions.retain(
                |action| !matches!(action, Action::Send { connection, .. } if *connection == id),
            );
        }
        if request_close {
            self.actions.push(Action::Close { connection: id });
        }
        let keys: Vec<_> = self
            .splices
            .keys()
            .filter(|(cid, _)| *cid == id)
            .copied()
            .collect();
        for key in keys {
            if let Some(sp) = self.splices.remove(&key) {
                self.splices.remove(&(sp.other, sp.conv));
                if sp.initiator {
                    let mut cancel = Self::frame(FrameKind::Cancel, Vec::new());
                    cancel.conv_id = sp.conv;
                    self.send(sp.other, &cancel);
                } else {
                    self.error(sp.other, sp.conv, 0, "peer_disconnected");
                }
            }
        }
        if let Role::Mesh(peer) = conn.role
            && self.peers.get(&peer) == Some(&id)
        {
            self.peers.remove(&peer);
            self.originate();
        }
    }
    fn handle(&mut self, id: ConnectionId, frame: RawFrame) {
        let Some(role) = self.conns.get(&id).map(|c| c.role) else {
            return;
        };
        match role {
            Role::Pending | Role::Dialing(_) => self.handshake(id, role, &frame),
            Role::Mesh(peer) => match frame.kind {
                FrameKind::Lsa => self.lsa(id, peer, &frame.payload),
                FrameKind::Dbd => self.dbd(id, &frame.payload),
                FrameKind::Open => self.open(id, frame),
                FrameKind::Send
                | FrameKind::Item
                | FrameKind::Done
                | FrameKind::Error
                | FrameKind::Cancel
                | FrameKind::WindowUpdate => self.forward(id, frame),
                FrameKind::Ping => {
                    let mut pong = Self::frame(FrameKind::Pong, Vec::new());
                    pong.seq = frame.seq;
                    self.send(id, &pong);
                }
                FrameKind::Hello | FrameKind::Pong => {}
            },
        }
    }
}
