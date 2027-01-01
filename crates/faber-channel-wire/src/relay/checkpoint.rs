//! Bounded, deterministic snapshots of host-owned relay state.
use super::{Connection, ConnectionId, Relay, Role, Splice};
use crate::protocol::FrameDecoder;
use crate::routing::{ExtendedLsaData, decode_extended_lsa, decode_lsa, encode_extended_lsa};
use std::collections::HashMap;

#[cfg(test)]
#[path = "checkpoint_test.rs"]
mod tests;

const MAGIC_V1: &[u8; 8] = b"FREL\x01\0\0\0";
const MAGIC_V2: &[u8; 8] = b"FREL\x02\0\0\0";
const MAX_SNAPSHOT: usize = 64 * 1024 * 1024;

/// Checkpoint creation or validation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointError {
    /// The host must drain and account for all actions before saving.
    PendingActions,
    /// The state or encoded checkpoint exceeds its bounds.
    TooLarge,
    /// The checkpoint is malformed, unsupported, or internally inconsistent.
    Invalid,
}
impl std::fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "relay checkpoint: {self:?}")
    }
}
impl std::error::Error for CheckpointError {}

type Result<T> = std::result::Result<T, CheckpointError>;
struct Writer(Vec<u8>);
impl Writer {
    fn bytes(&mut self, bytes: &[u8]) -> Result<()> {
        if self
            .0
            .len()
            .checked_add(bytes.len())
            .is_none_or(|n| n > MAX_SNAPSHOT)
        {
            return Err(CheckpointError::TooLarge);
        }
        self.0.extend_from_slice(bytes);
        Ok(())
    }
    fn u8(&mut self, n: u8) -> Result<()> {
        self.bytes(&[n])
    }
    fn u16(&mut self, n: u16) -> Result<()> {
        self.bytes(&n.to_le_bytes())
    }
    fn u32(&mut self, n: u32) -> Result<()> {
        self.bytes(&n.to_le_bytes())
    }
    fn u64(&mut self, n: u64) -> Result<()> {
        self.bytes(&n.to_le_bytes())
    }
    fn count(&mut self, n: usize) -> Result<()> {
        self.u32(u32::try_from(n).map_err(|_| CheckpointError::TooLarge)?)
    }
    fn blob(&mut self, bytes: &[u8]) -> Result<()> {
        self.count(bytes.len())?;
        self.bytes(bytes)
    }
    fn id(&mut self, id: ConnectionId) -> Result<()> {
        self.u64(id.slot)?;
        self.u64(id.generation)
    }
}
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(CheckpointError::Invalid)?;
        let out = self
            .bytes
            .get(self.pos..end)
            .ok_or(CheckpointError::Invalid)?;
        self.pos = end;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(
            self.take(2)?
                .try_into()
                .map_err(|_| CheckpointError::Invalid)?,
        ))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?
                .try_into()
                .map_err(|_| CheckpointError::Invalid)?,
        ))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| CheckpointError::Invalid)?,
        ))
    }
    fn count(&mut self, min: usize) -> Result<usize> {
        let count = self.u32()? as usize;
        if count > (self.bytes.len() - self.pos) / min {
            return Err(CheckpointError::Invalid);
        }
        Ok(count)
    }
    fn blob(&mut self) -> Result<&'a [u8]> {
        let n = self.u32()? as usize;
        self.take(n)
    }
    fn id(&mut self) -> Result<ConnectionId> {
        Ok(ConnectionId {
            slot: self.u64()?,
            generation: self.u64()?,
        })
    }
    fn boolean(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(CheckpointError::Invalid),
        }
    }
}
impl Relay {
    /// Save state only after draining all actions.
    ///
    /// The host must durably publish the resulting state and account for delivery
    /// atomically with its event processing. Ambiguous sends must not be replayed
    /// automatically: checkpointing alone provides neither delivery nor exactly-once execution.
    ///
    /// # Errors
    /// Returns an error for undrained actions, oversized, or invalid state.
    pub fn checkpoint(&self) -> Result<Vec<u8>> {
        if !self.actions.is_empty() {
            return Err(CheckpointError::PendingActions);
        }
        let mut w = Writer(Vec::new());
        w.bytes(MAGIC_V2)?;
        w.u16(self.node_id)?;
        w.u64(self.incarnation)?;
        w.u64(self.seq)?;
        let mut generations: Vec<_> = self.generations.iter().collect();
        generations.sort_unstable_by_key(|(slot, _)| **slot);
        w.count(generations.len())?;
        for (&slot, &generation) in generations {
            w.u64(slot)?;
            w.u64(generation)?;
        }
        let mut lsas: Vec<_> = self.lsdb.values().collect();
        lsas.sort_unstable_by_key(|l| l.base.origin);
        w.count(lsas.len())?;
        for l in lsas {
            if l.base.origin == self.node_id && l.names_record.is_some() {
                return Err(CheckpointError::Invalid);
            }
            let bytes = encode_extended_lsa(l).ok_or(CheckpointError::Invalid)?;
            if decode_extended_lsa(&bytes).as_ref() != Some(l) {
                return Err(CheckpointError::Invalid);
            }
            w.blob(&bytes)?;
        }
        let mut conns: Vec<_> = self.conns.iter().collect();
        conns.sort_unstable_by_key(|(id, _)| **id);
        w.count(conns.len())?;
        for (&id, c) in conns {
            if (c.names && !c.endpoints) || (c.endpoints && !matches!(c.role, Role::Mesh(_))) {
                return Err(CheckpointError::Invalid);
            }
            w.id(id)?;
            match c.role {
                Role::Pending => {
                    w.u8(0)?;
                    w.u16(0)?;
                }
                Role::Dialing(p) => {
                    w.u8(1)?;
                    w.u16(p)?;
                }
                Role::Mesh(p) => {
                    w.u8(2)?;
                    w.u16(p)?;
                }
            }
            w.u8(u8::from(c.endpoints))?;
            w.u8(u8::from(c.names))?;
            w.u32(c.next_conv)?;
            w.blob(c.decoder.pending_bytes())?;
        }
        let mut splices: Vec<_> = self.splices.iter().collect();
        splices.sort_unstable_by_key(|(key, _)| **key);
        w.count(splices.len())?;
        for (&(id, conv), sp) in splices {
            w.id(id)?;
            w.u32(conv)?;
            w.id(sp.other)?;
            w.u32(sp.conv)?;
            w.u8(u8::from(sp.initiator))?;
        }
        Ok(w.0)
    }
    /// Restore validated relay state. Reattach only the same live connection identities.
    ///
    /// The host must reject stale state and preserve ordering and delivery records;
    /// restoration does not authorize replay of work whose outcome is ambiguous.
    ///
    /// # Errors
    /// Returns an error for oversized, malformed, or inconsistent checkpoints.
    pub fn restore(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_SNAPSHOT {
            return Err(CheckpointError::TooLarge);
        }
        let mut r = Reader { bytes, pos: 0 };
        let magic = r.take(MAGIC_V2.len())?;
        let version = if magic == MAGIC_V1 {
            1u8
        } else if magic == MAGIC_V2 {
            2u8
        } else {
            return Err(CheckpointError::Invalid);
        };
        let node_id = r.u16()?;
        let incarnation = r.u64()?;
        let seq = r.u64()?;
        let mut generations = HashMap::new();
        for _ in 0..r.count(16)? {
            let slot = r.u64()?;
            let generation = r.u64()?;
            if generations.insert(slot, generation).is_some() {
                return Err(CheckpointError::Invalid);
            }
        }
        let mut lsdb = HashMap::new();
        for _ in 0..r.count(4)? {
            let blob = r.blob()?;
            let l = if version == 1 {
                let base = decode_lsa(blob).ok_or(CheckpointError::Invalid)?;
                ExtendedLsaData {
                    base,
                    names_record: None,
                }
            } else {
                decode_extended_lsa(blob).ok_or(CheckpointError::Invalid)?
            };
            if l.base.neighbors.windows(2).any(|w| w[0] >= w[1])
                || l.base.endpoints.windows(2).any(|w| w[0] >= w[1])
                || lsdb.insert(l.base.origin, l).is_some()
            {
                return Err(CheckpointError::Invalid);
            }
        }
        let mut conns = HashMap::new();
        let mut peers = HashMap::new();
        let min_conn = if version == 1 { 28 } else { 29 };
        for _ in 0..r.count(min_conn)? {
            let id = r.id()?;
            let tag = r.u8()?;
            let peer = r.u16()?;
            let endpoints = r.boolean()?;
            let names = if version == 1 { false } else { r.boolean()? };
            let next_conv = r.u32()?;
            let decoder =
                FrameDecoder::from_partial(r.blob()?).map_err(|_| CheckpointError::Invalid)?;
            if names && !endpoints {
                return Err(CheckpointError::Invalid);
            }
            let role = match tag {
                0 if peer == 0 && !endpoints && !names && next_conv == 1 => Role::Pending,
                1 if peer != node_id && !endpoints && !names => Role::Dialing(peer),
                2 if peer != node_id => {
                    if peers.insert(peer, id).is_some() {
                        return Err(CheckpointError::Invalid);
                    }
                    Role::Mesh(peer)
                }
                _ => return Err(CheckpointError::Invalid),
            };
            if next_conv == 0
                || generations.get(&id.slot) != Some(&id.generation)
                || conns
                    .insert(
                        id,
                        Connection {
                            decoder,
                            role,
                            endpoints,
                            names,
                            next_conv,
                        },
                    )
                    .is_some()
            {
                return Err(CheckpointError::Invalid);
            }
            if !matches!(role, Role::Pending) && next_conv % 2 != u32::from(node_id < peer) {
                return Err(CheckpointError::Invalid);
            }
        }
        let mut splices = HashMap::new();
        for _ in 0..r.count(41)? {
            let id = r.id()?;
            let conv = r.u32()?;
            let other = r.id()?;
            let other_conv = r.u32()?;
            let initiator = r.boolean()?;
            if id == other
                || conv == 0
                || other_conv == 0
                || !conns
                    .get(&id)
                    .is_some_and(|c| matches!(c.role, Role::Mesh(_)))
                || !conns
                    .get(&other)
                    .is_some_and(|c| matches!(c.role, Role::Mesh(_)))
                || splices
                    .insert(
                        (id, conv),
                        Splice {
                            other,
                            conv: other_conv,
                            initiator,
                        },
                    )
                    .is_some()
            {
                return Err(CheckpointError::Invalid);
            }
            if !initiator {
                let Some(Connection {
                    role: Role::Mesh(peer),
                    ..
                }) = conns.get(&id)
                else {
                    return Err(CheckpointError::Invalid);
                };
                if conv % 2 != u32::from(node_id < *peer) {
                    return Err(CheckpointError::Invalid);
                }
            }
        }
        if r.pos != bytes.len() {
            return Err(CheckpointError::Invalid);
        }
        for (&(id, conv), sp) in &splices {
            if !splices.get(&(sp.other, sp.conv)).is_some_and(|back| {
                back.other == id && back.conv == conv && back.initiator != sp.initiator
            }) {
                return Err(CheckpointError::Invalid);
            }
        }
        let own = lsdb.get(&node_id).ok_or(CheckpointError::Invalid)?;
        let mut neighbors: Vec<_> = peers.keys().copied().collect();
        neighbors.sort_unstable();
        if own.base.incarnation != incarnation
            || own.base.seq != seq
            || own.base.neighbors != neighbors
            || !own.base.routes.is_empty()
            || own.names_record.is_some()
        {
            return Err(CheckpointError::Invalid);
        }
        let endpoints = own.base.endpoints.clone();
        Ok(Self {
            node_id,
            incarnation,
            seq,
            conns,
            generations,
            peers,
            lsdb,
            splices,
            actions: Vec::new(),
            endpoints,
            route_cache: std::cell::RefCell::new(None),
        })
    }
}
