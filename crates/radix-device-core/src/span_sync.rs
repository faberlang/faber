//! Pure accounting for cross-partition sync scopes and their entries.

use crate::runtime::{SpanSyncKind, SpanSyncStats};
use std::collections::BTreeMap;

/// Count, bytes and blocked time of one kind of sync, one entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Counters {
    pub(super) count: u64,
    pub(super) bytes: u64,
    pub(super) peer_bytes: u64,
    pub(super) cluster_peer_bytes: u64,
    pub(super) blocked_ns: u64,
}

impl Counters {
    fn add(
        &mut self,
        count: u64,
        bytes: u64,
        peer_bytes: u64,
        cluster_peer_bytes: u64,
        blocked_ns: u64,
    ) {
        self.count = self.count.saturating_add(count);
        self.bytes = self.bytes.saturating_add(bytes);
        self.peer_bytes = self.peer_bytes.saturating_add(peer_bytes);
        self.cluster_peer_bytes = self.cluster_peer_bytes.saturating_add(cluster_peer_bytes);
        self.blocked_ns = self.blocked_ns.saturating_add(blocked_ns);
    }

    fn is_empty(self) -> bool {
        self.count == 0 && self.bytes == 0 && self.blocked_ns == 0
    }
}

/// Active sync scope tracking both kind and whether any transfer moved bytes,
/// so nested scopes never clobber an enclosing scope's state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ActiveSync {
    pub(super) kind: SpanSyncKind,
    pub(super) moved: bool,
}

/// A nested sync temporarily replaces the active counter scope. Returning
/// the completed scope separately preserves the enclosing scope unchanged.
pub(super) struct SyncFrame(Option<ActiveSync>);

impl SyncFrame {
    pub(super) fn enter(ledger: &mut SyncLedger, kind: SpanSyncKind) -> Self {
        Self(ledger.active.replace(ActiveSync { kind, moved: false }))
    }

    pub(super) fn finish(self, ledger: &mut SyncLedger) -> Option<ActiveSync> {
        std::mem::replace(&mut ledger.active, self.0)
    }
}

/// The entry attribution for fault runs is local to their combine scope.
pub(super) struct EntryFrame(String);

impl EntryFrame {
    pub(super) fn enter(ledger: &SyncLedger) -> Self {
        Self(ledger.entry.clone())
    }

    pub(super) fn finish(self, ledger: &mut SyncLedger) {
        ledger.entry = self.0;
    }
}

/// Per-entry sync counters plus the entry and scope the next transfer
/// belongs to. Transfers only report while a scope is active.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SyncLedger {
    entry: String,
    active: Option<ActiveSync>,
    rows: BTreeMap<String, [Counters; SpanSyncKind::ALL.len()]>,
}

impl SyncLedger {
    pub(super) fn new() -> Self {
        Self {
            entry: String::new(),
            active: None,
            rows: BTreeMap::new(),
        }
    }

    pub(super) fn entry(&self) -> &str {
        &self.entry
    }

    pub(super) fn begin_entry(&mut self, entry: &str) {
        self.entry.clear();
        self.entry.push_str(entry);
    }

    pub(super) fn set_entry(&mut self, entry: &str) {
        self.entry.clear();
        self.entry.push_str(entry);
    }

    /// A transfer inside an active scope marks it as moved and counts one
    /// sync of its kind. Outside a scope it counts nothing.
    pub(super) fn transfer(&mut self, bytes: u64, peer_bytes: u64, cluster_peer_bytes: u64) {
        let Some(sync) = self.active.as_mut() else {
            return;
        };
        sync.moved = true;
        let kind = sync.kind;
        self.count(kind, 1, bytes, peer_bytes, cluster_peer_bytes, 0);
    }

    /// Record an aggregated `O(P)` collective inside an active sync scope.
    pub(super) fn collective(
        &mut self,
        count: u64,
        bytes: u64,
        peer_bytes: u64,
        cluster_peer_bytes: u64,
    ) {
        let Some(sync) = self.active.as_mut() else {
            return;
        };
        sync.moved = true;
        let kind = sync.kind;
        self.count(kind, count, bytes, peer_bytes, cluster_peer_bytes, 0);
    }

    pub(super) fn count(
        &mut self,
        kind: SpanSyncKind,
        count: u64,
        bytes: u64,
        peer_bytes: u64,
        cluster_peer_bytes: u64,
        blocked_ns: u64,
    ) {
        self.rows.entry(self.entry.clone()).or_default()[kind as usize].add(
            count,
            bytes,
            peer_bytes,
            cluster_peer_bytes,
            blocked_ns,
        );
    }

    pub(super) fn rows(
        &self,
    ) -> impl Iterator<Item = (&str, &[Counters; SpanSyncKind::ALL.len()])> {
        self.rows.iter().map(|(name, row)| (name.as_str(), row))
    }

    #[cfg(test)]
    pub(super) fn row(&self, entry: &str) -> Option<&[Counters; SpanSyncKind::ALL.len()]> {
        self.rows.get(entry)
    }
}

/// The per-kind rows of `counters`, kinds with no sync left out.
pub(super) fn rows(counters: &[Counters; SpanSyncKind::ALL.len()]) -> Vec<SpanSyncStats> {
    SpanSyncKind::ALL
        .iter()
        .zip(counters)
        .filter(|(_, c)| !c.is_empty())
        .map(|(kind, c)| SpanSyncStats {
            kind: *kind,
            count: c.count,
            bytes: c.bytes,
            peer_bytes: c.peer_bytes,
            cluster_peer_bytes: c.cluster_peer_bytes,
            blocked_ns: c.blocked_ns,
        })
        .collect()
}

#[cfg(test)]
#[path = "span_sync_proof_test.rs"]
mod proof_test;
