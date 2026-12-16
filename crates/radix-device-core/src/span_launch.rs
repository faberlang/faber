//! Pure bookkeeping for logical launch IDs and pending physical IDs.
use super::LaunchMode;
use crate::runtime::{LaunchId, SpanEntryStats, SpanStats};
use std::collections::{BTreeMap, BTreeSet};

/// Sequential private share encoding. A failed driver call drops the pending
/// frame; only a successful call advances to the next nonempty share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ShareSequence<'a> {
    shares: &'a [(u64, u64)],
    next: usize,
}

pub(super) enum ShareNext<'a> {
    Request {
        child: usize,
        first: u64,
        end: u64,
        pending: PendingShare<'a>,
    },
    Complete,
}

pub(super) struct PendingShare<'a>(ShareSequence<'a>);

impl<'a> ShareSequence<'a> {
    pub(super) fn new(shares: &'a [(u64, u64)]) -> Self {
        Self { shares, next: 0 }
    }

    pub(super) fn next(mut self) -> ShareNext<'a> {
        while let Some(&(first, end)) = self.shares.get(self.next) {
            let child = self.next;
            self.next += 1;
            if first != end {
                return ShareNext::Request {
                    child,
                    first,
                    end,
                    pending: PendingShare(self),
                };
            }
        }
        ShareNext::Complete
    }
}

impl<'a> PendingShare<'a> {
    pub(super) fn encoded(self) -> ShareSequence<'a> {
        self.0
    }
}

/// A private replicated launch is accounted for only after every child has
/// encoded successfully. A failed request drops the candidate as before.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ReplicatedLaunch {
    candidate: LaunchId,
    count: usize,
    next: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ReplicatedNext {
    Request {
        child: usize,
        pending: PendingReplicated,
    },
    Complete(CompletedReplicated),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingReplicated(ReplicatedLaunch);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CompletedReplicated(LaunchId);

impl ReplicatedLaunch {
    pub(super) fn new(candidate: LaunchId, count: usize) -> Self {
        Self {
            candidate,
            count,
            next: 0,
        }
    }

    pub(super) fn next(mut self) -> ReplicatedNext {
        if self.next == self.count {
            ReplicatedNext::Complete(CompletedReplicated(self.candidate))
        } else {
            let child = self.next;
            self.next += 1;
            ReplicatedNext::Request {
                child,
                pending: PendingReplicated(self),
            }
        }
    }
}

impl PendingReplicated {
    pub(super) fn encoded(self) -> ReplicatedLaunch {
        self.0
    }
}

impl CompletedReplicated {
    pub(super) fn commit<C: Ord>(
        self,
        ledger: &mut LaunchLedger<C>,
        entries: &mut BTreeMap<String, SpanEntryStats>,
        span: &mut SpanStats,
        entry: &str,
    ) -> Option<LaunchId> {
        if ledger.candidate() != Some(self.0) {
            return None;
        }
        ledger.complete(entries, span, entry, LaunchMode::Replicated)
    }
}

#[derive(Clone, Debug)]
pub(super) struct LaunchLedger<Child: Ord> {
    pub(super) next: u64,
    pub(super) pending: BTreeMap<Child, LaunchId>,
}

impl<Child: Ord> LaunchLedger<Child> {
    pub(super) fn new() -> Self {
        Self {
            next: 1,
            pending: BTreeMap::new(),
        }
    }

    pub(super) fn candidate(&self) -> Option<LaunchId> {
        self.next.checked_add(1).map(|_| LaunchId::new(self.next))
    }

    /// Commit a successful launch and its per-entry and aggregate accounting.
    /// Exhaustion leaves every ledger unchanged.
    pub(super) fn complete(
        &mut self,
        entries: &mut BTreeMap<String, SpanEntryStats>,
        span: &mut SpanStats,
        entry: &str,
        mode: LaunchMode,
    ) -> Option<LaunchId> {
        let id = self.candidate()?;
        let counts = entries
            .entry(entry.to_owned())
            .or_insert_with(|| SpanEntryStats {
                entry: entry.to_owned(),
                split_launches: 0,
                replicated_launches: 0,
                first_launches: 0,
                fallback: None,
                syncs: Vec::new(),
            });
        match mode {
            LaunchMode::Split => {
                counts.split_launches += 1;
                span.split_launches += 1;
            }
            LaunchMode::Replicated => {
                counts.replicated_launches += 1;
                span.replicated_launches += 1;
            }
            LaunchMode::First(reason) => {
                counts.first_launches += 1;
                counts.fallback = Some(reason);
                span.first_launches += 1;
            }
        }
        self.consume(id);
        Some(id)
    }

    /// Called after a successful logical launch, or after a failed launch that
    /// already encoded physical work. A preflight failure must not burn an ID.
    pub(super) fn consume(&mut self, id: LaunchId) {
        if self.next == id.get()
            && let Some(next) = id.get().checked_add(1)
        {
            self.next = next;
        }
    }

    pub(super) fn record(&mut self, child: Child, logical: LaunchId) {
        self.pending.insert(child, logical);
    }

    pub(super) fn logical(&self, child: &Child) -> Option<LaunchId> {
        self.pending.get(child).copied()
    }

    pub(super) fn retire(&mut self) {
        self.pending.clear();
    }
}

impl LaunchLedger<LaunchId> {
    /// Translate physical IDs in first-seen order, retaining unknown IDs
    /// when no logical launch is currently being attempted.
    pub(super) fn translate(
        &self,
        reported: Vec<LaunchId>,
        attempted: Option<LaunchId>,
    ) -> Vec<LaunchId> {
        let mut seen = BTreeSet::new();
        reported
            .into_iter()
            .map(|child| self.logical(&child).or(attempted).unwrap_or(child))
            .filter(|id| seen.insert(*id))
            .collect()
    }

    /// Publish a physical prefix, translate the child's error, and burn the
    /// candidate only when physical work was encoded or reported.
    pub(super) fn failed_shared(
        &mut self,
        logical: LaunchId,
        encoded: impl IntoIterator<Item = LaunchId>,
        reported: Vec<LaunchId>,
    ) -> Vec<LaunchId> {
        let mut launched = false;
        for child in encoded {
            launched = true;
            self.record(child, logical);
        }
        let burn = launched || !reported.is_empty();
        let translated = self.translate(reported, Some(logical));
        if burn {
            self.consume(logical);
        }
        translated
    }
}

#[cfg(test)]
#[path = "span_launch_proof_test.rs"]
mod proof_test;
