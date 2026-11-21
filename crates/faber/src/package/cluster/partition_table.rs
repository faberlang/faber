//! Explicit partition-runtime checkout/checkin and deferred-release state machine
//! for [`super::worker::WorkerState`].
//!
//! Generic over runtime `R` and native handle `H`, with zero I/O or FFI, so its
//! transitions can be verified by bounded model checking across concurrent
//! checkout, `close()`, deferred native-handle release, and checkin.
//!
//! ## Invariants enforced by construction + bounded model check
//! 1. **No leaked native handles on `close()`:** When a partition runtime is
//!    checked out by a launch thread, `release_or_defer` queues its native handles
//!    on the `CheckedOut` slot instead of dropping them on the floor. `checkin`
//!    drains and releases every queued handle against the returning runtime before
//!    transitioning the slot back to `Idle`.
//! 2. **Exact slot lifecycle:** Every configured partition is always in exactly one
//!    state: `Idle(R)` or `CheckedOut { pending_releases }`. Checking out an
//!    already-checked-out or unknown partition returns `None`.
//! 3. **Idle count parity:** `all_idle()` holds iff every configured slot is `Idle`
//!    (and has zero `pending_releases`).

use std::collections::BTreeMap;

/// Lifecycle state of one configured worker partition runtime.
#[derive(Debug)]
pub(crate) enum PartitionSlot<R, H> {
    Idle(R),
    CheckedOut { pending_releases: Vec<H> },
}

/// Table of configured worker partition slots owning checkout/checkin and
/// deferred close-time native releases.
#[derive(Debug)]
pub(crate) struct PartitionTable<R, H> {
    slots: BTreeMap<u32, PartitionSlot<R, H>>,
}

impl<R, H> Default for PartitionTable<R, H> {
    fn default() -> Self {
        Self {
            slots: BTreeMap::new(),
        }
    }
}

impl<R, H> PartitionTable<R, H> {
    /// Register a newly opened partition runtime in the `Idle` state.
    pub(crate) fn insert_idle(&mut self, partition: u32, runtime: R) {
        self.slots.insert(partition, PartitionSlot::Idle(runtime));
    }

    #[must_use]
    pub(crate) fn is_idle(&self, partition: u32) -> bool {
        matches!(self.slots.get(&partition), Some(PartitionSlot::Idle(_)))
    }

    #[must_use]
    pub(crate) fn all_idle(&self) -> bool {
        self.slots
            .values()
            .all(|slot| matches!(slot, PartitionSlot::Idle(_)))
    }

    #[must_use]
    pub(crate) fn get_idle(&self, partition: u32) -> Option<&R> {
        match self.slots.get(&partition) {
            Some(PartitionSlot::Idle(runtime)) => Some(runtime),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) fn get_idle_mut(&mut self, partition: u32) -> Option<&mut R> {
        match self.slots.get_mut(&partition) {
            Some(PartitionSlot::Idle(runtime)) => Some(runtime),
            _ => None,
        }
    }

    /// Iterate over all currently `Idle` `(partition_id, &mut runtime)` pairs.
    pub(crate) fn iter_idle_mut(&mut self) -> impl Iterator<Item = (u32, &mut R)> {
        self.slots.iter_mut().filter_map(|(id, slot)| match slot {
            PartitionSlot::Idle(runtime) => Some((*id, runtime)),
            PartitionSlot::CheckedOut { .. } => None,
        })
    }

    /// Transition `Idle(runtime) -> CheckedOut { pending_releases: [] }` and
    /// return `runtime`, or `None` if the partition is unknown or already checked out.
    pub(crate) fn checkout(&mut self, partition: u32) -> Option<R> {
        let slot = self.slots.get_mut(&partition)?;
        if !matches!(slot, PartitionSlot::Idle(_)) {
            return None;
        }
        match std::mem::replace(
            slot,
            PartitionSlot::CheckedOut {
                pending_releases: Vec::new(),
            },
        ) {
            PartitionSlot::Idle(runtime) => Some(runtime),
            PartitionSlot::CheckedOut { .. } => None,
        }
    }

    /// Release `handle` on `partition` immediately if `Idle`, or queue it on the
    /// `CheckedOut` slot to be released as soon as the runtime checks back in.
    /// Returns `true` if the partition was known.
    pub(crate) fn release_or_defer(
        &mut self,
        partition: u32,
        handle: H,
        release: impl FnOnce(&mut R, H),
    ) -> bool {
        match self.slots.get_mut(&partition) {
            Some(PartitionSlot::Idle(runtime)) => {
                release(runtime, handle);
                true
            }
            Some(PartitionSlot::CheckedOut { pending_releases }) => {
                pending_releases.push(handle);
                true
            }
            None => false,
        }
    }

    /// Return a checked-out `runtime` to `Idle`, draining and releasing every
    /// deferred native handle queued while it was checked out.
    pub(crate) fn checkin(
        &mut self,
        partition: u32,
        mut runtime: R,
        mut release: impl FnMut(&mut R, H),
    ) {
        if let Some(PartitionSlot::CheckedOut { pending_releases }) =
            self.slots.get_mut(&partition)
        {
            for handle in std::mem::take(pending_releases) {
                release(&mut runtime, handle);
            }
        }
        self.slots.insert(partition, PartitionSlot::Idle(runtime));
    }

    #[cfg(test)]
    pub(crate) fn total_deferred(&self) -> usize {
        self.slots
            .values()
            .map(|slot| match slot {
                PartitionSlot::Idle(_) => 0,
                PartitionSlot::CheckedOut { pending_releases } => pending_releases.len(),
            })
            .sum()
    }
}

#[cfg(test)]
#[path = "partition_table_proof_test.rs"]
mod proof_tests;
