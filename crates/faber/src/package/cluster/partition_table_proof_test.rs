//! Bounded model check of [`PartitionTable`].
//!
//! Under small bounds (`2` partitions, up to `2` allocations per partition),
//! explores every reachable interleaving of allocate, checkout, concurrent
//! `close()` (which calls `release_or_defer` across both idle and checked-out
//! partitions), checkin, and repeated `close()`, asserting zero leaked or
//! double-released native handles at every state.

use super::{PartitionSlot, PartitionTable};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FakeRuntime {
    partition: u32,
    live_handles: BTreeSet<u64>,
}

#[derive(Clone, Debug)]
struct ModelState {
    table: PartitionTable<FakeRuntime, u64>,
    /// Runtimes currently held by in-flight scoped launch threads.
    checked_out: BTreeMap<u32, FakeRuntime>,
    /// Active allocations tracked in `WorkerState::resources` (partition, handle).
    resources: Vec<(u32, u64)>,
    next_handle: u64,
    closed: bool,
    allocated_total: u64,
    released_total: u64,
}

impl Clone for PartitionTable<FakeRuntime, u64> {
    fn clone(&self) -> Self {
        Self {
            slots: self
                .slots
                .iter()
                .map(|(&id, slot)| {
                    let cloned = match slot {
                        PartitionSlot::Idle(r) => PartitionSlot::Idle(r.clone()),
                        PartitionSlot::CheckedOut { pending_releases } => {
                            PartitionSlot::CheckedOut {
                                pending_releases: pending_releases.clone(),
                            }
                        }
                    };
                    (id, cloned)
                })
                .collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ModelKey {
    /// Per partition: (is_idle, live_handle_count, deferred_release_count)
    slots: Vec<(bool, usize, usize)>,
    resources_len: usize,
    closed: bool,
}

impl ModelState {
    fn new(partitions: &[u32]) -> Self {
        let mut table = PartitionTable::default();
        for &p in partitions {
            table.insert_idle(
                p,
                FakeRuntime {
                    partition: p,
                    live_handles: BTreeSet::new(),
                },
            );
        }
        Self {
            table,
            checked_out: BTreeMap::new(),
            resources: Vec::new(),
            next_handle: 1,
            closed: false,
            allocated_total: 0,
            released_total: 0,
        }
    }

    fn key(&self) -> ModelKey {
        let mut slots = Vec::new();
        for p in 0..2_u32 {
            let is_idle = self.table.is_idle(p);
            let live = self
                .table
                .get_idle(p)
                .or_else(|| self.checked_out.get(&p))
                .map_or(0, |r| r.live_handles.len());
            let deferred = match self.table.slots.get(&p) {
                Some(PartitionSlot::CheckedOut { pending_releases }) => pending_releases.len(),
                _ => 0,
            };
            slots.push((is_idle, live, deferred));
        }
        ModelKey {
            slots,
            resources_len: self.resources.len(),
            closed: self.closed,
        }
    }

    fn assert_invariants(&self) {
        // 1. Every partition runtime exists in exactly one place: Idle in table OR checked_out.
        for p in 0..2_u32 {
            let in_table = self.table.is_idle(p);
            let in_flight = self.checked_out.contains_key(&p);
            assert_ne!(
                in_table, in_flight,
                "partition {p} runtime duplicated or lost (idle={in_table}, checked_out={in_flight})"
            );
        }

        // 2. Exact native handle conservation across all runtimes (idle + checked-out).
        let live_on_runtimes: u64 = (0..2_u32)
            .map(|p| {
                self.table
                    .get_idle(p)
                    .or_else(|| self.checked_out.get(&p))
                    .map_or(0, |r| r.live_handles.len() as u64)
            })
            .sum();
        assert_eq!(
            self.allocated_total - self.released_total,
            live_on_runtimes,
            "native handle leak or double-release"
        );

        // 3. Once closed AND all runtimes checked back in, ZERO native handles
        //    and ZERO deferred releases may remain!
        if self.closed && self.table.all_idle() {
            assert_eq!(
                live_on_runtimes, 0,
                "closed worker with all runtimes idle still holds live native handles!"
            );
            assert_eq!(
                self.table.total_deferred(),
                0,
                "closed worker with all runtimes idle still has deferred releases!"
            );
        }
    }

    fn alloc(&mut self, partition: u32) {
        if self.closed {
            return;
        }
        let Some(runtime) = self.table.get_idle_mut(partition) else {
            return;
        };
        let handle = self.next_handle;
        self.next_handle += 1;
        assert!(runtime.live_handles.insert(handle));
        self.resources.push((partition, handle));
        self.allocated_total += 1;
    }

    fn checkout(&mut self, partition: u32) {
        if self.closed {
            return;
        }
        if let Some(runtime) = self.table.checkout(partition) {
            let prev = self.checked_out.insert(partition, runtime);
            assert!(prev.is_none(), "double checkout of partition {partition}");
        }
    }

    fn checkin(&mut self, partition: u32) {
        let Some(runtime) = self.checked_out.remove(&partition) else {
            return;
        };
        let released = &mut self.released_total;
        self.table.checkin(partition, runtime, |rt, handle| {
            assert!(
                rt.live_handles.remove(&handle),
                "double-release of native handle {handle} on checkin"
            );
            *released += 1;
        });
    }

    fn close(&mut self) {
        let cancelled = std::mem::take(&mut self.resources);
        let released = &mut self.released_total;
        for (partition, handle) in cancelled {
            let found = self.table.release_or_defer(partition, handle, |rt, h| {
                assert!(
                    rt.live_handles.remove(&h),
                    "double-release of native handle {h} on close"
                );
                *released += 1;
            });
            assert!(found, "unknown partition {partition} during close");
        }
        self.closed = true;
    }
}

#[test]
fn bounded_model_check_verifies_partition_table_zero_leaks_across_concurrent_close() {
    const MAX_RESOURCES: usize = 3;

    let initial = ModelState::new(&[0, 1]);
    initial.assert_invariants();

    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.key());
    queue.push_back(initial);

    while let Some(state) = queue.pop_front() {
        let mut next_states = Vec::new();

        for p in 0..2_u32 {
            if !state.closed && state.resources.len() < MAX_RESOURCES && state.table.is_idle(p) {
                let mut s = state.clone();
                s.alloc(p);
                next_states.push(s);
            }
            if !state.closed && state.table.is_idle(p) {
                let mut s = state.clone();
                s.checkout(p);
                next_states.push(s);
            }
            if state.checked_out.contains_key(&p) {
                let mut s = state.clone();
                s.checkin(p);
                next_states.push(s);
            }
        }

        // Close (including repeated close while partitions are checked out or idle).
        let mut s_close = state.clone();
        s_close.close();
        next_states.push(s_close);

        for next in next_states {
            next.assert_invariants();
            if visited.insert(next.key()) {
                queue.push_back(next);
            }
        }
    }

    assert_eq!(visited.len(), 59, "unexpected reachable state count");
    eprintln!(
        "PartitionTable bounded model check verified {} reachable states",
        visited.len()
    );
}
