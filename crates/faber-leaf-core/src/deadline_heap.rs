//! Generic monotonic min-heap deadline scheduler with versioned entries for
//! O(1) amortized cancellation and rescheduling.
//!
//! Domain reactors supply their own key `K` and timer category `C` without
//! depending on HTTP types or internal clocks; callers pass explicit `Instant`
//! values so production event loops and controlled-clock tests share the exact
//! same scheduling semantics.

#[cfg(test)]
#[path = "deadline_heap_test.rs"]
mod deadline_heap_test;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::Hash;
use std::time::{Duration, Instant};

/// Convert a remaining duration to a whole-millisecond poller timeout.
///
/// Returns `0` when `rem` is zero; otherwise rounds sub-millisecond remainders
/// up to at least `1` ms, saturating at `u64::MAX`.
pub const fn duration_to_wait_ms(rem: Duration) -> u64 {
    if rem.is_zero() {
        return 0;
    }
    let whole_ms = rem.as_secs().saturating_mul(1_000);
    let [b0, b1, b2, b3] = rem.subsec_nanos().div_ceil(1_000_000).to_le_bytes();
    let subsec_ms = u64::from_le_bytes([b0, b1, b2, b3, 0, 0, 0, 0]);
    whole_ms.saturating_add(subsec_ms)
}

/// Minimum raw heap size before stale-entry compaction runs.
const COMPACT_FLOOR: usize = 1024;
/// Maximum allowed ratio of raw heap entries to live timers before compaction.
const COMPACT_FACTOR: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct HeapEntry<K, C> {
    deadline: Instant,
    key: K,
    kind: C,
    version: u64,
}

/// Min-heap deadline scheduler keyed by `(K, C)` with per-entry version
/// counters for stale-entry filtering and bounded heap storage.
///
/// Entries with equal deadlines expire in deterministic `(key, kind, version)`
/// order. Every mutating call maintains:
/// - `self.heap_len() <= self.len().saturating_mul(COMPACT_FACTOR).max(COMPACT_FLOOR)`
/// - `self.is_empty() => self.heap_len() == 0`
pub struct DeadlineHeap<K, C> {
    heap: BinaryHeap<Reverse<HeapEntry<K, C>>>,
    active: HashMap<(K, C), (u64, Instant)>,
    next_version: u64,
}

impl<K, C> Default for DeadlineHeap<K, C>
where
    K: Copy + Eq + Hash + Ord,
    C: Copy + Eq + Hash + Ord,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K, C> DeadlineHeap<K, C>
where
    K: Copy + Eq + Hash + Ord,
    C: Copy + Eq + Hash + Ord,
{
    /// Create an empty deadline heap.
    pub fn new() -> Self {
        Self {
            heap: BinaryHeap::new(),
            active: HashMap::new(),
            next_version: 1,
        }
    }

    /// Number of currently live (non-canceled) timers.
    pub fn len(&self) -> usize {
        self.active.len()
    }

    /// Whether there are zero live timers.
    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Total entries (live plus stale) currently stored in the backing binary heap.
    pub fn heap_len(&self) -> usize {
        self.heap.len()
    }

    /// Allocated slot capacity of the backing binary heap.
    pub fn heap_capacity(&self) -> usize {
        self.heap.capacity()
    }

    /// Number of stale entries currently sitting in the backing binary heap.
    pub fn stale_len(&self) -> usize {
        self.heap.len().saturating_sub(self.active.len())
    }

    /// Schedule or replace the deadline for `(key, kind)`.
    pub fn schedule(&mut self, key: K, kind: C, deadline: Instant) {
        let version = self.next_version;
        self.next_version = self.next_version.wrapping_add(1).max(1);
        self.active.insert((key, kind), (version, deadline));
        self.heap.push(Reverse(HeapEntry {
            deadline,
            key,
            kind,
            version,
        }));
        if self.heap.len() > self.compact_threshold() {
            self.compact();
        }
    }

    /// Cancel the live timer for `(key, kind)` in O(1) amortized time.
    ///
    /// Returns `true` if a live timer was present and removed.
    pub fn cancel(&mut self, key: K, kind: C) -> bool {
        let removed = self.active.remove(&(key, kind)).is_some();
        if removed {
            self.reclaim_stale();
        }
        removed
    }

    /// Peek the earliest live deadline, discarding stale entries at the top.
    pub fn next_deadline(&mut self) -> Option<Instant> {
        while let Some(Reverse(entry)) = self.heap.peek().copied() {
            if self.is_live(&entry) {
                return Some(entry.deadline);
            }
            self.heap.pop();
        }
        None
    }

    /// Return the milliseconds to wait until the earliest live deadline from `now`.
    ///
    /// Returns `None` when no live timers exist, `Some(0)` when the earliest
    /// deadline is at or before `now`, and otherwise rounds sub-millisecond
    /// remainders up to at least `1` ms (saturating at `u64::MAX`).
    pub fn next_wait_ms(&mut self, now: Instant) -> Option<u64> {
        self.next_deadline()
            .map(|dl| duration_to_wait_ms(dl.saturating_duration_since(now)))
    }

    /// Pop all live timers whose deadline is `<= now` in deterministic order.
    pub fn pop_expired(&mut self, now: Instant) -> Vec<(K, C)> {
        let mut expired = Vec::new();
        while let Some(Reverse(entry)) = self.heap.peek().copied() {
            if !self.is_live(&entry) {
                self.heap.pop();
                continue;
            }
            if entry.deadline > now {
                break;
            }
            self.heap.pop();
            self.active.remove(&(entry.key, entry.kind));
            expired.push((entry.key, entry.kind));
        }
        if !expired.is_empty() {
            self.reclaim_stale();
        }
        expired
    }

    fn is_live(&self, entry: &HeapEntry<K, C>) -> bool {
        self.active
            .get(&(entry.key, entry.kind))
            .is_some_and(|&(ver, dl)| ver == entry.version && dl == entry.deadline)
    }

    fn compact_threshold(&self) -> usize {
        self.active
            .len()
            .saturating_mul(COMPACT_FACTOR)
            .max(COMPACT_FLOOR)
    }

    fn reclaim_stale(&mut self) {
        if self.active.is_empty() {
            if self.heap.capacity() > COMPACT_FLOOR {
                self.heap = BinaryHeap::new();
            } else {
                self.heap.clear();
            }
        } else if self.heap.len() > self.compact_threshold() {
            self.compact();
        }
    }

    fn compact(&mut self) {
        self.heap = self
            .active
            .iter()
            .map(|(&(key, kind), &(version, deadline))| {
                Reverse(HeapEntry {
                    deadline,
                    key,
                    kind,
                    version,
                })
            })
            .collect();
    }
}
