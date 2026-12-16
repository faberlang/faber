//! Bounded model check for [`SpanModuleTable`].
//!
//! Explores reachable states over 2 partitions, 2 cache keys, and at most 2
//! concurrent logical module entries (including `Releasing` entries awaiting
//! retry while a fresh `Live` module for the same cache key is compiled).

use super::module_table::{SpanModuleEntry, SpanModuleTable};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const PARTITIONS: usize = 2;
const KEYS: [u8; 2] = [0, 1];
const MAX_ENTRIES: usize = 2;

#[derive(Clone, Debug)]
struct SimState {
    table: SpanModuleTable<u8, u64>,
    next_id: u64,
    /// Child handles currently live on each partition: `(child, handle_id)`.
    live_child_handles: BTreeSet<(usize, u64)>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ModelKey {
    /// Canonicalized entries sorted by `(state_tag, key, present_children)`.
    entries: Vec<(u8, Option<u8>, Vec<bool>)>,
    /// Cache keys currently mapped to a live entry.
    cached_keys: Vec<u8>,
    /// Count of live child handles per partition.
    live_per_partition: [usize; PARTITIONS],
}

impl SimState {
    fn new() -> Self {
        Self {
            table: SpanModuleTable::new(),
            next_id: 1,
            live_child_handles: BTreeSet::new(),
        }
    }

    fn model_key(&self) -> ModelKey {
        let mut entries: Vec<(u8, Option<u8>, Vec<bool>)> = self
            .table
            .entries()
            .values()
            .map(|entry| match entry {
                SpanModuleEntry::Live { key, children } => (0, *key, vec![true; children.len()]),
                SpanModuleEntry::Releasing { children } => {
                    (1, None, children.iter().map(Option::is_some).collect())
                }
            })
            .collect();
        entries.sort();
        let cached_keys: Vec<u8> = self.table.cache().keys().copied().collect();
        let mut live_per_partition = [0usize; PARTITIONS];
        for &(child, _) in &self.live_child_handles {
            live_per_partition[child] += 1;
        }
        ModelKey {
            entries,
            cached_keys,
            live_per_partition,
        }
    }

    fn assert_invariants(&self) {
        // 1. Every cache entry points to a Live entry with matching key.
        for (&key, &id) in self.table.cache() {
            let entry = self
                .table
                .entries()
                .get(&id)
                .expect("cached module id must exist in entries");
            match entry {
                SpanModuleEntry::Live {
                    key: entry_key,
                    children,
                } => {
                    assert_eq!(*entry_key, Some(key));
                    assert_eq!(children.len(), PARTITIONS);
                }
                SpanModuleEntry::Releasing { .. } => {
                    panic!("Releasing module {id} must never remain in cache");
                }
            }
            assert_eq!(self.table.lookup_cached(&key), Some(id));
        }

        // 2. Entry invariants and exact child-handle conservation.
        let mut expected_live = BTreeSet::new();
        for (&id, entry) in self.table.entries() {
            match entry {
                SpanModuleEntry::Live { key, children } => {
                    assert_eq!(children.len(), PARTITIONS);
                    if let Some(cache_key) = key {
                        assert_eq!(self.table.cache().get(cache_key), Some(&id));
                    }
                    for (child, &handle) in children.iter().enumerate() {
                        assert_eq!(self.table.child_live(id, child), Some(handle));
                        assert!(
                            expected_live.insert((child, handle)),
                            "duplicate child handle across live entries"
                        );
                    }
                }
                SpanModuleEntry::Releasing { children } => {
                    assert_eq!(children.len(), PARTITIONS);
                    assert!(
                        children.iter().any(Option::is_some),
                        "empty Releasing entry must be removed"
                    );
                    assert!(
                        !self.table.is_cached_id(id),
                        "Releasing entry must never be cached"
                    );
                    for (child, handle) in children.iter().enumerate() {
                        assert_eq!(
                            self.table.child_live(id, child),
                            None,
                            "Releasing entry must never return a live child"
                        );
                        if let Some(handle) = handle {
                            assert!(
                                expected_live.insert((child, *handle)),
                                "duplicate child handle across releasing entries"
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(
            self.live_child_handles, expected_live,
            "child handles must match table state with zero leaks or double-frees"
        );
    }

    fn compile(&mut self, key: u8) -> bool {
        if self.table.lookup_cached(&key).is_some() {
            return false;
        }
        if self.table.entries().len() >= MAX_ENTRIES {
            return false;
        }
        let id = self.next_id;
        self.next_id += 1;
        let mut children = Vec::with_capacity(PARTITIONS);
        for child in 0..PARTITIONS {
            let child_handle = id * 10 + child as u64;
            assert!(self.live_child_handles.insert((child, child_handle)));
            children.push(child_handle);
        }
        self.table.insert_live(id, key, children);
        true
    }

    fn release_step(&mut self, id: u64, child_succeeds: [bool; PARTITIONS]) -> bool {
        let Some(pending) = self.table.begin_release(id) else {
            return false;
        };
        for (child, handle) in pending {
            if child_succeeds[child] {
                assert!(
                    self.live_child_handles.remove(&(child, handle)),
                    "double release of child handle ({child}, {handle})"
                );
                self.table.mark_child_released(id, child);
            }
        }
        true
    }
}

#[test]
fn bounded_model_check_verifies_span_module_table_never_caches_releasing_modules() {
    let start = SimState::new();
    start.assert_invariants();

    let mut visited: BTreeMap<ModelKey, ()> = BTreeMap::new();
    let mut queue = VecDeque::new();
    visited.insert(start.model_key(), ());
    queue.push_back(start);

    let outcomes = [[false, false], [true, false], [false, true], [true, true]];
    let mut saw_recompile_during_partial_release = false;

    while let Some(state) = queue.pop_front() {
        // Check if we reached a state where one key is Live while another entry
        // is simultaneously Releasing (proving partial release does not block
        // or poison recompilation).
        let has_live = state
            .table
            .entries()
            .values()
            .any(|e| matches!(e, SpanModuleEntry::Live { .. }));
        let has_releasing = state
            .table
            .entries()
            .values()
            .any(|e| matches!(e, SpanModuleEntry::Releasing { .. }));
        if has_live && has_releasing {
            saw_recompile_during_partial_release = true;
        }

        // Action 1: compile each cache key.
        for key in KEYS {
            let mut next = state.clone();
            if next.compile(key) {
                next.assert_invariants();
                let mk = next.model_key();
                if visited.insert(mk, ()).is_none() {
                    queue.push_back(next);
                }
            }
        }

        // Action 2: begin/retry release on each existing entry with all partial
        // failure combinations across partitions.
        let ids: Vec<u64> = state.table.entries().keys().copied().collect();
        for id in ids {
            for outcome in outcomes {
                let mut next = state.clone();
                if next.release_step(id, outcome) {
                    next.assert_invariants();
                    let mk = next.model_key();
                    if visited.insert(mk, ()).is_none() {
                        queue.push_back(next);
                    }
                }
            }
        }
    }

    assert!(
        saw_recompile_during_partial_release,
        "model check must reach concurrent Live + Releasing states"
    );
    assert_eq!(
        visited.len(),
        19,
        "reachable state count for 2 partitions, 2 keys, max 2 entries"
    );
}
