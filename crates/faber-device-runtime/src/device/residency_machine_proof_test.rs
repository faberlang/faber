//! Bounded model check of [`ResidencyTable`].
//!
//! Under small bounds (`MAX_BACKINGS = 2`, `MAX_VIEWS = 3`, `MAX_RELAYOUT_GEN = 3`),
//! explores every reachable interleaving of multi-view aliasing, chained relayouts
//! (`T1 -> T2 -> T3 -> T4`), failed relayout allocations and consuming transition failures,
//! successful transitions, unrelated drops + `sweep()`, `make_host_current` on views holding
//! stale pre-relayout tokens, and `finish()`.

use super::ResidencyTable;
use std::collections::{BTreeMap, HashSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FakeEntry {
    backing_id: u32,
    generation: u8,
    handle: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct HostView {
    backing_id: u32,
    /// The token this view last saw (may be 1, 2, or 3 relayouts behind!).
    token: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BackingTruth {
    latest_token: u64,
    latest_generation: u8,
    live_views: u8,
}

#[derive(Clone, Debug)]
struct ModelState {
    table: ResidencyTable<FakeEntry>,
    next_token: u64,
    next_backing_id: u32,
    /// Ground truth per logical backing.
    backings: BTreeMap<u32, BackingTruth>,
    /// Live host views (multiple views may share one `backing_id` with different tokens).
    views: Vec<HostView>,
    /// Queued release notifications emitted when a backing's last view drops.
    release_queue: Vec<u64>,
    /// Exact handle accounting: allocated - released == live_in_table.
    allocated_handles: u64,
    released_handles: u64,
}

impl Clone for ResidencyTable<FakeEntry> {
    fn clone(&self) -> Self {
        Self {
            buffers: self.buffers.clone(),
            forwarded: self.forwarded.clone(),
        }
    }
}

/// Canonical BFS deduplication key (normalizes monotonic token IDs by structure).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ModelKey {
    /// Per live backing: (live_views, latest_generation, how many forwarding aliases exist)
    backings: Vec<(u8, u8, usize)>,
    /// Per live view: (backing_slot, is_token_current)
    views: Vec<(usize, bool)>,
    queued_releases: usize,
}

impl ModelState {
    fn new() -> Self {
        Self {
            table: ResidencyTable::default(),
            next_token: 1,
            next_backing_id: 0,
            backings: BTreeMap::new(),
            views: Vec::new(),
            release_queue: Vec::new(),
            allocated_handles: 0,
            released_handles: 0,
        }
    }

    fn key(&self) -> ModelKey {
        let backing_ids: Vec<u32> = self.backings.keys().copied().collect();
        let backings = backing_ids
            .iter()
            .map(|id| {
                let b = &self.backings[id];
                let aliases = self
                    .table
                    .forwarded_iter()
                    .filter(|&(_, target)| target == b.latest_token)
                    .count();
                (b.live_views, b.latest_generation, aliases)
            })
            .collect();
        let mut views: Vec<(usize, bool)> = self
            .views
            .iter()
            .map(|v| {
                let slot = backing_ids
                    .iter()
                    .position(|id| *id == v.backing_id)
                    .expect("every live view names a live backing");
                let is_current = v.token == self.backings[&v.backing_id].latest_token;
                (slot, is_current)
            })
            .collect();
        views.sort_unstable();
        ModelKey {
            backings,
            views,
            queued_releases: self.release_queue.len(),
        }
    }

    fn assert_invariants(&self) {
        // 1. 1-hop canonical forwarding invariant:
        //    every forwarding entry points directly to a live key in `buffers`,
        //    and no live key is itself a forwarding source (no chains, no cycles).
        for (old, target) in self.table.forwarded_iter() {
            assert!(
                self.table.contains_key(target),
                "broken forwarding edge {old} -> {target}: target not in live buffers"
            );
            assert_eq!(
                self.table.resolve(target),
                target,
                "multi-hop forwarding chain detected: {old} -> {target} -> {}",
                self.table.resolve(target)
            );
            assert!(
                !self.table.contains_key(old),
                "token {old} is in both buffers and forwarded"
            );
        }

        // 2. Every live host view resolves via `get_resolved` (used by both
        //    `bind_tensor_for` and `make_host_current`) to the exact latest
        //    canonical token & generation of its logical backing.
        for view in &self.views {
            let truth = &self.backings[&view.backing_id];
            let (resolved_token, entry) = self
                .table
                .get_resolved(view.token)
                .expect("live view failed to resolve to a live buffer");
            assert_eq!(
                resolved_token, truth.latest_token,
                "view resolved to stale token {resolved_token}, expected {}",
                truth.latest_token
            );
            assert_eq!(
                entry.generation, truth.latest_generation,
                "view resolved to stale generation"
            );
        }

        // 3. Exact device handle conservation (zero leaks, zero double-releases).
        assert_eq!(
            self.allocated_handles - self.released_handles,
            self.table.live_len() as u64,
            "device buffer handle leak or double-release"
        );
    }

    fn alloc_backing(&mut self) {
        let token = self.next_token;
        self.next_token += 1;
        let backing_id = self.next_backing_id;
        self.next_backing_id += 1;
        self.allocated_handles += 1;
        self.table.insert(
            token,
            FakeEntry {
                backing_id,
                generation: 0,
                handle: token,
            },
        );
        self.backings.insert(
            backing_id,
            BackingTruth {
                latest_token: token,
                latest_generation: 0,
                live_views: 1,
            },
        );
        self.views.push(HostView { backing_id, token });
    }

    fn clone_view(&mut self, view_index: usize) {
        let view = self.views[view_index].clone();
        self.backings
            .get_mut(&view.backing_id)
            .expect("live backing")
            .live_views += 1;
        self.views.push(view);
    }

    fn relayout_via_view(&mut self, view_index: usize, fail_alloc: bool) {
        let old_view_token = self.views[view_index].token;
        let backing_id = self.views[view_index].backing_id;
        let (canonical_old, entry) = self
            .table
            .get_resolved(old_view_token)
            .expect("live view must resolve before relayout");
        let next_gen = entry.generation + 1;

        self.released_handles += 1;
        let allocated = &mut self.allocated_handles;
        let next_token = &mut self.next_token;
        let result: Result<u64, ()> = self.table.relayout(canonical_old, || {
            if fail_alloc {
                return Err(());
            }
            let new_token = *next_token;
            *next_token += 1;
            *allocated += 1;
            Ok((
                new_token,
                FakeEntry {
                    backing_id,
                    generation: next_gen,
                    handle: new_token,
                },
            ))
        });
        match result {
            Ok(new_token) => {
                let truth = self.backings.get_mut(&backing_id).expect("live backing");
                truth.latest_token = new_token;
                truth.latest_generation = next_gen;
                // Notice: ONLY the triggering view updates its cached token!
                // Sibling views intentionally keep their stale pre-relayout tokens!
                self.views[view_index].token = new_token;
            }
            Err(()) => {
                // Failed relayout released the device buffer and pruned all aliases;
                // the logical backing is no longer device-resident, so remove it
                // and its views from resident truth.
                self.backings.remove(&backing_id);
                self.views.retain(|v| v.backing_id != backing_id);
            }
        }
    }

    fn transition_via_view(&mut self, view_index: usize, fail: bool) {
        let old_view_token = self.views[view_index].token;
        let backing_id = self.views[view_index].backing_id;
        let (canonical_old, entry) = self
            .table
            .get_resolved(old_view_token)
            .expect("live view must resolve before transition");
        let entry = entry.clone();
        let next_gen = entry.generation + 1;

        if fail {
            let views_before = self.views.clone();
            let forwarding_before: Vec<_> = self.table.forwarded_iter().collect();
            let resolved_before: Vec<_> = self
                .views
                .iter()
                .map(|view| {
                    let (token, state) = self
                        .table
                        .get_resolved(view.token)
                        .expect("live view resolves before failed transition");
                    (token, state.clone())
                })
                .collect();
            let result = self
                .table
                .transition(canonical_old, |state| Err((state, ())));
            assert!(matches!(result, Err(())), "modelled transition must fail");
            assert_eq!(self.table.get(canonical_old), Some(&entry));
            assert_eq!(
                self.views, views_before,
                "failed transition changed aliases"
            );
            assert_eq!(
                self.table.forwarded_iter().collect::<Vec<_>>(),
                forwarding_before,
                "failed transition changed forwarding aliases"
            );
            let resolved_after: Vec<_> = self
                .views
                .iter()
                .map(|view| {
                    let (token, state) = self
                        .table
                        .get_resolved(view.token)
                        .expect("live view resolves after failed transition");
                    (token, state.clone())
                })
                .collect();
            assert_eq!(resolved_after, resolved_before);
            return;
        }

        self.released_handles += 1;
        self.allocated_handles += 1;
        let next_token = self.next_token;
        self.next_token += 1;
        let result: Result<Option<u64>, ()> = self.table.transition(canonical_old, |_state| {
            Ok((
                next_token,
                FakeEntry {
                    backing_id,
                    generation: next_gen,
                    handle: next_token,
                },
            ))
        });
        assert_eq!(result, Ok(Some(next_token)));

        let truth = self.backings.get_mut(&backing_id).expect("live backing");
        truth.latest_token = next_token;
        truth.latest_generation = next_gen;
        // As with relayout, only the view that performed the transition caches its new token.
        self.views[view_index].token = next_token;
    }

    fn drop_view(&mut self, view_index: usize) {
        let view = self.views.remove(view_index);
        let truth = self
            .backings
            .get_mut(&view.backing_id)
            .expect("live backing");
        truth.live_views -= 1;
        if truth.live_views == 0 {
            self.release_queue.push(view.token);
            self.backings.remove(&view.backing_id);
        }
    }

    fn sweep(&mut self) {
        let released = std::mem::take(&mut self.release_queue);
        let live_backings = &self.backings;
        let removed = self.table.sweep(released, |entry| {
            !live_backings.contains_key(&entry.backing_id)
        });
        self.released_handles += removed.len() as u64;
    }

    fn finish(&mut self) {
        self.released_handles += self.table.live_len() as u64;
        self.table.clear();
        self.views.clear();
        self.backings.clear();
        self.release_queue.clear();
    }
}

#[test]
fn bounded_model_check_verifies_residency_forwarding_invariants() {
    const MAX_BACKINGS: usize = 2;
    const MAX_VIEWS: usize = 3;
    const MAX_RELAYOUT_GEN: u8 = 3; // Covers T1 -> T2 -> T3 -> T4!

    let initial = ModelState::new();
    initial.assert_invariants();

    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.key());
    queue.push_back(initial);

    while let Some(state) = queue.pop_front() {
        let mut next_states = Vec::new();

        // 1. Allocate a new backing (up to MAX_BACKINGS live/unswept in table).
        if state.table.live_len() < MAX_BACKINGS && state.views.len() < MAX_VIEWS {
            let mut s = state.clone();
            s.alloc_backing();
            next_states.push(s);
        }

        // 2. Clone an existing view (creates multi-view aliasing).
        if state.views.len() < MAX_VIEWS {
            for idx in 0..state.views.len() {
                let mut s = state.clone();
                s.clone_view(idx);
                next_states.push(s);
            }
        }

        // 3. Relayout via any view (both succeeding and failing allocation).
        for idx in 0..state.views.len() {
            let backing_id = state.views[idx].backing_id;
            if state.backings[&backing_id].latest_generation < MAX_RELAYOUT_GEN {
                let mut s = state.clone();
                s.relayout_via_view(idx, false);
                next_states.push(s);
            }
            let mut s_fail = state.clone();
            s_fail.relayout_via_view(idx, true);
            next_states.push(s_fail);
        }

        // 4. Transition a live entry via any view (both succeeding and failing).
        for idx in 0..state.views.len() {
            let backing_id = state.views[idx].backing_id;
            if state.backings[&backing_id].latest_generation < MAX_RELAYOUT_GEN {
                let mut s = state.clone();
                s.transition_via_view(idx, false);
                next_states.push(s);
            }
            let mut s_fail = state.clone();
            s_fail.transition_via_view(idx, true);
            next_states.push(s_fail);
        }

        // 5. Drop any view.
        for idx in 0..state.views.len() {
            let mut s = state.clone();
            s.drop_view(idx);
            next_states.push(s);
        }

        // 6. Sweep queued drops.
        if !state.release_queue.is_empty() {
            let mut s = state.clone();
            s.sweep();
            next_states.push(s);
        }

        // 7. Finish teardown.
        if state.table.live_len() > 0 {
            let mut s = state.clone();
            s.finish();
            next_states.push(s);
        }

        for next in next_states {
            next.assert_invariants();
            if visited.insert(next.key()) {
                queue.push_back(next);
            }
        }
    }

    assert!(visited.len() > 200, "expected rich state-space coverage");
    eprintln!(
        "ResidencyTable bounded model check verified {} reachable states",
        visited.len()
    );
}
