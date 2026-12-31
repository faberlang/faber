//! Bounded model checks for the pure per-body state machines in
//! `kernel_requirements::body`: [`PrelaunchPrefix`] and [`MutableLocalSlot`].

use super::{MutableLocalSlot, PrelaunchPrefix};
use crate::TypeId;
use handroll::FxHashSet;
use radix_hir::DefId;
use std::collections::{BTreeSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PrefixSnapshot {
    Active(BTreeSet<u32>),
    Closed,
}

fn snapshot_prefix(prefix: &PrelaunchPrefix) -> PrefixSnapshot {
    match prefix {
        PrelaunchPrefix::Active(locals) => {
            PrefixSnapshot::Active(locals.iter().map(|id| id.0).collect())
        }
        PrelaunchPrefix::Closed => PrefixSnapshot::Closed,
    }
}

#[test]
fn prelaunch_prefix_bfs_proves_irreversible_close_and_uniform_membership() {
    let mut initial_locals = FxHashSet::default();
    initial_locals.insert(DefId(0));
    let starts = [
        PrelaunchPrefix::Active(FxHashSet::default()),
        PrelaunchPrefix::Active(initial_locals),
        PrelaunchPrefix::Closed,
    ];

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    for start in starts {
        if visited.insert(snapshot_prefix(&start)) {
            queue.push_back(start);
        }
    }

    while let Some(state) = queue.pop_front() {
        // Invariant: Closed never reports active and never contains uniform locals.
        if !state.is_active() {
            for id in 0..=3 {
                assert!(!state.contains_uniform(&DefId(id)));
            }
        }

        // Transition 1: record_uniform(DefId(k)) for k in 0..=3
        for id in 0..=3 {
            let mut next = state.clone();
            next.record_uniform(DefId(id));
            if state.is_active() {
                assert!(next.is_active());
                assert!(next.contains_uniform(&DefId(id)));
            } else {
                // Closed is absorbing: recording cannot reopen or populate.
                assert!(!next.is_active());
                assert!(!next.contains_uniform(&DefId(id)));
            }
            if visited.insert(snapshot_prefix(&next)) {
                queue.push_back(next);
            }
        }

        // Transition 2: close()
        let mut closed = state.clone();
        closed.close();
        assert!(!closed.is_active());
        for id in 0..=3 {
            assert!(!closed.contains_uniform(&DefId(id)));
        }
        if visited.insert(snapshot_prefix(&closed)) {
            queue.push_back(closed);
        }
    }

    // 2^4 Active subsets + 1 Closed state = 17 reachable states.
    assert_eq!(visited.len(), 17);
}

#[test]
fn mutable_local_slot_bfs_proves_monotone_bounded_latch() {
    let ty = TypeId(7);
    let starts = [
        MutableLocalSlot::new(ty, true),
        MutableLocalSlot::new(ty, false),
    ];

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    for start in starts {
        let key = start.recoverable_type().is_some();
        if visited.insert(key) {
            queue.push_back(start);
        }
    }

    while let Some(state) = queue.pop_front() {
        let was_bounded = state.recoverable_type().is_some();
        assert_eq!(state.recoverable_type(), was_bounded.then_some(ty));

        for bounded in [true, false] {
            let mut next = state;
            next.note_store(bounded);
            let now_bounded = next.recoverable_type().is_some();
            // Monotone latch: once unbounded, never regains recoverability.
            if !was_bounded {
                assert!(!now_bounded);
            }
            // Any unbounded store latches recoverability off immediately.
            if !bounded {
                assert!(!now_bounded);
            }
            // A bounded store preserves prior recoverability.
            if bounded {
                assert_eq!(now_bounded, was_bounded);
            }
            if visited.insert(now_bounded) {
                queue.push_back(next);
            }
        }
    }

    assert_eq!(visited.len(), 2);
}
