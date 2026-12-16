//! Bounded exploration of the pure sync ledger and its scoped frames.
use super::{ActiveSync, Counters, EntryFrame, SyncFrame, SyncLedger};
use crate::runtime::SpanSyncKind;
use std::collections::{BTreeSet, VecDeque};

#[test]
fn nested_sync_frames_restore_enclosing_state() {
    for outer_moved in [false, true] {
        for inner_moved in [false, true] {
            let mut ledger = SyncLedger::new();
            ledger.begin_entry("outer");
            let outer = SyncFrame::enter(&mut ledger, SpanSyncKind::HaloExchange);
            ledger.active.as_mut().unwrap().moved = outer_moved;
            let entry = EntryFrame::enter(&ledger);
            ledger.begin_entry("inner");
            let inner = SyncFrame::enter(&mut ledger, SpanSyncKind::FaultCombine);
            ledger.active.as_mut().unwrap().moved = inner_moved;
            entry.finish(&mut ledger);
            let completed = inner.finish(&mut ledger).unwrap();
            assert_eq!(completed.kind, SpanSyncKind::FaultCombine);
            assert_eq!(completed.moved, inner_moved);
            assert_eq!(ledger.entry(), "outer");
            let restored = outer.finish(&mut ledger).unwrap();
            assert_eq!(restored.kind, SpanSyncKind::HaloExchange);
            assert_eq!(restored.moved, outer_moved);
        }
    }
}

#[test]
fn transfers_count_only_inside_an_active_scope() {
    let mut ledger = SyncLedger::new();
    ledger.begin_entry("entry");
    ledger.transfer(8, 0, 0);
    assert!(ledger.rows().next().is_none());
    let frame = SyncFrame::enter(&mut ledger, SpanSyncKind::HaloExchange);
    ledger.transfer(8, 3, 5);
    ledger.transfer(0, 0, 0);
    let completed = frame.finish(&mut ledger).unwrap();
    assert!(completed.moved);
    assert_eq!(completed.kind, SpanSyncKind::HaloExchange);
    let row = ledger.rows().next().unwrap().1;
    let counters = row[SpanSyncKind::HaloExchange as usize];
    assert_eq!(
        (
            counters.count,
            counters.bytes,
            counters.peer_bytes,
            counters.cluster_peer_bytes
        ),
        (2, 8, 3, 5)
    );
}

#[test]
fn counter_accumulation_and_rows_match_a_saturating_model() {
    // Two entries and two kinds with a bounded byte-level oracle for every
    // row. Saturating addition is the model; zero rows are omitted.
    let initial = vec![[[0u64; 5]; SpanSyncKind::ALL.len()]; 2];
    let mut queue = VecDeque::from([(SyncLedger::new(), initial, 0u8)]);
    let mut seen = BTreeSet::new();
    while let Some((ledger, model, depth)) = queue.pop_front() {
        if !seen.insert((format!("{ledger:?}"), format!("{model:?}"))) {
            continue;
        }
        for (name, row) in ledger.rows() {
            let index = if name == "a" { 0 } else { 1 };
            let expected = model[index].map(|[count, bytes, peer, cluster, blocked]| Counters {
                count,
                bytes,
                peer_bytes: peer,
                cluster_peer_bytes: cluster,
                blocked_ns: blocked,
            });
            let nonempty = expected.iter().any(|c| {
                c.count != 0
                    || c.bytes != 0
                    || c.peer_bytes != 0
                    || c.cluster_peer_bytes != 0
                    || c.blocked_ns != 0
            });
            assert!(nonempty);
            assert_eq!(*row, expected);
        }
        if depth == 3 {
            continue;
        }
        for entry in 0..2 {
            for kind in [SpanSyncKind::HaloExchange, SpanSyncKind::HostWaitAll] {
                for values in [[1, 2, 3, 5, 4], [2, 0, 1, 0, 0]] {
                    let mut next = ledger.clone();
                    next.begin_entry(if entry == 0 { "a" } else { "b" });
                    next.count(kind, values[0], values[1], values[2], values[3], values[4]);
                    let mut expected = model.clone();
                    let slot = &mut expected[entry][kind as usize];
                    for (sum, add) in slot.iter_mut().zip(values) {
                        *sum = sum.saturating_add(add);
                    }
                    queue.push_back((next, expected, depth + 1));
                }
            }
        }
    }
    assert!(seen.len() > 8);
}

#[test]
fn nested_scope_bfs_preserves_outer_moved_and_counts() {
    // Every interleaving of enter, transfer and leave up to depth three. The
    // ledger's active scope and per-entry counters must match the model.
    #[derive(Clone, Debug)]
    struct State {
        ledger: SyncLedger,
        stack: Vec<(ActiveSync, u32)>,
        model: Vec<[u64; 2]>,
        depth: u8,
    }
    let mut queue = VecDeque::from([State {
        ledger: SyncLedger::new(),
        stack: Vec::new(),
        model: Vec::new(),
        depth: 0,
    }]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) {
            continue;
        }
        assert_eq!(
            state.ledger.active,
            state.stack.last().map(|(active, _)| *active)
        );
        assert_eq!(state.stack.len(), state.model.len());
        if state.depth == 3 {
            continue;
        }
        for kind in [SpanSyncKind::HaloExchange, SpanSyncKind::HostWaitAll] {
            let mut next = state.clone();
            next.depth += 1;
            let outer = next.ledger.active;
            next.stack.push((ActiveSync { kind, moved: false }, 0));
            next.model.push([0, 0]);
            next.ledger.active = Some(ActiveSync { kind, moved: false });
            // Entering never changes the enclosing scope or its model.
            assert_eq!(next.stack[..next.stack.len() - 1], state.stack);
            assert_eq!(next.model[..next.model.len() - 1], state.model);
            assert_eq!(outer, state.ledger.active);
            queue.push_back(next);
        }
        if let Some((active, transfers)) = state.stack.last().copied() {
            if transfers < 2 {
                let mut next = state.clone();
                next.depth += 1;
                next.ledger.transfer(5, 2, 3);
                let top = next.stack.last_mut().unwrap();
                top.0.moved = true;
                top.1 += 1;
                let slot = next.model.last_mut().unwrap();
                slot[0] += 1;
                slot[1] += 5;
                assert_eq!(next.ledger.active, Some(top.0));
                assert_eq!(top.0.kind, active.kind);
                // A transfer only alters the innermost scope's model.
                if next.model.len() > 1 {
                    assert_eq!(
                        next.model[..next.model.len() - 1],
                        state.model[..state.model.len() - 1]
                    );
                }
                queue.push_back(next);
            }
        }
        if !state.stack.is_empty() {
            let mut next = state.clone();
            next.depth += 1;
            let completed = next.stack.pop().unwrap().0;
            next.model.pop();
            next.ledger.active = next.stack.last().map(|(active, _)| *active);
            assert_eq!(completed.moved, state.ledger.active.unwrap().moved);
            assert!(next.stack.len() <= state.stack.len());
            queue.push_back(next);
        }
    }
    assert!(seen.len() > 5);
}

#[test]
fn entry_rows_are_joined_per_kind_and_exclude_empty_rows() {
    let mut ledger = SyncLedger::new();
    ledger.begin_entry("first");
    ledger.count(SpanSyncKind::HaloExchange, 1, 8, 0, 6, 0);
    ledger.begin_entry("second");
    ledger.count(SpanSyncKind::HostWaitAll, 1, 0, 0, 0, 4);
    let rows: Vec<_> = ledger.rows().collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].0, "first");
    assert_eq!(super::rows(rows[0].1).len(), 1);
    assert_eq!(super::rows(rows[0].1)[0].kind, SpanSyncKind::HaloExchange);
    assert_eq!(super::rows(rows[0].1)[0].cluster_peer_bytes, 6);
    assert_eq!(rows[1].0, "second");
    assert_eq!(super::rows(rows[1].1)[0].kind, SpanSyncKind::HostWaitAll);
    assert_eq!(rows[1].1[SpanSyncKind::HostWaitAll as usize].blocked_ns, 4);
    assert_eq!(super::rows(rows[1].1)[0].blocked_ns, 4);
}
