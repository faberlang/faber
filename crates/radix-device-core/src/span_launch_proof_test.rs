//! Bounded exploration of launch IDs and encoded-prefix retirement.
use std::collections::{BTreeSet, VecDeque};

#[test]
fn launch_ledger_tracks_encoded_prefixes_and_never_reuses_burned_ids() {
    use super::LaunchLedger;
    use crate::runtime::LaunchId;

    // The environment can encode a prefix, fail before encoding, fail after
    // encoding (or with a child ID in the error), succeed, and retire work.
    // Physical IDs are unique until retirement, as in the child runtime.
    let mut queue = VecDeque::from([(LaunchLedger::<u8>::new(), None::<(LaunchId, bool)>)]);
    let mut seen = BTreeSet::new();
    while let Some((ledger, active)) = queue.pop_front() {
        if !seen.insert(format!("{}|{:?}|{:?}", ledger.next, ledger.pending, active)) {
            continue;
        }
        for (&child, &logical) in &ledger.pending {
            assert_eq!(ledger.logical(&child), Some(logical));
            assert!(logical.get() < ledger.next || active.is_some_and(|(id, _)| id == logical));
        }
        if let Some((id, encoded)) = active {
            assert_eq!(ledger.candidate(), Some(id));
            for child in 0..2 {
                if !ledger.pending.contains_key(&child) {
                    let mut next = ledger.clone();
                    next.record(child, id);
                    queue.push_back((next, Some((id, true))));
                }
            }
            // Success, or an error naming work even without an encoded prefix.
            let mut burned = ledger.clone();
            burned.consume(id);
            assert_eq!(burned.next, id.get() + 1);
            queue.push_back((burned, None));
            // A failure with no encoded work and no reported IDs keeps the ID.
            if !encoded {
                queue.push_back((ledger.clone(), None));
            }
        } else {
            if ledger.next <= 3 {
                queue.push_back((ledger.clone(), Some((ledger.candidate().unwrap(), false))));
            }
            let mut retired = ledger.clone();
            retired.retire();
            assert!(retired.pending.is_empty());
            assert_eq!(retired.next, ledger.next);
            queue.push_back((retired, None));
        }
        // A stale or future completion cannot consume the current candidate.
        let mut illegal = ledger.clone();
        illegal.consume(LaunchId::new(ledger.next + 1));
        assert_eq!(illegal.next, ledger.next);
        assert_eq!(illegal.pending, ledger.pending);
    }
    assert!(seen.len() > 10);
    let mut exhausted = LaunchLedger::<u8>::new();
    exhausted.next = u64::MAX;
    assert!(exhausted.candidate().is_none());
    exhausted.consume(LaunchId::new(u64::MAX));
    assert_eq!(exhausted.next, u64::MAX);
}

#[test]
fn completed_launch_accounting_bfs_is_atomic_and_coupled() {
    use super::{LaunchLedger, LaunchMode};
    use crate::runtime::{SpanEntryStats, SpanFallback, SpanStats};
    use std::collections::BTreeMap;

    let initial = (
        LaunchLedger::<u8>::new(),
        BTreeMap::<String, SpanEntryStats>::new(),
        SpanStats::default(),
        [(0, 0, 0, None); 2],
    );
    let mut queue = VecDeque::from([initial]);
    let mut seen = BTreeSet::new();
    while let Some((ledger, entries, span, model)) = queue.pop_front() {
        if !seen.insert(format!("{ledger:?}|{entries:?}|{span:?}|{model:?}")) {
            continue;
        }
        let totals = model.iter().fold((0, 0, 0), |sum, row| {
            (sum.0 + row.0, sum.1 + row.1, sum.2 + row.2)
        });
        assert_eq!(
            (
                span.split_launches,
                span.replicated_launches,
                span.first_launches
            ),
            totals
        );
        assert_eq!(ledger.next, 1 + totals.0 + totals.1 + totals.2);
        for (index, &(split, replicated, first, fallback)) in model.iter().enumerate() {
            let key = ["a", "b"][index];
            match entries.get(key) {
                Some(row) => {
                    assert_eq!(row.entry, key);
                    assert_eq!(
                        (
                            row.split_launches,
                            row.replicated_launches,
                            row.first_launches,
                            row.fallback
                        ),
                        (split, replicated, first, fallback)
                    );
                }
                None => assert_eq!((split, replicated, first, fallback), (0, 0, 0, None)),
            }
        }
        if ledger.next > 4 {
            continue;
        }
        for entry in 0..2 {
            for (mode, op) in [
                (LaunchMode::Split, 0),
                (LaunchMode::Replicated, 1),
                (LaunchMode::First(SpanFallback::Recipe), 2),
                (LaunchMode::First(SpanFallback::Unstated), 3),
            ] {
                let mut next = (ledger.clone(), entries.clone(), span.clone(), model);
                let id = next
                    .0
                    .complete(&mut next.1, &mut next.2, ["a", "b"][entry], mode)
                    .unwrap();
                assert_eq!(id.get(), ledger.next);
                match op {
                    0 => next.3[entry].0 += 1,
                    1 => next.3[entry].1 += 1,
                    2 => {
                        next.3[entry].2 += 1;
                        next.3[entry].3 = Some(SpanFallback::Recipe);
                    }
                    3 => {
                        next.3[entry].2 += 1;
                        next.3[entry].3 = Some(SpanFallback::Unstated);
                    }
                    _ => unreachable!(),
                }
                queue.push_back(next);
            }
        }
    }
    assert!(seen.len() > 100);
    let mut ledger = LaunchLedger::<u8>::new();
    ledger.next = u64::MAX;
    let mut entries = BTreeMap::new();
    let mut span = SpanStats::default();
    let before = span.clone();
    assert!(
        ledger
            .complete(&mut entries, &mut span, "a", LaunchMode::Split)
            .is_none()
    );
    assert_eq!(ledger.next, u64::MAX);
    assert!(entries.is_empty());
    assert_eq!(span, before);
}

#[test]
fn shared_failure_transition_preserves_prefix_and_translates_prior_ids_bfs() {
    use super::LaunchLedger;
    use crate::runtime::LaunchId;

    let mut queue = VecDeque::from([LaunchLedger::<LaunchId>::new()]);
    let mut seen = BTreeSet::new();
    while let Some(ledger) = queue.pop_front() {
        if !seen.insert(format!("{}|{:?}", ledger.next, ledger.pending)) {
            continue;
        }
        if ledger.next > 3 {
            continue;
        }
        let candidate = ledger.candidate().unwrap();
        // Child IDs are unique while pending. Errors may mention old, new,
        // unknown, or duplicate IDs in any order.
        for mask in 0..8 {
            let encoded: Vec<_> = (0..3)
                .map(|n| LaunchId::new(10 + n))
                .filter(|id| mask & (1 << (id.get() - 10)) != 0 && !ledger.pending.contains_key(id))
                .collect();
            for a in 0..4 {
                for b in 0..4 {
                    let reported: Vec<_> = [a, b]
                        .into_iter()
                        .filter(|n| *n != 3)
                        .map(|n| LaunchId::new(10 + n))
                        .collect();
                    let mut expected_map = ledger.pending.clone();
                    for id in &encoded {
                        expected_map.insert(*id, candidate);
                    }
                    let mut expected = Vec::new();
                    for child in &reported {
                        let logical = expected_map.get(child).copied().unwrap_or(candidate);
                        if !expected.contains(&logical) {
                            expected.push(logical);
                        }
                    }
                    let mut next = ledger.clone();
                    let translated =
                        next.failed_shared(candidate, encoded.clone(), reported.clone());
                    assert_eq!(translated, expected);
                    assert_eq!(next.pending, expected_map);
                    assert_eq!(
                        next.next,
                        ledger.next + u64::from(!encoded.is_empty() || !reported.is_empty())
                    );
                    queue.push_back(next);
                }
            }
        }
        let mut retired = ledger.clone();
        retired.retire();
        queue.push_back(retired);
    }
    assert!(seen.len() > 10);
}

#[test]
fn private_share_sequence_encodes_only_a_successful_prefix() {
    use super::{ShareNext, ShareSequence};
    for mask in 0..16 {
        let shares: Vec<_> = (0..4)
            .map(|i| (i, i + u64::from(mask & (1 << i) != 0)))
            .collect();
        let expected: Vec<_> = shares
            .iter()
            .enumerate()
            .filter_map(|(i, &(a, b))| (a != b).then_some((i, a, b)))
            .collect();
        for failure in 0..=expected.len() {
            let mut frame = ShareSequence::new(&shares);
            let mut encoded = Vec::new();
            loop {
                match frame.next() {
                    ShareNext::Request {
                        child,
                        first,
                        end,
                        pending,
                    } => {
                        assert_eq!((child, first, end), expected[encoded.len()]);
                        if encoded.len() == failure {
                            break;
                        }
                        encoded.push((child, first, end));
                        frame = pending.encoded();
                    }
                    ShareNext::Complete => {
                        assert_eq!(encoded, expected);
                        break;
                    }
                }
            }
            assert_eq!(encoded, expected[..failure]);
        }
    }
}

#[test]
fn translation_preserves_order_for_old_new_and_unknown_child_ids() {
    use super::LaunchLedger;
    use crate::runtime::LaunchId;
    let mut ledger = LaunchLedger::new();
    ledger.record(LaunchId::new(10), LaunchId::new(1));
    ledger.record(LaunchId::new(11), LaunchId::new(1));
    ledger.record(LaunchId::new(12), LaunchId::new(2));
    let reported = vec![10, 12, 11, 30, 30, 12]
        .into_iter()
        .map(LaunchId::new)
        .collect::<Vec<_>>();
    assert_eq!(
        ledger.translate(reported.clone(), None),
        vec![1, 2, 30]
            .into_iter()
            .map(LaunchId::new)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        ledger.translate(reported, Some(LaunchId::new(3))),
        vec![1, 2, 3]
            .into_iter()
            .map(LaunchId::new)
            .collect::<Vec<_>>()
    );
}
