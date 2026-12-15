//! Bounded exploration of nested receiver, argument and helper read policies.
use super::ReadScopes;
use std::collections::VecDeque;

#[test]
fn nested_read_scopes_restore_the_enclosing_policy() {
    let mut queue = VecDeque::from([(ReadScopes::default(), Vec::<bool>::new(), 0)]);
    while let Some((scope, model, depth)) = queue.pop_front() {
        assert_eq!(scope.suppressed(), model.last().copied().unwrap_or(false));
        if depth == 8 {
            continue;
        }
        for policy in [false, true] {
            let mut next = scope.clone();
            let mut expected = model.clone();
            next.enter(policy);
            expected.push(policy);
            queue.push_back((next, expected, depth + 1));
        }
        if !model.is_empty() {
            let mut next = scope.clone();
            let mut expected = model.clone();
            next.exit();
            expected.pop();
            queue.push_back((next, expected, depth + 1));
        }
    }
}

/// Explore invalidation across nested read contexts, including cycles and
/// repeated calls. Scope exit must not roll back facts invalidated in it.
#[test]
fn invalidation_is_monotone_across_nested_scopes() {
    use super::invalidate_reachable;
    use handroll::FxHashSet;

    // 0 reaches 1 and 2; 1 and 2 form a cycle. Each node is also an
    // independently callable root, so all invalidation orders are explored.
    let edges = |node: &u8| match node {
        0 => vec![1],
        1 => vec![2],
        2 => vec![1],
        _ => unreachable!(),
    };
    let closure = |node| match node {
        0 => vec![0, 1, 2],
        1 | 2 => vec![1, 2],
        _ => unreachable!(),
    };
    let mut queue = VecDeque::from([(
        ReadScopes::default(),
        FxHashSet::<u8>::default(),
        FxHashSet::<u8>::default(),
        0,
    )]);
    while let Some((scope, invalid, expected, depth)) = queue.pop_front() {
        assert_eq!(invalid, expected);
        if depth == 6 {
            continue;
        }
        for root in 0..3 {
            let mut next = invalid.clone();
            let mut oracle = expected.clone();
            invalidate_reachable(&mut next, root, &edges);
            oracle.extend(closure(root));
            queue.push_back((scope.clone(), next, oracle, depth + 1));
        }
        for policy in [false, true] {
            let mut next = scope.clone();
            next.enter(policy);
            queue.push_back((next, invalid.clone(), expected.clone(), depth + 1));
        }
        if !scope.0.is_empty() {
            let mut next = scope.clone();
            next.exit();
            queue.push_back((next, invalid.clone(), expected.clone(), depth + 1));
        }
    }
}

#[test]
fn helper_frames_select_alias_scope_and_restore_read_policy() {
    use super::{ScopeState, invalidate_reachable};
    use handroll::FxHashSet;

    // The root body and helper have distinct alias tables. Their invalidated
    // handles must be read from the selected table, not the previous frame.
    let mut aliases = [FxHashSet::default(), FxHashSet::default()];
    invalidate_reachable(&mut aliases[0], 0u8, &|_| vec![1]);
    invalidate_reachable(&mut aliases[1], 2u8, &|_| vec![]);
    let mut initial = ScopeState::<usize>::new();
    initial.reads.enter(true); // receiver context surrounding the first helper
    let mut queue = VecDeque::from([(initial, Vec::<usize>::new(), 0)]);
    while let Some((scope, model, depth)) = queue.pop_front() {
        let selected = scope.current().copied().unwrap_or(0);
        let expected = model.last().copied().unwrap_or(0);
        assert_eq!(selected, expected);
        assert_eq!(aliases[selected].contains(&0), expected == 0);
        assert_eq!(aliases[selected].contains(&1), expected == 0);
        assert_eq!(aliases[selected].contains(&2), expected == 1);
        assert_eq!(scope.reads.suppressed(), model.is_empty());
        if depth == 6 {
            continue;
        }
        for callee in 0..2 {
            let mut next = scope.clone();
            let mut expected = model.clone();
            next.enter_helper(callee);
            expected.push(callee);
            queue.push_back((next, expected, depth + 1));
        }
        if !model.is_empty() {
            let mut next = scope.clone();
            let mut expected = model.clone();
            next.exit_helper();
            expected.pop();
            queue.push_back((next, expected, depth + 1));
        }
    }
}

#[test]
fn write_ledger_keeps_only_group_wide_row_evidence() {
    use super::{Coordinate, RowOwnership, WrittenAccesses};
    use radix_hir::DefId;

    let certificate = |row: u8| RowOwnership::Leading {
        lane: DefId(0),
        offset: Coordinate::constant(row as i128),
    };
    type Write = (u8, Option<u8>);
    let mut queue = VecDeque::from([(WrittenAccesses::default(), Vec::<Write>::new())]);
    while let Some((ledger, history)) = queue.pop_front() {
        if history.len() == 5 {
            continue;
        }
        for address in 0..2 {
            for row in [None, Some(0), Some(1)] {
                let mut next = ledger.clone();
                let existing = history.iter().any(|(old, _)| *old != address);
                let common = history.first().and_then(|(_, first)| {
                    if history.iter().all(|(_, row)| row == first) {
                        *first
                    } else {
                        None
                    }
                });
                let expected_conflict = existing && (common.is_none() || common != row);
                let conflict = next.record(
                    vec![Coordinate::constant(address as i128)],
                    row.map(certificate),
                    None,
                );
                assert_eq!(
                    conflict, expected_conflict,
                    "{history:?} + ({address}, {row:?})"
                );
                let mut updated = history.clone();
                updated.push((address, row));
                let expected_ownership = updated.first().and_then(|(_, first)| {
                    if updated.iter().all(|(_, row)| row == first) {
                        *first
                    } else {
                        None
                    }
                });
                assert_eq!(next.ownership, expected_ownership.map(certificate));
                assert_eq!(
                    next.coordinates.len(),
                    if updated.iter().any(|(x, _)| *x != address) {
                        2
                    } else {
                        1
                    }
                );
                queue.push_back((next, updated));
            }
        }
    }
}

#[test]
fn scoped_alias_substitution_never_recovers_invalid_provenance() {
    use super::{Facts, Root, ScopeState, field_facts, invalidate_reachable, substitute_roots};
    use handroll::{FxHashMap, FxHashSet};
    use radix_hir::DefId;

    let param = Root::Def(DefId(1));
    let root = Root::Def(DefId(2));
    let mut poisoned = FxHashSet::default();
    invalidate_reachable(&mut poisoned, root, &|_| vec![]);
    let field = radix_lexer::Symbol(0);
    let fields = FxHashMap::from_iter([((root, field), Facts::fresh(root))]);
    let clear = FxHashSet::default();
    let alternatives = [
        field_facts(Facts::fresh(root), field, &fields, &clear),
        field_facts(Facts::fresh(root), field, &fields, &poisoned),
    ];
    let tables = alternatives.map(|value| FxHashMap::from_iter([(param, value)]));
    let mut queue = VecDeque::from([(ScopeState::<usize>::new(), Vec::<usize>::new(), 0)]);
    while let Some((scope, model, depth)) = queue.pop_front() {
        if let Some(&selected) = scope.current() {
            let facts = substitute_roots(Facts::fresh(param), &tables[selected]);
            assert_eq!(facts.unknown, selected == 1);
            if selected == 1 {
                assert!(poisoned.contains(&root));
                assert!(facts.storage.is_empty());
            } else {
                assert_eq!(facts, Facts::fresh(root));
            }
            assert_eq!(Some(&selected), model.last());
        } else {
            assert!(model.is_empty());
        }
        if depth == 6 {
            continue;
        }
        for table in 0..2 {
            let mut next = scope.clone();
            let mut expected = model.clone();
            next.enter_helper(table);
            expected.push(table);
            queue.push_back((next, expected, depth + 1));
        }
        if !model.is_empty() {
            let mut next = scope.clone();
            let mut expected = model.clone();
            next.exit_helper();
            expected.pop();
            queue.push_back((next, expected, depth + 1));
        }
    }
}
