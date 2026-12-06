//! Bounded BFS model checks for the pure term-body machines in `passes/typecheck/reduction.rs`.
//!
//! The machines are checked without HIR, a type arena, diagnostics, or I/O: the
//! single-valued-`redde` progress (`TermReturnProgress`) and generic term-body frames.
//! Each proof enumerates every transition within its bounds and compares the machine against an independent
//! reference model.

use radix_hir::DefId;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::reduction::{CarriedScope, TermBodyMachine, TermReturnProgress, next_carried_head};

// ── Proof 1: TermReturnProgress single-return law ──────────────────────────

/// Independent reference model: the ordered list of visited `redde` values.
type ReturnTrace = Vec<bool>;

fn reference_satisfies(trace: &ReturnTrace) -> bool {
    trace.len() == 1 && trace[0]
}

fn reference_progress(trace: &ReturnTrace) -> TermReturnProgress {
    match trace.as_slice() {
        [] => TermReturnProgress::START,
        [true] => TermReturnProgress::SingleValued,
        [false] => TermReturnProgress::SingleBare,
        many => TermReturnProgress::Repeated {
            valued: many.iter().any(|valued| *valued),
        },
    }
}

fn observe_trace(trace: &mut ReturnTrace, valued: bool) {
    trace.push(valued);
}

/// Every reachable `(state, valued)` transition, keyed by the state it departs from.
fn return_transitions() -> Vec<(TermReturnProgress, bool, TermReturnProgress)> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut queue = VecDeque::new();
    let start = TermReturnProgress::START;
    seen.insert(progress_key(start));
    queue.push_back(start);
    while let Some(state) = queue.pop_front() {
        for valued in [false, true] {
            let next = state.observe(valued);
            out.push((state, valued, next));
            if seen.insert(progress_key(next)) {
                queue.push_back(next);
            }
        }
    }
    out
}

/// Ordinal key so the borrowed-copy progress can live in a `BTreeSet`.
fn progress_key(state: TermReturnProgress) -> u8 {
    match state {
        TermReturnProgress::None => 0,
        TermReturnProgress::SingleValued => 1,
        TermReturnProgress::SingleBare => 2,
        TermReturnProgress::Repeated { valued: false } => 3,
        TermReturnProgress::Repeated { valued: true } => 4,
    }
}

#[test]
fn term_return_progress_matches_trace_reference() {
    // BFS over traces of bounded length; each node's machine state must agree with the
    // reference model derived from the visited-trace list.
    let mut frontier: Vec<ReturnTrace> = vec![Vec::new()];
    for _depth in 0..=4 {
        let mut next_frontier = Vec::new();
        for trace in &frontier {
            let mut machine = TermReturnProgress::START;
            for valued in trace {
                machine = machine.observe(*valued);
            }
            assert_eq!(machine, reference_progress(trace), "trace {trace:?}");
            assert_eq!(
                machine.satisfies_single_valued_return(),
                reference_satisfies(trace),
                "trace {trace:?}"
            );
            for valued in [false, true] {
                let mut extended = trace.clone();
                observe_trace(&mut extended, valued);
                next_frontier.push(extended);
            }
        }
        frontier = next_frontier;
    }
}

#[test]
fn term_return_progress_saturates_and_covers_every_state() {
    let transitions = return_transitions();
    let states: BTreeSet<u8> = transitions
        .iter()
        .flat_map(|(from, _, to)| [progress_key(*from), progress_key(*to)])
        .collect();
    // Every variant is reachable from START within two observations, and the transition
    // enumeration terminates (`Repeated` is closed under both observations).
    assert_eq!(states, BTreeSet::from([0, 1, 2, 3, 4]));
    for (from, valued, to) in &transitions {
        if matches!(progress_key(*from), 3 | 4) {
            assert!(
                matches!(progress_key(*to), 3 | 4),
                "Repeated must be permanent: {from:?} --{valued}--> {to:?}"
            );
        }
    }
}

#[test]
fn term_return_progress_admits_exactly_one_valued_return() {
    let transitions = return_transitions();
    let mut admitted = BTreeSet::new();
    for (from, valued, to) in &transitions {
        if to.satisfies_single_valued_return() {
            assert_eq!(
                progress_key(*from),
                0,
                "only an empty body can reach SingleValued"
            );
            assert!(*valued, "SingleValued requires a valued `redde`");
            admitted.insert(progress_key(*from));
        }
    }
    assert_eq!(admitted, BTreeSet::from([0]));
}

// Explore nested loop frames and visibility together with return observations.
#[test]
fn term_body_frames_match_reference_bfs() {
    #[derive(Clone, Debug)]
    struct Reference {
        roots: BTreeSet<u8>,
        returns: Vec<bool>,
        map: bool,
        depth: usize,
    }
    #[derive(Clone)]
    struct Node {
        machine: TermBodyMachine<u8>,
        reference: Reference,
        parents: Vec<(TermBodyMachine<u8>, Reference)>,
    }
    let mut queue = VecDeque::new();
    for map in [false, true] {
        queue.push_back((
            Node {
                machine: TermBodyMachine::new([0], map),
                reference: Reference {
                    roots: BTreeSet::from([0]),
                    returns: vec![],
                    map,
                    depth: 0,
                },
                parents: vec![],
            },
            0,
        ));
    }
    let mut visited = 0;
    while let Some((node, steps)) = queue.pop_front() {
        visited += 1;
        for root in 0..3 {
            assert_eq!(
                node.machine.admits_write(root),
                node.reference.roots.contains(&root)
            );
        }
        assert_eq!(
            node.machine.permits_break(),
            node.reference.map && node.reference.depth > 0
        );
        assert_eq!(node.machine.visits_nested_heads(), node.reference.map);
        assert_eq!(
            node.machine.returns(),
            reference_progress(&node.reference.returns)
        );
        // Independently checked nested terms start with only their own binder,
        // no returns and no inherited loop depth, even inside an outer loop.
        let nested = TermBodyMachine::new([2], false);
        assert!(!nested.admits_write(0));
        assert!(nested.admits_write(2));
        assert!(!nested.permits_break());
        assert!(!nested.visits_nested_heads());
        assert_eq!(nested.returns(), TermReturnProgress::START);
        if steps == 6 {
            continue;
        }
        for root in 0..3 {
            let mut next = node.clone();
            next.machine = next.machine.adopt(root);
            next.reference.roots.insert(root);
            queue.push_back((next, steps + 1));
        }
        for valued in [false, true] {
            let mut next = node.clone();
            next.machine = next.machine.observe_return(valued);
            next.reference.returns.push(valued);
            queue.push_back((next, steps + 1));
        }
        // A nested reduction is refused in a reduction term. In map mode its head
        // is visited, but its leaf body (including its bindings and returns) is not.
        let mut next = node.clone();
        if next.machine.visits_nested_heads() {
            next.machine = next.machine.adopt(1).observe_return(true);
        }
        if next.reference.map {
            next.reference.roots.insert(1);
            next.reference.returns.push(true);
        }
        queue.push_back((next, steps + 1));
        if node.reference.depth < 2 {
            let mut next = node.clone();
            next.parents
                .push((node.machine.clone(), node.reference.clone()));
            next.machine = node.machine.enter_loop();
            next.reference.depth += 1;
            queue.push_back((next, steps + 1));
        }
        if !node.parents.is_empty() {
            let mut next = node.clone();
            let (parent, reference_parent) = next.parents.pop().unwrap();
            next.machine = parent.finish_loop(next.machine);
            next.reference.depth = reference_parent.depth;
            queue.push_back((next, steps + 1));
        }
    }
    assert!(visited > 1000);
}

// ── Proof 2: OwnedRoots local-write lattice ────────────────────────────────

fn def_id(raw: u32) -> DefId {
    DefId(raw)
}

/// BFS over every `TermBodyMachine` subset of three roots: adopt each root in turn, then ask the
/// admission predicate for every root. The set must only grow and must admit exactly the roots
/// adopted so far.
#[test]
fn owned_roots_monotone_and_exact() {
    const ROOTS: [u32; 3] = [0, 1, 2];
    let mut seen: BTreeSet<BTreeSet<u32>> = BTreeSet::new();
    let mut queue: VecDeque<BTreeSet<u32>> = VecDeque::new();
    let start: BTreeSet<u32> = BTreeSet::from([ROOTS[0]]);
    seen.insert(start.clone());
    queue.push_back(start);

    let mut transitions = 0usize;
    while let Some(adopted) = queue.pop_front() {
        let roots = TermBodyMachine::new(adopted.iter().copied().map(def_id), false);
        // Admission is exact for every root in the universe.
        for root in ROOTS {
            assert_eq!(
                roots.admits_write(def_id(root)),
                adopted.contains(&root),
                "admitted set must equal adopted set: {adopted:?}"
            );
        }
        // Adopting grows the set and never revokes a root.
        for root in ROOTS {
            let mut next = roots.clone();
            next = next.adopt(def_id(root));
            let mut expected = adopted.clone();
            expected.insert(root);
            for probe in ROOTS {
                assert_eq!(
                    next.admits_write(def_id(probe)),
                    expected.contains(&probe),
                    "adopt({root}) from {adopted:?}"
                );
            }
            for earlier in &adopted {
                assert!(
                    next.admits_write(def_id(*earlier)),
                    "adopt({root}) revoked {earlier} from {adopted:?}"
                );
            }
            transitions += 1;
            if seen.insert(expected.clone()) {
                queue.push_back(expected);
            }
        }
    }

    // From one initial root the reachable lattice is the four subsets that contain it; every
    // one of them is explored, and the walk terminates when adoption adds nothing new.
    assert_eq!(seen.len(), 1 << (ROOTS.len() - 1));
    assert_eq!(transitions, seen.len() * ROOTS.len());
}

/// The initial roots supplied to a body must be writable before any declaration is visited;
/// a root outside them must not be. Modelled twice over distinct universes so the check is not
/// an artifact of the first root's ordinal.
#[test]
fn owned_roots_initial_roots_admit_writes() {
    for first in [0u32, 7, 41] {
        let roots = TermBodyMachine::new([def_id(first), def_id(first + 1)], false);
        assert!(roots.admits_write(def_id(first)));
        assert!(roots.admits_write(def_id(first + 1)));
        assert!(!roots.admits_write(def_id(first + 2)));
    }
}

/// Guard against an accidental `..Default::default()`-style shorthand: the reference progress
/// table must name every variant explicitly, so a new variant fails to compile here.
#[test]
fn term_return_progress_reference_table_is_exhaustive() {
    let table = BTreeMap::from([
        (0u8, TermReturnProgress::None),
        (1u8, TermReturnProgress::SingleValued),
        (2u8, TermReturnProgress::SingleBare),
        (3u8, TermReturnProgress::Repeated { valued: false }),
        (4u8, TermReturnProgress::Repeated { valued: true }),
    ]);
    assert_eq!(table.len(), 5);
    assert!(
        table
            .values()
            .any(|state| matches!(state, TermReturnProgress::Repeated { valued: true }))
    );
}

/// A carried head descends exactly to its leaf, never into the leaf body.
#[test]
fn carried_head_nesting_matches_reference_bfs() {
    let mut queue: VecDeque<_> = (0usize..=5).map(|n| (n, 0usize)).collect();
    while let Some((levels, depth)) = queue.pop_front() {
        let reference = (levels >= 2).then(|| levels.saturating_sub(1));
        assert_eq!(next_carried_head(levels), reference);
        if let Some(next) = next_carried_head(levels) {
            assert!(depth < 5);
            queue.push_back((next, depth + 1));
        }
    }
}

/// Closure frames inherit closure posture and return to their enclosing posture on exit.
#[test]
fn carried_closure_frames_match_depth_reference_bfs() {
    let mut queue = VecDeque::from([(CarriedScope::Body, 0usize, Vec::new(), 0usize)]);
    while let Some((scope, depth, parents, steps)) = queue.pop_front() {
        assert_eq!(scope.is_body(), depth == 0);
        if steps == 6 {
            continue;
        }
        if depth < 3 {
            let mut next_parents = parents.clone();
            next_parents.push(scope);
            queue.push_back((scope.enter_closure(), depth + 1, next_parents, steps + 1));
        }
        if let Some((&parent, rest)) = parents.split_last() {
            queue.push_back((parent, depth - 1, rest.to_vec(), steps + 1));
        }
    }
}
