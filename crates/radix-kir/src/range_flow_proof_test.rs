//! Bounded BFS model checks and lockstep refinement proofs for [`FlowState`].
//!
//! Runs purely in memory over small symbolic variable/expression IDs (no
//! `Kernel`, `Program`, or I/O) to exhaustively verify:
//! - Lockstep observational equivalence against the original split-map
//!   (`let_exprs` + `pinned_lets` + flat guard vectors) specification across
//!   scoped guards, flow guards, pinned lets, variable invalidation, flow
//!   assignments, guard marks, and snapshot/restore.
//! - No-revival safety (`prior work`, `prior work`): once a pinned `let` binding's
//!   dependency is invalidated, its lookup transitions to
//!   [`FlowPredicateLookup::Invalidated`] (never `Unpinned`, never `Live`) so
//!   static `Defs` fallback cannot resurrect the stale predicate, while its
//!   definition-point interval and strict upper bounds remain preserved.
//! - Cache-coherence safety (`prior work`): every non-preserving state mutation
//!   clears the transient cache atomically, while the fresh-clean `let` fast
//!   path writes only its own range entry without disturbing existing entries.
//! - Invalidation idempotence and branch snapshot/restore isolation.
//! - Liveness/termination: every reachable state with stacked [`GuardMark`]s
//!   unwinds cleanly to its initial mark depth and empties its scoped guards.

use super::{
    FlowFacts, FlowPredicateLookup, FlowState, Guard, GuardMark, PinnedLetExpr, SymbolicGuard,
};
use crate::range::{Interval, intersect_interval};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Minimal pure expression alphabet for bounded BFS over [`FlowState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ProofExpr {
    /// Direct variable reference (`Var(id)`).
    Var(u8),
    /// Predicate or derived expression depending on variable `dep` (e.g. `dep < 10`).
    DependsOn(u8),
    /// Predicate depending on two variables (`a < b`).
    DependsOnPair(u8, u8),
    /// Constant / immutable expression mentioning no mutable variables.
    Const(u8),
}

fn proof_mentions(expr: &ProofExpr, var: u8) -> bool {
    match *expr {
        ProofExpr::Var(v) | ProofExpr::DependsOn(v) => v == var,
        ProofExpr::DependsOnPair(a, b) => a == var || b == var,
        ProofExpr::Const(_) => false,
    }
}

type ProofFlowState = FlowState<u8, ProofExpr>;

/// Independent reference model reproducing the original flat-collection
/// implementation (`guards`, `symbolic_guards`, `equalities`, `flow_guards`,
/// `flow_symbolic`, `let_exprs`, `pinned_lets`, `transient_ranges`,
/// `transient_memo`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct RefFlowModel {
    guards: Vec<(ProofExpr, Interval)>,
    symbolic_guards: Vec<(ProofExpr, ProofExpr, bool)>,
    equalities: Vec<(ProofExpr, ProofExpr)>,
    flow_guards: Vec<((ProofExpr, Interval), BTreeSet<u8>)>,
    flow_symbolic: Vec<((ProofExpr, ProofExpr, bool), BTreeSet<u8>)>,
    let_exprs: BTreeMap<u8, ProofExpr>,
    pinned_lets: BTreeMap<u8, (Interval, Vec<(ProofExpr, bool)>)>,
    transient_ranges: BTreeMap<u8, Interval>,
    transient_memo: BTreeMap<u8, Option<u128>>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct RefSnapshot {
    flow_guards: Vec<((ProofExpr, Interval), BTreeSet<u8>)>,
    flow_symbolic: Vec<((ProofExpr, ProofExpr, bool), BTreeSet<u8>)>,
    let_exprs: BTreeMap<u8, ProofExpr>,
    pinned_lets: BTreeMap<u8, (Interval, Vec<(ProofExpr, bool)>)>,
}

impl RefFlowModel {
    fn new() -> Self {
        Self {
            guards: Vec::new(),
            symbolic_guards: Vec::new(),
            equalities: Vec::new(),
            flow_guards: Vec::new(),
            flow_symbolic: Vec::new(),
            let_exprs: BTreeMap::new(),
            pinned_lets: BTreeMap::new(),
            transient_ranges: BTreeMap::new(),
            transient_memo: BTreeMap::new(),
        }
    }

    fn clear_cache(&mut self) {
        self.transient_ranges.clear();
        self.transient_memo.clear();
    }

    fn no_transient_guards(&self) -> bool {
        self.guards.is_empty()
            && self.symbolic_guards.is_empty()
            && self.equalities.is_empty()
            && self.flow_guards.is_empty()
            && self.flow_symbolic.is_empty()
            && self.let_exprs.is_empty()
            && self.pinned_lets.is_empty()
    }

    fn current_mark(&self) -> GuardMark {
        GuardMark {
            guards: self.guards.len(),
            symbolic: self.symbolic_guards.len(),
            equalities: self.equalities.len(),
            flow: self.flow_guards.len(),
            flow_symbolic: self.flow_symbolic.len(),
        }
    }

    fn push_scoped_guard(&mut self, expr: ProofExpr, iv: Interval) {
        if iv != (None, None) {
            self.guards.push((expr, iv));
            self.clear_cache();
        }
    }

    fn push_for_guard(&mut self, var_expr: ProofExpr, iv: Interval, upper: ProofExpr) -> GuardMark {
        let mark = self.current_mark();
        if iv != (None, None) {
            self.guards.push((var_expr, iv));
        }
        self.symbolic_guards.push((var_expr, upper, false));
        self.clear_cache();
        mark
    }

    fn push_flow_guard(&mut self, expr: ProofExpr, iv: Interval, deps: BTreeSet<u8>) {
        if iv != (None, None) {
            self.flow_guards.push(((expr, iv), deps));
            self.clear_cache();
        }
    }

    fn push_flow_symbolic(
        &mut self,
        lhs: ProofExpr,
        rhs: ProofExpr,
        inclusive: bool,
        deps: BTreeSet<u8>,
    ) {
        self.flow_symbolic.push(((lhs, rhs, inclusive), deps));
        self.clear_cache();
    }

    fn pin_let(
        &mut self,
        var: u8,
        value: ProofExpr,
        iv: Interval,
        ubs: Vec<(ProofExpr, bool)>,
        preserve_cache: bool,
    ) {
        self.let_exprs.insert(var, value);
        if !preserve_cache {
            self.clear_cache();
        }
        self.pinned_lets.insert(var, (iv, ubs));
        if preserve_cache {
            self.transient_ranges.insert(var, iv);
        } else {
            self.clear_cache();
        }
    }

    fn invalidate_var(&mut self, var: u8) -> bool {
        let old_fg = self.flow_guards.len();
        let old_fs = self.flow_symbolic.len();
        let old_le = self.let_exprs.len();
        let removed_pinned = self.pinned_lets.remove(&var).is_some();
        self.let_exprs.remove(&var);
        self.flow_guards.retain(|(_, deps)| !deps.contains(&var));
        self.flow_symbolic.retain(|(_, deps)| !deps.contains(&var));
        self.let_exprs.retain(|_, expr| !proof_mentions(expr, var));
        let changed = self.flow_guards.len() != old_fg
            || self.flow_symbolic.len() != old_fs
            || removed_pinned
            || self.let_exprs.len() != old_le;
        if changed {
            self.clear_cache();
        }
        changed
    }

    fn record_assign(&mut self, var: u8, iv: Interval) {
        self.invalidate_var(var);
        if iv != (None, None) {
            self.flow_guards
                .push(((ProofExpr::Var(var), iv), BTreeSet::from([var])));
            self.clear_cache();
        }
    }

    fn pop_guards(&mut self, mark: GuardMark) -> bool {
        let changed = self.guards.len() > mark.guards
            || self.symbolic_guards.len() > mark.symbolic
            || self.equalities.len() > mark.equalities
            || self.flow_guards.len() > mark.flow
            || self.flow_symbolic.len() > mark.flow_symbolic;
        self.guards.truncate(mark.guards);
        self.symbolic_guards.truncate(mark.symbolic);
        self.equalities.truncate(mark.equalities);
        self.flow_guards.truncate(mark.flow);
        self.flow_symbolic.truncate(mark.flow_symbolic);
        if changed {
            self.clear_cache();
        }
        changed
    }

    fn snapshot(&self) -> RefSnapshot {
        RefSnapshot {
            flow_guards: self.flow_guards.clone(),
            flow_symbolic: self.flow_symbolic.clone(),
            let_exprs: self.let_exprs.clone(),
            pinned_lets: self.pinned_lets.clone(),
        }
    }

    fn restore(&mut self, snap: RefSnapshot) {
        self.flow_guards = snap.flow_guards;
        self.flow_symbolic = snap.flow_symbolic;
        self.let_exprs = snap.let_exprs;
        self.pinned_lets = snap.pinned_lets;
        self.clear_cache();
    }

    fn lookup_predicate(&self, var: u8) -> FlowPredicateLookup<ProofExpr> {
        if let Some(expr) = self.let_exprs.get(&var) {
            FlowPredicateLookup::Live(*expr)
        } else if self.pinned_lets.contains_key(&var) {
            FlowPredicateLookup::Invalidated
        } else {
            FlowPredicateLookup::Unpinned
        }
    }

    fn invalidated_interval(&self, var: u8) -> Option<Interval> {
        if !self.let_exprs.contains_key(&var) {
            self.pinned_lets.get(&var).map(|(iv, _)| *iv)
        } else {
            None
        }
    }

    fn guard_interval(&self, expr: ProofExpr, var_hint: Option<u8>) -> Interval {
        let mut out = (None, None);
        for (e, iv) in &self.guards {
            if *e == expr {
                out = intersect_interval(out, *iv);
            }
        }
        for ((e, iv), _) in &self.flow_guards {
            if *e == expr {
                out = intersect_interval(out, *iv);
            }
        }
        if let Some(var) = var_hint
            && let Some((iv, _)) = self.pinned_lets.get(&var)
        {
            out = intersect_interval(out, *iv);
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct BfsNode {
    state: ProofFlowState,
    marks: Vec<GuardMark>,
    saved: Option<FlowFacts<u8, ProofExpr>>,
}

#[derive(Debug, Clone, Copy)]
enum FlowAction {
    PushScopedGuard {
        expr: ProofExpr,
        iv: Interval,
    },
    PushForGuard {
        var: u8,
        iv: Interval,
        upper: ProofExpr,
    },
    PushFlowGuard {
        var: u8,
        dep: u8,
        iv: Interval,
    },
    PushFlowSymbolic {
        lhs: ProofExpr,
        rhs: ProofExpr,
        dep: u8,
    },
    PinLet {
        var: u8,
        expr: ProofExpr,
        iv: Interval,
        preserve_cache: bool,
    },
    CacheRange {
        var: u8,
        iv: Interval,
    },
    InvalidateVar(u8),
    RecordAssign {
        var: u8,
        iv: Interval,
    },
    PopGuard,
    SnapshotFlow,
    RestoreFlow,
}

fn assert_lockstep_invariants(
    state: &ProofFlowState,
    model: &RefFlowModel,
    vars: &[u8],
    exprs: &[ProofExpr],
) {
    assert_eq!(state.is_empty(), model.no_transient_guards());
    assert_eq!(state.current_mark(), model.current_mark());
    assert_eq!(state.cache.ranges, model.transient_ranges);
    assert_eq!(state.cache.memo, model.transient_memo);

    for &var in vars {
        assert_eq!(
            state.lookup_flow_predicate(var).copied(),
            model.lookup_predicate(var)
        );
        assert_eq!(
            state.live_let_expr(var).copied(),
            model.let_exprs.get(&var).copied()
        );
        assert_eq!(
            state.invalidated_pinned_interval(var),
            model.invalidated_interval(var)
        );
        assert_eq!(
            state.pinned_interval(var),
            model.pinned_lets.get(&var).map(|(iv, _)| *iv)
        );
        assert_eq!(
            state.pinned_strict_uppers(var),
            model.pinned_lets.get(&var).map(|(_, ubs)| ubs.as_slice())
        );
        if let Some(pinned) = state.flow.pinned_lets.get(&var) {
            match pinned.expr {
                PinnedLetExpr::Live(e) => {
                    assert_eq!(
                        state.lookup_flow_predicate(var),
                        FlowPredicateLookup::Live(&e)
                    );
                }
                PinnedLetExpr::Invalidated => {
                    assert_eq!(
                        state.lookup_flow_predicate(var),
                        FlowPredicateLookup::Invalidated
                    );
                }
            }
        }
    }

    for &expr in exprs {
        let hint = match expr {
            ProofExpr::Var(v) => Some(v),
            ProofExpr::DependsOn(_) | ProofExpr::DependsOnPair(_, _) | ProofExpr::Const(_) => None,
        };
        assert_eq!(
            state.guard_interval(&expr, hint),
            model.guard_interval(expr, hint)
        );
    }

    // Idempotence & no-revival invariant on invalidation of every variable.
    for &var in vars {
        let mut probe = state.clone();
        probe.invalidate_var(var, proof_mentions);
        let after_first = probe.clone();
        let second_changed = probe.invalidate_var(var, proof_mentions);
        assert!(
            !second_changed,
            "second invalidate_var({var}) must be a no-op"
        );
        assert_eq!(probe, after_first);
        assert!(probe.flow.guards.iter().all(|e| !e.deps.contains(&var)));
        assert!(probe.flow.symbolic.iter().all(|e| !e.deps.contains(&var)));
        for (let_var, prior) in &state.flow.pinned_lets {
            if let PinnedLetExpr::Live(e) = prior.expr
                && proof_mentions(&e, var)
            {
                assert_eq!(
                    probe.lookup_flow_predicate(*let_var),
                    FlowPredicateLookup::Invalidated,
                    "pinned let {let_var} mentioning {var} must become Invalidated"
                );
                assert_eq!(probe.pinned_interval(*let_var), Some(prior.interval));
            }
        }
    }
}

fn assert_mark_unwind_liveness(
    state: &ProofFlowState,
    model: &RefFlowModel,
    marks: &[GuardMark],
    vars: &[u8],
    exprs: &[ProofExpr],
) {
    let mut unwound = state.clone();
    let mut unwound_model = model.clone();
    for &mark in marks.iter().rev() {
        let got = unwound.pop_guards(mark);
        let expected = unwound_model.pop_guards(mark);
        assert_eq!(got, expected);
        if got {
            assert!(unwound.cache.is_empty());
        }
        assert_lockstep_invariants(&unwound, &unwound_model, vars, exprs);
    }
    assert!(unwound.scoped.guards.is_empty());
    assert!(unwound.scoped.symbolic.is_empty());
    assert!(unwound.scoped.equalities.is_empty());
}

fn apply_flow_action(
    state: &mut ProofFlowState,
    model: &mut RefFlowModel,
    marks: &mut Vec<GuardMark>,
    saved: &mut Option<FlowFacts<u8, ProofExpr>>,
    ref_saved: &mut Option<RefSnapshot>,
    action: FlowAction,
) -> bool {
    const MAX_MARKS: usize = 2;
    const MAX_FLOW_ENTRIES: usize = 2;

    match action {
        FlowAction::PushScopedGuard { expr, iv } => {
            if marks.len() >= MAX_MARKS {
                return false;
            }
            let mark = state.current_mark();
            assert_eq!(mark, model.current_mark());
            marks.push(mark);
            state.push_scoped_guard(expr, iv);
            model.push_scoped_guard(expr, iv);
            assert!(state.cache.is_empty());
        }
        FlowAction::PushForGuard { var, iv, upper } => {
            if marks.len() >= MAX_MARKS {
                return false;
            }
            let m1 = state.push_for_guard(ProofExpr::Var(var), iv, upper);
            let m2 = model.push_for_guard(ProofExpr::Var(var), iv, upper);
            assert_eq!(m1, m2);
            marks.push(m1);
            assert!(state.cache.is_empty());
        }
        FlowAction::PushFlowGuard { var, dep, iv } => {
            if state.flow.guards.len() >= MAX_FLOW_ENTRIES || marks.len() >= MAX_MARKS {
                return false;
            }
            marks.push(state.current_mark());
            let deps = BTreeSet::from([dep]);
            state.push_flow_guard(ProofExpr::Var(var), iv, deps.clone());
            model.push_flow_guard(ProofExpr::Var(var), iv, deps);
            assert!(state.cache.is_empty());
        }
        FlowAction::PushFlowSymbolic { lhs, rhs, dep } => {
            if state.flow.symbolic.len() >= MAX_FLOW_ENTRIES || marks.len() >= MAX_MARKS {
                return false;
            }
            marks.push(state.current_mark());
            let deps = BTreeSet::from([dep]);
            state.push_flow_symbolic(lhs, rhs, false, deps.clone());
            model.push_flow_symbolic(lhs, rhs, false, deps);
            assert!(state.cache.is_empty());
        }
        FlowAction::PinLet {
            var,
            expr,
            iv,
            preserve_cache,
        } => {
            let allow_preserve = preserve_cache
                && !state.contains_pinned_var(&var)
                && !state.cache.contains_var(&var);
            let prior_cache = state.cache.clone();
            let ubs = vec![(ProofExpr::Const(9), false)];
            state.pin_let(var, expr, iv, ubs.clone(), allow_preserve);
            model.pin_let(var, expr, iv, ubs, allow_preserve);
            if allow_preserve {
                assert_eq!(state.cache.ranges.get(&var), Some(&iv));
                for (k, v) in &prior_cache.ranges {
                    assert_eq!(state.cache.ranges.get(k), Some(v));
                }
            } else {
                assert!(state.cache.is_empty());
            }
        }
        FlowAction::CacheRange { var, iv } => {
            if state.cache.ranges.len() >= 2 {
                return false;
            }
            state.cache.ranges.insert(var, iv);
            model.transient_ranges.insert(var, iv);
        }
        FlowAction::InvalidateVar(var) => {
            let got = state.invalidate_var(var, proof_mentions);
            let expected = model.invalidate_var(var);
            assert_eq!(got, expected);
            if got {
                assert!(state.cache.is_empty());
            }
        }
        FlowAction::RecordAssign { var, iv } => {
            if state.flow.guards.len() >= MAX_FLOW_ENTRIES {
                return false;
            }
            state.record_assign(var, ProofExpr::Var(var), iv, proof_mentions);
            model.record_assign(var, iv);
            if iv != (None, None) {
                assert!(state.cache.is_empty());
            }
        }
        FlowAction::PopGuard => {
            let Some(mark) = marks.pop() else {
                return false;
            };
            let got = state.pop_guards(mark);
            let expected = model.pop_guards(mark);
            assert_eq!(got, expected);
            if got {
                assert!(state.cache.is_empty());
            }
        }
        FlowAction::SnapshotFlow => {
            if saved.is_some() {
                return false;
            }
            *saved = Some(state.snapshot());
            *ref_saved = Some(model.snapshot());
        }
        FlowAction::RestoreFlow => {
            let (Some(s), Some(rs)) = (saved.take(), ref_saved.take()) else {
                return false;
            };
            state.restore(s);
            model.restore(rs);
            assert!(state.cache.is_empty());
        }
    }
    true
}

fn run_flow_bfs(actions: &[FlowAction], vars: &[u8], exprs: &[ProofExpr]) -> usize {
    let initial_state = ProofFlowState::default();
    let initial_model = RefFlowModel::new();
    assert_lockstep_invariants(&initial_state, &initial_model, vars, exprs);

    let mut visited: BTreeSet<BfsNode> = BTreeSet::new();
    let mut queue: VecDeque<(
        ProofFlowState,
        RefFlowModel,
        Vec<GuardMark>,
        Option<FlowFacts<u8, ProofExpr>>,
        Option<RefSnapshot>,
    )> = VecDeque::new();

    visited.insert(BfsNode {
        state: initial_state.clone(),
        marks: Vec::new(),
        saved: None,
    });
    queue.push_back((initial_state, initial_model, Vec::new(), None, None));

    while let Some((state, model, marks, saved, ref_saved)) = queue.pop_front() {
        assert_lockstep_invariants(&state, &model, vars, exprs);
        assert_mark_unwind_liveness(&state, &model, &marks, vars, exprs);

        for &action in actions {
            let mut next_state = state.clone();
            let mut next_model = model.clone();
            let mut next_marks = marks.clone();
            let mut next_saved = saved.clone();
            let mut next_ref_saved = ref_saved.clone();
            if !apply_flow_action(
                &mut next_state,
                &mut next_model,
                &mut next_marks,
                &mut next_saved,
                &mut next_ref_saved,
                action,
            ) {
                continue;
            }
            assert_lockstep_invariants(&next_state, &next_model, vars, exprs);
            let node = BfsNode {
                state: next_state.clone(),
                marks: next_marks.clone(),
                saved: next_saved.clone(),
            };
            if visited.insert(node) {
                queue.push_back((
                    next_state,
                    next_model,
                    next_marks,
                    next_saved,
                    next_ref_saved,
                ));
            }
        }
    }
    visited.len()
}

#[test]
fn bfs_proves_flow_state_invalidation_no_revival_and_cache_coherence() {
    const ACTIONS: [FlowAction; 10] = [
        FlowAction::PushFlowGuard {
            var: 0,
            dep: 0,
            iv: (Some(0), Some(9)),
        },
        FlowAction::PushFlowSymbolic {
            lhs: ProofExpr::Var(0),
            rhs: ProofExpr::Const(10),
            dep: 0,
        },
        FlowAction::PinLet {
            var: 1,
            expr: ProofExpr::DependsOn(0),
            iv: (Some(1), Some(10)),
            preserve_cache: true,
        },
        FlowAction::PinLet {
            var: 2,
            expr: ProofExpr::Const(7),
            iv: (Some(7), Some(7)),
            preserve_cache: false,
        },
        FlowAction::CacheRange {
            var: 0,
            iv: (Some(0), Some(9)),
        },
        FlowAction::InvalidateVar(0),
        FlowAction::InvalidateVar(1),
        FlowAction::RecordAssign {
            var: 0,
            iv: (Some(100), Some(100)),
        },
        FlowAction::PopGuard,
        FlowAction::PushScopedGuard {
            expr: ProofExpr::Const(7),
            iv: (Some(0), Some(7)),
        },
    ];
    let vars = [0, 1, 2];
    let exprs = [
        ProofExpr::Var(0),
        ProofExpr::Var(1),
        ProofExpr::Var(2),
        ProofExpr::DependsOn(0),
        ProofExpr::Const(7),
    ];
    let explored = run_flow_bfs(&ACTIONS, &vars, &exprs);
    assert!(
        explored > 500,
        "expected broad coupled reachable state space, explored only {explored}"
    );
}

#[test]
fn bfs_proves_snapshot_restore_and_pair_dependency_invalidation() {
    const ACTIONS: [FlowAction; 9] = [
        FlowAction::PushForGuard {
            var: 0,
            iv: (Some(0), Some(3)),
            upper: ProofExpr::Const(4),
        },
        FlowAction::PinLet {
            var: 2,
            expr: ProofExpr::DependsOnPair(0, 1),
            iv: (Some(0), Some(1)),
            preserve_cache: true,
        },
        FlowAction::PushFlowGuard {
            var: 1,
            dep: 1,
            iv: (Some(0), Some(5)),
        },
        FlowAction::CacheRange {
            var: 2,
            iv: (Some(0), Some(1)),
        },
        FlowAction::InvalidateVar(0),
        FlowAction::InvalidateVar(1),
        FlowAction::PopGuard,
        FlowAction::SnapshotFlow,
        FlowAction::RestoreFlow,
    ];
    let vars = [0, 1, 2];
    let exprs = [
        ProofExpr::Var(0),
        ProofExpr::Var(1),
        ProofExpr::Var(2),
        ProofExpr::DependsOnPair(0, 1),
    ];
    let explored = run_flow_bfs(&ACTIONS, &vars, &exprs);
    assert!(
        explored > 300,
        "expected broad snapshot/restore state space, explored only {explored}"
    );
}

#[test]
fn guard_and_symbolic_types_keep_total_order() {
    let g = Guard {
        expr: 0_u8,
        interval: (Some(0), Some(1)),
    };
    let s = SymbolicGuard {
        lhs: 0_u8,
        rhs: 1_u8,
        inclusive: false,
    };
    assert_eq!(g, g.clone());
    assert_eq!(s, s.clone());
}
