//! Pure, generic flow-sensitive guard and pinned-`let` state machine for KIR
//! range analysis.
//!
//! [`FlowState`] is generic over variable identifiers `V` and expression values
//! `E` with no KIR AST or I/O dependencies, backed solely by deterministic
//! ordered collections (`BTreeMap`/`BTreeSet`) so bounded BFS model checking
//! (`range_flow_proof_test.rs`) can exhaustively verify its coupled invariants:
//!
//! * **No-revival safety (`prior work`, `prior work`):** live and invalidated `Stmt::Let`
//!   bindings share one map entry ([`PinnedLet`]), so reassigning a dependency
//!   transitions [`PinnedLetExpr::Live`] to [`PinnedLetExpr::Invalidated`]
//!   instead of deleting the entry — preserving the captured definition-point
//!   interval/upper bounds while preventing static-definition fallbacks from
//!   reviving stale predicates.
//! * **Cache-coherence safety (`prior work`):** every state-changing transition
//!   clears [`TransientCache`] atomically except the sound fresh-clean `let`
//!   fast path.
//! * **Scope-mark & snapshot isolation:** [`GuardMark`] unwinds stacked scoped
//!   and flow guards cleanly, while [`FlowFacts`] snapshots isolate conditional
//!   arms and loop bodies.

use std::collections::{BTreeMap, BTreeSet};

use super::{Interval, UNBOUNDED, intersect_interval};

/// A scoped interval bound established by a dominating branch condition.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Guard<E> {
    pub(crate) expr: E,
    pub(crate) interval: Interval,
}

/// A symbolic ordering fact (`lhs < rhs` when `!inclusive`, `lhs <= rhs` when `inclusive`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SymbolicGuard<E> {
    pub(crate) lhs: E,
    pub(crate) rhs: E,
    pub(crate) inclusive: bool,
}

/// A flow-sensitive guard paired with the set of variables whose reassignment invalidates it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct FlowEntry<T, V> {
    pub(crate) value: T,
    pub(crate) deps: BTreeSet<V>,
}

/// Lifecycle of a pinned `Stmt::Let` binding's expression in the active flow path.
///
/// Unifying live and invalidated states inside one map entry makes the illegal
/// state "live expression without pinned metadata" unrepresentable, and keeps an
/// invalidated entry present as a tombstone so static-definition fallbacks can
/// never revive a stale predicate after a dependency is reassigned.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PinnedLetExpr<E> {
    /// None of the binding's dependencies have been reassigned since definition.
    Live(E),
    /// A dependency was reassigned; the expression cannot be re-expanded or
    /// revived from static `Defs`, while the captured interval and upper bounds
    /// remain sound.
    Invalidated,
}

/// Captured facts for an immutable `Stmt::Let` binding at its definition point.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PinnedLet<E> {
    pub(crate) expr: PinnedLetExpr<E>,
    pub(crate) interval: Interval,
    pub(crate) strict_uppers: Vec<(E, bool)>,
}

/// Result of looking up a variable as a flow-guard predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlowPredicateLookup<E> {
    /// Pinned and still live in the current flow path.
    Live(E),
    /// Pinned earlier, then invalidated by a dependency write; must NOT fall back to `Defs`.
    Invalidated,
    /// Never pinned in the current flow path; caller may fall back to static immutable `Defs`.
    Unpinned,
}

impl<E: Copy> FlowPredicateLookup<&E> {
    #[cfg(test)]
    pub(crate) const fn copied(self) -> FlowPredicateLookup<E> {
        match self {
            Self::Live(expr) => FlowPredicateLookup::Live(*expr),
            Self::Invalidated => FlowPredicateLookup::Invalidated,
            Self::Unpinned => FlowPredicateLookup::Unpinned,
        }
    }
}

/// Scoped immutable branch and counted-loop guards restored via [`GuardMark`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ScopedGuards<E> {
    pub(crate) guards: Vec<Guard<E>>,
    pub(crate) symbolic: Vec<SymbolicGuard<E>>,
    pub(crate) equalities: Vec<(E, E)>,
}

impl<E> Default for ScopedGuards<E> {
    fn default() -> Self {
        Self {
            guards: Vec::new(),
            symbolic: Vec::new(),
            equalities: Vec::new(),
        }
    }
}

impl<E> ScopedGuards<E> {
    pub(crate) fn is_empty(&self) -> bool {
        self.guards.is_empty() && self.symbolic.is_empty() && self.equalities.is_empty()
    }
}

/// Flow-sensitive guards and pinned `let` bindings that change along straight-line walks
/// and are snapshotted/restored across conditional arms and loops.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct FlowFacts<V, E> {
    pub(crate) guards: Vec<FlowEntry<Guard<E>, V>>,
    pub(crate) symbolic: Vec<FlowEntry<SymbolicGuard<E>, V>>,
    pub(crate) pinned_lets: BTreeMap<V, PinnedLet<E>>,
}

impl<V, E> Default for FlowFacts<V, E> {
    fn default() -> Self {
        Self {
            guards: Vec::new(),
            symbolic: Vec::new(),
            pinned_lets: BTreeMap::new(),
        }
    }
}

impl<V, E> FlowFacts<V, E> {
    pub(crate) fn is_empty(&self) -> bool {
        self.guards.is_empty() && self.symbolic.is_empty() && self.pinned_lets.is_empty()
    }
}

/// Memoized query results valid only under the active transient guard/flow configuration.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TransientCache<V> {
    pub(crate) memo: BTreeMap<V, Option<u128>>,
    pub(crate) ranges: BTreeMap<V, Interval>,
}

impl<V> Default for TransientCache<V> {
    fn default() -> Self {
        Self {
            memo: BTreeMap::new(),
            ranges: BTreeMap::new(),
        }
    }
}

impl<V: Ord> TransientCache<V> {
    pub(crate) fn clear(&mut self) {
        self.memo.clear();
        self.ranges.clear();
    }

    pub(crate) fn contains_var(&self, var: &V) -> bool {
        self.ranges.contains_key(var) || self.memo.contains_key(var)
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.memo.is_empty() && self.ranges.is_empty()
    }
}

/// Token returned by [`super::Facts::push_if_guard`] to restore the guard stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct GuardMark {
    pub(crate) guards: usize,
    pub(crate) symbolic: usize,
    pub(crate) equalities: usize,
    pub(crate) flow: usize,
    pub(crate) flow_symbolic: usize,
}

/// Pure, deterministic state machine managing scoped guards, flow-sensitive
/// guards, pinned `let` bindings, and coupled transient query caches.
///
/// Field scope contract:
/// - `scoped`: lexically stacked immutable guards; truncated only by [`Self::pop_guards`].
/// - `flow`: path-sensitive guards and pinned `let` states; invalidated on variable
///   writes, truncated by [`Self::pop_guards`], and saved/restored by
///   [`Self::snapshot`] / [`Self::restore`].
/// - `cache`: memoized queries under the current `(scoped, flow)` state; cleared
///   atomically on every state-changing transition except the sound fresh-clean
///   `let` fast path.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct FlowState<V, E> {
    pub(crate) scoped: ScopedGuards<E>,
    pub(crate) flow: FlowFacts<V, E>,
    pub(crate) cache: TransientCache<V>,
}

impl<V, E> Default for FlowState<V, E> {
    fn default() -> Self {
        Self {
            scoped: ScopedGuards::default(),
            flow: FlowFacts::default(),
            cache: TransientCache::default(),
        }
    }
}

impl<V, E> FlowState<V, E>
where
    V: Ord + Copy,
    E: Clone + PartialEq,
{
    pub(crate) fn current_mark(&self) -> GuardMark {
        GuardMark {
            guards: self.scoped.guards.len(),
            symbolic: self.scoped.symbolic.len(),
            equalities: self.scoped.equalities.len(),
            flow: self.flow.guards.len(),
            flow_symbolic: self.flow.symbolic.len(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.scoped.is_empty() && self.flow.is_empty()
    }

    pub(crate) fn clear_cache(&mut self) {
        self.cache.clear();
    }

    pub(crate) fn contains_pinned_var(&self, var: &V) -> bool {
        self.flow.pinned_lets.contains_key(var)
    }

    pub(crate) fn lookup_flow_predicate(&self, var: V) -> FlowPredicateLookup<&E> {
        match self.flow.pinned_lets.get(&var) {
            Some(PinnedLet {
                expr: PinnedLetExpr::Live(expr),
                ..
            }) => FlowPredicateLookup::Live(expr),
            Some(PinnedLet {
                expr: PinnedLetExpr::Invalidated,
                ..
            }) => FlowPredicateLookup::Invalidated,
            None => FlowPredicateLookup::Unpinned,
        }
    }

    pub(crate) fn live_let_expr(&self, var: V) -> Option<&E> {
        match self.flow.pinned_lets.get(&var) {
            Some(PinnedLet {
                expr: PinnedLetExpr::Live(expr),
                ..
            }) => Some(expr),
            Some(PinnedLet {
                expr: PinnedLetExpr::Invalidated,
                ..
            })
            | None => None,
        }
    }

    pub(crate) fn invalidated_pinned_interval(&self, var: V) -> Option<Interval> {
        match self.flow.pinned_lets.get(&var) {
            Some(PinnedLet {
                expr: PinnedLetExpr::Invalidated,
                interval,
                ..
            }) => Some(*interval),
            Some(PinnedLet {
                expr: PinnedLetExpr::Live(_),
                ..
            })
            | None => None,
        }
    }

    pub(crate) fn pinned_interval(&self, var: V) -> Option<Interval> {
        self.flow.pinned_lets.get(&var).map(|entry| entry.interval)
    }

    pub(crate) fn pinned_strict_uppers(&self, var: V) -> Option<&[(E, bool)]> {
        self.flow
            .pinned_lets
            .get(&var)
            .map(|entry| entry.strict_uppers.as_slice())
    }

    pub(crate) fn push_scoped_guard(&mut self, expr: E, interval: Interval) -> bool {
        if interval == UNBOUNDED {
            return false;
        }
        self.scoped.guards.push(Guard { expr, interval });
        self.cache.clear();
        true
    }

    pub(crate) fn push_scoped_symbolic(&mut self, lhs: E, rhs: E, inclusive: bool) {
        self.scoped.symbolic.push(SymbolicGuard {
            lhs,
            rhs,
            inclusive,
        });
        self.cache.clear();
    }

    pub(crate) fn push_scoped_equality(&mut self, lhs: E, rhs: E) {
        self.scoped.equalities.push((lhs, rhs));
        self.cache.clear();
    }

    pub(crate) fn push_for_guard(
        &mut self,
        var_expr: E,
        interval: Interval,
        upper: E,
    ) -> GuardMark {
        let mark = self.current_mark();
        if interval != UNBOUNDED {
            self.scoped.guards.push(Guard {
                expr: var_expr.clone(),
                interval,
            });
        }
        self.scoped.symbolic.push(SymbolicGuard {
            lhs: var_expr,
            rhs: upper,
            inclusive: false,
        });
        self.cache.clear();
        mark
    }

    pub(crate) fn push_flow_guard(
        &mut self,
        expr: E,
        interval: Interval,
        deps: BTreeSet<V>,
    ) -> bool {
        if interval == UNBOUNDED {
            return false;
        }
        self.flow.guards.push(FlowEntry {
            value: Guard { expr, interval },
            deps,
        });
        self.cache.clear();
        true
    }

    pub(crate) fn push_flow_symbolic(
        &mut self,
        lhs: E,
        rhs: E,
        inclusive: bool,
        deps: BTreeSet<V>,
    ) {
        self.flow.symbolic.push(FlowEntry {
            value: SymbolicGuard {
                lhs,
                rhs,
                inclusive,
            },
            deps,
        });
        self.cache.clear();
    }

    /// Stage a `let` expression as `Live` while its interval and strict upper
    /// bounds are being evaluated.
    pub(crate) fn record_live_let_expr(&mut self, var: V, value: E, clear_cache: bool) {
        match self.flow.pinned_lets.get_mut(&var) {
            Some(entry) => {
                entry.expr = PinnedLetExpr::Live(value);
            }
            None => {
                self.flow.pinned_lets.insert(
                    var,
                    PinnedLet {
                        expr: PinnedLetExpr::Live(value),
                        interval: UNBOUNDED,
                        strict_uppers: Vec::new(),
                    },
                );
            }
        }
        if clear_cache {
            self.cache.clear();
        }
    }

    /// Commit the evaluated interval and upper bounds for a staged `let` binding.
    pub(crate) fn finalize_pinned_let(
        &mut self,
        var: V,
        interval: Interval,
        strict_uppers: Vec<(E, bool)>,
        preserve_cache: bool,
    ) {
        if let Some(entry) = self.flow.pinned_lets.get_mut(&var) {
            entry.interval = interval;
            entry.strict_uppers = strict_uppers;
        }
        if preserve_cache {
            // PERF: For a fresh, single-definition immutable `let` not yet
            // observed in the transient cache, pinning cannot alter any
            // already-cached variable and its own `variable_range` equals `interval`.
            self.cache.ranges.insert(var, interval);
        } else {
            self.cache.clear();
        }
    }

    /// Atomically pin a `let` binding with its precomputed interval and upper bounds.
    #[cfg(test)]
    pub(crate) fn pin_let(
        &mut self,
        var: V,
        value: E,
        interval: Interval,
        strict_uppers: Vec<(E, bool)>,
        preserve_cache: bool,
    ) {
        self.record_live_let_expr(var, value, !preserve_cache);
        self.finalize_pinned_let(var, interval, strict_uppers, preserve_cache);
    }

    /// Invalidate flow guards mentioning `var`, discard a binding overwritten
    /// at `var`, and invalidate pinned expressions that depend on it.
    pub(crate) fn invalidate_var<F>(&mut self, var: V, mentions_var: F) -> bool
    where
        F: Fn(&E, V) -> bool,
    {
        let old_flow_guards = self.flow.guards.len();
        let old_flow_symbolic = self.flow.symbolic.len();
        self.flow.guards.retain(|entry| !entry.deps.contains(&var));
        self.flow
            .symbolic
            .retain(|entry| !entry.deps.contains(&var));
        let removed_pinned = self.flow.pinned_lets.remove(&var).is_some();
        let mut invalidated_let = false;
        for pinned in self.flow.pinned_lets.values_mut() {
            let should_invalidate = match &pinned.expr {
                PinnedLetExpr::Live(expr) => mentions_var(expr, var),
                PinnedLetExpr::Invalidated => false,
            };
            if should_invalidate {
                pinned.expr = PinnedLetExpr::Invalidated;
                invalidated_let = true;
            }
        }
        let changed = self.flow.guards.len() != old_flow_guards
            || self.flow.symbolic.len() != old_flow_symbolic
            || removed_pinned
            || invalidated_let;
        if changed {
            self.cache.clear();
        }
        changed
    }

    /// Record an assignment to `var` with value interval `interval`, invalidating
    /// stale flow facts mentioning `var` before pushing the new bound.
    pub(crate) fn record_assign<F>(
        &mut self,
        var: V,
        var_expr: E,
        interval: Interval,
        mentions_var: F,
    ) where
        F: Fn(&E, V) -> bool,
    {
        self.invalidate_var(var, mentions_var);
        if interval != UNBOUNDED {
            self.push_flow_guard(var_expr, interval, BTreeSet::from([var]));
        }
    }

    /// Snapshot the flow-sensitive portion of the state.
    pub(crate) fn snapshot(&self) -> FlowFacts<V, E> {
        self.flow.clone()
    }

    /// Restore the flow-sensitive portion from `snapshot`, clearing transient caches.
    pub(crate) fn restore(&mut self, snapshot: FlowFacts<V, E>) {
        self.flow = snapshot;
        self.cache.clear();
    }

    /// Truncate all scoped and flow guard stacks back to `mark`.
    pub(crate) fn pop_guards(&mut self, mark: GuardMark) -> bool {
        let changed = self.scoped.guards.len() > mark.guards
            || self.scoped.symbolic.len() > mark.symbolic
            || self.scoped.equalities.len() > mark.equalities
            || self.flow.guards.len() > mark.flow
            || self.flow.symbolic.len() > mark.flow_symbolic;
        self.scoped.guards.truncate(mark.guards);
        self.scoped.symbolic.truncate(mark.symbolic);
        self.scoped.equalities.truncate(mark.equalities);
        self.flow.guards.truncate(mark.flow);
        self.flow.symbolic.truncate(mark.flow_symbolic);
        if changed {
            self.cache.clear();
        }
        changed
    }

    /// Intersect every active scoped/flow guard matching `expr` and any pinned
    /// `let` interval for `var_hint`.
    pub(crate) fn guard_interval(&self, expr: &E, var_hint: Option<V>) -> Interval {
        let mut out = UNBOUNDED;
        for guard in &self.scoped.guards {
            if &guard.expr == expr {
                out = intersect_interval(out, guard.interval);
            }
        }
        for entry in &self.flow.guards {
            if &entry.value.expr == expr {
                out = intersect_interval(out, entry.value.interval);
            }
        }
        if let Some(var) = var_hint
            && let Some(iv) = self.pinned_interval(var)
        {
            out = intersect_interval(out, iv);
        }
        out
    }
}

#[cfg(test)]
#[path = "range_flow_proof_test.rs"]
mod proof_tests;
