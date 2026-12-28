//! One interval analysis over a KIR body: the range facts the printers and
//! lowerings share.
//!
//! A [`Facts`] is built once per kernel from its body and parameters, seeded
//! with what the launch already proves:
//!
//! * a thread or workgroup id lies in the launch's workgroup or grid (the
//!   target's generic limits when the launch is not literal), and the
//!   workgroup size is at least one;
//! * a logical extent lies in `[1, INDEX_LIMIT]` where a lane exists: the
//!   dispatcher refuses a tensor outside the index domain, and products of
//!   distinct axes of one buffer obey that same launch check;
//! * the two words of a lane-window or slab-origin parameter are `u32`, so
//!   each lies in `[0, u32::MAX]`;
//! * an integer cell or scalar parameter lies in its type's range.
//!
//! From those it derives an inclusive interval for every integer expression,
//! following the forms the lowering writes: arithmetic, conversions, loads,
//! selects and clamps, range-checked variables, counted loops and guarded
//! counters. A missing end is `None` and means unbounded on that side.
//!
//! Flow-sensitive transient guards, pinned `let` bindings, and transient query
//! caches live in [`FlowState`] (`range_flow.rs`), a pure generic transition
//! machine proved by bounded BFS model checking (`range_flow_proof_test.rs`).
//! Static body definitions and guarded-counter recognition live in `range_defs.rs`.
//!
//! The facts are the single source for three decisions:
//!
//! * whether an integer is within binary64's exact range ([`Facts::bound`]),
//!   which is what the lane lowering's one-rounding rewrite needs;
//! * whether an integer divisor can be zero ([`Facts::proven_nonzero`]), which
//!   is what a printer without fault lowering needs;
//! * whether an index lies inside a bound ([`Facts::proven_index`]).
//!
//! The analysis is deliberately conservative: an unrecognised form is
//! unbounded rather than guessed.

#[path = "range_defs.rs"]
mod defs;
#[path = "range_flow.rs"]
mod flow;

use crate::ir::{
    ArithOp, Axis, Block, CompareOp, Constant, Expr, Place, Stmt, StorePolicy, StorePolicyKind,
    UnaryOp, VarId,
};
use crate::param::Param;
use crate::program::{INDEX_LIMIT, Launch};
use crate::semantics::integer_range;
use crate::size::Size;
use crate::types::{AccessWidth, ElemType, ScalarType, Type};
use defs::{Defs, VarDef, collect_assigned_vars};
use flow::{FlowFacts, FlowPredicateLookup, FlowState, Guard, SymbolicGuard};
use std::collections::{BTreeMap, BTreeSet};

pub use flow::GuardMark;

/// The least and greatest value of an integer expression; `None` is
/// unbounded on that side.
pub type Interval = (Option<i128>, Option<i128>);

const UNBOUNDED: Interval = (None, None);

/// Workgroups per axis: at most `u32::MAX` on every target.
const GRID: i128 = u32::MAX as i128;
/// Invocations in a workgroup: at most 1,024 on a target without binary64.
const WORKGROUP: i128 = 1 << 10;
/// The exact integer range of a 64-bit modular word.
const WORD: Interval = (Some(-(1_i128 << 63)), Some((1_i128 << 64) - 1));
/// The least and greatest sum of four byte-lane products of two `u32`
/// words: four unsigned pairs reach `4 * 255 * 255`, and a mixed pair
/// reaches `-4 * 128 * 255`. A fully signed pair is smaller at both ends, so
/// these cover every signedness.
const INT_DOT_LOW: i128 = -4 * 128 * 255;
const INT_DOT_HIGH: i128 = 4 * 255 * 255;

/// Snapshot of flow-sensitive transient guards so conditional arms do not clobber sibling arms.
pub struct FlowSnapshot(FlowFacts<VarId, Expr>);

/// Kernel-entry assumptions seeded once before statement walks.
#[derive(Default)]
struct Assumptions {
    guards: Vec<Guard<Expr>>,
    symbolic: Vec<SymbolicGuard<Expr>>,
    equalities: Vec<(Expr, Expr)>,
}

/// Memoization table paired with its active cycle-detection set for one query family.
struct MemoTable<T> {
    entries: BTreeMap<VarId, T>,
    open: BTreeSet<VarId>,
}

impl<T> Default for MemoTable<T> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            open: BTreeSet::new(),
        }
    }
}

/// Base (guard-free) query memoization for variable bounds and intervals.
#[derive(Default)]
struct BaseCache {
    bounds: MemoTable<Option<u128>>,
    ranges: MemoTable<Interval>,
}

impl BaseCache {
    fn clear_results(&mut self) {
        self.bounds.entries.clear();
        self.ranges.entries.clear();
    }
}

/// Whether every path through `block` exits via `Return` or `Fault`.
pub fn block_always_exits(block: &Block) -> bool {
    let Some(last) = block.last() else {
        return false;
    };
    match last {
        Stmt::Return | Stmt::Fault(_) => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_always_exits(then_block) && block_always_exits(else_block),
        Stmt::Let { .. }
        | Stmt::Var { .. }
        | Stmt::Assign { .. }
        | Stmt::Store { .. }
        | Stmt::For { .. }
        | Stmt::Loop { .. }
        | Stmt::Break
        | Stmt::Barrier
        | Stmt::Atomic { .. }
        | Stmt::Fence { .. }
        | Stmt::Fold(_)
        | Stmt::Scan(_)
        | Stmt::FragFill { .. }
        | Stmt::FragLoad { .. }
        | Stmt::FragStore { .. }
        | Stmt::TileMma { .. }
        | Stmt::Matmul2d { .. } => false,
    }
}

/// Whether every path through `block` exits the enclosing block or kernel via
/// `Return`, `Fault`, or `Break`.
pub fn block_exits_arm(block: &Block) -> bool {
    let Some(last) = block.last() else {
        return false;
    };
    match last {
        Stmt::Return | Stmt::Fault(_) | Stmt::Break => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_exits_arm(then_block) && block_exits_arm(else_block),
        Stmt::Let { .. }
        | Stmt::Var { .. }
        | Stmt::Assign { .. }
        | Stmt::Store { .. }
        | Stmt::For { .. }
        | Stmt::Loop { .. }
        | Stmt::Barrier
        | Stmt::Atomic { .. }
        | Stmt::Fence { .. }
        | Stmt::Fold(_)
        | Stmt::Scan(_)
        | Stmt::FragFill { .. }
        | Stmt::FragLoad { .. }
        | Stmt::FragStore { .. }
        | Stmt::TileMma { .. }
        | Stmt::Matmul2d { .. } => false,
    }
}

/// The facts about the values of one kernel body.
///
/// Build it with [`Facts::analyze`], then ask it about an expression. Queries
/// memoise their answers, so a `Facts` is mutable.
#[derive(Default)]
pub struct Facts {
    defs: Defs,
    params: Vec<Param>,
    launch: Option<Launch>,
    base_cache: BaseCache,
    assumptions: Assumptions,
    flow: FlowState<VarId, Expr>,
    convert_check_depth: usize,
    range_depth: usize,
    range_work: usize,
}

impl Facts {
    /// Analyse `body` with `params`, seeded by the optional `launch`.
    pub fn analyze(body: &Block, params: &[Param], launch: Option<&Launch>) -> Self {
        Self::analyze_with_assumptions(body, params, launch, &[])
    }

    /// Analyse a finished `kernel`, seeding its dominating `assumptions`.
    pub fn analyze_kernel(kernel: &crate::program::Kernel, launch: Option<&Launch>) -> Self {
        Self::analyze_with_assumptions(&kernel.body, &kernel.params, launch, &kernel.assumptions)
    }

    /// Analyse `body` with `params`, seeded by `launch` and kernel-entry `assumptions`.
    pub fn analyze_with_assumptions(
        body: &Block,
        params: &[Param],
        launch: Option<&Launch>,
        assumptions: &[Expr],
    ) -> Self {
        let mut defs = Defs::default();
        let checked_candidates = defs.collect(body);
        defs.promote_checked_candidates(checked_candidates);
        defs.guard_counters(body);
        let mut facts = Self {
            defs,
            params: params.to_vec(),
            launch: launch.cloned(),
            base_cache: BaseCache::default(),
            assumptions: Assumptions::default(),
            flow: FlowState::default(),
            convert_check_depth: 0,
            range_depth: 0,
            range_work: 0,
        };
        facts.seed_assumptions(assumptions);
        facts
    }

    /// Whether this variable has only literal initial values and exact guarded
    /// increments. Its full interval must still be checked against its type.
    pub(crate) fn is_literal_guarded_counter(&self, var: VarId) -> bool {
        if self.defs.is_opaque(var) {
            return false;
        }
        let (values, counters, guarded) = self.defs.cloned_parts(var);
        !values.is_empty()
            && counters.is_empty()
            && !guarded.is_empty()
            && values
                .iter()
                .all(|v| matches!(v, Expr::Const(crate::ir::Constant::Int { .. })))
            && guarded
                .iter()
                .all(|(limit, _)| matches!(limit, Expr::Const(crate::ir::Constant::Int { .. })))
    }

    /// The full counter interval, before intersecting a branch guard on the
    /// counter itself. This includes the final increment past the guard.
    pub(crate) fn counter_base_range(&mut self, var: VarId) -> Interval {
        self.variable_range(var)
    }

    /// The checked inclusive range `(lo, hi)` when `var` is assigned once and
    /// immediately range-checked by a faulting guard.
    pub(crate) fn checked_range(&self, var: VarId) -> Option<(i128, i128)> {
        self.defs.checked.get(&var).copied()
    }

    /// Facts for an expression with no surrounding body: the syntactic proofs
    /// (a literal, a guarded select), with every variable unbounded.
    pub fn standalone() -> Self {
        Self::default()
    }

    /// Analyse `body` without trusting the range a check establishes on the
    /// variable it tests. A caller deciding whether that check can be dropped
    /// must not let the check prove itself: this is [`Self::analyze`] with
    /// every checked variable left unbounded, while the launch's own facts,
    /// extents, loop bounds and clamps still hold.
    pub fn analyze_without_checks(body: &Block, params: &[Param], launch: Option<&Launch>) -> Self {
        Self::analyze_without_checks_with_assumptions(body, params, launch, &[])
    }

    /// As [`Self::analyze_without_checks`], preserving kernel-entry `assumptions`.
    pub fn analyze_without_checks_with_assumptions(
        body: &Block,
        params: &[Param],
        launch: Option<&Launch>,
        assumptions: &[Expr],
    ) -> Self {
        let mut facts = Self::analyze_with_assumptions(body, params, launch, assumptions);
        facts.defs.checked.clear();
        facts.base_cache.clear_results();
        facts.flow.clear_cache();
        facts
    }

    fn no_transient_guards(&self) -> bool {
        self.flow.is_empty()
    }

    fn is_fresh_clean_let(&self, var: VarId, value: &Expr) -> bool {
        !self.flow.contains_pinned_var(&var)
            && !self.flow.cache.contains_var(&var)
            && !self.defs.checked.contains_key(&var)
            && self
                .defs
                .var(var)
                .is_some_and(|def| def.is_single_unguarded_let_eq(value))
            && !expr_mentions_var(value, var)
    }

    /// Push any interval bounds implied by `cond` taking `branch` (`true` for
    /// the then-branch, `false` for the else-branch). Restore with
    /// [`Self::pop_guards`].
    pub fn push_if_guard(&mut self, cond: &Expr, branch: bool) -> GuardMark {
        let mark = self.flow.current_mark();
        self.collect_if_guards(cond, branch, 0);
        mark
    }

    /// Push loop-body bounds `[from_lo, to_hi - 1]` and `var < to` for a counted
    /// `Stmt::For` body. Restore with [`Self::pop_guards`].
    pub fn push_for_guard(&mut self, var: VarId, from: &Expr, to: &Expr) -> GuardMark {
        let from_lo = self.range(from).0;
        let to_hi = self.range(to).1.and_then(|v| v.checked_sub(1));
        self.flow
            .push_for_guard(Expr::Var(var), (from_lo, to_hi), to.clone())
    }

    /// Push transient branch guards for statement walks (including loop-assigned
    /// variables), invalidated on variable reassignment and popped at block exit.
    pub fn push_flow_guard(&mut self, cond: &Expr, branch: bool) -> GuardMark {
        let mark = self.flow.current_mark();
        self.collect_flow_guards(cond, branch, 0);
        mark
    }

    /// Record an immutable `Stmt::Let` binding at its definition point so later
    /// counter updates do not erase its interval or symbolic upper bounds.
    pub fn pin_let(&mut self, var: VarId, value: &Expr) {
        let fresh_clean_let = self.is_fresh_clean_let(var, value);
        self.flow
            .record_live_let_expr(var, value.clone(), !fresh_clean_let);
        let iv = self.range(value);
        let ubs: Vec<(Expr, bool)> = self
            .strict_upper_expressions(value)
            .into_iter()
            .map(|u| (u, false))
            .collect();
        let can_preserve_cache = fresh_clean_let
            && !self.flow.cache.contains_var(&var)
            && (ubs.is_empty() || self.defs.checked.is_empty());
        self.flow
            .finalize_pinned_let(var, iv, ubs, can_preserve_cache);
    }

    /// Invalidate transient flow guards mentioning `var` after `Stmt::Assign`.
    pub fn invalidate_flow_var(&mut self, var: VarId) {
        self.flow.invalidate_var(var, expr_mentions_var);
    }

    /// Record the interval of `value` for `var` at a `Stmt::Assign`, invalidating
    /// any stale flow guards mentioning `var` before pushing the new bound.
    pub fn record_flow_assign(&mut self, var: VarId, value: &Expr) {
        let iv = self.range(value);
        self.flow
            .record_assign(var, Expr::Var(var), iv, expr_mentions_var);
    }

    /// Snapshot transient flow guards before stepping into a conditional arm or loop.
    #[must_use]
    pub fn snapshot_flow(&self) -> FlowSnapshot {
        FlowSnapshot(self.flow.snapshot())
    }

    /// Restore transient flow guards from `snapshot`.
    pub fn restore_flow(&mut self, snapshot: FlowSnapshot) {
        self.flow.restore(snapshot.0);
    }

    /// Invalidate transient flow guards for every variable assigned anywhere inside `block`.
    pub fn invalidate_assigned_in(&mut self, block: &[Stmt]) {
        let mut assigned = BTreeSet::new();
        collect_assigned_vars(block, &mut assigned);
        for var in assigned {
            self.invalidate_flow_var(var);
        }
    }

    /// Variables assigned by either arm of a conditional.
    pub(crate) fn assigned_in_arms(then_block: &[Stmt], else_block: &[Stmt]) -> BTreeSet<VarId> {
        let mut assigned = BTreeSet::new();
        collect_assigned_vars(then_block, &mut assigned);
        collect_assigned_vars(else_block, &mut assigned);
        assigned
    }

    /// Capture the current intervals before restoring an arm's flow state.
    pub(crate) fn assigned_intervals(&mut self, vars: &BTreeSet<VarId>) -> Vec<Interval> {
        vars.iter()
            .map(|var| self.range(&Expr::Var(*var)))
            .collect()
    }

    /// Join the intervals of the arms that can reach the next statement.
    pub(crate) fn join_assigned_intervals(
        &mut self,
        vars: &BTreeSet<VarId>,
        then_intervals: Option<&[Interval]>,
        else_intervals: Option<&[Interval]>,
    ) {
        for var in vars {
            self.invalidate_flow_var(*var);
        }
        for (index, var) in vars.iter().enumerate() {
            let interval = match (then_intervals, else_intervals) {
                (Some(a), Some(b)) => {
                    let (a, b) = (a[index], b[index]);
                    (
                        a.0.zip(b.0).map(|(x, y)| x.min(y)),
                        a.1.zip(b.1).map(|(x, y)| x.max(y)),
                    )
                }
                (Some(a), None) | (None, Some(a)) => a[index],
                (None, None) => continue,
            };
            self.flow
                .record_assign(*var, Expr::Var(*var), interval, expr_mentions_var);
        }
    }

    /// Pop all guards pushed since `mark`.
    pub fn pop_guards(&mut self, mark: GuardMark) {
        self.flow.pop_guards(mark);
    }

    fn collect_if_guards(&mut self, cond: &Expr, branch: bool, depth: usize) {
        if depth >= 32 {
            return;
        }
        match classify_bool_cond(cond, branch) {
            BoolCondStep::Var(var) => {
                if let Some(value) = self.defs.single_immutable_def(var).cloned() {
                    self.collect_if_guards(&value, branch, depth + 1);
                }
            }
            BoolCondStep::Not(inner) => self.collect_if_guards(inner, !branch, depth + 1),
            BoolCondStep::Both(a, b) => {
                self.collect_if_guards(a, branch, depth + 1);
                self.collect_if_guards(b, branch, depth + 1);
            }
            BoolCondStep::Compare(op, left, right) => {
                self.apply_if_comparison(op, branch, left, right);
            }
            BoolCondStep::Other => {}
        }
    }

    fn apply_if_comparison(&mut self, op: CompareOp, branch: bool, left: &Expr, right: &Expr) {
        if is_float_comparison(left, right) {
            return;
        }
        let effective = effective_compare(op, branch);
        let left_range = self.range(left);
        let right_range = self.range(right);
        let imp = compare_implications(effective, left, right, left_range, right_range);
        let left_immutable = is_immutable_expr(left, &self.defs);
        let right_immutable = is_immutable_expr(right, &self.defs);

        if let Some(iv) = imp.left_bound
            && left_immutable
        {
            self.push_scoped_guard_chain(left, iv);
        }
        if let Some(iv) = imp.right_bound
            && right_immutable
        {
            self.push_scoped_guard_chain(right, iv);
        }
        if left_immutable && right_immutable {
            if let Some((lhs, rhs, inclusive)) = imp.symbolic {
                self.flow
                    .push_scoped_symbolic(lhs.clone(), rhs.clone(), inclusive);
            }
            if imp.is_equality {
                self.flow.push_scoped_equality(left.clone(), right.clone());
            }
        }
    }

    fn collect_flow_guards(&mut self, cond: &Expr, branch: bool, depth: usize) {
        if depth >= 32 {
            return;
        }
        match classify_bool_cond(cond, branch) {
            BoolCondStep::Var(var) => {
                let expanded: Option<Vec<(Expr, bool)>> = match self.flow.lookup_flow_predicate(var)
                {
                    FlowPredicateLookup::Live(value) => Some(vec![(value.clone(), branch)]),
                    FlowPredicateLookup::Invalidated => None,
                    FlowPredicateLookup::Unpinned => self
                        .defs
                        .single_immutable_def(var)
                        .filter(|value| is_immutable_expr(value, &self.defs))
                        .map(|value| vec![(value.clone(), branch)])
                        // The lowering writes a chained condition per arm of a
                        // guard (`if c { v = e } else { v = false }`), so no
                        // single def remains; under the branch the constant
                        // def cannot hold, and the one that can is the value
                        // the guard asserts, written under the guards its def
                        // context records (`EDGE`, prior work).
                        .or_else(|| {
                            self.defs
                                .branch_value_with_guards(var, branch)
                                // Every replayed guard must read only what no
                                // later write can change: a mutable variable
                                // in a guard would assert a def-time value
                                // past its write.
                                .filter(|guards| {
                                    guards
                                        .iter()
                                        .all(|(cond, _)| is_immutable_expr(cond, &self.defs))
                                })
                        }),
                };
                if let Some(guards) = expanded {
                    for (cond, held) in &guards {
                        self.collect_flow_guards(cond, *held, depth + 1);
                    }
                }
            }
            BoolCondStep::Not(inner) => self.collect_flow_guards(inner, !branch, depth + 1),
            BoolCondStep::Both(a, b) => {
                self.collect_flow_guards(a, branch, depth + 1);
                self.collect_flow_guards(b, branch, depth + 1);
            }
            BoolCondStep::Compare(op, left, right) => {
                self.apply_flow_comparison(op, branch, left, right);
            }
            BoolCondStep::Other => {}
        }
    }

    fn apply_flow_comparison(&mut self, op: CompareOp, branch: bool, left: &Expr, right: &Expr) {
        // A later store may change a load without assigning any KIR local.
        if left.reads_memory() || right.reads_memory() || is_float_comparison(left, right) {
            return;
        }
        let effective = effective_compare(op, branch);
        let left_range = self.range(left);
        let right_range = self.range(right);
        let imp = compare_implications(effective, left, right, left_range, right_range);

        let mut vars = BTreeSet::new();
        collect_vars_in_expr(left, &mut vars);
        collect_vars_in_expr(right, &mut vars);

        if let Some(iv) = imp.left_bound {
            self.push_flow_guard_chain(left, iv, &vars);
            self.push_product_flow_guard(left, iv, &vars);
            self.push_sum_flow_guard(left, iv, &vars);
        }
        if let Some(iv) = imp.right_bound {
            self.push_flow_guard_chain(right, iv, &vars);
            self.push_product_flow_guard(right, iv, &vars);
            self.push_sum_flow_guard(right, iv, &vars);
        }
        if let Some((lhs, rhs, inclusive)) = imp.symbolic {
            self.flow
                .push_flow_symbolic(lhs.clone(), rhs.clone(), inclusive, vars);
        }
    }

    /// Push a scoped immutable guard on `target` plus underlying expressions
    /// reached through plain `let` aliases and lossless integer widenings.
    fn push_scoped_guard_chain(&mut self, target: &Expr, iv: Interval) {
        self.flow.push_scoped_guard(target.clone(), iv);
        let mut cursor = target.clone();
        for _ in 0..8 {
            let next = match cursor {
                Expr::Var(var) => self
                    .defs
                    .single_immutable_def(var)
                    .filter(|value| is_immutable_expr(value, &self.defs))
                    .cloned(),
                Expr::Convert {
                    value, to, policy, ..
                } if matches!(
                    policy.kind(),
                    StorePolicyKind::Plain | StorePolicyKind::Trapping
                ) =>
                {
                    let val_range = self.range(&value);
                    let fits = integer_range(to)
                        .zip(val_range.0.zip(val_range.1))
                        .is_some_and(|((t_lo, t_hi), (v_lo, v_hi))| v_lo >= t_lo && v_hi <= t_hi);
                    fits.then(|| (*value).clone())
                }
                _ => None,
            };
            let Some(next) = next else { break };
            if !is_immutable_expr(&next, &self.defs) {
                break;
            }
            self.flow.push_scoped_guard(next.clone(), iv);
            cursor = next;
        }
    }

    /// Push a flow guard on `target` plus underlying expressions reached
    /// through plain `let` aliases and lossless integer widenings (so guards
    /// on widened scalar parameters propagate to later conversions of the same
    /// parameter).
    fn push_flow_guard_chain(&mut self, target: &Expr, iv: Interval, vars: &BTreeSet<VarId>) {
        self.flow.push_flow_guard(target.clone(), iv, vars.clone());
        let mut cursor = target.clone();
        for _ in 0..8 {
            let next = match cursor {
                Expr::Var(var) => match self.flow.lookup_flow_predicate(var) {
                    FlowPredicateLookup::Live(value) => Some(value.clone()),
                    FlowPredicateLookup::Invalidated => None,
                    FlowPredicateLookup::Unpinned => self
                        .defs
                        .single_immutable_def(var)
                        .filter(|value| is_immutable_expr(value, &self.defs))
                        .cloned(),
                },
                Expr::Convert {
                    value, to, policy, ..
                } if matches!(
                    policy.kind(),
                    StorePolicyKind::Plain | StorePolicyKind::Trapping
                ) =>
                {
                    let val_range = self.range(&value);
                    let fits = integer_range(to)
                        .zip(val_range.0.zip(val_range.1))
                        .is_some_and(|((t_lo, t_hi), (v_lo, v_hi))| v_lo >= t_lo && v_hi <= t_hi);
                    fits.then(|| (*value).clone())
                }
                _ => None,
            };
            let Some(next) = next else { break };
            if next.reads_memory() {
                break;
            }
            let mut next_vars = vars.clone();
            collect_vars_in_expr(&next, &mut next_vars);
            self.flow.push_flow_guard(next.clone(), iv, next_vars);
            cursor = next;
        }
    }

    /// Tighten a flow guard on `factor * k` (for constant `k >= 2` with
    /// proven non-wrapping multiplication in `ty`) to both `factor` and the
    /// exact multiple-aligned interval of `factor * k`.
    fn push_product_flow_guard(&mut self, target: &Expr, iv: Interval, vars: &BTreeSet<VarId>) {
        let mut cursor = target.clone();
        for _ in 0..8 {
            match cursor {
                Expr::Arith(ArithOp::Mul, _, _) => break,
                Expr::Var(var) => {
                    let next = match self.flow.lookup_flow_predicate(var) {
                        FlowPredicateLookup::Live(value) => Some(value.clone()),
                        FlowPredicateLookup::Invalidated => None,
                        FlowPredicateLookup::Unpinned => self
                            .defs
                            .single_immutable_def(var)
                            .filter(|value| is_immutable_expr(value, &self.defs))
                            .cloned(),
                    };
                    let Some(next) = next else { return };
                    cursor = next;
                }
                _ => return,
            }
        }
        let Expr::Arith(ArithOp::Mul, a, b) = cursor else {
            return;
        };
        let (factor, ty, k) = match (a.as_ref(), b.as_ref()) {
            (other, Expr::Const(Constant::Int { ty, value })) if *value >= 2 => {
                (other, *ty, *value)
            }
            (Expr::Const(Constant::Int { ty, value }), other) if *value >= 2 => {
                (other, *ty, *value)
            }
            _ => return,
        };
        let Some((ty_lo, ty_hi)) = integer_range(ty) else {
            return;
        };
        let (Some(f_lo), Some(f_hi)) = self.range(factor) else {
            return;
        };
        let fits = f_lo
            .checked_mul(k)
            .is_some_and(|p| p >= ty_lo && p <= ty_hi)
            && f_hi
                .checked_mul(k)
                .is_some_and(|p| p >= ty_lo && p <= ty_hi);
        if !fits {
            return;
        }
        let q_lo =
            iv.0.and_then(|lo| lo.checked_add(k - 1))
                .map(|n| n.div_euclid(k));
        let q_hi = iv.1.map(|hi| hi.div_euclid(k));
        if let (Some(lo), Some(hi)) = (q_lo, q_hi)
            && lo > hi
        {
            return;
        }
        let factor_iv = (q_lo, q_hi);
        if factor_iv != UNBOUNDED {
            let mut guard_vars = vars.clone();
            collect_vars_in_expr(factor, &mut guard_vars);
            self.flow
                .push_flow_guard(factor.clone(), factor_iv, guard_vars.clone());
            let product_iv = (
                q_lo.and_then(|q| q.checked_mul(k)),
                q_hi.and_then(|q| q.checked_mul(k)),
            );
            if product_iv != UNBOUNDED {
                self.flow
                    .push_flow_guard(target.clone(), product_iv, vars.clone());
            }
        }
    }

    /// Tighten a flow guard on an exact sum `a + b` or difference `a - b` to
    /// interval bounds on its operands (for example `if base + key_dim <= N`
    /// proves `base <= N - key_dim_lo`, enabling loop bounds-check elision and
    /// vector load promotion inside the guarded body).
    fn push_sum_flow_guard(&mut self, target: &Expr, iv: Interval, vars: &BTreeSet<VarId>) {
        let mut cursor = target.clone();
        for _ in 0..8 {
            match cursor {
                Expr::Arith(ArithOp::Add | ArithOp::Sub, _, _) => break,
                Expr::Var(var) => {
                    let next = match self.flow.lookup_flow_predicate(var) {
                        FlowPredicateLookup::Live(value) => Some(value.clone()),
                        FlowPredicateLookup::Invalidated => None,
                        FlowPredicateLookup::Unpinned => self
                            .defs
                            .single_immutable_def(var)
                            .filter(|value| is_immutable_expr(value, &self.defs))
                            .cloned(),
                    };
                    let Some(next) = next else { return };
                    cursor = next;
                }
                _ => return,
            }
        }
        let Expr::Arith(op @ (ArithOp::Add | ArithOp::Sub), a, b) = cursor else {
            return;
        };
        let a_iv = self.range(&a);
        let b_iv = self.range(&b);
        let (new_a, new_b) = match op {
            ArithOp::Add => (
                (
                    iv.0.zip(b_iv.1).and_then(|(lo, bhi)| lo.checked_sub(bhi)),
                    iv.1.zip(b_iv.0).and_then(|(hi, blo)| hi.checked_sub(blo)),
                ),
                (
                    iv.0.zip(a_iv.1).and_then(|(lo, ahi)| lo.checked_sub(ahi)),
                    iv.1.zip(a_iv.0).and_then(|(hi, alo)| hi.checked_sub(alo)),
                ),
            ),
            ArithOp::Sub => (
                (
                    iv.0.zip(b_iv.0).and_then(|(lo, blo)| lo.checked_add(blo)),
                    iv.1.zip(b_iv.1).and_then(|(hi, bhi)| hi.checked_add(bhi)),
                ),
                (
                    a_iv.0.zip(iv.1).and_then(|(alo, hi)| alo.checked_sub(hi)),
                    a_iv.1.zip(iv.0).and_then(|(ahi, lo)| ahi.checked_sub(lo)),
                ),
            ),
            _ => return,
        };
        for (operand, bound) in [(a.as_ref(), new_a), (b.as_ref(), new_b)] {
            if bound != UNBOUNDED && bound.0.zip(bound.1).is_none_or(|(lo, hi)| lo <= hi) {
                let mut gvars = vars.clone();
                collect_vars_in_expr(operand, &mut gvars);
                self.push_flow_guard_chain(operand, bound, &gvars);
            }
        }
    }

    fn seed_assumptions(&mut self, assumptions: &[Expr]) {
        if assumptions.is_empty() {
            return;
        }
        for _ in 0..8 {
            let mut changed = false;
            for expr in assumptions {
                changed |= self.collect_assumption(expr, true, 0);
            }
            let equalities = self.assumptions.equalities.clone();
            for (left, right) in equalities {
                changed |= self.propagate_assumption_equality(&left, &right);
            }
            if !changed {
                break;
            }
        }
    }

    fn propagate_assumption_equality(&mut self, left: &Expr, right: &Expr) -> bool {
        let lr = self.range(left);
        let rr = self.range(right);
        let mut changed = false;
        changed |= self.push_base_guard(left, rr);
        changed |= self.push_base_guard(right, lr);
        if let Expr::Arith(ArithOp::Mul, f1, f2) = left {
            changed |= self.propagate_product_equality(f1, f2, right);
        }
        if let Expr::Arith(ArithOp::Mul, f1, f2) = right {
            changed |= self.propagate_product_equality(f1, f2, left);
        }
        changed
    }

    fn collect_assumption(&mut self, cond: &Expr, branch: bool, depth: usize) -> bool {
        if depth >= 32 {
            return false;
        }
        match classify_bool_cond(cond, branch) {
            BoolCondStep::Not(inner) => self.collect_assumption(inner, !branch, depth + 1),
            BoolCondStep::Both(a, b) => {
                let ca = self.collect_assumption(a, branch, depth + 1);
                let cb = self.collect_assumption(b, branch, depth + 1);
                ca || cb
            }
            BoolCondStep::Compare(op, left, right) => {
                self.apply_assumption_comparison(op, branch, left, right)
            }
            BoolCondStep::Var(_) | BoolCondStep::Other => false,
        }
    }

    fn apply_assumption_comparison(
        &mut self,
        op: CompareOp,
        branch: bool,
        left: &Expr,
        right: &Expr,
    ) -> bool {
        if is_float_comparison(left, right) {
            return false;
        }
        let effective = effective_compare(op, branch);
        let left_range = self.range(left);
        let right_range = self.range(right);
        let imp = compare_implications(effective, left, right, left_range, right_range);

        let mut changed = false;
        if let Some(iv) = imp.left_bound {
            changed |= self.push_base_guard(left, iv);
        }
        if let Some(iv) = imp.right_bound {
            changed |= self.push_base_guard(right, iv);
        }
        if let Some((lhs, rhs, inclusive)) = imp.symbolic {
            changed |= self.push_base_symbolic(lhs, rhs, inclusive);
        }
        if imp.is_equality {
            let pair = (left.clone(), right.clone());
            if !self.assumptions.equalities.contains(&pair) {
                self.assumptions.equalities.push(pair);
                self.base_cache.clear_results();
                changed = true;
            }
        }
        changed
    }

    fn propagate_product_equality(&mut self, a: &Expr, b: &Expr, total: &Expr) -> bool {
        let mut changed = false;
        let t_range = self.range(total);
        for (factor, other) in [(a, b), (b, a)] {
            let f_range = self.range(factor);
            let o_range = self.range(other);
            if !f_range.0.is_some_and(|lo| lo >= 0) {
                continue;
            }
            if let (Some(o_lo), Some(t_hi)) =
                (o_range.0.filter(|v| *v >= 1), t_range.1.filter(|v| *v >= 0))
            {
                changed |= self.push_base_guard(factor, (None, Some(t_hi / o_lo)));
            }
            if let (Some(t_lo), Some(o_hi)) =
                (t_range.0.filter(|v| *v >= 1), o_range.1.filter(|v| *v >= 1))
                && let Some(numer) = t_lo.checked_add(o_hi - 1)
            {
                changed |= self.push_base_guard(factor, (Some(numer / o_hi), None));
            }
        }
        changed
    }

    fn push_base_guard(&mut self, expr: &Expr, interval: Interval) -> bool {
        if interval == UNBOUNDED || !is_assumption_target(expr) {
            return false;
        }
        if let Some(existing) = self.assumptions.guards.iter_mut().find(|g| &g.expr == expr) {
            let merged = intersect_interval(existing.interval, interval);
            if merged == existing.interval {
                return false;
            }
            existing.interval = merged;
            self.base_cache.clear_results();
            return true;
        }
        self.assumptions.guards.push(Guard {
            expr: expr.clone(),
            interval,
        });
        self.base_cache.clear_results();
        true
    }

    fn push_base_symbolic(&mut self, lhs: &Expr, rhs: &Expr, inclusive: bool) -> bool {
        let item = SymbolicGuard {
            lhs: lhs.clone(),
            rhs: rhs.clone(),
            inclusive,
        };
        if self.assumptions.symbolic.contains(&item) {
            return false;
        }
        self.assumptions.symbolic.push(item);
        self.base_cache.clear_results();
        true
    }

    fn guard_interval(&self, expr: &Expr) -> Interval {
        let mut out = UNBOUNDED;
        for guard in &self.assumptions.guards {
            if &guard.expr == expr {
                out = intersect_interval(out, guard.interval);
            }
        }
        let var_hint = if let Expr::Var(var) = expr {
            Some(*var)
        } else {
            None
        };
        intersect_interval(out, self.flow.guard_interval(expr, var_hint))
    }

    /// The interval of an integer expression.
    pub fn range(&mut self, expr: &Expr) -> Interval {
        // Recursive guard refinement can revisit the same expression exponentially.
        // Widen exhausted queries to any already-known guards rather than admitting
        // an unproven bound or discarding dominating flow facts.
        if self.range_depth == 0 {
            self.range_work = 0;
        }
        if self.range_work >= 1024 {
            let fallback =
                static_value_range(expr).map_or(UNBOUNDED, |(lo, hi)| (Some(lo), Some(hi)));
            return intersect_interval(fallback, self.guard_interval(expr));
        }
        self.range_work += 1;
        self.range_depth += 1;
        let base = self.base_range(expr);
        let guard = self.guard_interval(expr);
        self.range_depth -= 1;
        intersect_interval(base, guard)
    }

    fn base_range(&mut self, expr: &Expr) -> Interval {
        match expr {
            Expr::Const(Constant::Int { value, .. }) => (Some(*value), Some(*value)),
            Expr::Const(Constant::Bool(value)) => {
                let value = i128::from(*value);
                (Some(value), Some(value))
            }
            Expr::Const(Constant::Float { .. }) => UNBOUNDED,
            Expr::Var(var) => self.variable_range(*var),
            Expr::ScalarOf(name) => self.scalar_range(name),
            Expr::FieldOf { param, field } => self.field_range(param, field),
            Expr::Load {
                from: Place::Buffer { param, .. },
                width,
                ..
            } if width.lanes() == 1 => self.load_range(param),
            Expr::Load { .. } => UNBOUNDED,
            Expr::PackedLoad { width, .. } => (Some(0), Some(i128::from(packed_load_max(*width)))),
            Expr::FloatToBits { .. } => (Some(0), Some(i128::from(u16::MAX))),
            // The accumulator plus four lane products: an accumulator near
            // its type's end can be passed by the products, so the result
            // is not an `i32`.
            Expr::IntDot { acc, .. } => {
                let (low, high) = self.range(acc);
                (
                    low.and_then(|low| low.checked_add(INT_DOT_LOW)),
                    high.and_then(|high| high.checked_add(INT_DOT_HIGH)),
                )
            }
            // The high half of a 64-bit multiply: signed for `i64` and
            // unsigned for `u64`, so the word covers both.
            Expr::MulHi(..) => WORD,
            // A word of the carrier: already reduced to its range. An
            // overflow test is a bool.
            Expr::Word { carrier, .. } => integer_range(*carrier)
                .map(|(low, high)| (Some(low), Some(high)))
                .unwrap_or(UNBOUNDED),
            Expr::Overflows { .. } => (Some(0), Some(1)),
            Expr::Convert {
                value, to, policy, ..
            } => self.convert_range(value, *to, *policy),
            Expr::Unary(UnaryOp::Neg, value) => {
                let (low, high) = self.range(value);
                (
                    high.and_then(i128::checked_neg),
                    low.and_then(i128::checked_neg),
                )
            }
            Expr::Unary(UnaryOp::Not | UnaryOp::BitNot, _) => self.symmetric_bound_interval(expr),
            Expr::Arith(op, a, b) => self.arith_range(*op, a, b),
            Expr::Select {
                cond,
                then,
                otherwise,
            } => self.select_range(cond, then, otherwise),
            Expr::ThreadId(axis) => (Some(0), Some(self.workgroup(*axis) - 1)),
            Expr::GroupId(axis) => (Some(0), Some(self.grid(*axis) - 1)),
            Expr::GroupSize(axis) => (Some(1), Some(self.workgroup(*axis))),
            Expr::SubgroupLane => (Some(0), Some(WORKGROUP - 1)),
            Expr::SubgroupWidth => (Some(1), Some(WORKGROUP)),
            Expr::ExtentOf { .. } => (Some(1), Some(i128::from(INDEX_LIMIT))),
            Expr::RangeOf(_) => (Some(0), Some(GRID)),
            Expr::SlabOriginOf(_) => (Some(0), Some(i128::from(u64::MAX))),
            Expr::Extract { vector, .. } if matches!(vector.as_ref(), Expr::RangeOf(_)) => {
                // The window is a two-lane `u32` vector.
                (Some(0), Some(GRID))
            }
            Expr::Extract { vector, .. } if matches!(**vector, Expr::SlabOriginOf(_)) => {
                (Some(0), Some(i128::from(u64::MAX)))
            }
            // A lane of a vector buffer load has the buffer element type. Resolve
            // only a uniquely defined let: mutable aliases may have changed.
            Expr::Extract { vector, lane } => {
                let source = match vector.as_ref() {
                    Expr::Var(var) => self.defs.single_unguarded_let(*var),
                    other => Some(other),
                };
                match source {
                    Some(Expr::Load {
                        from: Place::Buffer { param, .. },
                        width,
                        ..
                    }) if u32::from(*lane) < width.lanes() => self.load_range(param),
                    _ => UNBOUNDED,
                }
            }
            Expr::Fma(_, _, _)
            | Expr::Compare(_, _, _)
            | Expr::Math { .. }
            | Expr::Bitcast { .. }
            | Expr::FloatFromBits { .. }
            | Expr::Dot { .. }
            | Expr::Decimal { .. }
            | Expr::SubgroupBroadcast { .. }
            | Expr::WorkgroupBroadcast { .. }
            | Expr::Pack { .. }
            | Expr::SubgroupShuffle { .. } => self.symmetric_bound_interval(expr),
        }
    }

    fn symmetric_bound_interval(&mut self, expr: &Expr) -> Interval {
        match self
            .bound(expr)
            .and_then(|bound| i128::try_from(bound).ok())
        {
            Some(bound) => (Some(-bound), Some(bound)),
            None => UNBOUNDED,
        }
    }

    /// `|value| <= bound`, when the expression is a bounded integer.
    pub fn bound(&mut self, expr: &Expr) -> Option<u128> {
        let guard_bound = Self::interval_bound(self.guard_interval(expr));
        let base = self.base_bound(expr);
        min_opt_u128(base, guard_bound)
    }

    fn base_bound(&mut self, expr: &Expr) -> Option<u128> {
        let bound = match expr {
            Expr::Const(Constant::Int { value, .. }) => value.unsigned_abs(),
            Expr::Const(Constant::Bool(value)) => u128::from(*value),
            Expr::Const(Constant::Float { .. }) => return None,
            Expr::Var(var) => self.variable(*var)?,
            Expr::GroupId(axis) => self.grid(*axis).unsigned_abs(),
            Expr::ThreadId(axis) => (self.workgroup(*axis) - 1).unsigned_abs(),
            Expr::GroupSize(axis) => self.workgroup(*axis).unsigned_abs(),
            Expr::ExtentOf { .. } => u128::from(INDEX_LIMIT),
            Expr::Extract { vector, .. } if matches!(**vector, Expr::RangeOf(_)) => {
                u128::from(u32::MAX)
            }
            Expr::Extract { vector, .. } if matches!(**vector, Expr::SlabOriginOf(_)) => {
                u128::from(u64::MAX)
            }
            Expr::Extract { .. } => return None,
            Expr::ScalarOf(name) => self.scalar_bound(name)?,
            Expr::FieldOf { param, field } => self.field_bound(param, field)?,
            Expr::Load {
                from: Place::Buffer { param, .. },
                width,
                ..
            } if width.lanes() == 1 => self.load_bound(param)?,
            Expr::Load { .. } => return None,
            Expr::RangeOf(_) => u128::from(u32::MAX),
            Expr::PackedLoad { width, .. } => u128::from(packed_load_max(*width)),
            Expr::SlabOriginOf(_) => u128::from(u64::MAX),
            Expr::FloatToBits { .. } => u128::from(u16::MAX),
            Expr::IntDot { acc, .. } => {
                self.bound(acc)?.checked_add(INT_DOT_HIGH.unsigned_abs())?
            }
            Expr::Convert {
                value,
                to: ScalarType::I64 | ScalarType::U64,
                policy: StorePolicy::Plain,
                ..
            }
            | Expr::Unary(UnaryOp::Neg, value) => self.bound(value)?,
            // A conversion to any other integer type states its result is in
            // that type's range (or traps), so its own range bounds it: the
            // `u32` conversions the lane lowering writes around a remainder
            // are bounded by the divisor's range, not by what they convert.
            Expr::Convert { .. } => Self::interval_bound(self.range(expr))?,
            Expr::Unary(UnaryOp::Not | UnaryOp::BitNot, _) => return None,
            Expr::Arith(op, a, b) => self.arith_bound(expr, *op, a, b)?,
            // A clamp bounds both arms even when one of them is a full-width
            // value with no useful bound of its own.
            Expr::Select { .. } => Self::interval_bound(self.range(expr))?,
            Expr::Fma(_, _, _)
            | Expr::Compare(_, _, _)
            | Expr::Math { .. }
            | Expr::Bitcast { .. }
            | Expr::FloatFromBits { .. }
            | Expr::Dot { .. }
            | Expr::MulHi(_, _)
            | Expr::Word { .. }
            | Expr::Overflows { .. }
            | Expr::Decimal { .. }
            | Expr::SubgroupBroadcast { .. }
            | Expr::WorkgroupBroadcast { .. }
            | Expr::SubgroupShuffle { .. }
            | Expr::Pack { .. }
            | Expr::SubgroupLane
            | Expr::SubgroupWidth => return None,
        };
        Some(bound)
    }

    fn arith_bound(&mut self, expr: &Expr, op: ArithOp, a: &Expr, b: &Expr) -> Option<u128> {
        match op {
            ArithOp::Add | ArithOp::Sub => min_opt_u128(
                self.bound(a).and_then(|x| x.checked_add(self.bound(b)?)),
                Self::interval_bound(self.range(expr)),
            ),
            ArithOp::Mul => min_opt_u128(
                self.bound(a).and_then(|x| x.checked_mul(self.bound(b)?)),
                Self::interval_bound(self.range(expr)),
            ),
            ArithOp::Div => min_opt_u128(self.bound(a), Self::interval_bound(self.range(expr))),
            // The floored remainder takes the divisor's sign, so `-1 % b`
            // is `b - 1`: only the divisor bounds it.
            ArithOp::Rem => min_opt_u128(self.bound(b), Self::interval_bound(self.range(expr))),
            // The rest bound through their interval, where the analysis
            // knows them: a bit-and under a mask or over two non-negative
            // operands, and the modular ring words. A form the interval
            // leaves unbounded (`|`, `xor`, a shift by an unknown count)
            // stays unbounded here.
            ArithOp::BitAnd
            | ArithOp::BitOr
            | ArithOp::BitXor
            | ArithOp::Shl
            | ArithOp::Shr
            | ArithOp::And
            | ArithOp::Or
            | ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul
            | ArithOp::WrapShl => Self::interval_bound(self.range(expr)),
        }
    }

    /// Whether an integer divisor is proven nonzero: its interval excludes
    /// zero, or it is the guarded form `x == 0 ? c : x` with `c` nonzero.
    pub fn proven_nonzero(&mut self, expr: &Expr) -> bool {
        if let (Some(low), Some(high)) = self.range(expr)
            && (low > 0 || high < 0)
        {
            return true;
        }
        let Expr::Select {
            cond,
            then,
            otherwise,
        } = expr
        else {
            return false;
        };
        let guarded = matches!(
            cond.as_ref(),
            Expr::Compare(CompareOp::Eq, x, zero)
                if x.as_ref() == otherwise.as_ref()
                    && matches!(zero.as_ref(), Expr::Const(Constant::Int { value: 0, .. }))
        );
        self.proven_nonzero(then) && (guarded || self.proven_nonzero(otherwise))
    }

    /// Whether `index` is proven to lie in `[0, extent)`.
    pub fn proven_index(&mut self, index: &Expr, extent: &Expr) -> bool {
        if let ((Some(low), Some(high)), (Some(bottom), _)) =
            (self.range(index), self.range(extent))
            && low >= 0
            && high < bottom
        {
            return true;
        }
        if !self.range(index).0.is_some_and(|low| low >= 0) {
            return false;
        }
        if self
            .strict_upper_expressions(index)
            .iter()
            .any(|upper| self.expr_equivalent(upper, extent))
        {
            return true;
        }
        self.proven_linear_index(index, extent)
    }

    fn proven_linear_index(&mut self, index: &Expr, extent: &Expr) -> bool {
        let Some((q, step, r)) = self.decompose_linear_index(index) else {
            return false;
        };
        if !self.range(&q).0.is_some_and(|low| low >= 0)
            || !self.range(&r).0.is_some_and(|low| low >= 0)
            || !self.range(&step).0.is_some_and(|low| low >= 1)
        {
            return false;
        }
        let r_uppers = self.strict_upper_expressions(&r);
        if !r_uppers.iter().any(|ru| self.expr_equivalent(ru, &step)) {
            return false;
        }
        for q_upper in self.strict_upper_expressions(&q) {
            if self.product_equivalent(&q_upper, &step, extent) {
                return true;
            }
            if let (Some(q_hi), Some(s_hi), Some(ext_lo)) = (
                self.range(&q_upper).1,
                self.range(&step).1,
                self.range(extent).0,
            ) && q_hi.checked_mul(s_hi).is_some_and(|prod| prod <= ext_lo)
            {
                return true;
            }
        }
        false
    }

    /// Whether an expression is proven to lie in `[low, high]`.
    pub fn proven_in(&mut self, expr: &Expr, low: i128, high: i128) -> bool {
        if let Some((lo, hi)) = static_value_range(expr)
            && low <= lo
            && hi <= high
        {
            return true;
        }
        let (Some(lo), Some(hi)) = self.range(expr) else {
            return false;
        };
        low <= lo && hi <= high
    }

    fn workgroup(&self, axis: Axis) -> i128 {
        self.launch
            .as_ref()
            .and_then(|launch| launch.workgroup[axis.index()].literal().ok().flatten())
            .map(i128::from)
            .filter(|size| *size > 0)
            .unwrap_or(WORKGROUP)
    }

    fn grid(&self, axis: Axis) -> i128 {
        self.launch
            .as_ref()
            .and_then(|launch| {
                launch.grid[axis.index()]
                    .literal()
                    .ok()
                    .flatten()
                    .map(i128::from)
                    .or_else(|| {
                        size_range(&launch.grid[axis.index()])
                            .1
                            .map(|hi| hi.min(GRID))
                    })
            })
            .filter(|size| *size > 0)
            .unwrap_or(GRID)
    }

    fn scalar_range(&self, name: &str) -> Interval {
        self.params
            .iter()
            .find_map(|param| match param {
                Param::Scalar { name: n, ty } if n == name => Some(Self::type_range(ty)),
                Param::Scalar { .. }
                | Param::Buffer { .. }
                | Param::Extent { .. }
                | Param::Range { .. }
                | Param::SlabOrigin { .. }
                | Param::Constants { .. } => None,
            })
            .unwrap_or(UNBOUNDED)
    }

    fn scalar_bound(&self, name: &str) -> Option<u128> {
        Self::interval_bound(self.scalar_range(name))
    }

    fn field_range(&self, param: &str, field: &str) -> Interval {
        self.params
            .iter()
            .find_map(|p| match p {
                Param::Scalar {
                    name,
                    ty: Type::Record(record),
                } if name == param => record
                    .fields
                    .iter()
                    .find(|f| f.name == field)
                    .map(|f| Self::type_range(&f.ty)),
                Param::Scalar { .. }
                | Param::Buffer { .. }
                | Param::Extent { .. }
                | Param::Range { .. }
                | Param::SlabOrigin { .. }
                | Param::Constants { .. } => None,
            })
            .unwrap_or(UNBOUNDED)
    }

    fn field_bound(&self, param: &str, field: &str) -> Option<u128> {
        Self::interval_bound(self.field_range(param, field))
    }

    fn load_range(&self, param: &str) -> Interval {
        self.params
            .iter()
            .find_map(|p| match p {
                Param::Buffer { name, elem, .. } if name == param => match elem {
                    ElemType::Value(ty) => Some(Self::type_range(ty)),
                    ElemType::Packed(_) => None,
                },
                Param::Buffer { .. }
                | Param::Scalar { .. }
                | Param::Extent { .. }
                | Param::Range { .. }
                | Param::SlabOrigin { .. }
                | Param::Constants { .. } => None,
            })
            .unwrap_or(UNBOUNDED)
    }

    fn load_bound(&self, param: &str) -> Option<u128> {
        Self::interval_bound(self.load_range(param))
    }

    fn type_range(ty: &Type) -> Interval {
        match ty {
            Type::Scalar(ScalarType::Bool) => (Some(0), Some(1)),
            Type::Scalar(scalar) => {
                integer_range(*scalar).map_or(UNBOUNDED, |(low, high)| (Some(low), Some(high)))
            }
            Type::Vector { .. } | Type::Record(_) | Type::Decimal128 => UNBOUNDED,
        }
    }

    fn interval_bound((low, high): Interval) -> Option<u128> {
        Some(low?.unsigned_abs().max(high?.unsigned_abs()))
    }

    fn convert_range(&mut self, value: &Expr, to: ScalarType, policy: StorePolicy) -> Interval {
        let source = self.range(value);
        let Some((width_low, width_high)) = integer_range(to) else {
            return UNBOUNDED;
        };
        let (low, high) = match policy.bounds() {
            Some((lo, hi)) => (width_low.max(lo), width_high.min(hi)),
            None => (width_low, width_high),
        };
        if low > high {
            return UNBOUNDED;
        }
        match policy.kind() {
            StorePolicyKind::Plain | StorePolicyKind::Trapping => {
                // A plain or trapping conversion states its value is in range.
                (
                    Some(source.0.map_or(low, |v| v.max(low))),
                    Some(source.1.map_or(high, |v| v.min(high))),
                )
            }
            StorePolicyKind::Saturating => (
                Some(source.0.map_or(low, |v| v.clamp(low, high))),
                Some(source.1.map_or(high, |v| v.clamp(low, high))),
            ),
            StorePolicyKind::Wrapping => (Some(low), Some(high)),
        }
    }

    fn arith_range(&mut self, op: ArithOp, a: &Expr, b: &Expr) -> Interval {
        if op == ArithOp::BitAnd
            && let Some(mask) = [a, b].into_iter().find_map(const_mask)
        {
            // A non-negative mask below the signed sign bit bounds the
            // result even when the other operand is an unknown signed
            // integer: all remaining high bits are cleared.
            return (Some(0), Some(mask));
        }
        if op == ArithOp::Div {
            return self.divide_with_context(a, b);
        }
        if op == ArithOp::Rem {
            return remainder(self.range(b));
        }
        if op == ArithOp::Mul {
            let basic = multiply(self.range(a), self.range(b));
            if let Some(special) = self.special_mul_range(a, b, basic) {
                return intersect_interval(basic, special);
            }
            return basic;
        }
        if op == ArithOp::Add {
            let (a_range, b_range) = (self.range(a), self.range(b));
            let basic = (
                a_range.0.zip(b_range.0).and_then(|(a, b)| a.checked_add(b)),
                a_range.1.zip(b_range.1).and_then(|(a, b)| a.checked_add(b)),
            );
            if !(basic.0.is_some_and(|lo| lo >= 0)
                && basic.1.is_some_and(|hi| hi <= i128::from(INDEX_LIMIT) - 1))
                && let Some(special) = self.bounded_linear_add(a, b)
            {
                return intersect_interval(basic, special);
            }
            return basic;
        }
        if matches!(op, ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul) {
            return if expr_is_u64(a, 0) || expr_is_u64(b, 0) {
                (Some(0), Some(i128::from(u64::MAX)))
            } else {
                WORD
            };
        }
        if op == ArithOp::WrapShl {
            return if expr_is_u64(a, 0) {
                (Some(0), Some(i128::from(u64::MAX)))
            } else {
                WORD
            };
        }
        let (a, b) = (self.range(a), self.range(b));
        match op {
            ArithOp::Add => (
                a.0.zip(b.0).and_then(|(a, b)| a.checked_add(b)),
                a.1.zip(b.1).and_then(|(a, b)| a.checked_add(b)),
            ),
            ArithOp::Sub => (
                a.0.zip(b.1).and_then(|(a, b)| a.checked_sub(b)),
                a.1.zip(b.0).and_then(|(a, b)| a.checked_sub(b)),
            ),
            ArithOp::Mul => multiply(a, b),
            ArithOp::Div => divide(a, b),
            ArithOp::Rem => remainder(b),
            // Right shift is floor division by a power of two for signed values;
            // unsigned and raw-bit values are nonnegative and obey the same bound.
            // Negative counts fault, so do not use them to establish a range.
            ArithOp::Shr => match b {
                (Some(count), Some(end)) if count == end && count >= 0 => {
                    let Ok(count) = u32::try_from(count.min(127)) else {
                        return UNBOUNDED;
                    };
                    (a.0.map(|v| v >> count), a.1.map(|v| v >> count))
                }
                _ if a.0.is_some_and(|low| low >= 0) && b.0.is_some_and(|low| low >= 0) => {
                    (Some(0), a.1)
                }
                _ => UNBOUNDED,
            },
            ArithOp::BitAnd => non_negative_bitand(a, b),
            ArithOp::BitOr | ArithOp::BitXor => non_negative_bitor_xor(a, b),
            ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul | ArithOp::WrapShl => WORD,
            ArithOp::Shl | ArithOp::And | ArithOp::Or => UNBOUNDED,
        }
    }

    fn special_mul_range(&mut self, a: &Expr, b: &Expr, basic: Interval) -> Option<Interval> {
        if let Some((numerator, divisor)) =
            quotient_product(self, a, b).or_else(|| quotient_product(self, b, a))
        {
            let numerator = self.range(&numerator);
            let divisor = self.range(&divisor);
            if numerator.0.is_some_and(|low| low >= 0) && divisor.0.is_some_and(|low| low > 0) {
                // For non-negative `n` and positive `d`, `(n / d) * d`
                // is no greater than `n`. Lane-coordinate reconstruction
                // uses this to recover row offsets without a false wide
                // carrier requirement.
                return Some((Some(0), numerator.1));
            }
        }
        if extent_product(self, a, b) {
            // `check_index_domain` refuses any launched buffer whose product
            // of extents exceeds the index domain.
            return Some((Some(1), Some(i128::from(INDEX_LIMIT))));
        }
        // `bounded_extent_product` can only prove `[0, INDEX_LIMIT - 1]`; skip
        // its strict-upper walk when the direct product already lies within it.
        if basic.0.is_some_and(|lo| lo >= 0)
            && basic.1.is_some_and(|hi| hi <= i128::from(INDEX_LIMIT) - 1)
        {
            return None;
        }
        self.bounded_extent_product(a, b)
            .or_else(|| self.bounded_extent_product(b, a))
            .or_else(|| self.bounded_linear_extent_product(a, b))
            .or_else(|| self.bounded_linear_extent_product(b, a))
    }

    /// Tighten a linear index `q * step + rem` when `0 <= q < q_upper`,
    /// `0 <= rem < step`, and `step >= 1`: then
    /// `0 <= q * step + rem <= q_upper * step - 1`.
    fn bounded_linear_add(&mut self, a: &Expr, b: &Expr) -> Option<Interval> {
        let mut pairs: Vec<(Expr, Expr, Expr)> = Vec::new();
        for (mul_side, rem_side) in [(a, b), (b, a)] {
            let (mbuf, mlen) = self.peel_expr_refs(mul_side);
            for mform in &mbuf[..mlen] {
                if let Expr::Arith(ArithOp::Mul, lhs, rhs) = mform {
                    pairs.push((lhs.as_ref().clone(), rhs.as_ref().clone(), rem_side.clone()));
                    pairs.push((rhs.as_ref().clone(), lhs.as_ref().clone(), rem_side.clone()));
                }
            }
        }
        let mut best_hi: Option<i128> = None;
        for (q, step, rem) in pairs {
            if self.range_work >= 1024 {
                break;
            }
            let rem_uppers = self.strict_upper_expressions(&rem);
            if !rem_uppers
                .iter()
                .any(|ru| self.value_preserving_expr_equivalent(ru, &step))
            {
                continue;
            }
            if !self.range(&q).0.is_some_and(|lo| lo >= 0)
                || !self.range(&rem).0.is_some_and(|lo| lo >= 0)
                || !self.range(&step).0.is_some_and(|lo| lo >= 1)
            {
                continue;
            }
            let q_uppers = self.strict_upper_expressions(&q);
            let step_hi = self.range(&step).1;
            for q_upper in q_uppers {
                if self.extent_product_with_equalities(&q_upper, &step) {
                    let limit = i128::from(INDEX_LIMIT) - 1;
                    best_hi = Some(best_hi.map_or(limit, |cur| cur.min(limit)));
                    continue;
                }
                if let (Some(q_hi), Some(s_hi)) = (self.range(&q_upper).1, step_hi)
                    && q_hi >= 1
                    && s_hi >= 1
                    && let Some(bound) = q_hi.checked_mul(s_hi).and_then(|p| p.checked_sub(1))
                {
                    best_hi = Some(best_hi.map_or(bound, |cur| cur.min(bound)));
                }
            }
        }
        best_hi.map(|hi| (Some(0), Some(hi)))
    }

    fn peel_extent_refs<'a>(&'a self, mut expr: &'a Expr) -> Vec<&'a Expr> {
        let mut out = vec![expr];
        for _ in 0..6 {
            let next = match expr {
                Expr::Var(var) => self.single_immutable_let(*var),
                Expr::Convert {
                    value,
                    to,
                    policy: StorePolicy::Plain,
                    ..
                } if integer_range(*to)
                    .is_some_and(|(low, high)| low <= 1 && high >= i128::from(INDEX_LIMIT)) =>
                {
                    Some(value.as_ref())
                }
                _ => None,
            };
            let Some(inner) = next else {
                break;
            };
            if out.contains(&inner) {
                break;
            }
            out.push(inner);
            expr = inner;
        }
        out
    }

    fn extent_product_with_equalities(&self, a: &Expr, b: &Expr) -> bool {
        if extent_product(self, a, b) {
            return true;
        }
        if !self.has_equalities() {
            return false;
        }
        let a_base = self.peel_extent_refs(a);
        let mut a_forms = a_base.clone();
        for cur in a_base {
            a_forms.extend(self.equality_peers_ref(cur));
        }
        let b_base = self.peel_extent_refs(b);
        let mut b_forms = b_base.clone();
        for cur in b_base {
            b_forms.extend(self.equality_peers_ref(cur));
        }
        for af in &a_forms {
            for bf in &b_forms {
                if extent_product(self, af, bf) {
                    return true;
                }
            }
        }
        false
    }

    fn resolve_clamp_cond(&self, cond: &Expr) -> Option<Expr> {
        let mut current = cond.clone();
        for _ in 0..8 {
            match current {
                Expr::Compare(..) => return Some(current),
                Expr::Var(var) => {
                    current = match self.flow.lookup_flow_predicate(var) {
                        FlowPredicateLookup::Live(value) => value.clone(),
                        FlowPredicateLookup::Invalidated => return None,
                        FlowPredicateLookup::Unpinned => self
                            .defs
                            .single_plain_let(var)
                            .filter(|value| is_immutable_expr(value, &self.defs))
                            .cloned()?,
                    };
                }
                _ => return None,
            }
        }
        None
    }

    fn select_range(&mut self, cond: &Expr, then: &Expr, otherwise: &Expr) -> Interval {
        // Min/max use both unconditional operand bounds below; branch-local
        // bounds are only valid when joining the selected arms.
        let resolved = self.resolve_clamp_cond(cond);
        let kind = clamp(resolved.as_ref().unwrap_or(cond), then, otherwise);
        let (a, b) = if kind.is_some() {
            (self.range(then), self.range(otherwise))
        } else {
            let a = if matches!(then, Expr::Const(_)) {
                self.range(then)
            } else {
                let mark = self.push_flow_guard(cond, true);
                let a = self.range(then);
                self.pop_guards(mark);
                a
            };
            let b = if matches!(otherwise, Expr::Const(_)) {
                self.range(otherwise)
            } else {
                let mark = self.push_flow_guard(cond, false);
                let b = self.range(otherwise);
                self.pop_guards(mark);
                b
            };
            (a, b)
        };
        match kind {
            // A minimum is below both arms: bounded above by either arm's top,
            // below by the lower of the two bottoms.
            Some(Clamp::Min) => (
                a.0.zip(b.0).map(|(a, b)| a.min(b)),
                match (a.1, b.1) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (top, None) | (None, top) => top,
                },
            ),
            Some(Clamp::Max) => (
                match (a.0, b.0) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (bottom, None) | (None, bottom) => bottom,
                },
                a.1.zip(b.1).map(|(a, b)| a.max(b)),
            ),
            None => (
                a.0.zip(b.0).map(|(a, b)| a.min(b)),
                a.1.zip(b.1).map(|(a, b)| a.max(b)),
            ),
        }
    }

    fn variable(&mut self, var: VarId) -> Option<u128> {
        let no_transient = self.no_transient_guards();
        let cached = if no_transient {
            self.base_cache.bounds.entries.get(&var).copied()
        } else {
            self.flow.cache.memo.get(&var).copied()
        };
        if let Some(known) = cached {
            return known;
        }
        if let Some((low, high)) = self.defs.checked.get(&var) {
            let bound = low.unsigned_abs().max(high.unsigned_abs());
            self.store_memo(var, Some(bound), no_transient);
            return Some(bound);
        }
        // If `var` was pinned at its `Stmt::Let` definition and a dependency
        // was subsequently reassigned, do not re-evaluate its RHS against the
        // reassigned dependency's flow guards.
        if let Some(iv) = self.flow.invalidated_pinned_interval(var) {
            return Self::interval_bound(iv);
        }
        // A variable defined in terms of itself has no bound here.
        if self.defs.is_opaque(var) || !self.base_cache.bounds.open.insert(var) {
            return None;
        }
        let (values, counters, guarded) = self.defs.cloned_parts(var);
        let mut worst = if values.is_empty() && counters.is_empty() {
            None
        } else {
            Some(0_u128)
        };
        // The counter stays within its guard's limit plus one step.
        for (limit, step) in &guarded {
            let next = self.bound(limit);
            worst = worst
                .zip(next)
                .and_then(|(a, b)| b.checked_add(*step).map(|top| a.max(top)));
        }
        for value in values.iter().chain(&counters) {
            let next = self.bound(value);
            worst = worst.zip(next).map(|(a, b)| a.max(b));
            if worst.is_none() {
                break;
            }
        }
        self.base_cache.bounds.open.remove(&var);
        self.store_memo(var, worst, no_transient);
        worst
    }

    fn store_memo(&mut self, var: VarId, bound: Option<u128>, no_transient: bool) {
        if no_transient {
            self.base_cache.bounds.entries.insert(var, bound);
        } else {
            self.flow.cache.memo.insert(var, bound);
        }
    }

    /// The range of a variable: the union of everything assigned to it.
    fn variable_range(&mut self, var: VarId) -> Interval {
        let no_transient = self.no_transient_guards();
        let cached = if no_transient {
            self.base_cache.ranges.entries.get(&var).copied()
        } else {
            self.flow.cache.ranges.get(&var).copied()
        };
        if let Some(known) = cached {
            return known;
        }
        if let Some((low, high)) = self.defs.checked.get(&var) {
            return (Some(*low), Some(*high));
        }
        // If `var` was pinned at its `Stmt::Let` definition and a dependency
        // was subsequently reassigned, do not re-evaluate its RHS against the
        // reassigned dependency's flow guards.
        if let Some(iv) = self.flow.invalidated_pinned_interval(var) {
            return iv;
        }
        if self.defs.is_opaque(var) || !self.base_cache.ranges.open.insert(var) {
            return UNBOUNDED;
        }
        let (values, counters, guarded) = self.defs.cloned_parts(var);
        let mut range: Option<Interval> = None;
        for value in values.iter().chain(&counters) {
            let next = self.range(value);
            join_interval(&mut range, next);
        }
        // A guarded counter reaches at most its limit's top plus a step.
        for (limit, step) in &guarded {
            let top = self
                .range(limit)
                .1
                .zip(i128::try_from(*step).ok())
                .and_then(|(top, step)| top.checked_add(step));
            let bottom = range.and_then(|r| r.0);
            join_interval(&mut range, (bottom, top));
        }
        self.base_cache.ranges.open.remove(&var);
        let range = range.unwrap_or(UNBOUNDED);
        if self.range_work < 1024 {
            if no_transient {
                self.base_cache.ranges.entries.insert(var, range);
            } else {
                self.flow.cache.ranges.insert(var, range);
            }
        }
        range
    }

    fn divide_with_context(&mut self, a: &Expr, b: &Expr) -> Interval {
        let a_range = self.range(a);
        let b_range = self.range(b);
        let mut out = divide(a_range, b_range);
        if !a_range.0.is_some_and(|lo| lo >= 0) || !b_range.0.is_some_and(|lo| lo >= 1) {
            return out;
        }
        let uppers = self.strict_upper_expressions(a);
        for upper in uppers {
            if self.range_work >= 1024 {
                break;
            }
            for (m, factor) in self.factor_pairs_for(&upper) {
                if self.range_work >= 1024 {
                    break;
                }
                self.tighten_quotient_bound(&mut out, &m, &factor, b);
            }
        }
        out
    }

    fn tighten_quotient_bound(
        &mut self,
        out: &mut Interval,
        quotient_upper: &Expr,
        factor: &Expr,
        divisor: &Expr,
    ) {
        if !self.value_preserving_expr_equivalent(factor, divisor) {
            return;
        }
        let factor_pos = static_value_range(factor).is_some_and(|(lo, _)| lo >= 1)
            || self.range(factor).0.is_some_and(|d| d >= 1);
        if !factor_pos {
            return;
        }
        let m_range = self.range(quotient_upper);
        if !m_range.0.is_some_and(|lo| lo >= 0) {
            return;
        }
        out.0 = Some(out.0.map_or(0, |lo| lo.max(0)));
        if let Some(m_hi) = m_range.1
            && let Some(q_hi) = m_hi.checked_sub(1)
        {
            out.1 = Some(out.1.map_or(q_hi, |hi| hi.min(q_hi)));
        }
    }

    // For a row `q * stride + r` with `0 <= r < stride`, multiplying
    // by a disjoint extent is bounded by `(q + 1) * INDEX_LIMIT - 1`.
    // Unlike a checked index this also applies when q is a loaded value.
    fn peel_value_refs(&mut self, expr: &Expr) -> Vec<Expr> {
        let mut forms = vec![expr.clone()];
        for _ in 0..6 {
            let Some(current) = forms.last() else { break };
            let next = match current {
                Expr::Var(var) => self.single_immutable_let(*var).cloned(),
                Expr::Convert {
                    value,
                    to,
                    policy: StorePolicy::Plain,
                    ..
                } => {
                    let value = value.as_ref().clone();
                    integer_range(*to)
                        .and_then(|(lo, hi)| self.proven_in(&value, lo, hi).then_some(value))
                }
                _ => None,
            };
            let Some(next) = next else { break };
            if forms.contains(&next) {
                break;
            }
            forms.push(next);
        }
        forms
    }

    fn bounded_linear_extent_product(&mut self, row: &Expr, extent: &Expr) -> Option<Interval> {
        let forms = self.peel_value_refs(row);
        for form in forms {
            let Expr::Arith(ArithOp::Add, left, right) = form else {
                continue;
            };
            for (product, remainder) in [
                (left.as_ref(), right.as_ref()),
                (right.as_ref(), left.as_ref()),
            ] {
                let products = self.peel_value_refs(product);
                for product in products {
                    let Expr::Arith(ArithOp::Mul, a, b) = product else {
                        continue;
                    };
                    for (q, stride) in [(a.as_ref(), b.as_ref()), (b.as_ref(), a.as_ref())] {
                        if !self.extent_product_with_equalities(stride, extent)
                            || !self.range(q).0.is_some_and(|lo| lo >= 0)
                            || !self.range(remainder).0.is_some_and(|lo| lo >= 0)
                            || !self
                                .strict_upper_expressions(remainder)
                                .iter()
                                .any(|upper| self.value_preserving_expr_equivalent(upper, stride))
                        {
                            continue;
                        }
                        let hi = self
                            .range(q)
                            .1?
                            .checked_add(1)?
                            .checked_mul(i128::from(INDEX_LIMIT))?
                            .checked_sub(1)?;
                        return Some((Some(0), Some(hi)));
                    }
                }
            }
        }
        None
    }

    fn bounded_extent_product(&mut self, factor: &Expr, extent: &Expr) -> Option<Interval> {
        let (buf, extent_axes) = extent_factors(self, extent, &mut BTreeSet::new())?;
        let uppers = self.strict_upper_expressions(factor);
        let bounded = uppers.iter().any(|upper| {
            extent_factors(self, upper, &mut BTreeSet::new()).is_some_and(
                |(upper_buf, upper_axes)| upper_buf == buf && upper_axes.is_disjoint(&extent_axes),
            )
        });
        if !bounded {
            return None;
        }
        // `factor < upper` and `upper * extent <= INDEX_LIMIT` with `extent >= 1`,
        // so `factor * extent <= INDEX_LIMIT - 1`.
        let upper = Some(i128::from(INDEX_LIMIT) - 1);
        let lower = match self.range(factor).0 {
            Some(lo) if lo >= 0 => Some(0),
            Some(lo) => self.range(extent).1.and_then(|hi| lo.checked_mul(hi)),
            None => None,
        };
        Some((lower, upper))
    }

    fn strict_upper_expressions(&mut self, expr: &Expr) -> Vec<Expr> {
        let mut out = Vec::new();
        self.collect_strict_uppers(expr, 0, false, &mut out);
        out
    }

    fn admissible_under_alias(&self, expr: &Expr, via_alias: bool) -> bool {
        !via_alias || expr_is_immutable(self, expr, &mut BTreeSet::new())
    }

    fn collect_symbolic_strict_uppers(&mut self, expr: &Expr, out: &mut Vec<Expr>) {
        let candidates: Vec<SymbolicGuard<Expr>> = self
            .assumptions
            .symbolic
            .iter()
            .chain(self.flow.scoped.symbolic.iter())
            .chain(self.flow.flow.symbolic.iter().map(|entry| &entry.value))
            .filter(|guard| self.expr_equivalent(&guard.lhs, expr))
            .cloned()
            .collect();
        for guard in candidates {
            if !self.value_preserving_expr_equivalent(&guard.lhs, expr) {
                continue;
            }
            if !guard.inclusive {
                push_unique_expr(out, guard.rhs);
                continue;
            }
            if let Expr::Arith(ArithOp::Sub, base, one) = &guard.rhs
                && matches!(one.as_ref(), Expr::Const(Constant::Int { value: 1, .. }))
            {
                push_unique_expr(out, base.as_ref().clone());
            }
        }
    }

    fn collect_strict_uppers(
        &mut self,
        expr: &Expr,
        depth: usize,
        via_alias: bool,
        out: &mut Vec<Expr>,
    ) {
        if depth >= 10 || self.range_work >= 1024 {
            return;
        }
        if self.admissible_under_alias(expr, via_alias) {
            self.collect_symbolic_strict_uppers(expr, out);
        }
        match expr {
            Expr::Var(var) => self.collect_var_strict_uppers(*var, depth, out),
            Expr::Convert {
                value,
                to,
                policy: StorePolicy::Plain | StorePolicy::Trapping,
                ..
            } => self.collect_convert_strict_uppers(value, *to, depth, via_alias, out),
            Expr::Convert { .. } => {}
            Expr::Arith(ArithOp::Div, a, b) => {
                self.collect_div_strict_uppers(a, b, depth, via_alias, out);
            }
            Expr::Arith(ArithOp::Rem, a, b) => {
                self.collect_rem_strict_uppers(a, b, via_alias, out);
            }
            Expr::Arith(ArithOp::Sub, base, rhs) => {
                self.collect_sub_strict_uppers(base, rhs, depth, via_alias, out);
            }
            Expr::Arith(ArithOp::Add, lhs, rhs) => {
                self.collect_add_strict_uppers(lhs, rhs, depth, via_alias, out);
            }
            Expr::Arith(ArithOp::Mul, lhs, rhs) => {
                self.collect_mul_strict_uppers(lhs, rhs, depth, via_alias, out);
            }
            Expr::Arith(
                ArithOp::BitAnd
                | ArithOp::BitOr
                | ArithOp::BitXor
                | ArithOp::Shl
                | ArithOp::Shr
                | ArithOp::And
                | ArithOp::Or
                | ArithOp::WrapAdd
                | ArithOp::WrapSub
                | ArithOp::WrapMul
                | ArithOp::WrapShl,
                _,
                _,
            ) => {}
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                if matches!(clamp(cond, then, otherwise), Some(Clamp::Min)) {
                    self.collect_strict_uppers(then, depth + 1, via_alias, out);
                    self.collect_strict_uppers(otherwise, depth + 1, via_alias, out);
                }
            }
            Expr::Const(_)
            | Expr::ScalarOf(_)
            | Expr::FieldOf { .. }
            | Expr::Unary(_, _)
            | Expr::Fma(_, _, _)
            | Expr::Compare(_, _, _)
            | Expr::Math { .. }
            | Expr::Load { .. }
            | Expr::PackedLoad { .. }
            | Expr::IntDot { .. }
            | Expr::Bitcast { .. }
            | Expr::FloatFromBits { .. }
            | Expr::FloatToBits { .. }
            | Expr::Extract { .. }
            | Expr::Dot { .. }
            | Expr::MulHi(_, _)
            | Expr::Word { .. }
            | Expr::Overflows { .. }
            | Expr::Decimal { .. }
            | Expr::SubgroupBroadcast { .. }
            | Expr::WorkgroupBroadcast { .. }
            | Expr::SubgroupShuffle { .. }
            | Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. }
            | Expr::RangeOf(_)
            | Expr::Pack { .. }
            | Expr::SlabOriginOf(_) => {}
        }
    }

    fn collect_var_strict_uppers(&mut self, var: VarId, depth: usize, out: &mut Vec<Expr>) {
        if let Some(ubs) = self.flow.pinned_strict_uppers(var).map(ToOwned::to_owned) {
            for (u, incl) in ubs {
                if !incl {
                    push_unique_expr(out, u);
                }
            }
        }
        if let Some(value) = self.single_immutable_let(var).cloned() {
            self.collect_strict_uppers(&value, depth + 1, true, out);
        }
    }

    fn collect_convert_strict_uppers(
        &mut self,
        value: &Expr,
        to: ScalarType,
        depth: usize,
        via_alias: bool,
        out: &mut Vec<Expr>,
    ) {
        if !self.admissible_under_alias(value, via_alias) {
            return;
        }
        let Some((lo, hi)) = integer_range(to) else {
            return;
        };
        if self.proven_in(value, lo, hi) {
            self.collect_strict_uppers(value, depth + 1, via_alias, out);
        }
    }

    fn collect_div_strict_uppers(
        &mut self,
        a: &Expr,
        b: &Expr,
        depth: usize,
        via_alias: bool,
        out: &mut Vec<Expr>,
    ) {
        if !self.admissible_under_alias(a, via_alias)
            || !self.admissible_under_alias(b, via_alias)
            || !(static_value_range(a).is_some_and(|(lo, _)| lo >= 0)
                || self.range(a).0.is_some_and(|lo| lo >= 0))
            || !(static_value_range(b).is_some_and(|(lo, _)| lo >= 1)
                || self.range(b).0.is_some_and(|lo| lo >= 1))
        {
            return;
        }
        let mut a_uppers = Vec::new();
        self.collect_strict_uppers(a, depth + 1, via_alias, &mut a_uppers);
        for upper in a_uppers {
            for (m, factor) in self.factor_pairs_for(&upper) {
                if self.value_preserving_expr_equivalent(&factor, b) {
                    push_unique_expr(out, m);
                }
            }
        }
    }

    fn collect_rem_strict_uppers(
        &mut self,
        a: &Expr,
        b: &Expr,
        via_alias: bool,
        out: &mut Vec<Expr>,
    ) {
        if self.admissible_under_alias(a, via_alias)
            && self.admissible_under_alias(b, via_alias)
            && (static_value_range(a).is_some_and(|(lo, _)| lo >= 0)
                || self.range(a).0.is_some_and(|lo| lo >= 0))
            && (static_value_range(b).is_some_and(|(lo, _)| lo >= 1)
                || self.range(b).0.is_some_and(|lo| lo >= 1))
        {
            push_unique_expr(out, b.clone());
        }
    }

    fn collect_sub_strict_uppers(
        &mut self,
        base: &Expr,
        rhs: &Expr,
        depth: usize,
        via_alias: bool,
        out: &mut Vec<Expr>,
    ) {
        if !self.admissible_under_alias(base, via_alias)
            || !self.admissible_under_alias(rhs, via_alias)
            || !self.range(rhs).0.is_some_and(|lo| lo >= 1)
        {
            return;
        }
        push_unique_expr(out, base.clone());
        self.collect_strict_uppers(base, depth + 1, via_alias, out);
    }

    /// A product keeps a strict upper when the other factor is at least one:
    /// `lhs < u` gives `lhs * rhs < u * rhs` for `rhs >= 1`, and symmetrically
    /// for `lhs >= 1`. Products of disjoint extents then bound a rank-3 offset's
    /// leading product without admitting a wide carrier.
    fn collect_mul_strict_uppers(
        &mut self,
        lhs: &Expr,
        rhs: &Expr,
        depth: usize,
        via_alias: bool,
        out: &mut Vec<Expr>,
    ) {
        if !self.admissible_under_alias(lhs, via_alias)
            || !self.admissible_under_alias(rhs, via_alias)
        {
            return;
        }
        if self.range(rhs).0.is_some_and(|low| low >= 1) {
            let mut uppers = Vec::new();
            self.collect_strict_uppers(lhs, depth + 1, via_alias, &mut uppers);
            for upper in uppers {
                push_unique_expr(out, Expr::arith(ArithOp::Mul, upper, rhs.clone()));
            }
        }
        if self.range(lhs).0.is_some_and(|low| low >= 1) {
            let mut uppers = Vec::new();
            self.collect_strict_uppers(rhs, depth + 1, via_alias, &mut uppers);
            for upper in uppers {
                push_unique_expr(out, Expr::arith(ArithOp::Mul, lhs.clone(), upper));
            }
        }
    }

    fn collect_add_strict_uppers(
        &mut self,
        lhs: &Expr,
        rhs: &Expr,
        depth: usize,
        via_alias: bool,
        out: &mut Vec<Expr>,
    ) {
        let Some((base, min_slack)) = positive_add_shift(lhs, rhs) else {
            return;
        };
        let mut uppers = Vec::new();
        self.collect_uppers_with_slack(base, min_slack, depth + 1, via_alias, &mut uppers);
        for upper in uppers {
            push_unique_expr(out, upper);
        }
    }

    /// Collect expressions `u` such that `expr <= u - min_slack`, so `expr + (min_slack - 1) < u`.
    fn collect_uppers_with_slack(
        &mut self,
        expr: &Expr,
        min_slack: i128,
        depth: usize,
        via_alias: bool,
        out: &mut Vec<Expr>,
    ) {
        if depth >= 10 || self.range_work >= 1024 {
            return;
        }
        match expr {
            Expr::Var(var) => {
                if let Some(value) = self.single_immutable_let(*var).cloned() {
                    self.collect_uppers_with_slack(&value, min_slack, depth + 1, true, out);
                }
            }
            Expr::Convert {
                value,
                to,
                policy: StorePolicy::Plain,
                ..
            } => {
                if self.admissible_under_alias(value, via_alias)
                    && let Some((lo, hi)) = integer_range(*to)
                    && self.proven_in(value, lo, hi)
                {
                    self.collect_uppers_with_slack(value, min_slack, depth + 1, via_alias, out);
                }
            }
            Expr::Convert { .. } => {}
            Expr::Arith(ArithOp::Sub, base, rhs) => {
                if self.admissible_under_alias(base, via_alias)
                    && self.admissible_under_alias(rhs, via_alias)
                    && self.range(rhs).0.is_some_and(|lo| lo >= min_slack)
                {
                    push_unique_expr(out, base.as_ref().clone());
                }
            }
            Expr::Arith(
                ArithOp::Add
                | ArithOp::Mul
                | ArithOp::Div
                | ArithOp::Rem
                | ArithOp::BitAnd
                | ArithOp::BitOr
                | ArithOp::BitXor
                | ArithOp::Shl
                | ArithOp::Shr
                | ArithOp::And
                | ArithOp::Or
                | ArithOp::WrapAdd
                | ArithOp::WrapSub
                | ArithOp::WrapMul
                | ArithOp::WrapShl,
                _,
                _,
            ) => {}
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                if matches!(clamp(cond, then, otherwise), Some(Clamp::Min)) {
                    self.collect_uppers_with_slack(then, min_slack, depth + 1, via_alias, out);
                    self.collect_uppers_with_slack(otherwise, min_slack, depth + 1, via_alias, out);
                }
            }
            Expr::Const(_)
            | Expr::ScalarOf(_)
            | Expr::FieldOf { .. }
            | Expr::Unary(_, _)
            | Expr::Fma(_, _, _)
            | Expr::Compare(_, _, _)
            | Expr::Math { .. }
            | Expr::Load { .. }
            | Expr::PackedLoad { .. }
            | Expr::IntDot { .. }
            | Expr::Bitcast { .. }
            | Expr::FloatFromBits { .. }
            | Expr::FloatToBits { .. }
            | Expr::Extract { .. }
            | Expr::Dot { .. }
            | Expr::MulHi(_, _)
            | Expr::Word { .. }
            | Expr::Overflows { .. }
            | Expr::Decimal { .. }
            | Expr::SubgroupBroadcast { .. }
            | Expr::WorkgroupBroadcast { .. }
            | Expr::SubgroupShuffle { .. }
            | Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. }
            | Expr::RangeOf(_)
            | Expr::Pack { .. }
            | Expr::SlabOriginOf(_) => {}
        }
    }

    fn single_immutable_let(&self, var: VarId) -> Option<&Expr> {
        if let Some(value) = self.flow.live_let_expr(var) {
            return Some(value);
        }
        self.defs.single_stable_value(var)
    }

    fn peel_expr_refs<'a>(&'a self, mut expr: &'a Expr) -> ([&'a Expr; 7], usize) {
        let mut results = [expr; 7];
        let mut len = 1;
        for _ in 0..6 {
            let Some(inner) = self.peel_one_expr_ref(expr) else {
                break;
            };
            if results[..len].contains(&inner) {
                break;
            }
            results[len] = inner;
            len += 1;
            expr = inner;
        }
        (results, len)
    }

    fn peel_one_expr_ref<'a>(&'a self, expr: &'a Expr) -> Option<&'a Expr> {
        match expr {
            Expr::Var(var) => self.single_immutable_let(*var),
            Expr::Convert {
                value,
                policy: StorePolicy::Plain,
                to,
                ..
            } if integer_range(*to).is_some() => Some(value.as_ref()),
            Expr::Convert { .. }
            | Expr::Const(_)
            | Expr::ScalarOf(_)
            | Expr::FieldOf { .. }
            | Expr::Unary(_, _)
            | Expr::Arith(_, _, _)
            | Expr::Fma(_, _, _)
            | Expr::Compare(_, _, _)
            | Expr::Select { .. }
            | Expr::Math { .. }
            | Expr::Load { .. }
            | Expr::PackedLoad { .. }
            | Expr::IntDot { .. }
            | Expr::Bitcast { .. }
            | Expr::FloatFromBits { .. }
            | Expr::FloatToBits { .. }
            | Expr::Extract { .. }
            | Expr::Dot { .. }
            | Expr::MulHi(_, _)
            | Expr::Word { .. }
            | Expr::Overflows { .. }
            | Expr::Decimal { .. }
            | Expr::SubgroupBroadcast { .. }
            | Expr::WorkgroupBroadcast { .. }
            | Expr::SubgroupShuffle { .. }
            | Expr::Pack { .. }
            | Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. }
            | Expr::RangeOf(_)
            | Expr::SlabOriginOf(_) => None,
        }
    }

    fn all_equalities(&self) -> impl Iterator<Item = &(Expr, Expr)> {
        self.assumptions
            .equalities
            .iter()
            .chain(self.flow.scoped.equalities.iter())
    }

    fn has_equalities(&self) -> bool {
        !self.assumptions.equalities.is_empty() || !self.flow.scoped.equalities.is_empty()
    }

    fn expand_ref_equality_step<'a>(
        &'a self,
        frontier: &[&'a Expr],
        seen: &mut Vec<&'a Expr>,
        targets: Option<&[&'a Expr]>,
    ) -> (Vec<&'a Expr>, bool) {
        let mut next = Vec::new();
        for cur in frontier {
            for candidate in self.equality_peers_ref(cur) {
                let (exp_buf, exp_len) = self.peel_expr_refs(candidate);
                for expanded in &exp_buf[..exp_len] {
                    if targets.is_some_and(|b_forms| b_forms.contains(expanded)) {
                        return (next, true);
                    }
                    if !seen.contains(expanded) {
                        seen.push(*expanded);
                        next.push(*expanded);
                    }
                }
            }
        }
        (next, false)
    }

    fn equality_peers_ref<'a>(&'a self, cur: &Expr) -> Vec<&'a Expr> {
        let mut peers = Vec::new();
        for (l, r) in self.all_equalities() {
            if l == cur {
                peers.push(r);
            }
            if r == cur {
                peers.push(l);
            }
        }
        peers
    }

    fn expr_equivalent(&self, a: &Expr, b: &Expr) -> bool {
        if a == b {
            return true;
        }
        let (a_buf, a_len) = self.peel_expr_refs(a);
        let (b_buf, b_len) = self.peel_expr_refs(b);
        let a_forms = &a_buf[..a_len];
        let b_forms = &b_buf[..b_len];
        if a_forms.iter().any(|af| b_forms.contains(af)) {
            return true;
        }
        if !self.has_equalities() {
            return false;
        }
        let mut frontier: Vec<&Expr> = a_forms.to_vec();
        let mut seen: Vec<&Expr> = frontier.clone();
        for _ in 0..4 {
            let (next, matched) =
                self.expand_ref_equality_step(&frontier, &mut seen, Some(b_forms));
            if matched {
                return true;
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        false
    }

    fn peel_value_preserving_exprs(&mut self, expr: &Expr) -> Vec<Expr> {
        let mut results = vec![expr.clone()];
        let mut cur = expr.clone();
        for _ in 0..6 {
            let Some(inner) = self.peel_one_value_preserving(&cur) else {
                break;
            };
            if results.contains(&inner) {
                break;
            }
            results.push(inner.clone());
            cur = inner;
        }
        results
    }

    fn peel_one_value_preserving(&mut self, cur: &Expr) -> Option<Expr> {
        match cur {
            Expr::Var(var) => self
                .single_immutable_let(*var)
                .filter(|value| expr_is_immutable(self, value, &mut BTreeSet::new()))
                .cloned(),
            Expr::Convert {
                value,
                policy: StorePolicy::Plain,
                to,
                ..
            } => {
                let (lo, hi) = integer_range(*to)?;
                self.proven_in(value, lo, hi)
                    .then(|| value.as_ref().clone())
            }
            Expr::Convert { .. }
            | Expr::Const(_)
            | Expr::ScalarOf(_)
            | Expr::FieldOf { .. }
            | Expr::Unary(_, _)
            | Expr::Arith(_, _, _)
            | Expr::Fma(_, _, _)
            | Expr::Compare(_, _, _)
            | Expr::Select { .. }
            | Expr::Math { .. }
            | Expr::Load { .. }
            | Expr::PackedLoad { .. }
            | Expr::IntDot { .. }
            | Expr::Bitcast { .. }
            | Expr::FloatFromBits { .. }
            | Expr::FloatToBits { .. }
            | Expr::Extract { .. }
            | Expr::Dot { .. }
            | Expr::MulHi(_, _)
            | Expr::Word { .. }
            | Expr::Overflows { .. }
            | Expr::Decimal { .. }
            | Expr::SubgroupBroadcast { .. }
            | Expr::WorkgroupBroadcast { .. }
            | Expr::SubgroupShuffle { .. }
            | Expr::Pack { .. }
            | Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. }
            | Expr::RangeOf(_)
            | Expr::SlabOriginOf(_) => None,
        }
    }

    /// Like [`Self::expr_equivalent`], but only peels plain integer conversions
    /// whose operand is proven to fit the conversion's destination type.
    fn value_preserving_expr_equivalent(&mut self, a: &Expr, b: &Expr) -> bool {
        if a == b {
            return true;
        }
        if !self.expr_equivalent(a, b) || self.convert_check_depth >= 4 {
            return false;
        }
        self.convert_check_depth += 1;
        let result = self.value_preserving_expr_equivalent_inner(a, b);
        self.convert_check_depth -= 1;
        result
    }

    fn value_preserving_expr_equivalent_inner(&mut self, a: &Expr, b: &Expr) -> bool {
        let a_forms = self.peel_value_preserving_exprs(a);
        let b_forms = self.peel_value_preserving_exprs(b);
        if a_forms.iter().any(|af| b_forms.contains(af)) {
            return true;
        }
        if !self.has_equalities() {
            return false;
        }
        let equalities: Vec<(Expr, Expr)> = self.all_equalities().cloned().collect();
        let mut frontier = a_forms;
        let mut seen = frontier.clone();
        for _ in 0..4 {
            let (next, matched) =
                self.expand_value_preserving_step(&frontier, &equalities, &b_forms, &mut seen);
            if matched {
                return true;
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        false
    }

    fn expand_value_preserving_step(
        &mut self,
        frontier: &[Expr],
        equalities: &[(Expr, Expr)],
        b_forms: &[Expr],
        seen: &mut Vec<Expr>,
    ) -> (Vec<Expr>, bool) {
        let mut next = Vec::new();
        for cur in frontier {
            for candidate in owned_equality_peers(equalities, cur) {
                for expanded in self.peel_value_preserving_exprs(candidate) {
                    if b_forms.contains(&expanded) {
                        return (next, true);
                    }
                    if !seen.contains(&expanded) {
                        seen.push(expanded.clone());
                        next.push(expanded);
                    }
                }
            }
        }
        (next, false)
    }

    fn equivalent_forms(&self, expr: &Expr) -> Vec<Expr> {
        let (buf, len) = self.peel_expr_refs(expr);
        let mut seen: Vec<&Expr> = buf[..len].to_vec();
        if self.has_equalities() {
            let mut frontier = seen.clone();
            for _ in 0..4 {
                let (next, _) = self.expand_ref_equality_step(&frontier, &mut seen, None);
                if next.is_empty() {
                    break;
                }
                frontier = next;
            }
        }
        seen.into_iter().cloned().collect()
    }

    fn factor_pairs_for(&self, expr: &Expr) -> Vec<(Expr, Expr)> {
        let mut pairs = Vec::new();
        for form in self.equivalent_forms(expr) {
            let Expr::Arith(ArithOp::Mul, x, y) = form else {
                continue;
            };
            pairs.push((x.as_ref().clone(), y.as_ref().clone()));
            pairs.push((y.as_ref().clone(), x.as_ref().clone()));
            for (x_sub_m, x_sub_f) in self.direct_mul_factors(x.as_ref()) {
                pairs.push((
                    Expr::Arith(
                        ArithOp::Mul,
                        Box::new(x_sub_m),
                        Box::new(y.as_ref().clone()),
                    ),
                    x_sub_f,
                ));
            }
            for (y_sub_m, y_sub_f) in self.direct_mul_factors(y.as_ref()) {
                pairs.push((
                    Expr::Arith(
                        ArithOp::Mul,
                        Box::new(x.as_ref().clone()),
                        Box::new(y_sub_m),
                    ),
                    y_sub_f,
                ));
            }
        }
        pairs
    }

    fn direct_mul_factors(&self, expr: &Expr) -> Vec<(Expr, Expr)> {
        let mut pairs = Vec::new();
        let (buf, len) = self.peel_expr_refs(expr);
        for form in &buf[..len] {
            if let Expr::Arith(ArithOp::Mul, x, y) = form {
                pairs.push((x.as_ref().clone(), y.as_ref().clone()));
                pairs.push((y.as_ref().clone(), x.as_ref().clone()));
            }
        }
        pairs
    }

    fn product_equivalent(&self, a: &Expr, b: &Expr, target: &Expr) -> bool {
        self.factor_pairs_for(target).iter().any(|(m, f)| {
            (self.expr_equivalent(m, a) && self.expr_equivalent(f, b))
                || (self.expr_equivalent(m, b) && self.expr_equivalent(f, a))
        })
    }

    fn decompose_linear_index(&self, expr: &Expr) -> Option<(Expr, Expr, Expr)> {
        let (buf, len) = self.peel_expr_refs(expr);
        for form in &buf[..len] {
            if let Expr::Arith(ArithOp::Add, lhs, rhs) = form
                && let Some(decomposed) = self.decompose_add_linear(lhs, rhs)
            {
                return Some(decomposed);
            }
            if let Expr::Arith(ArithOp::Mul, q, step) = form {
                return Some((
                    q.as_ref().clone(),
                    step.as_ref().clone(),
                    Expr::Const(Constant::Int {
                        value: 0,
                        ty: ScalarType::I64,
                    }),
                ));
            }
        }
        None
    }

    fn decompose_add_linear(&self, lhs: &Expr, rhs: &Expr) -> Option<(Expr, Expr, Expr)> {
        for (mul_side, rem_side) in [(lhs, rhs), (rhs, lhs)] {
            let (mbuf, mlen) = self.peel_expr_refs(mul_side);
            for mform in &mbuf[..mlen] {
                if let Expr::Arith(ArithOp::Mul, q, step) = mform {
                    return Some((q.as_ref().clone(), step.as_ref().clone(), rem_side.clone()));
                }
            }
        }
        None
    }
}

/// Result of classifying a boolean branch condition one step.
enum BoolCondStep<'a> {
    Var(VarId),
    Not(&'a Expr),
    Both(&'a Expr, &'a Expr),
    Compare(CompareOp, &'a Expr, &'a Expr),
    Other,
}

fn classify_bool_cond(cond: &Expr, branch: bool) -> BoolCondStep<'_> {
    match cond {
        Expr::Var(var) => BoolCondStep::Var(*var),
        Expr::Unary(UnaryOp::Not, inner) => BoolCondStep::Not(inner),
        Expr::Arith(ArithOp::And, a, b) if branch => BoolCondStep::Both(a, b),
        Expr::Arith(ArithOp::Or, a, b) if !branch => BoolCondStep::Both(a, b),
        Expr::Compare(op, left, right) => BoolCondStep::Compare(*op, left, right),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => match (then.as_ref(), otherwise.as_ref()) {
            (Expr::Const(Constant::Bool(true)), Expr::Const(Constant::Bool(false))) => {
                classify_bool_cond(cond, branch)
            }
            (Expr::Const(Constant::Bool(false)), Expr::Const(Constant::Bool(true))) => {
                BoolCondStep::Not(cond)
            }
            (t, Expr::Const(Constant::Bool(false))) if branch => BoolCondStep::Both(cond, t),
            (Expr::Const(Constant::Bool(true)), e) if !branch => BoolCondStep::Both(cond, e),
            _ => BoolCondStep::Other,
        },
        Expr::Unary(UnaryOp::Neg | UnaryOp::BitNot, _)
        | Expr::Arith(_, _, _)
        | Expr::Const(_)
        | Expr::ScalarOf(_)
        | Expr::FieldOf { .. }
        | Expr::Fma(_, _, _)
        | Expr::Convert { .. }
        | Expr::Math { .. }
        | Expr::Load { .. }
        | Expr::PackedLoad { .. }
        | Expr::IntDot { .. }
        | Expr::Bitcast { .. }
        | Expr::FloatFromBits { .. }
        | Expr::FloatToBits { .. }
        | Expr::Extract { .. }
        | Expr::Dot { .. }
        | Expr::MulHi(_, _)
        | Expr::Word { .. }
        | Expr::Overflows { .. }
        | Expr::Decimal { .. }
        | Expr::SubgroupBroadcast { .. }
        | Expr::WorkgroupBroadcast { .. }
        | Expr::SubgroupShuffle { .. }
        | Expr::Pack { .. }
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::ExtentOf { .. }
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_) => BoolCondStep::Other,
    }
}

const fn negate_compare(op: CompareOp) -> CompareOp {
    match op {
        CompareOp::Lt => CompareOp::Ge,
        CompareOp::Le => CompareOp::Gt,
        CompareOp::Gt => CompareOp::Le,
        CompareOp::Ge => CompareOp::Lt,
        CompareOp::Eq => CompareOp::Ne,
        CompareOp::Ne => CompareOp::Eq,
    }
}

pub(crate) const fn effective_compare(op: CompareOp, branch: bool) -> CompareOp {
    if branch { op } else { negate_compare(op) }
}

/// Bounds and ordering implied by a single comparison `left <effective> right`.
struct CompareImplications<'a> {
    left_bound: Option<Interval>,
    right_bound: Option<Interval>,
    symbolic: Option<(&'a Expr, &'a Expr, bool)>,
    is_equality: bool,
}

fn compare_implications<'a>(
    effective: CompareOp,
    left: &'a Expr,
    right: &'a Expr,
    left_range: Interval,
    right_range: Interval,
) -> CompareImplications<'a> {
    match effective {
        CompareOp::Lt => CompareImplications {
            left_bound: right_range
                .1
                .and_then(|v| v.checked_sub(1))
                .map(|hi| (None, Some(hi))),
            right_bound: left_range
                .0
                .and_then(|v| v.checked_add(1))
                .map(|lo| (Some(lo), None)),
            symbolic: Some((left, right, false)),
            is_equality: false,
        },
        CompareOp::Le => CompareImplications {
            left_bound: right_range.1.map(|hi| (None, Some(hi))),
            right_bound: left_range.0.map(|lo| (Some(lo), None)),
            symbolic: Some((left, right, true)),
            is_equality: false,
        },
        CompareOp::Gt => CompareImplications {
            left_bound: right_range
                .0
                .and_then(|v| v.checked_add(1))
                .map(|lo| (Some(lo), None)),
            right_bound: left_range
                .1
                .and_then(|v| v.checked_sub(1))
                .map(|hi| (None, Some(hi))),
            symbolic: Some((right, left, false)),
            is_equality: false,
        },
        CompareOp::Ge => CompareImplications {
            left_bound: right_range.0.map(|lo| (Some(lo), None)),
            right_bound: left_range.1.map(|hi| (None, Some(hi))),
            symbolic: Some((right, left, true)),
            is_equality: false,
        },
        CompareOp::Eq => CompareImplications {
            left_bound: (right_range != UNBOUNDED).then_some(right_range),
            right_bound: (left_range != UNBOUNDED).then_some(left_range),
            symbolic: None,
            is_equality: true,
        },
        CompareOp::Ne => CompareImplications {
            left_bound: None,
            right_bound: None,
            symbolic: None,
            is_equality: false,
        },
    }
}

fn owned_equality_peers<'a>(
    equalities: &'a [(Expr, Expr)],
    cur: &'a Expr,
) -> impl Iterator<Item = &'a Expr> {
    equalities.iter().flat_map(move |(l, r)| {
        [(l == cur).then_some(r), (r == cur).then_some(l)]
            .into_iter()
            .flatten()
    })
}

fn push_unique_expr(out: &mut Vec<Expr>, expr: Expr) {
    if !out.contains(&expr) {
        out.push(expr);
    }
}

fn positive_add_shift<'a>(lhs: &'a Expr, rhs: &'a Expr) -> Option<(&'a Expr, i128)> {
    if let Expr::Const(Constant::Int { value, .. }) = rhs
        && *value > 0
    {
        return value.checked_add(1).map(|slack| (lhs, slack));
    }
    if let Expr::Const(Constant::Int { value, .. }) = lhs
        && *value > 0
    {
        return value.checked_add(1).map(|slack| (rhs, slack));
    }
    None
}

fn non_negative_bitor_xor(a: Interval, b: Interval) -> Interval {
    // Neither operation sets a bit above the highest bit of its operands.
    // An open upper bound still preserves the non-negative lower bound.
    if a.0.is_some_and(|low| low >= 0) && b.0.is_some_and(|low| low >= 0) {
        let top = a.1.zip(b.1).map(|(a, b)| {
            let max = a.max(b) as u128;
            if max == 0 {
                0
            } else {
                (u128::MAX >> max.leading_zeros()) as i128
            }
        });
        (Some(0), top)
    } else {
        UNBOUNDED
    }
}

/// The greatest value a packed load of `width` bytes can read: the bytes are
/// little-endian and unsigned, so the result is a `u8`, `u16` or `u32`.
fn packed_load_max(width: AccessWidth) -> u32 {
    match width {
        AccessWidth::W1 => u32::from(u8::MAX),
        AccessWidth::W2 => u32::from(u16::MAX),
        AccessWidth::W4 => u32::MAX,
    }
}

fn non_negative_bitand(a: Interval, b: Interval) -> Interval {
    // Two non-negative operands: the result keeps only the bits
    // both set, so it is at most either operand, and never negative.
    if a.0.is_some_and(|low| low >= 0) && b.0.is_some_and(|low| low >= 0) {
        let top = match (a.1, b.1) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (top, None) | (None, top) => top,
        };
        (Some(0), top)
    } else {
        UNBOUNDED
    }
}

fn join_interval(acc: &mut Option<Interval>, next: Interval) {
    *acc = Some(match *acc {
        None => next,
        Some(old) => (
            old.0.zip(next.0).map(|(a, b)| a.min(b)),
            old.1.zip(next.1).map(|(a, b)| a.max(b)),
        ),
    });
}

pub(crate) fn intersect_interval(a: Interval, b: Interval) -> Interval {
    let low = match (a.0, b.0) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, None) | (None, x) => x,
    };
    let high = match (a.1, b.1) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, None) | (None, x) => x,
    };
    (low, high)
}

fn min_opt_u128(a: Option<u128>, b: Option<u128>) -> Option<u128> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, None) | (None, x) => x,
    }
}

fn is_assumption_target(expr: &Expr) -> bool {
    match expr {
        Expr::ExtentOf { .. }
        | Expr::ScalarOf(_)
        | Expr::FieldOf { .. }
        | Expr::GroupId(_)
        | Expr::ThreadId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_) => true,
        Expr::Convert { value, .. } => is_assumption_target(value),
        Expr::Const(_)
        | Expr::Var(_)
        | Expr::Unary(_, _)
        | Expr::Arith(_, _, _)
        | Expr::Fma(_, _, _)
        | Expr::Compare(_, _, _)
        | Expr::Select { .. }
        | Expr::Math { .. }
        | Expr::Load { .. }
        | Expr::PackedLoad { .. }
        | Expr::IntDot { .. }
        | Expr::Bitcast { .. }
        | Expr::FloatFromBits { .. }
        | Expr::FloatToBits { .. }
        | Expr::Extract { .. }
        | Expr::Dot { .. }
        | Expr::MulHi(_, _)
        | Expr::Word { .. }
        | Expr::Overflows { .. }
        | Expr::Decimal { .. }
        | Expr::SubgroupBroadcast { .. }
        | Expr::WorkgroupBroadcast { .. }
        | Expr::SubgroupShuffle { .. }
        | Expr::Pack { .. } => false,
    }
}

fn collect_vars_in_expr(expr: &Expr, vars: &mut BTreeSet<VarId>) {
    if let Expr::Var(v) = expr {
        vars.insert(*v);
    }
    for child in expr.children() {
        collect_vars_in_expr(child, vars);
    }
}

fn expr_mentions_var(expr: &Expr, target: VarId) -> bool {
    if matches!(expr, Expr::Var(v) if *v == target) {
        return true;
    }
    expr.children()
        .into_iter()
        .any(|child| expr_mentions_var(child, target))
}

/// Exhaustive immutability classification of every KIR expression node.
enum ExprImmutability {
    ReadsMemory,
    Var(VarId),
    PureComposite,
}

const fn classify_expr_immutability(expr: &Expr) -> ExprImmutability {
    match expr {
        Expr::Load { .. } | Expr::PackedLoad { .. } => ExprImmutability::ReadsMemory,
        Expr::Var(var) => ExprImmutability::Var(*var),
        Expr::Const(_)
        | Expr::ScalarOf(_)
        | Expr::FieldOf { .. }
        | Expr::Unary(_, _)
        | Expr::Arith(_, _, _)
        | Expr::Fma(_, _, _)
        | Expr::Compare(_, _, _)
        | Expr::Select { .. }
        | Expr::Convert { .. }
        | Expr::Math { .. }
        | Expr::IntDot { .. }
        | Expr::Bitcast { .. }
        | Expr::FloatFromBits { .. }
        | Expr::FloatToBits { .. }
        | Expr::Extract { .. }
        | Expr::Pack { .. }
        | Expr::Dot { .. }
        | Expr::MulHi(_, _)
        | Expr::Word { .. }
        | Expr::Overflows { .. }
        | Expr::Decimal { .. }
        | Expr::SubgroupBroadcast { .. }
        | Expr::WorkgroupBroadcast { .. }
        | Expr::SubgroupShuffle { .. }
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::ExtentOf { .. }
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_) => ExprImmutability::PureComposite,
    }
}

fn is_immutable_expr(expr: &Expr, defs: &Defs) -> bool {
    match classify_expr_immutability(expr) {
        ExprImmutability::ReadsMemory => false,
        ExprImmutability::Var(var) => defs.var(var).is_some_and(VarDef::is_immutable_var),
        ExprImmutability::PureComposite => expr
            .children()
            .into_iter()
            .all(|child| is_immutable_expr(child, defs)),
    }
}

/// The mask a bit-and operand states: a non-negative integer constant, bare
/// or under an integer conversion (`15 ∷ u8` lowers to a convert of a
/// constant). A negative constant, one past `i64`, or a float states no
/// mask.
fn const_mask(expr: &Expr) -> Option<i128> {
    let constant = match expr {
        Expr::Const(constant) => constant,
        Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain,
            ..
        } if integer_range(*to).is_some() => {
            let Expr::Const(constant) = value.as_ref() else {
                return None;
            };
            constant
        }
        Expr::Convert { .. }
        | Expr::Var(_)
        | Expr::ScalarOf(_)
        | Expr::FieldOf { .. }
        | Expr::Unary(_, _)
        | Expr::Arith(_, _, _)
        | Expr::Fma(_, _, _)
        | Expr::Compare(_, _, _)
        | Expr::Select { .. }
        | Expr::Math { .. }
        | Expr::Load { .. }
        | Expr::PackedLoad { .. }
        | Expr::IntDot { .. }
        | Expr::Bitcast { .. }
        | Expr::FloatFromBits { .. }
        | Expr::FloatToBits { .. }
        | Expr::Extract { .. }
        | Expr::Dot { .. }
        | Expr::MulHi(_, _)
        | Expr::Word { .. }
        | Expr::Overflows { .. }
        | Expr::Decimal { .. }
        | Expr::SubgroupBroadcast { .. }
        | Expr::WorkgroupBroadcast { .. }
        | Expr::SubgroupShuffle { .. }
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::ExtentOf { .. }
        | Expr::RangeOf(_)
        | Expr::Pack { .. }
        | Expr::SlabOriginOf(_) => return None,
    };
    match constant {
        Constant::Int { value, .. } if (0..=i64::MAX as i128).contains(value) => Some(*value),
        Constant::Int { .. } | Constant::Bool(_) | Constant::Float { .. } => None,
    }
}

fn quotient_product(facts: &mut Facts, product: &Expr, divisor: &Expr) -> Option<(Expr, Expr)> {
    quotient_product_inner(
        facts,
        product,
        divisor,
        false,
        &mut BTreeSet::new(),
        &mut 256,
    )
}

fn quotient_product_inner(
    facts: &mut Facts,
    product: &Expr,
    divisor: &Expr,
    via_alias: bool,
    resolving: &mut BTreeSet<VarId>,
    budget: &mut usize,
) -> Option<(Expr, Expr)> {
    *budget = budget.checked_sub(1)?;
    match product {
        Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain,
            ..
        } => {
            if !facts.admissible_under_alias(value, via_alias) {
                return None;
            }
            let (lo, hi) = integer_range(*to)?;
            if !facts.proven_in(value, lo, hi) {
                return None;
            }
            quotient_product_inner(facts, value, divisor, via_alias, resolving, budget)
        }
        Expr::Arith(ArithOp::Div, numerator, denominator) => {
            if !facts.value_preserving_expr_equivalent(denominator, divisor)
                || !expr_is_immutable(facts, denominator, &mut BTreeSet::new())
                || !facts.admissible_under_alias(numerator, via_alias)
            {
                return None;
            }
            Some((numerator.as_ref().clone(), denominator.as_ref().clone()))
        }
        // For non-negative `k`, `max(k, n / d) - k` stays in `[0, n / d]`,
        // so `(max(k, n / d) - k) * d <= (n / d) * d <= n`.
        Expr::Arith(ArithOp::Sub, lhs, rhs) => {
            quotient_clamped_sub(facts, lhs, rhs, divisor, via_alias, resolving, budget)
        }
        Expr::Var(var) => {
            if !resolving.insert(*var) {
                return None;
            }
            // Only a single, unmodified definition preserves the quotient relation.
            let next = facts.defs.single_unguarded_let(*var).cloned();
            let result = next.as_ref().and_then(|value| {
                quotient_product_inner(facts, value, divisor, true, resolving, budget)
            });
            resolving.remove(var);
            result
        }
        Expr::Convert { .. }
        | Expr::Arith(
            ArithOp::Add
            | ArithOp::Mul
            | ArithOp::Rem
            | ArithOp::BitAnd
            | ArithOp::BitOr
            | ArithOp::BitXor
            | ArithOp::Shl
            | ArithOp::Shr
            | ArithOp::And
            | ArithOp::Or
            | ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul
            | ArithOp::WrapShl,
            _,
            _,
        )
        | Expr::Const(_)
        | Expr::ScalarOf(_)
        | Expr::FieldOf { .. }
        | Expr::Unary(_, _)
        | Expr::Fma(_, _, _)
        | Expr::Compare(_, _, _)
        | Expr::Select { .. }
        | Expr::Math { .. }
        | Expr::Load { .. }
        | Expr::PackedLoad { .. }
        | Expr::IntDot { .. }
        | Expr::Bitcast { .. }
        | Expr::FloatFromBits { .. }
        | Expr::FloatToBits { .. }
        | Expr::Extract { .. }
        | Expr::Dot { .. }
        | Expr::MulHi(_, _)
        | Expr::Word { .. }
        | Expr::Overflows { .. }
        | Expr::Decimal { .. }
        | Expr::SubgroupBroadcast { .. }
        | Expr::WorkgroupBroadcast { .. }
        | Expr::SubgroupShuffle { .. }
        | Expr::Pack { .. }
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::ExtentOf { .. }
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_) => None,
    }
}

fn quotient_clamped_sub(
    facts: &mut Facts,
    lhs: &Expr,
    rhs: &Expr,
    divisor: &Expr,
    via_alias: bool,
    resolving: &mut BTreeSet<VarId>,
    budget: &mut usize,
) -> Option<(Expr, Expr)> {
    if !matches!(rhs, Expr::Const(Constant::Int { value, .. }) if *value >= 0) {
        return None;
    }
    let Expr::Select {
        cond,
        then,
        otherwise,
    } = lhs
    else {
        return None;
    };
    if !matches!(clamp(cond, then, otherwise), Some(Clamp::Max)) {
        return None;
    }
    if facts.value_preserving_expr_equivalent(then, rhs) {
        quotient_product_inner(facts, otherwise, divisor, via_alias, resolving, budget)
    } else if facts.value_preserving_expr_equivalent(otherwise, rhs) {
        quotient_product_inner(facts, then, divisor, via_alias, resolving, budget)
    } else {
        None
    }
}

/// Whether `expr` depends only on immutable values (constants, launch/param
/// inputs, extents, and single-definition immutable `let` bindings — never on
/// mutable variables or memory loads whose value could change after a `let`).
fn expr_is_immutable(facts: &Facts, expr: &Expr, visiting: &mut BTreeSet<VarId>) -> bool {
    expr_is_immutable_inner(facts, expr, visiting, &mut BTreeMap::new(), &mut 256)
}

// Memoize shared aliases; the budget also bounds deeply nested expressions.
// Exhaustion conservatively declines the deduction, like a mutable input.
fn expr_is_immutable_inner(
    facts: &Facts,
    expr: &Expr,
    visiting: &mut BTreeSet<VarId>,
    memo: &mut BTreeMap<VarId, bool>,
    budget: &mut usize,
) -> bool {
    let Some(remaining) = budget.checked_sub(1) else {
        return false;
    };
    *budget = remaining;
    match classify_expr_immutability(expr) {
        ExprImmutability::ReadsMemory => false,
        ExprImmutability::Var(var) => {
            if let Some(result) = memo.get(&var) {
                return *result;
            }
            let Some(value) = facts.defs.single_unguarded_let(var) else {
                return false;
            };
            if !visiting.insert(var) {
                return false;
            }
            let ok = expr_is_immutable_inner(facts, value, visiting, memo, budget);
            visiting.remove(&var);
            memo.insert(var, ok);
            ok
        }
        ExprImmutability::PureComposite => expr
            .children()
            .into_iter()
            .all(|child| expr_is_immutable_inner(facts, child, visiting, memo, budget)),
    }
}

fn extent_product(facts: &Facts, a: &Expr, b: &Expr) -> bool {
    let Some((buffer, axes)) = extent_factors(facts, a, &mut BTreeSet::new()) else {
        return false;
    };
    let Some((other_buffer, other_axes)) = extent_factors(facts, b, &mut BTreeSet::new()) else {
        return false;
    };
    buffer == other_buffer && axes.is_disjoint(&other_axes)
}

fn extent_factors(
    facts: &Facts,
    expr: &Expr,
    resolving: &mut BTreeSet<VarId>,
) -> Option<(String, BTreeSet<u8>)> {
    extent_factors_inner(facts, expr, resolving, &mut 256)
}

fn extent_factors_inner(
    facts: &Facts,
    expr: &Expr,
    resolving: &mut BTreeSet<VarId>,
    budget: &mut usize,
) -> Option<(String, BTreeSet<u8>)> {
    *budget = budget.checked_sub(1)?;
    match expr {
        Expr::ExtentOf { buffer, axis } => Some((buffer.clone(), BTreeSet::from([*axis]))),
        Expr::Var(var) if resolving.insert(*var) => {
            let factors = facts
                .defs
                .single_non_loop_value(*var)
                .and_then(|value| extent_factors_inner(facts, value, resolving, budget));
            resolving.remove(var);
            factors
        }
        Expr::Var(_) => None,
        Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain,
            ..
        } if integer_range(*to)
            .is_some_and(|(low, high)| low <= 1 && high >= i128::from(INDEX_LIMIT)) =>
        {
            extent_factors_inner(facts, value, resolving, budget)
        }
        Expr::Arith(ArithOp::Mul, left, right) => {
            let (buffer, mut axes) = extent_factors_inner(facts, left, resolving, budget)?;
            let (other_buffer, other_axes) = extent_factors_inner(facts, right, resolving, budget)?;
            if buffer != other_buffer || !axes.is_disjoint(&other_axes) {
                return None;
            }
            axes.extend(other_axes);
            Some((buffer, axes))
        }
        Expr::Convert { .. }
        | Expr::Arith(
            ArithOp::Add
            | ArithOp::Sub
            | ArithOp::Div
            | ArithOp::Rem
            | ArithOp::BitAnd
            | ArithOp::BitOr
            | ArithOp::BitXor
            | ArithOp::Shl
            | ArithOp::Shr
            | ArithOp::And
            | ArithOp::Or
            | ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul
            | ArithOp::WrapShl,
            _,
            _,
        )
        | Expr::Const(_)
        | Expr::ScalarOf(_)
        | Expr::FieldOf { .. }
        | Expr::Unary(_, _)
        | Expr::Fma(_, _, _)
        | Expr::Compare(_, _, _)
        | Expr::Select { .. }
        | Expr::Math { .. }
        | Expr::Load { .. }
        | Expr::PackedLoad { .. }
        | Expr::IntDot { .. }
        | Expr::Bitcast { .. }
        | Expr::FloatFromBits { .. }
        | Expr::FloatToBits { .. }
        | Expr::Extract { .. }
        | Expr::Dot { .. }
        | Expr::MulHi(_, _)
        | Expr::Word { .. }
        | Expr::Overflows { .. }
        | Expr::Decimal { .. }
        | Expr::SubgroupBroadcast { .. }
        | Expr::WorkgroupBroadcast { .. }
        | Expr::SubgroupShuffle { .. }
        | Expr::Pack { .. }
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_) => None,
    }
}

fn multiply(a: Interval, b: Interval) -> Interval {
    let Some(products) =
        a.0.zip(a.1)
            .zip(b.0.zip(b.1))
            .and_then(|((alo, ahi), (blo, bhi))| {
                Some([
                    alo.checked_mul(blo)?,
                    alo.checked_mul(bhi)?,
                    ahi.checked_mul(blo)?,
                    ahi.checked_mul(bhi)?,
                ])
            })
    else {
        return UNBOUNDED;
    };
    (
        products.iter().copied().min(),
        products.iter().copied().max(),
    )
}

fn divide(a: Interval, b: Interval) -> Interval {
    let Some((alo, ahi)) = a.0.zip(a.1) else {
        return UNBOUNDED;
    };
    let Some((blo, bhi)) = b.0.zip(b.1) else {
        return UNBOUNDED;
    };
    let mut parts: Option<Interval> = None;
    // The numerator's non-negative and negative parts, and the divisor's
    // positive and negative parts. A negative divisor is read as a positive
    // one over the negated numerator: `a / b` is `(-a) / (-b)`.
    let numerators = [(alo.max(0), ahi), (alo, ahi.min(-1))];
    let denominators = [(blo.max(1), bhi, false), (blo, bhi.min(-1), true)];
    for (nlo, nhi) in numerators {
        if nlo > nhi {
            continue;
        }
        for (dlo, dhi, negative) in denominators {
            if dlo > dhi {
                continue;
            }
            let Some(part) = divide_signed_part(nlo, nhi, dlo, dhi, negative) else {
                return UNBOUNDED;
            };
            join_interval(&mut parts, part);
        }
    }
    parts.unwrap_or(UNBOUNDED)
}

fn divide_signed_part(
    nlo: i128,
    nhi: i128,
    dlo: i128,
    dhi: i128,
    negative: bool,
) -> Option<Interval> {
    let (nlo, nhi, dlo, dhi) = if negative {
        (-nhi, -nlo, -dhi, -dlo)
    } else {
        (nlo, nhi, dlo, dhi)
    };
    let (quotient_low, quotient_high) = if nlo >= 0 {
        (floor_div(nlo, dhi), floor_div(nhi, dlo))
    } else {
        (floor_div(nlo, dlo), floor_div(nhi, dhi))
    };
    Some((Some(quotient_low?), Some(quotient_high?)))
}

fn remainder(divisor: Interval) -> Interval {
    let (Some(low), Some(high)) = divisor else {
        return UNBOUNDED;
    };
    if low == 0 && high == 0 {
        return UNBOUNDED;
    }
    if low >= 0 {
        (Some(0), Some(high - 1))
    } else if high <= 0 {
        (Some(low + 1), Some(0))
    } else {
        (Some(low + 1), Some(high - 1))
    }
}

fn floor_div(a: i128, b: i128) -> Option<i128> {
    let quotient = a.checked_div(b)?;
    let remainder = a.checked_rem(b)?;
    if remainder != 0 && ((remainder < 0) != (b < 0)) {
        quotient.checked_sub(1)
    } else {
        Some(quotient)
    }
}

fn is_float_comparison(left: &Expr, right: &Expr) -> bool {
    matches!(left, Expr::Const(Constant::Float { .. }))
        || matches!(right, Expr::Const(Constant::Float { .. }))
}

/// Whether a `select` is a minimum or a maximum of its arms.
enum Clamp {
    Min,
    Max,
}

fn clamp(cond: &Expr, then: &Expr, otherwise: &Expr) -> Option<Clamp> {
    let Expr::Compare(op, a, b) = cond else {
        return None;
    };
    let (a, b) = (a.as_ref(), b.as_ref());
    match op {
        CompareOp::Lt | CompareOp::Le => {
            if a == then && b == otherwise {
                Some(Clamp::Min)
            } else if a == otherwise && b == then {
                Some(Clamp::Max)
            } else {
                None
            }
        }
        CompareOp::Gt | CompareOp::Ge => {
            if a == otherwise && b == then {
                Some(Clamp::Min)
            } else if a == then && b == otherwise {
                Some(Clamp::Max)
            } else {
                None
            }
        }
        CompareOp::Eq | CompareOp::Ne => None,
    }
}

/// Context-free range implied directly by literal values, extents, lane
/// coordinates, integer conversions, and non-negative divisions/remainders.
/// Matches [`Facts::base_range`] without touching variable definitions, flow
/// guards, or the recursive `range_work` budget.
fn static_value_range(expr: &Expr) -> Option<(i128, i128)> {
    static_value_range_inner(expr, 0)
}

fn static_value_range_inner(expr: &Expr, depth: usize) -> Option<(i128, i128)> {
    if depth >= 16 {
        return None;
    }
    match expr {
        Expr::Const(Constant::Int { value, .. }) => Some((*value, *value)),
        Expr::Const(Constant::Bool(value)) => {
            let v = i128::from(*value);
            Some((v, v))
        }
        Expr::ExtentOf { .. } => Some((1, i128::from(INDEX_LIMIT))),
        Expr::ThreadId(_) | Expr::SubgroupLane => Some((0, WORKGROUP - 1)),
        Expr::GroupSize(_) | Expr::SubgroupWidth => Some((1, WORKGROUP)),
        Expr::GroupId(_) => Some((0, GRID - 1)),
        Expr::RangeOf(_) => Some((0, GRID)),
        Expr::Extract { vector, .. } if matches!(vector.as_ref(), Expr::RangeOf(_)) => {
            Some((0, GRID))
        }
        Expr::Convert {
            value, to, policy, ..
        } => {
            let (width_lo, width_hi) = integer_range(*to)?;
            let (lo, hi) = match policy.bounds() {
                Some((b_lo, b_hi)) => (width_lo.max(b_lo), width_hi.min(b_hi)),
                None => (width_lo, width_hi),
            };
            if lo > hi {
                return None;
            }
            match policy.kind() {
                StorePolicyKind::Plain | StorePolicyKind::Trapping => {
                    if let Some((s_lo, s_hi)) = static_value_range_inner(value, depth + 1) {
                        let out_lo = lo.max(s_lo);
                        let out_hi = hi.min(s_hi);
                        if out_lo <= out_hi {
                            return Some((out_lo, out_hi));
                        }
                    }
                    Some((lo, hi))
                }
                StorePolicyKind::Saturating => {
                    if let Some((s_lo, s_hi)) = static_value_range_inner(value, depth + 1) {
                        Some((s_lo.clamp(lo, hi), s_hi.clamp(lo, hi)))
                    } else {
                        Some((lo, hi))
                    }
                }
                StorePolicyKind::Wrapping => Some((lo, hi)),
            }
        }
        Expr::Arith(ArithOp::Add, a, b) => {
            let (a_lo, a_hi) = static_value_range_inner(a, depth + 1)?;
            let (b_lo, b_hi) = static_value_range_inner(b, depth + 1)?;
            Some((a_lo.checked_add(b_lo)?, a_hi.checked_add(b_hi)?))
        }
        Expr::Arith(ArithOp::Sub, a, b) => {
            let (a_lo, a_hi) = static_value_range_inner(a, depth + 1)?;
            let (b_lo, b_hi) = static_value_range_inner(b, depth + 1)?;
            Some((a_lo.checked_sub(b_hi)?, a_hi.checked_sub(b_lo)?))
        }
        Expr::Arith(ArithOp::Mul, a, b) => {
            let (a_lo, a_hi) = static_value_range_inner(a, depth + 1)?;
            let (b_lo, b_hi) = static_value_range_inner(b, depth + 1)?;
            let products = [
                a_lo.checked_mul(b_lo)?,
                a_lo.checked_mul(b_hi)?,
                a_hi.checked_mul(b_lo)?,
                a_hi.checked_mul(b_hi)?,
            ];
            Some((*products.iter().min()?, *products.iter().max()?))
        }
        Expr::Arith(ArithOp::Div, a, b) => {
            let (a_lo, a_hi) = static_value_range_inner(a, depth + 1)?;
            let (b_lo, b_hi) = static_value_range_inner(b, depth + 1)?;
            if a_lo >= 0 && b_lo >= 0 && b_hi >= 1 {
                Some((a_lo / b_hi, a_hi / b_lo.max(1)))
            } else {
                None
            }
        }
        Expr::Arith(ArithOp::Rem, _, b) => {
            let (b_lo, b_hi) = static_value_range_inner(b, depth + 1)?;
            if b_lo >= 0 && b_hi >= 1 {
                Some((0, b_hi - 1))
            } else {
                None
            }
        }
        Expr::Select {
            then, otherwise, ..
        } => {
            let (a_lo, a_hi) = static_value_range_inner(then, depth + 1)?;
            let (b_lo, b_hi) = static_value_range_inner(otherwise, depth + 1)?;
            Some((a_lo.min(b_lo), a_hi.max(b_hi)))
        }
        _ => None,
    }
}

/// Whether `expr` is syntactically guaranteed to have `u64` carrier type.
fn expr_is_u64(expr: &Expr, depth: usize) -> bool {
    if depth >= 8 {
        return false;
    }
    match expr {
        Expr::Const(Constant::Int {
            ty: ScalarType::U64,
            ..
        })
        | Expr::Convert {
            to: ScalarType::U64,
            ..
        } => true,
        Expr::Arith(ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul, a, b) => {
            expr_is_u64(a, depth + 1) || expr_is_u64(b, depth + 1)
        }
        Expr::Arith(ArithOp::WrapShl, a, _) => expr_is_u64(a, depth + 1),
        _ => false,
    }
}

fn size_extent_factors(size: &Size) -> Option<(&str, BTreeSet<u8>)> {
    match size {
        Size::Extent { buffer, axis } => Some((buffer.as_str(), BTreeSet::from([*axis]))),
        Size::Mul(left, right) => {
            let (buffer, mut axes) = size_extent_factors(left)?;
            let (other_buffer, other_axes) = size_extent_factors(right)?;
            if buffer != other_buffer || !axes.is_disjoint(&other_axes) {
                return None;
            }
            axes.extend(other_axes);
            Some((buffer, axes))
        }
        Size::Literal(_)
        | Size::Add(_, _)
        | Size::Sub(_, _)
        | Size::DivCeil(_, _)
        | Size::RoundDown { .. }
        | Size::Min(_, _)
        | Size::Max(_, _) => None,
    }
}

fn size_range(size: &Size) -> Interval {
    match size {
        Size::Literal(n) => {
            let v = i128::from(*n);
            (Some(v), Some(v))
        }
        Size::Extent { .. } => (Some(1), Some(i128::from(INDEX_LIMIT))),
        Size::Mul(a, b) => {
            if size_extent_factors(size).is_some() {
                return (Some(1), Some(i128::from(INDEX_LIMIT)));
            }
            let (a, b) = (size_range(a), size_range(b));
            (
                a.0.zip(b.0).and_then(|(x, y)| x.checked_mul(y)),
                a.1.zip(b.1).and_then(|(x, y)| x.checked_mul(y)),
            )
        }
        Size::Add(a, b) => {
            let (a, b) = (size_range(a), size_range(b));
            (
                a.0.zip(b.0).and_then(|(x, y)| x.checked_add(y)),
                a.1.zip(b.1).and_then(|(x, y)| x.checked_add(y)),
            )
        }
        Size::Sub(a, b) => {
            let (a, b) = (size_range(a), size_range(b));
            let lo =
                a.0.zip(b.1)
                    .and_then(|(x, y)| x.checked_sub(y))
                    .map_or(0, |v| v.max(0));
            let hi =
                a.1.zip(b.0)
                    .and_then(|(x, y)| x.checked_sub(y))
                    .map(|v| v.max(0));
            (Some(lo), hi)
        }
        Size::DivCeil(a, b) => {
            let (a, b) = (size_range(a), size_range(b));
            let lo = match (a.0, b.1) {
                (Some(0), _) => Some(0),
                (Some(num), Some(den)) if num > 0 && den > 0 => {
                    num.checked_add(den - 1).map(|n| n / den)
                }
                _ => Some(0),
            };
            let hi = match (a.1, b.0) {
                (Some(num), Some(den)) if num >= 0 && den > 0 => {
                    num.checked_add(den - 1).map(|n| n / den)
                }
                _ => None,
            };
            (lo, hi)
        }
        Size::RoundDown { value, multiple } => {
            let (v, m) = (size_range(value), size_range(multiple));
            let lo = match (v.0, m.0, m.1) {
                (Some(v_lo), Some(m_lo), Some(m_hi)) if m_lo == m_hi && m_lo > 0 => {
                    Some((v_lo / m_lo) * m_lo)
                }
                _ => Some(0),
            };
            (lo, v.1)
        }
        Size::Min(a, b) => {
            let (a, b) = (size_range(a), size_range(b));
            (
                a.0.zip(b.0).map(|(x, y)| x.min(y)),
                match (a.1, b.1) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (top, None) | (None, top) => top,
                },
            )
        }
        Size::Max(a, b) => {
            let (a, b) = (size_range(a), size_range(b));
            (
                match (a.0, b.0) {
                    (Some(x), Some(y)) => Some(x.max(y)),
                    (bot, None) | (None, bot) => bot,
                },
                a.1.zip(b.1).map(|(x, y)| x.max(y)),
            )
        }
    }
}

#[cfg(test)]
#[path = "range_test.rs"]
mod tests;

#[cfg(test)]
#[path = "range_proof_test.rs"]
mod proof_tests;

#[cfg(test)]
#[path = "range_bitwise_test.rs"]
mod bitwise_tests;

#[cfg(test)]
#[path = "range_vector_load_test.rs"]
mod vector_load_tests;
