//! Static body-definition collector and guarded-counter recognizer for KIR
//! range analysis.
//!
//! Walks a kernel [`Block`] once to record every variable's definitions, loop
//! counter limits, range checks, and guarded counter increments using
//! deterministic ordered maps (`BTreeMap`/`BTreeSet`) and exhaustive `Stmt`
//! matches so newly added statement kinds cannot silently bypass definition or
//! write tracking.

use crate::ir::{ArithOp, Block, CompareOp, Constant, Expr, Stmt, UnaryOp, VarId};
use std::collections::{BTreeMap, BTreeSet};

use super::{block_exits_arm, effective_compare};

/// Bitset of static definition properties for one local variable.
#[derive(Default, Clone, Copy)]
struct VarFlags(u8);

impl VarFlags {
    const IS_LET: u8 = 1 << 0;
    const LOOP_ASSIGNED: u8 = 1 << 1;
    const OPAQUE: u8 = 1 << 2;

    const fn is_let(self) -> bool {
        (self.0 & Self::IS_LET) != 0
    }

    const fn is_loop_assigned(self) -> bool {
        (self.0 & Self::LOOP_ASSIGNED) != 0
    }

    const fn is_opaque(self) -> bool {
        (self.0 & Self::OPAQUE) != 0
    }

    fn set_let(&mut self) {
        self.0 |= Self::IS_LET;
    }

    fn clear_let(&mut self) {
        self.0 &= !Self::IS_LET;
    }

    fn set_loop_assigned(&mut self) {
        self.0 |= Self::LOOP_ASSIGNED;
    }

    fn set_opaque(&mut self) {
        self.0 |= Self::OPAQUE;
    }
}

/// Static definition record collected once per kernel body for one [`VarId`].
#[derive(Default)]
pub(crate) struct VarDef {
    values: Vec<Expr>,
    /// Per value, the enclosing `If` conditions that guarded the assignment,
    /// each with the arm's polarity. A def written under `if c { … }` records
    /// `(c, true)`; under the `else`, `(c, false)`. The chain a lowering
    /// writes per conjunct of one condition (`if c { v = e } else { v = false
    /// }`) therefore carries the conditions the def implies.
    guards: Vec<Vec<(Expr, bool)>>,
    /// A loop variable lies between its `from` and `to`; the pair is kept as
    /// two expressions so both are bounded.
    counters: Vec<Expr>,
    /// A guarded counter's increments, each as the limit its guard tests
    /// against and the step: `x` stays within the limit plus the step. The
    /// increment's own assignment is not among `values`.
    guarded: Vec<(Expr, u128)>,
    flags: VarFlags,
}

impl VarDef {
    fn single_value(&self) -> Option<&Expr> {
        match self.values.as_slice() {
            [value] => Some(value),
            [] | [_, _, ..] => None,
        }
    }

    fn is_single_plain_value(&self) -> bool {
        self.values.len() == 1 && self.counters.is_empty() && !self.flags.is_opaque()
    }

    fn single_plain_let(&self) -> Option<&Expr> {
        (self.flags.is_let() && self.counters.is_empty() && !self.flags.is_opaque())
            .then(|| self.single_value())
            .flatten()
    }

    fn single_unguarded_let(&self) -> Option<&Expr> {
        (self.flags.is_let()
            && self.counters.is_empty()
            && !self.flags.is_opaque()
            && self.guarded.is_empty())
        .then(|| self.single_value())
        .flatten()
    }

    pub(crate) fn is_single_unguarded_let_eq(&self, value: &Expr) -> bool {
        self.single_unguarded_let() == Some(value)
    }

    fn single_stable_value(&self) -> Option<&Expr> {
        ((self.flags.is_let() || !self.flags.is_loop_assigned())
            && self.counters.is_empty()
            && !self.flags.is_opaque()
            && self.guarded.is_empty())
        .then(|| self.single_value())
        .flatten()
    }

    pub(crate) fn is_immutable_var(&self) -> bool {
        self.values.len() == 1
            && self.counters.is_empty()
            && !self.flags.is_opaque()
            && (self.flags.is_let() || !self.flags.is_loop_assigned())
    }

    fn single_immutable_def(&self) -> Option<&Expr> {
        (self.is_immutable_var() && self.guarded.is_empty())
            .then(|| self.single_value())
            .flatten()
    }

    fn single_non_loop_value(&self) -> Option<&Expr> {
        (self.counters.is_empty() && !self.flags.is_opaque() && self.guarded.is_empty())
            .then(|| self.single_value())
            .flatten()
    }
}

/// Every expression a variable is assigned, and every counted loop's limits.
#[derive(Default)]
pub(crate) struct Defs {
    vars: BTreeMap<VarId, VarDef>,
    /// A variable assigned once and range-checked on the very next statement
    /// (a fault otherwise): the checked range.
    pub(crate) checked: BTreeMap<VarId, (i128, i128)>,
}

impl Defs {
    pub(crate) fn var(&self, var: VarId) -> Option<&VarDef> {
        self.vars.get(&var)
    }

    pub(crate) fn is_opaque(&self, var: VarId) -> bool {
        self.vars.get(&var).is_some_and(|def| def.flags.is_opaque())
    }

    pub(crate) fn single_plain_let(&self, var: VarId) -> Option<&Expr> {
        self.vars.get(&var).and_then(VarDef::single_plain_let)
    }

    pub(crate) fn single_immutable_def(&self, var: VarId) -> Option<&Expr> {
        self.vars.get(&var).and_then(VarDef::single_immutable_def)
    }

    /// The value and implied guards a bool variable's defs give under a guard
    /// that says the variable equals `branch`.
    ///
    /// A bool slot the lowering writes per arm of a condition (`if c {
    /// v = e } else { v = false }`) has two defs, one of them the constant
    /// opposite of the arm. Under the guard that constant def cannot hold,
    /// so the remaining def is the value the guard asserts, written under
    /// the guards its def context records. A def context may name the chain
    /// slot the arm was nested under (`if v17 { v = c } else { v = false }`
    /// records `v17`); the hop resolves through that slot's own defs, so
    /// what comes back carries only the leaf conditions the whole chain was
    /// written under. Every leaf condition is checked immutable: a
    /// condition over a variable written since the def would assert a
    /// def-time value past its write. Without an opposite-constant def
    /// nothing is excluded, so no def context is implied; when the
    /// remaining defs disagree, no single value is implied, and neither is
    /// The immutable leaf guards a bool variable's defs imply when the
    /// variable equals `branch`.
    ///
    /// A bool slot the lowering writes per arm of a condition (`if c {
    /// v = e } else { v = false }`) has two defs, one of them the constant
    /// opposite of the arm. Under the guard that constant def cannot hold,
    /// so the remaining def is the value the guard asserts, written under
    /// the guards its def context records. Both the def's context guards and
    /// its written value (which may itself be a nested short-circuit slot,
    /// such as `h in 0..=1023` inside an `and` chain) resolve through their
    /// own defs into immutable leaf conditions. A variable with any other
    /// def shape — a loop write, an opaque or counted write — never
    /// expands.
    pub(crate) fn branch_value_with_guards(
        &self,
        var: VarId,
        branch: bool,
    ) -> Option<Vec<(Expr, bool)>> {
        let mut guards = Vec::new();
        self.resolve_branch_guards(var, branch, 0, &mut guards)?;
        Some(guards)
    }

    fn resolve_branch_guards(
        &self,
        var: VarId,
        branch: bool,
        depth: usize,
        guards: &mut Vec<(Expr, bool)>,
    ) -> Option<()> {
        if depth >= 32 {
            return None;
        }
        let def = self.vars.get(&var)?;
        // A loop-assigned variable can carry the value from an earlier
        // iteration, where its def's guards held but may not hold now; the
        // def context of a variable that never loops is the present one.
        if !(def.counters.is_empty()
            && def.guarded.is_empty()
            && !def.flags.is_opaque()
            && !def.flags.is_loop_assigned())
        {
            return None;
        }
        // The guard must exclude a constant def; without one, the guard
        // holds without any def being written under its context, and the
        // context proves nothing.
        if !def
            .values
            .iter()
            .any(|value| matches!(value, Expr::Const(Constant::Bool(b)) if *b != branch))
        {
            return None;
        }
        let candidates: Vec<usize> = def
            .values
            .iter()
            .enumerate()
            .filter(|(_, value)| !matches!(value, Expr::Const(Constant::Bool(b)) if *b != branch))
            .map(|(at, _)| at)
            .collect();
        let (&first, second) = (candidates.first()?, candidates.get(1));
        if second.is_some() {
            return None;
        }
        for (cond, held) in &def.guards[first] {
            self.resolve_guard_cond(cond, *held, depth + 1, guards)?;
        }
        self.resolve_guard_cond(&def.values[first], branch, depth + 1, guards)
    }

    /// Resolve one recorded guard `(cond, held)` from a def context into
    /// immutable leaf conditions, unwrapping plain `let` aliases, `Select`
    /// boolean wrappers, negations, and chained two-arm short-circuit slots.
    fn resolve_guard_cond(
        &self,
        cond: &Expr,
        held: bool,
        depth: usize,
        guards: &mut Vec<(Expr, bool)>,
    ) -> Option<()> {
        if depth >= 32 {
            return None;
        }
        match cond {
            Expr::Const(Constant::Bool(b)) if *b == held => Some(()),
            Expr::Var(hop) => {
                // Single-definition immutable alias or boolean wrapper (a plain
                // `let` or single-assign non-loop `var`, e.g. `v9 = v8` or
                // `v21 = select(v17, true, false)`): unwrap through its single
                // definition so chains of short-circuit guards reach their leaf
                // comparisons and prior two-arm slots even before `if_convert`
                // promotes single-assign vars to `let`.
                if let Some(def_val) = self.single_immutable_def(*hop) {
                    return self.resolve_guard_cond(def_val, held, depth + 1, guards);
                }
                // A chain hop: the slot this def was written under resolves
                // through its own arm-written defs, and its leaf conditions
                // join ours. The hop asserts the slot's value, never a bound,
                // so a slot rewritten later cannot smuggle one in.
                self.resolve_branch_guards(*hop, held, depth + 1, guards)
            }
            Expr::Unary(UnaryOp::Not, inner) => {
                self.resolve_guard_cond(inner, !held, depth + 1, guards)
            }
            Expr::Arith(ArithOp::And, a, b) if held => {
                self.resolve_guard_cond(a, true, depth + 1, guards)?;
                self.resolve_guard_cond(b, true, depth + 1, guards)
            }
            Expr::Arith(ArithOp::Or, a, b) if !held => {
                self.resolve_guard_cond(a, false, depth + 1, guards)?;
                self.resolve_guard_cond(b, false, depth + 1, guards)
            }
            Expr::Select {
                cond: sc,
                then,
                otherwise,
            } => match (then.as_ref(), otherwise.as_ref(), held) {
                (Expr::Const(Constant::Bool(true)), Expr::Const(Constant::Bool(false)), _) => {
                    self.resolve_guard_cond(sc, held, depth + 1, guards)
                }
                (Expr::Const(Constant::Bool(false)), Expr::Const(Constant::Bool(true)), _) => {
                    self.resolve_guard_cond(sc, !held, depth + 1, guards)
                }
                (t, Expr::Const(Constant::Bool(false)), true) => {
                    self.resolve_guard_cond(sc, true, depth + 1, guards)?;
                    self.resolve_guard_cond(t, true, depth + 1, guards)
                }
                (Expr::Const(Constant::Bool(true)), e, false) => {
                    self.resolve_guard_cond(sc, false, depth + 1, guards)?;
                    self.resolve_guard_cond(e, false, depth + 1, guards)
                }
                _ => {
                    if !super::is_immutable_expr(cond, self) {
                        return None;
                    }
                    guards.push((cond.clone(), held));
                    Some(())
                }
            },
            other => {
                // A leaf condition over anything a later write can change
                // would assert a def-time value past that write.
                if !super::is_immutable_expr(other, self) {
                    return None;
                }
                guards.push((other.clone(), held));
                Some(())
            }
        }
    }

    pub(crate) fn single_unguarded_let(&self, var: VarId) -> Option<&Expr> {
        self.vars.get(&var).and_then(VarDef::single_unguarded_let)
    }

    pub(crate) fn single_stable_value(&self, var: VarId) -> Option<&Expr> {
        self.vars.get(&var).and_then(VarDef::single_stable_value)
    }

    pub(crate) fn single_non_loop_value(&self, var: VarId) -> Option<&Expr> {
        self.vars.get(&var).and_then(VarDef::single_non_loop_value)
    }

    pub(crate) fn cloned_parts(&self, var: VarId) -> (Vec<Expr>, Vec<Expr>, Vec<(Expr, u128)>) {
        self.vars.get(&var).map_or_else(
            || (Vec::new(), Vec::new(), Vec::new()),
            |def| {
                (
                    def.values.clone(),
                    def.counters.clone(),
                    def.guarded.clone(),
                )
            },
        )
    }

    pub(crate) fn promote_checked_candidates(&mut self, candidates: Vec<(VarId, (i128, i128))>) {
        for (var, range) in candidates {
            if self
                .vars
                .get(&var)
                .is_some_and(VarDef::is_single_plain_value)
            {
                self.checked.insert(var, range);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_let_def(&mut self, var: VarId, value: Expr) {
        let def = self.vars.entry(var).or_default();
        def.values = vec![value];
        def.guards = vec![Vec::new()];
        def.flags.set_let();
    }

    #[cfg(test)]
    pub(crate) fn set_test_value_def(&mut self, var: VarId, value: Expr) {
        let def = self.vars.entry(var).or_default();
        def.values = vec![value];
        def.guards = vec![Vec::new()];
    }

    pub(crate) fn collect(&mut self, block: &Block) -> Vec<(VarId, (i128, i128))> {
        let mut checked_candidates = Vec::new();
        self.collect_with_depth(block, 0, &mut checked_candidates);
        checked_candidates
    }

    fn collect_with_depth(
        &mut self,
        block: &Block,
        loop_depth: usize,
        checked_candidates: &mut Vec<(VarId, (i128, i128))>,
    ) {
        self.collect_under(block, loop_depth, &[], checked_candidates);
    }

    fn collect_under(
        &mut self,
        block: &Block,
        loop_depth: usize,
        guards: &[(Expr, bool)],
        checked_candidates: &mut Vec<(VarId, (i128, i128))>,
    ) {
        for (at, stmt) in block.iter().enumerate() {
            let before = at.checked_sub(1).map(|prev| &block[prev]);
            self.collect_stmt(before, stmt, loop_depth, guards, checked_candidates);
        }
    }

    fn collect_stmt(
        &mut self,
        before: Option<&Stmt>,
        stmt: &Stmt,
        loop_depth: usize,
        guards: &[(Expr, bool)],
        checked_candidates: &mut Vec<(VarId, (i128, i128))>,
    ) {
        match stmt {
            Stmt::Let { var, value } => {
                let def = self.vars.entry(*var).or_default();
                def.values.push(value.clone());
                def.guards.push(guards.to_vec());
                def.flags.set_let();
            }
            Stmt::Assign { var, value } => {
                let def = self.vars.entry(*var).or_default();
                def.values.push(value.clone());
                def.guards.push(guards.to_vec());
                def.flags.clear_let();
                if loop_depth > 0 {
                    def.flags.set_loop_assigned();
                }
            }
            Stmt::For {
                var,
                from,
                to,
                body,
                ..
            } => {
                let def = self.vars.entry(*var).or_default();
                def.counters.extend([from.clone(), to.clone()]);
                if loop_depth > 0 {
                    def.flags.set_loop_assigned();
                }
                self.collect_under(body, loop_depth + 1, guards, checked_candidates);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                if let Some(checked) =
                    before.and_then(|prev| range_checked(prev, cond, then_block, else_block))
                {
                    checked_candidates.push(checked);
                }
                let mut then_guards = guards.to_vec();
                then_guards.push((cond.clone(), true));
                self.collect_under(then_block, loop_depth, &then_guards, checked_candidates);
                let mut else_guards = guards.to_vec();
                else_guards.push((cond.clone(), false));
                self.collect_under(else_block, loop_depth, &else_guards, checked_candidates);
            }
            Stmt::Loop { body } => {
                self.collect_under(body, loop_depth + 1, guards, checked_candidates);
            }
            Stmt::Atomic {
                result: Some(var), ..
            } => {
                let def = self.vars.entry(*var).or_default();
                def.flags.set_opaque();
                if loop_depth > 0 {
                    def.flags.set_loop_assigned();
                }
            }
            Stmt::Fold(fold) => {
                let def = self.vars.entry(fold.domain.index).or_default();
                let upper = fold
                    .domain
                    .count
                    .literal()
                    .ok()
                    .flatten()
                    .and_then(|count| count.checked_sub(1))
                    .and_then(|top| u32::try_from(top).ok())
                    .unwrap_or(u32::MAX);
                def.counters.extend([Expr::u32(0), Expr::u32(upper)]);
            }
            Stmt::Scan(scan) => {
                let def = self.vars.entry(scan.domain.index).or_default();
                let upper = scan
                    .domain
                    .count
                    .literal()
                    .ok()
                    .flatten()
                    .and_then(|count| count.checked_sub(1))
                    .and_then(|top| u32::try_from(top).ok())
                    .unwrap_or(u32::MAX);
                def.counters.extend([Expr::u32(0), Expr::u32(upper)]);
            }
            Stmt::Atomic { result: None, .. }
            | Stmt::Var { .. }
            | Stmt::Store { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::FragStore { .. }
            | Stmt::TileMma { .. }
            | Stmt::Matmul2d { .. }
            | Stmt::Fault(_) => {}
        }
    }

    /// Find the guarded counters of `block` and move their increments out of
    /// `values` into `guarded` (see the module documentation).
    pub(crate) fn guard_counters(&mut self, block: &Block) {
        for (at, stmt) in block.iter().enumerate() {
            match stmt {
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    self.try_guard_if_counter(block, at, cond, then_block, else_block);
                    self.guard_counters(then_block);
                    self.guard_counters(else_block);
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => self.guard_counters(body),
                Stmt::Let { .. }
                | Stmt::Var { .. }
                | Stmt::Assign { .. }
                | Stmt::Store { .. }
                | Stmt::Break
                | Stmt::Return
                | Stmt::Barrier
                | Stmt::Atomic { .. }
                | Stmt::Fence { .. }
                | Stmt::Fold(_)
                | Stmt::Scan(_)
                | Stmt::FragFill { .. }
                | Stmt::FragLoad { .. }
                | Stmt::FragStore { .. }
                | Stmt::TileMma { .. }
                | Stmt::Matmul2d { .. }
                | Stmt::Fault(_) => {}
            }
        }
    }

    fn try_guard_if_counter(
        &mut self,
        block: &Block,
        at: usize,
        cond: &Expr,
        then_block: &Block,
        else_block: &Block,
    ) {
        let before = &block[..at];
        let suffix = &block[at + 1..];
        if let Some((counter, limit)) = Self::guard_of(before, cond, true)
            && let Some((assigned, step)) = self.increments(counter, then_block)
        {
            self.record_guarded_counter(counter, limit, &assigned, step);
            return;
        }
        let exiting_branch = if block_exits_arm(then_block) && else_block.is_empty() {
            Some(false)
        } else if then_block.is_empty() && block_exits_arm(else_block) {
            Some(true)
        } else {
            None
        };
        let Some(fallthrough_branch) = exiting_branch else {
            return;
        };
        let Some((counter, limit)) = Self::guard_of(before, cond, fallthrough_branch) else {
            return;
        };
        if suffix.iter().any(|s| nested_stmt_assigns(s, counter)) {
            return;
        }
        if let Some((assigned, step)) = self.increments(counter, suffix) {
            self.record_guarded_counter(counter, limit, &assigned, step);
        }
    }

    fn record_guarded_counter(
        &mut self,
        counter: VarId,
        limit: Expr,
        assigned: &[Expr],
        step: u128,
    ) {
        let def = self.vars.entry(counter).or_default();
        let mut positions = Vec::with_capacity(assigned.len());
        for value in assigned {
            let position = def
                .values
                .iter()
                .enumerate()
                .find_map(|(index, candidate)| {
                    (!positions.contains(&index) && candidate == value).then_some(index)
                });
            let Some(position) = position else {
                return;
            };
            positions.push(position);
        }
        positions.sort_unstable();
        for position in positions.into_iter().rev() {
            def.values.remove(position);
            def.guards.remove(position);
        }
        def.guarded.push((limit, step));
    }

    /// The counter and limit a branch's condition tests: a comparison, or a
    /// variable the statements just before the branch (and nothing between)
    /// assign from one, as the lowering writes `let c = x < n; b = c; if b`.
    fn guard_of(before: &[Stmt], cond: &Expr, branch: bool) -> Option<(VarId, Expr)> {
        let mut at = before.len();
        let mut expr = cond.clone();
        let mut polarity = branch;
        loop {
            match expr {
                Expr::Unary(UnaryOp::Not, inner) => {
                    polarity = !polarity;
                    expr = *inner;
                }
                Expr::Compare(op, a, b) => {
                    let effective = effective_compare(op, polarity);
                    return compare_counter_limit(effective, *a, *b);
                }
                Expr::Var(copy) => {
                    at = at.checked_sub(1)?;
                    match Self::step_guard_var(&before[..at], &before[at], copy, polarity)? {
                        GuardVarStep::Continue(next) => expr = next,
                        GuardVarStep::Found(result) => return Some(result),
                    }
                }
                Expr::Unary(UnaryOp::Neg | UnaryOp::BitNot, _)
                | Expr::Const(_)
                | Expr::ScalarOf(_)
                | Expr::FieldOf { .. }
                | Expr::Arith(_, _, _)
                | Expr::Fma(_, _, _)
                | Expr::Select { .. }
                | Expr::Convert { .. }
                | Expr::Math { .. }
                | Expr::Load { .. }
                | Expr::PackedLoad { .. }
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
                | Expr::SubgroupShuffle { .. }
                | Expr::WorkgroupBroadcast { .. }
                | Expr::ThreadId(_)
                | Expr::GroupId(_)
                | Expr::GroupSize(_)
                | Expr::SubgroupLane
                | Expr::SubgroupWidth
                | Expr::ExtentOf { .. }
                | Expr::RangeOf(_)
                | Expr::SlabOriginOf(_) => return None,
            }
        }
    }

    fn step_guard_var(
        earlier: &[Stmt],
        stmt: &Stmt,
        copy: VarId,
        polarity: bool,
    ) -> Option<GuardVarStep> {
        match stmt {
            Stmt::Let { var, value } | Stmt::Assign { var, value } if *var == copy => {
                Some(GuardVarStep::Continue(value.clone()))
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } if polarity
                && matches!(
                    else_block.as_slice(),
                    [Stmt::Assign { var, value: Expr::Const(Constant::Bool(false)) }]
                        if *var == copy
                )
                && assigns(then_block, copy) == 1 =>
            {
                let (counter, limit) = Self::guard_of(earlier, cond, true)?;
                (assigns(then_block, counter) == 0).then_some(GuardVarStep::Found((counter, limit)))
            }
            Stmt::Let { .. }
            | Stmt::Assign { .. }
            | Stmt::If { .. }
            | Stmt::Var { .. }
            | Stmt::Store { .. }
            | Stmt::For { .. }
            | Stmt::Loop { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Atomic { .. }
            | Stmt::Fence { .. }
            | Stmt::Fold(_)
            | Stmt::Scan(_)
            | Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::FragStore { .. }
            | Stmt::TileMma { .. }
            | Stmt::Matmul2d { .. }
            | Stmt::Fault(_) => None,
        }
    }

    /// The assignments to `counter` in `then_block` when each is a step up
    /// from the counter at that point: the assigned expressions and their
    /// total step. Each assignment is in the straight-line block, nothing
    /// else assigns `counter`, and each expression is the counter plus a
    /// positive literal through its preceding local definitions.
    fn increments(&self, counter: VarId, then_block: &[Stmt]) -> Option<(Vec<Expr>, u128)> {
        // Capture each alias's step at its definition, rather than following
        // variable names after a later assignment has changed their values.
        let mut local: BTreeMap<VarId, u128> = BTreeMap::new();
        let mut assigned = Vec::new();
        let mut total = 0_u128;
        for stmt in then_block {
            self.step_increment_stmt(stmt, counter, &mut local, &mut assigned, &mut total)?;
        }
        (!assigned.is_empty() && assigns(then_block, counter) == assigned.len())
            .then_some((assigned, total))
    }

    fn step_increment_stmt(
        &self,
        stmt: &Stmt,
        counter: VarId,
        local: &mut BTreeMap<VarId, u128>,
        assigned: &mut Vec<Expr>,
        total: &mut u128,
    ) -> Option<()> {
        match stmt {
            Stmt::Assign { var, value } if *var == counter => {
                let step = self.step_of(value, counter, local)?;
                *total = total.checked_add(step)?;
                assigned.push(value.clone());
                // Earlier aliases were relative to the previous counter value.
                local.clear();
            }
            Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                if let Some(step) = self.step_of(value, counter, local) {
                    local.insert(*var, step);
                } else {
                    local.remove(var);
                }
            }
            Stmt::If { .. } | Stmt::For { .. } | Stmt::Loop { .. } => {
                invalidate_nested_increment_locals(stmt, counter, local)?;
            }
            Stmt::Atomic {
                result: Some(var), ..
            } => {
                if *var == counter {
                    return None;
                }
                local.remove(var);
            }
            Stmt::Fold(fold) => {
                if fold.result == counter {
                    return None;
                }
                local.remove(&fold.result);
            }
            Stmt::Atomic { result: None, .. }
            | Stmt::Var { .. }
            | Stmt::Store { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::Scan(_)
            | Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::FragStore { .. }
            | Stmt::TileMma { .. }
            | Stmt::Matmul2d { .. }
            | Stmt::Fault(_) => {}
        }
        Some(())
    }

    /// `value` read as `counter + step`, a positive literal step, through
    /// preceding local assignments and once-defined literal aliases.
    fn step_of(&self, value: &Expr, counter: VarId, local: &BTreeMap<VarId, u128>) -> Option<u128> {
        if let Expr::Var(var) = value {
            return local.get(var).copied();
        }
        let Expr::Arith(ArithOp::Add, a, b) = value else {
            return None;
        };
        if matches!(a.as_ref(), Expr::Var(x) if *x == counter) {
            self.positive_step_literal(b)
        } else if matches!(b.as_ref(), Expr::Var(x) if *x == counter) {
            self.positive_step_literal(a)
        } else {
            None
        }
    }

    fn positive_step_literal<'a>(&'a self, mut side: &'a Expr) -> Option<u128> {
        // A step bound to a variable defined once, by a literal.
        let mut hops = 0;
        while let Expr::Var(var) = side {
            hops += 1;
            if hops >= 8 {
                return None;
            }
            side = self.vars.get(var).and_then(VarDef::single_value)?;
        }
        let Expr::Const(Constant::Int { value, .. }) = side else {
            return None;
        };
        (*value > 0).then(|| value.unsigned_abs())
    }
}

fn invalidate_nested_increment_locals(
    stmt: &Stmt,
    counter: VarId,
    local: &mut BTreeMap<VarId, u128>,
) -> Option<()> {
    let mut written = BTreeSet::new();
    collect_written_vars(std::slice::from_ref(stmt), &mut written);
    if written.contains(&counter) {
        return None;
    }
    for var in written {
        local.remove(&var);
    }
    Some(())
}

enum GuardVarStep {
    Continue(Expr),
    Found((VarId, Expr)),
}

fn compare_counter_limit(effective: CompareOp, a: Expr, b: Expr) -> Option<(VarId, Expr)> {
    match effective {
        CompareOp::Lt | CompareOp::Le => {
            let Expr::Var(x) = a else {
                return None;
            };
            Some((x, b))
        }
        CompareOp::Gt | CompareOp::Ge => {
            let Expr::Var(x) = b else {
                return None;
            };
            Some((x, a))
        }
        CompareOp::Eq | CompareOp::Ne => None,
    }
}

/// `y = value` followed by `if y < low || y > high { fault }`: the variable
/// and the range the check keeps it in.
fn range_checked(
    before: &Stmt,
    cond: &Expr,
    then_block: &Block,
    else_block: &Block,
) -> Option<(VarId, (i128, i128))> {
    let (Stmt::Let { var, .. } | Stmt::Assign { var, .. }) = before else {
        return None;
    };
    if !matches!(then_block.as_slice(), [Stmt::Fault(_)]) || !else_block.is_empty() {
        return None;
    }
    let Expr::Arith(ArithOp::Or, below, above) = cond else {
        return None;
    };
    let (Expr::Compare(CompareOp::Lt, a, low), Expr::Compare(CompareOp::Gt, b, high)) =
        (below.as_ref(), above.as_ref())
    else {
        return None;
    };
    let (
        Expr::Var(x),
        Expr::Const(Constant::Int { value: low, .. }),
        Expr::Var(y),
        Expr::Const(Constant::Int { value: high, .. }),
    ) = (a.as_ref(), low.as_ref(), b.as_ref(), high.as_ref())
    else {
        return None;
    };
    (x == var && y == var).then_some((*var, (*low, *high)))
}

/// Whether `stmt` (nested blocks too) assigns `var`.
fn nested_stmt_assigns(stmt: &Stmt, var: VarId) -> bool {
    match stmt {
        Stmt::If {
            then_block,
            else_block,
            ..
        } => assigns(then_block, var) + assigns(else_block, var) > 0,
        Stmt::For { var: v, body, .. } => *v == var || assigns(body, var) > 0,
        Stmt::Loop { body } => assigns(body, var) > 0,
        Stmt::Atomic {
            result: Some(v), ..
        } => *v == var,
        Stmt::Atomic { result: None, .. }
        | Stmt::Let { .. }
        | Stmt::Var { .. }
        | Stmt::Assign { .. }
        | Stmt::Store { .. }
        | Stmt::Break
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Fence { .. }
        | Stmt::Fold(_)
        | Stmt::Scan(_)
        | Stmt::FragFill { .. }
        | Stmt::FragLoad { .. }
        | Stmt::FragStore { .. }
        | Stmt::TileMma { .. }
        | Stmt::Matmul2d { .. }
        | Stmt::Fault(_) => false,
    }
}

pub(crate) fn collect_assigned_vars(block: &[Stmt], out: &mut BTreeSet<VarId>) {
    for stmt in block {
        match stmt {
            Stmt::Assign { var, .. }
            | Stmt::Atomic {
                result: Some(var), ..
            } => {
                out.insert(*var);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_assigned_vars(then_block, out);
                collect_assigned_vars(else_block, out);
            }
            Stmt::For { var, body, .. } => {
                out.insert(*var);
                collect_assigned_vars(body, out);
            }
            Stmt::Loop { body } => collect_assigned_vars(body, out),
            Stmt::Atomic { result: None, .. }
            | Stmt::Let { .. }
            | Stmt::Var { .. }
            | Stmt::Store { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::Fold(_)
            | Stmt::Scan(_)
            | Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::FragStore { .. }
            | Stmt::TileMma { .. }
            | Stmt::Matmul2d { .. }
            | Stmt::Fault(_) => {}
        }
    }
}

fn collect_written_vars(block: &[Stmt], out: &mut BTreeSet<VarId>) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, .. }
            | Stmt::Var { var, .. }
            | Stmt::Assign { var, .. }
            | Stmt::Atomic {
                result: Some(var), ..
            } => {
                out.insert(*var);
            }
            Stmt::Fold(fold) => {
                out.insert(fold.result);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_written_vars(then_block, out);
                collect_written_vars(else_block, out);
            }
            Stmt::For { var, body, .. } => {
                out.insert(*var);
                collect_written_vars(body, out);
            }
            Stmt::Loop { body } => collect_written_vars(body, out),
            Stmt::Atomic { result: None, .. }
            | Stmt::Store { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::Scan(_)
            | Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::FragStore { .. }
            | Stmt::TileMma { .. }
            | Stmt::Matmul2d { .. }
            | Stmt::Fault(_) => {}
        }
    }
}

fn assigns(block: &[Stmt], var: VarId) -> usize {
    block
        .iter()
        .map(|stmt| match stmt {
            Stmt::Let { var: v, .. }
            | Stmt::Assign { var: v, .. }
            | Stmt::Atomic {
                result: Some(v), ..
            } => usize::from(*v == var),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => assigns(then_block, var) + assigns(else_block, var),
            Stmt::For { var: v, body, .. } => usize::from(*v == var) + assigns(body, var),
            Stmt::Loop { body } => assigns(body, var),
            Stmt::Atomic { result: None, .. }
            | Stmt::Var { .. }
            | Stmt::Store { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::Fold(_)
            | Stmt::Scan(_)
            | Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::FragStore { .. }
            | Stmt::TileMma { .. }
            | Stmt::Matmul2d { .. }
            | Stmt::Fault(_) => 0,
        })
        .sum()
}

#[cfg(test)]
#[path = "range_defs_test.rs"]
mod tests;
