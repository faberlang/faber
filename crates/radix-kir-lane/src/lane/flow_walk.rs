//! Shared flow-sensitive guard walk for lane-level KIR passes.
//!
//! WHY: Both `lane/simplify.rs::prune_block` (rewriting) and
//! `lane/vectorize.rs::ReadFacts::refresh` (read-only) advance a
//! [`radix_kir::range::Facts`] flow state across `Let`, `Assign`, `If`, `For`,
//! `Loop`, and side-effecting statements (`Atomic`, `Fold`, `Scan`). Keeping
//! those transitions in one place prevents drift that could silently promote
//! an unproven read.

use radix_kir::range::{Facts, FlowSnapshot, GuardMark, block_exits_arm};
use radix_kir::{Block, Expr, FAULT_FATAL_BOUNDS, Stmt, VarId};

/// Whether an exiting `FAULT_FATAL_BOUNDS` arm may push a negated fallthrough
/// guard into [`Facts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BoundsCheckPolicy {
    /// Push negated guards from every exiting arm (`simplify::prune_block`).
    GuardAllExits,
    /// Decline to push negated guards from surviving `FAULT_FATAL_BOUNDS`
    /// checks so un-eliminated checks never self-prove later reads
    /// (`vectorize::ReadFacts::refresh`).
    ExemptFatalBoundsCheck,
}

/// Flow snapshot and guard mark saved upon entering an `If` arm.
pub(super) struct BranchScope {
    snapshot: FlowSnapshot,
    mark: GuardMark,
}

/// Flow snapshot and guard mark saved upon entering a counted `For` loop.
pub(super) struct ForScope {
    snapshot: FlowSnapshot,
    mark: GuardMark,
}

/// Whether `block` ends in a surviving `FAULT_FATAL_BOUNDS` check fault.
pub(super) fn is_bounds_check_arm(block: &Block) -> bool {
    matches!(
        block.last(),
        Some(Stmt::Fault(record))
            if record.code == FAULT_FATAL_BOUNDS && record.detail.is_some()
    )
}

/// Record an immutable `Stmt::Let` binding in `facts`.
pub(super) fn apply_let_flow(facts: &mut Facts, var: VarId, value: &Expr) {
    facts.pin_let(var, value);
}

/// Record a mutable `Stmt::Assign` update in `facts`.
///
/// WHY: Keep constant assignment intervals, and pin copies so a copied loop
/// predicate can guard its branch until invalidated. Do not otherwise infer
/// dynamic assignment intervals here.
pub(super) fn apply_assign_flow(facts: &mut Facts, var: VarId, value: &Expr) {
    let (lo, hi) = facts.range(value);
    if lo.is_some() && lo == hi {
        facts.record_flow_assign(var, value);
    } else {
        facts.invalidate_flow_var(var);
        // A copied predicate can still dominate the following branch.
        // Pin it at this assignment; later writes invalidate its dependencies.
        if matches!(value, Expr::Var(source) if *source != var) {
            facts.pin_let(var, value);
        }
    }
}

/// Save flow state and push the branch guard for one arm of an `If`.
pub(super) fn enter_branch_flow(facts: &mut Facts, cond: &Expr, branch: bool) -> BranchScope {
    let snapshot = facts.snapshot_flow();
    let mark = facts.push_flow_guard(cond, branch);
    BranchScope { snapshot, mark }
}

/// Pop the arm's guard and restore the pre-branch flow snapshot.
pub(super) fn exit_branch_flow(facts: &mut Facts, scope: BranchScope) {
    facts.pop_guards(scope.mark);
    facts.restore_flow(scope.snapshot);
}

/// Apply the post-`If` flow transition for `then_block` and `else_block`,
/// returning the guard polarity implied on the fallthrough path (if any).
///
/// EDGE: Pushes the fallthrough guard *before* invalidating variables assigned
/// in the surviving arm so a guard mentioning a variable overwritten on the
/// fallthrough path is immediately invalidated.
pub(super) fn finish_if_flow(
    facts: &mut Facts,
    cond: &Expr,
    then_block: &Block,
    else_block: &Block,
    policy: BoundsCheckPolicy,
    marks: &mut Vec<GuardMark>,
) -> Option<bool> {
    let then_exits = block_exits_arm(then_block);
    let else_exits = block_exits_arm(else_block);
    if then_exits && !else_exits {
        let implied = if policy == BoundsCheckPolicy::ExemptFatalBoundsCheck
            && is_bounds_check_arm(then_block)
        {
            None
        } else {
            marks.push(facts.push_flow_guard(cond, false));
            Some(false)
        };
        facts.invalidate_assigned_in(else_block);
        implied
    } else if else_exits && !then_exits {
        let implied = if policy == BoundsCheckPolicy::ExemptFatalBoundsCheck
            && is_bounds_check_arm(else_block)
        {
            None
        } else {
            marks.push(facts.push_flow_guard(cond, true));
            Some(true)
        };
        facts.invalidate_assigned_in(then_block);
        implied
    } else {
        facts.invalidate_assigned_in(then_block);
        facts.invalidate_assigned_in(else_block);
        None
    }
}

/// Save flow state, invalidate loop-assigned variables, and push the `For`
/// induction-variable guard.
pub(super) fn enter_for_flow(
    facts: &mut Facts,
    var: VarId,
    from: &Expr,
    to: &Expr,
    body: &[Stmt],
) -> ForScope {
    let snapshot = facts.snapshot_flow();
    facts.invalidate_assigned_in(body);
    let mark = facts.push_for_guard(var, from, to);
    ForScope { snapshot, mark }
}

/// Pop the `For` guard, restore pre-loop flow state, and invalidate variables
/// assigned in `exit_body` plus the induction variable itself.
pub(super) fn exit_for_flow(facts: &mut Facts, scope: ForScope, var: VarId, exit_body: &[Stmt]) {
    facts.pop_guards(scope.mark);
    facts.restore_flow(scope.snapshot);
    facts.invalidate_assigned_in(exit_body);
    facts.invalidate_flow_var(var);
}

/// Save flow state and invalidate loop-assigned variables before entering an
/// uncounted `Loop`.
pub(super) fn enter_loop_flow(facts: &mut Facts, body: &[Stmt]) -> FlowSnapshot {
    let snapshot = facts.snapshot_flow();
    facts.invalidate_assigned_in(body);
    snapshot
}

/// Restore pre-loop flow state and invalidate variables assigned in
/// `exit_body` after leaving an uncounted `Loop`.
pub(super) fn exit_loop_flow(facts: &mut Facts, snapshot: FlowSnapshot, exit_body: &[Stmt]) {
    facts.restore_flow(snapshot);
    facts.invalidate_assigned_in(exit_body);
}

/// Invalidate flow facts for any scalar variable written by a side-effecting
/// statement (`Atomic { result }`, `Fold` result), returning the invalidated
/// variable if any.
///
/// EDGE: `Stmt::Scan` writes its prefix output to a [`radix_kir::Place`]
/// (memory), not a [`VarId`]; memory-reading predicates are excluded from flow
/// guards (`Facts::push_flow_guard`), and callers tracking `live` guards still
/// treat `Scan` as a memory write.
pub(super) fn apply_effect_flow(facts: &mut Facts, stmt: &Stmt) -> Option<VarId> {
    let var = match stmt {
        Stmt::Atomic {
            result: Some(var), ..
        } => Some(*var),
        Stmt::Fold(fold) => Some(fold.result),
        Stmt::Scan(_) => None,
        _ => None,
    };
    if let Some(var) = var {
        facts.invalidate_flow_var(var);
    }
    var
}

/// Pop block-scoped guard marks in reverse push order.
pub(super) fn pop_marks(facts: &mut Facts, marks: Vec<GuardMark>) {
    for mark in marks.into_iter().rev() {
        facts.pop_guards(mark);
    }
}

/// Walk `block` in source order under the shared flow-transition rules,
/// invoking `on_expr` on every expression directly evaluated by each statement
/// (including place indices) in the flow state active at that point.
pub(super) fn walk_block(
    facts: &mut Facts,
    block: &Block,
    policy: BoundsCheckPolicy,
    on_expr: &mut impl FnMut(&mut Facts, &Expr),
) {
    let mut marks = Vec::new();
    for stmt in block {
        walk_stmt(facts, stmt, policy, &mut marks, on_expr);
    }
    pop_marks(facts, marks);
}

fn walk_stmt(
    facts: &mut Facts,
    stmt: &Stmt,
    policy: BoundsCheckPolicy,
    marks: &mut Vec<GuardMark>,
    on_expr: &mut impl FnMut(&mut Facts, &Expr),
) {
    match stmt {
        Stmt::Let { var, value } => {
            on_expr(facts, value);
            apply_let_flow(facts, *var, value);
        }
        Stmt::Assign { var, value } => {
            on_expr(facts, value);
            apply_assign_flow(facts, *var, value);
        }
        Stmt::Store { target, value, .. } => {
            on_expr(facts, target.index());
            on_expr(facts, value);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            on_expr(facts, cond);
            let then_scope = enter_branch_flow(facts, cond, true);
            walk_block(facts, then_block, policy, on_expr);
            exit_branch_flow(facts, then_scope);

            let else_scope = enter_branch_flow(facts, cond, false);
            walk_block(facts, else_block, policy, on_expr);
            exit_branch_flow(facts, else_scope);

            finish_if_flow(facts, cond, then_block, else_block, policy, marks);
        }
        Stmt::For {
            var,
            from,
            to,
            body,
            ..
        } => {
            on_expr(facts, from);
            on_expr(facts, to);
            let scope = enter_for_flow(facts, *var, from, to, body);
            walk_block(facts, body, policy, on_expr);
            exit_for_flow(facts, scope, *var, body);
        }
        Stmt::Loop { body } => {
            let snapshot = enter_loop_flow(facts, body);
            walk_block(facts, body, policy, on_expr);
            exit_loop_flow(facts, snapshot, body);
        }
        Stmt::Atomic {
            target,
            value,
            expected,
            ..
        } => {
            on_expr(facts, target.index());
            on_expr(facts, value);
            if let Some(exp) = expected {
                on_expr(facts, exp);
            }
            apply_effect_flow(facts, stmt);
        }
        Stmt::Fold(fold) => {
            let snapshot = facts.snapshot_flow();
            facts.invalidate_flow_var(fold.domain.index);
            on_expr(facts, &fold.domain.elem);
            facts.restore_flow(snapshot);
            apply_effect_flow(facts, stmt);
        }
        Stmt::Scan(scan) => {
            let snapshot = facts.snapshot_flow();
            facts.invalidate_flow_var(scan.domain.index);
            on_expr(facts, &scan.domain.elem);
            on_expr(facts, scan.output.index());
            facts.restore_flow(snapshot);
            apply_effect_flow(facts, stmt);
        }
        Stmt::FragFill { value, .. } => on_expr(facts, value),
        Stmt::FragLoad { from, pitch, .. } => {
            on_expr(facts, from.index());
            on_expr(facts, pitch);
        }
        Stmt::FragStore {
            to,
            pitch,
            epilogue,
            ..
        } => {
            on_expr(facts, to.index());
            on_expr(facts, pitch);
            if let Some(epi) = epilogue {
                for place in epi.places() {
                    on_expr(facts, place.index());
                }
                for expr in epi.exprs() {
                    on_expr(facts, expr);
                }
            }
        }
        Stmt::Matmul2d {
            a,
            b,
            c,
            m,
            n,
            k,
            tile_row,
            tile_col,
            ..
        } => {
            on_expr(facts, a.index());
            on_expr(facts, b.index());
            on_expr(facts, c.index());
            on_expr(facts, m);
            on_expr(facts, n);
            on_expr(facts, k);
            on_expr(facts, tile_row);
            on_expr(facts, tile_col);
        }
        Stmt::Fault(record) => {
            if let Some(detail) = &record.detail {
                on_expr(facts, detail);
            }
        }
        Stmt::Var { .. }
        | Stmt::Break
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Fence { .. }
        | Stmt::TileMma { .. } => {}
    }
}
