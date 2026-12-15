//! Proof-driven narrowing of integer locals from the 64-bit carrier to `i32`
//! or `u32`.
//!
//! A variable is re-typed only when every value it can hold is inside one
//! 32-bit range. Anything the range facts do not close — a loop-carried
//! update, a `select` arm, a value at the far side of a conversion — stays
//! on the 64-bit carrier. Constants in a position whose type is the new
//! width are re-typed with it so a printer can add them in a 32-bit register.
//! Operands of `Neg` stay signed: unsigned negation is not a defined word.
//! A range-fault whose bounds the facts already prove, without using that
//! fault, is dead and is removed.

use crate::ir::{ArithOp, Block, CompareOp, Constant, Expr, Stmt, StorePolicyKind, UnaryOp, VarId};
use crate::program::Kernel;
use crate::range::{Facts, Interval};
use crate::types::ScalarType;
use std::collections::{BTreeMap, BTreeSet};

const I32_LO: i128 = i32::MIN as i128;
const I32_HI: i128 = i32::MAX as i128;
const U32_HI: i128 = u32::MAX as i128;

/// Re-type proven `i32` / `u32` locals and drop range guards that proof makes dead.
pub fn narrow_proven(kernel: &mut Kernel) {
    let mut bare = Facts::analyze_without_checks_with_assumptions(
        &kernel.body,
        &kernel.params,
        None,
        &kernel.assumptions,
    );
    drop_dead_guards(&mut kernel.body, &mut bare);
    let mut facts =
        Facts::analyze_with_assumptions(&kernel.body, &kernel.params, None, &kernel.assumptions);
    let mut declared = BTreeMap::new();
    let mut defs = BTreeMap::new();
    let mut loop_assigned = BTreeSet::new();
    let mut branched = BTreeSet::new();
    collect(
        &kernel.body,
        0,
        false,
        &mut declared,
        &mut defs,
        &mut loop_assigned,
        &mut branched,
    );
    let mut chosen = BTreeMap::new();
    for (var, ty) in &declared {
        if !matches!(ty, ScalarType::I64 | ScalarType::U64) {
            continue;
        }
        let Some(values) = defs.get(var) else {
            continue;
        };
        if values.is_empty() {
            continue;
        }
        // A straight-line local is the sequence of its assignments. A join
        // (either arm, or a loop) uses the facts' union so one arm cannot
        // be read as the other's input.
        let range = if loop_assigned.contains(var) || branched.contains(var) {
            facts.range(&Expr::Var(*var))
        } else {
            forward(values, *var, &mut facts)
        };
        let Some(target) = target_of(range) else {
            continue;
        };
        if !uses_fit(&kernel.body, *var) {
            continue;
        }
        chosen.insert(*var, target);
    }
    if chosen.is_empty() {
        return;
    }
    apply(&mut kernel.body, &chosen);
}

fn target_of(range: Interval) -> Option<ScalarType> {
    let (Some(low), Some(high)) = range else {
        return None;
    };
    if low > high {
        return None;
    }
    if low >= 0 && high <= U32_HI {
        Some(ScalarType::U32)
    } else if low >= I32_LO && high <= I32_HI {
        Some(ScalarType::I32)
    } else {
        None
    }
}

fn forward(values: &[Expr], id: VarId, facts: &mut Facts) -> Interval {
    let mut current = (None, None);
    let mut acc: Option<Interval> = None;
    for value in values {
        let next = eval_expr(value, id, current, facts);
        acc = Some(match acc {
            None => next,
            Some(prev) => unite(prev, next),
        });
        current = next;
    }
    acc.unwrap_or((None, None))
}

fn eval_expr(expr: &Expr, id: VarId, current: Interval, facts: &mut Facts) -> Interval {
    match expr {
        Expr::Const(Constant::Int { value, .. }) => (Some(*value), Some(*value)),
        Expr::Var(var) if *var == id => current,
        Expr::Var(_) if !mentions(expr, id) => facts.range(expr),
        Expr::Unary(UnaryOp::Neg, inner) => neg_interval(eval_expr(inner, id, current, facts)),
        Expr::Arith(op, left, right) => {
            let left = eval_expr(left, id, current, facts);
            let right = eval_expr(right, id, current, facts);
            arith_interval(*op, left, right)
        }
        Expr::Select {
            then, otherwise, ..
        } => unite(
            eval_expr(then, id, current, facts),
            eval_expr(otherwise, id, current, facts),
        ),
        Expr::Convert {
            value, to, policy, ..
        } => {
            // Only a plain/trapping convert states its exact value is in
            // range (range.rs `convert_range`). A wrapping/saturating
            // convert changes the value, so no exact interval survives.
            if !matches!(
                policy.kind(),
                StorePolicyKind::Plain | StorePolicyKind::Trapping
            ) {
                return (None, None);
            }
            let inner = eval_expr(value, id, current, facts);
            match crate::semantics::integer_range(*to) {
                Some((low, high)) => intersect(inner, (Some(low), Some(high))),
                None => (None, None),
            }
        }
        other if !mentions(other, id) => facts.range(other),
        _ => (None, None),
    }
}

fn mentions(expr: &Expr, id: VarId) -> bool {
    match expr {
        Expr::Var(var) => *var == id,
        other => other.children().iter().any(|child| mentions(child, id)),
    }
}

fn arith_interval(op: ArithOp, left: Interval, right: Interval) -> Interval {
    // Only plain Add/Sub/Mul are exact. Wrap* ops are modulo-word
    // (range.rs maps them to WORD), so an exact interval would be wrong:
    // wrap_add(i64::MAX, 1) is i64::MIN, not i64::MAX + 1.
    if !matches!(op, ArithOp::Add | ArithOp::Sub | ArithOp::Mul) {
        return (None, None);
    }
    let (Some(ll), Some(lh)) = left else {
        return (None, None);
    };
    let (Some(rl), Some(rh)) = right else {
        return (None, None);
    };
    let pairs: [(i128, i128); 4] = [(ll, rl), (ll, rh), (lh, rl), (lh, rh)];
    let apply = |a: i128, b: i128| match op {
        ArithOp::Add => a.checked_add(b),
        ArithOp::Sub => a.checked_sub(b),
        ArithOp::Mul => a.checked_mul(b),
        _ => None,
    };
    let mut low = None;
    let mut high = None;
    for (a, b) in pairs {
        let Some(value) = apply(a, b) else {
            return (None, None);
        };
        low = Some(low.map_or(value, |seen: i128| seen.min(value)));
        high = Some(high.map_or(value, |seen: i128| seen.max(value)));
    }
    (low, high)
}

fn neg_interval(interval: Interval) -> Interval {
    match interval {
        (Some(low), Some(high)) => match (high.checked_neg(), low.checked_neg()) {
            // Negation reverses the endpoints. An overflow (i128::MIN) or an
            // already inverted interval stays unknown.
            (Some(neg_high), Some(neg_low)) if neg_high <= neg_low => {
                (Some(neg_high), Some(neg_low))
            }
            _ => (None, None),
        },
        _ => (None, None),
    }
}

fn unite(left: Interval, right: Interval) -> Interval {
    (
        match (left.0, right.0) {
            (Some(a), Some(b)) => Some(a.min(b)),
            _ => None,
        },
        match (left.1, right.1) {
            (Some(a), Some(b)) => Some(a.max(b)),
            _ => None,
        },
    )
}

fn intersect(left: Interval, right: Interval) -> Interval {
    let low = match (left.0, right.0) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let high = match (left.1, right.1) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    match (low, high) {
        (Some(low), Some(high)) if low > high => (None, None),
        other => other,
    }
}

fn collect(
    block: &Block,
    loop_depth: usize,
    in_branch: bool,
    declared: &mut BTreeMap<VarId, ScalarType>,
    defs: &mut BTreeMap<VarId, Vec<Expr>>,
    loop_assigned: &mut BTreeSet<VarId>,
    branched: &mut BTreeSet<VarId>,
) {
    for stmt in block {
        match stmt {
            Stmt::Var {
                var,
                ty: crate::types::Type::Scalar(ty),
            } => {
                declared.insert(*var, *ty);
            }
            Stmt::Assign { var, value } => {
                defs.entry(*var).or_default().push(value.clone());
                if loop_depth > 0 {
                    loop_assigned.insert(*var);
                }
                if in_branch {
                    branched.insert(*var);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect(
                    then_block,
                    loop_depth,
                    true,
                    declared,
                    defs,
                    loop_assigned,
                    branched,
                );
                collect(
                    else_block,
                    loop_depth,
                    true,
                    declared,
                    defs,
                    loop_assigned,
                    branched,
                );
            }
            Stmt::For { var, body, .. } => {
                if loop_depth > 0 {
                    loop_assigned.insert(*var);
                }
                collect(
                    body,
                    loop_depth + 1,
                    in_branch,
                    declared,
                    defs,
                    loop_assigned,
                    branched,
                );
            }
            Stmt::Loop { body } => {
                collect(
                    body,
                    loop_depth + 1,
                    in_branch,
                    declared,
                    defs,
                    loop_assigned,
                    branched,
                );
            }
            _ => {}
        }
    }
}

fn apply(block: &mut Block, chosen: &BTreeMap<VarId, ScalarType>) {
    for stmt in block {
        match stmt {
            Stmt::Var { var, ty } => {
                if let Some(target) = chosen.get(var) {
                    *ty = crate::types::Type::Scalar(*target);
                }
            }
            Stmt::Assign { var, value } => {
                if let Some(target) = chosen.get(var) {
                    retype_consts(value, *target);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                apply(then_block, chosen);
                apply(else_block, chosen);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => apply(body, chosen),
            _ => {}
        }
    }
}

fn retype_consts(expr: &mut Expr, target: ScalarType) {
    match expr {
        Expr::Const(Constant::Int { ty, value }) if fits(*value, target) => *ty = target,
        // Negation is defined on a signed operand. Pushing an unsigned width
        // into it (a select of small positive literals under a comparison)
        // leaves `neg` of a `u32`, which a printer cannot emit.
        Expr::Unary(UnaryOp::Neg, _) if target == ScalarType::U32 => {}
        Expr::Unary(_, inner) | Expr::Convert { value: inner, .. } => retype_consts(inner, target),
        Expr::Arith(_, left, right) | Expr::Compare(_, left, right) => {
            retype_consts(left, target);
            retype_consts(right, target);
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            retype_consts(cond, target);
            retype_consts(then, target);
            retype_consts(otherwise, target);
        }
        _ => {}
    }
}

#[cfg(test)]
#[path = "narrow_test.rs"]
mod narrow_test;

/// A use keeps the narrowed width when it is the variable itself, a compare,
/// or an add, subtract, or multiply. A shift, bitwise word, or other form
/// still expects the 64-bit carrier, so the variable stays there.
fn uses_fit(block: &Block, id: VarId) -> bool {
    block.iter().all(|stmt| stmt_uses_fit(stmt, id))
}

fn stmt_uses_fit(stmt: &Stmt, id: VarId) -> bool {
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::FragFill { value, .. } => {
            expr_uses_fit(value, id)
        }
        Stmt::Store { target, value, .. } => {
            expr_uses_fit(target.index(), id) && expr_uses_fit(value, id)
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => expr_uses_fit(cond, id) && uses_fit(then_block, id) && uses_fit(else_block, id),
        Stmt::For { from, to, body, .. } => {
            expr_uses_fit(from, id) && expr_uses_fit(to, id) && uses_fit(body, id)
        }
        Stmt::Loop { body } => uses_fit(body, id),
        Stmt::Atomic {
            target,
            value,
            expected,
            ..
        } => {
            expr_uses_fit(target.index(), id)
                && expr_uses_fit(value, id)
                && expected.iter().all(|expr| expr_uses_fit(expr, id))
        }
        Stmt::Fold(fold) => expr_uses_fit(&fold.domain.elem, id),
        Stmt::Scan(scan) => {
            expr_uses_fit(&scan.domain.elem, id) && expr_uses_fit(scan.output.index(), id)
        }
        Stmt::FragLoad { from, pitch, .. } => {
            expr_uses_fit(from.index(), id) && expr_uses_fit(pitch, id)
        }
        Stmt::FragStore { to, pitch, .. } => {
            expr_uses_fit(to.index(), id) && expr_uses_fit(pitch, id)
        }
        Stmt::Fault(record) => record.detail.iter().all(|expr| expr_uses_fit(expr, id)),
        Stmt::Var { .. }
        | Stmt::Break
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Fence { .. }
        | Stmt::TileMma { .. } => true,
        // Index expressions on a whole-tile multiply stay on the wide carrier.
        Stmt::Matmul2d { .. } => false,
    }
}

fn expr_uses_fit(expr: &Expr, id: VarId) -> bool {
    match expr {
        Expr::Var(_) => true,
        Expr::Arith(
            ArithOp::Add
            | ArithOp::Sub
            | ArithOp::Mul
            | ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul,
            left,
            right,
        )
        | Expr::Compare(_, left, right) => expr_uses_fit(left, id) && expr_uses_fit(right, id),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => !mentions(cond, id) && expr_uses_fit(then, id) && expr_uses_fit(otherwise, id),
        other => !mentions(other, id),
    }
}

fn fits(value: i128, target: ScalarType) -> bool {
    match target {
        ScalarType::I32 => i32::try_from(value).is_ok(),
        ScalarType::U32 => u32::try_from(value).is_ok(),
        _ => false,
    }
}

fn drop_dead_guards(block: &mut Block, facts: &mut Facts) {
    for stmt in block.iter_mut() {
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                drop_dead_guards(then_block, facts);
                drop_dead_guards(else_block, facts);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => drop_dead_guards(body, facts),
            _ => {}
        }
    }
    block.retain(|stmt| !dead_guard(stmt, facts));
}

fn dead_guard(stmt: &Stmt, facts: &mut Facts) -> bool {
    let Stmt::If {
        cond,
        then_block,
        else_block,
    } = stmt
    else {
        return false;
    };
    if !matches!(then_block.as_slice(), [Stmt::Fault(_)]) || !else_block.is_empty() {
        return false;
    }
    let Some((var, low, high)) = guard_bounds(cond) else {
        return false;
    };
    facts.proven_in(&Expr::Var(var), low, high)
}

/// The `v < low || v > high` shape a narrowing store's range fault uses.
fn guard_bounds(cond: &Expr) -> Option<(VarId, i128, i128)> {
    let Expr::Arith(ArithOp::Or, below, above) = cond else {
        return None;
    };
    let Expr::Compare(CompareOp::Lt, low_var, low) = below.as_ref() else {
        return None;
    };
    let Expr::Compare(CompareOp::Gt, high_var, high) = above.as_ref() else {
        return None;
    };
    let Expr::Var(low_id) = low_var.as_ref() else {
        return None;
    };
    let Expr::Var(high_id) = high_var.as_ref() else {
        return None;
    };
    if low_id != high_id {
        return None;
    }
    let Expr::Const(Constant::Int { value: low, .. }) = low.as_ref() else {
        return None;
    };
    let Expr::Const(Constant::Int { value: high, .. }) = high.as_ref() else {
        return None;
    };
    Some((*low_id, *low, *high))
}
