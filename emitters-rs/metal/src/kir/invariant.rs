//! Conservative induction for mutable signed word values in loops.

use super::*;
use radix_kir::build::expr::{ge, le, lit_int};

fn has_minmax(expr: &Expr) -> bool {
    if let Expr::Select {
        cond,
        then,
        otherwise,
    } = expr
        && matches!(
            (then.as_ref(), otherwise.as_ref()),
            (Expr::Var(_), Expr::Var(_))
        )
        && let Expr::Compare(CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge, a, b) =
            cond.as_ref()
        && ((a == then && b == otherwise) || (a == otherwise && b == then))
    {
        return true;
    }
    expr.children().iter().any(|child| has_minmax(child))
}

pub(super) fn has_loop_minmax(body: &[Stmt], in_loop: bool) -> bool {
    body.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } if in_loop => has_minmax(value),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => has_loop_minmax(then_block, in_loop) || has_loop_minmax(else_block, in_loop),
        Stmt::For { body, .. } | Stmt::Loop { body } => has_loop_minmax(body, true),
        _ => false,
    })
}

fn bounds(var: VarId) -> [Expr; 2] {
    [
        ge(
            Expr::Var(var),
            lit_int(ScalarType::I64, i128::from(i32::MIN)),
        ),
        le(
            Expr::Var(var),
            lit_int(ScalarType::I64, i128::from(i32::MAX)),
        ),
    ]
}

fn assigned(block: &[Stmt], vars: &mut BTreeSet<VarId>) {
    for stmt in block {
        match stmt {
            Stmt::Assign { var, .. }
            | Stmt::Atomic {
                result: Some(var), ..
            } => {
                vars.insert(*var);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                assigned(then_block, vars);
                assigned(else_block, vars);
            }
            Stmt::Loop { body } | Stmt::For { body, .. } => assigned(body, vars),
            _ => {}
        }
    }
}

// Charge the recursive scan performed by `invalidate_assigned_in` as well as
// the proof walk itself. A deeply nested tree must not hide quadratic work.
fn charge_scan(block: &[Stmt], budget: &mut usize) -> bool {
    for stmt in block {
        let Some(left) = budget.checked_sub(1) else {
            return false;
        };
        *budget = left;
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if !charge_scan(then_block, budget) || !charge_scan(else_block, budget) {
                    return false;
                }
            }
            Stmt::Loop { body } | Stmt::For { body, .. } => {
                if !charge_scan(body, budget) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn prove_writes(facts: &mut Facts, body: &[Stmt], candidate: VarId, budget: &mut usize) -> bool {
    let mut marks = Vec::new();
    for stmt in body {
        let Some(left) = budget.checked_sub(1) else {
            return false;
        };
        *budget = left;
        match stmt {
            Stmt::Let { var, value } => facts.pin_let(*var, value),
            Stmt::Assign { var, value } => {
                if *var == candidate
                    && !facts.proven_in(value, i128::from(i32::MIN), i128::from(i32::MAX))
                {
                    return false;
                }
                facts.record_flow_assign(*var, value);
            }
            Stmt::Atomic {
                result: Some(var), ..
            } => {
                if *var == candidate {
                    return false;
                }
                facts.invalidate_flow_var(*var);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                for (arm, branch) in [(then_block, true), (else_block, false)] {
                    let snapshot = facts.snapshot_flow();
                    facts.push_flow_guard(cond, branch);
                    let valid = prove_writes(facts, arm, candidate, budget);
                    facts.restore_flow(snapshot);
                    if !valid {
                        return false;
                    }
                }
                if !charge_scan(then_block, budget) || !charge_scan(else_block, budget) {
                    return false;
                }
                if radix_kir::range::block_exits_arm(then_block)
                    && !radix_kir::range::block_exits_arm(else_block)
                {
                    marks.push(facts.push_flow_guard(cond, false));
                } else if radix_kir::range::block_exits_arm(else_block)
                    && !radix_kir::range::block_exits_arm(then_block)
                {
                    marks.push(facts.push_flow_guard(cond, true));
                }
                // An arm may overwrite a variable used in `cond`; invalidate
                // the surviving guard after pushing it so it cannot revive.
                facts.invalidate_assigned_in(then_block);
                facts.invalidate_assigned_in(else_block);
                for bound in bounds(candidate) {
                    marks.push(facts.push_flow_guard(&bound, true));
                }
            }
            Stmt::Loop { body } | Stmt::For { body, .. } => {
                if !charge_scan(body, budget) {
                    return false;
                }
                let snapshot = facts.snapshot_flow();
                facts.invalidate_assigned_in(body);
                for bound in bounds(candidate) {
                    facts.push_flow_guard(&bound, true);
                }
                let valid = prove_writes(facts, body, candidate, budget);
                facts.restore_flow(snapshot);
                if !valid {
                    return false;
                }
                if !charge_scan(body, budget) {
                    return false;
                }
                facts.invalidate_assigned_in(body);
                for bound in bounds(candidate) {
                    marks.push(facts.push_flow_guard(&bound, true));
                }
            }
            _ => {}
        }
    }
    for mark in marks.into_iter().rev() {
        facts.pop_guards(mark);
    }
    true
}

impl KernelPrinter<'_> {
    pub(super) fn loop_word_invariants(&mut self, body: &[Stmt]) -> Vec<Expr> {
        let mut vars = BTreeSet::new();
        assigned(body, &mut vars);
        let mut result = Vec::new();
        // Do not let a large kernel turn per-candidate induction into
        // unbounded quadratic work. Exhaustion merely forgoes optimization.
        let mut budget = 16_384;
        for var in vars.into_iter().take(32) {
            if budget == 0 {
                break;
            }
            if self.var_types.get(&var) != Some(&Ty::I64) {
                continue;
            }
            if !self
                .facts
                .proven_in(&Expr::Var(var), i128::from(i32::MIN), i128::from(i32::MAX))
            {
                continue;
            }
            if !charge_scan(body, &mut budget) {
                break;
            }
            let snapshot = self.facts.snapshot_flow();
            self.facts.invalidate_assigned_in(body);
            for bound in bounds(var) {
                self.facts.push_flow_guard(&bound, true);
            }
            let valid = prove_writes(&mut self.facts, body, var, &mut budget);
            self.facts.restore_flow(snapshot);
            if valid {
                result.extend(bounds(var));
            }
        }
        result
    }
}
