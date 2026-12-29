//! Bounded substitution for the straight-line parts of a KIR proof.
//! Bindings must be expanded at assignment time, so later reassignment cannot
//! retroactively change a previous value.
use radix_kir::{Expr, Place, VarId};
use std::collections::HashMap;

pub type Env = HashMap<VarId, Expr>;

pub fn expand(expr: &Expr, env: &Env, leaves: &[VarId]) -> Option<Expr> {
    fn go(e: &Expr, env: &Env, leaves: &[VarId], budget: &mut usize) -> Option<Expr> {
        *budget = budget.checked_sub(1)?;
        Some(match e {
            Expr::Var(v) if leaves.contains(v) => e.clone(),
            Expr::Var(v) => {
                let value = env.get(v)?;
                charge(value, budget)?;
                value.clone()
            }
            Expr::Const(_)
            | Expr::ScalarOf(_)
            | Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_) => e.clone(),
            Expr::Unary(op, a) => Expr::Unary(*op, Box::new(go(a, env, leaves, budget)?)),
            Expr::Arith(op, a, b) => Expr::Arith(
                *op,
                Box::new(go(a, env, leaves, budget)?),
                Box::new(go(b, env, leaves, budget)?),
            ),
            Expr::Compare(op, a, b) => Expr::Compare(
                *op,
                Box::new(go(a, env, leaves, budget)?),
                Box::new(go(b, env, leaves, budget)?),
            ),
            Expr::Select {
                cond,
                then,
                otherwise,
            } => Expr::Select {
                cond: Box::new(go(cond, env, leaves, budget)?),
                then: Box::new(go(then, env, leaves, budget)?),
                otherwise: Box::new(go(otherwise, env, leaves, budget)?),
            },
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } => Expr::Convert {
                value: Box::new(go(value, env, leaves, budget)?),
                to: *to,
                policy: *policy,
                rounding: *rounding,
            },
            Expr::Load {
                from: Place::Buffer { param, index },
                width,
                align,
            } => Expr::Load {
                from: Place::Buffer {
                    param: param.clone(),
                    index: Box::new(go(index, env, leaves, budget)?),
                },
                width: *width,
                align: *align,
            },
            _ => return None,
        })
    }
    go(expr, env, leaves, &mut 1024)
}

fn charge(expr: &Expr, budget: &mut usize) -> Option<()> {
    let mut pending = vec![(expr, 0usize)];
    while let Some((e, depth)) = pending.pop() {
        if depth > 128 {
            return None;
        }
        *budget = budget.checked_sub(1)?;
        match e {
            Expr::Var(_)
            | Expr::Const(_)
            | Expr::ScalarOf(_)
            | Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_) => {}
            Expr::Unary(_, a) | Expr::Convert { value: a, .. } => pending.push((a, depth + 1)),
            Expr::Arith(_, a, b) | Expr::Compare(_, a, b) => {
                pending.push((a, depth + 1));
                pending.push((b, depth + 1));
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                pending.push((cond, depth + 1));
                pending.push((then, depth + 1));
                pending.push((otherwise, depth + 1));
            }
            Expr::Load {
                from: Place::Buffer { index, .. },
                ..
            } => pending.push((index, depth + 1)),
            _ => return None,
        }
    }
    Some(())
}
