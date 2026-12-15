//! Speculate only cheap, non-faulting scalar branch arms.

use super::*;
use radix_kir::types::Type;

// Limit the combined amount of work executed unconditionally.
const MAX_COST: usize = 8;

pub(super) fn convert(
    block: Block,
    declared: &HashMap<VarId, Type>,
    counts: &HashMap<VarId, u32>,
    params: &[Param],
) -> Block {
    let mut reads = HashMap::new();
    collect_read_counts(&block, &mut reads);
    let mut vars: HashMap<_, _> = declared
        .iter()
        .filter_map(|(v, ty)| match ty {
            Type::Scalar(ty) => Some((*v, *ty)),
            _ => None,
        })
        .collect();
    let mut inferred_counts = HashMap::new();
    let mut values = HashMap::new();
    let mut ignored = HashMap::new();
    collect_definitions(&block, &mut inferred_counts, &mut values, &mut ignored);
    loop {
        let before = vars.len();
        for (var, value) in &values {
            if inferred_counts.get(var) == Some(&1)
                && !vars.contains_key(var)
                && safe_cost(value, params, &vars).is_some()
                && let Some(ty) = infer_scalar(value, params, &vars)
            {
                vars.insert(*var, ty);
            }
        }
        if vars.len() == before {
            break;
        }
    }
    convert_inner(
        block,
        declared,
        counts,
        &reads,
        params,
        &vars,
        &HashSet::new(),
    )
    .0
}

fn convert_inner(
    block: Block,
    declared: &HashMap<VarId, Type>,
    counts: &HashMap<VarId, u32>,
    reads: &HashMap<VarId, usize>,
    params: &[Param],
    vars: &HashMap<VarId, ScalarType>,
    entry: &HashSet<VarId>,
) -> (Block, HashSet<VarId>) {
    let mut initialized = entry.clone();
    let mut out = Vec::new();
    for stmt in block {
        match stmt {
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let (then_block, then_init) = convert_inner(
                    then_block,
                    declared,
                    counts,
                    reads,
                    params,
                    vars,
                    &initialized,
                );
                let (else_block, else_init) = convert_inner(
                    else_block,
                    declared,
                    counts,
                    reads,
                    params,
                    vars,
                    &initialized,
                );
                if let Some(replacement) = diamond(
                    &cond,
                    &then_block,
                    &else_block,
                    declared,
                    counts,
                    reads,
                    params,
                    vars,
                    &initialized,
                ) {
                    out.extend(replacement);
                } else {
                    out.push(Stmt::If {
                        cond,
                        then_block,
                        else_block,
                    });
                }
                initialized = then_init.intersection(&else_init).copied().collect();
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            } => {
                let mut loop_entry = initialized.clone();
                loop_entry.insert(var);
                let (body, _) =
                    convert_inner(body, declared, counts, reads, params, vars, &loop_entry);
                out.push(Stmt::For {
                    var,
                    from,
                    to,
                    step,
                    law,
                    body,
                });
            }
            Stmt::Loop { body } => {
                let (body, _) =
                    convert_inner(body, declared, counts, reads, params, vars, &initialized);
                out.push(Stmt::Loop { body });
            }
            other => {
                if let Stmt::Let { var, .. } | Stmt::Assign { var, .. } = &other {
                    initialized.insert(*var);
                }
                out.push(other);
            }
        }
    }
    (out, initialized)
}

fn diamond(
    cond: &Expr,
    a: &Block,
    b: &Block,
    declared: &HashMap<VarId, Type>,
    counts: &HashMap<VarId, u32>,
    reads: &HashMap<VarId, usize>,
    params: &[Param],
    vars: &HashMap<VarId, ScalarType>,
    initialized: &HashSet<VarId>,
) -> Option<Block> {
    let (Stmt::Assign { var, value: av }, al) = a.split_last()? else {
        return None;
    };
    let (
        Stmt::Assign {
            var: bv,
            value: bv_value,
        },
        bl,
    ) = b.split_last()?
    else {
        return None;
    };
    if var != bv
        || !matches!(declared.get(var), Some(Type::Scalar(_)))
        || infer_scalar(av, params, vars).is_none()
        || infer_scalar(av, params, vars) != infer_scalar(bv_value, params, vars)
    {
        return None;
    }
    let mut cost = 0;
    let mut locals = HashSet::new();
    let mut arm_reads = HashMap::new();
    collect_read_counts(a, &mut arm_reads);
    collect_read_counts(b, &mut arm_reads);
    let mut available = initialized.clone();
    for stmt in al.iter().chain(bl) {
        let (local, value) = match stmt {
            Stmt::Let { var, value } => (var, value),
            Stmt::Assign { var, value } if matches!(declared.get(var), Some(Type::Scalar(_))) => {
                (var, value)
            }
            _ => return None,
        };
        if local == var
            || counts.get(local) != Some(&1)
            || !locals.insert(*local)
            || reads.get(local) != arm_reads.get(local)
        {
            return None;
        }
        if !all_initialized(value, &available) {
            return None;
        }
        available.insert(*local);
        cost += 1 + safe_cost(value, params, vars)?;
    }
    if !all_initialized(av, &available) || !all_initialized(bv_value, &available) {
        return None;
    }
    cost += safe_cost(av, params, vars)? + safe_cost(bv_value, params, vars)?;
    if cost > MAX_COST || locals.iter().any(|v| reads_var(cond, *v)) {
        return None;
    }
    // Branch-local bindings may not be referenced by the opposite arm. In
    // particular, moving them must not make an uninitialized read executable.
    let a_locals: HashSet<_> = al
        .iter()
        .filter_map(|s| match s {
            Stmt::Let { var, .. } | Stmt::Assign { var, .. } => Some(*var),
            _ => None,
        })
        .collect();
    let b_locals: HashSet<_> = bl
        .iter()
        .filter_map(|s| match s {
            Stmt::Let { var, .. } | Stmt::Assign { var, .. } => Some(*var),
            _ => None,
        })
        .collect();
    for v in &a_locals {
        if bl.iter().any(|s| matches!(s, Stmt::Let { value, .. } | Stmt::Assign { value, .. } if reads_var(value, *v))) || reads_var(bv_value, *v) { return None; }
    }
    for v in &b_locals {
        if al.iter().any(|s| matches!(s, Stmt::Let { value, .. } | Stmt::Assign { value, .. } if reads_var(value, *v))) || reads_var(av, *v) { return None; }
    }
    let mut out = al.to_vec();
    out.extend_from_slice(bl);
    out.push(Stmt::Assign {
        var: *var,
        value: Expr::Select {
            cond: Box::new(cond.clone()),
            then: Box::new(av.clone()),
            otherwise: Box::new(bv_value.clone()),
        },
    });
    Some(out)
}

fn all_initialized(expr: &Expr, available: &HashSet<VarId>) -> bool {
    (!matches!(expr, Expr::Var(v) if !available.contains(v)))
        && expr
            .children()
            .into_iter()
            .all(|child| all_initialized(child, available))
}

fn safe_cost(expr: &Expr, params: &[Param], vars: &HashMap<VarId, ScalarType>) -> Option<usize> {
    let own = match expr {
        Expr::Const(_) => 0,
        Expr::Var(_) | Expr::ScalarOf(_) | Expr::FieldOf { .. }
            if infer_scalar(expr, params, vars).is_some() =>
        {
            0
        }
        Expr::Unary(UnaryOp::Not | UnaryOp::BitNot, _)
        | Expr::Compare(..)
        | Expr::Bitcast { .. } => 1,
        Expr::Select { .. } if infer_scalar(expr, params, vars).is_some() => 1,
        Expr::Arith(
            ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor | ArithOp::And | ArithOp::Or,
            ..,
        ) => 1,
        Expr::Unary(UnaryOp::Neg, _)
        | Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul, ..)
            if infer_scalar(expr, params, vars).is_some_and(|ty| ty.is_float()) =>
        {
            1
        }
        _ => return None,
    };
    expr.children().into_iter().try_fold(own, |sum, child| {
        Some(sum + safe_cost(child, params, vars)?)
    })
}
