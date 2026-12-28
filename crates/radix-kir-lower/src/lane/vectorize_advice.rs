//! Decline diagnosis for `vectorize.rs`: identifies counted-loop walks over
//! scalar buffers that stayed scalar and records the specific reason.

use super::{
    Env, ReadFacts, Summary, UNROLL_BODY_STATEMENTS, body_has_nested_loop, body_statements,
    header_pure, invariant, may_exit, summarize,
};
use radix_kir::ir::{ArithOp, CompareOp, Constant, Place, UnaryOp};
use radix_kir::types::AccessWidth;
use radix_kir::{Block, Expr, ScalarType, Stmt, Type, VarId};
use std::collections::{HashMap, HashSet};

/// Reason a counted loop's unit-stride scalar buffer walk declined vector load widening.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VectorizeDeclineReason {
    /// Loop body exceeds the vector unroll statement budget.
    BodyTooLarge,
    /// Loop body contains a nested loop.
    NestedLoop,
    /// Loop header mutates external state, has a non-empty `else`, or uses a loop-variant bound.
    HeaderSideEffect,
    /// Buffer is also written inside the loop.
    StoredInLoop,
    /// An earlier `return` or `fault` inside the loop body precedes the load.
    ExitBeforeLoad,
    /// Bounds analysis could not prove every loop read in range.
    UnprovenBounds,
    /// Buffer alignment or base offset does not satisfy the vector load width.
    UnalignedBuffer,
    /// Counted walk steps by a stride other than `+1`.
    NonUnitStride,
    /// Index expression or loop body pattern does not match a vectorizable unit-stride walk.
    UnsupportedAccessPattern,
}

impl VectorizeDeclineReason {
    /// Machine-readable diagnostic argument slug.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BodyTooLarge => "body-too-large",
            Self::NestedLoop => "nested-loop",
            Self::HeaderSideEffect => "header-side-effect",
            Self::StoredInLoop => "stored-in-loop",
            Self::ExitBeforeLoad => "exit-before-load",
            Self::UnprovenBounds => "unproven-bounds",
            Self::UnalignedBuffer => "unaligned-buffer",
            Self::NonUnitStride => "non-unit-stride",
            Self::UnsupportedAccessPattern => "unsupported-access-pattern",
        }
    }
}

/// One declined unit-stride vectorization candidate recorded during KIR vectorization.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct DeclinedVectorization {
    pub buffer: String,
    pub reason: VectorizeDeclineReason,
}

struct CountedLoop<'a> {
    counter: VarId,
    iter_stmts: &'a [Stmt],
    header_has_side_effect: bool,
    step_is_unit: bool,
}

#[allow(
    clippy::too_many_arguments,
    reason = "loop decline diagnosis inspects context tables without copying them"
)]
pub(super) fn diagnose_loop_declines(
    before: &[Stmt],
    body: &Block,
    splittable: bool,
    wide: Option<&Stmt>,
    pair: Option<&Stmt>,
    facts: &ReadFacts,
    elems: &HashMap<String, ScalarType>,
    var_types: &HashMap<VarId, Type>,
    out: &mut Vec<DeclinedVectorization>,
) {
    let mut vectorized = HashSet::new();
    if let Some(stmt) = wide {
        collect_vectorized_buffers(stmt, &mut vectorized);
    }
    if let Some(stmt) = pair {
        collect_vectorized_buffers(stmt, &mut vectorized);
    }
    if !has_unvectorized_scalar_load(body, elems, &vectorized) {
        return;
    }
    let mut summary = Summary::default();
    if !summarize(body, &mut summary) {
        return;
    }
    let Some(counted) = inspect_counted_loop(before, body, &summary, var_types) else {
        return;
    };
    let nested = !splittable && body_has_nested_loop(body);
    let too_large = !splittable && !nested && body_statements(body) > UNROLL_BODY_STATEMENTS;

    let mut env = Env::default();
    let mut exited = false;
    for stmt in counted.iter_stmts {
        let mut loads = Vec::new();
        collect_stmt_scalar_loads(stmt, &mut loads);
        for (param, raw_index) in loads {
            if !elems.contains_key(&param) || vectorized.contains(&param) {
                continue;
            }
            let resolved = env.subst(&raw_index).unwrap_or_else(|| raw_index.clone());
            if !expr_mentions_var(&resolved, counted.counter)
                && !expr_mentions_var(&raw_index, counted.counter)
            {
                continue;
            }
            let reason = if counted.header_has_side_effect {
                VectorizeDeclineReason::HeaderSideEffect
            } else if nested {
                VectorizeDeclineReason::NestedLoop
            } else if too_large {
                VectorizeDeclineReason::BodyTooLarge
            } else if !counted.step_is_unit {
                VectorizeDeclineReason::NonUnitStride
            } else if summary.stored.contains(&param) {
                VectorizeDeclineReason::StoredInLoop
            } else if matches!(raw_index, Expr::Var(v) if !facts.is_proven(&param, v)) {
                VectorizeDeclineReason::UnprovenBounds
            } else if exited {
                VectorizeDeclineReason::ExitBeforeLoad
            } else {
                classify_decline_reason(&resolved, &summary, counted.counter)
            };
            let entry = DeclinedVectorization {
                buffer: param,
                reason,
            };
            if !out.contains(&entry) {
                out.push(entry);
            }
        }
        if may_exit(stmt) {
            exited = true;
        }
        update_env(&mut env, stmt, &summary, counted.counter);
    }
}

fn collect_vectorized_buffers(stmt: &Stmt, out: &mut HashSet<String>) {
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => {
            collect_expr_vector_loads(value, out);
        }
        Stmt::Store { target, value, .. } => {
            collect_expr_vector_loads(target.index(), out);
            collect_expr_vector_loads(value, out);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            collect_expr_vector_loads(cond, out);
            for inner in then_block.iter().chain(else_block) {
                collect_vectorized_buffers(inner, out);
            }
        }
        Stmt::Loop { body } | Stmt::For { body, .. } => {
            for inner in body {
                collect_vectorized_buffers(inner, out);
            }
        }
        _ => {}
    }
}

fn collect_expr_vector_loads(expr: &Expr, out: &mut HashSet<String>) {
    if let Expr::Load {
        from: Place::Buffer { param, .. },
        width: AccessWidth::W2 | AccessWidth::W4,
        ..
    } = expr
    {
        out.insert(param.clone());
    }
    for child in expr.children() {
        collect_expr_vector_loads(child, out);
    }
}

fn has_unvectorized_scalar_load(
    block: &Block,
    elems: &HashMap<String, ScalarType>,
    vectorized: &HashSet<String>,
) -> bool {
    let mut loads = Vec::new();
    for stmt in block {
        collect_stmt_scalar_loads(stmt, &mut loads);
    }
    loads
        .into_iter()
        .any(|(param, _)| elems.contains_key(&param) && !vectorized.contains(&param))
}

fn collect_stmt_scalar_loads(stmt: &Stmt, out: &mut Vec<(String, Expr)>) {
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => {
            collect_expr_scalar_loads(value, out);
        }
        Stmt::Store { target, value, .. } => {
            collect_expr_scalar_loads(target.index(), out);
            collect_expr_scalar_loads(value, out);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            collect_expr_scalar_loads(cond, out);
            for inner in then_block.iter().chain(else_block) {
                collect_stmt_scalar_loads(inner, out);
            }
        }
        _ => {}
    }
}

fn collect_expr_scalar_loads(expr: &Expr, out: &mut Vec<(String, Expr)>) {
    if let Expr::Load {
        from: Place::Buffer { param, index },
        width: AccessWidth::W1,
        ..
    } = expr
    {
        out.push((param.clone(), (**index).clone()));
    }
    for child in expr.children() {
        collect_expr_scalar_loads(child, out);
    }
}

fn inspect_counted_loop<'a>(
    before: &[Stmt],
    body: &'a Block,
    summary: &Summary,
    var_types: &HashMap<VarId, Type>,
) -> Option<CountedLoop<'a>> {
    let mut header_env = Env::default();
    let mut defined = HashSet::new();
    let mut header_has_side_effect = false;
    let mut guard_idx = None;

    for (idx, stmt) in body.iter().enumerate() {
        match stmt {
            Stmt::Let { var, value } => {
                let resolved = header_env.subst(value).unwrap_or_else(|| value.clone());
                header_env.values.insert(*var, resolved);
                defined.insert(*var);
            }
            Stmt::Assign { var, value } => {
                let resolved = header_env.subst(value).unwrap_or_else(|| value.clone());
                header_env.values.insert(*var, resolved);
                // A single bool-typed assignment used solely as the header guard temp is
                // lowered from MIR branch condition temps and is not a loop-header side effect.
                if var_types.get(var) != Some(&Type::Scalar(ScalarType::Bool)) {
                    header_has_side_effect = true;
                }
            }
            Stmt::If { .. } => {
                guard_idx = Some(idx);
                break;
            }
            _ => return None,
        }
    }

    let guard_idx = guard_idx?;
    let Stmt::If {
        cond,
        then_block,
        else_block,
    } = &body[guard_idx]
    else {
        return None;
    };
    let (break_on_true, raw_iter_stmts) = if then_block.as_slice() == [Stmt::Break] {
        if !else_block.is_empty() {
            header_has_side_effect = true;
        }
        (true, &body[guard_idx + 1..])
    } else if else_block.as_slice() == [Stmt::Break] && guard_idx + 1 == body.len() {
        (false, then_block.as_slice())
    } else {
        return None;
    };

    let resolved_cond = header_env.subst(cond).unwrap_or_else(|| cond.clone());
    let (counter, end_expr) = extract_counter_and_bound(&resolved_cond, break_on_true)?;
    if var_types.get(&counter) != Some(&Type::Scalar(ScalarType::I64)) {
        return None;
    }

    let (iter_end, step_is_unit) = inspect_tail_step(before, raw_iter_stmts, counter)?;
    for stmt in &body[..guard_idx] {
        if let Stmt::Let { value, .. } | Stmt::Assign { value, .. } = stmt
            && !header_pure(value, summary, counter, &defined)
        {
            header_has_side_effect = true;
        }
    }
    if !header_pure(&resolved_cond, summary, counter, &defined)
        || !invariant(&end_expr, summary, counter)
    {
        header_has_side_effect = true;
    }

    Some(CountedLoop {
        counter,
        iter_stmts: &raw_iter_stmts[..iter_end],
        header_has_side_effect,
        step_is_unit,
    })
}

fn extract_counter_and_bound(cond: &Expr, break_on_true: bool) -> Option<(VarId, Expr)> {
    let cmp = match (cond, break_on_true) {
        (Expr::Unary(UnaryOp::Not, inner), true) => inner.as_ref(),
        (Expr::Compare(_, _, _), true | false) => cond,
        _ => return None,
    };
    let Expr::Compare(op, lhs, rhs) = cmp else {
        return None;
    };
    match (op, lhs.as_ref(), rhs.as_ref()) {
        (CompareOp::Lt | CompareOp::Le | CompareOp::Ge | CompareOp::Gt, Expr::Var(v), bound)
        | (CompareOp::Lt | CompareOp::Le | CompareOp::Ge | CompareOp::Gt, bound, Expr::Var(v)) => {
            Some((*v, bound.clone()))
        }
        _ => None,
    }
}

fn inspect_tail_step(before: &[Stmt], body: &[Stmt], counter: VarId) -> Option<(usize, bool)> {
    if body.is_empty() {
        return None;
    }
    let last_idx = body.len() - 1;
    let Stmt::Assign { var, value } = &body[last_idx] else {
        return None;
    };
    if *var != counter {
        return None;
    }

    let mut before_consts = HashMap::new();
    for stmt in before {
        match stmt {
            Stmt::Let {
                var: v,
                value: Expr::Const(Constant::Int { value: n, .. }),
            }
            | Stmt::Assign {
                var: v,
                value: Expr::Const(Constant::Int { value: n, .. }),
            } => {
                before_consts.insert(*v, *n);
            }
            _ => {}
        }
    }

    let mut tail_env = HashMap::new();
    let mut step_start = last_idx;
    for idx in (0..last_idx).rev() {
        match &body[idx] {
            Stmt::Let { var: v, value: val } | Stmt::Assign { var: v, value: val }
                if *v != counter && !tail_env.contains_key(v) =>
            {
                if expr_mentions_var(value, *v)
                    || tail_env.values().any(|e| expr_mentions_var(e, *v))
                {
                    tail_env.insert(*v, val.clone());
                    step_start = idx;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }

    let mut step_expr = value.clone();
    for _ in 0..4 {
        if let Expr::Var(v) = step_expr
            && let Some(next) = tail_env.get(&v)
        {
            step_expr = next.clone();
        } else {
            break;
        }
    }
    let Expr::Arith(ArithOp::Add | ArithOp::WrapAdd, lhs, rhs) = step_expr else {
        return None;
    };
    let delta = if matches!(lhs.as_ref(), Expr::Var(v) if *v == counter) {
        rhs.as_ref()
    } else if matches!(rhs.as_ref(), Expr::Var(v) if *v == counter) {
        lhs.as_ref()
    } else {
        return None;
    };
    let step_is_unit = match delta {
        Expr::Const(Constant::Int { value: 1, .. }) => true,
        Expr::Var(v) => before_consts.get(v) == Some(&1),
        _ => false,
    };
    Some((step_start, step_is_unit))
}

fn update_env(env: &mut Env, stmt: &Stmt, summary: &Summary, counter: VarId) {
    match stmt {
        Stmt::Let { var, value } => {
            if *var != counter && summary.assigns.get(var).copied().unwrap_or(0) <= 1 {
                let resolved = env.subst(value).unwrap_or_else(|| value.clone());
                env.values.insert(*var, resolved);
            }
        }
        Stmt::Assign { var, value } => {
            if *var != counter && summary.assigns.get(var).copied().unwrap_or(0) <= 1 {
                let resolved = env.subst(value).unwrap_or_else(|| value.clone());
                env.values.insert(*var, resolved);
            } else {
                env.values.remove(var);
            }
        }
        _ => {}
    }
}

fn expr_mentions_var(expr: &Expr, target: VarId) -> bool {
    matches!(expr, Expr::Var(v) if *v == target)
        || expr
            .children()
            .into_iter()
            .any(|child| expr_mentions_var(child, target))
}

#[derive(Clone, Copy)]
enum LinearStride {
    Invariant,
    Affine(i128),
    NonAffine,
}

fn classify_decline_reason(
    expr: &Expr,
    summary: &Summary,
    counter: VarId,
) -> VectorizeDeclineReason {
    match linear_stride(expr, summary, counter) {
        LinearStride::Affine(1) | LinearStride::NonAffine => {
            VectorizeDeclineReason::UnsupportedAccessPattern
        }
        LinearStride::Affine(_) => VectorizeDeclineReason::NonUnitStride,
        LinearStride::Invariant => VectorizeDeclineReason::UnsupportedAccessPattern,
    }
}

fn linear_stride(expr: &Expr, summary: &Summary, counter: VarId) -> LinearStride {
    if invariant(expr, summary, counter) {
        return LinearStride::Invariant;
    }
    match expr {
        Expr::Var(v) if *v == counter => LinearStride::Affine(1),
        Expr::Arith(ArithOp::Add | ArithOp::WrapAdd, a, b) => {
            match (
                linear_stride(a, summary, counter),
                linear_stride(b, summary, counter),
            ) {
                (LinearStride::Affine(s), LinearStride::Invariant)
                | (LinearStride::Invariant, LinearStride::Affine(s)) => LinearStride::Affine(s),
                (LinearStride::Affine(sa), LinearStride::Affine(sb)) => sa
                    .checked_add(sb)
                    .map_or(LinearStride::NonAffine, LinearStride::Affine),
                _ => LinearStride::NonAffine,
            }
        }
        Expr::Arith(ArithOp::Sub | ArithOp::WrapSub, a, b) => {
            match (
                linear_stride(a, summary, counter),
                linear_stride(b, summary, counter),
            ) {
                (LinearStride::Affine(s), LinearStride::Invariant) => LinearStride::Affine(s),
                (LinearStride::Invariant, LinearStride::Affine(s)) => s
                    .checked_neg()
                    .map_or(LinearStride::NonAffine, LinearStride::Affine),
                (LinearStride::Affine(sa), LinearStride::Affine(sb)) => sa
                    .checked_sub(sb)
                    .map_or(LinearStride::NonAffine, LinearStride::Affine),
                _ => LinearStride::NonAffine,
            }
        }
        Expr::Arith(ArithOp::Mul | ArithOp::WrapMul, a, b) => match (a.as_ref(), b.as_ref()) {
            (Expr::Const(Constant::Int { value: k, .. }), other)
            | (other, Expr::Const(Constant::Int { value: k, .. })) => {
                match linear_stride(other, summary, counter) {
                    LinearStride::Affine(s) => s
                        .checked_mul(*k)
                        .map_or(LinearStride::NonAffine, LinearStride::Affine),
                    LinearStride::Invariant => LinearStride::Invariant,
                    LinearStride::NonAffine => LinearStride::NonAffine,
                }
            }
            _ => LinearStride::NonAffine,
        },
        _ => LinearStride::NonAffine,
    }
}
