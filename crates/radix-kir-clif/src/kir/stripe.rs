//! Per-row lane-stripe proof for CPU kernel loads.
//!
//! When every store to a buffer or scratch row in a linear lane stage lands inside
//! `[offset + lane * stride, offset + (lane + 1) * stride)`, no other lane can write into this
//! lane's stripe. A load from that row whose runtime index falls inside this lane's own stripe
//! must therefore read the row's private scratch (seeing this lane's own earlier writes, or the
//! seeded snapshot if unwritten), while a load outside that stripe reads the launch snapshot.

use radix_kir::ir::{
    ArithOp, Block as KirBlock, CompareOp, Constant, Expr, MemorySpace, Place, Stmt, StorePolicy,
    UnaryOp, VarId,
};
use radix_kir::lane_expr;
use radix_kir::types::AccessWidth;
use radix_kir::{ScalarType, Size, Stage, StageSpan};
use std::collections::{HashMap, HashSet};

/// Affine interval of an index expression relative to the linear lane position:
/// `lane_coeff * lane + c`, with `c in [const_min, const_max]`.
#[derive(Clone, Copy)]
struct StripeTerm {
    lane_coeff: i128,
    const_min: i128,
    const_max: i128,
}

struct RowExtent {
    stride: i128,
    min_lo: i128,
    max_hi: i128,
}

/// Prove `(stride, offset)` for every `Buffer` or `Scratch` row whose stores all stay inside
/// `[offset + lane * stride, offset + (lane + 1) * stride)`.
pub(super) fn row_stripes(stage: &Stage) -> HashMap<(MemorySpace, String), (i64, i64)> {
    let Some(kernel) = stage.kernel() else {
        return HashMap::new();
    };
    if stage.launch.workgroup[1..]
        .iter()
        .chain(&stage.launch.grid[1..])
        .any(|s| s.literal() != Ok(Some(1)))
    {
        return HashMap::new();
    }
    let window = match &stage.span {
        StageSpan::SplitLanes { range, .. } => Some(range.as_str()),
        _ => None,
    };

    let mut rows: HashMap<(MemorySpace, String), Option<RowExtent>> = HashMap::new();
    let mut active_aliases = HashMap::new();
    let mut loop_bounds = HashMap::new();
    let mut recent_assigns = HashMap::new();
    scan_block(
        &kernel.body,
        stage,
        window,
        &mut active_aliases,
        &mut loop_bounds,
        &mut recent_assigns,
        &mut rows,
    );

    let mut out = HashMap::new();
    for (key, extent) in rows {
        let Some(ext) = extent else {
            continue;
        };
        let offset = if ext.min_lo >= 0 && ext.max_hi <= ext.stride {
            0
        } else {
            ext.min_lo
        };
        let (Ok(stride), Ok(offset)) = (i64::try_from(ext.stride), i64::try_from(offset)) else {
            continue;
        };
        out.insert(key, (stride, offset));
    }
    out
}

fn row_key(place: &Place) -> Option<(MemorySpace, String)> {
    match place {
        Place::Buffer { param, .. } => Some((MemorySpace::Global, param.clone())),
        Place::Scratch { name, .. } => Some((MemorySpace::Scratch, name.clone())),
        Place::Shared { .. } | Place::Private { .. } => None,
    }
}

fn scan_block(
    block: &[Stmt],
    stage: &Stage,
    window: Option<&str>,
    active_aliases: &mut HashMap<VarId, Expr>,
    loop_bounds: &mut HashMap<VarId, (i128, i128)>,
    recent_assigns: &mut HashMap<VarId, i128>,
    rows: &mut HashMap<(MemorySpace, String), Option<RowExtent>>,
) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                active_aliases.insert(*var, value.clone());
            }
            Stmt::Var { var, .. } => {
                evict_var(active_aliases, *var);
                recent_assigns.remove(var);
            }
            Stmt::Assign { var, value } => {
                if let Some(c) = const_int(value, active_aliases) {
                    recent_assigns.insert(*var, c);
                } else {
                    recent_assigns.remove(var);
                }
                evict_var(active_aliases, *var);
                // MIR assigns the lane expression to a mutable slot. Track only
                // self-contained lane expressions, not aliases of mutable slots.
                if stage.launch.workgroup[0].literal().ok().flatten().is_some()
                    && !contains_var(value)
                    && lane_expr::lane(value, false, stage, window, active_aliases)
                {
                    active_aliases.insert(*var, value.clone());
                }
            }
            Stmt::Store { target, width, .. } => {
                let Some(key) = row_key(target) else {
                    continue;
                };
                let width = i128::from(width.lanes());
                let valid = stripe_term(
                    target.index(),
                    stage,
                    window,
                    active_aliases,
                    loop_bounds,
                    256,
                )
                .and_then(|term| {
                    (term.lane_coeff > 0).then_some(())?;
                    let hi = term.const_max.checked_add(width)?;
                    (hi.checked_sub(term.const_min)? <= term.lane_coeff).then_some((
                        term.lane_coeff,
                        term.const_min,
                        hi,
                    ))
                });
                match (rows.get_mut(&key), valid) {
                    (None, Some((stride, min_lo, max_hi))) => {
                        rows.insert(
                            key,
                            Some(RowExtent {
                                stride,
                                min_lo,
                                max_hi,
                            }),
                        );
                    }
                    (None, None) => {
                        rows.insert(key, None);
                    }
                    (Some(slot @ Some(_)), None) => {
                        *slot = None;
                    }
                    (Some(Some(ext)), Some((stride, min_lo, max_hi))) => {
                        let new_lo = ext.min_lo.min(min_lo);
                        let new_hi = ext.max_hi.max(max_hi);
                        if ext.stride == stride && new_hi - new_lo <= ext.stride {
                            ext.min_lo = new_lo;
                            ext.max_hi = new_hi;
                        } else {
                            rows.insert(key, None);
                        }
                    }
                    (Some(None), _) => {}
                }
            }
            Stmt::Atomic { target, result, .. } => {
                if let Some(key) = row_key(target) {
                    rows.insert(key, None);
                }
                if let Some(var) = result {
                    evict_var(active_aliases, *var);
                    recent_assigns.remove(var);
                }
            }
            Stmt::FragStore { to, .. } => {
                if let Some(key) = row_key(to) {
                    rows.insert(key, None);
                }
            }
            Stmt::Fold(fold) => {
                evict_var(active_aliases, fold.domain.index);
                evict_var(active_aliases, fold.result);
                recent_assigns.remove(&fold.domain.index);
                recent_assigns.remove(&fold.result);
            }
            Stmt::Scan(scan) => {
                evict_var(active_aliases, scan.domain.index);
                recent_assigns.remove(&scan.domain.index);
                if let Some(key) = row_key(&scan.output) {
                    rows.insert(key, None);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                let mut then_aliases = active_aliases.clone();
                let mut then_assigns = recent_assigns.clone();
                scan_block(
                    then_block,
                    stage,
                    window,
                    &mut then_aliases,
                    loop_bounds,
                    &mut then_assigns,
                    rows,
                );
                let mut else_aliases = active_aliases.clone();
                let mut else_assigns = recent_assigns.clone();
                scan_block(
                    else_block,
                    stage,
                    window,
                    &mut else_aliases,
                    loop_bounds,
                    &mut else_assigns,
                    rows,
                );
                recent_assigns.clear();
                evict_assigned_in(then_block, active_aliases);
                evict_assigned_in(else_block, active_aliases);
            }
            Stmt::For {
                var,
                from,
                to,
                body,
                ..
            } => {
                let bounds = const_int(from, active_aliases).zip(const_int(to, active_aliases));
                let added = (!assigns_var(body, *var))
                    .then_some(())
                    .and_then(|()| bounds)
                    .and_then(|(lo, hi)| (lo < hi).then_some((lo, hi - 1)));
                let prev = added.and_then(|pair| loop_bounds.insert(*var, pair));
                evict_var(active_aliases, *var);
                evict_assigned_in(body, active_aliases);
                recent_assigns.retain(|v, _| !assigns_var(body, *v));
                let mut body_aliases = active_aliases.clone();
                scan_block(
                    body,
                    stage,
                    window,
                    &mut body_aliases,
                    loop_bounds,
                    recent_assigns,
                    rows,
                );
                if added.is_some() {
                    if let Some(prev) = prev {
                        loop_bounds.insert(*var, prev);
                    } else {
                        loop_bounds.remove(var);
                    }
                }
                recent_assigns.clear();
            }
            Stmt::Loop { body } => {
                evict_assigned_in(body, active_aliases);
                if let Some((var, lo, hi, mut then_aliases, then_prefix)) =
                    counted_loop(body, active_aliases, recent_assigns)
                {
                    let prev = loop_bounds.insert(var, (lo, hi));
                    recent_assigns.retain(|v, _| !assigns_var(body, *v));
                    scan_block(
                        then_prefix,
                        stage,
                        window,
                        &mut then_aliases,
                        loop_bounds,
                        recent_assigns,
                        rows,
                    );
                    if let Some(prev) = prev {
                        loop_bounds.insert(var, prev);
                    } else {
                        loop_bounds.remove(&var);
                    }
                } else {
                    recent_assigns.retain(|v, _| !assigns_var(body, *v));
                    let mut body_aliases = active_aliases.clone();
                    scan_block(
                        body,
                        stage,
                        window,
                        &mut body_aliases,
                        loop_bounds,
                        recent_assigns,
                        rows,
                    );
                }
                recent_assigns.clear();
            }
            Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::Fault(_)
            | Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::TileMma { .. }
            | Stmt::Matmul2d { .. } => {}
        }
    }
}

/// Evict `var` and transitively any alias whose RHS references an evicted variable.
fn evict_var(active_aliases: &mut HashMap<VarId, Expr>, var: VarId) {
    let mut queue = vec![var];
    while let Some(target) = queue.pop() {
        active_aliases.remove(&target);
        let dependents: Vec<VarId> = active_aliases
            .iter()
            .filter_map(|(&k, expr)| expr_mentions_var(expr, target).then_some(k))
            .collect();
        for dep in dependents {
            if active_aliases.remove(&dep).is_some() {
                queue.push(dep);
            }
        }
    }
}

fn evict_assigned_in(block: &[Stmt], active_aliases: &mut HashMap<VarId, Expr>) {
    for stmt in block {
        match stmt {
            Stmt::Assign { var, .. } | Stmt::Var { var, .. } => evict_var(active_aliases, *var),
            Stmt::For { var, body, .. } => {
                evict_var(active_aliases, *var);
                evict_assigned_in(body, active_aliases);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                evict_assigned_in(then_block, active_aliases);
                evict_assigned_in(else_block, active_aliases);
            }
            Stmt::Loop { body } => evict_assigned_in(body, active_aliases),
            Stmt::Atomic {
                result: Some(var), ..
            } => evict_var(active_aliases, *var),
            Stmt::Fold(fold) => {
                evict_var(active_aliases, fold.domain.index);
                evict_var(active_aliases, fold.result);
            }
            Stmt::Scan(scan) => evict_var(active_aliases, scan.domain.index),
            _ => {}
        }
    }
}

fn contains_var(expr: &Expr) -> bool {
    matches!(expr, Expr::Var(_)) || expr.children().into_iter().any(contains_var)
}

fn expr_mentions_var(expr: &Expr, target: VarId) -> bool {
    matches!(expr, Expr::Var(id) if *id == target)
        || expr
            .children()
            .into_iter()
            .any(|child| expr_mentions_var(child, target))
}

/// Recognize a lowered counted loop: `var` initialized to `lo` before the loop,
/// `if var < hi { ...; var = var + step; } else { break; }` with `step > 0`.
fn counted_loop<'a>(
    body: &'a KirBlock,
    active_aliases: &HashMap<VarId, Expr>,
    recent_assigns: &HashMap<VarId, i128>,
) -> Option<(VarId, i128, i128, HashMap<VarId, Expr>, &'a [Stmt])> {
    let mut loop_aliases = active_aliases.clone();
    let mut iter = body.iter().peekable();
    while let Some(Stmt::Let { var, value }) = iter.peek() {
        loop_aliases.insert(*var, value.clone());
        iter.next();
    }
    let Some(Stmt::If {
        cond,
        then_block,
        else_block,
    }) = iter.next()
    else {
        return None;
    };
    if iter.next().is_some() || !matches!(else_block.as_slice(), [Stmt::Break]) {
        return None;
    }
    let Expr::Compare(op, lhs, rhs) = lane_expr::resolve(cond, &loop_aliases) else {
        return None;
    };
    let (var, hi_inclusive) = match (
        op,
        lane_expr::resolve(lhs, &loop_aliases),
        const_int(rhs, &loop_aliases),
    ) {
        (CompareOp::Lt, Expr::Var(var), Some(hi)) => (*var, hi.checked_sub(1)?),
        (CompareOp::Le, Expr::Var(var), Some(hi)) => (*var, hi),
        _ => return None,
    };
    let lo = *recent_assigns.get(&var)?;
    if lo > hi_inclusive {
        return None;
    }
    // Verify the only assignment to `var` in `then_block` is a trailing positive step `var + k`.
    let Some(Stmt::Assign {
        var: step_var,
        value: step_expr,
    }) = then_block.last()
    else {
        return None;
    };
    let then_prefix = &then_block[..then_block.len() - 1];
    if *step_var != var || assigns_var(then_prefix, var) {
        return None;
    }
    let mut step_aliases = loop_aliases.clone();
    collect_prefix_lets(then_prefix, &mut step_aliases);
    let Expr::Arith(ArithOp::Add, a, b) = lane_expr::resolve(step_expr, &step_aliases) else {
        return None;
    };
    let step_ok = match (
        lane_expr::resolve(a, &step_aliases),
        const_int(b, &step_aliases),
        const_int(a, &step_aliases),
        lane_expr::resolve(b, &step_aliases),
    ) {
        (Expr::Var(v), Some(s), _, _) if *v == var && s > 0 => true,
        (_, _, Some(s), Expr::Var(v)) if *v == var && s > 0 => true,
        _ => false,
    };
    step_ok.then_some((var, lo, hi_inclusive, loop_aliases, then_prefix))
}

fn collect_prefix_lets(block: &[Stmt], aliases: &mut HashMap<VarId, Expr>) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                aliases.insert(*var, value.clone());
            }
            Stmt::Var { var, .. } | Stmt::Assign { var, .. } => evict_var(aliases, *var),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                evict_assigned_in(then_block, aliases);
                evict_assigned_in(else_block, aliases);
            }
            Stmt::For { var, body, .. } => {
                evict_var(aliases, *var);
                evict_assigned_in(body, aliases);
            }
            Stmt::Loop { body } => evict_assigned_in(body, aliases),
            Stmt::Atomic {
                result: Some(var), ..
            } => evict_var(aliases, *var),
            Stmt::Fold(fold) => {
                evict_var(aliases, fold.domain.index);
                evict_var(aliases, fold.result);
            }
            Stmt::Scan(scan) => evict_var(aliases, scan.domain.index),
            _ => {}
        }
    }
}

fn assigns_var(block: &[Stmt], var: VarId) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Assign { var: target, .. } => *target == var,
        Stmt::For {
            var: target, body, ..
        } => *target == var || assigns_var(body, var),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => assigns_var(then_block, var) || assigns_var(else_block, var),
        Stmt::Loop { body } => assigns_var(body, var),
        Stmt::Atomic {
            result: Some(target),
            ..
        } => *target == var,
        Stmt::Fold(fold) => fold.domain.index == var || fold.result == var,
        Stmt::Scan(scan) => scan.domain.index == var,
        _ => false,
    })
}

fn const_int(expr: &Expr, aliases: &HashMap<VarId, Expr>) -> Option<i128> {
    match lane_expr::resolve(expr, aliases) {
        Expr::Const(Constant::Int { value, .. }) => Some(*value),
        Expr::Unary(UnaryOp::Neg, inner) => const_int(inner, aliases)?.checked_neg(),
        _ => None,
    }
}

fn stripe_term(
    expr: &Expr,
    stage: &Stage,
    window: Option<&str>,
    aliases: &HashMap<VarId, Expr>,
    loop_bounds: &HashMap<VarId, (i128, i128)>,
    depth: usize,
) -> Option<StripeTerm> {
    if depth == 0 {
        return None;
    }
    let resolved = lane_expr::resolve(expr, aliases);
    if lane_expr::lane(resolved, false, stage, window, aliases)
        || (window.is_none()
            && stage.launch.workgroup[0].literal() == Ok(Some(1))
            && matches!(resolved, Expr::GroupId(radix_kir::ir::Axis::X)))
    {
        return Some(StripeTerm {
            lane_coeff: 1,
            const_min: 0,
            const_max: 0,
        });
    }
    match resolved {
        Expr::Const(Constant::Int { value, .. }) => Some(StripeTerm {
            lane_coeff: 0,
            const_min: *value,
            const_max: *value,
        }),
        Expr::Var(id) => loop_bounds.get(id).map(|&(lo, hi)| StripeTerm {
            lane_coeff: 0,
            const_min: lo,
            const_max: hi,
        }),
        // A loop variable reaches an index as `convert(j, U64)`; a
        // non-negative term converts without wrapping, so it keeps its
        // interval. A term that can be negative would wrap and proves nothing.
        Expr::Convert {
            value,
            to: ScalarType::U64,
            policy: StorePolicy::Plain,
            ..
        } => {
            let term = stripe_term(value, stage, window, aliases, loop_bounds, depth - 1)?;
            (term.const_min >= 0).then_some(term)
        }
        Expr::Unary(UnaryOp::Neg, inner) => {
            let term = stripe_term(inner, stage, window, aliases, loop_bounds, depth - 1)?;
            Some(StripeTerm {
                lane_coeff: term.lane_coeff.checked_neg()?,
                const_min: term.const_max.checked_neg()?,
                const_max: term.const_min.checked_neg()?,
            })
        }
        Expr::Arith(op, a, b) => match op {
            ArithOp::Add => {
                let left = stripe_term(a, stage, window, aliases, loop_bounds, depth - 1)?;
                let right = stripe_term(b, stage, window, aliases, loop_bounds, depth - 1)?;
                Some(StripeTerm {
                    lane_coeff: left.lane_coeff.checked_add(right.lane_coeff)?,
                    const_min: left.const_min.checked_add(right.const_min)?,
                    const_max: left.const_max.checked_add(right.const_max)?,
                })
            }
            ArithOp::Sub => {
                let left = stripe_term(a, stage, window, aliases, loop_bounds, depth - 1)?;
                let right = stripe_term(b, stage, window, aliases, loop_bounds, depth - 1)?;
                Some(StripeTerm {
                    lane_coeff: left.lane_coeff.checked_sub(right.lane_coeff)?,
                    const_min: left.const_min.checked_sub(right.const_max)?,
                    const_max: left.const_max.checked_sub(right.const_min)?,
                })
            }
            ArithOp::Mul => {
                let left = stripe_term(a, stage, window, aliases, loop_bounds, depth - 1)?;
                let right = stripe_term(b, stage, window, aliases, loop_bounds, depth - 1)?;
                if left.lane_coeff == 0 && left.const_min == left.const_max {
                    scale_term(right, left.const_min)
                } else if right.lane_coeff == 0 && right.const_min == right.const_max {
                    scale_term(left, right.const_min)
                } else {
                    None
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn scale_term(term: StripeTerm, factor: i128) -> Option<StripeTerm> {
    let lane_coeff = term.lane_coeff.checked_mul(factor)?;
    let a = term.const_min.checked_mul(factor)?;
    let b = term.const_max.checked_mul(factor)?;
    Some(StripeTerm {
        lane_coeff,
        const_min: a.min(b),
        const_max: a.max(b),
    })
}

/// Prove a runtime-extent `Size` stride for every `Buffer` or `Scratch` row whose stores all stay
/// inside `[lane * S, (lane + 1) * S)` via a `0..S` unit-stride loop (for example, a staged nested
/// reduction's `nested_terms` scratch partitioned across outer coordinates).
pub(super) fn runtime_row_stripes(stage: &Stage) -> HashMap<(MemorySpace, String), Size> {
    let Some(kernel) = stage.kernel() else {
        return HashMap::new();
    };
    if stage.launch.workgroup[1..]
        .iter()
        .chain(&stage.launch.grid[1..])
        .any(|s| s.literal() != Ok(Some(1)))
    {
        return HashMap::new();
    }
    let window = match &stage.span {
        StageSpan::SplitLanes { range, .. } => Some(range.as_str()),
        _ => None,
    };

    let mut rows: HashMap<(MemorySpace, String), Option<Size>> = HashMap::new();
    let mut active_aliases = HashMap::new();
    let mut loop_bounds = HashMap::new();
    let mut nonneg_vars = HashSet::new();
    scan_runtime_block(
        &kernel.body,
        stage,
        window,
        &mut active_aliases,
        &mut loop_bounds,
        &mut nonneg_vars,
        &mut rows,
    );

    rows.into_iter()
        .filter_map(|(key, stride)| stride.map(|size| (key, size)))
        .collect()
}

fn record_runtime_store(
    target: &Place,
    width: AccessWidth,
    stage: &Stage,
    window: Option<&str>,
    active_aliases: &HashMap<VarId, Expr>,
    loop_bounds: &HashMap<VarId, Size>,
    rows: &mut HashMap<(MemorySpace, String), Option<Size>>,
) {
    let Some(key) = row_key(target) else {
        return;
    };
    let valid = (width == AccessWidth::W1)
        .then(|| match_runtime_stripe(target.index(), stage, window, active_aliases, loop_bounds))
        .flatten();
    match (rows.get_mut(&key), valid) {
        (None, Some(stride)) => {
            rows.insert(key, Some(stride));
        }
        (None, None) => {
            rows.insert(key, None);
        }
        (Some(slot @ Some(_)), None) => {
            *slot = None;
        }
        (Some(Some(existing)), Some(stride)) => {
            if *existing != stride {
                rows.insert(key, None);
            }
        }
        (Some(None), _) => {}
    }
}

fn scan_runtime_block(
    block: &[Stmt],
    stage: &Stage,
    window: Option<&str>,
    active_aliases: &mut HashMap<VarId, Expr>,
    loop_bounds: &mut HashMap<VarId, Size>,
    nonneg_vars: &mut HashSet<VarId>,
    rows: &mut HashMap<(MemorySpace, String), Option<Size>>,
) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                active_aliases.insert(*var, value.clone());
            }
            Stmt::Var { var, .. } => {
                evict_var(active_aliases, *var);
                nonneg_vars.remove(var);
            }
            Stmt::Assign { var, value } => {
                if const_int(value, active_aliases).is_some_and(|c| c >= 0) {
                    nonneg_vars.insert(*var);
                } else {
                    nonneg_vars.remove(var);
                }
                evict_var(active_aliases, *var);
                if stage.launch.workgroup[0].literal().ok().flatten().is_some()
                    && !contains_var(value)
                    && is_linear_lane(value, stage, window, active_aliases)
                {
                    active_aliases.insert(*var, value.clone());
                }
            }
            Stmt::Store { target, width, .. } => {
                record_runtime_store(
                    target,
                    *width,
                    stage,
                    window,
                    active_aliases,
                    loop_bounds,
                    rows,
                );
            }
            Stmt::Atomic { target, result, .. } => {
                if let Some(key) = row_key(target) {
                    rows.insert(key, None);
                }
                if let Some(var) = result {
                    evict_var(active_aliases, *var);
                    nonneg_vars.remove(var);
                }
            }
            Stmt::FragStore { to, .. } => {
                if let Some(key) = row_key(to) {
                    rows.insert(key, None);
                }
            }
            Stmt::Fold(fold) => {
                evict_var(active_aliases, fold.domain.index);
                evict_var(active_aliases, fold.result);
                nonneg_vars.remove(&fold.domain.index);
                nonneg_vars.remove(&fold.result);
            }
            Stmt::Scan(scan) => {
                evict_var(active_aliases, scan.domain.index);
                nonneg_vars.remove(&scan.domain.index);
                if let Some(key) = row_key(&scan.output) {
                    rows.insert(key, None);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                let mut then_aliases = active_aliases.clone();
                let mut then_nonneg = nonneg_vars.clone();
                scan_runtime_block(
                    then_block,
                    stage,
                    window,
                    &mut then_aliases,
                    loop_bounds,
                    &mut then_nonneg,
                    rows,
                );
                let mut else_aliases = active_aliases.clone();
                let mut else_nonneg = nonneg_vars.clone();
                scan_runtime_block(
                    else_block,
                    stage,
                    window,
                    &mut else_aliases,
                    loop_bounds,
                    &mut else_nonneg,
                    rows,
                );
                *nonneg_vars = then_nonneg.intersection(&else_nonneg).copied().collect();
                evict_assigned_in(then_block, active_aliases);
                evict_assigned_in(else_block, active_aliases);
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                body,
                ..
            } => {
                let bound = (const_int(from, active_aliases) == Some(0)
                    && *step == Size::Literal(1)
                    && !assigns_var(body, *var))
                .then(|| size_expr(to, active_aliases, 64))
                .flatten();
                let prev = bound
                    .as_ref()
                    .and_then(|size| loop_bounds.insert(*var, size.clone()));
                evict_var(active_aliases, *var);
                evict_assigned_in(body, active_aliases);
                nonneg_vars.retain(|v| *v != *var && !assigns_var(body, *v));
                let mut body_aliases = active_aliases.clone();
                let mut body_nonneg = nonneg_vars.clone();
                scan_runtime_block(
                    body,
                    stage,
                    window,
                    &mut body_aliases,
                    loop_bounds,
                    &mut body_nonneg,
                    rows,
                );
                if bound.is_some() {
                    if let Some(prev) = prev {
                        loop_bounds.insert(*var, prev);
                    } else {
                        loop_bounds.remove(var);
                    }
                }
            }
            Stmt::Loop { body } => {
                evict_assigned_in(body, active_aliases);
                if let Some((var, stride, mut then_aliases, then_prefix)) =
                    counted_runtime_loop(body, active_aliases, nonneg_vars)
                {
                    let prev = loop_bounds.insert(var, stride);
                    nonneg_vars.retain(|v| !assigns_var(body, *v));
                    let mut body_nonneg = nonneg_vars.clone();
                    scan_runtime_block(
                        then_prefix,
                        stage,
                        window,
                        &mut then_aliases,
                        loop_bounds,
                        &mut body_nonneg,
                        rows,
                    );
                    if let Some(prev) = prev {
                        loop_bounds.insert(var, prev);
                    } else {
                        loop_bounds.remove(&var);
                    }
                    // `var` entered >= 0 and only stepped by +1 while `< stride - margin`,
                    // so it exits in `[0, stride]` and stays non-negative for a tail loop.
                    nonneg_vars.insert(var);
                } else {
                    nonneg_vars.retain(|v| !assigns_var(body, *v));
                    let mut body_aliases = active_aliases.clone();
                    let mut body_nonneg = nonneg_vars.clone();
                    scan_runtime_block(
                        body,
                        stage,
                        window,
                        &mut body_aliases,
                        loop_bounds,
                        &mut body_nonneg,
                        rows,
                    );
                }
            }
            Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::Fault(_)
            | Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::TileMma { .. }
            | Stmt::Matmul2d { .. } => {}
        }
    }
}

/// Recognize a lowered counted loop over a runtime-extent bound: `var` enters `>= 0`,
/// `if var < S { ...; var = var + 1 } else { break }`, or a vectorized group loop
/// `if var < S - m { /* <= m + 1 unit increments */ } else { break }` with `1 <= m <= 64`.
fn counted_runtime_loop<'a>(
    body: &'a KirBlock,
    active_aliases: &HashMap<VarId, Expr>,
    nonneg_vars: &HashSet<VarId>,
) -> Option<(VarId, Size, HashMap<VarId, Expr>, &'a [Stmt])> {
    let mut loop_aliases = active_aliases.clone();
    let mut iter = body.iter().peekable();
    while let Some(Stmt::Let { var, value }) = iter.peek() {
        loop_aliases.insert(*var, value.clone());
        iter.next();
    }
    let Some(Stmt::If {
        cond,
        then_block,
        else_block,
    }) = iter.next()
    else {
        return None;
    };
    if iter.next().is_some() || !matches!(else_block.as_slice(), [Stmt::Break]) {
        return None;
    }
    let Expr::Compare(CompareOp::Lt, lhs, rhs) = lane_expr::resolve(cond, &loop_aliases) else {
        return None;
    };
    let Expr::Var(var) = lane_expr::resolve(lhs, &loop_aliases) else {
        return None;
    };
    let var = *var;
    if !nonneg_vars.contains(&var) {
        return None;
    }
    let (stride, margin) = runtime_upper_bound(rhs, &loop_aliases)?;
    let max_steps = usize::try_from(margin + 1).ok()?;
    let mut step_aliases = loop_aliases.clone();
    let mut steps = 0usize;
    for stmt in then_block {
        match stmt {
            Stmt::Let { var: v, value } => {
                if *v == var {
                    return None;
                }
                step_aliases.insert(*v, value.clone());
            }
            Stmt::Var { var: v, .. } => {
                if *v == var {
                    return None;
                }
                evict_var(&mut step_aliases, *v);
            }
            Stmt::Assign { var: v, value } if *v == var => {
                if !is_unit_step(value, var, &step_aliases) {
                    return None;
                }
                steps += 1;
                if steps > max_steps {
                    return None;
                }
                evict_var(&mut step_aliases, var);
            }
            Stmt::Assign { var: v, .. } => evict_var(&mut step_aliases, *v),
            Stmt::If {
                then_block: tb,
                else_block: eb,
                ..
            } => {
                if assigns_var(tb, var) || assigns_var(eb, var) {
                    return None;
                }
                evict_assigned_in(tb, &mut step_aliases);
                evict_assigned_in(eb, &mut step_aliases);
            }
            Stmt::For {
                var: v, body: b, ..
            } => {
                if *v == var || assigns_var(b, var) {
                    return None;
                }
                evict_var(&mut step_aliases, *v);
                evict_assigned_in(b, &mut step_aliases);
            }
            Stmt::Loop { body: b } => {
                if assigns_var(b, var) {
                    return None;
                }
                evict_assigned_in(b, &mut step_aliases);
            }
            Stmt::Atomic {
                result: Some(v), ..
            } => {
                if *v == var {
                    return None;
                }
                evict_var(&mut step_aliases, *v);
            }
            Stmt::Fold(fold) => {
                if fold.domain.index == var || fold.result == var {
                    return None;
                }
                evict_var(&mut step_aliases, fold.domain.index);
                evict_var(&mut step_aliases, fold.result);
            }
            Stmt::Scan(scan) => {
                if scan.domain.index == var {
                    return None;
                }
                evict_var(&mut step_aliases, scan.domain.index);
            }
            _ => {}
        }
    }
    if steps == 0 {
        return None;
    }
    let then_prefix = if steps == max_steps {
        if !matches!(then_block.last(), Some(Stmt::Assign { var: v, .. }) if *v == var) {
            return None;
        }
        &then_block[..then_block.len() - 1]
    } else {
        then_block.as_slice()
    };
    Some((var, stride, loop_aliases, then_prefix))
}

fn runtime_upper_bound(expr: &Expr, aliases: &HashMap<VarId, Expr>) -> Option<(Size, i128)> {
    if let Some(size) = size_expr(expr, aliases, 64) {
        return Some((size, 0));
    }
    let Expr::Arith(ArithOp::Sub, a, b) = lane_expr::resolve(expr, aliases) else {
        return None;
    };
    let size = size_expr(a, aliases, 64)?;
    let margin = const_int(b, aliases)?;
    (1..=64).contains(&margin).then_some((size, margin))
}

fn is_unit_step(expr: &Expr, var: VarId, aliases: &HashMap<VarId, Expr>) -> bool {
    let Expr::Arith(ArithOp::Add, a, b) = lane_expr::resolve(expr, aliases) else {
        return false;
    };
    matches!(
        (
            lane_expr::resolve(a, aliases),
            const_int(b, aliases),
            const_int(a, aliases),
            lane_expr::resolve(b, aliases),
        ),
        (Expr::Var(v), Some(1), _, _) | (_, _, Some(1), Expr::Var(v)) if *v == var
    )
}

fn peel_plain_int_convert<'a>(expr: &'a Expr, aliases: &'a HashMap<VarId, Expr>) -> &'a Expr {
    let mut current = lane_expr::resolve(expr, aliases);
    for _ in 0..8 {
        if let Expr::Convert {
            value,
            to: ScalarType::U64 | ScalarType::I64,
            policy: StorePolicy::Plain,
            ..
        } = current
        {
            current = lane_expr::resolve(value, aliases);
        } else {
            break;
        }
    }
    current
}

fn size_expr(expr: &Expr, aliases: &HashMap<VarId, Expr>, depth: usize) -> Option<Size> {
    if depth == 0 {
        return None;
    }
    match peel_plain_int_convert(expr, aliases) {
        Expr::ExtentOf { buffer, axis } => Some(Size::Extent {
            buffer: buffer.clone(),
            axis: *axis,
        }),
        Expr::Const(Constant::Int { value, .. }) if *value > 0 => {
            u64::try_from(*value).ok().map(Size::Literal)
        }
        Expr::Arith(ArithOp::Mul, a, b) => Some(Size::Mul(
            Box::new(size_expr(a, aliases, depth - 1)?),
            Box::new(size_expr(b, aliases, depth - 1)?),
        )),
        _ => None,
    }
}

fn is_linear_lane(
    expr: &Expr,
    stage: &Stage,
    window: Option<&str>,
    aliases: &HashMap<VarId, Expr>,
) -> bool {
    let resolved = peel_plain_int_convert(expr, aliases);
    lane_expr::lane(resolved, false, stage, window, aliases)
        || (window.is_none()
            && stage.launch.workgroup[0].literal() == Ok(Some(1))
            && matches!(resolved, Expr::GroupId(radix_kir::ir::Axis::X)))
}

fn match_lane_times_size(
    expr: &Expr,
    stage: &Stage,
    window: Option<&str>,
    aliases: &HashMap<VarId, Expr>,
) -> Option<Size> {
    let Expr::Arith(ArithOp::Mul, a, b) = lane_expr::resolve(expr, aliases) else {
        return None;
    };
    if is_linear_lane(a, stage, window, aliases) {
        size_expr(b, aliases, 64)
    } else if is_linear_lane(b, stage, window, aliases) {
        size_expr(a, aliases, 64)
    } else {
        None
    }
}

fn match_runtime_stripe(
    index: &Expr,
    stage: &Stage,
    window: Option<&str>,
    aliases: &HashMap<VarId, Expr>,
    loop_bounds: &HashMap<VarId, Size>,
) -> Option<Size> {
    let Expr::Arith(ArithOp::Add, a, b) = lane_expr::resolve(index, aliases) else {
        return None;
    };
    let check = |partition: &Expr, offset: &Expr| -> Option<Size> {
        let stride = match_lane_times_size(partition, stage, window, aliases)?;
        let Expr::Var(var) = peel_plain_int_convert(offset, aliases) else {
            return None;
        };
        (loop_bounds.get(var) == Some(&stride)).then_some(stride)
    };
    check(a, b).or_else(|| check(b, a))
}
