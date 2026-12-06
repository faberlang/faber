//! Conservative read windows derived from lane-stage buffer loads.
use crate::ir::{ArithOp, Block, CompareOp, Expr, Place, RangeStorePolicy, Stmt, StorePolicy};
use crate::lane_expr;
use crate::param::Param;
use crate::program::{ReadWindow, RelativeRead, Stage, WriteTarget};
use crate::range::Facts;
use crate::size::Size;
use std::collections::HashMap;

#[derive(Default)]
struct Accum {
    elem_bytes: u64,
    loads: usize,
    relative_ok: bool,
    stride: Option<u64>,
    c_min: i128,
    c_max: i128,
    absolute_ok: bool,
    abs_min: Option<u64>,
    abs_end: Option<u64>,
}

/// Derive per-buffer load windows for a lane stage. Unsupported or
/// data-dependent forms are deliberately omitted rather than guessed.
pub fn lane_read_windows(stage: &Stage) -> Vec<ReadWindow> {
    let Some(kernel) = stage.kernel() else {
        return Vec::new();
    };
    if kernel.domain != crate::program::KernelDomain::Lane {
        return Vec::new();
    }
    let mut aliases = HashMap::new();
    let single = crate::ownership::single_assigned(&kernel.body);
    let mut facts = Facts::analyze_kernel(kernel, Some(&stage.launch));
    let mut accum: HashMap<String, Accum> = HashMap::new();
    visit_block(
        stage,
        &kernel.body,
        &mut aliases,
        &single,
        &mut facts,
        &mut accum,
    );
    let mut out = Vec::new();
    let mut names: Vec<_> = accum.keys().cloned().collect();
    names.sort();
    for name in names {
        let a = &accum[&name];
        let target = WriteTarget::Buffer(name.clone());
        let relative = if a.relative_ok {
            a.stride.and_then(|stride| {
                let bytes = stride.checked_mul(a.elem_bytes)?;
                let before_elements = u64::try_from(a.c_min.checked_neg()?.max(0)).ok()?;
                let before = before_elements.checked_mul(a.elem_bytes)?;
                let after_elements = a.c_max.checked_sub(i128::from(stride))?.max(0);
                let after = u64::try_from(after_elements)
                    .ok()?
                    .checked_mul(a.elem_bytes)?;
                Some(RelativeRead {
                    bytes_per_unit: Size::lit(bytes),
                    before_bytes: Size::lit(before),
                    after_bytes: Size::lit(after),
                })
            })
        } else {
            None
        };
        let absolute = if a.absolute_ok {
            a.abs_min.zip(a.abs_end).and_then(|(start, end)| {
                Some((Size::lit(start), Size::lit(end.checked_sub(start)?)))
            })
        } else {
            None
        };
        if relative.is_some() || absolute.is_some() {
            out.push(ReadWindow {
                target,
                relative,
                absolute,
            });
        }
    }
    out
}

fn visit_block(
    stage: &Stage,
    block: &Block,
    aliases: &mut HashMap<crate::ir::VarId, Expr>,
    single: &std::collections::HashSet<crate::ir::VarId>,
    facts: &mut Facts,
    accum: &mut HashMap<String, Accum>,
) {
    for stmt in block {
        for expr in crate::walk::exprs_of_stmt(stmt) {
            crate::walk::for_each_expr(expr, &mut |node| {
                let Expr::Load {
                    from: Place::Buffer { param, index },
                    width,
                    ..
                } = node
                else {
                    return;
                };
                let Some(elem_bytes) = stage.params().iter().find_map(|p| match p {
                    Param::Buffer {
                        name,
                        elem: crate::types::ElemType::Value(ty),
                        ..
                    } if name == param => Some(u64::from(ty.size_bytes())),
                    _ => None,
                }) else {
                    return;
                };
                let index = lane_expr::resolve(index, aliases);
                let local = strip_slab(index, param, aliases);
                let entry = accum.entry(param.clone()).or_insert_with(|| Accum {
                    elem_bytes,
                    relative_ok: true,
                    absolute_ok: true,
                    ..Accum::default()
                });
                entry.loads += 1;
                if entry.elem_bytes != elem_bytes {
                    entry.relative_ok = false;
                    entry.absolute_ok = false;
                }
                match decompose(local, stage, aliases, facts) {
                    Some((stride, c_lo, c_hi)) if stride > 0 => {
                        if entry.stride.is_some_and(|old| old != stride) {
                            entry.relative_ok = false;
                        }
                        entry.stride = Some(stride);
                        let c_end = c_hi.checked_add(i128::from(width.lanes()));
                        if let Some(c_end) = c_end {
                            if entry.loads == 1 {
                                entry.c_min = c_lo;
                                entry.c_max = c_end;
                            } else {
                                entry.c_min = entry.c_min.min(c_lo);
                                entry.c_max = entry.c_max.max(c_end);
                            }
                        } else {
                            entry.relative_ok = false;
                        }
                    }
                    _ => entry.relative_ok = false,
                }
                let (low, high) = facts.range(local);
                match (low, high) {
                    (Some(low), Some(high)) if low >= 0 && high >= low => {
                        let start = u64::try_from(low)
                            .ok()
                            .and_then(|x| x.checked_mul(elem_bytes));
                        let end = u64::try_from(high)
                            .ok()
                            .and_then(|x| x.checked_add(u64::from(width.lanes())))
                            .and_then(|x| x.checked_mul(elem_bytes));
                        if let (Some(start), Some(end)) = (start, end) {
                            entry.abs_min = Some(entry.abs_min.map_or(start, |v| v.min(start)));
                            entry.abs_end = Some(entry.abs_end.map_or(end, |v| v.max(end)));
                        } else {
                            entry.absolute_ok = false;
                        }
                    }
                    _ => entry.absolute_ok = false,
                }
            });
        }
        match stmt {
            Stmt::Let { var, value } => {
                aliases.insert(*var, value.clone());
            }
            Stmt::Assign { var, value } if single.contains(var) => {
                aliases.insert(*var, value.clone());
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                let saved = aliases.clone();
                visit_block(stage, then_block, aliases, single, facts, accum);
                *aliases = saved.clone();
                visit_block(stage, else_block, aliases, single, facts, accum);
                *aliases = saved;
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                let saved = aliases.clone();
                visit_block(stage, body, aliases, single, facts, accum);
                *aliases = saved;
            }
            _ => {}
        }
    }
}

fn strip_slab<'a>(
    index: &'a Expr,
    buffer: &str,
    aliases: &'a HashMap<crate::ir::VarId, Expr>,
) -> &'a Expr {
    if let Some((logical, origin)) = lane_expr::arith(index, ArithOp::Sub, aliases)
        .or_else(|| lane_expr::arith(index, ArithOp::WrapSub, aliases))
        && lane_expr::slab_origin(origin, buffer, aliases)
    {
        strip_slab(logical, buffer, aliases)
    } else {
        lane_expr::resolve(index, aliases)
    }
}

/// Decompose `index` into `(stride, c_lo, c_hi)` where `c_lo` and `c_hi` are
/// inclusive element offsets relative to `stride * lane`.
fn decompose(
    index: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
    facts: &mut Facts,
) -> Option<(u64, i128, i128)> {
    // Shift views clamp a lane to a literal lower edge or to the domain's
    // last cell. Both clamps preserve a bounded offset from an active lane.
    if let Some((a, b, is_min)) = select_minmax(index, aliases) {
        for (value, edge) in [(a, b), (b, a)] {
            if let Some((1, lo, hi)) = decompose(value, stage, aliases, facts) {
                if is_min && is_domain_last(edge, stage, aliases) {
                    return Some((1, lo.min(0), hi.max(0)));
                }
                if !is_min
                    && let Some(k) = lane_expr::signed_literal(edge, aliases)
                    && k >= 0
                {
                    return Some((1, lo.min(0), hi.max(k)));
                }
            }
        }
    }
    let (index, upper_clamp) = unwrap_clamp_or_plain(index, aliases, facts);
    let result = decompose_inner(index, stage, aliases, facts)?;
    if let Some(hi) = upper_clamp {
        let covered = match max_lane(stage) {
            Some(max_l) => {
                let needed = i128::from(result.0).checked_mul(max_l)?;
                hi >= needed
            }
            // The lane count is an extent, so `Size::literal` names no exact
            // lane bound. Facts caps extent products at `INDEX_LIMIT`, so
            // when it bounds the stripped index and the clamp covers that
            // bound, the clamp never binds and the stripped index's
            // decomposition holds for the clamped value.
            None => facts.range(index).1.is_some_and(|index_hi| hi >= index_hi),
        };
        if !covered {
            return None;
        }
    }
    Some(result)
}

fn decompose_inner(
    index: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
    facts: &mut Facts,
) -> Option<(u64, i128, i128)> {
    if lane_expr::lane(index, false, stage, split_range(stage), aliases) {
        return Some((1, 0, 0));
    }
    if let Some((a, b)) = lane_expr::arith(index, ArithOp::Mul, aliases) {
        if lane_expr::lane(a, false, stage, split_range(stage), aliases) {
            return Some((lane_expr::literal(b, aliases)?, 0, 0));
        }
        if lane_expr::lane(b, false, stage, split_range(stage), aliases) {
            return Some((lane_expr::literal(a, aliases)?, 0, 0));
        }
    }
    for op in [ArithOp::Add, ArithOp::Sub] {
        if let Some((a, b)) = lane_expr::arith(index, op, aliases) {
            if let Some(c) = lane_expr::signed_literal(b, aliases) {
                let (stride, lo, hi) = decompose(a, stage, aliases, facts)?;
                return Some(if op == ArithOp::Add {
                    (stride, lo.checked_add(c)?, hi.checked_add(c)?)
                } else {
                    (stride, lo.checked_sub(c)?, hi.checked_sub(c)?)
                });
            }
            if op == ArithOp::Add
                && let Some(c) = lane_expr::signed_literal(a, aliases)
            {
                let (stride, lo, hi) = decompose(b, stage, aliases, facts)?;
                return Some((stride, lo.checked_add(c)?, hi.checked_add(c)?));
            }
            if let Some((b_lo, b_hi)) = bounded_domain_min(b, stage, aliases)
                && let Some((stride, lo, hi)) = decompose(a, stage, aliases, facts)
            {
                return Some(if op == ArithOp::Add {
                    (stride, lo.checked_add(b_lo)?, hi.checked_add(b_hi)?)
                } else {
                    (stride, lo.checked_sub(b_hi)?, hi.checked_sub(b_lo)?)
                });
            }
            if let (Some(b_lo), Some(b_hi)) = facts.range(b)
                && b_lo <= b_hi
                && let Some((stride, lo, hi)) = decompose(a, stage, aliases, facts)
            {
                return Some(if op == ArithOp::Add {
                    (stride, lo.checked_add(b_lo)?, hi.checked_add(b_hi)?)
                } else {
                    (stride, lo.checked_sub(b_hi)?, hi.checked_sub(b_lo)?)
                });
            }
            if op == ArithOp::Add
                && let (Some(a_lo), Some(a_hi)) = facts.range(a)
                && a_lo <= a_hi
                && let Some((stride, lo, hi)) = decompose(b, stage, aliases, facts)
            {
                return Some((stride, lo.checked_add(a_lo)?, hi.checked_add(a_hi)?));
            }
        }
    }
    None
}

/// Recognize the exact select idiom for `min(a,b)` or `max(a,b)`.
fn select_minmax<'a>(
    expr: &'a Expr,
    aliases: &'a HashMap<crate::ir::VarId, Expr>,
) -> Option<(&'a Expr, &'a Expr, bool)> {
    let Expr::Select {
        cond,
        then,
        otherwise,
    } = lane_expr::resolve(expr, aliases)
    else {
        return None;
    };
    let Expr::Compare(op, a, b) = lane_expr::resolve(cond, aliases) else {
        return None;
    };
    let (a, b) = (
        lane_expr::resolve(a, aliases),
        lane_expr::resolve(b, aliases),
    );
    let (then, otherwise) = (
        lane_expr::resolve(then, aliases),
        lane_expr::resolve(otherwise, aliases),
    );
    let less = match op {
        CompareOp::Lt | CompareOp::Le => true,
        CompareOp::Gt | CompareOp::Ge => false,
        _ => return None,
    };
    if then == a && otherwise == b {
        Some((a, b, less))
    } else if then == b && otherwise == a {
        Some((a, b, !less))
    } else {
        None
    }
}

/// An executing lane is strictly below this exact stage domain extent.
fn is_domain_last(expr: &Expr, stage: &Stage, aliases: &HashMap<crate::ir::VarId, Expr>) -> bool {
    let crate::program::StageSpan::SplitLanes {
        lanes: Size::Extent { buffer, axis },
        ..
    } = &stage.span
    else {
        return false;
    };
    let Some((extent, one)) = lane_expr::arith(expr, ArithOp::Sub, aliases) else {
        return false;
    };
    lane_expr::literal(one, aliases) == Some(1)
        && matches!(lane_expr::resolve(extent, aliases), Expr::ExtentOf { buffer: b, axis: a } if b == buffer && a == axis)
}

fn bounded_domain_min(
    expr: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> Option<(i128, i128)> {
    let (a, b, is_min) = select_minmax(expr, aliases)?;
    if !is_min {
        return None;
    }
    for (edge, literal) in [(a, b), (b, a)] {
        if is_domain_last(edge, stage, aliases) {
            let k = lane_expr::signed_literal(literal, aliases)?;
            if k >= 0 {
                return Some((0, k));
            }
        }
    }
    None
}

fn max_lane(stage: &Stage) -> Option<i128> {
    match &stage.span {
        crate::program::StageSpan::SplitLanes { lanes, .. } => {
            let n = lanes.literal().ok().flatten()?;
            i128::from(n).checked_sub(1).filter(|&m| m >= 0)
        }
        _ => {
            let wg = stage.launch.workgroup[0].literal().ok().flatten()?;
            let grid = stage.launch.grid[0].literal().ok().flatten()?;
            let total = wg.checked_mul(grid)?;
            i128::from(total).checked_sub(1).filter(|&m| m >= 0)
        }
    }
}

fn min_opt(a: Option<i128>, b: Option<i128>) -> Option<i128> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Strip widening, non-wrapping `Plain` integer conversions and saturating
/// clamp stores whose lower bound is `<= 0`, returning the strictest stripped
/// upper clamp bound so the caller can verify it covers the stage's lane range.
fn unwrap_clamp_or_plain<'a>(
    mut expr: &'a Expr,
    aliases: &'a HashMap<crate::ir::VarId, Expr>,
    facts: &mut Facts,
) -> (&'a Expr, Option<i128>) {
    let mut upper_clamp: Option<i128> = None;
    for _ in 0..=aliases.len().saturating_mul(2) {
        expr = lane_expr::resolve(expr, aliases);
        match expr {
            Expr::Convert {
                value,
                to: crate::types::ScalarType::U64,
                policy: StorePolicy::Plain,
                ..
            } if facts.range(value).0.is_some_and(|lo| lo >= 0) => {
                expr = value;
            }
            Expr::Convert {
                value,
                to,
                policy: StorePolicy::Saturating,
                ..
            } => {
                let Some((lo, hi)) = crate::semantics::integer_range(*to) else {
                    break;
                };
                if lo > 0 || hi < 0 {
                    break;
                }
                upper_clamp = min_opt(upper_clamp, Some(hi));
                expr = value;
            }
            Expr::Convert {
                value,
                to,
                policy:
                    StorePolicy::Ranged {
                        policy: RangeStorePolicy::Saturating,
                        lo,
                        hi,
                    },
                ..
            } => {
                let Some((t_lo, t_hi)) = crate::semantics::integer_range(*to) else {
                    break;
                };
                let eff_lo = t_lo.max(*lo);
                let eff_hi = t_hi.min(*hi);
                if eff_lo > eff_hi || eff_lo > 0 || eff_hi < 0 {
                    break;
                }
                upper_clamp = min_opt(upper_clamp, Some(eff_hi));
                expr = value;
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                if let Some((inner, inner_upper)) =
                    unwrap_select_clamp(cond, then, otherwise, aliases, facts)
                {
                    upper_clamp = min_opt(upper_clamp, inner_upper);
                    expr = inner;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (expr, upper_clamp)
}

fn unwrap_select_clamp<'a>(
    cond: &'a Expr,
    then_expr: &'a Expr,
    else_expr: &'a Expr,
    aliases: &'a HashMap<crate::ir::VarId, Expr>,
    facts: &mut Facts,
) -> Option<(&'a Expr, Option<i128>)> {
    let Expr::Compare(op, a, b) = lane_expr::resolve(cond, aliases) else {
        return None;
    };
    let a = lane_expr::resolve(a, aliases);
    let b = lane_expr::resolve(b, aliases);
    let then_r = lane_expr::resolve(then_expr, aliases);
    let else_r = lane_expr::resolve(else_expr, aliases);
    let inner_of = |branch: &'a Expr, target: &Expr, facts: &mut Facts| -> Option<Option<i128>> {
        if branch == target {
            return Some(None);
        }
        let (inner, upper) = unwrap_clamp_or_plain(branch, aliases, facts);
        (inner == target).then_some(upper)
    };
    match op {
        // `select(x < lo, lo, x)` or `select(x <= lo, lo, x)` (lower clamp: lo <= 0)
        CompareOp::Lt | CompareOp::Le
            if then_r == b && facts.range(b).1.is_some_and(|hi| hi <= 0) =>
        {
            inner_of(else_r, a, facts).map(|upper| (a, upper))
        }
        // `select(x > hi, hi, x)` or `select(x >= hi, hi, x)` (upper clamp: hi >= 0)
        CompareOp::Gt | CompareOp::Ge
            if then_r == b
                && let Some(bound_lo) = facts.range(b).0
                && bound_lo >= 0 =>
        {
            inner_of(else_r, a, facts).map(|upper| (a, min_opt(upper, Some(bound_lo))))
        }
        // `select(x > lo, x, lo)` or `select(x >= lo, x, lo)` (lower clamp: lo <= 0)
        CompareOp::Gt | CompareOp::Ge
            if else_r == b && facts.range(b).1.is_some_and(|hi| hi <= 0) =>
        {
            inner_of(then_r, a, facts).map(|upper| (a, upper))
        }
        // `select(x < hi, x, hi)` or `select(x <= hi, x, hi)` (upper clamp: hi >= 0)
        CompareOp::Lt | CompareOp::Le
            if else_r == b
                && let Some(bound_lo) = facts.range(b).0
                && bound_lo >= 0 =>
        {
            inner_of(then_r, a, facts).map(|upper| (a, min_opt(upper, Some(bound_lo))))
        }
        _ => None,
    }
}
fn split_range(stage: &Stage) -> Option<&str> {
    match &stage.span {
        crate::program::StageSpan::SplitLanes { range, .. } => Some(range),
        _ => None,
    }
}
