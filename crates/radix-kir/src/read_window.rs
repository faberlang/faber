//! Conservative read windows derived from lane-stage buffer loads.
use crate::ir::{ArithOp, Block, CompareOp, Expr, Place, RangeStorePolicy, Stmt, StorePolicy};
use crate::lane_expr;
use crate::param::Param;
use crate::program::{ReadWindow, RelativeRead, Stage, WriteTarget};
use crate::range::Facts;
use crate::size::Size;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Default)]
struct Accum {
    elem_bytes: u64,
    loads: usize,
    relative_ok: bool,
    stride: Option<u64>,
    align_rows: u64,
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
        // A cooperative split whose lanes each write their own cells reads
        // them by row-major coordinates moved through edge maps.
        return grid_read_windows(stage);
    }
    let mut aliases = HashMap::new();
    let mut alias_keys = BTreeSet::new();
    let single = crate::ownership::single_assigned(&kernel.body);
    let mut facts = Facts::analyze_kernel(kernel, Some(&stage.launch));
    let mut accum: BTreeMap<String, Accum> = BTreeMap::new();
    let mut grid: BTreeMap<String, GridAccum> = BTreeMap::new();
    visit_block(
        stage,
        &kernel.body,
        &mut aliases,
        &mut alias_keys,
        &single,
        &mut facts,
        &mut accum,
        Some(&mut grid),
        &mut Vec::new(),
    );
    // A coordinate load's window is tighter than the hull of its index; a
    // buffer whose every load is one states only that.
    let grid = grid_windows(&grid);
    let mut out = Vec::new();
    let mut names: Vec<_> = accum.keys().cloned().collect();
    names.sort();
    for name in names {
        if grid
            .windows
            .iter()
            .any(|window| window.target == WriteTarget::Buffer(name.clone()))
        {
            continue;
        }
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
                    align_rows: a.align_rows.max(1),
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
    out.extend(grid.windows.iter().cloned());
    out
}

fn visit_block(
    stage: &Stage,
    block: &Block,
    aliases: &mut HashMap<crate::ir::VarId, Expr>,
    alias_keys: &mut BTreeSet<crate::ir::VarId>,
    single: &std::collections::HashSet<crate::ir::VarId>,
    facts: &mut Facts,
    accum: &mut BTreeMap<String, Accum>,
    mut grid: Option<&mut BTreeMap<String, GridAccum>>,
    guards: &mut Vec<Expr>,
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
                if let Some(grid) = grid.as_deref_mut() {
                    let index = strip_slab(index, param, aliases);
                    let entry = grid.entry(param.clone()).or_default();
                    match grid_load(index, u64::from(width.lanes()), stage, aliases, guards) {
                        Some(load) => entry.add(load, elem_bytes),
                        None => entry.unproven(),
                    }
                }
                let index = resolve_alias(index, aliases);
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
                let tiled =
                    decompose_tiled(local, stage, aliases, facts).and_then(|(d, k, lo, hi)| {
                        let end = hi.checked_add(i128::from(width.lanes()))?;
                        (lo >= 0 && end <= i128::from(k)).then_some((
                            k / d,
                            0,
                            i128::from(k / d) - i128::from(width.lanes()),
                            d,
                        ))
                    });
                let decomposed = tiled.or_else(|| {
                    decompose(local, stage, aliases, facts).map(|(s, lo, hi)| (s, lo, hi, 1))
                });
                match decomposed {
                    Some((stride, c_lo, c_hi, align)) if stride > 0 => {
                        let old = entry.align_rows.max(1);
                        let mut x = old;
                        let mut y = align;
                        while y != 0 {
                            let r = x % y;
                            x = y;
                            y = r;
                        }
                        if let Some(lcm) = (old / x).checked_mul(align) {
                            entry.align_rows = lcm;
                        } else {
                            entry.relative_ok = false;
                        }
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
                // A failed tiled proof may have wrapped before Facts computes
                // its mathematical interval; do not publish that interval either.
                if tiled.is_none() && has_tiled_division(local, stage, aliases) {
                    entry.relative_ok = false;
                    entry.absolute_ok = false;
                    return;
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
                facts.pin_let(*var, value);
                aliases.insert(*var, value.clone());
                alias_keys.insert(*var);
            }
            Stmt::Assign { var, value } => {
                facts.invalidate_flow_var(*var);
                invalidate_aliases(aliases, alias_keys, &[*var]);
                if single.contains(var) {
                    aliases.insert(*var, value.clone());
                    alias_keys.insert(*var);
                }
            }
            Stmt::Atomic {
                result: Some(var), ..
            } => {
                facts.invalidate_flow_var(*var);
                invalidate_aliases(aliases, alias_keys, &[*var]);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let saved = aliases.clone();
                let saved_keys = alias_keys.clone();
                let snapshot = facts.snapshot_flow();
                let mark = facts.push_flow_guard(cond, true);
                guards.push(cond.clone());
                visit_block(
                    stage,
                    then_block,
                    aliases,
                    alias_keys,
                    single,
                    facts,
                    accum,
                    grid.as_deref_mut(),
                    guards,
                );
                guards.pop();
                facts.pop_guards(mark);
                facts.restore_flow(snapshot);
                *aliases = saved.clone();
                *alias_keys = saved_keys.clone();
                let snapshot = facts.snapshot_flow();
                let mark = facts.push_flow_guard(cond, false);
                // A `then` arm that only returns leaves the else arm under the
                // negated condition.
                let negated = negated_return_guard(cond, aliases, then_block);
                if let Some(guard) = &negated {
                    guards.push(guard.clone());
                }
                visit_block(
                    stage,
                    else_block,
                    aliases,
                    alias_keys,
                    single,
                    facts,
                    accum,
                    grid.as_deref_mut(),
                    guards,
                );
                facts.pop_guards(mark);
                facts.restore_flow(snapshot);
                if negated.is_some() {
                    guards.pop();
                }
                facts.invalidate_assigned_in(then_block);
                facts.invalidate_assigned_in(else_block);
                *aliases = saved;
                *alias_keys = saved_keys;
                let assigned = Facts::assigned_in_arms(then_block, else_block);
                invalidate_aliases(
                    aliases,
                    alias_keys,
                    &assigned.into_iter().collect::<Vec<_>>(),
                );
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                if let Stmt::For { var, .. } = stmt {
                    facts.invalidate_flow_var(*var);
                    invalidate_aliases(aliases, alias_keys, &[*var]);
                }
                facts.invalidate_assigned_in(body);
                let assigned = Facts::assigned_in_arms(body, &[]);
                invalidate_aliases(
                    aliases,
                    alias_keys,
                    &assigned.into_iter().collect::<Vec<_>>(),
                );
                let saved = aliases.clone();
                let saved_keys = alias_keys.clone();
                visit_block(
                    stage,
                    body,
                    aliases,
                    alias_keys,
                    single,
                    facts,
                    accum,
                    grid.as_deref_mut(),
                    guards,
                );
                *aliases = saved;
                *alias_keys = saved_keys;
            }
            _ => {}
        }
    }
}

// An alias captures a value, not a live reference to its mutable inputs.
fn invalidate_aliases(
    aliases: &mut HashMap<crate::ir::VarId, Expr>,
    alias_keys: &mut BTreeSet<crate::ir::VarId>,
    assigned: &[crate::ir::VarId],
) {
    let mut invalid: BTreeSet<_> = assigned.iter().copied().collect();
    loop {
        let mut removed = Vec::new();
        for &var in alias_keys.iter() {
            let Some(value) = aliases.get(&var) else {
                continue;
            };
            let mut depends = invalid.contains(&var);
            crate::walk::for_each_expr(value, &mut |expr| {
                if let Expr::Var(id) = expr
                    && invalid.contains(id)
                {
                    depends = true;
                }
            });
            if depends {
                removed.push(var);
            }
        }
        if removed.is_empty() {
            break;
        }
        for var in &removed {
            aliases.remove(var);
            alias_keys.remove(var);
        }
        invalid.extend(removed);
    }
}

fn strip_slab<'a>(
    index: &'a Expr,
    buffer: &str,
    aliases: &'a HashMap<crate::ir::VarId, Expr>,
) -> &'a Expr {
    let index = resolve_alias(index, aliases);
    if let Expr::Arith(ArithOp::Sub | ArithOp::WrapSub, logical, origin) = index
        && lane_expr::slab_origin(origin, buffer, aliases)
    {
        strip_slab(logical, buffer, aliases)
    } else {
        index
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

// Unlike lane_expr::resolve, retain conversions so each carrier is checked.
fn resolve_alias<'a>(mut expr: &'a Expr, aliases: &'a HashMap<crate::ir::VarId, Expr>) -> &'a Expr {
    for _ in 0..=aliases.len() {
        if let Expr::Var(var) = expr
            && let Some(value) = aliases.get(var)
        {
            expr = value;
        } else {
            break;
        }
    }
    expr
}

fn tiled_lane(expr: &Expr, stage: &Stage, aliases: &HashMap<crate::ir::VarId, Expr>) -> bool {
    let expr = resolve_alias(expr, aliases);
    if let Expr::Convert {
        value,
        to,
        policy: StorePolicy::Plain,
        ..
    } = expr
    {
        let Some((min, max)) = crate::semantics::integer_range(*to) else {
            return false;
        };
        let fits = min <= 0
            && (max_lane(stage).is_some_and(|n| n <= max)
                || (max >= i128::from(i32::MAX)
                    && matches!(
                        &stage.span,
                        crate::program::StageSpan::SplitLanes {
                            lanes: Size::Extent { .. },
                            ..
                        }
                    )));
        return fits && tiled_lane(value, stage, aliases);
    }
    lane_expr::lane(expr, false, stage, split_range(stage), aliases)
        && (max_lane(stage).is_some_and(|n| n <= i128::from(u32::MAX))
            || matches!(
                &stage.span,
                crate::program::StageSpan::SplitLanes {
                    lanes: Size::Extent { .. },
                    ..
                }
            ))
}

fn has_tiled_division(
    expr: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> bool {
    fn lane_shape(expr: &Expr, stage: &Stage, aliases: &HashMap<crate::ir::VarId, Expr>) -> bool {
        let expr = resolve_alias(expr, aliases);
        lane_expr::lane(expr, false, stage, split_range(stage), aliases)
            || matches!(expr, Expr::Convert { value, .. } if lane_shape(value, stage, aliases))
    }
    match resolve_alias(expr, aliases) {
        Expr::Arith(ArithOp::Div | ArithOp::Shr, a, _) if lane_shape(a, stage, aliases) => true,
        Expr::Arith(_, a, b) => {
            has_tiled_division(a, stage, aliases) || has_tiled_division(b, stage, aliases)
        }
        Expr::Convert { value, .. } => has_tiled_division(value, stage, aliases),
        _ => false,
    }
}

fn declared_type(block: &Block, id: crate::ir::VarId) -> Option<crate::types::ScalarType> {
    use crate::types::Type;
    for stmt in block {
        match stmt {
            Stmt::Var {
                var,
                ty: Type::Scalar(ty),
            } if *var == id => return Some(*ty),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(ty) =
                    declared_type(then_block, id).or_else(|| declared_type(else_block, id))
                {
                    return Some(ty);
                }
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                if let Some(ty) = declared_type(body, id) {
                    return Some(ty);
                }
            }
            _ => {}
        }
    }
    None
}

// Arithmetic types are inherited from the left operand in well-typed KIR.
fn integer_type(
    expr: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> Option<crate::types::ScalarType> {
    use crate::types::{ScalarType, Type};
    let expr = resolve_alias(expr, aliases);
    if !matches!(expr, Expr::Convert { .. })
        && lane_expr::lane(expr, false, stage, split_range(stage), aliases)
    {
        return Some(ScalarType::U32);
    }
    match expr {
        Expr::Const(crate::ir::Constant::Int { ty, .. }) | Expr::Convert { to: ty, .. } => {
            Some(*ty)
        }
        Expr::Arith(_, a, _) => integer_type(a, stage, aliases),
        Expr::Var(id) => declared_type(&stage.kernel()?.body, *id),
        Expr::ScalarOf(name) => stage.params().iter().find_map(|p| match p {
            Param::Scalar {
                name: n,
                ty: Type::Scalar(ty),
            } if n == name => Some(*ty),
            _ => None,
        }),
        Expr::ThreadId(_) | Expr::GroupId(_) | Expr::GroupSize(_) | Expr::Extract { .. } => {
            Some(ScalarType::U32)
        }
        _ => None,
    }
}

fn fits_type(
    expr: &Expr,
    lo: i128,
    hi: i128,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> bool {
    integer_type(expr, stage, aliases)
        .and_then(crate::semantics::integer_range)
        .is_some_and(|(min, max)| lo >= min && hi <= max)
}

// Facts describes mathematical intervals, so check each offset operation before
// trusting its interval. In particular, a mask cannot excuse a wrapped input.
fn offset_no_wrap(
    expr: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
    facts: &mut Facts,
) -> bool {
    let expr = resolve_alias(expr, aliases);
    if tiled_lane(expr, stage, aliases) {
        return true;
    }
    match expr {
        Expr::Arith(op, a, b) => {
            if !offset_no_wrap(a, stage, aliases, facts)
                || !offset_no_wrap(b, stage, aliases, facts)
            {
                return false;
            }
            if *op == ArithOp::BitAnd {
                return true;
            }
            let (Some(al), Some(ah)) = facts.range(a) else {
                return false;
            };
            let (Some(bl), Some(bh)) = facts.range(b) else {
                return false;
            };
            let bounds = match op {
                ArithOp::Add => al.checked_add(bl).zip(ah.checked_add(bh)),
                ArithOp::Sub => al.checked_sub(bh).zip(ah.checked_sub(bl)),
                ArithOp::Mul => {
                    let products = [
                        al.checked_mul(bl),
                        al.checked_mul(bh),
                        ah.checked_mul(bl),
                        ah.checked_mul(bh),
                    ];
                    if let [Some(a), Some(b), Some(c), Some(d)] = products {
                        Some((a.min(b).min(c).min(d), a.max(b).max(c).max(d)))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            bounds.is_some_and(|(lo, hi)| fits_type(expr, lo, hi, stage, aliases))
        }
        Expr::Convert {
            value, to, policy, ..
        } => {
            if matches!(policy.kind(), crate::ir::StorePolicyKind::Wrapping) {
                return false;
            }
            if !offset_no_wrap(value, stage, aliases, facts) {
                return false;
            }
            if *policy == StorePolicy::Plain {
                let (lo, hi) = facts.range(value);
                let Some((min, max)) = crate::semantics::integer_range(*to) else {
                    return false;
                };
                return matches!((lo, hi), (Some(lo), Some(hi)) if lo >= min && hi <= max);
            }
            true
        }
        Expr::Var(id) if facts.is_literal_guarded_counter(*id) => {
            let (lo, hi) = facts.counter_base_range(*id);
            matches!((lo, hi), (Some(lo), Some(hi)) if lo <= hi && fits_type(expr, lo, hi, stage, aliases))
        }
        Expr::Const(_) | Expr::ScalarOf(_) => true,
        _ => false,
    }
}

fn tiled_fits(
    expr: &Expr,
    d: u64,
    k: u64,
    lo: i128,
    hi: i128,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> bool {
    let Some(max_lane) = max_lane(stage) else {
        // Exact arithmetic and Plain conversions cannot silently wrap on a
        // successful execution. Keep the static checks for known domains.
        return matches!(
            &stage.span,
            crate::program::StageSpan::SplitLanes {
                lanes: Size::Extent { .. },
                ..
            }
        ) && integer_type(expr, stage, aliases)
            .and_then(crate::semantics::integer_range)
            .is_some();
    };
    let Some(base) = (max_lane / i128::from(d)).checked_mul(i128::from(k)) else {
        return false;
    };
    let Some(high) = base.checked_add(hi) else {
        return false;
    };
    fits_type(expr, lo, high, stage, aliases)
}

// Decompose a tiled base plus independently bounded offsets. The tile must
// contain every accessed element, including all lanes of vector loads.
fn decompose_tiled(
    index: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
    facts: &mut Facts,
) -> Option<(u64, u64, i128, i128)> {
    let index = resolve_alias(index, aliases);
    if let Expr::Convert {
        value,
        policy: StorePolicy::Plain,
        ..
    } = index
    {
        let (d, k, lo, hi) = decompose_tiled(value, stage, aliases, facts)?;
        return tiled_fits(index, d, k, lo, hi, stage, aliases).then_some((d, k, lo, hi));
    }
    let literal = |expr| match resolve_alias(expr, aliases) {
        Expr::Const(crate::ir::Constant::Int { value, .. }) => u64::try_from(*value).ok(),
        _ => None,
    };
    if let Expr::Arith(ArithOp::Mul, a, b) = index {
        for (quotient, factor) in [(a.as_ref(), b.as_ref()), (b.as_ref(), a.as_ref())] {
            let Some(k) = literal(factor) else {
                continue;
            };
            // Only peel conversions which preserve every value of the source type.
            let mut quotient = resolve_alias(quotient, aliases);
            while let Expr::Convert {
                value,
                to,
                policy: StorePolicy::Plain,
                ..
            } = quotient
            {
                let Some((src_min, src_max)) =
                    integer_type(value, stage, aliases).and_then(crate::semantics::integer_range)
                else {
                    break;
                };
                let Some((dst_min, dst_max)) = crate::semantics::integer_range(*to) else {
                    break;
                };
                if src_min < dst_min || src_max > dst_max {
                    break;
                }
                quotient = resolve_alias(value, aliases);
            }
            let divisor = match quotient {
                Expr::Arith(ArithOp::Div, lane, d) if tiled_lane(lane, stage, aliases) => {
                    literal(d)
                }
                Expr::Arith(ArithOp::Shr, lane, shift) if tiled_lane(lane, stage, aliases) => {
                    literal(shift)
                        .and_then(|s| u32::try_from(s).ok())
                        .and_then(|s| 1u64.checked_shl(s))
                }
                _ => None,
            };
            if let Some(d) = divisor
                && d > 1
                && k > 0
                && k % d == 0
            {
                if tiled_fits(index, d, k, 0, 0, stage, aliases) {
                    return Some((d, k, 0, 0));
                }
            }
        }
    }
    for op in [ArithOp::Add, ArithOp::Sub] {
        if let Expr::Arith(found, a, b) = index
            && *found == op
        {
            if let Some((d, k, lo, hi)) = decompose_tiled(a, stage, aliases, facts)
                && let (Some(blo), Some(bhi)) = facts.range(b)
                && blo <= bhi
                && offset_no_wrap(b, stage, aliases, facts)
            {
                let (lo, hi) = if op == ArithOp::Add {
                    (lo.checked_add(blo)?, hi.checked_add(bhi)?)
                } else {
                    (lo.checked_sub(bhi)?, hi.checked_sub(blo)?)
                };
                return tiled_fits(index, d, k, lo, hi, stage, aliases).then_some((d, k, lo, hi));
            }
            if op == ArithOp::Add
                && let Some((d, k, lo, hi)) = decompose_tiled(b, stage, aliases, facts)
                && let (Some(alo), Some(ahi)) = facts.range(a)
                && alo <= ahi
                && offset_no_wrap(a, stage, aliases, facts)
            {
                let (lo, hi) = (lo.checked_add(alo)?, hi.checked_add(ahi)?);
                return tiled_fits(index, d, k, lo, hi, stage, aliases).then_some((d, k, lo, hi));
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

// ---- cooperative grid splits --------------------------------------------------

/// The read windows of a cooperative lane split whose lanes each write their
/// own cells of a row-major rank-2 domain and read them back through clamp or
/// wrap edge maps. A lane's cell `p` decomposes into `row = p / C` and
/// `col = p % C`; a shift view moves each coordinate by a literal offset under
/// one edge map; the load reads `row' * C + col'`. A clamp keeps a coordinate
/// between its own value and its interior displacement, so the flat offset
/// from `p` lies between zero and that displacement. A wrap on the column
/// axis stays within `C - 1` cells of the column on either side, but a wrap on
/// the row axis reaches any row of the domain, so its window is the whole
/// domain; a load whose coordinates stay inside the domain under a guard
/// `p < R * C` joins that window. Any other load, or such a mix without
/// the guard, leaves the buffer unstated, and every partition then reads
/// it whole.
///
/// The coordinate arithmetic stays in range only for a cell inside the
/// domain, so a row coordinate that moves up or wraps must sit under a guard
/// `p < R * C` naming the base tensor's own extents. A moved column must name
/// the row stride `C` as its own extent, and an empty `C` states no window.
struct GridWindows {
    windows: Vec<ReadWindow>,
}

// A buffer with a load the proof does not cover states no window, so every
// partition reads it whole.
fn grid_windows(grid: &BTreeMap<String, GridAccum>) -> GridWindows {
    let mut windows = Vec::new();
    let mut names: Vec<_> = grid.keys().cloned().collect();
    names.sort();
    for name in names {
        let a = &grid[&name];
        let relative = a.relative().map(|(before, after)| RelativeRead {
            bytes_per_unit: Size::lit(a.stride.unwrap_or(0) * a.elem_bytes),
            before_bytes: Size::lit(before),
            after_bytes: Size::lit(after),
            align_rows: 1,
        });
        let absolute = a.absolute().map(|total| (Size::lit(0), Size::lit(total)));
        if relative.is_some() || absolute.is_some() {
            windows.push(ReadWindow {
                target: WriteTarget::Buffer(name),
                relative,
                absolute,
            });
        }
    }
    GridWindows { windows }
}

pub fn grid_read_windows(stage: &Stage) -> Vec<ReadWindow> {
    let Some(kernel) = stage.kernel() else {
        return Vec::new();
    };
    if !matches!(stage.span, crate::program::StageSpan::SplitLanes { .. }) {
        return Vec::new();
    }
    let mut aliases = HashMap::new();
    let mut alias_keys = BTreeSet::new();
    let single = crate::ownership::single_assigned(&kernel.body);
    let mut facts = Facts::analyze_kernel(kernel, Some(&stage.launch));
    let mut accum: BTreeMap<String, Accum> = BTreeMap::new();
    let mut grid: BTreeMap<String, GridAccum> = BTreeMap::new();
    visit_block(
        stage,
        &kernel.body,
        &mut aliases,
        &mut alias_keys,
        &single,
        &mut facts,
        &mut accum,
        Some(&mut grid),
        &mut Vec::new(),
    );
    grid_windows(&grid).windows
}

/// One load of a cooperative grid split, relative to `stride * lane`.
struct GridLoad {
    stride: u64,
    /// Inclusive cell offsets from `stride * lane` when the load is local.
    lo: i128,
    hi: i128,
    /// How far the load reaches over the domain.
    domain: Domain,
}

/// How far one load of a cooperative grid split reaches over the domain.
#[derive(Debug, PartialEq, Eq)]
enum Domain {
    /// Any cell of a `rows x cols` domain with this literal shape.
    Any { rows: u64, cols: u64 },
    /// A cell inside the domain, under a guard `cell < total` naming the
    /// cell's own extent (`None` without such a guard); a row coordinate
    /// whose edge map names a row extent stays below `rows`.
    Inside {
        total: Option<u64>,
        rows: Option<u64>,
    },
    /// Anywhere relative to the cell: no whole-domain window covers it.
    Local,
}

#[derive(Default)]
struct GridAccum {
    loads: usize,
    elem_bytes: u64,
    stride: Option<u64>,
    relative_ok: bool,
    absolute_ok: bool,
    lo: Option<i128>,
    hi: Option<i128>,
    whole: Option<(u64, u64)>,
    /// The inside loads seen before a load reaching the whole domain.
    inside: Vec<(Option<u64>, Option<u64>)>,
    unproven: bool,
}

/// Whether a load inside its own guarded domain lies in a `rows x cols`
/// domain: the same cell count, and no row extent beyond its rows.
fn inside_domain(shape: (u64, u64), total: Option<u64>, rows: Option<u64>) -> bool {
    shape
        .0
        .checked_mul(shape.1)
        .is_some_and(|cells| total == Some(cells) && rows.is_none_or(|r| r == shape.0))
}

impl GridAccum {
    fn add(&mut self, load: GridLoad, elem_bytes: u64) {
        self.loads += 1;
        if self.loads == 1 {
            self.elem_bytes = elem_bytes;
            self.relative_ok = true;
            self.absolute_ok = true;
        }
        if self.elem_bytes != elem_bytes || self.stride.is_some_and(|old| old != load.stride) {
            self.relative_ok = false;
            self.absolute_ok = false;
        }
        self.stride = Some(load.stride);
        match load.domain {
            Domain::Any { rows, cols } => {
                self.relative_ok = false;
                if self.whole.is_some_and(|old| old != (rows, cols)) {
                    self.absolute_ok = false;
                }
                self.whole = Some((rows, cols));
                // The whole domain covers the inside loads seen so far when
                // they name the same domain.
                for (total, inside_rows) in std::mem::take(&mut self.inside) {
                    if !inside_domain((rows, cols), total, inside_rows) {
                        self.absolute_ok = false;
                    }
                }
            }
            Domain::Inside { total, rows } => match self.whole {
                Some(shape) => {
                    if !inside_domain(shape, total, rows) {
                        self.absolute_ok = false;
                    }
                }
                None => self.inside.push((total, rows)),
            },
            Domain::Local => self.absolute_ok = false,
        }
        let Some(hi) = load.hi.checked_add(1) else {
            self.relative_ok = false;
            return;
        };
        self.lo = Some(self.lo.map_or(load.lo, |old| old.min(load.lo)));
        self.hi = Some(self.hi.map_or(hi, |old| old.max(hi)));
    }

    fn unproven(&mut self) {
        self.unproven = true;
        self.relative_ok = false;
        self.absolute_ok = false;
    }

    /// `(before_bytes, after_bytes)` around each lane's own unit.
    fn relative(&self) -> Option<(u64, u64)> {
        if !self.relative_ok || self.unproven || self.whole.is_some() {
            return None;
        }
        let (lo, hi) = (self.lo?, self.hi?);
        let unit = i128::from(self.stride?);
        let before = u64::try_from(lo.checked_neg()?.max(0)).ok()?;
        let after = u64::try_from(hi.checked_sub(unit)?.max(0)).ok()?;
        Some((
            before.checked_mul(self.elem_bytes)?,
            after.checked_mul(self.elem_bytes)?,
        ))
    }

    /// The whole domain in bytes.
    fn absolute(&self) -> Option<u64> {
        if !self.absolute_ok || self.unproven {
            return None;
        }
        let (rows, cols) = self.whole?;
        rows.checked_mul(cols)?.checked_mul(self.elem_bytes)
    }
}

/// The negation of a comparison that guards an arm returning at once.
fn negated_return_guard(
    cond: &Expr,
    aliases: &HashMap<crate::ir::VarId, Expr>,
    then: &[Stmt],
) -> Option<Expr> {
    if then.is_empty() || !then.iter().all(|stmt| matches!(stmt, Stmt::Return)) {
        return None;
    }
    let Expr::Compare(op, a, b) = resolve_alias(cond, aliases) else {
        return None;
    };
    let negated = match op {
        CompareOp::Lt => CompareOp::Ge,
        CompareOp::Le => CompareOp::Gt,
        CompareOp::Gt => CompareOp::Le,
        CompareOp::Ge => CompareOp::Lt,
        CompareOp::Eq | CompareOp::Ne => return None,
    };
    Some(Expr::Compare(negated, a.clone(), b.clone()))
}

/// Strip aliasing conversions: a `Plain` conversion to the `u64` lane word or
/// the `u32` index word either keeps the value or faults before the load.
fn plain<'a>(expr: &'a Expr, aliases: &'a HashMap<crate::ir::VarId, Expr>) -> &'a Expr {
    let mut expr = resolve_alias(expr, aliases);
    for _ in 0..=aliases.len().saturating_mul(2) {
        match expr {
            Expr::Convert {
                value,
                to:
                    crate::types::ScalarType::U64
                    | crate::types::ScalarType::U32
                    | crate::types::ScalarType::I64,
                policy: StorePolicy::Plain,
                ..
            } => expr = resolve_alias(value, aliases),
            _ => break,
        }
    }
    expr
}

fn arith<'a>(
    expr: &'a Expr,
    op: ArithOp,
    aliases: &'a HashMap<crate::ir::VarId, Expr>,
) -> Option<(&'a Expr, &'a Expr)> {
    match plain(expr, aliases) {
        Expr::Arith(found, a, b) if *found == op => Some((a, b)),
        _ => None,
    }
}

/// The literal of an index word: a constant, or an extent an assumption of
/// the stage fixes to one.
fn literal(expr: &Expr, stage: &Stage, aliases: &HashMap<crate::ir::VarId, Expr>) -> Option<i128> {
    let expr = plain(expr, aliases);
    if let Some(value) = lane_expr::signed_literal(expr, aliases) {
        return Some(value);
    }
    let Expr::ExtentOf { .. } = expr else {
        return None;
    };
    stage.kernel()?.assumptions.iter().find_map(|assumed| {
        let Expr::Compare(CompareOp::Eq, a, b) = plain(assumed, aliases) else {
            return None;
        };
        let (a, b) = (plain(a, aliases), plain(b, aliases));
        let value = match (a, b) {
            _ if a == expr => lane_expr::signed_literal(b, aliases),
            _ if b == expr => lane_expr::signed_literal(a, aliases),
            _ => None,
        };
        value.filter(|value| *value >= 0)
    })
}

/// Syntactic equality up to aliasing conversions.
fn same(a: &Expr, b: &Expr, stage: &Stage, aliases: &HashMap<crate::ir::VarId, Expr>) -> bool {
    let a = plain(a, aliases);
    let b = plain(b, aliases);
    if same_converted(a, b, stage, aliases) {
        return true;
    }
    match (literal(a, stage, aliases), literal(b, stage, aliases)) {
        (Some(x), Some(y)) => x == y,
        _ => false,
    }
}

/// Syntactic equality of two expressions already free of conversions.
fn same_converted(
    a: &Expr,
    b: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> bool {
    match (a, b) {
        (Expr::Arith(op_a, x1, y1), Expr::Arith(op_b, x2, y2)) => {
            op_a == op_b && same(x1, x2, stage, aliases) && same(y1, y2, stage, aliases)
        }
        (Expr::Compare(op_a, x1, y1), Expr::Compare(op_b, x2, y2)) => {
            op_a == op_b && same(x1, x2, stage, aliases) && same(y1, y2, stage, aliases)
        }
        (
            Expr::Select {
                cond: c1,
                then: t1,
                otherwise: o1,
            },
            Expr::Select {
                cond: c2,
                then: t2,
                otherwise: o2,
            },
        ) => {
            same(c1, c2, stage, aliases)
                && same(t1, t2, stage, aliases)
                && same(o1, o2, stage, aliases)
        }
        _ => a == b,
    }
}

/// `stride * lane + k` for a literal `k`, and nothing finer.
fn lane_linear(
    expr: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> Option<(u64, i128)> {
    let expr = plain(expr, aliases);
    if let Some((a, b)) = arith(expr, ArithOp::Add, aliases) {
        if let Some(k) = literal(b, stage, aliases) {
            return lane_scale(a, stage, aliases).map(|stride| (stride, k));
        }
        if let Some(k) = literal(a, stage, aliases) {
            return lane_scale(b, stage, aliases).map(|stride| (stride, k));
        }
    }
    lane_scale(expr, stage, aliases).map(|stride| (stride, 0))
}

fn lane_scale(
    expr: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> Option<u64> {
    if lane_expr::lane(expr, false, stage, split_range(stage), aliases) {
        return Some(1);
    }
    let (a, b) = arith(expr, ArithOp::Mul, aliases)?;
    if lane_expr::lane(a, false, stage, split_range(stage), aliases) {
        return lane_expr::literal(b, aliases);
    }
    if lane_expr::lane(b, false, stage, split_range(stage), aliases) {
        return lane_expr::literal(a, aliases);
    }
    None
}

/// How one axis coordinate of the lane's cell moves under its edge map.
#[derive(Debug, PartialEq, Eq)]
enum AxisMove {
    Kept,
    /// Between the coordinate and its interior displacement, in cells.
    Clamp(i64),
    /// Anywhere on the axis.
    Wrap,
}

/// A moved coordinate: the cell `p` it derives from and the extent its edge
/// map names, when it names one.
struct Moved<'a> {
    moved: AxisMove,
    cell: &'a Expr,
    extent: Option<&'a Expr>,
}

/// The window of one load of a cooperative grid split.
fn grid_load(
    index: &Expr,
    width: u64,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
    guards: &[Expr],
) -> Option<GridLoad> {
    if width != 1 {
        return None;
    }
    let index = plain(index, aliases);
    // The lane's own cell, or a shifted one recombined row-major.
    let (stride, k, row, col, cols) = match lane_linear(index, stage, aliases) {
        Some((stride, k)) => {
            // The lane's own cell lies inside the domain a guard proves.
            let domain = if stride == 1 && k == 0 {
                Domain::Inside {
                    total: guard_total(guards, index, stage, aliases)
                        .and_then(|total| u64::try_from(total).ok()),
                    rows: None,
                }
            } else {
                Domain::Local
            };
            return Some(GridLoad {
                stride,
                lo: k,
                hi: k,
                domain,
            });
        }
        None => {
            let (scaled, col_moved) = arith(index, ArithOp::Add, aliases)?;
            let (row_moved, cols) = arith(scaled, ArithOp::Mul, aliases)?;
            let cols = plain(cols, aliases);
            let row = moved_coordinate(row_moved, ArithOp::Div, cols, stage, aliases)?;
            let col = moved_coordinate(col_moved, ArithOp::Rem, cols, stage, aliases)?;
            if !same(row.cell, col.cell, stage, aliases) {
                return None;
            }
            let (stride, k) = lane_linear(row.cell, stage, aliases)?;
            (stride, k, row, col, cols)
        }
    };
    let cols_lit = || u64::try_from(literal(cols, stage, aliases)?).ok();
    // An empty column axis divides nothing, and a load under it states no
    // window even though it never runs.
    if cols_lit() == Some(0) {
        return None;
    }
    // A column clamped or wrapped by any extent but the row stride itself
    // leaves `[0, C)` and crosses into other rows, past a halo and past the
    // whole domain's last row alike.
    if let Some(extent) = col.extent
        && !same(extent, cols, stage, aliases)
    {
        return None;
    }
    let total = || {
        guard_total(guards, row.cell, stage, aliases).and_then(|total| u64::try_from(total).ok())
    };
    let (row_lo, row_hi, rows) = match row.moved {
        AxisMove::Kept => (0, 0, None),
        AxisMove::Clamp(d) => {
            if d > 0 && !guarded(guards, row.cell, row.extent?, cols, stage, aliases) {
                return None;
            }
            let rows = row
                .extent
                .and_then(|extent| literal(extent, stage, aliases))
                .and_then(|rows| u64::try_from(rows).ok());
            let d = i128::from(d) * i128::from(cols_lit()?);
            (d.min(0), d.max(0), rows)
        }
        AxisMove::Wrap => {
            if !guarded(guards, row.cell, row.extent?, cols, stage, aliases) {
                return None;
            }
            let rows = u64::try_from(literal(row.extent?, stage, aliases)?).ok()?;
            return Some(GridLoad {
                stride,
                lo: k,
                hi: k,
                domain: Domain::Any {
                    rows,
                    cols: cols_lit()?,
                },
            });
        }
    };
    let (col_lo, col_hi) = match col.moved {
        AxisMove::Kept => (0, 0),
        AxisMove::Clamp(d) => {
            let d = i128::from(d);
            (d.min(0), d.max(0))
        }
        AxisMove::Wrap => {
            let last = i128::from(cols_lit()?) - 1;
            (-last, last)
        }
    };
    Some(GridLoad {
        stride,
        lo: k + row_lo + col_lo,
        hi: k + row_hi + col_hi,
        domain: Domain::Inside {
            total: total(),
            rows,
        },
    })
}

/// The literal cell count an enclosing guard proves the cell lies below:
/// `cell < total`, for a literal `total` or a product of literals.
fn guard_total(
    guards: &[Expr],
    cell: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> Option<i128> {
    guards.iter().find_map(|guard| {
        let Expr::Compare(CompareOp::Lt, guarded, total) = plain(guard, aliases) else {
            return None;
        };
        if !same(guarded, cell, stage, aliases) {
            return None;
        }
        if let Some(total) = literal(total, stage, aliases) {
            return Some(total);
        }
        let (a, b) = arith(total, ArithOp::Mul, aliases)?;
        literal(a, stage, aliases)?.checked_mul(literal(b, stage, aliases)?)
    })
}

/// Whether an enclosing guard proves the cell lies inside the domain: `p < R * C`
/// for the cell `p`, the row extent `R` of its edge map and its column extent.
fn guarded(
    guards: &[Expr],
    cell: &Expr,
    rows: &Expr,
    cols: &Expr,
    stage: &Stage,
    aliases: &HashMap<crate::ir::VarId, Expr>,
) -> bool {
    guards.iter().any(|guard| {
        let Expr::Compare(CompareOp::Lt, guarded, total) = plain(guard, aliases) else {
            return false;
        };
        if !same(guarded, cell, stage, aliases) {
            return false;
        }
        if let Some((a, b)) = arith(total, ArithOp::Mul, aliases) {
            return (same(a, rows, stage, aliases) && same(b, cols, stage, aliases))
                || (same(a, cols, stage, aliases) && same(b, rows, stage, aliases));
        }
        match (
            literal(total, stage, aliases),
            literal(rows, stage, aliases),
            literal(cols, stage, aliases),
        ) {
            (Some(total), Some(rows), Some(cols)) => total == rows * cols,
            _ => false,
        }
    })
}

/// Recognize coordinate `c` (`p / cols` or `p % cols`) kept, clamped or
/// wrapped by the lowering's edge-map forms.
fn moved_coordinate<'a>(
    expr: &'a Expr,
    split: ArithOp,
    cols: &Expr,
    stage: &Stage,
    aliases: &'a HashMap<crate::ir::VarId, Expr>,
) -> Option<Moved<'a>> {
    let expr = plain(expr, aliases);
    let kept = |expr: &'a Expr| -> Option<&'a Expr> {
        // The coordinate is the lane's own cell, not any expression over it.
        let own = |cell: &'a Expr| lane_linear(cell, stage, aliases).is_some();
        if let Some((cell, extent)) = arith(expr, split, aliases) {
            return (same(extent, cols, stage, aliases) && own(cell)).then_some(cell);
        }
        // A literal power-of-two stride: `cell >> log2(C)` and `cell & (C - 1)`.
        let stride = u64::try_from(literal(cols, stage, aliases)?).ok()?;
        if !stride.is_power_of_two() {
            return None;
        }
        match (
            split,
            arith(expr, ArithOp::Shr, aliases),
            arith(expr, ArithOp::BitAnd, aliases),
        ) {
            (ArithOp::Div, Some((cell, shift)), _)
                if literal(shift, stage, aliases)? == i128::from(stride.trailing_zeros())
                    && own(cell) =>
            {
                Some(cell)
            }
            (ArithOp::Rem, _, Some((cell, mask)))
                if literal(mask, stage, aliases)? == i128::from(stride - 1) && own(cell) =>
            {
                Some(cell)
            }
            _ => None,
        }
    };
    if let Some(cell) = kept(expr) {
        return Some(Moved {
            moved: AxisMove::Kept,
            cell,
            extent: None,
        });
    }
    // Clamp up: `c + select(mag < (extent - 1) - c, mag, (extent - 1) - c)`.
    if let Some((coordinate, step)) = arith(expr, ArithOp::Add, aliases)
        && let Some(cell) = kept(coordinate)
        && let Expr::Select {
            cond,
            then,
            otherwise,
        } = plain(step, aliases)
        && let Expr::Compare(CompareOp::Lt, mag, room) = plain(cond, aliases)
        && same(then, mag, stage, aliases)
        && same(otherwise, room, stage, aliases)
        && let Some((last, coordinate_room)) = arith(room, ArithOp::Sub, aliases)
        && same(coordinate_room, coordinate, stage, aliases)
        && let Some((extent, one)) = arith(last, ArithOp::Sub, aliases)
        && literal(one, stage, aliases) == Some(1)
    {
        let mag = u64::try_from(literal(mag, stage, aliases)?).ok()?;
        return Some(Moved {
            moved: AxisMove::Clamp(i64::try_from(mag).ok()?),
            cell,
            extent: Some(extent),
        });
    }
    // Clamp down: `select(c >= mag, c, mag) - mag`.
    if let Some((floor, mag)) = arith(expr, ArithOp::Sub, aliases)
        && let Expr::Select {
            cond,
            then,
            otherwise,
        } = plain(floor, aliases)
        && let Expr::Compare(CompareOp::Ge, coordinate, step) = plain(cond, aliases)
        && same(step, mag, stage, aliases)
        && same(then, coordinate, stage, aliases)
        && same(otherwise, mag, stage, aliases)
        && let Some(cell) = kept(coordinate)
    {
        let mag = u64::try_from(literal(mag, stage, aliases)?).ok()?;
        return Some(Moved {
            moved: AxisMove::Clamp(-i64::try_from(mag).ok()?),
            cell,
            extent: None,
        });
    }
    // Wrap: `(c + mag % E) % E` and `(c + E - mag % E) % E`, the index word's
    // own remainder forms.
    let wrapped = |expr: &'a Expr| -> Option<(&'a Expr, &'a Expr)> {
        let (sum, extent) = arith(expr, ArithOp::Rem, aliases)?;
        let (coordinate, step) = arith(sum, ArithOp::Add, aliases)?;
        let (_, step_extent) = arith(step, ArithOp::Rem, aliases)?;
        if !same(step_extent, extent, stage, aliases) {
            return None;
        }
        Some((coordinate, extent))
    };
    let wrapped_back = |expr: &'a Expr| -> Option<(&'a Expr, &'a Expr)> {
        let (sum, extent) = arith(expr, ArithOp::Rem, aliases)?;
        let (coordinate, back) = arith(sum, ArithOp::Add, aliases)?;
        let (room, step) = arith(back, ArithOp::Sub, aliases)?;
        if !same(room, extent, stage, aliases) {
            return None;
        }
        let (_, step_extent) = arith(step, ArithOp::Rem, aliases)?;
        if !same(step_extent, extent, stage, aliases) {
            return None;
        }
        Some((coordinate, extent))
    };
    if let Some((coordinate, extent)) = wrapped(&expr).or_else(|| wrapped_back(&expr))
        && let Some(cell) = kept(coordinate)
    {
        return Some(Moved {
            moved: AxisMove::Wrap,
            cell,
            extent: Some(extent),
        });
    }
    // Clamp down: `select(mag > c, mag, c) - mag`, for a coordinate `c` at
    // least zero, which is `max(c - mag, 0)`.
    if let Some((floor, mag)) = arith(expr, ArithOp::Sub, aliases)
        && let Expr::Select {
            cond,
            then,
            otherwise,
        } = plain(floor, aliases)
        && let Expr::Compare(CompareOp::Gt, step, coordinate) = plain(cond, aliases)
        && same(step, mag, stage, aliases)
        && same(then, mag, stage, aliases)
        && same(otherwise, coordinate, stage, aliases)
        && let Some(cell) = kept(coordinate)
    {
        let mag = u64::try_from(literal(mag, stage, aliases)?).ok()?;
        return Some(Moved {
            moved: AxisMove::Clamp(-i64::try_from(mag).ok()?),
            cell,
            extent: None,
        });
    }
    // Clamp up: `select(last < sum, last, sum)` with
    // `sum = c + select(last < mag, last, mag)`, `last = E - 1`: `min(c + mag, last)`.
    if let Expr::Select {
        cond,
        then,
        otherwise,
    } = plain(expr, aliases)
        && let Expr::Compare(CompareOp::Lt, last, sum) = plain(cond, aliases)
        && same(then, last, stage, aliases)
        && same(otherwise, sum, stage, aliases)
        && let Some((coordinate, bounded)) = arith(sum, ArithOp::Add, aliases)
        && let Some(cell) = kept(coordinate)
        && let Expr::Select {
            cond: fits,
            then: room,
            otherwise: mag,
        } = plain(bounded, aliases)
        && let Expr::Compare(CompareOp::Lt, last_again, mag_again) = plain(fits, aliases)
        && same(last_again, last, stage, aliases)
        && same(room, last, stage, aliases)
        && same(mag_again, mag, stage, aliases)
        && let Some((extent, one)) = arith(last, ArithOp::Sub, aliases)
        && literal(one, stage, aliases)? == 1
    {
        let mag = u64::try_from(literal(mag, stage, aliases)?).ok()?;
        return Some(Moved {
            moved: AxisMove::Clamp(i64::try_from(mag).ok()?),
            cell,
            extent: Some(extent),
        });
    }
    let Expr::Select {
        cond,
        then,
        otherwise,
    } = plain(expr, aliases)
    else {
        return None;
    };
    // Wrap up: `select(step < extent - c, c + select(step < extent - c, step, 0),
    //                  select(step < extent - c, extent - c, step) - (extent - c))`,
    // with `step = mag % extent`.
    if let Some((coordinate, safe_step)) = arith(then, ArithOp::Add, aliases)
        && let Expr::Select {
            cond: fits,
            then: step,
            otherwise: zero,
        } = plain(safe_step, aliases)
        && same(fits, cond, stage, aliases)
        && literal(zero, stage, aliases) == Some(0)
        && let Some(cell) = kept(coordinate)
        && let Some((high_step, room)) = arith(otherwise, ArithOp::Sub, aliases)
        && let Expr::Select {
            cond: fits_again,
            then: room_again,
            otherwise: step_again,
        } = plain(high_step, aliases)
        && same(fits_again, cond, stage, aliases)
        && same(room_again, room, stage, aliases)
        && same(step_again, step, stage, aliases)
        && let Some((extent, coordinate_room)) = arith(room, ArithOp::Sub, aliases)
        && same(coordinate_room, coordinate, stage, aliases)
        && let Some((_, step_extent)) = arith(step, ArithOp::Rem, aliases)
        && same(step_extent, extent, stage, aliases)
        && let Expr::Compare(CompareOp::Lt, fits_step, fits_room) = plain(cond, aliases)
        && same(fits_step, step, stage, aliases)
        && same(fits_room, room, stage, aliases)
    {
        return Some(Moved {
            moved: AxisMove::Wrap,
            cell,
            extent: Some(extent),
        });
    }
    // Wrap down: `select(c >= step, select(c >= step, c, step) - step,
    //                   select(c >= step, 0, c) + extent - step)`,
    // with `step = mag % extent`.
    if let Some((floor, step)) = arith(then, ArithOp::Sub, aliases)
        && let Expr::Select {
            cond: fits,
            then: coordinate,
            otherwise: step_again,
        } = plain(floor, aliases)
        && same(fits, cond, stage, aliases)
        && same(step_again, step, stage, aliases)
        && let Some(cell) = kept(coordinate)
        && let Some((safe, tail)) = arith(otherwise, ArithOp::Add, aliases)
        && let Expr::Select {
            cond: fits_again,
            then: zero,
            otherwise: coordinate_again,
        } = plain(safe, aliases)
        && same(fits_again, cond, stage, aliases)
        && literal(zero, stage, aliases) == Some(0)
        && same(coordinate_again, coordinate, stage, aliases)
        && let Some((extent, tail_step)) = arith(tail, ArithOp::Sub, aliases)
        && same(tail_step, step, stage, aliases)
        && let Some((_, step_extent)) = arith(step, ArithOp::Rem, aliases)
        && same(step_extent, extent, stage, aliases)
        && let Expr::Compare(CompareOp::Ge, ge_coordinate, ge_step) = plain(cond, aliases)
        && same(ge_coordinate, coordinate, stage, aliases)
        && same(ge_step, step, stage, aliases)
    {
        return Some(Moved {
            moved: AxisMove::Wrap,
            cell,
            extent: Some(extent),
        });
    }
    None
}
