//! Per-binding lane-stripe proof for MIR-lowered CPU lane kernels.
//!
//! When every write to a tensor binding in a linear lane kernel lands inside
//! `[offset + lane * stride, offset + (lane + 1) * stride)`, no other lane can write into this
//! lane's stripe. A load from that binding whose runtime index falls inside this lane's own
//! stripe must therefore read the binding's private scratch (seeing this lane's own earlier
//! writes, or the seeded snapshot if unwritten), while a load outside that stripe reads the
//! launch snapshot.

use super::ParamSeed;
use handroll::{FxHashMap, FxHashSet};
use radix_mir_core::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirProjection, MirStatementKind, MirTerminatorKind, MirUnOp, MirValue,
    MirValueId, MirValueKind,
};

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

/// Prove `(stride, offset)` for every tensor binding whose writes in `function` all stay inside
/// `[offset + lane * stride, offset + (lane + 1) * stride)`.
pub(crate) fn row_stripes(
    function: &MirFunction,
    params: &[ParamSeed],
    bulk_targets: &FxHashSet<usize>,
) -> FxHashMap<usize, (i64, i64)> {
    let mut lane_locals = params.iter().filter_map(|seed| match seed {
        ParamSeed::Lane { local } => Some(*local),
        _ => None,
    });
    let Some(lane_local) = lane_locals.next() else {
        return FxHashMap::default();
    };
    if lane_locals.next().is_some() {
        return FxHashMap::default();
    }

    let tensor_bindings: FxHashMap<MirLocalId, usize> = params
        .iter()
        .filter_map(|seed| match seed {
            ParamSeed::Tensor { local, binding, .. } if !bulk_targets.contains(binding) => {
                Some((*local, *binding))
            }
            _ => None,
        })
        .collect();
    if tensor_bindings.is_empty() {
        return FxHashMap::default();
    }

    let values = collect_values(function);
    let (local_assigns, dirty_locals) = collect_local_assigns(function);
    let lane_immutable =
        !dirty_locals.contains(&lane_local) && !local_assigns.contains_key(&lane_local);
    if !lane_immutable {
        return FxHashMap::default();
    }
    let mut single_locals: FxHashMap<MirLocalId, &MirValue> = local_assigns
        .iter()
        .filter(|(local, assigns)| !dirty_locals.contains(local) && assigns.len() == 1)
        .map(|(local, assigns)| (*local, assigns[0].1))
        .collect();
    prune_mutable_aliases(&mut single_locals, lane_local, lane_immutable, &values);

    let block_bounds = collect_loop_bounds(
        function,
        &values,
        &local_assigns,
        &dirty_locals,
        &single_locals,
    );

    let mut rows: FxHashMap<usize, Option<RowExtent>> = FxHashMap::default();
    for block in &function.blocks {
        let bounds = block_bounds.get(&block.id);
        for stmt in &block.statements {
            match &stmt.kind {
                MirStatementKind::Assign { place, .. } => {
                    let MirPlaceBase::Local(local) = place.base else {
                        continue;
                    };
                    let Some(&binding) = tensor_bindings.get(&local) else {
                        continue;
                    };
                    let [MirProjection::Index(idx) | MirProjection::ProvenIndex(idx)] =
                        place.projections.as_slice()
                    else {
                        rows.insert(binding, None);
                        continue;
                    };
                    let valid = stripe_term(idx, lane_local, &values, &single_locals, bounds, 256)
                        .and_then(|term| {
                            (term.lane_coeff > 0).then_some(())?;
                            let hi = term.const_max.checked_add(1)?;
                            (hi.checked_sub(term.const_min)? <= term.lane_coeff).then_some((
                                term.lane_coeff,
                                term.const_min,
                                hi,
                            ))
                        });
                    record_extent(&mut rows, binding, valid);
                }
                MirStatementKind::Call {
                    destination: Some(place),
                    ..
                } => {
                    if let MirPlaceBase::Local(local) = place.base
                        && let Some(&binding) = tensor_bindings.get(&local)
                    {
                        rows.insert(binding, None);
                    }
                }
                _ => {}
            }
        }
    }

    let mut out = FxHashMap::default();
    for (binding, extent) in rows {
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
        out.insert(binding, (stride, offset));
    }
    out
}

fn record_extent(
    rows: &mut FxHashMap<usize, Option<RowExtent>>,
    binding: usize,
    valid: Option<(i128, i128, i128)>,
) {
    match (rows.get_mut(&binding), valid) {
        (None, Some((stride, min_lo, max_hi))) => {
            rows.insert(
                binding,
                Some(RowExtent {
                    stride,
                    min_lo,
                    max_hi,
                }),
            );
        }
        (None, None) => {
            rows.insert(binding, None);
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
                rows.insert(binding, None);
            }
        }
        (Some(None), _) => {}
    }
}

fn prune_mutable_aliases(
    single_locals: &mut FxHashMap<MirLocalId, &MirValue>,
    lane_local: MirLocalId,
    lane_immutable: bool,
    values: &FxHashMap<MirValueId, &MirValue>,
) {
    loop {
        let mut removed = Vec::new();
        for (&local, &value) in single_locals.iter() {
            if !value_uses_only_immutable_locals(
                value,
                lane_local,
                lane_immutable,
                values,
                single_locals,
                64,
            ) {
                removed.push(local);
            }
        }
        if removed.is_empty() {
            break;
        }
        for local in removed {
            single_locals.remove(&local);
        }
    }
}

fn value_uses_only_immutable_locals(
    value: &MirValue,
    lane_local: MirLocalId,
    lane_immutable: bool,
    values: &FxHashMap<MirValueId, &MirValue>,
    single_locals: &FxHashMap<MirLocalId, &MirValue>,
    depth: usize,
) -> bool {
    if depth == 0 {
        return false;
    }
    match &value.kind {
        MirValueKind::Operand(op) => operand_uses_only_immutable_locals(
            op,
            lane_local,
            lane_immutable,
            values,
            single_locals,
            depth - 1,
        ),
        MirValueKind::Unary { operand, .. } => operand_uses_only_immutable_locals(
            operand,
            lane_local,
            lane_immutable,
            values,
            single_locals,
            depth - 1,
        ),
        MirValueKind::Binary { lhs, rhs, .. } => {
            operand_uses_only_immutable_locals(
                lhs,
                lane_local,
                lane_immutable,
                values,
                single_locals,
                depth - 1,
            ) && operand_uses_only_immutable_locals(
                rhs,
                lane_local,
                lane_immutable,
                values,
                single_locals,
                depth - 1,
            )
        }
        _ => false,
    }
}

fn operand_uses_only_immutable_locals(
    operand: &MirOperand,
    lane_local: MirLocalId,
    lane_immutable: bool,
    values: &FxHashMap<MirValueId, &MirValue>,
    single_locals: &FxHashMap<MirLocalId, &MirValue>,
    depth: usize,
) -> bool {
    if depth == 0 {
        return false;
    }
    match operand {
        MirOperand::Constant(_) => true,
        MirOperand::Value(id) => values.get(id).is_some_and(|value| {
            value_uses_only_immutable_locals(
                value,
                lane_local,
                lane_immutable,
                values,
                single_locals,
                depth - 1,
            )
        }),
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => {
            (*local == lane_local && lane_immutable) || single_locals.contains_key(local)
        }
        _ => false,
    }
}

fn collect_values(function: &MirFunction) -> FxHashMap<MirValueId, &MirValue> {
    let mut values = FxHashMap::default();
    for block in &function.blocks {
        for stmt in &block.statements {
            if let MirStatementKind::Assign { value, .. } = &stmt.kind {
                values.insert(value.id, value);
            }
        }
    }
    values
}

fn collect_local_assigns(
    function: &MirFunction,
) -> (
    FxHashMap<MirLocalId, Vec<(MirBlockId, &MirValue)>>,
    FxHashSet<MirLocalId>,
) {
    let mut assigns: FxHashMap<MirLocalId, Vec<(MirBlockId, &MirValue)>> = FxHashMap::default();
    let mut dirty = FxHashSet::default();
    for block in &function.blocks {
        for stmt in &block.statements {
            match &stmt.kind {
                MirStatementKind::Assign { place, value } => {
                    if let MirPlaceBase::Local(local) = place.base
                        && place.projections.is_empty()
                    {
                        assigns.entry(local).or_default().push((block.id, value));
                    }
                }
                MirStatementKind::Call {
                    destination: Some(place),
                    ..
                } => {
                    if let MirPlaceBase::Local(local) = place.base {
                        dirty.insert(local);
                    }
                }
                _ => {}
            }
        }
    }
    (assigns, dirty)
}

fn collect_loop_bounds(
    function: &MirFunction,
    values: &FxHashMap<MirValueId, &MirValue>,
    local_assigns: &FxHashMap<MirLocalId, Vec<(MirBlockId, &MirValue)>>,
    dirty_locals: &FxHashSet<MirLocalId>,
    single_locals: &FxHashMap<MirLocalId, &MirValue>,
) -> FxHashMap<MirBlockId, FxHashMap<MirLocalId, (i128, i128)>> {
    let mut out: FxHashMap<MirBlockId, FxHashMap<MirLocalId, (i128, i128)>> = FxHashMap::default();
    let block_map: FxHashMap<MirBlockId, &MirBlock> =
        function.blocks.iter().map(|b| (b.id, b)).collect();
    let Some(entry) = function.blocks.first().map(|b| b.id) else {
        return out;
    };
    let (preds, dom) = compute_dominators(entry, &block_map);

    for header in &function.blocks {
        let MirTerminatorKind::Branch {
            condition,
            then_block,
            else_block,
        } = &header.terminator.kind
        else {
            continue;
        };
        if preds
            .get(then_block)
            .is_some_and(|p| p.as_slice() != [header.id])
            || !preds.contains_key(then_block)
        {
            continue;
        }
        let Some((op, lhs, rhs)) = resolve_binary(condition, values) else {
            continue;
        };
        let (counter, hi_inclusive) = match (
            op,
            local_of_operand(lhs),
            const_int(rhs, values, single_locals),
        ) {
            (MirBinOp::Lt, Some(counter), Some(hi)) => {
                let Some(hi_inc) = hi.checked_sub(1) else {
                    continue;
                };
                (counter, hi_inc)
            }
            (MirBinOp::LtEq, Some(counter), Some(hi)) => (counter, hi),
            _ => continue,
        };
        if dirty_locals.contains(&counter) || block_writes_local(header, counter) {
            continue;
        }
        let Some(assigns) = local_assigns.get(&counter) else {
            continue;
        };
        if assigns.len() != 2 {
            continue;
        }
        let mut init_lo = None;
        let mut step_block = None;
        for &(bid, assign) in assigns {
            if let Some(c) = const_int_value(assign, values, single_locals) {
                init_lo = Some((bid, c));
            } else if is_positive_step(assign, counter, values, single_locals) {
                step_block = Some(bid);
            }
        }
        let (Some((init_block, lo)), Some(step_block)) = (init_lo, step_block) else {
            continue;
        };
        if lo > hi_inclusive
            || !dom.get(&header.id).is_some_and(|d| d.contains(&init_block))
            || !dom.get(&step_block).is_some_and(|d| d.contains(then_block))
        {
            continue;
        }

        // BFS from `then_block` stopping at `header.id`, `else_block`, counter writes,
        // and any block not dominated by `then_block`.
        let mut visited = FxHashSet::default();
        let mut stack = vec![*then_block];
        while let Some(bid) = stack.pop() {
            if bid == header.id || bid == *else_block || !visited.insert(bid) {
                continue;
            }
            if !dom.get(&bid).is_some_and(|d| d.contains(then_block)) {
                continue;
            }
            let Some(block) = block_map.get(&bid) else {
                continue;
            };
            if block_writes_local(block, counter) {
                continue;
            }
            out.entry(bid)
                .or_default()
                .insert(counter, (lo, hi_inclusive));
            for succ in block_successors(block) {
                stack.push(succ);
            }
        }
    }
    out
}

fn block_successors(block: &MirBlock) -> Vec<MirBlockId> {
    match &block.terminator.kind {
        MirTerminatorKind::Goto(target) => vec![*target],
        MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } => vec![*then_block, *else_block],
        MirTerminatorKind::Switch { cases, default, .. } => {
            let mut out: Vec<MirBlockId> = cases.iter().map(|c| c.target).collect();
            out.push(*default);
            out
        }
        _ => Vec::new(),
    }
}

fn compute_dominators(
    entry: MirBlockId,
    block_map: &FxHashMap<MirBlockId, &MirBlock>,
) -> (
    FxHashMap<MirBlockId, Vec<MirBlockId>>,
    FxHashMap<MirBlockId, FxHashSet<MirBlockId>>,
) {
    let mut reachable = Vec::new();
    let mut seen = FxHashSet::default();
    let mut stack = vec![entry];
    while let Some(bid) = stack.pop() {
        if !seen.insert(bid) {
            continue;
        }
        reachable.push(bid);
        if let Some(block) = block_map.get(&bid) {
            for succ in block_successors(block) {
                stack.push(succ);
            }
        }
    }

    let mut preds: FxHashMap<MirBlockId, Vec<MirBlockId>> = FxHashMap::default();
    for &bid in &reachable {
        if let Some(block) = block_map.get(&bid) {
            for succ in block_successors(block) {
                preds.entry(succ).or_default().push(bid);
            }
        }
    }

    let all: FxHashSet<MirBlockId> = reachable.iter().copied().collect();
    let mut dom: FxHashMap<MirBlockId, FxHashSet<MirBlockId>> = FxHashMap::default();
    for &bid in &reachable {
        if bid == entry {
            let mut s = FxHashSet::default();
            s.insert(entry);
            dom.insert(bid, s);
        } else {
            dom.insert(bid, all.clone());
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &bid in &reachable {
            if bid == entry {
                continue;
            }
            let Some(pred_list) = preds.get(&bid) else {
                continue;
            };
            let mut iter = pred_list.iter().filter(|p| seen.contains(p));
            let Some(first) = iter.next() else {
                continue;
            };
            let mut next = dom[first].clone();
            for p in iter {
                let p_dom = &dom[p];
                next.retain(|d| p_dom.contains(d));
            }
            next.insert(bid);
            if next != dom[&bid] {
                dom.insert(bid, next);
                changed = true;
            }
        }
    }

    (preds, dom)
}

fn block_writes_local(block: &MirBlock, target: MirLocalId) -> bool {
    block.statements.iter().any(|stmt| match &stmt.kind {
        MirStatementKind::Assign { place, .. } => {
            matches!(place.base, MirPlaceBase::Local(l) if l == target && place.projections.is_empty())
        }
        MirStatementKind::Call {
            destination: Some(place),
            ..
        } => matches!(place.base, MirPlaceBase::Local(l) if l == target),
        _ => false,
    })
}

fn resolve_binary<'a>(
    operand: &'a MirOperand,
    values: &'a FxHashMap<MirValueId, &'a MirValue>,
) -> Option<(MirBinOp, &'a MirOperand, &'a MirOperand)> {
    let MirOperand::Value(id) = operand else {
        return None;
    };
    let value = values.get(id)?;
    match &value.kind {
        MirValueKind::Binary { op, lhs, rhs } => Some((*op, lhs, rhs)),
        MirValueKind::Operand(inner) => resolve_binary(inner, values),
        _ => None,
    }
}

fn local_of_operand(operand: &MirOperand) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => Some(*local),
        _ => None,
    }
}

fn is_positive_step(
    value: &MirValue,
    counter: MirLocalId,
    values: &FxHashMap<MirValueId, &MirValue>,
    single_locals: &FxHashMap<MirLocalId, &MirValue>,
) -> bool {
    let mut current = value;
    for _ in 0..8 {
        match &current.kind {
            MirValueKind::Operand(MirOperand::Value(id)) => {
                let Some(next) = values.get(id) else {
                    return false;
                };
                current = next;
            }
            MirValueKind::Binary {
                op: MirBinOp::Add,
                lhs,
                rhs,
            } => {
                return match (
                    local_of_operand(lhs),
                    const_int(rhs, values, single_locals),
                    const_int(lhs, values, single_locals),
                    local_of_operand(rhs),
                ) {
                    (Some(l), Some(s), _, _) if l == counter && s > 0 => true,
                    (_, _, Some(s), Some(l)) if l == counter && s > 0 => true,
                    _ => false,
                };
            }
            _ => return false,
        }
    }
    false
}

fn const_int(
    operand: &MirOperand,
    values: &FxHashMap<MirValueId, &MirValue>,
    single_locals: &FxHashMap<MirLocalId, &MirValue>,
) -> Option<i128> {
    match operand {
        MirOperand::Constant(MirConstant::Int(v)) => Some(i128::from(*v)),
        MirOperand::Constant(MirConstant::UInt(v)) => Some(i128::from(*v)),
        MirOperand::Value(id) => {
            let value = values.get(id)?;
            const_int_value(value, values, single_locals)
        }
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => {
            let value = single_locals.get(local)?;
            const_int_value(value, values, single_locals)
        }
        _ => None,
    }
}

fn const_int_value(
    value: &MirValue,
    values: &FxHashMap<MirValueId, &MirValue>,
    single_locals: &FxHashMap<MirLocalId, &MirValue>,
) -> Option<i128> {
    match &value.kind {
        MirValueKind::Operand(op) => const_int(op, values, single_locals),
        MirValueKind::Unary {
            op: MirUnOp::Neg,
            operand,
        } => const_int(operand, values, single_locals)?.checked_neg(),
        _ => None,
    }
}

fn stripe_term(
    operand: &MirOperand,
    lane_local: MirLocalId,
    values: &FxHashMap<MirValueId, &MirValue>,
    single_locals: &FxHashMap<MirLocalId, &MirValue>,
    bounds: Option<&FxHashMap<MirLocalId, (i128, i128)>>,
    depth: usize,
) -> Option<StripeTerm> {
    if depth == 0 {
        return None;
    }
    match operand {
        MirOperand::Constant(MirConstant::Int(v)) => Some(StripeTerm {
            lane_coeff: 0,
            const_min: i128::from(*v),
            const_max: i128::from(*v),
        }),
        MirOperand::Constant(MirConstant::UInt(v)) => Some(StripeTerm {
            lane_coeff: 0,
            const_min: i128::from(*v),
            const_max: i128::from(*v),
        }),
        MirOperand::Value(id) => {
            let value = values.get(id)?;
            stripe_term_value(value, lane_local, values, single_locals, bounds, depth - 1)
        }
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => {
            if *local == lane_local {
                return Some(StripeTerm {
                    lane_coeff: 1,
                    const_min: 0,
                    const_max: 0,
                });
            }
            if let Some(&(lo, hi)) = bounds.and_then(|b| b.get(local)) {
                return Some(StripeTerm {
                    lane_coeff: 0,
                    const_min: lo,
                    const_max: hi,
                });
            }
            let value = single_locals.get(local)?;
            stripe_term_value(value, lane_local, values, single_locals, bounds, depth - 1)
        }
        _ => None,
    }
}

fn stripe_term_value(
    value: &MirValue,
    lane_local: MirLocalId,
    values: &FxHashMap<MirValueId, &MirValue>,
    single_locals: &FxHashMap<MirLocalId, &MirValue>,
    bounds: Option<&FxHashMap<MirLocalId, (i128, i128)>>,
    depth: usize,
) -> Option<StripeTerm> {
    if depth == 0 {
        return None;
    }
    match &value.kind {
        MirValueKind::Operand(op) => {
            stripe_term(op, lane_local, values, single_locals, bounds, depth - 1)
        }
        MirValueKind::Unary {
            op: MirUnOp::Neg,
            operand,
        } => {
            let t = stripe_term(
                operand,
                lane_local,
                values,
                single_locals,
                bounds,
                depth - 1,
            )?;
            Some(StripeTerm {
                lane_coeff: t.lane_coeff.checked_neg()?,
                const_min: t.const_max.checked_neg()?,
                const_max: t.const_min.checked_neg()?,
            })
        }
        MirValueKind::Binary { op, lhs, rhs } => match op {
            MirBinOp::Add => {
                let l = stripe_term(lhs, lane_local, values, single_locals, bounds, depth - 1)?;
                let r = stripe_term(rhs, lane_local, values, single_locals, bounds, depth - 1)?;
                Some(StripeTerm {
                    lane_coeff: l.lane_coeff.checked_add(r.lane_coeff)?,
                    const_min: l.const_min.checked_add(r.const_min)?,
                    const_max: l.const_max.checked_add(r.const_max)?,
                })
            }
            MirBinOp::Sub => {
                let l = stripe_term(lhs, lane_local, values, single_locals, bounds, depth - 1)?;
                let r = stripe_term(rhs, lane_local, values, single_locals, bounds, depth - 1)?;
                Some(StripeTerm {
                    lane_coeff: l.lane_coeff.checked_sub(r.lane_coeff)?,
                    const_min: l.const_min.checked_sub(r.const_max)?,
                    const_max: l.const_max.checked_sub(r.const_min)?,
                })
            }
            MirBinOp::Mul => {
                let l = stripe_term(lhs, lane_local, values, single_locals, bounds, depth - 1)?;
                let r = stripe_term(rhs, lane_local, values, single_locals, bounds, depth - 1)?;
                if l.lane_coeff == 0 && l.const_min == l.const_max {
                    scale_term(r, l.const_min)
                } else if r.lane_coeff == 0 && r.const_min == r.const_max {
                    scale_term(l, r.const_min)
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
