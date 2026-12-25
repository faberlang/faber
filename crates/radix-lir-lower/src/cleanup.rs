//! Target-free post-lowering cleanup for LIR functions.
//!
//! 1. Threads empty, parameterless jump-only trampoline blocks (excluding the
//!    entry block `bb0`) transitively across `Jump`, `Branch`, and `Switch`
//!    terminators, with cycle detection so empty loops terminate safely.
//! 2. Prunes basic blocks unreachable from `bb0`, preserving relative order.
//! 3. Forwards intra-block exact-match `store` → `load` pairs on non-escaping
//!    `SlotKind::Local` stack slots.
//! 4. Eliminates overwritten intra-block dead stores and whole-function
//!    write-only non-escaping `SlotKind::Local` stores, drops dead local
//!    `StackAddr` instructions, and prunes unreferenced `SlotKind::Local` slots.
//! 5. Folds redundant integer width conversions (`SExt`/`ZExt`/`Trunc`
//!    identities, extend→truncate round-trips, nested truncates, and same-sign
//!    nested extends) and prunes dead pure integer conversions.

use radix_lir::{BlockId, ConvertOp, Function, Inst, Op, SlotId, SlotKind, Term, Ty, ValId};
use std::collections::{HashMap, HashSet};

/// Fold empty jump-only trampolines, prune unreachable blocks, forward
/// intra-block non-escaping local-slot `store` → `load` pairs, eliminate
/// dead stores and write-only non-escaping `SlotKind::Local` slots, and fold
/// redundant integer `SExt`/`ZExt`/`Trunc` conversions.
pub(crate) fn cleanup_function(func: &mut Function) {
    thread_trampolines(func);
    prune_unreachable_blocks(func);
    if let Some(analysis) = analyze_local_slots(func) {
        forward_local_stores(func, &analysis);
        eliminate_dead_local_stores(func, &analysis);
        prune_dead_stack_addrs_and_local_slots(func, &analysis.local_slots);
    }
    fold_int_converts(func);
}

fn thread_trampolines(func: &mut Function) {
    let mut trampolines: HashMap<BlockId, BlockId> = HashMap::new();
    for block in &func.blocks {
        if block.id == BlockId(0) || !block.params.is_empty() || !block.insts.is_empty() {
            continue;
        }
        if let Term::Jump { target, args } = &block.term
            && args.is_empty()
            && *target != block.id
        {
            trampolines.insert(block.id, *target);
        }
    }

    if trampolines.is_empty() {
        return;
    }

    for block in &mut func.blocks {
        match &mut block.term {
            Term::Jump { target, args } => {
                if args.is_empty() {
                    *target = resolve_target(*target, &trampolines);
                }
            }
            Term::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                if then_args.is_empty() {
                    *then_bb = resolve_target(*then_bb, &trampolines);
                }
                if else_args.is_empty() {
                    *else_bb = resolve_target(*else_bb, &trampolines);
                }
            }
            Term::Switch {
                cases,
                default_bb,
                default_args,
                ..
            } => {
                for case in cases {
                    if case.args.is_empty() {
                        case.target = resolve_target(case.target, &trampolines);
                    }
                }
                if default_args.is_empty() {
                    *default_bb = resolve_target(*default_bb, &trampolines);
                }
            }
            Term::Return { .. } | Term::Trap { .. } | Term::Unreachable => {}
        }
    }
}

fn resolve_target(start: BlockId, trampolines: &HashMap<BlockId, BlockId>) -> BlockId {
    let Some(&next) = trampolines.get(&start) else {
        return start;
    };
    if !trampolines.contains_key(&next) {
        return next;
    }
    let mut visited = HashSet::new();
    visited.insert(start);
    let mut cur = next;
    while let Some(&hop) = trampolines.get(&cur) {
        if !visited.insert(cur) {
            break;
        }
        cur = hop;
    }
    cur
}

fn prune_unreachable_blocks(func: &mut Function) {
    let block_index: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(idx, block)| (block.id, idx))
        .collect();

    if !block_index.contains_key(&BlockId(0)) {
        return;
    }

    let mut reachable = HashSet::with_capacity(func.blocks.len());
    let mut worklist = Vec::with_capacity(func.blocks.len());
    reachable.insert(BlockId(0));
    worklist.push(BlockId(0));

    while let Some(id) = worklist.pop() {
        let Some(&idx) = block_index.get(&id) else {
            continue;
        };
        let block = &func.blocks[idx];
        let mut visit = |target: BlockId| {
            if reachable.insert(target) {
                worklist.push(target);
            }
        };
        match &block.term {
            Term::Jump { target, .. } => visit(*target),
            Term::Branch {
                then_bb, else_bb, ..
            } => {
                visit(*then_bb);
                visit(*else_bb);
            }
            Term::Switch {
                cases, default_bb, ..
            } => {
                for case in cases {
                    visit(case.target);
                }
                visit(*default_bb);
            }
            Term::Return { .. } | Term::Trap { .. } | Term::Unreachable => {}
        }
    }

    if reachable.len() < func.blocks.len() {
        func.blocks.retain(|block| reachable.contains(&block.id));
    }
}

#[derive(Clone, Copy)]
struct TrackedStore {
    offset: i32,
    size: u32,
    ty: Ty,
    val: ValId,
}

struct LocalSlotAnalysis {
    local_slots: HashSet<SlotId>,
    val_types: HashMap<ValId, Ty>,
    stack_addrs: HashMap<ValId, SlotId>,
    escaping: HashSet<SlotId>,
}

fn analyze_local_slots(func: &Function) -> Option<LocalSlotAnalysis> {
    let local_slots: HashSet<SlotId> = func
        .slots
        .iter()
        .filter(|slot| slot.kind == SlotKind::Local)
        .map(|slot| slot.id)
        .collect();
    if local_slots.is_empty() {
        return None;
    }

    let mut val_types: HashMap<ValId, Ty> = HashMap::new();
    let mut stack_addrs: HashMap<ValId, SlotId> = HashMap::new();
    let mut escaping: HashSet<SlotId> = HashSet::new();

    for block in &func.blocks {
        for &(val, ty) in &block.params {
            val_types.insert(val, ty);
        }
        for inst in &block.insts {
            for &(val, ty) in &inst.results {
                val_types.insert(val, ty);
            }
            if let Op::StackAddr(slot) = inst.op
                && local_slots.contains(&slot)
            {
                if let [(res, _)] = inst.results.as_slice() {
                    stack_addrs.insert(*res, slot);
                } else {
                    escaping.insert(slot);
                }
            }
        }
    }

    if !stack_addrs.is_empty() {
        mark_escaping_uses(func, &stack_addrs, &mut escaping);
    }

    Some(LocalSlotAnalysis {
        local_slots,
        val_types,
        stack_addrs,
        escaping,
    })
}

/// Forward intra-block non-volatile `store` → `load` pairs on non-escaping
/// `SlotKind::Local` stack slots, rewriting all downstream uses of the folded
/// load result (including cross-block uses, since the stored value strictly
/// dominates the removed load).
fn forward_local_stores(func: &mut Function, analysis: &LocalSlotAnalysis) {
    if analysis.stack_addrs.is_empty() || analysis.escaping.len() == analysis.local_slots.len() {
        return;
    }

    let mut replacements: HashMap<ValId, ValId> = HashMap::new();
    let mut tracked: HashMap<SlotId, Vec<TrackedStore>> = HashMap::new();

    for block in &mut func.blocks {
        tracked.clear();
        block.insts.retain(|inst| match &inst.op {
            Op::Store {
                addr,
                offset,
                val,
                flags,
            } if !flags.volatile => {
                if let Some(&slot) = analysis.stack_addrs.get(addr)
                    && !analysis.escaping.contains(&slot)
                {
                    let resolved = resolve_val(*val, &replacements);
                    if let Some(&val_ty) = analysis.val_types.get(&resolved) {
                        let val_size = val_ty.canonical_byte_size();
                        let entries = tracked.entry(slot).or_default();
                        entries.retain(|entry| {
                            !ranges_overlap(entry.offset, entry.size, *offset, val_size)
                        });
                        entries.push(TrackedStore {
                            offset: *offset,
                            size: val_size,
                            ty: val_ty,
                            val: resolved,
                        });
                    } else {
                        // EDGE: unknown value type (malformed IR); invalidate slot conservatively.
                        tracked.remove(&slot);
                    }
                }
                true
            }
            Op::Load {
                addr,
                offset,
                ty,
                flags,
            } if !flags.volatile => {
                if let Some(&slot) = analysis.stack_addrs.get(addr)
                    && !analysis.escaping.contains(&slot)
                    && let [(load_res, _)] = inst.results.as_slice()
                    && let Some(entries) = tracked.get(&slot)
                    && let Some(entry) = entries
                        .iter()
                        .find(|entry| entry.offset == *offset && entry.ty == *ty)
                {
                    replacements.insert(*load_res, entry.val);
                    return false;
                }
                true
            }
            _ => true,
        });
    }

    apply_val_replacements(func, &replacements);
}

/// Drop intra-block overwritten non-volatile stores to non-escaping
/// `SlotKind::Local` slots, then drop all non-volatile stores to any
/// non-escaping `SlotKind::Local` slot with zero remaining loads in `func`.
fn eliminate_dead_local_stores(func: &mut Function, analysis: &LocalSlotAnalysis) {
    if analysis.stack_addrs.is_empty() || analysis.escaping.len() == analysis.local_slots.len() {
        return;
    }

    let mut loaded_slots: HashSet<SlotId> = HashSet::new();
    let mut stored_slots: HashSet<SlotId> = HashSet::new();
    let mut covered: HashMap<SlotId, Vec<(i64, i64)>> = HashMap::new();

    for block in &mut func.blocks {
        covered.clear();
        let mut keep = vec![true; block.insts.len()];

        for idx in (0..block.insts.len()).rev() {
            match &block.insts[idx].op {
                Op::Store {
                    addr,
                    offset,
                    val,
                    flags,
                } if !flags.volatile => {
                    if let Some(&slot) = analysis.stack_addrs.get(addr)
                        && !analysis.escaping.contains(&slot)
                    {
                        if let Some(&val_ty) = analysis.val_types.get(val) {
                            let start = i64::from(*offset);
                            let end = start + i64::from(val_ty.canonical_byte_size());
                            let intervals = covered.entry(slot).or_default();
                            if is_interval_covered(intervals, start, end) {
                                keep[idx] = false;
                            } else {
                                insert_interval(intervals, start, end);
                                stored_slots.insert(slot);
                            }
                        } else {
                            // EDGE: unknown value type (malformed IR); retain store conservatively.
                            stored_slots.insert(slot);
                        }
                    }
                }
                Op::Load {
                    addr,
                    offset,
                    ty,
                    flags,
                } if !flags.volatile => {
                    if let Some(&slot) = analysis.stack_addrs.get(addr)
                        && !analysis.escaping.contains(&slot)
                    {
                        loaded_slots.insert(slot);
                        let start = i64::from(*offset);
                        let end = start + i64::from(ty.canonical_byte_size());
                        if let Some(intervals) = covered.get_mut(&slot) {
                            subtract_interval(intervals, start, end);
                        }
                    }
                }
                _ => {}
            }
        }

        if keep.iter().any(|&k| !k) {
            let mut keep_iter = keep.into_iter();
            block.insts.retain(|_| keep_iter.next().unwrap_or(true));
        }
    }

    if !stored_slots.iter().any(|slot| !loaded_slots.contains(slot)) {
        return;
    }

    for block in &mut func.blocks {
        block.insts.retain(|inst| {
            if let Op::Store { addr, flags, .. } = &inst.op
                && !flags.volatile
                && let Some(&slot) = analysis.stack_addrs.get(addr)
                && !analysis.escaping.contains(&slot)
                && !loaded_slots.contains(&slot)
            {
                return false;
            }
            true
        });
    }
}

/// Remove unused `Op::StackAddr` instructions for `SlotKind::Local` slots and
/// prune `SlotKind::Local` declarations that are no longer referenced anywhere.
/// Never touches `SlotKind::OutParam` slots or referenced/escaping local slots.
fn prune_dead_stack_addrs_and_local_slots(func: &mut Function, local_slots: &HashSet<SlotId>) {
    let used_vals = collect_used_vals(func);

    let mut referenced_slots: HashSet<SlotId> = HashSet::new();
    for block in &mut func.blocks {
        block.insts.retain(|inst| {
            if let Op::StackAddr(slot) = inst.op {
                if local_slots.contains(&slot)
                    && let [(res, _)] = inst.results.as_slice()
                    && !used_vals.contains(res)
                {
                    return false;
                }
                referenced_slots.insert(slot);
            }
            true
        });
    }

    func.slots
        .retain(|slot| slot.kind != SlotKind::Local || referenced_slots.contains(&slot.id));
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IntConvertKind {
    SExt,
    ZExt,
    Trunc,
}

impl IntConvertKind {
    const fn from_convert_op(op: ConvertOp) -> Option<Self> {
        match op {
            ConvertOp::SExt => Some(Self::SExt),
            ConvertOp::ZExt => Some(Self::ZExt),
            ConvertOp::Trunc => Some(Self::Trunc),
            ConvertOp::SIntToFloat
            | ConvertOp::UIntToFloat
            | ConvertOp::FloatToSInt(_)
            | ConvertOp::FloatToUInt(_)
            | ConvertOp::FloatPromote
            | ConvertOp::FloatDemote
            | ConvertOp::Bitcast => None,
        }
    }

    const fn to_convert_op(self) -> ConvertOp {
        match self {
            Self::SExt => ConvertOp::SExt,
            Self::ZExt => ConvertOp::ZExt,
            Self::Trunc => ConvertOp::Trunc,
        }
    }
}

#[derive(Clone, Copy)]
struct IntConvertDef {
    kind: IntConvertKind,
    src: ValId,
    src_bits: u32,
    dst: Ty,
    dst_bits: u32,
}

enum ConvertFold {
    ReplaceWith(ValId),
    RewriteOp { op: ConvertOp, src: ValId },
}

/// Fold redundant integer `SExt`/`ZExt`/`Trunc` conversions (same-width
/// identities, extend→truncate round-trips, nested truncates, and same-sign
/// nested extends) and prune pure integer conversion instructions whose
/// results have zero remaining uses.
fn fold_int_converts(func: &mut Function) {
    let mut val_types: HashMap<ValId, Ty> = HashMap::new();
    let mut inst_count: usize = 0;
    for block in &func.blocks {
        for &(val, ty) in &block.params {
            val_types.insert(val, ty);
        }
        inst_count += block.insts.len();
        for inst in &block.insts {
            for &(val, ty) in &inst.results {
                val_types.insert(val, ty);
            }
        }
    }
    if inst_count == 0 {
        return;
    }

    let mut converts: HashMap<ValId, IntConvertDef> = HashMap::new();
    let mut replacements: HashMap<ValId, ValId> = HashMap::new();

    for _ in 0..=inst_count {
        converts.clear();
        for block in &func.blocks {
            for inst in &block.insts {
                if let Some((res, def)) = parse_int_convert(inst, &val_types) {
                    converts.insert(res, def);
                }
            }
        }
        if converts.is_empty() {
            break;
        }

        replacements.clear();
        let mut op_rewritten = false;

        for block in &mut func.blocks {
            for inst in &mut block.insts {
                let Some((res, def)) = parse_int_convert(inst, &val_types) else {
                    continue;
                };
                match fold_int_convert_step(res, def, &converts) {
                    Some(ConvertFold::ReplaceWith(target)) if target != res => {
                        replacements.insert(res, target);
                    }
                    Some(ConvertFold::RewriteOp { op, src }) => {
                        let new_op = Op::Convert {
                            op,
                            src,
                            dst: def.dst,
                        };
                        if inst.op != new_op {
                            inst.op = new_op;
                            op_rewritten = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        let uses_rewritten = apply_val_replacements(func, &replacements);
        let dce_removed = prune_dead_int_converts(func);

        if !op_rewritten && !uses_rewritten && !dce_removed {
            break;
        }
    }
}

fn parse_int_convert(
    inst: &Inst,
    val_types: &HashMap<ValId, Ty>,
) -> Option<(ValId, IntConvertDef)> {
    let Op::Convert { op, src, dst } = inst.op else {
        return None;
    };
    let kind = IntConvertKind::from_convert_op(op)?;
    let [(res, res_ty)] = inst.results.as_slice() else {
        return None;
    };
    if *res_ty != dst {
        return None;
    }
    let src_ty = val_types.get(&src).copied()?;
    let (Some(src_bits), Some(dst_bits)) = (src_ty.int_bits(), dst.int_bits()) else {
        return None;
    };
    Some((
        *res,
        IntConvertDef {
            kind,
            src,
            src_bits,
            dst,
            dst_bits,
        },
    ))
}

fn fold_int_convert_step(
    res: ValId,
    def: IntConvertDef,
    converts: &HashMap<ValId, IntConvertDef>,
) -> Option<ConvertFold> {
    if def.src == res {
        return None;
    }
    if def.src_bits == def.dst_bits {
        return Some(ConvertFold::ReplaceWith(def.src));
    }
    let outer_valid = match def.kind {
        IntConvertKind::SExt | IntConvertKind::ZExt => def.dst_bits > def.src_bits,
        IntConvertKind::Trunc => def.dst_bits < def.src_bits,
    };
    if !outer_valid {
        return None;
    }

    let inner = converts.get(&def.src)?;
    if inner.src == res || inner.dst_bits != def.src_bits {
        return None;
    }

    let w1 = inner.src_bits;
    let w2 = inner.dst_bits;
    let w3 = def.dst_bits;

    match (inner.kind, def.kind) {
        (IntConvertKind::SExt | IntConvertKind::ZExt, IntConvertKind::Trunc)
            if w1 < w2 && w3 < w2 =>
        {
            if w3 == w1 {
                Some(ConvertFold::ReplaceWith(inner.src))
            } else if w3 < w1 {
                Some(ConvertFold::RewriteOp {
                    op: ConvertOp::Trunc,
                    src: inner.src,
                })
            } else {
                Some(ConvertFold::RewriteOp {
                    op: inner.kind.to_convert_op(),
                    src: inner.src,
                })
            }
        }
        (IntConvertKind::Trunc, IntConvertKind::Trunc) if w3 < w2 && w2 < w1 => {
            Some(ConvertFold::RewriteOp {
                op: ConvertOp::Trunc,
                src: inner.src,
            })
        }
        (IntConvertKind::SExt, IntConvertKind::SExt) if w1 < w2 && w2 < w3 => {
            Some(ConvertFold::RewriteOp {
                op: ConvertOp::SExt,
                src: inner.src,
            })
        }
        (IntConvertKind::ZExt, IntConvertKind::ZExt) if w1 < w2 && w2 < w3 => {
            Some(ConvertFold::RewriteOp {
                op: ConvertOp::ZExt,
                src: inner.src,
            })
        }
        // EDGE: `sext(zext(x))`, `zext(sext(x))`, and `ext(trunc(x))` change bit
        // meaning across widths and must never be collapsed.
        _ => None,
    }
}

/// Drop pure integer conversion (`SExt`/`ZExt`/`Trunc`) instructions whose
/// result has zero remaining uses. Never drops trapping or side-effecting ops.
fn prune_dead_int_converts(func: &mut Function) -> bool {
    let mut removed_any = false;
    loop {
        let used_vals = collect_used_vals(func);
        let mut removed_this_round = false;
        for block in &mut func.blocks {
            let before = block.insts.len();
            block.insts.retain(|inst| {
                if let Op::Convert { op, .. } = inst.op
                    && IntConvertKind::from_convert_op(op).is_some()
                    && let [(res, _)] = inst.results.as_slice()
                    && !used_vals.contains(res)
                {
                    return false;
                }
                true
            });
            if block.insts.len() < before {
                removed_this_round = true;
            }
        }
        if !removed_this_round {
            break;
        }
        removed_any = true;
    }
    removed_any
}

fn collect_used_vals(func: &Function) -> HashSet<ValId> {
    let mut used_vals: HashSet<ValId> = HashSet::new();
    for block in &func.blocks {
        for inst in &block.insts {
            for_each_op_val(&inst.op, &mut |val| {
                used_vals.insert(val);
            });
        }
        for_each_term_val(&block.term, &mut |val| {
            used_vals.insert(val);
        });
    }
    used_vals
}

fn apply_val_replacements(func: &mut Function, replacements: &HashMap<ValId, ValId>) -> bool {
    if replacements.is_empty() {
        return false;
    }
    let mut changed = false;
    for block in &mut func.blocks {
        for inst in &mut block.insts {
            for_each_op_val_mut(&mut inst.op, |val| {
                let next = resolve_val(*val, replacements);
                if next != *val {
                    *val = next;
                    changed = true;
                }
            });
        }
        for_each_term_val_mut(&mut block.term, |val| {
            let next = resolve_val(*val, replacements);
            if next != *val {
                *val = next;
                changed = true;
            }
        });
    }
    changed
}

/// Insert `[start, end)` into a sorted, disjoint, coalesced interval list.
fn insert_interval(intervals: &mut Vec<(i64, i64)>, start: i64, end: i64) {
    if start >= end {
        return;
    }
    let mut merged_start = start;
    let mut merged_end = end;
    let mut idx = 0;
    while idx < intervals.len() && intervals[idx].1 < merged_start {
        idx += 1;
    }
    let insert_at = idx;
    while idx < intervals.len() && intervals[idx].0 <= merged_end {
        merged_start = merged_start.min(intervals[idx].0);
        merged_end = merged_end.max(intervals[idx].1);
        idx += 1;
    }
    intervals.splice(insert_at..idx, std::iter::once((merged_start, merged_end)));
}

/// Remove `[start, end)` from a sorted, disjoint interval list.
fn subtract_interval(intervals: &mut Vec<(i64, i64)>, start: i64, end: i64) {
    if start >= end {
        return;
    }
    let mut out = Vec::with_capacity(intervals.len() + 1);
    for &(s, e) in intervals.iter() {
        if e <= start || s >= end {
            out.push((s, e));
        } else {
            if s < start {
                out.push((s, start));
            }
            if end < e {
                out.push((end, e));
            }
        }
    }
    *intervals = out;
}

/// Return true if `[start, end)` is completely covered by a sorted, disjoint
/// coalesced interval list.
fn is_interval_covered(intervals: &[(i64, i64)], start: i64, end: i64) -> bool {
    if start >= end {
        return false;
    }
    intervals.iter().any(|&(s, e)| s <= start && end <= e)
}

fn mark_escaping_uses(
    func: &Function,
    stack_addrs: &HashMap<ValId, SlotId>,
    escaping: &mut HashSet<SlotId>,
) {
    let mut mark = |val: ValId| {
        if let Some(&slot) = stack_addrs.get(&val) {
            escaping.insert(slot);
        }
    };

    for block in &func.blocks {
        for inst in &block.insts {
            match &inst.op {
                Op::Load { addr, flags, .. } => {
                    if flags.volatile {
                        mark(*addr);
                    }
                }
                Op::Store {
                    addr, val, flags, ..
                } => {
                    if flags.volatile {
                        mark(*addr);
                    }
                    // WHY: storing a stack slot's address into memory leaks it past
                    // non-pointer tracking, so conservatively mark the slot escaping.
                    mark(*val);
                }
                other => for_each_op_val(other, &mut mark),
            }
        }
        for_each_term_val(&block.term, &mut mark);
    }
}

fn ranges_overlap(a_off: i32, a_size: u32, b_off: i32, b_size: u32) -> bool {
    let a_start = i64::from(a_off);
    let a_end = a_start + i64::from(a_size);
    let b_start = i64::from(b_off);
    let b_end = b_start + i64::from(b_size);
    a_start < b_end && b_start < a_end
}

fn resolve_val(start: ValId, replacements: &HashMap<ValId, ValId>) -> ValId {
    let Some(&next) = replacements.get(&start) else {
        return start;
    };
    if !replacements.contains_key(&next) {
        return next;
    }
    let mut visited = HashSet::new();
    visited.insert(start);
    let mut cur = next;
    while let Some(&hop) = replacements.get(&cur) {
        if !visited.insert(cur) {
            break;
        }
        cur = hop;
    }
    cur
}

fn for_each_op_val(op: &Op, f: &mut impl FnMut(ValId)) {
    match op {
        Op::Const(_) | Op::StackAddr(_) | Op::DataAddr(_) | Op::FuncAddr(_) | Op::Fence(_) => {}
        Op::IntBin { lhs, rhs, .. }
        | Op::IntBinOvf { lhs, rhs, .. }
        | Op::IntBinSat { lhs, rhs, .. }
        | Op::FloatBin { lhs, rhs, .. }
        | Op::Bit { lhs, rhs, .. }
        | Op::Cmp { lhs, rhs, .. } => {
            f(*lhs);
            f(*rhs);
        }
        Op::Fma { a, b, c } => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::BitNot(v) => f(*v),
        Op::Select {
            cond,
            when_true,
            when_false,
        } => {
            f(*cond);
            f(*when_true);
            f(*when_false);
        }
        Op::Convert { src, .. } => f(*src),
        Op::PtrAdd { base, offset } => {
            f(*base);
            f(*offset);
        }
        Op::Load { addr, .. } => f(*addr),
        Op::Store { addr, val, .. } => {
            f(*addr);
            f(*val);
        }
        Op::MemCopy { dst, src, len } => {
            f(*dst);
            f(*src);
            f(*len);
        }
        Op::MemZero { dst, len } => {
            f(*dst);
            f(*len);
        }
        Op::Call { args, .. } | Op::CallImport { args, .. } => {
            for &arg in args {
                f(arg);
            }
        }
        Op::CallIndirect { callee, args, .. } => {
            f(*callee);
            for &arg in args {
                f(arg);
            }
        }
        Op::Atomic {
            addr,
            val,
            expected,
            ..
        } => {
            f(*addr);
            if let Some(v) = val {
                f(*v);
            }
            if let Some(e) = expected {
                f(*e);
            }
        }
    }
}

fn for_each_op_val_mut(op: &mut Op, mut f: impl FnMut(&mut ValId)) {
    match op {
        Op::Const(_) | Op::StackAddr(_) | Op::DataAddr(_) | Op::FuncAddr(_) | Op::Fence(_) => {}
        Op::IntBin { lhs, rhs, .. }
        | Op::IntBinOvf { lhs, rhs, .. }
        | Op::IntBinSat { lhs, rhs, .. }
        | Op::FloatBin { lhs, rhs, .. }
        | Op::Bit { lhs, rhs, .. }
        | Op::Cmp { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        Op::Fma { a, b, c } => {
            f(a);
            f(b);
            f(c);
        }
        Op::BitNot(v) => f(v),
        Op::Select {
            cond,
            when_true,
            when_false,
        } => {
            f(cond);
            f(when_true);
            f(when_false);
        }
        Op::Convert { src, .. } => f(src),
        Op::PtrAdd { base, offset } => {
            f(base);
            f(offset);
        }
        Op::Load { addr, .. } => f(addr),
        Op::Store { addr, val, .. } => {
            f(addr);
            f(val);
        }
        Op::MemCopy { dst, src, len } => {
            f(dst);
            f(src);
            f(len);
        }
        Op::MemZero { dst, len } => {
            f(dst);
            f(len);
        }
        Op::Call { args, .. } | Op::CallImport { args, .. } => {
            for arg in args {
                f(arg);
            }
        }
        Op::CallIndirect { callee, args, .. } => {
            f(callee);
            for arg in args {
                f(arg);
            }
        }
        Op::Atomic {
            addr,
            val,
            expected,
            ..
        } => {
            f(addr);
            if let Some(v) = val {
                f(v);
            }
            if let Some(e) = expected {
                f(e);
            }
        }
    }
}

fn for_each_term_val(term: &Term, f: &mut impl FnMut(ValId)) {
    match term {
        Term::Jump { args, .. } => {
            for &arg in args {
                f(arg);
            }
        }
        Term::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            f(*cond);
            for &arg in then_args {
                f(arg);
            }
            for &arg in else_args {
                f(arg);
            }
        }
        Term::Switch {
            val,
            cases,
            default_args,
            ..
        } => {
            f(*val);
            for case in cases {
                for &arg in &case.args {
                    f(arg);
                }
            }
            for &arg in default_args {
                f(arg);
            }
        }
        Term::Return { vals } => {
            for &val in vals {
                f(val);
            }
        }
        Term::Trap { .. } | Term::Unreachable => {}
    }
}

fn for_each_term_val_mut(term: &mut Term, mut f: impl FnMut(&mut ValId)) {
    match term {
        Term::Jump { args, .. } => {
            for arg in args {
                f(arg);
            }
        }
        Term::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            f(cond);
            for arg in then_args {
                f(arg);
            }
            for arg in else_args {
                f(arg);
            }
        }
        Term::Switch {
            val,
            cases,
            default_args,
            ..
        } => {
            f(val);
            for case in cases {
                for arg in &mut case.args {
                    f(arg);
                }
            }
            for arg in default_args {
                f(arg);
            }
        }
        Term::Return { vals } => {
            for val in vals {
                f(val);
            }
        }
        Term::Trap { .. } | Term::Unreachable => {}
    }
}

#[cfg(test)]
#[path = "cleanup_test.rs"]
mod tests;
