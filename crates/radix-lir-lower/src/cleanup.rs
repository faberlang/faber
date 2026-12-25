//! Target-free post-lowering cleanup for LIR functions.
//!
//! 1. Threads empty, parameterless jump-only trampoline blocks (excluding the
//!    entry block `bb0`) transitively across `Jump`, `Branch`, and `Switch`
//!    terminators, with cycle detection so empty loops terminate safely.
//! 2. Prunes basic blocks unreachable from `bb0`, preserving relative order.
//! 3. Forwards intra-block exact-match `store` → `load` pairs on non-escaping
//!    `SlotKind::Local` stack slots and drops dead `StackAddr` instructions.

use radix_lir::{BlockId, Function, Op, SlotId, SlotKind, Term, Ty, ValId};
use std::collections::{HashMap, HashSet};

/// Fold empty jump-only trampolines, prune unreachable blocks, and forward
/// intra-block non-escaping local-slot `store` → `load` pairs.
pub(crate) fn cleanup_function(func: &mut Function) {
    thread_trampolines(func);
    prune_unreachable_blocks(func);
    forward_local_stores(func);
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

/// Forward intra-block non-volatile `store` → `load` pairs on non-escaping
/// `SlotKind::Local` stack slots, rewriting all downstream uses of the folded
/// load result (including cross-block uses, since the stored value strictly
/// dominates the removed load).
fn forward_local_stores(func: &mut Function) {
    let local_slots: HashSet<SlotId> = func
        .slots
        .iter()
        .filter(|slot| slot.kind == SlotKind::Local)
        .map(|slot| slot.id)
        .collect();
    if local_slots.is_empty() {
        return;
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

    if stack_addrs.is_empty() {
        return;
    }

    mark_escaping_uses(func, &stack_addrs, &mut escaping);
    if escaping.len() == local_slots.len() {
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
                if let Some(&slot) = stack_addrs.get(addr)
                    && !escaping.contains(&slot)
                {
                    let resolved = resolve_val(*val, &replacements);
                    if let Some(&val_ty) = val_types.get(&resolved) {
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
                if let Some(&slot) = stack_addrs.get(addr)
                    && !escaping.contains(&slot)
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

    if replacements.is_empty() {
        return;
    }

    let mut used_vals: HashSet<ValId> = HashSet::new();
    for block in &mut func.blocks {
        for inst in &mut block.insts {
            for_each_op_val_mut(&mut inst.op, |val| {
                *val = resolve_val(*val, &replacements);
                used_vals.insert(*val);
            });
        }
        for_each_term_val_mut(&mut block.term, |val| {
            *val = resolve_val(*val, &replacements);
            used_vals.insert(*val);
        });
    }

    for block in &mut func.blocks {
        block.insts.retain(|inst| {
            if matches!(inst.op, Op::StackAddr(_))
                && let [(res, _)] = inst.results.as_slice()
            {
                return used_vals.contains(res);
            }
            true
        });
    }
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
