//! Shared ISA-neutral LIR local optimization, non-escaping `StackSlot` promotion,
//! and loop-aware linear-scan SSA register allocation.

use crate::{FrameLayout, align_up};
use radix_lir::{
    BitOp, Block, BlockHint, BlockId, CmpOp, Constant, ConvertOp, Function, Inst, IntBinOp,
    IntOvfOp, MemFlags, Op, SlotId, SlotKind, StackSlot, Term, Ty, ValId,
};
use std::collections::{BTreeMap, BTreeSet};

/// Hardware register identifier (ISA-specific numbering, e.g. `0..=30` on AArch64, `0..=15` on x86-64).
pub type PhysReg = u8;

/// Target register-pool description supplied by each ISA backend.
#[derive(Debug, Clone)]
pub struct RegAllocConfig {
    /// Ordered candidate pool of allocatable registers (preferred registers first).
    pub reg_pool: Vec<PhysReg>,
    /// Subset of `reg_pool` that are callee-saved (preserved across returning calls).
    pub callee_saved: BTreeSet<PhysReg>,
    /// Minimum number of registers to reserve for SSA temporaries (not consumed by slot promotion).
    pub min_ssa_regs: usize,
    /// SSA values that the backend folds/elides directly (e.g. `imm32` constants) and therefore
    /// do not need a register or stack slot allocated.
    pub elided_vals: BTreeSet<ValId>,
    /// When `true`, compute intra-block `slot_load_alias` for promoted slots and exclude those
    /// aliased `Op::Load` results from SSA register allocation.
    pub alias_promoted_loads: bool,
}

/// Where an SSA `ValId` lives at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValLoc {
    Reg(PhysReg),
    Stack(u32),
}

/// Where a `StackSlot` lives at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotLoc {
    PromotedReg(PhysReg),
    Stack(u32),
}

/// Complete allocation plan for one function.
#[derive(Debug, Clone)]
pub struct AllocPlan {
    pub slot_locs: BTreeMap<SlotId, SlotLoc>,
    pub val_locs: BTreeMap<ValId, ValLoc>,
    pub val_types: BTreeMap<ValId, Ty>,
    /// Set of `ValId`s defined by `Op::StackAddr(s)` where `s` is promoted to a register.
    pub promoted_addr_of: BTreeMap<ValId, SlotId>,
    /// Intra-block `Op::Load`s from promoted slots that can read the promoted register directly
    /// (elided from SSA register allocation).
    pub slot_load_alias: BTreeMap<ValId, PhysReg>,
    /// Callee-saved GPRs actually used and needing prologue/epilogue save/restore.
    pub used_callee_saved: Vec<PhysReg>,
    /// Total use count of each `ValId` (for branch fusion checks).
    pub val_use_counts: BTreeMap<ValId, usize>,
    /// Byte size of remaining unpromoted stack slots (zero-initialized in prologue).
    pub slots_region_bytes: u32,
    /// Total 16-byte aligned local stack frame size (excluding saved frame/callee-saved regs).
    pub frame_size: u32,
}

impl AllocPlan {
    /// Baseline zero-optimization plan: every slot and every SSA value lives on the stack.
    pub fn baseline(func: &Function) -> Self {
        let layout = FrameLayout::compute(func);
        let slot_locs = layout
            .slot_offsets
            .into_iter()
            .map(|(s, off)| (s, SlotLoc::Stack(off)))
            .collect();
        let val_locs = layout
            .val_offsets
            .into_iter()
            .map(|(v, off)| (v, ValLoc::Stack(off)))
            .collect();
        Self {
            slot_locs,
            val_locs,
            val_types: layout.val_types,
            promoted_addr_of: BTreeMap::new(),
            slot_load_alias: BTreeMap::new(),
            used_callee_saved: Vec::new(),
            val_use_counts: BTreeMap::new(),
            slots_region_bytes: layout.slots_region_bytes,
            frame_size: layout.frame_size,
        }
    }

    /// Sound slot promotion + loop-aware linear-scan SSA register allocation using `config`.
    pub fn optimized_with_config(
        func: &Function,
        block_order: &[BlockId],
        config: &RegAllocConfig,
    ) -> Self {
        let mut val_types = BTreeMap::new();
        for block in &func.blocks {
            for &(v, ty) in &block.params {
                val_types.insert(v, ty);
            }
            for inst in &block.insts {
                for &(v, ty) in &inst.results {
                    val_types.insert(v, ty);
                }
            }
        }

        // 1. Identify non-escaping scalar stack slots with uniform store width.
        let mut stack_addr_vals: BTreeMap<ValId, SlotId> = BTreeMap::new();
        for block in &func.blocks {
            for inst in &block.insts {
                if let Op::StackAddr(slot_id) = inst.op {
                    stack_addr_vals.insert(inst.results[0].0, slot_id);
                }
            }
        }

        let mut candidate_slots: BTreeSet<SlotId> = func
            .slots
            .iter()
            .filter(|s| s.kind == SlotKind::Local && s.size <= 8)
            .map(|s| s.id)
            .collect();
        let mut slot_store_width: BTreeMap<SlotId, Option<u32>> = BTreeMap::new();
        let mut slot_access_count: BTreeMap<SlotId, usize> = BTreeMap::new();

        for block in &func.blocks {
            for inst in &block.insts {
                match &inst.op {
                    Op::Load {
                        addr,
                        offset,
                        ty,
                        flags,
                    } => {
                        if let Some(&s) = stack_addr_vals.get(addr) {
                            if *offset != 0 || flags.volatile || ty.canonical_byte_size() > 8 {
                                candidate_slots.remove(&s);
                            } else {
                                *slot_access_count.entry(s).or_insert(0) += 1;
                            }
                        }
                    }
                    Op::Store {
                        addr,
                        offset,
                        val,
                        flags,
                    } => {
                        if let Some(&s) = stack_addr_vals.get(val) {
                            candidate_slots.remove(&s);
                        }
                        if let Some(&s) = stack_addr_vals.get(addr) {
                            let val_size = val_types[val].canonical_byte_size();
                            if *offset != 0 || flags.volatile || val_size > 8 {
                                candidate_slots.remove(&s);
                            } else {
                                *slot_access_count.entry(s).or_insert(0) += 1;
                                let entry = slot_store_width.entry(s).or_insert(Some(val_size));
                                if *entry != Some(val_size) {
                                    candidate_slots.remove(&s);
                                }
                            }
                        }
                    }
                    other => {
                        for used in op_used_vals(other) {
                            if let Some(&s) = stack_addr_vals.get(&used) {
                                candidate_slots.remove(&s);
                            }
                        }
                    }
                }
            }
            for used in term_used_vals(&block.term) {
                if let Some(&s) = stack_addr_vals.get(&used) {
                    candidate_slots.remove(&s);
                }
            }
        }

        // 2. Promote the hottest non-escaping slots into dedicated registers.
        //    Reserve `config.min_ssa_regs` for SSA temporaries so loops stay register-resident.
        //    In non-leaf functions, promoted slots must use callee-saved registers.
        let func_has_call = func.blocks.iter().any(|b| {
            b.insts.iter().any(|inst| {
                matches!(
                    inst.op,
                    Op::Call { .. } | Op::CallImport { .. } | Op::CallIndirect { .. }
                )
            })
        });
        let eligible_slot_regs: Vec<PhysReg> = config
            .reg_pool
            .iter()
            .copied()
            .filter(|r| !func_has_call || config.callee_saved.contains(r))
            .collect();
        let max_promoted = config
            .reg_pool
            .len()
            .saturating_sub(config.min_ssa_regs)
            .min(eligible_slot_regs.len());
        let mut ranked_slots: Vec<(usize, SlotId)> = candidate_slots
            .iter()
            .map(|&s| (slot_access_count.get(&s).copied().unwrap_or(0), s))
            .collect();
        ranked_slots.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut slot_locs: BTreeMap<SlotId, SlotLoc> = BTreeMap::new();
        let mut used_regs: BTreeSet<PhysReg> = BTreeSet::new();
        let mut promoted_slots: BTreeSet<SlotId> = BTreeSet::new();

        for ((_, slot_id), reg) in ranked_slots
            .into_iter()
            .take(max_promoted)
            .zip(eligible_slot_regs)
        {
            slot_locs.insert(slot_id, SlotLoc::PromotedReg(reg));
            used_regs.insert(reg);
            promoted_slots.insert(slot_id);
        }

        // Place remaining unpromoted stack slots on the stack frame.
        let mut cursor: u32 = 0;
        for slot in &func.slots {
            if !promoted_slots.contains(&slot.id) {
                let align = slot.align.max(1);
                cursor = align_up(cursor, align);
                slot_locs.insert(slot.id, SlotLoc::Stack(cursor));
                cursor += slot.size.max(1);
            }
        }
        let slots_region_bytes = align_up(cursor, 8);
        cursor = slots_region_bytes;

        let promoted_addr_of: BTreeMap<ValId, SlotId> = stack_addr_vals
            .into_iter()
            .filter(|(_, s)| promoted_slots.contains(s))
            .collect();

        // 2b. Compute intra-block `Op::Load` aliases to promoted slot registers when enabled
        //     (`config.alias_promoted_loads`). These loads read the promoted register directly
        //     and do not consume SSA registers.
        let mut slot_load_alias: BTreeMap<ValId, PhysReg> = BTreeMap::new();
        if config.alias_promoted_loads && !promoted_addr_of.is_empty() {
            let mut slot_uniform_ty: BTreeMap<SlotId, Option<Ty>> = BTreeMap::new();
            let mut val_use_blocks: BTreeMap<ValId, BTreeSet<BlockId>> = BTreeMap::new();
            for block in &func.blocks {
                for inst in &block.insts {
                    if let Op::Store { addr, val, .. } = &inst.op
                        && let Some(&s) = promoted_addr_of.get(addr)
                    {
                        let vty = val_types[val];
                        let entry = slot_uniform_ty.entry(s).or_insert(Some(vty));
                        if *entry != Some(vty) {
                            *entry = None;
                        }
                    }
                    for u in op_used_vals(&inst.op) {
                        val_use_blocks.entry(u).or_default().insert(block.id);
                    }
                }
                for u in term_used_vals(&block.term) {
                    val_use_blocks.entry(u).or_default().insert(block.id);
                }
            }

            for block in &func.blocks {
                let mut slot_store_indices: BTreeMap<SlotId, Vec<usize>> = BTreeMap::new();
                let mut val_last_use_idx: BTreeMap<ValId, usize> = BTreeMap::new();
                let term_idx = block.insts.len();

                for (idx, inst) in block.insts.iter().enumerate() {
                    if let Op::Store { addr, .. } = &inst.op
                        && let Some(&s) = promoted_addr_of.get(addr)
                    {
                        slot_store_indices.entry(s).or_default().push(idx);
                    }
                    for u in op_used_vals(&inst.op) {
                        val_last_use_idx
                            .entry(u)
                            .and_modify(|p| *p = (*p).max(idx))
                            .or_insert(idx);
                    }
                }
                for u in term_used_vals(&block.term) {
                    val_last_use_idx.insert(u, term_idx);
                }

                for (idx, inst) in block.insts.iter().enumerate() {
                    if let Op::Load {
                        addr,
                        offset: 0,
                        ty,
                        flags,
                    } = &inst.op
                        && !flags.volatile
                        && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                        && let Some(&slot_id) = promoted_addr_of.get(addr)
                        && let Some(&SlotLoc::PromotedReg(sreg)) = slot_locs.get(&slot_id)
                    {
                        let res_v = inst.results[0].0;
                        let ty_ok = match slot_uniform_ty.get(&slot_id) {
                            None => true,
                            Some(Some(stored_ty)) => stored_ty == ty,
                            Some(None) => false,
                        };
                        if !ty_ok {
                            continue;
                        }
                        let only_this_block = val_use_blocks
                            .get(&res_v)
                            .is_none_or(|bs| bs.len() == 1 && bs.contains(&block.id));
                        if !only_this_block {
                            continue;
                        }
                        let last_use = val_last_use_idx.get(&res_v).copied().unwrap_or(idx);
                        let clobbered = slot_store_indices.get(&slot_id).is_some_and(|stores| {
                            stores.iter().any(|&si| si > idx && si < last_use)
                        });
                        if !clobbered {
                            slot_load_alias.insert(res_v, sreg);
                        }
                    }
                }
            }
        }

        // 3. Compute loop-aware live intervals & use counts for all non-elided SSA ValIds.
        //    Track both `first_pos` (min of def & uses) and `last_pos` (max of def & uses) so
        //    non-RPO block orders (e.g. cold-sunk blocks) never produce inverted intervals.
        let mut block_start: BTreeMap<BlockId, usize> = BTreeMap::new();
        let mut first_pos: BTreeMap<ValId, usize> = BTreeMap::new();
        let mut last_use: BTreeMap<ValId, usize> = BTreeMap::new();
        let mut val_use_counts: BTreeMap<ValId, usize> = BTreeMap::new();
        let mut call_positions: Vec<usize> = Vec::new();
        let mut edges: Vec<(usize, BlockId)> = Vec::new();

        let record_pos = |v: ValId,
                          p: usize,
                          first: &mut BTreeMap<ValId, usize>,
                          last: &mut BTreeMap<ValId, usize>| {
            first
                .entry(v)
                .and_modify(|cur| *cur = (*cur).min(p))
                .or_insert(p);
            last.entry(v)
                .and_modify(|cur| *cur = (*cur).max(p))
                .or_insert(p);
        };

        let mut pos = 0usize;
        for &bb_id in block_order {
            block_start.insert(bb_id, pos);
            let block = func.block(bb_id).expect("block exists");
            for &(v, _) in &block.params {
                record_pos(v, pos, &mut first_pos, &mut last_use);
            }
            pos += 1;
            for inst in &block.insts {
                if let Op::StackAddr(s) = inst.op
                    && promoted_slots.contains(&s)
                {
                    pos += 1;
                    continue;
                }
                if matches!(
                    inst.op,
                    Op::Call { .. } | Op::CallImport { .. } | Op::CallIndirect { .. }
                ) {
                    call_positions.push(pos);
                }
                for u in op_used_vals(&inst.op) {
                    if !promoted_addr_of.contains_key(&u) {
                        *val_use_counts.entry(u).or_insert(0) += 1;
                        if !config.elided_vals.contains(&u) && !slot_load_alias.contains_key(&u) {
                            record_pos(u, pos, &mut first_pos, &mut last_use);
                        }
                    }
                }
                for &(v, _) in &inst.results {
                    if !config.elided_vals.contains(&v) && !slot_load_alias.contains_key(&v) {
                        record_pos(v, pos, &mut first_pos, &mut last_use);
                    }
                }
                pos += 1;
            }
            for u in term_used_vals(&block.term) {
                if !promoted_addr_of.contains_key(&u) {
                    *val_use_counts.entry(u).or_insert(0) += 1;
                    if !config.elided_vals.contains(&u) && !slot_load_alias.contains_key(&u) {
                        record_pos(u, pos, &mut first_pos, &mut last_use);
                    }
                }
            }
            for target in term_targets(&block.term) {
                edges.push((pos, target));
            }
            pos += 1;
        }

        // Fixed-point extension over backward CFG edges so loop-invariant values stay live
        // across the entire loop body.
        let mut changed = true;
        while changed {
            changed = false;
            for &(edge_pos, target_bb) in &edges {
                let target_start = block_start[&target_bb];
                if target_start <= edge_pos {
                    for (&v, &d) in &first_pos {
                        let lu = last_use.get_mut(&v).expect("last_use entry");
                        if d <= target_start && *lu >= target_start && *lu < edge_pos {
                            *lu = edge_pos;
                            changed = true;
                        }
                    }
                }
            }
        }

        // 4. Linear-scan allocation for SSA values using remaining free registers.
        let ssa_pool: Vec<PhysReg> = config
            .reg_pool
            .iter()
            .copied()
            .filter(|r| !used_regs.contains(r))
            .collect();
        let mut intervals: Vec<(usize, usize, ValId)> = first_pos
            .iter()
            .map(|(&v, &d)| (d, last_use[&v].max(d), v))
            .collect();
        intervals.sort_by_key(|&(d, lu, v)| (d, lu, v));

        let mut active: Vec<(usize, PhysReg, ValId)> = Vec::new();
        let mut free_regs: Vec<PhysReg> = ssa_pool;
        let mut val_locs: BTreeMap<ValId, ValLoc> = BTreeMap::new();

        for (start, end, v) in intervals {
            let mut i = 0;
            while i < active.len() {
                if active[i].0 < start {
                    let (_, r, _) = active.remove(i);
                    free_regs.push(r);
                } else {
                    i += 1;
                }
            }

            // 128-bit integers and vectors occupy a 16-byte aligned stack home slot so the
            // single-GPR linear-scan allocator never truncates the upper 64 bits.
            let ty = val_types[&v];
            if ty == Ty::I128 || matches!(ty, Ty::V128(_)) {
                cursor = align_up(cursor, 16);
                val_locs.insert(v, ValLoc::Stack(cursor));
                cursor += 16;
                continue;
            }

            let spans_call = call_positions.iter().any(|&cp| cp > start && cp <= end);
            let candidate_idx = free_regs
                .iter()
                .position(|&r| !spans_call || config.callee_saved.contains(&r));

            if let Some(idx) = candidate_idx {
                let reg = free_regs.remove(idx);
                used_regs.insert(reg);
                val_locs.insert(v, ValLoc::Reg(reg));
                active.push((end, reg, v));
            } else {
                let size = ty.canonical_byte_size().max(8);
                let align = size.min(16);
                cursor = align_up(cursor, align);
                val_locs.insert(v, ValLoc::Stack(cursor));
                cursor += size;
            }
        }

        let frame_size = align_up(cursor, 16);
        let used_callee_saved: Vec<PhysReg> = used_regs
            .into_iter()
            .filter(|r| config.callee_saved.contains(r))
            .collect();

        Self {
            slot_locs,
            val_locs,
            val_types,
            promoted_addr_of,
            slot_load_alias,
            used_callee_saved,
            val_use_counts,
            slots_region_bytes,
            frame_size,
        }
    }
}

/// Run sound entry-slot propagation, intra-block store-to-load forwarding, narrow compare
/// folding, pure diamond-to-`Op::Select` if-conversion, single-predecessor block merging,
/// dead slot/op elimination, and `Cmp`-to-`Select` sinking before register allocation.
pub fn optimize_function_lir(func: &Function) -> Function {
    let mut f = func.clone();

    let mut val_types = collect_val_types(&f);

    // 1. Propagate single-init non-escaping entry-block slots (e.g. immutable `let` constants
    //    and incoming parameter copies) across all blocks.
    propagate_single_init_entry_slots(&mut f, &val_types);

    // 2. Intra-block store-to-load forwarding + redundant `Trunc(I32 -> I32)` folding.
    forward_intrablock_slots(&mut f, &mut val_types);

    // 3. Narrow signed/equality comparisons `Cmp(SExt(i32 -> i64), Const(i64 in i32 range))`
    //    into direct 32-bit comparisons so we avoid widening inside loops.
    narrow_sext_const_cmps(&mut f, &mut val_types);

    // 4. Remove dead stores to already-forwarded temp slots (and dead pure ops) BEFORE
    //    analyzing diamond arms so dead temp-slot stores do not block if-conversion.
    eliminate_dead_stores_and_pure_ops(&mut f, &val_types);

    // 5. Thread empty jump trampolines, convert small pure diamonds into `Op::Select`,
    //    and merge single-predecessor unconditional jump chains.
    thread_empty_jumps(&mut f);
    let mut cfg_changed = if_convert_pure_diamonds(&mut f, &mut val_types);
    if cfg_changed {
        thread_empty_jumps(&mut f);
    }
    if merge_single_pred_blocks(&mut f) {
        cfg_changed = true;
    }

    // 6. Re-run intra-block store-to-load forwarding and dead-store cleanup after CFG
    //    simplification so selected values stored to temp slots flow directly into consumers.
    if cfg_changed {
        forward_intrablock_slots(&mut f, &mut val_types);
        eliminate_dead_stores_and_pure_ops(&mut f, &val_types);
    }

    // 7. Rotate simple top-tested single-block loops into bottom-tested self-loops (1 branch/iter).
    if rotate_simple_loops(&mut f, &mut val_types) {
        forward_intrablock_slots(&mut f, &mut val_types);
        eliminate_dead_stores_and_pure_ops(&mut f, &val_types);
    }

    // 8. Unroll small pure counted self-loops 4x (with an exact 1x remainder tail), then
    //    forward intra-block slots, fold chained constant adds, and eliminate overwritten stores.
    if unroll_small_counted_loops(&mut f, &mut val_types) {
        forward_intrablock_slots(&mut f, &mut val_types);
        fold_chained_const_adds(&mut f, &mut val_types);
        eliminate_dead_stores_and_pure_ops(&mut f, &val_types);
    }

    // 9. Rewrite induction-proven bounded modular-add loops (`(x + y) mod M`, `0 < M <= 2^31`)
    //    to use pre-subtracted shadow values `(x - M) + y` via `IntBinOvf::UAddOvf + Select`,
    //    cutting the loop-carried critical path from 3 cycles/iter to 2 cycles/iter.
    rewrite_bounded_mod_add_loops(&mut f, &mut val_types);

    // 10. Final empty-jump threading and single-use `Cmp` -> `Select` sinking so backends
    //     can fuse `Sub+Cmp+Select` or `Cmp+Select` directly into `cmovcc`.
    thread_empty_jumps(&mut f);
    sink_single_use_cmp_to_select(&mut f);

    f
}

fn eliminate_dead_stores_and_pure_ops(f: &mut Function, val_types: &BTreeMap<ValId, Ty>) {
    let (promotable_slots, stack_addr_vals) = find_promotable_slots(f, val_types);

    // 1. Remove intra-block dead stores overwritten before any subsequent load of the same
    //    non-escaping promotable local slot.
    for block in &mut f.blocks {
        let mut overwritten: BTreeSet<SlotId> = BTreeSet::new();
        let mut keep = vec![true; block.insts.len()];
        for idx in (0..block.insts.len()).rev() {
            match &block.insts[idx].op {
                Op::Store {
                    addr,
                    offset: 0,
                    flags,
                    ..
                } if !flags.volatile => {
                    if let Some(&s) = stack_addr_vals.get(addr)
                        && promotable_slots.contains(&s)
                    {
                        if overwritten.contains(&s) {
                            keep[idx] = false;
                        } else {
                            overwritten.insert(s);
                        }
                    }
                }
                Op::Load { addr, .. } => {
                    if let Some(&s) = stack_addr_vals.get(addr) {
                        overwritten.remove(&s);
                    }
                }
                _ => {}
            }
        }
        let mut idx = 0usize;
        block.insts.retain(|_| {
            let k = keep[idx];
            idx += 1;
            k
        });
    }

    // 2. Remove stores to promotable slots that are NEVER loaded anywhere in the function.
    let mut loaded_slots: BTreeSet<SlotId> = BTreeSet::new();
    for block in &f.blocks {
        for inst in &block.insts {
            if let Op::Load { addr, .. } = &inst.op
                && let Some(&s) = stack_addr_vals.get(addr)
            {
                loaded_slots.insert(s);
            }
        }
    }

    for block in &mut f.blocks {
        block.insts.retain(|inst| {
            if let Op::Store { addr, .. } = &inst.op
                && let Some(&s) = stack_addr_vals.get(addr)
                && promotable_slots.contains(&s)
                && !loaded_slots.contains(&s)
            {
                return false;
            }
            true
        });
    }

    // 3. Run dead pure-op pruning to fixed point (bounded by 4 passes) so chains of dead
    //    pure ops (e.g. `Add` -> `Const` / `StackAddr`) are cleaned up.
    for _ in 0..4 {
        let mut used_vals: BTreeSet<ValId> = BTreeSet::new();
        for block in &f.blocks {
            for inst in &block.insts {
                for u in op_used_vals(&inst.op) {
                    used_vals.insert(u);
                }
            }
            for u in term_used_vals(&block.term) {
                used_vals.insert(u);
            }
        }
        let mut removed_any = false;
        for block in &mut f.blocks {
            let before = block.insts.len();
            block.insts.retain(|inst| match &inst.op {
                Op::StackAddr(_)
                | Op::Const(_)
                | Op::Cmp { .. }
                | Op::Select { .. }
                | Op::IntBin {
                    op: IntBinOp::Add | IntBinOp::Sub | IntBinOp::Mul,
                    ..
                }
                | Op::Convert {
                    op: ConvertOp::SExt | ConvertOp::ZExt | ConvertOp::Trunc,
                    ..
                } => inst.results.iter().any(|(v, _)| used_vals.contains(v)),
                _ => true,
            });
            if block.insts.len() < before {
                removed_any = true;
            }
        }
        if !removed_any {
            break;
        }
    }

    f.slots
        .retain(|s| !promotable_slots.contains(&s.id) || loaded_slots.contains(&s.id));
}

fn collect_val_types(f: &Function) -> BTreeMap<ValId, Ty> {
    let mut val_types = BTreeMap::new();
    for block in &f.blocks {
        for &(v, ty) in &block.params {
            val_types.insert(v, ty);
        }
        for inst in &block.insts {
            for &(v, ty) in &inst.results {
                val_types.insert(v, ty);
            }
        }
    }
    val_types
}

fn max_val_id_in(f: &Function) -> u32 {
    let mut max_id = 0u32;
    for block in &f.blocks {
        for &(v, _) in &block.params {
            max_id = max_id.max(v.0);
        }
        for inst in &block.insts {
            for &(v, _) in &inst.results {
                max_id = max_id.max(v.0);
            }
        }
    }
    max_id
}

fn reachable_blocks(f: &Function) -> BTreeSet<BlockId> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![BlockId(0)];
    while let Some(bb) = stack.pop() {
        if !visited.insert(bb) {
            continue;
        }
        if let Some(block) = f.block(bb) {
            for target in term_targets(&block.term) {
                if !visited.contains(&target) {
                    stack.push(target);
                }
            }
        }
    }
    visited
}

/// Forward promotable slots that are written exactly once in `BlockId(0)` (when `BlockId(0)`
/// has no CFG predecessors), have no load in `BlockId(0)` prior to that store, and whose
/// loads all match the stored type.
fn propagate_single_init_entry_slots(f: &mut Function, val_types: &BTreeMap<ValId, Ty>) {
    let bb0_has_pred = f
        .blocks
        .iter()
        .any(|b| term_targets(&b.term).contains(&BlockId(0)));
    if bb0_has_pred {
        return;
    }

    let reachable = reachable_blocks(f);

    let (promotable_slots, stack_addr_vals) = find_promotable_slots(f, val_types);
    if promotable_slots.is_empty() {
        return;
    }

    // Track stores per promotable slot: `(block_id, inst_idx, stored_val, stored_ty)`.
    let mut slot_stores: BTreeMap<SlotId, Vec<(BlockId, usize, ValId, Ty)>> = BTreeMap::new();
    for block in &f.blocks {
        for (idx, inst) in block.insts.iter().enumerate() {
            if let Op::Store {
                addr,
                offset: 0,
                val,
                flags,
            } = &inst.op
                && !flags.volatile
                && let Some(&s) = stack_addr_vals.get(addr)
                && promotable_slots.contains(&s)
            {
                slot_stores
                    .entry(s)
                    .or_default()
                    .push((block.id, idx, *val, val_types[val]));
            }
        }
    }

    // Candidate slots: exactly one store, located in `BlockId(0)`.
    let mut candidates: BTreeMap<SlotId, (usize, ValId, Ty)> = BTreeMap::new();
    for (s, stores) in slot_stores {
        if stores.len() == 1 && stores[0].0 == BlockId(0) {
            candidates.insert(s, (stores[0].1, stores[0].2, stores[0].3));
        }
    }
    if candidates.is_empty() {
        return;
    }

    // Validate all loads of candidate slots:
    // - No load in `BlockId(0)` at index < `store_idx` (would observe zero-init, not stored_val).
    // - Every load in every reachable block must have `offset == 0 && !flags.volatile && load_ty == stored_ty`.
    // - Skip slots loaded in unreachable blocks so optimized LIR remains strictly `radix-lir::validate`-clean.
    for block in &f.blocks {
        for (idx, inst) in block.insts.iter().enumerate() {
            if let Op::Load {
                addr,
                offset,
                ty,
                flags,
            } = &inst.op
                && let Some(&s) = stack_addr_vals.get(addr)
                && let Some(&(store_idx, _, stored_ty)) = candidates.get(&s)
            {
                let before_init = block.id == BlockId(0) && idx < store_idx;
                if !reachable.contains(&block.id)
                    || *offset != 0
                    || flags.volatile
                    || *ty != stored_ty
                    || before_init
                {
                    candidates.remove(&s);
                }
            }
        }
    }
    if candidates.is_empty() {
        return;
    }

    let mut global_subst: BTreeMap<ValId, ValId> = BTreeMap::new();
    for block in &mut f.blocks {
        block.insts.retain(|inst| {
            if let Op::Load { addr, .. } = &inst.op
                && let Some(&s) = stack_addr_vals.get(addr)
                && let Some(&(_, stored_val, _)) = candidates.get(&s)
            {
                global_subst.insert(inst.results[0].0, stored_val);
                return false;
            }
            true
        });
    }

    if !global_subst.is_empty() {
        for block in &mut f.blocks {
            for inst in &mut block.insts {
                rewrite_op_vals(&mut inst.op, &global_subst);
            }
            rewrite_term_vals(&mut block.term, &global_subst);
        }
    }
}

fn forward_intrablock_slots(f: &mut Function, val_types: &mut BTreeMap<ValId, Ty>) {
    let (promotable_slots, stack_addr_vals) = find_promotable_slots(f, val_types);
    if promotable_slots.is_empty() {
        return;
    }

    // Precompute which values are ONLY consumed by `Convert::Trunc -> Ty::I32`
    // so forwarding an I32 store through an I64 load is strictly sound.
    let mut non_trunc_i32_used: BTreeSet<ValId> = BTreeSet::new();
    let mut trunc_i32_used: BTreeSet<ValId> = BTreeSet::new();
    for block in &f.blocks {
        for inst in &block.insts {
            if let Op::Convert {
                op: ConvertOp::Trunc,
                src,
                dst: Ty::I32,
            } = &inst.op
            {
                trunc_i32_used.insert(*src);
            } else {
                for u in op_used_vals(&inst.op) {
                    non_trunc_i32_used.insert(u);
                }
            }
        }
        for u in term_used_vals(&block.term) {
            non_trunc_i32_used.insert(u);
        }
    }

    let mut global_subst: BTreeMap<ValId, ValId> = BTreeMap::new();
    for block in &mut f.blocks {
        // Maps slot -> (last known ValId, its Ty, whether it came directly from an Op::Store).
        let mut slot_val: BTreeMap<SlotId, (ValId, Ty, bool)> = BTreeMap::new();
        let mut new_insts = Vec::with_capacity(block.insts.len());

        for mut inst in std::mem::take(&mut block.insts) {
            rewrite_op_vals(&mut inst.op, &global_subst);

            match &inst.op {
                Op::Store {
                    addr,
                    offset,
                    val,
                    flags,
                } if *offset == 0 && !flags.volatile => {
                    if let Some(&s) = stack_addr_vals.get(addr)
                        && promotable_slots.contains(&s)
                    {
                        let vty = val_types[val];
                        slot_val.insert(s, (*val, vty, true));
                    }
                    new_insts.push(inst);
                }
                Op::Load {
                    addr,
                    offset,
                    ty,
                    flags,
                } if *offset == 0 && !flags.volatile => {
                    if let Some(&s) = stack_addr_vals.get(addr)
                        && promotable_slots.contains(&s)
                    {
                        let res_v = inst.results[0].0;
                        if let Some(&(prev_v, prev_ty, from_store)) = slot_val.get(&s) {
                            if prev_ty == *ty {
                                global_subst.insert(res_v, prev_v);
                                continue;
                            }
                            if from_store
                                && prev_ty == Ty::I32
                                && *ty == Ty::I64
                                && trunc_i32_used.contains(&res_v)
                                && !non_trunc_i32_used.contains(&res_v)
                            {
                                global_subst.insert(res_v, prev_v);
                                val_types.insert(res_v, Ty::I32);
                                continue;
                            }
                        }
                        // Only record a load if it does not narrow an existing wider cached value.
                        let keep_existing = slot_val.get(&s).is_some_and(|&(_, prev_ty, _)| {
                            prev_ty.canonical_byte_size() > ty.canonical_byte_size()
                        });
                        if !keep_existing {
                            slot_val.insert(s, (res_v, *ty, false));
                        }
                    }
                    new_insts.push(inst);
                }
                Op::Convert {
                    op: ConvertOp::Trunc,
                    src,
                    dst,
                } if *dst == Ty::I32 && val_types.get(src) == Some(&Ty::I32) => {
                    global_subst.insert(inst.results[0].0, *src);
                }
                _ => new_insts.push(inst),
            }
        }
        rewrite_term_vals(&mut block.term, &global_subst);
        block.insts = new_insts;
    }

    if !global_subst.is_empty() {
        for block in &mut f.blocks {
            for inst in &mut block.insts {
                rewrite_op_vals(&mut inst.op, &global_subst);
            }
            rewrite_term_vals(&mut block.term, &global_subst);
        }
    }
}

const MAX_IF_CONVERT_ARM_INSTS: usize = 12;

const fn is_select_supported_ty(ty: Ty) -> bool {
    matches!(
        ty,
        Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::F32 | Ty::F64 | Ty::Ptr
    )
}

fn is_pure_non_trapping_arm_op(
    op: &Op,
    promotable_slots: &BTreeSet<SlotId>,
    stack_addr_vals: &BTreeMap<ValId, SlotId>,
    slot_sizes: &BTreeMap<SlotId, u32>,
) -> bool {
    match op {
        Op::Const(_)
        | Op::StackAddr(_)
        | Op::DataAddr(_)
        | Op::FuncAddr(_)
        | Op::IntBin {
            op: IntBinOp::Add | IntBinOp::Sub | IntBinOp::Mul,
            ..
        }
        | Op::IntBinSat { .. }
        | Op::IntBinOvf { .. }
        | Op::Bit { .. }
        | Op::BitNot(_)
        | Op::Cmp { .. }
        | Op::Select { .. }
        | Op::Convert {
            op:
                ConvertOp::SExt
                | ConvertOp::ZExt
                | ConvertOp::Trunc
                | ConvertOp::Bitcast
                | ConvertOp::SIntToFloat
                | ConvertOp::UIntToFloat
                | ConvertOp::FloatPromote
                | ConvertOp::FloatDemote,
            ..
        } => true,
        Op::Load {
            addr,
            offset: 0,
            ty,
            flags,
        } if !flags.volatile => stack_addr_vals.get(addr).is_some_and(|s| {
            promotable_slots.contains(s)
                && slot_sizes.get(s).copied().unwrap_or(0) >= ty.canonical_byte_size()
        }),
        _ => false,
    }
}

struct PureArm {
    join_bb: BlockId,
    jump_args: Vec<ValId>,
    store: Option<(SlotId, ValId, Ty)>,
    pure_insts: Vec<Inst>,
}

#[allow(clippy::too_many_arguments)]
fn analyze_pure_arm(
    arm: &radix_lir::Block,
    pred_id: BlockId,
    pred_counts: &BTreeMap<BlockId, usize>,
    val_use_blocks: &BTreeMap<ValId, BTreeSet<BlockId>>,
    val_types: &BTreeMap<ValId, Ty>,
    promotable_slots: &BTreeSet<SlotId>,
    stack_addr_vals: &BTreeMap<ValId, SlotId>,
    slot_uniform_ty: &BTreeMap<SlotId, Option<Ty>>,
    slot_sizes: &BTreeMap<SlotId, u32>,
) -> Option<PureArm> {
    if arm.id == BlockId(0)
        || arm.id == pred_id
        || !arm.params.is_empty()
        || pred_counts.get(&arm.id).copied().unwrap_or(0) != 1
        || arm.insts.len() > MAX_IF_CONVERT_ARM_INSTS
    {
        return None;
    }

    let Term::Jump { target, args } = &arm.term else {
        return None;
    };
    if *target == arm.id || *target == pred_id {
        return None;
    }

    // No value defined in `arm` may be used in any other block.
    for inst in &arm.insts {
        for &(v, _) in &inst.results {
            if let Some(use_blocks) = val_use_blocks.get(&v)
                && use_blocks.iter().any(|&b| b != arm.id)
            {
                return None;
            }
        }
    }

    let mut store: Option<(SlotId, ValId, Ty)> = None;
    let mut pure_insts = Vec::with_capacity(arm.insts.len());

    for inst in &arm.insts {
        match &inst.op {
            Op::Store {
                addr,
                offset: 0,
                val,
                flags,
            } if !flags.volatile => {
                if store.is_some() {
                    return None;
                }
                let &slot_id = stack_addr_vals.get(addr)?;
                if !promotable_slots.contains(&slot_id) {
                    return None;
                }
                let val_ty = *val_types.get(val)?;
                if !is_select_supported_ty(val_ty)
                    || slot_uniform_ty.get(&slot_id).copied().flatten() != Some(val_ty)
                    || slot_sizes.get(&slot_id).copied().unwrap_or(0) < val_ty.canonical_byte_size()
                {
                    return None;
                }
                store = Some((slot_id, *val, val_ty));
            }
            Op::Load { addr, .. } => {
                if let Some((stored_slot, _, _)) = store
                    && stack_addr_vals.get(addr) == Some(&stored_slot)
                {
                    // Reading the slot after writing it inside the arm would not observe the
                    // pre-branch value once hoisted before `Select`.
                    return None;
                }
                if !is_pure_non_trapping_arm_op(
                    &inst.op,
                    promotable_slots,
                    stack_addr_vals,
                    slot_sizes,
                ) {
                    return None;
                }
                pure_insts.push(inst.clone());
            }
            _ => {
                if !is_pure_non_trapping_arm_op(
                    &inst.op,
                    promotable_slots,
                    stack_addr_vals,
                    slot_sizes,
                ) {
                    return None;
                }
                pure_insts.push(inst.clone());
            }
        }
    }

    Some(PureArm {
        join_bb: *target,
        jump_args: args.clone(),
        store,
        pure_insts,
    })
}

/// Convert small pure non-trapping one-sided and two-sided diamonds into branchless `Op::Select`.
fn if_convert_pure_diamonds(f: &mut Function, val_types: &mut BTreeMap<ValId, Ty>) -> bool {
    let mut next_val_id = max_val_id_in(f) + 1;
    let mut any_changed = false;

    loop {
        let (promotable_slots, stack_addr_vals) = find_promotable_slots(f, val_types);

        let mut pred_counts: BTreeMap<BlockId, usize> = BTreeMap::new();
        let mut val_use_blocks: BTreeMap<ValId, BTreeSet<BlockId>> = BTreeMap::new();
        let mut slot_uniform_ty: BTreeMap<SlotId, Option<Ty>> = BTreeMap::new();
        for block in &f.blocks {
            for target in term_targets(&block.term) {
                *pred_counts.entry(target).or_insert(0) += 1;
            }
            for inst in &block.insts {
                for u in op_used_vals(&inst.op) {
                    val_use_blocks.entry(u).or_default().insert(block.id);
                }
                if let Op::Store { addr, val, .. } = &inst.op
                    && let Some(&s) = stack_addr_vals.get(addr)
                    && promotable_slots.contains(&s)
                {
                    let vty = val_types[val];
                    let entry = slot_uniform_ty.entry(s).or_insert(Some(vty));
                    if *entry != Some(vty) {
                        *entry = None;
                    }
                }
            }
            for u in term_used_vals(&block.term) {
                val_use_blocks.entry(u).or_default().insert(block.id);
            }
        }
        let slot_sizes: BTreeMap<SlotId, u32> = f.slots.iter().map(|s| (s.id, s.size)).collect();

        enum Conversion {
            OneSided {
                pred_idx: usize,
                arm_id: BlockId,
                join_bb: BlockId,
                cond: ValId,
                arm_is_then: bool,
                arm: PureArm,
            },
            TwoSidedSlot {
                pred_idx: usize,
                then_id: BlockId,
                else_id: BlockId,
                join_bb: BlockId,
                cond: ValId,
                then_arm: PureArm,
                else_arm: PureArm,
            },
            TwoSidedArgs {
                pred_idx: usize,
                then_id: BlockId,
                else_id: BlockId,
                join_bb: BlockId,
                cond: ValId,
                param_tys: Vec<Ty>,
                then_arm: PureArm,
                else_arm: PureArm,
            },
        }

        let mut found: Option<Conversion> = None;

        for (pred_idx, pred) in f.blocks.iter().enumerate() {
            let Term::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } = &pred.term
            else {
                continue;
            };
            if !then_args.is_empty() || !else_args.is_empty() || then_bb == else_bb {
                continue;
            }

            let then_arm = f.block(*then_bb).and_then(|b| {
                analyze_pure_arm(
                    b,
                    pred.id,
                    &pred_counts,
                    &val_use_blocks,
                    val_types,
                    &promotable_slots,
                    &stack_addr_vals,
                    &slot_uniform_ty,
                    &slot_sizes,
                )
            });
            let else_arm = f.block(*else_bb).and_then(|b| {
                analyze_pure_arm(
                    b,
                    pred.id,
                    &pred_counts,
                    &val_use_blocks,
                    val_types,
                    &promotable_slots,
                    &stack_addr_vals,
                    &slot_uniform_ty,
                    &slot_sizes,
                )
            });

            // 1. One-sided diamond: `then_bb` -> `else_bb` (join).
            if let Some(arm) = then_arm {
                if arm.join_bb == *else_bb && arm.jump_args.is_empty() {
                    found = Some(Conversion::OneSided {
                        pred_idx,
                        arm_id: *then_bb,
                        join_bb: *else_bb,
                        cond: *cond,
                        arm_is_then: true,
                        arm,
                    });
                    break;
                }
                // 3. Two-sided diamond: both `then_bb` and `else_bb` jump to the same `join_bb`.
                if let Some(earm) = else_arm
                    && arm.join_bb == earm.join_bb
                    && arm.pure_insts.len() + earm.pure_insts.len() <= MAX_IF_CONVERT_ARM_INSTS
                {
                    if arm.jump_args.is_empty()
                        && earm.jump_args.is_empty()
                        && let (Some((s1, _, ty1)), Some((s2, _, ty2))) = (arm.store, earm.store)
                        && s1 == s2
                        && ty1 == ty2
                    {
                        found = Some(Conversion::TwoSidedSlot {
                            pred_idx,
                            then_id: *then_bb,
                            else_id: *else_bb,
                            join_bb: arm.join_bb,
                            cond: *cond,
                            then_arm: arm,
                            else_arm: earm,
                        });
                        break;
                    }
                    if arm.store.is_none()
                        && earm.store.is_none()
                        && !arm.jump_args.is_empty()
                        && arm.jump_args.len() == earm.jump_args.len()
                        && let Some(join_block) = f.block(arm.join_bb)
                        && join_block.params.len() == arm.jump_args.len()
                        && join_block
                            .params
                            .iter()
                            .all(|&(_, ty)| is_select_supported_ty(ty))
                    {
                        let param_tys = join_block.params.iter().map(|&(_, ty)| ty).collect();
                        found = Some(Conversion::TwoSidedArgs {
                            pred_idx,
                            then_id: *then_bb,
                            else_id: *else_bb,
                            join_bb: arm.join_bb,
                            cond: *cond,
                            param_tys,
                            then_arm: arm,
                            else_arm: earm,
                        });
                        break;
                    }
                }
            } else if let Some(earm) = else_arm
                && earm.join_bb == *then_bb
                && earm.jump_args.is_empty()
            {
                // 2. One-sided diamond: `else_bb` -> `then_bb` (join).
                found = Some(Conversion::OneSided {
                    pred_idx,
                    arm_id: *else_bb,
                    join_bb: *then_bb,
                    cond: *cond,
                    arm_is_then: false,
                    arm: earm,
                });
                break;
            }
        }

        let Some(conv) = found else {
            break;
        };

        any_changed = true;
        match conv {
            Conversion::OneSided {
                pred_idx,
                arm_id,
                join_bb,
                cond,
                arm_is_then,
                arm,
            } => {
                let pred = &mut f.blocks[pred_idx];
                if let Some((slot_id, arm_val, ty)) = arm.store {
                    let addr_v = ValId(next_val_id);
                    next_val_id += 1;
                    let old_v = ValId(next_val_id);
                    next_val_id += 1;
                    let sel_v = ValId(next_val_id);
                    next_val_id += 1;
                    val_types.insert(addr_v, Ty::Ptr);
                    val_types.insert(old_v, ty);
                    val_types.insert(sel_v, ty);

                    pred.insts.push(Inst {
                        results: vec![(addr_v, Ty::Ptr)],
                        op: Op::StackAddr(slot_id),
                    });
                    pred.insts.push(Inst {
                        results: vec![(old_v, ty)],
                        op: Op::Load {
                            addr: addr_v,
                            offset: 0,
                            ty,
                            flags: MemFlags::unaligned(),
                        },
                    });
                    pred.insts.extend(arm.pure_insts);
                    let (when_true, when_false) = if arm_is_then {
                        (arm_val, old_v)
                    } else {
                        (old_v, arm_val)
                    };
                    pred.insts.push(Inst {
                        results: vec![(sel_v, ty)],
                        op: Op::Select {
                            cond,
                            when_true,
                            when_false,
                        },
                    });
                    pred.insts.push(Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: addr_v,
                            offset: 0,
                            val: sel_v,
                            flags: MemFlags::unaligned(),
                        },
                    });
                }
                pred.term = Term::Jump {
                    target: join_bb,
                    args: vec![],
                };
                f.blocks.retain(|b| b.id != arm_id);
            }
            Conversion::TwoSidedSlot {
                pred_idx,
                then_id,
                else_id,
                join_bb,
                cond,
                then_arm,
                else_arm,
            } => {
                let (slot_id, val_true, ty) = then_arm.store.expect("then store");
                let (_, val_false, _) = else_arm.store.expect("else store");
                let addr_v = ValId(next_val_id);
                next_val_id += 1;
                let sel_v = ValId(next_val_id);
                next_val_id += 1;
                val_types.insert(addr_v, Ty::Ptr);
                val_types.insert(sel_v, ty);

                let pred = &mut f.blocks[pred_idx];
                pred.insts.extend(then_arm.pure_insts);
                pred.insts.extend(else_arm.pure_insts);
                pred.insts.push(Inst {
                    results: vec![(addr_v, Ty::Ptr)],
                    op: Op::StackAddr(slot_id),
                });
                pred.insts.push(Inst {
                    results: vec![(sel_v, ty)],
                    op: Op::Select {
                        cond,
                        when_true: val_true,
                        when_false: val_false,
                    },
                });
                pred.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: addr_v,
                        offset: 0,
                        val: sel_v,
                        flags: MemFlags::unaligned(),
                    },
                });
                pred.term = Term::Jump {
                    target: join_bb,
                    args: vec![],
                };
                f.blocks.retain(|b| b.id != then_id && b.id != else_id);
            }
            Conversion::TwoSidedArgs {
                pred_idx,
                then_id,
                else_id,
                join_bb,
                cond,
                param_tys,
                then_arm,
                else_arm,
            } => {
                let pred = &mut f.blocks[pred_idx];
                pred.insts.extend(then_arm.pure_insts);
                pred.insts.extend(else_arm.pure_insts);
                let mut sel_args = Vec::with_capacity(param_tys.len());
                for ((&vt, &vf), ty) in then_arm
                    .jump_args
                    .iter()
                    .zip(else_arm.jump_args.iter())
                    .zip(param_tys)
                {
                    let sel_v = ValId(next_val_id);
                    next_val_id += 1;
                    val_types.insert(sel_v, ty);
                    pred.insts.push(Inst {
                        results: vec![(sel_v, ty)],
                        op: Op::Select {
                            cond,
                            when_true: vt,
                            when_false: vf,
                        },
                    });
                    sel_args.push(sel_v);
                }
                pred.term = Term::Jump {
                    target: join_bb,
                    args: sel_args,
                };
                f.blocks.retain(|b| b.id != then_id && b.id != else_id);
            }
        }
    }

    any_changed
}

/// Merge unconditional `Jump` targets that have empty block params and exactly one predecessor.
fn merge_single_pred_blocks(f: &mut Function) -> bool {
    let mut any_changed = false;
    loop {
        let mut pred_counts: BTreeMap<BlockId, usize> = BTreeMap::new();
        for block in &f.blocks {
            for target in term_targets(&block.term) {
                *pred_counts.entry(target).or_insert(0) += 1;
            }
        }

        let mut pair: Option<(usize, usize)> = None;
        for (i, block) in f.blocks.iter().enumerate() {
            if let Term::Jump { target, args } = &block.term
                && args.is_empty()
                && *target != block.id
                && *target != BlockId(0)
                && pred_counts.get(target).copied().unwrap_or(0) == 1
                && let Some(j) = f.blocks.iter().position(|b| b.id == *target)
                && f.blocks[j].params.is_empty()
            {
                pair = Some((i, j));
                break;
            }
        }

        let Some((i, j)) = pair else {
            break;
        };

        any_changed = true;
        let succ = f.blocks.remove(j);
        let pred_idx = if j < i { i - 1 } else { i };
        f.blocks[pred_idx].insts.extend(succ.insts);
        f.blocks[pred_idx].term = succ.term;
    }
    any_changed
}

fn max_block_id_in(f: &Function) -> u32 {
    f.blocks.iter().map(|b| b.id.0).max().unwrap_or(0)
}

fn clone_insts_fresh(
    insts: &[Inst],
    next_val_id: &mut u32,
    val_types: &mut BTreeMap<ValId, Ty>,
) -> (Vec<Inst>, BTreeMap<ValId, ValId>) {
    let mut map: BTreeMap<ValId, ValId> = BTreeMap::new();
    let mut out = Vec::with_capacity(insts.len());
    for inst in insts {
        let mut op = inst.op.clone();
        rewrite_op_vals(&mut op, &map);
        let mut results = Vec::with_capacity(inst.results.len());
        for &(old_v, ty) in &inst.results {
            let new_v = ValId(*next_val_id);
            *next_val_id += 1;
            map.insert(old_v, new_v);
            val_types.insert(new_v, ty);
            results.push((new_v, ty));
        }
        out.push(Inst { results, op });
    }
    (out, map)
}

/// Rotate simple top-tested single-block loops (`hdr -> body -> hdr`) into bottom-tested
/// self-loops (`hdr (pre-header) -> body -> body`), cutting taken branches per iteration in half.
fn rotate_simple_loops(f: &mut Function, val_types: &mut BTreeMap<ValId, Ty>) -> bool {
    const MAX_HDR_INSTS: usize = 8;
    let mut next_val_id = max_val_id_in(f) + 1;
    let mut any_changed = false;

    let (promotable_slots, stack_addr_vals) = find_promotable_slots(f, val_types);
    let slot_sizes: BTreeMap<SlotId, u32> = f.slots.iter().map(|s| (s.id, s.size)).collect();

    let mut pred_counts: BTreeMap<BlockId, usize> = BTreeMap::new();
    let mut val_use_blocks: BTreeMap<ValId, BTreeSet<BlockId>> = BTreeMap::new();
    for block in &f.blocks {
        for target in term_targets(&block.term) {
            *pred_counts.entry(target).or_insert(0) += 1;
        }
        for inst in &block.insts {
            for u in op_used_vals(&inst.op) {
                val_use_blocks.entry(u).or_default().insert(block.id);
            }
        }
        for u in term_used_vals(&block.term) {
            val_use_blocks.entry(u).or_default().insert(block.id);
        }
    }

    struct Rotation {
        hdr_idx: usize,
        body_idx: usize,
        cond: ValId,
        then_bb: BlockId,
        else_bb: BlockId,
    }

    let mut rotations = Vec::new();
    let mut touched: BTreeSet<BlockId> = BTreeSet::new();

    for (hdr_idx, hdr) in f.blocks.iter().enumerate() {
        if hdr.id == BlockId(0)
            || !hdr.params.is_empty()
            || hdr.insts.len() > MAX_HDR_INSTS
            || touched.contains(&hdr.id)
        {
            continue;
        }
        let Term::Branch {
            cond,
            then_bb,
            then_args,
            else_bb,
            else_args,
        } = &hdr.term
        else {
            continue;
        };
        if !then_args.is_empty()
            || !else_args.is_empty()
            || then_bb == else_bb
            || *then_bb == hdr.id
            || *else_bb == hdr.id
        {
            continue;
        }
        // Header must be purely side-effect-free and non-trapping, with no values escaping.
        let hdr_pure = hdr.insts.iter().all(|inst| {
            is_pure_non_trapping_arm_op(&inst.op, &promotable_slots, &stack_addr_vals, &slot_sizes)
                && inst.results.iter().all(|(v, _)| {
                    val_use_blocks
                        .get(v)
                        .is_none_or(|bs| bs.iter().all(|&b| b == hdr.id))
                })
        });
        if !hdr_pure {
            continue;
        }

        // Check if either branch target is a single-predecessor body that jumps back to `hdr.id`.
        let candidate_body = [*then_bb, *else_bb].into_iter().find(|&bb| {
            bb != BlockId(0)
                && !touched.contains(&bb)
                && pred_counts.get(&bb).copied().unwrap_or(0) == 1
                && f.block(bb).is_some_and(|b| {
                    b.params.is_empty()
                        && matches!(&b.term, Term::Jump { target, args } if *target == hdr.id && args.is_empty())
                })
        });
        let Some(body_id) = candidate_body else {
            continue;
        };
        let Some(body_idx) = f.blocks.iter().position(|b| b.id == body_id) else {
            continue;
        };
        touched.insert(hdr.id);
        touched.insert(body_id);
        rotations.push(Rotation {
            hdr_idx,
            body_idx,
            cond: *cond,
            then_bb: *then_bb,
            else_bb: *else_bb,
        });
    }

    for rot in rotations {
        let hdr_insts = f.blocks[rot.hdr_idx].insts.clone();
        let (cloned_insts, map) = clone_insts_fresh(&hdr_insts, &mut next_val_id, val_types);
        let cloned_cond = map.get(&rot.cond).copied().unwrap_or(rot.cond);
        let body = &mut f.blocks[rot.body_idx];
        body.insts.extend(cloned_insts);
        body.term = Term::Branch {
            cond: cloned_cond,
            then_bb: rot.then_bb,
            then_args: vec![],
            else_bb: rot.else_bb,
            else_args: vec![],
        };
        any_changed = true;
    }

    any_changed
}

/// Unroll small pure counted single-block self-loops (`i < bound` unsigned `I32`, step `+1`)
/// by 4x with an overflow-safe pre-header and exact 1x remainder tail.
fn unroll_small_counted_loops(f: &mut Function, val_types: &mut BTreeMap<ValId, Ty>) -> bool {
    const MAX_LOOP_INSTS: usize = 24;
    const UNROLL_FACTOR: usize = 4;

    let (promotable_slots, stack_addr_vals) = find_promotable_slots(f, val_types);
    let slot_sizes: BTreeMap<SlotId, u32> = f.slots.iter().map(|s| (s.id, s.size)).collect();

    let mut const_i32: BTreeMap<ValId, i32> = BTreeMap::new();
    let mut val_def_block: BTreeMap<ValId, BlockId> = BTreeMap::new();
    let mut val_use_blocks: BTreeMap<ValId, BTreeSet<BlockId>> = BTreeMap::new();
    let mut val_use_counts: BTreeMap<ValId, usize> = BTreeMap::new();
    for block in &f.blocks {
        for &(v, _) in &block.params {
            val_def_block.insert(v, block.id);
        }
        for inst in &block.insts {
            for &(v, _) in &inst.results {
                val_def_block.insert(v, block.id);
            }
            if let Op::Const(Constant::I32(c)) = inst.op {
                const_i32.insert(inst.results[0].0, c);
            }
            for u in op_used_vals(&inst.op) {
                val_use_blocks.entry(u).or_default().insert(block.id);
                *val_use_counts.entry(u).or_insert(0) += 1;
            }
        }
        for u in term_used_vals(&block.term) {
            val_use_blocks.entry(u).or_default().insert(block.id);
            *val_use_counts.entry(u).or_insert(0) += 1;
        }
    }

    struct UnrollPlan {
        body_id: BlockId,
        exit_bb: BlockId,
        iv_slot: SlotId,
        iv_next_val: ValId,
        bound_val: ValId,
        cmp_inst_idx: usize,
    }

    let mut plans = Vec::new();
    for block in &f.blocks {
        if block.id == BlockId(0)
            || !block.params.is_empty()
            || block.insts.is_empty()
            || block.insts.len() > MAX_LOOP_INSTS
        {
            continue;
        }
        let Term::Branch {
            cond,
            then_bb,
            then_args,
            else_bb,
            else_args,
        } = &block.term
        else {
            continue;
        };
        if *then_bb != block.id
            || *else_bb == block.id
            || !then_args.is_empty()
            || !else_args.is_empty()
        {
            continue;
        }

        // Body must have no values escaping to other blocks, and every inst must be either
        // pure non-trapping or a non-volatile offset-0 store to a promotable local slot.
        let body_ok = block.insts.iter().all(|inst| {
            let no_escape = inst.results.iter().all(|(v, _)| {
                val_use_blocks
                    .get(v)
                    .is_none_or(|bs| bs.iter().all(|&b| b == block.id))
            });
            if !no_escape {
                return false;
            }
            match &inst.op {
                Op::Store {
                    addr,
                    offset: 0,
                    val,
                    flags,
                } if !flags.volatile => stack_addr_vals.get(addr).is_some_and(|s| {
                    promotable_slots.contains(s)
                        && val_types.get(val).is_some_and(|ty| {
                            slot_sizes.get(s).copied().unwrap_or(0) >= ty.canonical_byte_size()
                        })
                }),
                _ => is_pure_non_trapping_arm_op(
                    &inst.op,
                    &promotable_slots,
                    &stack_addr_vals,
                    &slot_sizes,
                ),
            }
        });
        if !body_ok {
            continue;
        }

        // Match `cond = Cmp(ULt, iv_next, bound)` (sole use is the loop branch),
        // with `bound` defined outside `block` and `ty == Ty::I32`.
        if val_use_counts.get(cond).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some(cmp_inst_idx) = block
            .insts
            .iter()
            .position(|inst| inst.results.len() == 1 && inst.results[0].0 == *cond)
        else {
            continue;
        };
        let Op::Cmp {
            op: CmpOp::ULt,
            lhs: iv_next,
            rhs: bound_val,
        } = block.insts[cmp_inst_idx].op
        else {
            continue;
        };
        if val_types.get(&iv_next) != Some(&Ty::I32)
            || val_types.get(&bound_val) != Some(&Ty::I32)
            || val_def_block.get(&bound_val) == Some(&block.id)
        {
            continue;
        }

        // Match `iv_next = IntBin::Add(iv_cur, 1)` (or `Add(1, iv_cur)`).
        let Some(add_inst) = block
            .insts
            .iter()
            .find(|inst| inst.results.len() == 1 && inst.results[0].0 == iv_next)
        else {
            continue;
        };
        let Op::IntBin {
            op: IntBinOp::Add,
            lhs: alhs,
            rhs: arhs,
        } = add_inst.op
        else {
            continue;
        };
        let iv_cur = if const_i32.get(&arhs) == Some(&1) {
            alhs
        } else if const_i32.get(&alhs) == Some(&1) {
            arhs
        } else {
            continue;
        };

        // Match `iv_cur = Load(iv_slot, I32)` in `block`.
        let Some((load_idx, iv_slot)) = block.insts.iter().enumerate().find_map(|(idx, inst)| {
            if inst.results.len() == 1
                && inst.results[0].0 == iv_cur
                && let Op::Load {
                    addr,
                    offset: 0,
                    ty: Ty::I32,
                    flags,
                } = &inst.op
                && !flags.volatile
                && let Some(&s) = stack_addr_vals.get(addr)
                && promotable_slots.contains(&s)
                && slot_sizes.get(&s).copied().unwrap_or(0) >= 4
            {
                Some((idx, s))
            } else {
                None
            }
        }) else {
            continue;
        };

        // Verify `iv_slot` is stored ONCE in `block` (with `iv_next`) after `load_idx`,
        // and never loaded after that store.
        let mut iv_stores = Vec::new();
        let mut iv_loads = Vec::new();
        for (idx, inst) in block.insts.iter().enumerate() {
            match &inst.op {
                Op::Store { addr, val, .. } if stack_addr_vals.get(addr) == Some(&iv_slot) => {
                    iv_stores.push((idx, *val));
                }
                Op::Load { addr, .. } if stack_addr_vals.get(addr) == Some(&iv_slot) => {
                    iv_loads.push(idx);
                }
                _ => {}
            }
        }
        if iv_stores.len() != 1
            || iv_stores[0].1 != iv_next
            || iv_stores[0].0 <= load_idx
            || iv_loads.iter().any(|&li| li > iv_stores[0].0)
        {
            continue;
        }

        // Verify at least one external predecessor jumps/branches to `block.id`.
        let has_ext_pred = f
            .blocks
            .iter()
            .any(|b| b.id != block.id && term_targets(&b.term).contains(&block.id));
        if !has_ext_pred {
            continue;
        }

        plans.push(UnrollPlan {
            body_id: block.id,
            exit_bb: *else_bb,
            iv_slot,
            iv_next_val: iv_next,
            bound_val,
            cmp_inst_idx,
        });
    }

    if plans.is_empty() {
        return false;
    }

    let mut next_val_id = max_val_id_in(f) + 1;
    let mut next_block_id = max_block_id_in(f) + 1;

    for plan in plans {
        let Some(body_idx) = f.blocks.iter().position(|b| b.id == plan.body_id) else {
            continue;
        };
        let body_insts_no_cmp: Vec<Inst> = f.blocks[body_idx]
            .insts
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != plan.cmp_inst_idx)
            .map(|(_, inst)| inst.clone())
            .collect();

        let unroll_pre_id = BlockId(next_block_id);
        next_block_id += 1;
        let unroll_calc_id = BlockId(next_block_id);
        next_block_id += 1;
        let main_loop_id = BlockId(next_block_id);
        next_block_id += 1;
        let check_tail_id = BlockId(next_block_id);
        next_block_id += 1;

        let fresh_val = |next_id: &mut u32, ty: Ty, val_types: &mut BTreeMap<ValId, Ty>| -> ValId {
            let v = ValId(*next_id);
            *next_id += 1;
            val_types.insert(v, ty);
            v
        };

        // 1. `unroll_pre`: check `i0 < bound` (guards degenerate do-while entry `i0 >= bound`).
        let addr0 = fresh_val(&mut next_val_id, Ty::Ptr, val_types);
        let i0 = fresh_val(&mut next_val_id, Ty::I32, val_types);
        let cmp_lt = fresh_val(&mut next_val_id, Ty::I8, val_types);
        let unroll_pre = Block {
            id: unroll_pre_id,
            hint: BlockHint::Normal,
            params: vec![],
            insts: vec![
                Inst {
                    results: vec![(addr0, Ty::Ptr)],
                    op: Op::StackAddr(plan.iv_slot),
                },
                Inst {
                    results: vec![(i0, Ty::I32)],
                    op: Op::Load {
                        addr: addr0,
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::unaligned(),
                    },
                },
                Inst {
                    results: vec![(cmp_lt, Ty::I8)],
                    op: Op::Cmp {
                        op: CmpOp::ULt,
                        lhs: i0,
                        rhs: plan.bound_val,
                    },
                },
            ],
            term: Term::Branch {
                cond: cmp_lt,
                then_bb: unroll_calc_id,
                then_args: vec![],
                else_bb: plan.body_id,
                else_args: vec![],
            },
        };

        // 2. `unroll_calc`: `trips = bound - i0; main_end = i0 + (trips & -4); br (i0 < main_end) main_loop tail_loop`.
        let trips = fresh_val(&mut next_val_id, Ty::I32, val_types);
        let mask_c = fresh_val(&mut next_val_id, Ty::I32, val_types);
        let main_trips = fresh_val(&mut next_val_id, Ty::I32, val_types);
        let main_end = fresh_val(&mut next_val_id, Ty::I32, val_types);
        let has_main = fresh_val(&mut next_val_id, Ty::I8, val_types);
        let unroll_calc = Block {
            id: unroll_calc_id,
            hint: BlockHint::Normal,
            params: vec![],
            insts: vec![
                Inst {
                    results: vec![(trips, Ty::I32)],
                    op: Op::IntBin {
                        op: IntBinOp::Sub,
                        lhs: plan.bound_val,
                        rhs: i0,
                    },
                },
                Inst {
                    results: vec![(mask_c, Ty::I32)],
                    op: Op::Const(Constant::I32(-(UNROLL_FACTOR as i32))),
                },
                Inst {
                    results: vec![(main_trips, Ty::I32)],
                    op: Op::Bit {
                        op: BitOp::And,
                        lhs: trips,
                        rhs: mask_c,
                    },
                },
                Inst {
                    results: vec![(main_end, Ty::I32)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: i0,
                        rhs: main_trips,
                    },
                },
                Inst {
                    results: vec![(has_main, Ty::I8)],
                    op: Op::Cmp {
                        op: CmpOp::ULt,
                        lhs: i0,
                        rhs: main_end,
                    },
                },
            ],
            term: Term::Branch {
                cond: has_main,
                then_bb: main_loop_id,
                then_args: vec![],
                else_bb: plan.body_id,
                else_args: vec![],
            },
        };

        // 3. `main_loop`: 4x unrolled copies of body + single `Cmp(ULt, iv_after_4, main_end)`.
        let mut main_insts = Vec::with_capacity(body_insts_no_cmp.len() * UNROLL_FACTOR + 1);
        let mut last_iv_next = plan.iv_next_val;
        for _ in 0..UNROLL_FACTOR {
            let (cloned, map) = clone_insts_fresh(&body_insts_no_cmp, &mut next_val_id, val_types);
            last_iv_next = map
                .get(&plan.iv_next_val)
                .copied()
                .unwrap_or(plan.iv_next_val);
            main_insts.extend(cloned);
        }
        let main_cmp = fresh_val(&mut next_val_id, Ty::I8, val_types);
        main_insts.push(Inst {
            results: vec![(main_cmp, Ty::I8)],
            op: Op::Cmp {
                op: CmpOp::ULt,
                lhs: last_iv_next,
                rhs: main_end,
            },
        });
        let main_loop = Block {
            id: main_loop_id,
            hint: BlockHint::Normal,
            params: vec![],
            insts: main_insts,
            term: Term::Branch {
                cond: main_cmp,
                then_bb: main_loop_id,
                then_args: vec![],
                else_bb: check_tail_id,
                else_args: vec![],
            },
        };

        // 4. `check_tail`: if `iv < bound` run original 1x `body_id`, else `exit_bb`.
        let addr_t = fresh_val(&mut next_val_id, Ty::Ptr, val_types);
        let iv_t = fresh_val(&mut next_val_id, Ty::I32, val_types);
        let more_t = fresh_val(&mut next_val_id, Ty::I8, val_types);
        let check_tail = Block {
            id: check_tail_id,
            hint: BlockHint::Normal,
            params: vec![],
            insts: vec![
                Inst {
                    results: vec![(addr_t, Ty::Ptr)],
                    op: Op::StackAddr(plan.iv_slot),
                },
                Inst {
                    results: vec![(iv_t, Ty::I32)],
                    op: Op::Load {
                        addr: addr_t,
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::unaligned(),
                    },
                },
                Inst {
                    results: vec![(more_t, Ty::I8)],
                    op: Op::Cmp {
                        op: CmpOp::ULt,
                        lhs: iv_t,
                        rhs: plan.bound_val,
                    },
                },
            ],
            term: Term::Branch {
                cond: more_t,
                then_bb: plan.body_id,
                then_args: vec![],
                else_bb: plan.exit_bb,
                else_args: vec![],
            },
        };

        // Redirect all external predecessors of `plan.body_id` to `unroll_pre_id`.
        for block in &mut f.blocks {
            if block.id == plan.body_id {
                continue;
            }
            match &mut block.term {
                Term::Jump { target, .. } => {
                    if *target == plan.body_id {
                        *target = unroll_pre_id;
                    }
                }
                Term::Branch {
                    then_bb, else_bb, ..
                } => {
                    if *then_bb == plan.body_id {
                        *then_bb = unroll_pre_id;
                    }
                    if *else_bb == plan.body_id {
                        *else_bb = unroll_pre_id;
                    }
                }
                Term::Switch {
                    cases, default_bb, ..
                } => {
                    for c in cases {
                        if c.target == plan.body_id {
                            c.target = unroll_pre_id;
                        }
                    }
                    if *default_bb == plan.body_id {
                        *default_bb = unroll_pre_id;
                    }
                }
                _ => {}
            }
        }

        f.blocks.push(unroll_pre);
        f.blocks.push(unroll_calc);
        f.blocks.push(main_loop);
        f.blocks.push(check_tail);
    }

    true
}

/// Fold chained intra-block `I32` constant additions `Add(Add(x, c1), c2)` into `Add(x, c1 + c2)`.
fn fold_chained_const_adds(f: &mut Function, val_types: &mut BTreeMap<ValId, Ty>) {
    let mut const_i32: BTreeMap<ValId, i32> = BTreeMap::new();
    for block in &f.blocks {
        for inst in &block.insts {
            if let Op::Const(Constant::I32(c)) = inst.op {
                const_i32.insert(inst.results[0].0, c);
            }
        }
    }
    if const_i32.is_empty() {
        return;
    }

    let mut next_val_id = max_val_id_in(f) + 1;
    for block in &mut f.blocks {
        let mut chain: BTreeMap<ValId, (ValId, i32)> = BTreeMap::new();
        let mut new_insts = Vec::with_capacity(block.insts.len());
        for mut inst in std::mem::take(&mut block.insts) {
            if let Op::IntBin {
                op: IntBinOp::Add,
                lhs,
                rhs,
            } = inst.op
                && inst.results.len() == 1
                && inst.results[0].1 == Ty::I32
            {
                let res_v = inst.results[0].0;
                let base_and_c = if let Some(&c) = const_i32.get(&rhs) {
                    Some((lhs, c))
                } else if let Some(&c) = const_i32.get(&lhs) {
                    Some((rhs, c))
                } else {
                    None
                };
                if let Some((base, c2)) = base_and_c {
                    if let Some(&(orig_base, c1)) = chain.get(&base) {
                        let sum_c = c1.wrapping_add(c2);
                        let c_val = ValId(next_val_id);
                        next_val_id += 1;
                        val_types.insert(c_val, Ty::I32);
                        const_i32.insert(c_val, sum_c);
                        new_insts.push(Inst {
                            results: vec![(c_val, Ty::I32)],
                            op: Op::Const(Constant::I32(sum_c)),
                        });
                        inst.op = Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: orig_base,
                            rhs: c_val,
                        };
                        chain.insert(res_v, (orig_base, sum_c));
                    } else {
                        chain.insert(res_v, (base, c2));
                    }
                }
            }
            new_insts.push(inst);
        }
        block.insts = new_insts;
    }
}

/// Detect all canonical unsigned modular-addition patterns inside a block:
/// `sum = Add(x, y); sub = Sub(sum, M); cmp = Cmp(UGe|ULt, sum, M); sel = Select(cmp, ...)`
/// where `0 < M <= 2^31`. Returns `sel_val -> (x, y, m, sum_val, sub_val, cmp_val)`.
fn detect_mod_adds_in_block(
    block: &Block,
    const_i32: &BTreeMap<ValId, i32>,
) -> BTreeMap<ValId, (ValId, ValId, u32, ValId, ValId, ValId)> {
    let mut add_defs: BTreeMap<ValId, (ValId, ValId)> = BTreeMap::new();
    let mut sub_const_defs: BTreeMap<ValId, (ValId, i32)> = BTreeMap::new();
    let mut cmp_const_defs: BTreeMap<ValId, (CmpOp, ValId, i32)> = BTreeMap::new();

    for inst in &block.insts {
        if inst.results.len() != 1 {
            continue;
        }
        let (res_v, ty) = inst.results[0];
        match inst.op {
            Op::IntBin {
                op: IntBinOp::Add,
                lhs,
                rhs,
            } if ty == Ty::I32 => {
                add_defs.insert(res_v, (lhs, rhs));
            }
            Op::IntBin {
                op: IntBinOp::Sub,
                lhs,
                rhs,
            } if ty == Ty::I32 => {
                if let Some(&c) = const_i32.get(&rhs) {
                    sub_const_defs.insert(res_v, (lhs, c));
                }
            }
            Op::Cmp {
                op: op @ (CmpOp::UGe | CmpOp::ULt),
                lhs,
                rhs,
            } => {
                if let Some(&c) = const_i32.get(&rhs) {
                    cmp_const_defs.insert(res_v, (op, lhs, c));
                }
            }
            _ => {}
        }
    }

    let mut out = BTreeMap::new();
    for inst in &block.insts {
        if inst.results.len() != 1 || inst.results[0].1 != Ty::I32 {
            continue;
        }
        let Op::Select {
            cond,
            when_true,
            when_false,
        } = inst.op
        else {
            continue;
        };
        let Some(&(cmp_op, sum_v, m_i32)) = cmp_const_defs.get(&cond) else {
            continue;
        };
        let m = m_i32 as u32;
        if m == 0 || m > (1u32 << 31) {
            continue;
        }
        let (sub_arm, raw_arm) = if cmp_op == CmpOp::UGe {
            (when_true, when_false)
        } else {
            (when_false, when_true)
        };
        if raw_arm != sum_v {
            continue;
        }
        let Some(&(sub_lhs, sub_m)) = sub_const_defs.get(&sub_arm) else {
            continue;
        };
        if sub_lhs != sum_v || sub_m != m_i32 {
            continue;
        }
        let Some(&(x, y)) = add_defs.get(&sum_v) else {
            continue;
        };
        out.insert(inst.results[0].0, (x, y, m, sum_v, sub_arm, cond));
    }
    out
}

fn is_val_bounded_by_mod(
    v: ValId,
    m: u32,
    bounded_slots: &BTreeSet<SlotId>,
    const_i32: &BTreeMap<ValId, i32>,
    load_of_slot: &BTreeMap<ValId, SlotId>,
    all_mod_adds: &BTreeMap<ValId, (ValId, ValId, u32)>,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    if let Some(&c) = const_i32.get(&v) {
        return (c as u32) < m;
    }
    if let Some(&s) = load_of_slot.get(&v)
        && bounded_slots.contains(&s)
    {
        return true;
    }
    if let Some(&(x, y, vm)) = all_mod_adds.get(&v)
        && vm == m
    {
        return is_val_bounded_by_mod(
            x,
            m,
            bounded_slots,
            const_i32,
            load_of_slot,
            all_mod_adds,
            depth + 1,
        ) && is_val_bounded_by_mod(
            y,
            m,
            bounded_slots,
            const_i32,
            load_of_slot,
            all_mod_adds,
            depth + 1,
        );
    }
    false
}

/// Rewrite bounded modular-add chains (`0 <= x, y < M`, `0 < M <= 2^31`) inside a single-block
/// self-loop to maintain pre-subtracted shadow values `x_m = x - M` and compute
/// `(sum_sub, carry) = UAddOvf(x_m, y); Select(carry, sum_sub, Add(x, y))`.
///
/// Soundness: when `0 <= x < M`, `0 <= y < M`, and `0 < M <= 2^31`:
/// - `x_m = x - M + 2^32` (unsigned wrapping `u32`).
/// - `x_m + y = (x + y - M) + 2^32`, which carries out of `u32` (`CF = 1`) iff `x + y >= M`,
///   and its low 32 bits equal `x + y - M` (guaranteed in `[0, M - 2]`).
/// - Every candidate slot in `S` is proven `< M` by structural induction over all stores in the
///   function (zero-init `0 < M`, constants `< M`, loads of `S`, and `mod_add` of `< M` values).
fn rewrite_bounded_mod_add_loops(f: &mut Function, val_types: &mut BTreeMap<ValId, Ty>) {
    let mut next_val_id = max_val_id_in(f) + 1;
    let mut next_slot_id = f.slots.iter().map(|s| s.id.0).max().unwrap_or(0) + 1;

    let loop_ids: Vec<BlockId> = f.blocks.iter().map(|b| b.id).collect();
    for loop_id in loop_ids {
        let Some(loop_idx) = f.blocks.iter().position(|b| b.id == loop_id) else {
            continue;
        };
        let block = &f.blocks[loop_idx];
        if block.id == BlockId(0) || !block.params.is_empty() {
            continue;
        }
        let Term::Branch {
            then_bb,
            then_args,
            else_bb,
            else_args,
            ..
        } = &block.term
        else {
            continue;
        };
        if *then_bb != block.id
            || *else_bb == block.id
            || !then_args.is_empty()
            || !else_args.is_empty()
        {
            continue;
        }

        // Single external predecessor required for pre-header shadow slot initialization.
        let ext_preds: Vec<BlockId> = f
            .blocks
            .iter()
            .filter(|b| b.id != loop_id && term_targets(&b.term).contains(&loop_id))
            .map(|b| b.id)
            .collect();
        if ext_preds.len() != 1 {
            continue;
        }
        let pre_id = ext_preds[0];

        // Recompute function-wide analysis tables fresh per candidate loop so any earlier
        // loop rewrite's newly minted `StackAddr`s / `Store`s are always visible to induction.
        let (promotable_slots, stack_addr_vals) = find_promotable_slots(f, val_types);
        if promotable_slots.is_empty() {
            return;
        }
        let slot_sizes: BTreeMap<SlotId, u32> = f.slots.iter().map(|s| (s.id, s.size)).collect();

        let mut const_i32: BTreeMap<ValId, i32> = BTreeMap::new();
        let mut load_of_slot: BTreeMap<ValId, SlotId> = BTreeMap::new();
        let mut val_use_blocks: BTreeMap<ValId, BTreeSet<BlockId>> = BTreeMap::new();
        let mut val_use_counts: BTreeMap<ValId, usize> = BTreeMap::new();
        for b in &f.blocks {
            for inst in &b.insts {
                match &inst.op {
                    Op::Const(Constant::I32(c)) => {
                        const_i32.insert(inst.results[0].0, *c);
                    }
                    Op::Load {
                        addr,
                        offset: 0,
                        ty: Ty::I32,
                        flags,
                    } if !flags.volatile => {
                        if let Some(&s) = stack_addr_vals.get(addr)
                            && promotable_slots.contains(&s)
                        {
                            load_of_slot.insert(inst.results[0].0, s);
                        }
                    }
                    _ => {}
                }
                for u in op_used_vals(&inst.op) {
                    val_use_blocks.entry(u).or_default().insert(b.id);
                    *val_use_counts.entry(u).or_insert(0) += 1;
                }
            }
            for u in term_used_vals(&b.term) {
                val_use_blocks.entry(u).or_default().insert(b.id);
                *val_use_counts.entry(u).or_insert(0) += 1;
            }
        }

        let mut all_mod_adds: BTreeMap<ValId, (ValId, ValId, u32)> = BTreeMap::new();
        for b in &f.blocks {
            for (sel_v, (x, y, m, _, _, _)) in detect_mod_adds_in_block(b, &const_i32) {
                all_mod_adds.insert(sel_v, (x, y, m));
            }
        }
        if all_mod_adds.is_empty() {
            return;
        }

        let block = &f.blocks[loop_idx];

        // Block must be pure/non-trapping (only pure ops or non-volatile local stores) and
        // have no escaping SSA values.
        let block_safe = block.insts.iter().all(|inst| {
            let no_escape = inst.results.iter().all(|(v, _)| {
                val_use_blocks
                    .get(v)
                    .is_none_or(|bs| bs.iter().all(|&b| b == loop_id))
            });
            if !no_escape {
                return false;
            }
            match &inst.op {
                Op::Store {
                    addr,
                    offset: 0,
                    flags,
                    ..
                } if !flags.volatile => stack_addr_vals
                    .get(addr)
                    .is_some_and(|s| promotable_slots.contains(s)),
                _ => is_pure_non_trapping_arm_op(
                    &inst.op,
                    &promotable_slots,
                    &stack_addr_vals,
                    &slot_sizes,
                ),
            }
        });
        if !block_safe {
            continue;
        }

        let block_mod_adds = detect_mod_adds_in_block(block, &const_i32);
        if block_mod_adds.len() < 2 {
            continue;
        }

        // Collect ordered mod_add steps in `block`, verifying uniform modulus `m` and private
        // internal `sum`/`sub`/`cmp` intermediates.
        let mut steps: Vec<(usize, ValId, ValId, ValId, ValId, ValId, ValId)> = Vec::new();
        let mut common_m: Option<u32> = None;
        let mut steps_ok = true;
        for (idx, inst) in block.insts.iter().enumerate() {
            if inst.results.len() == 1
                && let Some(&(x, y, m, sum_v, sub_v, cmp_v)) =
                    block_mod_adds.get(&inst.results[0].0)
            {
                if let Some(cm) = common_m {
                    if cm != m {
                        steps_ok = false;
                        break;
                    }
                } else {
                    common_m = Some(m);
                }
                if val_use_counts.get(&sum_v).copied().unwrap_or(0) != 3
                    || val_use_counts.get(&sub_v).copied().unwrap_or(0) != 1
                    || val_use_counts.get(&cmp_v).copied().unwrap_or(0) != 1
                {
                    steps_ok = false;
                    break;
                }
                steps.push((idx, inst.results[0].0, x, y, sum_v, sub_v, cmp_v));
            }
        }
        let Some(m) = common_m else {
            continue;
        };
        if !steps_ok || steps.len() < 2 {
            continue;
        }

        // Collect `Op::Load`s defined INSIDE `block` so we never confuse a loop-invariant
        // dominating load from outside `block` with a loop-carried slot load.
        let mut loop_load_of_slot: BTreeMap<ValId, SlotId> = BTreeMap::new();
        for inst in &block.insts {
            if let Op::Load {
                addr,
                offset: 0,
                ty: Ty::I32,
                flags,
            } = &inst.op
                && !flags.volatile
                && let Some(&s) = stack_addr_vals.get(addr)
                && promotable_slots.contains(&s)
            {
                loop_load_of_slot.insert(inst.results[0].0, s);
            }
        }

        // Collect the bounded slot set `S` feeding the mod_add operands in `block`.
        // Every operand must be either a prior `step_val` or an in-block load of `s in S`.
        let mut bounded_slots: BTreeSet<SlotId> = BTreeSet::new();
        let mut initial_load_val: BTreeMap<SlotId, ValId> = BTreeMap::new();
        let mut step_vals: BTreeSet<ValId> = BTreeSet::new();
        let mut operands_local_ok = true;
        for &(_, sel_v, x, y, _, _, _) in &steps {
            for opnd in [x, y] {
                if let Some(&s) = loop_load_of_slot.get(&opnd) {
                    bounded_slots.insert(s);
                    if let Some(&prev) = initial_load_val.get(&s)
                        && prev != opnd
                    {
                        operands_local_ok = false;
                        break;
                    }
                    initial_load_val.insert(s, opnd);
                } else if !step_vals.contains(&opnd) {
                    operands_local_ok = false;
                    break;
                }
            }
            if !operands_local_ok {
                break;
            }
            step_vals.insert(sel_v);
        }
        if !operands_local_ok || bounded_slots.is_empty() || bounded_slots.len() > 2 {
            continue;
        }
        if bounded_slots
            .iter()
            .any(|s| slot_sizes.get(s).copied().unwrap_or(0) < 4)
        {
            continue;
        }

        // Verify structural induction across ALL blocks: every store to any `s in S` stores
        // a provably `< m` value of type `I32`, and every step operand is `< m`.
        let mut induction_ok = true;
        'outer: for b in &f.blocks {
            for inst in &b.insts {
                if let Op::Store {
                    addr,
                    offset,
                    val,
                    flags,
                } = &inst.op
                    && let Some(&s) = stack_addr_vals.get(addr)
                    && bounded_slots.contains(&s)
                    && (*offset != 0
                        || flags.volatile
                        || val_types.get(val) != Some(&Ty::I32)
                        || !is_val_bounded_by_mod(
                            *val,
                            m,
                            &bounded_slots,
                            &const_i32,
                            &load_of_slot,
                            &all_mod_adds,
                            0,
                        ))
                {
                    induction_ok = false;
                    break 'outer;
                }
            }
        }
        if !induction_ok {
            continue;
        }
        if !steps.iter().all(|&(_, _, x, y, _, _, _)| {
            is_val_bounded_by_mod(
                x,
                m,
                &bounded_slots,
                &const_i32,
                &load_of_slot,
                &all_mod_adds,
                0,
            ) && is_val_bounded_by_mod(
                y,
                m,
                &bounded_slots,
                &const_i32,
                &load_of_slot,
                &all_mod_adds,
                0,
            )
        }) {
            continue;
        }

        // Verify each `s in S` has exactly 1 load and 1 store in `block`, all stores appear
        // after the last `mod_add` step, and no non-step/non-final-store instruction uses any
        // `initial_load_val` or `step_val`.
        let last_step_idx = steps.last().expect("non-empty").0;
        let mut final_store_val: BTreeMap<SlotId, ValId> = BTreeMap::new();
        let mut final_store_indices: BTreeSet<usize> = BTreeSet::new();
        let mut init_load_indices: BTreeSet<usize> = BTreeSet::new();
        let mut slot_load_count: BTreeMap<SlotId, usize> = BTreeMap::new();
        let mut slot_store_count: BTreeMap<SlotId, usize> = BTreeMap::new();
        let mut shape_ok = true;

        for (idx, inst) in block.insts.iter().enumerate() {
            match &inst.op {
                Op::Load { addr, .. } => {
                    if let Some(&s) = stack_addr_vals.get(addr)
                        && bounded_slots.contains(&s)
                    {
                        *slot_load_count.entry(s).or_insert(0) += 1;
                        if initial_load_val.get(&s) == Some(&inst.results[0].0) {
                            init_load_indices.insert(idx);
                        } else {
                            shape_ok = false;
                            break;
                        }
                    }
                }
                Op::Store { addr, val, .. } => {
                    if let Some(&s) = stack_addr_vals.get(addr)
                        && bounded_slots.contains(&s)
                    {
                        *slot_store_count.entry(s).or_insert(0) += 1;
                        if idx <= last_step_idx {
                            shape_ok = false;
                            break;
                        }
                        final_store_val.insert(s, *val);
                        final_store_indices.insert(idx);
                    }
                }
                _ => {}
            }
        }
        if !shape_ok
            || bounded_slots.iter().any(|s| {
                slot_load_count.get(s).copied().unwrap_or(0) != 1
                    || slot_store_count.get(s).copied().unwrap_or(0) != 1
            })
        {
            continue;
        }

        let mut mod_add_drop_vals: BTreeSet<ValId> = BTreeSet::new();
        for &(_, sel_v, _, _, sum_v, sub_v, cmp_v) in &steps {
            mod_add_drop_vals.insert(sel_v);
            mod_add_drop_vals.insert(sum_v);
            mod_add_drop_vals.insert(sub_v);
            mod_add_drop_vals.insert(cmp_v);
        }
        let mut managed_vals: BTreeSet<ValId> = step_vals.clone();
        for &lv in initial_load_val.values() {
            managed_vals.insert(lv);
        }

        // Ensure no unrelated instruction or terminator uses any managed value.
        let mut unrelated_use = false;
        for (idx, inst) in block.insts.iter().enumerate() {
            let is_managed_inst = final_store_indices.contains(&idx)
                || inst
                    .results
                    .iter()
                    .any(|(v, _)| mod_add_drop_vals.contains(v));
            if !is_managed_inst {
                for u in op_used_vals(&inst.op) {
                    if managed_vals.contains(&u) {
                        unrelated_use = true;
                        break;
                    }
                }
            }
        }
        for u in term_used_vals(&block.term) {
            if managed_vals.contains(&u) {
                unrelated_use = true;
                break;
            }
        }
        if unrelated_use {
            continue;
        }

        // Dry-run slot-rotation assignment across all steps to verify zero conflicts and
        // zero extra registers needed.
        let mut last_step_use: BTreeMap<ValId, usize> = BTreeMap::new();
        for (k, &(_, _, x, y, _, _, _)) in steps.iter().enumerate() {
            last_step_use.insert(x, k);
            last_step_use.insert(y, k);
        }
        let final_needed: BTreeSet<ValId> = final_store_val.values().copied().collect();

        let mut sim_slot_holds: BTreeMap<SlotId, ValId> = initial_load_val.clone();
        let mut sim_val_in_slot: BTreeMap<ValId, SlotId> =
            initial_load_val.iter().map(|(&s, &v)| (v, s)).collect();
        let mut step_plan: Vec<(SlotId, SlotId, SlotId, ValId)> = Vec::with_capacity(steps.len());
        let mut plan_ok = true;

        for (k, &(_, sel_v, x, y, _, _, _)) in steps.iter().enumerate() {
            let (Some(&sx), Some(&sy)) = (sim_val_in_slot.get(&x), sim_val_in_slot.get(&y)) else {
                plan_ok = false;
                break;
            };
            // Pick a slot in `bounded_slots` whose currently held value is dead after step `k`.
            let dst_slot = [sx, sy]
                .into_iter()
                .chain(bounded_slots.iter().copied())
                .find(|&s| {
                    let cur = sim_slot_holds[&s];
                    let dead_in_steps = last_step_use.get(&cur).copied().unwrap_or(0) <= k;
                    let not_needed_final = !final_needed.contains(&cur);
                    dead_in_steps && not_needed_final
                });
            let Some(dst_s) = dst_slot else {
                plan_ok = false;
                break;
            };
            step_plan.push((sx, sy, dst_s, sel_v));
            let old_v = sim_slot_holds[&dst_s];
            sim_val_in_slot.remove(&old_v);
            sim_slot_holds.insert(dst_s, sel_v);
            sim_val_in_slot.insert(sel_v, dst_s);
        }
        if !plan_ok {
            continue;
        }
        // Require final slot contents to match `final_store_val` directly (zero end-of-loop copies).
        if !final_store_val
            .iter()
            .all(|(&s, &want)| sim_slot_holds.get(&s) == Some(&want))
        {
            continue;
        }

        // All invariants verified! Allocate shadow slots `s_m` and rewrite `pre_id` + `loop_id`.
        let mut shadow_slot: BTreeMap<SlotId, SlotId> = BTreeMap::new();
        for &s in &bounded_slots {
            let sm = SlotId(next_slot_id);
            next_slot_id += 1;
            f.slots.push(StackSlot {
                id: sm,
                size: 4,
                align: 4,
                kind: SlotKind::Local,
            });
            shadow_slot.insert(s, sm);
        }

        let fresh_val = |next_id: &mut u32, ty: Ty, val_types: &mut BTreeMap<ValId, Ty>| -> ValId {
            let v = ValId(*next_id);
            *next_id += 1;
            val_types.insert(v, ty);
            v
        };

        // 1. Initialize shadow slots in `pre_id`: `s_m = s - M` (insert before any trailing
        //    compare so branch fusion on `pre_id`'s terminator remains intact).
        let pre_idx = f.blocks.iter().position(|b| b.id == pre_id).expect("pre");
        let pre_insert_pos = if matches!(
            f.blocks[pre_idx].insts.last().map(|i| &i.op),
            Some(Op::Cmp { .. })
        ) {
            f.blocks[pre_idx].insts.len() - 1
        } else {
            f.blocks[pre_idx].insts.len()
        };
        let mut init_insts = Vec::with_capacity(shadow_slot.len() * 6);
        for (&s, &sm) in &shadow_slot {
            let a_s = fresh_val(&mut next_val_id, Ty::Ptr, val_types);
            let v_s = fresh_val(&mut next_val_id, Ty::I32, val_types);
            let c_m = fresh_val(&mut next_val_id, Ty::I32, val_types);
            let v_sm = fresh_val(&mut next_val_id, Ty::I32, val_types);
            let a_sm = fresh_val(&mut next_val_id, Ty::Ptr, val_types);
            init_insts.extend([
                Inst {
                    results: vec![(a_s, Ty::Ptr)],
                    op: Op::StackAddr(s),
                },
                Inst {
                    results: vec![(v_s, Ty::I32)],
                    op: Op::Load {
                        addr: a_s,
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::unaligned(),
                    },
                },
                Inst {
                    results: vec![(c_m, Ty::I32)],
                    op: Op::Const(Constant::I32(m as i32)),
                },
                Inst {
                    results: vec![(v_sm, Ty::I32)],
                    op: Op::IntBin {
                        op: IntBinOp::Sub,
                        lhs: v_s,
                        rhs: c_m,
                    },
                },
                Inst {
                    results: vec![(a_sm, Ty::Ptr)],
                    op: Op::StackAddr(sm),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: a_sm,
                        offset: 0,
                        val: v_sm,
                        flags: MemFlags::unaligned(),
                    },
                },
            ]);
        }
        f.blocks[pre_idx]
            .insts
            .splice(pre_insert_pos..pre_insert_pos, init_insts);

        // 2. Build rewritten instruction stream for `loop_id`.
        let old_insts = std::mem::take(&mut f.blocks[loop_idx].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + step_plan.len() * 10);

        // Emit all rewritten bounded modular-add steps first (keeping unrelated insts in order).
        let mut emitted_steps = false;
        let first_step_idx = steps[0].0;
        for (idx, inst) in old_insts.into_iter().enumerate() {
            if idx == first_step_idx && !emitted_steps {
                emitted_steps = true;
                for &(sx, sy, dst_s, _) in &step_plan {
                    let sx_m = shadow_slot[&sx];
                    let dst_sm = shadow_slot[&dst_s];

                    let a_x = fresh_val(&mut next_val_id, Ty::Ptr, val_types);
                    let lx = fresh_val(&mut next_val_id, Ty::I32, val_types);
                    let a_y = fresh_val(&mut next_val_id, Ty::Ptr, val_types);
                    let ly = fresh_val(&mut next_val_id, Ty::I32, val_types);
                    let v_sum = fresh_val(&mut next_val_id, Ty::I32, val_types);
                    let a_xm = fresh_val(&mut next_val_id, Ty::Ptr, val_types);
                    let lxm = fresh_val(&mut next_val_id, Ty::I32, val_types);
                    let v_sub = fresh_val(&mut next_val_id, Ty::I32, val_types);
                    let v_cf = fresh_val(&mut next_val_id, Ty::I8, val_types);
                    let v_sel = fresh_val(&mut next_val_id, Ty::I32, val_types);
                    let a_dst = fresh_val(&mut next_val_id, Ty::Ptr, val_types);
                    let l_dst = fresh_val(&mut next_val_id, Ty::I32, val_types);
                    let c_m = fresh_val(&mut next_val_id, Ty::I32, val_types);
                    let v_dst_m = fresh_val(&mut next_val_id, Ty::I32, val_types);
                    let a_dst_m = fresh_val(&mut next_val_id, Ty::Ptr, val_types);

                    new_insts.extend([
                        Inst {
                            results: vec![(a_x, Ty::Ptr)],
                            op: Op::StackAddr(sx),
                        },
                        Inst {
                            results: vec![(lx, Ty::I32)],
                            op: Op::Load {
                                addr: a_x,
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::unaligned(),
                            },
                        },
                        Inst {
                            results: vec![(a_y, Ty::Ptr)],
                            op: Op::StackAddr(sy),
                        },
                        Inst {
                            results: vec![(ly, Ty::I32)],
                            op: Op::Load {
                                addr: a_y,
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::unaligned(),
                            },
                        },
                        Inst {
                            results: vec![(v_sum, Ty::I32)],
                            op: Op::IntBin {
                                op: IntBinOp::Add,
                                lhs: lx,
                                rhs: ly,
                            },
                        },
                        Inst {
                            results: vec![(a_xm, Ty::Ptr)],
                            op: Op::StackAddr(sx_m),
                        },
                        Inst {
                            results: vec![(lxm, Ty::I32)],
                            op: Op::Load {
                                addr: a_xm,
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::unaligned(),
                            },
                        },
                        Inst {
                            results: vec![(a_dst, Ty::Ptr)],
                            op: Op::StackAddr(dst_s),
                        },
                        Inst {
                            results: vec![(v_sub, Ty::I32), (v_cf, Ty::I8)],
                            op: Op::IntBinOvf {
                                op: IntOvfOp::UAddOvf,
                                lhs: lxm,
                                rhs: ly,
                            },
                        },
                        Inst {
                            results: vec![(v_sel, Ty::I32)],
                            op: Op::Select {
                                cond: v_cf,
                                when_true: v_sub,
                                when_false: v_sum,
                            },
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: a_dst,
                                offset: 0,
                                val: v_sel,
                                flags: MemFlags::unaligned(),
                            },
                        },
                        Inst {
                            results: vec![(l_dst, Ty::I32)],
                            op: Op::Load {
                                addr: a_dst,
                                offset: 0,
                                ty: Ty::I32,
                                flags: MemFlags::unaligned(),
                            },
                        },
                        Inst {
                            results: vec![(c_m, Ty::I32)],
                            op: Op::Const(Constant::I32(m as i32)),
                        },
                        Inst {
                            results: vec![(a_dst_m, Ty::Ptr)],
                            op: Op::StackAddr(dst_sm),
                        },
                        Inst {
                            results: vec![(v_dst_m, Ty::I32)],
                            op: Op::IntBin {
                                op: IntBinOp::Sub,
                                lhs: l_dst,
                                rhs: c_m,
                            },
                        },
                        Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: a_dst_m,
                                offset: 0,
                                val: v_dst_m,
                                flags: MemFlags::unaligned(),
                            },
                        },
                    ]);
                }
            }

            if init_load_indices.contains(&idx)
                || final_store_indices.contains(&idx)
                || inst
                    .results
                    .iter()
                    .any(|(v, _)| mod_add_drop_vals.contains(v))
            {
                continue;
            }
            new_insts.push(inst);
        }

        // Drop any now-unused `StackAddr` instructions left over from removed loads/stores.
        let mut used_in_block: BTreeSet<ValId> = BTreeSet::new();
        for inst in &new_insts {
            for u in op_used_vals(&inst.op) {
                used_in_block.insert(u);
            }
        }
        for u in term_used_vals(&f.blocks[loop_idx].term) {
            used_in_block.insert(u);
        }
        new_insts.retain(|inst| {
            if let Op::StackAddr(_) = inst.op {
                inst.results.iter().any(|(v, _)| used_in_block.contains(v))
            } else {
                true
            }
        });

        f.blocks[loop_idx].insts = new_insts;
    }
}

/// Sink a single-use non-float `Op::Cmp` down to immediately precede its sole `Op::Select`
/// consumer in the same block so instruction selectors can fuse `Cmp` + `Select` into `cmp; cmovcc`.
fn sink_single_use_cmp_to_select(f: &mut Function) {
    let mut use_counts: BTreeMap<ValId, usize> = BTreeMap::new();
    for block in &f.blocks {
        for inst in &block.insts {
            for u in op_used_vals(&inst.op) {
                *use_counts.entry(u).or_insert(0) += 1;
            }
        }
        for u in term_used_vals(&block.term) {
            *use_counts.entry(u).or_insert(0) += 1;
        }
    }

    for block in &mut f.blocks {
        loop {
            let mut moved = false;
            for i in 0..block.insts.len() {
                let Op::Cmp { op, .. } = block.insts[i].op else {
                    continue;
                };
                if op.is_float() || block.insts[i].results.len() != 1 {
                    continue;
                }
                let cond_v = block.insts[i].results[0].0;
                if use_counts.get(&cond_v).copied().unwrap_or(0) != 1 {
                    continue;
                }
                if let Some(j) = ((i + 1)..block.insts.len()).find(
                    |&k| matches!(block.insts[k].op, Op::Select { cond, .. } if cond == cond_v),
                ) && j > i + 1
                {
                    let cmp_inst = block.insts.remove(i);
                    block.insts.insert(j - 1, cmp_inst);
                    moved = true;
                    break;
                }
            }
            if !moved {
                break;
            }
        }
    }
}

fn narrow_sext_const_cmps(f: &mut Function, val_types: &mut BTreeMap<ValId, Ty>) {
    let mut sext_i32_src: BTreeMap<ValId, ValId> = BTreeMap::new();
    let mut const_i64_small: BTreeMap<ValId, i32> = BTreeMap::new();
    let mut max_val_id: u32 = 0;

    for block in &f.blocks {
        for &(v, _) in &block.params {
            max_val_id = max_val_id.max(v.0);
        }
        for inst in &block.insts {
            for &(v, _) in &inst.results {
                max_val_id = max_val_id.max(v.0);
            }
            match &inst.op {
                Op::Convert {
                    op: ConvertOp::SExt,
                    src,
                    dst: Ty::I64,
                } if val_types.get(src) == Some(&Ty::I32) => {
                    sext_i32_src.insert(inst.results[0].0, *src);
                }
                Op::Const(Constant::I64(c)) => {
                    if let Ok(c32) = i32::try_from(*c) {
                        const_i64_small.insert(inst.results[0].0, c32);
                    }
                }
                _ => {}
            }
        }
    }

    if sext_i32_src.is_empty() || const_i64_small.is_empty() {
        return;
    }

    let mut next_id = max_val_id + 1;
    for block in &mut f.blocks {
        let mut new_insts = Vec::with_capacity(block.insts.len());
        for mut inst in std::mem::take(&mut block.insts) {
            if let Op::Cmp { op, lhs, rhs } = inst.op
                && matches!(
                    op,
                    CmpOp::Eq | CmpOp::Ne | CmpOp::SLt | CmpOp::SLe | CmpOp::SGt | CmpOp::SGe
                )
            {
                if let (Some(&src32), Some(&c32)) =
                    (sext_i32_src.get(&lhs), const_i64_small.get(&rhs))
                {
                    let c_val = ValId(next_id);
                    next_id += 1;
                    val_types.insert(c_val, Ty::I32);
                    new_insts.push(Inst {
                        results: vec![(c_val, Ty::I32)],
                        op: Op::Const(Constant::I32(c32)),
                    });
                    inst.op = Op::Cmp {
                        op,
                        lhs: src32,
                        rhs: c_val,
                    };
                } else if let (Some(&c32), Some(&src32)) =
                    (const_i64_small.get(&lhs), sext_i32_src.get(&rhs))
                {
                    let c_val = ValId(next_id);
                    next_id += 1;
                    val_types.insert(c_val, Ty::I32);
                    new_insts.push(Inst {
                        results: vec![(c_val, Ty::I32)],
                        op: Op::Const(Constant::I32(c32)),
                    });
                    inst.op = Op::Cmp {
                        op,
                        lhs: c_val,
                        rhs: src32,
                    };
                }
            }
            new_insts.push(inst);
        }
        block.insts = new_insts;
    }
}

fn thread_empty_jumps(f: &mut Function) {
    let mut redirect: BTreeMap<BlockId, BlockId> = BTreeMap::new();
    for block in &f.blocks {
        if block.id != BlockId(0)
            && block.params.is_empty()
            && block.insts.is_empty()
            && let Term::Jump { target, args } = &block.term
            && args.is_empty()
            && *target != block.id
        {
            redirect.insert(block.id, *target);
        }
    }
    if redirect.is_empty() {
        return;
    }

    let resolve = |mut bb: BlockId| -> BlockId {
        let mut hops = 0;
        while let Some(&next) = redirect.get(&bb) {
            if hops >= redirect.len() {
                break;
            }
            bb = next;
            hops += 1;
        }
        bb
    };

    for block in &mut f.blocks {
        match &mut block.term {
            Term::Jump { target, args } if args.is_empty() => {
                *target = resolve(*target);
            }
            Term::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                if then_args.is_empty() {
                    *then_bb = resolve(*then_bb);
                }
                if else_args.is_empty() {
                    *else_bb = resolve(*else_bb);
                }
            }
            Term::Switch {
                cases,
                default_bb,
                default_args,
                ..
            } => {
                for c in cases {
                    if c.args.is_empty() {
                        c.target = resolve(c.target);
                    }
                }
                if default_args.is_empty() {
                    *default_bb = resolve(*default_bb);
                }
            }
            _ => {}
        }
    }

    // Prune blocks that are now unreferenced empty trampolines.
    let mut referenced: BTreeSet<BlockId> = BTreeSet::from([BlockId(0)]);
    for block in &f.blocks {
        for target in term_targets(&block.term) {
            referenced.insert(target);
        }
    }
    f.blocks
        .retain(|b| referenced.contains(&b.id) || !redirect.contains_key(&b.id));
}

fn find_promotable_slots(
    func: &Function,
    val_types: &BTreeMap<ValId, Ty>,
) -> (BTreeSet<SlotId>, BTreeMap<ValId, SlotId>) {
    let mut stack_addr_vals: BTreeMap<ValId, SlotId> = BTreeMap::new();
    for block in &func.blocks {
        for inst in &block.insts {
            if let Op::StackAddr(slot_id) = inst.op {
                stack_addr_vals.insert(inst.results[0].0, slot_id);
            }
        }
    }

    let mut candidate_slots: BTreeSet<SlotId> = func
        .slots
        .iter()
        .filter(|s| s.kind == SlotKind::Local && s.size <= 8)
        .map(|s| s.id)
        .collect();
    let mut slot_store_width: BTreeMap<SlotId, Option<u32>> = BTreeMap::new();

    for block in &func.blocks {
        for inst in &block.insts {
            match &inst.op {
                Op::Load {
                    addr,
                    offset,
                    ty,
                    flags,
                } => {
                    if let Some(&s) = stack_addr_vals.get(addr)
                        && (*offset != 0 || flags.volatile || ty.canonical_byte_size() > 8)
                    {
                        candidate_slots.remove(&s);
                    }
                }
                Op::Store {
                    addr,
                    offset,
                    val,
                    flags,
                } => {
                    if let Some(&s) = stack_addr_vals.get(val) {
                        candidate_slots.remove(&s);
                    }
                    if let Some(&s) = stack_addr_vals.get(addr) {
                        let val_size = val_types[val].canonical_byte_size();
                        if *offset != 0 || flags.volatile || val_size > 8 {
                            candidate_slots.remove(&s);
                        } else {
                            let entry = slot_store_width.entry(s).or_insert(Some(val_size));
                            if *entry != Some(val_size) {
                                candidate_slots.remove(&s);
                            }
                        }
                    }
                }
                other => {
                    for used in op_used_vals(other) {
                        if let Some(&s) = stack_addr_vals.get(&used) {
                            candidate_slots.remove(&s);
                        }
                    }
                }
            }
        }
        for used in term_used_vals(&block.term) {
            if let Some(&s) = stack_addr_vals.get(&used) {
                candidate_slots.remove(&s);
            }
        }
    }

    (candidate_slots, stack_addr_vals)
}

fn resolve_subst(v: ValId, subst: &BTreeMap<ValId, ValId>) -> ValId {
    let mut cur = v;
    while let Some(&next) = subst.get(&cur) {
        if next == cur {
            break;
        }
        cur = next;
    }
    cur
}

fn rewrite_op_vals(op: &mut Op, subst: &BTreeMap<ValId, ValId>) {
    let r = |v: &mut ValId| *v = resolve_subst(*v, subst);
    match op {
        Op::Const(_) | Op::StackAddr(_) | Op::DataAddr(_) | Op::FuncAddr(_) | Op::Fence(_) => {}
        Op::BitNot(v) | Op::Convert { src: v, .. } => r(v),
        Op::IntBin { lhs, rhs, .. }
        | Op::IntBinOvf { lhs, rhs, .. }
        | Op::IntBinSat { lhs, rhs, .. }
        | Op::FloatBin { lhs, rhs, .. }
        | Op::Bit { lhs, rhs, .. }
        | Op::Cmp { lhs, rhs, .. } => {
            r(lhs);
            r(rhs);
        }
        Op::Fma { a, b, c } => {
            r(a);
            r(b);
            r(c);
        }
        Op::Select {
            cond,
            when_true,
            when_false,
        } => {
            r(cond);
            r(when_true);
            r(when_false);
        }
        Op::PtrAdd { base, offset } => {
            r(base);
            r(offset);
        }
        Op::Load { addr, .. } => r(addr),
        Op::Store { addr, val, .. } => {
            r(addr);
            r(val);
        }
        Op::MemCopy { dst, src, len } => {
            r(dst);
            r(src);
            r(len);
        }
        Op::MemZero { dst, len } => {
            r(dst);
            r(len);
        }
        Op::Call { args, .. } | Op::CallImport { args, .. } => {
            for a in args {
                r(a);
            }
        }
        Op::CallIndirect { callee, args, .. } => {
            r(callee);
            for a in args {
                r(a);
            }
        }
        Op::Atomic {
            addr,
            val,
            expected,
            ..
        } => {
            r(addr);
            if let Some(v) = val {
                r(v);
            }
            if let Some(v) = expected {
                r(v);
            }
        }
    }
}

fn rewrite_term_vals(term: &mut Term, subst: &BTreeMap<ValId, ValId>) {
    let r = |v: &mut ValId| *v = resolve_subst(*v, subst);
    match term {
        Term::Jump { args, .. } => {
            for a in args {
                r(a);
            }
        }
        Term::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            r(cond);
            for a in then_args {
                r(a);
            }
            for a in else_args {
                r(a);
            }
        }
        Term::Switch {
            val,
            cases,
            default_args,
            ..
        } => {
            r(val);
            for c in cases {
                for a in &mut c.args {
                    r(a);
                }
            }
            for a in default_args {
                r(a);
            }
        }
        Term::Return { vals } => {
            for v in vals {
                r(v);
            }
        }
        Term::Trap { .. } | Term::Unreachable => {}
    }
}

pub fn op_used_vals(op: &Op) -> Vec<ValId> {
    match op {
        Op::Const(_) | Op::StackAddr(_) | Op::DataAddr(_) | Op::FuncAddr(_) | Op::Fence(_) => {
            vec![]
        }
        Op::BitNot(v) | Op::Convert { src: v, .. } => vec![*v],
        Op::IntBin { lhs, rhs, .. }
        | Op::IntBinOvf { lhs, rhs, .. }
        | Op::IntBinSat { lhs, rhs, .. }
        | Op::FloatBin { lhs, rhs, .. }
        | Op::Bit { lhs, rhs, .. }
        | Op::Cmp { lhs, rhs, .. } => vec![*lhs, *rhs],
        Op::Fma { a, b, c } => vec![*a, *b, *c],
        Op::Select {
            cond,
            when_true,
            when_false,
        } => vec![*cond, *when_true, *when_false],
        Op::PtrAdd { base, offset } => vec![*base, *offset],
        Op::Load { addr, .. } => vec![*addr],
        Op::Store { addr, val, .. } => vec![*addr, *val],
        Op::MemCopy { dst, src, len } => vec![*dst, *src, *len],
        Op::MemZero { dst, len } => vec![*dst, *len],
        Op::Call { args, .. } | Op::CallImport { args, .. } => args.clone(),
        Op::CallIndirect { callee, args, .. } => {
            let mut v = Vec::with_capacity(args.len() + 1);
            v.push(*callee);
            v.extend_from_slice(args);
            v
        }
        Op::Atomic {
            addr,
            val,
            expected,
            ..
        } => {
            let mut v = vec![*addr];
            if let Some(x) = val {
                v.push(*x);
            }
            if let Some(x) = expected {
                v.push(*x);
            }
            v
        }
    }
}

pub fn term_used_vals(term: &Term) -> Vec<ValId> {
    match term {
        Term::Jump { args, .. } => args.clone(),
        Term::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            let mut v = Vec::with_capacity(1 + then_args.len() + else_args.len());
            v.push(*cond);
            v.extend_from_slice(then_args);
            v.extend_from_slice(else_args);
            v
        }
        Term::Switch {
            val,
            cases,
            default_args,
            ..
        } => {
            let mut v = vec![*val];
            for c in cases {
                v.extend_from_slice(&c.args);
            }
            v.extend_from_slice(default_args);
            v
        }
        Term::Return { vals } => vals.clone(),
        Term::Trap { .. } | Term::Unreachable => vec![],
    }
}

pub fn term_targets(term: &Term) -> Vec<BlockId> {
    match term {
        Term::Jump { target, .. } => vec![*target],
        Term::Branch {
            then_bb, else_bb, ..
        } => vec![*then_bb, *else_bb],
        Term::Switch {
            cases, default_bb, ..
        } => {
            let mut v: Vec<BlockId> = cases.iter().map(|c| c.target).collect();
            v.push(*default_bb);
            v
        }
        Term::Return { .. } | Term::Trap { .. } | Term::Unreachable => vec![],
    }
}
