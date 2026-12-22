//! AArch64 register-pool wrapper around `isa_core::regalloc`.

use crate::enc::Reg;
use isa_core::regalloc::RegAllocConfig;
pub use isa_core::regalloc::{
    AllocPlan, SlotLoc, ValLoc, op_used_vals, optimize_function_lir, term_targets,
};
use radix_lir::{BlockId, Function, Op, Ty, ValId};
use std::collections::BTreeSet;

/// Compute an optimized AArch64 [`AllocPlan`] using `x19..=x28` (and leaf caller-saved `x1..=x8`).
pub fn allocate_aarch64(
    func: &Function,
    block_order: &[BlockId],
    elided_vals: BTreeSet<ValId>,
) -> AllocPlan {
    let mut has_call = false;
    for block in &func.blocks {
        for inst in &block.insts {
            if matches!(
                inst.op,
                Op::Call { .. } | Op::CallImport { .. } | Op::CallIndirect { .. }
            ) {
                has_call = true;
            }
        }
    }

    let num_gpr_params = func
        .sig
        .params
        .iter()
        .filter(|ty| !matches!(ty, Ty::F32 | Ty::F64 | Ty::V128(_)))
        .count();

    let mut reg_pool: Vec<Reg> = Vec::new();
    if !has_call {
        for r in (num_gpr_params.min(8) as Reg..=8).rev() {
            if r != 0 {
                reg_pool.push(r);
            }
        }
    }
    let mut callee_saved = BTreeSet::new();
    for r in 19u8..=28 {
        reg_pool.push(r);
        callee_saved.insert(r);
    }

    let config = RegAllocConfig {
        reg_pool,
        callee_saved,
        min_ssa_regs: 4,
        elided_vals,
        alias_promoted_loads: true,
    };
    AllocPlan::optimized_with_config(func, block_order, &config)
}
