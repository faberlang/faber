//! Target-free post-lowering CFG cleanup for LIR functions.
//!
//! 1. Threads empty, parameterless jump-only trampoline blocks (excluding the
//!    entry block `bb0`) transitively across `Jump`, `Branch`, and `Switch`
//!    terminators, with cycle detection so empty loops terminate safely.
//! 2. Prunes basic blocks unreachable from `bb0`, preserving relative order.

use radix_lir::{BlockId, Function, Term};
use std::collections::{HashMap, HashSet};

/// Fold empty jump-only trampoline blocks and prune blocks unreachable from `bb0`.
pub(crate) fn cleanup_function(func: &mut Function) {
    thread_trampolines(func);
    prune_unreachable_blocks(func);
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

#[cfg(test)]
#[path = "cleanup_test.rs"]
mod tests;
