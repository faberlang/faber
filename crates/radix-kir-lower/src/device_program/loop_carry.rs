//! Control-flow evidence for distinguishing host-loop carries from within-step dependencies.
//!
//! A device program lists kernels once, but a host loop can read a buffer before a later kernel
//! updates it for the next iteration. Treating that update as the earlier read's within-step
//! producer creates a false cycle. This module supplies ordering facts; `host_wiring.rs` aggregates
//! them and the constructor decides which buffer edges to omit.
//!
//! Input is one host `MirFunction` and direct kernel call sites addressed by block-vector index
//! and statement position. Function block IDs are resolved separately through a map; the first
//! block is the entry. Entry-reachable sites produce two existential relations: `before` uses
//! reverse postorder plus statement position, while `reaches` uses actual CFG reachability after
//! a site, including back edges. Reverse postorder alone can order mutually exclusive branches,
//! so it is not a dominance or must-execute guarantee. These are structural paths, not a proof
//! that branch conditions permit a path at runtime.
//!
//! Distinct kernel IDs can be classified as loop-carried by the caller when a reachable-after
//! witness exists but no `before` witness exists. Pair sets merge evidence from all occurrences of
//! each kernel, losing call-site and iteration identity; they do not select a producer generation.
//! Empty functions/sites yield empty facts when site indices are valid. Malformed CFG targets are
//! ignored, not diagnosed; sites must index the supplied function. Analysis changes no MIR and
//! performs no I/O. It returns deterministic ordered sets, not buffers or submitted work.
//! See `host_wiring.rs` for cross-caller aggregation and `constructor.rs` for edge filtering.

use std::collections::{BTreeMap, BTreeSet};

use radix_mir::{MirBlockId, MirFunction, MirFunctionId, MirTerminatorKind};

/// One recognized direct kernel call in a single host function.
///
/// Positions refer to vectors in that function, not numeric MIR block IDs. The collector supplies
/// only statement calls; terminator calls are handled as opaque references elsewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CallSite {
    /// Selected kernel function ID; repeated calls share this ID.
    pub(super) kernel: MirFunctionId,
    /// Index into the host function's `blocks` vector; must be in range.
    pub(super) block: usize,
    /// Index into that block's statements, used to distinguish calls in one block. The collector
    /// supplies an in-range position; this analysis only compares it and does not dereference it.
    pub(super) statement: usize,
}

/// Existential kernel-pair relations from entry-reachable call sites in one host function.
///
/// Equal kernel IDs are excluded. Both sets can contain opposing pairs when different call sites
/// provide evidence in both directions; neither relation is a total execution order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct CallOrder {
    /// `(a, b)`: some site of `a` precedes some site of `b` by reverse-postorder rank and
    /// statement position. May include unrelated branches; not sufficient alone for scheduling.
    pub(super) before: BTreeSet<(MirFunctionId, MirFunctionId)>,
    /// `(a, b)`: a structural path permits some call site of `b` after some call site of `a`,
    /// either later in the same block or across one or more CFG edges, including back edges.
    /// This need not use the sites that supplied the corresponding `before` pair.
    pub(super) reaches: BTreeSet<(MirFunctionId, MirFunctionId)>,
}

/// Enumerate structural successors in terminator order, retaining both arms of failable calls.
/// Return-like terminators, including the represented `ReturnThread`, contribute no CFG edge;
/// legality of the terminator itself belongs to MIR validation.
fn successors(kind: &MirTerminatorKind) -> Vec<MirBlockId> {
    match kind {
        MirTerminatorKind::Goto(target) => vec![*target],
        MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } => vec![*then_block, *else_block],
        MirTerminatorKind::TryCall {
            ok_block,
            error_block,
            ..
        } => vec![*ok_block, *error_block],
        MirTerminatorKind::Switch { cases, default, .. } => cases
            .iter()
            .map(|case| case.target)
            .chain(std::iter::once(*default))
            .collect(),
        MirTerminatorKind::Return(_)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::ReturnError(_)
        | MirTerminatorKind::Unreachable => Vec::new(),
    }
}

/// Derive ordering evidence for distinct kernels among `sites` in `function`.
///
/// Blocks must have unique IDs and sites must address this function's block/statement vectors.
/// The first vector element is the entry even if its block ID is not zero. Unknown successor IDs
/// are silently dropped rather than reported; MIR validation belongs upstream. Entry-unreachable
/// sites are ignored. Same-block later statements count as reachable without an edge; earlier
/// statements need a CFG cycle back to that block.
///
/// For example, two different kernels in one self-looping block have a `before` pair in statement
/// order and `reaches` pairs in both directions. Only the reverse pair has reachability without
/// RPO-before evidence, which lets the caller recognize the update feeding the next iteration.
/// No branch-condition or iteration-count analysis is performed.
///
/// Reachability is computed once per block before comparing site pairs, so this trades storage
/// for avoiding a graph traversal per pair. Reachability storage can grow quadratically with the
/// block count; the final comparison visits every ordered site pair. It does not mutate the
/// function or validate arity.
///
/// # Panics
///
/// Panics when a site has an out-of-range block index and is compared with a different kernel.
/// Statement positions are compared numerically, not bounds-checked.
pub(super) fn call_order(function: &MirFunction, sites: &[CallSite]) -> CallOrder {
    // Resolve IDs before traversing: sparse/reordered block IDs are not indices into `blocks`.
    // Dropping unknown targets here is tolerance for malformed input, not a validation success.
    let index_of: BTreeMap<MirBlockId, usize> = function
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.id, index))
        .collect();
    let edges: Vec<Vec<usize>> = function
        .blocks
        .iter()
        .map(|block| {
            successors(&block.terminator.kind)
                .into_iter()
                .filter_map(|target| index_of.get(&target).copied())
                .collect()
        })
        .collect();

    // An explicit DFS stack avoids recursion proportional to CFG depth. Keeping the next-edge
    // cursor makes postorder deterministic in the terminator's successor order, even with cycles.
    let mut rank: Vec<Option<usize>> = vec![None; edges.len()];
    let mut post: Vec<usize> = Vec::new();
    if !edges.is_empty() {
        let mut seen = vec![false; edges.len()];
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        seen[0] = true;
        while let Some((block, next)) = stack.pop() {
            if let Some(&target) = edges[block].get(next) {
                stack.push((block, next + 1));
                if !seen[target] {
                    seen[target] = true;
                    stack.push((target, 0));
                }
            } else {
                post.push(block);
            }
        }
    }
    for (position, block) in post.iter().rev().enumerate() {
        rank[*block] = Some(position);
    }

    // Require at least one edge: a block reaches itself here only through a cycle. Otherwise
    // an earlier call in the same block would incorrectly count as executing after a later one.
    let mut after: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); edges.len()];
    for (start, reached) in after.iter_mut().enumerate() {
        let mut frontier: Vec<usize> = edges[start].clone();
        while let Some(block) = frontier.pop() {
            if reached.insert(block) {
                frontier.extend(edges[block].iter().copied());
            }
        }
    }

    let mut order = CallOrder::default();
    for first in sites {
        for second in sites {
            // Relations describe inter-kernel scheduling, so repeated occurrences of one kernel
            // do not create a self-edge even if their statement positions differ.
            if first.kernel == second.kernel {
                continue;
            }
            let (Some(first_rank), Some(second_rank)) = (rank[first.block], rank[second.block])
            else {
                continue;
            };
            let pair = (first.kernel, second.kernel);
            // Keep RPO ordering separate from reachability: branch siblings can have different
            // ranks even though neither site can execute after the other.
            if (first_rank, first.statement) < (second_rank, second.statement) {
                order.before.insert(pair);
            }
            let same_block_later =
                first.block == second.block && second.statement > first.statement;
            if same_block_later || after[first.block].contains(&second.block) {
                order.reaches.insert(pair);
            }
        }
    }
    order
}
