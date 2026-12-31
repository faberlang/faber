//! Pure generator-materialization eligibility predicate shared between capability and lowering.

use handroll::FxHashSet;
use radix_hir::DefId;
use radix_mir_core::{
    MirBlockId, MirFunction, MirIntrinsic, MirProgram, MirStatementKind, MirTerminatorKind,
};

fn generator_successors(kind: &MirTerminatorKind) -> Option<Vec<MirBlockId>> {
    Some(match kind {
        MirTerminatorKind::Return(_) => Vec::new(),
        MirTerminatorKind::Goto(target) => vec![*target],
        MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } => vec![*then_block, *else_block],
        MirTerminatorKind::Switch { cases, default, .. } => cases
            .iter()
            .map(|case| case.target)
            .chain(std::iter::once(*default))
            .collect(),
        MirTerminatorKind::ReturnError(_)
        | MirTerminatorKind::TryCall { .. }
        | MirTerminatorKind::Unreachable => return None,
    })
}

fn generator_path_is_acyclic(
    function: &MirFunction,
    id: MirBlockId,
    active: &mut FxHashSet<MirBlockId>,
    done: &mut FxHashSet<MirBlockId>,
) -> bool {
    if done.contains(&id) {
        return true;
    }
    if !active.insert(id) {
        return false;
    }
    let Some(block) = function.block_by_id(id) else {
        return false;
    };
    let Some(next) = generator_successors(&block.terminator.kind) else {
        return false;
    };
    if !next
        .into_iter()
        .all(|target| generator_path_is_acyclic(function, target, active, done))
    {
        return false;
    }
    active.remove(&id);
    done.insert(id);
    true
}

/// Eager collection is safe only for a non-failing, effect-free producer whose control-flow
/// graph is acyclic. The collector ABI drains the generator before the consumer runs, so a
/// possible cycle or producer effect would change laziness, termination, or interleaving.
#[must_use]
pub fn generator_can_be_materialized(function: &MirFunction) -> bool {
    if !function.is_generator || function.is_async || function.error_ty.is_some() {
        return false;
    }
    for block in &function.blocks {
        for statement in &block.statements {
            match &statement.kind {
                MirStatementKind::Call { .. } => return false,
                MirStatementKind::RuntimeCall { destination, call }
                    if !matches!(call.intrinsic, MirIntrinsic::Suspend)
                        || destination
                            .as_ref()
                            .is_some_and(|place| !place.projections.is_empty()) =>
                {
                    return false;
                }
                MirStatementKind::Assign { place, .. }
                | MirStatementKind::Construct {
                    destination: place, ..
                } if !place.projections.is_empty() => return false,
                _ => {}
            }
        }
    }
    let mut active = FxHashSet::default();
    let mut done = FxHashSet::default();
    function
        .blocks
        .iter()
        .all(|block| generator_path_is_acyclic(function, block.id, &mut active, &mut done))
}

/// A source identity is materializable only when it resolves to one safe generator body.
#[must_use]
pub fn finite_pure_generator_source(program: &MirProgram, source: DefId) -> bool {
    let mut matches = program
        .functions
        .iter()
        .filter(|function| function.source == Some(source));
    let Some(function) = matches.next() else {
        return false;
    };
    matches.next().is_none() && generator_can_be_materialized(function)
}

#[cfg(test)]
#[path = "generator_materialization_test.rs"]
mod tests;
