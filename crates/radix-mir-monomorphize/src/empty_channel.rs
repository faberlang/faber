//! Replace an erased generic call's error ABI only after its concrete callee
//! and the specialized error slot both prove that the alternate is empty.

use handroll::{FxHashMap, FxHashSet};
use radix_mir::{
    MirBlockId, MirCallee, MirFunction, MirPlaceBase, MirStatement, MirStatementKind,
    MirTerminatorKind, visit::block_successors,
};
use radix_types::{Primitive, TypeTable};

pub fn canonicalize_specialized_errors(types: &TypeTable, functions: &mut [MirFunction]) {
    let never = types.primitive(Primitive::Never);
    let mut infallible = FxHashSet::default();
    for function in &mut *functions {
        if function
            .error_ty
            .is_some_and(|ty| types.equals(ty.semantic_id(), never))
        {
            function.error_ty = None;
            for block in &mut function.blocks {
                if matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_)) {
                    block.terminator.kind = MirTerminatorKind::Unreachable;
                }
            }
        }
        if function.error_ty.is_none() {
            infallible.insert(function.id);
        }
    }

    for function in functions {
        let mut removed_edge = false;
        for block in &mut function.blocks {
            let MirTerminatorKind::TryCall {
                callee: MirCallee::Function(id),
                error_place,
                args,
                destination,
                ok_block,
                ..
            } = &mut block.terminator.kind
            else {
                continue;
            };
            if !infallible.contains(id) || !error_place.projections.is_empty() {
                continue;
            }
            let ty = match error_place.base {
                MirPlaceBase::Temp(id) => function
                    .temps
                    .iter()
                    .find(|temp| temp.id == id)
                    .map(|temp| temp.ty),
                MirPlaceBase::Local(id) => function
                    .locals
                    .iter()
                    .find(|local| local.id == id)
                    .map(|local| local.ty),
            };
            if !ty.is_some_and(|ty| types.equals(ty.semantic_id(), never)) {
                continue;
            }
            block.statements.push(MirStatement {
                span: block.terminator.span,
                kind: MirStatementKind::Call {
                    destination: destination.take(),
                    callee: MirCallee::Function(*id),
                    args: std::mem::take(args),
                },
            });
            block.terminator.kind = MirTerminatorKind::Goto(*ok_block);
            removed_edge = true;
        }
        if removed_edge {
            // Captured defaults and propagated return-error chains may have
            // become disconnected. Keep independently reached handlers and
            // conversion continuations, not just the immediate success block.
            let successors: FxHashMap<_, _> = function
                .blocks
                .iter()
                .map(|block| {
                    let mut successors = block_successors(block);
                    successors.extend(block.statements.iter().filter_map(
                        |stmt| match &stmt.kind {
                            MirStatementKind::RuntimeCall { call, .. } => match call.intrinsic {
                                radix_mir::MirIntrinsic::DeviceBlock(
                                    radix_mir::MirDeviceBlockOp::Enter { handler, .. },
                                ) => Some(handler),
                                _ => None,
                            },
                            _ => None,
                        },
                    ));
                    (block.id, successors)
                })
                .collect();
            let mut work = vec![MirBlockId(0)];
            let mut reachable = FxHashSet::default();
            while let Some(block) = work.pop() {
                if reachable.insert(block)
                    && let Some(targets) = successors.get(&block)
                {
                    work.extend(targets);
                }
            }
            function
                .blocks
                .retain(|block| reachable.contains(&block.id));
        }
    }
}
