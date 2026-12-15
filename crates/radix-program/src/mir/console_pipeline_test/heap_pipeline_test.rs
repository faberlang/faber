#![cfg(feature = "private-tests")]
//! Priority operations and bounded pushes through analyzed source and MIR validation.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use super::*;

fn case(text: &str) -> &str {
    text.split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
}

fn calls(block: &MirBlock) -> impl Iterator<Item = MirCollectionOp> + '_ {
    block.statements.iter().filter_map(|stmt| match &stmt.kind {
        MirStatementKind::RuntimeCall { call, .. } => match call.intrinsic {
            MirIntrinsic::Collection(op) => Some(op),
            _ => None,
        },
        _ => None,
    })
}

#[test]
fn heap_construction_and_all_priority_operations_lower() {
    let text = include_str!("../../../../../corpus/behavior/heap/priority/main.fab");
    with_lowered_case_mode_and_interner(case(text), "en", false, false, |mir, _| {
        let blocks = || mir.program().functions.iter().flat_map(|f| &f.blocks);
        let types = &mir.validation().types;
        let empties: Vec<_> = blocks()
            .flat_map(|block| &block.statements)
            .filter_map(|stmt| {
                let MirStatementKind::Construct { aggregate, .. } = &stmt.kind else {
                    return None;
                };
                let Type::Heap { direction, capacity, .. } = types.get(aggregate.ty.semantic_id()) else {
                    return None;
                };
                assert!(matches!(&aggregate.fields, MirAggregateFields::Ordered(fields) if fields.is_empty()));
                Some((*direction, capacity.map(|index| types.get_index(index).clone())))
            })
            .collect();
        assert!(
            empties.contains(&(radix_types::HeapDirection::Ascending, None)),
            "{empties:?}"
        );
        assert!(
            empties.contains(&(
                radix_types::HeapDirection::Descending,
                Some(radix_types::IndexExpr::Literal(3))
            )),
            "{empties:?}"
        );
        let ops: Vec<_> = blocks().flat_map(calls).collect();
        for op in [
            MirCollectionOp::HeapPush,
            MirCollectionOp::HeapPop,
            MirCollectionOp::HeapPeek,
            MirCollectionOp::Length,
            MirCollectionOp::IsEmpty,
        ] {
            assert!(ops.contains(&op), "missing {op:?}: {ops:?}");
        }
    });
}

#[test]
fn heap_overflow_edges_guard_both_push_forms() {
    let text = include_str!("../../../../../corpus/behavior/heap/overflow/main.fab");
    with_lowered_case_mode_and_interner(case(text), "en", false, false, |mir, interner| {
        for name in ["method", "operator"] {
            let functions = &mir.program().functions;
            let callers: Vec<_> = functions
                .iter()
                .filter(|function| {
                    function
                        .name
                        .is_some_and(|symbol| interner.resolve(symbol) == name)
                })
                .collect();
            assert!(!callers.is_empty(), "missing {name}");
            for function in callers {
                let guarded = function
                    .blocks
                    .iter()
                    .find_map(|block| match block.terminator.kind {
                        MirTerminatorKind::TryCall {
                            callee: MirCallee::Function(id),
                            ..
                        } => functions.iter().find(|f| f.id == id),
                        _ => None,
                    })
                    .expect("bounded push must be failable");
                let entry = guarded
                    .blocks
                    .iter()
                    .find(|block| calls(block).any(|op| op == MirCollectionOp::HeapIsFull))
                    .unwrap();
                let MirTerminatorKind::Branch {
                    then_block,
                    else_block,
                    ..
                } = entry.terminator.kind
                else {
                    panic!("capacity branch")
                };
                assert!(!calls(entry).any(|op| op == MirCollectionOp::HeapPush));
                let failure = guarded
                    .blocks
                    .iter()
                    .find(|block| block.id == then_block)
                    .unwrap();
                assert!(!calls(failure).any(|op| op == MirCollectionOp::HeapPush));
                assert!(matches!(
                    failure.terminator.kind,
                    MirTerminatorKind::ReturnError(_)
                ));
                let success = guarded
                    .blocks
                    .iter()
                    .find(|block| block.id == else_block)
                    .unwrap();
                assert!(calls(success).any(|op| op == MirCollectionOp::HeapPush));
            }
        }
    });
}
