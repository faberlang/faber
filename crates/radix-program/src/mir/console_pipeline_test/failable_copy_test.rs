use super::*;
use std::collections::HashMap;
fn corpus_body(case: &str) -> &str {
    let (_, rest) = case
        .split_once("+++ faber\n")
        .expect("reference case has a Faber source section");
    let end = rest.find("\n+++ ").unwrap_or(rest.len());
    &rest[..end]
}

/// One reference case lowered for the clif target: the MIR program plus a
/// function-ID → source-name map built while the lowering interner is alive.
pub(super) struct LoweredCase {
    pub(super) program: MirProgram,
    pub(super) names: HashMap<MirFunctionId, String>,
    /// Lowering-owned interner: resolves diagnostic template symbols on MIR.
    pub(super) interner: Interner,
}

/// Parse, analyze, and lower one reference case for the clif target.
fn lower_case(case: &str) -> LoweredCase {
    inspect_package(corpus_body(case), "en", |lowered| {
        let program = lowered.validated.program().clone();
        let names = program
            .functions
            .iter()
            .filter_map(|f| Some((f.id, lowered.interner.resolve(f.name?).to_owned())))
            .collect();
        LoweredCase {
            program,
            names,
            interner: lowered.interner.clone(),
        }
    })
}
/// Successors of one block, for reachability walks.
fn successors(block: &MirBlock) -> Vec<MirBlockId> {
    match &block.terminator.kind {
        MirTerminatorKind::Goto(target) => vec![*target],
        MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } => vec![*then_block, *else_block],
        MirTerminatorKind::Switch { cases, default, .. } => {
            let mut targets: Vec<MirBlockId> = cases.iter().map(|case| case.target).collect();
            targets.push(*default);
            targets
        }
        MirTerminatorKind::TryCall {
            ok_block,
            error_block,
            ..
        } => vec![*ok_block, *error_block],
        MirTerminatorKind::Return(_)
        | MirTerminatorKind::ReturnError(_)
        | MirTerminatorKind::Unreachable => Vec::new(),
    }
}

/// Blocks reachable from `start` (exclusive), walking terminators.
fn reachable_from(function: &MirFunction, start: MirBlockId) -> Vec<MirBlockId> {
    let mut seen: Vec<MirBlockId> = Vec::new();
    let mut queue = successors(block_of(function, start));
    while let Some(id) = queue.pop() {
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        queue.extend(successors(block_of(function, id)));
    }
    seen
}

fn block_of<'a>(function: &'a MirFunction, id: MirBlockId) -> &'a MirBlock {
    function
        .blocks
        .iter()
        .find(|block| block.id == id)
        .unwrap_or_else(|| panic!("missing block {id:?}"))
}

/// `start` plus every block reachable from it.
fn region(function: &MirFunction, start: MirBlockId) -> Vec<MirBlockId> {
    let mut blocks = vec![start];
    blocks.extend(reachable_from(function, start));
    blocks
}

/// One lowered function by its source name.
pub(super) fn function_named<'a>(case: &'a LoweredCase, name: &str) -> &'a MirFunction {
    case.program
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|_| case.names.get(&function.id).is_some_and(|n| n == name))
        })
        .unwrap_or_else(|| panic!("missing lowered function {name}"))
}

/// Whether a block holds a `TensorCopyInto` runtime call.
fn block_copies_into(block: &MirBlock) -> bool {
    block.statements.iter().any(|statement| {
        matches!(
            &statement.kind,
            MirStatementKind::RuntimeCall {
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCopyInto),
                    ..
                },
                ..
            }
        )
    })
}

/// The `TryCall` a failable copy source lowers through, with its continuations.
#[derive(Clone, Copy)]
struct FailableSplit {
    ok_block: MirBlockId,
    error_block: MirBlockId,
}

/// Find the one `TryCall` in `function` that calls `callee_name` directly.
fn try_call_to(case: &LoweredCase, function: &MirFunction, callee_name: &str) -> FailableSplit {
    let splits: Vec<FailableSplit> = function
        .blocks
        .iter()
        .filter_map(|block| match &block.terminator.kind {
            MirTerminatorKind::TryCall {
                callee,
                ok_block,
                error_block,
                ..
            } => {
                let named = match callee {
                    MirCallee::Function(id) => case.names.get(id).is_some_and(|n| n == callee_name),
                    MirCallee::Definition { source, .. } => {
                        function_named(case, callee_name).source == Some(*source)
                    }
                    _ => false,
                };
                named.then_some(FailableSplit {
                    ok_block: *ok_block,
                    error_block: *error_block,
                })
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        splits.len(),
        1,
        "expected exactly one direct TryCall of {callee_name}"
    );
    splits[0]
}

#[test]
fn failable_copy_success_sequences_call_before_copy() {
    let case = lower_case(include_str!(
        "../../../../../corpus/reference/operator/transfer/failable-copy-success.fab"
    ));
    let copy = function_named(&case, "copy");

    // `copy` calls the failable `source` through one direct TryCall.
    let split = try_call_to(&case, copy, "source");

    // The error continuation returns the error through the declared channel
    // and never reaches the copy.
    let error_region = region(copy, split.error_block);
    let error_blocks: Vec<&MirBlock> = copy
        .blocks
        .iter()
        .filter(|block| error_region.contains(&block.id))
        .collect();
    assert!(
        error_blocks.iter().all(|block| !block_copies_into(block)),
        "the error continuation must not copy into the target"
    );
    assert!(
        error_blocks
            .iter()
            .any(|block| matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_))),
        "the error continuation must leave through the declared channel"
    );

    // The success continuation alone reaches the copy.
    let ok_region = region(copy, split.ok_block);
    assert!(
        copy.blocks
            .iter()
            .filter(|block| ok_region.contains(&block.id))
            .any(|block| block_copies_into(block)),
        "the success continuation must reach the copy-into"
    );

    // `main` sequences the transitive call to `copy` the same way.
    let main = case
        .program
        .functions
        .iter()
        .find(|f| f.source.is_none())
        .expect("entry function");
    let main_split = try_call_to(&case, main, "copy");
    let main_error_region = region(main, main_split.error_block);
    assert!(
        main.blocks
            .iter()
            .filter(|block| main_error_region.contains(&block.id))
            .all(|block| !block_copies_into(block)),
        "a propagated error must not reach a copy"
    );
}

#[test]
fn failable_copy_failure_leaves_before_the_copy() {
    let case = lower_case(include_str!(
        "../../../../../corpus/reference/operator/transfer/failable-copy-failure.fab"
    ));
    let copy = function_named(&case, "copy");

    let split = try_call_to(&case, copy, "source");

    // The failing source leaves through the declared channel before the copy.
    let error_region = region(copy, split.error_block);
    let error_blocks: Vec<&MirBlock> = copy
        .blocks
        .iter()
        .filter(|block| error_region.contains(&block.id))
        .collect();
    assert!(
        error_blocks
            .iter()
            .any(|block| matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_))),
        "the failing source must return the error through the declared channel"
    );
    assert!(
        error_blocks.iter().all(|block| !block_copies_into(block)),
        "a failing source must not copy into the target"
    );

    // Only the success continuation reaches the copy.
    let ok_region = region(copy, split.ok_block);
    assert!(
        copy.blocks
            .iter()
            .filter(|block| ok_region.contains(&block.id))
            .any(block_copies_into),
        "the success continuation must reach the copy-into"
    );
}

#[test]
fn failable_copy_orders_sinks_around_the_call_and_copy() {
    for source in [
        include_str!("../../../../../corpus/reference/operator/transfer/failable-copy-success.fab"),
        include_str!("../../../../../corpus/reference/operator/transfer/failable-copy-failure.fab"),
    ] {
        let case = lower_case(source);
        let copy = function_named(&case, "copy");
        let split = try_call_to(&case, copy, "source");
        let call_block = copy
            .blocks
            .iter()
            .find(|block| {
                matches!(&block.terminator.kind, MirTerminatorKind::TryCall { ok_block, error_block, .. }
                if *ok_block == split.ok_block && *error_block == split.error_block)
            })
            .expect("source call block");
        let before = &copy.blocks[sink_block(&case.program, copy, &case.interner, "before")];
        let MirTerminatorKind::TryCall {
            ok_block,
            error_block,
            ..
        } = before.terminator.kind
        else {
            unreachable!()
        };
        assert!(region(copy, ok_block).contains(&call_block.id));
        assert!(!region(copy, error_block).contains(&call_block.id));
        let following = if source.contains("never") {
            "never"
        } else {
            "after"
        };
        let after = copy.blocks[sink_block(&case.program, copy, &case.interner, following)].id;
        let success = region(copy, split.ok_block);
        let copies: Vec<_> = copy
            .blocks
            .iter()
            .filter(|b| block_copies_into(b))
            .collect();
        assert_eq!(copies.len(), 1);
        let write = copies[0].id;
        assert!(success.contains(&write));
        // The sink is a terminator, hence follows every statement in its block.
        assert!(region(copy, write).contains(&after));
        let failure = region(copy, split.error_block);
        assert!(!failure.contains(&write) && !failure.contains(&after));
    }
}

#[test]
fn saturating_word_numeric_methods_lower_to_valid_carrier_mir() {
    for case in [
        include_str!(
            "../../../../../corpus/behavior/saturating-word-methods/signed-abs-sign-min-max/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/saturating-word-methods/u64-abs-sign-min-max/main.fab"
        ),
    ] {
        let lowered = lower_case(case);
        let mut ops = Vec::new();
        for function in &lowered.program.functions {
            for block in &function.blocks {
                for statement in &block.statements {
                    if let MirStatementKind::RuntimeCall {
                        call:
                            MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(op),
                                ..
                            },
                        ..
                    } = &statement.kind
                        && matches!(
                            op,
                            MirCollectionOp::Absolute
                                | MirCollectionOp::Signum
                                | MirCollectionOp::Minimum
                                | MirCollectionOp::Maximum
                        )
                    {
                        ops.push(*op);
                    }
                }
            }
        }
        assert_eq!(
            ops,
            [
                MirCollectionOp::Absolute,
                MirCollectionOp::Signum,
                MirCollectionOp::Minimum,
                MirCollectionOp::Maximum,
            ],
            "all four numeric methods lower"
        );
    }
}

/// `list<b8>.slice<size N>(off)` lowers to a `TryCall` whose helper calls the
/// failable `ByteView` operation with the receiver and offset operands.
#[test]
fn byte_view_statement_lowers_through_a_try_call_to_the_byte_view_op() {
    let case = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let list<b8> raw ← |00 01 02 03|\n    let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n    print view[1] ↦ u8\n}\n";
    let lowered = lower_case(case);
    let helper = lowered
        .program
        .functions
        .iter()
        .find(|function| {
            function.blocks.iter().any(|block| {
                block.statements.iter().any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall {
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(
                                    MirCollectionOp::ByteViewChecked
                                ),
                                ..
                            },
                            ..
                        }
                    )
                })
            })
        })
        .expect("a lowered helper calls the ByteView operation");
    assert!(
        lowered
            .program
            .functions
            .iter()
            .any(|function| function.blocks.iter().any(|block| {
                matches!(
                    &block.terminator.kind,
                    MirTerminatorKind::TryCall { callee: MirCallee::Function(id), .. } if *id == helper.id
                )
            })),
        "the ByteView helper is not reached through a TryCall edge"
    );
}
