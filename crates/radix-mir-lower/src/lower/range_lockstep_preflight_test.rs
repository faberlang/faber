//! Pipeline and control-flow checks for aligned range entry preflight.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use super::*;
use radix_semantic::PassConfig;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_target::Target;

fn body(case: &str) -> &str {
    case.split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0
}

fn reaches_without(function: &MirFunction, target: usize, excluded: usize) -> bool {
    let mut work = vec![0];
    let mut seen = vec![false; function.blocks.len()];
    while let Some(index) = work.pop() {
        if index == excluded || seen[index] {
            continue;
        }
        if index == target {
            return true;
        }
        seen[index] = true;
        work.extend(
            radix_mir::visit::terminator_successors(&function.blocks[index].terminator.kind)
                .into_iter()
                .map(|id| id.0 as usize),
        );
    }
    false
}

#[test]
fn lockstep_dynamic_preflight_dominates_body_and_preserves_entry() {
    let source =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-length.fab");
    with_lowered_case_mode_and_interner(body(source), "en", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner).expect("CLIF emits cardinality preflight");
        let function = validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function.blocks.iter().any(|block| {
                    block.statements.iter().any(|stmt| {
                        matches!(&stmt.kind,
                MirStatementKind::RuntimeCall { call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args, .. }, .. }
                if matches!(args.as_slice(), [MirOperand::Constant(MirConstant::String(s))]
                    if interner.resolve(*s) == "iteration sources must have equal length"))
                    })
                })
            })
            .expect("mismatch trap");
        let mismatches: Vec<_> = function
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, block)| {
                block.statements.iter().any(|stmt| {
                    matches!(&stmt.kind,
            MirStatementKind::RuntimeCall { call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args, .. }, .. }
            if matches!(args.as_slice(), [MirOperand::Constant(MirConstant::String(s))]
                if interner.resolve(*s) == "iteration sources must have equal length"))
                })
            })
            .map(|(index, _)| index)
            .collect();
        assert_eq!(mismatches.len(), 2, "three axes require two comparisons");
        let numerus = validated
            .validation()
            .types
            .as_table()
            .primitive(Primitive::Int);
        let binary = |op: MirBinOp| {
            function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .filter(|stmt| {
                    matches!(
                        &stmt.kind,
                        MirStatementKind::Assign {
                            value: MirValue { kind: MirValueKind::Binary { op: binary_op, .. }, ty, .. },
                            ..
                        } if *binary_op == op && ty.semantic_id() == numerus
                    )
                })
                .count()
        };
        // Each axis decomposes its exact count in signed halves: the parity
        // bit is split off before dividing, so three quotients and one
        // remainder per axis cover the full signed carrier without widening.
        assert_eq!(binary(MirBinOp::Div), 9, "each axis divides its count in halves");
        assert_eq!(binary(MirBinOp::Mod), 3, "each axis keeps a division remainder");
        let body = function.blocks.iter().position(|block| block.statements.iter().any(|stmt| matches!(&stmt.kind,
            MirStatementKind::RuntimeCall { call: MirRuntimeCall { intrinsic: MirIntrinsic::Diagnostic(_), args, .. }, .. }
            if args.iter().any(|arg| matches!(arg, MirOperand::Constant(MirConstant::String(s)) if interner.resolve(*s) == "unreachable"))))).unwrap_or_else(|| panic!("body print: {}", dump_program(validated.program())));
        assert!(reaches_without(function, body, usize::MAX), "body must be reachable");
        let entry_calls: Vec<_> = function
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(block, data)| {
                data.statements
                    .iter()
                    .filter_map(move |stmt| match &stmt.kind {
                        MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, args, .. } => {
                            Some((block, *source, args.as_slice()))
                        }
                        _ => None,
                    })
            })
            .collect();
        let definition = |name: &str| {
            validated
                .program()
                .functions
                .iter()
                .find(|f| {
                    f.name
                        .is_some_and(|symbol| interner.resolve(symbol) == name)
                })
                .and_then(|f| f.source)
                .expect("entry helper definition")
        };
        let bound = definition("bound");
        let stride = definition("stride");
        let expected = [
            (bound, 10),
            (bound, 0),
            (stride, 3),
            (bound, 3),
            (stride, 1),
            (bound, 0),
            (stride, 2),
        ];
        assert_eq!(entry_calls.len(), expected.len(), "all entry expressions are called once");
        for ((_, callee, args), (expected_callee, expected_arg)) in entry_calls.iter().zip(expected) {
            assert_eq!(*callee, expected_callee, "entry call order");
            assert!(matches!(args, [MirOperand::Constant(MirConstant::Int(value))] if *value == expected_arg));
        }
        for pair in entry_calls.windows(2) {
            if pair[0].0 != pair[1].0 {
                assert!(!reaches_without(function, pair[1].0, pair[0].0), "entry calls remain ordered");
            }
        }
        for mismatch in mismatches {
            let check = function
                .blocks
                .iter()
                .position(|block| {
                    matches!(block.terminator.kind,
                MirTerminatorKind::Branch { else_block, .. } if else_block.0 as usize == mismatch)
                })
                .expect("mismatch branch");
            assert!(
                !reaches_without(function, body, check),
                "each mismatch branch must dominate body"
            );
            assert!(matches!(
                function.blocks[mismatch].terminator.kind,
                MirTerminatorKind::Unreachable
            ));
            for (call, _, _) in &entry_calls {
                assert!(
                    !reaches_without(function, check, *call),
                    "entry calls must dominate each preflight"
                );
            }
        }
    });
}

#[test]
fn lockstep_dynamic_preflight_extreme_and_empty_cases_lower() {
    for source in [
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/dynamic-aligned-preflight.fab"),
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/aligned-range-early-exit.fab"),
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-empty.fab"),
        include_str!(
            "../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-empty-later.fab"
        ),
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-static-aligned-step.fab"),
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-carried-aligned-length.fab"),
        include_str!(
            "../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-full-carrier.fab"
        ),
    ] {
        with_lowered_case_mode_and_interner(body(source), "en", false, true, |validated, interner| {
            radix_mir_clif::emit_object(validated, interner).expect("CLIF emits extreme preflight");
        });
    }
}

/// A statically empty implied axis is rejected at check time rather than
/// silently walking the singleton axis it is aligned with.
#[test]
fn static_aligned_empty_mismatch_is_rejected_through_pipeline() {
    let source =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-static-aligned-empty.fab");
    let case_body = source.split_once("+++ faber\n").unwrap().1;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(case_body, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(
        analysis
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)),
        "{:?}",
        analysis.diagnostics
    );
}

#[test]
fn lockstep_list_pipeline_retains_length_preflight() {
    let source = include_str!(
        "../../../../corpus/behavior/lockstep/aligned-walks-bind-each-source-and-a-shared-coordinate/main.fab"
    );
    with_lowered_case_mode_and_interner(body(source), "la", false, true, |validated, interner| {
        let statements: Vec<_> = validated
            .program()
            .functions
            .iter()
            .flat_map(|function| function.blocks.iter().flat_map(|block| &block.statements))
            .collect();
        let lengths = statements
            .iter()
            .filter(|stmt| {
                matches!(
                    &stmt.kind,
                    MirStatementKind::RuntimeCall {
                        call: MirRuntimeCall { intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length), .. },
                        ..
                    }
                )
            })
            .count();
        let mismatches = statements.iter().filter(|stmt| matches!(&stmt.kind,
            MirStatementKind::RuntimeCall { call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args, .. }, .. }
            if matches!(args.as_slice(), [MirOperand::Constant(MirConstant::String(s))]
                if interner.resolve(*s) == "iteration sources must have equal length")
        )).count();
        assert!(lengths >= 5, "list axes still measure their lengths");
        assert_eq!(mismatches, 3, "two and three list axes retain their mismatch traps");
    });
}

#[test]
fn lockstep_carried_aligned_corpus_lowers_through_pipeline() {
    let source = include_str!("../../../../corpus/behavior/lockstep/dynamic-range-equal-lengths/main.fab");
    // The single-module lowering harness has no Norma import resolver.
    let source = body(source)
        .replace("import from \"norma:console\"\n\n", "")
        .replace("console.out ⇇ ", "print ")
        .replace("\\n\"(", "\"(");
    with_lowered_case_mode_and_interner(&source, "en", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner).expect("CLIF emits carried aligned ranges");
    });
}

#[test]
fn lockstep_dynamic_mismatch_latin_lowers_through_pipeline() {
    let source =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-la/invalid-dynamic-lockstep-length.fab");
    with_lowered_case_mode_and_interner(body(source), "la", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner).expect("CLIF emits Latin mismatch preflight");
    });
}

#[test]
fn carried_dynamic_mismatch_preflight_dominates_fold_body() {
    let source =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-carried-aligned-length.fab");
    with_lowered_case_mode_and_interner(body(source), "en", false, true, |validated, interner| {
        radix_mir_clif::emit_object(validated, interner).expect("CLIF emits carried preflight");
        let function = validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function.blocks.iter().any(|block| {
                    block.statements.iter().any(|stmt| {
                        matches!(&stmt.kind,
                MirStatementKind::RuntimeCall { call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args, .. }, .. }
                if matches!(args.as_slice(), [MirOperand::Constant(MirConstant::String(s))]
                    if interner.resolve(*s) == "iteration sources must have equal length"))
                    })
                })
            })
            .expect("carried mismatch trap");
        let trap = function
            .blocks
            .iter()
            .position(|block| {
                block.statements.iter().any(|stmt| {
                    matches!(&stmt.kind,
            MirStatementKind::RuntimeCall { call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args, .. }, .. }
            if matches!(args.as_slice(), [MirOperand::Constant(MirConstant::String(s))]
                if interner.resolve(*s) == "iteration sources must have equal length"))
                })
            })
            .unwrap();
        let check = function
            .blocks
            .iter()
            .position(|block| {
                matches!(block.terminator.kind,
            MirTerminatorKind::Branch { else_block, .. } if else_block.0 as usize == trap)
            })
            .expect("mismatch branch");
        let calls: Vec<_> = function
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(block, data)| {
                data.statements
                    .iter()
                    .filter_map(move |stmt| match &stmt.kind {
                        MirStatementKind::Call { args, .. } => Some((block, args.as_slice())),
                        _ => None,
                    })
            })
            .collect();
        assert_eq!(calls.len(), 2, "both bound expressions are evaluated once");
        for ((block, args), expected) in calls.iter().zip([9, 2]) {
            assert!(matches!(args, [MirOperand::Constant(MirConstant::Int(value))] if *value == expected));
            if *block != check {
                assert!(!reaches_without(function, check, *block), "bound must precede preflight");
            }
        }
        if calls[0].0 != calls[1].0 {
            assert!(!reaches_without(function, calls[1].0, calls[0].0), "bounds stay ordered");
        }
        let numerus = validated
            .validation()
            .types
            .as_table()
            .primitive(Primitive::Int);
        let fold = function.blocks.iter().position(|block| block.statements.iter().any(|stmt| {
            matches!(&stmt.kind, MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Div, .. }, ty, .. }, .. } if ty.semantic_id() != numerus)
        })).expect("fold body division");
        assert!(reaches_without(function, fold, usize::MAX));
        assert!(!reaches_without(function, fold, check), "preflight must dominate fold body");
        assert!(matches!(function.blocks[trap].terminator.kind, MirTerminatorKind::Unreachable));
    });
}
