use super::*;
#[test]
fn tensor_first_finalizes_optional_for_empty_and_matrix_sources() {
    for case in [
        include_str!(
            "../../../../../corpus/behavior/first-reduction/first-zero-extent-tensor-yields-none/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/first-reduction/first-over-a-matrix-selects-in-row-major-order/main.fab"
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("+++ text stdout")
            .unwrap()
            .0;
        super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
            source,
            "la",
            false,
            false,
            |validated, _| {
                let blocks = || {
                    validated
                        .program()
                        .functions
                        .iter()
                        .flat_map(|function| &function.blocks)
                };
                assert!(blocks().any(|block| matches!(
                    block.terminator.kind,
                    MirTerminatorKind::Branch { .. }
                )));
                assert!(
                    blocks()
                        .flat_map(|block| &block.statements)
                        .any(|statement| matches!(
                            &statement.kind,
                            MirStatementKind::Assign {
                                value: radix_mir::MirValue {
                                    kind: MirValueKind::Option(MirOptionOp::Some(_)),
                                    ..
                                },
                                ..
                            }
                        )),
                    "first must wrap a nonempty result"
                );
                assert!(
                    blocks()
                        .flat_map(|block| &block.statements)
                        .any(|statement| matches!(
                            &statement.kind,
                            MirStatementKind::Assign {
                                value: radix_mir::MirValue {
                                    kind: MirValueKind::Operand(MirOperand::Constant(
                                        MirConstant::Nil
                                    )),
                                    ..
                                },
                                ..
                            }
                        )),
                    "first must produce nil for an empty result"
                );
            },
        );
    }
}
