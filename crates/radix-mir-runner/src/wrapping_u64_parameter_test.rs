//! Regression tests for modular-u64 parameter and call-frame behavior.

use crate::*;

#[test]
fn mutable_wrapping_u64_parameter_keeps_its_policy_across_calls() {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::{
        MirLocal, MirParam, MirParamMode, MirStatement, MirStatementKind, MirTerminator, MirValue,
        MirValueKind,
    };
    use radix_types::{NumericWidth, Type, TypeTable};

    let mut types = TypeTable::new();
    let wrapping = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U64)));
    let plain_u64 = MirType::semantic(types.intern(Type::SizedNumeric(
        radix_types::Primitive::Numerus,
        NumericWidth::U64,
    )));
    let vacuum = MirType::semantic(types.primitive(radix_types::Primitive::Vacuum));
    let span = Span::default();
    let program = MirProgram {
        functions: vec![
            MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: wrapping,
                    mutable: true,
                    span,
                }],
                temps: vec![],
                blocks: vec![],
                return_ty: vacuum,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            },
            MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: None,
                params: vec![
                    MirParam {
                        local: MirLocalId(1),
                        name: None,
                        ty: wrapping,
                        mode: MirParamMode::MutRef,
                        span,
                    },
                    MirParam {
                        local: MirLocalId(2),
                        name: None,
                        ty: wrapping,
                        mode: MirParamMode::Owned,
                        span,
                    },
                ],
                // Keep these parameter slots parameter-only: their declared parameter types must
                // still drive modular operand facts when the call frame is active.
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                },
                                ty: plain_u64,
                                span,
                            },
                        },
                        span,
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span,
                    },
                    span,
                }],
                return_ty: vacuum,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            },
        ],
    };
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner
        .frames
        .last_mut()
        .expect("caller frame")
        .seed_local(MirLocalId(0), Value::UInt(u64::MAX - 15));

    for expected in [16, 48] {
        runner
            .invoke_call(
                &MirCallee::Function(MirFunctionId(1)),
                &[
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::UInt(32)),
                ],
                span,
            )
            .expect("mut wrapping parameter call");
        assert_eq!(
            runner
                .read_local(MirLocalId(0), span)
                .expect("caller state"),
            Value::UInt(expected)
        );
    }
}
