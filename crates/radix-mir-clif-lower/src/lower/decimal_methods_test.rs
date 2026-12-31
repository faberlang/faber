//! Companion tests for scalar decimal method lowering in CLIF.

use super::super::{ProgramInput, lower_program};
use crate::StructMeta;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId,
    MirValueKind,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn decimal_sqrt_lowers_to_dec_sqrt_runtime_call() {
    let mut types = TypeTable::new();
    let d64 = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::D64));
    let bare_decimal = MirType::semantic(types.primitive(Primitive::Decimal));
    let interner = Interner::new();
    let structs = StructMeta::default();

    for decimal in [d64, bare_decimal] {
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty: decimal,
                        mutable: false,
                        span: Span::default(),
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
                        ty: decimal,
                        mutable: false,
                        span: Span::default(),
                    },
                ],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(0)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Operand(MirOperand::Constant(
                                        MirConstant::Int(200_000_000),
                                    )),
                                    ty: decimal,
                                    span: Span::default(),
                                },
                            },
                            span: Span::default(),
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(1))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Collection(
                                        MirCollectionOp::ScalarMath(
                                            radix_types::MirMathFunction::Sqrt,
                                        ),
                                    ),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                    return_ty: decimal,
                                },
                            },
                            span: Span::default(),
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: decimal,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let bytes = lower_program(&input).expect("decimal sqrt lowers to CLIF");
        let symbol = crate::abi::DEC_SQRT.name;
        assert!(
            bytes
                .windows(symbol.len())
                .any(|window| window == symbol.as_bytes()),
            "emitted object must reference {symbol}"
        );
    }
}
