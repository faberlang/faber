//! Regression tests for the prepared MIR fast plan. Every fixture runs a whole
//! function through `run_until_depth`, so decoded plans are dispatched by the
//! main statement loop rather than invoking a statement helper directly.

use super::*;
use crate::value::TensorValue;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirIntrinsic, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirSwitchCase, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind,
};
use radix_types::{FloatPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn temp(id: u32, ty: TypeId) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty: MirType::semantic(ty),
        span: Span::default(),
    }
}

fn block(id: u32, statements: Vec<MirStatement>, terminator: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator {
            kind: terminator,
            span: Span::default(),
        },
        span: Span::default(),
    }
}

fn function(temps: Vec<MirTemp>, blocks: Vec<MirBlock>, return_ty: TypeId) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps,
        blocks,
        return_ty: MirType::semantic(return_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn operand_value(id: u32, kind: MirValueKind, ty: TypeId) -> MirValue {
    MirValue {
        id: MirValueId(id),
        kind,
        ty: MirType::semantic(ty),
        span: Span::default(),
    }
}

fn assign_temp(id: u32, value_id: u32, kind: MirValueKind, ty: TypeId) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: operand_value(value_id, kind, ty),
        },
        span: Span::default(),
    }
}

fn run_fixture<R>(
    types: &TypeTable,
    program: &MirProgram,
    seed: impl FnOnce(&mut Frame),
    inspect: impl FnOnce(&mut Runner<'_, crate::host::BufferHost>) -> R,
) -> R {
    let context = MirValidationContext::new(types);
    let interner = Interner::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = Runner::new(program, &context, types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    seed(runner.frames.last_mut().expect("entry frame"));
    runner.run_until_depth(0);
    inspect(&mut runner)
}

#[test]
fn float_move_records_declared_width_and_decimal_carrier_before_value_reads() {
    for (source_type, source, expected) in [
        (
            Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32),
            MirConstant::Float(0.1),
            Value::Float(f64::from(0.1_f64 as f32)),
        ),
        (
            Type::SizedNumeric(Primitive::Numerus, NumericWidth::D64),
            MirConstant::Float(1.25),
            Value::Int(125_000_000),
        ),
    ] {
        let mut types = TypeTable::new();
        let source_ty = types.intern(source_type);
        let f64_ty = types.intern(Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64));
        let vacuum = types.primitive(Primitive::Vacuum);
        let program = MirProgram {
            functions: vec![function(
                vec![temp(0, source_ty), temp(1, f64_ty)],
                vec![block(
                    0,
                    vec![
                        assign_temp(
                            0,
                            7,
                            MirValueKind::Operand(MirOperand::Constant(source)),
                            source_ty,
                        ),
                        assign_temp(
                            1,
                            8,
                            MirValueKind::Operand(MirOperand::Value(MirValueId(7))),
                            f64_ty,
                        ),
                    ],
                    MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                )],
                vacuum,
            )],
        };
        run_fixture(
            &types,
            &program,
            |_| {},
            |runner| {
                assert!(
                    runner.errors.is_empty(),
                    "unexpected errors: {:?}",
                    runner.errors
                );
                assert_eq!(runner.return_value, Some(expected));
            },
        );
    }
}

#[test]
fn runtime_conversion_to_trapping_f64_checks_non_finite_values_in_the_statement_loop() {
    let mut types = TypeTable::new();
    let f64_ty = types.intern(Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64));
    let trapping_f64 = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F64));
    let numerus = types.primitive(Primitive::Numerus);
    let vacuum = types.primitive(Primitive::Vacuum);
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Convert(MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: MirType::semantic(f64_ty),
            target_ty: MirType::semantic(trapping_f64),
            params: vec![],
            recovery: None,
            recovery_block: None,
            struct_defaults: vec![],
        }),
        args: vec![MirOperand::Temp(MirTempId(0))],
        return_ty: MirType::semantic(trapping_f64),
    };
    let program = MirProgram {
        functions: vec![function(
            vec![temp(0, f64_ty), temp(1, trapping_f64), temp(2, numerus)],
            vec![block(
                0,
                vec![
                    // This decoded assignment activates the block plan. The conversion
                    // following it must remain on the generic statement path.
                    assign_temp(
                        2,
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                        numerus,
                    ),
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::temp(MirTempId(1))),
                            call,
                        },
                        span: Span::default(),
                    },
                ],
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
            )],
            vacuum,
        )],
    };
    run_fixture(
        &types,
        &program,
        |frame| frame.temps[0] = Some(Value::Float(f64::INFINITY)),
        |runner| {
            let [error] = runner.errors.as_slice() else {
                panic!(
                    "expected one trapping conversion error, got {:?}",
                    runner.errors
                );
            };
            assert_eq!(error.issue, "runner_numerus_overflow");
        },
    );
}

#[test]
fn fused_tensor_reads_validate_optional_index_cells_like_generic_tensor_get() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let lista = types.array(numerus);
    let optional = types.option(numerus);
    let tensor_shape = types.unspecified_shape();
    let tensor = types.tensor_with_shape(numerus, tensor_shape);
    let vacuum = types.primitive(Primitive::Vacuum);
    let construct = MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(1)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: MirType::semantic(lista),
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                    MirOperand::Constant(MirConstant::Int(-1)),
                )]),
            },
        },
        span: Span::default(),
    };
    let get = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGet),
        args: vec![
            MirOperand::Temp(MirTempId(0)),
            MirOperand::Temp(MirTempId(1)),
        ],
        return_ty: MirType::semantic(optional),
    };
    let program = MirProgram {
        functions: vec![function(
            vec![temp(0, tensor), temp(1, lista), temp(2, optional)],
            vec![block(
                0,
                vec![
                    construct,
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::temp(MirTempId(2))),
                            call: get,
                        },
                        span: Span::default(),
                    },
                ],
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
            )],
            vacuum,
        )],
    };
    run_fixture(
        &types,
        &program,
        |frame| {
            frame.temps[0] = Some(Value::Tensor(Rc::new(RefCell::new(
                TensorValue::contiguous(vec![Value::Int(9)], vec![1]),
            ))));
        },
        |runner| {
            let [error] = runner.errors.as_slice() else {
                panic!("expected invalid tensor index, got {:?}", runner.errors);
            };
            assert_eq!(error.issue, "runner_tensor_accipe_invalid_index");
        },
    );
}

#[test]
fn fused_index_list_write_is_retained_when_the_loop_reads_its_previous_value() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let lista = types.array(numerus);
    let tensor_shape = types.unspecified_shape();
    let tensor_ty = types.tensor_with_shape(numerus, tensor_shape);
    let int_value = |value| MirOperand::Constant(MirConstant::Int(value));
    let construct_list = |destination, item| MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(destination)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: MirType::semantic(lista),
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(item)]),
            },
        },
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![function(
            vec![
                temp(0, lista),
                temp(1, lista),
                temp(2, numerus),
                temp(3, numerus),
                temp(4, tensor_ty),
            ],
            vec![
                block(
                    0,
                    vec![
                        construct_list(0, int_value(0)),
                        assign_temp(2, 1, MirValueKind::Operand(int_value(0)), numerus),
                    ],
                    MirTerminatorKind::Goto(MirBlockId(1)),
                ),
                block(
                    1,
                    vec![
                        // This reads the index-list slot before the next construct.
                        assign_temp(
                            1,
                            2,
                            MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                            lista,
                        ),
                        assign_temp(
                            2,
                            3,
                            MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Temp(MirTempId(2)),
                                rhs: int_value(1),
                            },
                            numerus,
                        ),
                        construct_list(0, MirOperand::Temp(MirTempId(2))),
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::temp(MirTempId(3))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                                    args: vec![
                                        MirOperand::Temp(MirTempId(4)),
                                        MirOperand::Temp(MirTempId(0)),
                                    ],
                                    return_ty: MirType::semantic(numerus),
                                },
                            },
                            span: Span::default(),
                        },
                    ],
                    MirTerminatorKind::Switch {
                        value: MirOperand::Temp(MirTempId(2)),
                        cases: vec![MirSwitchCase {
                            value: MirConstant::Int(1),
                            target: MirBlockId(1),
                        }],
                        default: MirBlockId(2),
                    },
                ),
                block(
                    2,
                    vec![],
                    MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                ),
            ],
            lista,
        )],
    };
    run_fixture(
        &types,
        &program,
        |frame| {
            frame.temps[4] = Some(Value::Tensor(Rc::new(RefCell::new(
                TensorValue::contiguous(
                    vec![Value::Int(10), Value::Int(20), Value::Int(30)],
                    vec![3],
                ),
            ))));
        },
        |runner| {
            assert!(
                runner.errors.is_empty(),
                "unexpected errors: {:?}",
                runner.errors
            );
            assert_eq!(
                runner.return_value,
                Some(Value::Array(Rc::new(RefCell::new(vec![Value::Int(1)]))))
            );
        },
    );
}
