//! Unit & lowering validation tests for extended numeric families:
//! `inf`, `decimal`, `rational`, `complex`, `f16`/`bf16`/parameterized floats, and `interval`.

use crate::{LowerConfig, lower_program_with_config};
use radix_lexer::{Interner, Span};
use radix_lir::validate;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirComplexPart, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirPlace, MirPlaceBase,
    MirProgram, MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirSwitchCase,
    MirTerminator, MirTerminatorKind, MirType, MirUnOp, MirValidationContext, MirValue, MirValueId,
    MirValueKind, ValidatedMir,
};
use radix_types::{
    BitsWidth, FloatFormat, FloatPolicy, IndexExpr, MirCollectionOp, MirComplexOp, NumericWidth,
    Primitive, Type, TypeTable,
};

fn make_lir(types: TypeTable, interner: Interner, func: MirFunction) -> radix_lir::Program {
    let program = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated =
        ValidatedMir::new(program, ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let lir = lower_program_with_config(&validated, LowerConfig::canonical())
        .unwrap_or_else(|e| panic!("LIR lowering failed: {e}"));
    validate(&lir).unwrap_or_else(|errs| panic!("LIR validation failed: {errs:?}"));
    lir
}

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

fn local(id: u32, ty: MirType, mutable: bool) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: Span::default(),
    }
}

fn val(id: u32, ty: MirType, kind: MirValueKind) -> MirValue {
    MirValue {
        id: MirValueId(id),
        kind,
        ty,
        span: Span::default(),
    }
}

fn conv(source_ty: MirType, target_ty: MirType, flavor: MirConversionFlavor) -> MirConversion {
    MirConversion {
        source_ty,
        target_ty,
        flavor,
        params: vec![],
        store: None,
        recovery: None,
        recovery_block: None,
        struct_defaults: vec![],
    }
}

fn ret_fn(
    locals: Vec<MirLocal>,
    ret_ty: MirType,
    stmts: Vec<MirStatement>,
    ret_local: Option<u32>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals,
        temps: vec![],
        return_ty: ret_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: stmts,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(
                    ret_local.map(|i| MirOperand::Place(MirPlace::local(MirLocalId(i)))),
                ),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn has_import(lir: &radix_lir::Program, name: &str) -> bool {
    lir.imports.iter().any(|imp| imp.name == name)
}

#[test]
fn lowers_inf_literals_arithmetic_shifts_compare_and_format() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let bool_id = types.intern(Type::Primitive(Primitive::Bool));
    let str_id = types.intern(Type::Primitive(Primitive::String));
    let inf_ty = MirType::semantic(inf_id);
    let bool_ty = MirType::semantic(bool_id);
    let str_ty = MirType::semantic(str_id);
    let spec = interner.intern("");

    let func = ret_fn(
        vec![
            local(0, inf_ty, true),
            local(1, inf_ty, true),
            local(2, inf_ty, true),
            local(3, bool_ty, true),
            local(4, str_ty, true),
        ],
        str_ty,
        vec![
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: val(
                    0,
                    inf_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                        "123456789012345678901234567890".into(),
                    ))),
                ),
            }),
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: val(
                    1,
                    inf_ty,
                    MirValueKind::Unary {
                        op: MirUnOp::Neg,
                        operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    },
                ),
            }),
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(2)),
                value: val(
                    2,
                    inf_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    },
                ),
            }),
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(3)),
                value: val(
                    3,
                    bool_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Gt,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    },
                ),
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(4))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::FormatValue { spec },
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    return_ty: str_ty,
                },
            }),
        ],
        Some(4),
    );
    let lir = make_lir(types, interner, func);
    assert!(has_import(&lir, "__faber_rt_v1_inf_digits"));
    assert!(has_import(&lir, "__faber_rt_v1_inf_neg"));
    assert!(has_import(&lir, "__faber_rt_v1_inf_binary"));
    assert!(has_import(&lir, "__faber_rt_v1_inf_compare"));
    assert!(has_import(&lir, "__faber_rt_v1_inf_text"));
}

#[test]
fn lowers_decimal_arithmetic_store_and_text() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let str_id = types.intern(Type::Primitive(Primitive::String));
    let d64_ty = MirType::semantic(d64_id);
    let str_ty = MirType::semantic(str_id);
    let spec = interner.intern("");

    let func = ret_fn(
        vec![
            local(0, d64_ty, true),
            local(1, d64_ty, true),
            local(2, d64_ty, true),
            local(3, str_ty, true),
        ],
        str_ty,
        vec![
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: val(
                    0,
                    d64_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                        carrier: 125_000_000,
                        scale: 8,
                        bits: 64,
                    })),
                ),
            }),
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: val(
                    1,
                    d64_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    },
                ),
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(conv(
                        d64_ty,
                        d64_ty,
                        MirConversionFlavor::Runtime,
                    )),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    return_ty: d64_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::FormatValue { spec },
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    return_ty: str_ty,
                },
            }),
        ],
        Some(3),
    );
    let lir = make_lir(types, interner, func);
    assert!(has_import(&lir, "__faber_rt_v1_dec_stored_scaled"));
    assert!(has_import(&lir, "__faber_rt_v1_dec_binary"));
    assert!(has_import(&lir, "__faber_rt_v1_dec_store"));
    assert!(has_import(&lir, "__faber_rt_v1_dec_text"));
}

#[test]
fn lowers_rational_constants_and_switch() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let rat_id = types.intern(Type::Rational);
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let rat_ty = MirType::semantic(rat_id);
    let int_ty = MirType::semantic(int_id);

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, rat_ty, true), local(1, int_ty, true)],
        temps: vec![],
        return_ty: int_ty,
        error_ty: None,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        rat_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Rational {
                            numerator: "1".into(),
                            denominator: "2".into(),
                        })),
                    ),
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        cases: vec![MirSwitchCase {
                            value: MirConstant::Rational {
                                numerator: "1".into(),
                                denominator: "2".into(),
                            },
                            target: MirBlockId(1),
                        }],
                        default: MirBlockId(2),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: val(
                        1,
                        int_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                    ),
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: val(
                        2,
                        int_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    ),
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
        ],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let lir = make_lir(types, interner, func);
    assert!(has_import(&lir, "__faber_rt_v1_rational_from_texts"));
    assert!(has_import(&lir, "__faber_rt_v1_rational_compare"));
}

#[test]
fn lowers_complex_construct_intrinsic_and_projection() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let f64_id = types.intern(Type::Primitive(Primitive::Float));
    let cpx_id = types.intern(Type::Complex(f64_id));
    let f64_ty = MirType::semantic(f64_id);
    let cpx_ty = MirType::semantic(cpx_id);

    let func = ret_fn(
        vec![
            local(0, cpx_ty, true),
            local(1, cpx_ty, true),
            local(2, f64_ty, true),
        ],
        f64_ty,
        vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Complex,
                    ty: cpx_ty,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(3.0))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(4.0))),
                    ]),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Complex(MirComplexOp::Conj),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: cpx_ty,
                },
            }),
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(2)),
                value: val(
                    0,
                    f64_ty,
                    MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(1)),
                        projections: vec![MirProjection::ComplexPart(MirComplexPart::Imag)],
                    })),
                ),
            }),
        ],
        Some(2),
    );
    let lir = make_lir(types, interner, func);
    assert!(has_import(&lir, "__faber_rt_v1_complex_new"));
    assert!(has_import(&lir, "__faber_rt_v1_complex_unary"));
    assert!(has_import(&lir, "__faber_rt_v1_complex_im"));
}

#[test]
fn lowers_f16_bf16_round_and_bitcast() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let f64_id = types.intern(Type::Primitive(Primitive::Float));
    let f16_id = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let bf16_id = types.sized_numeric(Primitive::Float, NumericWidth::BF16);
    let b16_id = types.intern(Type::Bits(BitsWidth::B16));
    let f64_ty = MirType::semantic(f64_id);
    let f16_ty = MirType::semantic(f16_id);
    let bf16_ty = MirType::semantic(bf16_id);
    let b16_ty = MirType::semantic(b16_id);

    let func = ret_fn(
        vec![
            local(0, f64_ty, true),
            local(1, f16_ty, true),
            local(2, b16_ty, true),
            local(3, bf16_ty, true),
        ],
        bf16_ty,
        vec![
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: val(
                    0,
                    f64_ty,
                    MirValueKind::Unary {
                        op: MirUnOp::F16Round,
                        operand: MirOperand::Constant(MirConstant::Float(1.5)),
                    },
                ),
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(conv(
                        f64_ty,
                        f16_ty,
                        MirConversionFlavor::Cast,
                    )),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: f16_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(conv(
                        f16_ty,
                        b16_ty,
                        MirConversionFlavor::Cast,
                    )),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    return_ty: b16_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(conv(
                        b16_ty,
                        bf16_ty,
                        MirConversionFlavor::Cast,
                    )),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    return_ty: bf16_ty,
                },
            }),
        ],
        Some(3),
    );
    let lir = make_lir(types, interner, func);
    assert!(has_import(&lir, "__faber_rt_v1_f16_to_bits"));
    assert!(has_import(&lir, "__faber_rt_v1_f16_from_bits"));
    assert!(has_import(&lir, "__faber_rt_v1_param_float_round"));
    assert!(has_import(&lir, "__faber_rt_v1_param_float_from_bits"));
    let _ = (FloatFormat::F16, FloatPolicy::Trapping);
}

#[test]
fn lowers_interval_construct_query_and_materialize() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let step_id = types.intern_index(IndexExpr::Literal(1));
    let iv_id = types.intern(Type::Range(int_id, step_id));
    let list_id = types.intern(Type::Array(int_id));
    let int_ty = MirType::semantic(int_id);
    let iv_ty = MirType::semantic(iv_id);
    let list_ty = MirType::semantic(list_id);

    let func = ret_fn(
        vec![
            local(0, iv_ty, true),
            local(1, int_ty, true),
            local(2, list_ty, true),
        ],
        list_ty,
        vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Interval { inclusive: true },
                    ty: iv_ty,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(5))),
                    ]),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::IntervalLength),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: int_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::IntervalMaterialize),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: list_ty,
                },
            }),
        ],
        Some(2),
    );
    let lir = make_lir(types, interner, func);
    assert!(has_import(&lir, "__faber_rt_v1_interval_new"));
    assert!(has_import(&lir, "__faber_rt_v1_interval_query"));
    assert!(has_import(&lir, "__faber_rt_v1_interval_materialize_array"));
}
