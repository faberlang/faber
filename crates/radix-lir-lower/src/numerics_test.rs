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

fn import_name(lir: &radix_lir::Program, id: radix_lir::ImportId) -> &str {
    lir.imports
        .iter()
        .find(|imp| imp.id == id)
        .map_or("", |imp| imp.name.as_str())
}

fn assert_status_trap_immediately_follows(
    lir: &radix_lir::Program,
    producer: &str,
    expected_trap: radix_lir::TrapKind,
) {
    let func = &lir.functions[0];
    let mut found = false;
    for block in &func.blocks {
        for (idx, inst) in block.insts.iter().enumerate() {
            let radix_lir::Op::CallImport { import, .. } = &inst.op else {
                continue;
            };
            if import_name(lir, *import) != producer {
                continue;
            }
            found = true;
            let next = block
                .insts
                .get(idx + 1)
                .unwrap_or_else(|| panic!("expected parse_status call right after {producer}"));
            let radix_lir::Op::CallImport {
                import: status_imp, ..
            } = &next.op
            else {
                panic!(
                    "expected CallImport right after {producer}, got {:?}",
                    next.op
                );
            };
            assert_eq!(
                import_name(lir, *status_imp),
                "__faber_rt_v1_numeric_parse_status",
                "expected numeric_parse_status immediately after {producer}"
            );
            let status_val = next.results[0].0;
            let cmp_inst = block
                .insts
                .get(idx + 3)
                .unwrap_or_else(|| panic!("expected status compare after {producer}"));
            let radix_lir::Op::Cmp { op, lhs, .. } = &cmp_inst.op else {
                panic!(
                    "expected Cmp after status call for {producer}, got {:?}",
                    cmp_inst.op
                );
            };
            assert_eq!(*op, radix_lir::CmpOp::Ne);
            assert_eq!(*lhs, status_val);
            let cond_val = cmp_inst.results[0].0;
            let radix_lir::Term::Branch { cond, then_bb, .. } = &block.term else {
                panic!(
                    "expected Branch terminator after {producer}, got {:?}",
                    block.term
                );
            };
            assert_eq!(*cond, cond_val);
            let trap_block = func
                .blocks
                .iter()
                .find(|b| b.id == *then_bb)
                .unwrap_or_else(|| panic!("missing trap block {then_bb:?}"));
            assert!(
                matches!(
                    trap_block.term,
                    radix_lir::Term::Trap { kind, .. } if kind == expected_trap
                ),
                "expected trap {expected_trap:?} for {producer}, got {:?}",
                trap_block.term
            );
        }
    }
    assert!(found, "did not find call to {producer}");
}

#[test]
fn numeric_conversions_read_parse_status_immediately_and_trap() {
    // 1. float -> inf
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let f64_id = types.intern(Type::Primitive(Primitive::Float));
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let f64_ty = MirType::semantic(f64_id);
        let inf_ty = MirType::semantic(inf_id);
        let func = ret_fn(
            vec![local(0, f64_ty, true), local(1, inf_ty, true)],
            inf_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        f64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(f64::NAN))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            f64_ty,
                            inf_ty,
                            MirConversionFlavor::Cast,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: inf_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert_status_trap_immediately_follows(
            &lir,
            "__faber_rt_v1_inf_from_float",
            radix_lir::TrapKind::ConversionFailed,
        );
    }

    // 2. inf -> i64 and inf -> u64
    for (unsigned, producer) in [
        (false, "__faber_rt_v1_inf_to_int"),
        (true, "__faber_rt_v1_inf_to_u64"),
    ] {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let int_id = if unsigned {
            types.sized_numeric(Primitive::Int, NumericWidth::U64)
        } else {
            types.intern(Type::Primitive(Primitive::Int))
        };
        let inf_ty = MirType::semantic(inf_id);
        let int_ty = MirType::semantic(int_id);
        let func = ret_fn(
            vec![local(0, inf_ty, true), local(1, int_ty, true)],
            int_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        inf_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                            "999999999999999999999999999".into(),
                        ))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            inf_ty,
                            int_ty,
                            MirConversionFlavor::Runtime,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: int_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert_status_trap_immediately_follows(&lir, producer, radix_lir::TrapKind::StoreOverflow);
    }

    // 3. decimal -> i64 and text -> decimal
    {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let bad_sym = interner.intern("bad");
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let str_id = types.intern(Type::Primitive(Primitive::String));
        let d64_ty = MirType::semantic(d64_id);
        let int_ty = MirType::semantic(int_id);
        let str_ty = MirType::semantic(str_id);
        let func = ret_fn(
            vec![
                local(0, str_ty, true),
                local(1, d64_ty, true),
                local(2, int_ty, true),
            ],
            int_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        str_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::String(bad_sym))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            str_ty,
                            d64_ty,
                            MirConversionFlavor::Runtime,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: d64_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            d64_ty,
                            int_ty,
                            MirConversionFlavor::Runtime,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        return_ty: int_ty,
                    },
                }),
            ],
            Some(2),
        );
        let lir = make_lir(types, interner, func);
        assert_status_trap_immediately_follows(
            &lir,
            "__faber_rt_v1_dec_from_text",
            radix_lir::TrapKind::ConversionFailed,
        );
        assert_status_trap_immediately_follows(
            &lir,
            "__faber_rt_v1_dec_to_int",
            radix_lir::TrapKind::ConversionFailed,
        );
    }

    // 4. bytes -> complex
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let bytes_id = types.intern(Type::Primitive(Primitive::Bytes));
        let f64_id = types.intern(Type::Primitive(Primitive::Float));
        let cpx_id = types.intern(Type::Complex(f64_id));
        let bytes_ty = MirType::semantic(bytes_id);
        let cpx_ty = MirType::semantic(cpx_id);
        let func = ret_fn(
            vec![local(0, bytes_ty, true), local(1, cpx_ty, true)],
            cpx_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        bytes_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Bytes(vec![1]))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            bytes_ty,
                            cpx_ty,
                            MirConversionFlavor::Runtime,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: cpx_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert_status_trap_immediately_follows(
            &lir,
            "__faber_rt_v1_complex_from_bytes",
            radix_lir::TrapKind::ConversionFailed,
        );
    }

    // 5. bits -> decimal[32, 2] must NOT read stale PARSE_STATUS
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let b32_id = types.intern(Type::Bits(BitsWidth::B32));
        let fmt = radix_types::DecimalFormat::new(32, 2).unwrap_or(radix_types::DecimalFormat::D64);
        let dec_id = types.sized_numeric(Primitive::Int, NumericWidth::DecimalBits(fmt));
        let b32_ty = MirType::semantic(b32_id);
        let dec_ty = MirType::semantic(dec_id);
        let func = ret_fn(
            vec![local(0, b32_ty, true), local(1, dec_ty, true)],
            dec_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        b32_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(123))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            b32_ty,
                            dec_ty,
                            MirConversionFlavor::Cast,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: dec_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_from_bits_ws"));
        assert!(!has_import(&lir, "__faber_rt_v1_numeric_parse_status"));
    }
}

fn call_i32_arg(lir: &radix_lir::Program, callee: &str, arg_index: usize) -> i32 {
    let func = &lir.functions[0];
    let mut consts = std::collections::HashMap::new();
    for block in &func.blocks {
        for inst in &block.insts {
            if let radix_lir::Op::Const(radix_lir::Constant::I32(n)) = inst.op {
                consts.insert(inst.results[0].0, n);
            }
            if let radix_lir::Op::CallImport { import, args } = &inst.op
                && import_name(lir, *import) == callee
            {
                let arg_val = args[arg_index];
                return *consts
                    .get(&arg_val)
                    .unwrap_or_else(|| panic!("expected constant I32 arg at {arg_index}"));
            }
        }
    }
    panic!("did not find call to {callee}");
}

#[test]
fn numeric_conversions_honor_rounding_mode_and_radix_params() {
    for (param, expected_dec, expected_flt) in [
        (None, 2, 3),
        (Some("floor"), 0, 0),
        (Some("ceil"), 1, 1),
        (Some("half_even"), 2, 2),
        (Some("trunc"), 3, 3),
    ] {
        // decimal -> inf
        {
            let mut types = TypeTable::new();
            let mut interner = Interner::new();
            let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
            let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
            let d64_ty = MirType::semantic(d64_id);
            let inf_ty = MirType::semantic(inf_id);
            let mut c = conv(d64_ty, inf_ty, MirConversionFlavor::Runtime);
            if let Some(p) = param {
                c.params.push(interner.intern(p));
            }
            let func = ret_fn(
                vec![local(0, d64_ty, true), local(1, inf_ty, true)],
                inf_ty,
                vec![
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            0,
                            d64_ty,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                                carrier: 150_000_000,
                                scale: 8,
                                bits: 64,
                            })),
                        ),
                    }),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(c),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: inf_ty,
                        },
                    }),
                ],
                Some(1),
            );
            let lir = make_lir(types, interner, func);
            // args = [arena, dec_ptr, mode]
            assert_eq!(
                call_i32_arg(&lir, "__faber_rt_v1_inf_from_dec", 2),
                expected_dec
            );
            assert_status_trap_immediately_follows(
                &lir,
                "__faber_rt_v1_inf_from_dec",
                radix_lir::TrapKind::ConversionFailed,
            );
        }

        // decimal -> i64
        {
            let mut types = TypeTable::new();
            let mut interner = Interner::new();
            let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
            let int_id = types.intern(Type::Primitive(Primitive::Int));
            let d64_ty = MirType::semantic(d64_id);
            let int_ty = MirType::semantic(int_id);
            let mut c = conv(d64_ty, int_ty, MirConversionFlavor::Runtime);
            if let Some(p) = param {
                c.params.push(interner.intern(p));
            }
            let func = ret_fn(
                vec![local(0, d64_ty, true), local(1, int_ty, true)],
                int_ty,
                vec![
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            0,
                            d64_ty,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                                carrier: 150_000_000,
                                scale: 8,
                                bits: 64,
                            })),
                        ),
                    }),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(c),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: int_ty,
                        },
                    }),
                ],
                Some(1),
            );
            let lir = make_lir(types, interner, func);
            // args = [arena, dec_ptr, mode, lo, hi]
            assert_eq!(
                call_i32_arg(&lir, "__faber_rt_v1_dec_to_int", 2),
                expected_dec
            );
        }

        // float -> inf
        {
            let mut types = TypeTable::new();
            let mut interner = Interner::new();
            let f64_id = types.intern(Type::Primitive(Primitive::Float));
            let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
            let f64_ty = MirType::semantic(f64_id);
            let inf_ty = MirType::semantic(inf_id);
            let mut c = conv(f64_ty, inf_ty, MirConversionFlavor::Cast);
            if let Some(p) = param {
                c.params.push(interner.intern(p));
            }
            let func = ret_fn(
                vec![local(0, f64_ty, true), local(1, inf_ty, true)],
                inf_ty,
                vec![
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            0,
                            f64_ty,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.5))),
                        ),
                    }),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(c),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: inf_ty,
                        },
                    }),
                ],
                Some(1),
            );
            let lir = make_lir(types, interner, func);
            // args = [arena, f64_val, mode]
            assert_eq!(
                call_i32_arg(&lir, "__faber_rt_v1_inf_from_float", 2),
                expected_flt
            );
        }
    }

    // text -> inf honors radix hint
    for (param, expected_radix) in [
        (None, 10),
        (Some("hex"), 16),
        (Some("bin"), 2),
        (Some("oct"), 8),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let str_id = types.intern(Type::Primitive(Primitive::String));
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let str_ty = MirType::semantic(str_id);
        let inf_ty = MirType::semantic(inf_id);
        let sym = interner.intern("10");
        let mut c = conv(str_ty, inf_ty, MirConversionFlavor::Runtime);
        if let Some(p) = param {
            c.params.push(interner.intern(p));
        }
        let func = ret_fn(
            vec![local(0, str_ty, true), local(1, inf_ty, true)],
            inf_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        str_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::String(sym))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(c),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: inf_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        // args = [arena, txt, radix]
        assert_eq!(
            call_i32_arg(&lir, "__faber_rt_v1_inf_parse", 2),
            expected_radix
        );
    }
}

fn find_call_args<'a>(lir: &'a radix_lir::Program, sym: &str) -> Option<&'a [radix_lir::ValId]> {
    let imp_id = lir.imports.iter().find(|i| i.name == sym)?.id;
    for func in &lir.functions {
        for block in &func.blocks {
            for inst in &block.insts {
                if let radix_lir::Op::CallImport { import, args } = &inst.op
                    && *import == imp_id
                {
                    return Some(args.as_slice());
                }
            }
        }
    }
    None
}

fn find_def_op<'a>(
    lir: &'a radix_lir::Program,
    target: radix_lir::ValId,
) -> Option<&'a radix_lir::Op> {
    for func in &lir.functions {
        for block in &func.blocks {
            for inst in &block.insts {
                if inst.results.iter().any(|(v, _)| *v == target) {
                    return Some(&inst.op);
                }
            }
        }
    }
    None
}

#[test]
fn d64_decimal_constants_use_dec_stored_scaled_and_unscaled_ints_use_dec_int() {
    // 1. Direct assign of MirConstant::Decimal (d64) uses dec_stored_scaled
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let d64_ty = MirType::semantic(d64_id);
        let func = ret_fn(
            vec![local(0, d64_ty, true)],
            d64_ty,
            vec![stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: val(
                    0,
                    d64_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                        carrier: 500_000_000,
                        bits: 64,
                        scale: 8,
                    })),
                ),
            })],
            Some(0),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_stored_scaled"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_int"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_stored"));
    }

    // 2. Unary Neg of MirConstant::Decimal (d64) uses dec_stored_scaled + dec_neg
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let d64_ty = MirType::semantic(d64_id);
        let func = ret_fn(
            vec![local(0, d64_ty, true)],
            d64_ty,
            vec![stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: val(
                    0,
                    d64_ty,
                    MirValueKind::Unary {
                        op: MirUnOp::Neg,
                        operand: MirOperand::Constant(MirConstant::Decimal {
                            carrier: 150_000_000,
                            bits: 64,
                            scale: 8,
                        }),
                    },
                ),
            })],
            Some(0),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_stored_scaled"));
        assert!(has_import(&lir, "__faber_rt_v1_dec_neg"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_int"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_stored"));
    }

    // 3. Binary op with MirConstant::Decimal (d64) uses dec_stored_scaled
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let d64_ty = MirType::semantic(d64_id);
        let func = ret_fn(
            vec![local(0, d64_ty, true), local(1, d64_ty, true)],
            d64_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                            carrier: 100_000_000,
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
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::Decimal {
                                carrier: 200_000_000,
                                scale: 8,
                                bits: 64,
                            }),
                        },
                    ),
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_stored_scaled"));
        assert!(has_import(&lir, "__faber_rt_v1_dec_binary"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_int"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_stored"));
    }

    // 4. Switch on d64 scrutinee with MirConstant::Decimal (d64) case uses dec_stored_scaled
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let d64_ty = MirType::semantic(d64_id);
        let int_ty = MirType::semantic(int_id);
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, d64_ty, true)],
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
                            d64_ty,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                                carrier: 500_000_000,
                                scale: 8,
                                bits: 64,
                            })),
                        ),
                    })],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Switch {
                            value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            cases: vec![MirSwitchCase {
                                value: MirConstant::Decimal {
                                    carrier: 500_000_000,
                                    scale: 8,
                                    bits: 64,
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
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(1),
                        ))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(0),
                        ))),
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
        assert!(has_import(&lir, "__faber_rt_v1_dec_stored_scaled"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_int"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_stored"));
    }

    // 5. Unscaled MirConstant::Int(1) (e.g. product reduction seed) uses dec_int, NOT dec_stored
    for mode in ["assign", "neg", "binary", "switch"] {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let d64_ty = MirType::semantic(d64_id);
        let int_ty = MirType::semantic(int_id);
        let func = match mode {
            "assign" => ret_fn(
                vec![local(0, d64_ty, true)],
                d64_ty,
                vec![stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                    ),
                })],
                Some(0),
            ),
            "neg" => ret_fn(
                vec![local(0, d64_ty, true)],
                d64_ty,
                vec![stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Unary {
                            op: MirUnOp::Neg,
                            operand: MirOperand::Constant(MirConstant::Int(1)),
                        },
                    ),
                })],
                Some(0),
            ),
            "binary" => ret_fn(
                vec![local(0, d64_ty, true), local(1, d64_ty, true)],
                d64_ty,
                vec![
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            0,
                            d64_ty,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                                carrier: 200_000_000,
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
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                        ),
                    }),
                ],
                Some(1),
            ),
            _ => MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, d64_ty, true)],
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
                                d64_ty,
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                                    carrier: 100_000_000,
                                    scale: 8,
                                    bits: 64,
                                })),
                            ),
                        })],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Switch {
                                value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                cases: vec![MirSwitchCase {
                                    value: MirConstant::Int(1),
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
                        statements: vec![],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                                MirConstant::Int(1),
                            ))),
                            span: Span::default(),
                        },
                        span: Span::default(),
                    },
                    MirBlock {
                        id: MirBlockId(2),
                        statements: vec![],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                                MirConstant::Int(0),
                            ))),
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
            },
        };
        let lir = make_lir(types, interner, func);
        assert!(
            has_import(&lir, "__faber_rt_v1_dec_int"),
            "mode={mode}: unscaled MirConstant::Int(1) must call dec_int"
        );
        assert!(
            !has_import(&lir, "__faber_rt_v1_dec_stored"),
            "mode={mode}: unscaled MirConstant::Int(1) must not call dec_stored"
        );
    }
}

#[test]
fn runtime_int_locals_coerced_to_d64_use_dec_int_not_dec_stored() {
    // 1. Assigning a runtime int local into a d64 local calls dec_int
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let int_ty = MirType::semantic(int_id);
        let d64_ty = MirType::semantic(d64_id);
        let func = ret_fn(
            vec![local(0, int_ty, true), local(1, d64_ty, true)],
            d64_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        int_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(42))),
                    ),
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: val(
                        1,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    ),
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_int"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_stored"));
    }

    // 2. Unary Neg of a runtime int local producing d64 calls dec_int
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let int_ty = MirType::semantic(int_id);
        let d64_ty = MirType::semantic(d64_id);
        let func = ret_fn(
            vec![local(0, int_ty, true), local(1, d64_ty, true)],
            d64_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        int_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                    ),
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: val(
                        1,
                        d64_ty,
                        MirValueKind::Unary {
                            op: MirUnOp::Neg,
                            operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        },
                    ),
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_int"));
        assert!(has_import(&lir, "__faber_rt_v1_dec_neg"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_stored"));
    }

    // 3. Binary op with a runtime int local operand producing d64 calls dec_int
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let int_ty = MirType::semantic(int_id);
        let d64_ty = MirType::semantic(d64_id);
        let func = ret_fn(
            vec![
                local(0, int_ty, true),
                local(1, d64_ty, true),
                local(2, d64_ty, true),
            ],
            d64_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        int_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(3))),
                    ),
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: val(
                        1,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                            carrier: 100_000_000,
                            scale: 8,
                            bits: 64,
                        })),
                    ),
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(2)),
                    value: val(
                        2,
                        d64_ty,
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        },
                    ),
                }),
            ],
            Some(2),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_int"));
        assert!(has_import(&lir, "__faber_rt_v1_dec_binary"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_stored"));
    }
}

#[test]
fn dec_and_inf_store_traps_emit_raw_utf8_suffix_without_length_prefix() {
    // Decimal store trap
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let d64_ty = MirType::semantic(d64_id);
        let func = ret_fn(
            vec![local(0, d64_ty, true), local(1, d64_ty, true)],
            d64_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                            carrier: 100_000_000,
                            scale: 8,
                            bits: 64,
                        })),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            store: Some(radix_hir::HirStoreSite {
                                kind: radix_hir::HirStoreKind::Assignment,
                                slot: None,
                                inferred_from: None,
                                inferred_text: None,
                            }),
                            ..conv(d64_ty, d64_ty, MirConversionFlavor::Runtime)
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: d64_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        // args = [arena, dec_ptr, suffix_ptr, suffix_len]
        let args = find_call_args(&lir, "__faber_rt_v1_dec_trap_store")
            .expect("dec_trap_store call missing");
        let Some(radix_lir::Op::DataAddr(data_id)) = find_def_op(&lir, args[2]) else {
            panic!("dec_trap_store suffix arg is not DataAddr");
        };
        let Some(radix_lir::Op::Const(radix_lir::Constant::I64(len))) = find_def_op(&lir, args[3])
        else {
            panic!("dec_trap_store suffix len is not Const(I64)");
        };
        let obj = lir.data_object(*data_id).expect("missing suffix data");
        assert_eq!(obj.align, 1, "raw UTF-8 suffix must be 1-byte aligned");
        assert_eq!(
            obj.bytes.len(),
            usize::try_from(*len).unwrap_or(usize::MAX),
            "raw UTF-8 suffix must not include an 8-byte length prefix"
        );
        let text = std::str::from_utf8(&obj.bytes).expect("suffix must be valid UTF-8");
        assert!(
            text.contains(" does not fit in `d64` (assignment)"),
            "unexpected suffix: {text:?}"
        );
    }

    // Inf store trap
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
        let inf_ty = MirType::semantic(inf_id);
        let i32_ty = MirType::semantic(i32_id);
        let func = ret_fn(
            vec![local(0, inf_ty, true), local(1, i32_ty, true)],
            i32_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        inf_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                            "99999999999999999999".into(),
                        ))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            inf_ty,
                            i32_ty,
                            MirConversionFlavor::Runtime,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: i32_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        // args = [arena, inf_ptr, suffix_ptr, suffix_len, is_unsigned]
        let args = find_call_args(&lir, "__faber_rt_v1_inf_trap_store")
            .expect("inf_trap_store call missing");
        let Some(radix_lir::Op::DataAddr(data_id)) = find_def_op(&lir, args[2]) else {
            panic!("inf_trap_store suffix arg is not DataAddr");
        };
        let Some(radix_lir::Op::Const(radix_lir::Constant::I64(len))) = find_def_op(&lir, args[3])
        else {
            panic!("inf_trap_store suffix len is not Const(I64)");
        };
        let obj = lir.data_object(*data_id).expect("missing suffix data");
        assert_eq!(obj.align, 1, "raw UTF-8 suffix must be 1-byte aligned");
        assert_eq!(
            obj.bytes.len(),
            usize::try_from(*len).unwrap_or(usize::MAX),
            "raw UTF-8 suffix must not include an 8-byte length prefix"
        );
        let text = std::str::from_utf8(&obj.bytes).expect("suffix must be valid UTF-8");
        assert!(
            text.contains(" -> i32 (integer overflow)"),
            "unexpected suffix: {text:?}"
        );
    }
}

#[test]
fn trapping_f16_store_trap_passes_rounded_value() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let f64_id = types.intern(Type::Primitive(Primitive::Float));
    let tf16_id = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F16));
    let f64_ty = MirType::semantic(f64_id);
    let tf16_ty = MirType::semantic(tf16_id);

    let func = ret_fn(
        vec![local(0, f64_ty, true), local(1, tf16_ty, true)],
        tf16_ty,
        vec![
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: val(
                    0,
                    f64_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(65_520.0))),
                ),
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(conv(
                        f64_ty,
                        tf16_ty,
                        MirConversionFlavor::Runtime,
                    )),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: tf16_ty,
                },
            }),
        ],
        Some(1),
    );
    let lir = make_lir(types, interner, func);
    // trap_float_store args = [arena, rounded_f64, suffix_ptr, suffix_len]
    let args = find_call_args(&lir, "__faber_rt_v1_trap_float_store")
        .expect("trap_float_store call missing");
    let round_imp = lir
        .imports
        .iter()
        .find(|i| i.name == "__faber_rt_v1_param_float_round")
        .expect("param_float_round import missing")
        .id;
    let Some(radix_lir::Op::CallImport { import, .. }) = find_def_op(&lir, args[1]) else {
        panic!("trap_float_store value arg must come from param_float_round");
    };
    assert_eq!(*import, round_imp);
}

#[test]
fn numeric_compare_handles_wide_int_peers_and_bare_constants() {
    // Decimal vs u64 lifts through inf_wide + inf_dec_compare and flips operator when dec is LHS
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let u64_id = types.sized_numeric(Primitive::Int, NumericWidth::U64);
        let bool_id = types.intern(Type::Primitive(Primitive::Bool));
        let d64_ty = MirType::semantic(d64_id);
        let u64_ty = MirType::semantic(u64_id);
        let bool_ty = MirType::semantic(bool_id);

        let func = ret_fn(
            vec![
                local(0, d64_ty, true),
                local(1, u64_ty, true),
                local(2, bool_ty, true),
            ],
            bool_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                            carrier: 150_000_000,
                            scale: 8,
                            bits: 64,
                        })),
                    ),
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: val(
                        1,
                        u64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(u64::MAX))),
                    ),
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(2)),
                    value: val(
                        2,
                        bool_ty,
                        MirValueKind::Binary {
                            op: MirBinOp::Lt,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        },
                    ),
                }),
            ],
            Some(2),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_inf_wide"));
        assert!(has_import(&lir, "__faber_rt_v1_inf_dec_compare"));
        assert!(!has_import(&lir, "__faber_rt_v1_dec_compare"));
        // Verify comparison against 0 is flipped from SLt to SGt since inf is passed first.
        let has_sgt = lir.functions.iter().any(|f| {
            f.blocks.iter().any(|b| {
                b.insts.iter().any(|i| {
                    matches!(
                        i.op,
                        radix_lir::Op::Cmp {
                            op: radix_lir::CmpOp::SGt,
                            ..
                        }
                    )
                })
            })
        });
        assert!(
            has_sgt,
            "expected flipped SGt after inf_dec_compare(u64, d64)"
        );
    }

    // Bare MirConstant::Float on LHS compared with Decimal RHS
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let bool_id = types.intern(Type::Primitive(Primitive::Bool));
        let d64_ty = MirType::semantic(d64_id);
        let bool_ty = MirType::semantic(bool_id);

        let func = ret_fn(
            vec![local(0, d64_ty, true), local(1, bool_ty, true)],
            bool_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                            carrier: 50_000_000,
                            scale: 8,
                            bits: 64,
                        })),
                    ),
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: val(
                        1,
                        bool_ty,
                        MirValueKind::Binary {
                            op: MirBinOp::Gt,
                            lhs: MirOperand::Constant(MirConstant::Float(1.0)),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        },
                    ),
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_float_compare"));
    }
}

#[test]
fn numeric_approximate_handles_3arg_5arg_negated_and_bare_constant_lhs() {
    // 1. 5-arg Inf vs bare Int LHS with default tolerance + negated = true (`≉`)
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let bool_id = types.intern(Type::Primitive(Primitive::Bool));
        let inf_ty = MirType::semantic(inf_id);
        let bool_ty = MirType::semantic(bool_id);

        let func = ret_fn(
            vec![local(0, inf_ty, true), local(1, bool_ty, true)],
            bool_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        inf_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                            "1000000000".into(),
                        ))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Approximate),
                        args: vec![
                            MirOperand::Constant(MirConstant::Int(1_000_000_001)),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Float(1e-9)),
                            MirOperand::Constant(MirConstant::Float(0.0)),
                            MirOperand::Constant(MirConstant::Bool(true)),
                        ],
                        return_ty: bool_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_inf_approx_eq"));
        let has_xor = lir.functions.iter().any(|f| {
            f.blocks.iter().any(|b| {
                b.insts.iter().any(|i| {
                    matches!(
                        i.op,
                        radix_lir::Op::Bit {
                            op: radix_lir::BitOp::Xor,
                            ..
                        }
                    )
                })
            })
        });
        assert!(has_xor, "expected XOR with negated flag for ≉");
    }

    // 2. 5-arg Decimal vs bare Float LHS (`0.5 ≉ d`)
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let bool_id = types.intern(Type::Primitive(Primitive::Bool));
        let d64_ty = MirType::semantic(d64_id);
        let bool_ty = MirType::semantic(bool_id);

        let func = ret_fn(
            vec![local(0, d64_ty, true), local(1, bool_ty, true)],
            bool_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                            carrier: 50_000_000,
                            scale: 8,
                            bits: 64,
                        })),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Approximate),
                        args: vec![
                            MirOperand::Constant(MirConstant::Float(0.5)),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Float(1e-9)),
                            MirOperand::Constant(MirConstant::Float(0.0)),
                            MirOperand::Constant(MirConstant::Bool(true)),
                        ],
                        return_ty: bool_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_to_float"));
        let has_fle = lir.functions.iter().any(|f| {
            f.blocks.iter().any(|b| {
                b.insts.iter().any(|i| {
                    matches!(
                        i.op,
                        radix_lir::Op::Cmp {
                            op: radix_lir::CmpOp::FLe,
                            ..
                        }
                    )
                })
            })
        });
        assert!(has_fle, "expected FLe tolerance comparison");
        let has_xor = lir.functions.iter().any(|f| {
            f.blocks.iter().any(|b| {
                b.insts.iter().any(|i| {
                    matches!(
                        i.op,
                        radix_lir::Op::Bit {
                            op: radix_lir::BitOp::Xor,
                            ..
                        }
                    )
                })
            })
        });
        assert!(has_xor, "expected XOR with negated flag for ≉");
    }

    // 3. 5-arg Decimal vs bare Float with explicit non-default tolerance (`≈`, negated = false)
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let bool_id = types.intern(Type::Primitive(Primitive::Bool));
        let d64_ty = MirType::semantic(d64_id);
        let bool_ty = MirType::semantic(bool_id);

        let func = ret_fn(
            vec![local(0, d64_ty, true), local(1, bool_ty, true)],
            bool_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                            carrier: 300_000_000,
                            scale: 8,
                            bits: 64,
                        })),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Approximate),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Float(3.01)),
                            MirOperand::Constant(MirConstant::Float(0.01)),
                            MirOperand::Constant(MirConstant::Float(0.1)),
                            MirOperand::Constant(MirConstant::Bool(false)),
                        ],
                        return_ty: bool_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_to_float"));
        let has_fsub = lir.functions.iter().any(|f| {
            f.blocks.iter().any(|b| {
                b.insts.iter().any(|i| {
                    matches!(
                        i.op,
                        radix_lir::Op::FloatBin {
                            op: radix_lir::FloatBinOp::Sub,
                            ..
                        }
                    )
                })
            })
        });
        assert!(
            has_fsub,
            "expected FloatBinOp::Sub for non-default tolerance"
        );
        let has_fmul = lir.functions.iter().any(|f| {
            f.blocks.iter().any(|b| {
                b.insts.iter().any(|i| {
                    matches!(
                        i.op,
                        radix_lir::Op::FloatBin {
                            op: radix_lir::FloatBinOp::Mul,
                            ..
                        }
                    )
                })
            })
        });
        assert!(has_fmul, "expected FloatBinOp::Mul for relative tolerance");
    }

    // 4. 5-arg Inf vs bare Int with non-default tolerance falls through to f64 formula
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let bool_id = types.intern(Type::Primitive(Primitive::Bool));
        let inf_ty = MirType::semantic(inf_id);
        let bool_ty = MirType::semantic(bool_id);

        let func = ret_fn(
            vec![local(0, inf_ty, true), local(1, bool_ty, true)],
            bool_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        inf_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                            "100".into(),
                        ))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Approximate),
                        args: vec![
                            MirOperand::Constant(MirConstant::Int(101)),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Float(0.02)),
                            MirOperand::Constant(MirConstant::Float(0.0)),
                            MirOperand::Constant(MirConstant::Bool(false)),
                        ],
                        return_ty: bool_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_inf_to_float"));
        assert!(!has_import(&lir, "__faber_rt_v1_inf_approx_eq"));
    }
}

#[test]
fn param_float_single_round_int_and_saturating_decimal_lower_and_run() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};

    struct ParamFloatHost;
    impl RuntimeHost for ParamFloatHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            _mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, radix_lir::TrapKind> {
            match import.name.as_str() {
                "__faber_rt_v1_param_float_saturating_round" => {
                    let [Scalar::Ptr(_), Scalar::F64(val), Scalar::I32(packed)] = args else {
                        panic!("unexpected args: {args:?}");
                    };
                    let signed = ((packed >> 16) & 1) != 0;
                    let exp = ((packed >> 8) & 0xff) as u8;
                    let mant = (packed & 0xff) as u8;
                    let fmt = FloatFormat::new(signed, exp, mant).expect("valid format");
                    Ok(Some(Scalar::F64(fmt.saturating_round_f64(*val))))
                }
                "__faber_rt_v1_trap_float_store" => Ok(None),
                other => panic!("unexpected import `{other}`"),
            }
        }
    }

    // u64 9223372586610589697 -> saturating<float[0, 8, 23]> avoids double rounding
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let u64_id = types.sized_numeric(Primitive::Int, NumericWidth::U64);
        let fmt = FloatFormat::new(false, 8, 23).expect("valid format");
        let dst_id = types.intern(Type::PolicyFloat(
            FloatPolicy::Saturating,
            NumericWidth::FloatBits(fmt),
        ));
        let u64_ty = MirType::semantic(u64_id);
        let dst_ty = MirType::semantic(dst_id);

        let func = ret_fn(
            vec![local(0, u64_ty, true), local(1, dst_ty, true)],
            dst_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        u64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(
                            9_223_372_586_610_589_697,
                        ))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            u64_ty,
                            dst_ty,
                            MirConversionFlavor::Runtime,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: dst_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        let checked = validate(&lir).expect("validate");
        assert!(has_import(
            &lir,
            "__faber_rt_v1_param_float_saturating_round"
        ));
        assert!(has_import(&lir, "__faber_rt_v1_trap_float_store"));
        let mut host = ParamFloatHost;
        assert_eq!(
            run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run"),
            Outcome::Returned(vec![Scalar::F64(9_223_373_136_366_403_584.0)])
        );
    }

    // u64::MAX -> saturating<float[0, 8, 51]> carries out to 2^64
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let u64_id = types.sized_numeric(Primitive::Int, NumericWidth::U64);
        let fmt = FloatFormat::new(false, 8, 51).expect("valid format");
        let dst_id = types.intern(Type::PolicyFloat(
            FloatPolicy::Saturating,
            NumericWidth::FloatBits(fmt),
        ));
        let u64_ty = MirType::semantic(u64_id);
        let dst_ty = MirType::semantic(dst_id);

        let func = ret_fn(
            vec![local(0, u64_ty, true), local(1, dst_ty, true)],
            dst_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        u64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(u64::MAX))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            u64_ty,
                            dst_ty,
                            MirConversionFlavor::Runtime,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: dst_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        let checked = validate(&lir).expect("validate");
        let mut host = ParamFloatHost;
        assert_eq!(
            run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run"),
            Outcome::Returned(vec![Scalar::F64(18_446_744_073_709_551_616.0)])
        );
    }

    // d64 -> saturating<float[0, 4, 3]> invokes saturating round and NaN trap check
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
        let fmt = FloatFormat::new(false, 4, 3).expect("valid format");
        let dst_id = types.intern(Type::PolicyFloat(
            FloatPolicy::Saturating,
            NumericWidth::FloatBits(fmt),
        ));
        let d64_ty = MirType::semantic(d64_id);
        let dst_ty = MirType::semantic(dst_id);
        let func = ret_fn(
            vec![local(0, d64_ty, true), local(1, dst_ty, true)],
            dst_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                            carrier: -250_000_000,
                            scale: 8,
                            bits: 64,
                        })),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            d64_ty,
                            dst_ty,
                            MirConversionFlavor::Runtime,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: dst_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_dec_to_float"));
        assert!(has_import(
            &lir,
            "__faber_rt_v1_param_float_saturating_round"
        ));
        assert!(has_import(&lir, "__faber_rt_v1_trap_float_store"));
    }
}

#[test]
fn i128_to_narrow_param_float_avoids_double_rounding_and_handles_carry_and_sign() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
    use radix_mir::{MirParam, MirParamMode};

    struct ParamFloatHost;
    impl RuntimeHost for ParamFloatHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            _mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, radix_lir::TrapKind> {
            match import.name.as_str() {
                "__faber_rt_v1_param_float_saturating_round" => {
                    let [Scalar::Ptr(_), Scalar::F64(val), Scalar::I32(packed)] = args else {
                        panic!("unexpected args: {args:?}");
                    };
                    let signed = ((packed >> 16) & 1) != 0;
                    let exp = ((packed >> 8) & 0xff) as u8;
                    let mant = (packed & 0xff) as u8;
                    let fmt = FloatFormat::new(signed, exp, mant).expect("valid format");
                    Ok(Some(Scalar::F64(fmt.saturating_round_f64(*val))))
                }
                "__faber_rt_v1_trap_float_store" => Ok(None),
                other => panic!("unexpected import `{other}`"),
            }
        }
    }

    let make_i128_conv_lir = |width: NumericWidth, fmt: FloatFormat| -> radix_lir::Program {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let src_id = types.sized_numeric(Primitive::Int, width);
        let dst_id = types.intern(Type::PolicyFloat(
            FloatPolicy::Saturating,
            NumericWidth::FloatBits(fmt),
        ));
        let src_ty = MirType::semantic(src_id);
        let dst_ty = MirType::semantic(dst_id);
        let mut func = ret_fn(
            vec![local(0, src_ty, false), local(1, dst_ty, true)],
            dst_ty,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(conv(
                        src_ty,
                        dst_ty,
                        MirConversionFlavor::Runtime,
                    )),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: dst_ty,
                },
            })],
            Some(1),
        );
        func.params = vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: src_ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }];
        make_lir(types, interner, func)
    };

    let mut host = ParamFloatHost;
    let f24_unsigned = FloatFormat::new(false, 9, 23).expect("valid format");
    let f24_signed = FloatFormat::new(true, 9, 23).expect("valid format");
    let f52_carry = FloatFormat::new(false, 9, 51).expect("valid format");

    // 2^100 + 2^76 + 1 rounds UP to 2^100 + 2^77 (would double-round down to 2^100 without conditioning)
    let above_mid = (1_i128 << 100) + (1_i128 << 76) + 1;
    let expected_up = ((1_u128 << 100) + (1_u128 << 77)) as f64;
    let lir_u = make_i128_conv_lir(NumericWidth::UnsignedBits(128), f24_unsigned);
    let checked_u = validate(&lir_u).expect("validate u128 -> float[0, 9, 23]");
    assert_eq!(
        run(
            &checked_u,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I128(above_mid)],
            &mut host,
        )
        .expect("run u128"),
        Outcome::Returned(vec![Scalar::F64(expected_up)])
    );

    // Negative -(2^100 + 2^76 + 1) rounds away from zero to -(2^100 + 2^77)
    let lir_s = make_i128_conv_lir(NumericWidth::SignedBits(128), f24_signed);
    let checked_s = validate(&lir_s).expect("validate i128 -> float[1, 9, 23]");
    assert_eq!(
        run(
            &checked_s,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I128(-above_mid)],
            &mut host,
        )
        .expect("run neg i128"),
        Outcome::Returned(vec![Scalar::F64(-expected_up)])
    );

    // u128::MAX into float[0, 9, 51] carries out to exactly 2^128
    let lir_c = make_i128_conv_lir(NumericWidth::UnsignedBits(128), f52_carry);
    let checked_c = validate(&lir_c).expect("validate u128::MAX -> float[0, 9, 51]");
    assert_eq!(
        run(
            &checked_c,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I128(-1)],
            &mut host,
        )
        .expect("run u128::MAX"),
        Outcome::Returned(vec![Scalar::F64(
            340_282_366_920_938_463_463_374_607_431_768_211_456.0
        )])
    );
}

#[test]
fn decimal_convert_prefers_recovery_block_and_handles_inline_recovery_and_status_trap() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};

    struct DecRecoveryHost {
        status: i32,
        next_handle: u64,
        vals: std::collections::HashMap<u64, i64>,
        last_trap_status: Option<i32>,
    }
    impl DecRecoveryHost {
        fn new(status: i32) -> Self {
            Self {
                status,
                next_handle: 0x1000,
                vals: std::collections::HashMap::new(),
                last_trap_status: None,
            }
        }
        fn alloc(&mut self, v: i64) -> u64 {
            let h = self.next_handle;
            self.next_handle += 16;
            self.vals.insert(h, v);
            h
        }
    }
    impl RuntimeHost for DecRecoveryHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            _mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, radix_lir::TrapKind> {
            match import.name.as_str() {
                "__faber_rt_v1_dec_from_text"
                | "__faber_rt_v1_dec_from_int"
                | "__faber_rt_v1_dec_from_float" => {
                    let h = if self.status == 0 { self.alloc(42) } else { 0 };
                    Ok(Some(Scalar::Ptr(h)))
                }
                "__faber_rt_v1_dec_store" => {
                    let h = if self.status == 0 {
                        let Scalar::Ptr(p) = args[1] else {
                            panic!("expected ptr");
                        };
                        p
                    } else {
                        0
                    };
                    Ok(Some(Scalar::Ptr(h)))
                }
                "__faber_rt_v1_dec_to_int" => {
                    Ok(Some(Scalar::I64(if self.status == 0 { 7 } else { 0 })))
                }
                "__faber_rt_v1_numeric_parse_status" => Ok(Some(Scalar::I32(self.status))),
                "__faber_rt_v1_dec_int" => {
                    let [Scalar::Ptr(_), Scalar::I64(v)] = args else {
                        panic!("unexpected dec_int args: {args:?}");
                    };
                    Ok(Some(Scalar::Ptr(self.alloc(*v))))
                }
                "__faber_rt_v1_dec_to_float" => {
                    let [Scalar::Ptr(_), Scalar::Ptr(h), _] = args else {
                        panic!("unexpected dec_to_float args: {args:?}");
                    };
                    Ok(Some(Scalar::F64(*self.vals.get(h).unwrap_or(&-99) as f64)))
                }
                "__faber_rt_v1_trap_conversion_status" => {
                    let [Scalar::Ptr(_), Scalar::I32(s)] = args else {
                        panic!("unexpected trap_conversion_status args: {args:?}");
                    };
                    self.last_trap_status = Some(*s);
                    Err(radix_lir::TrapKind::ConversionFailed)
                }
                other => panic!("unexpected import `{other}`"),
            }
        }
    }

    // 1. Text -> d64 with BOTH recovery AND recovery_block: recovery_block must win
    //    and return 999 (from bb1), never leaving bb1 unreachable.
    {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let str_id = types.intern(Type::Primitive(Primitive::String));
        let d64_id = types.sized_numeric(Primitive::Decimal, NumericWidth::D64);
        let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
        let str_ty = MirType::semantic(str_id);
        let d64_ty = MirType::semantic(d64_id);
        let i64_ty = MirType::semantic(i64_id);
        let bad_sym = interner.intern("\"not-a-dec\"");
        let mut c = conv(str_ty, d64_ty, MirConversionFlavor::Runtime);
        c.recovery = Some(MirOperand::Place(MirPlace::local(MirLocalId(3))));
        c.recovery_block = Some(MirBlockId(1));

        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, str_ty, true),
                local(1, d64_ty, true),
                local(2, i64_ty, true),
                local(3, d64_ty, true),
            ],
            temps: vec![],
            return_ty: i64_ty,
            error_ty: None,
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        stmt(MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: val(
                                0,
                                str_ty,
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::String(
                                    bad_sym,
                                ))),
                            ),
                        }),
                        stmt(MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(3)),
                            value: val(
                                3,
                                d64_ty,
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))),
                            ),
                        }),
                        stmt(MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(c),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: d64_ty,
                            },
                        }),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(2)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: val(
                            1,
                            i64_ty,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(999))),
                        ),
                    })],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(2),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: vec![stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: val(
                            2,
                            i64_ty,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(111))),
                        ),
                    })],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(2),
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
        let checked = validate(&lir).expect("validate text->d64 recovery_block");
        let mut fail_host = DecRecoveryHost::new(4);
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0)],
                &mut fail_host
            )
            .expect("run failure path"),
            Outcome::Returned(vec![Scalar::I64(999)])
        );
        let mut ok_host = DecRecoveryHost::new(0);
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0)],
                &mut ok_host
            )
            .expect("run ok path"),
            Outcome::Returned(vec![Scalar::I64(111)])
        );
    }

    // 2. Int -> d64 with inline recovery `(-1.0)` returns -1.0 when status != 0.
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
        let f64_id = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let d64_id = types.sized_numeric(Primitive::Decimal, NumericWidth::D64);
        let i64_ty = MirType::semantic(i64_id);
        let f64_ty = MirType::semantic(f64_id);
        let d64_ty = MirType::semantic(d64_id);
        let mut c = conv(i64_ty, d64_ty, MirConversionFlavor::Runtime);
        c.recovery = Some(MirOperand::Place(MirPlace::local(MirLocalId(3))));

        let func = ret_fn(
            vec![
                local(0, i64_ty, true),
                local(1, d64_ty, true),
                local(2, f64_ty, true),
                local(3, d64_ty, true),
            ],
            f64_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        i64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                            92_233_720_369,
                        ))),
                    ),
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(3)),
                    value: val(
                        1,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(c),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: d64_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            d64_ty,
                            f64_ty,
                            MirConversionFlavor::Runtime,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        return_ty: f64_ty,
                    },
                }),
            ],
            Some(2),
        );
        let lir = make_lir(types, interner, func);
        assert!(!has_import(&lir, "__faber_rt_v1_trap_conversion_status"));
        let checked = validate(&lir).expect("validate int->d64 inline recovery");
        let mut host = DecRecoveryHost::new(4);
        assert_eq!(
            run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host)
                .expect("run inline recovery"),
            Outcome::Returned(vec![Scalar::F64(-1.0)])
        );
    }

    // 3. Decimal -> i64 WITHOUT recovery routes through trap_conversion_status.
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
        let d64_id = types.sized_numeric(Primitive::Decimal, NumericWidth::D64);
        let i64_ty = MirType::semantic(i64_id);
        let d64_ty = MirType::semantic(d64_id);
        let func = ret_fn(
            vec![local(0, d64_ty, true), local(1, i64_ty, true)],
            i64_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(100))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv(
                            d64_ty,
                            i64_ty,
                            MirConversionFlavor::Runtime,
                        )),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: i64_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_trap_conversion_status"));
        let checked = validate(&lir).expect("validate d64->i64 status trap");
        let mut host = DecRecoveryHost::new(4);
        assert_eq!(
            run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host)
                .expect("run status trap"),
            Outcome::Trapped {
                kind: radix_lir::TrapKind::ConversionFailed,
                site: 0,
            }
        );
        assert_eq!(host.last_trap_status, Some(4));
    }

    // 4. Decimal -> i64 WITH inline recovery `(-7)` returns -7 on status != 0.
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
        let d64_id = types.sized_numeric(Primitive::Decimal, NumericWidth::D64);
        let i64_ty = MirType::semantic(i64_id);
        let d64_ty = MirType::semantic(d64_id);
        let mut c = conv(d64_ty, i64_ty, MirConversionFlavor::Runtime);
        c.recovery = Some(MirOperand::Constant(MirConstant::Int(-7)));
        let func = ret_fn(
            vec![local(0, d64_ty, true), local(1, i64_ty, true)],
            i64_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        d64_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(100))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(c),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: i64_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        let checked = validate(&lir).expect("validate d64->i64 inline recovery");
        let mut host = DecRecoveryHost::new(4);
        assert_eq!(
            run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host)
                .expect("run d64->i64 recovery"),
            Outcome::Returned(vec![Scalar::I64(-7)])
        );
    }
}

#[test]
fn interval_new_narrows_i128_bounds_to_i64() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i128_id = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128));
    let step_id = types.intern_index(IndexExpr::Literal(1));
    let range_ty = MirType::semantic(types.intern(Type::Range(i128_id, step_id)));
    let i128_ty = MirType::semantic(i128_id);
    let func = ret_fn(
        vec![
            local(0, i128_ty, true),
            local(1, i128_ty, true),
            local(2, range_ty, true),
        ],
        range_ty,
        vec![
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: val(
                    0,
                    i128_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(i64::MIN))),
                ),
            }),
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: val(
                    1,
                    i128_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(i64::MAX - 1))),
                ),
            }),
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(2)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Interval { inclusive: true },
                    ty: range_ty,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(MirLocalId(
                            0,
                        )))),
                        MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(MirLocalId(
                            1,
                        )))),
                    ]),
                },
            }),
        ],
        Some(2),
    );
    let lir = make_lir(types, interner, func);
    validate(&lir).expect("interval_new with i128 bounds must validate");
    assert!(has_import(&lir, "__faber_rt_v1_interval_new"));
}
