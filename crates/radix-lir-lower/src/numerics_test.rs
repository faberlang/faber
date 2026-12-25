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
                        intrinsic: MirIntrinsic::Convert({
                            let mut c = conv(inf_ty, int_ty, MirConversionFlavor::Runtime);
                            c.store = Some(radix_hir::HirStoreSite {
                                kind: radix_hir::HirStoreKind::Declaration,
                                slot: None,
                                inferred_from: None,
                                inferred_text: None,
                            });
                            c
                        }),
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
                        intrinsic: MirIntrinsic::Convert({
                            let mut c = conv(inf_ty, i32_ty, MirConversionFlavor::Runtime);
                            c.store = Some(radix_hir::HirStoreSite {
                                kind: radix_hir::HirStoreKind::Declaration,
                                slot: None,
                                inferred_from: None,
                                inferred_text: None,
                            });
                            c
                        }),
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
            text.contains("does not fit in `i32`") && text.contains("(integer overflow)"),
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

// ---------------------------------------------------------------------------
// Wave 7A: `inf` store policies, `valor -> inf`, `inf <-> bytes/list<b8>`,
// `inf -> BoundedAscii via hex`, recovery/error channels, and `list<u64>.sum() -> inf`.
// ---------------------------------------------------------------------------

struct Wave7InfHost {
    infs: Vec<i128>,
    parse_status: i32,
    last_trap_suffix: Option<String>,
    last_trap_status: Option<i32>,
    last_trap_msg: Option<String>,
    values: Vec<Option<i128>>,
    bytes_bufs: Vec<Vec<u8>>,
    lists: Vec<Vec<i64>>,
}

impl Wave7InfHost {
    fn new() -> Self {
        Self {
            infs: Vec::new(),
            parse_status: 0,
            last_trap_suffix: None,
            last_trap_status: None,
            last_trap_msg: None,
            values: Vec::new(),
            bytes_bufs: Vec::new(),
            lists: Vec::new(),
        }
    }

    fn alloc_inf(&mut self, v: i128) -> u64 {
        let id = self.infs.len() as u64 + 0x1000;
        self.infs.push(v);
        id
    }

    fn get_inf(&self, ptr: u64) -> i128 {
        self.infs[(ptr - 0x1000) as usize]
    }

    fn read_raw_utf8(mem: &radix_lir_oracle::OracleMemory, ptr: u64, len: i64) -> String {
        let bytes = mem.read(ptr, len as usize).expect("valid utf8 bytes");
        String::from_utf8(bytes.to_vec()).expect("utf8")
    }

    fn read_len_prefixed_bytes(mem: &radix_lir_oracle::OracleMemory, ptr: u64) -> Vec<u8> {
        let len_bytes = mem.read(ptr, 8).expect("len bytes");
        let len = i64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
        mem.read(ptr + 8, len).expect("payload bytes").to_vec()
    }

    fn write_len_prefixed_bytes(mem: &mut radix_lir_oracle::OracleMemory, data: &[u8]) -> u64 {
        let total = 8 + data.len();
        let ptr = mem.alloc_bytes(total, 8);
        mem.write(ptr, &(data.len() as i64).to_le_bytes())
            .expect("store len");
        mem.write(ptr + 8, data).expect("store bytes");
        ptr
    }

    fn encode_twos_complement(val: i128, big_endian: bool) -> Vec<u8> {
        let mut le = val.to_le_bytes().to_vec();
        while le.len() > 1 {
            let last = *le.last().unwrap();
            let prev = le[le.len() - 2];
            if (last == 0 && (prev & 0x80) == 0) || (last == 0xff && (prev & 0x80) != 0) {
                le.pop();
            } else {
                break;
            }
        }
        if big_endian {
            le.reverse();
        }
        le
    }

    fn decode_twos_complement(bytes: &[u8], big_endian: bool) -> i128 {
        if bytes.is_empty() {
            return 0;
        }
        let mut le = bytes.to_vec();
        if big_endian {
            le.reverse();
        }
        let fill = if (*le.last().unwrap() & 0x80) != 0 {
            0xff
        } else {
            0x00
        };
        while le.len() < 16 {
            le.push(fill);
        }
        let mut arr = [0u8; 16];
        arr.copy_from_slice(&le[..16]);
        i128::from_le_bytes(arr)
    }
}

impl radix_lir_oracle::RuntimeHost for Wave7InfHost {
    fn call_import(
        &mut self,
        import: &radix_lir::Import,
        args: &[radix_lir::semantics::Scalar],
        mem: &mut radix_lir_oracle::OracleMemory,
    ) -> Result<Option<radix_lir::semantics::Scalar>, radix_lir::TrapKind> {
        use radix_lir::semantics::Scalar;
        match import.name.as_str() {
            "__faber_rt_v1_arena_alloc" => {
                let [Scalar::Ptr(_), Scalar::I64(size), Scalar::I64(align)] = args else {
                    panic!("bad arena_alloc args: {args:?}");
                };
                Ok(Some(Scalar::Ptr(
                    mem.alloc_bytes(*size as usize, *align as usize),
                )))
            }
            "__faber_rt_v1_inf_int" => {
                let [Scalar::Ptr(_), Scalar::I64(v)] = args else {
                    panic!("bad inf_int args: {args:?}");
                };
                Ok(Some(Scalar::Ptr(self.alloc_inf(i128::from(*v)))))
            }
            "__faber_rt_v1_inf_wide" => {
                let [Scalar::Ptr(_), Scalar::I64(lo), Scalar::I64(hi)] = args else {
                    panic!("bad inf_wide args: {args:?}");
                };
                let v = ((*hi as i128) << 64) | ((*lo as u64) as i128);
                Ok(Some(Scalar::Ptr(self.alloc_inf(v))))
            }
            "__faber_rt_v1_inf_digits" => {
                let [Scalar::Ptr(_), Scalar::Ptr(txt_ptr)] = args else {
                    panic!("bad inf_digits args: {args:?}");
                };
                let bytes = Self::read_len_prefixed_bytes(mem, *txt_ptr);
                let s = String::from_utf8(bytes).expect("digits utf8");
                let v = s.parse::<i128>().expect("digits i128");
                Ok(Some(Scalar::Ptr(self.alloc_inf(v))))
            }
            "__faber_rt_v1_inf_binary" => {
                let [
                    Scalar::Ptr(_),
                    Scalar::Ptr(a),
                    Scalar::Ptr(b),
                    Scalar::I32(op),
                ] = args
                else {
                    panic!("bad inf_binary args: {args:?}");
                };
                let lhs = self.get_inf(*a);
                let rhs = self.get_inf(*b);
                let out = match *op {
                    0 => lhs + rhs,
                    1 => lhs - rhs,
                    2 => lhs * rhs,
                    3 => lhs.div_euclid(rhs),
                    4 => lhs.rem_euclid(rhs),
                    _ => panic!("unexpected op {op}"),
                };
                Ok(Some(Scalar::Ptr(self.alloc_inf(out))))
            }
            "__faber_rt_v1_inf_shift" => {
                let [
                    Scalar::Ptr(_),
                    Scalar::Ptr(a),
                    Scalar::Ptr(b),
                    Scalar::I32(dir),
                ] = args
                else {
                    panic!("bad inf_shift args: {args:?}");
                };
                let v = self.get_inf(*a);
                let c = self.get_inf(*b) as u32;
                let out = if *dir == 0 {
                    v.checked_shl(c).unwrap_or(0)
                } else {
                    v.checked_shr(c).unwrap_or(0)
                };
                Ok(Some(Scalar::Ptr(self.alloc_inf(out))))
            }
            "__faber_rt_v1_inf_compare" => {
                let [Scalar::Ptr(_), Scalar::Ptr(a), Scalar::Ptr(b)] = args else {
                    panic!("bad inf_compare args: {args:?}");
                };
                let ord = self.get_inf(*a).cmp(&self.get_inf(*b));
                Ok(Some(Scalar::I32(match ord {
                    std::cmp::Ordering::Less => -1,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                })))
            }
            "__faber_rt_v1_inf_negative" => {
                let [Scalar::Ptr(_), Scalar::Ptr(a)] = args else {
                    panic!("bad inf_negative args: {args:?}");
                };
                Ok(Some(Scalar::I8(i8::from(self.get_inf(*a) < 0))))
            }
            "__faber_rt_v1_inf_to_int" => {
                let [
                    Scalar::Ptr(_),
                    Scalar::Ptr(a),
                    Scalar::I64(lo),
                    Scalar::I64(hi),
                ] = args
                else {
                    panic!("bad inf_to_int args: {args:?}");
                };
                let v = self.get_inf(*a);
                if v >= i128::from(*lo) && v <= i128::from(*hi) {
                    self.parse_status = 0;
                    Ok(Some(Scalar::I64(v as i64)))
                } else {
                    self.parse_status = 6;
                    Ok(Some(Scalar::I64(0)))
                }
            }
            "__faber_rt_v1_inf_to_u64" => {
                let [Scalar::Ptr(_), Scalar::Ptr(a)] = args else {
                    panic!("bad inf_to_u64 args: {args:?}");
                };
                let v = self.get_inf(*a);
                if let Ok(u) = u64::try_from(v) {
                    self.parse_status = 0;
                    Ok(Some(Scalar::I64(u.cast_signed())))
                } else {
                    self.parse_status = 6;
                    Ok(Some(Scalar::I64(0)))
                }
            }
            "__faber_rt_v1_inf_from_float" => {
                let [Scalar::Ptr(_), Scalar::F64(f), Scalar::I32(_mode)] = args else {
                    panic!("bad inf_from_float args: {args:?}");
                };
                if !f.is_finite() {
                    self.parse_status = 7;
                    Ok(Some(Scalar::Ptr(0)))
                } else {
                    self.parse_status = 0;
                    Ok(Some(Scalar::Ptr(self.alloc_inf(f.trunc() as i128))))
                }
            }
            "__faber_rt_v1_inf_parse" => {
                let [Scalar::Ptr(_), Scalar::Ptr(txt_ptr), Scalar::I32(radix)] = args else {
                    panic!("bad inf_parse args: {args:?}");
                };
                let s = String::from_utf8(Self::read_len_prefixed_bytes(mem, *txt_ptr)).unwrap();
                match i128::from_str_radix(&s, *radix as u32) {
                    Ok(v) => {
                        self.parse_status = 0;
                        Ok(Some(Scalar::Ptr(self.alloc_inf(v))))
                    }
                    Err(_) => {
                        self.parse_status = 1;
                        Ok(Some(Scalar::Ptr(0)))
                    }
                }
            }
            "__faber_rt_v1_inf_unbox" => {
                let [Scalar::Ptr(_), Scalar::Ptr(vp)] = args else {
                    panic!("bad inf_unbox args: {args:?}");
                };
                if *vp == 0 {
                    return Ok(Some(Scalar::Ptr(0)));
                }
                match self.values[(*vp - 0x4000) as usize] {
                    Some(v) => Ok(Some(Scalar::Ptr(self.alloc_inf(v)))),
                    None => Ok(Some(Scalar::Ptr(0))),
                }
            }
            "__faber_rt_v1_inf_to_bytes" => {
                let [Scalar::Ptr(_), Scalar::Ptr(p), Scalar::I32(be)] = args else {
                    panic!("bad inf_to_bytes args: {args:?}");
                };
                let data = Self::encode_twos_complement(self.get_inf(*p), *be != 0);
                let ptr = Self::write_len_prefixed_bytes(mem, &data);
                self.bytes_bufs.push(data);
                Ok(Some(Scalar::Ptr(ptr)))
            }
            "__faber_rt_v1_inf_from_bytes" => {
                let [Scalar::Ptr(_), Scalar::Ptr(bp), Scalar::I32(be)] = args else {
                    panic!("bad inf_from_bytes args: {args:?}");
                };
                let data = Self::read_len_prefixed_bytes(mem, *bp);
                let v = Self::decode_twos_complement(&data, *be != 0);
                Ok(Some(Scalar::Ptr(self.alloc_inf(v))))
            }
            "__faber_rt_v1_array_new" => {
                let [Scalar::Ptr(_), Scalar::I32(_kind)] = args else {
                    panic!("bad array_new args: {args:?}");
                };
                let id = self.lists.len() as u64 + 0x7000;
                self.lists.push(Vec::new());
                Ok(Some(Scalar::Ptr(id)))
            }
            "__faber_rt_v1_array_push" => {
                let [Scalar::Ptr(_), Scalar::Ptr(arr), Scalar::I64(elem)] = args else {
                    panic!("bad array_push args: {args:?}");
                };
                self.lists[(*arr - 0x7000) as usize].push(*elem);
                Ok(Some(Scalar::Ptr(*arr)))
            }
            "__faber_rt_v1_array_length" => {
                let [Scalar::Ptr(_), Scalar::Ptr(arr)] = args else {
                    panic!("bad array_length args: {args:?}");
                };
                Ok(Some(Scalar::I64(
                    self.lists[(*arr - 0x7000) as usize].len() as i64,
                )))
            }
            "__faber_rt_v1_array_get" => {
                let [Scalar::Ptr(_), Scalar::Ptr(arr), Scalar::I64(idx)] = args else {
                    panic!("bad array_get args: {args:?}");
                };
                Ok(Some(Scalar::I64(
                    self.lists[(*arr - 0x7000) as usize][*idx as usize],
                )))
            }
            "__faber_rt_v1_numeric_parse_status" => Ok(Some(Scalar::I32(self.parse_status))),
            "__faber_rt_v1_inf_trap_store" => {
                let [
                    Scalar::Ptr(_),
                    Scalar::Ptr(_),
                    Scalar::Ptr(s_ptr),
                    Scalar::I64(s_len),
                    Scalar::I8(_),
                ] = args
                else {
                    panic!("bad inf_trap_store args: {args:?}");
                };
                self.last_trap_suffix = Some(Self::read_raw_utf8(mem, *s_ptr, *s_len));
                Ok(None)
            }
            "__faber_rt_v1_trap_conversion_status" => {
                let [Scalar::Ptr(_), Scalar::I32(status)] = args else {
                    panic!("bad trap_conversion_status args: {args:?}");
                };
                self.last_trap_status = Some(*status);
                Ok(None)
            }
            "__faber_rt_v1_trap" => {
                let [Scalar::Ptr(_), Scalar::Ptr(msg_ptr), Scalar::I32(_kind)] = args else {
                    panic!("bad trap args: {args:?}");
                };
                let bytes = Self::read_len_prefixed_bytes(mem, *msg_ptr);
                self.last_trap_msg = Some(String::from_utf8(bytes).unwrap());
                Ok(None)
            }
            other => panic!("unexpected import `{other}` in Wave7InfHost"),
        }
    }
}

fn roundtrip_and_run_wave7(
    lir: &radix_lir::Program,
    args: &[radix_lir::semantics::Scalar],
    host: &mut Wave7InfHost,
) -> radix_lir_oracle::Outcome {
    let encoded = radix_lir::sexp::encode(lir).to_string_pretty();
    let decoded = radix_lir::sexp::decode(&encoded).expect("decode schema-1 LIR");
    let checked = validate(&decoded).expect("validate decoded LIR");
    radix_lir_oracle::run(&checked, radix_lir::FuncId(0), args, host).expect("run decoded LIR")
}

fn make_inf_convert_lir(
    digits: &str,
    dst_ty_fn: fn(&mut TypeTable) -> radix_types::TypeId,
    slot_name: Option<&str>,
) -> radix_lir::Program {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let dst_id = dst_ty_fn(&mut types);
    let inf_ty = MirType::semantic(inf_id);
    let dst_ty = MirType::semantic(dst_id);
    let mut c = conv(inf_ty, dst_ty, MirConversionFlavor::Runtime);
    if let Some(name) = slot_name {
        let slot = (!name.is_empty()).then(|| interner.intern(name));
        c.store = Some(radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::Declaration,
            slot,
            inferred_from: None,
            inferred_text: None,
        });
    }
    let func = ret_fn(
        vec![local(0, inf_ty, true), local(1, dst_ty, true)],
        dst_ty,
        vec![
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: val(
                    0,
                    inf_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(digits.into()))),
                ),
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(c),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: dst_ty,
                },
            }),
        ],
        Some(1),
    );
    make_lir(types, interner, func)
}

#[test]
fn wave7_inf_wrapping_saturating_and_non_native_store_policies_execute() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::Outcome;
    use radix_types::IntPolicy;

    let run_case = |digits: &str, dst_ty_fn: fn(&mut TypeTable) -> radix_types::TypeId| -> i64 {
        let lir = make_inf_convert_lir(digits, dst_ty_fn, None);
        let mut host = Wave7InfHost::new();
        match roundtrip_and_run_wave7(&lir, &[Scalar::Ptr(0)], &mut host) {
            Outcome::Returned(vals) => match vals[0] {
                Scalar::I8(v) => i64::from(v),
                Scalar::I16(v) => i64::from(v),
                Scalar::I32(v) => i64::from(v),
                Scalar::I64(v) => v,
                other => panic!("unexpected scalar {other:?}"),
            },
            other => panic!("expected return for {digits}, got {other:?}"),
        }
    };

    assert_eq!(
        run_case("300", |t| t.intern(Type::ModularWord(NumericWidth::U8))) as u8,
        44
    );
    assert_eq!(
        run_case("-5", |t| t.intern(Type::ModularWord(NumericWidth::U8))) as u8,
        251
    );
    assert_eq!(
        run_case("300", |t| t.intern(Type::SaturatingWord(NumericWidth::U8))) as u8,
        255
    );
    assert_eq!(
        run_case("-5", |t| t.intern(Type::SaturatingWord(NumericWidth::U8))) as u8,
        0
    );
    assert_eq!(
        run_case("200", |t| t
            .intern(Type::ModularWord(NumericWidth::UnsignedBits(6)))) as u8,
        8
    );
    assert_eq!(
        run_case("200", |t| t
            .intern(Type::ModularWord(NumericWidth::SignedBits(4)))) as i8,
        -8
    );
    assert_eq!(
        run_case("-200", |t| t
            .intern(Type::ModularWord(NumericWidth::SignedBits(4)))) as i8,
        -8
    );
    assert_eq!(
        run_case("200", |t| t
            .intern(Type::SaturatingWord(NumericWidth::UnsignedBits(6)))) as u8,
        63
    );
    assert_eq!(
        run_case("200", |t| t
            .intern(Type::SaturatingWord(NumericWidth::SignedBits(4)))) as i8,
        7
    );
    assert_eq!(
        run_case("-200", |t| t
            .intern(Type::SaturatingWord(NumericWidth::SignedBits(4)))) as i8,
        -8
    );
    assert_eq!(
        run_case("305", |t| t.intern(Type::RangedInt {
            policy: IntPolicy::Wrapping,
            width: NumericWidth::U16,
            lo: 0,
            hi: 99
        })) as u16,
        5
    );
    assert_eq!(
        run_case("305", |t| t.intern(Type::RangedInt {
            policy: IntPolicy::Saturating,
            width: NumericWidth::U16,
            lo: 0,
            hi: 99
        })) as u16,
        99
    );
}

#[test]
fn wave7_inf_ranged_u64_high_and_explicit_narrowing_traps_execute() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::Outcome;
    use radix_types::IntPolicy;

    let lir = make_inf_convert_lir(
        "9223372036854775807",
        |t| {
            t.intern(Type::RangedInt {
                policy: IntPolicy::Trapping,
                width: NumericWidth::U64,
                lo: 9_223_372_036_854_775_808,
                hi: 18_446_744_073_709_551_615,
            })
        },
        Some("value"),
    );
    let mut host = Wave7InfHost::new();
    let outcome = roundtrip_and_run_wave7(&lir, &[Scalar::Ptr(0)], &mut host);
    assert!(matches!(
        outcome,
        Outcome::Trapped {
            kind: radix_lir::TrapKind::StoreOverflow,
            ..
        }
    ));
    let suffix = host.last_trap_suffix.expect("store trap suffix");
    assert!(
        suffix.contains("trapping<u64, 9223372036854775808‥18446744073709551616>"),
        "unexpected suffix: {suffix}"
    );

    let lir = make_inf_convert_lir(
        "128",
        |t| t.sized_numeric(Primitive::Int, NumericWidth::I8),
        None,
    );
    let mut host = Wave7InfHost::new();
    let outcome = roundtrip_and_run_wave7(&lir, &[Scalar::Ptr(0)], &mut host);
    assert!(matches!(
        outcome,
        Outcome::Trapped {
            kind: radix_lir::TrapKind::ConversionFailed,
            ..
        }
    ));
    assert_eq!(host.last_trap_status, Some(6));
}

#[test]
fn wave7_valor_float_text_to_inf_recovery_and_error_channels_execute() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::Outcome;

    // 1. `valor ↦ inf ⊥ (-1)`: integer unboxes, non-integer recovers to -1
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let val_id = types.intern(Type::Primitive(Primitive::Value));
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let val_ty = MirType::semantic(val_id);
        let inf_ty = MirType::semantic(inf_id);
        let mut c = conv(val_ty, inf_ty, MirConversionFlavor::Runtime);
        c.recovery = Some(MirOperand::Constant(MirConstant::Int(-1)));
        let mut func = ret_fn(
            vec![local(0, val_ty, true), local(1, inf_ty, true)],
            inf_ty,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(c),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: inf_ty,
                },
            })],
            Some(1),
        );
        func.params.push(radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            ty: val_ty,
            mode: radix_mir::MirParamMode::Owned,
            span: Span::default(),
        });
        let lir = make_lir(types, interner, func);

        let mut host = Wave7InfHost::new();
        host.values.push(Some(18_446_744_073_709_551_616));
        host.values.push(None);
        let ok = roundtrip_and_run_wave7(&lir, &[Scalar::Ptr(0), Scalar::Ptr(0x4000)], &mut host);
        let Outcome::Returned(vals) = ok else {
            panic!("expected return, got {ok:?}");
        };
        let Scalar::Ptr(ptr) = vals[0] else {
            panic!("expected ptr");
        };
        assert_eq!(host.get_inf(ptr), 18_446_744_073_709_551_616);

        let fb = roundtrip_and_run_wave7(&lir, &[Scalar::Ptr(0), Scalar::Ptr(0x4001)], &mut host);
        let Outcome::Returned(vals) = fb else {
            panic!("expected return, got {fb:?}");
        };
        let Scalar::Ptr(ptr) = vals[0] else {
            panic!("expected ptr");
        };
        assert_eq!(host.get_inf(ptr), -1);
    }

    // 2. `valor ↦ inf` with `textus` error channel returns Err("value to integer conversion failed")
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let val_id = types.intern(Type::Primitive(Primitive::Value));
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let str_id = types.intern(Type::Primitive(Primitive::String));
        let val_ty = MirType::semantic(val_id);
        let inf_ty = MirType::semantic(inf_id);
        let str_ty = MirType::semantic(str_id);
        let mut func = ret_fn(
            vec![local(0, val_ty, true), local(1, inf_ty, true)],
            inf_ty,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(conv(
                        val_ty,
                        inf_ty,
                        MirConversionFlavor::Runtime,
                    )),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: inf_ty,
                },
            })],
            Some(1),
        );
        func.params.push(radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            ty: val_ty,
            mode: radix_mir::MirParamMode::Owned,
            span: Span::default(),
        });
        func.error_ty = Some(str_ty);
        let lir = make_lir(types, interner, func);
        let encoded = radix_lir::sexp::encode(&lir).to_string_pretty();
        let decoded = radix_lir::sexp::decode(&encoded).expect("decode");
        validate(&decoded).expect("validate decoded error-channel LIR");
        assert!(has_import(&decoded, "__faber_rt_v1_inf_unbox"));
        let has_msg = decoded.data.iter().any(|obj| {
            obj.bytes.len() > 8
                && std::str::from_utf8(&obj.bytes[8..]) == Ok("value to integer conversion failed")
        });
        assert!(
            has_msg,
            "expected `value to integer conversion failed` data object in:\n{encoded}"
        );
        let has_err_ret = decoded.functions[0].blocks.iter().any(|b| {
            b.hint == radix_lir::BlockHint::Cold
                && matches!(&b.term, radix_lir::Term::Return { vals } if vals.len() == 2)
        });
        assert!(
            has_err_ret,
            "expected cold error return block in:\n{encoded}"
        );
    }

    // 3. `float ↦ inf via trunc ⊥ 42`: NaN -> 42, -2.9 -> -2
    {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let trunc_sym = interner.intern("trunc");
        let f64_id = types.intern(Type::Primitive(Primitive::Float));
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let f64_ty = MirType::semantic(f64_id);
        let inf_ty = MirType::semantic(inf_id);
        let mut c = conv(f64_ty, inf_ty, MirConversionFlavor::Runtime);
        c.params = vec![trunc_sym];
        c.recovery = Some(MirOperand::Constant(MirConstant::Int(42)));
        let mut func = ret_fn(
            vec![local(0, f64_ty, true), local(1, inf_ty, true)],
            inf_ty,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(c),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: inf_ty,
                },
            })],
            Some(1),
        );
        func.params.push(radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f64_ty,
            mode: radix_mir::MirParamMode::Owned,
            span: Span::default(),
        });
        let lir = make_lir(types, interner, func);
        let mut host = Wave7InfHost::new();
        let nan_out =
            roundtrip_and_run_wave7(&lir, &[Scalar::Ptr(0), Scalar::F64(f64::NAN)], &mut host);
        let Outcome::Returned(vals) = nan_out else {
            panic!("expected return");
        };
        let Scalar::Ptr(p) = vals[0] else {
            panic!("ptr")
        };
        assert_eq!(host.get_inf(p), 42);

        let neg_out =
            roundtrip_and_run_wave7(&lir, &[Scalar::Ptr(0), Scalar::F64(-2.9)], &mut host);
        let Outcome::Returned(vals) = neg_out else {
            panic!("expected return");
        };
        let Scalar::Ptr(p) = vals[0] else {
            panic!("ptr")
        };
        assert_eq!(host.get_inf(p), -2);
    }
}

#[test]
fn wave7_inf_bytes_list_roundtrip_and_ascii_hex_handoff() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::Outcome;

    // 1. `inf -> list<b8> via be -> inf via be` round-trip for -129 (`[0xff, 0x7f]`)
    {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let be_sym = interner.intern("be");
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let b8_id = types.intern(Type::Bits(BitsWidth::B8));
        let list_b8_id = types.intern(Type::Array(b8_id));
        let inf_ty = MirType::semantic(inf_id);
        let list_b8_ty = MirType::semantic(list_b8_id);
        let mut to_be = conv(inf_ty, list_b8_ty, MirConversionFlavor::Runtime);
        to_be.params = vec![be_sym];
        let mut from_be = conv(list_b8_ty, inf_ty, MirConversionFlavor::Runtime);
        from_be.params = vec![be_sym];
        let func = ret_fn(
            vec![
                local(0, inf_ty, true),
                local(1, list_b8_ty, true),
                local(2, inf_ty, true),
            ],
            inf_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        inf_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-129))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(to_be),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: list_b8_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(from_be),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        return_ty: inf_ty,
                    },
                }),
            ],
            Some(2),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_inf_to_bytes"));
        assert!(has_import(&lir, "__faber_rt_v1_inf_from_bytes"));
        let mut host = Wave7InfHost::new();
        let out = roundtrip_and_run_wave7(&lir, &[Scalar::Ptr(0)], &mut host);
        let Outcome::Returned(vals) = out else {
            panic!("expected return, got {out:?}");
        };
        let Scalar::Ptr(p) = vals[0] else {
            panic!("ptr")
        };
        assert_eq!(host.get_inf(p), -129);
        assert_eq!(host.lists[0], vec![0xff, 0x7f]);
    }

    // 2. `inf -> ascii[17] via hex` hands off to `extra_converts::xconv_pack_ascii`
    {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let hex_sym = interner.intern("hex");
        let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let cap17 = types.intern_index(IndexExpr::Literal(17));
        let ascii17_id = types.intern(Type::BoundedAscii { capacity: cap17 });
        let inf_ty = MirType::semantic(inf_id);
        let ascii17_ty = MirType::semantic(ascii17_id);
        let mut c = conv(inf_ty, ascii17_ty, MirConversionFlavor::Runtime);
        c.params = vec![hex_sym];
        let func = ret_fn(
            vec![local(0, inf_ty, true), local(1, ascii17_ty, true)],
            ascii17_ty,
            vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: val(
                        0,
                        inf_ty,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                            "18446744073709551616".into(),
                        ))),
                    ),
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(c),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: ascii17_ty,
                    },
                }),
            ],
            Some(1),
        );
        let lir = make_lir(types, interner, func);
        assert!(has_import(&lir, "__faber_rt_v1_inf_pack"));
    }
}

#[test]
fn wave7_u64_list_sum_returning_inf_uses_wide_sum() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u64_id = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let list_u64_id = types.intern(Type::Array(u64_id));
    let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let list_u64_ty = MirType::semantic(list_u64_id);
    let inf_ty = MirType::semantic(inf_id);
    let mut func = ret_fn(
        vec![local(0, list_u64_ty, true), local(1, inf_ty, true)],
        inf_ty,
        vec![stmt(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                return_ty: inf_ty,
            },
        })],
        Some(1),
    );
    func.params.push(radix_mir::MirParam {
        local: MirLocalId(0),
        name: None,
        ty: list_u64_ty,
        mode: radix_mir::MirParamMode::Owned,
        span: Span::default(),
    });
    let lir = make_lir(types, interner, func);
    assert!(has_import(&lir, "__faber_rt_v1_array_sum_wide"));
    assert!(has_import(&lir, "__faber_rt_v1_wide_hi"));
    assert!(has_import(&lir, "__faber_rt_v1_inf_wide"));
}

#[test]
fn wave7_trapping_inf_to_u8_no_double_trunc_and_nonzero_saturating_range_execute() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::Outcome;
    use radix_types::IntPolicy;

    let run_inf_to = |digits: &str,
                      dst_ty_fn: fn(&mut TypeTable) -> radix_types::TypeId,
                      is_store: bool|
     -> (Outcome, Wave7InfHost) {
        let lir = make_inf_convert_lir(digits, dst_ty_fn, is_store.then_some(""));
        // Assert no invalid same-width `Trunc` (`Ty::I8 -> Ty::I8`, etc.) exists anywhere.
        for f in &lir.functions {
            for b in &f.blocks {
                for inst in &b.insts {
                    if let radix_lir::Op::Convert {
                        op: radix_lir::ConvertOp::Trunc,
                        src,
                        dst,
                    } = &inst.op
                    {
                        let src_ty = f
                            .blocks
                            .iter()
                            .flat_map(|bb| bb.insts.iter())
                            .flat_map(|i| i.results.iter())
                            .find(|(id, _)| id == src)
                            .map(|(_, ty)| *ty);
                        assert_ne!(
                            src_ty,
                            Some(*dst),
                            "found invalid same-width Trunc({dst:?} -> {dst:?})"
                        );
                    }
                }
            }
        }
        let mut host = Wave7InfHost::new();
        let out = roundtrip_and_run_wave7(&lir, &[Scalar::Ptr(0)], &mut host);
        (out, host)
    };

    // 1. Trapping `inf -> u8`: in-range 200 succeeds without double Trunc; 300 traps.
    let (ok_out, _) = run_inf_to(
        "200",
        |t| t.sized_numeric(Primitive::Int, NumericWidth::U8),
        false,
    );
    assert_eq!(
        ok_out,
        Outcome::Returned(vec![Scalar::I8(200u8.cast_signed())])
    );

    let (trap_out, host) = run_inf_to(
        "300",
        |t| t.sized_numeric(Primitive::Int, NumericWidth::U8),
        false,
    );
    assert!(matches!(
        trap_out,
        Outcome::Trapped {
            kind: radix_lir::TrapKind::ConversionFailed,
            ..
        }
    ));
    assert_eq!(host.last_trap_status, Some(6));

    let (store_trap_out, store_host) = run_inf_to(
        "300",
        |t| t.sized_numeric(Primitive::Int, NumericWidth::U8),
        true,
    );
    assert!(matches!(
        store_trap_out,
        Outcome::Trapped {
            kind: radix_lir::TrapKind::StoreOverflow,
            ..
        }
    ));
    assert!(
        store_host
            .last_trap_suffix
            .as_deref()
            .is_some_and(|s| s.contains("u8")),
        "unexpected suffix: {:?}",
        store_host.last_trap_suffix
    );

    // 2. Non-zero-straddling saturating ranges clamp to the nearer bound (not chosen by sign).
    let (pos_clamp, _) = run_inf_to(
        "5",
        |t| {
            t.intern(Type::RangedInt {
                policy: IntPolicy::Saturating,
                width: NumericWidth::I32,
                lo: 10,
                hi: 20,
            })
        },
        false,
    );
    assert_eq!(pos_clamp, Outcome::Returned(vec![Scalar::I32(10)]));

    let (neg_clamp, _) = run_inf_to(
        "-5",
        |t| {
            t.intern(Type::RangedInt {
                policy: IntPolicy::Saturating,
                width: NumericWidth::I32,
                lo: -20,
                hi: -10,
            })
        },
        false,
    );
    assert_eq!(neg_clamp, Outcome::Returned(vec![Scalar::I32(-10)]));
}

fn make_param_binop_lir(
    types: TypeTable,
    lhs_ty: MirType,
    dst_ty: MirType,
    op: MirBinOp,
    rhs: MirOperand,
) -> radix_lir::Program {
    let mut params = vec![radix_mir::MirParam {
        local: MirLocalId(0),
        name: None,
        ty: lhs_ty,
        mode: radix_mir::MirParamMode::Owned,
        span: Span::default(),
    }];
    let mut locals = vec![local(0, lhs_ty, false)];
    let rhs_op = match rhs {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(1)),
            ..
        }) => {
            params.push(radix_mir::MirParam {
                local: MirLocalId(1),
                name: None,
                ty: lhs_ty,
                mode: radix_mir::MirParamMode::Owned,
                span: Span::default(),
            });
            locals.push(local(1, lhs_ty, false));
            rhs
        }
        other => other,
    };
    let out_id = MirLocalId(2);
    locals.push(local(2, dst_ty, true));
    let mut func = ret_fn(
        locals,
        dst_ty,
        vec![stmt(MirStatementKind::Assign {
            place: MirPlace::local(out_id),
            value: val(
                0,
                dst_ty,
                MirValueKind::Binary {
                    op,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: rhs_op,
                },
            ),
        })],
        Some(2),
    );
    func.params = params;
    make_lir(types, Interner::new(), func)
}

fn count_ops(lir: &radix_lir::Program) -> (usize, usize, usize, usize, usize, usize) {
    let mut int_div_rem = 0;
    let mut cmp_eq = 0;
    let mut traps = 0;
    let mut bit_and = 0;
    let mut bit_ashr = 0;
    let mut bit_lshr = 0;
    for f in &lir.functions {
        for b in &f.blocks {
            if matches!(b.term, radix_lir::Term::Trap { .. }) {
                traps += 1;
            }
            for inst in &b.insts {
                match &inst.op {
                    radix_lir::Op::IntBin { op, .. }
                        if matches!(
                            op,
                            radix_lir::IntBinOp::SDivFloor
                                | radix_lir::IntBinOp::SRemFloor
                                | radix_lir::IntBinOp::UDiv
                                | radix_lir::IntBinOp::URem
                        ) =>
                    {
                        int_div_rem += 1;
                    }
                    radix_lir::Op::Cmp {
                        op: radix_lir::CmpOp::Eq,
                        ..
                    } => cmp_eq += 1,
                    radix_lir::Op::Bit {
                        op: radix_lir::BitOp::And,
                        ..
                    } => bit_and += 1,
                    radix_lir::Op::Bit {
                        op: radix_lir::BitOp::AShr,
                        ..
                    } => bit_ashr += 1,
                    radix_lir::Op::Bit {
                        op: radix_lir::BitOp::LShr,
                        ..
                    } => bit_lshr += 1,
                    _ => {}
                }
            }
        }
    }
    (int_div_rem, cmp_eq, traps, bit_and, bit_ashr, bit_lshr)
}

fn run_lir_scalar(
    lir: &radix_lir::Program,
    args: &[radix_lir::semantics::Scalar],
) -> radix_lir_oracle::Outcome {
    let checked = validate(lir).unwrap_or_else(|e| panic!("LIR validation failed: {e:?}"));
    let mut host = radix_lir_oracle::NoopHost;
    radix_lir_oracle::run(&checked, radix_lir::FuncId(0), args, &mut host)
        .unwrap_or_else(|e| panic!("oracle run failed: {e:?}"))
}

#[test]
fn pow2_const_div_mod_strength_reduces_and_matches_floor_semantics() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::Outcome;

    let mut types = TypeTable::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let wrap_i64_ty = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::I64)));
    let sat_i64_ty = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::I64)));
    let i8_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I8));
    let i128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));

    // 1. Signed i64 power-of-two div/mod for k = 0, 1, 2, 3, 62.
    let signed_inputs = [
        0_i64,
        1,
        2,
        3,
        7,
        8,
        -1,
        -2,
        -3,
        -7,
        -8,
        -9,
        i64::MAX,
        i64::MIN,
        i64::MIN + 1,
    ];
    for k in [0_u32, 1, 2, 3, 62] {
        let d = 1_i64 << k;
        let div_lir = make_param_binop_lir(
            types.clone(),
            i64_ty,
            i64_ty,
            MirBinOp::Div,
            MirOperand::Constant(MirConstant::Int(d)),
        );
        let mod_lir = make_param_binop_lir(
            types.clone(),
            i64_ty,
            i64_ty,
            MirBinOp::Mod,
            MirOperand::Constant(MirConstant::Int(d)),
        );
        let (d_div, d_cmp, d_trap, _, d_ashr, _) = count_ops(&div_lir);
        let (m_div, m_cmp, m_trap, m_and, _, _) = count_ops(&mod_lir);
        assert_eq!(
            (d_div, d_cmp, d_trap),
            (0, 0, 0),
            "i / {d} must not emit div/cmp/trap"
        );
        assert_eq!(
            (m_div, m_cmp, m_trap),
            (0, 0, 0),
            "i % {d} must not emit div/cmp/trap"
        );
        if k == 0 {
            assert_eq!(d_ashr, 0, "i / 1 should return lhs directly");
            assert_eq!(m_and, 0, "i % 1 should return 0 directly");
        } else {
            assert_eq!(d_ashr, 1, "i / {d} must emit one AShr");
            assert_eq!(m_and, 1, "i % {d} must emit one And");
        }
        // Verify no dead Op::Const(d) was emitted when k > 0.
        if k > 0 {
            let has_dead_divisor = div_lir
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.insts)
                .any(|inst| matches!(inst.op, radix_lir::Op::Const(radix_lir::Constant::I64(v)) if v == d));
            assert!(!has_dead_divisor, "dead Const({d}) emitted for i / {d}");
            let has_dead_mod_divisor = mod_lir
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.insts)
                .any(|inst| matches!(inst.op, radix_lir::Op::Const(radix_lir::Constant::I64(v)) if v == d));
            assert!(!has_dead_mod_divisor, "dead Const({d}) emitted for i % {d}");
        }
        for x in signed_inputs {
            let expected_div = x.div_euclid(d);
            let expected_mod = x.rem_euclid(d);
            assert_eq!(
                run_lir_scalar(&div_lir, &[Scalar::Ptr(0), Scalar::I64(x)]),
                Outcome::Returned(vec![Scalar::I64(expected_div)]),
                "{x} / {d}"
            );
            assert_eq!(
                run_lir_scalar(&mod_lir, &[Scalar::Ptr(0), Scalar::I64(x)]),
                Outcome::Returned(vec![Scalar::I64(expected_mod)]),
                "{x} % {d}"
            );
        }
    }

    // 2. Wrapping & saturating signed i64 by 2 omit both div-by-zero and MIN/-1 guards.
    for policy_ty in [wrap_i64_ty, sat_i64_ty] {
        for (op, expected) in [(MirBinOp::Div, i64::MIN / 2), (MirBinOp::Mod, 0)] {
            let lir = make_param_binop_lir(
                types.clone(),
                policy_ty,
                policy_ty,
                op,
                MirOperand::Constant(MirConstant::Int(2)),
            );
            let (divs, cmps, traps, _, _, _) = count_ops(&lir);
            assert_eq!((divs, cmps, traps), (0, 0, 0));
            assert_eq!(
                run_lir_scalar(&lir, &[Scalar::Ptr(0), Scalar::I64(i64::MIN)]),
                Outcome::Returned(vec![Scalar::I64(expected)])
            );
        }
    }

    // 3. Unsigned u64 power-of-two div/mod for k = 0, 1, 3, 63.
    for k in [0_u32, 1, 3, 63] {
        let d = 1_u64 << k;
        let div_lir = make_param_binop_lir(
            types.clone(),
            u64_ty,
            u64_ty,
            MirBinOp::Div,
            MirOperand::Constant(MirConstant::UInt(d)),
        );
        let mod_lir = make_param_binop_lir(
            types.clone(),
            u64_ty,
            u64_ty,
            MirBinOp::Mod,
            MirOperand::Constant(MirConstant::UInt(d)),
        );
        let (d_div, d_cmp, d_trap, _, _, d_lshr) = count_ops(&div_lir);
        let (m_div, m_cmp, m_trap, m_and, _, _) = count_ops(&mod_lir);
        assert_eq!((d_div, d_cmp, d_trap), (0, 0, 0));
        assert_eq!((m_div, m_cmp, m_trap), (0, 0, 0));
        if k > 0 {
            assert_eq!(d_lshr, 1);
            assert_eq!(m_and, 1);
        }
        for x in [0_u64, 1, 7, 1_u64 << 63, u64::MAX] {
            assert_eq!(
                run_lir_scalar(&div_lir, &[Scalar::Ptr(0), Scalar::I64(x.cast_signed())]),
                Outcome::Returned(vec![Scalar::I64((x / d).cast_signed())])
            );
            assert_eq!(
                run_lir_scalar(&mod_lir, &[Scalar::Ptr(0), Scalar::I64(x.cast_signed())]),
                Outcome::Returned(vec![Scalar::I64((x % d).cast_signed())])
            );
        }
    }

    // 4. Narrow i8, sub-carrier SignedBits(5)/UnsignedBits(5), and wide i128 power-of-two div/mod.
    let i8_div = make_param_binop_lir(
        types.clone(),
        i8_ty,
        i8_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int(4)),
    );
    assert_eq!(count_ops(&i8_div), (0, 0, 0, 0, 1, 0));
    assert_eq!(
        run_lir_scalar(&i8_div, &[Scalar::Ptr(0), Scalar::I8(-5)]),
        Outcome::Returned(vec![Scalar::I8(-2)])
    );
    let i8_mod_4 = make_param_binop_lir(
        types.clone(),
        i8_ty,
        i8_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::Int(4)),
    );
    assert_eq!(count_ops(&i8_mod_4), (0, 0, 0, 1, 0, 0));
    assert_eq!(
        run_lir_scalar(&i8_mod_4, &[Scalar::Ptr(0), Scalar::I8(-5)]),
        Outcome::Returned(vec![Scalar::I8(3)])
    );
    let i8_mod_128 = make_param_binop_lir(
        types.clone(),
        i8_ty,
        i8_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::Int(128)),
    );
    // `128` widens `op_info` to `i64`, so `finish_scalar_to_dst` keeps its
    // `i64 -> i8` `StoreOverflow` check; there must be zero div/cmp/`DivisionByZero` traps.
    let (m128_div, m128_cmp, m128_traps, m128_and, _, _) = count_ops(&i8_mod_128);
    assert_eq!((m128_div, m128_cmp, m128_and), (0, 0, 1));
    let m128_has_div0 = i8_mod_128
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .any(|b| {
            matches!(
                b.term,
                radix_lir::Term::Trap {
                    kind: radix_lir::TrapKind::DivisionByZero,
                    ..
                }
            )
        });
    assert!(!m128_has_div0);
    assert_eq!(m128_traps, 1);
    assert_eq!(
        run_lir_scalar(&i8_mod_128, &[Scalar::Ptr(0), Scalar::I8(-1)]),
        Outcome::Returned(vec![Scalar::I8(127)])
    );

    let s5_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(5)));
    let u5_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(5)));
    let has_div0_trap = |lir: &radix_lir::Program| {
        lir.functions.iter().flat_map(|f| &f.blocks).any(|b| {
            matches!(
                b.term,
                radix_lir::Term::Trap {
                    kind: radix_lir::TrapKind::DivisionByZero,
                    ..
                }
            )
        })
    };
    let s5_div = make_param_binop_lir(
        types.clone(),
        s5_ty,
        s5_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int(4)),
    );
    // Zero div/rem, zero cmp-eq pre-check, zero DivisionByZero trap; >= 1 AShr.
    // (Sub-carrier `SignedBits(5)` also emits canonicalization/range checks at load/store.)
    let (s5_d, s5_c, _, _, s5_ashr, _) = count_ops(&s5_div);
    assert_eq!((s5_d, s5_c), (0, 0));
    assert!(!has_div0_trap(&s5_div));
    assert!(s5_ashr >= 1);
    assert_eq!(
        run_lir_scalar(&s5_div, &[Scalar::Ptr(0), Scalar::I8(0b0001_1011)]),
        Outcome::Returned(vec![Scalar::I8(-2)])
    );
    let u5_div = make_param_binop_lir(
        types.clone(),
        u5_ty,
        u5_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::UInt(4)),
    );
    let (u5_d, u5_c, _, _, _, u5_lshr) = count_ops(&u5_div);
    assert_eq!((u5_d, u5_c), (0, 0));
    assert!(!has_div0_trap(&u5_div));
    assert_eq!(u5_lshr, 1);
    assert_eq!(
        run_lir_scalar(
            &u5_div,
            &[Scalar::Ptr(0), Scalar::I8(0b1111_1101u8.cast_signed())]
        ),
        Outcome::Returned(vec![Scalar::I8(7)])
    );

    let i128_div = make_param_binop_lir(
        types.clone(),
        i128_ty,
        i128_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Magnus("8".into())),
    );
    assert_eq!(count_ops(&i128_div), (0, 0, 0, 0, 1, 0));
    assert_eq!(
        run_lir_scalar(&i128_div, &[Scalar::Ptr(0), Scalar::I128(i128::MIN)]),
        Outcome::Returned(vec![Scalar::I128(i128::MIN >> 3)])
    );

    // 5. Non-power-of-two constant divisors (including modular) emit zero cmp-eq pre-check.
    for (ty, op, d) in [
        (i64_ty, MirBinOp::Div, 7_i64),
        (i64_ty, MirBinOp::Mod, 3_i64),
        (i64_ty, MirBinOp::Div, -3_i64),
        (wrap_i64_ty, MirBinOp::Div, 7_i64),
    ] {
        let lir = make_param_binop_lir(
            types.clone(),
            ty,
            ty,
            op,
            MirOperand::Constant(MirConstant::Int(d)),
        );
        let (divs, cmps, traps, _, _, _) = count_ops(&lir);
        assert_eq!(divs, 1);
        assert_eq!((cmps, traps), (0, 0), "no pre-check for const divisor {d}");
    }

    // 6. Constant 0 divisor still traps with TrapKind::DivisionByZero.
    for (ty, op, c, arg) in [
        (i64_ty, MirBinOp::Div, MirConstant::Int(0), Scalar::I64(42)),
        (i64_ty, MirBinOp::Mod, MirConstant::Int(0), Scalar::I64(42)),
        (u64_ty, MirBinOp::Div, MirConstant::UInt(0), Scalar::I64(42)),
        (u64_ty, MirBinOp::Mod, MirConstant::UInt(0), Scalar::I64(42)),
    ] {
        let lir = make_param_binop_lir(types.clone(), ty, ty, op, MirOperand::Constant(c));
        assert_eq!(
            run_lir_scalar(&lir, &[Scalar::Ptr(0), arg]),
            Outcome::Trapped {
                kind: radix_lir::TrapKind::DivisionByZero,
                site: 0,
            }
        );
    }

    // 7. Non-constant non-modular division omits duplicate pre-check and still traps on 0.
    let dyn_div = make_param_binop_lir(
        types,
        i64_ty,
        i64_ty,
        MirBinOp::Div,
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    );
    assert_eq!(count_ops(&dyn_div), (1, 0, 0, 0, 0, 0));
    assert_eq!(
        run_lir_scalar(&dyn_div, &[Scalar::Ptr(0), Scalar::I64(10), Scalar::I64(0)]),
        Outcome::Trapped {
            kind: radix_lir::TrapKind::DivisionByZero,
            site: 0,
        }
    );
}
