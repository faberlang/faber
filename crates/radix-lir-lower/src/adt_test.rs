//! Decoded differential tests for tagged `enum`/`discretio` layouts,
//! `VariantField` and `@ shared` field projections, unit-enum equality,
//! general tagged `union` (`A ∪ B ...`) widening/narrowing, and `TypeCheck`.

use crate::parity_tests::clif_jit::{self, ClifValue};
use crate::*;
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirCallee,
    MirInterner, MirIntrinsic, MirLocal, MirNamedOperand, MirOptionOp, MirParam, MirParamMode,
    MirPlace, MirProgram, MirProjection, MirRuntimeCall, MirStatement, MirSwitchCase,
    MirTerminator, MirTypeCheckOp, MirValidationContext,
};

fn span() -> Span {
    Span::default()
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: span(),
    }
}

fn block(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: span(),
    }
}

fn place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn assign(dst: MirPlace, value: MirValue) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign { place: dst, value },
        span: span(),
    }
}

fn ret(id: u32) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(id)))),
        span: span(),
    }
}

fn i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)))
}

fn bool_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)))
}

fn nil_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::Primitive(Primitive::None)))
}

fn val_op(id: u32, kind: MirValueKind, ty: MirType) -> MirValue {
    MirValue {
        id: MirValueId(id),
        kind,
        ty,
        span: span(),
    }
}

fn switch_case(value: MirConstant, target: MirBlockId) -> MirSwitchCase {
    MirSwitchCase { value, target }
}

fn type_check_stmt(
    dst: MirPlace,
    arg: MirOperand,
    target_ty: MirType,
    positive: bool,
    b_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(dst),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                    ty: target_ty,
                    positive,
                }),
                args: vec![arg],
                return_ty: b_ty,
            },
        },
        span: span(),
    }
}

fn decode_lowered(validated: &ValidatedMir<'_>) -> Program {
    let text = lower_to_sexp(validated).expect("lower_to_sexp");
    let body = text.strip_prefix("+++ sexp lir\n").expect("sexp header");
    let program = sexp::decode(body).expect("decode sexp");
    validate(&program).expect("validate decoded LIR");
    program
}

fn assert_i64_parity(validated: &ValidatedMir<'_>, fn_idx: u32, args: &[i64], expected: i64) {
    let lir = decode_lowered(validated);
    let checked = validate(&lir).expect("validate decoded LIR");
    let mut lir_args = Vec::with_capacity(args.len() + 1);
    lir_args.push(Scalar::Ptr(0));
    lir_args.extend(args.iter().map(|&n| Scalar::I64(n)));
    let mut noop = NoopHost;
    let out = run(&checked, FuncId(fn_idx), &lir_args, &mut noop).expect("LIR oracle");
    assert_eq!(
        out,
        Outcome::Returned(vec![Scalar::I64(expected)]),
        "LIR mismatch"
    );

    if args.is_empty() {
        let interner = validated
            .validation()
            .interner
            .as_interner()
            .expect("validated MIR carries interner");
        let clif_res = clif_jit::eval_value(validated, interner, MirFunctionId(fn_idx));
        assert_eq!(clif_res, ClifValue::Int(expected), "CLIF JIT mismatch");
    }
}

#[test]
fn unit_enum_construct_type_check_and_equality_parity() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);

    let color_def = DefId(10);
    let red_def = DefId(11);
    let green_def = DefId(12);
    let blue_def = DefId(13);

    let color_ty = MirType::semantic(types.intern(Type::Enum(color_def)));
    let red_ty = MirType::semantic(types.intern(Type::Struct(red_def)));
    let green_ty = MirType::semantic(types.intern(Type::Struct(green_def)));

    // fn score(Color c) -> i64:
    //   if c is Red => 10
    //   else if c == Green => 20
    //   else if c is not Green => 30
    //   else => 99
    let score_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: color_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![
            local(0, color_ty),
            local(1, bool_t),
            local(2, color_ty),
            local(3, bool_t),
            local(4, bool_t),
            local(5, i64_t),
        ],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![type_check_stmt(
                    place(1),
                    MirOperand::Place(place(0)),
                    red_ty,
                    true,
                    bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(1)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: span(),
                },
            ),
            block(
                1,
                vec![assign(
                    place(5),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(10))),
                        i64_t,
                    ),
                )],
                ret(5),
            ),
            block(
                2,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(2),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::EnumVariant(green_def),
                                fields: MirAggregateFields::Ordered(vec![]),
                                ty: color_ty,
                            },
                        },
                        span: span(),
                    },
                    assign(
                        place(3),
                        val_op(
                            1,
                            MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(place(0)),
                                rhs: MirOperand::Place(place(2)),
                            },
                            bool_t,
                        ),
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(3)),
                        then_block: MirBlockId(3),
                        else_block: MirBlockId(4),
                    },
                    span: span(),
                },
            ),
            block(
                3,
                vec![assign(
                    place(5),
                    val_op(
                        2,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(20))),
                        i64_t,
                    ),
                )],
                ret(5),
            ),
            block(
                4,
                vec![type_check_stmt(
                    place(4),
                    MirOperand::Place(place(0)),
                    green_ty,
                    false,
                    bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(6),
                    },
                    span: span(),
                },
            ),
            block(
                5,
                vec![assign(
                    place(5),
                    val_op(
                        3,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(30))),
                        i64_t,
                    ),
                )],
                ret(5),
            ),
            block(
                6,
                vec![assign(
                    place(5),
                    val_op(
                        4,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(99))),
                        i64_t,
                    ),
                )],
                ret(5),
            ),
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn driver(i64 which) -> i64: constructs Red(0)/Green(1)/Blue(2) and calls score(c).
    let driver_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: i64_t,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, i64_t), local(1, color_ty), local(2, i64_t)],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Place(place(0)),
                        cases: vec![
                            switch_case(MirConstant::Int(0), MirBlockId(1)),
                            switch_case(MirConstant::Int(1), MirBlockId(2)),
                        ],
                        default: MirBlockId(3),
                    },
                    span: span(),
                },
            ),
            block(
                1,
                vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(1),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(red_def),
                            fields: MirAggregateFields::Ordered(vec![]),
                            ty: color_ty,
                        },
                    },
                    span: span(),
                }],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span: span(),
                },
            ),
            block(
                2,
                vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(1),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(green_def),
                            fields: MirAggregateFields::Ordered(vec![]),
                            ty: color_ty,
                        },
                    },
                    span: span(),
                }],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span: span(),
                },
            ),
            block(
                3,
                vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(1),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(blue_def),
                            fields: MirAggregateFields::Ordered(vec![]),
                            ty: color_ty,
                        },
                    },
                    span: span(),
                }],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span: span(),
                },
            ),
            block(
                4,
                vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(place(2)),
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Place(place(1))],
                    },
                    span: span(),
                }],
                ret(2),
            ),
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![score_fn, driver_fn],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants
        .insert(color_def, vec![red_def, green_def, blue_def]);
    for v in [red_def, green_def, blue_def] {
        ctx.variant_parents.insert(v, color_def);
        ctx.variant_field_order.insert(v, vec![]);
        ctx.variant_fields.insert(v, Default::default());
    }
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    assert_i64_parity(&validated, 1, &[0], 10);
    assert_i64_parity(&validated, 1, &[1], 20);
    assert_i64_parity(&validated, 1, &[2], 30);
}

#[test]
fn payload_enum_shared_field_variant_projection_and_wrong_variant_trap() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);

    let sym_id = interner.intern("id");
    let sym_val = interner.intern("value");
    let sym_left = interner.intern("left");
    let sym_right = interner.intern("right");

    let expr_def = DefId(20);
    let num_def = DefId(21);
    let add_def = DefId(22);

    let expr_ty = MirType::semantic(types.intern(Type::Enum(expr_def)));
    let num_ty = MirType::semantic(types.intern(Type::Struct(num_def)));

    // fn eval(i64 kind, i64 a, i64 b) -> i64:
    //   if kind == 0: e = Num { id: 100, value: a } (Named)
    //   else:         e = Add(200, a, b) (Ordered)
    //   shared = e.id
    //   if e is Num: return shared + e.Num::value
    //   else:        return shared + e.Add::left + e.Add::right
    let eval_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: i64_t,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: i64_t,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: i64_t,
                mode: MirParamMode::Owned,
                span: span(),
            },
        ],
        locals: vec![
            local(0, i64_t),
            local(1, i64_t),
            local(2, i64_t),
            local(3, expr_ty),
            local(4, i64_t),
            local(5, bool_t),
            local(6, i64_t),
            local(7, i64_t),
        ],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Place(place(0)),
                        cases: vec![switch_case(MirConstant::Int(0), MirBlockId(1))],
                        default: MirBlockId(2),
                    },
                    span: span(),
                },
            ),
            block(
                1,
                vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(3),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(num_def),
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: sym_id,
                                    value: MirOperand::Constant(MirConstant::Int(100)),
                                },
                                MirNamedOperand {
                                    name: sym_val,
                                    value: MirOperand::Place(place(1)),
                                },
                            ]),
                            ty: expr_ty,
                        },
                    },
                    span: span(),
                }],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span: span(),
                },
            ),
            block(
                2,
                vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(3),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(add_def),
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    200,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Place(place(1))),
                                MirAggregateItem::Operand(MirOperand::Place(place(2))),
                            ]),
                            ty: expr_ty,
                        },
                    },
                    span: span(),
                }],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span: span(),
                },
            ),
            block(
                3,
                vec![
                    assign(
                        place(4),
                        val_op(
                            0,
                            MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(3)),
                                projections: vec![MirProjection::Field(sym_id)],
                            })),
                            i64_t,
                        ),
                    ),
                    type_check_stmt(place(5), MirOperand::Place(place(3)), num_ty, true, bool_t),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(5)),
                        then_block: MirBlockId(4),
                        else_block: MirBlockId(5),
                    },
                    span: span(),
                },
            ),
            block(
                4,
                vec![assign(
                    place(7),
                    val_op(
                        1,
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(place(4)),
                            rhs: MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(3)),
                                projections: vec![MirProjection::VariantField {
                                    variant: num_def,
                                    field: sym_val,
                                }],
                            }),
                        },
                        i64_t,
                    ),
                )],
                ret(7),
            ),
            block(
                5,
                vec![
                    assign(
                        place(6),
                        val_op(
                            2,
                            MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(3)),
                                    projections: vec![MirProjection::VariantField {
                                        variant: add_def,
                                        field: sym_left,
                                    }],
                                }),
                                rhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(3)),
                                    projections: vec![MirProjection::VariantField {
                                        variant: add_def,
                                        field: sym_right,
                                    }],
                                }),
                            },
                            i64_t,
                        ),
                    ),
                    assign(
                        place(7),
                        val_op(
                            3,
                            MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(place(4)),
                                rhs: MirOperand::Place(place(6)),
                            },
                            i64_t,
                        ),
                    ),
                ],
                ret(7),
            ),
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn bad_proj() -> i64: constructs Num, then reads Add::left -> must trap ProgramLogic.
    let bad_proj_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, expr_ty), local(1, i64_t)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(0),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(num_def),
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    1,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    2,
                                ))),
                            ]),
                            ty: expr_ty,
                        },
                    },
                    span: span(),
                },
                assign(
                    place(1),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::VariantField {
                                variant: add_def,
                                field: sym_left,
                            }],
                        })),
                        i64_t,
                    ),
                ),
            ],
            ret(1),
        )],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![eval_fn, bad_proj_fn],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants.insert(expr_def, vec![num_def, add_def]);
    ctx.variant_parents.insert(num_def, expr_def);
    ctx.variant_parents.insert(add_def, expr_def);
    ctx.variant_field_order
        .insert(num_def, vec![sym_id, sym_val]);
    ctx.variant_field_order
        .insert(add_def, vec![sym_id, sym_left, sym_right]);
    ctx.variant_fields.insert(
        num_def,
        [(sym_id, i64_t), (sym_val, i64_t)].into_iter().collect(),
    );
    ctx.variant_fields.insert(
        add_def,
        [(sym_id, i64_t), (sym_left, i64_t), (sym_right, i64_t)]
            .into_iter()
            .collect(),
    );
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    assert_i64_parity(&validated, 0, &[0, 42, 0], 142);
    assert_i64_parity(&validated, 0, &[1, 15, 27], 242);

    let lir = decode_lowered(&validated);
    let checked = validate(&lir).expect("validate decoded LIR");
    let mut noop = NoopHost;
    let trap_out = run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut noop).expect("oracle run");
    assert!(matches!(
        trap_out,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            ..
        }
    ));
}

#[test]
fn general_union_widen_type_check_narrow_nullable_coalesce_and_trap() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let nil_t = nil_ty(&mut types);

    let ib_union = MirType::semantic(
        types.intern(Type::Union(vec![i64_t.semantic_id(), bool_t.semantic_id()])),
    );
    let ibn_union = MirType::semantic(types.intern(Type::Union(vec![
        i64_t.semantic_id(),
        bool_t.semantic_id(),
        nil_t.semantic_id(),
    ])));

    // fn eval_union(int ∪ bool u) -> i64:
    //   if u is int: let n = u; return n + 10
    //   else:        let b = u; return if b { 100 } else { 200 }
    let eval_union_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: ib_union,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![
            local(0, ib_union),
            local(1, bool_t),
            local(2, i64_t),
            local(3, bool_t),
            local(4, i64_t),
        ],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![type_check_stmt(
                    place(1),
                    MirOperand::Place(place(0)),
                    i64_t,
                    true,
                    bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(1)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: span(),
                },
            ),
            block(
                1,
                vec![
                    assign(
                        place(2),
                        val_op(0, MirValueKind::Operand(MirOperand::Place(place(0))), i64_t),
                    ),
                    assign(
                        place(4),
                        val_op(
                            1,
                            MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(place(2)),
                                rhs: MirOperand::Constant(MirConstant::Int(10)),
                            },
                            i64_t,
                        ),
                    ),
                ],
                ret(4),
            ),
            block(
                2,
                vec![assign(
                    place(3),
                    val_op(
                        2,
                        MirValueKind::Operand(MirOperand::Place(place(0))),
                        bool_t,
                    ),
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(3)),
                        then_block: MirBlockId(3),
                        else_block: MirBlockId(4),
                    },
                    span: span(),
                },
            ),
            block(
                3,
                vec![assign(
                    place(4),
                    val_op(
                        3,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(100))),
                        i64_t,
                    ),
                )],
                ret(4),
            ),
            block(
                4,
                vec![assign(
                    place(4),
                    val_op(
                        4,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(200))),
                        i64_t,
                    ),
                )],
                ret(4),
            ),
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn driver(i64 mode) -> i64:
    //   mode == 0 -> u3 = 32 (int ∪ bool ∪ none), coalesce with false -> eval_union => 42
    //   mode == 1 -> u3 = nil (int ∪ bool ∪ none), coalesce with true -> eval_union => 100
    //   mode == 2 -> u3 = false (int ∪ bool ∪ none), coalesce with 999 -> eval_union => 200
    let driver_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: i64_t,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![
            local(0, i64_t),
            local(1, ibn_union),
            local(2, ib_union),
            local(3, i64_t),
            local(4, bool_t),
            local(5, ib_union),
        ],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Place(place(0)),
                        cases: vec![
                            switch_case(MirConstant::Int(0), MirBlockId(1)),
                            switch_case(MirConstant::Int(1), MirBlockId(2)),
                        ],
                        default: MirBlockId(3),
                    },
                    span: span(),
                },
            ),
            block(
                1,
                vec![assign(
                    place(1),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(32))),
                        ibn_union,
                    ),
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span: span(),
                },
            ),
            block(
                2,
                vec![assign(
                    place(1),
                    val_op(
                        1,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)),
                        ibn_union,
                    ),
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span: span(),
                },
            ),
            block(
                3,
                vec![assign(
                    place(1),
                    val_op(
                        2,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(false))),
                        ibn_union,
                    ),
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span: span(),
                },
            ),
            block(
                4,
                vec![
                    assign(
                        place(4),
                        val_op(
                            3,
                            MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(place(1)))),
                            bool_t,
                        ),
                    ),
                    assign(
                        place(5),
                        val_op(
                            5,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(true))),
                            ib_union,
                        ),
                    ),
                    assign(
                        place(2),
                        val_op(
                            4,
                            MirValueKind::Binary {
                                op: MirBinOp::Coalesce,
                                lhs: MirOperand::Place(place(1)),
                                rhs: MirOperand::Place(place(5)),
                            },
                            ib_union,
                        ),
                    ),
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(place(3)),
                            callee: MirCallee::Function(MirFunctionId(0)),
                            args: vec![MirOperand::Place(place(2))],
                        },
                        span: span(),
                    },
                ],
                ret(3),
            ),
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn bad_narrow() -> i64: puts bool into int ∪ bool then narrows to i64 -> must trap!
    let bad_narrow_fn = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, ib_union), local(1, i64_t)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![
                assign(
                    place(0),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(true))),
                        ib_union,
                    ),
                ),
                assign(
                    place(1),
                    val_op(1, MirValueKind::Operand(MirOperand::Place(place(0))), i64_t),
                ),
            ],
            ret(1),
        )],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![eval_union_fn, driver_fn, bad_narrow_fn],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    assert_i64_parity(&validated, 1, &[0], 42);
    assert_i64_parity(&validated, 1, &[1], 100);
    assert_i64_parity(&validated, 1, &[2], 200);

    let lir = decode_lowered(&validated);
    let checked = validate(&lir).expect("validate decoded LIR");
    let mut noop = NoopHost;
    let trap_out = run(&checked, FuncId(2), &[Scalar::Ptr(0)], &mut noop).expect("oracle run");
    assert!(matches!(
        trap_out,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            ..
        }
    ));
}

#[test]
fn enum_classified_refusals_empty_and_recursive() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_next = interner.intern("next");
    let empty_def = DefId(30);
    let empty_ty = MirType::semantic(types.intern(Type::Enum(empty_def)));

    let empty_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: empty_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![local(0, empty_ty)],
            temps: vec![],
            blocks: vec![block(0, vec![], ret(0))],
            return_ty: empty_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants.insert(empty_def, vec![]);
    let validated = ValidatedMir::new(empty_prog, ctx).expect("valid MIR");
    match lower_program(&validated).expect_err("empty enum refused") {
        LowerError::Unsupported { feature, .. } => assert_eq!(feature, "empty-enum"),
        other => panic!("unexpected {other:?}"),
    }

    let rec_def = DefId(31);
    let rec_var = DefId(32);
    let rec_ty = MirType::semantic(types.intern(Type::Enum(rec_def)));
    let rec_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: rec_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![local(0, rec_ty)],
            temps: vec![],
            blocks: vec![block(0, vec![], ret(0))],
            return_ty: rec_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let mut ctx2 = MirValidationContext::new(&types);
    ctx2.interner = MirInterner::Borrowed(&interner);
    ctx2.enum_variants.insert(rec_def, vec![rec_var]);
    ctx2.variant_parents.insert(rec_var, rec_def);
    ctx2.variant_field_order.insert(rec_var, vec![sym_next]);
    ctx2.variant_fields
        .insert(rec_var, [(sym_next, rec_ty)].into_iter().collect());
    let validated2 = ValidatedMir::new(rec_prog, ctx2).expect("valid MIR");
    let lir = lower_program(&validated2).expect("recursive enum lowers via arena boxing");
    validate(&lir).expect("recursive enum LIR validates");
}

#[test]
fn applied_enum_construct_match_payload_and_display() {
    use radix_types::AppliedArg;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_t = interner.intern("T");
    let sym_v = interner.intern("v");
    let sym_tmpl = interner.intern("§");

    let i64_t = i64_ty(&mut types);
    let b_ty = bool_ty(&mut types);
    let text_t = MirType::semantic(types.primitive(Primitive::String));
    let t_param = MirType::semantic(types.intern(Type::Param(sym_t)));

    let opt_def = DefId(1300);
    let some_def = DefId(1301);
    let nada_def = DefId(1302);
    let opt_base = types.intern(Type::Enum(opt_def));
    let opt_i64 = MirType::semantic(types.intern(Type::Applied(
        opt_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));
    let some_base = types.intern(Type::Struct(some_def));
    let some_i64 = MirType::semantic(types.intern(Type::Applied(
        some_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_type_params.insert(opt_def, vec![sym_t]);
    ctx.enum_variants.insert(opt_def, vec![some_def, nada_def]);
    ctx.variant_parents.insert(some_def, opt_def);
    ctx.variant_parents.insert(nada_def, opt_def);
    ctx.variant_field_order.insert(some_def, vec![sym_v]);
    ctx.variant_field_order.insert(nada_def, vec![]);
    ctx.variant_fields
        .insert(some_def, [(sym_v, t_param)].into_iter().collect());
    ctx.variant_fields.insert(nada_def, Default::default());
    ctx.display_names.insert(opt_def, "Opt".to_owned());
    ctx.display_names.insert(some_def, "Some".to_owned());
    ctx.display_names.insert(nada_def, "Nada".to_owned());

    // Construct Some { v = 42 } as Opt<i64>, check TypeCheck against Applied(Some, [i64])
    // and Applied(Opt, [i64]), and project VariantField(Some, v) -> 42.
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, opt_i64),
                local(1, i64_t),
                local(2, b_ty),
                local(3, b_ty),
            ],
            temps: vec![],
            blocks: vec![
                block(
                    0,
                    vec![
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: place(0),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::EnumVariant(some_def),
                                    ty: opt_i64,
                                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                        name: sym_v,
                                        value: MirOperand::Constant(MirConstant::Int(42)),
                                    }]),
                                },
                            },
                            span: span(),
                        },
                        type_check_stmt(
                            place(2),
                            MirOperand::Place(place(0)),
                            some_i64,
                            true,
                            b_ty,
                        ),
                        type_check_stmt(place(3), MirOperand::Place(place(0)), opt_i64, true, b_ty),
                        assign(
                            place(1),
                            val_op(
                                0,
                                MirValueKind::Operand(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![MirProjection::VariantField {
                                        variant: some_def,
                                        field: sym_v,
                                    }],
                                })),
                                i64_t,
                            ),
                        ),
                    ],
                    MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Place(place(2)),
                            then_block: MirBlockId(1),
                            else_block: MirBlockId(2),
                        },
                        span: span(),
                    },
                ),
                block(
                    1,
                    vec![],
                    MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Place(place(3)),
                            then_block: MirBlockId(3),
                            else_block: MirBlockId(2),
                        },
                        span: span(),
                    },
                ),
                block(
                    2,
                    vec![assign(
                        place(1),
                        val_op(
                            1,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))),
                            i64_t,
                        ),
                    )],
                    ret(1),
                ),
                block(3, vec![], ret(1)),
            ],
            return_ty: i64_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let validated = ValidatedMir::new(program, ctx.clone()).expect("valid MIR");
    let lir = decode_lowered(&validated);
    let checked = validate(&lir).expect("validate lir");
    let mut host = NoopHost;
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(42)]));

    // Format display of applied enum lowers cleanly and references variant name.
    let fmt_program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, opt_i64), local(1, text_t)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(0),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::EnumVariant(some_def),
                                ty: opt_i64,
                                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                    name: sym_v,
                                    value: MirOperand::Constant(MirConstant::Int(42)),
                                }]),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(place(1)),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::FormatString { template: sym_tmpl },
                                args: vec![MirOperand::Place(place(0))],
                                return_ty: text_t,
                            },
                        },
                        span: span(),
                    },
                ],
                ret(1),
            )],
            return_ty: text_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let fmt_validated = ValidatedMir::new(fmt_program, ctx).expect("valid format MIR");
    let fmt_lir = decode_lowered(&fmt_validated);
    assert!(
        fmt_lir
            .data
            .iter()
            .any(|d| String::from_utf8_lossy(&d.bytes).contains("Some")),
        "expected formatted enum variant name in data"
    );
}

#[test]
fn applied_enum_recursive_lowers_and_refuses_invalid() {
    use radix_types::AppliedArg;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_t = interner.intern("T");
    let sym_v = interner.intern("v");
    let sym_inner = interner.intern("inner");

    let i64_t = i64_ty(&mut types);
    let t_param = MirType::semantic(types.intern(Type::Param(sym_t)));
    let expr_def = DefId(1310);
    let lit_def = DefId(1311);
    let wrap_def = DefId(1312);
    let expr_base = types.intern(Type::Enum(expr_def));
    let expr_t = MirType::semantic(types.intern(Type::Applied(
        expr_base,
        vec![AppliedArg::Type(t_param.semantic_id())],
    )));
    let expr_i64 = MirType::semantic(types.intern(Type::Applied(
        expr_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));
    let bad_expr = MirType::semantic(types.intern(Type::Applied(
        expr_base,
        vec![
            AppliedArg::Type(i64_t.semantic_id()),
            AppliedArg::Type(i64_t.semantic_id()),
        ],
    )));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_type_params.insert(expr_def, vec![sym_t]);
    ctx.enum_variants.insert(expr_def, vec![lit_def, wrap_def]);
    ctx.variant_parents.insert(lit_def, expr_def);
    ctx.variant_parents.insert(wrap_def, expr_def);
    ctx.variant_field_order.insert(lit_def, vec![sym_v]);
    ctx.variant_field_order.insert(wrap_def, vec![sym_inner]);
    ctx.variant_fields
        .insert(lit_def, [(sym_v, t_param)].into_iter().collect());
    ctx.variant_fields
        .insert(wrap_def, [(sym_inner, expr_t)].into_iter().collect());

    let repr = crate::layout::classify_repr(&ctx, expr_i64, "test").expect("classify Expr<i64>");
    assert!(matches!(
        repr,
        crate::layout::ValueRepr::Physical(crate::layout::PhysicalLayout {
            kind: crate::layout::AggregateLayoutKind::Enum { def, ref variants, .. },
            ..
        }) if def == expr_def
            && variants.len() == 2
            && matches!(
                variants[1].fields.as_slice(),
                [crate::layout::FieldLayout {
                    repr: crate::layout::ValueRepr::Handle(crate::layout::HandleKind::BoxedEnum(d)),
                    ..
                }] if *d == expr_def
            )
    ));

    // Arity mismatch refused cleanly.
    let err = crate::layout::classify_repr(&ctx, bad_expr, "test")
        .expect_err("enum arity mismatch refused");
    assert!(
        matches!(
            err,
            LowerError::Unsupported {
                feature: "applied-type",
                ..
            }
        ),
        "expected applied-type refusal, got {err:?}"
    );
}

#[test]
fn applied_enum_and_variant_type_check_compares_applied_args() {
    use radix_types::AppliedArg;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_t = interner.intern("T");
    let sym_v = interner.intern("v");

    let i64_t = i64_ty(&mut types);
    let b_ty = bool_ty(&mut types);
    let t_param = MirType::semantic(types.intern(Type::Param(sym_t)));

    let maybe_def = DefId(1400);
    let some_def = DefId(1401);
    let nada_def = DefId(1402);
    let maybe_base = types.intern(Type::Enum(maybe_def));
    let some_base = types.intern(Type::Struct(some_def));

    let maybe_i64 = MirType::semantic(types.intern(Type::Applied(
        maybe_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));
    let maybe_bool = MirType::semantic(types.intern(Type::Applied(
        maybe_base,
        vec![AppliedArg::Type(b_ty.semantic_id())],
    )));
    let some_i64 = MirType::semantic(types.intern(Type::Applied(
        some_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));
    let some_bool = MirType::semantic(types.intern(Type::Applied(
        some_base,
        vec![AppliedArg::Type(b_ty.semantic_id())],
    )));
    let some_bare = MirType::semantic(some_base);
    let opt_maybe_i64 = MirType::semantic(types.intern(Type::Option(maybe_i64.semantic_id())));
    let opt_maybe_bool = MirType::semantic(types.intern(Type::Option(maybe_bool.semantic_id())));
    let opt_some_i64 = MirType::semantic(types.intern(Type::Option(some_i64.semantic_id())));
    let opt_some_bool = MirType::semantic(types.intern(Type::Option(some_bool.semantic_id())));
    let union_maybe_i64_or_bool = MirType::semantic(types.intern(Type::Union(vec![
        maybe_i64.semantic_id(),
        b_ty.semantic_id(),
    ])));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_type_params.insert(maybe_def, vec![sym_t]);
    ctx.enum_variants
        .insert(maybe_def, vec![some_def, nada_def]);
    ctx.variant_parents.insert(some_def, maybe_def);
    ctx.variant_parents.insert(nada_def, maybe_def);
    ctx.variant_field_order.insert(some_def, vec![sym_v]);
    ctx.variant_field_order.insert(nada_def, vec![]);
    ctx.variant_fields
        .insert(some_def, [(sym_v, t_param)].into_iter().collect());
    ctx.variant_fields.insert(nada_def, Default::default());

    let run_check =
        |src_ty: MirType, construct_in_opt_or_union: bool, target_ty: MirType| -> bool {
            let mut stmts = vec![MirStatement {
                kind: MirStatementKind::Construct {
                    destination: place(0),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::EnumVariant(some_def),
                        ty: maybe_i64,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: sym_v,
                            value: MirOperand::Constant(MirConstant::Int(7)),
                        }]),
                    },
                },
                span: span(),
            }];
            let (check_local, locals) = if construct_in_opt_or_union {
                stmts.push(assign(
                    place(1),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Place(place(0))),
                        src_ty,
                    ),
                ));
                (
                    2,
                    vec![local(0, maybe_i64), local(1, src_ty), local(2, b_ty)],
                )
            } else {
                (1, vec![local(0, maybe_i64), local(1, b_ty)])
            };
            let operand_local = if construct_in_opt_or_union { 1 } else { 0 };
            stmts.push(type_check_stmt(
                place(check_local),
                MirOperand::Place(place(operand_local)),
                target_ty,
                true,
                b_ty,
            ));
            let prog = MirProgram {
                functions: vec![MirFunction {
                    id: MirFunctionId(0),
                    source: None,
                    name: None,
                    params: vec![],
                    locals,
                    temps: vec![],
                    blocks: vec![block(0, stmts, ret(check_local))],
                    return_ty: b_ty,
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                    is_arena: false,
                    shader_stage: None,
                    span: span(),
                }],
            };
            let validated = ValidatedMir::new(prog, ctx.clone()).expect("valid MIR");
            let lir = decode_lowered(&validated);
            let checked = validate(&lir).expect("validate lir");
            let mut host = NoopHost;
            match run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle") {
                Outcome::Returned(vals) => match vals.as_slice() {
                    [Scalar::I8(v)] => *v != 0,
                    other => panic!("unexpected return {other:?}"),
                },
                other => panic!("unexpected outcome {other:?}"),
            }
        };

    // Direct Maybe<i64> checks.
    assert!(run_check(maybe_i64, false, maybe_i64));
    assert!(!run_check(maybe_i64, false, maybe_bool));
    assert!(run_check(maybe_i64, false, some_i64));
    assert!(!run_check(maybe_i64, false, some_bool));
    assert!(run_check(maybe_i64, false, some_bare));

    // Option<Maybe<i64>> checks (holding Some(7)).
    assert!(run_check(opt_maybe_i64, true, maybe_i64));
    assert!(!run_check(opt_maybe_i64, true, maybe_bool));
    assert!(run_check(opt_maybe_i64, true, some_i64));
    assert!(!run_check(opt_maybe_i64, true, some_bool));
    assert!(run_check(opt_maybe_i64, true, some_bare));
    assert!(run_check(opt_maybe_i64, true, opt_maybe_i64));
    assert!(!run_check(opt_maybe_i64, true, opt_maybe_bool));
    assert!(run_check(opt_maybe_i64, true, opt_some_i64));
    assert!(!run_check(opt_maybe_i64, true, opt_some_bool));

    // Union<Maybe<i64>, bool> checks (holding Maybe<i64>::Some(7)).
    assert!(run_check(union_maybe_i64_or_bool, true, maybe_i64));
    assert!(!run_check(union_maybe_i64_or_bool, true, maybe_bool));
    assert!(run_check(union_maybe_i64_or_bool, true, some_i64));
    assert!(!run_check(union_maybe_i64_or_bool, true, some_bool));
    assert!(run_check(union_maybe_i64_or_bool, true, some_bare));
}

#[test]
fn valor_type_check_matches_boxed_ledger_struct_fields_on_oracle() {
    use radix_abi::{
        SYMBOL_MAP_CONTAINS, SYMBOL_MAP_GET, SYMBOL_MAP_LENGTH, SYMBOL_MAP_NEW,
        SYMBOL_VALOR_GET_I64_OR, SYMBOL_VALOR_GET_MAP_OR, SYMBOL_VALOR_IS, VALOR_CLASS_GENUS,
        VALOR_CLASS_NUMERUS, VALOR_CLASS_TABULA,
    };
    use radix_lir::Import;
    use radix_lir_oracle::{OracleMemory, RuntimeHost};
    use std::collections::BTreeMap;

    #[derive(Clone)]
    enum MockVal {
        Int,
        Ledger(BTreeMap<String, MockVal>),
    }

    struct ValorStructHost {
        vals: Vec<MockVal>,
        maps: Vec<BTreeMap<String, usize>>,
    }

    impl ValorStructHost {
        fn new(root: MockVal) -> Self {
            Self {
                vals: vec![root],
                maps: vec![],
            }
        }
        fn read_text(mem: &OracleMemory, ptr: u64) -> String {
            let len_bytes = mem.read(ptr, 8).expect("len bytes");
            let len = u64::from_le_bytes(len_bytes.try_into().expect("8 bytes")) as usize;
            let raw = mem.read(ptr + 8, len).expect("text bytes");
            String::from_utf8(raw.to_vec()).expect("utf8")
        }
    }

    impl RuntimeHost for ValorStructHost {
        fn call_import(
            &mut self,
            import: &Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            match import.name.as_str() {
                SYMBOL_VALOR_IS => {
                    let Scalar::Ptr(vp) = args[1] else {
                        panic!("expected ptr")
                    };
                    let Scalar::I32(cls) = args[2] else {
                        panic!("expected i32")
                    };
                    let cls = cls as u32;
                    let hit = match self.vals.get(vp as usize - 0x100) {
                        Some(MockVal::Int) => cls == VALOR_CLASS_NUMERUS,
                        Some(MockVal::Ledger(_)) => cls == VALOR_CLASS_TABULA,
                        None => false,
                    };
                    let _ = VALOR_CLASS_GENUS;
                    Ok(Some(Scalar::I8(i8::from(hit))))
                }
                SYMBOL_MAP_NEW => {
                    let idx = self.maps.len();
                    self.maps.push(BTreeMap::new());
                    Ok(Some(Scalar::Ptr((0x200 + idx) as u64)))
                }
                SYMBOL_VALOR_GET_MAP_OR => {
                    let Scalar::Ptr(vp) = args[1] else {
                        panic!("expected ptr")
                    };
                    let Some(MockVal::Ledger(entries)) =
                        self.vals.get(vp as usize - 0x100).cloned()
                    else {
                        return Ok(Some(args[2]));
                    };
                    let mut out = BTreeMap::new();
                    for (k, v) in entries {
                        let vid = 0x100 + self.vals.len();
                        self.vals.push(v);
                        out.insert(k, vid);
                    }
                    let mid = 0x200 + self.maps.len();
                    self.maps.push(out);
                    Ok(Some(Scalar::Ptr(mid as u64)))
                }
                SYMBOL_MAP_CONTAINS => {
                    let Scalar::Ptr(mp) = args[1] else {
                        panic!("expected ptr")
                    };
                    let Scalar::I64(kp) = args[2] else {
                        panic!("expected i64")
                    };
                    let mid = mp as usize - 0x200;
                    let key = Self::read_text(mem, kp as u64);
                    let found = self.maps.get(mid).is_some_and(|m| m.contains_key(&key));
                    Ok(Some(Scalar::I8(i8::from(found))))
                }
                SYMBOL_MAP_GET => {
                    let Scalar::Ptr(mp) = args[1] else {
                        panic!("expected ptr")
                    };
                    let Scalar::I64(kp) = args[2] else {
                        panic!("expected i64")
                    };
                    let mid = mp as usize - 0x200;
                    let key = Self::read_text(mem, kp as u64);
                    let vid = self.maps[mid][&key] as i64;
                    Ok(Some(Scalar::I64(vid)))
                }
                SYMBOL_VALOR_GET_I64_OR => {
                    let Scalar::Ptr(vp) = args[1] else {
                        panic!("expected ptr")
                    };
                    match self.vals.get(vp as usize - 0x100) {
                        Some(MockVal::Int) => Ok(Some(Scalar::I64(3))),
                        _ => Ok(Some(args[2])),
                    }
                }
                SYMBOL_MAP_LENGTH => {
                    let Scalar::Ptr(mp) = args[1] else {
                        panic!("expected ptr")
                    };
                    let mid = mp as usize - 0x200;
                    let len = self.maps.get(mid).map_or(0, BTreeMap::len) as i64;
                    Ok(Some(Scalar::I64(len)))
                }
                other => panic!("unexpected import {other}"),
            }
        }
    }

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_x = interner.intern("x");
    let sym_y = interner.intern("y");
    let sym_id = interner.intern("id");
    let i64_t = i64_ty(&mut types);
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));

    let punctum_def = DefId(9201);
    let other_def = DefId(9202);
    let sub_def = DefId(9203);
    let punctum_ty = MirType::semantic(types.intern(Type::Struct(punctum_def)));
    let other_ty = MirType::semantic(types.intern(Type::Struct(other_def)));
    let sub_ty = MirType::semantic(types.intern(Type::Struct(sub_def)));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_field_order
        .insert(punctum_def, vec![sym_x, sym_y]);
    ctx.struct_fields.insert(
        punctum_def,
        [(sym_x, i64_t), (sym_y, i64_t)].into_iter().collect(),
    );
    ctx.struct_field_order.insert(other_def, vec![sym_id]);
    ctx.struct_fields
        .insert(other_def, [(sym_id, i64_t)].into_iter().collect());
    ctx.struct_field_order.insert(sub_def, vec![sym_x]);
    ctx.struct_fields
        .insert(sub_def, [(sym_x, i64_t)].into_iter().collect());

    let run_check = |target_ty: MirType| -> bool {
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: val_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                locals: vec![local(0, val_ty), local(1, bool_t)],
                temps: vec![],
                blocks: vec![block(
                    0,
                    vec![type_check_stmt(
                        place(1),
                        MirOperand::Place(place(0)),
                        target_ty,
                        true,
                        bool_t,
                    )],
                    ret(1),
                )],
                return_ty: bool_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        let validated = ValidatedMir::new(prog, ctx.clone()).expect("valid MIR");
        let lir = decode_lowered(&validated);
        let checked = validate(&lir).expect("valid LIR");
        let punctum_val = MockVal::Ledger(BTreeMap::from([
            ("x".to_owned(), MockVal::Int),
            ("y".to_owned(), MockVal::Int),
        ]));
        let mut host = ValorStructHost::new(punctum_val);
        match run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::Ptr(0x100)],
            &mut host,
        )
        .expect("oracle")
        {
            Outcome::Returned(v) => v[0] != Scalar::I8(0),
            other => panic!("unexpected {other:?}"),
        }
    };

    assert!(run_check(punctum_ty));
    assert!(!run_check(other_ty));
    assert!(!run_check(sub_ty));
    assert!(!run_check(i64_t));
}

#[test]
fn value_runtime_array_repr_from_block_type() {
    use crate::lifecycle::LifecycleState;
    use crate::structural_eq_helper::AuxFuncs;
    use std::collections::{HashMap, HashSet};
    let mut types = TypeTable::new();
    let elem = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    ));
    let array = types.intern(Type::Array(elem));
    let int = types.intern(Type::Primitive(Primitive::Int));
    let list_int = types.intern(Type::Array(int));
    let mir_ctx = MirValidationContext::new(&types);
    let fn_map = HashMap::new();
    let def_index = HashMap::new();
    let closure_envs = HashMap::new();
    let channel_handles = HashSet::new();
    let handler_targets = HashMap::new();
    let handler_routes = HashSet::new();
    let mut aux = AuxFuncs::new(0);
    let mut data = DataTable::new();
    let mut imports = ImportTable::new(true);
    let mut lowerer = FnLowerer {
        name: "unwrap_nil_test".into(),
        mir_ctx: &mir_ctx,
        types: &types,
        fn_map: &fn_map,
        def_index: &def_index,
        closure_envs: &closure_envs,
        aux: &mut aux,
        lifecycle: LifecycleState::default(),
        lifecycle_has_error: false,
        lifecycle_err_reg_ty: None,
        ret_repr: ValueRepr::Void,
        err_repr: None,
        err_ty: None,
        err_out: false,
        is_generator: false,
        thread_arena: true,
        inline_host_rt: false,
        channel_handles: &channel_handles,
        handler_targets: &handler_targets,
        handler_routes: &handler_routes,
        channel_handlers: HashMap::new(),
        cur_channel_site: None,
        interner: None,
        data: &mut data,
        imports: &mut imports,
        arena_val: Some(ValId(0)),
        ret_out_ptr: None,
        err_ptr: None,
        mut_ref_out_slots: vec![],
        next_val: 1,
        next_block: 1,
        slots: vec![],
        local_storage: HashMap::new(),
        temp_storage: HashMap::new(),
        local_tys: HashMap::new(),
        temp_tys: HashMap::new(),
        wrapping_temps: HashMap::new(),
        proven_int_ranges: None,
        record_field_orders: HashMap::new(),
        val_reprs: HashMap::new(),
        block_val_tys: HashMap::new(),
        block_map: HashMap::new(),
        extra_blocks: vec![],
        known_variants: HashMap::new(),
    };
    let id = MirValueId(0);
    lowerer.block_val_tys.insert(id, array);
    lowerer.val_reprs.insert(id, ValueRepr::Void);
    let expected = crate::layout::classify_repr_with_channels(
        &mir_ctx,
        MirType::semantic(array),
        &lowerer.name,
        &channel_handles,
    )
    .unwrap();
    let ValueRepr::RuntimeArray(ref expected_info) = expected else {
        panic!("expected RuntimeArray repr, got {expected:?}");
    };
    let mut values = HashMap::new();
    values.insert(
        id,
        LoweredValue::RuntimeArray {
            handle: ValId(0),
            info: expected_info.clone(),
        },
    );
    let actual = lowerer.peek_operand_repr(&MirOperand::Value(id), &values);
    assert_eq!(actual, Some(expected.clone()));

    // Without block_val_tys and with a stale val_reprs entry, peek_value_repr still
    // recovers RuntimeArrayInfo directly from LoweredValue::RuntimeArray.
    let local_only = MirValueId(3);
    lowerer.val_reprs.insert(local_only, ValueRepr::Void);
    values.insert(
        local_only,
        LoweredValue::RuntimeArray {
            handle: ValId(0),
            info: expected_info.clone(),
        },
    );
    assert_eq!(
        lowerer.peek_operand_repr(&MirOperand::Value(local_only), &values),
        Some(expected.clone())
    );

    // Exercise dispatch with a runtime array whose element repr is opaque (i128).
    let unknown = MirValueId(1);
    let known = MirValueId(2);
    lowerer.block_val_tys.insert(known, list_int);
    let int_info = match crate::layout::classify_repr_with_channels(
        &mir_ctx,
        MirType::semantic(list_int),
        &lowerer.name,
        &channel_handles,
    )
    .unwrap()
    {
        ValueRepr::RuntimeArray(info) => info,
        other => panic!("expected RuntimeArray repr, got {other:?}"),
    };
    let mut cursor = BlockCursor {
        cur_bb_id: BlockId(0),
        cur_bb_params: vec![],
        insts: vec![],
        block_vals: HashMap::from([
            (
                unknown,
                LoweredValue::RuntimeArray {
                    handle: ValId(0),
                    info: expected_info.clone(),
                },
            ),
            (
                known,
                LoweredValue::RuntimeArray {
                    handle: ValId(0),
                    info: int_info,
                },
            ),
        ]),
    };
    use radix_types::MirCollectionOp;
    for (op, args) in [
        (MirCollectionOp::Sort, vec![unknown]),
        (MirCollectionOp::SortByKeys, vec![known, unknown]),
        (MirCollectionOp::Compare, vec![unknown, known]),
        (MirCollectionOp::Compare, vec![known, unknown]),
        (MirCollectionOp::Sum, vec![unknown]),
        (MirCollectionOp::ArgMax, vec![unknown]),
        (MirCollectionOp::ArgMin, vec![unknown]),
    ] {
        let args: Vec<_> = args.into_iter().map(MirOperand::Value).collect();
        let err = lowerer
            .lower_collection_op(
                &None,
                &op,
                &args,
                MirType::semantic(int),
                &mut cursor,
                &mut vec![],
            )
            .expect_err("unknown element representation must refuse");
        assert!(
            matches!(
                err,
                LowerError::Unsupported {
                    feature: "runtime-call-collection",
                    ..
                }
            ),
            "{op:?}: {err:?}"
        );
    }
}

#[test]
fn runtime_array_union_member_selection_by_info() {
    use crate::aggregate::PhysicalOrigin;
    use crate::layout::{AggregateLayoutKind, PhysicalLayout, RuntimeArrayInfo};
    use crate::lifecycle::LifecycleState;
    use crate::structural_eq_helper::AuxFuncs;
    use radix_lir::{Inst, Op};
    use std::collections::{HashMap, HashSet};

    let mut types = TypeTable::new();
    let i64_t = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let str_t = types.intern(Type::Primitive(Primitive::String));
    let bool_t = types.intern(Type::Primitive(Primitive::Bool));
    let map_int_t = types.intern(Type::Map(i64_t, i64_t));
    let map_str_t = types.intern(Type::Map(str_t, str_t));

    let list_i64_t = types.intern(Type::Array(i64_t));
    let list_str_t = types.intern(Type::Array(str_t));
    let list_bool_t = types.intern(Type::Array(bool_t));
    let list_map_int_t = types.intern(Type::Array(map_int_t));
    let list_map_str_t = types.intern(Type::Array(map_str_t));

    let union_int_str_t = types.intern(Type::Union(vec![list_i64_t, list_str_t]));
    let union_ambig_t = types.intern(Type::Union(vec![list_map_int_t, list_map_str_t]));

    let mir_ctx = MirValidationContext::new(&types);
    let channel_handles = HashSet::new();

    let classify_arr = |ty: TypeId| match crate::layout::classify_repr_with_channels(
        &mir_ctx,
        MirType::semantic(ty),
        "union_array_test",
        &channel_handles,
    )
    .unwrap()
    {
        ValueRepr::RuntimeArray(info) => info,
        other => panic!("expected RuntimeArray repr, got {other:?}"),
    };
    let classify_layout = |ty: TypeId| match crate::layout::classify_repr_with_channels(
        &mir_ctx,
        MirType::semantic(ty),
        "union_array_test",
        &channel_handles,
    )
    .unwrap()
    {
        ValueRepr::Physical(layout) => layout,
        other => panic!("expected Physical layout, got {other:?}"),
    };

    let int_info = classify_arr(list_i64_t);
    let str_info = classify_arr(list_str_t);
    let bool_info = classify_arr(list_bool_t);
    let map_int_info = classify_arr(list_map_int_t);
    let map_str_info = classify_arr(list_map_str_t);
    assert_ne!(int_info, str_info);
    assert_eq!(map_int_info, map_str_info);

    let int_str_layout = classify_layout(union_int_str_t);
    // `TypeTable::intern` sorts `Type::Union` members by `TypeId`, so construct the
    // reversed member order explicitly to verify tag selection is not order-sensitive.
    let str_int_layout = {
        let mut layout = int_str_layout.clone();
        if let AggregateLayoutKind::Union { members, .. } = &mut layout.kind {
            members.reverse();
            for (idx, m) in members.iter_mut().enumerate() {
                m.tag = i32::try_from(idx).unwrap();
            }
            assert_eq!(members[0].repr, ValueRepr::RuntimeArray(str_info.clone()));
            assert_eq!(members[1].repr, ValueRepr::RuntimeArray(int_info.clone()));
        } else {
            panic!("expected Union layout");
        }
        layout
    };
    let ambig_layout = classify_layout(union_ambig_t);

    let fn_map = HashMap::new();
    let def_index = HashMap::new();
    let closure_envs = HashMap::new();
    let handler_targets = HashMap::new();
    let handler_routes = HashSet::new();

    let write_and_inspect = |layout: &PhysicalLayout,
                             info: &RuntimeArrayInfo,
                             handle: ValId|
     -> Result<(i32, ValId), LowerError> {
        let mut aux = AuxFuncs::new(0);
        let mut data = DataTable::new();
        let mut imports = ImportTable::new(true);
        let mut lowerer = FnLowerer {
            name: "union_array_test".into(),
            mir_ctx: &mir_ctx,
            types: &types,
            fn_map: &fn_map,
            def_index: &def_index,
            closure_envs: &closure_envs,
            aux: &mut aux,
            lifecycle: LifecycleState::default(),
            lifecycle_has_error: false,
            lifecycle_err_reg_ty: None,
            ret_repr: ValueRepr::Void,
            err_repr: None,
            err_ty: None,
            err_out: false,
            is_generator: false,
            thread_arena: true,
            inline_host_rt: false,
            channel_handles: &channel_handles,
            handler_targets: &handler_targets,
            handler_routes: &handler_routes,
            channel_handlers: HashMap::new(),
            cur_channel_site: None,
            interner: None,
            data: &mut data,
            imports: &mut imports,
            arena_val: Some(ValId(0)),
            ret_out_ptr: None,
            err_ptr: None,
            mut_ref_out_slots: vec![],
            next_val: 100,
            next_block: 1,
            slots: vec![],
            local_storage: HashMap::new(),
            temp_storage: HashMap::new(),
            local_tys: HashMap::new(),
            temp_tys: HashMap::new(),
            wrapping_temps: HashMap::new(),
            proven_int_ranges: None,
            record_field_orders: HashMap::new(),
            val_reprs: HashMap::new(),
            block_val_tys: HashMap::new(),
            block_map: HashMap::new(),
            extra_blocks: vec![],
            known_variants: HashMap::new(),
        };
        let dst_addr = ValId(1);
        let mut cursor = BlockCursor {
            cur_bb_id: BlockId(0),
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: HashMap::new(),
        };
        let mut completed = vec![];
        lowerer.write_union_into_addr(
            dst_addr,
            PhysicalOrigin::Unknown,
            layout,
            LoweredValue::RuntimeArray {
                handle,
                info: info.clone(),
            },
            &mut cursor,
            &mut completed,
        )?;
        assert!(completed.is_empty());

        let AggregateLayoutKind::Union { payload_offset, .. } = &layout.kind else {
            panic!("expected Union layout");
        };
        let payload_offset = i32::try_from(*payload_offset).unwrap();
        let mut consts: HashMap<ValId, Constant> = HashMap::new();
        let mut tag_written = None;
        let mut payload_written = None;
        for Inst { results, op } in &cursor.insts {
            match op {
                Op::Const(c) => {
                    consts.insert(results[0].0, c.clone());
                }
                Op::Store {
                    addr, offset, val, ..
                } if *addr == dst_addr && *offset == 0 => {
                    if let Some(Constant::I32(tag)) = consts.get(val) {
                        tag_written = Some(*tag);
                    }
                }
                Op::Store {
                    addr, offset, val, ..
                } if *addr == dst_addr && *offset == payload_offset => {
                    payload_written = Some(*val);
                }
                _ => {}
            }
        }
        Ok((
            tag_written.expect("expected i32 tag store at offset 0"),
            payload_written.expect("expected payload handle store at payload_offset"),
        ))
    };

    // Verify Order 1 matches the classified member order (`list<i64>` tag 0, `list<string>` tag 1).
    let AggregateLayoutKind::Union { members, .. } = &int_str_layout.kind else {
        panic!("expected Union layout");
    };
    assert_eq!(members[0].repr, ValueRepr::RuntimeArray(int_info.clone()));
    assert_eq!(members[1].repr, ValueRepr::RuntimeArray(str_info.clone()));

    // Order 1: list<i64> ∪ list<string>
    assert_eq!(
        write_and_inspect(&int_str_layout, &int_info, ValId(10)).unwrap(),
        (0, ValId(10))
    );
    assert_eq!(
        write_and_inspect(&int_str_layout, &str_info, ValId(11)).unwrap(),
        (1, ValId(11))
    );

    // Order 2: list<string> ∪ list<i64>
    assert_eq!(
        write_and_inspect(&str_int_layout, &int_info, ValId(12)).unwrap(),
        (1, ValId(12))
    );
    assert_eq!(
        write_and_inspect(&str_int_layout, &str_info, ValId(13)).unwrap(),
        (0, ValId(13))
    );

    // Negative control: unmatched element representation refuses explicitly.
    let mismatch = write_and_inspect(&int_str_layout, &bool_info, ValId(14))
        .expect_err("list<bool> must not match list<i64> ∪ list<string>");
    assert!(
        matches!(
            mismatch,
            LowerError::Unsupported {
                feature: "union-member-mismatch",
                ..
            }
        ),
        "unexpected mismatch error: {mismatch:?}"
    );

    // Negative control: distinct list types sharing the same RuntimeArrayInfo remain ambiguous.
    let ambig = write_and_inspect(&ambig_layout, &map_int_info, ValId(15))
        .expect_err("list<map<i64, i64>> ∪ list<map<string, string>> shares RuntimeArrayInfo");
    assert!(
        matches!(
            ambig,
            LowerError::Unsupported {
                feature: "ambiguous-union-member",
                ..
            }
        ),
        "unexpected ambiguity error: {ambig:?}"
    );
}
