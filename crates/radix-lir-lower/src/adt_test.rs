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
    match lower_program(&validated2).expect_err("recursive enum refused") {
        LowerError::Unsupported { feature, .. } => assert_eq!(feature, "recursive-enum"),
        other => panic!("unexpected {other:?}"),
    }
}
