//! Decoded differential tests for `Option` (`T ∪ none`) physical layout,
//! `IsNil` / `IsNotNil`, `Unwrap` traps, and short-circuiting `Coalesce`.

use crate::parity_tests::clif_jit;
use crate::*;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirCallee,
    MirInterner, MirLocal, MirNamedOperand, MirOptionChainLink, MirOptionOp, MirOptionUnwrapMode,
    MirParam, MirParamMode, MirPlace, MirProgram, MirProjection, MirStatement, MirTerminator,
    MirValidationContext,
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

fn i32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)))
}

fn bool_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Bool))
}

fn scalar_matches_clif(val: clif_jit::ClifValue, lir: &Scalar) -> bool {
    clif_jit::values_match(val, lir)
}

/// 7-step decoded differential parity check on a zero-arg entry function (`fn0`).
fn assert_decoded_scalar_parity(
    program: MirProgram,
    types: &TypeTable,
    interner: &Interner,
    expected: Scalar,
) {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let clif_val = clif_jit::eval_value(&validated, interner, MirFunctionId(0));

    let lir = lower_program(&validated).expect("LIR lowering succeeds");
    let encoded1 = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded1).expect("LIR decode");
    let encoded2 = sexp::encode(&decoded).to_string_pretty();
    assert_eq!(
        encoded1, encoded2,
        "LIR sexp round-trip must be byte-identical"
    );
    let checked = validate(&decoded).expect("decoded LIR validates");

    let mut noop = NoopHost;
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut noop).expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![expected]));
    assert!(
        scalar_matches_clif(clif_val, &expected),
        "CLIF {clif_val:?} != expected {expected:?}",
    );
}

#[test]
fn option_some_none_is_nil_unwrap_and_nullable_union_parity() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = i64_ty(&mut types);
    let boolt = bool_ty(&mut types);
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));
    let none_id = types.primitive(Primitive::None);
    let union_nullable =
        MirType::semantic(types.intern(Type::Union(vec![i64t.semantic_id(), none_id])));

    let worker = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: boolt,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: i64t,
                mode: MirParamMode::Owned,
                span: span(),
            },
        ],
        locals: vec![
            local(0, boolt),
            local(1, i64t),
            local(2, opt_i64),
            local(3, boolt),
            local(4, boolt),
            local(5, i64t),
            local(6, union_nullable),
        ],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(0)),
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
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                place(1),
                            ))),
                            ty: opt_i64,
                            span: span(),
                        },
                    ),
                    // Implicit widening T -> nullable union T ∪ none
                    assign(
                        place(6),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(place(1))),
                            ty: union_nullable,
                            span: span(),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Option(MirOptionOp::IsNotNil(MirOperand::Place(
                                place(2),
                            ))),
                            ty: boolt,
                            span: span(),
                        },
                    ),
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Unary {
                                op: MirUnOp::IsNotNil,
                                operand: MirOperand::Place(place(6)),
                            },
                            ty: boolt,
                            span: span(),
                        },
                    ),
                    assign(
                        place(5),
                        MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Option(MirOptionOp::Unwrap {
                                value: MirOperand::Place(place(2)),
                                mode: MirOptionUnwrapMode::Assert,
                            }),
                            ty: i64t,
                            span: span(),
                        },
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
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(4),
                    },
                    span: span(),
                },
            ),
            block(
                5,
                vec![assign(
                    place(5),
                    MirValue {
                        id: MirValueId(5),
                        kind: MirValueKind::Option(MirOptionOp::Unwrap {
                            value: MirOperand::Place(place(6)),
                            mode: MirOptionUnwrapMode::Assume,
                        }),
                        ty: i64t,
                        span: span(),
                    },
                )],
                ret(5),
            ),
            block(
                4,
                vec![assign(
                    place(5),
                    MirValue {
                        id: MirValueId(6),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))),
                        ty: i64t,
                        span: span(),
                    },
                )],
                ret(5),
            ),
            block(
                2,
                vec![
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(7),
                            kind: MirValueKind::Option(MirOptionOp::None),
                            ty: opt_i64,
                            span: span(),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(8),
                            kind: MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(
                                place(2),
                            ))),
                            ty: boolt,
                            span: span(),
                        },
                    ),
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(9),
                            kind: MirValueKind::Unary {
                                op: MirUnOp::IsNil,
                                operand: MirOperand::Place(place(1)),
                            },
                            ty: boolt,
                            span: span(),
                        },
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(3)),
                        then_block: MirBlockId(6),
                        else_block: MirBlockId(4),
                    },
                    span: span(),
                },
            ),
            block(
                6,
                vec![assign(
                    place(5),
                    MirValue {
                        id: MirValueId(10),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(100))),
                        ty: i64t,
                        span: span(),
                    },
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(4),
                        else_block: MirBlockId(7),
                    },
                    span: span(),
                },
            ),
            block(7, vec![], ret(5)),
        ],
        return_ty: i64t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    for (flag, expected) in [(true, 42i64), (false, 100i64)] {
        let entry = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i64t)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(place(0)),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![
                            MirOperand::Constant(MirConstant::Bool(flag)),
                            MirOperand::Constant(MirConstant::Int(42)),
                        ],
                    },
                    span: span(),
                }],
                ret(0),
            )],
            return_ty: i64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };
        assert_decoded_scalar_parity(
            MirProgram {
                functions: vec![entry, worker.clone()],
            },
            &types,
            &interner,
            Scalar::I64(expected),
        );
    }
}

#[test]
fn option_unwrap_none_traps_program_logic() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = i64_ty(&mut types);
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, opt_i64), local(1, i64t)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        place(0),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Option(MirOptionOp::None),
                            ty: opt_i64,
                            span: span(),
                        },
                    ),
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Option(MirOptionOp::Unwrap {
                                value: MirOperand::Place(place(0)),
                                mode: MirOptionUnwrapMode::Assert,
                            }),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                ],
                ret(1),
            )],
            return_ty: i64t,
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
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    clif_jit::assert_traps(&validated, &interner, MirFunctionId(0), true, None);
    if clif_jit::in_trap_child() {
        return;
    }

    let lir = lower_program(&validated).expect("lower");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode");
    let checked = validate(&decoded).expect("validate");
    let mut noop = NoopHost;
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut noop).expect("oracle run");
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ),
        "expected ProgramLogic trap, got {out:?}"
    );
}

#[test]
fn option_coalesce_scalar_nil_and_short_circuit_parity() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = i64_ty(&mut types);
    let boolt = bool_ty(&mut types);
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));
    let cap = types.intern_index(radix_types::IndexExpr::Literal(2));
    let arr_ty = MirType::semantic(types.intern(Type::BoundedArray {
        element: i64t.semantic_id(),
        capacity: cap,
    }));

    let worker = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: boolt,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![
            local(0, boolt),
            local(1, opt_i64),
            local(2, arr_ty),
            local(3, i64t),
            local(4, i64t),
        ],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(2),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: arr_ty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    11,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    99,
                                ))),
                            ]),
                        },
                    },
                    span: span(),
                }],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(0)),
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
                        place(1),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Constant(
                                MirConstant::Int(77),
                            ))),
                            ty: opt_i64,
                            span: span(),
                        },
                    ),
                    // Out-of-bounds fallback must be skipped because `place(1)` is `Some(77)`.
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Place(place(1)),
                                fallback: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(2)),
                                    projections: vec![MirProjection::Index(MirOperand::Constant(
                                        MirConstant::Int(9),
                                    ))],
                                }),
                            }),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                ],
                ret(3),
            ),
            block(
                2,
                vec![
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Option(MirOptionOp::None),
                            ty: opt_i64,
                            span: span(),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Place(place(1)),
                                fallback: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(2)),
                                    projections: vec![MirProjection::Index(MirOperand::Constant(
                                        MirConstant::Int(1),
                                    ))],
                                }),
                            }),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    // Bare `Nil` coalesce yields fallback.
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Constant(MirConstant::Nil),
                                fallback: MirOperand::Place(place(3)),
                            }),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                ],
                ret(4),
            ),
        ],
        return_ty: i64t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    for (flag, expected) in [(true, 77i64), (false, 99i64)] {
        let entry = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i64t)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(place(0)),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Constant(MirConstant::Bool(flag))],
                    },
                    span: span(),
                }],
                ret(0),
            )],
            return_ty: i64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };
        let program = MirProgram {
            functions: vec![entry, worker.clone()],
        };
        if flag {
            // Verify LIR short-circuiting of `Some(77) ?? arr[9]` (skipping the OOB fallback)
            // directly against `expected = 77`.
            let mut ctx = MirValidationContext::new(&types);
            ctx.interner = MirInterner::Borrowed(&interner);
            let validated = ValidatedMir::new(program.clone(), ctx).expect("valid MIR");
            let lir = lower_program(&validated).expect("LIR lowering succeeds");
            let encoded1 = sexp::encode(&lir).to_string_pretty();
            let decoded = sexp::decode(&encoded1).expect("LIR decode");
            let encoded2 = sexp::encode(&decoded).to_string_pretty();
            assert_eq!(
                encoded1, encoded2,
                "LIR sexp round-trip must be byte-identical"
            );
            let checked = validate(&decoded).expect("decoded LIR validates");
            let mut noop = NoopHost;
            assert_eq!(
                run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut noop).expect("oracle run"),
                Outcome::Returned(vec![Scalar::I64(expected)])
            );

            // Also verify CLIF JIT parity on the in-bounds coalesce form (`Some(77) ?? arr[0]`),
            // since CLIF currently evaluates the `MirOptionOp::Coalesce` fallback eagerly.
            let mut clif_program = program;
            if let MirStatementKind::Assign {
                value:
                    MirValue {
                        kind:
                            MirValueKind::Option(MirOptionOp::Coalesce {
                                fallback: MirOperand::Place(place),
                                ..
                            }),
                        ..
                    },
                ..
            } = &mut clif_program.functions[1].blocks[1].statements[1].kind
            {
                place.projections = vec![MirProjection::Index(MirOperand::Constant(
                    MirConstant::Int(0),
                ))];
            }
            assert_decoded_scalar_parity(clif_program, &types, &interner, Scalar::I64(expected));
        } else {
            assert_decoded_scalar_parity(program, &types, &interner, Scalar::I64(expected));
        }
    }
}

#[test]
fn option_record_payload_params_returns_and_nested_field_parity() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let k_a = interner.intern("a");
    let k_b = interner.intern("b");
    let k_opt = interner.intern("opt");
    let i64t = i64_ty(&mut types);
    let i32t = i32_ty(&mut types);
    let boolt = bool_ty(&mut types);

    let rec_ty = MirType::semantic(
        types.intern(Type::Record(
            [(k_a, i64t.semantic_id()), (k_b, i32t.semantic_id())]
                .into_iter()
                .collect(),
        )),
    );
    let opt_rec_ty = MirType::semantic(types.intern(Type::Option(rec_ty.semantic_id())));
    let opt_i64_ty = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));

    let holder_ty = MirType::semantic(types.intern(Type::Record(
        [(k_opt, opt_i64_ty.semantic_id())].into_iter().collect(),
    )));

    // fn helper(maybe: Option<Record>) -> Option<Record> { return maybe }
    let helper = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: opt_rec_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, opt_rec_ty)],
        temps: vec![],
        blocks: vec![block(0, vec![], ret(0))],
        return_ty: opt_rec_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let worker = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: boolt,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![
            local(0, boolt),
            local(1, i32t),
            local(2, rec_ty),
            local(3, rec_ty),
            local(4, opt_rec_ty),
            local(5, opt_rec_ty),
            local(6, rec_ty),
            local(7, holder_ty),
            local(8, i64t),
            local(9, i64t),
            local(10, i64t),
        ],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(5))),
                            ty: i32t,
                            span: span(),
                        },
                    ),
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(2),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Record,
                                ty: rec_ty,
                                fields: MirAggregateFields::Named(vec![
                                    MirNamedOperand {
                                        name: k_a,
                                        value: MirOperand::Constant(MirConstant::Int(10)),
                                    },
                                    MirNamedOperand {
                                        name: k_b,
                                        value: MirOperand::Place(place(1)),
                                    },
                                ]),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(3),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Record,
                                ty: rec_ty,
                                fields: MirAggregateFields::Named(vec![
                                    MirNamedOperand {
                                        name: k_a,
                                        value: MirOperand::Constant(MirConstant::Int(30)),
                                    },
                                    MirNamedOperand {
                                        name: k_b,
                                        value: MirOperand::Place(place(1)),
                                    },
                                ]),
                            },
                        },
                        span: span(),
                    },
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(0)),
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
                        place(4),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                place(2),
                            ))),
                            ty: opt_rec_ty,
                            span: span(),
                        },
                    ),
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(7),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Record,
                                ty: holder_ty,
                                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                    name: k_opt,
                                    value: MirOperand::Constant(MirConstant::Int(4)),
                                }]),
                            },
                        },
                        span: span(),
                    },
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span: span(),
                },
            ),
            block(
                2,
                vec![
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Option(MirOptionOp::None),
                            ty: opt_rec_ty,
                            span: span(),
                        },
                    ),
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(7),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Record,
                                ty: holder_ty,
                                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                    name: k_opt,
                                    value: MirOperand::Constant(MirConstant::Nil),
                                }]),
                            },
                        },
                        span: span(),
                    },
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span: span(),
                },
            ),
            block(
                3,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(place(5)),
                            callee: MirCallee::Function(MirFunctionId(2)),
                            args: vec![MirOperand::Place(place(4))],
                        },
                        span: span(),
                    },
                    assign(
                        place(6),
                        MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Place(place(5)),
                                fallback: MirOperand::Place(place(3)),
                            }),
                            ty: rec_ty,
                            span: span(),
                        },
                    ),
                    assign(
                        place(8),
                        MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(6)),
                                projections: vec![MirProjection::Field(k_a)],
                            })),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(9),
                        MirValue {
                            id: MirValueId(5),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(7)),
                                    projections: vec![MirProjection::Field(k_opt)],
                                }),
                                fallback: MirOperand::Constant(MirConstant::Int(100)),
                            }),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(10),
                        MirValue {
                            id: MirValueId(6),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(place(8)),
                                rhs: MirOperand::Place(place(9)),
                            },
                            ty: i64t,
                            span: span(),
                        },
                    ),
                ],
                ret(10),
            ),
        ],
        return_ty: i64t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // present=true: 10 + 4 = 14; present=false: 30 + 100 = 130.
    for (present, expected) in [(true, 14i64), (false, 130i64)] {
        let entry = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i64t)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(place(0)),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Constant(MirConstant::Bool(present))],
                    },
                    span: span(),
                }],
                ret(0),
            )],
            return_ty: i64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };
        assert_decoded_scalar_parity(
            MirProgram {
                functions: vec![entry, worker.clone(), helper.clone()],
            },
            &types,
            &interner,
            Scalar::I64(expected),
        );
    }
}

#[test]
fn option_classified_refusals() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let k_x = interner.intern("x");
    let i64t = i64_ty(&mut types);
    let f64t =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)));
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));
    let nested_opt = MirType::semantic(types.intern(Type::Option(opt_i64.semantic_id())));
    let non_nullable_union =
        MirType::semantic(types.intern(Type::Union(vec![i64t.semantic_id(), f64t.semantic_id()])));

    // 1. Optional chain field access on a non-aggregate inner type is refused by name.
    let chain_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: opt_i64,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![local(0, opt_i64), local(1, opt_i64)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![assign(
                    place(1),
                    MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Option(MirOptionOp::Chain {
                            base: MirOperand::Place(place(0)),
                            link: MirOptionChainLink::Field(k_x),
                        }),
                        ty: opt_i64,
                        span: span(),
                    },
                )],
                ret(1),
            )],
            return_ty: opt_i64,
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
    let validated = ValidatedMir::new(chain_prog, ctx).expect("valid MIR");
    match lower_program(&validated).expect_err("chain field on scalar refused") {
        LowerError::Unsupported { feature, .. } => assert_eq!(feature, "option-chain-field"),
        other => panic!("unexpected {other:?}"),
    }

    // 2. Nested Option<Option<T>> now lowers cleanly to a 24-byte physical layout
    //    (outer tag: i8 at 0, inner Option<i64> 16 bytes at offset 8).
    let nested_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: nested_opt,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![local(0, nested_opt)],
            temps: vec![],
            blocks: vec![block(0, vec![], ret(0))],
            return_ty: nested_opt,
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
    let validated = ValidatedMir::new(nested_prog, ctx).expect("valid MIR");
    let nested_lir = lower_program(&validated).expect("nested option lowers cleanly");
    assert_eq!(nested_lir.functions[0].slots[0].size, 24);

    // 3. Non-nullable union now lowers as a physical tagged union (2-member int ∪ bool -> 16 bytes).
    let union_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: non_nullable_union,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![local(0, non_nullable_union)],
            temps: vec![],
            blocks: vec![block(0, vec![], ret(0))],
            return_ty: non_nullable_union,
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
    let validated = ValidatedMir::new(union_prog, ctx).expect("valid MIR");
    let lowered = lower_program(&validated).expect("non-nullable union lowers cleanly");
    assert_eq!(lowered.functions[0].slots[0].size, 16);
}

#[test]
fn coerce_to_repr_converts_ascii_to_text_and_boxes_scalars_and_text_to_value() {
    use radix_abi::{SYMBOL_TEXT_FROM_ASCII, SYMBOL_VALOR_I64, SYMBOL_VALOR_TEXT};
    use radix_lir::Import;
    use radix_lir_oracle::{OracleMemory, RuntimeHost};

    #[derive(Default)]
    struct CoerceHost {
        calls: Vec<String>,
        i64_args: Vec<i64>,
    }

    impl RuntimeHost for CoerceHost {
        fn call_import(
            &mut self,
            import: &Import,
            args: &[Scalar],
            _mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            self.calls.push(import.name.clone());
            match import.name.as_str() {
                SYMBOL_TEXT_FROM_ASCII => Ok(Some(Scalar::Ptr(0x1000))),
                SYMBOL_VALOR_I64 => {
                    if let Some(Scalar::I64(v)) = args.get(1) {
                        self.i64_args.push(*v);
                    }
                    Ok(Some(Scalar::Ptr(0x2000)))
                }
                SYMBOL_VALOR_TEXT => Ok(Some(Scalar::Ptr(0x3000))),
                other => panic!("unexpected import {other}"),
            }
        }
    }

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let ascii_ty = MirType::semantic(types.primitive(Primitive::Ascii));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let value_ty = MirType::semantic(types.primitive(Primitive::Value));
    let i64t = i64_ty(&mut types);
    let opt_ascii = MirType::semantic(types.intern(Type::Option(ascii_ty.semantic_id())));
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));
    let opt_text = MirType::semantic(types.intern(Type::Option(text_ty.semantic_id())));

    let run_unwrap_coerce = |types: &TypeTable,
                             interner: &Interner,
                             opt_ty: MirType,
                             dst_ty: MirType,
                             arg: MirOperand|
     -> (Outcome, CoerceHost) {
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, opt_ty), local(1, dst_ty)],
                temps: vec![],
                blocks: vec![block(
                    0,
                    vec![
                        assign(
                            place(0),
                            MirValue {
                                id: MirValueId(0),
                                ty: opt_ty,
                                kind: MirValueKind::Option(MirOptionOp::Some(arg)),
                                span: span(),
                            },
                        ),
                        assign(
                            place(1),
                            MirValue {
                                id: MirValueId(1),
                                ty: dst_ty,
                                kind: MirValueKind::Option(MirOptionOp::Unwrap {
                                    value: MirOperand::Place(place(0)),
                                    mode: MirOptionUnwrapMode::Assert,
                                }),
                                span: span(),
                            },
                        ),
                    ],
                    ret(1),
                )],
                return_ty: dst_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        let mut ctx = MirValidationContext::new(types);
        ctx.interner = MirInterner::Borrowed(interner);
        let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
        let lir = lower_program(&validated).expect("LIR lowering succeeds");
        let encoded1 = sexp::encode(&lir).to_string_pretty();
        let decoded = sexp::decode(&encoded1).expect("LIR decode");
        assert_eq!(encoded1, sexp::encode(&decoded).to_string_pretty());
        let checked = validate(&decoded).expect("decoded LIR validates");
        let mut host = CoerceHost::default();
        let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle run");
        (out, host)
    };

    // 1. Ascii -> Text must convert via SYMBOL_TEXT_FROM_ASCII (NUL-terminated -> len-prefixed).
    let ascii_sym = interner.intern("hello");
    let (out, host) = run_unwrap_coerce(
        &types,
        &interner,
        opt_ascii,
        text_ty,
        MirOperand::Constant(MirConstant::Ascii(ascii_sym)),
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x1000)]));
    assert_eq!(host.calls, vec![SYMBOL_TEXT_FROM_ASCII]);

    // 2. i64 -> Value boxes via SYMBOL_VALOR_I64.
    let (out, host) = run_unwrap_coerce(
        &types,
        &interner,
        opt_i64,
        value_ty,
        MirOperand::Constant(MirConstant::Int(42)),
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x2000)]));
    assert_eq!(host.calls, vec![SYMBOL_VALOR_I64]);
    assert_eq!(host.i64_args, vec![42]);

    // 3. Text -> Value boxes via SYMBOL_VALOR_TEXT.
    let text_sym = interner.intern("world");
    let (out, host) = run_unwrap_coerce(
        &types,
        &interner,
        opt_text,
        value_ty,
        MirOperand::Constant(MirConstant::String(text_sym)),
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x3000)]));
    assert_eq!(host.calls, vec![SYMBOL_VALOR_TEXT]);
}

#[test]
fn nested_option_distinguishes_none_some_none_and_some_some_on_oracle() {
    use radix_lir_oracle::NoopHost;

    let decode_lowered = |validated: &ValidatedMir| {
        let lir = lower_program(validated).expect("LIR lowering succeeds");
        let encoded = sexp::encode(&lir).to_string_pretty();
        let decoded = sexp::decode(&encoded).expect("LIR decode");
        assert_eq!(encoded, sexp::encode(&decoded).to_string_pretty());
        decoded
    };

    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = i64_ty(&mut types);
    let i32_t = i32_ty(&mut types);
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64_t.semantic_id())));
    let opt_opt_i64 = MirType::semantic(types.intern(Type::Option(opt_i64.semantic_id())));

    let run_nested = |outer_kind: u8, inner_val: i32| -> (bool, bool, i64) {
        let mut stmts = Vec::new();
        match outer_kind {
            0 => stmts.push(assign(
                place(1),
                MirValue {
                    id: MirValueId(0),
                    ty: opt_opt_i64,
                    kind: MirValueKind::Option(MirOptionOp::None),
                    span: span(),
                },
            )),
            1 => {
                stmts.push(assign(
                    place(0),
                    MirValue {
                        id: MirValueId(0),
                        ty: opt_i64,
                        kind: MirValueKind::Option(MirOptionOp::None),
                        span: span(),
                    },
                ));
                stmts.push(assign(
                    place(1),
                    MirValue {
                        id: MirValueId(1),
                        ty: opt_opt_i64,
                        kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(place(0)))),
                        span: span(),
                    },
                ));
            }
            _ => {
                stmts.push(assign(
                    place(4),
                    MirValue {
                        id: MirValueId(0),
                        ty: i32_t,
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                            i64::from(inner_val),
                        ))),
                        span: span(),
                    },
                ));
                stmts.push(assign(
                    place(0),
                    MirValue {
                        id: MirValueId(1),
                        ty: opt_i64,
                        kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(place(4)))),
                        span: span(),
                    },
                ));
                stmts.push(assign(
                    place(1),
                    MirValue {
                        id: MirValueId(2),
                        ty: opt_opt_i64,
                        kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(place(0)))),
                        span: span(),
                    },
                ));
            }
        }
        let locals = vec![
            local(0, opt_i64),
            local(1, opt_opt_i64),
            local(2, bool_t),
            local(3, i64_t),
            local(4, i32_t),
        ];
        let eval = |extra: Vec<MirStatement>, ret_local: u32, ret_ty: MirType| -> Scalar {
            let mut all = stmts.clone();
            all.extend(extra);
            let prog = MirProgram {
                functions: vec![MirFunction {
                    id: MirFunctionId(0),
                    source: None,
                    name: None,
                    params: vec![],
                    locals: locals.clone(),
                    temps: vec![],
                    blocks: vec![block(0, all, ret(ret_local))],
                    return_ty: ret_ty,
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
            let lir = decode_lowered(&ValidatedMir::new(prog, ctx).expect("valid MIR"));
            let checked = validate(&lir).expect("valid LIR");
            match run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle") {
                Outcome::Returned(v) => v[0],
                other => panic!("unexpected {other:?}"),
            }
        };

        let outer_is_nil = eval(
            vec![assign(
                place(2),
                MirValue {
                    id: MirValueId(10),
                    ty: bool_t,
                    kind: MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(place(1)))),
                    span: span(),
                },
            )],
            2,
            bool_t,
        ) != Scalar::I8(0);
        if outer_kind == 0 {
            return (outer_is_nil, true, 0);
        }

        let unwrap_outer = assign(
            place(0),
            MirValue {
                id: MirValueId(20),
                ty: opt_i64,
                kind: MirValueKind::Option(MirOptionOp::Unwrap {
                    value: MirOperand::Place(place(1)),
                    mode: MirOptionUnwrapMode::Assert,
                }),
                span: span(),
            },
        );
        let inner_is_nil = eval(
            vec![
                unwrap_outer.clone(),
                assign(
                    place(2),
                    MirValue {
                        id: MirValueId(21),
                        ty: bool_t,
                        kind: MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(place(0)))),
                        span: span(),
                    },
                ),
            ],
            2,
            bool_t,
        ) != Scalar::I8(0);
        if outer_kind == 1 {
            return (outer_is_nil, inner_is_nil, 0);
        }

        let val = match eval(
            vec![
                unwrap_outer,
                assign(
                    place(3),
                    MirValue {
                        id: MirValueId(22),
                        ty: i64_t,
                        kind: MirValueKind::Option(MirOptionOp::Unwrap {
                            value: MirOperand::Place(place(0)),
                            mode: MirOptionUnwrapMode::Assert,
                        }),
                        span: span(),
                    },
                ),
            ],
            3,
            i64_t,
        ) {
            Scalar::I64(n) => n,
            other => panic!("unexpected {other:?}"),
        };
        (outer_is_nil, inner_is_nil, val)
    };

    assert_eq!(run_nested(0, 0), (true, true, 0));
    assert_eq!(run_nested(1, 0), (false, true, 0));
    assert_eq!(run_nested(2, 77), (false, false, 77));
}

#[test]
fn option_chain_fault_enum_nuntius_returns_trap_sentence_on_oracle() {
    use radix_lir_oracle::NoopHost;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_nuntius = interner.intern("nuntius");
    let fault_def = DefId(9100);
    let neg_def = DefId(9101);
    let oob_def = DefId(9102);

    let fault_ty = MirType::semantic(types.intern(Type::Enum(fault_def)));
    let opt_fault = MirType::semantic(types.intern(Type::Option(fault_ty.semantic_id())));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let opt_text = MirType::semantic(types.intern(Type::Option(text_ty.semantic_id())));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants.insert(fault_def, vec![neg_def, oob_def]);
    ctx.variant_parents.insert(neg_def, fault_def);
    ctx.variant_parents.insert(oob_def, fault_def);
    ctx.variant_field_order.insert(neg_def, vec![]);
    ctx.variant_field_order.insert(oob_def, vec![]);
    ctx.variant_fields.insert(neg_def, Default::default());
    ctx.variant_fields.insert(oob_def, Default::default());
    ctx.display_names.insert(fault_def, "IndexFault".to_owned());
    ctx.display_names
        .insert(neg_def, "IndexFault.NegativeIndex".to_owned());
    ctx.display_names
        .insert(oob_def, "IndexFault.ListWindowOutOfBounds".to_owned());

    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, fault_ty),
                local(1, opt_fault),
                local(2, opt_text),
                local(3, text_ty),
            ],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(0),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::EnumVariant(neg_def),
                                ty: fault_ty,
                                fields: MirAggregateFields::Named(vec![]),
                            },
                        },
                        span: span(),
                    },
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(0),
                            ty: opt_fault,
                            kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                place(0),
                            ))),
                            span: span(),
                        },
                    ),
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(1),
                            ty: opt_text,
                            kind: MirValueKind::Option(MirOptionOp::Chain {
                                base: MirOperand::Place(place(1)),
                                link: MirOptionChainLink::Field(sym_nuntius),
                            }),
                            span: span(),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(2),
                            ty: text_ty,
                            kind: MirValueKind::Option(MirOptionOp::Unwrap {
                                value: MirOperand::Place(place(2)),
                                mode: MirOptionUnwrapMode::Assert,
                            }),
                            span: span(),
                        },
                    ),
                ],
                ret(3),
            )],
            return_ty: text_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("LIR lowering succeeds");
    let encoded = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded).expect("LIR decode");
    let checked = validate(&decoded).expect("valid LIR");
    let has_msg = decoded
        .data
        .iter()
        .any(|d| d.bytes.len() >= 8 && &d.bytes[8..] == b"expected non-negative integer index");
    assert!(
        has_msg,
        "expected NegativeIndex fault sentence in data section"
    );
    match run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle") {
        Outcome::Returned(v) => assert!(matches!(v.as_slice(), [Scalar::Ptr(p)] if *p != 0)),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn union_nil_into_option_and_option_unwrap_coercion_on_oracle() {
    use radix_lir_oracle::NoopHost;

    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = i64_ty(&mut types);
    let none_ty = types.primitive(Primitive::None);
    let union_i64_none =
        MirType::semantic(types.intern(Type::Union(vec![i64_t.semantic_id(), none_ty])));
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64_t.semantic_id())));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));

    let eval_prog = |stmts: Vec<MirStatement>, ret_local: u32, ret_ty: MirType| -> Scalar {
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![
                    local(0, union_i64_none),
                    local(1, opt_i64),
                    local(2, bool_t),
                    local(3, i64_t),
                ],
                temps: vec![],
                blocks: vec![block(0, stmts, ret(ret_local))],
                return_ty: ret_ty,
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
        let lir = lower_program(&ValidatedMir::new(prog, ctx).expect("valid MIR"))
            .expect("LIR lowering succeeds");
        let encoded = sexp::encode(&lir).to_string_pretty();
        let decoded = sexp::decode(&encoded).expect("LIR decode");
        let checked = validate(&decoded).expect("valid LIR");
        match run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle") {
            Outcome::Returned(v) => v[0],
            other => panic!("unexpected {other:?}"),
        }
    };

    let run_case = |input: MirOperand| -> (bool, Option<i64>) {
        let mut stmts = vec![
            assign(
                place(0),
                MirValue {
                    id: MirValueId(0),
                    ty: union_i64_none,
                    kind: MirValueKind::Operand(input),
                    span: span(),
                },
            ),
            assign(
                place(1),
                MirValue {
                    id: MirValueId(1),
                    ty: opt_i64,
                    kind: MirValueKind::Operand(MirOperand::Place(place(0))),
                    span: span(),
                },
            ),
            assign(
                place(2),
                MirValue {
                    id: MirValueId(2),
                    ty: bool_t,
                    kind: MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(place(1)))),
                    span: span(),
                },
            ),
        ];
        let is_nil = eval_prog(stmts.clone(), 2, bool_t) != Scalar::I8(0);
        if is_nil {
            return (true, None);
        }
        stmts.push(assign(
            place(3),
            MirValue {
                id: MirValueId(3),
                ty: i64_t,
                kind: MirValueKind::Operand(MirOperand::Place(place(1))),
                span: span(),
            },
        ));
        let n = match eval_prog(stmts, 3, i64_t) {
            Scalar::I64(n) => n,
            other => panic!("unexpected {other:?}"),
        };
        (false, Some(n))
    };

    assert_eq!(
        run_case(MirOperand::Constant(MirConstant::Nil)),
        (true, None)
    );
    assert_eq!(
        run_case(MirOperand::Constant(MirConstant::Int(99))),
        (false, Some(99))
    );
}

fn assert_direct_message_traps(program: &Program, func: &Function, expected_trap_blocks: usize) {
    let trap_idx = program
        .imports
        .iter()
        .position(|imp| imp.name == radix_abi::SYMBOL_TRAP)
        .expect("program must import SYMBOL_TRAP");
    let trap_id = radix_lir::ImportId(u32::try_from(trap_idx).expect("import id fits in u32"));

    let mut const_i8_ones = std::collections::HashSet::new();
    let mut trap_blocks = 0;

    for block in &func.blocks {
        for inst in &block.insts {
            if matches!(inst.op, Op::Const(Constant::I8(1))) {
                const_i8_ones.extend(inst.results.iter().map(|(id, _)| *id));
            }
        }
    }

    for block in &func.blocks {
        if let Term::Branch { cond, .. } = block.term {
            assert!(
                !const_i8_ones.contains(&cond),
                "block {:?} must not branch on Constant::I8(1)",
                block.id
            );
        }
        let any_rt_trap = block
            .insts
            .iter()
            .any(|inst| matches!(inst.op, Op::CallImport { import, .. } if import == trap_id));
        if any_rt_trap {
            trap_blocks += 1;
            let last_is_rt_trap = block.insts.last().is_some_and(
                |inst| matches!(inst.op, Op::CallImport { import, .. } if import == trap_id),
            );
            assert!(
                last_is_rt_trap,
                "__faber_rt_v1_trap must be the last instruction in block {:?}",
                block.id
            );
            assert_eq!(
                block.term,
                Term::Trap {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                },
                "block {:?} must terminate directly with Term::Trap",
                block.id
            );
        }
    }

    assert_eq!(
        trap_blocks, expected_trap_blocks,
        "unexpected number of direct trap blocks"
    );
}

#[test]
fn option_unwrap_nil_emits_direct_trap_without_branch() {
    use crate::lifecycle::LifecycleState;
    use crate::structural_eq_helper::AuxFuncs;
    use crate::{BlockCursor, DataTable, FnLowerer, ImportTable, ScalarPolicy, scalar};
    use radix_lir::{BlockId, Ty, ValId};
    use radix_lir_oracle::RuntimeHost;
    use std::collections::{HashMap, HashSet};

    struct TrapHost(Vec<(String, i32)>);
    impl RuntimeHost for TrapHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            mem: &mut radix_lir_oracle::OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            assert_eq!(import.name, radix_abi::SYMBOL_TRAP);
            let [Scalar::Ptr(_), Scalar::Ptr(msg_ptr), Scalar::I32(kind)] = args else {
                panic!("unexpected trap args: {args:?}");
            };
            let len_bytes = mem.read(*msg_ptr, 8).expect("read text len");
            let len = i64::from_le_bytes(len_bytes.try_into().expect("8-byte len"));
            let raw = mem
                .read(
                    *msg_ptr + 8,
                    usize::try_from(len).expect("non-negative len"),
                )
                .expect("read text bytes");
            self.0
                .push((String::from_utf8(raw.to_vec()).expect("utf8 text"), *kind));
            Ok(None)
        }
    }

    let types = TypeTable::new();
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
    let i64_info = scalar(Ty::I64, ScalarPolicy::TrappingSigned, 64);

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
        ret_repr: ValueRepr::Scalar(i64_info),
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
    let mut cursor = BlockCursor {
        cur_bb_id: BlockId(0),
        cur_bb_params: vec![(ValId(0), Ty::Ptr)],
        insts: vec![],
        block_vals: HashMap::new(),
    };
    let mut completed = vec![];

    let op = MirOptionOp::Unwrap {
        value: MirOperand::Constant(MirConstant::Nil),
        mode: MirOptionUnwrapMode::Assert,
    };
    let dummy = lowerer
        .lower_option_op(
            &op,
            &ValueRepr::Scalar(i64_info),
            &mut cursor,
            &mut completed,
        )
        .expect("lowering unwrap(nil) succeeds");
    let LoweredValue::Scalar(dummy_val, _) = dummy else {
        panic!("expected dummy scalar, got {dummy:?}");
    };
    assert_ne!(
        cursor.cur_bb_id,
        BlockId(0),
        "cursor must advance to a fresh dead block after direct Term::Trap"
    );
    completed.push(Block {
        id: cursor.cur_bb_id,
        hint: BlockHint::Normal,
        params: cursor.cur_bb_params,
        insts: cursor.insts,
        term: Term::Return {
            vals: vec![dummy_val],
        },
    });
    completed.extend(lowerer.extra_blocks);

    let mut func = Function {
        id: FuncId(0),
        name: "unwrap_nil_test".into(),
        sig: radix_lir::Sig {
            cc: radix_lir::CallConv::FaberFast,
            params: vec![Ty::Ptr],
            rets: vec![Ty::I64],
        },
        section: None,
        slots: lowerer.slots,
        blocks: completed,
    };
    crate::cleanup::cleanup_function(&mut func);

    let program = Program {
        name: "unwrap_nil_test".into(),
        imports: imports.into_vec(),
        data: data.into_vec(),
        functions: vec![func],
        entries: vec![],
    };
    let encoded = sexp::encode(&program).to_string_pretty();
    let decoded = sexp::decode(&encoded).expect("LIR decode");
    let checked = validate(&decoded).expect("valid LIR");

    assert_eq!(
        checked.program().functions[0].blocks.len(),
        1,
        "dead block after direct unwrap(nil) trap must be pruned"
    );
    assert_direct_message_traps(checked.program(), &checked.program().functions[0], 1);

    let mut host = TrapHost(Vec::new());
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle run");
    assert_eq!(
        out,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0,
        }
    );
    assert_eq!(
        host.0,
        vec![(
            radix_runtime_contract::trap::text::UNWRAP_OF_NIHIL.to_owned(),
            radix_abi::TRAP_KIND_PROGRAM_LOGIC,
        )]
    );
}

#[test]
fn box_union_to_unknown_fallback_emits_direct_trap() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = i64_ty(&mut types);
    let bt = bool_ty(&mut types);
    let union_ty =
        MirType::semantic(types.intern(Type::Union(vec![i64t.semantic_id(), bt.semantic_id()])));
    let unknown_ty = MirType::semantic(types.primitive(Primitive::Unknown));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: union_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![local(0, union_ty), local(1, unknown_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![assign(
                    place(1),
                    MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(place(0))),
                        ty: unknown_ty,
                        span: span(),
                    },
                )],
                ret(1),
            )],
            return_ty: unknown_ty,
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
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("LIR lowering succeeds");
    let encoded = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded).expect("LIR decode");
    let checked = validate(&decoded).expect("valid LIR");

    assert_direct_message_traps(checked.program(), &checked.program().functions[0], 1);
    assert!(
        !checked.program().functions[0].blocks.iter().any(|b| {
            matches!(b.term, Term::Jump { .. })
                && b.insts
                    .iter()
                    .any(|i| matches!(i.op, Op::Const(Constant::NullPtr)))
        }),
        "exhaustive fallback must not jump to done_bb with a dummy null_ptr"
    );
    assert!(
        decoded.data.iter().any(|d| d.bytes.len() >= 8
            && &d.bytes[8..]
                == radix_runtime_contract::trap::text::MUT_UNION_MEMBER_CHANGED.as_bytes()),
        "expected MUT_UNION_MEMBER_CHANGED message in data section"
    );
}
