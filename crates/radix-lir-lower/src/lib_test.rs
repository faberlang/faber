use super::*;
use radix_lexer::Span;
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirBlock, MirLocal, MirParam, MirParamMode, MirProgram, MirStatement, MirTerminator,
    MirValidationContext,
};

#[test]
fn lowers_trapping_add_and_executes_on_oracle() {
    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: int_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: int_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                                rhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(1)),
                                    projections: vec![],
                                }),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(2)),
                        projections: vec![],
                    }))),
                    span,
                },
                span,
            }],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };

    let ctx = MirValidationContext::new(&types);
    let mir_input = ValidatedMir::new(program, ctx).expect("valid mir");
    let lir = lower_program(&mir_input).expect("lower to lir");
    let lir_output = validate(&lir).expect("valid lir");

    let section = lower_to_sexp(&mir_input).expect("lower to sexp");
    assert!(section.starts_with("+++ sexp lir\n"));

    let mut host = NoopHost;
    assert_eq!(
        run(
            &lir_output,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(20), Scalar::I64(22)],
            &mut host
        )
        .expect("oracle run"),
        Outcome::Returned(vec![Scalar::I64(42)])
    );
    assert_eq!(
        run(
            &lir_output,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(i64::MAX), Scalar::I64(1)],
            &mut host
        )
        .expect("oracle trap"),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
}

#[test]
fn trapping_neg_traps_on_i64_min_and_saturating_mul_is_refused() {
    let mut types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let sat_ty = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::I32)));
    let span = Span::default();

    let neg_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Owned,
                span,
            }],
            locals: vec![MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Unary {
                                op: MirUnOp::Neg,
                                operand: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(1)),
                        projections: vec![],
                    }))),
                    span,
                },
                span,
            }],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };

    let mir_input =
        ValidatedMir::new(neg_prog, MirValidationContext::new(&types)).expect("valid neg mir");
    let lir = lower_program(&mir_input).expect("lower neg");
    let lir_output = validate(&lir).expect("valid neg lir");
    let mut host = NoopHost;
    assert_eq!(
        run(
            &lir_output,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(5)],
            &mut host
        )
        .expect("neg 5"),
        Outcome::Returned(vec![Scalar::I64(-5)])
    );
    assert_eq!(
        run(
            &lir_output,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(i64::MIN)],
            &mut host
        )
        .expect("neg MIN"),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );

    let sat_mul_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: sat_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: sat_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: sat_ty,
                mutable: false,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                                rhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(1)),
                                    projections: vec![],
                                }),
                            },
                            ty: sat_ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(2)),
                        projections: vec![],
                    }))),
                    span,
                },
                span,
            }],
            return_ty: sat_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    let validated_sat =
        ValidatedMir::new(sat_mul_prog, MirValidationContext::new(&types)).expect("valid sat mir");
    let lir = lower_program(&validated_sat).expect("saturating mul lowers");
    let checked = validate(&lir).expect("valid sat lir");
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I32(100_000), Scalar::I32(100_000)],
            &mut host
        )
        .expect("sat mul"),
        Outcome::Returned(vec![Scalar::I32(i32::MAX)])
    );
}

fn unary_mir(ty: MirType, op: MirUnOp) -> MirProgram {
    let span = Span::default();
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty,
                mode: MirParamMode::Owned,
                span,
            }],
            locals: vec![MirLocal {
                id: MirLocalId(1),
                name: None,
                ty,
                mutable: false,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Unary {
                                op,
                                operand: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                            },
                            ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(1)),
                        projections: vec![],
                    }))),
                    span,
                },
                span,
            }],
            return_ty: ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    }
}

fn binary_mir(ty: MirType, op: MirBinOp) -> MirProgram {
    let span = Span::default();
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![MirLocal {
                id: MirLocalId(2),
                name: None,
                ty,
                mutable: false,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op,
                                lhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                                rhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(1)),
                                    projections: vec![],
                                }),
                            },
                            ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(2)),
                        projections: vec![],
                    }))),
                    span,
                },
                span,
            }],
            return_ty: ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    }
}

/// A shift over two independently typed places: the shifted value and the count.
fn shift_mir(lhs_ty: MirType, count_ty: MirType, op: MirBinOp) -> MirProgram {
    widening_shift_mir(lhs_ty, count_ty, lhs_ty, op)
}

fn widening_shift_mir(
    lhs_ty: MirType,
    count_ty: MirType,
    result_ty: MirType,
    op: MirBinOp,
) -> MirProgram {
    let span = Span::default();
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: lhs_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: count_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: result_ty,
                mutable: false,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op,
                                lhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                                rhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(1)),
                                    projections: vec![],
                                }),
                            },
                            ty: result_ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(2)),
                        projections: vec![],
                    }))),
                    span,
                },
                span,
            }],
            return_ty: result_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    }
}

/// Lower, validate, and run `op` over `(value, count)` pairs on the oracle.
fn run_shift(
    types: &TypeTable,
    lhs_ty: MirType,
    count_ty: MirType,
    op: MirBinOp,
    cases: &[(Scalar, Scalar, Outcome)],
) {
    let input = ValidatedMir::new(
        shift_mir(lhs_ty, count_ty, op),
        MirValidationContext::new(types),
    )
    .expect("valid shift mir");
    let lir = lower_program(&input).expect("lower shift");
    let checked = validate(&lir).expect("valid shift lir");
    let mut host = NoopHost;
    for (value, count, expected) in cases {
        assert_eq!(
            run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), *value, *count],
                &mut host
            )
            .unwrap_or_else(|err| panic!("oracle run failed for {value:?}, {count:?}: {err:?}")),
            *expected,
            "unexpected outcome for {op:?}({value:?}, {count:?})"
        );
    }
}

fn assert_slot_store_ty(func: &Function, target: SlotId, expected: Ty) {
    let mut val_types = HashMap::new();
    let mut slot_addrs = HashMap::new();
    for block in &func.blocks {
        for &(val, ty) in &block.params {
            val_types.insert(val, ty);
        }
        for inst in &block.insts {
            for &(val, ty) in &inst.results {
                val_types.insert(val, ty);
            }
            if let Op::StackAddr(slot) = inst.op
                && let Some(&(addr, _)) = inst.results.first()
            {
                slot_addrs.insert(addr, slot);
            }
        }
    }
    let mut checked_stores = 0usize;
    for block in &func.blocks {
        for inst in &block.insts {
            if let Op::Store { addr, val, .. } = inst.op
                && slot_addrs.get(&addr) == Some(&target)
            {
                assert_eq!(
                    val_types.get(&val).copied(),
                    Some(expected),
                    "expected stored SSA value for {target:?} to have type {expected:?}"
                );
                checked_stores += 1;
            }
        }
    }
    if checked_stores == 0 && !func.slots.iter().any(|s| s.id == target) {
        let ret_tys: Vec<Ty> = func
            .blocks
            .iter()
            .filter_map(|block| match &block.term {
                Term::Return { vals } if vals.len() == 1 => val_types.get(&vals[0]).copied(),
                _ => None,
            })
            .collect();
        assert!(
            !ret_tys.is_empty() && ret_tys.iter().all(|&ty| ty == expected),
            "expected eliminated {target:?} to return {expected:?}, got {ret_tys:?}"
        );
        return;
    }
    assert!(
        checked_stores > 0,
        "expected at least one store to {target:?}"
    );
}

#[test]
fn widening_shr() {
    let mut types = TypeTable::new();
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let i16_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I16)));
    let u16_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U16)));
    let i32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)));
    let mut host = NoopHost;

    let signed_mir = ValidatedMir::new(
        widening_shift_mir(i8_ty, i32_ty, i16_ty, MirBinOp::Shr),
        MirValidationContext::new(&types),
    )
    .expect("valid signed widening shr mir");
    let signed_lir = lower_program(&signed_mir).expect("lower signed widening shr");
    let signed_checked = validate(&signed_lir).expect("valid signed widening shr lir");
    assert_slot_store_ty(&signed_lir.functions[0], SlotId(2), Ty::I16);
    for (value, count, expected) in [
        (
            Scalar::I8(-8),
            Scalar::I32(100),
            Outcome::Returned(vec![Scalar::I16(-1)]),
        ),
        (
            Scalar::I8(-8),
            Scalar::I32(1),
            Outcome::Returned(vec![Scalar::I16(-4)]),
        ),
        (
            Scalar::I8(-8),
            Scalar::I32(0),
            Outcome::Returned(vec![Scalar::I16(-8)]),
        ),
        (
            Scalar::I8(-8),
            Scalar::I32(8),
            Outcome::Returned(vec![Scalar::I16(-1)]),
        ),
    ] {
        assert_eq!(
            run(
                &signed_checked,
                FuncId(0),
                &[Scalar::Ptr(0), value, count],
                &mut host
            )
            .unwrap_or_else(|err| panic!("oracle run failed for {value:?}, {count:?}: {err:?}")),
            expected,
            "unexpected signed widening Shr outcome for ({value:?}, {count:?})"
        );
    }

    let unsigned_mir = ValidatedMir::new(
        widening_shift_mir(u8_ty, i32_ty, u16_ty, MirBinOp::Shr),
        MirValidationContext::new(&types),
    )
    .expect("valid unsigned widening shr mir");
    let unsigned_lir = lower_program(&unsigned_mir).expect("lower unsigned widening shr");
    let unsigned_checked = validate(&unsigned_lir).expect("valid unsigned widening shr lir");
    assert_slot_store_ty(&unsigned_lir.functions[0], SlotId(2), Ty::I16);
    for (value, count, expected) in [
        (
            Scalar::I8(248u8 as i8),
            Scalar::I32(1),
            Outcome::Returned(vec![Scalar::I16(124)]),
        ),
        (
            Scalar::I8(248u8 as i8),
            Scalar::I32(0),
            Outcome::Returned(vec![Scalar::I16(248)]),
        ),
        (
            Scalar::I8(248u8 as i8),
            Scalar::I32(8),
            Outcome::Returned(vec![Scalar::I16(0)]),
        ),
    ] {
        assert_eq!(
            run(
                &unsigned_checked,
                FuncId(0),
                &[Scalar::Ptr(0), value, count],
                &mut host
            )
            .unwrap_or_else(|err| panic!("oracle run failed for {value:?}, {count:?}: {err:?}")),
            expected,
            "unexpected unsigned widening Shr outcome for ({value:?}, {count:?})"
        );
    }
}

#[test]
fn widening_signed_shl() {
    let mut types = TypeTable::new();
    let i6 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(6),
    )));
    let i8 = MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let i16 =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I16)));
    let i32 =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)));
    for (lhs_ty, result_ty, cases) in [
        (
            i6,
            i8,
            vec![
                (
                    Scalar::I8(1),
                    Scalar::I32(6),
                    Outcome::Returned(vec![Scalar::I8(64)]),
                ),
                (
                    Scalar::I8(-1),
                    Scalar::I32(7),
                    Outcome::Returned(vec![Scalar::I8(-128)]),
                ),
                (
                    Scalar::I8(1),
                    Scalar::I32(7),
                    Outcome::Trapped {
                        kind: TrapKind::StoreOverflow,
                        site: 0,
                    },
                ),
                (
                    Scalar::I8(1),
                    Scalar::I32(-1),
                    Outcome::Trapped {
                        kind: TrapKind::ProgramLogic,
                        site: 0,
                    },
                ),
                (
                    Scalar::I8(0),
                    Scalar::I32(259),
                    Outcome::Returned(vec![Scalar::I8(0)]),
                ),
                (
                    Scalar::I8(1),
                    Scalar::I32(259),
                    Outcome::Trapped {
                        kind: TrapKind::StoreOverflow,
                        site: 0,
                    },
                ),
            ],
        ),
        (
            i8,
            i16,
            vec![
                (
                    Scalar::I8(1),
                    Scalar::I32(8),
                    Outcome::Returned(vec![Scalar::I16(256)]),
                ),
                (
                    Scalar::I8(-1),
                    Scalar::I32(8),
                    Outcome::Returned(vec![Scalar::I16(-256)]),
                ),
            ],
        ),
    ] {
        let mir = ValidatedMir::new(
            widening_shift_mir(lhs_ty, i32, result_ty, MirBinOp::Shl),
            MirValidationContext::new(&types),
        )
        .expect("valid shift mir");
        let lir = lower_program(&mir).expect("lower shift");
        let checked = validate(&lir).expect("valid shift lir");
        for (value, count, expected) in cases {
            assert_eq!(
                run(
                    &checked,
                    FuncId(0),
                    &[Scalar::Ptr(0), value, count],
                    &mut NoopHost
                )
                .unwrap(),
                expected,
                "{value:?} << {count:?}"
            );
        }
    }
}

#[test]
fn negative_shift_count_traps_on_exact_integers() {
    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));

    // The MIR evaluator raises `negative shift count` (the program-logic trap
    // class) for the exact-integer routes; in-range shifts keep exact values.
    run_shift(
        &types,
        int_ty,
        int_ty,
        MirBinOp::Shl,
        &[
            (
                Scalar::I64(5),
                Scalar::I64(2),
                Outcome::Returned(vec![Scalar::I64(20)]),
            ),
            (
                Scalar::I64(5),
                Scalar::I64(-1),
                Outcome::Trapped {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                },
            ),
        ],
    );
    run_shift(
        &types,
        int_ty,
        int_ty,
        MirBinOp::Shr,
        &[
            (
                Scalar::I64(-20),
                Scalar::I64(2),
                Outcome::Returned(vec![Scalar::I64(-5)]),
            ),
            (
                Scalar::I64(5),
                Scalar::I64(-1),
                Outcome::Trapped {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                },
            ),
        ],
    );
}

#[test]
fn raw_bits_shifts_trap_negative_counts_and_shift_out_oversized_counts() {
    let mut types = TypeTable::new();
    let bits_ty = MirType::semantic(types.intern(Type::Bits(BitsWidth::B8)));
    // A wider signed count exercises the guard and conversion together.
    let count_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)));

    // A `b8` pattern is zero-extended, so `Scalar::I8(-1)` carries 0xff.
    run_shift(
        &types,
        bits_ty,
        count_ty,
        MirBinOp::Shl,
        &[
            (
                Scalar::I8(1),
                Scalar::I32(3),
                Outcome::Returned(vec![Scalar::I8(8)]),
            ),
            (
                Scalar::I8(-1),
                Scalar::I32(8),
                Outcome::Returned(vec![Scalar::I8(0)]),
            ),
            (
                Scalar::I8(-1),
                Scalar::I32(-1),
                Outcome::Trapped {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                },
            ),
        ],
    );
    run_shift(
        &types,
        bits_ty,
        count_ty,
        MirBinOp::Shr,
        &[
            (
                Scalar::I8(-1),
                Scalar::I32(4),
                Outcome::Returned(vec![Scalar::I8(15)]),
            ),
            (
                Scalar::I8(-1),
                Scalar::I32(8),
                Outcome::Returned(vec![Scalar::I8(0)]),
            ),
        ],
    );
}

#[test]
fn wrapping_words_never_trap_and_define_oversized_and_negative_counts() {
    let mut types = TypeTable::new();
    let unsigned_word = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U32)));
    let signed_word = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::I32)));
    // A wider signed count: wrapping words route negative and oversized counts
    // through the same defined-result select instead of a sign trap.
    let count_ty = MirType::semantic(types.primitive(Primitive::Int));

    run_shift(
        &types,
        unsigned_word,
        count_ty,
        MirBinOp::Shl,
        &[
            (
                Scalar::I32(1),
                Scalar::I64(3),
                Outcome::Returned(vec![Scalar::I32(8)]),
            ),
            (
                Scalar::I32(1),
                Scalar::I64(40),
                Outcome::Returned(vec![Scalar::I32(0)]),
            ),
            (
                Scalar::I32(1),
                Scalar::I64(-1),
                Outcome::Returned(vec![Scalar::I32(0)]),
            ),
        ],
    );
    run_shift(
        &types,
        unsigned_word,
        count_ty,
        MirBinOp::Shr,
        &[
            (
                Scalar::I32(200),
                Scalar::I64(3),
                Outcome::Returned(vec![Scalar::I32(25)]),
            ),
            (
                Scalar::I32(200),
                Scalar::I64(40),
                Outcome::Returned(vec![Scalar::I32(0)]),
            ),
            (
                Scalar::I32(200),
                Scalar::I64(-1),
                Outcome::Returned(vec![Scalar::I32(0)]),
            ),
        ],
    );
    // A signed representative floors at its sign bit when the count passes
    // the width: `-8 >> 100` stays `-1`.
    run_shift(
        &types,
        signed_word,
        count_ty,
        MirBinOp::Shr,
        &[
            (
                Scalar::I32(-8),
                Scalar::I64(1),
                Outcome::Returned(vec![Scalar::I32(-4)]),
            ),
            (
                Scalar::I32(-8),
                Scalar::I64(100),
                Outcome::Returned(vec![Scalar::I32(-1)]),
            ),
        ],
    );
}

#[test]
fn mixed_width_counts_convert_to_the_shifted_width_and_validate() {
    let mut types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let i16_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I16)));
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));

    // MIR admits any integral count; the lowering must produce validating LIR
    // for narrower unsigned, narrower signed, and wider signed counts.
    run_shift(
        &types,
        int_ty,
        u8_ty,
        MirBinOp::Shl,
        &[(
            Scalar::I64(1),
            Scalar::I8(6),
            Outcome::Returned(vec![Scalar::I64(64)]),
        )],
    );
    run_shift(
        &types,
        int_ty,
        i16_ty,
        MirBinOp::Shl,
        &[
            (
                Scalar::I64(1),
                Scalar::I16(5),
                Outcome::Returned(vec![Scalar::I64(32)]),
            ),
            (
                Scalar::I64(1),
                Scalar::I16(-2),
                Outcome::Trapped {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                },
            ),
        ],
    );
    run_shift(
        &types,
        i8_ty,
        int_ty,
        MirBinOp::Shl,
        &[(
            Scalar::I8(1),
            Scalar::I64(3),
            Outcome::Returned(vec![Scalar::I8(8)]),
        )],
    );
}

#[test]
fn exact_family_oversized_counts_apply_store_policy() {
    let mut types = TypeTable::new();
    let trapping_byte =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let saturating_signed =
        MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::I32)));
    let saturating_unsigned =
        MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::U32)));
    // Wider counts must be classified before Trunc: 259 into an i8 carrier would
    // otherwise mask to 3 and silently miss the store-policy overflow path.
    let wide_count = MirType::semantic(types.primitive(Primitive::Int));
    let word_count =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)));

    // Trapping i8 << 259: nonzero overflows the width → StoreOverflow; zero stays 0.
    run_shift(
        &types,
        trapping_byte,
        wide_count,
        MirBinOp::Shl,
        &[
            (
                Scalar::I8(1),
                Scalar::I64(259),
                Outcome::Trapped {
                    kind: TrapKind::StoreOverflow,
                    site: 0,
                },
            ),
            (
                Scalar::I8(-3),
                Scalar::I64(259),
                Outcome::Trapped {
                    kind: TrapKind::StoreOverflow,
                    site: 0,
                },
            ),
            (
                Scalar::I8(0),
                Scalar::I64(259),
                Outcome::Returned(vec![Scalar::I8(0)]),
            ),
            (
                Scalar::I8(1),
                Scalar::I64(3),
                Outcome::Returned(vec![Scalar::I8(8)]),
            ),
        ],
    );
    // Oversized right shifts still floor at the sign bit (no store overflow).
    run_shift(
        &types,
        trapping_byte,
        wide_count,
        MirBinOp::Shr,
        &[
            (
                Scalar::I8(-8),
                Scalar::I64(100),
                Outcome::Returned(vec![Scalar::I8(-1)]),
            ),
            (
                Scalar::I8(40),
                Scalar::I64(100),
                Outcome::Returned(vec![Scalar::I8(0)]),
            ),
        ],
    );

    // Saturating i32 << 100 clamps by sign; zero stays zero.
    run_shift(
        &types,
        saturating_signed,
        word_count,
        MirBinOp::Shl,
        &[
            (
                Scalar::I32(1),
                Scalar::I32(100),
                Outcome::Returned(vec![Scalar::I32(i32::MAX)]),
            ),
            (
                Scalar::I32(-1),
                Scalar::I32(100),
                Outcome::Returned(vec![Scalar::I32(i32::MIN)]),
            ),
            (
                Scalar::I32(0),
                Scalar::I32(100),
                Outcome::Returned(vec![Scalar::I32(0)]),
            ),
            (
                Scalar::I32(3),
                Scalar::I32(2),
                Outcome::Returned(vec![Scalar::I32(12)]),
            ),
        ],
    );
    run_shift(
        &types,
        saturating_unsigned,
        word_count,
        MirBinOp::Shl,
        &[
            (
                Scalar::I32(1),
                Scalar::I32(100),
                Outcome::Returned(vec![Scalar::I32(-1)]),
            ),
            (
                Scalar::I32(0),
                Scalar::I32(100),
                Outcome::Returned(vec![Scalar::I32(0)]),
            ),
        ],
    );
}

#[test]
fn unsigned_neg_respects_trapping_and_saturating_policies() {
    let mut types = TypeTable::new();
    let trap_u64 =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let sat_u64 = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::U64)));
    let mut host = NoopHost;

    let trap_input = ValidatedMir::new(
        unary_mir(trap_u64, MirUnOp::Neg),
        MirValidationContext::new(&types),
    )
    .expect("valid trap u64 neg");
    let trap_prog = lower_program(&trap_input).expect("lower trap u64 neg");
    let trap_checked = validate(&trap_prog).expect("valid lir");
    assert_eq!(
        run(
            &trap_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(5)],
            &mut host
        )
        .expect("trap -u64(5)"),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
    assert_eq!(
        run(
            &trap_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(0)],
            &mut host
        )
        .expect("-u64(0)"),
        Outcome::Returned(vec![Scalar::I64(0)])
    );

    let sat_input = ValidatedMir::new(
        unary_mir(sat_u64, MirUnOp::Neg),
        MirValidationContext::new(&types),
    )
    .expect("valid sat u64 neg");
    let sat_prog = lower_program(&sat_input).expect("lower sat u64 neg");
    let sat_checked = validate(&sat_prog).expect("valid lir");
    assert_eq!(
        run(
            &sat_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(5)],
            &mut host
        )
        .expect("sat -u64(5)"),
        Outcome::Returned(vec![Scalar::I64(0)])
    );
    assert_eq!(
        run(
            &sat_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(0)],
            &mut host
        )
        .expect("sat -u64(0)"),
        Outcome::Returned(vec![Scalar::I64(0)])
    );
}

#[test]
fn signed_min_div_neg_one_respects_trapping_wrapping_and_saturating_policies() {
    let mut types = TypeTable::new();
    let trap_i32 =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)));
    let wrap_i32 = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::I32)));
    let sat_i32 = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::I32)));
    let mut host = NoopHost;

    let trap_input = ValidatedMir::new(
        binary_mir(trap_i32, MirBinOp::Div),
        MirValidationContext::new(&types),
    )
    .expect("valid trap div");
    let trap_prog = lower_program(&trap_input).expect("lower trap div");
    let trap_checked = validate(&trap_prog).expect("valid trap lir");
    assert_eq!(
        run(
            &trap_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I32(i32::MIN), Scalar::I32(-1)],
            &mut host
        )
        .expect("trap min / -1"),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );

    let wrap_input = ValidatedMir::new(
        binary_mir(wrap_i32, MirBinOp::Div),
        MirValidationContext::new(&types),
    )
    .expect("valid wrap div");
    let wrap_prog = lower_program(&wrap_input).expect("lower wrap div");
    let wrap_checked = validate(&wrap_prog).expect("valid wrap lir");
    assert_eq!(
        run(
            &wrap_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I32(i32::MIN), Scalar::I32(-1)],
            &mut host
        )
        .expect("wrap min / -1"),
        Outcome::Returned(vec![Scalar::I32(i32::MIN)])
    );

    let sat_input = ValidatedMir::new(
        binary_mir(sat_i32, MirBinOp::Div),
        MirValidationContext::new(&types),
    )
    .expect("valid sat div");
    let sat_prog = lower_program(&sat_input).expect("lower sat div");
    let sat_checked = validate(&sat_prog).expect("valid sat lir");
    assert_eq!(
        run(
            &sat_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I32(i32::MIN), Scalar::I32(-1)],
            &mut host
        )
        .expect("sat min / -1"),
        Outcome::Returned(vec![Scalar::I32(i32::MAX)])
    );
}

#[test]
fn lowers_trapping_i64_mul_without_a_target() {
    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let program = binary_mir(int_ty, MirBinOp::Mul);
    let mir = ValidatedMir::new(program, MirValidationContext::new(&types)).expect("valid mir");
    let lir = lower_program(&mir).expect("mul lowers without a target");
    validate(&lir).expect("mul lir validates without a target");
    let sexp_a = lower_to_sexp(&mir).expect("sexp");
    let sexp_b = lower_to_sexp(&mir).expect("sexp again");
    assert_eq!(sexp_a, sexp_b);
    assert!(!sexp_a.contains("(target"));
    assert!(lir.functions[0].blocks.iter().any(|block| {
        block.insts.iter().any(|inst| {
            matches!(
                inst.op,
                radix_lir::Op::IntBinOvf {
                    op: radix_lir::IntOvfOp::SMulOvf,
                    ..
                }
            )
        })
    }));
    let weak = radix_lir::Target {
        id: radix_lir::TargetId::new("weak-consumer"),
        ptr_bytes: 8,
        endian: radix_lir::Endian::Little,
        stack_align: 16,
        red_zone_bytes: 0,
        simd_bytes: 0,
        max_fast_returns: 2,
        features: std::collections::BTreeSet::new(),
    };
    let missing = radix_lir::capability::report(&lir, &weak);
    assert!(
        missing
            .missing
            .iter()
            .any(|req| req.feature == radix_lir::Feature::MulOvf64)
    );
    assert!(!missing.is_supported());
    let host = radix_lir::capability::report(&lir, &radix_lir::Target::x86_64_unknown_linux_gnu());
    assert!(host.is_supported());
    assert!(
        host.render()
            .contains("supported on x86_64-unknown-linux-gnu")
    );
}

#[test]
fn mut_ref_scalar_param_writes_back_to_caller() {
    use radix_mir::MirTerminator;

    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();

    // fn bump(mut x: int) { x = x + 10 }
    let bump = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::MutRef,
            span,
        }],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::Int(10)),
                        },
                        ty: int_ty,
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
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // fn caller(seed: int) -> int { mut a = seed; bump(mut a); return a }
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: int_ty,
            mutable: true,
            span,
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(0),
                            ))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![bump, caller],
    };
    let mir = ValidatedMir::new(program, MirValidationContext::new(&types)).expect("valid mir");
    let lir = lower_program(&mir).expect("lower mut_ref scalar");
    // arena + by-address ptr for `mut x: int`
    assert_eq!(lir.functions[0].sig.params, vec![Ty::Ptr, Ty::Ptr]);
    let checked = validate(&lir).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(
            &checked,
            FuncId(1),
            &[Scalar::Ptr(0), Scalar::I64(32)],
            &mut host
        )
        .expect("oracle run"),
        Outcome::Returned(vec![Scalar::I64(42)])
    );
}

#[test]
fn mut_ref_projected_record_field_writes_back() {
    use radix_lexer::Interner;
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateKind, MirInterner, MirNamedOperand,
        MirProjection, MirTerminator,
    };
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_count = interner.intern("count");
    let f_other = interner.intern("other");
    let int_id = types.primitive(Primitive::Int);
    let int_ty = MirType::semantic(int_id);
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let mut fields = std::collections::HashMap::default();
    fields.insert(f_count, int_id);
    fields.insert(f_other, int_id);
    let rec_ty = MirType::semantic(types.intern(Type::Record(fields)));
    let span = Span::default();

    // fn double(mut x: int) { x = x * 2 }
    let double_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::MutRef,
            span,
        }],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::Int(2)),
                        },
                        ty: int_ty,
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
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let rec_count = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Field(f_count)],
    };
    let rec_other = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Field(f_other)],
    };

    // fn caller() -> int { mut rec = { count: 21, other: 7 }; double(mut rec.count); return rec.count + rec.other }
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: rec_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Record,
                            ty: rec_ty,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f_count,
                                    value: MirOperand::Constant(MirConstant::Int(21)),
                                },
                                MirNamedOperand {
                                    name: f_other,
                                    value: MirOperand::Constant(MirConstant::Int(7)),
                                },
                            ]),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Place(rec_count.clone())],
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(rec_count),
                                rhs: MirOperand::Place(rec_other),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![double_fn, caller],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(program, ctx).expect("valid mir");
    let lir = lower_program(&mir).expect("lower mut_ref projected field");
    let checked = validate(&lir).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut host).expect("oracle run"),
        Outcome::Returned(vec![Scalar::I64(49)])
    );
}

#[test]
fn mut_ref_physical_record_param_writes_back() {
    use radix_lexer::Interner;
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateKind, MirInterner, MirNamedOperand,
        MirProjection, MirTerminator,
    };
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_x = interner.intern("x");
    let f_y = interner.intern("y");
    let int_id = types.primitive(Primitive::Int);
    let int_ty = MirType::semantic(int_id);
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let mut fields = std::collections::HashMap::default();
    fields.insert(f_x, int_id);
    fields.insert(f_y, int_id);
    let rec_ty = MirType::semantic(types.intern(Type::Record(fields)));
    let span = Span::default();

    let p_x = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Field(f_x)],
    };
    let p_y = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Field(f_y)],
    };

    // fn mutate_pair(mut p: { x: int, y: int }) { p.x = p.x + 5; p.y = p.y * 2 }
    let mutate_pair = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: rec_ty,
            mode: MirParamMode::MutRef,
            span,
        }],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: p_x.clone(),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(p_x.clone()),
                                rhs: MirOperand::Constant(MirConstant::Int(5)),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: p_y.clone(),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(p_y.clone()),
                                rhs: MirOperand::Constant(MirConstant::Int(2)),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // fn caller() -> int { mut p = { x: 10, y: 7 }; mutate_pair(mut p); return p.x + p.y }
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: rec_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Record,
                            ty: rec_ty,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f_x,
                                    value: MirOperand::Constant(MirConstant::Int(10)),
                                },
                                MirNamedOperand {
                                    name: f_y,
                                    value: MirOperand::Constant(MirConstant::Int(7)),
                                },
                            ]),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(p_x),
                                rhs: MirOperand::Place(p_y),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![mutate_pair, caller],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(program, ctx).expect("valid mir");
    let lir = lower_program(&mir).expect("lower mut_ref physical record");
    let checked = validate(&lir).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut host).expect("oracle run"),
        Outcome::Returned(vec![Scalar::I64(29)])
    );
}

#[test]
fn mut_ref_writeback_on_try_call_error_return() {
    use radix_mir::MirTerminator;

    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();

    // fn fail_after_mut(mut x: int) -> int ! int { x = x + 100; throw 77 }
    let fail_after_mut = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::MutRef,
            span,
        }],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::Int(100)),
                        },
                        ty: int_ty,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(77))),
                span,
            },
            span,
        }],
        return_ty: int_ty,
        error_ty: Some(int_ty),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // fn caller(seed: int) -> int { mut x = seed; try fail_after_mut(mut x) catch err => return x + err }
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: int_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(0),
                            ))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(3)),
                        error_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(4)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(4),
                    )))),
                    span,
                },
                span,
            },
        ],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![fail_after_mut, caller],
    };
    let mir = ValidatedMir::new(program, MirValidationContext::new(&types)).expect("valid mir");
    let lir = lower_program(&mir).expect("lower mut_ref try_call error");
    let checked = validate(&lir).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(
            &checked,
            FuncId(1),
            &[Scalar::Ptr(0), Scalar::I64(5)],
            &mut host
        )
        .expect("oracle run"),
        Outcome::Returned(vec![Scalar::I64(182)])
    );
}

#[test]
fn mut_ref_scalar_mutated_across_branches() {
    use radix_mir::MirTerminator;

    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();

    // fn adjust(mut x: int, add: bool) { if add { x = x + 15; return } else { x = x - 3; return } }
    let adjust = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: int_ty,
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: bool_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(15)),
                            },
                            ty: int_ty,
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
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Sub,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(3)),
                            },
                            ty: int_ty,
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
            },
        ],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: bool_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: int_ty,
            mutable: true,
            span,
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(0),
                            ))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![adjust, caller],
    };
    let mir = ValidatedMir::new(program, MirValidationContext::new(&types)).expect("valid mir");
    let lir = lower_program(&mir).expect("lower mut_ref across branches");
    let checked = validate(&lir).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(
            &checked,
            FuncId(1),
            &[Scalar::Ptr(0), Scalar::I64(10), Scalar::I8(1)],
            &mut host
        )
        .expect("then branch"),
        Outcome::Returned(vec![Scalar::I64(25)])
    );
    assert_eq!(
        run(
            &checked,
            FuncId(1),
            &[Scalar::Ptr(0), Scalar::I64(10), Scalar::I8(0)],
            &mut host
        )
        .expect("else branch"),
        Outcome::Returned(vec![Scalar::I64(7)])
    );
}

#[test]
fn mut_ref_projected_index_preserved_across_earlier_writeback() {
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirProjection,
        MirTerminator,
    };
    use radix_types::IndexExpr;

    let mut types = TypeTable::new();
    let int_id = types.primitive(Primitive::Int);
    let int_ty = MirType::semantic(int_id);
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let cap2 = types.intern_index(IndexExpr::Literal(2));
    let arr_ty = MirType::semantic(types.intern(Type::BoundedArray {
        element: int_id,
        capacity: cap2,
    }));
    let span = Span::default();

    // fn bump_idx_and_elem(mut idx: int, mut elem: int) { idx = 1; elem = 99 }
    let bump = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: int_ty,
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: int_ty,
                mode: MirParamMode::MutRef,
                span,
            },
        ],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(99))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let arr_idx = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(
            MirLocalId(1),
        )))],
    };
    let arr_0 = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
            MirConstant::Int(0),
        ))],
    };
    let arr_1 = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
            MirConstant::Int(1),
        ))],
    };

    // fn caller() -> int {
    //   mut arr = [10, 20];
    //   mut idx = 0;
    //   bump_idx_and_elem(mut idx, mut arr[idx]);
    //   return idx * 10000 + arr[0] * 100 + arr[1];
    // }
    // Expect idx == 1, arr[0] == 99, arr[1] == 20 => 19920 (NOT 11099).
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: arr_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: int_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(5),
                name: None,
                ty: int_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: arr_ty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    10,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    20,
                                ))),
                            ]),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(arr_idx),
                        ],
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                rhs: MirOperand::Constant(MirConstant::Int(10_000)),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(3)),
                        value: MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(arr_0),
                                rhs: MirOperand::Constant(MirConstant::Int(100)),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(4)),
                        value: MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(5)),
                        value: MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                                rhs: MirOperand::Place(arr_1),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(5),
                )))),
                span,
            },
            span,
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![bump, caller],
    };
    let mir = ValidatedMir::new(program, MirValidationContext::new(&types)).expect("valid mir");
    let lir = lower_program(&mir).expect("lower mut_ref projected index preservation");
    let checked = validate(&lir).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut host).expect("oracle run"),
        Outcome::Returned(vec![Scalar::I64(19_920)])
    );
}
