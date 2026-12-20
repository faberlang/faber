//! Decoded differential tests for single-use 64-bit exact arithmetic fusion
//! (`IntBinOvf` without `Ty::I128`) and multi-step `Ty::I128` exact chains.

use crate::parity_tests::clif_jit;
use crate::*;
use radix_lexer::{Interner, Span};
use radix_lir::capability::{Feature, required};
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirBlock, MirConversion, MirConversionFlavor, MirInterner, MirIntrinsic, MirLocal, MirPlace,
    MirProgram, MirRuntimeCall, MirStatement, MirTemp, MirTerminator, MirValidationContext,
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

fn temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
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

fn assign(dst: MirPlace, value: MirValue) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign { place: dst, value },
        span: span(),
    }
}

fn convert_stmt(
    dst: MirPlace,
    arg: MirOperand,
    source_ty: MirType,
    target_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(dst),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![arg],
                return_ty: target_ty,
            },
        },
        span: span(),
    }
}

fn assert_decoded_parity(
    program: MirProgram,
    types: &TypeTable,
    interner: &Interner,
    expected: Scalar,
    expect_i128: bool,
) {
    if clif_jit::in_trap_child() {
        return;
    }
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let clif_val = clif_jit::eval_value(&validated, interner, MirFunctionId(0));

    let lir = lower_program(&validated).expect("lower to LIR");
    let encoded1 = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded1).expect("decode LIR");
    let encoded2 = sexp::encode(&decoded).to_string_pretty();
    assert_eq!(encoded1, encoded2, "byte-identical sexp round-trip");
    let checked = validate(&decoded).expect("validate decoded");

    let features = required(&decoded);
    assert_eq!(
        features.iter().any(|r| r.feature == Feature::I128Arith),
        expect_i128,
        "I128Arith presence mismatch: features={features:?}"
    );

    let mut noop = NoopHost;
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut noop).expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![expected]));
    assert!(
        clif_jit::values_match(clif_val, &expected),
        "unexpected parity pair clif={clif_val:?} expected={expected:?}"
    );
}

fn assert_decoded_traps_overflow(
    program: MirProgram,
    types: &TypeTable,
    interner: &Interner,
    expect_i128: bool,
) {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    clif_jit::assert_traps(
        &validated,
        interner,
        MirFunctionId(0),
        true,
        Some("overflow"),
    );
    if clif_jit::in_trap_child() {
        return;
    }

    let lir = lower_program(&validated).expect("lower to LIR");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
    let checked = validate(&decoded).expect("validate decoded");
    let features = required(&decoded);
    assert_eq!(
        features.iter().any(|r| r.feature == Feature::I128Arith),
        expect_i128,
        "I128Arith presence mismatch: features={features:?}"
    );

    let mut noop = NoopHost;
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut noop).expect("oracle run");
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                ..
            }
        ),
        "expected StoreOverflow trap, got {out:?}"
    );
}

#[test]
fn fused_i64_and_u64_single_use_ops_emit_zero_i128() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = MirType::semantic(types.primitive(Primitive::Int));
    let u64t =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let s65 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(65),
    )));
    let s128 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));
    let u65 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(65),
    )));

    // (10 + 32) * 3 - (-4) = 130, with every widened temp fused into 64-bit IntBinOvf.
    let signed_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, i64t),
                local(1, i64t),
                local(2, i64t),
                local(3, i64t),
                local(4, i64t),
            ],
            temps: vec![temp(0, s65), temp(1, s128), temp(2, s65), temp(3, s65)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(10))),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(32)),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        s65,
                        i64t,
                    ),
                    assign(
                        MirPlace::temp(MirTempId(1)),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                rhs: MirOperand::Constant(MirConstant::Int(3)),
                            },
                            ty: s128,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(2)),
                        MirOperand::Temp(MirTempId(1)),
                        s128,
                        i64t,
                    ),
                    assign(
                        MirPlace::temp(MirTempId(2)),
                        MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Unary {
                                op: MirUnOp::Neg,
                                operand: MirOperand::Constant(MirConstant::Int(4)),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(3)),
                        MirOperand::Temp(MirTempId(2)),
                        s65,
                        i64t,
                    ),
                    assign(
                        MirPlace::temp(MirTempId(3)),
                        MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Sub,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(4)),
                        MirOperand::Temp(MirTempId(3)),
                        s65,
                        i64t,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(4),
                    )))),
                    span: span(),
                },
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
    assert_decoded_parity(signed_prog, &types, &interner, Scalar::I64(130), false);

    // Unsigned u64: (u64::MAX - 5) + 5 == u64::MAX without I128.
    let unsigned_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, u64t), local(1, u64t)],
            temps: vec![temp(0, u65)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(
                                u64::MAX - 5,
                            ))),
                            ty: u64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::UInt(5)),
                            },
                            ty: u65,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        u65,
                        u64t,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
            )],
            return_ty: u64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    assert_decoded_parity(
        unsigned_prog,
        &types,
        &interner,
        Scalar::I64(u64::MAX.cast_signed()),
        false,
    );
}

#[test]
fn fused_64bit_overflow_traps_store_overflow() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = MirType::semantic(types.primitive(Primitive::Int));
    let s65 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(65),
    )));

    // i64::MAX + 1 -> s65 -> Convert(i64) traps StoreOverflow with zero I128.
    let add_ovf = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i64t), local(1, i64t)],
            temps: vec![temp(0, s65)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::MAX,
                            ))),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        s65,
                        i64t,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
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
    assert_decoded_traps_overflow(add_ovf, &types, &interner, false);
}

#[test]
fn chained_wide_i128_avoids_false_intermediate_trap_and_traps_at_narrowing() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = MirType::semantic(types.primitive(Primitive::Int));
    let s65 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(65),
    )));
    let s66 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(66),
    )));

    // (i64::MAX + 1) - 1 == i64::MAX: exact intermediate in I128 must NOT trap!
    let ok_chain = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i64t), local(1, i64t)],
            temps: vec![temp(0, s65), temp(1, s66)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::MAX,
                            ))),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(1)),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Sub,
                                lhs: MirOperand::Temp(MirTempId(0)),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: s66,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(1)),
                        s66,
                        i64t,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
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
    assert_decoded_parity(ok_chain, &types, &interner, Scalar::I64(i64::MAX), true);

    // (i64::MAX + 1) + 1 -> s66 -> Convert(i64) traps StoreOverflow at Convert!
    let bad_chain = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i64t), local(1, i64t)],
            temps: vec![temp(0, s65), temp(1, s66)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::MAX,
                            ))),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(1)),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Temp(MirTempId(0)),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: s66,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(1)),
                        s66,
                        i64t,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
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
    assert_decoded_traps_overflow(bad_chain, &types, &interner, true);
}
