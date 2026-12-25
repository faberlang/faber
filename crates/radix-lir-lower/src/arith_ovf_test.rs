//! Unit and oracle-parity tests for `arith_cannot_overflow` and plain
//! `Op::IntBin` lowering of provably non-overflowing widened `Add`/`Sub`/`Mul`.

use super::arith_cannot_overflow;
use crate::div_mod::ConstInt;
use crate::{LowerConfig, ScalarPolicy, lower_program_with_config, scalar};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{FuncId, IntBinOp, Op, Program, Term, TrapKind, Ty, validate};
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirPlaceBase, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp,
    MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

fn i32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32))
}

fn u32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32))
}

fn i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64))
}

fn u64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64))
}

fn i128_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)))
}

fn u128_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128)))
}

fn make_binop_lir(
    types: TypeTable,
    lhs_ty: MirType,
    rhs_ty: Option<MirType>,
    dst_ty: MirType,
    op: MirBinOp,
    rhs: MirOperand,
) -> Program {
    let span = Span::default();
    let mut params = vec![MirParam {
        local: MirLocalId(0),
        name: None,
        ty: lhs_ty,
        mode: MirParamMode::Owned,
        span,
    }];
    let mut locals = vec![MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: lhs_ty,
        mutable: false,
        span,
    }];
    if let Some(r_ty) = rhs_ty {
        params.push(MirParam {
            local: MirLocalId(1),
            name: None,
            ty: r_ty,
            mode: MirParamMode::Owned,
            span,
        });
        locals.push(MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: r_ty,
            mutable: false,
            span,
        });
    }
    let out_id = MirLocalId(2);
    locals.push(MirLocal {
        id: out_id,
        name: None,
        ty: dst_ty,
        mutable: true,
        span,
    });
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![],
        return_ty: dst_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(out_id),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs,
                        },
                        ty: dst_ty,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(out_id)))),
                span,
            },
            span,
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span,
    };
    let program = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated =
        ValidatedMir::new(program, ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let lir = lower_program_with_config(&validated, LowerConfig::canonical())
        .unwrap_or_else(|e| panic!("LIR lowering failed: {e}"));
    validate(&lir).unwrap_or_else(|errs| panic!("LIR validation failed: {errs:?}"));
    lir
}

fn make_fused_store_trap_lir(types: TypeTable, ty: MirType, op: MirBinOp) -> Program {
    let span = Span::default();
    let mut interner = Interner::new();
    let slot = interner.intern("x");
    let temp_id = MirTempId(0);
    let out_id = MirLocalId(2);
    let params = vec![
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
    ];
    let locals = vec![
        MirLocal {
            id: MirLocalId(0),
            name: None,
            ty,
            mutable: false,
            span,
        },
        MirLocal {
            id: MirLocalId(1),
            name: None,
            ty,
            mutable: false,
            span,
        },
        MirLocal {
            id: out_id,
            name: None,
            ty,
            mutable: true,
            span,
        },
    ];
    let temps = vec![MirTemp {
        id: temp_id,
        ty,
        span,
    }];
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps,
        return_ty: ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(temp_id),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            },
                            ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(out_id)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: Some(radix_hir::HirStoreSite {
                                    kind: radix_hir::HirStoreKind::Assignment,
                                    slot: Some(slot),
                                    inferred_from: None,
                                    inferred_text: None,
                                }),
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: ty,
                                target_ty: ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![MirOperand::Place(MirPlace::temp(temp_id))],
                            return_ty: ty,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(out_id)))),
                span,
            },
            span,
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span,
    };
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

fn has_int_bin_ovf(lir: &Program) -> bool {
    lir.functions.iter().any(|f| {
        f.blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i.op, Op::IntBinOvf { .. })))
    })
}

fn has_int_bin(lir: &Program, expected: IntBinOp) -> bool {
    lir.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i.op, Op::IntBin { op, .. } if op == expected))
        })
    })
}

fn has_store_overflow_trap(lir: &Program) -> bool {
    lir.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            matches!(
                b.term,
                Term::Trap {
                    kind: TrapKind::StoreOverflow,
                    ..
                }
            )
        })
    })
}

fn run_i128(lir: &Program, args: &[Scalar]) -> i128 {
    let checked = validate(lir).unwrap_or_else(|e| panic!("LIR validation failed: {e:?}"));
    let mut host = NoopHost;
    let mut full = vec![Scalar::Ptr(0)];
    full.extend_from_slice(args);
    match run(&checked, FuncId(0), &full, &mut host)
        .unwrap_or_else(|e| panic!("oracle run failed: {e:?}"))
    {
        Outcome::Returned(vals) => match vals.as_slice() {
            [Scalar::I128(v)] => *v,
            other => panic!("expected single I128 return, got {other:?}"),
        },
        other => panic!("expected Returned, got {other:?}"),
    }
}

#[test]
fn widened_non_overflowing_ops_emit_plain_int_bin() {
    let local1 = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![],
    });

    // i64 * 3 -> i128
    let mut types = TypeTable::new();
    let (lhs, dst) = (i64_ty(&mut types), i128_ty(&mut types));
    let lir = make_binop_lir(
        types,
        lhs,
        None,
        dst,
        MirBinOp::Mul,
        MirOperand::Constant(MirConstant::Int(3)),
    );
    assert!(!has_int_bin_ovf(&lir), "i64 * 3 -> i128 emitted IntBinOvf");
    assert!(!has_store_overflow_trap(&lir));
    assert!(has_int_bin(&lir, IntBinOp::Mul));
    assert_eq!(
        run_i128(&lir, &[Scalar::I64(i64::MIN)]),
        i128::from(i64::MIN) * 3
    );

    // i64 * i64 -> i128
    let mut types = TypeTable::new();
    let (lhs, dst) = (i64_ty(&mut types), i128_ty(&mut types));
    let lir = make_binop_lir(types, lhs, Some(lhs), dst, MirBinOp::Mul, local1.clone());
    assert!(
        !has_int_bin_ovf(&lir),
        "i64 * i64 -> i128 emitted IntBinOvf"
    );
    assert!(!has_store_overflow_trap(&lir));
    assert!(has_int_bin(&lir, IntBinOp::Mul));
    assert_eq!(
        run_i128(&lir, &[Scalar::I64(i64::MIN), Scalar::I64(i64::MIN)]),
        i128::from(i64::MIN) * i128::from(i64::MIN)
    );

    // u64 * u64 -> u128
    let mut types = TypeTable::new();
    let (lhs, dst) = (u64_ty(&mut types), u128_ty(&mut types));
    let lir = make_binop_lir(types, lhs, Some(lhs), dst, MirBinOp::Mul, local1.clone());
    assert!(
        !has_int_bin_ovf(&lir),
        "u64 * u64 -> u128 emitted IntBinOvf"
    );
    assert!(!has_store_overflow_trap(&lir));
    assert!(has_int_bin(&lir, IntBinOp::Mul));
    let max_sq = u128::from(u64::MAX) * u128::from(u64::MAX);
    assert_eq!(
        run_i128(
            &lir,
            &[
                Scalar::I64(u64::MAX.cast_signed()),
                Scalar::I64(u64::MAX.cast_signed()),
            ]
        )
        .cast_unsigned(),
        max_sq
    );

    // i64 + i64 -> i128
    let mut types = TypeTable::new();
    let (lhs, dst) = (i64_ty(&mut types), i128_ty(&mut types));
    let lir = make_binop_lir(types, lhs, Some(lhs), dst, MirBinOp::Add, local1.clone());
    assert!(
        !has_int_bin_ovf(&lir),
        "i64 + i64 -> i128 emitted IntBinOvf"
    );
    assert!(!has_store_overflow_trap(&lir));
    assert!(has_int_bin(&lir, IntBinOp::Add));
    assert_eq!(
        run_i128(&lir, &[Scalar::I64(i64::MAX), Scalar::I64(i64::MAX)]),
        i128::from(i64::MAX) + i128::from(i64::MAX)
    );

    // i64 - i64 -> i128
    let mut types = TypeTable::new();
    let (lhs, dst) = (i64_ty(&mut types), i128_ty(&mut types));
    let lir = make_binop_lir(types, lhs, Some(lhs), dst, MirBinOp::Sub, local1.clone());
    assert!(
        !has_int_bin_ovf(&lir),
        "i64 - i64 -> i128 emitted IntBinOvf"
    );
    assert!(!has_store_overflow_trap(&lir));
    assert!(has_int_bin(&lir, IntBinOp::Sub));
    assert_eq!(
        run_i128(&lir, &[Scalar::I64(i64::MIN), Scalar::I64(i64::MAX)]),
        i128::from(i64::MIN) - i128::from(i64::MAX)
    );

    // u64 + 1 -> u128
    let mut types = TypeTable::new();
    let (lhs, dst) = (u64_ty(&mut types), u128_ty(&mut types));
    let lir = make_binop_lir(
        types,
        lhs,
        None,
        dst,
        MirBinOp::Add,
        MirOperand::Constant(MirConstant::UInt(1)),
    );
    assert!(!has_int_bin_ovf(&lir), "u64 + 1 -> u128 emitted IntBinOvf");
    assert!(!has_store_overflow_trap(&lir));
    assert!(has_int_bin(&lir, IntBinOp::Add));
    assert_eq!(
        run_i128(&lir, &[Scalar::I64(u64::MAX.cast_signed())]).cast_unsigned(),
        u128::from(u64::MAX) + 1
    );

    // u64 - u64 -> i128
    let mut types = TypeTable::new();
    let (lhs, dst) = (u64_ty(&mut types), i128_ty(&mut types));
    let lir = make_binop_lir(types, lhs, Some(lhs), dst, MirBinOp::Sub, local1.clone());
    assert!(
        !has_int_bin_ovf(&lir),
        "u64 - u64 -> i128 emitted IntBinOvf"
    );
    assert!(!has_store_overflow_trap(&lir));
    assert!(has_int_bin(&lir, IntBinOp::Sub));
    assert_eq!(
        run_i128(&lir, &[Scalar::I64(0), Scalar::I64(u64::MAX.cast_signed())]),
        -i128::from(u64::MAX)
    );

    // u32 + u32 -> i64
    let mut types = TypeTable::new();
    let (lhs, dst) = (u32_ty(&mut types), i64_ty(&mut types));
    let lir = make_binop_lir(types, lhs, Some(lhs), dst, MirBinOp::Add, local1.clone());
    assert!(!has_int_bin_ovf(&lir), "u32 + u32 -> i64 emitted IntBinOvf");
    assert!(!has_store_overflow_trap(&lir));
    assert!(has_int_bin(&lir, IntBinOp::Add));

    // i32 * i32 -> i64
    let mut types = TypeTable::new();
    let (lhs, dst) = (i32_ty(&mut types), i64_ty(&mut types));
    let lir = make_binop_lir(types, lhs, Some(lhs), dst, MirBinOp::Mul, local1);
    assert!(!has_int_bin_ovf(&lir), "i32 * i32 -> i64 emitted IntBinOvf");
    assert!(!has_store_overflow_trap(&lir));
    assert!(has_int_bin(&lir, IntBinOp::Mul));
}

#[test]
fn overflowing_and_fused_store_trap_ops_preserve_int_bin_ovf() {
    let local1 = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![],
    });

    // i64 + i64 -> i64
    let mut types = TypeTable::new();
    let ty = i64_ty(&mut types);
    let lir = make_binop_lir(types, ty, Some(ty), ty, MirBinOp::Add, local1.clone());
    assert!(has_int_bin_ovf(&lir), "i64 + i64 -> i64 must stay checked");
    assert!(has_store_overflow_trap(&lir));

    // i128 + i128 -> i128
    let mut types = TypeTable::new();
    let ty = i128_ty(&mut types);
    let lir = make_binop_lir(types, ty, Some(ty), ty, MirBinOp::Add, local1.clone());
    assert!(
        has_int_bin_ovf(&lir),
        "i128 + i128 -> i128 must stay checked"
    );
    assert!(has_store_overflow_trap(&lir));

    // i128 * 3 -> i128
    let mut types = TypeTable::new();
    let ty = i128_ty(&mut types);
    let lir = make_binop_lir(
        types,
        ty,
        None,
        ty,
        MirBinOp::Mul,
        MirOperand::Constant(MirConstant::Int(3)),
    );
    assert!(has_int_bin_ovf(&lir), "i128 * 3 -> i128 must stay checked");
    assert!(has_store_overflow_trap(&lir));

    // u64 + u64 -> u64
    let mut types = TypeTable::new();
    let ty = u64_ty(&mut types);
    let lir = make_binop_lir(types, ty, Some(ty), ty, MirBinOp::Add, local1);
    assert!(has_int_bin_ovf(&lir), "u64 + u64 -> u64 must stay checked");
    assert!(has_store_overflow_trap(&lir));

    // Fused narrow store trap path (`store_trap.is_some()`): i64 + i64 checked store into `x`
    let mut types = TypeTable::new();
    let ty = i64_ty(&mut types);
    let lir = make_fused_store_trap_lir(types, ty, MirBinOp::Add);
    assert!(
        has_int_bin_ovf(&lir),
        "fused store-trap path must preserve IntBinOvf"
    );
    assert!(
        lir.imports
            .iter()
            .any(|imp| imp.name == radix_abi::SYMBOL_TRAP_STORE_WIDE),
        "expected fusion to emit SYMBOL_TRAP_STORE_WIDE import"
    );
}

#[test]
fn predicate_edge_cases_for_narrow_u128_and_mixed_sign() {
    let i5 = scalar(Ty::I8, ScalarPolicy::TrappingSigned, 5);
    let i8 = scalar(Ty::I8, ScalarPolicy::TrappingSigned, 8);
    let i64_s = scalar(Ty::I64, ScalarPolicy::TrappingSigned, 64);
    let u64_u = scalar(Ty::I64, ScalarPolicy::TrappingUnsigned, 64);
    let i128_s = scalar(Ty::I128, ScalarPolicy::TrappingSigned, 128);
    let u128_u = scalar(Ty::I128, ScalarPolicy::TrappingUnsigned, 128);

    // Narrow sub-carrier targets stay checked.
    assert!(!arith_cannot_overflow(
        MirBinOp::Add,
        i5,
        Some(ConstInt::Pos(1)),
        i5,
        Some(ConstInt::Pos(1)),
        i5,
    ));
    // Full-width i8 holding i5 + i5 cannot overflow.
    assert!(arith_cannot_overflow(MirBinOp::Add, i5, None, i5, None, i8,));
    // u64 - u64 -> u128 can underflow below 0.
    assert!(!arith_cannot_overflow(
        MirBinOp::Sub,
        u64_u,
        None,
        u64_u,
        None,
        u128_u,
    ));
    // u64 * u64 -> i128 can exceed i128::MAX.
    assert!(!arith_cannot_overflow(
        MirBinOp::Mul,
        u64_u,
        None,
        u64_u,
        None,
        i128_s,
    ));
    // u64 * 3 -> i128 fits comfortably.
    assert!(arith_cannot_overflow(
        MirBinOp::Mul,
        u64_u,
        None,
        u128_u,
        Some(ConstInt::Pos(3)),
        i128_s,
    ));
    // u128 + 1 -> u128 can overflow; u128 + 0 -> u128 cannot.
    assert!(!arith_cannot_overflow(
        MirBinOp::Add,
        u128_u,
        None,
        u128_u,
        Some(ConstInt::Pos(1)),
        u128_u,
    ));
    assert!(arith_cannot_overflow(
        MirBinOp::Add,
        u128_u,
        None,
        u128_u,
        Some(ConstInt::Zero),
        u128_u,
    ));
    // Signed operand into unsigned carrier stays checked.
    assert!(!arith_cannot_overflow(
        MirBinOp::Add,
        i64_s,
        None,
        u64_u,
        None,
        u128_u,
    ));
    // i64 * -1 -> i64 overflows at i64::MIN; i64 * 0 -> i64 never overflows.
    assert!(!arith_cannot_overflow(
        MirBinOp::Mul,
        i64_s,
        None,
        i64_s,
        Some(ConstInt::Neg(-1)),
        i64_s,
    ));
    assert!(arith_cannot_overflow(
        MirBinOp::Mul,
        i64_s,
        None,
        i64_s,
        Some(ConstInt::Zero),
        i64_s,
    ));
    // u128 constant > i128::MAX into signed carrier stays checked.
    assert!(!arith_cannot_overflow(
        MirBinOp::Add,
        u128_u,
        Some(ConstInt::Pos(u128::MAX)),
        i128_s,
        Some(ConstInt::Zero),
        i128_s,
    ));
    // i64 * u64 -> i128 fits exactly (`i64::MIN * u64::MAX == -2^127 + 2^63`).
    assert!(arith_cannot_overflow(
        MirBinOp::Mul,
        i64_s,
        None,
        u64_u,
        None,
        i128_s,
    ));
}
