//! Lowering and oracle-parity tests for integer division/remainder guard elision
//! and constant power-of-two strength reduction.

use crate::{LowerConfig, lower_program_with_config};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{BitOp, CmpOp, Constant, FuncId, IntBinOp, Op, Term, TrapKind, validate};
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

fn make_param_binop_lir(
    types: TypeTable,
    lhs_ty: MirType,
    dst_ty: MirType,
    op: MirBinOp,
    rhs: MirOperand,
) -> radix_lir::Program {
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
    let rhs_op = match rhs {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(1)),
            ..
        }) => {
            params.push(MirParam {
                local: MirLocalId(1),
                name: None,
                ty: lhs_ty,
                mode: MirParamMode::Owned,
                span,
            });
            locals.push(MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: lhs_ty,
                mutable: false,
                span,
            });
            rhs
        }
        other => other,
    };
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
                            rhs: rhs_op,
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

fn count_ops(lir: &radix_lir::Program) -> (usize, usize, usize, usize, usize, usize) {
    let mut int_div_rem = 0;
    let mut cmp_eq = 0;
    let mut traps = 0;
    let mut bit_and = 0;
    let mut bit_ashr = 0;
    let mut bit_lshr = 0;
    for f in &lir.functions {
        for b in &f.blocks {
            if matches!(b.term, Term::Trap { .. }) {
                traps += 1;
            }
            for inst in &b.insts {
                match &inst.op {
                    Op::IntBin { op, .. }
                        if matches!(
                            op,
                            IntBinOp::SDivFloor
                                | IntBinOp::SRemFloor
                                | IntBinOp::UDiv
                                | IntBinOp::URem
                        ) =>
                    {
                        int_div_rem += 1;
                    }
                    Op::Cmp { op: CmpOp::Eq, .. } => cmp_eq += 1,
                    Op::Bit { op: BitOp::And, .. } => bit_and += 1,
                    Op::Bit {
                        op: BitOp::AShr, ..
                    } => bit_ashr += 1,
                    Op::Bit {
                        op: BitOp::LShr, ..
                    } => bit_lshr += 1,
                    _ => {}
                }
            }
        }
    }
    (int_div_rem, cmp_eq, traps, bit_and, bit_ashr, bit_lshr)
}

fn run_lir_scalar(lir: &radix_lir::Program, args: &[Scalar]) -> Outcome {
    let checked = validate(lir).unwrap_or_else(|e| panic!("LIR validation failed: {e:?}"));
    let mut host = NoopHost;
    run(&checked, FuncId(0), args, &mut host).unwrap_or_else(|e| panic!("oracle run failed: {e:?}"))
}

#[test]
fn pow2_const_div_mod_strength_reduces_and_matches_floor_semantics() {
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
                .any(|inst| matches!(inst.op, Op::Const(Constant::I64(v)) if v == d));
            assert!(!has_dead_divisor, "dead Const({d}) emitted for i / {d}");
            let has_dead_mod_divisor = mod_lir
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.insts)
                .any(|inst| matches!(inst.op, Op::Const(Constant::I64(v)) if v == d));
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
    let has_div0_trap = |lir: &radix_lir::Program| {
        lir.functions.iter().flat_map(|f| &f.blocks).any(|b| {
            matches!(
                b.term,
                Term::Trap {
                    kind: TrapKind::DivisionByZero,
                    ..
                }
            )
        })
    };
    let (m128_div, m128_cmp, m128_traps, m128_and, _, _) = count_ops(&i8_mod_128);
    assert_eq!((m128_div, m128_cmp, m128_and), (0, 0, 1));
    assert!(!has_div0_trap(&i8_mod_128));
    assert_eq!(m128_traps, 1);
    assert_eq!(
        run_lir_scalar(&i8_mod_128, &[Scalar::Ptr(0), Scalar::I8(-1)]),
        Outcome::Returned(vec![Scalar::I8(127)])
    );

    let s5_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(5)));
    let u5_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(5)));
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
                kind: TrapKind::DivisionByZero,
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
            kind: TrapKind::DivisionByZero,
            site: 0,
        }
    );
}
