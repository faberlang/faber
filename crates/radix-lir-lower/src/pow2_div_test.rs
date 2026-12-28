//! Lowering and oracle-parity tests for integer division/remainder guard elision
//! and constant power-of-two strength reduction.

use crate::{LowerConfig, lower_program_with_config};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{
    BitOp, CmpOp, Constant, ConvertOp, FuncId, IntBinOp, Op, Term, TrapKind, validate,
};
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
    // `i8 % 128` is provably in `[0, 127]`, which fits strictly inside `i8` (`[-128, 127]`),
    // so the widening range check and trap block are elided completely.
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
    assert_eq!((m128_div, m128_cmp, m128_traps, m128_and), (0, 0, 0, 1));
    assert!(!has_div0_trap(&i8_mod_128));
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

fn count_all_cmps_traps_converts(lir: &radix_lir::Program) -> (usize, usize, usize, usize, usize) {
    let mut cmps = 0;
    let mut traps = 0;
    let mut truncs = 0;
    let mut zexts = 0;
    let mut sexts = 0;
    for f in &lir.functions {
        for b in &f.blocks {
            if matches!(b.term, Term::Trap { .. }) {
                traps += 1;
            }
            for inst in &b.insts {
                match &inst.op {
                    Op::Cmp { .. } => cmps += 1,
                    Op::Convert {
                        op: ConvertOp::Trunc,
                        ..
                    } => truncs += 1,
                    Op::Convert {
                        op: ConvertOp::ZExt,
                        ..
                    } => zexts += 1,
                    Op::Convert {
                        op: ConvertOp::SExt,
                        ..
                    } => sexts += 1,
                    _ => {}
                }
            }
        }
    }
    (cmps, traps, truncs, zexts, sexts)
}

#[test]
fn const_divisor_elides_impossible_dst_range_checks() {
    let mut types = TypeTable::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let u56_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(56)));
    let i8_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I8));
    let u8_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U8));
    let i128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let u128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128)));
    let s5_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(5)));

    // 1. i64 % 2 -> u8 and i64 % 256 -> u8: And + Trunc, ZERO Cmp, ZERO Trap.
    for d in [2_i64, 256] {
        let lir = make_param_binop_lir(
            types.clone(),
            i64_ty,
            u8_ty,
            MirBinOp::Mod,
            MirOperand::Constant(MirConstant::Int(d)),
        );
        let (divs, _, traps, ands, _, _) = count_ops(&lir);
        let (cmps, all_traps, truncs, _, _) = count_all_cmps_traps_converts(&lir);
        assert_eq!(
            (divs, traps, ands, cmps, all_traps, truncs),
            (0, 0, 1, 0, 0, 1),
            "i64 % {d} -> u8 must emit only And + Trunc"
        );
        assert_eq!(
            run_lir_scalar(&lir, &[Scalar::Ptr(0), Scalar::I64(-1)]),
            Outcome::Returned(vec![Scalar::I8((d - 1) as i8)])
        );
        assert_eq!(
            run_lir_scalar(&lir, &[Scalar::Ptr(0), Scalar::I64(i64::MIN)]),
            Outcome::Returned(vec![Scalar::I8(0)])
        );
    }

    // 2. i64 % 10 -> u8: SRemFloor + Trunc, ZERO Cmp, ZERO Trap.
    let i64_mod_10_u8 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        u8_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::Int(10)),
    );
    let (divs, _, _, _, _, _) = count_ops(&i64_mod_10_u8);
    let (cmps, traps, truncs, _, _) = count_all_cmps_traps_converts(&i64_mod_10_u8);
    assert_eq!((divs, cmps, traps, truncs), (1, 0, 0, 1));
    assert_eq!(
        run_lir_scalar(&i64_mod_10_u8, &[Scalar::Ptr(0), Scalar::I64(-7)]),
        Outcome::Returned(vec![Scalar::I8(3)])
    );
    assert_eq!(
        run_lir_scalar(&i64_mod_10_u8, &[Scalar::Ptr(0), Scalar::I64(i64::MAX)]),
        Outcome::Returned(vec![Scalar::I8(i64::MAX.rem_euclid(10) as i8)])
    );

    // 3. i64 % 257 -> u8: [0, 256] does NOT fit in u8 -> MUST keep range check + trap.
    let i64_mod_257_u8 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        u8_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::Int(257)),
    );
    let (cmps, traps, _, _, _) = count_all_cmps_traps_converts(&i64_mod_257_u8);
    assert!(cmps >= 1 && traps >= 1, "i64 % 257 -> u8 must keep trap");
    assert_eq!(
        run_lir_scalar(&i64_mod_257_u8, &[Scalar::Ptr(0), Scalar::I64(256)]),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );

    // 4. i64 % 128 -> i8 fits ([0, 127]), while i64 % 129 -> i8 MUST trap.
    let i64_mod_128_i8 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        i8_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::Int(128)),
    );
    let (divs, _, _, ands, _, _) = count_ops(&i64_mod_128_i8);
    let (cmps, traps, truncs, _, _) = count_all_cmps_traps_converts(&i64_mod_128_i8);
    assert_eq!((divs, ands, cmps, traps, truncs), (0, 1, 0, 0, 1));
    assert_eq!(
        run_lir_scalar(&i64_mod_128_i8, &[Scalar::Ptr(0), Scalar::I64(-1)]),
        Outcome::Returned(vec![Scalar::I8(127)])
    );

    let i64_mod_129_i8 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        i8_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::Int(129)),
    );
    let (cmps, traps, _, _, _) = count_all_cmps_traps_converts(&i64_mod_129_i8);
    assert!(cmps >= 1 && traps >= 1, "i64 % 129 -> i8 must keep trap");
    assert_eq!(
        run_lir_scalar(&i64_mod_129_i8, &[Scalar::Ptr(0), Scalar::I64(128)]),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );

    // 5. Div: i64 / 2 -> i64 and u64 / 256 -> u56 elide range checks; i64 / 2 -> i8 traps.
    let i64_div_2 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        i64_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int(2)),
    );
    assert_eq!(count_all_cmps_traps_converts(&i64_div_2), (0, 0, 0, 0, 0));
    assert_eq!(
        run_lir_scalar(&i64_div_2, &[Scalar::Ptr(0), Scalar::I64(-3)]),
        Outcome::Returned(vec![Scalar::I64(-2)])
    );

    // Non-sub-carrier narrowing div: i64 / 2^32 -> i32 and i64 / (2^32 + 1) -> i32
    // provably fit in [i32::MIN, i32::MAX]; zero Cmp, zero Trap, single Trunc.
    let i32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let i64_div_2p32_i32 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        i32_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int(1_i64 << 32)),
    );
    let (divs, _, _, _, ashrs, _) = count_ops(&i64_div_2p32_i32);
    let (cmps, traps, truncs, _, _) = count_all_cmps_traps_converts(&i64_div_2p32_i32);
    assert_eq!((divs, ashrs, cmps, traps, truncs), (0, 1, 0, 0, 1));
    assert_eq!(
        run_lir_scalar(&i64_div_2p32_i32, &[Scalar::Ptr(0), Scalar::I64(i64::MIN)]),
        Outcome::Returned(vec![Scalar::I32(i32::MIN)])
    );
    assert_eq!(
        run_lir_scalar(&i64_div_2p32_i32, &[Scalar::Ptr(0), Scalar::I64(i64::MAX)]),
        Outcome::Returned(vec![Scalar::I32(i32::MAX)])
    );

    let i64_div_nonpow2_i32 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        i32_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int((1_i64 << 32) + 1)),
    );
    let (divs, _, _, _, _, _) = count_ops(&i64_div_nonpow2_i32);
    let (cmps, traps, truncs, _, _) = count_all_cmps_traps_converts(&i64_div_nonpow2_i32);
    assert_eq!((divs, cmps, traps, truncs), (1, 0, 0, 1));
    assert_eq!(
        run_lir_scalar(&i64_div_nonpow2_i32, &[Scalar::Ptr(0), Scalar::I64(-1)]),
        Outcome::Returned(vec![Scalar::I32(-1)])
    );

    // Mixed-sign widening div: u64 / 2^32 -> u32 (via Int constant, widened to i128).
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let u64_div_2p32_u32 = make_param_binop_lir(
        types.clone(),
        u64_ty,
        u32_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int(1_i64 << 32)),
    );
    let (divs, _, _, _, _, _) = count_ops(&u64_div_2p32_u32);
    let (cmps, traps, truncs, _, _) = count_all_cmps_traps_converts(&u64_div_2p32_u32);
    assert_eq!((divs, cmps, traps, truncs), (0, 0, 0, 1));
    assert_eq!(
        run_lir_scalar(
            &u64_div_2p32_u32,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())]
        ),
        Outcome::Returned(vec![Scalar::I32(u32::MAX.cast_signed())])
    );

    // Sub-carrier u64 / 256 -> u56: `div_mod` emits only `LShr` (the remaining
    // 2 cmps + 1 trap come from `write_resolved_place` storing into `u56`).
    let u64_div_256_u56 = make_param_binop_lir(
        types.clone(),
        u64_ty,
        u56_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::UInt(256)),
    );
    let (divs, _, _, _, _, lshrs) = count_ops(&u64_div_256_u56);
    let (cmps, traps, _, _, _) = count_all_cmps_traps_converts(&u64_div_256_u56);
    assert_eq!((divs, lshrs, cmps, traps), (0, 1, 2, 1));

    let i64_div_2_i8 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        i8_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int(2)),
    );
    let (cmps, traps, _, _, _) = count_all_cmps_traps_converts(&i64_div_2_i8);
    assert!(cmps >= 1 && traps >= 1, "i64 / 2 -> i8 must keep trap");
    assert_eq!(
        run_lir_scalar(&i64_div_2_i8, &[Scalar::Ptr(0), Scalar::I64(300)]),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );

    // 6. Wide destinations (`u128`/`i128`) elide range checks and preserve floor semantics.
    let u64_mod_10_u128 = make_param_binop_lir(
        types.clone(),
        u64_ty,
        u128_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::UInt(10)),
    );
    let (cmps, traps, _, _, _) = count_all_cmps_traps_converts(&u64_mod_10_u128);
    assert_eq!((cmps, traps), (0, 0));
    assert_eq!(
        run_lir_scalar(
            &u64_mod_10_u128,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())]
        ),
        Outcome::Returned(vec![Scalar::I128((u64::MAX % 10) as i128)])
    );

    let i8_div_2_i128 = make_param_binop_lir(
        types.clone(),
        i8_ty,
        i128_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int(2)),
    );
    let (cmps, traps, _, _, _) = count_all_cmps_traps_converts(&i8_div_2_i128);
    assert_eq!((cmps, traps), (0, 0));
    assert_eq!(
        run_lir_scalar(&i8_div_2_i128, &[Scalar::Ptr(0), Scalar::I8(-3)]),
        Outcome::Returned(vec![Scalar::I128(-2)])
    );

    // 7. Sub-carrier signed destination: `i64 % 16 -> s5` emits `And + Trunc` with no
    // div_mod range check (only the store-side `write_resolved_place` check remains),
    // while `i64 % 17 -> s5` keeps its out-of-range trap and traps on `16`.
    let i64_mod_16_s5 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        s5_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::Int(16)),
    );
    let (cmps, traps, truncs, _, _) = count_all_cmps_traps_converts(&i64_mod_16_s5);
    assert_eq!((cmps, traps, truncs), (2, 1, 1));
    assert_eq!(
        run_lir_scalar(&i64_mod_16_s5, &[Scalar::Ptr(0), Scalar::I64(-1)]),
        Outcome::Returned(vec![Scalar::I8(15)])
    );

    let i64_mod_17_s5 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        s5_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::Int(17)),
    );
    let (cmps, traps, _, _, _) = count_all_cmps_traps_converts(&i64_mod_17_s5);
    assert!(cmps >= 1 && traps >= 1, "i64 % 17 -> s5 must keep trap");
    assert_eq!(
        run_lir_scalar(&i64_mod_17_s5, &[Scalar::Ptr(0), Scalar::I64(16)]),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );

    // Verify u128 destination works for mod by 2 on i64 as well.
    let u128_mod_2_u8 = make_param_binop_lir(
        types,
        u128_ty,
        u8_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::UInt(2)),
    );
    let (cmps, traps, truncs, _, _) = count_all_cmps_traps_converts(&u128_mod_2_u8);
    assert_eq!((cmps, traps, truncs), (0, 0, 1));
    assert_eq!(
        run_lir_scalar(
            &u128_mod_2_u8,
            &[Scalar::Ptr(0), Scalar::I128(u128::MAX.cast_signed())]
        ),
        Outcome::Returned(vec![Scalar::I8(1)])
    );
}

#[test]
fn u64_pow2_uint_const_narrowing_and_signed_dst() {
    let mut types = TypeTable::new();
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let i64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));

    // u64 / (1u64 << 32) -> u32 with MirConstant::UInt: LShr + Trunc, 0 Cmp, 0 Trap.
    let div_lir = make_param_binop_lir(
        types.clone(),
        u64_ty,
        u32_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::UInt(1_u64 << 32)),
    );
    let (divs, _, _, _, _, lshrs) = count_ops(&div_lir);
    let (cmps, traps, truncs, _, _) = count_all_cmps_traps_converts(&div_lir);
    assert_eq!((divs, lshrs, cmps, traps, truncs), (0, 1, 0, 0, 1));
    assert_eq!(
        run_lir_scalar(
            &div_lir,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())]
        ),
        Outcome::Returned(vec![Scalar::I32(u32::MAX.cast_signed())])
    );
    assert_eq!(
        run_lir_scalar(&div_lir, &[Scalar::Ptr(0), Scalar::I64(0)]),
        Outcome::Returned(vec![Scalar::I32(0)])
    );

    // u64 % (1u64 << 32) -> u32 with MirConstant::UInt: And + Trunc, 0 Cmp, 0 Trap.
    let mod_lir = make_param_binop_lir(
        types.clone(),
        u64_ty,
        u32_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::UInt(1_u64 << 32)),
    );
    let (divs, _, _, ands, _, _) = count_ops(&mod_lir);
    let (cmps, traps, truncs, _, _) = count_all_cmps_traps_converts(&mod_lir);
    assert_eq!((divs, ands, cmps, traps, truncs), (0, 1, 0, 0, 1));
    assert_eq!(
        run_lir_scalar(
            &mod_lir,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())]
        ),
        Outcome::Returned(vec![Scalar::I32(u32::MAX.cast_signed())])
    );
    assert_eq!(
        run_lir_scalar(&mod_lir, &[Scalar::Ptr(0), Scalar::I64(0)]),
        Outcome::Returned(vec![Scalar::I32(0)])
    );

    // u64 / (1u64 << 63) -> i64 with MirConstant::UInt exceeding i64::MAX.
    let wide_lir = make_param_binop_lir(
        types,
        u64_ty,
        i64_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::UInt(1_u64 << 63)),
    );
    let (divs, _, _, _, ashrs, _) = count_ops(&wide_lir);
    let (cmps, traps, truncs, _, _) = count_all_cmps_traps_converts(&wide_lir);
    assert_eq!((divs, ashrs, cmps, traps, truncs), (0, 1, 0, 0, 1));
    assert_eq!(
        run_lir_scalar(
            &wide_lir,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())]
        ),
        Outcome::Returned(vec![Scalar::I64(1)])
    );
    assert_eq!(
        run_lir_scalar(&wide_lir, &[Scalar::Ptr(0), Scalar::I64(0)]),
        Outcome::Returned(vec![Scalar::I64(0)])
    );
}

#[test]
fn try_lower_pow2_div_mod_rejects_non_div_mod_ops() {
    use super::ConstInt;
    use crate::layout::{DataTable, ImportTable, ValueRepr};
    use crate::lifecycle::LifecycleState;
    use crate::structural_eq_helper::AuxFuncs;
    use crate::{BlockCursor, FnLowerer, ScalarPolicy, scalar};
    use radix_lir::{BlockId, Ty, ValId};
    use std::collections::{HashMap, HashSet};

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
    let mut imports = ImportTable::new(false);
    let i64_info = scalar(Ty::I64, ScalarPolicy::TrappingSigned, 64);

    let mut lowerer = FnLowerer {
        name: "test".into(),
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
        thread_arena: false,
        inline_host_rt: false,
        channel_handles: &channel_handles,
        handler_targets: &handler_targets,
        handler_routes: &handler_routes,
        channel_handlers: HashMap::new(),
        cur_channel_site: None,
        interner: None,
        data: &mut data,
        imports: &mut imports,
        arena_val: None,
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
        cur_bb_params: vec![],
        insts: vec![],
        block_vals: HashMap::new(),
    };
    let mut completed_blocks = vec![];
    let rhs_op = MirOperand::Constant(MirConstant::Int(4));
    for op in [MirBinOp::Shr, MirBinOp::Shl, MirBinOp::Add, MirBinOp::Sub] {
        let res = lowerer.try_lower_pow2_div_mod(
            op,
            ValId(0),
            i64_info,
            &rhs_op,
            Some(ConstInt::Pos(4)),
            Some(i64_info),
            i64_info,
            &mut cursor,
            &mut completed_blocks,
        );
        assert!(res.is_none(), "expected None for non-div/mod op {op:?}");
        assert!(cursor.insts.is_empty());
        assert!(completed_blocks.is_empty());
    }
}

fn make_param_binop_lir_with_ranges(
    types: TypeTable,
    lhs_ty: MirType,
    rhs_ty: MirType,
    dst_ty: MirType,
    op: MirBinOp,
    rhs: MirOperand,
    rhs_range: Option<radix_mir::MirIntRange>,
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
                ty: rhs_ty,
                mode: MirParamMode::Owned,
                span,
            });
            locals.push(MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: rhs_ty,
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
    if let Some(range) = rhs_range {
        let mut fn_ranges = radix_mir::MirFunctionIntRanges::default();
        fn_ranges.locals.insert(MirLocalId(1), range);
        ctx.proven_int_ranges.insert(MirFunctionId(0), fn_ranges);
    }
    let validated =
        ValidatedMir::new(program, ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let lir = lower_program_with_config(&validated, LowerConfig::canonical())
        .unwrap_or_else(|e| panic!("LIR lowering failed: {e}"));
    validate(&lir).unwrap_or_else(|errs| panic!("LIR validation failed: {errs:?}"));
    lir
}

fn collect_div_mod_inst_tys(lir: &radix_lir::Program) -> Vec<(IntBinOp, radix_lir::Ty)> {
    lir.functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.insts)
        .filter_map(|inst| match &inst.op {
            Op::IntBin { op, .. }
                if matches!(
                    op,
                    IntBinOp::SDivFloor | IntBinOp::SRemFloor | IntBinOp::UDiv | IntBinOp::URem
                ) =>
            {
                inst.results.first().map(|(_, ty)| (*op, *ty))
            }
            _ => None,
        })
        .collect()
}

fn collect_converts(lir: &radix_lir::Program) -> Vec<(ConvertOp, radix_lir::Ty)> {
    lir.functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.insts)
        .filter_map(|inst| match &inst.op {
            Op::Convert { op, .. } => inst.results.first().map(|(_, ty)| (*op, *ty)),
            _ => None,
        })
        .collect()
}

#[test]
fn guarded_i64_and_u64_div_mod_execute_at_native_width() {
    use radix_lir::Ty;
    use radix_mir::MirIntRange;

    let mut types = TypeTable::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let wrap_i64_ty = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::I64)));
    let i128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let u128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128)));
    let rhs_local = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let pos_i64 = MirIntRange {
        min: 1,
        max: i128::from(i64::MAX),
    };
    let neg_le_neg2 = MirIntRange {
        min: i128::from(i64::MIN),
        max: -2,
    };

    // 1. i64 / i64 -> i128 with proven rhs in [1, i64::MAX]: native I64 SDivFloor + SExt -> I128.
    let div_pos = make_param_binop_lir_with_ranges(
        types.clone(),
        i64_ty,
        i64_ty,
        i128_ty,
        MirBinOp::Div,
        rhs_local.clone(),
        Some(pos_i64),
    );
    assert_eq!(
        collect_div_mod_inst_tys(&div_pos),
        vec![(IntBinOp::SDivFloor, Ty::I64)]
    );
    assert_eq!(
        collect_converts(&div_pos),
        vec![(ConvertOp::SExt, Ty::I128)]
    );
    for (x, d) in [
        (i64::MIN, 1_i64),
        (i64::MIN, 2),
        (i64::MIN, 3),
        (-7, 3),
        (7, 3),
        (0, 5),
    ] {
        assert_eq!(
            run_lir_scalar(&div_pos, &[Scalar::Ptr(0), Scalar::I64(x), Scalar::I64(d)]),
            Outcome::Returned(vec![Scalar::I128(i128::from(x).div_euclid(i128::from(d)))]),
            "{x} / {d}"
        );
    }

    // 2. i64 / i64 -> i128 with proven rhs in [i64::MIN, -2]: native I64 SDivFloor + SExt -> I128.
    let div_neg = make_param_binop_lir_with_ranges(
        types.clone(),
        i64_ty,
        i64_ty,
        i128_ty,
        MirBinOp::Div,
        rhs_local.clone(),
        Some(neg_le_neg2),
    );
    assert_eq!(
        collect_div_mod_inst_tys(&div_neg),
        vec![(IntBinOp::SDivFloor, Ty::I64)]
    );
    assert_eq!(
        collect_converts(&div_neg),
        vec![(ConvertOp::SExt, Ty::I128)]
    );
    for (x, d, expected) in [
        (i64::MIN, -2_i64, 4_611_686_018_427_387_904_i128),
        (i64::MIN, i64::MIN, 1),
        (7, -3, -3),
        (-7, -3, 2),
    ] {
        assert_eq!(
            run_lir_scalar(&div_neg, &[Scalar::Ptr(0), Scalar::I64(x), Scalar::I64(d)]),
            Outcome::Returned(vec![Scalar::I128(expected)]),
            "{x} / {d}"
        );
    }

    // 3. i64 / i64 -> i128 WITHOUT proven rhs != -1 (and with range including -1, and const -1):
    // MUST stay widened to Ty::I128 so i64::MIN / -1 == +2^63 without trapping.
    for range in [None, Some(MirIntRange { min: -5, max: 5 })] {
        let div_unproven = make_param_binop_lir_with_ranges(
            types.clone(),
            i64_ty,
            i64_ty,
            i128_ty,
            MirBinOp::Div,
            rhs_local.clone(),
            range,
        );
        assert_eq!(
            collect_div_mod_inst_tys(&div_unproven),
            vec![(IntBinOp::SDivFloor, Ty::I128)]
        );
        assert_eq!(
            run_lir_scalar(
                &div_unproven,
                &[Scalar::Ptr(0), Scalar::I64(i64::MIN), Scalar::I64(-1)]
            ),
            Outcome::Returned(vec![Scalar::I128(9_223_372_036_854_775_808)])
        );
    }
    let div_const_neg_one = make_param_binop_lir_with_ranges(
        types.clone(),
        i64_ty,
        i64_ty,
        i128_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int(-1)),
        None,
    );
    assert_eq!(
        collect_div_mod_inst_tys(&div_const_neg_one),
        vec![(IntBinOp::SDivFloor, Ty::I128)]
    );
    assert_eq!(
        run_lir_scalar(&div_const_neg_one, &[Scalar::Ptr(0), Scalar::I64(i64::MIN)]),
        Outcome::Returned(vec![Scalar::I128(9_223_372_036_854_775_808)])
    );

    // 4. i64 % i64 -> i128 with proven rhs in [1, i64::MAX]: native I64 SRemFloor, zero I128 rem.
    let mod_pos = make_param_binop_lir_with_ranges(
        types.clone(),
        i64_ty,
        i64_ty,
        i128_ty,
        MirBinOp::Mod,
        rhs_local.clone(),
        Some(pos_i64),
    );
    assert_eq!(
        collect_div_mod_inst_tys(&mod_pos),
        vec![(IntBinOp::SRemFloor, Ty::I64)]
    );
    for (x, d) in [(-7_i64, 3_i64), (i64::MIN, 1), (i64::MIN, 3), (7, 3)] {
        assert_eq!(
            run_lir_scalar(&mod_pos, &[Scalar::Ptr(0), Scalar::I64(x), Scalar::I64(d)]),
            Outcome::Returned(vec![Scalar::I128(i128::from(x).rem_euclid(i128::from(d)))]),
            "{x} % {d}"
        );
    }

    // 5. Non-power-of-two constant divisors on i64 -> i128 execute at I64 width.
    let div_const_3 = make_param_binop_lir_with_ranges(
        types.clone(),
        i64_ty,
        i64_ty,
        i128_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int(3)),
        None,
    );
    assert_eq!(
        collect_div_mod_inst_tys(&div_const_3),
        vec![(IntBinOp::SDivFloor, Ty::I64)]
    );
    assert_eq!(
        collect_converts(&div_const_3),
        vec![(ConvertOp::SExt, Ty::I128)]
    );
    assert_eq!(
        run_lir_scalar(&div_const_3, &[Scalar::Ptr(0), Scalar::I64(-7)]),
        Outcome::Returned(vec![Scalar::I128(-3)])
    );
    let mod_const_3 = make_param_binop_lir_with_ranges(
        types.clone(),
        i64_ty,
        i64_ty,
        i128_ty,
        MirBinOp::Mod,
        MirOperand::Constant(MirConstant::Int(3)),
        None,
    );
    assert_eq!(
        collect_div_mod_inst_tys(&mod_const_3),
        vec![(IntBinOp::SRemFloor, Ty::I64)]
    );
    assert_eq!(
        run_lir_scalar(&mod_const_3, &[Scalar::Ptr(0), Scalar::I64(-7)]),
        Outcome::Returned(vec![Scalar::I128(2)])
    );

    // 6. u64 / u64 -> u128 and u64 % u64 -> u128 execute at native I64 UDiv/URem + ZExt -> I128.
    for (op, expected_iop) in [
        (MirBinOp::Div, IntBinOp::UDiv),
        (MirBinOp::Mod, IntBinOp::URem),
    ] {
        let u_lir = make_param_binop_lir_with_ranges(
            types.clone(),
            u64_ty,
            u64_ty,
            u128_ty,
            op,
            rhs_local.clone(),
            None,
        );
        assert_eq!(
            collect_div_mod_inst_tys(&u_lir),
            vec![(expected_iop, Ty::I64)]
        );
        assert_eq!(collect_converts(&u_lir), vec![(ConvertOp::ZExt, Ty::I128)]);
        for (x, d) in [(u64::MAX, 1_u64), (u64::MAX, 3), (0, 5)] {
            let expected = if op == MirBinOp::Div { x / d } else { x % d };
            assert_eq!(
                run_lir_scalar(
                    &u_lir,
                    &[
                        Scalar::Ptr(0),
                        Scalar::I64(x.cast_signed()),
                        Scalar::I64(d.cast_signed())
                    ]
                ),
                Outcome::Returned(vec![Scalar::I128(i128::from(expected))]),
                "{x} {op:?} {d}"
            );
        }
        assert_eq!(
            run_lir_scalar(&u_lir, &[Scalar::Ptr(0), Scalar::I64(10), Scalar::I64(0)]),
            Outcome::Trapped {
                kind: TrapKind::DivisionByZero,
                site: 0,
            }
        );
    }

    // 7. Modular rhs with proven rhs in [0, i64::MAX] (not -1, may be 0) uses I64 SDivFloor
    // and preserves the explicit div-by-zero trap.
    let mod_rhs_zeroable = make_param_binop_lir_with_ranges(
        types.clone(),
        i64_ty,
        wrap_i64_ty,
        i128_ty,
        MirBinOp::Div,
        rhs_local.clone(),
        Some(MirIntRange {
            min: 0,
            max: i128::from(i64::MAX),
        }),
    );
    assert_eq!(
        collect_div_mod_inst_tys(&mod_rhs_zeroable),
        vec![(IntBinOp::SDivFloor, Ty::I64)]
    );
    let (_, cmps, traps, _, _, _) = count_ops(&mod_rhs_zeroable);
    assert_eq!((cmps, traps), (1, 1));
    struct CaptureTrapHost {
        traps: Vec<(String, i32)>,
    }
    impl radix_lir_oracle::RuntimeHost for CaptureTrapHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            memory: &mut radix_lir_oracle::OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            if import.name == radix_abi::SYMBOL_TRAP
                && let [_, Scalar::Ptr(ptr), Scalar::I32(kind)] = args
            {
                let len_bytes = memory.read(*ptr, 8).unwrap_or_else(|e| panic!("{e:?}"));
                let len = i64::from_le_bytes(
                    len_bytes
                        .try_into()
                        .unwrap_or_else(|e| panic!("8 bytes: {e:?}")),
                );
                let raw = memory
                    .read(
                        ptr + 8,
                        usize::try_from(len).unwrap_or_else(|e| panic!("{e:?}")),
                    )
                    .unwrap_or_else(|e| panic!("{e:?}"));
                let msg = String::from_utf8(raw.to_vec()).unwrap_or_else(|e| panic!("{e:?}"));
                self.traps.push((msg, *kind));
                return Ok(None);
            }
            Err(TrapKind::ProgramLogic)
        }
    }
    let checked = validate(&mod_rhs_zeroable).unwrap_or_else(|e| panic!("LIR invalid: {e:?}"));
    let mut host = CaptureTrapHost { traps: vec![] };
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(10), Scalar::I64(0)],
            &mut host
        )
        .unwrap_or_else(|e| panic!("oracle run failed: {e:?}")),
        Outcome::Trapped {
            kind: TrapKind::DivisionByZero,
            site: 0,
        }
    );
    assert_eq!(
        host.traps,
        vec![(
            radix_runtime_contract::trap::text::MODULUS_DIVISION_FAILED.to_owned(),
            radix_abi::TRAP_KIND_PROGRAM_LOGIC,
        )]
    );

    // 8. Signed i64 / i64 -> u128 keeps negative-value trap; i64 % i64 -> u128 uses ZExt cleanly.
    let sdiv_to_u128 = make_param_binop_lir_with_ranges(
        types.clone(),
        i64_ty,
        i64_ty,
        u128_ty,
        MirBinOp::Div,
        rhs_local.clone(),
        Some(pos_i64),
    );
    assert_eq!(
        collect_div_mod_inst_tys(&sdiv_to_u128),
        vec![(IntBinOp::SDivFloor, Ty::I64)]
    );
    assert_eq!(
        run_lir_scalar(
            &sdiv_to_u128,
            &[Scalar::Ptr(0), Scalar::I64(-7), Scalar::I64(3)]
        ),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
    assert_eq!(
        run_lir_scalar(
            &sdiv_to_u128,
            &[Scalar::Ptr(0), Scalar::I64(7), Scalar::I64(3)]
        ),
        Outcome::Returned(vec![Scalar::I128(2)])
    );

    let smod_to_u128 = make_param_binop_lir_with_ranges(
        types,
        i64_ty,
        i64_ty,
        u128_ty,
        MirBinOp::Mod,
        rhs_local,
        Some(pos_i64),
    );
    assert_eq!(
        collect_div_mod_inst_tys(&smod_to_u128),
        vec![(IntBinOp::SRemFloor, Ty::I64)]
    );
    assert_eq!(
        collect_converts(&smod_to_u128),
        vec![(ConvertOp::ZExt, Ty::I128)]
    );
    let (cmps, traps, _, _, _) = count_all_cmps_traps_converts(&smod_to_u128);
    assert_eq!((cmps, traps), (0, 0));
    assert_eq!(
        run_lir_scalar(
            &smod_to_u128,
            &[Scalar::Ptr(0), Scalar::I64(-7), Scalar::I64(3)]
        ),
        Outcome::Returned(vec![Scalar::I128(2)])
    );
}

#[test]
fn widest_int_op_info_div_mod_preserves_width_and_signedness() {
    let mut types = TypeTable::new();
    let i8_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I8));
    let i56_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(56)));
    let i64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let u56_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(56)));
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let i128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let u128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128)));

    // 1. Sub-carrier narrow destination: u64 / 256 -> u56 must not mask lhs to 56 bits before shift.
    let u64_div_256_u56 = make_param_binop_lir(
        types.clone(),
        u64_ty,
        u56_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::UInt(256)),
    );
    for (lhs, expected) in [
        (u64::MAX, (1_u64 << 56) - 1),
        (1_u64 << 56, 1_u64 << 48),
        ((1_u64 << 56) + 512, (1_u64 << 48) + 2),
    ] {
        assert_eq!(
            run_lir_scalar(
                &u64_div_256_u56,
                &[Scalar::Ptr(0), Scalar::I64(lhs.cast_signed())]
            ),
            Outcome::Returned(vec![Scalar::I64(expected.cast_signed())]),
            "u64 {lhs} / 256 -> u56"
        );
    }

    // Non-power-of-two u64 / 10 -> u56 preserves full 64-bit dividend and traps only when quotient overflows u56.
    let u64_div_10_u56 = make_param_binop_lir(
        types.clone(),
        u64_ty,
        u56_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::UInt(10)),
    );
    assert_eq!(
        run_lir_scalar(
            &u64_div_10_u56,
            &[Scalar::Ptr(0), Scalar::I64((1_u64 << 56).cast_signed())]
        ),
        Outcome::Returned(vec![Scalar::I64(((1_u64 << 56) / 10).cast_signed())])
    );
    assert_eq!(
        run_lir_scalar(
            &u64_div_10_u56,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())]
        ),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );

    // Signed sub-carrier i64 / 256 -> i56 preserves full 64-bit signed dividend.
    let i64_div_256_i56 = make_param_binop_lir(
        types.clone(),
        i64_ty,
        i56_ty,
        MirBinOp::Div,
        MirOperand::Constant(MirConstant::Int(256)),
    );
    for (lhs, expected) in [
        (i64::MIN, -(1_i64 << 55)),
        (i64::MAX, (1_i64 << 55) - 1),
        (-(1_i64 << 56), -(1_i64 << 48)),
    ] {
        assert_eq!(
            run_lir_scalar(&i64_div_256_i56, &[Scalar::Ptr(0), Scalar::I64(lhs)]),
            Outcome::Returned(vec![Scalar::I64(expected)]),
            "i64 {lhs} / 256 -> i56"
        );
    }

    // 2. Signed dividend into unsigned wide destination: i8 % 10 -> u128 gives floor remainder 7 for -3.
    for rhs_const in [MirConstant::Int(10), MirConstant::UInt(10)] {
        let i8_mod_10_u128 = make_param_binop_lir(
            types.clone(),
            i8_ty,
            u128_ty,
            MirBinOp::Mod,
            MirOperand::Constant(rhs_const),
        );
        for (lhs, expected) in [(-3_i8, 7_i128), (-128, 2), (0, 0), (13, 3)] {
            assert_eq!(
                run_lir_scalar(&i8_mod_10_u128, &[Scalar::Ptr(0), Scalar::I8(lhs)]),
                Outcome::Returned(vec![Scalar::I128(expected)]),
                "i8 {lhs} % 10 -> u128"
            );
        }
    }

    for rhs_const in [MirConstant::Int(2), MirConstant::UInt(2)] {
        let i8_mod_2_u128 = make_param_binop_lir(
            types.clone(),
            i8_ty,
            u128_ty,
            MirBinOp::Mod,
            MirOperand::Constant(rhs_const.clone()),
        );
        assert_eq!(
            run_lir_scalar(&i8_mod_2_u128, &[Scalar::Ptr(0), Scalar::I8(-3)]),
            Outcome::Returned(vec![Scalar::I128(1)])
        );

        let i8_div_2_u128 = make_param_binop_lir(
            types.clone(),
            i8_ty,
            u128_ty,
            MirBinOp::Div,
            MirOperand::Constant(rhs_const),
        );
        assert_eq!(
            run_lir_scalar(&i8_div_2_u128, &[Scalar::Ptr(0), Scalar::I8(-3)]),
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                site: 0,
            }
        );
        assert_eq!(
            run_lir_scalar(&i8_div_2_u128, &[Scalar::Ptr(0), Scalar::I8(6)]),
            Outcome::Returned(vec![Scalar::I128(3)])
        );
    }

    let u8_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U8));
    for (dst_ty, expected) in [
        (u8_ty, Scalar::I8(7)),
        (u64_ty, Scalar::I64(7)),
        (u56_ty, Scalar::I64(7)),
    ] {
        let i8_mod_10_dst = make_param_binop_lir(
            types.clone(),
            i8_ty,
            dst_ty,
            MirBinOp::Mod,
            MirOperand::Constant(MirConstant::UInt(10)),
        );
        assert_eq!(
            run_lir_scalar(&i8_mod_10_dst, &[Scalar::Ptr(0), Scalar::I8(-3)]),
            Outcome::Returned(vec![expected])
        );
    }

    for rhs_const in [MirConstant::Int(10), MirConstant::UInt(10)] {
        let i128_mod_10_u128 = make_param_binop_lir(
            types.clone(),
            i128_ty,
            u128_ty,
            MirBinOp::Mod,
            MirOperand::Constant(rhs_const),
        );
        assert_eq!(
            run_lir_scalar(&i128_mod_10_u128, &[Scalar::Ptr(0), Scalar::I128(-3)]),
            Outcome::Returned(vec![Scalar::I128(7)])
        );
    }

    // 3. Unsigned u128 dividend with positive constant divisor and signed destination keeps unsigned op.
    for rhs_const in [MirConstant::Int(2), MirConstant::UInt(2)] {
        let u128_div_2_i128 = make_param_binop_lir(
            types.clone(),
            u128_ty,
            i128_ty,
            MirBinOp::Div,
            MirOperand::Constant(rhs_const.clone()),
        );
        assert_eq!(
            run_lir_scalar(
                &u128_div_2_i128,
                &[Scalar::Ptr(0), Scalar::I128((1_u128 << 127).cast_signed())]
            ),
            Outcome::Returned(vec![Scalar::I128(1_i128 << 126)])
        );
        assert_eq!(
            run_lir_scalar(
                &u128_div_2_i128,
                &[Scalar::Ptr(0), Scalar::I128(u128::MAX.cast_signed())]
            ),
            Outcome::Returned(vec![Scalar::I128(i128::MAX)])
        );

        let u128_div_2_i8 = make_param_binop_lir(
            types.clone(),
            u128_ty,
            i8_ty,
            MirBinOp::Div,
            MirOperand::Constant(rhs_const.clone()),
        );
        assert_eq!(
            run_lir_scalar(
                &u128_div_2_i8,
                &[Scalar::Ptr(0), Scalar::I128(u128::MAX.cast_signed())]
            ),
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                site: 0,
            }
        );
        assert_eq!(
            run_lir_scalar(&u128_div_2_i8, &[Scalar::Ptr(0), Scalar::I128(200)]),
            Outcome::Returned(vec![Scalar::I8(100)])
        );

        let u128_mod_2_i8 = make_param_binop_lir(
            types.clone(),
            u128_ty,
            i8_ty,
            MirBinOp::Mod,
            MirOperand::Constant(rhs_const),
        );
        assert_eq!(
            run_lir_scalar(
                &u128_mod_2_i8,
                &[Scalar::Ptr(0), Scalar::I128(u128::MAX.cast_signed())]
            ),
            Outcome::Returned(vec![Scalar::I8(1)])
        );
    }

    for rhs_const in [MirConstant::Int(10), MirConstant::UInt(10)] {
        let u128_mod_10_i8 = make_param_binop_lir(
            types.clone(),
            u128_ty,
            i8_ty,
            MirBinOp::Mod,
            MirOperand::Constant(rhs_const.clone()),
        );
        assert_eq!(
            run_lir_scalar(
                &u128_mod_10_i8,
                &[Scalar::Ptr(0), Scalar::I128(u128::MAX.cast_signed())]
            ),
            Outcome::Returned(vec![Scalar::I8(5)])
        );

        let u128_mod_10_i128 = make_param_binop_lir(
            types.clone(),
            u128_ty,
            i128_ty,
            MirBinOp::Mod,
            MirOperand::Constant(rhs_const),
        );
        assert_eq!(
            run_lir_scalar(
                &u128_mod_10_i128,
                &[Scalar::Ptr(0), Scalar::I128(u128::MAX.cast_signed())]
            ),
            Outcome::Returned(vec![Scalar::I128(5)])
        );
    }

    // 4. Positive constant lhs divided by u128 variable into signed i8 keeps unsigned division.
    let span = Span::default();
    let const_lhs_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: u128_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: u128_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i8_ty,
                mutable: true,
                span,
            },
        ],
        temps: vec![],
        return_ty: i8_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Div,
                            lhs: MirOperand::Constant(MirConstant::Int(10)),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        },
                        ty: i8_ty,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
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
        functions: vec![const_lhs_fn],
        ..MirProgram::default()
    };
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated =
        ValidatedMir::new(program, ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let const_lhs_lir = lower_program_with_config(&validated, LowerConfig::canonical())
        .unwrap_or_else(|e| panic!("LIR lowering failed: {e}"));
    assert_eq!(
        run_lir_scalar(
            &const_lhs_lir,
            &[Scalar::Ptr(0), Scalar::I128(u128::MAX.cast_signed())]
        ),
        Outcome::Returned(vec![Scalar::I8(0)])
    );
}
