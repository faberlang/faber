//! Tests for mixed-sign integer comparisons in `emit.rs` (`cmp_mixed_sign`).

use crate::*;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{CmpOp, Op, sexp, validate};
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirBlock, MirInterner, MirLocal, MirParam, MirParamMode, MirProgram, MirStatement, MirTemp,
    MirTerminator, MirValidationContext,
};

fn span() -> Span {
    Span::new(0, 0)
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    }
}

fn param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: span(),
    }
}

fn lower_cmp_fn(
    op: MirBinOp,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    lhs: MirOperand,
    rhs: MirOperand,
    bool_ty: MirType,
    types: &TypeTable,
    interner: &Interner,
) -> Program {
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: Vec::<MirTemp>::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(2)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary { op, lhs, rhs },
                        ty: bool_ty,
                        span: span(),
                    },
                },
                span: span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let mir = ValidatedMir::new(
        MirProgram {
            functions: vec![func],
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = lower_program(&mir).expect("lower MIR to LIR");
    let text = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&text).expect("decode schema-1 LIR");
    validate(&decoded).expect("validate schema-1 LIR");
    decoded
}

fn count_cmp_and_select(lir: &Program) -> (Vec<CmpOp>, usize) {
    let mut cmps = Vec::new();
    let mut selects = 0;
    for block in &lir.functions[0].blocks {
        for inst in &block.insts {
            match inst.op {
                Op::Cmp { op, .. } => cmps.push(op),
                Op::Select { .. } => selects += 1,
                _ => {}
            }
        }
    }
    (cmps, selects)
}

fn eval_bool(lir: &Program, args: &[Scalar]) -> bool {
    let checked = validate(lir).expect("validate LIR");
    let mut host = NoopHost;
    match run(&checked, FuncId(0), args, &mut host).expect("oracle run") {
        Outcome::Returned(vals) => match vals.as_slice() {
            [Scalar::I8(b)] => *b != 0,
            other => panic!("unexpected return values: {other:?}"),
        },
        other => panic!("unexpected outcome: {other:?}"),
    }
}

fn expected_cmp(op: MirBinOp, lhs: i128, rhs: i128) -> bool {
    match op {
        MirBinOp::Eq => lhs == rhs,
        MirBinOp::NotEq => lhs != rhs,
        MirBinOp::Lt => lhs < rhs,
        MirBinOp::Gt => lhs > rhs,
        MirBinOp::LtEq => lhs <= rhs,
        MirBinOp::GtEq => lhs >= rhs,
        other => panic!("unexpected cmp op: {other:?}"),
    }
}

const ALL_CMPS: [(MirBinOp, CmpOp, CmpOp); 6] = [
    (MirBinOp::Eq, CmpOp::Eq, CmpOp::Eq),
    (MirBinOp::NotEq, CmpOp::Ne, CmpOp::Ne),
    (MirBinOp::Lt, CmpOp::ULt, CmpOp::UGt),
    (MirBinOp::Gt, CmpOp::UGt, CmpOp::ULt),
    (MirBinOp::LtEq, CmpOp::ULe, CmpOp::UGe),
    (MirBinOp::GtEq, CmpOp::UGe, CmpOp::ULe),
];

#[test]
fn cmp_mixed_dynamic_emits_two_cmps_one_select_and_matches_oracle() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)));
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));

    let signed_vals: [i64; 5] = [i64::MIN, -1, 0, 42, i64::MAX];
    let unsigned_vals: [u64; 5] = [0, 1, 42, i64::MAX as u64, u64::MAX];

    for (op, norm_signed_left, norm_unsigned_left) in ALL_CMPS {
        for signed_on_left in [true, false] {
            let (p0_ty, p1_ty, expected_pos) = if signed_on_left {
                (i64_ty, u64_ty, norm_signed_left)
            } else {
                (u64_ty, i64_ty, norm_unsigned_left)
            };
            let lir = lower_cmp_fn(
                op,
                vec![param(0, p0_ty), param(1, p1_ty)],
                vec![local(0, p0_ty), local(1, p1_ty), local(2, bool_ty)],
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                bool_ty,
                &types,
                &interner,
            );
            let (cmps, selects) = count_cmp_and_select(&lir);
            assert_eq!(
                cmps,
                vec![expected_pos, CmpOp::SLt],
                "op={op:?} signed_on_left={signed_on_left}"
            );
            assert_eq!(selects, 1, "op={op:?} signed_on_left={signed_on_left}");

            for &s in &signed_vals {
                for &u in &unsigned_vals {
                    let (a0, a1, want) = if signed_on_left {
                        (
                            Scalar::I64(s),
                            Scalar::I64(u.cast_signed()),
                            expected_cmp(op, i128::from(s), i128::from(u)),
                        )
                    } else {
                        (
                            Scalar::I64(u.cast_signed()),
                            Scalar::I64(s),
                            expected_cmp(op, i128::from(u), i128::from(s)),
                        )
                    };
                    let got = eval_bool(&lir, &[Scalar::Ptr(0), a0, a1]);
                    assert_eq!(
                        got, want,
                        "op={op:?} signed_on_left={signed_on_left} s={s} u={u}"
                    );
                }
            }
        }
    }
}

#[test]
fn cmp_mixed_non_negative_const_signed_omits_guard_and_select() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));

    let unsigned_vals: [u8; 4] = [0, 1, 5, u8::MAX];

    for c in [0_i64, 1_i64] {
        for (op, norm_signed_left, norm_unsigned_left) in ALL_CMPS {
            for signed_on_left in [true, false] {
                let (lhs, rhs, expected_pos) = if signed_on_left {
                    (
                        MirOperand::Constant(MirConstant::Int(c)),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        norm_signed_left,
                    )
                } else {
                    (
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Constant(MirConstant::Int(c)),
                        norm_unsigned_left,
                    )
                };
                let lir = lower_cmp_fn(
                    op,
                    vec![param(0, u8_ty)],
                    vec![local(0, u8_ty), local(1, i64_ty), local(2, bool_ty)],
                    lhs,
                    rhs,
                    bool_ty,
                    &types,
                    &interner,
                );
                let (cmps, selects) = count_cmp_and_select(&lir);
                assert_eq!(
                    cmps,
                    vec![expected_pos],
                    "c={c} op={op:?} signed_on_left={signed_on_left}"
                );
                assert_eq!(
                    selects, 0,
                    "c={c} op={op:?} signed_on_left={signed_on_left}"
                );

                for &u in &unsigned_vals {
                    let want = if signed_on_left {
                        expected_cmp(op, i128::from(c), i128::from(u))
                    } else {
                        expected_cmp(op, i128::from(u), i128::from(c))
                    };
                    let got = eval_bool(&lir, &[Scalar::Ptr(0), Scalar::I8(u.cast_signed())]);
                    assert_eq!(
                        got, want,
                        "c={c} op={op:?} signed_on_left={signed_on_left} u={u}"
                    );
                }
            }
        }
    }
}

#[test]
fn cmp_mixed_negative_const_signed_folds_to_constant_bool() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)));
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));

    let unsigned_vals: [u64; 4] = [0, 1, i64::MAX as u64, u64::MAX];

    for c in [-1_i64, i64::MIN] {
        for (op, _, _) in ALL_CMPS {
            for signed_on_left in [true, false] {
                let (lhs, rhs) = if signed_on_left {
                    (
                        MirOperand::Constant(MirConstant::Int(c)),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    )
                } else {
                    (
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Constant(MirConstant::Int(c)),
                    )
                };
                let lir = lower_cmp_fn(
                    op,
                    vec![param(0, u64_ty)],
                    vec![local(0, u64_ty), local(1, i64_ty), local(2, bool_ty)],
                    lhs,
                    rhs,
                    bool_ty,
                    &types,
                    &interner,
                );
                let (cmps, selects) = count_cmp_and_select(&lir);
                assert!(
                    cmps.is_empty(),
                    "c={c} op={op:?} signed_on_left={signed_on_left} cmps={cmps:?}"
                );
                assert_eq!(
                    selects, 0,
                    "c={c} op={op:?} signed_on_left={signed_on_left}"
                );

                for &u in &unsigned_vals {
                    let want = if signed_on_left {
                        expected_cmp(op, i128::from(c), i128::from(u))
                    } else {
                        expected_cmp(op, i128::from(u), i128::from(c))
                    };
                    let got = eval_bool(&lir, &[Scalar::Ptr(0), Scalar::I64(u.cast_signed())]);
                    assert_eq!(
                        got, want,
                        "c={c} op={op:?} signed_on_left={signed_on_left} u={u}"
                    );
                }
            }
        }
    }
}
