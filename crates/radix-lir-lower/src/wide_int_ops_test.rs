//! Decoded-LIR oracle tests for unary math, float remainder, unreachable block
//! filtering, signed-MIN constant folding, exact int constant widening, checked
//! wrapping products, wide exact `Primitive::Int` promotion, mixed-sign carrier
//! widening, and `list<u64>.sum()`.

use crate::*;
use radix_abi::{
    SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH, SYMBOL_ARRAY_SUM_U64, SYMBOL_ARRAY_SUM_WIDE,
    SYMBOL_FLOAT_REM, SYMBOL_MATH_F64, SYMBOL_TRAP, SYMBOL_WIDE_HI, TRAP_KIND_PROGRAM_LOGIC,
};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{TrapKind, sexp, validate};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirBlock, MirConversion, MirConversionFlavor, MirInterner, MirIntrinsic, MirLocal, MirParam,
    MirParamMode, MirProgram, MirRuntimeCall, MirStatement, MirTemp, MirTerminator,
    MirValidationContext,
};
use radix_runtime_contract::trap::text::{
    EXP_OVERFLOW, LOG_NON_FINITE_RESULT, LOG_REQUIRES_POSITIVE_INPUT, NUMERUS_OVERFLOW,
    SQRT_OF_NEGATIVE_FLOAT,
};
use radix_types::MirCollectionOp;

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

fn temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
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

fn block(id: u32, statements: Vec<MirStatement>, terminator: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator {
            kind: terminator,
            span: span(),
        },
        span: span(),
    }
}

fn assign_place(place: MirPlace, val_id: u32, ty: MirType, kind: MirValueKind) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(val_id),
                kind,
                ty,
                span: span(),
            },
        },
        span: span(),
    }
}

fn eval(lir: &Program, args: &[Scalar], host: &mut WideOpsHost) -> Outcome {
    let checked = validate(lir).expect("validate decoded LIR");
    run(&checked, FuncId(0), args, host).expect("oracle run")
}

fn lower_decode_validate(
    func: MirFunction,
    types: &TypeTable,
    interner: &Interner,
) -> (Program, String) {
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
    (decoded, text)
}

#[derive(Default)]
struct WideOpsHost {
    traps: Vec<(String, i32)>,
    arrays: Vec<Vec<u64>>,
    wide_hi_val: i64,
    sum_u64_calls: usize,
    sum_wide_modes: Vec<i32>,
    math_calls: Vec<(i32, f64)>,
    rem_calls: Vec<(f64, f64)>,
}

impl WideOpsHost {
    fn read_text(mem: &OracleMemory, ptr: u64) -> String {
        let len_bytes = mem.read(ptr, 8).expect("text len");
        let len = usize::try_from(u64::from_le_bytes(len_bytes.try_into().unwrap())).expect("len");
        let bytes = mem.read(ptr + 8, len).expect("text bytes");
        String::from_utf8(bytes.to_vec()).expect("utf8")
    }

    fn gelu(x: f64) -> f64 {
        // Matches runtime/clif/src/rt_v1_numerics.rs opcode 27 approximation.
        let s = (2.0_f64 / std::f64::consts::PI).sqrt();
        0.5 * x * (1.0 + (s * (x + 0.044_715 * x * x * x)).tanh())
    }
}

impl RuntimeHost for WideOpsHost {
    fn call_import(
        &mut self,
        import: &radix_lir::Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        let rest = &args[1..];
        match import.name.as_str() {
            SYMBOL_MATH_F64 => {
                let [Scalar::I32(op), Scalar::F64(x)] = rest else {
                    panic!("bad math_f64 args: {rest:?}");
                };
                self.math_calls.push((*op, *x));
                let res = match *op {
                    0 => x.exp(),
                    1 => x.ln(),
                    12 => x.tanh(),
                    20 => x.sqrt(),
                    27 => Self::gelu(*x),
                    other => panic!("unexpected math_f64 opcode {other}"),
                };
                Ok(Some(Scalar::F64(res)))
            }
            SYMBOL_FLOAT_REM => {
                let [Scalar::F64(a), Scalar::F64(b)] = rest else {
                    panic!("bad float_rem args: {rest:?}");
                };
                self.rem_calls.push((*a, *b));
                Ok(Some(Scalar::F64(a % b)))
            }
            SYMBOL_TRAP => {
                let [Scalar::Ptr(ptr), Scalar::I32(kind)] = rest else {
                    panic!("bad trap args: {rest:?}");
                };
                self.traps.push((Self::read_text(mem, *ptr), *kind));
                Ok(None)
            }
            SYMBOL_ARRAY_NEW => {
                let id = self.arrays.len() as u64 + 1;
                self.arrays.push(Vec::new());
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_ARRAY_PUSH => {
                let [Scalar::Ptr(h), Scalar::I64(v)] = rest else {
                    panic!("bad array_push args: {rest:?}");
                };
                let idx = usize::try_from(*h - 1).expect("array idx");
                self.arrays[idx].push(v.cast_unsigned());
                Ok(Some(Scalar::Ptr(*h)))
            }
            SYMBOL_ARRAY_SUM_U64 => {
                let [Scalar::Ptr(h)] = rest else {
                    panic!("bad array_sum_u64 args: {rest:?}");
                };
                self.sum_u64_calls += 1;
                let idx = usize::try_from(*h - 1).expect("array idx");
                let mut total: u64 = 0;
                for &v in &self.arrays[idx] {
                    total = total.checked_add(v).ok_or(TrapKind::StoreOverflow)?;
                }
                Ok(Some(Scalar::I64(total.cast_signed())))
            }
            SYMBOL_ARRAY_SUM_WIDE => {
                let [Scalar::Ptr(h), Scalar::I32(mode)] = rest else {
                    panic!("bad array_sum_wide args: {rest:?}");
                };
                self.sum_wide_modes.push(*mode);
                let idx = usize::try_from(*h - 1).expect("array idx");
                let mut total: u128 = 0;
                for &v in &self.arrays[idx] {
                    total += u128::from(v);
                }
                self.wide_hi_val = ((total >> 64) as u64).cast_signed();
                Ok(Some(Scalar::I64((total as u64).cast_signed())))
            }
            SYMBOL_WIDE_HI => Ok(Some(Scalar::I64(self.wide_hi_val))),
            other => panic!("unexpected host import `{other}`"),
        }
    }
}

fn unary_math_fn(op: MirUnOp, src_ty: MirType, dst_ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, src_ty)],
        locals: vec![local(0, src_ty), local(1, dst_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign_place(
                MirPlace::local(MirLocalId(1)),
                0,
                dst_ty,
                MirValueKind::Unary {
                    op,
                    operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
        )],
        return_ty: dst_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    }
}

#[test]
fn unary_math_ops_execute_and_trap_domains_on_decoded_lir() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let f64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Float)));
    let f32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)));
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));

    let run_f64 = |op: MirUnOp, x: f64| {
        let (lir, _) = lower_decode_validate(unary_math_fn(op, f64_ty, f64_ty), &types, &interner);
        let mut host = WideOpsHost::default();
        let outcome = eval(&lir, &[Scalar::Ptr(0), Scalar::F64(x)], &mut host);
        (outcome, host)
    };

    // Valid values
    let (out, h) = run_f64(MirUnOp::Sqrt, 9.0);
    assert_eq!(out, Outcome::Returned(vec![Scalar::F64(3.0)]));
    assert_eq!(h.math_calls, vec![(20, 9.0)]);

    let (out, h) = run_f64(MirUnOp::Sqrt, 0.0);
    assert_eq!(out, Outcome::Returned(vec![Scalar::F64(0.0)]));
    assert_eq!(h.math_calls, vec![(20, 0.0)]);

    let (out, h) = run_f64(MirUnOp::Exp, 1.0);
    assert_eq!(out, Outcome::Returned(vec![Scalar::F64(1.0_f64.exp())]));
    assert_eq!(h.math_calls, vec![(0, 1.0)]);

    let (out, h) = run_f64(MirUnOp::Log, std::f64::consts::E);
    assert_eq!(out, Outcome::Returned(vec![Scalar::F64(1.0)]));
    assert_eq!(h.math_calls, vec![(1, std::f64::consts::E)]);

    let (out, h) = run_f64(MirUnOp::Tanh, 1.0);
    assert_eq!(out, Outcome::Returned(vec![Scalar::F64(1.0_f64.tanh())]));
    assert_eq!(h.math_calls, vec![(12, 1.0)]);

    let (out, h) = run_f64(MirUnOp::Gelu, 1.0);
    assert_eq!(
        out,
        Outcome::Returned(vec![Scalar::F64(WideOpsHost::gelu(1.0))])
    );
    assert_eq!(h.math_calls, vec![(27, 1.0)]);

    // Domain and non-finite traps
    let (out, h) = run_f64(MirUnOp::Sqrt, -1.0);
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ),
        "{out:?}"
    );
    assert_eq!(
        h.traps,
        vec![(SQRT_OF_NEGATIVE_FLOAT.to_owned(), TRAP_KIND_PROGRAM_LOGIC)]
    );

    let (out, h) = run_f64(MirUnOp::Sqrt, f64::NAN);
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ),
        "{out:?}"
    );
    assert_eq!(
        h.traps,
        vec![(SQRT_OF_NEGATIVE_FLOAT.to_owned(), TRAP_KIND_PROGRAM_LOGIC)]
    );

    let (out, h) = run_f64(MirUnOp::Log, 0.0);
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ),
        "{out:?}"
    );
    assert_eq!(
        h.traps,
        vec![(
            LOG_REQUIRES_POSITIVE_INPUT.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC
        )]
    );

    let (out, h) = run_f64(MirUnOp::Log, -1.0);
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ),
        "{out:?}"
    );
    assert_eq!(
        h.traps,
        vec![(
            LOG_REQUIRES_POSITIVE_INPUT.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC
        )]
    );

    let (out, h) = run_f64(MirUnOp::Exp, 1000.0);
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ),
        "{out:?}"
    );
    assert_eq!(
        h.traps,
        vec![(EXP_OVERFLOW.to_owned(), TRAP_KIND_PROGRAM_LOGIC)]
    );

    let (out, h) = run_f64(MirUnOp::Log, f64::INFINITY);
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ),
        "{out:?}"
    );
    assert_eq!(
        h.traps,
        vec![(LOG_NON_FINITE_RESULT.to_owned(), TRAP_KIND_PROGRAM_LOGIC)]
    );

    // F32 sqrt
    let (lir_f32, _) = lower_decode_validate(
        unary_math_fn(MirUnOp::Sqrt, f32_ty, f32_ty),
        &types,
        &interner,
    );
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir_f32, &[Scalar::Ptr(0), Scalar::F32(9.0)], &mut host),
        Outcome::Returned(vec![Scalar::F32(3.0)])
    );

    // Direct F64 sqrt(16.0) constant
    let const_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, f64_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign_place(
                MirPlace::local(MirLocalId(0)),
                0,
                f64_ty,
                MirValueKind::Unary {
                    op: MirUnOp::Sqrt,
                    operand: MirOperand::Constant(MirConstant::Float(16.0)),
                },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
        )],
        return_ty: f64_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let (lir_const, _) = lower_decode_validate(const_fn, &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir_const, &[Scalar::Ptr(0)], &mut host),
        Outcome::Returned(vec![Scalar::F64(4.0)])
    );
    let _ = i64_ty;
}

#[test]
fn float_mod_executes_f64_and_f32_via_float_rem() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let f64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Float)));
    let f32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)));

    let make = |ty: MirType| MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, ty), param(1, ty)],
        locals: vec![local(0, ty), local(1, ty), local(2, ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign_place(
                MirPlace::local(MirLocalId(2)),
                0,
                ty,
                MirValueKind::Binary {
                    op: MirBinOp::Mod,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(2))))),
        )],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };

    let (lir64, _) = lower_decode_validate(make(f64_ty), &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(
            &lir64,
            &[Scalar::Ptr(0), Scalar::F64(-7.5), Scalar::F64(2.0)],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::F64(0.5)])
    );
    assert_eq!(
        eval(
            &lir64,
            &[Scalar::Ptr(0), Scalar::F64(7.5), Scalar::F64(-2.0)],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::F64(-0.5)])
    );
    assert_eq!(
        eval(
            &lir64,
            &[Scalar::Ptr(0), Scalar::F64(-7.5), Scalar::F64(-2.0)],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::F64(-1.5)])
    );
    assert_eq!(
        eval(
            &lir64,
            &[Scalar::Ptr(0), Scalar::F64(7.5), Scalar::F64(2.0)],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::F64(1.5)])
    );
    assert_eq!(
        host.rem_calls,
        vec![(-7.5, 2.0), (7.5, -2.0), (-7.5, -2.0), (7.5, 2.0)]
    );
    // Exact zero remainder takes the sign of the divisor (`copysign(0.0, b)`).
    let neg_zero_out = eval(
        &lir64,
        &[Scalar::Ptr(0), Scalar::F64(4.0), Scalar::F64(-2.0)],
        &mut host,
    );
    match neg_zero_out {
        Outcome::Returned(vals) if vals.len() == 1 => {
            let Scalar::F64(v) = vals[0] else {
                panic!("expected f64, got {vals:?}");
            };
            assert!(v == 0.0 && v.is_sign_negative(), "expected -0.0, got {v:?}");
        }
        other => panic!("unexpected outcome: {other:?}"),
    }

    let (lir32, _) = lower_decode_validate(make(f32_ty), &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(
            &lir32,
            &[Scalar::Ptr(0), Scalar::F32(-7.5), Scalar::F32(2.0)],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::F32(0.5)])
    );
}

#[test]
fn unreachable_post_break_block_is_filtered_and_recovery_block_is_kept() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));

    // bb0 returns 7; bb1 is dead (unreachable post-break) with an internal
    // overflow-trapping add whose result would otherwise emit extra blocks.
    let dead_func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, i64_ty), local(1, bool_ty)],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![assign_place(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    i64_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                )],
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
            ),
            block(
                1,
                vec![assign_place(
                    MirPlace::local(MirLocalId(0)),
                    1,
                    i64_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(1)),
                    },
                )],
                MirTerminatorKind::Unreachable,
            ),
        ],
        return_ty: i64_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let (lir, _) = lower_decode_validate(dead_func, &types, &interner);
    assert_eq!(lir.functions[0].blocks.len(), 1);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir, &[Scalar::Ptr(0)], &mut host),
        Outcome::Returned(vec![Scalar::I64(7)])
    );

    // Ensure recovery_block edges are followed by compute_reachable_blocks.
    let recovery_func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, i64_ty)],
        locals: vec![local(0, i64_ty), local(1, i8_ty)],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                source_ty: i64_ty,
                                target_ty: i8_ty,
                                flavor: MirConversionFlavor::Runtime,
                                params: vec![],
                                recovery: None,
                                recovery_block: Some(MirBlockId(1)),
                                struct_defaults: vec![],
                                store: None,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: i8_ty,
                        },
                    },
                    span: span(),
                }],
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
            ),
            block(
                1,
                vec![assign_place(
                    MirPlace::local(MirLocalId(1)),
                    0,
                    i8_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(42))),
                )],
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
            ),
            block(2, vec![], MirTerminatorKind::Unreachable),
        ],
        return_ty: i8_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let reachable = crate::wide_int_ops::compute_reachable_blocks(&recovery_func);
    assert!(reachable.contains(&MirBlockId(0)));
    assert!(reachable.contains(&MirBlockId(1)));
    assert!(!reachable.contains(&MirBlockId(2)));
    let (lir_rec, _) = lower_decode_validate(recovery_func, &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir_rec, &[Scalar::Ptr(0), Scalar::I64(999)], &mut host),
        Outcome::Returned(vec![Scalar::I8(42)])
    );
}

#[test]
fn signed_min_neg_uint_constant_folds_directly() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));

    let make = |ty: MirType, n: u64| MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign_place(
                MirPlace::local(MirLocalId(0)),
                0,
                ty,
                MirValueKind::Unary {
                    op: MirUnOp::Neg,
                    operand: MirOperand::Constant(MirConstant::UInt(n)),
                },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
        )],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };

    let (lir64, _) =
        lower_decode_validate(make(i64_ty, 9_223_372_036_854_775_808), &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir64, &[Scalar::Ptr(0)], &mut host),
        Outcome::Returned(vec![Scalar::I64(i64::MIN)])
    );

    let (lir8, _) = lower_decode_validate(make(i8_ty, 128), &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir8, &[Scalar::Ptr(0)], &mut host),
        Outcome::Returned(vec![Scalar::I8(i8::MIN)])
    );
}

#[test]
fn exact_int_constant_widening_handles_mixed_u8_arithmetic_and_comparisons() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));

    // u8 + 300 into u8 traps at runtime instead of refusing to lower.
    let add_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, u8_ty)],
        locals: vec![local(0, u8_ty), local(1, u8_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign_place(
                MirPlace::local(MirLocalId(1)),
                0,
                u8_ty,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(300)),
                },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
        )],
        return_ty: u8_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let (lir_add, _) = lower_decode_validate(add_fn, &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir_add, &[Scalar::Ptr(0), Scalar::I8(1)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0
        }
    );

    let cmp_fn = |op: MirBinOp, lhs: MirOperand, rhs: MirOperand| MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, u8_ty)],
        locals: vec![local(0, u8_ty), local(1, bool_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign_place(
                MirPlace::local(MirLocalId(1)),
                0,
                bool_ty,
                MirValueKind::Binary { op, lhs, rhs },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
        )],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };

    // u8 == 300 -> false
    let (lir_eq, _) = lower_decode_validate(
        cmp_fn(
            MirBinOp::Eq,
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(300)),
        ),
        &types,
        &interner,
    );
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir_eq, &[Scalar::Ptr(0), Scalar::I8(5)], &mut host),
        Outcome::Returned(vec![Scalar::I8(0)])
    );

    // -1 == u8 -> false
    let (lir_neg_eq, _) = lower_decode_validate(
        cmp_fn(
            MirBinOp::Eq,
            MirOperand::Constant(MirConstant::Int(-1)),
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
        ),
        &types,
        &interner,
    );
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir_neg_eq, &[Scalar::Ptr(0), Scalar::I8(5)], &mut host),
        Outcome::Returned(vec![Scalar::I8(0)])
    );

    // -1 < u8 -> true
    let (lir_neg_lt, _) = lower_decode_validate(
        cmp_fn(
            MirBinOp::Lt,
            MirOperand::Constant(MirConstant::Int(-1)),
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
        ),
        &types,
        &interner,
    );
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir_neg_lt, &[Scalar::Ptr(0), Scalar::I8(0)], &mut host),
        Outcome::Returned(vec![Scalar::I8(1)])
    );
}

#[test]
fn checked_wrapping_product_traps_overflow_but_explicit_u128_succeeds() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
    let wrap_u64 = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U64)));
    let u128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));
    let i128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));

    let wrap_fn = |lhs_ty: MirType, prod_ty: MirType| MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, lhs_ty)],
        locals: vec![local(0, lhs_ty), local(1, wrap_u64)],
        temps: vec![temp(0, prod_ty)],
        blocks: vec![block(
            0,
            vec![
                assign_place(
                    MirPlace::temp(MirTempId(0)),
                    0,
                    prod_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(2)),
                    },
                ),
                assign_place(
                    MirPlace::local(MirLocalId(1)),
                    1,
                    wrap_u64,
                    MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                ),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
        )],
        return_ty: wrap_u64,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };

    // u64::MAX * 2 feeding wrapping u64 store traps NUMERUS_OVERFLOW.
    let (lir_trap, _) = lower_decode_validate(wrap_fn(u64_ty, u128_ty), &types, &interner);
    let mut host = WideOpsHost::default();
    let out = eval(
        &lir_trap,
        &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())],
        &mut host,
    );
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                ..
            }
        ),
        "{out:?}"
    );
    assert_eq!(
        host.traps,
        vec![(NUMERUS_OVERFLOW.to_owned(), TRAP_KIND_PROGRAM_LOGIC)]
    );

    // i64::MAX * 2 = u64::MAX - 1 lies in [i64::MIN, u64::MAX] and succeeds.
    let (lir_ok, _) = lower_decode_validate(wrap_fn(i64_ty, i128_ty), &types, &interner);
    let mut host = WideOpsHost::default();
    let out = eval(&lir_ok, &[Scalar::Ptr(0), Scalar::I64(i64::MAX)], &mut host);
    assert_eq!(
        out,
        Outcome::Returned(vec![Scalar::I64((u64::MAX - 1).cast_signed())])
    );

    // Explicit `let u128 wide = u64::MAX * 2` is NOT in wrapping_temps and succeeds.
    let wide_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, u64_ty)],
        locals: vec![local(0, u64_ty), local(1, u128_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign_place(
                MirPlace::local(MirLocalId(1)),
                0,
                u128_ty,
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(2)),
                },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
        )],
        return_ty: u128_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let (lir_wide, _) = lower_decode_validate(wide_fn, &types, &interner);
    let mut host = WideOpsHost::default();
    let expected = i128::from(u64::MAX) * 2;
    assert_eq!(
        eval(
            &lir_wide,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::I128(expected)])
    );
}

#[test]
fn wide_exact_int_promotion_and_mixed_sign_widening_preserve_exact_results() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));

    // step_tmp: Primitive::Int = stride (u64)
    // step_local: Primitive::Int = step_tmp  (transitive promotion)
    // brink: Primitive::Int = i64::MAX - step_local  (== i64::MIN when stride == u64::MAX)
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, u64_ty)],
        locals: vec![local(0, u64_ty), local(1, i64_ty), local(2, i64_ty)],
        temps: vec![temp(0, i64_ty)],
        blocks: vec![block(
            0,
            vec![
                assign_place(
                    MirPlace::temp(MirTempId(0)),
                    0,
                    i64_ty,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                ),
                assign_place(
                    MirPlace::local(MirLocalId(1)),
                    1,
                    i64_ty,
                    MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                ),
                assign_place(
                    MirPlace::local(MirLocalId(2)),
                    2,
                    i64_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Sub,
                        lhs: MirOperand::Constant(MirConstant::Int(i64::MAX)),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    },
                ),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(2))))),
        )],
        return_ty: i64_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let (lir, _) = lower_decode_validate(func, &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(
            &lir,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::I64(i64::MIN)])
    );

    // Direct mixed-sign `i64::MAX - u64_param` widens to I128 signed -> i64::MIN.
    let mixed_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, u64_ty)],
        locals: vec![local(0, u64_ty), local(1, i64_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign_place(
                MirPlace::local(MirLocalId(1)),
                0,
                i64_ty,
                MirValueKind::Binary {
                    op: MirBinOp::Sub,
                    lhs: MirOperand::Constant(MirConstant::Int(i64::MAX)),
                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
        )],
        return_ty: i64_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let (lir_mixed, _) = lower_decode_validate(mixed_fn, &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(
            &lir_mixed,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::I64(i64::MIN)])
    );
}

#[test]
fn list_u64_sum_uses_array_sum_wide_for_promoted_int_and_array_sum_u64_for_u64() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let wrap_u64_ty = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U64)));
    let list_wrap_u64_ty = MirType::semantic(types.intern(Type::Array(wrap_u64_ty.semantic_id())));
    let list_u64_ty = MirType::semantic(types.intern(Type::Array(u64_ty.semantic_id())));
    let i128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));

    let sum_fn = |list_ty: MirType, dst_ty: MirType| MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, list_ty)],
        locals: vec![local(0, list_ty), local(1, dst_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: dst_ty,
                    },
                },
                span: span(),
            }],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
        )],
        return_ty: dst_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };

    // Wide `i128` destination uses `array_sum_wide(handle, 1)` + `wide_hi` and preserves `u64::MAX + 1`.
    let (lir_wide, _) = lower_decode_validate(sum_fn(list_wrap_u64_ty, i128_ty), &types, &interner);
    let mut host = WideOpsHost {
        arrays: vec![vec![u64::MAX, 1]],
        ..Default::default()
    };
    assert_eq!(
        eval(&lir_wide, &[Scalar::Ptr(0), Scalar::Ptr(1)], &mut host),
        Outcome::Returned(vec![Scalar::I128(i128::from(u64::MAX) + 1)])
    );
    assert_eq!(host.sum_wide_modes, vec![1]);

    // `analyze_wide_exact_slots` promotes a `Primitive::Int` destination assigned from `list<u64>.sum()`.
    let sum_to_int = sum_fn(list_u64_ty, i64_ty);
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let promoted = crate::wide_int_ops::analyze_wide_exact_slots(
        &sum_to_int,
        &ctx,
        &crate::closures::SpecialSlots::default(),
        &std::collections::HashSet::new(),
    );
    assert!(promoted.contains(&crate::closures::SlotKey::Local(MirLocalId(1))));

    // `u64` destination uses `array_sum_u64(handle)`.
    let (lir_u64, _) = lower_decode_validate(sum_fn(list_u64_ty, u64_ty), &types, &interner);
    let mut host = WideOpsHost {
        arrays: vec![vec![i64::MAX as u64, 10]],
        ..Default::default()
    };
    let expected = ((i64::MAX as u64) + 10).cast_signed();
    assert_eq!(
        eval(&lir_u64, &[Scalar::Ptr(0), Scalar::Ptr(1)], &mut host),
        Outcome::Returned(vec![Scalar::I64(expected)])
    );
    assert_eq!(host.sum_u64_calls, 1);
}

#[test]
fn wide_exact_arithmetic_propagation_avoids_premature_i64_trap() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
    let i128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));
    let u64_max_i128 = i128::from(u64::MAX);

    // 1. `let int x <- u64_param; let int y <- x + 0;` returned via `i128`.
    let chained_fn = |ret_ty: MirType| {
        let mut locals = vec![local(0, u64_ty), local(1, i64_ty), local(2, i64_ty)];
        let mut stmts = vec![
            assign_place(
                MirPlace::local(MirLocalId(1)),
                0,
                i64_ty,
                MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
            ),
            assign_place(
                MirPlace::local(MirLocalId(2)),
                1,
                i64_ty,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    rhs: MirOperand::Constant(MirConstant::Int(0)),
                },
            ),
        ];
        let ret_local = if ret_ty == i128_ty {
            locals.push(local(3, i128_ty));
            stmts.push(assign_place(
                MirPlace::local(MirLocalId(3)),
                2,
                i128_ty,
                MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            ));
            MirLocalId(3)
        } else {
            MirLocalId(2)
        };
        MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, u64_ty)],
            locals,
            temps: vec![],
            blocks: vec![block(
                0,
                stmts,
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(ret_local)))),
            )],
            return_ty: ret_ty,
            error_ty: None,
            is_async: false,
            is_arena: false,
            shader_stage: None,
            is_generator: false,
            span: span(),
        }
    };

    let (lir_wide, _) = lower_decode_validate(chained_fn(i128_ty), &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(
            &lir_wide,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::I128(u64_max_i128)])
    );

    // Narrowing `y` back into an `i64` return still traps `StoreOverflow`.
    let (lir_narrow, _) = lower_decode_validate(chained_fn(i64_ty), &types, &interner);
    let mut host = WideOpsHost::default();
    let out = eval(
        &lir_narrow,
        &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())],
        &mut host,
    );
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                ..
            }
        ),
        "{out:?}"
    );

    // 2. `let int z <- u64_param + 0;` returned via `i128` without trapping.
    let direct_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, u64_ty)],
        locals: vec![local(0, u64_ty), local(1, i64_ty), local(2, i128_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![
                assign_place(
                    MirPlace::local(MirLocalId(1)),
                    0,
                    i64_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(0)),
                    },
                ),
                assign_place(
                    MirPlace::local(MirLocalId(2)),
                    1,
                    i128_ty,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                ),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(2))))),
        )],
        return_ty: i128_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let (lir_direct, _) = lower_decode_validate(direct_fn, &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(
            &lir_direct,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::I128(u64_max_i128)])
    );
}

#[test]
fn wide_constant_shl_and_ranged_u64_sum_temp_promote_to_i128() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
    let i128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let ranged_u64_ty = MirType::semantic(types.intern(Type::RangedInt {
        policy: radix_types::IntPolicy::Trapping,
        width: NumericWidth::U64,
        lo: 1,
        hi: i128::from(u64::MAX),
    }));
    let list_ranged_u64 = MirType::semantic(types.intern(Type::Array(ranged_u64_ty.semantic_id())));

    // 1. Constant `1 << 63` in `Primitive::Int` promotes to `Ty::I128` -> `9223372036854775808`.
    let shl_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, i64_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign_place(
                MirPlace::local(MirLocalId(0)),
                0,
                i64_ty,
                MirValueKind::Binary {
                    op: MirBinOp::Shl,
                    lhs: MirOperand::Constant(MirConstant::Int(1)),
                    rhs: MirOperand::Constant(MirConstant::Int(63)),
                },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
        )],
        return_ty: i128_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let (lir_shl, _) = lower_decode_validate(shl_fn, &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir_shl, &[Scalar::Ptr(0)], &mut host),
        Outcome::Returned(vec![Scalar::I128(1i128 << 63)])
    );

    // 2. `list<trapping<u64, 1..=u64::MAX>>.sum()` into a `u64` temp promotes to `Ty::I128`
    // and routes through `array_sum_wide` instead of trapping in `array_sum_u64`.
    let sum_temp_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, list_ranged_u64)],
        locals: vec![local(0, list_ranged_u64)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: u64_ty,
            span: span(),
        }],
        blocks: vec![block(
            0,
            vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: u64_ty,
                    },
                },
                span: span(),
            }],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        return_ty: i128_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let (lir_sum, _) = lower_decode_validate(sum_temp_fn, &types, &interner);
    let mut host = WideOpsHost {
        arrays: vec![vec![u64::MAX, u64::MAX]],
        ..Default::default()
    };
    assert_eq!(
        eval(&lir_sum, &[Scalar::Ptr(0), Scalar::Ptr(1)], &mut host),
        Outcome::Returned(vec![Scalar::I128(i128::from(u64::MAX) * 2)])
    );
    assert_eq!(host.sum_wide_modes, vec![1]);
}

#[test]
fn widest_int_op_info_preserves_operand_width_and_signedness() {
    use crate::wide_int_ops::widest_int_op_info;

    let u5 = scalar(Ty::I8, ScalarPolicy::TrappingUnsigned, 5);
    let u8_i = scalar(Ty::I8, ScalarPolicy::TrappingUnsigned, 8);
    let i8_i = scalar(Ty::I8, ScalarPolicy::TrappingSigned, 8);
    let u56 = scalar(Ty::I64, ScalarPolicy::TrappingUnsigned, 56);
    let u64_i = scalar(Ty::I64, ScalarPolicy::TrappingUnsigned, 64);
    let i64_i = scalar(Ty::I64, ScalarPolicy::TrappingSigned, 64);
    let u128_i = scalar(Ty::I128, ScalarPolicy::TrappingUnsigned, 128);
    let i128_i = scalar(Ty::I128, ScalarPolicy::TrappingSigned, 128);

    // Sub-carrier dst narrower than operand in the same physical carrier must not truncate lhs/rhs.
    assert_eq!(widest_int_op_info(u64_i, u64_i, u56), u64_i);
    assert_eq!(widest_int_op_info(u64_i, u56, u56), u64_i);

    // Same-signedness sub-carrier ops whose operands fit in dst keep dst.
    assert_eq!(widest_int_op_info(u5, u5, u5), u5);

    // Signed operands widened into unsigned destinations keep signed arithmetic policy.
    assert_eq!(widest_int_op_info(i8_i, u8_i, u128_i), i128_i);
    assert_eq!(widest_int_op_info(i8_i, i8_i, u64_i), i64_i);
    assert_eq!(widest_int_op_info(i8_i, u8_i, u64_i), i64_i);

    // Unsigned operands widened strictly into signed destinations stay signed so sub/neg don't trap.
    assert_eq!(widest_int_op_info(u8_i, u8_i, i64_i), i64_i);
    // Same-width u128 operands targeting i128 must keep unsigned policy so u128::MAX isn't read as -1.
    assert_eq!(widest_int_op_info(u128_i, u128_i, i128_i), u128_i);
}

#[test]
fn subcarrier_div_and_signed_to_unsigned_ops_execute_correctly() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let u56_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(56),
    )));
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let u128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));

    let make_const_rhs =
        |lhs_ty: MirType, dst_ty: MirType, op: MirBinOp, rhs: MirConstant| MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, lhs_ty)],
            locals: vec![local(0, lhs_ty), local(1, dst_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![assign_place(
                    MirPlace::local(MirLocalId(1)),
                    0,
                    dst_ty,
                    MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(rhs),
                    },
                )],
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
            )],
            return_ty: dst_ty,
            error_ty: None,
            is_async: false,
            is_arena: false,
            shader_stage: None,
            is_generator: false,
            span: span(),
        };

    // u64::MAX / 256 -> u56 yields (1 << 56) - 1, not truncated (1 << 48) - 1.
    let (lir_div, _) = lower_decode_validate(
        make_const_rhs(u64_ty, u56_ty, MirBinOp::Div, MirConstant::UInt(256)),
        &types,
        &interner,
    );
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(
            &lir_div,
            &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::I64((1i64 << 56) - 1)])
    );

    // (-3i8) % 10 -> u128 yields 7 (floor rem), not 3 (unsigned rem of sign-extended -3).
    let (lir_mod_u128, _) = lower_decode_validate(
        make_const_rhs(i8_ty, u128_ty, MirBinOp::Mod, MirConstant::UInt(10)),
        &types,
        &interner,
    );
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir_mod_u128, &[Scalar::Ptr(0), Scalar::I8(-3)], &mut host),
        Outcome::Returned(vec![Scalar::I128(7)])
    );

    // (-3i8) % 10 -> u64 yields 7 as well.
    let (lir_mod_u64, _) = lower_decode_validate(
        make_const_rhs(i8_ty, u64_ty, MirBinOp::Mod, MirConstant::UInt(10)),
        &types,
        &interner,
    );
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(&lir_mod_u64, &[Scalar::Ptr(0), Scalar::I8(-3)], &mut host),
        Outcome::Returned(vec![Scalar::I64(7)])
    );

    // i8 + i8 -> u64 executes signed addition first: (-5) + 10 == 5, (-5) + 2 traps StoreOverflow.
    let add_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, i8_ty), param(1, i8_ty)],
        locals: vec![local(0, i8_ty), local(1, i8_ty), local(2, u64_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![assign_place(
                MirPlace::local(MirLocalId(2)),
                0,
                u64_ty,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(2))))),
        )],
        return_ty: u64_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let (lir_add, _) = lower_decode_validate(add_fn, &types, &interner);
    let mut host = WideOpsHost::default();
    assert_eq!(
        eval(
            &lir_add,
            &[Scalar::Ptr(0), Scalar::I8(-5), Scalar::I8(10)],
            &mut host
        ),
        Outcome::Returned(vec![Scalar::I64(5)])
    );
    let mut host = WideOpsHost::default();
    assert!(
        matches!(
            eval(
                &lir_add,
                &[Scalar::Ptr(0), Scalar::I8(-5), Scalar::I8(2)],
                &mut host
            ),
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                ..
            }
        ),
        "(-5i8) + 2i8 -> u64 must trap StoreOverflow"
    );
}
