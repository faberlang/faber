//! Lowering and oracle-parity tests for constant shift-count fast paths and
//! negative/oversized shift edge cases.

use crate::{LowerConfig, lower_program_with_config};
use radix_abi::{SYMBOL_TRAP, TRAP_KIND_PROGRAM_LOGIC};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{BitOp, FuncId, Import, Op, Term, TrapKind, validate};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, ValidatedMir,
};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeTable};

#[derive(Default)]
struct TrapRecorderHost {
    traps: Vec<(String, i32)>,
}

impl RuntimeHost for TrapRecorderHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        if import.name == SYMBOL_TRAP {
            let (ptr, kind) = match args {
                [Scalar::Ptr(_), Scalar::Ptr(p), Scalar::I32(k)]
                | [Scalar::Ptr(p), Scalar::I32(k)] => (*p, *k),
                _ => return Err(TrapKind::ProgramLogic),
            };
            let len_bytes = mem.read(ptr, 8).map_err(|_| TrapKind::ProgramLogic)?;
            let len = i64::from_le_bytes(len_bytes.try_into().map_err(|_| TrapKind::ProgramLogic)?);
            let raw = mem
                .read(ptr + 8, usize::try_from(len).unwrap_or(0))
                .map_err(|_| TrapKind::ProgramLogic)?;
            let msg = std::str::from_utf8(raw).unwrap_or("").to_owned();
            self.traps.push((msg, kind));
            return Ok(None);
        }
        Err(TrapKind::ProgramLogic)
    }
}

fn make_param_shift_lir(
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
                ty: MirType::semantic(types.primitive(Primitive::Int)),
                mode: MirParamMode::Owned,
                span,
            });
            locals.push(MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: MirType::semantic(types.primitive(Primitive::Int)),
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

#[derive(Debug, Default, PartialEq, Eq)]
struct ShiftOpCounts {
    shl: usize,
    lshr: usize,
    ashr: usize,
    cmp: usize,
    select: usize,
    traps: usize,
    trap_imports: usize,
}

fn count_shift_ops(lir: &radix_lir::Program) -> ShiftOpCounts {
    let mut counts = ShiftOpCounts::default();
    for f in &lir.functions {
        for b in &f.blocks {
            if matches!(b.term, Term::Trap { .. }) {
                counts.traps += 1;
            }
            for inst in &b.insts {
                match &inst.op {
                    Op::Bit { op: BitOp::Shl, .. } => counts.shl += 1,
                    Op::Bit {
                        op: BitOp::LShr, ..
                    } => counts.lshr += 1,
                    Op::Bit {
                        op: BitOp::AShr, ..
                    } => counts.ashr += 1,
                    Op::Cmp { .. } => counts.cmp += 1,
                    Op::Select { .. } => counts.select += 1,
                    Op::CallImport { .. } => counts.trap_imports += 1,
                    _ => {}
                }
            }
        }
    }
    counts
}

fn run_lir_with_host(lir: &radix_lir::Program, args: &[Scalar]) -> (Outcome, Vec<(String, i32)>) {
    let checked = validate(lir).unwrap_or_else(|e| panic!("LIR validation failed: {e:?}"));
    let mut full_args = Vec::with_capacity(args.len() + 1);
    full_args.push(Scalar::Ptr(0));
    full_args.extend_from_slice(args);
    let mut host = TrapRecorderHost::default();
    let outcome = run(&checked, FuncId(0), &full_args, &mut host)
        .unwrap_or_else(|e| panic!("oracle run failed: {e:?}"));
    (outcome, host.traps)
}

#[test]
fn const_in_range_shr_emits_single_bit_op_without_guards() {
    // u32 >> 3
    let mut types = TypeTable::new();
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let lir = make_param_shift_lir(
        types,
        u32_ty,
        u32_ty,
        MirBinOp::Shr,
        MirOperand::Constant(MirConstant::Int(3)),
    );
    assert_eq!(
        count_shift_ops(&lir),
        ShiftOpCounts {
            lshr: 1,
            ..ShiftOpCounts::default()
        }
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I32(0x8000_0008_u32.cast_signed())]).0,
        Outcome::Returned(vec![Scalar::I32(0x1000_0001)])
    );

    // w32 (ModularWord U32) >> 3
    let mut types = TypeTable::new();
    let w32_ty = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U32)));
    let lir = make_param_shift_lir(
        types,
        w32_ty,
        w32_ty,
        MirBinOp::Shr,
        MirOperand::Constant(MirConstant::Int(3)),
    );
    assert_eq!(
        count_shift_ops(&lir),
        ShiftOpCounts {
            lshr: 1,
            ..ShiftOpCounts::default()
        }
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I32(0xFFFF_FFF0_u32.cast_signed())]).0,
        Outcome::Returned(vec![Scalar::I32(0x1FFF_FFFE)])
    );

    // i64 >> 3
    let types = TypeTable::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let lir = make_param_shift_lir(
        types,
        i64_ty,
        i64_ty,
        MirBinOp::Shr,
        MirOperand::Constant(MirConstant::Int(3)),
    );
    assert_eq!(
        count_shift_ops(&lir),
        ShiftOpCounts {
            ashr: 1,
            ..ShiftOpCounts::default()
        }
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I64(-16)]).0,
        Outcome::Returned(vec![Scalar::I64(-2)])
    );
}

#[test]
fn const_in_range_wrapping_and_bits_shl_emit_single_bit_op_without_guards() {
    // w32 << 8
    let mut types = TypeTable::new();
    let w32_ty = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U32)));
    let lir = make_param_shift_lir(
        types,
        w32_ty,
        w32_ty,
        MirBinOp::Shl,
        MirOperand::Constant(MirConstant::Int(8)),
    );
    assert_eq!(
        count_shift_ops(&lir),
        ShiftOpCounts {
            shl: 1,
            ..ShiftOpCounts::default()
        }
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I32(0x1234_5678)]).0,
        Outcome::Returned(vec![Scalar::I32(0x3456_7800)])
    );

    // b32 << 8
    let mut types = TypeTable::new();
    let b32_ty = MirType::semantic(types.intern(Type::Bits(BitsWidth::B32)));
    let lir = make_param_shift_lir(
        types,
        b32_ty,
        b32_ty,
        MirBinOp::Shl,
        MirOperand::Constant(MirConstant::Int(8)),
    );
    assert_eq!(
        count_shift_ops(&lir),
        ShiftOpCounts {
            shl: 1,
            ..ShiftOpCounts::default()
        }
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I32(0x0000_00AB)]).0,
        Outcome::Returned(vec![Scalar::I32(0x0000_AB00)])
    );
}

#[test]
fn const_zero_shift_elides_bit_op_and_guards() {
    // u32 >> 0
    let mut types = TypeTable::new();
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let lir = make_param_shift_lir(
        types,
        u32_ty,
        u32_ty,
        MirBinOp::Shr,
        MirOperand::Constant(MirConstant::Int(0)),
    );
    assert_eq!(count_shift_ops(&lir), ShiftOpCounts::default());
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I32(42)]).0,
        Outcome::Returned(vec![Scalar::I32(42)])
    );

    // i64 << 0 (trapping)
    let types = TypeTable::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let lir = make_param_shift_lir(
        types,
        i64_ty,
        i64_ty,
        MirBinOp::Shl,
        MirOperand::Constant(MirConstant::Int(0)),
    );
    assert_eq!(count_shift_ops(&lir), ShiftOpCounts::default());
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I64(-99)]).0,
        Outcome::Returned(vec![Scalar::I64(-99)])
    );

    // Narrow trapping signed[7] << 0 still traps on out-of-range lhs.
    let mut types = TypeTable::new();
    let i8_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I8));
    let s7_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(7)));
    let lir = make_param_shift_lir(
        types,
        i8_ty,
        s7_ty,
        MirBinOp::Shl,
        MirOperand::Constant(MirConstant::Int(0)),
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I8(100)]).0,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I8(60)]).0,
        Outcome::Returned(vec![Scalar::I8(60)])
    );
}

#[test]
fn const_in_range_trapping_shl_elides_negative_trap_but_traps_overflow() {
    let types = TypeTable::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let lir = make_param_shift_lir(
        types,
        i64_ty,
        i64_ty,
        MirBinOp::Shl,
        MirOperand::Constant(MirConstant::Int(3)),
    );
    // Only the roundtrip overflow check (shl + ashr + cmp + StoreOverflow trap).
    // No negative-shift trap import, no select, no within/oversized cmp.
    assert_eq!(
        count_shift_ops(&lir),
        ShiftOpCounts {
            shl: 1,
            ashr: 1,
            cmp: 1,
            select: 0,
            traps: 1,
            trap_imports: 0,
            ..ShiftOpCounts::default()
        }
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I64(5)]).0,
        Outcome::Returned(vec![Scalar::I64(40)])
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I64(i64::MAX)]).0,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
}

#[test]
fn const_in_range_saturating_shl_clamps_without_within_guard() {
    let mut types = TypeTable::new();
    let sat_i32_ty = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::I32)));
    let lir = make_param_shift_lir(
        types,
        sat_i32_ty,
        sat_i32_ty,
        MirBinOp::Shl,
        MirOperand::Constant(MirConstant::Int(4)),
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I32(0x1000_0000)]).0,
        Outcome::Returned(vec![Scalar::I32(i32::MAX)])
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I32(-0x1000_0000)]).0,
        Outcome::Returned(vec![Scalar::I32(i32::MIN)])
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I32(3)]).0,
        Outcome::Returned(vec![Scalar::I32(48)])
    );
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I32(0)]).0,
        Outcome::Returned(vec![Scalar::I32(0)])
    );
    assert_eq!(count_shift_ops(&lir).traps, 0);
}

#[test]
fn const_negative_shift_preserves_trap_and_wrapping_semantics() {
    // Non-wrapping i64 >> -1 traps with NEGATIVE_SHIFT_COUNT.
    let types = TypeTable::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let lir = make_param_shift_lir(
        types,
        i64_ty,
        i64_ty,
        MirBinOp::Shr,
        MirOperand::Constant(MirConstant::Int(-1)),
    );
    let (outcome, traps) = run_lir_with_host(&lir, &[Scalar::I64(123)]);
    assert_eq!(
        outcome,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0,
        }
    );
    assert_eq!(
        traps,
        vec![(
            trap_text::NEGATIVE_SHIFT_COUNT.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC
        )]
    );

    // Wrapping w32 >> -1 yields 0 with no trap/cmp/select.
    let mut types = TypeTable::new();
    let w32_ty = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U32)));
    let lir = make_param_shift_lir(
        types,
        w32_ty,
        w32_ty,
        MirBinOp::Shr,
        MirOperand::Constant(MirConstant::Int(-1)),
    );
    assert_eq!(count_shift_ops(&lir), ShiftOpCounts::default());
    assert_eq!(
        run_lir_with_host(&lir, &[Scalar::I32(0xFFFF_FFFF_u32.cast_signed())]).0,
        Outcome::Returned(vec![Scalar::I32(0)])
    );
}

#[test]
fn const_oversized_shifts_match_exact_oracle_parity() {
    // u32 >> 32 -> 0 (no bit op, no cmp, no select, no trap)
    let mut types = TypeTable::new();
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let lir_const = make_param_shift_lir(
        types.clone(),
        u32_ty,
        u32_ty,
        MirBinOp::Shr,
        MirOperand::Constant(MirConstant::Int(32)),
    );
    let lir_dyn = make_param_shift_lir(
        types,
        u32_ty,
        u32_ty,
        MirBinOp::Shr,
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    );
    assert_eq!(count_shift_ops(&lir_const), ShiftOpCounts::default());
    for v in [0_i32, 1, -1, i32::MAX, i32::MIN] {
        assert_eq!(
            run_lir_with_host(&lir_const, &[Scalar::I32(v)]).0,
            run_lir_with_host(&lir_dyn, &[Scalar::I32(v), Scalar::I64(32)]).0
        );
    }

    // i32 >> 32 -> sign floor via ashr 31
    let mut types = TypeTable::new();
    let i32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let lir_const = make_param_shift_lir(
        types.clone(),
        i32_ty,
        i32_ty,
        MirBinOp::Shr,
        MirOperand::Constant(MirConstant::Int(32)),
    );
    let lir_dyn = make_param_shift_lir(
        types,
        i32_ty,
        i32_ty,
        MirBinOp::Shr,
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    );
    assert_eq!(
        count_shift_ops(&lir_const),
        ShiftOpCounts {
            ashr: 1,
            ..ShiftOpCounts::default()
        }
    );
    for v in [0_i32, 1, 42, -1, -42, i32::MAX, i32::MIN] {
        assert_eq!(
            run_lir_with_host(&lir_const, &[Scalar::I32(v)]).0,
            run_lir_with_host(&lir_dyn, &[Scalar::I32(v), Scalar::I64(32)]).0
        );
    }

    // w32 << 32 -> 0
    let mut types = TypeTable::new();
    let w32_ty = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U32)));
    let lir_const = make_param_shift_lir(
        types.clone(),
        w32_ty,
        w32_ty,
        MirBinOp::Shl,
        MirOperand::Constant(MirConstant::Int(32)),
    );
    let lir_dyn = make_param_shift_lir(
        types,
        w32_ty,
        w32_ty,
        MirBinOp::Shl,
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    );
    assert_eq!(count_shift_ops(&lir_const), ShiftOpCounts::default());
    for v in [0_i32, 1, -1, i32::MAX, i32::MIN] {
        assert_eq!(
            run_lir_with_host(&lir_const, &[Scalar::I32(v)]).0,
            run_lir_with_host(&lir_dyn, &[Scalar::I32(v), Scalar::I64(32)]).0
        );
    }

    // i64 << 64 (trapping) -> 0 if lhs == 0 else StoreOverflow (no shift op)
    let types = TypeTable::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let lir_const = make_param_shift_lir(
        types.clone(),
        i64_ty,
        i64_ty,
        MirBinOp::Shl,
        MirOperand::Constant(MirConstant::Int(64)),
    );
    let lir_dyn = make_param_shift_lir(
        types,
        i64_ty,
        i64_ty,
        MirBinOp::Shl,
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    );
    assert_eq!(
        count_shift_ops(&lir_const),
        ShiftOpCounts {
            cmp: 1,
            traps: 1,
            ..ShiftOpCounts::default()
        }
    );
    for v in [0_i64, 1, -1, i64::MAX, i64::MIN] {
        assert_eq!(
            run_lir_with_host(&lir_const, &[Scalar::I64(v)]).0,
            run_lir_with_host(&lir_dyn, &[Scalar::I64(v), Scalar::I64(64)]).0
        );
    }

    // Oversized saturating i32 << 32 matches dynamic path for all signs.
    let mut types = TypeTable::new();
    let sat_i32_ty = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::I32)));
    let lir_const = make_param_shift_lir(
        types.clone(),
        sat_i32_ty,
        sat_i32_ty,
        MirBinOp::Shl,
        MirOperand::Constant(MirConstant::Int(32)),
    );
    let lir_dyn = make_param_shift_lir(
        types,
        sat_i32_ty,
        sat_i32_ty,
        MirBinOp::Shl,
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    );
    assert_eq!(count_shift_ops(&lir_const).shl, 0);
    assert_eq!(count_shift_ops(&lir_const).traps, 0);
    for v in [0_i32, 1, -1, i32::MAX, i32::MIN] {
        assert_eq!(
            run_lir_with_host(&lir_const, &[Scalar::I32(v)]).0,
            run_lir_with_host(&lir_dyn, &[Scalar::I32(v), Scalar::I64(32)]).0
        );
    }
}
