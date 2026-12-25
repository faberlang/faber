//! Unit tests for proven integer interval propagation and elision in `radix-lir-lower`.

use crate::{LowerConfig, lower_program_with_config};
use radix_lexer::Span;
use radix_lir::{BitOp, Constant, ConvertOp, IntBinOp, Op, Program, Term, TrapKind, Ty};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirFunctionIntRanges, MirIntRange, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

fn i8_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I8))
}

fn i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64))
}

fn i128_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)))
}

fn s13_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(13)))
}

fn u13_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(13)))
}

fn u24_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(24)))
}

fn wrap_i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(radix_types::Type::ModularWord(NumericWidth::I64)))
}

fn lower_with_ranges(
    types: TypeTable,
    func: MirFunction,
    ranges: Option<MirFunctionIntRanges>,
) -> Program {
    let fn_id = func.id;
    let program = MirProgram {
        functions: vec![func],
    };
    let mut ctx = MirValidationContext::new(&types);
    if let Some(r) = ranges {
        ctx.proven_int_ranges.insert(fn_id, r);
    }
    let validated = ValidatedMir::new(program, ctx).expect("MIR should validate");
    lower_program_with_config(&validated, LowerConfig::default()).expect("LIR lowering should work")
}

fn has_op(program: &Program, pred: impl Fn(&Op) -> bool) -> bool {
    program
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.insts)
        .any(|i| pred(&i.op))
}

fn has_trap(program: &Program, kind: TrapKind) -> bool {
    program
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .any(|b| matches!(b.term, Term::Trap { kind: k, .. } if k == kind))
}

#[test]
fn chained_widened_add_uses_plain_int_bin_with_proven_ranges() {
    let mut types = TypeTable::new();
    let i128_m = i128_ty(&mut types);
    let span = Span::default();

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: i128_m,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: i128_m,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i128_m,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i128_m,
                mutable: false,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: i128_m,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: i128_m,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: i128_m,
                span,
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                // t0 = a, t1 = b (standing in for proven (a * 3) and (b * 5) temps)
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(0),
                            ))),
                            ty: i128_m,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(1),
                            ))),
                            ty: i128_m,
                            span,
                        },
                    },
                    span,
                },
                // t2 = t0 + t1
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(2)),
                        value: MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Temp(MirTempId(0)),
                                rhs: MirOperand::Temp(MirTempId(1)),
                            },
                            ty: i128_m,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
                span,
            },
            span,
        }],
        return_ty: i128_m,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // Without proven ranges: fail-closed -> must emit Op::IntBinOvf.
    let unchecked = lower_with_ranges(types.clone(), func.clone(), None);
    assert!(has_op(&unchecked, |op| matches!(op, Op::IntBinOvf { .. })));

    // With proven ranges for (a * 3) and (b * 5) from i64 inputs: plain Op::IntBin Add.
    let mut ranges = MirFunctionIntRanges::default();
    let i64_min = i128::from(i64::MIN);
    let i64_max = i128::from(i64::MAX);
    ranges.temps.insert(
        MirTempId(0),
        MirIntRange {
            min: i64_min * 3,
            max: i64_max * 3,
        },
    );
    ranges.temps.insert(
        MirTempId(1),
        MirIntRange {
            min: i64_min * 5,
            max: i64_max * 5,
        },
    );
    let proven = lower_with_ranges(types, func, Some(ranges));
    assert!(!has_op(&proven, |op| matches!(op, Op::IntBinOvf { .. })));
    assert!(has_op(&proven, |op| matches!(
        op,
        Op::IntBin {
            op: IntBinOp::Add,
            ..
        }
    )));
}

#[test]
fn guarded_modular_div_elides_div_zero_and_min_neg_one_checks() {
    let mut types = TypeTable::new();
    let w64 = wrap_i64_ty(&mut types);
    let span = Span::default();

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: w64,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: w64,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: w64,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: w64,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: w64,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Div,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        },
                        ty: w64,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: w64,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let unguarded = lower_with_ranges(types.clone(), func.clone(), None);
    assert!(has_trap(&unguarded, TrapKind::DivisionByZero));
    assert!(has_op(&unguarded, |op| matches!(op, Op::Cmp { .. })));

    let mut ranges = MirFunctionIntRanges::default();
    ranges
        .locals
        .insert(MirLocalId(1), MirIntRange { min: 2, max: 100 });
    let guarded = lower_with_ranges(types, func, Some(ranges));
    assert!(!has_trap(&guarded, TrapKind::DivisionByZero));
    assert!(!has_op(&guarded, |op| matches!(op, Op::Cmp { .. })));
    assert!(has_op(&guarded, |op| matches!(
        op,
        Op::IntBin {
            op: IntBinOp::SDivFloor,
            ..
        }
    )));
}

#[test]
fn guarded_shift_elides_negative_trap_and_oversized_select() {
    let mut types = TypeTable::new();
    let i64_m = i64_ty(&mut types);
    let span = Span::default();

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: i64_m,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: i64_m,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i64_m,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64_m,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: i64_m,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Shr,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        },
                        ty: i64_m,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: i64_m,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let unguarded = lower_with_ranges(types.clone(), func.clone(), None);
    assert!(has_trap(&unguarded, TrapKind::ProgramLogic));
    assert!(has_op(&unguarded, |op| matches!(op, Op::Select { .. })));

    let mut ranges = MirFunctionIntRanges::default();
    ranges
        .locals
        .insert(MirLocalId(1), MirIntRange { min: 0, max: 63 });
    let guarded = lower_with_ranges(types, func, Some(ranges));
    assert!(!has_trap(&guarded, TrapKind::ProgramLogic));
    assert!(!has_op(&guarded, |op| matches!(op, Op::Select { .. })));
    assert!(!has_op(&guarded, |op| matches!(op, Op::Cmp { .. })));
}

#[test]
fn narrowing_conversion_elides_range_trap_when_proven_in_range() {
    let mut types = TypeTable::new();
    let i64_m = i64_ty(&mut types);
    let i8_m = i8_ty(&mut types);
    let span = Span::default();

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: i64_m,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: i64_m,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: i8_m,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            store: None,
                            flavor: MirConversionFlavor::Runtime,
                            source_ty: i64_m,
                            target_ty: i8_m,
                            params: Vec::new(),
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: Vec::new(),
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: i8_m,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: i8_m,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let unchecked = lower_with_ranges(types.clone(), func.clone(), None);
    assert!(has_trap(&unchecked, TrapKind::ConversionFailed));

    // Range strictly inside i8 [-128, 127]: trap elided, bare Trunc kept.
    let mut fits = MirFunctionIntRanges::default();
    fits.locals
        .insert(MirLocalId(0), MirIntRange { min: -10, max: 120 });
    let checked_fit = lower_with_ranges(types.clone(), func.clone(), Some(fits));
    assert!(!has_trap(&checked_fit, TrapKind::ConversionFailed));
    assert!(has_op(&checked_fit, |op| matches!(
        op,
        Op::Convert {
            op: ConvertOp::Trunc,
            dst: Ty::I8,
            ..
        }
    )));

    // Range slightly above i8::MAX: trap MUST remain.
    let mut overflows = MirFunctionIntRanges::default();
    overflows
        .locals
        .insert(MirLocalId(0), MirIntRange { min: 0, max: 128 });
    let checked_ovf = lower_with_ranges(types, func, Some(overflows));
    assert!(has_trap(&checked_ovf, TrapKind::ConversionFailed));
}

#[test]
fn lower_constant_uint_overflowing_narrow_i8_falls_back_to_u64() {
    let mut types = TypeTable::new();
    let i8_m = i8_ty(&mut types);
    let span = Span::default();

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: i8_m,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: i8_m,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: i8_m,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::UInt(300)),
                        },
                        ty: i8_m,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: i8_m,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let lir = lower_with_ranges(types, func, None);
    assert!(has_op(&lir, |op| matches!(
        op,
        Op::Const(Constant::I64(300))
    )));
}

fn operand_copy_fn(src_ty: MirType, dst_ty: MirType) -> MirFunction {
    let span = Span::default();
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: src_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: src_ty,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: dst_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                            MirLocalId(0),
                        ))),
                        ty: dst_ty,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: dst_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

fn has_canonicalize_op(program: &Program) -> bool {
    has_op(program, |op| {
        matches!(
            op,
            Op::Bit {
                op: BitOp::Shl | BitOp::AShr | BitOp::And,
                ..
            }
        )
    })
}

#[test]
fn same_type_subcarrier_operand_copy_skips_range_trap_and_canonicalize() {
    let mut types = TypeTable::new();
    let s13 = s13_ty(&mut types);
    let u24 = u24_ty(&mut types);

    let s13_lir = lower_with_ranges(types.clone(), operand_copy_fn(s13, s13), None);
    assert!(!has_trap(&s13_lir, TrapKind::StoreOverflow));
    assert!(!has_canonicalize_op(&s13_lir));

    let u24_lir = lower_with_ranges(types, operand_copy_fn(u24, u24), None);
    assert!(!has_trap(&u24_lir, TrapKind::StoreOverflow));
    assert!(!has_canonicalize_op(&u24_lir));
}

#[test]
fn widening_subcarrier_operand_copy_skips_range_trap() {
    let mut types = TypeTable::new();
    let u13 = u13_ty(&mut types);
    let u24 = u24_ty(&mut types);

    let lir = lower_with_ranges(types, operand_copy_fn(u13, u24), None);
    assert!(!has_trap(&lir, TrapKind::StoreOverflow));
}

#[test]
fn subcarrier_signed_add_preserves_range_overflow_trap() {
    let mut types = TypeTable::new();
    let s13 = s13_ty(&mut types);
    let span = Span::default();

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: s13,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: s13,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: s13,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: s13,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: s13,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        },
                        ty: s13,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: s13,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let lir = lower_with_ranges(types, func, None);
    assert!(has_trap(&lir, TrapKind::StoreOverflow));
    assert!(has_op(&lir, |op| matches!(
        op,
        Op::Const(Constant::I16(-4096))
    )));
    assert!(has_op(&lir, |op| matches!(
        op,
        Op::Const(Constant::I16(4095))
    )));
}
