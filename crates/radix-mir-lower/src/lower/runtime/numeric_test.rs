//! Integer `potentia` carrier selection for a signed base with an unsigned result, and the
//! failable shift helpers' policy keying.
//!
//! An even power's range-typed result is unsigned (`numerus.potentia(4)` is
//! `u64`), but the receiver's values can still be negative. The lowered loop
//! must square the signed base into that unsigned carrier before it stores a
//! base value, or the store traps on the negative base. These pins assert the
//! emitted initialization, not execution.

use super::*;
use radix_hir::HirId;

fn int_literal(magnitude: u64, ty: TypeId, id: HirId) -> HirExpression {
    HirExpression {
        id,
        kind: HirExpressionKind::Literal(HirLiteral::Int(magnitude)),
        ty: Some(ty),
        span: Span::default(),
    }
}

/// Lower `(-2).potentia(<exponent>)` with the receiver and result types the
/// analyzer assigns, returning the builder, its entry block, and the base and
/// exponent locals.
fn lower_power(
    types: &TypeTable,
    receiver_ty: TypeId,
    result_ty: TypeId,
    exponent: u64,
) -> (FunctionBuilder<'_>, usize, MirLocalId, MirLocalId) {
    let mut builder = FunctionBuilder::new(types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let locals_before = builder.storage.locals.len();
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Unary(HirUnOp::Neg, Box::new(int_literal(2, receiver_ty, HirId(2)))),
        ty: Some(receiver_ty),
        span: Span::default(),
    };
    let argument = HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: int_literal(exponent, types.primitive(Primitive::Int), HirId(3)),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver.clone()),
            Symbol(0),
            Vec::new(),
            vec![argument.clone()],
            None,
        ),
        ty: Some(result_ty),
        span: Span::default(),
    };
    builder
        .lower_integer_potentia(&receiver, receiver_ty, &[argument], &expr, false)
        .expect("integer power lowers");
    let locals = &builder.storage.locals[locals_before..];
    assert_eq!(locals.len(), 3, "accumulator, base, exponent locals");
    let (base_local, exponent_local) = (locals[1].id, locals[2].id);
    let entry_index = usize::try_from(entry.0).expect("block index");
    (builder, entry_index, base_local, exponent_local)
}

fn assigned_value<'a>(builder: &'a FunctionBuilder<'_>, entry: usize, local: MirLocalId) -> &'a MirValue {
    builder.blocks[entry]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Assign { place, value }
                if place.base == MirPlaceBase::Local(local) && place.projections.is_empty() =>
            {
                Some(value)
            }
            _ => None,
        })
        .expect("local is initialized in the entry block")
}

#[test]
fn even_power_squares_a_signed_base_into_the_unsigned_result_carrier() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let (builder, entry, _base_local, exponent_local) = lower_power(&types, numerus, u64_ty, 4);
    let exponent = assigned_value(&builder, entry, exponent_local);
    assert_eq!(
        exponent.kind,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(2))),
        "the peeled square halves the exponent"
    );
    let squared = builder.blocks[entry]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Assign { value, .. }
                if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. }) =>
            {
                Some(value)
            }
            _ => None,
        })
        .expect("the signed base is squared before it is stored");
    assert_eq!(
        squared.ty.semantic_id(),
        u64_ty,
        "the square is stored in the result carrier, never in a signed base slot"
    );
}

#[test]
fn odd_power_keeps_the_signed_base_for_the_loop() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let (builder, entry, _base_local, exponent_local) = lower_power(&types, numerus, i64_ty, 3);
    let exponent = assigned_value(&builder, entry, exponent_local);
    assert_eq!(
        exponent.kind,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(3))),
        "an odd exponent keeps its count"
    );
    assert!(
        !builder.blocks[entry]
            .statements
            .iter()
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Assign { value, .. }
                    if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
            )),
        "an odd power needs no peeled square"
    );
}

#[test]
fn zero_power_starts_from_the_identity_without_a_base_store() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let (builder, entry, base_local, exponent_local) = lower_power(&types, numerus, u8_ty, 0);
    let exponent = assigned_value(&builder, entry, exponent_local);
    assert_eq!(
        exponent.kind,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
        "the zero power keeps its zero count"
    );
    let base = assigned_value(&builder, entry, base_local);
    assert_eq!(
        base.kind,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
        "the loop starts from one, so no negative base enters the unsigned carrier"
    );
}

/// Lower the failable shift helper for a receiver whose return type equals the receiver's own
/// type, and return the builder (the synthetic function is its last one).
fn lower_shift_helper(types: &TypeTable, receiver_ty: TypeId, arg_ty: TypeId) -> FunctionBuilder<'_> {
    lower_arith_helper(types, ScalarArithOp::Shl, receiver_ty, arg_ty, receiver_ty)
}

fn lower_arith_helper(
    types: &TypeTable,
    op: ScalarArithOp,
    receiver_ty: TypeId,
    arg_ty: TypeId,
    return_ty: TypeId,
) -> FunctionBuilder<'_> {
    let mut builder = FunctionBuilder::new(types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let textus = MirType::semantic(types.primitive(Primitive::String));
    builder.push_scalar_arith_helper(
        op,
        MirType::semantic(receiver_ty),
        MirType::semantic(arg_ty),
        MirType::semantic(return_ty),
        textus,
        Span::default(),
    );
    builder
}

#[test]
fn wrapping_shift_helper_reduces_instead_of_reporting_overflow() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let word = types.intern(Type::ModularWord(NumericWidth::U8));
    let builder = lower_shift_helper(&types, word, numerus);
    let helper = builder
        .synthetics
        .functions
        .last()
        .expect("the shift helper is synthesized");
    // The empty test context renders every diagnostic symbol as the same sentinel, so the
    // error blocks are counted: a wrapping receiver's helper reports only the negative count.
    let error_exits = helper
        .blocks
        .iter()
        .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_)))
        .count();
    assert_eq!(
        error_exits, 1,
        "a wrapping receiver's shift reports nothing but a negative count"
    );
    assert!(
        helper
            .blocks
            .iter()
            .any(|block| block.statements.iter().any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Assign { value, .. }
                    if matches!(&value.kind, MirValueKind::Binary { op: MirBinOp::Shl, .. })
                        && value.ty.semantic_id() == word
            ))),
        "the wrapping shift computes on the receiver's word-typed ring"
    );
}

#[test]
fn signed_shift_helper_checks_the_sign_bit_before_reporting_overflow() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let builder = lower_shift_helper(&types, numerus, numerus);
    let helper = builder.synthetics.functions.last().expect("shift helper");
    assert!(
        helper
            .blocks
            .iter()
            .any(|block| block.statements.iter().any(|statement| {
                matches!(&statement.kind, MirStatementKind::Assign { value, .. }
                if matches!(&value.kind, MirValueKind::Binary {
                    op: MirBinOp::GtEq,
                    rhs: MirOperand::Constant(MirConstant::Int(64)), ..
                }))
            }))
    );
}

#[test]
fn plain_shift_helper_bounds_the_carrier_not_the_cell() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let builder = lower_shift_helper(&types, u8_ty, numerus);
    let helper = builder
        .synthetics
        .functions
        .last()
        .expect("the shift helper is synthesized");
    let shr_bound = |bound: i64| {
        helper.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign { value, .. }
                        if matches!(
                            &value.kind,
                            MirValueKind::Binary {
                                op: MirBinOp::Shr,
                                lhs: MirOperand::Constant(MirConstant::Int(bound_value)),
                                ..
                            } if *bound_value == bound
                        )
                )
            })
        })
    };
    assert!(
        shr_bound(i64::MAX),
        "the u8 shift checks its exact value against the signed 64-bit carrier"
    );
    assert!(
        !shr_bound(i64::from(u8::MAX)),
        "the u8 shift never checks against the 255 cell bound: only the store applies the slot's policy"
    );
}

#[test]
fn narrow_signed_mod_helper_emits_no_untyped_zero_fast_path() {
    let mut types = TypeTable::new();
    let i8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8));
    let builder = lower_arith_helper(&types, ScalarArithOp::Mod, i8_ty, i8_ty, i8_ty);
    let helper = builder
        .synthetics
        .functions
        .last()
        .expect("mod helper synthesized");
    let has_untyped_zero_return = helper.blocks.iter().any(|block| {
        block.statements.iter().any(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::Assign {
                    value: MirValue { kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))), .. },
                    ..
                }
            )
        })
    });
    assert!(
        !has_untyped_zero_return,
        "narrow signed modulata must not emit an untyped Int(0) return fast path"
    );
    let error_exits = helper
        .blocks
        .iter()
        .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_)))
        .count();
    assert_eq!(error_exits, 1, "only division by zero errors on modulata");
}

#[test]
fn modular_signed_div_and_mod_helpers_error_only_on_zero_divisor() {
    let mut types = TypeTable::new();
    for width in [
        NumericWidth::I8,
        NumericWidth::I16,
        NumericWidth::I32,
        NumericWidth::I64,
    ] {
        let word = types.intern(Type::ModularWord(width));
        for op in [ScalarArithOp::Div, ScalarArithOp::Mod] {
            let builder = lower_arith_helper(&types, op, word, word, word);
            let helper = builder
                .synthetics
                .functions
                .last()
                .expect("modular div/mod helper synthesized");
            let error_exits = helper
                .blocks
                .iter()
                .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_)))
                .count();
            assert_eq!(
                error_exits, 1,
                "wrapping<{width:?}> {op:?} must error only on zero divisor, not min / -1"
            );
        }
    }
}

#[test]
fn value_form_shift_computes_in_the_widened_result_type() {
    // The analyzer types `u8.sinistrata(1)` as `u16`; the value form must
    // compute in that widened carrier so only the store checks the narrow
    // slot, exactly like the in-place twin and the `HirBinOp` shift.
    let mut types = TypeTable::new();
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let u16_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U16));
    let receiver = int_literal(200, u8_ty, HirId(1));
    let argument = HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: int_literal(1, u8_ty, HirId(2)),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver.clone()),
            Symbol(0),
            Vec::new(),
            vec![argument.clone()],
            None,
        ),
        ty: Some(u16_ty),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let result = builder
        .lower_numeric_operator_method(&receiver, "sinistrata", &[argument], &expr)
        .expect("value-form shift lowers");
    let MirOperand::Temp(temp) = result else {
        panic!("the value-form shift yields a result temp");
    };
    let temp_ty = builder.temps[usize::try_from(temp.0).expect("temp index")].ty;
    assert_eq!(temp_ty.semantic_id(), u16_ty, "the call result carries the widened result type");
    let helper = builder
        .synthetics
        .functions
        .last()
        .expect("shift helper synthesized");
    assert!(
        helper.blocks.iter().any(|block| block
            .statements
            .iter()
            .any(|statement| matches!(&statement.kind,
                MirStatementKind::Assign { value, .. }
                    if matches!(&value.kind,
                        MirValueKind::Binary { op: MirBinOp::Shl, .. })
                            && value.ty.semantic_id() == u16_ty))),
        "the shift computes into the widened carrier, not the u8 cell"
    );
}

#[test]
fn saturating_word_shift_helper_bounds_the_64bit_carrier_not_the_cell() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let sat_u8 = types.intern(Type::SaturatingWord(NumericWidth::U8));
    let builder = lower_arith_helper(&types, ScalarArithOp::Shl, sat_u8, sat_u8, numerus);
    let helper = builder
        .synthetics
        .functions
        .last()
        .expect("saturating shift helper synthesized");
    let has_shr_bound = |bound: i64| {
        helper.blocks.iter().any(|block| {
            block.statements.iter().any(|stmt| {
                matches!(
                    &stmt.kind,
                    MirStatementKind::Assign {
                        value: MirValue {
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Shr,
                                lhs: MirOperand::Constant(MirConstant::Int(v)),
                                ..
                            },
                            ..
                        },
                        ..
                    } if *v == bound
                )
            })
        })
    };
    assert!(
        has_shr_bound(i64::MAX),
        "saturating<u8> shift must bound against the 64-bit carrier"
    );
    assert!(
        !has_shr_bound(255),
        "saturating<u8> shift must not enforce a per-op 8-bit cell bound"
    );
}

#[test]
fn signed_min_remainder_has_a_safe_zero_exit_and_division_reports_overflow() {
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    for op in [ScalarArithOp::Mod, ScalarArithOp::Div] {
        let builder = lower_arith_helper(&types, op, int, int, int);
        let helper = builder
            .synthetics
            .functions
            .last()
            .expect("arithmetic helper");
        let errors = helper
            .blocks
            .iter()
            .filter(|b| matches!(b.terminator.kind, MirTerminatorKind::ReturnError(_)))
            .count();
        assert_eq!(errors, if op == ScalarArithOp::Mod { 1 } else { 2 });
        let zero_exit = helper.blocks.iter().any(|b| {
            b.statements.iter().any(|s| matches!(&s.kind,
                MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Sub, lhs, rhs }, .. }, .. } if lhs == rhs
            )) && matches!(b.terminator.kind, MirTerminatorKind::Return(Some(_)))
        });
        assert_eq!(zero_exit, op == ScalarArithOp::Mod);
    }
}

#[test]
fn signed_remainder_with_unsigned_divisor_has_no_negative_one_guard() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let uint = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let builder = lower_arith_helper(&types, ScalarArithOp::Mod, int, uint, int);
    let helper = builder
        .synthetics
        .functions
        .last()
        .expect("remainder helper");
    assert!(
        !helper
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .any(|s| matches!(
                &s.kind,
                MirStatementKind::Assign {
                    value: MirValue {
                        kind: MirValueKind::Binary { rhs: MirOperand::Constant(MirConstant::Int(-1)), .. },
                        ..
                    },
                    ..
                }
            ))
    );
}

#[test]
fn checked_wide_power_width_guard_requires_fixed_bits() {
    for bits in 0..=u16::MAX {
        for width in [NumericWidth::SignedBits(bits), NumericWidth::UnsignedBits(bits)] {
            assert_eq!(width.is_wide_int(), bits > 64);
            if width.is_wide_int() {
                assert_eq!(width.int_bit_width(), Some(bits));
            }
        }
    }
    assert!(!NumericWidth::Inf.is_wide_int());
    assert_eq!(NumericWidth::Inf.int_bit_width(), None);
    assert!(!NumericWidth::U64.is_wide_int());
}

#[test]
fn checked_potentia_mul_uses_wide_limit_type_for_narrow_unsigned_widths() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    for width in [NumericWidth::U8, NumericWidth::U16, NumericWidth::U32] {
        let narrow = types.intern(Type::SizedNumeric(Primitive::Int, width));
        let builder = lower_arith_helper(&types, ScalarArithOp::Pow, narrow, int, narrow);
        let helper = builder
            .synthetics
            .functions
            .last()
            .expect("power helper synthesized");
        let bound_divs: Vec<MirType> = helper
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::Assign {
                    value:
                        MirValue {
                            kind:
                                MirValueKind::Binary {
                                    op: MirBinOp::Div | MirBinOp::Mod,
                                    lhs: MirOperand::Constant(MirConstant::Int(i64::MAX | i64::MIN)),
                                    ..
                                },
                            ty,
                            ..
                        },
                    ..
                } => Some(*ty),
                _ => None,
            })
            .collect();
        assert!(
            !bound_divs.is_empty(),
            "expected checked_potentia_mul bound divisions for {width:?}"
        );
        for ty in bound_divs {
            assert_eq!(
                ty.semantic_id(),
                int,
                "bound division for {width:?} must use wide i64 carrier, not narrow {width:?}"
            );
        }
    }
}

#[test]
fn direct_pow_helper_has_no_error_channel_and_panics_on_overflow_and_negative_exponent() {
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let direct_builder = lower_arith_helper(&types, ScalarArithOp::DirectPow, int, int, int);
    let direct_helper = direct_builder
        .synthetics
        .functions
        .last()
        .expect("direct power helper synthesized");
    assert!(
        direct_helper.error_ty.is_none(),
        "direct power helper must have no alternate error channel"
    );
    let panic_messages: Vec<Symbol> = direct_helper
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(|stmt| match &stmt.kind {
            MirStatementKind::RuntimeCall {
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args, .. }, ..
            } => match args.first() {
                Some(MirOperand::Constant(MirConstant::String(sym))) => Some(*sym),
                _ => None,
            },
            _ => None,
        })
        .collect();
    let has_return_error = direct_helper
        .blocks
        .iter()
        .any(|block| matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_)));
    assert!(
        panic_messages.contains(
            &direct_builder
                .context
                .diagnostics
                .potentia_negative_exponent
        ),
        "direct power helper must emit Panic on negative exponent"
    );
    assert!(
        panic_messages.contains(&direct_builder.context.diagnostics.numerus_overflow),
        "direct power helper must emit Panic on integer overflow"
    );
    assert!(!has_return_error, "direct power helper must never emit ReturnError");

    let method_builder = lower_arith_helper(&types, ScalarArithOp::Pow, int, int, int);
    let method_helper = method_builder
        .synthetics
        .functions
        .last()
        .expect("method power helper synthesized");
    assert!(
        method_helper.error_ty.is_some(),
        "method power helper must retain its error channel"
    );
    let return_error_messages: Vec<Symbol> = method_helper
        .blocks
        .iter()
        .filter_map(|block| match &block.terminator.kind {
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(sym))) => Some(*sym),
            _ => None,
        })
        .collect();
    assert!(
        return_error_messages.contains(
            &method_builder
                .context
                .diagnostics
                .potentia_negative_exponent
        ),
        "method power helper must emit ReturnError on negative exponent"
    );
    assert!(
        return_error_messages.contains(&method_builder.context.diagnostics.numerus_overflow),
        "method power helper must emit ReturnError on integer overflow"
    );
}
