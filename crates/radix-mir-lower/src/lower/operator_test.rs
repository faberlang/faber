//! Device arithmetic operand adaptation: a kernel binary whose plain peers
//! type at the joined width lowers with every scalar numeric operand at that
//! width, so `u8 + i32` reaches the MIR `Binary` as two `i32` operands.

use super::*;
use crate::lower::{KernelLowering, MirBlockId, MirDeviceRole, MirStatementKind, MirValue};
use radix_hir::HirId;
use radix_lexer::Span;
use radix_types::TypeTable;

/// Resolve a lowered operand's storage type from the builder's tables.
fn operand_ty(builder: &FunctionBuilder, operand: &MirOperand) -> MirType {
    match operand {
        MirOperand::Temp(id) => {
            builder
                .temps
                .iter()
                .find(|temp| &temp.id == id)
                .expect("the operand names a declared temp")
                .ty
        }
        MirOperand::Place(place) => match &place.base {
            MirPlaceBase::Local(id) => {
                builder
                    .storage
                    .locals
                    .iter()
                    .find(|local| &local.id == id)
                    .expect("the operand names a declared local")
                    .ty
            }
            MirPlaceBase::Temp(id) => {
                builder
                    .temps
                    .iter()
                    .find(|temp| &temp.id == id)
                    .expect("the operand names a declared temp")
                    .ty
            }
        },
        other => panic!("expected a typed operand, got {other:?}"),
    }
}

/// The last `Add` `Binary` value assigned in `builder`'s block `block`.
fn last_add_binary(builder: &FunctionBuilder, block: MirBlockId) -> (MirOperand, MirOperand) {
    let mut binary = None;
    for statement in &builder.blocks[block.0 as usize].statements {
        if let MirStatementKind::Assign {
            value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add, lhs, rhs }, .. },
            ..
        } = &statement.kind
        {
            binary = Some((lhs.clone(), rhs.clone()));
        }
    }
    binary.expect("the lowered add contains one Binary value")
}

fn path_expr(id: u32, def: DefId, ty: TypeId) -> HirExpression {
    HirExpression { id: HirId(id), kind: HirExpressionKind::Path(def), ty: Some(ty), span: Span::default() }
}

/// A device kernel binary over two path operands lowers with both operands at
/// the binary's result width: the `u8` side converts, the `i32` side passes.
#[test]
fn device_kernel_u8_plus_i32_lowers_both_operands_as_i32() {
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let mut builder = FunctionBuilder::new(&types);
    builder.device.role = Some(MirDeviceRole::Kernel);
    builder.context.kernel_lowering = KernelLowering::Device;
    builder.add_test_binding(DefId(1), MirType::semantic(u8_ty), false);
    builder.add_test_binding(DefId(2), MirType::semantic(i32_ty), false);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let lhs = path_expr(1, DefId(1), u8_ty);
    let rhs = path_expr(2, DefId(2), i32_ty);
    let sum = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(HirBinOp::Add, Box::new(lhs.clone()), Box::new(rhs.clone())),
        ty: Some(i32_ty),
        span: Span::default(),
    };

    builder
        .lower_binary(HirBinOp::Add, &lhs, &rhs, &sum)
        .expect("the joined-width add lowers");
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);

    let (bin_lhs, bin_rhs) = last_add_binary(&builder, entry);
    assert_eq!(
        operand_ty(&builder, &bin_lhs),
        MirType::semantic(i32_ty),
        "the u8 operand must reach the Binary as an i32"
    );
    assert_eq!(
        operand_ty(&builder, &bin_rhs),
        MirType::semantic(i32_ty),
        "the i32 operand must reach the Binary as an i32"
    );
}

/// Host lowering is untouched: the same source pair keeps its written operand
/// types (host adaptation belongs to the `float_widen` pass and register lifts).
#[test]
fn host_lowering_keeps_written_operand_types() {
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let mut builder = FunctionBuilder::new(&types);
    builder.device.role = None;
    builder.add_test_binding(DefId(1), MirType::semantic(u8_ty), false);
    builder.add_test_binding(DefId(2), MirType::semantic(i32_ty), false);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let lhs = path_expr(1, DefId(1), u8_ty);
    let rhs = path_expr(2, DefId(2), i32_ty);
    let sum = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(HirBinOp::Add, Box::new(lhs.clone()), Box::new(rhs.clone())),
        ty: Some(i32_ty),
        span: Span::default(),
    };

    builder
        .lower_binary(HirBinOp::Add, &lhs, &rhs, &sum)
        .expect("the host add lowers");

    let (bin_lhs, bin_rhs) = last_add_binary(&builder, entry);
    assert_eq!(
        operand_ty(&builder, &bin_lhs),
        MirType::semantic(u8_ty),
        "host lowering keeps the written u8 operand"
    );
    assert_eq!(
        operand_ty(&builder, &bin_rhs),
        MirType::semantic(i32_ty),
        "host lowering keeps the written i32 operand"
    );
}

#[test]
fn narrow_decimal_compared_with_integers_stays_on_cross_family_path() {
    use radix_hir::HirLiteral;

    let mut types = TypeTable::new();
    let dec8_2 = types.sized_numeric(Primitive::Int, NumericWidth::decimal_bits(8, 2).expect("decimal[8, 2]"));
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let signed_ty = types.primitive(Primitive::Signed);
    let unsigned_ty = types.primitive(Primitive::Unsigned);
    let bool_ty = types.primitive(Primitive::Bool);

    let mut builder = FunctionBuilder::new(&types);
    builder.add_test_binding(DefId(1), MirType::semantic(dec8_2), false);
    builder.add_test_binding(DefId(2), MirType::semantic(i64_ty), false);
    builder.add_test_binding(DefId(3), MirType::semantic(signed_ty), false);
    builder.add_test_binding(DefId(4), MirType::semantic(unsigned_ty), false);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let dec_expr = path_expr(1, DefId(1), dec8_2);
    let lit_two = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
        ty: Some(types.primitive(Primitive::Int)),
        span: Span::default(),
    };
    let signed_lit = HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::Literal(HirLiteral::Int(5)),
        ty: Some(signed_ty),
        span: Span::default(),
    };
    let unsigned_lit = HirExpression {
        id: HirId(12),
        kind: HirExpressionKind::Literal(HirLiteral::Int(5)),
        ty: Some(unsigned_ty),
        span: Span::default(),
    };

    // Constant integer, bare signed/unsigned, and runtime i64 must never join into decimal[8, 2].
    assert!(builder.decimal_join_target(&dec_expr, &lit_two).is_none());
    assert!(builder.decimal_join_target(&lit_two, &dec_expr).is_none());
    assert!(
        builder
            .decimal_join_target(&dec_expr, &signed_lit)
            .is_none()
    );
    assert!(
        builder
            .decimal_join_target(&dec_expr, &unsigned_lit)
            .is_none()
    );
    assert!(
        builder
            .decimal_join_target(&dec_expr, &path_expr(2, DefId(2), i64_ty))
            .is_none()
    );
    assert!(
        builder
            .decimal_join_target(&dec_expr, &path_expr(3, DefId(3), signed_ty))
            .is_none()
    );
    assert!(
        builder
            .decimal_join_target(&dec_expr, &path_expr(4, DefId(4), unsigned_ty))
            .is_none()
    );

    // Scalar aggregate equality between decimal[8, 2] and i64 / signed / unsigned
    // must emit MirBinOp::Eq directly without converting the integer to decimal[8, 2].
    let dec_op = builder.lower_expr_value(&dec_expr).expect("dec operand");
    for (idx, int_ty) in [i64_ty, signed_ty, unsigned_ty].into_iter().enumerate() {
        let int_op = builder
            .lower_expr_value(&path_expr(20 + idx as u32, DefId(2 + idx as u32), int_ty))
            .expect("signed operand");
        let before = builder.blocks[entry.0 as usize].statements.len();
        builder
            .lower_scalar_value_eq(
                false,
                (dec_op.clone(), dec8_2),
                (int_op, int_ty),
                MirType::semantic(bool_ty),
                Span::default(),
            )
            .expect("aggregate scalar eq lowers");
        let emitted = &builder.blocks[entry.0 as usize].statements[before..];
        let has_convert = emitted.iter().any(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Convert(_))
            )
        });
        assert!(
            !has_convert,
            "aggregate equality must not convert integer peer into narrow decimal[8, 2]"
        );
    }
}

#[test]
fn carried_negation_seeds_but_bit_not_does_not() {
    let mut types = TypeTable::new();
    let ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let mut builder = FunctionBuilder::new(&types);
    builder.carried_hir_ids = std::sync::Arc::new([HirId(2), HirId(3)].into_iter().collect());
    builder.add_test_binding(DefId(1), MirType::semantic(ty), false);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let operand = path_expr(1, DefId(1), ty);
    for (id, op) in [(2, HirUnOp::Neg), (3, HirUnOp::BitNot)] {
        let expr = HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Unary(op, Box::new(operand.clone())),
            ty: Some(ty),
            span: Span::default(),
        };
        builder
            .lower_unary(op, &operand, &expr)
            .expect("unary lowering");
    }
    let emitted: Vec<_> = builder.blocks[entry.0 as usize]
        .statements
        .iter()
        .filter_map(|s| match &s.kind {
            MirStatementKind::Assign { value, .. } if matches!(value.kind, MirValueKind::Unary { .. }) => {
                Some((value.id, &value.kind))
            }
            _ => None,
        })
        .collect();
    assert_eq!(emitted.len(), 2);
    assert!(builder.carried_seeds.contains(&emitted[0].0));
    assert!(!builder.carried_seeds.contains(&emitted[1].0));
}

#[test]
fn union_type_check_lowers_to_constituent_or_chain_and_negation() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let str_ty = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);
    let subject_ty = types.intern(radix_types::Type::Union(vec![int_ty, str_ty, bool_ty]));
    let target_ty = types.intern(radix_types::Type::Union(vec![int_ty, str_ty]));

    let mut builder = FunctionBuilder::new(&types);
    builder.add_test_binding(DefId(1), MirType::semantic(subject_ty), false);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let operand = path_expr(1, DefId(1), subject_ty);
    let outer = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::TypeCheck { positive: false, expr: Box::new(operand.clone()), ty: target_ty },
        ty: Some(bool_ty),
        span: Span::default(),
    };
    builder
        .lower_type_check(false, target_ty, &operand, &outer)
        .expect("union type check lowering");

    let stmts = &builder.blocks[entry.0 as usize].statements;
    let type_check_calls = stmts
        .iter()
        .filter(|s| {
            matches!(
                &s.kind,
                MirStatementKind::RuntimeCall {
                    call: radix_mir::MirRuntimeCall {
                        intrinsic: radix_mir::MirIntrinsic::TypeCheck(op),
                        ..
                    },
                    ..
                } if op.positive
            )
        })
        .count();
    let has_or = stmts.iter().any(|s| {
        matches!(
            &s.kind,
            MirStatementKind::Assign { value, .. }
                if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Or, .. })
        )
    });
    let has_not = stmts.iter().any(|s| {
        matches!(
            &s.kind,
            MirStatementKind::Assign { value, .. }
                if matches!(value.kind, MirValueKind::Unary { op: MirUnOp::Not, .. })
        )
    });
    assert_eq!(type_check_calls, 2, "expected one TypeCheck call per union constituent");
    assert!(has_or, "expected MirBinOp::Or combining union constituents");
    assert!(has_not, "expected MirUnOp::Not for negative polarity (⊭)");
}
