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
    let u8_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::U8);
    let i32_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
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
    let u8_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::U8);
    let i32_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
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
