//! SiLU host-width preservation and kernel-width boundaries.

use super::*;
use crate::lower::FunctionBuilder;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirParamMode};
use radix_lexer::{Span, Symbol};
use radix_mir::{MirKernelShaderStage, MirOperand, MirTempId, MirType};
use radix_semantic::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

const RECEIVER: DefId = DefId(1);
const RECEIVER_NAME: Symbol = Symbol(1);

fn receiver(tensor_ty: TypeId) -> HirExpression {
    HirExpression { id: HirId(1), kind: HirExpressionKind::Path(RECEIVER), ty: Some(tensor_ty), span: Span::default() }
}

fn builder(types: &TypeTable, tensor_ty: TypeId, kernel: bool) -> FunctionBuilder<'_> {
    let mut builder = FunctionBuilder::new(types);
    builder.add_param(RECEIVER, RECEIVER_NAME, tensor_ty, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    if kernel {
        builder.device.shader_stage = Some(MirKernelShaderStage::Compute);
    }
    builder
}

#[test]
fn ordinary_integer_operand_does_not_gain_a_saturating_conversion() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let input = receiver(integer);
    let mut builder = builder(&types, integer, false);
    let operand = builder.lower_expr_value(&input).expect("receiver lowers");
    let before = builder
        .blocks
        .iter()
        .map(|block| block.statements.len())
        .sum::<usize>();
    builder.settle_saturating_word_operand(operand, &input, MirType::semantic(integer), Span::default());
    let after = builder
        .blocks
        .iter()
        .map(|block| block.statements.len())
        .sum::<usize>();
    assert_eq!(before, after);
}

#[test]
fn saturating_word_receiver_reads_in_its_exact_carrier_before_method_math() {
    let mut types = TypeTable::new();
    let sat_i8 = types.intern(Type::SaturatingWord(NumericWidth::I8));
    let numerus = types.primitive(Primitive::Int);
    let input = receiver(sat_i8);
    let mut builder = builder(&types, sat_i8, false);

    let operand = builder.lower_expr_value(&input).expect("receiver lowers");
    let converted =
        builder.settle_saturating_word_operand(operand, &input, MirType::semantic(numerus), Span::default());

    let MirOperand::Temp(temp) = converted else {
        panic!("saturating receiver should read through a carrier temp");
    };
    let temp = &builder.temps[usize::try_from(temp.0).expect("temp index")];
    assert_eq!(temp.ty, MirType::semantic(numerus));
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(
                        &call.intrinsic,
                        MirIntrinsic::Convert(conversion)
                            if conversion.source_ty.semantic_id() == sat_i8
                                && conversion.target_ty.semantic_id() == numerus
                    )
            )),
        "the carrier read is an explicit convert from the saturating cell"
    );
}

#[test]
fn host_silu_uses_one_f64_composition_and_kernel_silu_keeps_f32_operations() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_f32 = types.intern(Type::Tensor(f32, shape));
    let tensor_f64 = types.intern(Type::Tensor(f64, shape));
    let input = receiver(tensor_f32);

    let mut host = builder(&types, tensor_f32, false);
    let output = host
        .lower_tensor_silu(&input, &input)
        .expect("SiLU lowers for the host tensor");
    let host_temps: Vec<_> = host.temps.iter().map(|temp| temp.ty).collect();
    assert_eq!(
        host_temps,
        [
            MirType::semantic(tensor_f64),
            MirType::semantic(tensor_f64),
            MirType::semantic(tensor_f64),
            MirType::semantic(tensor_f64),
            MirType::semantic(tensor_f64),
            MirType::semantic(tensor_f32),
        ]
    );
    assert_eq!(output, MirOperand::Temp(MirTempId(5)));

    let mut kernel = builder(&types, tensor_f32, true);
    let output = kernel
        .lower_tensor_silu(&input, &input)
        .expect("SiLU lowers for the kernel tensor");
    assert_eq!(kernel.temps.len(), 4);
    assert!(
        kernel
            .temps
            .iter()
            .all(|temp| temp.ty == MirType::semantic(tensor_f32))
    );
    assert_eq!(output, MirOperand::Temp(MirTempId(3)));
}

#[test]
fn scalar_silu_composes_exp_at_device_width() {
    for width in [NumericWidth::F32, NumericWidth::F64] {
        let mut types = TypeTable::new();
        let float = types.sized_numeric(Primitive::Float, width);
        let input = receiver(float);
        let mut builder = builder(&types, float, true);
        let result = builder
            .lower_scalar_silu(&input, &input)
            .expect("scalar silu lowers");
        assert_eq!(result, MirOperand::Temp(MirTempId(3)));
        let statements = &builder.blocks[0].statements;
        let x = MirOperand::Place(MirPlace::local(builder.storage.params[0].local));
        assert_eq!(statements.len(), 4);
        assert!(matches!(&statements[0].kind,
            MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Unary { op: MirUnOp::Neg, operand }, .. }, .. } if *operand == x));
        assert!(matches!(&statements[1].kind,
            MirStatementKind::RuntimeCall { call, .. } if call.args == [MirOperand::Temp(MirTempId(0))]));
        assert!(matches!(&statements[2].kind,
            MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add, lhs: MirOperand::Constant(MirConstant::Float(one)), rhs }, .. }, .. } if *one == 1.0 && *rhs == MirOperand::Temp(MirTempId(1))));
        assert!(matches!(&statements[3].kind,
            MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Div, lhs, rhs }, .. }, .. } if *lhs == x && *rhs == MirOperand::Temp(MirTempId(2))));
        assert!(
            builder
                .temps
                .iter()
                .all(|temp| temp.ty == MirType::semantic(float))
        );
        assert!(builder.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(
            &s.kind,
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Exp)))
        )));
    }
}

#[test]
fn scalar_gelu_composes_tanh_at_device_width() {
    for width in [NumericWidth::F32, NumericWidth::F64] {
        let mut types = TypeTable::new();
        let float = types.sized_numeric(Primitive::Float, width);
        let input = receiver(float);
        let mut builder = builder(&types, float, true);
        let result = builder
            .lower_scalar_gelu(&input, &input)
            .expect("scalar gelu lowers");
        assert_eq!(result, MirOperand::Temp(MirTempId(8)));
        let statements = &builder.blocks[0].statements;
        assert_eq!(statements.len(), 9);
        let binary_ops: Vec<_> = statements
            .iter()
            .filter_map(|s| match &s.kind {
                MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { op, .. }, .. }, .. } => {
                    Some(*op)
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            binary_ops,
            [
                MirBinOp::Mul,
                MirBinOp::Mul,
                MirBinOp::Mul,
                MirBinOp::Add,
                MirBinOp::Mul,
                MirBinOp::Add,
                MirBinOp::Mul,
                MirBinOp::Mul
            ]
        );
        assert!(
            matches!(&statements[2].kind, MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { lhs: MirOperand::Constant(MirConstant::Float(c)), rhs, .. }, .. }, .. } if *c == 0.044715 && *rhs == MirOperand::Temp(MirTempId(1)))
        );
        assert!(
            matches!(&statements[4].kind, MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { lhs: MirOperand::Constant(MirConstant::Float(c)), rhs, .. }, .. }, .. } if *c == 0.7978845608028654 && *rhs == MirOperand::Temp(MirTempId(3)))
        );
        assert!(
            matches!(&statements[5].kind, MirStatementKind::RuntimeCall { call, .. } if call.args == [MirOperand::Temp(MirTempId(4))])
        );
        assert!(
            matches!(&statements[8].kind, MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { lhs, rhs, .. }, .. }, .. } if *lhs == MirOperand::Temp(MirTempId(7)) && *rhs == MirOperand::Temp(MirTempId(6)))
        );
        assert!(
            builder
                .temps
                .iter()
                .all(|temp| temp.ty == MirType::semantic(float))
        );
        assert!(builder.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(
            &s.kind,
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Tanh)))
        )));
    }
}
