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

#[test]
fn host_scalar_activations_promote_bare_and_trapping_f32_while_keeping_saturating_f32_narrow() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let prim_float = types.primitive(Primitive::Float);
    let trapping_f32 = types.intern(Type::PolicyFloat(radix_types::FloatPolicy::Trapping, NumericWidth::F32));
    let saturating_f32 = types.intern(Type::PolicyFloat(radix_types::FloatPolicy::Saturating, NumericWidth::F32));

    // Bare f32 and trapping<f32> (whose SameAsReceiver result is bare f32) both compute in
    // f64 on host and narrow once to f32.
    for rec_ty in [f32_ty, trapping_f32] {
        let rec_expr = receiver(rec_ty);
        let result_expr = receiver(f32_ty);

        let mut silu_builder = builder(&types, rec_ty, false);
        let out = silu_builder
            .lower_scalar_silu(&rec_expr, &result_expr)
            .expect("host scalar silu lowers");
        let temps: Vec<_> = silu_builder.temps.iter().map(|t| t.ty).collect();
        assert_eq!(
            temps,
            [
                MirType::semantic(f64_ty),
                MirType::semantic(f64_ty),
                MirType::semantic(f64_ty),
                MirType::semantic(f64_ty),
                MirType::semantic(f64_ty),
                MirType::semantic(f32_ty),
            ]
        );
        assert_eq!(out, MirOperand::Temp(MirTempId(5)));
        // Input convert must carry receiver's actual type as source_ty.
        assert!(matches!(
            &silu_builder.blocks[0].statements[0].kind,
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(
                    &call.intrinsic,
                    MirIntrinsic::Convert(conv)
                        if conv.source_ty == MirType::semantic(rec_ty)
                            && conv.target_ty == MirType::semantic(f64_ty)
                )
        ));

        let mut gelu_builder = builder(&types, rec_ty, false);
        let out = gelu_builder
            .lower_scalar_gelu(&rec_expr, &result_expr)
            .expect("host scalar gelu lowers");
        assert_eq!(gelu_builder.temps.len(), 11);
        assert!(
            gelu_builder.temps[..10]
                .iter()
                .all(|t| t.ty == MirType::semantic(f64_ty))
        );
        assert_eq!(gelu_builder.temps[10].ty, MirType::semantic(f32_ty));
        assert_eq!(out, MirOperand::Temp(MirTempId(10)));
    }

    // saturating<f32> keeps its policy cell as result_ty and composes per-step without f64 temps.
    {
        let sat_expr = receiver(saturating_f32);
        let mut silu_builder = builder(&types, saturating_f32, false);
        let _ = silu_builder
            .lower_scalar_silu(&sat_expr, &sat_expr)
            .expect("saturating scalar silu lowers");
        assert_eq!(silu_builder.temps.len(), 4);
        assert!(
            silu_builder
                .temps
                .iter()
                .all(|t| t.ty == MirType::semantic(saturating_f32))
        );

        let mut gelu_builder = builder(&types, saturating_f32, false);
        let _ = gelu_builder
            .lower_scalar_gelu(&sat_expr, &sat_expr)
            .expect("saturating scalar gelu lowers");
        assert_eq!(gelu_builder.temps.len(), 9);
        assert!(
            gelu_builder
                .temps
                .iter()
                .all(|t| t.ty == MirType::semantic(saturating_f32))
        );
    }

    // Primitive::Float and f64 stay direct with no extra conversions.
    for direct_ty in [prim_float, f64_ty] {
        let expr = receiver(direct_ty);
        let mut silu_builder = builder(&types, direct_ty, false);
        let _ = silu_builder
            .lower_scalar_silu(&expr, &expr)
            .expect("direct scalar silu lowers");
        assert_eq!(silu_builder.temps.len(), 4);
        assert!(
            silu_builder
                .temps
                .iter()
                .all(|t| t.ty == MirType::semantic(direct_ty))
        );
    }
}

#[test]
fn host_activations_fail_closed_when_f64_work_type_is_missing() {
    // Scalar f32 without interned f64 must fail closed instead of falling back to f32.
    let mut scalar_types = TypeTable::new();
    let f32_ty = scalar_types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let input = receiver(f32_ty);

    let mut gelu_host = builder(&scalar_types, f32_ty, false);
    assert!(
        gelu_host.lower_scalar_gelu(&input, &input).is_none(),
        "host scalar gelu must fail closed when f64 is not pre-interned"
    );
    let mut silu_host = builder(&scalar_types, f32_ty, false);
    assert!(
        silu_host.lower_scalar_silu(&input, &input).is_none(),
        "host scalar silu must fail closed when f64 is not pre-interned"
    );

    // Tensor f32 without interned Tensor(f64, shape) must also fail closed (prior work blocker).
    let mut tensor_types = TypeTable::new();
    let f32_el = tensor_types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let _f64_el = tensor_types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let shape = tensor_types.intern_index(IndexExpr::Literal(4));
    let tensor_f32 = tensor_types.intern(Type::Tensor(f32_el, shape));
    let tensor_input = receiver(tensor_f32);
    let mut tensor_host = builder(&tensor_types, tensor_f32, false);
    assert!(
        tensor_host
            .lower_tensor_silu(&tensor_input, &tensor_input)
            .is_none(),
        "host tensor silu must fail closed when f64 tensor work type is not pre-interned"
    );
}
