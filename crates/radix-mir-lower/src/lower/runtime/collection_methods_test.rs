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
    let integer = types.primitive(Primitive::Numerus);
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
    let numerus = types.primitive(Primitive::Numerus);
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
    let f32 = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let f64 = types.sized_numeric(Primitive::Fractus, NumericWidth::F64);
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
