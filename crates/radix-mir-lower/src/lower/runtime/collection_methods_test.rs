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
        builder.shader_stage = Some(MirKernelShaderStage::Compute);
    }
    builder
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
