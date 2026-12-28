//! The scalar and tensor math functions the lane lowering has not taken yet
//! are refused as not-yet gaps, and each refusal's argument names the
//! function by its source spelling: `ScalarMath(Expm1 | Log1p)` in the lane
//! body and `TensorMath(Expm1 | Log1p)` in the elementwise lowering both
//! refuse with class [`RefusalClass::NotYet`] under a form naming `expm1` or
//! `log1p` — the name the source method carries, never the Rust variant
//! (`Expm1`), because this form is the reason a device run refusal names.
#![allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::{Determinism, KernelTier, Target};
use radix_kir_lower::LowerError;
use radix_kir_lower::RefusalClass;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::lane::{LaneKernel, lower_tensor_kernel};
use radix_lexer::Span;
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirWorkgroupSize,
};
use radix_types::{IndexExpr, MirMathFunction, NumericWidth, Primitive, TypeTable};

/// The refused `ScalarMath(function)` lowering of `out[0] = function(in[0])`
/// over `f32` cells.
fn scalar_math_error(function: MirMathFunction) -> LowerError {
    let mut types = Types::new();
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let mut body = Body::new();
    let slot = body.local(f32_ty);
    body.round(
        MirPlace::local(MirLocalId(slot)),
        cell_operand(INPUT, 0),
        f32_ty,
        MirCollectionOp::ScalarMath(function),
    );
    body.copy(cell(OUTPUT, 0), f32_ty, local(slot));
    lower_kernel(&mut types, f32_ty, f32_ty, body)
        .expect_err("the scalar math function is not lowered yet")
}

/// The refused `TensorMath(function)` elementwise lowering of the whole-tensor
/// `o ⇇ function(a)` over `f32` tensors.
fn tensor_math_error(function: MirMathFunction) -> LowerError {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(CELLS));
    let tensor = mir(types.tensor_with_shape(f32_ty, shape));
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let function_body = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(INPUT, tensor.clone()), param(OUTPUT, tensor.clone())],
        locals: vec![
            MirLocal {
                id: MirLocalId(INPUT),
                name: None,
                ty: tensor.clone(),
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(OUTPUT),
                name: None,
                ty: tensor.clone(),
                mutable: true,
                span: Span::default(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(OUTPUT))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMath(function)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(INPUT)))],
                        return_ty: tensor.clone(),
                    },
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: mir(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, role, access, local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(f32_ty),
        element_count: CELLS,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function_body.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            INPUT,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "math",
        function: &function_body,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect_err("the tensor math function is not lowered yet")
}

/// A not-yet refusal whose argument names the function by its source spelling.
fn assert_not_yet_naming(error: &LowerError, name: &str) {
    let LowerError::Unsupported { form, class } = error else {
        panic!("expected an unsupported form, got {error:?}");
    };
    assert_eq!(*class, RefusalClass::NotYet);
    assert!(
        form.contains(&format!("`{name}`")),
        "{name} not named in {form:?}"
    );
    let mut variant = name.to_owned();
    variant[..1].make_ascii_uppercase();
    assert!(
        !form.contains(&variant),
        "the Rust variant name `{variant}` leaked into the refusal: {form:?}"
    );
}

#[test]
fn scalar_math_expm1_and_log1p_are_refused_as_not_yet_gaps_by_name() {
    assert_not_yet_naming(&scalar_math_error(MirMathFunction::Expm1), "expm1");
    assert_not_yet_naming(&scalar_math_error(MirMathFunction::Log1p), "log1p");
}

#[test]
fn tensor_math_expm1_and_log1p_are_refused_as_not_yet_gaps_by_name() {
    assert_not_yet_naming(&tensor_math_error(MirMathFunction::Expm1), "expm1");
    assert_not_yet_naming(&tensor_math_error(MirMathFunction::Log1p), "log1p");
}
