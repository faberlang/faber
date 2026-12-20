//! Focused checks for indexed-view count admission: a literal empty domain is
//! admitted only for the whole-tensor elementwise output form, never for a
//! lane-form kernel whose body merely carries an elementwise-looking statement.

use super::{IndexedViewKernelContext, MirKernelSignature};
use crate::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirIntrinsic, MirLayoutKind, MirLiftOp,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
};
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

/// Device-handle layouts for every interned tensor, so tensor parameters
/// resolve to device views the kernel ABI admits.
fn validation_with_device_tensor_layouts(types: &TypeTable) -> MirValidationContext<'_> {
    let mut validation = MirValidationContext::new(types);
    for index in 0..types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = TypeId(index as u32);
        let Ok(layout) = validation.layouts.layout_for_type(MirType::semantic(ty)) else {
            continue;
        };
        let MirLayoutKind::DeviceView(view) = layout.kind else {
            continue;
        };
        let mut handle = crate::MirDeviceViewLayout::device_handle_row_major(
            crate::MirScalarLayout::F32,
            view.rank,
        );
        handle.element = view.element;
        validation
            .layouts
            .set_type_layout(ty, MirLayoutKind::DeviceView(handle));
    }
    validation
}

/// `functio k(tf32[extent] a, mut tf32[extent] out) -> vacua` whose body
/// carries one elementwise statement (`TensorLift(Add)`), with `lane_ty`
/// selecting a trailing `Lane` builtin parameter for the lane form.
fn elementwise_output_function(
    tensor: MirType,
    void_ty: MirType,
    lane_ty: Option<MirType>,
) -> MirFunction {
    let mut params = vec![
        MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor,
            mode: MirParamMode::Owned,
            span: Span::default(),
        },
        MirParam {
            local: MirLocalId(1),
            name: None,
            ty: tensor,
            mode: MirParamMode::MutRef,
            span: Span::default(),
        },
    ];
    if let Some(lane_ty) = lane_ty {
        params.push(MirParam {
            local: MirLocalId(2),
            name: None,
            ty: lane_ty,
            mode: MirParamMode::Lane,
            span: Span::default(),
        });
    }
    MirFunction {
        id: MirFunctionId(10),
        source: Some(DefId(10)),
        name: None,
        params,
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorLift(MirLiftOp::Add),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: tensor,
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
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

/// A literal `[extent]` f32 tensor type and the vacuum return, from one table.
fn fixture(extent: u64) -> (TypeTable, MirType, MirType, MirType) {
    let mut types = TypeTable::new();
    let tensor = {
        let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let shape = types.intern_index(IndexExpr::Literal(extent));
        MirType::semantic(types.tensor_with_shape(f32, shape))
    };
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    (types, tensor, void_ty, u32_ty)
}

#[test]
fn elementwise_output_form_admits_literal_empty_tensors() {
    // A whole-tensor elementwise output kernel over literal `tf32[0]` tensors
    // is admitted: the count is zero and every lane guards against the empty
    // domain before any read.
    let (types, zero, void_ty, _) = fixture(0);
    let validation = validation_with_device_tensor_layouts(&types);
    let function = elementwise_output_function(zero, void_ty, None);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("an elementwise output kernel over literal empty tensors");

    assert_eq!(signature.input.element_count, 0);
    assert_eq!(signature.output.element_count, 0);
    assert!(signature.extra_inputs.is_empty());
    assert!(signature.extra_outputs.is_empty());
}

#[test]
fn elementwise_output_form_keeps_nonempty_counts() {
    // Control for the admission above: the same form over `tf32[4]` keeps the
    // ordinary counts.
    let (types, four, void_ty, _) = fixture(4);
    let validation = validation_with_device_tensor_layouts(&types);
    let function = elementwise_output_function(four, void_ty, None);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("an elementwise output kernel over nonempty tensors");

    assert_eq!(signature.input.element_count, 4);
    assert_eq!(signature.output.element_count, 4);
}

#[test]
fn lane_form_kernel_with_elementwise_body_refuses_literal_empty_tensors() {
    // `elementwise_output` is also true for a lane-form kernel carrying a
    // tensor lift, but such a kernel reads at fixed lane coordinates with no
    // domain guard, so it must not admit an empty count. No dispatch path
    // reaches the constructor with `index: None` on a lane-form function
    // today; drive it directly to pin the admission gate itself.
    let (types, zero, void_ty, u32_ty) = fixture(0);
    let validation = validation_with_device_tensor_layouts(&types);
    let function = elementwise_output_function(zero, void_ty, Some(u32_ty));
    let inputs = vec![function.params[0].clone()];
    let context = IndexedViewKernelContext {
        validation: &validation,
        builtin_inputs: Vec::new(),
        interner: None,
        allow_host_owned_tensor_entry: false,
        allow_empty_lane: false,
        output_position: 1,
        extra_output_positions: Vec::new(),
    };
    let error = MirKernelSignature::multi_input_indexed_view_kernel(
        &function,
        &inputs,
        &function.params[1],
        &[],
        None,
        context,
    )
    .expect_err("a lane-form kernel reads at fixed coordinates and must not admit empty counts");
    assert_eq!(error.issue, "mir_kernel_tensor_zero_extent");
}

#[test]
fn lane_form_kernel_with_elementwise_body_keeps_nonempty_counts() {
    // Control: the same lane-form elementwise-looking kernel over `tf32[4]`
    // keeps its ordinary fixed-coordinate counts.
    let (types, four, void_ty, u32_ty) = fixture(4);
    let validation = validation_with_device_tensor_layouts(&types);
    let function = elementwise_output_function(four, void_ty, Some(u32_ty));
    let inputs = vec![function.params[0].clone()];
    let context = IndexedViewKernelContext {
        validation: &validation,
        builtin_inputs: Vec::new(),
        interner: None,
        allow_host_owned_tensor_entry: false,
        allow_empty_lane: false,
        output_position: 1,
        extra_output_positions: Vec::new(),
    };
    let signature = MirKernelSignature::multi_input_indexed_view_kernel(
        &function,
        &inputs,
        &function.params[1],
        &[],
        None,
        context,
    )
    .expect("a lane-form kernel over nonempty tensors keeps its counts");

    assert_eq!(signature.input.element_count, 4);
    assert_eq!(signature.output.element_count, 4);
}
