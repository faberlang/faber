//! Positional (non-lane) indexed-view kernels with a second `mut` tensor output.
//!
//! A lane-form kernel may declare several `mut` outputs. These checks pin the positional
//! extension: a second `mut` output joins the ABI as an `extra_outputs` resource only when it
//! shares the primary output's element type and shape form with a statically known element
//! count; any other shape keeps the one-output refusal.

use super::*;
use crate::{MirBlock, MirBlockId, MirFunctionId, MirTerminator};
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

/// Resolve tensor types to device-handle device views, as the kernel ABI requires.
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

/// `functio(x: tf32[<dims>] , mut m: <output>, mut v: <extra>) → void`, with an empty body.
/// Every type is interned in `types`, the table `validation` later reads.
fn two_mut_output_kernel_function(
    types: &mut TypeTable,
    dims: u64,
    output_ty: MirType,
    extra_ty: MirType,
) -> MirFunction {
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(dims));
    let input_ty = MirType::semantic(types.tensor_with_shape(f32, shape));
    let vacuum_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let param = |local: u32, mode: MirParamMode, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span,
    };
    MirFunction {
        id: MirFunctionId(41),
        source: Some(DefId(41)),
        name: None,
        params: vec![
            param(0, MirParamMode::Owned, input_ty),
            param(1, MirParamMode::MutRef, output_ty),
            param(2, MirParamMode::MutRef, extra_ty),
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: vacuum_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

/// `tensor<f32, dims>`, with one literal axis per entry.
fn tensor_f32(types: &mut TypeTable, dims: &[u64]) -> MirType {
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let axes = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = match axes.as_slice() {
        [one] => *one,
        _ => types.intern_index(IndexExpr::Tuple(axes)),
    };
    MirType::semantic(types.tensor_with_shape(f32, shape))
}

#[test]
fn positional_indexed_view_kernel_binds_a_second_mut_output_of_the_same_domain() {
    let mut types = TypeTable::new();
    let tensor4 = tensor_f32(&mut types, &[4]);
    let function = two_mut_output_kernel_function(&mut types, 4, tensor4, tensor4);
    let validation = validation_with_device_tensor_layouts(&types);
    assert!(!is_lane_form(&function));

    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("two same-domain `mut` outputs bind as output and extra output");

    assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
    assert!(signature.extra_inputs.is_empty());
    assert_eq!(signature.output.source_local, Some(MirLocalId(1)));
    assert_eq!(signature.output.access, MirKernelResourceAccess::Write);
    assert_eq!(signature.extra_outputs.len(), 1);
    let extra = &signature.extra_outputs[0];
    assert_eq!(extra.source_local, Some(MirLocalId(2)));
    assert_eq!(extra.binding, 2);
    assert_eq!(extra.role, MirKernelResourceRole::Output);
    assert_eq!(extra.access, MirKernelResourceAccess::Write);
    assert_eq!(extra.element_ty, signature.output.element_ty);
    assert_eq!(extra.element_count, signature.output.element_count);
    assert_eq!(signature.output_resources().count(), 2);
}

#[test]
fn positional_indexed_view_kernel_refuses_a_second_mut_output_of_another_domain() {
    let mut types = TypeTable::new();
    let tensor4 = tensor_f32(&mut types, &[4]);
    // Same element count (4) but another shape: `[2, 2]` is not the domain of `[4]`.
    let tensor2x2 = tensor_f32(&mut types, &[2, 2]);
    let tensor3 = tensor_f32(&mut types, &[3]);
    let functions = [tensor2x2, tensor3]
        .map(|extra_ty| two_mut_output_kernel_function(&mut types, 4, tensor4, extra_ty));
    let validation = validation_with_device_tensor_layouts(&types);

    for function in functions {
        // No same-domain form applies, so the positional rule resumes and takes the last
        // parameter for the index: the pre-existing refusal, unchanged. Its identity is the
        // issue key `new` selects for `ERR_KERNEL_INDEX_U32`, not the prose.
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("a differing domain admits no multi-output kernel");
        assert_eq!(
            error.issue,
            MirAbiError::new(crate::abi::error::ERR_KERNEL_INDEX_U32).issue
        );
    }
}
