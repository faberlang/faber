//! Focused checks for target-neutral kernel signatures, resource reflection, and launch contracts.

use super::*;

#[test]
fn struct_parameter_retains_reflection_and_wire_spelling() {
    let kind = MirKernelResourceKind::StructParam { size_bytes: 16 };
    assert_eq!(kind.spelling(), "genus-param");
    let encoded = serde_json::to_value(kind).expect("encode");
    assert_eq!(
        encoded,
        serde_json::json!({"GenusParam": {"size_bytes": 16}})
    );
    assert_eq!(
        serde_json::from_value::<MirKernelResourceKind>(encoded).expect("decode"),
        kind
    );
}
use crate::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLayoutKind, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
    MirRuntimeCall, MirScalarLayout, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind,
};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn family_marker_function(op: Option<MirCollectionOp>) -> MirFunction {
    let ty = MirType::semantic(TypeId(0));
    let mut function = scalar_kernel_function(ty);
    if let Some(op) = op {
        function.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(op),
                    args: Vec::new(),
                    return_ty: ty,
                },
            },
            span: Span::default(),
        });
    }
    function
}

#[test]
fn launch_geometry_authority_pins_dispatch_families() {
    let cases = [
        (
            "reduction",
            Some(MirCollectionOp::Sum),
            MirKernelDispatchSize {
                x: 8192,
                y: 1,
                z: 1,
            },
            MirWorkgroupSize { x: 256, y: 1, z: 1 },
            MirKernelWorkgroupCount { x: 32, y: 1, z: 1 },
        ),
        (
            "matmul",
            Some(MirCollectionOp::TensorMatMul),
            MirKernelDispatchSize { x: 2, y: 2, z: 1 },
            MirWorkgroupSize { x: 8, y: 8, z: 1 },
            MirKernelWorkgroupCount { x: 2, y: 2, z: 1 },
        ),
        (
            "elementwise",
            None,
            MirKernelDispatchSize {
                x: 4097,
                y: 1,
                z: 1,
            },
            MirWorkgroupSize { x: 1, y: 1, z: 1 },
            MirKernelWorkgroupCount {
                x: 4097,
                y: 1,
                z: 1,
            },
        ),
    ];

    for (family, op, dispatch_size, effective, expected) in cases {
        let actual = launch_geometry(&family_marker_function(op), dispatch_size, effective);
        assert_eq!(actual, expected, "{family} launch geometry");
    }
}

#[test]
fn unary_byte_vector_params_keep_count_one_packed_abi_widths() {
    for (width, expected_layout) in [
        (NumericWidth::U8, MirScalarLayout::U8),
        (NumericWidth::I8, MirScalarLayout::I8),
    ] {
        let mut types = TypeTable::new();
        let lane = types.sized_numeric(Primitive::Int, width);
        let vector_width = types.intern_index(IndexExpr::Literal(4));
        let vector = types.vector_with_width(lane, vector_width);
        let result = types.sized_numeric(
            Primitive::Int,
            if width == NumericWidth::U8 {
                NumericWidth::U32
            } else {
                NumericWidth::I32
            },
        );
        let vector_ty = MirType::semantic(vector);
        let mut function = scalar_kernel_function(vector_ty);
        function.return_ty = MirType::semantic(result);
        let validation = MirValidationContext::new(&types);

        let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect("one vector parameter synthesizes the return-buffer ABI");
        assert_eq!(signature.input.element_ty, vector_ty);
        assert_eq!(signature.input.element_count, 1);
        assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
        assert_eq!(signature.output.element_ty, MirType::semantic(result));
        assert_eq!(signature.output.element_count, 1);

        let reflection =
            MirKernelReflection::from_signature("unary_vector", &signature, &validation)
                .expect("vector parameter reflects");
        assert_eq!(reflection.resources[0].element_layout, expected_layout);
        assert_eq!(reflection.resources[0].element_byte_width, 4);
        assert_eq!(reflection.resources[0].buffer_byte_len, 4);
    }
}

/// One-param scalar kernel: `functio add_one(x: f32) -> f32 { x }`.
fn scalar_kernel_function(ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(9)),
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

#[test]
fn scalar_shaped_kernel_carries_runtime_extent_in_launch_plan() {
    // U2 (DONE_WHEN d): a scalar-shaped kernel (static IO element count 1)
    // carries a RuntimeExtent resource appended to extra_inputs, and the
    // launch plan enumerates it with the next-free binding.
    let mut types = TypeTable::new();
    // The extent channel requires `number<u32>` to exist in the frozen
    // table (signature.rs `maybe_append_runtime_extent`); the registration
    // side effect is the point, not the returned id.
    let _extent_count_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let validation = MirValidationContext::new(&types);
    let function = scalar_kernel_function(ty);
    let signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    // Constructor wiring: input=0, output=1, extent=2 (next free binding).
    let extent = signature
        .runtime_extent()
        .expect("scalar kernel carries a runtime extent");
    assert_eq!(extent.kind, MirKernelResourceKind::RuntimeExtent);
    assert_eq!(extent.binding, 2);
    assert_eq!(extent.group, DEFAULT_KERNEL_RESOURCE_GROUP);
    assert_eq!(extent.role, MirKernelResourceRole::Input);
    assert_eq!(extent.access, MirKernelResourceAccess::Read);
    assert_eq!(extent.element_count, 1);
    assert_eq!(extent.source_local, None);
    assert_eq!(extent.source_name.as_deref(), Some("runtime_extent"));

    // Reflection enumerates the extent resource. `resources()` iterates
    // input → extra_inputs (the extent) → output, so the extent is at
    // index 1 in the reflection list.
    let reflection = MirKernelReflection::from_signature("add_one", &signature, &validation)
        .expect("reflection");
    assert_eq!(reflection.resources.len(), 3);
    assert_eq!(
        reflection.resources[1].kind,
        MirKernelResourceKind::RuntimeExtent
    );
    assert_eq!(reflection.resources[1].binding, 2);
    assert_eq!(reflection.resources[1].element_layout, MirScalarLayout::U32);
    assert_eq!(reflection.resources[1].element_byte_width, 4);
    assert_eq!(reflection.resources[1].buffer_byte_len, 4);

    // Launch plan enumerates the extent with its binding (L3: no parallel
    // field — it flows through the positional allocator).
    let launch = reflection.launch_plan();
    assert_eq!(launch.bind_groups.len(), 1);
    let bindings = &launch.bind_groups[0].bindings;
    assert_eq!(bindings.len(), 3);
    assert_eq!(bindings[2].binding, 2);
    assert_eq!(bindings[2].kind, MirKernelResourceKind::RuntimeExtent);
    assert_eq!(bindings[2].element_count, 1);
    assert_eq!(bindings[2].buffer_byte_len, 4);
    assert_eq!(bindings[2].source_name.as_deref(), Some("runtime_extent"));

    // dispatch_size remains the static shape hint (U2 done_when e).
    assert_eq!(signature.dispatch_size.x, 1);
}

#[test]
fn multi_element_shape_has_no_runtime_extent() {
    // U2 non-goals: statically-known multi-element shapes keep the static
    // limit — no extent resource.
    let mut types = TypeTable::new();
    let element_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty,
            element_count: 4,
            source_local: Some(MirLocalId(0)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: Vec::new(),
        output: MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty,
            element_count: 4,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 4, y: 1, z: 1 },
    };
    assert!(signature.runtime_extent().is_none());
    // Static-axis fallback still drives the guard limit.
    assert_eq!(
        signature.oob_guard_limit(MirKernelBuiltin::GlobalInvocationX),
        4
    );
}

/// Build a `MirValidationContext` with device-tensor layouts so tensor
/// types resolve to device-handle device views (the kernel ABI requires
/// the device locus; mirrors the radix crate's `test_support` helper).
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

/// Two-param tensor kernel: `functio addita(tf32[4] a, tf32[4] b) -> tf32[4]`.
fn multi_input_return_kernel_function(
    a_ty: MirType,
    b_ty: MirType,
    return_ty: MirType,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(10),
        source: Some(DefId(12)),
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: a_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: b_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

#[test]
fn read_only_multi_input_vacuum_kernel_synthesizes_input_only_signature() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32, shape));
    let vacuum_ty = MirType::semantic(types.primitive(Primitive::Void));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = multi_input_return_kernel_function(tensor_ty, tensor_ty, vacuum_ty);

    let signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    assert_eq!(signature.input.binding, 0);
    assert_eq!(signature.input.role, MirKernelResourceRole::Input);
    assert_eq!(signature.input.access, MirKernelResourceAccess::Read);
    assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(signature.extra_inputs.len(), 1);
    assert_eq!(signature.extra_inputs[0].binding, 1);
    assert_eq!(
        signature.extra_inputs[0].access,
        MirKernelResourceAccess::Read
    );
    assert_eq!(signature.extra_inputs[0].source_local, Some(MirLocalId(1)));
    assert_eq!(
        signature.resources().count(),
        2,
        "the vacuous output alias of the first input adds no resource slot"
    );
    assert_eq!(signature.output.binding, signature.input.binding);
    assert_eq!(signature.output.access, MirKernelResourceAccess::Read);
}

#[test]
fn multi_input_return_buffer_kernel_synthesizes_signature() {
    // C3-a: `addita(tf32[4] a, tf32[4] b) -> tf32[4]` matches the new
    // multi-input return-buffer arm instead of the fallthrough — one
    // input resource per param plus one output buffer, equal element
    // counts enforced.
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let element_ty = MirType::semantic(f32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32, shape));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = multi_input_return_kernel_function(tensor_ty, tensor_ty, tensor_ty);
    let signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    assert_eq!(signature.input.binding, 0);
    assert_eq!(signature.input.role, MirKernelResourceRole::Input);
    assert_eq!(signature.input.access, MirKernelResourceAccess::Read);
    assert_eq!(signature.input.element_ty, element_ty);
    assert_eq!(signature.input.element_count, 4);
    assert_eq!(signature.extra_inputs.len(), 1);
    assert_eq!(signature.extra_inputs[0].binding, 1);
    assert_eq!(signature.extra_inputs[0].role, MirKernelResourceRole::Input);
    assert_eq!(
        signature.extra_inputs[0].access,
        MirKernelResourceAccess::Read
    );
    assert_eq!(signature.extra_inputs[0].element_ty, element_ty);
    assert_eq!(signature.extra_inputs[0].element_count, 4);
    assert_eq!(signature.output.binding, 2);
    assert_eq!(signature.output.role, MirKernelResourceRole::Output);
    assert_eq!(signature.output.access, MirKernelResourceAccess::Write);
    assert_eq!(signature.output.element_ty, element_ty);
    assert_eq!(signature.output.element_count, 4);
    assert_eq!(
        (
            signature.dispatch_size.x,
            signature.dispatch_size.y,
            signature.dispatch_size.z
        ),
        (4, 1, 1)
    );
    // Statically-known multi-element shape keeps the static limit — no
    // runtime-extent channel (U2 non-goals).
    assert!(signature.runtime_extent().is_none());
}

#[test]
fn mutable_multi_input_scalar_return_keeps_state_readwrite_and_other_inputs_readonly() {
    let mut types = TypeTable::new();
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let scalar_ty = MirType::semantic(u64_ty);
    let shape = types.intern_index(IndexExpr::Literal(1));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(u64_ty, shape));
    let validation = validation_with_device_tensor_layouts(&types);
    let mut function = multi_input_return_kernel_function(tensor_ty, tensor_ty, scalar_ty);
    function.params[0].mode = MirParamMode::MutRef;
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::UInt(17))));

    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("mut tensor state and read-only input may return a scalar");

    assert_eq!(signature.input.access, MirKernelResourceAccess::ReadWrite);
    assert_eq!(signature.extra_inputs.len(), 1);
    assert_eq!(
        signature.extra_inputs[0].access,
        MirKernelResourceAccess::Read
    );
    assert_eq!(signature.output.access, MirKernelResourceAccess::Write);
}

#[test]
fn vec3_f32_tensor_resource_reflection_uses_twelve_bytes_per_element() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let width3 = types.intern_index(IndexExpr::Literal(3));
    let vector_ty = types.vector_with_width(f32_ty, width3);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(vector_ty, extent));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = scalar_kernel_function(tensor_ty);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("tensor<vector<f32, 3>> is a device resource");
    let reflection = MirKernelReflection::from_signature("vec3", &signature, &validation)
        .expect("vec3 resource reflects");
    let resource = &reflection.resources[0];
    assert_eq!(resource.element_byte_width, 12);
    assert_eq!(resource.element_count, 4);
    assert_eq!(resource.buffer_byte_len, 48);
}

#[test]
fn single_input_scalar_return_kernel_synthesizes_single_invocation_signature() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let scalar_ty = MirType::semantic(f32);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32, shape));
    let validation = validation_with_device_tensor_layouts(&types);
    let mut function = scalar_kernel_function(scalar_ty);
    function.params[0].ty = tensor_ty;
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Float(0.0))));
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("one tensor input uses the same scalar-return ABI as multiple inputs");

    assert_eq!(signature.input.element_ty, scalar_ty);
    assert_eq!(signature.input.element_count, 3);
    assert_eq!(signature.input.binding, 0);
    assert_eq!(signature.input.access, MirKernelResourceAccess::Read);
    assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(signature.extra_inputs.len(), 0);
    assert_eq!(signature.output.element_ty, scalar_ty);
    assert_eq!(signature.output.element_count, 1);
    assert_eq!(signature.output.binding, 1);
    assert_eq!(signature.output.access, MirKernelResourceAccess::Write);
    assert_eq!(signature.workgroup, MirWorkgroupSize { x: 1, y: 1, z: 1 });
    assert_eq!(
        signature.dispatch_size,
        MirKernelDispatchSize { x: 1, y: 1, z: 1 }
    );

    let reflection = MirKernelReflection::from_signature("scalar_result", &signature, &validation)
        .expect("the full input and scalar output reflect independently");
    assert_eq!(reflection.resources.len(), 2);
    assert_eq!(reflection.resources[0].buffer_byte_len, 12);
    assert_eq!(reflection.resources[1].buffer_byte_len, 4);
    assert_eq!(
        reflection.workgroup_count,
        MirKernelWorkgroupCount { x: 1, y: 1, z: 1 }
    );
}

#[test]
fn u32_scalar_return_kernel_has_one_cell_result() {
    let mut types = TypeTable::new();
    let u32_type = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let scalar_ty = MirType::semantic(u32_type);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(u32_type, shape));
    let validation = validation_with_device_tensor_layouts(&types);
    let mut function = scalar_kernel_function(scalar_ty);
    function.params[0].ty = tensor_ty;
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::UInt(7))));
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("u32 scalar result has a device ABI");
    assert_eq!(signature.output.element_ty, scalar_ty);
    assert_eq!(signature.output.element_count, 1);
    assert_eq!(signature.output.access, MirKernelResourceAccess::Write);
    assert_eq!(signature.output.source_local, None);
    let reflection = MirKernelReflection::from_signature("u32_result", &signature, &validation)
        .expect("u32 result reflects");
    assert_eq!(reflection.resources[1].buffer_byte_len, 4);
}

#[test]
fn mutable_single_input_scalar_return_kernel_preserves_readwrite_state_access() {
    let mut types = TypeTable::new();
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let scalar_ty = MirType::semantic(u64_ty);
    let shape = types.intern_index(IndexExpr::Literal(1));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(u64_ty, shape));
    let validation = validation_with_device_tensor_layouts(&types);
    let mut function = scalar_kernel_function(scalar_ty);
    function.params[0].ty = tensor_ty;
    function.params[0].mode = MirParamMode::MutRef;
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::UInt(17))));

    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("mut tensor input with scalar return has a read-write state resource");

    assert_eq!(signature.input.role, MirKernelResourceRole::Input);
    assert_eq!(signature.input.access, MirKernelResourceAccess::ReadWrite);
    assert_eq!(signature.input.element_ty, scalar_ty);
    assert_eq!(signature.input.element_count, 1);
    assert_eq!(signature.output.access, MirKernelResourceAccess::Write);
    assert_eq!(signature.output.element_ty, scalar_ty);
    assert_eq!(signature.output.element_count, 1);
}

#[test]
fn single_input_scalar_return_kernel_rejects_mismatched_element_types() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32, shape));
    let validation = validation_with_device_tensor_layouts(&types);
    let mut function = scalar_kernel_function(MirType::semantic(f64));
    function.params[0].ty = tensor_ty;
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Float(0.0))));
    let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("scalar returns still require matching tensor element types");

    assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
}

#[test]
fn single_input_return_buffer_kernel_does_not_treat_singleton_tensor_as_scalar() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape3 = types.intern_index(IndexExpr::Literal(3));
    let shape1 = types.intern_index(IndexExpr::Literal(1));
    let tensor3 = MirType::semantic(types.tensor_with_shape(f32, shape3));
    let tensor1 = MirType::semantic(types.tensor_with_shape(f32, shape1));
    let validation = validation_with_device_tensor_layouts(&types);
    let mut function = scalar_kernel_function(tensor3);
    function.return_ty = tensor1;
    let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("a one-element tensor return retains the tensor equality law");

    assert_eq!(error.issue, "mir_abi_error");
}

#[test]
fn multi_input_scalar_return_kernel_synthesizes_single_invocation_signature() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let scalar_ty = MirType::semantic(f32);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32, shape));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = multi_input_return_kernel_function(tensor_ty, tensor_ty, scalar_ty);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("scalar result uses the one-invocation return-buffer ABI");

    assert_eq!(signature.input.element_ty, scalar_ty);
    assert_eq!(signature.input.element_count, 3);
    assert_eq!(signature.input.binding, 0);
    assert_eq!(signature.extra_inputs.len(), 1);
    assert_eq!(signature.extra_inputs[0].element_ty, scalar_ty);
    assert_eq!(signature.extra_inputs[0].element_count, 3);
    assert_eq!(signature.extra_inputs[0].binding, 1);
    assert_eq!(signature.output.element_ty, scalar_ty);
    assert_eq!(signature.output.element_count, 1);
    assert_eq!(signature.output.binding, 2);
    assert_eq!(
        signature.dispatch_size,
        MirKernelDispatchSize { x: 1, y: 1, z: 1 }
    );
}

#[test]
fn multi_input_return_buffer_kernel_refuses_zero_extent_output() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let tensor_zero = MirType::semantic(types.tensor_with_shape(f32, zero));
    let scalar = MirType::semantic(f32);
    let validation = validation_with_device_tensor_layouts(&types);
    let function = multi_input_return_kernel_function(scalar, scalar, tensor_zero);

    let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("zero-extent outputs remain outside the storage-buffer ABI");
    assert_eq!(error.issue, "mir_kernel_tensor_zero_extent");
}

#[test]
fn multi_input_return_buffer_kernel_rejects_mismatched_counts() {
    // C3-a: mismatched element counts reject with the equality law's
    // error instead of silently producing a mismatched-shape signature.
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape4 = types.intern_index(IndexExpr::Literal(4));
    let shape8 = types.intern_index(IndexExpr::Literal(8));
    let tensor4 = MirType::semantic(types.tensor_with_shape(f32, shape4));
    let tensor8 = MirType::semantic(types.tensor_with_shape(f32, shape8));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = multi_input_return_kernel_function(tensor4, tensor8, tensor4);
    let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("mismatched element counts should reject");

    assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
}

/// Result-tuple kernel function:
/// `functio backward(tf32[4] x, tf32[4] w) → (tf32[4] gx, tf32[4] gw)`.
fn result_tuple_kernel_function(input_ty: MirType, tuple_return_ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(11),
        source: Some(DefId(13)),
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: input_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: input_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: tuple_return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

#[test]
fn result_tuple_kernel_synthesizes_multi_output_signature() {
    // S3-A1 done_when 1: a multi-output kernel signature (2+ outputs and
    // an accumulation-buffer resource) validates through the ABI contract
    // resolver and the plan pass.
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let element_ty = MirType::semantic(f32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_id = types.tensor_with_shape(f32, shape);
    let tensor_ty = MirType::semantic(tensor_id);
    let tuple_return_ty = MirType::semantic(types.intern(Type::Tuple(vec![tensor_id, tensor_id])));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = result_tuple_kernel_function(tensor_ty, tuple_return_ty);
    let mut signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    // Two inputs (bindings 0, 1); two DISTINCT outputs (bindings 2, 3).
    assert_eq!(signature.input.binding, 0);
    assert_eq!(signature.extra_inputs.len(), 1);
    assert_eq!(signature.output.binding, 2);
    assert_eq!(signature.output.role, MirKernelResourceRole::Output);
    assert_eq!(signature.output.access, MirKernelResourceAccess::Write);
    assert_eq!(signature.output.element_ty, element_ty);
    assert_eq!(signature.output.element_count, 4);
    assert_eq!(signature.extra_outputs.len(), 1);
    assert_eq!(signature.extra_outputs[0].binding, 3);
    assert_eq!(
        signature.extra_outputs[0].role,
        MirKernelResourceRole::Output
    );
    assert_eq!(
        signature.extra_outputs[0].access,
        MirKernelResourceAccess::Write
    );
    assert_eq!(signature.extra_outputs[0].element_ty, element_ty);
    assert_eq!(signature.extra_outputs[0].element_count, 4);
    assert_eq!(signature.output_resources().count(), 2);

    // Attach an accumulation-buffer resource (S3-A1): read-write device
    // state bound after the outputs.
    signature.push_accumulation_buffer(MirKernelResource {
        group: 0,
        binding: 4,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::ReadWrite,
        element_ty,
        element_count: 4,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    });
    assert_eq!(signature.accumulation_buffers.len(), 1);
    assert_eq!(signature.accumulation_buffers[0].binding, 4);

    // resources() sees both inputs + both outputs + the accumulation
    // buffer (five storage buffers in binding order).
    assert_eq!(signature.resources().count(), 5);
}

#[test]
fn result_tuple_gradient_outputs_bind_distinct_slots() {
    // S3-A1 done_when 2: the two gradient outputs of a companion's
    // (grad_x, grad_w) tuple bind to DISTINCT output slots — never a
    // shared slot, so each gradient lands in its own device buffer.
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_id = types.tensor_with_shape(f32, shape);
    let tensor_ty = MirType::semantic(tensor_id);
    let tuple_return_ty = MirType::semantic(types.intern(Type::Tuple(vec![tensor_id, tensor_id])));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = result_tuple_kernel_function(tensor_ty, tuple_return_ty);
    let signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    let outputs: Vec<_> = signature.output_resources().collect();
    assert_eq!(outputs.len(), 2);
    assert_ne!(
        outputs[0].binding, outputs[1].binding,
        "two gradient outputs must bind to distinct output slots"
    );
    assert_eq!(outputs[0].binding, 2);
    assert_eq!(outputs[1].binding, 3);
}

#[test]
fn result_tuple_outputs_are_separate_resources_not_an_aggregate() {
    // S3-A1 done_when 3: tuple outputs become SEPARATE output resources,
    // so no kernel value carries an aggregate type — the Metal emitter's
    // non-ordered aggregate rejection ("kernel tuple construct spread") is
    // unreachable through the multi-output ABI.
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let element_ty = MirType::semantic(f32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_id = types.tensor_with_shape(f32, shape);
    let tensor_ty = MirType::semantic(tensor_id);
    let tuple_return_ty = MirType::semantic(types.intern(Type::Tuple(vec![tensor_id, tensor_id])));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = result_tuple_kernel_function(tensor_ty, tuple_return_ty);
    let signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    for output in signature.output_resources() {
        // Each output's element type resolves to a SCALAR layout (f32),
        // never an aggregate — the tuple return was split into separate
        // per-slot resources at the ABI boundary.
        assert_eq!(output.element_ty, element_ty);
        let layout = validation
            .layouts
            .layout_for_type(output.element_ty)
            .expect("output element type resolves");
        assert!(
            matches!(layout.kind, MirLayoutKind::Scalar(_)),
            "an output's element type must be a scalar, not an aggregate: {layout:?}"
        );
    }
}

/// R6 (P1): heterogeneous result-tuple outputs `[2]` and `[4]` — the
/// dispatch is the UNION (max = 4) of the per-output extents, never the
/// first output's count (2) alone; per-output extents are recorded in
/// binding order for the emitters' per-output guards.
#[test]
fn result_tuple_unequal_extents_dispatch_is_union_not_first_output() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape2 = types.intern_index(IndexExpr::Literal(2));
    let shape4 = types.intern_index(IndexExpr::Literal(4));
    let tensor2 = MirType::semantic(types.tensor_with_shape(f32, shape2));
    let tensor4 = MirType::semantic(types.tensor_with_shape(f32, shape4));
    let tuple_return_ty = MirType::semantic(types.intern(Type::Tuple(vec![
        tensor2.semantic_id(),
        tensor4.semantic_id(),
    ])));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = result_tuple_kernel_function(tensor2, tuple_return_ty);
    let signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    // The dispatch covers BOTH outputs — 4, not the first output's 2.
    assert_eq!(
        signature.dispatch_size.x, 4,
        "dispatch must cover every output extent, not the first output's count alone"
    );
}

/// R6 (P1): reversed order `[4]` then `[2]` — dispatch is still the
/// union (4); the per-output extents `[4, 2]` are what the emitters guard
/// with (threads 2..4 must not overrun the smaller buffer).
#[test]
fn result_tuple_unequal_extents_reverse_order_records_per_output_extents() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape2 = types.intern_index(IndexExpr::Literal(2));
    let shape4 = types.intern_index(IndexExpr::Literal(4));
    let tensor2 = MirType::semantic(types.tensor_with_shape(f32, shape2));
    let tensor4 = MirType::semantic(types.tensor_with_shape(f32, shape4));
    let tuple_return_ty = MirType::semantic(types.intern(Type::Tuple(vec![
        tensor4.semantic_id(),
        tensor2.semantic_id(),
    ])));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = result_tuple_kernel_function(tensor4, tuple_return_ty);
    let signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    assert_eq!(signature.dispatch_size.x, 4);
    assert_eq!(signature.output.element_count, 4);
    assert_eq!(signature.extra_outputs[0].element_count, 2);
}

/// S3-A5: the scalar-return reduction signature (the S3-B1 forward shape
/// `simple_loss(x, w) → f32` with `mean(mul(x, w))`) synthesizes the
/// indexed-view reduction contract: inputs x + w, output = the 4 partial
/// slots, workgroup 256, dispatch 1000 — and the plan pass derives the
/// tree-reduction recipe over that signature (the S3-A3 fail-closed
/// surface).
#[test]
fn reduction_scalar_return_kernel_synthesizes_indexed_view_signature() {
    let mut types = TypeTable::new();
    let function = mul_mean_scalar_return_function(&mut types, IndexExpr::Literal(1000));
    let validation = validation_with_device_tensor_layouts(&types);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("scalar-return reduction derives a signature");

    assert_eq!(signature.input.element_count, 1000);
    assert_eq!(signature.extra_inputs.len(), 1);
    assert_eq!(signature.extra_inputs[0].element_count, 1000);
    // Reduction contract: partials output, corrected workgroup/dispatch.
    assert_eq!(signature.workgroup.x, 256);
    assert_eq!(signature.workgroup.y, 1);
    assert_eq!(signature.dispatch_size.x, 1000);
    assert_eq!(signature.output.element_count, 4);
}

/// Rule 11: a run-time-length whole-tensor reduction resolves a contract, with the fixed
/// maximum workgroup width and marker counts, and that contract builds the same tree-reduction
/// plan geometry as the literal form. No arithmetic is done on the marker.
#[test]
fn runtime_length_reduction_resolves_the_tree_reduction_contract() {
    let mut types = TypeTable::new();
    let function = mul_mean_scalar_return_function(&mut types, IndexExpr::Unspecified);
    let validation = validation_with_device_tensor_layouts(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("a launch-bound length resolves a reduction contract");
    assert_eq!(
        contract,
        Some(CollectionOpContract::Reduction {
            length: RUNTIME_SHAPED_ELEMENT_COUNT,
            workgroup_x: 256,
            partials: RUNTIME_SHAPED_ELEMENT_COUNT,
        }),
        "a launch-bound length takes the fixed maximum workgroup and marker counts"
    );

    let signature = MirKernelSignature {
        function: function.id,
        input: MirKernelResource {
            group: DEFAULT_KERNEL_RESOURCE_GROUP,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32)),
            element_count: RUNTIME_SHAPED_ELEMENT_COUNT,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: Vec::new(),
        output: MirKernelResource {
            group: DEFAULT_KERNEL_RESOURCE_GROUP,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty: MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32)),
            element_count: RUNTIME_SHAPED_ELEMENT_COUNT,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: RUNTIME_SHAPED_ELEMENT_COUNT,
            y: 1,
            z: 1,
        },
    };
    assert_eq!(signature.workgroup.x, 256);
    assert_eq!(signature.dispatch_size.x, RUNTIME_SHAPED_ELEMENT_COUNT);
}

/// S3-B1 forward shape:
/// `functio simple_loss(tf32[1000] x, tf32[1000] w) → f32 {
///    sit tensor<f32,[1000]> product ← x.multiplica(w); redde product.media() }`.
fn mul_mean_scalar_return_function(types: &mut TypeTable, shape: IndexExpr) -> MirFunction {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(shape);
    let tensor_id = types.tensor_with_shape(f32_id, shape);
    let tensor_ty = MirType::semantic(tensor_id);
    let f32_ty = MirType::semantic(f32_id);
    let span = Span::default();
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(12)),
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: f32_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                // product = mul(x, w)
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            ],
                            return_ty: tensor_ty,
                        },
                    },
                    span,
                },
                // result = mean(product)
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMean),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                            return_ty: f32_ty,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(3),
                )))),
                span,
            },
            span,
        }],
        return_ty: f32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn result_tuple_errors_classify_to_specific_issue_tags() {
    // S3-A1 residual N1: the two result-tuple ABI errors classify to
    // their own issue tags instead of falling through to generic
    // `mir_abi_error`.
    let required = MirAbiError::new(ERR_KERNEL_RESULT_TUPLE_REQUIRED);
    assert_eq!(required.issue, "mir_kernel_result_tuple_required");
    let requires_input = MirAbiError::new(ERR_KERNEL_RESULT_TUPLE_REQUIRES_INPUT);
    assert_eq!(
        requires_input.issue,
        "mir_kernel_result_tuple_requires_input"
    );
}

/// Rank-2 transpose kernel shape (S5-U1):
/// `functio transpono(tf32[M,N] x) → tf32[N,M] {
///    sit tensor<f32,[N,M]> t ← transponi(x); redde t }`.
fn transpose_rank2_function(types: &mut TypeTable, dims: [u64; 2]) -> MirFunction {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f32_id, shape)));

    // The transposed `[N,M]` type (the destination / return).
    let out_dims = dims
        .iter()
        .rev()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let out_shape = types.intern_index(IndexExpr::Tuple(out_dims));
    let out_ty = MirType::semantic(types.intern(Type::Tensor(f32_id, out_shape)));

    let span = Span::default();
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(12)),
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: out_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: out_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: out_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn transpose_contract_resolves_rank2_dims() {
    // S5-U1 dispatch contract facts: the resolver reads the literal
    // rank-2 operand dims `[M,N]` off the tensor type.
    let mut types = TypeTable::new();
    let function = transpose_rank2_function(&mut types, [4, 4]);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("transpose facts resolve")
        .expect("transpose body carries a dispatch contract");
    assert_eq!(
        contract,
        CollectionOpContract::Transpose { m: 4, n: 4 },
        "the rank-2 transpose must resolve the M×N dispatch contract"
    );
}

#[test]
fn transpose_contract_accepts_runtime_rank2_and_batched_extents() {
    let mut types = TypeTable::new();
    let mut rank2 = transpose_rank2_function(&mut types, [4, 4]);
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let runtime_shape = |types: &mut TypeTable, rank: usize| {
        let dims = (0..rank)
            .map(|axis| {
                types.intern_index(IndexExpr::Runtime(
                    radix_types::RuntimeExtentId::ScalarParameter {
                        parameter: axis as u32,
                    },
                ))
            })
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(dims));
        MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
    };
    let rank2_ty = runtime_shape(&mut types, 2);
    rank2.params[0].ty = rank2_ty;
    rank2.locals[0].ty = rank2_ty;
    let rank3_ty = runtime_shape(&mut types, 3);
    let mut rank3 = batched_transpose_function(&mut types, &[2, 4, 4]);
    rank3.params[0].ty = rank3_ty;
    rank3.locals[0].ty = rank3_ty;
    let validation = MirValidationContext::new(&types);
    assert_eq!(
        collection_op_contract(&rank2, &validation).expect("runtime rank-2 resolves"),
        Some(CollectionOpContract::TransposeRuntime {
            rank: 2,
            axes: [None; 4],
        })
    );
    assert_eq!(
        collection_op_contract(&rank3, &validation).expect("runtime rank-3 resolves"),
        Some(CollectionOpContract::TransposeRuntime {
            rank: 3,
            axes: [None; 4],
        })
    );
}

#[test]
fn transpose_contract_accepts_zero_literal_axis_with_runtime_axis() {
    let mut types = TypeTable::new();
    let mut function = transpose_rank2_function(&mut types, [4, 4]);
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let runtime = types.intern_index(IndexExpr::Runtime(
        radix_types::RuntimeExtentId::ScalarParameter { parameter: 0 },
    ));
    let zero = types.intern_index(IndexExpr::Literal(0));
    let shape = types.intern_index(IndexExpr::Tuple(vec![runtime, zero]));
    let ty = MirType::semantic(types.intern(Type::Tensor(f32_id, shape)));
    function.params[0].ty = ty;
    function.locals[0].ty = ty;
    let validation = MirValidationContext::new(&types);
    assert_eq!(
        collection_op_contract(&function, &validation).unwrap(),
        Some(CollectionOpContract::TransposeRuntime {
            rank: 2,
            axes: [None, Some(0), None, None]
        })
    );
}

#[test]
fn transpose_contract_rejects_rank1_operand() {
    // A rank-1 operand has no `[M,N] → [N,M]` remap — typed diagnostic,
    // never a silent contract.
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f32_id, shape)));
    let span = Span::default();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: tensor_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: tensor_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let validation = MirValidationContext::new(&types);
    let error = collection_op_contract(&function, &validation)
        .expect_err("rank-1 transpose must fail the contract resolver");
    assert_eq!(
        error.issue, "mir_transpose_contract_rank_unsupported",
        "diagnostic must demand a rank-2 operand, got: {error:?}"
    );
}

/// A batched-transpose kernel function: one `TensorTranspose` over a
/// rank-3+ operand whose leading batch axes stay and trailing pair swaps
/// (U3 head-axis — the `[5,76,64] → [5,64,76]` K/Kᵀ shape).
fn batched_transpose_function(types: &mut TypeTable, dims: &[u64]) -> MirFunction {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let intern_dims = |types: &mut TypeTable, dims: &[u64]| {
        let dim_ids = dims
            .iter()
            .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
            .collect::<Vec<_>>();
        types.intern_index(IndexExpr::Tuple(dim_ids))
    };
    let in_shape = intern_dims(types, dims);
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f32_id, in_shape)));
    let mut out_dims = dims.to_vec();
    let last = out_dims.len() - 1;
    out_dims.swap(last - 1, last);
    let out_shape = intern_dims(types, &out_dims);
    let out_ty = MirType::semantic(types.intern(Type::Tensor(f32_id, out_shape)));
    let span = Span::default();
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(12)),
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: out_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: out_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: out_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn batched_transpose_contract_resolves_rank3_head_axes() {
    // U3 head-axis decode fixture: the rank-3 K view `[5,76,64]` resolves
    // the batched contract — batch 5 (leading axes), trailing [M,N] pair.
    let mut types = TypeTable::new();
    let function = batched_transpose_function(&mut types, &[5, 76, 64]);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("batched transpose facts resolve")
        .expect("batched transpose body carries a dispatch contract");
    assert_eq!(
        contract,
        CollectionOpContract::BatchedTranspose {
            batch: 5,
            m: 76,
            n: 64
        },
        "the rank-3 transpose must resolve the batched dispatch contract"
    );
}

#[test]
fn batched_transpose_contract_resolves_rank4_head_axes() {
    // A rank-4 operand folds BOTH leading axes into the batch (the same
    // law the softmax family admits).
    let mut types = TypeTable::new();
    let function = batched_transpose_function(&mut types, &[5, 3, 36, 64]);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("rank-4 batched transpose facts resolve")
        .expect("rank-4 batched transpose body carries a dispatch contract");
    assert_eq!(
        contract,
        CollectionOpContract::BatchedTranspose {
            batch: 15,
            m: 36,
            n: 64
        },
        "the rank-4 transpose must fold both leading axes into the batch"
    );
}

#[test]
fn batched_transpose_contract_rejects_rank5_operand() {
    // Rank 5+ stays closed at the typed rank gate (the device-view family
    // cap).
    let mut types = TypeTable::new();
    let function = batched_transpose_function(&mut types, &[2, 3, 4, 5, 6]);
    let validation = MirValidationContext::new(&types);
    let error = collection_op_contract(&function, &validation)
        .expect_err("rank-5 transpose must fail the contract resolver");
    assert_eq!(
        error.issue, "mir_transpose_contract_rank_unsupported",
        "diagnostic must name the closed rank gate, got: {error:?}"
    );
}

#[test]
fn transpose_signature_applies_elementwise_style_dispatch() {
    // S5-U1 apply arm: a square MLP 4×4 transpose kernel carries the
    // elementwise-style 1D contract — workgroup (64,1,1), dispatch
    // (M·N,1,1), input/output sized M·N. The generic return-buffer ABI
    // synthesis seeds the 1D shape; the contract correction applies the
    // transpose dispatch on top.
    let mut types = TypeTable::new();
    let element_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let function = transpose_rank2_function(&mut types, [4, 4]);
    let validation = validation_with_device_tensor_layouts(&types);

    // The generic base signature the return-buffer ABI seeds (workgroup
    // (1,1,1), 1D dispatch over the output element count).
    let mut signature = MirKernelSignature {
        function: function.id,
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty,
            element_count: 16,
            source_local: Some(MirLocalId(0)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: Vec::new(),
        output: MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty,
            element_count: 16,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 16, y: 1, z: 1 },
    };

    // `apply_collection_op_contract` corrects the generic 1D dispatch to
    // the transpose contract facts.
    apply_collection_op_contract(&function, &mut signature, &validation)
        .expect("transpose contract applies");
    assert_eq!(
        signature.workgroup,
        MirWorkgroupSize {
            x: crate::abi::kernel_vocabulary::TRANSPOSE_WORKGROUP_X,
            y: 1,
            z: 1,
        }
    );
    assert_eq!(
        signature.dispatch_size,
        MirKernelDispatchSize { x: 16, y: 1, z: 1 }
    );
    assert_eq!(signature.input.element_count, 16);
    assert_eq!(signature.output.element_count, 16);
    assert_eq!(signature.extra_inputs.len(), 0);
}

#[test]
fn return_buffer_kernel_applies_transpose_contract_for_rectangular_dims() {
    // S5-U1c: the single-input return-buffer ABI arm calls
    // `apply_collection_op_contract` itself, so a rectangular rank-2
    // transpose `[M,N] → [N,M]` (M ≠ N) synthesized through the full
    // `storage_buffer_kernel` path carries the transpose dispatch
    // contract (workgroup TRANSPOSE_WORKGROUP_X, dispatch M·N) instead of
    // the generic 1D contract — with input/output element counts equal to
    // the flat M·N.
    let mut types = TypeTable::new();
    let function = transpose_rank2_function(&mut types, [2, 3]);
    let validation = validation_with_device_tensor_layouts(&types);
    let signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    assert_eq!(
        signature.workgroup,
        MirWorkgroupSize {
            x: crate::abi::kernel_vocabulary::TRANSPOSE_WORKGROUP_X,
            y: 1,
            z: 1,
        },
        "the ABI must apply the transpose workgroup contract automatically"
    );
    assert_eq!(
        signature.dispatch_size,
        MirKernelDispatchSize { x: 6, y: 1, z: 1 },
        "the rectangular transpose [2,3] → [3,2] dispatches over M·N elements"
    );
    assert_eq!(signature.input.element_count, 6);
    assert_eq!(signature.output.element_count, 6);
}

#[test]
fn multi_input_return_buffer_kernel_keeps_plain_elementwise_contract() {
    // S5-U1c: a plain elementwise multi-input kernel (no collection op in
    // its body) is untouched by the contract application — the generic 1D
    // dispatch and (1,1,1) workgroup remain, and the extra-input count
    // still holds one per param.
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32, shape));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = multi_input_return_kernel_function(tensor_ty, tensor_ty, tensor_ty);
    let signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    assert_eq!(
        signature.workgroup,
        MirWorkgroupSize { x: 1, y: 1, z: 1 },
        "an elementwise multi-input kernel keeps the default workgroup"
    );
    assert_eq!(
        signature.dispatch_size,
        MirKernelDispatchSize { x: 4, y: 1, z: 1 },
        "an elementwise multi-input kernel keeps the generic 1D dispatch"
    );
    assert_eq!(signature.extra_inputs.len(), 1);
    assert_eq!(signature.extra_inputs[0].element_count, 4);
    assert_eq!(signature.output.element_count, 4);
}

#[test]
fn kernel_abi_admits_f64_scalar_over_f32_tensor_graph() {
    // The shared kernel ABI describes values and byte layouts; backends such
    // as Metal and WGSL apply their own f64 capability refusal.
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let f64_ty = MirType::semantic(f64);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_id = types.tensor_with_shape(f32, shape);
    let tensor_ty = MirType::semantic(tensor_id);
    let tuple_return_ty = MirType::semantic(types.intern(Type::Tuple(vec![tensor_id, tensor_id])));
    let vacuum_ty = MirType::semantic(types.primitive(Primitive::Void));
    let validation = validation_with_device_tensor_layouts(&types);

    let function = MirFunction {
        id: MirFunctionId(20),
        source: Some(DefId(20)),
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: vacuum_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(3),
                name: None,
                ty: f64_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: f64_ty,
                mutable: false,
                span: Span::default(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: tuple_return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };

    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("the shared ABI admits the f64 scalar resource");
    assert!(
        signature
            .resources()
            .any(|resource| resource.element_ty == f64_ty),
        "the ABI retains the f64 scalar resource"
    );
    assert_eq!(
        super::resource::kernel_element_byte_width(MirScalarLayout::F64).unwrap(),
        8
    );
}

#[test]
fn storage_buffer_limit_record_allows_wider_lane_and_keeps_metal_oracle() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32, shape));
    let span = Span::default();
    let params = (0..39)
        .map(|local| MirParam {
            local: MirLocalId(local),
            name: None,
            ty: tensor_ty,
            mode: MirParamMode::Owned,
            span,
        })
        .collect();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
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
        return_ty: tensor_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let validation = validation_with_device_tensor_layouts(&types);

    let metal_error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("the shared 31-buffer default must keep the fail-closed boundary");
    assert_eq!(metal_error.issue, "mir_kernel_storage_buffer_limit");

    let wide_lane = StorageBufferLimitRecord::new("wide-test", 64);
    let signature =
        MirKernelSignature::storage_buffer_kernel_with_limit(&function, &validation, wide_lane)
            .expect("a 64-buffer lane admits the whole 40-buffer signature");
    assert_eq!(
        signature
            .resources()
            .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
            .count(),
        40
    );
}

#[test]
fn storage_buffer_limit_records_phrase_default_and_lane_owned_wording() {
    // The established default records keep the shared wording; a lane-owned
    // record with another capacity names its lane.
    assert_eq!(
        DEFAULT_STORAGE_BUFFER_LIMIT.binding_limit_phrase(),
        "31-buffer binding maximum"
    );
    assert_eq!(
        METAL_STORAGE_BUFFER_LIMIT.binding_limit_phrase(),
        "31-buffer binding maximum"
    );
    assert_eq!(
        StorageBufferLimitRecord::new("wide-test", 64).binding_limit_phrase(),
        "64-buffer binding maximum for wide-test lane"
    );
}

#[test]
fn storage_buffer_limit_error_details_a_lane_owned_record() {
    let error = storage_buffer_limit_error(40, StorageBufferLimitRecord::new("wide-test", 64));
    assert_eq!(error.issue, "mir_kernel_storage_buffer_limit");
    assert_eq!(
        error.detail.as_deref(),
        Some("lane=wide-test max_storage_buffers=64")
    );
}

#[test]
fn kernel_abi_admits_f64_for_pure_scalar_kernel() {
    // A pure-scalar f64 kernel uses the same eight-byte scalar cell as any
    // native f64 device lane; target admission remains a separate check.
    let mut types = TypeTable::new();
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let f64_ty = MirType::semantic(f64);
    let validation = validation_with_device_tensor_layouts(&types);
    let function = scalar_kernel_function(f64_ty);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("the shared ABI admits a pure-scalar f64 kernel");
    assert_eq!(signature.input.element_ty, f64_ty);
    assert_eq!(signature.output.element_ty, f64_ty);
    assert_eq!(
        super::resource::kernel_element_byte_width(MirScalarLayout::F64).unwrap(),
        8
    );
}

#[test]
fn kernel_abi_admits_f64_device_tensor_cells() {
    let mut types = TypeTable::new();
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f64, shape));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = scalar_kernel_function(tensor_ty);

    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("the shared ABI transports f64 tensor cells");
    assert_eq!(signature.input.element_ty, MirType::semantic(f64));
    assert_eq!(signature.input.element_count, 4);
    assert_eq!(signature.output.element_ty, MirType::semantic(f64));
    assert_eq!(signature.output.element_count, 4);

    let reflection = MirKernelReflection::from_signature("f64_tensor", &signature, &validation)
        .expect("f64 tensor buffers reflect their native cell layout");
    assert_eq!(reflection.resources.len(), 2);
    for resource in &reflection.resources {
        assert_eq!(resource.element_layout, MirScalarLayout::F64);
        assert_eq!(resource.element_byte_width, 8);
        assert_eq!(resource.buffer_byte_len, 32);
    }
}

#[test]
fn kernel_abi_admits_i16_u16_device_tensor_cells() {
    for (width, layout) in [
        (NumericWidth::I16, MirScalarLayout::I16),
        (NumericWidth::U16, MirScalarLayout::U16),
    ] {
        let mut types = TypeTable::new();
        let element = types.sized_numeric(Primitive::Int, width);
        let shape = types.intern_index(IndexExpr::Literal(5));
        let tensor = MirType::semantic(types.tensor_with_shape(element, shape));
        let validation = validation_with_device_tensor_layouts(&types);
        let signature =
            MirKernelSignature::storage_buffer_kernel(&scalar_kernel_function(tensor), &validation)
                .expect("16-bit tensor ABI");
        let reflection = MirKernelReflection::from_signature("copy", &signature, &validation)
            .expect("16-bit tensor reflection");
        assert_eq!(reflection.resources.len(), 2);
        for resource in &reflection.resources {
            assert_eq!(resource.element_layout, layout);
            assert_eq!(resource.element_byte_width, 2);
            assert_eq!(resource.buffer_byte_len, 10);
        }
    }
}

/// Build a tensor-tensor `TensorAdd` kernel: `out = add(left, right)` with
/// the given left/right/result tensor types.
fn tensor_add_kernel(
    left_ty: MirType,
    right_ty: MirType,
    result_ty: MirType,
    left_local: MirLocalId,
    right_local: MirLocalId,
    result_local: MirLocalId,
) -> MirFunction {
    let span = Span::default();
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(9)),
        name: None,
        params: vec![
            MirParam {
                local: left_local,
                name: None,
                ty: left_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: right_local,
                name: None,
                ty: right_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(result_local)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                        args: vec![
                            MirOperand::Place(MirPlace::local(left_local)),
                            MirOperand::Place(MirPlace::local(right_local)),
                        ],
                        return_ty: result_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    result_local,
                )))),
                span,
            },
            span,
        }],
        return_ty: result_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

/// Tensor types for the S6-C2 rank-extension pair: `[2,8]`, `[8]`, `[2]`.
fn rank_extension_types(types: &mut TypeTable) -> (MirType, MirType, MirType, MirType) {
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim8 = types.intern_index(IndexExpr::Literal(8));
    let shape_b = types.intern_index(IndexExpr::Tuple(vec![dim8]));
    let shape_x = types.intern_index(IndexExpr::Tuple(vec![dim2, dim8]));
    let shape_tail_wrong = types.intern_index(IndexExpr::Tuple(vec![dim2]));
    (
        MirType::semantic(types.tensor_with_shape(f32, shape_x)),
        MirType::semantic(types.tensor_with_shape(f32, shape_b)),
        MirType::semantic(types.tensor_with_shape(f32, shape_tail_wrong)),
        f32_ty,
    )
}

/// S6-C2: the device ABI records the typed rank-extension broadcast fact for
/// a `[2,8]` + `[8]` tensor-tensor add (the `addita_bias` lowering).
#[test]
fn abi_records_rank_extension_broadcast_fact() {
    let mut types = TypeTable::new();
    let (x_ty, b_ty, _wrong_ty, _) = rank_extension_types(&mut types);
    let validation = MirValidationContext::new(&types);
    let function = tensor_add_kernel(
        x_ty,
        b_ty,
        x_ty,
        MirLocalId(0),
        MirLocalId(1),
        MirLocalId(2),
    );

    let fact = rank_extension_broadcast_fact(&function, &validation)
        .expect("the [2,8]+[8] pair must resolve")
        .expect("the kernel carries a broadcast fact");

    assert_eq!(fact.lhs_shape, vec![2, 8]);
    assert_eq!(fact.rhs_shape, vec![8]);
    assert_eq!(fact.result_shape, vec![2, 8]);
    assert_eq!(fact.declaration, MirBroadcastDeclaration::RankExtension);
}

/// S6-C2: a same-shape tensor-tensor add (the general `addita`) carries no
/// broadcast fact — the fact is only for rank-extension pairs.
#[test]
fn abi_records_no_fact_for_same_shape_add() {
    let mut types = TypeTable::new();
    let (x_ty, _, _, _) = rank_extension_types(&mut types);
    let validation = MirValidationContext::new(&types);
    let function = tensor_add_kernel(
        x_ty,
        x_ty,
        x_ty,
        MirLocalId(0),
        MirLocalId(1),
        MirLocalId(2),
    );

    let fact = rank_extension_broadcast_fact(&function, &validation).expect("no failure");
    assert!(fact.is_none(), "same-shape add carries no broadcast fact");
}

/// S6-C2: a tensor-tensor add whose shape pair is neither same-shape nor a
/// valid rank extension fails closed with a typed diagnostic (A3/A7 — the
/// fact cannot be recorded, so the kernel must not reach emission).
#[test]
fn abi_rejects_invalid_broadcast_pair_fail_closed() {
    let mut types = TypeTable::new();
    let (x_ty, _, wrong_tail_ty, _) = rank_extension_types(&mut types);
    // `[2,8]` + `[2]`: rank difference is one, but `[2]` is not the trailing
    // dims `[8]` — an invalid broadcast pair.
    let validation = MirValidationContext::new(&types);
    let function = tensor_add_kernel(
        x_ty,
        wrong_tail_ty,
        x_ty,
        MirLocalId(0),
        MirLocalId(1),
        MirLocalId(2),
    );

    let error = rank_extension_broadcast_fact(&function, &validation)
        .expect_err("an invalid broadcast pair must fail closed");

    assert_eq!(
        error.issue, "mir_broadcast_pair_not_rank_extension",
        "typed diagnostic expected, got: {error:?}"
    );
}

fn rank2_ty(types: &mut TypeTable, dims: [u64; 2]) -> MirType {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
}

fn packed_binary_function(
    types: &mut TypeTable,
    left_dims: [u64; 2],
    right_dims: [u64; 2],
    out_dims: [u64; 2],
    op: MirCollectionOp,
    layout_id: i64,
) -> MirFunction {
    let left = rank2_ty(types, left_dims);
    let right = rank2_ty(types, right_dims);
    let out = rank2_ty(types, out_dims);
    let span = Span::default();
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: left,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: right,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: left,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: right,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(op),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Constant(MirConstant::Int(layout_id)),
                        ],
                        return_ty: out,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: out,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn quantized_matmul_contract_resolves_q4k_layout() {
    let mut types = TypeTable::new();
    let function = packed_binary_function(
        &mut types,
        [8, 16],
        [16, 16],
        [8, 16],
        MirCollectionOp::TensorQuantizedMatMul,
        12,
    );
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("Q4_K facts resolve")
        .expect("Q4_K body carries a packed contract");
    assert_eq!(
        contract,
        CollectionOpContract::QuantizedMatMul {
            dispatch_x: 2,
            dispatch_y: 1,
            m: 8,
            k: 16,
            n: 16,
            layout: PackedStorageLayout::Q4_K,
        }
    );
}

#[test]
fn quantized_matmul_contract_resolves_m1_decode_dispatch() {
    // Lane-neutral shared statement (SAB-2): an M=1 quantized dispatch
    // exists with a single flat grid row — `ceil(N/8)` workgroups along x,
    // one row. The GEMV body and its thread geometry are per-lane recipe
    // facts (Metal states them in radix-kir-msl quantized_matmul emit);
    // ELP-02's lane admission map is the handoff.
    let mut types = TypeTable::new();
    let function = packed_binary_function(
        &mut types,
        [1, 16],
        [16, 16],
        [1, 16],
        MirCollectionOp::TensorQuantizedMatMul,
        12,
    );
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("M=1 Q4_K facts resolve")
        .expect("M=1 body carries a packed contract");
    assert_eq!(
        contract,
        CollectionOpContract::QuantizedMatMul {
            dispatch_x: 2,
            dispatch_y: 1,
            m: 1,
            k: 16,
            n: 16,
            layout: PackedStorageLayout::Q4_K,
        }
    );
}

#[test]
fn quantized_matmul_contract_rejects_unknown_layout() {
    let mut types = TypeTable::new();
    let function = packed_binary_function(
        &mut types,
        [8, 16],
        [16, 16],
        [8, 16],
        MirCollectionOp::TensorQuantizedMatMul,
        99,
    );
    let validation = MirValidationContext::new(&types);
    let error = collection_op_contract(&function, &validation)
        .expect_err("unknown GGML type id must fail closed");
    assert_eq!(
        error.issue, "mir_packed_layout_ggml_type_id_unsupported",
        "typed diagnostic expected, got: {error:?}"
    );
}

#[test]
fn packed_storage_layout_set_is_frozen_pending_removal() {
    // The packed layout set carries compression formats that leave the
    // compiler once measured Gradus replacements run within the campaign
    // bound. Until that removal the set is frozen: no new layout variant and
    // no new GGML type id. Pin every variant with its external id and a
    // sample of refused ids so an addition fails here instead of slipping in.
    let admitted: [(PackedStorageLayout, u32); 9] = [
        (PackedStorageLayout::F32, 0),
        (PackedStorageLayout::F16, 1),
        (PackedStorageLayout::Q5_0, 6),
        (PackedStorageLayout::Q8_0, 8),
        (PackedStorageLayout::Q4_K, 12),
        (PackedStorageLayout::Q5_K, 13),
        (PackedStorageLayout::Q6_K, 14),
        (PackedStorageLayout::Bf16, 30),
        (PackedStorageLayout::MXFP4, 39),
    ];
    for (layout, id) in admitted {
        assert_eq!(
            layout.ggml_type_id(),
            id,
            "{layout:?} must keep its GGML type id {id}"
        );
        assert_eq!(
            PackedStorageLayout::from_ggml_type_id(id),
            Some(layout),
            "id {id} must round-trip to {layout:?}"
        );
    }
    for id in [2u32, 3, 4, 5, 7, 9, 10, 11, 15, 29, 31, 38, 40] {
        assert_eq!(
            PackedStorageLayout::from_ggml_type_id(id),
            None,
            "GGML type id {id} must stay unadmitted"
        );
    }
}

fn rank3_ty(types: &mut TypeTable, dims: [u64; 3]) -> MirType {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
}

/// V projection: input `[M, hidden]`, weights `[hidden, kv_heads * head_dim]`,
/// output `[kv_heads, M, head_dim]`. The seq const may differ from M — that
/// is the decode-regime case (context N+1, this step one row).
fn v_projection_function(
    types: &mut TypeTable,
    m: u64,
    seq_const: u64,
    kv_heads: u64,
    q_per_kv: u64,
    head_dim: u64,
    hidden: u64,
) -> MirFunction {
    let input = rank2_ty(types, [m, hidden]);
    let weights = rank2_ty(types, [hidden, kv_heads * head_dim]);
    let output = rank3_ty(types, [kv_heads, m, head_dim]);
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let span = Span::default();
    let param = |local: u32, ty: MirType| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(0, input),
            param(1, weights),
            param(2, output),
            param(3, u32_ty),
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(
                            MirCollectionOp::TensorBatchedAttention,
                        ),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Constant(MirConstant::Int(6)), // Q5_0
                            MirOperand::Constant(MirConstant::Int(2)), // KIND_V
                            MirOperand::Constant(MirConstant::Int(
                                i64::try_from(kv_heads).unwrap_or(i64::MAX),
                            )),
                            MirOperand::Constant(MirConstant::Int(
                                i64::try_from(q_per_kv).unwrap_or(i64::MAX),
                            )),
                            MirOperand::Constant(MirConstant::Int(
                                i64::try_from(seq_const).unwrap_or(i64::MAX),
                            )),
                            MirOperand::Constant(MirConstant::Int(
                                i64::try_from(head_dim).unwrap_or(i64::MAX),
                            )),
                            MirOperand::Constant(MirConstant::Int(
                                i64::try_from(hidden).unwrap_or(i64::MAX),
                            )),
                        ],
                        return_ty: output,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn projection_gemv_dispatch_uses_step_rows_not_seq_const() {
    // Decode continuation: seq const is N+1 (literal sequence position), but
    // THIS step has one row (M=1). GEMV launch must expand by the per-lane
    // dispatch multiplier (×8).
    let mut types = TypeTable::new();
    let function = v_projection_function(&mut types, 1, 10, 2, 3, 4, 24);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("M=1 V projection at seq=N+1 must resolve")
        .expect("batched attention contract");
    let CollectionOpContract::BatchedAttention {
        kind,
        seq,
        output_elements,
        ..
    } = contract
    else {
        panic!("expected BatchedAttention, got {contract:?}");
    };
    assert_eq!(
        kind,
        crate::abi::kernel_vocabulary::BatchedAttentionKind::ProjectionV
    );
    assert_eq!(
        seq, 1,
        "plan seq is THIS step's row count, not the seq const"
    );
    assert_eq!(
        output_elements, 8,
        "logical 2*1*4=8 columns; the GEMV lane expansion stays off (CTO f083c057)"
    );
}

#[test]
fn projection_prefill_does_not_expand_when_step_has_many_rows() {
    let mut types = TypeTable::new();
    let function = v_projection_function(&mut types, 10, 10, 2, 3, 4, 24);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("M=10 V projection must resolve")
        .expect("batched attention contract");
    let CollectionOpContract::BatchedAttention {
        seq,
        output_elements,
        ..
    } = contract
    else {
        panic!("expected BatchedAttention, got {contract:?}");
    };
    assert_eq!(seq, 10);
    assert_eq!(output_elements, 80, "logical 2*10*4=80, no GEMV expansion");
}

/// Rank-2 additive-mask softmax kernel: params `(scores, mask, out)`, the
/// `TensorAdd(scores, mask)` temp the GEA2-U5e causal idiom lowers to, and
/// one `TensorSoftmax(temp) → out`.
fn additive_mask_softmax_function(types: &mut TypeTable, dims: [u64; 2]) -> MirFunction {
    let scores_ty = rank2_ty(types, dims);
    let out_ty = rank2_ty(types, dims);
    let span = Span::default();
    let param = |local: MirLocalId, ty: MirType| MirParam {
        local,
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(12)),
        name: None,
        params: vec![
            param(MirLocalId(0), scores_ty),
            param(MirLocalId(1), scores_ty),
            param(MirLocalId(2), out_ty),
        ],
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: scores_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            ],
                            return_ty: scores_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSoftmax),
                            args: vec![MirOperand::Temp(MirTempId(0))],
                            return_ty: out_ty,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: out_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn additive_mask_softmax_resolves_row_reduction_contract() {
    // design note GEA2-U5e: a rank-2 softmax over an `(x + mask)` temp is the
    // causal-masked row-reduction twin. The contract must resolve from the
    // shared temp-aware `transformer_recipe_shape` facts (the ABI's local
    // duplicate of that lookup was removed).
    let mut types = TypeTable::new();
    let function = additive_mask_softmax_function(&mut types, [8, 64]);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("additive-mask facts resolve")
        .expect("additive-mask softmax carries a dispatch contract");
    assert_eq!(
        contract,
        CollectionOpContract::RowReduction { rows: 8, width: 64 },
        "the additive-mask twin must resolve the row-reduction contract"
    );
}

// MLC-4: fail-closed sparse admission — a `DeviceView` carrying the sparse
// storage marker is rejected by name at the wire admission boundary, before
// the generic storage/locus row, with a stable issue.
#[test]
fn kernel_admission_rejects_sparse_storage_by_name() {
    let types = TypeTable::new();
    let validation = MirValidationContext::new(&types);
    let sparse = crate::MirDeviceViewLayout::sparse_row_major(crate::MirScalarLayout::F32, 2);
    for allow_host_owned in [false, true] {
        let err = require_kernel_device_view(sparse, &validation, allow_host_owned)
            .expect_err("sparse storage must not be admitted to kernels");
        assert_eq!(err.issue, "mir_kernel_sparse_storage_unsupported");
    }
}

#[test]
fn kernel_admission_admits_scalar_rank_five_and_keeps_higher_and_non_scalar_closed() {
    let types = TypeTable::new();
    let validation = MirValidationContext::new(&types);
    let rank3 = crate::MirDeviceViewLayout::device_handle_row_major(crate::MirScalarLayout::F32, 3);
    require_kernel_device_view(rank3, &validation, false)
        .expect("contiguous rank-3 device view is admitted");

    // U1 head-axis: the batched matmul route binds the rank-4 Q operand
    // (`[kv_heads, q_per_kv, query_seq, head_dim]`).
    let rank4 = crate::MirDeviceViewLayout::device_handle_row_major(crate::MirScalarLayout::F32, 4);
    require_kernel_device_view(rank4, &validation, false)
        .expect("contiguous rank-4 device view is admitted");

    // Contiguous zero-offset rank-5 scalar views are admitted for ordinary lane
    // kernels; non-contiguous, offset, non-row-major, non-scalar, and rank-6
    // views stay fail-closed.
    let rank5 = crate::MirDeviceViewLayout::device_handle_row_major(crate::MirScalarLayout::I32, 5);
    require_kernel_device_view(rank5, &validation, false)
        .expect("contiguous zero-offset rank-5 scalar device view is admitted");

    for bad_layout in [
        crate::MirDeviceViewLayout {
            contiguous: false,
            ..rank5
        },
        crate::MirDeviceViewLayout {
            row_major: false,
            ..rank5
        },
        crate::MirDeviceViewLayout {
            offset_elements: 1,
            ..rank5
        },
    ] {
        let error = require_kernel_device_view(bad_layout, &validation, false)
            .expect_err("non-contiguous, non-row-major, or offset rank-5 view must be rejected");
        assert_eq!(error.message, "kernel device view layout");
    }

    let rank5_vec = crate::MirDeviceViewLayout {
        element: crate::MirDeviceViewElement::Vector(crate::MirDeviceVectorLayout {
            element: crate::MirScalarLayout::F32,
            width: 4,
            align: 16,
        }),
        ..rank5
    };
    let error = require_kernel_device_view(rank5_vec, &validation, false)
        .expect_err("rank-5 vector view stays fail-closed");
    assert_eq!(error.issue, "mir_kernel_device_view_rank_unsupported");

    let rank6 = crate::MirDeviceViewLayout::device_handle_row_major(crate::MirScalarLayout::I32, 6);
    let error = require_kernel_device_view(rank6, &validation, false)
        .expect_err("rank 6 stays fail-closed");
    assert_eq!(error.issue, "mir_kernel_device_view_rank_unsupported");
}

#[test]
fn builtin_parameter_spelling_does_not_select_builtin() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32, shape));
    let index_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let vacuum_ty = MirType::semantic(types.primitive(Primitive::Void));
    let validation = validation_with_device_tensor_layouts(&types);
    let mut interner = Interner::new();
    let builtin_spelling = interner.intern("workgroup_id_x");
    let ordinary_spelling = interner.intern("lane_index");
    let function = |name| MirFunction {
        id: MirFunctionId(31),
        source: Some(DefId(31)),
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(2),
                name: Some(name),
                ty: index_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: vacuum_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let builtin_named = function(builtin_spelling);
    let ordinarily_named = function(ordinary_spelling);

    let builtin_named_signature = MirKernelSignature::storage_buffer_kernel_with_interner(
        &builtin_named,
        &validation,
        &interner,
    )
    .expect("builtin-named index parameter keeps the positional indexed-view ABI");
    let ordinarily_named_signature = MirKernelSignature::storage_buffer_kernel_with_interner(
        &ordinarily_named,
        &validation,
        &interner,
    )
    .expect("renamed index parameter keeps the positional indexed-view ABI");

    assert_eq!(
        builtin_named_signature.builtin_inputs[0].builtin,
        MirKernelBuiltin::GlobalInvocationX
    );
    assert_eq!(
        builtin_named_signature.builtin_inputs[0]
            .source_name
            .as_deref(),
        Some("workgroup_id_x")
    );
    let mut builtin_named_signature = builtin_named_signature;
    let mut ordinarily_named_signature = ordinarily_named_signature;
    for signature in [
        &mut builtin_named_signature,
        &mut ordinarily_named_signature,
    ] {
        for input in &mut signature.builtin_inputs {
            input.source_name = None;
        }
    }
    assert_eq!(builtin_named_signature, ordinarily_named_signature);
}

#[test]
fn single_lane_form_synthesizes_a_one_lane_signature() {
    // A void compute function with no lane/index parameter and one `mut`
    // tensor output is sequential: one input resource per remaining
    // parameter, the `mut` tensor the output at its declared position, no
    // builtin inputs, a 1x1x1 dispatch. Pins the `single_lane_kernel` ABI
    // arm through the full storage-buffer synthesis.
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32, shape));
    let vacuum_ty = MirType::semantic(types.primitive(Primitive::Void));
    let validation = validation_with_device_tensor_layouts(&types);
    let span = Span::default();
    let param = |local: u32, mode: MirParamMode| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: tensor_ty,
        mode,
        span,
    };
    let function = MirFunction {
        id: MirFunctionId(30),
        source: Some(DefId(30)),
        name: None,
        params: vec![
            param(0, MirParamMode::Owned),
            param(1, MirParamMode::MutRef),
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
    };

    assert!(MirKernelSignature::is_single_lane_form(
        &function,
        &validation
    ));
    let signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");

    assert_eq!(signature.input.binding, 0);
    assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(signature.extra_inputs.len(), 0);
    assert_eq!(signature.output.binding, 1);
    assert_eq!(signature.output.source_local, Some(MirLocalId(1)));
    assert_eq!(signature.builtin_inputs.len(), 0);
    assert_eq!(
        (
            signature.dispatch_size.x,
            signature.dispatch_size.y,
            signature.dispatch_size.z
        ),
        (1, 1, 1)
    );
    assert!(signature.runtime_extent().is_none());
}

/// `TensorMax` into temp 0, a dead-local copy `_1 ← %0`, then `second_reader`
/// as the temp's only other consumer. Local 1 is neither a param nor read.
fn tensor_max_temp_with_second_reader(second_reader: MirStatementKind) -> MirFunction {
    let ty = MirType::semantic(TypeId(0));
    let span = Span::default();
    let mut function = scalar_kernel_function(ty);
    function.temps.push(MirTemp {
        id: MirTempId(0),
        ty,
        span,
    });
    function.locals.push(MirLocal {
        id: MirLocalId(1),
        name: None,
        ty,
        mutable: false,
        span,
    });
    function.blocks[0].statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMax),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: ty,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                    ty,
                    span,
                },
            },
            span,
        },
        MirStatement {
            kind: second_reader,
            span,
        },
    ];
    function
}

#[test]
fn stability_max_with_dead_copy_and_runtime_call_reader_is_live() {
    // A-102: the temp is copied into a dead local AND consumed directly by a
    // runtime call. The copy alone would classify the reduction dead; the
    // second reader keeps it live.
    let ty = MirType::semantic(TypeId(0));
    let function = tensor_max_temp_with_second_reader(MirStatementKind::RuntimeCall {
        destination: None,
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
            args: vec![MirOperand::Temp(MirTempId(0))],
            return_ty: ty,
        },
    });
    assert!(!stability_max_is_dead(&function));
}

#[test]
fn stability_max_with_only_dead_copy_reader_is_dead() {
    // Control: the same body with the second reader replaced by an unrelated
    // call keeps the original dead classification.
    let ty = MirType::semantic(TypeId(0));
    let function = tensor_max_temp_with_second_reader(MirStatementKind::RuntimeCall {
        destination: None,
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            return_ty: ty,
        },
    });
    assert!(stability_max_is_dead(&function));
}

#[test]
fn device_view_element_count_refuses_zero_and_overflow() {
    let mut types = TypeTable::new();
    let zero = rank2_ty(&mut types, [0, 4]);
    let overflow = rank2_ty(&mut types, [4_294_967_296, 4_294_967_296]);
    let marker_collision = rank2_ty(&mut types, [RUNTIME_SHAPED_ELEMENT_COUNT, 1]);
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let runtime_dim = types.intern_index(IndexExpr::Runtime(
        radix_types::RuntimeExtentId::ScalarParameter { parameter: 0 },
    ));
    let literal_dim = types.intern_index(IndexExpr::Literal(4));
    let runtime_shape = types.intern_index(IndexExpr::Tuple(vec![runtime_dim, literal_dim]));
    let runtime_ty = MirType::semantic(types.intern(Type::Tensor(f32_id, runtime_shape)));
    let runtime_zero_dim = types.intern_index(IndexExpr::Literal(0));
    let runtime_zero_shape =
        types.intern_index(IndexExpr::Tuple(vec![runtime_dim, runtime_zero_dim]));
    let runtime_zero_ty = MirType::semantic(types.intern(Type::Tensor(f32_id, runtime_zero_shape)));
    let validation = MirValidationContext::new(&types);

    let zero_error = device_view_element_count(zero, &validation)
        .expect_err("a zero literal dimension is refused");
    let overflow_error = device_view_element_count(overflow, &validation)
        .expect_err("an overflowing element count is refused");
    let marker_error = device_view_element_count(marker_collision, &validation)
        .expect_err("a literal count cannot collide with the run-time marker");
    assert_eq!(zero_error.issue, "mir_kernel_tensor_zero_extent");
    assert_eq!(
        crate::abi::resource::device_view_element_count_allow_empty_or_runtime(zero, &validation),
        Ok(0),
        "only the grid-reduction read path opts into empty tensor counts"
    );
    assert_eq!(
        overflow_error.issue,
        "mir_kernel_tensor_element_count_overflow"
    );
    assert_eq!(
        marker_error.issue,
        "mir_kernel_tensor_element_count_runtime_marker_collision"
    );
    assert_eq!(zero_error.detail, None);
    assert_eq!(overflow_error.detail, None);
    assert_eq!(marker_error.detail, None);
    assert_eq!(
        device_view_element_count_or_runtime(runtime_ty, &validation),
        Ok(RUNTIME_SHAPED_ELEMENT_COUNT)
    );
    let runtime_zero_error = device_view_element_count_or_runtime(runtime_zero_ty, &validation)
        .expect_err("a zero literal extent is refused even when another extent is runtime");
    assert_eq!(runtime_zero_error.issue, "mir_kernel_tensor_zero_extent");
}

const RECORD: DefId = DefId(7);

/// A record element (`f16 scale`, `i8[32] data` = `Q8_0`'s 34 bytes) reflects
/// as one raw-byte cell of the resolved struct size; an `f64` field stays
/// refused by name.
#[test]
fn record_element_reflects_struct_size_as_byte_width() {
    let scale = Symbol(100_000);
    let data = Symbol(99_999);

    let mut types = TypeTable::new();
    let record = types.intern(Type::Struct(RECORD));
    let f16 = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let i8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let capacity = types.intern_index(IndexExpr::Literal(32));
    let packed = types.bounded_array(i8, capacity);
    let mut validation = MirValidationContext::new(&types);
    validation.struct_fields.insert(
        RECORD,
        FxHashMap::from_iter([
            (scale, MirType::semantic(f16)),
            (data, MirType::semantic(packed)),
        ]),
    );
    validation
        .struct_field_order
        .insert(RECORD, vec![scale, data]);
    let reflection =
        reflect_kernel_resource(&record_resource(MirType::semantic(record)), &validation)
            .expect("a record element reflects its struct size");
    assert_eq!(reflection.element_byte_width, 34);
    assert_eq!(reflection.buffer_byte_len, 68);
    assert_eq!(reflection.element_layout, MirScalarLayout::U8);

    let mut types = TypeTable::new();
    let record = types.intern(Type::Struct(RECORD));
    let f16 = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let mut validation = MirValidationContext::new(&types);
    validation.struct_fields.insert(
        RECORD,
        FxHashMap::from_iter([
            (scale, MirType::semantic(f16)),
            (data, MirType::semantic(f64)),
        ]),
    );
    validation
        .struct_field_order
        .insert(RECORD, vec![scale, data]);
    let error = reflect_kernel_resource(&record_resource(MirType::semantic(record)), &validation)
        .expect_err("an f64 field is refused");
    assert_eq!(error.issue, "mir_kernel_record_element_layout_unsupported");
    assert_eq!(error.detail.as_deref(), Some("f64"));
}

fn record_resource(element_ty: MirType) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding: 0,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty,
        element_count: 2,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

fn copy_statement(target: u32, source: u32, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(target)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(source)))),
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

#[test]
fn parameter_aliases_follow_single_assignment_copy_chains() {
    let ty = MirType::semantic(TypeId(0));
    let mut function = scalar_kernel_function(ty);
    let local = |id: u32| MirLocalId(id);
    function.locals = (1..=9)
        .map(|id| MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: true,
            span: Span::default(),
        })
        .collect();
    // l1 = l0; l2 = l1; l3 = l2 resolve to the parameter l0.
    // l4 is assigned twice: the chain stops at l4.
    // l5 = l4 therefore ends at l4 as well.
    // l6 and l7 copy each other: resolution terminates.
    function.blocks[0].statements.extend([
        copy_statement(1, 0, ty),
        copy_statement(2, 1, ty),
        copy_statement(3, 2, ty),
        copy_statement(4, 0, ty),
        copy_statement(4, 1, ty),
        copy_statement(5, 4, ty),
        copy_statement(6, 7, ty),
        copy_statement(7, 6, ty),
    ]);
    let aliases = ParameterAliases::new(&function);
    assert_eq!(aliases.resolve(local(0)), local(0), "a parameter");
    assert_eq!(aliases.resolve(local(3)), local(0), "three copies deep");
    assert_eq!(aliases.resolve(local(4)), local(4), "two assignments");
    assert_eq!(
        aliases.resolve(local(5)),
        local(4),
        "stops at the ambiguity"
    );
    assert_eq!(aliases.resolve(local(9)), local(9), "never assigned");
    let cycle = aliases.resolve(local(6));
    assert!(cycle == local(6) || cycle == local(7), "cycle terminates");
}

#[test]
fn constant_text_fault_sites_accept_ascii_without_runtime_text_storage() {
    let mut types = TypeTable::new();
    let float = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let text = MirType::semantic(types.primitive(Primitive::String));
    let ascii = MirType::semantic(types.primitive(Primitive::Ascii));
    let message = Symbol(19);
    for constant in [MirConstant::String(message), MirConstant::Ascii(message)] {
        let mut function = scalar_kernel_function(float);
        function.error_ty = Some(text);
        function.blocks[0].terminator.kind =
            MirTerminatorKind::ReturnError(MirOperand::Constant(constant.clone()));
        let sites = throw_sites(&function, &types).expect("literal fault site");
        assert_eq!(sites.len(), 1);
        assert_eq!(sites[0].text, message);
        assert_eq!(sites[0].slot, None);

        function.temps.push(MirTemp {
            id: MirTempId(0),
            ty: ascii,
            span: Span::default(),
        });
        let statement = MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Constant(constant)),
                    ty: ascii,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        };
        function.blocks[0].statements.push(statement.clone());
        function.blocks[0].terminator.kind =
            MirTerminatorKind::ReturnError(MirOperand::Temp(MirTempId(0)));
        let sites = throw_sites(&function, &types).expect("single-write fault site");
        assert_eq!(sites[0].text, message);
        assert_eq!(sites[0].slot, Some(crate::MirPlaceBase::Temp(MirTempId(0))));
        function.blocks[0].statements.push(statement);
        assert!(
            throw_sites(&function, &types).is_none(),
            "ambiguous writes are not a constant message"
        );
    }
}

#[test]
fn an_optional_return_outside_a_grid_reduction_is_refused_by_name() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let none = types.primitive(Primitive::None);
    let optional = types.intern(Type::Union(vec![f32, none]));
    let validation = MirValidationContext::new(&types);
    let mut function = scalar_kernel_function(MirType::semantic(f32));
    function.return_ty = MirType::semantic(optional);
    let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("an optional scalar return needs a grid reduction");

    assert_eq!(error.issue, "mir_optional_result_outside_grid_reduce");
}

#[test]
fn an_optional_grid_reduce_result_uses_its_scalar_payload_layout() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let none = types.primitive(Primitive::None);
    let optional = types.intern(Type::Union(vec![i32_ty, none]));
    let source = MirType::semantic(f32_ty);
    let index = MirType::semantic(i32_ty);
    let validation = MirValidationContext::new(&types);
    let mut function = scalar_kernel_function(source);
    function.return_ty = MirType::semantic(optional);
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(crate::MirFilumReduceOp {
                    virtual_domain: None,
                    ordered: false,
                    op: crate::MirReduceOp::ArgMax,
                    form: crate::MirFilumForm::Grid,
                    filum_binder: None,
                    term_binder: MirLocalId(1),
                    term_binder_name: None,
                    coordinates: Vec::new(),
                    lane_width: 256,
                    term_body: Vec::new(),
                    term_captures: None,
                    term_result: MirLocalId(1),
                    term_ty: source,
                    group: None,
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                return_ty: index,
            },
        },
        span: Span::default(),
    });
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))));
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("an optional scalar grid result uses its payload ABI");
    assert_eq!(signature.output.element_count, 1);
    assert_eq!(signature.output.element_ty, index);

    let tensor_layout = MirKernelResultLayout::for_grid_reduce(&function, &validation)
        .expect("tensor layout")
        .expect("grid reduction");
    assert_eq!(tensor_layout.presence, Some(ResultPresence::SourceExtent));
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!("grid call");
    };
    let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic else {
        panic!("grid reduction");
    };
    reduce.op = crate::MirReduceOp::Max;
    reduce.virtual_domain = Some(crate::MirVirtualReduceDomain {
        extents: vec![4],
        has_fallback: false,
        predicate_captures: 0,
        integer_factor_plan: None,
    });
    reduce.term_ty = index;
    let partial = grid_reduce_partial_layout(reduce, &validation).expect("virtual partial layout");
    assert_eq!(partial.value_bytes, 8);
    assert!(partial.seen);
    call.args.clear();
    let virtual_layout = MirKernelResultLayout::for_grid_reduce(&function, &validation)
        .expect("virtual layout")
        .expect("virtual grid reduction");
    assert_eq!(virtual_layout.presence, Some(ResultPresence::DeviceCell));
    function.return_ty = index;
    let required_layout = MirKernelResultLayout::for_grid_reduce(&function, &validation)
        .expect("required layout")
        .expect("virtual grid reduction");
    assert_eq!(required_layout.presence, None);
}

#[test]
fn rank_two_arg_grid_signature_uses_two_coordinate_cells() {
    let mut types = TypeTable::new();
    let value = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let index = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let none = types.primitive(Primitive::None);
    let tuple = types.intern(Type::Tuple(vec![index, index]));
    let optional = types.intern(Type::Union(vec![tuple, none]));
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent, extent]));
    let tensor = types.intern(Type::Tensor(value, shape));
    let validation = validation_with_device_tensor_layouts(&types);
    let mut function = scalar_kernel_function(MirType::semantic(tensor));
    function.return_ty = MirType::semantic(optional);
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(crate::MirFilumReduceOp {
                    virtual_domain: None,
                    ordered: false,
                    op: crate::MirReduceOp::ArgMax,
                    form: crate::MirFilumForm::Grid,
                    filum_binder: None,
                    term_binder: MirLocalId(1),
                    term_binder_name: None,
                    coordinates: Vec::new(),
                    lane_width: 256,
                    term_body: Vec::new(),
                    term_captures: None,
                    term_result: MirLocalId(1),
                    term_ty: MirType::semantic(value),
                    group: None,
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                return_ty: MirType::semantic(optional),
            },
        },
        span: Span::default(),
    });
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))));
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("rank-two arg output has a coordinate layout");
    assert_eq!(signature.output.element_ty, MirType::semantic(index));
    assert_eq!(signature.output.element_count, 2);
    assert_eq!(signature.output.access, MirKernelResourceAccess::Write);
    assert!(signature.extra_outputs.is_empty());
    assert_eq!(signature.dispatch_size.x, 1);

    function.return_ty = MirType::semantic(tuple);
    let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("a non-optional coordinate tuple must be refused");
    assert_eq!(error.issue, "mir_indexed_kernel_resource_not_device_view");

    // An optional tuple of the wrong arity remains a named refusal.
    let wrong_tuple = types.intern(Type::Tuple(vec![index, index, index]));
    let wrong = types.intern(Type::Union(vec![wrong_tuple, none]));
    function.return_ty = MirType::semantic(wrong);
    let validation = validation_with_device_tensor_layouts(&types);
    let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("wrong arity must not acquire an output layout");
    assert_eq!(error.issue, "mir_optional_result_not_scalar");

    let mixed_tuple = types.intern(Type::Tuple(vec![index, value]));
    let mixed = types.intern(Type::Union(vec![mixed_tuple, none]));
    function.return_ty = MirType::semantic(mixed);
    let validation = validation_with_device_tensor_layouts(&types);
    let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("mixed coordinates must not acquire an output layout");
    assert_eq!(error.issue, "mir_optional_result_not_scalar");
}

#[test]
fn an_optional_sized_scalar_grid_result_is_refused_by_the_kernel_cell_predicate() {
    // A whole-grid reduction admits a sized numeric spelling such as `i16` as its result cell,
    // but the kernel ABI has no device cell for that scalar, so the payload is refused here
    // instead of being carried as an output cell. The two predicates disagree on this spelling;
    // this test pins which one decides the result layout.
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i16_ty = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let none = types.primitive(Primitive::None);
    let optional = types.intern(Type::Union(vec![i16_ty, none]));
    let source = MirType::semantic(f32_ty);
    let index = MirType::semantic(i16_ty);
    let validation = MirValidationContext::new(&types);
    let mut function = scalar_kernel_function(source);
    function.return_ty = MirType::semantic(optional);
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(crate::MirFilumReduceOp {
                    virtual_domain: None,
                    ordered: false,
                    op: crate::MirReduceOp::ArgMax,
                    form: crate::MirFilumForm::Grid,
                    filum_binder: None,
                    term_binder: MirLocalId(1),
                    term_binder_name: None,
                    coordinates: Vec::new(),
                    lane_width: 256,
                    term_body: Vec::new(),
                    term_captures: None,
                    term_result: MirLocalId(1),
                    term_ty: source,
                    group: None,
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                return_ty: index,
            },
        },
        span: Span::default(),
    });
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))));
    let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("an optional i16 result has no kernel scalar cell");

    assert_eq!(error.issue, "mir_optional_result_not_scalar");
}

#[test]
fn an_optional_non_scalar_grid_result_is_refused_by_name() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let none = types.primitive(Primitive::None);
    let bucket = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![bucket]));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, shape));
    let optional = types.intern(Type::Union(vec![tensor_ty, none]));
    let source = MirType::semantic(f32_ty);
    let buckets = MirType::semantic(tensor_ty);
    let validation = MirValidationContext::new(&types);
    let mut function = scalar_kernel_function(source);
    function.return_ty = MirType::semantic(optional);
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(crate::MirFilumReduceOp {
                    virtual_domain: None,
                    ordered: false,
                    op: crate::MirReduceOp::Max,
                    form: crate::MirFilumForm::Grid,
                    filum_binder: None,
                    term_binder: MirLocalId(1),
                    term_binder_name: None,
                    coordinates: Vec::new(),
                    lane_width: 256,
                    term_body: Vec::new(),
                    term_captures: None,
                    term_result: MirLocalId(1),
                    term_ty: source,
                    group: None,
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                return_ty: buckets,
            },
        },
        span: Span::default(),
    });
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))));
    let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect_err("an optional tensor result has no whole-grid reduction cell");

    assert_eq!(error.issue, "mir_optional_result_not_scalar");
}

#[test]
fn a_body_without_a_grid_reduction_has_no_kernel_result_layout() {
    let mut types = TypeTable::new();
    let value = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let validation = MirValidationContext::new(&types);
    let function = scalar_kernel_function(MirType::semantic(value));

    assert_eq!(
        MirKernelResultLayout::for_grid_reduce(&function, &validation),
        Ok(None)
    );
}

#[test]
fn packed_device_views_plan_and_still_check_layout() {
    for width in [NumericWidth::UnsignedBits(6), NumericWidth::SignedBits(3)] {
        let mut types = TypeTable::new();
        let element = types.sized_numeric(Primitive::Int, width);
        let shape = types.intern_index(IndexExpr::Literal(4));
        let tensor = MirType::semantic(types.tensor_with_shape(element, shape));
        let void = MirType::semantic(types.primitive(Primitive::Void));
        let validation = validation_with_device_tensor_layouts(&types);
        let function = multi_input_return_kernel_function(tensor, tensor, void);
        let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect("packed input views plan");
        assert_eq!(signature.input.access, MirKernelResourceAccess::Read);
        assert_eq!(signature.input.element_ty, MirType::semantic(element));
        assert_eq!(signature.input.element_count, 4);
        let layout = validation.layouts.layout_for_type(tensor).unwrap();
        let MirLayoutKind::DeviceView(view) = layout.kind else {
            panic!("view")
        };
        for invalid in [
            crate::MirDeviceViewLayout { rank: 5, ..view },
            crate::MirDeviceViewLayout {
                contiguous: false,
                ..view
            },
            crate::MirDeviceViewLayout {
                offset_elements: 1,
                ..view
            },
            crate::MirDeviceViewLayout {
                storage: crate::MirTensorStorageLayout::Sparse,
                ..view
            },
        ] {
            assert!(require_kernel_device_view(invalid, &validation, false).is_err());
        }
    }
}

#[test]
fn quantized_matmul_contract_accepts_empty_extents() {
    for (m, k, n) in [(0, 32, 4), (2, 32, 0), (2, 0, 4)] {
        let mut types = TypeTable::new();
        let function = packed_binary_function(
            &mut types,
            [m, k],
            [k, n],
            [m, n],
            MirCollectionOp::TensorQuantizedMatMul,
            8,
        );
        let validation = MirValidationContext::new(&types);
        assert!(
            matches!(collection_op_contract(&function, &validation), Ok(Some(CollectionOpContract::QuantizedMatMul { m: a, k: b, n: c, .. })) if (a, b, c) == (m, k, n))
        );
    }
}

#[path = "empty_attention_test.rs"]
mod empty_attention_test;
