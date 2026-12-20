use super::*;
use crate::device::cpu_engine::CpuParam;
use radix::module::lexer::Symbol;
use radix_mir::abi::{
    MirClassResourceOrigin, MirKernelResource, MirKernelResourceKind, MirKernelResourceRole,
};

fn field_resource(binding: u32, access: MirKernelResourceAccess, field: u32) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role: if access == MirKernelResourceAccess::Read {
            MirKernelResourceRole::Input
        } else {
            MirKernelResourceRole::Output
        },
        access,
        element_ty: MirType::semantic(radix_types::TypeId(0)),
        element_count: 8,
        source_local: Some(radix_mir::MirLocalId(0)),
        source_name: None,
        reduced_projection: None,
        class_origin: Some(MirClassResourceOrigin::TensorField(Symbol(field))),
    }
}

fn tensor_param(written: bool) -> CpuParam {
    CpuParam::Tensor {
        kind: ElementKind {
            scalar: ScalarKind::I32,
            lanes: None,
        },
        rank: 1,
        written,
    }
}

#[test]
fn class_field_written_flags_follow_resource_bindings() {
    let resources = [
        field_resource(0, MirKernelResourceAccess::Read, 11),
        field_resource(1, MirKernelResourceAccess::ReadWrite, 12),
    ];
    let params = [tensor_param(false), tensor_param(true)];
    assert!(written_flags_match(&params, resources.iter()));

    let mut wrong_read_flag = params.clone();
    wrong_read_flag[0] = tensor_param(true);
    assert!(!written_flags_match(&wrong_read_flag, resources.iter()));

    let mut wrong_write_flag = params;
    wrong_write_flag[1] = tensor_param(false);
    assert!(!written_flags_match(&wrong_write_flag, resources.iter()));
}

#[test]
fn class_field_written_flags_do_not_follow_resource_vector_order() {
    let resources = [
        field_resource(1, MirKernelResourceAccess::ReadWrite, 12),
        field_resource(0, MirKernelResourceAccess::Read, 11),
    ];
    let params = [tensor_param(false), tensor_param(true)];
    assert!(written_flags_match(&params, resources.iter()));
}

#[test]
fn class_field_written_cpu_reflection_uses_binding_not_resource_order() {
    use crate::device::cpu_engine::cpu_kernel;
    use radix::module::lexer::Span;
    use radix_kir_lower::device_plan_compiler::LibraryOperation;
    use radix_kir_lower::device_program::{
        Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion,
        DeviceResource, KernelLaunchPlan, KernelUnit,
    };
    use radix_kir_lower::kernel_plan::CollectionKernelPlan;
    use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
    use radix_mir::layout::MirTensorStorageLayout;
    use radix_mir::{MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode};
    use radix_types::{IndexExpr, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: (0..2)
            .map(|i| MirParam {
                local: MirLocalId(i),
                name: None,
                ty: tensor,
                mode: MirParamMode::Ref,
                span: Span::default(),
            })
            .collect(),
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, access| DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(binding),
            name: format!("field{binding}"),
            role: if access == MirKernelResourceAccess::Read {
                BufferRole::Input
            } else {
                BufferRole::Output
            },
            storage: MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerProgram,
        },
        version: BufferVersion {
            version: 1,
            element_ty: MirType::semantic(element),
            element_count: 8,
            shape: Some(vec![8]),
            reduced_projection: None,
        },
        binding: Binding { group: 0, binding },
        access,
    };
    let unit = KernelUnit {
        function: function.id,
        entry: "fields".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![
            resource(1, MirKernelResourceAccess::ReadWrite),
            resource(0, MirKernelResourceAccess::Read),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    };
    let build = cpu_kernel(&unit, &function, &[], &[], &[], false, &types, None)
        .expect("reflect tensor bindings");
    let params = &build.kernel.params;
    assert!(matches!(params[0], CpuParam::Tensor { written: false, .. }));
    assert!(matches!(params[1], CpuParam::Tensor { written: true, .. }));
    let fields = [
        field_resource(1, MirKernelResourceAccess::ReadWrite, 12),
        field_resource(0, MirKernelResourceAccess::Read, 11),
    ];
    assert!(written_flags_match(params, fields.iter()));
    let mut wrong = params.clone();
    if let CpuParam::Tensor { written, .. } = &mut wrong[0] {
        *written = true;
    }
    assert!(!written_flags_match(&wrong, fields.iter()));
    if let CpuParam::Tensor { written, .. } = &mut wrong[0] {
        *written = false;
    }
    if let CpuParam::Tensor { written, .. } = &mut wrong[1] {
        *written = false;
    }
    assert!(!written_flags_match(&wrong, fields.iter()));

    // Field writes have no lane map: bookkeeping must share the read binding
    // and isolate the written binding even when the mapped path is requested.
    use crate::device::cpu_engine::{decode_tensor, workspace::WorkerLaunchWorkspace};
    use radix_mir_values::Value;
    use std::rc::Rc;

    let kind = match &params[0] {
        CpuParam::Tensor { kind, .. } => *kind,
        _ => panic!("expected tensor"),
    };
    let snapshot: Vec<_> = (0..2)
        .map(|_| decode_tensor(&vec![0; 8 * kind.width()], kind, vec![8]).unwrap())
        .collect();
    let workspace = WorkerLaunchWorkspace::new(1, &build.kernel, snapshot.clone());
    for mapped in [false, true] {
        let (args, reused) = workspace.chunk_args(&build.kernel, mapped);
        assert_eq!(reused, [false, false]);
        for (index, should_share) in [(0, true), (1, false)] {
            let (Value::Tensor(original), Value::Tensor(chunk)) = (&snapshot[index], &args[index])
            else {
                panic!("expected tensor binding {index}");
            };
            assert_eq!(Rc::ptr_eq(original, chunk), should_share, "binding {index}");
        }
    }
}
