use super::{
    DescriptorDataType, DescriptorInitialization, DescriptorLifetime, DescriptorRuntimeSource,
    kv_cache_descriptor_from_v2_plan,
};
use radix_mir_fmir::schema::{
    EXECUTOR_PLAN_V2_VERSION, WireAllocationFact, WireAllocationIdentity, WireBindDescriptor,
    WireBinding, WireBufferIdentity, WireBufferLifetime, WireBufferRole, WireBufferVersion,
    WireCollectionKernelPlan, WireDeviceProgram, WireDeviceResource, WireDispatchSize,
    WireExecutorPlan, WireExecutorPlanSource, WireExecutorPlanV2, WireInitializationPolicy,
    WireKernelLaunchPlan, WireKernelUnit, WireLaunchBinding, WireLaunchUnit, WireLogicalSignature,
    WirePlanProvenance, WireProgramLifetime, WireResourceAccess, WireRuntimeSource,
    WireStorageLayout, WireViewFact, WireWorkgroupCount, WireWorkgroupSize,
};

const K_ALLOCATION: u32 = 7;
const V_ALLOCATION: u32 = 8;
const ARENA_CAPACITY_BYTES: u64 = 64;
const PREFIX_SPAN_BYTES: u64 = 16;
const APPEND_SPAN_BYTES: u64 = 8;
const APPEND_ELEMENT_BASE: u64 = 4;

fn buffer(id: u32, name: &str) -> WireBufferIdentity {
    WireBufferIdentity {
        id,
        name: name.to_owned(),
        role: WireBufferRole::InOut,
        storage: WireStorageLayout::DeviceHandle,
        lifetime: WireBufferLifetime::PerProgram,
        semantic_value: id,
    }
}

fn allocation(id: u32, name: &str) -> WireAllocationFact {
    WireAllocationFact {
        buffer: WireAllocationIdentity {
            id,
            name: name.to_owned(),
            role: WireBufferRole::InOut,
            storage: WireStorageLayout::DeviceHandle,
            lifetime: WireBufferLifetime::PerProgram,
        },
        dtype: "F32".to_owned(),
        capacity_bytes: ARENA_CAPACITY_BYTES,
        lifetime: WireBufferLifetime::PerProgram,
        initialization: WireInitializationPolicy::ZeroFill,
    }
}

fn prefix_view(allocation: u32) -> WireViewFact {
    WireViewFact {
        allocation,
        logical_dims: vec![4],
        strides: vec![1],
        static_base: 0,
        maximum_span: PREFIX_SPAN_BYTES,
    }
}

fn append_view(allocation: u32) -> WireViewFact {
    WireViewFact {
        allocation,
        logical_dims: vec![2],
        strides: vec![1],
        static_base: APPEND_ELEMENT_BASE,
        maximum_span: APPEND_SPAN_BYTES,
    }
}

fn resource(id: u32, name: &str, binding: u32) -> WireDeviceResource {
    WireDeviceResource {
        buffer: buffer(id, name),
        version: WireBufferVersion {
            version: 1,
            element_ty: "f32".to_owned(),
            element_count: 16,
            shape: None,
            reduced_projection: None,
        },
        binding: WireBinding { group: 0, binding },
        access: WireResourceAccess::ReadWrite,
        generation: 1,
        initialization: WireInitializationPolicy::ZeroFill,
    }
}

fn selection() -> WireExecutorPlan {
    WireExecutorPlan {
        kernel_index: 0,
        library_entry: Some("kv_step".to_owned()),
        logical_signature: WireLogicalSignature {
            operation: "kv_step".to_owned(),
            inputs: vec!["k".to_owned()],
            outputs: vec!["cache_k".to_owned()],
        },
        primary_bind: WireBindDescriptor {
            dims: vec![4],
            strides: vec![1],
            layout: "strided".to_owned(),
            grid: [1, 1, 1],
        },
        binds: Vec::new(),
        uniforms: Vec::new(),
        offsets: Vec::new(),
        workspace: None,
        backend_requirements: Vec::new(),
        provenance: WirePlanProvenance {
            pass: "kv-cache-plan".to_owned(),
            revision: 2,
            source_nodes: vec![17],
        },
    }
}

fn launch_binding(
    handle: u32,
    binding: u32,
    byte_offset: u64,
    view_span: u64,
    runtime_source: WireExecutorPlanSource,
) -> WireLaunchBinding {
    WireLaunchBinding {
        kernel_index: 0,
        handle,
        binding: WireBinding { group: 0, binding },
        byte_offset,
        view_span,
        runtime_source,
    }
}

fn declared_launch_bindings() -> Vec<WireLaunchBinding> {
    vec![
        launch_binding(
            K_ALLOCATION,
            2,
            APPEND_ELEMENT_BASE * 4,
            APPEND_SPAN_BYTES,
            WireExecutorPlanSource::Runtime {
                source: WireRuntimeSource::Position,
            },
        ),
        launch_binding(
            K_ALLOCATION,
            0,
            0,
            PREFIX_SPAN_BYTES,
            WireExecutorPlanSource::Runtime {
                source: WireRuntimeSource::ValidLenAfter,
            },
        ),
        launch_binding(
            V_ALLOCATION,
            3,
            APPEND_ELEMENT_BASE * 4,
            APPEND_SPAN_BYTES,
            WireExecutorPlanSource::Runtime {
                source: WireRuntimeSource::QueryRows,
            },
        ),
        launch_binding(
            V_ALLOCATION,
            1,
            0,
            PREFIX_SPAN_BYTES,
            WireExecutorPlanSource::Constant {
                ty: "U32".to_owned(),
                bits: 7,
            },
        ),
    ]
}

fn v2_plan() -> WireExecutorPlanV2 {
    WireExecutorPlanV2 {
        abi_version: EXECUTOR_PLAN_V2_VERSION,
        selections: vec![selection()],
        allocations: vec![
            allocation(K_ALLOCATION, "cache_k"),
            allocation(V_ALLOCATION, "cache_v"),
        ],
        views: vec![
            prefix_view(K_ALLOCATION),
            append_view(K_ALLOCATION),
            prefix_view(V_ALLOCATION),
            append_view(V_ALLOCATION),
        ],
        launch_bindings: declared_launch_bindings(),
    }
}

fn program() -> WireDeviceProgram {
    WireDeviceProgram {
        kernels: vec![WireKernelUnit {
            function: 0,
            entry: "kv_step".to_owned(),
            plan: WireCollectionKernelPlan::Elementwise,
            resources: vec![
                resource(K_ALLOCATION, "cache_k", 0),
                resource(V_ALLOCATION, "cache_v", 1),
                resource(K_ALLOCATION, "cache_k", 2),
                resource(V_ALLOCATION, "cache_v", 3),
            ],
            launch: WireKernelLaunchPlan {
                workgroup: WireWorkgroupSize { x: 1, y: 1, z: 1 },
                dispatch_size: WireDispatchSize { x: 1, y: 1, z: 1 },
                workgroup_count: WireWorkgroupCount { x: 1, y: 1, z: 1 },
            },
        }],
        launches: vec![WireLaunchUnit {
            id: 1,
            kernel_index: 0,
        }],
        lifetime: WireProgramLifetime::SingleRun,
        results: Vec::new(),
        semantic_values: Vec::new(),
        roots: vec![1],
        dependencies: Vec::new(),
        relations: Vec::new(),
    }
}

fn project() -> super::KvCacheDescriptor {
    kv_cache_descriptor_from_v2_plan(&program(), &v2_plan()).expect("v2 KV plan projects")
}

#[test]
fn kv_cache_descriptor_projects_allocations_and_shared_views() {
    let host = project();
    assert_eq!(host.allocations.len(), 2);
    assert_eq!(host.views.len(), 4);
    assert_eq!(host.allocations[0].buffer_id, K_ALLOCATION);
    assert_eq!(host.allocations[0].dtype, DescriptorDataType::F32);
    assert_eq!(host.allocations[0].capacity_bytes, ARENA_CAPACITY_BYTES);
    assert_eq!(host.allocations[0].lifetime, DescriptorLifetime::PerProgram);
    assert_eq!(
        host.allocations[0].initialization,
        DescriptorInitialization::ZeroFill
    );
    assert_eq!(host.allocations[1].buffer_id, V_ALLOCATION);

    let k_views: Vec<_> = host
        .views
        .iter()
        .filter(|view| view.allocation_id == K_ALLOCATION)
        .collect();
    let v_views: Vec<_> = host
        .views
        .iter()
        .filter(|view| view.allocation_id == V_ALLOCATION)
        .collect();
    assert_eq!(k_views.len(), 2, "K prefix and append share the K arena");
    assert_eq!(v_views.len(), 2, "V prefix and append share the V arena");
    assert_ne!(
        k_views[0].maximum_span, k_views[1].maximum_span,
        "append and prefix extents differ over the same allocation"
    );
    assert_ne!(
        host.allocations[0].capacity_bytes, k_views[1].maximum_span,
        "allocation capacity must not be the view extent"
    );
}

#[test]
fn kv_cache_descriptor_converts_view_element_base_to_host_bytes() {
    let plan = v2_plan();
    let host = project();
    assert_eq!(plan.views[1].static_base, APPEND_ELEMENT_BASE);
    assert_eq!(host.views[1].static_base, APPEND_ELEMENT_BASE * 4);
    assert_eq!(host.views[1].maximum_span, APPEND_SPAN_BYTES);
    assert_eq!(host.views[0].static_base, 0);
}

#[test]
fn kv_cache_descriptor_projects_runtime_sources_and_preserves_binding_indices() {
    let host = project();
    assert_eq!(host.launch_bindings.len(), 4);
    assert_eq!(
        host.launch_bindings
            .iter()
            .map(|binding| binding.binding_index)
            .collect::<Vec<_>>(),
        vec![2, 0, 3, 1],
        "declared binding indices must not be sorted or dropped"
    );
    assert_eq!(host.launch_bindings[0].handle, K_ALLOCATION);
    assert_eq!(
        host.launch_bindings[0].runtime_source,
        DescriptorRuntimeSource::Position
    );
    assert_eq!(
        host.launch_bindings[1].runtime_source,
        DescriptorRuntimeSource::ValidLenAfter
    );
    assert_eq!(
        host.launch_bindings[2].runtime_source,
        DescriptorRuntimeSource::QueryRows
    );
    assert_eq!(
        host.launch_bindings[3].runtime_source,
        DescriptorRuntimeSource::Constant
    );
    assert_eq!(host.launch_bindings[0].byte_offset, APPEND_ELEMENT_BASE * 4);
    assert_eq!(host.launch_bindings[0].view_span, APPEND_SPAN_BYTES);
    assert_eq!(
        host.invocation_state,
        super::DescriptorInvocationState::default(),
        "live cursor values are not carried by the plan"
    );
}

#[test]
fn kv_cache_descriptor_does_not_treat_v1_constant_bits_as_a_cursor() {
    let host = project();
    assert_eq!(host.invocation_state.position, 0);
    assert_eq!(host.invocation_state.valid_len_after, 0);
    assert_eq!(host.invocation_state.query_rows, 0);
    assert_eq!(host.invocation_state.sequence_epoch, 0);
    assert_eq!(
        host.launch_bindings[3].runtime_source,
        DescriptorRuntimeSource::Constant
    );
}

#[test]
fn kv_cache_descriptor_rejects_v1_plan_instead_of_reading_constants_as_cursors() {
    let mut plan = v2_plan();
    plan.abi_version = 1;
    let errors = kv_cache_descriptor_from_v2_plan(&program(), &plan)
        .expect_err("a v1 payload must not project as a runtime plan");
    assert!(
        errors.iter().any(|error| {
            error.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
        }),
        "expected E_DEVICE_DESCRIPTOR, got {errors:?}"
    );
}

#[test]
fn kv_cache_descriptor_rejects_unknown_runtime_source() {
    let mut plan = v2_plan();
    plan.launch_bindings[0].runtime_source = WireExecutorPlanSource::Runtime {
        source: WireRuntimeSource::Unknown("future_cursor".to_owned()),
    };
    let errors = kv_cache_descriptor_from_v2_plan(&program(), &plan)
        .expect_err("unknown runtime sources must fail closed");
    assert!(
        errors.iter().any(|error| {
            error.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
        }),
        "expected E_DEVICE_DESCRIPTOR, got {errors:?}"
    );
}

#[test]
fn kv_cache_descriptor_rejects_resource_mismatch_before_host_launch() {
    let mut plan = v2_plan();
    plan.allocations[0].buffer.id = 99;
    plan.allocations[0].buffer.name = "missing".to_owned();
    plan.views[0].allocation = 99;
    plan.views[1].allocation = 99;
    plan.launch_bindings[0].handle = 99;
    plan.launch_bindings[1].handle = 99;
    let errors = kv_cache_descriptor_from_v2_plan(&program(), &plan)
        .expect_err("an allocation missing from the program must fail before launch");
    assert!(
        errors.iter().any(|error| {
            error.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
        }),
        "expected E_DEVICE_DESCRIPTOR, got {errors:?}"
    );
}

#[test]
fn kv_cache_descriptor_rejects_binding_handle_disagreement() {
    let mut plan = v2_plan();
    plan.launch_bindings[0].handle = V_ALLOCATION;
    let errors = kv_cache_descriptor_from_v2_plan(&program(), &plan)
        .expect_err("a binding handle that disagrees with the kernel slot must fail");
    assert!(
        errors.iter().any(|error| {
            error.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
        }),
        "expected E_DEVICE_DESCRIPTOR, got {errors:?}"
    );
}

#[test]
fn kv_cache_descriptor_rejects_view_mismatch_before_host_launch() {
    let mut plan = v2_plan();
    plan.launch_bindings[0].byte_offset = 8;
    let errors = kv_cache_descriptor_from_v2_plan(&program(), &plan)
        .expect_err("a binding that matches no view must fail before launch");
    assert!(
        errors.iter().any(|error| {
            error.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
        }),
        "expected E_DEVICE_DESCRIPTOR, got {errors:?}"
    );
}

#[test]
fn kv_cache_descriptor_rejects_dtype_mismatch_before_host_launch() {
    let mut program = program();
    program.kernels[0].resources[0].version.element_ty = "i32".to_owned();
    program.kernels[0].resources[2].version.element_ty = "i32".to_owned();
    let errors = kv_cache_descriptor_from_v2_plan(&program, &v2_plan())
        .expect_err("a dtype mismatch must fail before launch");
    assert!(
        errors.iter().any(|error| {
            error.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
        }),
        "expected E_DEVICE_DESCRIPTOR, got {errors:?}"
    );
}
