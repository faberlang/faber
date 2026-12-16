//! Wire projection of initial and produced device-buffer generations.

use super::wire_program_for_program;
use radix::module::semantic::TypeId;
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceProgram,
    DeviceProgramLifetime, DeviceResource, KernelLaunchPlan, KernelUnit, LaunchId, LaunchUnit,
};
use radix_kir_lower::device_semantics::{
    DependencyEdge, DeviceSemantics, InitializationFact, InitializationPolicy, SemanticValue,
    SemanticValueId, SemanticValueOrigin, ValueBinding, ValueGeneration,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::MirFunctionId;
use radix_mir::MirType;
use radix_mir::abi::MirKernelResourceAccess;
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir_fmir::schema::{WireInitializationPolicy, WireProgramLifetime};

fn sequential_reuse_fixture() -> (DeviceProgram, DeviceSemantics) {
    let old = BufferIdentity {
        id: BufferId(1),
        name: "old".to_owned(),
        role: BufferRole::InOut,
        storage: MirTensorStorageLayout::DeviceHandle,
        lifetime: BufferLifetime::PerProgram,
    };
    let stage = BufferIdentity {
        id: BufferId(2),
        name: "stage".to_owned(),
        role: BufferRole::InOut,
        storage: MirTensorStorageLayout::DeviceHandle,
        lifetime: BufferLifetime::PerStep,
    };
    let ty = MirType::semantic(TypeId(1));
    let version = || BufferVersion {
        version: 1,
        element_ty: ty,
        element_count: 4,
        shape: Some(vec![4]),
        reduced_projection: None,
    };
    let resource = |buffer: BufferIdentity, binding, access| DeviceResource {
        buffer,
        version: version(),
        binding: Binding { group: 0, binding },
        access,
    };
    let launch = KernelLaunchPlan {
        workgroup: radix_mir::MirWorkgroupSize { x: 4, y: 1, z: 1 },
        dispatch_size: radix_mir::MirKernelDispatchSize { x: 4, y: 1, z: 1 },
        workgroup_count: radix_mir::MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
    };
    let kernel = |function, entry: &str, resources| KernelUnit {
        function: MirFunctionId(function),
        entry: entry.to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources,
        launch,
    };
    let mut program = DeviceProgram::new(DeviceProgramLifetime::SingleRun);
    program.kernels = vec![
        kernel(
            1,
            "react",
            vec![
                resource(old.clone(), 0, MirKernelResourceAccess::Read),
                resource(stage.clone(), 1, MirKernelResourceAccess::Write),
            ],
        ),
        kernel(
            2,
            "finish",
            vec![
                resource(stage.clone(), 0, MirKernelResourceAccess::Read),
                resource(old.clone(), 1, MirKernelResourceAccess::Write),
            ],
        ),
    ];
    program.launches = vec![
        LaunchUnit {
            id: LaunchId(1),
            kernel_index: 0,
        },
        LaunchUnit {
            id: LaunchId(2),
            kernel_index: 1,
        },
    ];
    let semantics = DeviceSemantics {
        values: vec![
            SemanticValue {
                id: SemanticValueId(old.id.0),
                name: old.name.clone(),
                element_ty: ty,
                element_count: 4,
                origin: SemanticValueOrigin::HostInput,
            },
            SemanticValue {
                id: SemanticValueId(stage.id.0),
                name: stage.name.clone(),
                element_ty: ty,
                element_count: 4,
                origin: SemanticValueOrigin::Synthetic {
                    label: "stage".to_owned(),
                },
            },
        ],
        bindings: vec![
            ValueBinding {
                value: SemanticValueId(old.id.0),
                buffer: old.id,
            },
            ValueBinding {
                value: SemanticValueId(stage.id.0),
                buffer: stage.id,
            },
        ],
        generations: vec![
            ValueGeneration {
                value: SemanticValueId(stage.id.0),
                generation: 1,
                element_ty: ty,
                element_count: 4,
                produced_by: LaunchId(1),
            },
            ValueGeneration {
                value: SemanticValueId(old.id.0),
                generation: 1,
                element_ty: ty,
                element_count: 4,
                produced_by: LaunchId(2),
            },
        ],
        roots: vec![LaunchId(1)],
        dependencies: vec![DependencyEdge {
            producer: LaunchId(1),
            consumer: LaunchId(2),
            buffer: stage.id,
            version: 1,
        }],
        initializations: vec![
            InitializationFact {
                buffer: old.id,
                policy: InitializationPolicy::HostProvided,
            },
            InitializationFact {
                buffer: stage.id,
                policy: InitializationPolicy::KernelInitialized,
            },
        ],
        ..DeviceSemantics::default()
    };
    (program, semantics)
}

#[test]
fn repeating_lifetime_projects_without_a_step_count() {
    let (mut program, semantics) = sequential_reuse_fixture();
    program.lifetime = DeviceProgramLifetime::RepeatingStep;
    let wire = wire_program_for_program(&program, &semantics).expect("wire projection");
    assert_eq!(wire.lifetime, WireProgramLifetime::RepeatingStep);
}

/// The first read consumes initial generation 0; later reads consume the
/// preceding producer, while writes keep their own carried generations.
#[test]
fn sequential_buffer_reuse_wire_keeps_initial_and_written_generations_distinct() {
    let (program, semantics) = sequential_reuse_fixture();
    let wire = wire_program_for_program(&program, &semantics).expect("wire projection");

    assert_eq!(wire.kernels[0].resources[0].generation, 0);
    assert_eq!(wire.kernels[0].resources[1].generation, 1);
    assert_eq!(wire.kernels[1].resources[0].generation, 1);
    assert_eq!(wire.kernels[1].resources[1].generation, 1);
    assert_eq!(
        wire.kernels[0].resources[0].initialization,
        WireInitializationPolicy::HostProvided,
        "the old initial value remains host-provided"
    );
    assert_eq!(
        wire.kernels[0].resources[1].initialization,
        WireInitializationPolicy::KernelInitialized,
        "the stage value is supplied by its first writer"
    );
}
