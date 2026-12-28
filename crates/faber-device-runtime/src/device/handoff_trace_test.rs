use super::{HandoffMismatch, RuntimeFaultKind, verify_handoff_against_prepared_regions};
use crate::device::session_dispatch::{Delivered, FaultKind, FaultSite, SessionKernelDispatcher};
use radix::module::lexer::Span;
use radix::module::semantic::TypeTable;
use radix_device_core::backend::DeviceClass;
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::session::DeviceSession;
use radix_device_cpu::{ClosureEngine, CpuRuntime};
use radix_kir_lower::boundary_abi::derive_prepared_launch_regions;
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceProgram,
    DeviceProgramLifetime, DeviceResource, KernelLaunchPlan, KernelUnit, LaunchId, LaunchUnit,
    RegionId,
};
use radix_kir_lower::device_semantics::{
    DependencyEdge, DeviceLegalityFacts, DeviceSemantics, InitializationFact, InitializationPolicy,
    LaunchOrderDependency, ObservationFact, SemanticValue, SemanticValueId, SemanticValueOrigin,
    ValueBinding, ValueGeneration,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::abi::{
    MirKernelDispatchSize, MirKernelResourceAccess, MirKernelWorkgroupCount, MirWorkgroupSize,
};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir::{MirFunctionId, MirType};
use radix_mir_values::Value;
use radix_mir_values::kernel_dispatch::{ElementRange, KernelDispatcher, ResidencyHook};
use radix_mir_values::value::TensorValue;
use radix_types::{NumericWidth, Primitive};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn f32_tensor(values: Vec<f32>) -> Value {
    let len = i64::try_from(values.len()).expect("tensor length fits i64");
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(
            values
                .into_iter()
                .map(|v| Value::Float(f64::from(v)))
                .collect(),
            vec![len],
        )
        .expect("contiguous tensor"),
    )))
}

fn make_resource(
    buffer_id: u32,
    name: &str,
    role: BufferRole,
    binding: u32,
    access: MirKernelResourceAccess,
    f32_ty: MirType,
    count: u64,
) -> DeviceResource {
    DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(buffer_id),
            name: name.to_owned(),
            role,
            storage: MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerProgram,
        },
        version: BufferVersion {
            version: 1,
            element_ty: f32_ty,
            element_count: count,
            shape: Some(vec![count]),
            reduced_projection: None,
        },
        binding: Binding { group: 0, binding },
        access,
    }
}

fn make_unit(function: MirFunctionId, entry: &str, resources: Vec<DeviceResource>) -> KernelUnit {
    KernelUnit {
        function,
        entry: entry.to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources,
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

fn open_cpu_dispatcher(
    engine: Arc<ClosureEngine>,
    kernels: Vec<KernelUnit>,
    types: &TypeTable,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        engine,
        NonZeroUsize::new(1).expect("one worker"),
    )));
    let opened = registry
        .open_partitioned(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(1 << 20),
            Some(NonZeroU32::new(1).expect("one worker")),
            NonZeroU32::new(1).expect("one partition"),
        )
        .expect("CPU opens");
    let session = DeviceSession::from_opened(opened).expect("session");
    let dispatcher = SessionKernelDispatcher::new(session, b"mock".to_vec(), kernels, types)
        .expect("dispatcher");
    dispatcher.borrow_mut().enable_handoff_trace();
    dispatcher
}

#[test]
fn streaming_kv_handoff_matches_declared_regions_bytes_generations_and_observations() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let caller = MirFunctionId(100);

    // Streaming KV sequence:
    //   1. kv_sink_append(sink[4])                  -> 16 B, gen 1 on BufferId(1)
    //   2. kv_ordinary_append(sink[4], kv[8])       -> 16 B + 32 B, gen 1 on BufferId(2)
    //   3. kv_block_flush(sink[4], kv[8], block[12])-> 16 B + 32 B + 48 B, gen 1 on BufferId(3), observed
    let sink_unit = make_unit(
        MirFunctionId(1),
        "kv_sink_append",
        vec![make_resource(
            1,
            "sink",
            BufferRole::InOut,
            0,
            MirKernelResourceAccess::ReadWrite,
            f32_ty,
            4,
        )],
    );
    let ordinary_unit = make_unit(
        MirFunctionId(2),
        "kv_ordinary_append",
        vec![
            make_resource(
                1,
                "sink",
                BufferRole::InOut,
                0,
                MirKernelResourceAccess::Read,
                f32_ty,
                4,
            ),
            make_resource(
                2,
                "kv_ordinary",
                BufferRole::InOut,
                1,
                MirKernelResourceAccess::ReadWrite,
                f32_ty,
                8,
            ),
        ],
    );
    let flush_unit = make_unit(
        MirFunctionId(3),
        "kv_block_flush",
        vec![
            make_resource(
                1,
                "sink",
                BufferRole::InOut,
                0,
                MirKernelResourceAccess::Read,
                f32_ty,
                4,
            ),
            make_resource(
                2,
                "kv_ordinary",
                BufferRole::InOut,
                1,
                MirKernelResourceAccess::Read,
                f32_ty,
                8,
            ),
            make_resource(
                3,
                "kv_block",
                BufferRole::Output,
                2,
                MirKernelResourceAccess::Write,
                f32_ty,
                12,
            ),
        ],
    );

    let mut program = DeviceProgram::new(DeviceProgramLifetime::RepeatingStep);
    program.kernels = vec![sink_unit.clone(), ordinary_unit.clone(), flush_unit.clone()];
    program.launches = vec![
        LaunchUnit {
            id: LaunchId(1),
            kernel_index: 0,
        },
        LaunchUnit {
            id: LaunchId(2),
            kernel_index: 1,
        },
        LaunchUnit {
            id: LaunchId(3),
            kernel_index: 2,
        },
    ];

    let semantics = DeviceSemantics {
        values: vec![
            SemanticValue {
                id: SemanticValueId(0),
                name: "sink_val".to_owned(),
                element_ty: f32_ty,
                element_count: 4,
                origin: SemanticValueOrigin::Synthetic {
                    label: "sink".to_owned(),
                },
            },
            SemanticValue {
                id: SemanticValueId(1),
                name: "ordinary_val".to_owned(),
                element_ty: f32_ty,
                element_count: 8,
                origin: SemanticValueOrigin::Synthetic {
                    label: "ordinary".to_owned(),
                },
            },
            SemanticValue {
                id: SemanticValueId(2),
                name: "block_val".to_owned(),
                element_ty: f32_ty,
                element_count: 12,
                origin: SemanticValueOrigin::Synthetic {
                    label: "block".to_owned(),
                },
            },
        ],
        bindings: vec![
            ValueBinding {
                value: SemanticValueId(0),
                buffer: BufferId(1),
            },
            ValueBinding {
                value: SemanticValueId(1),
                buffer: BufferId(2),
            },
            ValueBinding {
                value: SemanticValueId(2),
                buffer: BufferId(3),
            },
        ],
        generations: vec![
            ValueGeneration {
                value: SemanticValueId(0),
                generation: 1,
                element_ty: f32_ty,
                element_count: 4,
                produced_by: LaunchId(1),
            },
            ValueGeneration {
                value: SemanticValueId(1),
                generation: 1,
                element_ty: f32_ty,
                element_count: 8,
                produced_by: LaunchId(2),
            },
            ValueGeneration {
                value: SemanticValueId(2),
                generation: 1,
                element_ty: f32_ty,
                element_count: 12,
                produced_by: LaunchId(3),
            },
        ],
        roots: vec![LaunchId(1)],
        dependencies: vec![
            DependencyEdge {
                producer: LaunchId(1),
                consumer: LaunchId(2),
                buffer: BufferId(1),
                version: 1,
            },
            DependencyEdge {
                producer: LaunchId(2),
                consumer: LaunchId(3),
                buffer: BufferId(2),
                version: 1,
            },
        ],
        ordering_dependencies: vec![
            LaunchOrderDependency {
                caller,
                before: LaunchId(1),
                after: LaunchId(2),
            },
            LaunchOrderDependency {
                caller,
                before: LaunchId(2),
                after: LaunchId(3),
            },
        ],
        initializations: vec![
            InitializationFact {
                buffer: BufferId(1),
                policy: InitializationPolicy::HostProvided,
            },
            InitializationFact {
                buffer: BufferId(2),
                policy: InitializationPolicy::HostProvided,
            },
            InitializationFact {
                buffer: BufferId(3),
                policy: InitializationPolicy::KernelInitialized,
            },
        ],
        observations: vec![ObservationFact {
            buffer: BufferId(3),
            version: 1,
            at_launch: LaunchId(3),
        }],
        ..DeviceSemantics::default()
    };

    let declared = derive_prepared_launch_regions(
        &program,
        &semantics,
        Some(caller),
        &DeviceLegalityFacts::default(),
    )
    .expect("prepared launch regions derive");
    assert_eq!(declared.len(), 1);
    assert_eq!(
        declared[0].launches(),
        vec![LaunchId(1), LaunchId(2), LaunchId(3)]
    );

    let engine = Arc::new(
        ClosureEngine::new()
            .with_kernel("kv_sink_append", |_| Ok(()))
            .with_kernel("kv_ordinary_append", |_| Ok(()))
            .with_kernel("kv_block_flush", |_| Ok(())),
    );
    let dispatcher = open_cpu_dispatcher(engine, program.kernels.clone(), &types);
    let caller_regions = semantics
        .derive_prepared_regions_for_caller(caller, &[LaunchId(1), LaunchId(2), LaunchId(3)]);
    dispatcher.borrow_mut().set_device_semantics(
        semantics.clone(),
        BTreeMap::from([(caller, caller_regions)]),
    );
    assert!(dispatcher.borrow().device_semantics().is_some());
    assert!(dispatcher.borrow().caller_regions().contains_key(&caller));

    let sink = f32_tensor(vec![1.0; 4]);
    let ordinary = f32_tensor(vec![2.0; 8]);
    let block_out = f32_tensor(vec![0.0; 12]);
    let block_token = {
        let hook: ResidencyHook = dispatcher.clone();
        let mut args1 = [sink.clone()];
        hook.borrow_mut()
            .dispatch(MirFunctionId(1), &mut args1, Span::default())
            .expect("sink dispatch");
        let mut args2 = [sink.clone(), ordinary.clone()];
        hook.borrow_mut()
            .dispatch(MirFunctionId(2), &mut args2, Span::default())
            .expect("ordinary dispatch");
        let mut args3 = [sink, ordinary, block_out.clone()];
        hook.borrow_mut()
            .dispatch(MirFunctionId(3), &mut args3, Span::default())
            .expect("flush dispatch");
        let Value::Tensor(tensor) = &block_out else {
            panic!("block tensor");
        };
        let token = tensor.borrow().device_residency().expect("resident").0;
        hook.borrow_mut()
            .make_host_current(token, ElementRange { start: 0, end: 12 })
            .expect("end-of-region observation");
        token
    };
    dispatcher.borrow_mut().flush().expect("flush");
    let _ = block_token;

    let element_bytes = BTreeMap::from([(f32_id.0, 4u64)]);
    let guard = dispatcher.borrow();
    let trace = guard.handoff_trace().expect("handoff trace enabled");
    let report = verify_handoff_against_prepared_regions(&declared, trace, &element_bytes)
        .expect("streaming KV handoff matches compiler semantics");
    assert_eq!(report.verified_regions, 1);
    assert_eq!(report.verified_launches, 3);
    assert_eq!(report.verified_observations, 1);
    assert_eq!(report.halted_at_fault, None);
    assert_eq!(trace.launches[0].buffers[0].span_bytes, 16);
    assert_eq!(trace.launches[1].buffers[1].span_bytes, 32);
    assert_eq!(trace.launches[2].buffers[2].span_bytes, 48);
}

#[test]
fn handoff_trace_preserves_repeated_kernel_a_b_a_in_one_region() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let caller = MirFunctionId(200);

    // Kernel A (f1) and Kernel B (f2) executed as A (L1) -> B (L2) -> A (L3) on shared BufferId(1).
    let unit_a = make_unit(
        MirFunctionId(1),
        "kv_append",
        vec![make_resource(
            1,
            "kv",
            BufferRole::InOut,
            0,
            MirKernelResourceAccess::ReadWrite,
            f32_ty,
            4,
        )],
    );
    let unit_b = make_unit(
        MirFunctionId(2),
        "kv_scale",
        vec![
            make_resource(
                1,
                "kv",
                BufferRole::InOut,
                0,
                MirKernelResourceAccess::Read,
                f32_ty,
                4,
            ),
            make_resource(
                2,
                "scale_out",
                BufferRole::Output,
                1,
                MirKernelResourceAccess::Write,
                f32_ty,
                4,
            ),
        ],
    );
    let mut program = DeviceProgram::new(DeviceProgramLifetime::SingleRun);
    program.kernels = vec![unit_a.clone(), unit_b.clone()];
    program.launches = vec![
        LaunchUnit {
            id: LaunchId(1),
            kernel_index: 0,
        },
        LaunchUnit {
            id: LaunchId(2),
            kernel_index: 1,
        },
        LaunchUnit {
            id: LaunchId(3),
            kernel_index: 0,
        },
    ];
    let semantics = DeviceSemantics {
        values: vec![SemanticValue {
            id: SemanticValueId(0),
            name: "kv".to_owned(),
            element_ty: f32_ty,
            element_count: 4,
            origin: SemanticValueOrigin::Synthetic {
                label: "kv".to_owned(),
            },
        }],
        bindings: vec![ValueBinding {
            value: SemanticValueId(0),
            buffer: BufferId(1),
        }],
        generations: vec![
            ValueGeneration {
                value: SemanticValueId(0),
                generation: 1,
                element_ty: f32_ty,
                element_count: 4,
                produced_by: LaunchId(1),
            },
            ValueGeneration {
                value: SemanticValueId(0),
                generation: 2,
                element_ty: f32_ty,
                element_count: 4,
                produced_by: LaunchId(3),
            },
        ],
        roots: vec![LaunchId(1)],
        dependencies: vec![
            DependencyEdge {
                producer: LaunchId(1),
                consumer: LaunchId(2),
                buffer: BufferId(1),
                version: 1,
            },
            DependencyEdge {
                producer: LaunchId(1),
                consumer: LaunchId(3),
                buffer: BufferId(1),
                version: 1,
            },
        ],
        ordering_dependencies: vec![
            LaunchOrderDependency {
                caller,
                before: LaunchId(1),
                after: LaunchId(2),
            },
            LaunchOrderDependency {
                caller,
                before: LaunchId(2),
                after: LaunchId(3),
            },
        ],
        initializations: vec![InitializationFact {
            buffer: BufferId(1),
            policy: InitializationPolicy::HostProvided,
        }],
        ..DeviceSemantics::default()
    };

    let declared = derive_prepared_launch_regions(
        &program,
        &semantics,
        Some(caller),
        &DeviceLegalityFacts::default(),
    )
    .expect("A -> B -> A region derives");
    assert_eq!(declared.len(), 1);
    assert_eq!(
        declared[0].launches(),
        vec![LaunchId(1), LaunchId(2), LaunchId(3)]
    );

    let engine = Arc::new(
        ClosureEngine::new()
            .with_kernel("kv_append", |_| Ok(()))
            .with_kernel("kv_scale", |_| Ok(())),
    );
    let dispatcher = open_cpu_dispatcher(engine, program.kernels.clone(), &types);
    let kv = f32_tensor(vec![1.0; 4]);
    let scale_out = f32_tensor(vec![0.0; 4]);
    let hook: ResidencyHook = dispatcher.clone();
    hook.borrow_mut()
        .dispatch(MirFunctionId(1), &mut [kv.clone()], Span::default())
        .expect("A1");
    hook.borrow_mut()
        .dispatch(
            MirFunctionId(2),
            &mut [kv.clone(), scale_out],
            Span::default(),
        )
        .expect("B");
    hook.borrow_mut()
        .dispatch(MirFunctionId(1), &mut [kv], Span::default())
        .expect("A2");
    dispatcher.borrow_mut().flush().expect("flush");

    let element_bytes = BTreeMap::from([(f32_id.0, 4u64)]);
    let guard = dispatcher.borrow();
    let trace = guard.handoff_trace().expect("trace");
    let report = verify_handoff_against_prepared_regions(&declared, trace, &element_bytes)
        .expect("A -> B -> A matches declared schedule");
    assert_eq!(report.verified_launches, 3);
    let gens: Vec<u32> = trace
        .launches
        .iter()
        .map(|event| event.buffers[0].write_generation_after)
        .collect();
    assert_eq!(gens, vec![1, 1, 2]);
}

#[test]
fn handoff_verifier_rejects_stale_binding_generation_and_handle_rebind() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let caller = MirFunctionId(300);

    let unit_a = make_unit(
        MirFunctionId(1),
        "write_kv",
        vec![make_resource(
            1,
            "kv",
            BufferRole::InOut,
            0,
            MirKernelResourceAccess::ReadWrite,
            f32_ty,
            4,
        )],
    );
    let unit_b = make_unit(
        MirFunctionId(2),
        "read_kv",
        vec![
            make_resource(
                1,
                "kv",
                BufferRole::InOut,
                0,
                MirKernelResourceAccess::Read,
                f32_ty,
                4,
            ),
            make_resource(
                2,
                "read_out",
                BufferRole::Output,
                1,
                MirKernelResourceAccess::Write,
                f32_ty,
                4,
            ),
        ],
    );
    let mut program = DeviceProgram::new(DeviceProgramLifetime::SingleRun);
    program.kernels = vec![unit_a.clone(), unit_b.clone()];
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
        values: vec![SemanticValue {
            id: SemanticValueId(0),
            name: "kv".to_owned(),
            element_ty: f32_ty,
            element_count: 4,
            origin: SemanticValueOrigin::Synthetic {
                label: "kv".to_owned(),
            },
        }],
        bindings: vec![ValueBinding {
            value: SemanticValueId(0),
            buffer: BufferId(1),
        }],
        generations: vec![ValueGeneration {
            value: SemanticValueId(0),
            generation: 1,
            element_ty: f32_ty,
            element_count: 4,
            produced_by: LaunchId(1),
        }],
        roots: vec![LaunchId(1)],
        dependencies: vec![DependencyEdge {
            producer: LaunchId(1),
            consumer: LaunchId(2),
            buffer: BufferId(1),
            version: 1,
        }],
        ordering_dependencies: vec![LaunchOrderDependency {
            caller,
            before: LaunchId(1),
            after: LaunchId(2),
        }],
        initializations: vec![InitializationFact {
            buffer: BufferId(1),
            policy: InitializationPolicy::HostProvided,
        }],
        ..DeviceSemantics::default()
    };
    let declared = derive_prepared_launch_regions(
        &program,
        &semantics,
        Some(caller),
        &DeviceLegalityFacts::default(),
    )
    .expect("regions derive");
    let element_bytes = BTreeMap::from([(f32_id.0, 4u64)]);

    // Case A: Generation drifts between L1 and L2 (out-of-band host mutation / stale binding).
    let engine = Arc::new(
        ClosureEngine::new()
            .with_kernel("write_kv", |_| Ok(()))
            .with_kernel("read_kv", |_| Ok(())),
    );
    let dispatcher_gen = open_cpu_dispatcher(Arc::clone(&engine), program.kernels.clone(), &types);
    let kv = f32_tensor(vec![1.0; 4]);
    let read_out = f32_tensor(vec![0.0; 4]);
    let hook: ResidencyHook = dispatcher_gen.clone();
    hook.borrow_mut()
        .dispatch(MirFunctionId(1), &mut [kv.clone()], Span::default())
        .expect("write_kv");
    dispatcher_gen
        .borrow_mut()
        .handoff_trace_mut()
        .expect("trace")
        .note_host_write_generation(BufferId(1));
    hook.borrow_mut()
        .dispatch(MirFunctionId(2), &mut [kv, read_out], Span::default())
        .expect("read_kv");
    let err_gen = verify_handoff_against_prepared_regions(
        &declared,
        dispatcher_gen.borrow().handoff_trace().expect("trace"),
        &element_bytes,
    )
    .expect_err("mutated generation must trigger StaleBinding");
    assert!(matches!(
        err_gen,
        HandoffMismatch::StaleBinding {
            launch: LaunchId(2),
            buffer: BufferId(1),
            ..
        }
    ));

    // Case B: Rebound tensor backing swaps SessionHandle between L1 and L2.
    let dispatcher_rebind = open_cpu_dispatcher(engine, program.kernels, &types);
    let hook_rebind: ResidencyHook = dispatcher_rebind.clone();
    let kv_first = f32_tensor(vec![1.0; 4]);
    let kv_rebound = f32_tensor(vec![2.0; 4]);
    let read_out_rebind = f32_tensor(vec![0.0; 4]);
    hook_rebind
        .borrow_mut()
        .dispatch(MirFunctionId(1), &mut [kv_first], Span::default())
        .expect("write_kv");
    hook_rebind
        .borrow_mut()
        .dispatch(
            MirFunctionId(2),
            &mut [kv_rebound, read_out_rebind],
            Span::default(),
        )
        .expect("read_kv");
    let err_handle = verify_handoff_against_prepared_regions(
        &declared,
        dispatcher_rebind.borrow().handoff_trace().expect("trace"),
        &element_bytes,
    )
    .expect_err("rebound handle must trigger StaleBinding");
    assert!(matches!(
        err_handle,
        HandoffMismatch::StaleBinding {
            launch: LaunchId(2),
            buffer: BufferId(1),
            ..
        }
    ));
}

#[test]
fn handoff_verifier_enforces_mid_region_observation_boundaries() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let caller = MirFunctionId(400);

    let unit_1 = make_unit(
        MirFunctionId(1),
        "stage_one",
        vec![make_resource(
            1,
            "buf",
            BufferRole::InOut,
            0,
            MirKernelResourceAccess::ReadWrite,
            f32_ty,
            4,
        )],
    );
    let unit_2 = make_unit(
        MirFunctionId(2),
        "stage_two",
        vec![make_resource(
            1,
            "buf",
            BufferRole::InOut,
            0,
            MirKernelResourceAccess::ReadWrite,
            f32_ty,
            4,
        )],
    );
    let unit_3 = make_unit(
        MirFunctionId(3),
        "stage_three",
        vec![make_resource(
            1,
            "buf",
            BufferRole::InOut,
            0,
            MirKernelResourceAccess::ReadWrite,
            f32_ty,
            4,
        )],
    );
    let mut program = DeviceProgram::new(DeviceProgramLifetime::SingleRun);
    program.kernels = vec![unit_1, unit_2, unit_3];
    program.launches = vec![
        LaunchUnit {
            id: LaunchId(1),
            kernel_index: 0,
        },
        LaunchUnit {
            id: LaunchId(2),
            kernel_index: 1,
        },
        LaunchUnit {
            id: LaunchId(3),
            kernel_index: 2,
        },
    ];
    let base_semantics = DeviceSemantics {
        values: vec![SemanticValue {
            id: SemanticValueId(0),
            name: "buf".to_owned(),
            element_ty: f32_ty,
            element_count: 4,
            origin: SemanticValueOrigin::Synthetic {
                label: "buf".to_owned(),
            },
        }],
        bindings: vec![ValueBinding {
            value: SemanticValueId(0),
            buffer: BufferId(1),
        }],
        generations: vec![
            ValueGeneration {
                value: SemanticValueId(0),
                generation: 1,
                element_ty: f32_ty,
                element_count: 4,
                produced_by: LaunchId(1),
            },
            ValueGeneration {
                value: SemanticValueId(0),
                generation: 2,
                element_ty: f32_ty,
                element_count: 4,
                produced_by: LaunchId(2),
            },
        ],
        roots: vec![LaunchId(1)],
        dependencies: vec![
            DependencyEdge {
                producer: LaunchId(1),
                consumer: LaunchId(2),
                buffer: BufferId(1),
                version: 1,
            },
            DependencyEdge {
                producer: LaunchId(2),
                consumer: LaunchId(3),
                buffer: BufferId(1),
                version: 1,
            },
        ],
        ordering_dependencies: vec![
            LaunchOrderDependency {
                caller,
                before: LaunchId(1),
                after: LaunchId(2),
            },
            LaunchOrderDependency {
                caller,
                before: LaunchId(2),
                after: LaunchId(3),
            },
        ],
        initializations: vec![InitializationFact {
            buffer: BufferId(1),
            policy: InitializationPolicy::HostProvided,
        }],
        ..DeviceSemantics::default()
    };

    let engine = Arc::new(
        ClosureEngine::new()
            .with_kernel("stage_one", |_| Ok(()))
            .with_kernel("stage_two", |_| Ok(()))
            .with_kernel("stage_three", |_| Ok(())),
    );
    let dispatcher = open_cpu_dispatcher(engine, program.kernels.clone(), &types);
    let buf = f32_tensor(vec![1.0; 4]);
    let hook: ResidencyHook = dispatcher.clone();
    hook.borrow_mut()
        .dispatch(MirFunctionId(1), &mut [buf.clone()], Span::default())
        .expect("stage_one");
    hook.borrow_mut()
        .dispatch(MirFunctionId(2), &mut [buf.clone()], Span::default())
        .expect("stage_two");
    let token = {
        let Value::Tensor(tensor) = &buf else {
            panic!("tensor");
        };
        tensor.borrow().device_residency().expect("resident").0
    };
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 4 })
        .expect("mid-stream host readback after stage_two");
    hook.borrow_mut()
        .dispatch(MirFunctionId(3), &mut [buf], Span::default())
        .expect("stage_three");
    dispatcher.borrow_mut().flush().expect("flush");

    let element_bytes = BTreeMap::from([(f32_id.0, 4u64)]);
    let guard = dispatcher.borrow();
    let trace = guard.handoff_trace().expect("trace");

    // Unsplit region refuses the interior host readback after launch 2.
    let unsplit = derive_prepared_launch_regions(
        &program,
        &base_semantics,
        Some(caller),
        &DeviceLegalityFacts::default(),
    )
    .expect("unsplit regions derive");
    assert_eq!(unsplit.len(), 1);
    let err = verify_handoff_against_prepared_regions(&unsplit, trace, &element_bytes)
        .expect_err("mid-region readback without ObservationFact must fail");
    assert!(matches!(
        err,
        HandoffMismatch::MidRegionObservation {
            region: RegionId(0),
            after_launch_seq: 2,
            ..
        }
    ));

    // Adding the declared ObservationFact at LaunchId(2) splits into [L1, L2] and [L3], admitting the readback.
    let mut split_semantics = base_semantics;
    split_semantics.observations.push(ObservationFact {
        buffer: BufferId(1),
        version: 1,
        at_launch: LaunchId(2),
    });
    let split = derive_prepared_launch_regions(
        &program,
        &split_semantics,
        Some(caller),
        &DeviceLegalityFacts::default(),
    )
    .expect("split regions derive");
    assert_eq!(split.len(), 2);
    assert_eq!(split[0].launches(), vec![LaunchId(1), LaunchId(2)]);
    assert_eq!(split[1].launches(), vec![LaunchId(3)]);
    let report = verify_handoff_against_prepared_regions(&split, trace, &element_bytes)
        .expect("split observation boundary passes handoff audit");
    assert_eq!(report.verified_regions, 2);
    assert_eq!(report.verified_launches, 3);
    assert_eq!(report.verified_observations, 1);
}

#[test]
fn later_launch_fault_preserves_lowest_launch_lowest_lane_and_never_retries() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let caller = MirFunctionId(500);

    let unit_1 = make_unit(
        MirFunctionId(1),
        "step_clean",
        vec![make_resource(
            1,
            "kv",
            BufferRole::InOut,
            0,
            MirKernelResourceAccess::ReadWrite,
            f32_ty,
            4,
        )],
    );
    let unit_2 = make_unit(
        MirFunctionId(2),
        "step_fault_second",
        vec![make_resource(
            1,
            "kv",
            BufferRole::InOut,
            0,
            MirKernelResourceAccess::ReadWrite,
            f32_ty,
            4,
        )],
    );
    let unit_3 = make_unit(
        MirFunctionId(3),
        "step_fault_third",
        vec![make_resource(
            1,
            "kv",
            BufferRole::InOut,
            0,
            MirKernelResourceAccess::ReadWrite,
            f32_ty,
            4,
        )],
    );

    let l1_runs = Arc::new(AtomicUsize::new(0));
    let l2_runs = Arc::new(AtomicUsize::new(0));
    let l3_runs = Arc::new(AtomicUsize::new(0));
    let l1_runs_c = Arc::clone(&l1_runs);
    let l2_runs_c = Arc::clone(&l2_runs);
    let l3_runs_c = Arc::clone(&l3_runs);

    let engine = Arc::new(
        ClosureEngine::new()
            .with_kernel("step_clean", move |_| {
                l1_runs_c.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
            .with_kernel("step_fault_second", move |ctx| {
                l2_runs_c.fetch_add(1, Ordering::SeqCst);
                // Site 0 fires lane 5 (word 6), site 1 fires lane 2 (word 3).
                ctx.write(1, 0, &6u32.to_le_bytes())?;
                ctx.write(1, 4, &3u32.to_le_bytes())
            })
            .with_kernel("step_fault_third", move |ctx| {
                l3_runs_c.fetch_add(1, Ordering::SeqCst);
                // Third launch fires lane 0 (word 1), which must lose to second launch (lowest launch wins).
                ctx.write(1, 0, &1u32.to_le_bytes())
            }),
    );

    let mut program = DeviceProgram::new(DeviceProgramLifetime::SingleRun);
    program.kernels = vec![unit_1, unit_2, unit_3];
    program.launches = vec![
        LaunchUnit {
            id: LaunchId(1),
            kernel_index: 0,
        },
        LaunchUnit {
            id: LaunchId(2),
            kernel_index: 1,
        },
        LaunchUnit {
            id: LaunchId(3),
            kernel_index: 2,
        },
    ];
    let semantics = DeviceSemantics {
        values: vec![SemanticValue {
            id: SemanticValueId(0),
            name: "kv".to_owned(),
            element_ty: f32_ty,
            element_count: 4,
            origin: SemanticValueOrigin::Synthetic {
                label: "kv".to_owned(),
            },
        }],
        bindings: vec![ValueBinding {
            value: SemanticValueId(0),
            buffer: BufferId(1),
        }],
        generations: vec![
            ValueGeneration {
                value: SemanticValueId(0),
                generation: 1,
                element_ty: f32_ty,
                element_count: 4,
                produced_by: LaunchId(1),
            },
            ValueGeneration {
                value: SemanticValueId(0),
                generation: 2,
                element_ty: f32_ty,
                element_count: 4,
                produced_by: LaunchId(2),
            },
            ValueGeneration {
                value: SemanticValueId(0),
                generation: 3,
                element_ty: f32_ty,
                element_count: 4,
                produced_by: LaunchId(3),
            },
        ],
        roots: vec![LaunchId(1)],
        dependencies: vec![
            DependencyEdge {
                producer: LaunchId(1),
                consumer: LaunchId(2),
                buffer: BufferId(1),
                version: 1,
            },
            DependencyEdge {
                producer: LaunchId(2),
                consumer: LaunchId(3),
                buffer: BufferId(1),
                version: 1,
            },
        ],
        ordering_dependencies: vec![
            LaunchOrderDependency {
                caller,
                before: LaunchId(1),
                after: LaunchId(2),
            },
            LaunchOrderDependency {
                caller,
                before: LaunchId(2),
                after: LaunchId(3),
            },
        ],
        initializations: vec![InitializationFact {
            buffer: BufferId(1),
            policy: InitializationPolicy::HostProvided,
        }],
        ..DeviceSemantics::default()
    };
    let declared = derive_prepared_launch_regions(
        &program,
        &semantics,
        Some(caller),
        &DeviceLegalityFacts::default(),
    )
    .expect("regions derive");

    let dispatcher = open_cpu_dispatcher(engine, program.kernels, &types);
    {
        let mut d = dispatcher.borrow_mut();
        d.set_fault_sites(
            "step_clean",
            vec![FaultSite {
                id: 0,
                kind: FaultKind::Recoverable("clean".to_owned()),
                text: "clean".to_owned(),
            }],
        );
        d.set_fault_sites(
            "step_fault_second",
            vec![
                FaultSite {
                    id: 0,
                    kind: FaultKind::Recoverable("second_site0_lane5".to_owned()),
                    text: "second_0".to_owned(),
                },
                FaultSite {
                    id: 1,
                    kind: FaultKind::Recoverable("second_site1_lane2".to_owned()),
                    text: "second_1".to_owned(),
                },
            ],
        );
        d.set_fault_sites(
            "step_fault_third",
            vec![FaultSite {
                id: 0,
                kind: FaultKind::Recoverable("third_site0_lane0".to_owned()),
                text: "third_0".to_owned(),
            }],
        );
    }

    let kv = f32_tensor(vec![1.0; 4]);
    let hook: ResidencyHook = dispatcher.clone();
    hook.borrow_mut().set_launch_owner(Some(42));
    hook.borrow_mut()
        .dispatch(MirFunctionId(1), &mut [kv.clone()], Span::new(1, 2))
        .expect("step_clean queues");
    hook.borrow_mut()
        .dispatch(MirFunctionId(2), &mut [kv.clone()], Span::new(3, 4))
        .expect("step_fault_second queues");
    hook.borrow_mut()
        .dispatch(MirFunctionId(3), &mut [kv], Span::new(5, 6))
        .expect("step_fault_third queues");

    let delivered = dispatcher
        .borrow_mut()
        .deliver_faults()
        .expect("fault delivery succeeds")
        .expect("fault delivered");
    let Delivered::Recoverable { text, launch, lane } = delivered else {
        panic!("expected recoverable fault delivery");
    };
    assert_eq!(
        launch.entry, "step_fault_second",
        "lowest faulting launch wins over launch 3"
    );
    assert_eq!(
        lane, 2,
        "lowest faulting lane within launch 2 wins over lane 5"
    );
    assert_eq!(text, "second_site1_lane2");
    assert_eq!(launch.owner, Some(42));

    // Pending batch was consumed once; flushing or re-delivering never re-launches or retries.
    assert!(
        dispatcher
            .borrow_mut()
            .deliver_faults()
            .expect("second delivery")
            .is_none()
    );
    dispatcher
        .borrow_mut()
        .flush()
        .expect("clean flush after consumed fault");
    assert_eq!(l1_runs.load(Ordering::SeqCst), 1);
    assert_eq!(l2_runs.load(Ordering::SeqCst), 1);
    assert_eq!(l3_runs.load(Ordering::SeqCst), 1);

    let element_bytes = BTreeMap::from([(f32_id.0, 4u64)]);
    let guard = dispatcher.borrow();
    let trace = guard.handoff_trace().expect("trace");
    assert_eq!(trace.faults.len(), 1);
    assert_eq!(trace.faults[0].entry, "step_fault_second");
    assert_eq!(trace.faults[0].lane, Some(2));
    assert!(matches!(
        trace.faults[0].kind,
        RuntimeFaultKind::Recoverable {
            owner: Some(42),
            ..
        }
    ));
    let report = verify_handoff_against_prepared_regions(&declared, trace, &element_bytes)
        .expect("handoff trace accepts halted/consumed fault without speculative retry");
    assert_eq!(report.halted_at_fault, Some(3));

    // Verify SpeculativeRetryAfterFault if a trace falsely appends an extra launch after a fault.
    let mut retried = trace.clone();
    retried.faults[0].after_launch_seq = 2;
    let err = verify_handoff_against_prepared_regions(&declared, &retried, &element_bytes)
        .expect_err("extra launch after fault must be rejected");
    assert!(matches!(
        err,
        HandoffMismatch::SpeculativeRetryAfterFault {
            fault_after_seq: 2,
            total_launches: 3,
        }
    ));
}

#[cfg(all(feature = "device", feature = "mir-clif"))]
#[test]
fn prepared_cpu_session_installs_semantics_and_traces_kir_launches() {
    use crate::device::CpuLaneEngine;
    use crate::prepared_cpu::prepare_cpu_device_image;
    use crate::session::open_device_session;
    use crate::system_registry::CpuDeviceShape;

    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("kv_prepared_cpu.fab");
    std::fs::write(
        &entry,
        r#"+++ toml
locale = "en"
+++ faber
@ public
kernel sink_append(tensor<i32, [4]> src, mut tensor<i32, [4]> sink) → void {
    for from src at [i] thread lane { sink[[i]] ← src[[i]] }
}
@ public
kernel ordinary_append(tensor<i32, [4]> sink, mut tensor<i32, [4]> kv) → void {
    for from sink at [i] thread lane { kv[[i]] ← sink[[i]] + 1 }
}
@ public
kernel block_flush(tensor<i32, [4]> kv, mut tensor<i32, [4]> out) → void {
    for from kv at [i] thread lane { out[[i]] ← kv[[i]] }
}
fn kv_step(tensor<i32, [4]> src, mut tensor<i32, [4]> sink, mut tensor<i32, [4]> kv, mut tensor<i32, [4]> out) → void {
    sink_append(src, mut sink)
    ordinary_append(sink, mut kv)
    block_flush(kv, mut out)
}
main {
    let tensor<i32, [4]> src ← ti32[4] {}
    mut tensor<i32, [4]> sink ← ti32[4] {}
    mut tensor<i32, [4]> kv ← ti32[4] {}
    mut tensor<i32, [4]> out ← ti32[4] {}
    kv_step(src, mut sink, mut kv, mut out)
}
"#,
    )
    .expect("write fixture");

    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let find_fn = |name: &str| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|symbol| lowered.interner.resolve(symbol) == name)
                })
                .unwrap_or_else(|| panic!("missing function `{name}`"))
                .id
        };
        let sink_fn = find_fn("sink_append");
        let ordinary_fn = find_fn("ordinary_append");
        let flush_fn = find_fn("block_flush");
        let kv_step = find_fn("kv_step");
        let main_fn = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.name.is_none())
            .expect("main function")
            .id;

        let prepared = prepare_cpu_device_image(
            &entry,
            lowered,
            &lowered.validated,
            NonZeroU32::new(1),
            false,
            false,
            &[main_fn],
        )
        .expect("prepared CPU image builds");

        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(CpuRuntime::new(
            CpuLaneEngine::shared(),
            NonZeroUsize::new(1).expect("one worker"),
        )));
        let admitted = open_device_session(
            &entry,
            radix::program::mir::DeviceSelection::Cpu,
            &mut registry,
            CpuDeviceShape {
                workers: NonZeroU32::new(1),
                partitions: NonZeroU32::MIN,
            },
        )
        .expect("CPU session opens");

        let dispatcher = prepared
            .build_dispatcher(admitted, &lowered.validated)
            .expect("dispatcher builds from prepared CPU image");
        {
            let guard = dispatcher.borrow();
            let semantics = guard
                .device_semantics()
                .expect("prepared CPU session installs DeviceSemantics");
            assert!(!semantics.values.is_empty());
            assert!(!semantics.bindings.is_empty());
            assert!(!semantics.generations.is_empty());
            assert!(
                !guard.prepared_regions().is_empty(),
                "prepared CPU session installs prepared_regions"
            );
            assert!(
                guard.caller_regions().contains_key(&kv_step),
                "prepared CPU session installs caller_regions for kv_step"
            );
        }

        dispatcher.borrow_mut().enable_handoff_trace();

        let i32_tensor = |values: Vec<i64>| {
            let len = i64::try_from(values.len()).expect("len fits i64");
            Value::Tensor(Rc::new(RefCell::new(
                TensorValue::try_contiguous(
                    values.into_iter().map(Value::Int).collect(),
                    vec![len],
                )
                .expect("contiguous i32 tensor"),
            )))
        };
        let src = i32_tensor(vec![10, 20, 30, 40]);
        let sink = i32_tensor(vec![0; 4]);
        let kv = i32_tensor(vec![0; 4]);
        let out = i32_tensor(vec![0; 4]);

        let hook: ResidencyHook = dispatcher.clone();
        hook.borrow_mut()
            .dispatch(sink_fn, &mut [src, sink.clone()], Span::default())
            .expect("sink_append KIR dispatch");
        hook.borrow_mut()
            .dispatch(ordinary_fn, &mut [sink, kv.clone()], Span::default())
            .expect("ordinary_append KIR dispatch");
        hook.borrow_mut()
            .dispatch(flush_fn, &mut [kv, out.clone()], Span::default())
            .expect("block_flush KIR dispatch");

        let out_token = {
            let Value::Tensor(tensor) = &out else {
                panic!("out tensor");
            };
            tensor.borrow().device_residency().expect("resident").0
        };
        hook.borrow_mut()
            .make_host_current(out_token, ElementRange { start: 0, end: 4 })
            .expect("host readback");
        dispatcher.borrow_mut().flush().expect("flush");

        let Value::Tensor(tensor) = &out else {
            panic!("out tensor");
        };
        let actual: Vec<i64> = (0..4)
            .map(|idx| match tensor.borrow().data.get(idx) {
                Some(Value::Int(value)) => value,
                other => panic!("expected int, got {other:?}"),
            })
            .collect();
        assert_eq!(actual, vec![11, 21, 31, 41]);

        let guard = dispatcher.borrow();
        let trace = guard.handoff_trace().expect("handoff trace enabled");
        assert_eq!(
            trace.launches.len(),
            3,
            "KIR launches: {:#?}",
            trace.launches
        );
        assert_eq!(trace.launches[0].function, sink_fn);
        assert_eq!(trace.launches[1].function, ordinary_fn);
        assert_eq!(trace.launches[2].function, flush_fn);
        for launch in &trace.launches {
            assert_eq!(
                launch.buffers.len(),
                2,
                "KIR trace must record both bound storage buffers: {launch:#?}"
            );
            assert!(launch.buffers.iter().all(|buf| buf.span_bytes == 16));
        }
        assert_eq!(trace.observations.len(), 1);
        assert_eq!(trace.observations[0].after_launch_seq, 3);
        assert_eq!(trace.observations[0].span_bytes, 16);
    })
    .expect("fixture lowers");
}
