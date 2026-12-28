use super::*;
use radix_device_core::backend::DeviceClass;
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_cpu::{ClosureEngine, CpuRuntime};
use radix_mir_values::kernel_dispatch::KernelDispatcher;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;

#[test]
fn stage_span_refuses_a_missing_stage_and_returns_an_in_range_span() {
    let spans = [LaunchSpan::Replicate];

    assert_eq!(
        stage_span("kernel_entry", &spans, 0).unwrap(),
        &LaunchSpan::Replicate
    );

    let error = stage_span("kernel_entry", &spans, 1).expect_err("missing stage must be refused");
    assert!(error.contains("kernel_entry"), "{error}");
    assert!(error.contains("stage 1"), "{error}");
    assert!(error.contains("of 1"), "{error}");
}

#[test]
fn cpu_dispatch_entry_counts_a_logical_call_without_fabricating_a_stage() {
    let engine = Arc::new(ClosureEngine::new());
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
        .expect("CPU runtime opens");
    let session = DeviceSession::from_opened(opened).expect("session opens");
    let types = TypeTable::new();
    let dispatcher = SessionKernelDispatcher::new(session, Vec::new(), Vec::new(), &types)
        .expect("empty dispatcher compiles");

    let result = KernelDispatcher::dispatch(
        &mut *dispatcher.borrow_mut(),
        MirFunctionId(7),
        &mut [],
        Span::default(),
    );
    assert!(
        result.is_err(),
        "the fixture deliberately has no logical entry"
    );
    let runtime = dispatcher.borrow().runtime_stats();
    let work = runtime
        .cpu_partitions
        .expect("CPU counters are available")
        .work;
    assert_eq!(work.logical_calls, 1);
    assert_eq!(work.stage_launches, 0);
    assert_eq!(work.planned_chunks, 0);
    assert_eq!(work.submissions, 0);
}

#[test]
fn first_use_zero_scratch_stays_resident_on_cpu() {
    check_first_use_zero_on_cpu(MirKernelResourceAccess::ReadWrite);
}

#[test]
fn first_use_zero_write_only_output_stays_resident_on_cpu() {
    check_first_use_zero_on_cpu(MirKernelResourceAccess::Write);
}

fn check_first_use_zero_on_cpu(access: MirKernelResourceAccess) {
    use radix_kir_lower::device_plan_compiler::LibraryOperation;
    use radix_kir_lower::device_program::{
        Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion,
        DeviceResource, KernelLaunchPlan,
    };
    use radix_kir_lower::kernel_plan::CollectionKernelPlan;
    use radix_mir::MirType;
    use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
    use radix_mir::layout::MirTensorStorageLayout;

    let mut types = TypeTable::new();
    let ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let kernel = KernelUnit {
        function: MirFunctionId(1),
        entry: "zero_scratch".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![DeviceResource {
            buffer: BufferIdentity {
                id: BufferId(0),
                name: "scratch".to_owned(),
                role: if access == MirKernelResourceAccess::Write {
                    BufferRole::Output
                } else {
                    BufferRole::InOut
                },
                storage: MirTensorStorageLayout::DeviceHandle,
                lifetime: BufferLifetime::PerProgram,
            },
            version: BufferVersion {
                version: 1,
                element_ty: MirType::semantic(ty),
                element_count: 4,
                shape: Some(vec![4]),
                reduced_projection: None,
            },
            binding: Binding {
                group: 0,
                binding: 0,
            },
            access,
        }],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    };
    let engine = Arc::new(ClosureEngine::new().with_kernel("zero_scratch", |_| Ok(())));
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        engine,
        NonZeroUsize::new(1).unwrap(),
    )));
    let opened = registry
        .open_partitioned(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(1 << 20),
            Some(NonZeroU32::new(1).unwrap()),
            NonZeroU32::new(1).unwrap(),
        )
        .expect("CPU opens");
    let session = DeviceSession::from_opened(opened).expect("session");
    let dispatcher = SessionKernelDispatcher::new(
        session,
        b"kernel void zero_scratch() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let zeros = radix_mir_values::tensor_value_filled(
        Value::Float(0.0),
        Some(DenseKind::F32),
        4,
        vec![4],
        Span::default(),
    )
    .expect("zeros");
    let Value::Tensor(tensor) = &zeros else {
        panic!("tensor")
    };
    assert!(tensor.borrow().data.is_deferred_zeros());
    let tensor = Rc::clone(tensor);
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zeros];
    for _ in 0..2 {
        hook.borrow_mut()
            .dispatch(MirFunctionId(1), &mut args, Span::default())
            .expect("dispatch");
        let stats = dispatcher.borrow().transfers();
        assert_eq!(stats.uploads, 0);
        assert_eq!(stats.uploaded_bytes, 0);
        assert_eq!(stats.first_use_bytes, 0);
        assert_eq!(stats.device_cleared_bytes, 16);
    }
    dispatcher.borrow_mut().flush().expect("flush");
    let backing = tensor.borrow().data.clone();
    for i in 0..4 {
        assert!(backing.set(i, &Value::Float(-1.0)));
    }
    let token = tensor.borrow().device_residency().expect("resident").0;
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 4 })
        .expect("download");
    for i in 0..4 {
        assert_eq!(tensor.borrow().data.get(i), Some(Value::Float(0.0)));
    }
}

#[cfg(feature = "run")]
#[test]
fn prefix_group_mixed_writes_check_each_domain_before_launch() {
    use radix::module::driver::Config;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device/c4-group-softmax");
    let config = Config::default().with_target(radix::module::codegen::Target::MirClif);
    let writes = crate::test_support::with_check_lowered_package_mir(&config, &path, |lowered| {
        let (image, _, _) = crate::device::image::device_image_for_lowered(
            lowered,
            crate::device::DeviceImageBackend::Cpu,
            None,
        )
        .expect("softmax image");
        let function = image.kernels[0].1.function;
        image
            .group_full_writes
            .get(&function)
            .expect("group scopes")
            .clone()
    })
    .expect("softmax lowers");
    assert_eq!(writes, [1].into_iter().collect());
    let mut types = TypeTable::new();
    let mut kernel =
        super::session_dispatch_fixture_test::unit(MirFunctionId(1), "mixed_group", &mut types);
    let input = kernel.resources[0].clone();
    let mut outputs = Vec::new();
    for binding in 1..=3 {
        let mut output = kernel.resources[2].clone();
        output.binding.binding = binding;
        output.buffer.id = radix_kir_lower::device_program::BufferId(binding);
        output.buffer.name = format!("b{binding}");
        output.version.shape = None;
        outputs.push(output);
    }
    kernel.resources = std::iter::once(input).chain(outputs).collect();
    kernel.resources[0].version.shape = None;
    kernel.plan = radix_kir_lower::kernel_plan::CollectionKernelPlan::LaneGrid {
        source_resource: Some(0),
        rank: 2,
        nested_workgroup: None,
        group_outer_axes: Some(1),
        head_axes: vec![],
    };
    let engine = Arc::new(ClosureEngine::new().with_kernel("mixed_group", |_| Ok(())));
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        engine,
        NonZeroUsize::new(1).unwrap(),
    )));
    let opened = registry
        .open_partitioned(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(1 << 20),
            Some(NonZeroU32::new(1).unwrap()),
            NonZeroU32::new(1).unwrap(),
        )
        .expect("CPU opens");
    let dispatcher = SessionKernelDispatcher::new(
        DeviceSession::from_opened(opened).expect("session"),
        Vec::new(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    dispatcher
        .borrow_mut()
        .set_group_full_writes(BTreeMap::from([(MirFunctionId(1), writes)]));
    fn zero(shape: &[i64]) -> Value {
        Value::Tensor(Rc::new(RefCell::new(
            TensorValue::try_contiguous(
                vec![Value::Float(0.0); shape.iter().product::<i64>() as usize],
                shape.to_vec(),
            )
            .expect("tensor"),
        )))
    }
    let hook: ResidencyHook = dispatcher.clone();
    let mut short_lane = [zero(&[2, 4]), zero(&[2, 3]), zero(&[2]), zero(&[2])];
    let error = hook
        .borrow_mut()
        .dispatch(MirFunctionId(1), &mut short_lane, Span::default())
        .expect_err("lane output needs eight cells");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert_eq!(
        dispatcher
            .borrow()
            .runtime_stats()
            .cpu_partitions
            .as_ref()
            .unwrap()
            .work
            .stage_launches,
        0
    );
    let mut short_row = [zero(&[2, 4]), zero(&[2, 4]), zero(&[1]), zero(&[2])];
    let error = hook
        .borrow_mut()
        .dispatch(MirFunctionId(1), &mut short_row, Span::default())
        .expect_err("row output needs two cells");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert_eq!(
        dispatcher
            .borrow()
            .runtime_stats()
            .cpu_partitions
            .as_ref()
            .unwrap()
            .work
            .stage_launches,
        0
    );
    let mut valid = [zero(&[2, 4]), zero(&[2, 4]), zero(&[2]), zero(&[2])];
    hook.borrow_mut()
        .dispatch(MirFunctionId(1), &mut valid, Span::default())
        .expect("mixed domains fit");
    assert_eq!(
        dispatcher
            .borrow()
            .runtime_stats()
            .cpu_partitions
            .as_ref()
            .unwrap()
            .work
            .stage_launches,
        1
    );
}

#[test]
fn half_precision_zero_tensors_clear_on_device_and_roundtrip_typed_bytes() {
    use crate::device::element::{ElementKind, typed_upload_bytes};
    use radix_kir_lower::device_plan_compiler::LibraryOperation;
    use radix_kir_lower::device_program::{
        Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion,
        DeviceResource, KernelLaunchPlan,
    };
    use radix_kir_lower::kernel_plan::CollectionKernelPlan;
    use radix_mir::MirType;
    use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
    use radix_mir::layout::MirTensorStorageLayout;
    use radix_mir_values::dense::{DenseCell, DenseStorage};

    for (width, kind, half_pattern) in [
        (NumericWidth::F16, DenseKind::F16, 0x3800_u16),
        (NumericWidth::BF16, DenseKind::BF16, 0x3f00_u16),
    ] {
        let mut types = TypeTable::new();
        let ty = types.sized_numeric(Primitive::Float, width);
        let kernel = KernelUnit {
            function: MirFunctionId(1),
            entry: "zero_half".to_owned(),
            library_operation: LibraryOperation::Generated,
            plan: CollectionKernelPlan::Elementwise,
            resources: vec![DeviceResource {
                buffer: BufferIdentity {
                    id: BufferId(0),
                    name: "out".to_owned(),
                    role: BufferRole::Output,
                    storage: MirTensorStorageLayout::DeviceHandle,
                    lifetime: BufferLifetime::PerProgram,
                },
                version: BufferVersion {
                    version: 1,
                    element_ty: MirType::semantic(ty),
                    element_count: 4,
                    shape: Some(vec![4]),
                    reduced_projection: None,
                },
                binding: Binding {
                    group: 0,
                    binding: 0,
                },
                access: MirKernelResourceAccess::Write,
            }],
            launch: KernelLaunchPlan {
                workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
                dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
                workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
            },
        };
        let pattern_bytes = half_pattern.to_le_bytes();
        let engine = Arc::new(ClosureEngine::new().with_kernel("zero_half", move |ctx| {
            let mut written = Vec::with_capacity(8);
            for _ in 0..4 {
                written.extend_from_slice(&pattern_bytes);
            }
            ctx.write(0, 0, &written)
        }));
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(CpuRuntime::new(
            engine,
            NonZeroUsize::new(1).unwrap(),
        )));
        let opened = registry
            .open_partitioned(
                DeviceSelection::Class(DeviceClass::Cpu),
                BudgetRequest::Declared(1 << 20),
                Some(NonZeroU32::new(1).unwrap()),
                NonZeroU32::new(1).unwrap(),
            )
            .expect("CPU opens");
        let session = DeviceSession::from_opened(opened).expect("session");
        let dispatcher = SessionKernelDispatcher::new(
            session,
            b"kernel void zero_half() {}".to_vec(),
            vec![kernel],
            &types,
        )
        .expect("dispatcher");
        let zeros = radix_mir_values::tensor_value_filled(
            Value::Float(0.0),
            Some(kind),
            4,
            vec![4],
            Span::default(),
        )
        .expect("zeros");
        let Value::Tensor(tensor) = &zeros else {
            panic!("tensor")
        };
        assert!(tensor.borrow().data.is_deferred_zeros());
        assert_eq!(tensor.borrow().data.backing_bytes(), 0);
        let tensor = Rc::clone(tensor);
        let hook: ResidencyHook = dispatcher.clone();
        let mut args = [zeros];
        hook.borrow_mut()
            .dispatch(MirFunctionId(1), &mut args, Span::default())
            .expect("dispatch");
        let stats = dispatcher.borrow().transfers();
        assert_eq!(stats.uploads, 0);
        assert_eq!(stats.uploaded_bytes, 0);
        assert_eq!(stats.first_use_bytes, 0);
        assert_eq!(stats.device_cleared_bytes, 8);

        dispatcher.borrow_mut().flush().expect("flush");
        let token = tensor.borrow().device_residency().expect("resident").0;
        hook.borrow_mut()
            .make_host_current(token, ElementRange { start: 0, end: 4 })
            .expect("download");
        assert_eq!(tensor.borrow().data.kind(), Some(kind));
        assert_eq!(tensor.borrow().data.backing_bytes(), 8);
        for i in 0..4 {
            assert_eq!(tensor.borrow().data.get(i), Some(Value::Float(0.5)));
        }

        // Typed upload roundtrip over materialized 2-byte storage.
        let element = ElementKind::of(&types, ty).expect("element kind");
        let storage = match kind {
            DenseKind::F16 => DenseStorage::F16(vec![half_pattern; 4]),
            DenseKind::BF16 => DenseStorage::BF16(vec![half_pattern; 4]),
            _ => unreachable!(),
        };
        let cell = DenseCell::new(storage);
        let uploaded = typed_upload_bytes(element, &cell).expect("typed upload bytes");
        assert_eq!(uploaded, pattern_bytes.repeat(4));
    }
}
