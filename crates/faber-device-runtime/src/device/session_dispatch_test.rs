//! `SessionKernelDispatcher` against `MetalRuntime<FakeMetalDriver>` (no hardware).

use super::session_dispatch_fixture_test::{gradient_unit, receipt_unit, unit};
use super::*;
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_metal::{FakeLaunchArg, FakeMetalDriver, MetalDeviceInfo, MetalRuntime};
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::launch_geometry::geometry_for_call;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::kernel_plan::PlanEpsilon;
use radix_mir::MirType;
use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir_values::dense::DenseStorage;

#[path = "session_dispatch_empty_encoding_test.rs"]
mod empty_encoding_test;
#[path = "session_dispatch_empty_grouped_test.rs"]
mod empty_grouped_test;
#[path = "session_dispatch_empty_shared_gemv_test.rs"]
mod empty_shared_gemv_test;
#[path = "session_dispatch_lifecycle_test.rs"]
mod lifecycle_test;

const KA: MirFunctionId = MirFunctionId(1);
const KB: MirFunctionId = MirFunctionId(2);

fn fake_driver() -> FakeMetalDriver {
    FakeMetalDriver::with_devices(vec![MetalDeviceInfo {
        name: "fake metal".into(),
        registry_id: 77,
        api_total_bytes: 96_000_000,
        max_threads_per_workgroup: 768,
        workgroup_shared_memory_min_bytes: 24_576,
        workgroup_shared_memory_max_bytes: 24_576,
        collective_width: 16,
        unified_memory: false,
        macos_major: 0,
        apple_gpu_family: 0,
    }])
}

fn session() -> DeviceSession {
    session_over(fake_driver())
}

fn session_over(driver: FakeMetalDriver) -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(driver)));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(4096),
    )
    .expect("fake metal session")
}

#[test]
fn spanned_slab_origins_pack_after_the_lane_window_in_one_argument() {
    let dispatcher = dispatcher();
    {
        let mut dispatcher = dispatcher.borrow_mut();
        dispatcher.lane_ranges.insert("ka".to_owned(), 2);
        dispatcher.slab_origins.insert(
            "ka".to_owned(),
            vec![
                MirSlabOriginBinding {
                    buffer: 4,
                    position: 2,
                    offset_bytes: 8,
                },
                MirSlabOriginBinding {
                    buffer: 7,
                    position: 2,
                    offset_bytes: 24,
                },
            ],
        );
    }
    let packed = dispatcher
        .borrow()
        .span_constants("ka", Span::default())
        .expect("constants block facts")
        .expect("shared constants block");
    assert_eq!(packed.0, 2);
    assert_eq!(packed.1.len(), 40);
    assert_eq!(&packed.1[..8], &span_plan::WHOLE_LANE_RANGE);
    assert_eq!(&packed.1[8..24], &span_plan::REPLICA_SLAB_ORIGIN);
    assert_eq!(&packed.1[24..40], &span_plan::REPLICA_SLAB_ORIGIN);
}

#[test]
fn not_yet_and_impossible_have_distinct_device_issues() {
    let not_yet = not_yet(Span::default(), "valid feature pending");
    let impossible = impossible(Span::default(), "feature will never be supported");

    assert!(not_yet.issue.ends_with("_not_yet"));
    assert_eq!(not_yet.issue, E_DEVICE_UNSUPPORTED_NOT_YET);
    assert_eq!(impossible.issue, E_DEVICE_UNSUPPORTED);
    assert_ne!(not_yet.issue, impossible.issue);
}

fn dispatcher() -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = TypeTable::new();
    let kernels = vec![unit(KA, "ka", &mut types), unit(KB, "kb", &mut types)];
    SessionKernelDispatcher::new(
        session(),
        b"kernel void ka() {}\nkernel void kb() {}".to_vec(),
        kernels,
        &types,
    )
    .expect("dispatcher")
}

fn host_tensor(values: [f64; 4]) -> Value {
    let data = values.iter().map(|v| Value::Float(*v)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, vec![4]).expect("tensor"),
    )))
}

#[test]
fn streamed_tensor_materializes_once_as_a_resident_whole_upload() {
    let dispatcher = dispatcher();
    let Value::Tensor(tensor) = host_tensor([1.0, 2.0, 3.0, 4.0]) else {
        unreachable!()
    };
    let kind = ElementKind {
        scalar: crate::device::element::ScalarKind::F32,
        lanes: None,
    };
    let streamed = dispatcher
        .borrow_mut()
        .mark_streamed(&tensor, kind, "stream-entry")
        .expect("streamed marker");
    assert_eq!(tensor.borrow().device_residency(), Some((streamed, false)));
    assert!(tensor.borrow().value_at_coordinates(&[2]).is_some());
    assert_eq!(dispatcher.borrow().transfers().downloads, 0);

    let (resident, offset, span) = dispatcher
        .borrow_mut()
        .bind_tensor(&tensor, kind, Span::default())
        .expect("materialize streamed backing");
    assert_eq!((offset, span), (0, 16));
    assert_ne!(resident, streamed);
    assert_eq!(tensor.borrow().device_residency(), Some((resident, true)));
    let dispatcher = dispatcher.borrow();
    assert!(matches!(
        dispatcher.residency.get(resident.0),
        Some(Residency::Resident(state))
            if state.kind == kind && state.len == 4 && state.layout == LayoutKind::Replica
    ));
    assert_eq!(dispatcher.residency.resolve(streamed.0), resident.0);
    assert_eq!(dispatcher.transfers().uploads, 1);
    assert_eq!(dispatcher.transfers().uploaded_bytes, 16);
    assert_eq!(dispatcher.transfers().downloads, 0);
}

#[test]
fn streamed_kind_mismatch_keeps_streamed_entry() {
    let dispatcher = dispatcher();
    let Value::Tensor(tensor) = host_tensor([1.0, 2.0, 3.0, 4.0]) else {
        unreachable!()
    };
    let kind = ElementKind {
        scalar: crate::device::element::ScalarKind::F32,
        lanes: None,
    };
    let wrong_kind = ElementKind {
        scalar: crate::device::element::ScalarKind::I32,
        lanes: None,
    };
    let streamed = dispatcher
        .borrow_mut()
        .mark_streamed(&tensor, kind, "stream-entry")
        .expect("streamed marker");

    let error = dispatcher
        .borrow_mut()
        .bind_tensor(&tensor, wrong_kind, Span::default())
        .expect_err("a streamed backing cannot change its device encoding");
    // Device diagnostic identity is in `issue`; `code` is the runner-level wrapper class.
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert!(error.args.contains(&(
        "reason".to_owned(),
        "tensor_element_does_not_fit_device_type".to_owned()
    )));
    assert_eq!(tensor.borrow().device_residency(), Some((streamed, false)));
    {
        let dispatcher = dispatcher.borrow();
        assert!(matches!(
            dispatcher.residency.get(streamed.0),
            Some(Residency::Streamed(backing)) if backing.kind == kind
        ));
        assert_eq!(dispatcher.transfers().uploads, 0);
    }

    dispatcher
        .borrow_mut()
        .bind_tensor(&tensor, kind, Span::default())
        .expect("the preserved streamed backing materializes with its original kind");
    assert_eq!(dispatcher.borrow().transfers().uploads, 1);
}

#[test]
fn streamed_entry_is_swept_without_release() {
    let dispatcher = dispatcher();
    let Value::Tensor(tensor) = host_tensor([1.0, 2.0, 3.0, 4.0]) else {
        unreachable!()
    };
    let kind = ElementKind {
        scalar: crate::device::element::ScalarKind::F32,
        lanes: None,
    };
    let streamed = dispatcher
        .borrow_mut()
        .mark_streamed(&tensor, kind, "stream-entry")
        .expect("streamed marker");
    assert!(dispatcher.borrow().residency.contains_key(streamed.0));

    drop(tensor);
    dispatcher.borrow_mut().sweep();
    assert!(!dispatcher.borrow().residency.contains_key(streamed.0));
}

/// The G04 formulation: a full-capacity `[4]` tensor bound whole, an active
/// length as a count-one i32 scalar argument, and a `[4]` output. No view and
/// no partial binding is needed to carry the active length.
fn scalar_bound_unit(types: &mut TypeTable) -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    let fractus_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let scalar_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let identity = |index: u32, role: BufferRole| BufferIdentity {
        id: BufferId(index),
        name: format!("b{index}"),
        role,
        storage: MirTensorStorageLayout::DeviceHandle,
        lifetime: BufferLifetime::PerProgram,
    };
    let tensor = || BufferVersion {
        version: 1,
        element_ty: fractus_ty,
        element_count: 4,
        shape: Some(vec![4]),
        reduced_projection: None,
    };
    let binding = |index: u32| Binding {
        group: 0,
        binding: index,
    };
    KernelUnit {
        function: KA,
        entry: "ka".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![
            DeviceResource {
                buffer: identity(0, BufferRole::Input),
                version: tensor(),
                binding: binding(0),
                access: Read,
            },
            DeviceResource {
                buffer: identity(1, BufferRole::Input),
                version: BufferVersion {
                    version: 1,
                    element_ty: scalar_ty,
                    element_count: 1,
                    // A scalar parameter carries no shape fact in the
                    // production contract (`kernel_param_shape`): it is an
                    // unsized count-one slot, not a rank-0 tensor.
                    shape: None,
                    reduced_projection: None,
                },
                binding: binding(1),
                access: Read,
            },
            DeviceResource {
                buffer: identity(2, BufferRole::Output),
                version: tensor(),
                binding: binding(2),
                access: Write,
            },
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

/// The G03 direct-indexed row-write shape: a resident cache is bound once,
/// rather than re-viewed per step.
fn readwrite_cache_unit(types: &mut TypeTable) -> KernelUnit {
    use MirKernelResourceAccess::{ReadWrite, Write};
    let element_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let identity = |index: u32, name: &str, role: BufferRole| BufferIdentity {
        id: BufferId(index),
        name: name.to_owned(),
        role,
        storage: MirTensorStorageLayout::DeviceHandle,
        lifetime: BufferLifetime::PerProgram,
    };
    let version = || BufferVersion {
        version: 1,
        element_ty,
        element_count: 4,
        shape: Some(vec![4]),
        reduced_projection: None,
    };
    let binding = |index: u32| Binding {
        group: 0,
        binding: index,
    };
    KernelUnit {
        function: KA,
        entry: "ka".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![
            DeviceResource {
                buffer: identity(0, "b0", BufferRole::InOut),
                version: version(),
                binding: binding(0),
                access: ReadWrite,
            },
            DeviceResource {
                buffer: identity(1, "b1", BufferRole::Output),
                version: version(),
                binding: binding(1),
                access: Write,
            },
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

fn scalar_bound_dispatcher(
    capture: std::sync::Arc<std::sync::Mutex<Vec<Vec<FakeLaunchArg>>>>,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = TypeTable::new();
    let mut driver = fake_driver();
    driver.capture_launches(capture);
    let dispatcher = SessionKernelDispatcher::new(
        session_over(driver),
        b"kernel void ka() {}".to_vec(),
        vec![scalar_bound_unit(&mut types)],
        &types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_extents(BTreeMap::from([(
        "ka".to_owned(),
        vec![ExtentArg {
            tensor_binding: 0,
            axis: 0,
        }],
    )]));
    dispatcher
}

#[test]
fn failed_fresh_upload_releases_its_unregistered_buffer() {
    let dispatcher = dispatcher();
    let live_before = dispatcher.borrow().live_handle_count();
    let data = DenseCell::new(DenseStorage::Values(vec![Value::Int(0)]));

    let error = dispatcher
        .borrow_mut()
        .alloc_and_upload(
            4,
            &Layout::replica(),
            ElementKind::record(4),
            &data,
            Span::default(),
        )
        .expect_err("a boxed scalar cannot encode a record row");

    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(dispatcher.borrow().live_handle_count(), live_before);
}

#[test]
fn scan_prefix_growth_failure_does_not_retain_a_released_buffer() {
    let dispatcher = dispatcher();
    let mut dispatcher = dispatcher.borrow_mut();
    let old = dispatcher
        .scan_prefix_buffer("scan", 16, Span::default())
        .expect("initial prefix buffer");

    assert!(
        dispatcher
            .scan_prefix_buffer("scan", 8192, Span::default())
            .is_err()
    );
    assert!(!dispatcher.scan_prefixes.contains_key("scan"));

    let replacement = dispatcher
        .scan_prefix_buffer("scan", 8, Span::default())
        .expect("new prefix buffer after failed growth");
    assert_ne!(replacement, old);
}

#[test]
fn session_dispatch_scalar_bound_active_length_launches() {
    let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let dispatcher = scalar_bound_dispatcher(captured.clone());
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4]), Value::Int(3), host_tensor([2.0; 4])];

    let result = hook.borrow_mut().dispatch(KA, &mut args, Span::default());
    dispatcher.borrow_mut().flush().expect("flush");

    assert!(result.is_ok(), "scalar-bound launch: {result:?}");
    assert_eq!(dispatcher.borrow().runtime_stats().command_submit_count, 1);
    // Both tensors upload exactly once; the active length binds as inline
    // bytes (`scalar_slot`), never as an upload.
    assert_eq!(dispatcher.borrow().transfers().uploads, 2);
    let launches = captured.lock().expect("captured launches");
    assert_eq!(launches.len(), 1);
    assert_eq!(
        launches[0],
        [
            FakeLaunchArg::Buffer,
            FakeLaunchArg::Bytes(3_i32.to_le_bytes().to_vec()),
            FakeLaunchArg::Buffer,
            FakeLaunchArg::Bytes(4_u32.to_le_bytes().to_vec()),
        ],
        "the scalar and active extent occupy their positional launch bindings"
    );
}

#[test]
fn packed_scalar_resource_dispatch_selects_native_carrier() {
    for (width, value, expected) in [
        (NumericWidth::UnsignedBits(6), Value::UInt(45), vec![45]),
        (NumericWidth::SignedBits(6), Value::Int(-7), vec![0xf9]),
        (
            NumericWidth::UnsignedBits(19),
            Value::UInt(0x12345),
            0x12345_u32.to_le_bytes().to_vec(),
        ),
    ] {
        let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut driver = fake_driver();
        driver.capture_launches(captured.clone());
        let mut types = TypeTable::new();
        let mut kernel = scalar_bound_unit(&mut types);
        kernel.resources[1].version.element_ty =
            MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let dispatcher = SessionKernelDispatcher::new(
            session_over(driver),
            b"kernel void ka() {}".to_vec(),
            vec![kernel],
            &types,
        )
        .expect("dispatcher");
        let hook: ResidencyHook = dispatcher.clone();
        let mut args = [host_tensor([1.0; 4]), value, host_tensor([2.0; 4])];
        hook.borrow_mut()
            .dispatch(KA, &mut args, Span::default())
            .expect("packed scalar dispatch");
        dispatcher.borrow_mut().flush().expect("flush");
        assert_eq!(dispatcher.borrow().transfers().uploads, 2);
        let launches = captured.lock().expect("captured launches");
        assert_eq!(
            launches.as_slice(),
            &[vec![
                FakeLaunchArg::Buffer,
                FakeLaunchArg::Bytes(expected),
                FakeLaunchArg::Buffer,
            ]],
            "the resource metadata selects the scalar slot width and payload"
        );
    }
}

#[test]
fn settled_launches_stop_naming_their_call() {
    let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let dispatcher = scalar_bound_dispatcher(captured.clone());
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4]), Value::Int(3), host_tensor([2.0; 4])];

    hook.borrow_mut().set_call_ordinal(Some(7));
    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("scalar-bound launch");

    // The launch is still pending, so a fault it is attributed to still names its call.
    let launch = dispatcher
        .borrow()
        .call_by_launch
        .keys()
        .next()
        .copied()
        .expect("the tagged launch is recorded");
    let pending = HostError::device_kernel_fault("pending", vec![launch]);
    let named = session_error(
        Span::default(),
        &pending,
        &dispatcher.borrow().call_by_launch,
    );
    assert_eq!(named.arg("call"), Some("7"));

    hook.borrow_mut().flush().expect("flush");

    // A successful sync settled every queued launch: the mapping is retired, so a
    // long-running session does not retain one entry per launch it ever made.
    assert!(dispatcher.borrow().call_by_launch.is_empty());
    let settled = session_error(
        Span::default(),
        &pending,
        &dispatcher.borrow().call_by_launch,
    );
    assert_eq!(settled.arg("call"), None);

    // The mid-step sync retires the same way.
    let mut args = [host_tensor([1.0; 4]), Value::Int(3), host_tensor([2.0; 4])];
    hook.borrow_mut().set_call_ordinal(Some(8));
    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("second scalar-bound launch");
    assert_eq!(dispatcher.borrow().call_by_launch.len(), 1);
    dispatcher.borrow_mut().sync_and_defer_faults();
    assert!(dispatcher.borrow().call_by_launch.is_empty());
}

#[test]
fn session_dispatch_scalar_bound_readwrite_cache_binding_launches() {
    let mut types = TypeTable::new();
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ka() {}".to_vec(),
        vec![readwrite_cache_unit(&mut types)],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4]), host_tensor([0.0; 4])];

    let result = hook.borrow_mut().dispatch(KA, &mut args, Span::default());
    dispatcher.borrow_mut().flush().expect("flush");

    assert!(result.is_ok(), "read-write cache binding: {result:?}");
    assert_eq!(dispatcher.borrow().runtime_stats().command_submit_count, 1);
}

#[test]
fn session_dispatch_chains_kernels_with_resident_intermediate() {
    let dispatcher = dispatcher();
    let hook: ResidencyHook = dispatcher.clone();
    let (x, y, z) = (
        host_tensor([1.0; 4]),
        host_tensor([2.0; 4]),
        host_tensor([3.0; 4]),
    );

    let mut a_args = [x.clone(), y.clone()];
    let t = hook
        .borrow_mut()
        .dispatch(KA, &mut a_args, Span::default())
        .expect("kernel A")
        .expect("kernel A output");
    // A's output is device-resident and host-stale; its inputs were uploaded once.
    assert_eq!(dispatcher.borrow().transfers().uploads, 2);
    assert_eq!(dispatcher.borrow().transfers().downloads, 0);
    // module + x + y + t
    assert_eq!(dispatcher.borrow().live_handle_count(), 4);

    let mut b_args = [t.clone(), z.clone()];
    let out = hook
        .borrow_mut()
        .dispatch(KB, &mut b_args, Span::default())
        .expect("kernel B")
        .expect("kernel B output");
    // B added exactly one upload (z); the intermediate was neither uploaded nor
    // downloaded, and is still live between the calls.
    let stats = dispatcher.borrow().transfers();
    assert_eq!((stats.uploads, stats.downloads), (3, 0));
    // module + x + y + t + z + out
    assert_eq!(dispatcher.borrow().live_handle_count(), 6);

    // A host read of one element downloads only that range.
    let Value::Tensor(out) = out else {
        panic!("tensor output")
    };
    assert!(out.borrow().value_at_coordinates(&[2]).is_some());
    let stats = dispatcher.borrow().transfers();
    assert_eq!((stats.downloads, stats.downloaded_elements), (1, 1));
    assert_eq!(dispatcher.borrow().live_handle_count(), 6);
}

/// A buffer is released when the program drops the last reference to its tensor, at the next
/// dispatch: the session's live handles follow the live tensors, not every tensor ever made.
#[test]
fn a_dropped_tensors_buffer_is_released_at_the_next_dispatch() {
    let dispatcher = dispatcher();
    let hook: ResidencyHook = dispatcher.clone();
    let (x, y) = (host_tensor([1.0; 4]), host_tensor([2.0; 4]));

    let mut first = [x.clone(), y.clone()];
    let produced = hook
        .borrow_mut()
        .dispatch(KA, &mut first, Span::default())
        .expect("kernel A")
        .expect("kernel A output");
    // module + x + y + produced
    assert_eq!(dispatcher.borrow().live_handle_count(), 4);

    // Held: the next dispatch keeps it.
    let mut second = [x.clone(), y.clone()];
    let held = hook
        .borrow_mut()
        .dispatch(KA, &mut second, Span::default())
        .expect("kernel A again")
        .expect("kernel A output");
    assert_eq!(dispatcher.borrow().live_handle_count(), 5);

    // Dropped: the buffer goes at the next dispatch, and the new output takes its place.
    drop(produced);
    drop(held);
    let mut third = [x.clone(), y.clone()];
    hook.borrow_mut()
        .dispatch(KA, &mut third, Span::default())
        .expect("kernel A a third time")
        .expect("kernel A output");
    assert_eq!(
        dispatcher.borrow().live_handle_count(),
        4,
        "module + x + y + the newest output; both dropped outputs were released"
    );
}

/// Releasing what died never touches what lives: tensors the program still holds keep their
/// device copies across many dispatches that create and drop other tensors, so none re-uploads.
#[test]
fn live_tensors_keep_their_buffers_while_others_come_and_go() {
    let dispatcher = dispatcher();
    let hook: ResidencyHook = dispatcher.clone();
    let y = host_tensor([2.0; 4]);
    let held: Vec<Value> = (0..50).map(|i| host_tensor([f64::from(i); 4])).collect();

    for pass in 0..3 {
        for x in &held {
            let mut args = [x.clone(), y.clone()];
            // The output is dropped at the end of the statement.
            hook.borrow_mut()
                .dispatch(KA, &mut args, Span::default())
                .expect("kernel A")
                .expect("kernel A output");
        }
        assert_eq!(
            dispatcher.borrow().transfers().uploads,
            51,
            "pass {pass}: the fifty inputs and the shared operand upload once, ever"
        );
    }
    // module + y + fifty inputs + the last output, which only the next dispatch would release.
    assert_eq!(dispatcher.borrow().live_handle_count(), 53);
}

#[test]
fn receipt_counts_transfer_bytes_and_host_encode_time() {
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    let dispatcher =
        SessionKernelDispatcher::new(session(), b"kernel void ka() {}".to_vec(), kernels, &types)
            .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    // One fresh f32[4] argument: 16 host bytes, uploaded once.
    let mut args = [host_tensor([1.0; 4])];
    let out = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("kernel A")
        .expect("scalar result");
    // The scalar result comes back through the delivery-point read.
    assert!(matches!(out, Value::Float(value) if value == 0.0));

    let receipt = dispatcher.borrow().receipt();
    assert_eq!(receipt.transfers.uploads, 1);
    assert_eq!(receipt.transfers.uploaded_bytes, 16);
    assert!(receipt.host_encode_ns > 0, "host encode time is counted");
    assert!(receipt.launch_plan_ns > 0, "pure planning is timed");
    assert!(receipt.launch_submit_ns > 0, "session submission is timed");
    assert!(receipt.launch_plan_ns + receipt.launch_submit_ns <= receipt.host_encode_ns);
    assert!(receipt.transfer_timing.write_api_ns > 0);
    assert!(receipt.transfer_timing.read_api_ns > 0);
    assert_eq!(
        receipt.host_blocked_ns, 0,
        "a launch that never waits reports no blocked time"
    );
    assert_eq!(
        receipt.launch_log,
        [("ka".to_owned(), KernelLaunchRole::Forward)]
    );
    assert!(
        receipt.runtime.command_submit_count >= 1,
        "the delivery-point read commits the launch"
    );
}

/// Every launch the runtime counts is a KIR stage launch or an old-path launch, and each
/// old-path row names the entry, the device and a reason: the form KIR declined, else the
/// kind of kernel the device sends to its own body.
#[test]
fn old_path_launches_account_for_every_runtime_launch_with_a_reason() {
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    let dispatcher =
        SessionKernelDispatcher::new(session(), b"kernel void ka() {}".to_vec(), kernels, &types)
            .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    for _ in 0..3 {
        let mut args = [host_tensor([1.0; 4])];
        hook.borrow_mut()
            .dispatch(KA, &mut args, Span::default())
            .expect("kernel A");
    }
    let receipt = dispatcher.borrow().receipt();
    assert_eq!(receipt.kir_stage_launches, 0);
    assert!(receipt.kir_launches.is_empty());
    let [(entry, target, reason, calls, launches, class)] = receipt.old_path.as_slice() else {
        panic!("one old-path row: {:?}", receipt.old_path);
    };
    assert_eq!((entry.as_str(), *calls, *launches), ("ka", 3, 3));
    assert_eq!(target, "metal");
    assert!(reason.contains("no KIR recipe took this"), "{reason}");
    assert_eq!(*class, None);
    let counted: u64 = receipt.old_path.iter().map(|row| row.4).sum();
    assert_eq!(
        receipt.runtime.launch_count,
        receipt.kir_stage_launches + counted
    );
}

/// A kernel KIR declined by form reports that form as its old-path reason.
#[test]
fn old_path_reason_is_the_form_kir_declined() {
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    let dispatcher =
        SessionKernelDispatcher::new(session(), b"kernel void ka() {}".to_vec(), kernels, &types)
            .expect("dispatcher");
    dispatcher.borrow_mut().kir_not_yet.push((
        "ka".to_owned(),
        "a fused input".to_owned(),
        DeviceRefusalClass::NotYet,
    ));
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4])];
    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("kernel A");
    let receipt = dispatcher.borrow().receipt();
    assert_eq!(receipt.old_path.len(), 1, "{:?}", receipt.old_path);
    assert_eq!(receipt.old_path[0].2, "a fused input");
    assert_eq!(receipt.old_path[0].5, Some(DeviceRefusalClass::NotYet));
    let mapped = crate::receipt::old_path(&receipt);
    assert_eq!(mapped[0].class, Some(DeviceRefusalClass::NotYet));
    assert_eq!(
        receipt.kir_not_yet,
        [(
            "ka".to_owned(),
            "a fused input".to_owned(),
            DeviceRefusalClass::NotYet
        )]
    );
}

/// KIR-only installation keeps lane failure classes and the not-yet receipt, without a launch.
#[test]
fn lane_failure_classes_preserve_kir_only_errors_and_stats() {
    use radix_kir_lower::RefusalClass;
    for (class, expected, issue, status) in [
        (
            RefusalClass::Impossible,
            DeviceRefusalClass::Impossible,
            E_DEVICE_UNSUPPORTED,
            65,
        ),
        (
            RefusalClass::NotYet,
            DeviceRefusalClass::NotYet,
            E_DEVICE_UNSUPPORTED_NOT_YET,
            65,
        ),
        (
            RefusalClass::Internal,
            DeviceRefusalClass::Internal,
            E_DEVICE_INTERNAL,
            70,
        ),
    ] {
        let mut types = TypeTable::new();
        let kernels = vec![receipt_unit(KA, "ka", &mut types)];
        let dispatcher = SessionKernelDispatcher::new(
            session(),
            b"kernel void ka() {}".to_vec(),
            kernels,
            &types,
        )
        .expect("dispatcher");
        let not_yet = vec![(
            "ka".to_owned(),
            "a lane failure".to_owned(),
            super::super::kir_target::device_refusal_class(class),
        )];
        dispatcher
            .borrow_mut()
            .set_kir_units(super::super::KirRowUnits {
                not_yet: not_yet.clone(),
                refusal_classes: BTreeMap::from([(KA, class)]),
                ..Default::default()
            });
        let mut args = [host_tensor([1.0; 4])];
        let error = dispatcher
            .borrow_mut()
            .dispatch(KA, &mut args, Span::default())
            .expect_err("KIR-only installation refuses the existing body");
        assert_eq!(error.issue, issue);
        assert_eq!(error.exit_status(), status);
        let receipt = dispatcher.borrow().receipt();
        assert_eq!(receipt.kir_not_yet, not_yet);
        assert_eq!(receipt.kir_not_yet[0].2, expected);
        assert_eq!(crate::receipt::kir_not_yet(&receipt)[0].class, expected);
        assert_eq!(receipt.kir_stage_launches, 0);
        assert!(receipt.old_path.is_empty());
        assert_eq!(receipt.runtime.launch_count, 0);
    }
}

/// A KIR-only image has no old body, so the retained internal class controls its error.
#[test]
fn kir_only_lane_failure_reports_internal_instead_of_unavailable() {
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    let mut units = super::super::KirRowUnits {
        not_yet: vec![(
            "ka".to_owned(),
            "a lane invariant failure".to_owned(),
            DeviceRefusalClass::Internal,
        )],
        refusal_classes: BTreeMap::from([(KA, radix_kir_lower::RefusalClass::Internal)]),
        ..Default::default()
    };
    super::super::refuse_unlaunched_kir_owned(
        &mut units,
        &kernels,
        &BTreeSet::from(["ka".to_owned()]),
    );
    let dispatcher =
        SessionKernelDispatcher::new(session(), b"kernel void ka() {}".to_vec(), kernels, &types)
            .expect("dispatcher");
    dispatcher.borrow_mut().set_kir_units(units);
    let mut args = [host_tensor([1.0; 4])];
    let error = dispatcher
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("a KIR-only kernel cannot dispatch its old body");
    assert_eq!(error.issue, E_DEVICE_INTERNAL);
    for arg in ["refusal_class", "exit_class"] {
        assert!(
            error
                .args
                .contains(&(arg.to_owned(), "internal".to_owned()))
        );
    }
    assert_eq!(dispatcher.borrow().receipt().runtime.launch_count, 0);
}

/// A fresh zero tensor (`tf32[4] {}`) is still deferred zeros on the host, so
/// its first device use is a buffer the device clears itself: no bytes are
/// sent, so it counts as cleared bytes, never as an upload.
#[test]
fn receipt_counts_a_device_cleared_zero_tensor_apart_from_uploads() {
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    let dispatcher =
        SessionKernelDispatcher::new(session(), b"kernel void ka() {}".to_vec(), kernels, &types)
            .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let zeros = radix_mir_values::tensor_value_filled(
        Value::Float(0.0),
        Some(radix_mir_values::dense::DenseKind::F32),
        4,
        vec![4],
        Span::default(),
    )
    .expect("zero tensor");
    let Value::Tensor(tensor) = &zeros else {
        panic!("tensor value")
    };
    assert!(
        tensor.borrow().data.is_deferred_zeros(),
        "a zero fill is deferred"
    );
    let mut args = [zeros];
    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("kernel A")
        .expect("scalar result");

    let transfers = dispatcher.borrow().receipt().transfers;
    assert_eq!(transfers.uploads, 0, "nothing crossed to the device");
    assert_eq!(transfers.uploaded_bytes, 0);
    assert_eq!(
        transfers.device_cleared_bytes, 16,
        "one f32[4] buffer cleared on the device"
    );
}

#[test]
fn receipt_uses_the_fake_driver_reported_wait_for_blocked_time() {
    let wait = std::time::Duration::from_millis(2);
    let mut driver = fake_driver();
    driver.set_launch_wait(wait);
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    let dispatcher = SessionKernelDispatcher::new(
        session_over(driver),
        b"kernel void ka() {}".to_vec(),
        kernels,
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4])];
    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("kernel A");

    let receipt = dispatcher.borrow().receipt();
    assert_eq!(
        receipt.host_blocked_ns,
        u64::try_from(wait.as_nanos()).expect("wait fits in nanoseconds"),
        "receipt blocked time comes from the fake driver's reported wait"
    );
}

#[test]
fn receipt_reports_a_wait_inside_the_launch_as_blocked_time_not_encode_time() {
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    let dispatcher =
        SessionKernelDispatcher::new(session(), b"kernel void ka() {}".to_vec(), kernels, &types)
            .expect("dispatcher");
    // Supply a deterministic timing sample: a 100 ns encode window with a
    // reported 40 ns wait inside it. No wall-clock sleep or host scheduling
    // assumption is involved in the receipt accounting assertion.
    dispatcher.borrow_mut().encode_timing_override = Some((100, 40));
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4])];
    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("kernel A");

    let receipt = dispatcher.borrow().receipt();
    assert_eq!(receipt.host_blocked_ns, 40);
    assert_eq!(receipt.host_encode_ns, 60);
}

#[test]
fn session_dispatch_reuploads_after_a_host_write() {
    let dispatcher = dispatcher();
    let hook: ResidencyHook = dispatcher.clone();
    let (x, y) = (host_tensor([1.0; 4]), host_tensor([2.0; 4]));
    let mut first = [x.clone(), y.clone()];
    hook.borrow_mut()
        .dispatch(KA, &mut first, Span::default())
        .expect("kernel A");
    assert_eq!(dispatcher.borrow().transfers().uploads, 2);

    let Value::Tensor(tensor) = &x else {
        panic!("tensor")
    };
    assert!(tensor.borrow().set_value_at(0, Value::Float(9.0)).is_some());

    let mut second = [x.clone(), y.clone()];
    hook.borrow_mut()
        .dispatch(KA, &mut second, Span::default())
        .expect("kernel A again");
    // Only the host-written tensor re-uploads; the untouched one stays resident.
    assert_eq!(dispatcher.borrow().transfers().uploads, 3);
}

#[test]
fn session_dispatch_returns_gradient_tuple_for_multiple_fresh_outputs() {
    let mut types = TypeTable::new();
    let kernels = vec![gradient_unit(KA, "ga", &mut types)];
    let dispatcher =
        SessionKernelDispatcher::new(session(), b"kernel void ga() {}".to_vec(), kernels, &types)
            .expect("dispatcher");
    dispatcher.borrow_mut().set_return_shapes(BTreeMap::from([(
        KA,
        FunctionReturnShape::Tuple { arity: 2 },
    )]));
    let hook: ResidencyHook = dispatcher.clone();
    // One argument, for the read slot; both Write resources are fresh outputs.
    let mut args = [host_tensor([1.0; 4])];
    let out = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("gradient tuple")
        .expect("gradient tuple output");
    let Value::Tuple(elements) = out else {
        panic!("a multi fresh-output kernel returns a tuple")
    };
    assert_eq!(elements.len(), 2);
    let Value::Tensor(slot) = &elements[0] else {
        panic!("gradient slot 0 is a tensor")
    };
    assert_eq!(slot.borrow().shape, vec![4]);
    // A rank-0 gradient slot comes back as the scalar, not a rank-0 tensor.
    assert!(
        matches!(elements[1], Value::Float(value) if value == 0.0),
        "gradient slot 1 is the scalar zero fill"
    );
}

#[test]
fn session_dispatch_preserves_single_element_tuple_and_plain_result_shapes() {
    let mut types = TypeTable::new();
    let kernel = unit(KA, "one", &mut types);
    let single_dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void one() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    single_dispatcher
        .borrow_mut()
        .set_return_shapes(BTreeMap::from([(
            KA,
            FunctionReturnShape::Tuple { arity: 1 },
        )]));
    let hook: ResidencyHook = single_dispatcher.clone();
    let mut args = [host_tensor([1.0; 4]), host_tensor([2.0; 4])];
    let result = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("one-element tuple");
    let Value::Tuple(elements) = result.expect("tuple value") else {
        panic!("declared one-element tuple must stay a tuple")
    };
    assert_eq!(elements.len(), 1);
    assert_eq!(shape_of(&elements[0]), vec![4]);

    let plain = dispatcher();
    let hook: ResidencyHook = plain.clone();
    let mut args = [host_tensor([1.0; 4]), host_tensor([2.0; 4])];
    let result = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("plain tensor");
    assert_eq!(shape_of(&result.expect("tensor value")), vec![4]);
}

#[test]
fn session_dispatch_refuses_multiple_outputs_for_a_non_tuple_return() {
    let mut types = TypeTable::new();
    let kernel = gradient_unit(KA, "not_a_tuple", &mut types);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void not_a_tuple() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    dispatcher
        .borrow_mut()
        .set_return_shapes(BTreeMap::from([(KA, FunctionReturnShape::Value)]));
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4])];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("non-tuple return must not accept multiple fresh outputs");
    assert_eq!(error.issue, E_INVALID_ARGS);
}

#[test]
fn session_dispatch_returns_declared_empty_tuple_without_fresh_outputs() {
    let mut types = TypeTable::new();
    let kernel = unit(KA, "empty", &mut types);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void empty() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_return_shapes(BTreeMap::from([(
        KA,
        FunctionReturnShape::Tuple { arity: 0 },
    )]));
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [
        host_tensor([1.0; 4]),
        host_tensor([2.0; 4]),
        host_tensor([3.0; 4]),
    ];
    let result = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("empty tuple");
    assert!(matches!(result, Some(Value::Tuple(elements)) if elements.is_empty()));
}

#[test]
fn session_dispatch_keeps_scalar_results_unwrapped() {
    let mut types = TypeTable::new();
    let kernel = receipt_unit(KA, "scalar", &mut types);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void scalar() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4])];
    let result = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("scalar");
    assert!(matches!(result, Some(Value::Float(_))));
}

#[test]
fn session_dispatch_unknown_function_fails_closed_without_launching() {
    let dispatcher = dispatcher();
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4]), host_tensor([2.0; 4])];
    let error = hook
        .borrow_mut()
        .dispatch(MirFunctionId(9), &mut args, Span::default())
        .expect_err("unknown function must fail closed");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(dispatcher.borrow().transfers().uploads, 0);
}

#[test]
fn session_dispatch_missing_read_argument_fails_closed() {
    let dispatcher = dispatcher();
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4])];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("a read resource without an argument must fail closed");
    assert_eq!(error.issue, E_INVALID_ARGS);
}

#[test]
fn session_dispatch_matmul_runtime_shape_check_names_both_shapes() {
    assert_eq!(
        check_matmul_runtime_shapes(&[3, 5], &[5, 7], &[3, 7]),
        Ok(())
    );
    let inner = check_matmul_runtime_shapes(&[3, 5], &[4, 7], &[3, 7]).unwrap_err();
    assert!(inner.contains("inner dimension mismatch"), "{inner}");
    assert!(
        inner.contains("[3, 5]") && inner.contains("[4, 7]"),
        "{inner}"
    );
    let output = check_matmul_runtime_shapes(&[3, 5], &[5, 7], &[7, 3]).unwrap_err();
    assert!(output.contains("output shape mismatch"), "{output}");
    assert!(
        output.contains("[7, 3]") && output.contains("[3, 7]"),
        "{output}"
    );
    let rank = check_matmul_runtime_shapes(&[3, 5], &[5, 7, 2], &[3, 7]).unwrap_err();
    assert!(rank.contains("rank"), "{rank}");
}

#[test]
fn session_dispatch_matmul_runtime_shape_check_admits_a_rank_1_right_operand() {
    // The contract admits a rank-2 left and a rank-1 right (matrix x vector);
    // the result is `[m]`, the cpu runner's shape for the same product.
    assert_eq!(check_matmul_runtime_shapes(&[3, 5], &[5], &[3]), Ok(()));
    let inner = check_matmul_runtime_shapes(&[3, 5], &[4], &[3]).unwrap_err();
    assert!(inner.contains("inner dimension mismatch"), "{inner}");
    let output = check_matmul_runtime_shapes(&[3, 5], &[5], &[3, 1]).unwrap_err();
    assert!(output.contains("output shape mismatch"), "{output}");
    assert!(
        output.contains("[3, 1]") && output.contains("[3]"),
        "{output}"
    );
}

/// A run-time-extent gather unit named `entry`: the table, the ids vector and
/// the row-gather result (the bound resource order).
fn runtime_gather_unit(function: MirFunctionId, entry: &str, types: &mut TypeTable) -> KernelUnit {
    use radix_kir_lower::kernel_plan::{GatherPlan, PlanDim};
    let mut unit = unit(function, entry, types);
    unit.plan = CollectionKernelPlan::Gather(GatherPlan {
        outer: 1,
        axis: 0,
        table_rows: PlanDim::Runtime,
        table_cols: PlanDim::Runtime,
        id_count: PlanDim::Runtime,
    });
    unit
}

#[test]
fn attention_runtime_shapes_are_checked_before_the_launch() {
    use crate::device::kir_target::AttentionShapes;
    let check = AttentionShapes {
        q: 0,
        k: 1,
        v: 2,
        cursor: Some(3),
        out: 4,
        kv_heads: 2,
        q_per_kv: 3,
        head_dim: 8,
    };
    let shapes: [&[u64]; 5] = [&[2, 3, 5, 8], &[2, 16, 8], &[2, 16, 8], &[4], &[5, 48]];
    let law = |shapes: &[&[u64]]| {
        check_attention_runtime_shapes(&check, |binding| shapes.get(binding as usize).copied())
    };
    assert_eq!(law(&shapes), Ok(()));
    // Values must be shaped as the keys.
    let mut bad = shapes;
    bad[2] = &[2, 8, 8];
    let values = law(&bad).unwrap_err();
    assert!(
        values.contains("[2, 8, 8]") && values.contains("[2, 16, 8]"),
        "{values}"
    );
    // The cursor holds four words.
    bad = shapes;
    bad[3] = &[3];
    assert!(law(&bad).unwrap_err().contains("cursor"));
    // The output holds rows * heads * head_dim elements.
    bad = shapes;
    bad[4] = &[5, 40];
    assert!(law(&bad).unwrap_err().contains("output"));
    // Queries must match the plan's heads and width.
    bad = shapes;
    bad[0] = &[2, 3, 5, 4];
    assert!(law(&bad).unwrap_err().contains("queries"));
}

#[test]
fn gather_runtime_shapes_are_checked_before_the_launch() {
    // Table [V, D], ids [T], output [T, D].
    assert_eq!(check_gather_runtime_shapes(&[7, 4], &[1], &[1, 4]), Ok(()));
    // The ids count disagrees with the output row count: both shapes are
    // named, never a silent reshape.
    let rows = check_gather_runtime_shapes(&[7, 4], &[3], &[1, 4]).unwrap_err();
    assert!(
        rows.contains("[7, 4]") && rows.contains("[3]") && rows.contains("[1, 4]"),
        "{rows}"
    );
    // The output width disagrees with the table width.
    let width = check_gather_runtime_shapes(&[7, 4], &[1], &[1, 3]).unwrap_err();
    assert!(
        width.contains("[7, 4]") && width.contains("[1]") && width.contains("[1, 3]"),
        "{width}"
    );
    // A rank-2 ids vector is refused.
    let rank = check_gather_runtime_shapes(&[7, 4], &[1, 1], &[1, 4]).unwrap_err();
    assert!(rank.contains("[1, 1]"), "{rank}");

    // The dispatcher reports the disagreement as E_INVALID_ARGS before any
    // launch.
    let mut types = TypeTable::new();
    let mut kernel = runtime_gather_unit(KA, "ga", &mut types);
    kernel.resources[0].version.shape = Some(vec![7, 4]);
    kernel.resources[1].version.shape = Some(vec![1]);
    kernel.resources[2].version.shape = Some(vec![1, 3]);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ga() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zero_matrix(7, 4), zero_vector(1)];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("output width disagrees with the table width");
    assert_eq!(error.issue, E_INVALID_ARGS);

    // A return-form gather at run-time extents derives its fresh output from
    // the ids count and the table width.
    let mut types = TypeTable::new();
    let mut kernel = runtime_gather_unit(KA, "ga", &mut types);
    kernel.resources[0].version.shape = Some(vec![7, 4]);
    kernel.resources[1].version.shape = Some(vec![3]);
    kernel.resources[2].version.shape = None;
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ga() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zero_matrix(7, 4), zero_vector(3)];
    let out = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("fresh gather output")
        .expect("fresh gather output");
    let Value::Tensor(out) = out else {
        panic!("gather output is a tensor")
    };
    assert_eq!(out.borrow().shape, vec![3, 4]);
}

#[test]
fn elementwise_runtime_shapes_must_agree_before_the_launch() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
    let mut types = TypeTable::new();
    let mut kernel = unit(KA, "ea", &mut types);
    for resource in &mut kernel.resources {
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
        resource.version.shape = None;
    }
    // The two reads and the result agree.
    let shapes = [vec![3], vec![3], vec![3]];
    assert_eq!(
        check_elementwise_runtime_shapes(&kernel.resources, &shapes),
        Ok(())
    );
    // One read is not the result's shape: both are named.
    let shapes = [vec![3], vec![4], vec![3]];
    let mismatch = check_elementwise_runtime_shapes(&kernel.resources, &shapes).unwrap_err();
    assert!(
        mismatch.contains("[4]") && mismatch.contains("[3]"),
        "{mismatch}"
    );

    // The dispatcher reports the disagreement as E_INVALID_ARGS before any
    // launch.
    kernel.resources[0].version.shape = Some(vec![3]);
    kernel.resources[1].version.shape = Some(vec![4]);
    kernel.resources[2].version.shape = Some(vec![3]);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ea() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zero_matrix(1, 3), zero_matrix(1, 4)];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("a run-time operand that is not same-shape is refused");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert_eq!(dispatcher.borrow().launch_log(), [], "nothing launched");
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
}

#[test]
fn empty_elementwise_dispatch_does_not_submit_a_gpu_launch() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
    let mut types = TypeTable::new();
    let mut kernel = unit(KA, "ea", &mut types);
    for resource in &mut kernel.resources {
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
        resource.version.shape = Some(vec![0]);
    }
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ea() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zero_vector(0), zero_vector(0)];
    let output = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("empty dispatch")
        .expect("output");
    let Value::Tensor(output) = output else {
        panic!("tensor output")
    };
    assert_eq!(output.borrow().shape, vec![0]);
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
    assert!(dispatcher.borrow().launch_log().is_empty());
    let mut mismatched = [zero_vector(0), zero_vector(2)];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut mismatched, Span::default())
        .expect_err("empty output does not bypass operand shape validation");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
}

#[test]
fn empty_dispatch_keeps_written_argument_host_current() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
    let mut types = TypeTable::new();
    let mut kernel = readwrite_cache_unit(&mut types);
    for resource in &mut kernel.resources {
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
        resource.version.shape = Some(vec![0]);
    }
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ka() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let original = TensorValue::try_contiguous(vec![Value::Float(7.0)], vec![1]).unwrap();
    let empty_view = original.view(vec![0], vec![1], 0).unwrap();
    let mut args = [Value::Tensor(Rc::new(RefCell::new(empty_view)))];
    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("empty dispatch");
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
    assert!(original.value_at_coordinates(&[0]).is_some());
    assert_eq!(
        dispatcher.borrow().transfers().downloads,
        0,
        "empty call must not mark the host copy stale"
    );
}

#[test]
fn session_dispatch_runtime_bias_mismatch_fails_before_launch() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut types = TypeTable::new();
    let mut kernel = unit(KA, "bias", &mut types);
    for resource in &mut kernel.resources {
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    }
    kernel.resources[0].version.shape = Some(vec![2, 3]);
    kernel.resources[1].version.shape = Some(vec![3]);
    kernel.resources[2].version.shape = Some(vec![2, 3]);
    assert_eq!(
        check_elementwise_runtime_shapes(&kernel.resources, &[vec![2, 3], vec![3], vec![2, 3]],),
        Ok(()),
        "a bias matching the receiver's trailing extent is admitted"
    );

    // The call's bias width differs from the receiver's trailing extent.
    kernel.resources[1].version.shape = Some(vec![4]);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void bias() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zero_matrix(2, 3), zero_vector(4)];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("a mismatched runtime bias must be rejected before launch");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert_eq!(dispatcher.borrow().launch_log(), [], "nothing launched");
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
}

/// The pinned numeric gather fixture (the same numbers the Metal emission
/// probes in `faber-emit-metal` execute): a `[4, 3]` table of distinct rows
/// and the ids `[3, 0, 2, 0]` (repeated and out of order).
const PINNED_GATHER_TABLE: [[f32; 3]; 4] = [
    [1.0, 2.0, 3.0],
    [10.0, 20.0, 30.0],
    [100.0, 200.0, 300.0],
    [1000.0, 2000.0, 3000.0],
];
const PINNED_GATHER_IDS: [usize; 4] = [3, 0, 2, 0];

/// A `[rows, cols]` tensor value over row-major data.
fn matrix(rows: usize, cols: usize, data: Vec<f32>) -> Value {
    let data = data
        .into_iter()
        .map(|value| Value::Float(f64::from(value)))
        .collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, vec![rows as i64, cols as i64]).expect("matrix"),
    )))
}

/// A rank-1 tensor value.
fn vector(data: Vec<f32>) -> Value {
    let len = data.len();
    let data = data
        .into_iter()
        .map(|value| Value::Float(f64::from(value)))
        .collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, vec![len as i64]).expect("vector"),
    )))
}

/// The run-time gather's host lane, numerically. The launch the host derives
/// from the call-site shapes is one thread per output element (`T·D`), the
/// fresh output is `[T, D]`, and the CPU row copy over that shape is the
/// pinned oracle — the numbers the device output carries. The Metal body's
/// run-time arm suppresses its early-return guard because this coverage
/// bound holds, so the same coverage is what `faber-emit-metal`'s
/// launch-bound execution probe launches (`T·D` threads).
#[test]
fn gather_runtime_launch_binds_the_pinned_oracle_rows() {
    let shapes = vec![vec![4, 3], vec![4], vec![4, 3]];
    let mut types = TypeTable::new();
    let mut kernel = runtime_gather_unit(KA, "ga", &mut types);
    kernel.resources[0].version.shape = Some(vec![4, 3]);
    kernel.resources[1].version.shape = Some(vec![4]);
    kernel.resources[2].version.shape = None;
    let geometry = geometry_for_call(&kernel, &shapes).expect("the gather launch derives");
    assert_eq!(
        geometry.grid,
        [12, 1, 1],
        "a gather launches one thread per output element (T·D)"
    );

    // The CPU row copy over the same pinned data: the oracle the device
    // output must reproduce, element for element.
    let mut cpu = Vec::new();
    for id in PINNED_GATHER_IDS {
        cpu.extend_from_slice(&PINNED_GATHER_TABLE[id]);
    }
    assert_eq!(
        cpu.len(),
        geometry.grid[0] as usize,
        "the launch covers exactly the output elements the row copy fills"
    );
    assert_eq!(
        cpu,
        [
            1000.0, 2000.0, 3000.0, // id 3
            1.0, 2.0, 3.0, // id 0
            100.0, 200.0, 300.0, // id 2
            1.0, 2.0, 3.0, // id 0
        ]
    );

    // The session allocates the fresh output at the shape those numbers fill
    // (`[T, D]`, from the ids count and the table width).
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ga() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let table_data: Vec<f32> = PINNED_GATHER_TABLE.iter().flatten().copied().collect();
    let ids_data: Vec<f32> = PINNED_GATHER_IDS.iter().map(|&id| id as f32).collect();
    let mut args = [matrix(4, 3, table_data), vector(ids_data)];
    let out = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("gather dispatch")
        .expect("fresh gather output");
    let Value::Tensor(out) = out else {
        panic!("gather output is a tensor")
    };
    assert_eq!(out.borrow().shape, vec![4, 3], "the fresh output is [T, D]");
}

#[test]
fn empty_runtime_gather_checks_shapes_without_submitting() {
    let mut types = TypeTable::new();
    let mut kernel = runtime_gather_unit(KA, "ga", &mut types);
    kernel.resources[0].version.shape = Some(vec![4, 3]);
    kernel.resources[1].version.shape = Some(vec![0]);
    kernel.resources[2].version.shape = None;
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ga() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zero_matrix(4, 3), zero_vector(0)];
    let output = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("empty gather")
        .expect("fresh output");
    let Value::Tensor(output) = output else {
        panic!("tensor output")
    };
    assert_eq!(output.borrow().shape, vec![0, 3]);
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
    assert!(dispatcher.borrow().launch_log().is_empty());
    let mut mismatch = [zero_matrix(4, 3), zero_vector(0), zero_matrix(0, 2)];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut mismatch, Span::default())
        .expect_err("an empty gather still validates its output shape");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
}

#[test]
fn empty_runtime_transpose_checks_shapes_without_submitting() {
    use radix_kir_lower::kernel_plan::{TRANSPOSE_WORKGROUP_X, TransposePlan};
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut types = TypeTable::new();
    let mut kernel = unit(KA, "transpose", &mut types);
    kernel.plan = CollectionKernelPlan::Transpose(TransposePlan {
        m: 0,
        n: 0,
        workgroup_x: TRANSPOSE_WORKGROUP_X,
        dispatch_x: RUNTIME_SHAPED_ELEMENT_COUNT,
        batched: None,
    });
    kernel.resources.remove(1);
    kernel.resources[0].version.shape = Some(vec![0, 3]);
    kernel.resources[1].version.shape = None;
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void transpose() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zero_matrix(0, 3)];
    let output = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("empty transpose")
        .expect("fresh output");
    let Value::Tensor(output) = output else {
        panic!("tensor output")
    };
    assert_eq!(output.borrow().shape, vec![3, 0]);
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
    let mut mismatch = [zero_matrix(0, 3), zero_matrix(0, 3)];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut mismatch, Span::default())
        .expect_err("an empty transpose still validates its output shape");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert!(dispatcher.borrow().launch_log().is_empty());
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
}

/// A run-time-extent matmul unit named `entry`: operands read, the result a
/// fresh output with no declared shape (the return form).
fn runtime_matmul_unit(function: MirFunctionId, entry: &str, types: &mut TypeTable) -> KernelUnit {
    use radix_kir_lower::kernel_plan::{
        F32_ELEMENT_BYTE_WIDTH, MATMUL_SHARED_A_BUFFER_NAME, MATMUL_SHARED_B_BUFFER_NAME,
        MATMUL_TILE, MatMulClass, MatMulPlan, MatMulSharedMemory, OobPaddingPolicy,
        SharedMemoryLayout,
    };
    use radix_mir::MirScalarLayout;
    let slots = |name: &str| SharedMemoryLayout {
        element_byte_width: F32_ELEMENT_BYTE_WIDTH,
        slot_count: MATMUL_TILE * MATMUL_TILE,
        buffer_name: name.to_owned(),
    };
    let mut unit = unit(function, entry, types);
    unit.plan = CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: MatMulDims::Runtime {
            class: MatMulClass::Tiled,
        },
        m: 0,
        k: 0,
        n: 0,
        left_layout: MirScalarLayout::F32,
        right_layout: MirScalarLayout::F32,
        tile: MATMUL_TILE,
        workgroup_x: MATMUL_TILE,
        workgroup_y: MATMUL_TILE,
        shared_memory: MatMulSharedMemory {
            shared_a: slots(MATMUL_SHARED_A_BUFFER_NAME),
            shared_b: slots(MATMUL_SHARED_B_BUFFER_NAME),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: false,
        right_view: None,
    });
    for resource in &mut unit.resources {
        resource.version.shape = None;
    }
    unit
}

fn zero_tensor(shape: &[usize]) -> Value {
    let len = shape.iter().product();
    let data = (0..len).map(|_| Value::Float(0.0)).collect();
    let dims = shape.iter().map(|extent| *extent as i64).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, dims).expect("tensor"),
    )))
}

fn zero_matrix(rows: usize, cols: usize) -> Value {
    let data = (0..rows * cols).map(|_| Value::Float(0.0)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, vec![rows as i64, cols as i64]).expect("matrix"),
    )))
}

fn zero_vector(len: usize) -> Value {
    let data = (0..len).map(|_| Value::Float(0.0)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, vec![len as i64]).expect("vector"),
    )))
}

fn runtime_row_softmax_unit(function: MirFunctionId, types: &mut TypeTable) -> KernelUnit {
    use radix_kir_lower::kernel_plan::{RowOpClass, RowOpDims, RowSoftmaxPlan};
    let mut softmax = unit(function, "softmax", types);
    let input = softmax.resources[0].clone();
    let mut output = softmax.resources[2].clone();
    output.buffer.id = BufferId(1);
    output.buffer.name = "b1".to_owned();
    output.binding.binding = 1;
    output.version.shape = None;
    softmax.resources = vec![input, output];
    softmax.resources[0].version.shape = None;
    softmax.plan = CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
        dims: RowOpDims::runtime(
            RowOpClass::Generic1D,
            radix_kir_lower::kernel_plan::RowShape::all_runtime(2).unwrap(),
        ),
        axis: 1,
        batched: None,
    });
    softmax
}

fn runtime_rms_normalization_unit(function: MirFunctionId, types: &mut TypeTable) -> KernelUnit {
    use radix_kir_lower::kernel_plan::{RmsNormalizationPlan, RowOpClass, RowOpDims};
    let mut rms = unit(function, "rms", types);
    let input = rms.resources[0].clone();
    let epsilon = rms.resources[1].clone();
    let mut gamma = rms.resources[1].clone();
    gamma.buffer.id = BufferId(2);
    "b2".clone_into(&mut gamma.buffer.name);
    gamma.binding.binding = 2;
    gamma.version.shape = None;
    let mut output = rms.resources[2].clone();
    output.buffer.id = BufferId(3);
    "b3".clone_into(&mut output.buffer.name);
    output.binding.binding = 3;
    output.version.shape = None;
    rms.resources = vec![input, epsilon, gamma, output];
    rms.resources[0].version.shape = None;
    rms.resources[1].version.shape = None;
    rms.plan = CollectionKernelPlan::RmsNormalization(RmsNormalizationPlan {
        dims: RowOpDims::runtime(
            RowOpClass::Generic1D,
            radix_kir_lower::kernel_plan::RowShape::all_runtime(2).unwrap(),
        ),
        axis: 1,
        epsilon: PlanEpsilon::Dynamic,
        width: 0,
    });
    rms
}

fn runtime_layer_normalization_unit(function: MirFunctionId, types: &mut TypeTable) -> KernelUnit {
    use radix_kir_lower::kernel_plan::{LayerNormalizationPlan, RowOpClass, RowOpDims};
    let mut layer = unit(function, "layer_norm", types);
    let input = layer.resources[0].clone();
    let mut gamma = layer.resources[1].clone();
    gamma.version.shape = None;
    let mut beta = layer.resources[1].clone();
    beta.buffer.id = BufferId(2);
    "b2".clone_into(&mut beta.buffer.name);
    beta.binding.binding = 2;
    beta.version.shape = None;
    let mut output = layer.resources[2].clone();
    output.buffer.id = BufferId(3);
    "b3".clone_into(&mut output.buffer.name);
    output.binding.binding = 3;
    output.version.shape = None;
    layer.resources = vec![input, gamma, beta, output];
    layer.resources[0].version.shape = None;
    layer.plan = CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
        dims: RowOpDims::runtime(
            RowOpClass::Generic1D,
            radix_kir_lower::kernel_plan::RowShape::all_runtime(2).unwrap(),
        ),
        axis: 1,
        epsilon: PlanEpsilon::F32(1e-5_f32.to_bits()),
    });
    layer
}

#[test]
fn runtime_causal_softmax_dispatches_through_production_geometry() {
    use radix_kir_lower::kernel_plan::{CausalMaskedSoftmaxPlan, RowOpClass, RowOpDims};

    let mut types = TypeTable::new();
    let mut causal = unit(KA, "causal", &mut types);
    let input = causal.resources[0].clone();
    let mut output = causal.resources[2].clone();
    output.buffer.id = BufferId(1);
    output.buffer.name = "b1".to_owned();
    output.binding.binding = 1;
    output.version.shape = None;
    causal.resources = vec![input, output];
    causal.resources[0].version.shape = None;
    causal.plan = CollectionKernelPlan::CausalMaskedSoftmax(CausalMaskedSoftmaxPlan {
        dims: RowOpDims::runtime(
            RowOpClass::Generic1D,
            radix_kir_lower::kernel_plan::RowShape::all_runtime(2).unwrap(),
        ),
        rows: 0,
        cols: 0,
    });
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void causal() {}".to_vec(),
        vec![causal],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zero_matrix(2, 3), zero_matrix(2, 3)];

    let result = hook.borrow_mut().dispatch(KA, &mut args, Span::default());
    assert!(
        result.is_ok(),
        "runtime causal softmax dispatch: {result:?}"
    );
    assert_eq!(
        dispatcher.borrow().launch_log(),
        [("causal".to_owned(), KernelLaunchRole::Forward)]
    );
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 1);
}

#[test]
fn runtime_rms_normalization_rejects_mismatched_gamma_before_launch() {
    let mut types = TypeTable::new();
    let rms = runtime_rms_normalization_unit(KA, &mut types);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void rms() {}".to_vec(),
        vec![rms],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [
        zero_matrix(2, 3),
        Value::Float(1e-5),
        zero_vector(4),
        zero_matrix(2, 3),
    ];

    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("runtime RMS normalization must reject a mismatched gamma");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert_eq!(
        error.arg("shape_issue"),
        Some("rms_norm_invalid_runtime_shape")
    );
    assert_eq!(dispatcher.borrow().launch_log(), []);
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
}

#[test]
fn runtime_rms_normalization_accepts_matching_gamma() {
    let mut types = TypeTable::new();
    let rms = runtime_rms_normalization_unit(KA, &mut types);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void rms() {}".to_vec(),
        vec![rms],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [
        zero_matrix(2, 3),
        Value::Float(1e-5),
        zero_vector(3),
        zero_matrix(2, 3),
    ];

    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("matching runtime RMS call");
    assert_eq!(
        dispatcher.borrow().launch_log(),
        [("rms".to_owned(), KernelLaunchRole::Forward)]
    );
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 1);
}

#[test]
fn runtime_layer_normalization_rejects_mismatched_beta_before_launch() {
    let mut types = TypeTable::new();
    let layer = runtime_layer_normalization_unit(KA, &mut types);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void layer_norm() {}".to_vec(),
        vec![layer],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [
        zero_matrix(2, 3),
        zero_vector(3),
        zero_vector(4),
        zero_matrix(2, 3),
    ];

    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("runtime layer normalization must reject a mismatched beta");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert_eq!(
        error.arg("shape_issue"),
        Some("layer_norm_invalid_runtime_shape")
    );
    assert_eq!(dispatcher.borrow().launch_log(), []);
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
}

#[test]
fn runtime_layer_normalization_accepts_matching_affine_vectors() {
    let mut types = TypeTable::new();
    let layer = runtime_layer_normalization_unit(KA, &mut types);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void layer_norm() {}".to_vec(),
        vec![layer],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [
        zero_matrix(2, 3),
        zero_vector(3),
        zero_vector(3),
        zero_matrix(2, 3),
    ];

    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("matching runtime layer-normalization call");
    assert_eq!(
        dispatcher.borrow().launch_log(),
        [("layer_norm".to_owned(), KernelLaunchRole::Forward)]
    );
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 1);
}

#[test]
fn runtime_row_softmax_rejects_mismatched_output_before_launch() {
    let mut types = TypeTable::new();
    let softmax = runtime_row_softmax_unit(KA, &mut types);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void softmax() {}".to_vec(),
        vec![softmax],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zero_matrix(2, 3), zero_matrix(2, 4)];

    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("runtime softmax must reject a differently shaped destination");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert_eq!(
        error.arg("shape_issue"),
        Some("row_softmax_invalid_runtime_shape")
    );
    assert!(
        dispatcher.borrow().launch_log().is_empty(),
        "a malformed runtime row-softmax call must not launch"
    );
    assert_eq!(dispatcher.borrow().runtime_stats().gpu_launch_count, 0);
}

/// Dispatch the run-time matmul `mm` over `[m, k] x [k, n]` against a module
/// that defines the four class entries.
fn dispatch_runtime_matmul((m, k, n): (usize, usize, usize)) -> Result<Option<Value>, RunnerError> {
    dispatch_runtime_matmul_args([zero_matrix(m, k), zero_matrix(k, n)])
}

/// Dispatch the run-time matmul `mm` over the two operand values.
fn dispatch_runtime_matmul_args(mut args: [Value; 2]) -> Result<Option<Value>, RunnerError> {
    let mut types = TypeTable::new();
    let kernels = vec![runtime_matmul_unit(KA, "mm", &mut types)];
    let source: String = ["mm", "mm__one_row", "mm__gemv", "mm__simdgroup"]
        .iter()
        .map(|entry| format!("kernel void {entry}() {{}}\n"))
        .collect();
    let dispatcher = SessionKernelDispatcher::new(session(), source.into_bytes(), kernels, &types)
        .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    hook.borrow_mut().dispatch(KA, &mut args, Span::default())
}

#[test]
fn grouped_scan_lane_limit_geometry_is_a_named_device_refusal() {
    let geometry_error = GeometryError {
        code: GEOMETRY_SCAN_LANE_COUNT_LIMIT,
        args: vec![
            ("elements", "256".to_owned()),
            ("buckets", "16777216".to_owned()),
            ("lanes", "4294967296".to_owned()),
            ("limit", "4294967295".to_owned()),
        ],
    };
    let error = geometry_refusal(Span::default(), &geometry_error, E_INVALID_ARGS);
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(
        error.arg("shape_issue"),
        Some("grouped_scan_first_stage_lane_limit")
    );
    assert_eq!(error.arg("elements"), Some("256"));
    assert_eq!(error.arg("buckets"), Some("16777216"));
    assert_eq!(error.arg("lanes"), Some("4294967296"));
    assert_eq!(error.arg("limit"), Some("4294967295"));
}

#[test]
fn session_dispatch_matmul_fresh_output_shape_is_m_by_n() {
    assert_eq!(matmul_fresh_output_shape(&[3, 5], &[5, 7]), Ok(vec![3, 7]));
    assert_eq!(matmul_fresh_output_shape(&[3, 5], &[5]), Ok(vec![3]));
    let rank = matmul_fresh_output_shape(&[3, 5], &[5, 7, 2]).unwrap_err();
    assert!(rank.contains("rank"), "{rank}");
}

#[test]
fn session_dispatch_batched_runtime_matmul_fresh_output_is_batch_major() {
    for batch in [2, 3] {
        let out = dispatch_runtime_matmul_args([
            zero_tensor(&[batch, 5, 3]),
            zero_tensor(&[batch, 3, 7]),
        ])
        .unwrap_or_else(|error| panic!("batch {batch}: {error:?}"))
        .expect("fresh output");
        let Value::Tensor(out) = out else {
            panic!("tensor output")
        };
        assert_eq!(out.borrow().shape, vec![batch as i64, 5, 7]);
    }
}

#[test]
fn session_dispatch_batched_runtime_matmul_shape_law() {
    assert_eq!(
        check_matmul_runtime_shapes(&[6, 5, 3], &[2, 3, 7], &[6, 5, 7]),
        Ok(())
    );
    assert!(check_matmul_runtime_shapes(&[6, 5, 3], &[2, 3, 7], &[5, 6, 7]).is_err());
    assert!(check_matmul_runtime_shapes(&[2, 5, 3], &[3, 3, 7], &[2, 5, 7]).is_err());
}

#[test]
fn session_dispatch_batched_runtime_matmul_inner_mismatch_fails_closed() {
    let error = dispatch_runtime_matmul_args([zero_tensor(&[2, 5, 3]), zero_tensor(&[2, 4, 7])])
        .expect_err("inner dimensions disagree");
    assert_eq!(error.issue, E_INVALID_ARGS);
}

#[test]
fn session_dispatch_batched_runtime_matmul_launches_the_tiled_entry() {
    let mut types = TypeTable::new();
    let matmul = runtime_matmul_unit(KA, "mm", &mut types);
    let shapes = vec![vec![2, 1, 3], vec![2, 3, 7], vec![2, 1, 7]];
    assert_eq!(launch_entry_for_call(&matmul, &shapes).as_deref(), Ok("mm"));
}

#[test]
fn session_dispatch_matmul_class_entry_follows_the_call_site_shapes() {
    let mut types = TypeTable::new();
    let matmul = runtime_matmul_unit(KA, "mm", &mut types);
    // (m, k, n, entry): one per class.
    let table = [
        (1, 64, 24, "mm__one_row"),
        (16, 8, 1, "mm__gemv"),
        (36, 64, 52, "mm__simdgroup"),
        (37, 65, 31, "mm"),
    ];
    for (m, k, n, want) in table {
        let shapes = vec![vec![m, k], vec![k, n], vec![m, n]];
        assert_eq!(
            launch_entry_for_call(&matmul, &shapes).as_deref(),
            Ok(want),
            "{m}x{k}x{n}"
        );
    }
    // An elementwise unit keeps its own entry.
    let elementwise = unit(KB, "kb", &mut types);
    assert_eq!(
        launch_entry_for_call(&elementwise, &[vec![4]]).as_deref(),
        Ok("kb")
    );
}

#[test]
fn session_dispatch_fresh_runtime_matmul_allocates_m_by_n_per_class() {
    // One shape per class; the fresh output is [m, n] with no declared shape.
    for (m, k, n) in [(1, 8, 4), (4, 4, 1), (2, 8, 4), (3, 5, 7)] {
        let out = dispatch_runtime_matmul((m, k, n))
            .unwrap_or_else(|error| panic!("{m}x{k}x{n}: {error:?}"))
            .expect("fresh output");
        let Value::Tensor(out) = out else {
            panic!("tensor output")
        };
        assert_eq!(out.borrow().shape, vec![m as i64, n as i64], "{m}x{k}x{n}");
    }
}

#[test]
fn session_dispatch_fresh_runtime_matvec_allocates_a_rank_1_result() {
    // A rank-1 right operand (matrix x vector) returns `[m]`, as the cpu
    // runner does; one shape per class that a vector right operand can reach.
    for (m, k) in [(1, 8), (16, 8), (4, 4), (3, 5)] {
        let out = dispatch_runtime_matmul_args([zero_matrix(m, k), zero_vector(k)])
            .unwrap_or_else(|error| panic!("{m}x{k}: {error:?}"))
            .expect("fresh output");
        let Value::Tensor(out) = out else {
            panic!("tensor output")
        };
        assert_eq!(out.borrow().shape, vec![m as i64], "{m}x{k}");
    }
}

#[test]
fn session_dispatch_runtime_matvec_launches_the_gemv_class_for_a_tall_matrix() {
    let mut types = TypeTable::new();
    let matmul = runtime_matmul_unit(KA, "mm", &mut types);
    let shapes = vec![vec![16, 8], vec![8], vec![16]];
    assert_eq!(
        launch_entry_for_call(&matmul, &shapes).as_deref(),
        Ok("mm__gemv")
    );
}

#[test]
fn session_dispatch_fresh_runtime_matvec_inner_mismatch_fails_closed() {
    let error = dispatch_runtime_matmul_args([zero_matrix(3, 5), zero_vector(4)])
        .expect_err("inner dimensions disagree");
    assert_eq!(error.issue, E_INVALID_ARGS);
}

#[test]
fn session_dispatch_fresh_runtime_matmul_inner_mismatch_fails_closed() {
    let mut types = TypeTable::new();
    let kernels = vec![runtime_matmul_unit(KA, "mm", &mut types)];
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        "kernel void mm() {}\nkernel void mm__one_row() {}\nkernel void mm__gemv() {}\nkernel void mm__simdgroup() {}"
            .as_bytes()
            .to_vec(),
        kernels,
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [zero_matrix(3, 5), zero_matrix(4, 7)];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("inner dimensions disagree");
    assert_eq!(error.issue, E_INVALID_ARGS);
}

#[test]
fn session_dispatch_typed_dense_upload_matches_boxed_bytes() {
    let cases = [
        (
            ScalarKind::F32,
            DenseCell::new(DenseStorage::F32(vec![
                -0.0,
                f32::from_bits(1),
                0.1,
                f32::INFINITY,
            ])),
        ),
        (
            ScalarKind::F64,
            DenseCell::new(DenseStorage::F64(vec![
                -0.0,
                f64::from_bits(1),
                0.1,
                f64::INFINITY,
            ])),
        ),
        (
            ScalarKind::I32,
            DenseCell::new(DenseStorage::I32(vec![i32::MIN, -1, 0, i32::MAX])),
        ),
        (
            ScalarKind::I64,
            DenseCell::new(DenseStorage::I64(vec![i64::MIN, -1, 0, i64::MAX])),
        ),
        (
            ScalarKind::U8,
            DenseCell::new(DenseStorage::U8(vec![0, 1, 127, u8::MAX])),
        ),
        (
            ScalarKind::U32,
            DenseCell::new(DenseStorage::U32(vec![0, 1, 17, u32::MAX])),
        ),
        (
            ScalarKind::U64,
            DenseCell::new(DenseStorage::U64(vec![0, 1, 17, u64::MAX])),
        ),
    ];

    for (scalar, cell) in cases {
        let kind = ElementKind {
            scalar,
            lanes: None,
        };
        let bytes = typed_upload_bytes(kind, &cell).expect("matching typed backing");
        assert_eq!(cell.boxed_elements(), 0);

        let mut expected = Vec::new();
        scalar
            .encode(&cell.to_values(), &mut expected)
            .expect("boxed encoding");
        assert_eq!(bytes, expected);

        let prefix = [0xca, 0xfe];
        let mut out = prefix.to_vec();
        encode_backing(kind, &cell, &mut out).expect("typed backing encoding");
        assert_eq!(&out[..prefix.len()], &prefix);
        assert_eq!(&out[prefix.len()..], bytes.as_slice());
        assert_eq!(cell.boxed_elements(), 4);
    }

    let values = DenseCell::new(DenseStorage::Values(vec![Value::Float(1.0)]));
    let f32_cell = DenseCell::new(DenseStorage::F32(vec![1.0, 2.0, 3.0, 4.0]));
    let f32_kind = ElementKind {
        scalar: ScalarKind::F32,
        lanes: None,
    };
    assert_eq!(typed_upload_bytes(f32_kind, &values), None);
    assert_eq!(
        typed_upload_bytes(
            ElementKind {
                scalar: ScalarKind::F64,
                lanes: None,
            },
            &f32_cell,
        ),
        None
    );
    assert_eq!(
        typed_upload_bytes(
            ElementKind {
                scalar: ScalarKind::F32,
                lanes: Some(2),
            },
            &f32_cell,
        ),
        None
    );

    let mut values_out = Vec::new();
    encode_backing(f32_kind, &values, &mut values_out).expect("Values boxed fallback");
    let mut mismatch_out = Vec::new();
    encode_backing(
        ElementKind {
            scalar: ScalarKind::F64,
            lanes: None,
        },
        &f32_cell,
        &mut mismatch_out,
    )
    .expect("kind-mismatched boxed fallback");
}

/// A stage whose grid evaluates to zero is an empty call: it plans no launch,
/// launches nothing, and counts no call.
#[test]
fn a_zero_grid_stage_plans_no_launch_and_counts_no_call() {
    let mut types = TypeTable::new();
    let unit = receipt_unit(KA, "ka", &mut types);
    let kernels = vec![unit.clone()];
    let dispatcher =
        SessionKernelDispatcher::new(session(), b"kernel void ka() {}".to_vec(), kernels, &types)
            .expect("dispatcher");
    let mut dispatcher = dispatcher.borrow_mut();
    // One class whose only stage plans a zero grid: planning skips it, and an
    // empty call is not an error.
    let record = radix_kir::DispatchRecord {
        program: "empty".to_owned(),
        target: radix_kir::Target::metal().id,
        selection: radix_kir::ClassPredicate::Always,
        stages: vec![radix_kir::StageRecord {
            no_buffer_reads: false,
            wide_buffers: Vec::new(),
            entry: "ka_stage".to_owned(),
            launch: radix_kir::Launch::linear(radix_kir::Size::lit(1), radix_kir::Size::lit(0)),
            bindings: Vec::new(),
            span: radix_kir::StageSpan::Replicate,
        }],
        extent_map: radix_kir::ExtentMap::default(),
        scratch: Vec::new(),
    };
    let resolved = record.resolve(&mut |_name: &str| -> Option<u32> { None });
    let class = KirClass {
        record: record.clone(),
        resolved,
        module: 0,
        class_id: 0,
        template: KirLaunchTemplate {
            stages: vec![KirStageTemplate {
                bindings: Vec::new(),
                constants: Vec::new(),
                fault: false,
            }],
            scratch: Vec::new(),
            fault_stages: 0,
        },
    };
    dispatcher.kir_modules.push(KirModule {
        source: Some(radix_device_core::runtime::ModuleSource::new(
            "kernel void ka_stage() {}".to_owned(),
            vec!["ka_stage".to_owned()],
        )),
        compiled: None,
        failure: None,
    });
    let mut extents = radix_kir::ExtentBindings::new();
    let mut slots = Vec::new();
    let streamed = dispatcher
        .launch_kir_bound(
            KA,
            &unit,
            &[class],
            &[vec![4], vec![1]],
            &[],
            Span::default(),
            &mut extents,
            &mut slots,
        )
        .expect("an empty call launches nothing and is not an error");
    assert!(streamed.is_none());
    assert!(slots.is_empty(), "no scratch or slot was bound");
    assert_eq!(
        dispatcher.launch_log(),
        [],
        "a zero-grid stage launches nothing"
    );
    assert!(
        !dispatcher.kir_launches.contains_key("ka"),
        "an empty call counts no launch"
    );
    assert_eq!(dispatcher.kir_stage_launches, 0);
    assert_eq!(dispatcher.call_launches, 0);
    assert_eq!(dispatcher.receipt().runtime.launch_count, 0);
}

#[test]
fn session_dispatch_launch_log_distinguishes_backward_from_forward() {
    let dispatcher = dispatcher();
    dispatcher.borrow_mut().set_backward_functions([KB]);
    let hook: ResidencyHook = dispatcher.clone();

    let mut a_args = [host_tensor([1.0; 4]), host_tensor([2.0; 4])];
    hook.borrow_mut()
        .dispatch(KA, &mut a_args, Span::default())
        .expect("kernel A")
        .expect("kernel A output");
    let mut b_args = [host_tensor([3.0; 4]), host_tensor([4.0; 4])];
    hook.borrow_mut()
        .dispatch(KB, &mut b_args, Span::default())
        .expect("kernel B")
        .expect("kernel B output");

    assert_eq!(
        dispatcher.borrow().launch_log(),
        [
            ("ka".to_owned(), KernelLaunchRole::Forward),
            ("kb".to_owned(), KernelLaunchRole::Backward),
        ]
    );
}

/// One unit of a decomposed function: `reads` are `(buffer id)` Read
/// resources, then each `(buffer id, extent)` is a fresh Write resource with a
/// `[extent]` declared result shape. Binding index is the resource position.
fn sequence_unit(
    entry: &str,
    reads: &[u32],
    writes: &[(u32, u64)],
    types: &mut TypeTable,
) -> KernelUnit {
    let mut unit = unit(KA, entry, types);
    let read = unit.resources[0].clone();
    let write = unit.resources[2].clone();
    let mut resources = Vec::new();
    for id in reads {
        let mut resource = read.clone();
        resource.buffer.id = BufferId(*id);
        resource.buffer.name = format!("b{id}");
        resources.push(resource);
    }
    for (id, extent) in writes {
        let mut resource = write.clone();
        resource.buffer.id = BufferId(*id);
        resource.buffer.name = format!("b{id}");
        resource.version.shape = Some(vec![*extent]);
        resources.push(resource);
    }
    for (position, resource) in resources.iter_mut().enumerate() {
        resource.binding.binding = position as u32;
    }
    unit.resources = resources;
    unit
}

fn sequence_dispatcher(
    units: Vec<KernelUnit>,
    types: &TypeTable,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    let source: String = units
        .iter()
        .map(|unit| format!("kernel void {}() {{}}\n", unit.entry))
        .collect();
    SessionKernelDispatcher::new(session(), source.into_bytes(), units, types).expect("dispatcher")
}

fn tuple_elements(value: Option<Value>) -> Vec<Value> {
    match value {
        Some(Value::Tuple(elements)) => elements,
        other => panic!("a tuple result: {other:?}"),
    }
}

fn token_of(value: &Value) -> DeviceToken {
    let Value::Tensor(tensor) = value else {
        panic!("a tensor value")
    };
    tensor
        .borrow()
        .device_residency()
        .expect("device resident")
        .0
}

fn shape_of(value: &Value) -> Vec<i64> {
    let Value::Tensor(tensor) = value else {
        panic!("a tensor value")
    };
    tensor
        .borrow()
        .shape
        .iter()
        .map(|extent| *extent as i64)
        .collect()
}

#[test]
fn dispatch_sequence_binds_arguments_by_parameter_buffer_identity() {
    // The first unit reads only parameter 1; the second reads parameter 0 and
    // the first unit's output. Positional binding would hand the first unit
    // parameter 0.
    let mut types = TypeTable::new();
    let dispatcher = sequence_dispatcher(
        vec![
            sequence_unit("first", &[1], &[(2, 4)], &mut types),
            sequence_unit("second", &[0, 2], &[(3, 4)], &mut types),
        ],
        &types,
    );
    dispatcher
        .borrow_mut()
        .set_param_buffers(BTreeMap::from([(KA, vec![Some(0), Some(1)])]));
    let hook: ResidencyHook = dispatcher.clone();
    let (x, y) = (host_tensor([1.0; 4]), host_tensor([2.0; 4]));
    let mut args = [x.clone(), y.clone()];

    hook.borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("sequence")
        .expect("sequence output");

    // Each parameter uploads once and the intermediate stays resident. The
    // first unit bound `y` (allocated first), the second bound `x`.
    assert_eq!(dispatcher.borrow().transfers().uploads, 2);
    assert_eq!(dispatcher.borrow().transfers().downloads, 0);
    assert_eq!(dispatcher.borrow().launch_log().len(), 2);
    assert!(
        token_of(&y).0 < token_of(&x).0,
        "the first unit bound parameter 1, not parameter 0"
    );
}

#[test]
fn dispatch_sequence_assembles_the_tuple_in_result_buffer_order() {
    // Unit order produces buffer 2 (extent 4) then buffer 3 (extent 2); the
    // source tuple order is (buffer 3, buffer 2).
    let mut types = TypeTable::new();
    let dispatcher = sequence_dispatcher(
        vec![
            sequence_unit("first", &[0], &[(2, 4)], &mut types),
            sequence_unit("second", &[0], &[(3, 2)], &mut types),
        ],
        &types,
    );
    dispatcher
        .borrow_mut()
        .set_param_buffers(BTreeMap::from([(KA, vec![Some(0)])]));
    dispatcher
        .borrow_mut()
        .set_result_buffers(BTreeMap::from([(KA, vec![3, 2])]));
    dispatcher.borrow_mut().set_return_shapes(BTreeMap::from([(
        KA,
        FunctionReturnShape::Tuple { arity: 2 },
    )]));
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4])];

    let elements = tuple_elements(
        hook.borrow_mut()
            .dispatch(KA, &mut args, Span::default())
            .expect("sequence"),
    );

    assert_eq!(elements.len(), 2);
    assert_eq!(shape_of(&elements[0]), vec![2], "buffer 3 comes first");
    assert_eq!(shape_of(&elements[1]), vec![4], "buffer 2 comes second");
}

#[test]
fn dispatch_sequence_without_a_result_row_returns_the_last_unit_result() {
    let mut types = TypeTable::new();
    let dispatcher = sequence_dispatcher(
        vec![
            sequence_unit("first", &[0], &[(2, 4)], &mut types),
            sequence_unit("second", &[2], &[(3, 2)], &mut types),
        ],
        &types,
    );
    dispatcher
        .borrow_mut()
        .set_param_buffers(BTreeMap::from([(KA, vec![Some(0)])]));
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4])];

    let out = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("sequence")
        .expect("sequence output");

    assert_eq!(shape_of(&out), vec![2], "the last unit's output");
}

#[test]
fn dispatch_sequence_keeps_a_one_element_result_row_unwrapped() {
    // The softmax-style single-gradient sequence: the row already assembles the
    // one-element tuple, and the declared shape passes it through. Wrapping it
    // again would nest a tuple inside the sole element.
    let mut types = TypeTable::new();
    let dispatcher = sequence_dispatcher(
        vec![
            sequence_unit("first", &[0], &[(2, 4)], &mut types),
            sequence_unit("second", &[0], &[(3, 2)], &mut types),
        ],
        &types,
    );
    dispatcher
        .borrow_mut()
        .set_param_buffers(BTreeMap::from([(KA, vec![Some(0)])]));
    dispatcher
        .borrow_mut()
        .set_result_buffers(BTreeMap::from([(KA, vec![3])]));
    dispatcher.borrow_mut().set_return_shapes(BTreeMap::from([(
        KA,
        FunctionReturnShape::Tuple { arity: 1 },
    )]));
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4])];

    let elements = tuple_elements(
        hook.borrow_mut()
            .dispatch(KA, &mut args, Span::default())
            .expect("sequence"),
    );

    assert_eq!(elements.len(), 1);
    assert_eq!(
        shape_of(&elements[0]),
        vec![2],
        "the row's buffer stays the sole element, not a nested tuple"
    );
}

#[test]
fn dispatch_sequence_wraps_the_last_unit_result_into_a_declared_one_element_tuple() {
    // Without a result row the sequence returns its last unit's value; the
    // declared one-element return wraps it at the boundary, the sequence form
    // of the single-parameter gradient route.
    let mut types = TypeTable::new();
    let dispatcher = sequence_dispatcher(
        vec![
            sequence_unit("first", &[0], &[(2, 4)], &mut types),
            sequence_unit("second", &[2], &[(3, 2)], &mut types),
        ],
        &types,
    );
    dispatcher
        .borrow_mut()
        .set_param_buffers(BTreeMap::from([(KA, vec![Some(0)])]));
    dispatcher.borrow_mut().set_return_shapes(BTreeMap::from([(
        KA,
        FunctionReturnShape::Tuple { arity: 1 },
    )]));
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4])];

    let elements = tuple_elements(
        hook.borrow_mut()
            .dispatch(KA, &mut args, Span::default())
            .expect("sequence"),
    );

    assert_eq!(elements.len(), 1);
    assert_eq!(shape_of(&elements[0]), vec![2], "the last unit's output");
}

#[test]
fn dispatch_sequence_input_without_a_producer_fails_closed() {
    // Buffer 7 is neither a parameter nor an earlier unit's output; a function
    // with no parameter row seeds nothing either.
    let build = || {
        let mut types = TypeTable::new();
        let units = vec![
            sequence_unit("first", &[0], &[(2, 4)], &mut types),
            sequence_unit("second", &[7], &[(3, 4)], &mut types),
        ];
        sequence_dispatcher(units, &types)
    };

    let seeded = build();
    seeded
        .borrow_mut()
        .set_param_buffers(BTreeMap::from([(KA, vec![Some(0)])]));
    let hook: ResidencyHook = seeded.clone();
    let mut args = [host_tensor([1.0; 4])];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("an unproduced buffer must fail closed");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);

    let unseeded = build();
    let hook: ResidencyHook = unseeded.clone();
    let mut args = [host_tensor([1.0; 4])];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("a function with no parameter row has no producer");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(unseeded.borrow().transfers().uploads, 0);
}

#[test]
fn dispatch_of_a_refused_function_fails_closed_and_keeps_every_entry() {
    use MirKernelResourceAccess::ReadWrite;
    let mut types = TypeTable::new();
    let mut cached = sequence_unit("cached", &[0], &[(2, 4)], &mut types);
    cached.resources[0].access = ReadWrite;
    // KA is a refused two-unit function; KB is an ordinary function in the
    // same module. The module declares all three entries.
    let mut other = sequence_unit("other", &[0], &[(1, 4)], &mut types);
    other.function = KB;
    let dispatcher = sequence_dispatcher(
        vec![
            sequence_unit("first", &[0], &[(1, 4)], &mut types),
            cached,
            other,
        ],
        &types,
    );
    dispatcher
        .borrow_mut()
        .set_refusals([(KA, "refused".to_owned())]);
    // Every unit of the refused function is still bound to the dispatcher.
    assert_eq!(dispatcher.borrow().kernels[&KA].len(), 2);
    let hook: ResidencyHook = dispatcher.clone();

    let mut args = [host_tensor([1.0; 4])];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("a refused function fails closed");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(dispatcher.borrow().transfers().uploads, 0);
    assert!(dispatcher.borrow().launch_log().is_empty());

    // The rest of the module still runs.
    let mut args = [host_tensor([1.0; 4])];
    hook.borrow_mut()
        .dispatch(KB, &mut args, Span::default())
        .expect("the other function dispatches")
        .expect("the other function's output");
}

fn partials(values: &[f64]) -> Vec<Value> {
    values.iter().map(|value| Value::Float(*value)).collect()
}

fn reduction_plan(
    op: radix_kir_lower::kernel_plan::ReduceOp,
) -> radix_kir_lower::kernel_plan::ReductionPlan {
    use radix_kir_lower::kernel_plan::{OobPaddingPolicy, ReductionPlan, SharedMemoryLayout};
    ReductionPlan {
        op,
        length: 8,
        workgroup_x: 4,
        partials: 2,
        shared_memory: SharedMemoryLayout {
            element_byte_width: 4,
            slot_count: 4,
            buffer_name: "partials".to_owned(),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
    }
}

#[test]
fn combine_partials_folds_each_reduce_op_over_several_partials() {
    use radix_kir_lower::kernel_plan::ReduceOp;
    let values = partials(&[1.5, -4.0, 2.0, 0.5]);
    assert_eq!(
        combine_partials(&values, &reduction_plan(ReduceOp::Sum)),
        Some(0.0)
    );
    // Mean partials arrive pre-divided by the true length, so they add.
    assert_eq!(
        combine_partials(&values, &reduction_plan(ReduceOp::Mean)),
        Some(0.0)
    );
    assert_eq!(
        combine_partials(&values, &reduction_plan(ReduceOp::Max)),
        Some(2.0)
    );
    assert_eq!(
        combine_partials(&values, &reduction_plan(ReduceOp::Min)),
        Some(-4.0)
    );
    let one = partials(&[3.25]);
    assert_eq!(
        combine_partials(&one, &reduction_plan(ReduceOp::Max)),
        Some(3.25)
    );
}

#[test]
fn combine_partials_rejects_a_non_float_partial_and_an_empty_list() {
    use radix_kir_lower::kernel_plan::ReduceOp;
    let mixed = vec![Value::Float(1.0), Value::Int(2)];
    assert_eq!(
        combine_partials(&mixed, &reduction_plan(ReduceOp::Sum)),
        None
    );
    assert_eq!(combine_partials(&[], &reduction_plan(ReduceOp::Sum)), None);
}

/// Retarget the image's kernel unit to the two-partial tree-reduction plan
/// the dispatcher must treat as a reduction, keeping the image's buffers: one
/// 8-cell f32 read and one 2-cell f32 write.
fn as_tree_reduction_unit(mut unit: KernelUnit) -> KernelUnit {
    use radix_kir_lower::kernel_plan::ReduceOp;
    unit.plan = CollectionKernelPlan::TreeReduction(reduction_plan(ReduceOp::Sum));
    unit
}

/// A CPU dispatcher whose KIR program for the image's kernel writes the two
/// partials a device fold would leave into the output binding, with the given
/// partial count recorded as its `reduction_tails` fact. The ascending combine
/// (`2²⁴+2`) differs from cell zero, so each dispatch below names exactly which
/// path produced its result. Returns the dispatcher and the function to
/// dispatch.
#[cfg(feature = "mir-clif")]
fn tree_reduction_dispatcher(
    tail_partials: Option<u64>,
) -> (Rc<RefCell<SessionKernelDispatcher>>, MirFunctionId) {
    tree_reduction_dispatcher_with(tail_partials, 16_777_216.0, 2.0)
}

/// The same probe over chosen cell values: cell zero and cell one. A negative
/// zero in cell zero lets a test tell the tail's result from the host combine's
/// (`-0.0 + 0.0` is `+0.0`).
#[cfg(feature = "mir-clif")]
fn tree_reduction_dispatcher_with(
    tail_partials: Option<u64>,
    cell_zero: f32,
    cell_one: f32,
) -> (Rc<RefCell<SessionKernelDispatcher>>, MirFunctionId) {
    use radix::module::driver::Config;
    use radix_device_core::backend::DeviceClass;
    use radix_device_core::partition::MemoryBudget;
    use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
    use radix_device_cpu::CpuRuntime;
    use radix_kir::build::expr::{eq, lit_f32, lit_u32, select, thread_x};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::Access;
    use radix_kir::types::{ElemType, Type as KirType};
    use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
    use std::num::NonZeroUsize;

    let target = Target::cranelift();
    let config = Config::default().with_target(radix::module::codegen::Target::MirClif);
    let (_package_dir, package_entry) = tree_probe_package();
    crate::test_support::with_check_lowered_package_mir(&config, &package_entry, |lowered| {
        let (image, _, _) = crate::device::image::device_image_for_lowered(
            lowered,
            crate::device::DeviceImageBackend::Cpu,
            None,
        )
        .expect("CPU image");
        let unit = as_tree_reduction_unit(image.kernels[0].1.clone());
        let output = unit
            .resources
            .iter()
            .find(|resource| resource.access == MirKernelResourceAccess::Write)
            .expect("the kernel writes one output");
        // A KIR parameter binds to a resource by the `b<binding>` name it
        // carries, so the probe names its output after that binding.
        let output = format!("b{}", output.binding.binding);
        let mut program = ProgramBuilder::new("tail_result_probe", &target, KernelTier::Default);
        let mut kernel = KernelBuilder::new("tail_result_probe");
        kernel.lane_domain();
        let out = kernel.buffer(
            &output,
            ElemType::Value(KirType::Scalar(ScalarType::F32)),
            Access::Write,
        );
        // One lane per output cell writes its own cell, so the stores form a
        // lane stripe the validator admits.
        let lane = select(
            eq(thread_x(), lit_u32(0)),
            lit_f32(cell_zero),
            lit_f32(cell_one),
        );
        kernel.store(
            out.at(radix_kir::build::expr::convert(thread_x(), ScalarType::U64)),
            lane,
        );
        program.stage(kernel.finish(), Launch::linear(Size::lit(2), Size::lit(1)));
        let program = program.build();
        radix_kir::validate(&program, &target).expect("the probe program validates");
        let cpu = image.cpu.as_ref().expect("CPU image token").clone();
        let mut sink = crate::device::ModuleSink::cpu(cpu.artifact());
        let (record, module) =
            crate::device::kir_target::print_class_into(&program, &target, &mut sink, None)
                .expect("compile CPU KIR");
        let mut units = crate::device::KirRowUnits::default();
        units.units.insert(
            unit.entry.clone(),
            crate::device::kir_target::KirPrinted {
                function: unit.function,
                classes: vec![(record, module)],
            },
        );
        units.reduction_tails = tail_partials
            .map(|partials| BTreeMap::from([(unit.entry.clone(), partials)]))
            .unwrap_or_default();
        let (modules, table) = sink
            .finish_cpu(&units.units, &units.gather_sites)
            .expect("CPU stages");
        units.modules = modules;
        cpu.install_kir(table).expect("install KIR");
        let engine = crate::device::CpuLaneEngine::shared();
        engine.install(&cpu);
        units.cpu_image = Some(cpu);
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(CpuRuntime::new(
            engine,
            NonZeroUsize::new(1).expect("one worker"),
        )));
        let session = DeviceSession::open(
            &mut registry,
            DeviceSelection::Class(DeviceClass::Cpu),
            MemoryBudget::new(8 << 20),
        )
        .expect("CPU session");
        let function = unit.function;
        let dispatcher = SessionKernelDispatcher::with_kir_owned_and_records(
            session,
            image.artifact,
            vec![unit],
            &image.kir_owned,
            lowered.validated.validation().types.as_table(),
            HashMap::new(),
        )
        .expect("dispatcher");
        dispatcher.borrow_mut().set_kir_units(units);
        (dispatcher, function)
    })
    .expect("the package lowers")
}

/// A one-kernel package the probe's CPU image builds from.
#[cfg(feature = "mir-clif")]
fn tree_probe_package() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("package");
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        r#"@ kernel
@ public
fn probe(tensor<f32, [8]> x, mut tensor<f32, [2]> out) → void {
    for from out at [i] thread lane let old { out[[i]] ← 1.0 }
}
@ cli "tail-probe"
main args args {
    mut tensor<f32, [8]> x ← tf32[8] {}
    mut tensor<f32, [2]> out ← tf32[2] {}
    probe(x, mut out)
}
"#,
    )
    .expect("write package");
    (dir, entry)
}

fn host_tensor_of(values: &[f64]) -> Value {
    let data = values.iter().map(|v| Value::Float(*v)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, vec![values.len() as i64]).expect("tensor"),
    )))
}

/// A tail-consuming tree-reduction entry returns its output cell zero — the
/// value its device tail left there — bit-exactly; the host combine never
/// runs. Without the fact the dispatcher folds every partial on the host.
#[cfg(feature = "mir-clif")]
#[test]
fn a_tail_consuming_tree_reduction_returns_cell_zero_without_combining() {
    let source = host_tensor_of(&[1.0; 8]);
    let (fact, function) = tree_reduction_dispatcher(Some(2));
    let hook: ResidencyHook = fact.clone();
    let mut args = [source.clone()];
    let result = hook
        .borrow_mut()
        .dispatch(function, &mut args, Span::default())
        .expect("the tail-consuming reduction dispatches")
        .expect("the reduction result");
    let Value::Float(value) = &result else {
        panic!("the reduction result is a scalar: {result:?}")
    };
    assert_eq!((*value as f32).to_bits(), 16_777_216.0_f32.to_bits());

    // Without the fact: the host combine folds every partial, ascending.
    let (plain, function) = tree_reduction_dispatcher(None);
    let hook: ResidencyHook = plain;
    let mut args = [source];
    let result = hook
        .borrow_mut()
        .dispatch(function, &mut args, Span::default())
        .expect("the host-combined reduction dispatches")
        .expect("the reduction result");
    assert_eq!(result, Value::Float(f64::from(16_777_218.0_f32)));
}

#[cfg(feature = "mir-clif")]
#[test]
fn a_tail_consuming_tree_reduction_preserves_negative_zero_cell_zero() {
    // A device tail leaves -0.0 in cell zero beside a +0.0 partial. The
    // dispatcher must return cell zero bit-exactly; the host combine would
    // add the partial and turn the sign positive, exactly the neutral-fill
    // drift this path exists to avoid.
    let source = host_tensor_of(&[1.0; 8]);
    let (fact, function) = tree_reduction_dispatcher_with(Some(2), -0.0, 0.0);
    let hook: ResidencyHook = fact.clone();
    let mut args = [source.clone()];
    let result = hook
        .borrow_mut()
        .dispatch(function, &mut args, Span::default())
        .expect("the tail-consuming reduction dispatches")
        .expect("the reduction result");
    let Value::Float(value) = &result else {
        panic!("the reduction result is a scalar: {result:?}")
    };
    assert_eq!((*value as f32).to_bits(), (-0.0_f32).to_bits());

    // Without the fact the same cells combine on the host and lose the sign.
    let (plain, function) = tree_reduction_dispatcher_with(None, -0.0, 0.0);
    let hook: ResidencyHook = plain;
    let mut args = [source];
    let result = hook
        .borrow_mut()
        .dispatch(function, &mut args, Span::default())
        .expect("the host-combined reduction dispatches")
        .expect("the reduction result");
    let Value::Float(value) = &result else {
        panic!("the reduction result is a scalar: {result:?}")
    };
    assert_eq!((*value as f32).to_bits(), 0.0_f32.to_bits());
}

#[cfg(feature = "mir-clif")]
#[test]
fn a_mismatched_tail_partial_count_is_rejected() {
    for partials in [1, 3] {
        let (dispatcher, function) = tree_reduction_dispatcher(Some(partials));
        let hook: ResidencyHook = dispatcher;
        let mut args = [host_tensor_of(&[1.0; 8])];
        let error = hook
            .borrow_mut()
            .dispatch(function, &mut args, Span::default())
            .expect_err("inconsistent provenance must not select either result path");
        assert_eq!(error.issue, E_INVALID_ARGS);
    }
}

#[test]
fn session_dispatch_launch_allocates_no_host_twin_until_a_host_read() {
    let dispatcher = dispatcher();
    let hook: ResidencyHook = dispatcher.clone();
    let (x, y) = (host_tensor([1.0; 4]), host_tensor([2.0; 4]));
    let mut args = [x.clone(), y.clone()];
    let first = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("kernel A")
        .expect("kernel A output");
    let Value::Tensor(t) = &first else {
        panic!("tensor output");
    };
    // The launch spent no host memory on its output: the twin is deferred
    // zeros, and the receipt accounts no materialized twin bytes.
    assert_eq!(t.borrow().data.backing_bytes(), 0);
    assert_eq!(dispatcher.borrow().receipt().host_fresh_output_bytes, 0);

    // A steady loop of launches (each output feeds the next launch) keeps
    // every twin deferred: the loop's host cost does not grow with iters.
    let mut current = first.clone();
    for _ in 0..99 {
        let mut carry = [current.clone(), y.clone()];
        current = hook
            .borrow_mut()
            .dispatch(KA, &mut carry, Span::default())
            .expect("kernel A again")
            .expect("kernel A output");
    }
    let Value::Tensor(t) = &current else {
        panic!("tensor output");
    };
    assert_eq!(t.borrow().data.backing_bytes(), 0);
    assert_eq!(dispatcher.borrow().receipt().host_fresh_output_bytes, 0);
    // The loop carried one upload (the seed) and downloaded nothing.
    let stats = dispatcher.borrow().transfers();
    assert_eq!(stats.uploads, 2);
    assert_eq!((stats.downloads, stats.downloaded_bytes), (0, 0));

    // One host read of one element: the download lands 4 bytes and the twin
    // materializes once, at its full 16-byte size.
    assert_eq!(
        t.borrow().value_at_coordinates(&[2]),
        Some(Value::Float(0.0)),
        "the device buffer's bytes read back"
    );
    assert_eq!(t.borrow().data.backing_bytes(), 4 * size_of::<f32>());
    let receipt = dispatcher.borrow().receipt();
    assert_eq!(receipt.transfers.downloads, 1);
    assert_eq!(receipt.transfers.downloaded_bytes, 4);
    assert_eq!(receipt.host_fresh_output_bytes, 16);
    // A second read of the same element covers itself from host; no growth.
    assert_eq!(
        t.borrow().value_at_coordinates(&[2]),
        Some(Value::Float(0.0))
    );
    assert_eq!(dispatcher.borrow().receipt().host_fresh_output_bytes, 16);
}

#[test]
fn single_unit_binds_reordered_parameters_and_ignores_unused_tensors() {
    let mut types = TypeTable::new();
    let unit = unit(KA, "single", &mut types);
    let dispatcher = sequence_dispatcher(vec![unit.clone()], &types);
    dispatcher.borrow_mut().set_param_buffers(BTreeMap::from([(
        KA,
        vec![Some(1), None, Some(0), Some(2)],
    )]));
    let args = [
        Value::Int(10),
        Value::Int(99),
        Value::Int(20),
        Value::Int(30),
    ];
    let bound = dispatcher
        .borrow()
        .single_unit_args(KA, &unit, &args, Span::default())
        .expect("parameter identities bind")
        .expect("the arguments need reordering");
    assert!(matches!(
        bound.as_slice(),
        [Value::Int(20), Value::Int(10), Value::Int(30)]
    ));
}

#[test]
fn single_unit_aliased_update_uses_a_fresh_output() {
    let mut types = TypeTable::new();
    let mut unit = unit(KA, "update", &mut types);
    unit.resources[2].buffer.id = unit.resources[0].buffer.id;
    unit.resources[2].buffer.role = BufferRole::InOut;
    let dispatcher = sequence_dispatcher(vec![unit.clone()], &types);
    dispatcher
        .borrow_mut()
        .set_param_buffers(BTreeMap::from([(KA, vec![Some(0), Some(1)])]));
    let bound = dispatcher
        .borrow()
        .single_unit_args(
            KA,
            &unit,
            &[Value::Int(10), Value::Int(20)],
            Span::default(),
        )
        .expect("parameter identities bind")
        .expect("aliased update needs a fresh output");
    assert!(matches!(bound.as_slice(), [Value::Int(10), Value::Int(20)]));
}

#[test]
fn single_unit_read_write_alias_is_not_a_fresh_output() {
    let mut types = TypeTable::new();
    let mut unit = unit(KA, "read_write", &mut types);
    unit.resources[2].buffer.id = unit.resources[0].buffer.id;
    unit.resources[2].buffer.role = BufferRole::InOut;
    unit.resources[2].access = MirKernelResourceAccess::ReadWrite;
    let dispatcher = sequence_dispatcher(vec![unit.clone()], &types);
    dispatcher
        .borrow_mut()
        .set_param_buffers(BTreeMap::from([(KA, vec![Some(0), Some(1)])]));
    let error = dispatcher
        .borrow()
        .single_unit_args(
            KA,
            &unit,
            &[Value::Int(10), Value::Int(20)],
            Span::default(),
        )
        .expect_err("a read-write resource needs its input, not a fresh buffer");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
}

#[test]
fn single_unit_missing_producer_is_refused_by_kernel_name() {
    let mut types = TypeTable::new();
    let unit = unit(KA, "missing_input", &mut types);
    let dispatcher = sequence_dispatcher(vec![unit.clone()], &types);
    dispatcher
        .borrow_mut()
        .set_param_buffers(BTreeMap::from([(KA, vec![Some(0), Some(2)])]));
    let error = dispatcher
        .borrow()
        .single_unit_args(
            KA,
            &unit,
            &[Value::Int(10), Value::Int(30)],
            Span::default(),
        )
        .expect_err("read b1 has no producer");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(error.arg("kernel"), Some("missing_input"));
    assert_eq!(error.arg("buffer"), Some("b1"));
    assert!(dispatcher.borrow().launch_log().is_empty());
}

#[test]
fn packed_scalar_carrier_slots_encode_narrow_integers() {
    use crate::device::element::ScalarKind;
    for (scalar, value, expected) in [
        (ScalarKind::I8, Value::Int(-32), 0xe0),
        (ScalarKind::U8, Value::UInt(63), 0x3f),
    ] {
        let kind = ElementKind {
            scalar,
            lanes: None,
        };
        let mut bytes = vec![0xaa];
        encode_scalar_slot(&value, kind, &mut bytes, "scalar_probe", Span::default())
            .expect("8-bit integer slot");
        assert_eq!(bytes, [0xaa, expected]);
    }
    for flag in [false, true] {
        let kind = ElementKind {
            scalar: ScalarKind::Bool,
            lanes: None,
        };
        let mut bytes = Vec::new();
        encode_scalar_slot(
            &Value::Bool(flag),
            kind,
            &mut bytes,
            "scalar_probe",
            Span::default(),
        )
        .expect("bool slot");
        assert_eq!(bytes, [u8::from(flag)]);
    }
    // A standalone 16-bit slot has no host encoding: the PTX printer widens
    // narrow integer loads, but the dispatcher refuses the slot before launch.
    for (scalar, value) in [
        (ScalarKind::I16, Value::Int(-3)),
        (ScalarKind::U16, Value::UInt(7)),
    ] {
        let kind = ElementKind {
            scalar,
            lanes: None,
        };
        let mut bytes = Vec::new();
        encode_scalar_slot(&value, kind, &mut bytes, "scalar_probe", Span::default())
            .expect_err("a 16-bit scalar slot is refused");
        assert!(bytes.is_empty());
    }
    for (scalar, value) in [
        (ScalarKind::I8, Value::Int(128)),
        (ScalarKind::U8, Value::Int(-1)),
    ] {
        let kind = ElementKind {
            scalar,
            lanes: None,
        };
        let mut bytes = Vec::new();
        assert!(
            encode_scalar_slot(&value, kind, &mut bytes, "scalar_probe", Span::default()).is_err()
        );
        assert!(bytes.is_empty());
    }
}

#[test]
fn scalar_launch_slots_preserve_64_bit_values() {
    use crate::device::element::ScalarKind;
    for (scalar, value, expected) in [
        (
            ScalarKind::I64,
            Value::Int(i64::MIN + 3),
            (i64::MIN + 3).to_le_bytes(),
        ),
        (
            ScalarKind::U64,
            Value::UInt(u64::MAX - 3),
            (u64::MAX - 3).to_le_bytes(),
        ),
        (
            ScalarKind::F64,
            Value::Float(-0.0),
            (-0.0_f64).to_le_bytes(),
        ),
    ] {
        let kind = ElementKind {
            scalar,
            lanes: None,
        };
        let mut bytes = Vec::new();
        encode_scalar_slot(&value, kind, &mut bytes, "scalar_probe", Span::default())
            .expect("64-bit slot");
        assert_eq!(bytes, expected);
        assert_eq!(
            super::super::element::decode_scalar(&expected, kind, false),
            Some(value)
        );
    }
}

/// A rank-one whole-grid reduction whose result is one optional scalar cell:
/// the payload is the output buffer, and presence comes from the source extent.
fn optional_grid_unit(source_len: u64, types: &mut TypeTable) -> KernelUnit {
    let result_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    optional_grid_unit_with_result(source_len, result_ty, types)
}

/// The same optional payload cell, but carrying an `f32` extremum value rather
/// than an index: `max`/`min` return a value, not a coordinate.
fn optional_float_grid_unit(source_len: u64, types: &mut TypeTable) -> KernelUnit {
    let result_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    optional_grid_unit_with_result(source_len, result_ty, types)
}

fn optional_grid_unit_with_result(
    source_len: u64,
    result_ty: MirType,
    types: &mut TypeTable,
) -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    use radix_kir_lower::kernel_plan::{
        GRID_REDUCE_PARTIALS_CAP, GRID_REDUCE_WORKGROUP, GridReducePartialLayout,
    };
    let element_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let resource = |index: u32, access, element_ty, element_count, shape| DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(index),
            name: format!("b{index}"),
            role: if access == Read {
                BufferRole::Input
            } else {
                BufferRole::Output
            },
            storage: MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerProgram,
        },
        version: BufferVersion {
            version: 1,
            element_ty,
            element_count,
            shape,
            reduced_projection: None,
        },
        binding: Binding {
            group: 0,
            binding: index,
        },
        access,
    };
    KernelUnit {
        function: KA,
        entry: "ka".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 1,
            group_shape: None,
            workgroup: GRID_REDUCE_WORKGROUP,
            partials_cap: GRID_REDUCE_PARTIALS_CAP,
            partial_layout: GridReducePartialLayout {
                value_bytes: 4,
                coordinates: 0,
                seen: true,
            },
        },
        resources: vec![
            resource(0, Read, element_ty, source_len, Some(vec![source_len])),
            resource(1, Write, result_ty, 1, Some(Vec::new())),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

/// A non-empty optional result is the rank-zero output cell's scalar: it comes
/// back to the caller as the optional's payload. The CPU closure stands in for
/// the combine stage and writes the winning index.
#[test]
fn a_non_empty_optional_grid_result_reaches_the_host() {
    use radix_device_core::backend::DeviceClass;
    use radix_device_core::policy::BudgetRequest;
    use radix_device_cpu::{ClosureEngine, CpuRuntime};
    use std::num::{NonZeroU32, NonZeroUsize};

    let mut types = TypeTable::new();
    let kernels = vec![optional_grid_unit(4, &mut types)];
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        Arc::new(
            ClosureEngine::new()
                .with_kernel("ka", |_| Ok(()))
                .with_kernel("ka_combine", |context| {
                    context.write(1, 0, &2_i32.to_le_bytes())
                }),
        ),
        NonZeroUsize::new(1).expect("one worker"),
    )));
    let session = DeviceSession::from_opened(
        registry
            .open_partitioned(
                DeviceSelection::Class(DeviceClass::Cpu),
                BudgetRequest::Declared(1 << 20),
                Some(NonZeroU32::new(1).expect("one worker")),
                NonZeroU32::new(1).expect("one partition"),
            )
            .expect("CPU runtime opens"),
    )
    .expect("session opens");
    let dispatcher = SessionKernelDispatcher::new(
        session,
        b"kernel void ka() {}\nkernel void ka_combine() {}".to_vec(),
        kernels,
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0, 2.0, 3.0, 4.0])];
    let result = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("the optional grid reduction dispatches")
        .expect("the optional payload is a result");
    assert_eq!(result, Value::Int(2));
}

/// A rank-two tuple result without declared output dimensions allocates both cells.
#[test]
fn shapeless_grid_coordinate_result_reads_both_cells() {
    use radix_device_core::backend::DeviceClass;
    use radix_device_core::policy::BudgetRequest;
    use radix_device_cpu::{ClosureEngine, CpuRuntime};
    use radix_mir::abi::MirKernelResultLayout;
    use std::num::{NonZeroU32, NonZeroUsize};

    let mut types = TypeTable::new();
    let mut unit = optional_grid_unit(6, &mut types);
    let CollectionKernelPlan::GridReduce { rank, .. } = &mut unit.plan else {
        panic!("grid reduction fixture");
    };
    *rank = 2;
    unit.resources[0].version.shape = Some(vec![2, 3]);
    unit.resources[1].version.element_count = 2;
    unit.resources[1].version.shape = None;
    let coordinate_ty = unit.resources[1].version.element_ty;
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        Arc::new(
            ClosureEngine::new()
                .with_kernel("ka", |_| Ok(()))
                .with_kernel("ka_combine", |context| {
                    context.write(1, 0, &1_i32.to_le_bytes())?;
                    context.write(1, 4, &2_i32.to_le_bytes())
                }),
        ),
        NonZeroUsize::new(1).expect("one worker"),
    )));
    let session = DeviceSession::from_opened(
        registry
            .open_partitioned(
                DeviceSelection::Class(DeviceClass::Cpu),
                BudgetRequest::Declared(1 << 20),
                Some(NonZeroU32::new(1).expect("one worker")),
                NonZeroU32::new(1).expect("one partition"),
            )
            .expect("CPU runtime opens"),
    )
    .expect("session opens");
    let dispatcher = SessionKernelDispatcher::new(
        session,
        b"kernel void ka() {}\nkernel void ka_combine() {}".to_vec(),
        vec![unit],
        &types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_result_layouts(
        [(
            "ka".to_owned(),
            MirKernelResultLayout::tuple(coordinate_ty, 2),
        )]
        .into_iter()
        .collect(),
    );
    let mut args = [Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(vec![Value::Float(0.0); 6], vec![2, 3])
            .expect("rank-two source"),
    )))];
    let result = dispatcher
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("coordinate dispatch");
    assert_eq!(
        result,
        Some(Value::Tuple(vec![Value::Int(1), Value::Int(2)]))
    );
}

/// A non-empty optional float result rides the same payload cell: a `max`/`min`
/// extremum comes back as its value, not an index.
#[test]
fn a_non_empty_optional_float_grid_result_reaches_the_host() {
    use radix_device_core::backend::DeviceClass;
    use radix_device_core::policy::BudgetRequest;
    use radix_device_cpu::{ClosureEngine, CpuRuntime};
    use std::num::{NonZeroU32, NonZeroUsize};

    let mut types = TypeTable::new();
    let kernels = vec![optional_float_grid_unit(4, &mut types)];
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        Arc::new(
            ClosureEngine::new()
                .with_kernel("ka", |_| Ok(()))
                .with_kernel("ka_combine", |context| {
                    context.write(1, 0, &4.0_f32.to_le_bytes())
                }),
        ),
        NonZeroUsize::new(1).expect("one worker"),
    )));
    let session = DeviceSession::from_opened(
        registry
            .open_partitioned(
                DeviceSelection::Class(DeviceClass::Cpu),
                BudgetRequest::Declared(1 << 20),
                Some(NonZeroU32::new(1).expect("one worker")),
                NonZeroU32::new(1).expect("one partition"),
            )
            .expect("CPU runtime opens"),
    )
    .expect("session opens");
    let dispatcher = SessionKernelDispatcher::new(
        session,
        b"kernel void ka() {}\nkernel void ka_combine() {}".to_vec(),
        kernels,
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0, 2.0, 3.0, 4.0])];
    let result = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("the optional float grid reduction dispatches")
        .expect("the optional payload is a result");
    assert_eq!(result, Value::Float(4.0));
}

/// A run-time-empty source has no winner: the dispatcher answers the optional
/// result from the source extent without a launch, the same `none` the image's
/// empty-reduction fact carries.
#[test]
fn a_run_time_empty_optional_grid_result_answers_none_without_a_launch() {
    use crate::device::image::empty_reduction::{EmptyFallback, EmptyReduction};

    let mut types = TypeTable::new();
    let kernels = vec![optional_grid_unit(0, &mut types)];
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ka() {}\nkernel void ka_combine() {}".to_vec(),
        kernels,
        &types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_empty_reductions(
        [(
            "ka".to_owned(),
            EmptyReduction {
                output_resource: 1,
                element: 0,
                fallback: EmptyFallback::None,
            },
        )]
        .into_iter()
        .collect(),
    );
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(Vec::new(), vec![0]).expect("empty tensor"),
    )))];
    let result = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect("the empty optional grid reduction dispatches")
        .expect("its result is none");
    assert_eq!(result, Value::Nil);
    assert_eq!(dispatcher.borrow().receipt().runtime.launch_count, 0);
}

#[test]
fn class_field_overlap_is_refused_and_disjoint_slices_are_admitted() {
    use crate::device::image::ResourceSource;
    use radix::module::hir::DefId;
    use radix::module::lexer::Interner;
    use radix_mir::MirKernelResourceAccess;
    use radix_mir_values::dense::DenseStorage;

    let mut interner = Interner::new();
    let src_sym = interner.intern("src");
    let dst_sym = interner.intern("dst");

    let mut types = TypeTable::new();
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let mut unit = optional_grid_unit(2, &mut types);
    unit.resources.truncate(2);
    unit.resources[0].version.element_ty = f32_ty;
    unit.resources[1].version.element_ty = f32_ty;
    unit.resources[1].version.element_count = 2;
    unit.resources[1].version.shape = Some(vec![2]);
    unit.resources[1].access = MirKernelResourceAccess::ReadWrite;
    let kinds = vec![
        Ok(ElementKind {
            scalar: ScalarKind::F32,
            lanes: None,
        }),
        Ok(ElementKind {
            scalar: ScalarKind::F32,
            lanes: None,
        }),
    ];
    let sources = [
        Some(ResourceSource {
            param_index: 0,
            field: Some(src_sym),
        }),
        Some(ResourceSource {
            param_index: 0,
            field: Some(dst_sym),
        }),
    ];

    let backing =
        TensorValue::try_contiguous_typed(DenseStorage::F32(vec![1.0, 2.0, 3.0, 4.0]), vec![4])
            .expect("backing");
    let shared_rc = Rc::new(RefCell::new(backing.clone()));
    let same_struct = Value::Struct(
        DefId(1),
        Rc::new(RefCell::new(
            [
                (src_sym, Value::Tensor(Rc::clone(&shared_rc))),
                (dst_sym, Value::Tensor(Rc::clone(&shared_rc))),
            ]
            .into_iter()
            .collect(),
        )),
    );
    let error = refuse_written_overlap(
        &unit,
        &kinds,
        &[],
        &[same_struct],
        &[],
        Some(&sources),
        Span::default(),
    )
    .expect_err("written class field overlapping read class field must refuse");
    assert_eq!(error.issue, E_INVALID_ARGS);

    let mut first_half = backing.clone();
    first_half.shape = vec![2];
    first_half.strides = vec![1];
    first_half.offset = 0;
    let mut second_half = backing;
    second_half.shape = vec![2];
    second_half.strides = vec![1];
    second_half.offset = 2;
    let disjoint_struct = Value::Struct(
        DefId(1),
        Rc::new(RefCell::new(
            [
                (src_sym, Value::Tensor(Rc::new(RefCell::new(first_half)))),
                (dst_sym, Value::Tensor(Rc::new(RefCell::new(second_half)))),
            ]
            .into_iter()
            .collect(),
        )),
    );
    refuse_written_overlap(
        &unit,
        &kinds,
        &[],
        &[disjoint_struct],
        &[],
        Some(&sources),
        Span::default(),
    )
    .expect("disjoint slices inside the same class struct must be admitted");
}

#[test]
fn packed_slab_shares_refuse_before_any_write() {
    let mut session = session();
    let handle = session.alloc(8).expect("allocation");
    let original = [0xa5; 8];
    session.write(handle, 0, &original).expect("seed buffer");
    let packed = DenseCell::new(DenseStorage::packed_zeros(6, false, &[2, 5]).unwrap());
    let kind = ElementKind {
        scalar: ScalarKind::U32,
        lanes: None,
    };
    let mut timing = TransferTiming::default();
    let mut staging = 0;
    let error = upload_shares(
        &mut session,
        handle,
        kind,
        &packed,
        &[4, 4],
        Span::default(),
        &mut timing.write_api_ns,
        &mut staging,
    )
    .unwrap_err();
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert!(
        error
            .args
            .contains(&("reason".to_owned(), "packed_slab_shares_not_yet".to_owned()))
    );
    assert_eq!(session.read(handle, 0, 8).unwrap(), original);
    assert_eq!(staging, 0);
    assert_eq!(timing.write_api_ns, 0);

    let ordinary = DenseCell::new(DenseStorage::U32(vec![1, 2]));
    assert!(
        upload_shares(
            &mut session,
            handle,
            kind,
            &ordinary,
            &[4, 4],
            Span::default(),
            &mut timing.write_api_ns,
            &mut staging
        )
        .unwrap()
    );
    assert_eq!(
        session.read(handle, 0, 8).unwrap(),
        [1, 0, 0, 0, 2, 0, 0, 0]
    );
}

#[test]
fn packed_tensor_uploads_words_reads_back_and_binds_zero_words() {
    use crate::device::element::ScalarKind;
    let dispatcher = dispatcher();
    let mut dispatcher = dispatcher.borrow_mut();
    let kind = ElementKind {
        scalar: ScalarKind::PackedWord {
            bits: 6,
            signed: false,
        },
        lanes: None,
    };
    // Distinct nonzero words: a zero image cannot distinguish the word image
    // from an empty or wrongly sized staging buffer.
    let words = vec![0x1234_5678_u32, 0x0abc_def0];
    let expected = vec![0x78, 0x56, 0x34, 0x12, 0xf0, 0xde, 0xbc, 0x0a];
    let tensor = Rc::new(RefCell::new(
        TensorValue::packed_from_words_b32(6, false, &[2, 5], words).expect("packed tensor"),
    ));
    let (token, offset, span) = dispatcher
        .bind_tensor(&tensor, kind, Span::default())
        .expect("packed bind");
    assert_eq!((offset, span), (0, expected.len() as u64));
    let handle = match dispatcher.residency.get_resolved(token.0).unwrap().1 {
        Residency::Resident(state) => state.handle,
        Residency::Streamed(_) => panic!("packed bind is resident"),
    };
    assert_eq!(
        dispatcher
            .session
            .read(handle, 0, expected.len() as u64)
            .unwrap(),
        expected
    );
    // The upload is one typed transfer of the two-word image, not ten boxes.
    assert_eq!(dispatcher.transfers().uploads, 1);
    assert_eq!(dispatcher.transfers().typed_uploads, 1);
    assert_eq!(dispatcher.transfers().uploaded_bytes, 8);

    let mut replacement = expected.clone();
    replacement[0..4].copy_from_slice(&0x1777_8888u32.to_le_bytes());
    dispatcher.session.write(handle, 0, &replacement).unwrap();
    let len = tensor.borrow().data.len();
    assert!(dispatcher.download(token, 0..len).expect("packed download"));
    assert_eq!(
        tensor.borrow().data.to_bytes_le_be(false).unwrap(),
        &replacement[..]
    );
    assert!(
        dispatcher.download(token, 0..1).is_err(),
        "partial packed download refuses"
    );

    let empty = Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(
            DenseStorage::packed_zeros(6, false, &[2, 0]).unwrap(),
            vec![2, 0],
        )
        .expect("zero-word tensor"),
    ));
    let (_, offset, span) = dispatcher
        .bind_tensor(&empty, kind, Span::default())
        .expect("zero-word bind");
    assert_eq!((offset, span), (0, 0));
}

#[test]
fn packed_i40_backing_reads_whole_word_image_when_words_outnumber_elements() {
    use crate::device::element::ScalarKind;
    let dispatcher = dispatcher();
    let mut dispatcher = dispatcher.borrow_mut();
    let kind = ElementKind {
        scalar: ScalarKind::PackedWord {
            bits: 40,
            signed: true,
        },
        lanes: None,
    };
    // Eight one-column i40 rows: 2 words per row, so 16 words (64 bytes)
    // against only 8 host backing elements. The read request is in elements;
    // the transfer is the whole word image. Each row's second word keeps its
    // padding bits zero, so the image survives padding normalization.
    let mut words = Vec::new();
    for row in 0..8_u32 {
        words.push(0x0102_0300 | row);
        words.push(0x0000_0050 | row);
    }
    let mut expected = Vec::new();
    for word in &words {
        expected.extend_from_slice(&word.to_le_bytes());
    }
    assert_eq!(expected.len(), 64);
    let tensor = Rc::new(RefCell::new(
        TensorValue::packed_from_words_b32(40, true, &[8, 1], words).expect("packed tensor"),
    ));
    let (token, offset, span) = dispatcher
        .bind_tensor(&tensor, kind, Span::default())
        .expect("packed i40 bind");
    assert_eq!((offset, span), (0, 64));
    let handle = match dispatcher.residency.get_resolved(token.0).unwrap().1 {
        Residency::Resident(state) => state.handle,
        Residency::Streamed(_) => panic!("packed bind is resident"),
    };
    assert_eq!(
        dispatcher.session.read(handle, 0, 64).unwrap(),
        expected,
        "the upload is the whole little-endian word image"
    );
    let replacements: Vec<u32> = (0..16_u32)
        .map(|index| {
            if index % 2 == 0 {
                0xa5a5_0000 | index
            } else {
                0x0000_0033 | index
            }
        })
        .collect();
    let mut replacement_bytes = Vec::new();
    for word in &replacements {
        replacement_bytes.extend_from_slice(&word.to_le_bytes());
    }
    dispatcher
        .session
        .write(handle, 0, &replacement_bytes)
        .unwrap();
    let elements = tensor.borrow().data.len();
    assert_eq!(elements, 8, "host requests stay in backing elements");
    assert!(
        dispatcher
            .download(token, 0..elements)
            .expect("packed download")
    );
    assert_eq!(
        tensor.borrow().data.to_bytes_le_be(false).unwrap(),
        replacement_bytes,
        "the whole word image lands in the packed backing"
    );
    assert_eq!(dispatcher.transfers().downloaded_bytes, 64);
}

#[test]
fn packed_tensor_binding_checks_row_geometry() {
    let dispatcher = dispatcher();
    let mut dispatcher = dispatcher.borrow_mut();
    let kind = ElementKind {
        scalar: ScalarKind::PackedWord {
            bits: 6,
            signed: false,
        },
        lanes: None,
    };
    let backing = DenseStorage::packed_zeros(6, false, &[2, 4]).unwrap();
    let mismatched = Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(backing, vec![1, 8]).unwrap(),
    ));
    let error = dispatcher
        .bind_tensor(&mismatched, kind, Span::default())
        .expect_err("equal-sized packed rows must not be reinterpreted");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(
        error.arg("reason"),
        Some("packed_tensor_row_geometry_not_supported")
    );
    assert_eq!(dispatcher.transfers().uploads, 0);

    let matching = Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(
            DenseStorage::packed_zeros(6, false, &[2, 4]).unwrap(),
            vec![1, 2, 4],
        )
        .unwrap(),
    ));
    let (_, offset, span) = dispatcher
        .bind_tensor(&matching, kind, Span::default())
        .expect("matching packed rows bind");
    assert_eq!((offset, span), (0, 8));

    let empty = Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(
            DenseStorage::packed_zeros(6, false, &[0, 4]).unwrap(),
            vec![0, 8],
        )
        .unwrap(),
    ));
    let (_, offset, span) = dispatcher
        .bind_tensor(&empty, kind, Span::default())
        .expect("empty packed rows have no element positions");
    assert_eq!((offset, span), (0, 0));
}

#[test]
fn packed_write_resources_refuse_and_packed_views_must_start_at_zero() {
    use crate::device::element::ScalarKind;
    use radix_mir::MirKernelResourceAccess::Write;

    // A Write resource whose element is packed refuses before any upload or launch.
    let mut types = TypeTable::new();
    let packed_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6)));
    let mut write_unit = unit(KA, "ka", &mut types);
    write_unit.resources.truncate(1);
    write_unit.resources[0].version.element_ty = packed_ty;
    write_unit.resources[0].version.element_count = 10;
    write_unit.resources[0].version.shape = Some(vec![2, 5]);
    write_unit.resources[0].access = Write;
    let write_dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ka() {}".to_vec(),
        vec![write_unit],
        &types,
    )
    .expect("dispatcher");
    let hook: ResidencyHook = write_dispatcher.clone();
    let packed = Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(
            DenseStorage::packed_zeros(6, false, &[2, 5]).unwrap(),
            vec![2, 5],
        )
        .expect("packed tensor"),
    )));
    let mut args = [packed];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("a packed write resource refuses");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert!(
        error
            .args
            .contains(&("code".to_owned(), "SEM008".to_owned())),
        "the refusal names the semantic rule: {:?}",
        error.args
    );
    assert_eq!(
        error.arg("reason"),
        Some("packed_tensor_write_not_supported")
    );
    assert_eq!(write_dispatcher.borrow().transfers().uploads, 0);
    assert!(write_dispatcher.borrow().launch_log().is_empty());

    // A packed view is only bindable when it starts at element zero.
    let dispatcher = dispatcher();
    let mut view = TensorValue::try_contiguous_typed(
        DenseStorage::packed_zeros(6, false, &[4, 5]).unwrap(),
        vec![4, 5],
    )
    .expect("packed tensor");
    view.offset = 5;
    let kind = ElementKind {
        scalar: ScalarKind::PackedWord {
            bits: 6,
            signed: false,
        },
        lanes: None,
    };
    let error = dispatcher
        .borrow_mut()
        .bind_tensor(&Rc::new(RefCell::new(view)), kind, Span::default())
        .expect_err("a packed view offset refuses");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(
        error.arg("reason"),
        Some("packed_tensor_view_offset_not_supported")
    );
}

#[test]
fn zero_elements_do_not_share_vector_lanes_and_refuse_packed_empty() {
    use crate::device::element::ScalarKind;

    for scalar in [ScalarKind::I8, ScalarKind::F16, ScalarKind::Bf16] {
        let kind = ElementKind {
            scalar,
            lanes: Some(2),
        };
        let values = zero_elements(kind, 2).expect("vector zeros");
        let (Value::Vector(first), Value::Vector(second)) = (&values[0], &values[1]) else {
            panic!("expected vector elements");
        };
        first.borrow_mut()[0] = Value::Int(7);
        assert!(match &second.borrow()[0] {
            Value::Int(value) => *value == 0,
            Value::Float(value) => *value == 0.0,
            _ => false,
        });
    }
    let packed = ElementKind {
        scalar: ScalarKind::PackedWord {
            bits: 6,
            signed: false,
        },
        lanes: None,
    };
    assert!(zero_elements(packed, 0).is_err());
    assert!(zero_elements(packed, 2).is_err());
}

#[test]
fn flush_retires_the_call_tag_of_committed_launches() {
    let dispatcher = dispatcher();
    let hook: ResidencyHook = dispatcher.clone();
    // A retained session keeps running after each flush, so stale tags would accumulate.
    dispatcher.borrow_mut().set_retain_session(true);
    let mut args = [host_tensor([1.0; 4]), host_tensor([2.0; 4])];
    {
        let mut dispatcher = hook.borrow_mut();
        dispatcher.set_call_ordinal(Some(1));
        dispatcher
            .dispatch(KA, &mut args, Span::default())
            .expect("kernel A");
        dispatcher.set_call_ordinal(None);
    }
    assert_eq!(
        dispatcher.borrow().retained_call_count(),
        1,
        "the tagged launch is remembered until its work is committed"
    );

    dispatcher.borrow_mut().flush().expect("flush");

    assert_eq!(
        dispatcher.borrow().retained_call_count(),
        0,
        "a flush sync commits the launch, so its call tag cannot be reported again"
    );
}

#[test]
fn sync_and_defer_faults_retires_the_call_tag_of_committed_launches() {
    let dispatcher = dispatcher();
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4]), host_tensor([2.0; 4])];
    {
        let mut dispatcher = hook.borrow_mut();
        dispatcher.set_call_ordinal(Some(2));
        dispatcher
            .dispatch(KA, &mut args, Span::default())
            .expect("kernel A");
        dispatcher.set_call_ordinal(None);
    }
    assert_eq!(dispatcher.borrow().retained_call_count(), 1);

    dispatcher.borrow_mut().sync_and_defer_faults();

    assert_eq!(
        dispatcher.borrow().retained_call_count(),
        0,
        "a mid-step sync retires the launch tags it committed"
    );
}

/// An optional tuple result (`tuple<i32, i32> ∪ none`, a rank-2 arg reduction) shapes its
/// payload as a tuple; the empty reduction's `none` must pass that contract unchanged.
#[test]
fn session_dispatch_optional_tuple_result_passes_none_and_tuple_payloads() {
    let mut types = TypeTable::new();
    let kernel = unit(KA, "argmax", &mut types);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void argmax() {}".to_vec(),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_return_shapes(BTreeMap::from([(
        KA,
        FunctionReturnShape::OptionalTuple { arity: 2 },
    )]));
    let shaped = |result: Option<Value>| {
        dispatcher
            .borrow()
            .shape_function_result(KA, result, Span::default())
            .expect("optional tuple result shapes its payload")
    };
    assert!(matches!(shaped(Some(Value::Nil)), Some(Value::Nil)));
    let tuple = shaped(Some(Value::Tuple(vec![Value::Int(0), Value::Int(1)])));
    assert!(
        matches!(&tuple, Some(Value::Tuple(elements)) if elements.len() == 2),
        "the dispatched coordinates keep the declared tuple shape"
    );
    dispatcher.borrow_mut().set_return_shapes(BTreeMap::from([(
        KA,
        FunctionReturnShape::Tuple { arity: 2 },
    )]));
    assert!(
        dispatcher
            .borrow()
            .shape_function_result(KA, Some(Value::Nil), Span::default())
            .is_err()
    );
}

#[test]
fn bool_scalar_dispatch_binds_both_values() {
    for flag in [false, true] {
        let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut driver = fake_driver();
        driver.capture_launches(captured.clone());
        let mut types = TypeTable::new();
        let mut kernel = scalar_bound_unit(&mut types);
        kernel.resources[1].version.element_ty =
            MirType::semantic(types.primitive(Primitive::Bool));
        let dispatcher = SessionKernelDispatcher::new(
            session_over(driver),
            b"kernel void ka() {}".to_vec(),
            vec![kernel],
            &types,
        )
        .expect("dispatcher");
        let hook: ResidencyHook = dispatcher.clone();
        let mut args = [
            host_tensor([1.0; 4]),
            Value::Bool(flag),
            host_tensor([2.0; 4]),
        ];
        hook.borrow_mut()
            .dispatch(KA, &mut args, Span::default())
            .expect("bool dispatch");
        dispatcher.borrow_mut().flush().expect("flush");
        assert_eq!(
            captured.lock().expect("launches").as_slice(),
            &[vec![
                FakeLaunchArg::Buffer,
                FakeLaunchArg::Bytes(vec![u8::from(flag)]),
                FakeLaunchArg::Buffer,
            ]]
        );
    }
}

#[test]
fn virtual_result_presence_decodes_only_canonical_u32_values() {
    let span = Span::default();
    assert!(!decode_device_presence(&0_u32.to_le_bytes(), span).expect("absent"));
    assert!(decode_device_presence(&1_u32.to_le_bytes(), span).expect("present"));
    assert!(decode_device_presence(&2_u32.to_le_bytes(), span).is_err());
    assert!(decode_device_presence(&[1, 0], span).is_err());
}

#[test]
fn virtual_result_presence_binding_requires_named_writable_u32() {
    use radix_kir::{Access, Binding, BindingSource, BoundParam, ScalarType};
    let binding = |name, scalar, access| Binding {
        slot: 0,
        source: BindingSource::Param(BoundParam::buffer(name, scalar, access)),
    };
    let name = "virtual_result_presence";
    assert!(is_presence_binding(
        &binding(name, ScalarType::U32, Access::Write),
        name
    ));
    assert!(is_presence_binding(
        &binding(name, ScalarType::U32, Access::ReadWrite),
        name
    ));
    assert!(!is_presence_binding(
        &binding(name, ScalarType::U32, Access::Read),
        name
    ));
    assert!(!is_presence_binding(
        &binding(name, ScalarType::I32, Access::Write),
        name
    ));
    assert!(!is_presence_binding(
        &binding("other", ScalarType::U32, Access::Write),
        name
    ));
}

#[test]
fn grid_empty_domain_uses_virtual_extents_or_tensor_shape() {
    let mut types = TypeTable::new();
    let mut unit = optional_grid_unit(3, &mut types);
    assert!(!grid_source_empty(&unit.plan, &[vec![3]]));
    assert!(grid_source_empty(&unit.plan, &[vec![0]]));
    let CollectionKernelPlan::GridReduce {
        source_resource,
        virtual_extents,
        ..
    } = &mut unit.plan
    else {
        panic!("grid reduction fixture");
    };
    *source_resource = None;
    *virtual_extents = Some(vec![2, 0]);
    assert!(grid_source_empty(&unit.plan, &[vec![3]]));
    let CollectionKernelPlan::GridReduce {
        virtual_extents, ..
    } = &mut unit.plan
    else {
        panic!("grid reduction fixture");
    };
    *virtual_extents = Some(vec![2, 3]);
    assert!(!grid_source_empty(&unit.plan, &[vec![0]]));
}

#[test]
fn absent_virtual_result_does_not_read_the_payload() {
    use radix_mir::abi::{MirKernelResultLayout, ResultPresence};

    let mut types = TypeTable::new();
    let unit = optional_grid_unit(3, &mut types);
    let result_ty = unit.resources[1].version.element_ty;
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ka() {}\nkernel void ka_combine() {}".to_vec(),
        vec![unit.clone()],
        &types,
    )
    .expect("dispatcher");
    let mut d = dispatcher.borrow_mut();
    d.set_result_layouts(
        [(
            "ka".to_owned(),
            MirKernelResultLayout::optional(result_ty, ResultPresence::DeviceCell),
        )]
        .into_iter()
        .collect(),
    );
    let presence = d.session.alloc(4).expect("presence cell");
    d.session
        .write(presence, 0, &0_u32.to_le_bytes())
        .expect("write absence");
    d.kir_result_presence = Some(presence);
    let hook = d.hook(Span::default()).expect("residency hook");
    let payload =
        TensorValue::try_contiguous(vec![Value::Int(123)], vec![]).expect("scalar payload");
    // No residency entry exists for this token: reading the payload would fail.
    let result = d
        .finish_dispatch(
            &unit,
            &[],
            Vec::new(),
            vec![(DeviceToken(u64::MAX), payload)],
            hook,
            Span::default(),
        )
        .expect("absent result");
    assert_eq!(result, Some(Value::Nil));
}

#[test]
fn absent_nonoptional_virtual_extremum_fails_closed() {
    use radix_mir::abi::MirKernelResultLayout;

    let mut types = TypeTable::new();
    let unit = optional_grid_unit(3, &mut types);
    let result_ty = unit.resources[1].version.element_ty;
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ka() {}\nkernel void ka_combine() {}".to_vec(),
        vec![unit.clone()],
        &types,
    )
    .expect("dispatcher");
    let mut d = dispatcher.borrow_mut();
    d.set_result_layouts(
        [("ka".to_owned(), MirKernelResultLayout::scalar(result_ty))]
            .into_iter()
            .collect(),
    );
    let presence = d.session.alloc(4).expect("presence cell");
    d.session
        .write(presence, 0, &0_u32.to_le_bytes())
        .expect("write absence");
    d.kir_result_presence = Some(presence);
    let hook = d.hook(Span::default()).expect("residency hook");
    let payload =
        TensorValue::try_contiguous(vec![Value::Int(123)], vec![]).expect("scalar payload");
    let error = d
        .finish_dispatch(
            &unit,
            &[],
            Vec::new(),
            vec![(DeviceToken(u64::MAX), payload)],
            hook,
            Span::default(),
        )
        .expect_err("no fabricated extremum");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED_NOT_YET);
}

#[test]
fn empty_virtual_grid_reductions_return_existing_identities_without_launch() {
    use crate::device::image::empty_reduction::{EmptyFallback, EmptyReduction};

    for (fallback, expected, boolean) in [
        (EmptyFallback::Int(0), Value::Int(0), false),
        (EmptyFallback::Int(1), Value::Int(1), false),
        (EmptyFallback::Bool(true), Value::Bool(true), true),
        (EmptyFallback::Bool(false), Value::Bool(false), true),
    ] {
        let mut types = TypeTable::new();
        let mut unit = optional_grid_unit(3, &mut types);
        unit.resources.remove(0);
        if boolean {
            unit.resources[0].version.element_ty =
                MirType::semantic(types.primitive(Primitive::Bool));
        }
        let CollectionKernelPlan::GridReduce {
            source_resource,
            virtual_extents,
            ..
        } = &mut unit.plan
        else {
            panic!("grid reduction fixture");
        };
        *source_resource = None;
        *virtual_extents = Some(vec![0]);
        let dispatcher = SessionKernelDispatcher::new(
            session(),
            b"kernel void ka() {}\nkernel void ka_combine() {}".to_vec(),
            vec![unit],
            &types,
        )
        .expect("dispatcher");
        dispatcher.borrow_mut().set_empty_reductions(
            [(
                "ka".to_owned(),
                EmptyReduction {
                    output_resource: 0,
                    element: 0,
                    fallback,
                },
            )]
            .into_iter()
            .collect(),
        );
        let result = dispatcher
            .borrow_mut()
            .dispatch(KA, &mut [], Span::default())
            .expect("empty virtual reduction");
        assert_eq!(result, Some(expected));
        assert_eq!(dispatcher.borrow().receipt().runtime.launch_count, 0);
    }
}

#[test]
fn present_nonoptional_virtual_result_allows_no_fresh_output() {
    let mut types = TypeTable::new();
    let unit = optional_grid_unit(3, &mut types);
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        b"kernel void ka() {}\nkernel void ka_combine() {}".to_vec(),
        vec![unit.clone()],
        &types,
    )
    .expect("dispatcher");
    let mut d = dispatcher.borrow_mut();
    let presence = d.session.alloc(4).expect("presence cell");
    d.session
        .write(presence, 0, &1_u32.to_le_bytes())
        .expect("write presence");
    d.kir_result_presence = Some(presence);
    let hook = d.hook(Span::default()).expect("residency hook");
    let result = d
        .finish_dispatch(&unit, &[], Vec::new(), Vec::new(), hook, Span::default())
        .expect("present statement result");
    assert_eq!(result, None);
}
