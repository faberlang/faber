//! G15-2: host upload/download of vector-element tensors in the dispatcher.
//! A `tensor<vector<f32, size W>>` element is W lanes stored contiguously (lane 0
//! first), stride `W * 4` bytes. Driven against `MetalRuntime<FakeMetalDriver>`.

use super::*;
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_metal::{FakeMetalDriver, MetalDeviceInfo, MetalRuntime};
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::MirType;
use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
use radix_mir::layout::MirTensorStorageLayout;
use radix_types::IndexExpr;

const K: MirFunctionId = MirFunctionId(1);

fn session() -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(FakeMetalDriver::with_devices(
        vec![MetalDeviceInfo {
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
        }],
    ))));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(4096),
    )
    .expect("fake metal session")
}

fn vector_ty(types: &mut TypeTable, width: u64) -> radix_types::TypeId {
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let width = types.intern_index(IndexExpr::Literal(width));
    types.intern(Type::Vector(f32_ty, width))
}

/// Kernel `k(read) -> write` over a `tensor<vector<f32, size width>, [3, 2]>`.
fn unit(types: &mut TypeTable, width: u64) -> KernelUnit {
    let element_ty = MirType::semantic(vector_ty(types, width));
    // Resource 0 is the uploaded read; resource 1 is a fresh written output
    // (the launch geometry needs a written resource).
    let resource = |index: u32, access: MirKernelResourceAccess| DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(index),
            name: format!("b{index}"),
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
            element_ty,
            element_count: 6,
            shape: Some(vec![3, 2]),
            reduced_projection: None,
        },
        binding: Binding {
            group: 0,
            binding: index,
        },
        access,
    };
    KernelUnit {
        function: K,
        entry: "k".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![
            resource(0, MirKernelResourceAccess::Read),
            resource(1, MirKernelResourceAccess::Write),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

fn dispatcher(width: u64) -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = TypeTable::new();
    let kernels = vec![unit(&mut types, width)];
    SessionKernelDispatcher::new(session(), b"kernel void k() {}".to_vec(), kernels, &types)
        .expect("dispatcher")
}

fn lane_value(element: usize, lane: usize) -> f64 {
    // Exactly representable in f32.
    (element * 10 + lane) as f64 + 0.5
}

fn vector_tensor(width: usize) -> Rc<RefCell<TensorValue>> {
    let data = (0..6)
        .map(|e| {
            let lanes = (0..width).map(|l| Value::Float(lane_value(e, l))).collect();
            Value::Vector(Rc::new(RefCell::new(lanes)))
        })
        .collect();
    Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, vec![3, 2]).expect("tensor"),
    ))
}

fn lanes_of(value: &Value) -> Vec<f64> {
    let Value::Vector(lanes) = value else {
        panic!("expected a vector element, got {value:?}")
    };
    lanes
        .borrow()
        .iter()
        .map(|lane| match lane {
            Value::Float(v) => *v,
            other => panic!("expected a float lane, got {other:?}"),
        })
        .collect()
}

/// Upload `tensor` through a dispatch, then clobber the host copy (without
/// marking it written) so a download must restore it.
fn upload(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    tensor: &Rc<RefCell<TensorValue>>,
    width: usize,
) -> DeviceToken {
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [Value::Tensor(Rc::clone(tensor))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch");
    dispatcher.borrow_mut().flush().expect("flush");
    let backing = tensor.borrow().data.clone();
    for index in 0..backing.len() {
        let poison = Value::Vector(Rc::new(RefCell::new(vec![Value::Float(-1.0); width])));
        assert!(backing.set(index, &poison));
    }
    tensor
        .borrow()
        .device_residency()
        .expect("device resident")
        .0
}

fn round_trip(width: usize, element_bytes: u64) {
    let d = dispatcher(width as u64);
    let tensor = vector_tensor(width);
    let token = upload(&d, &tensor, width);
    assert_eq!(d.borrow().transfers().uploads, 1);

    let hook: ResidencyHook = d.clone();
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 6 })
        .expect("download");
    let stats = d.borrow().transfers();
    assert_eq!((stats.downloads, stats.downloaded_elements), (1, 6));
    for (e, value) in tensor.borrow().data.to_values().iter().enumerate() {
        let expected: Vec<f64> = (0..width).map(|l| lane_value(e, l)).collect();
        assert_eq!(lanes_of(value), expected, "element {e}");
    }
    // The binding span uses the element's byte size, not the scalar size.
    let d = d.borrow();
    let Some(Residency::Resident(state)) = d.residency.get(token.0) else {
        panic!("live resident buffer")
    };
    assert_eq!(state.len, 6);
    assert_eq!(state.kind.width() as u64, element_bytes);
}

#[test]
fn g15_host_vec4_f32_round_trips_every_lane() {
    round_trip(4, 16);
}

#[test]
fn g15_host_vec2_f32_round_trips() {
    round_trip(2, 8);
}

#[test]
fn g15_host_ranged_read_downloads_one_element_of_sixteen_bytes() {
    let d = dispatcher(4);
    let tensor = vector_tensor(4);
    let token = upload(&d, &tensor, 4);
    let hook: ResidencyHook = d.clone();
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 3, end: 4 })
        .expect("ranged download");
    let stats = d.borrow().transfers();
    assert_eq!((stats.downloads, stats.downloaded_elements), (1, 1));
    let data = tensor.borrow();
    let data = data.data.to_values();
    assert_eq!(
        lanes_of(&data[3]),
        (0..4).map(|l| lane_value(3, l)).collect::<Vec<_>>()
    );
    assert_eq!(
        lanes_of(&data[2]),
        vec![-1.0; 4],
        "neighbours were not downloaded"
    );
    assert_eq!(
        lanes_of(&data[4]),
        vec![-1.0; 4],
        "neighbours were not downloaded"
    );
    // One element is 16 bytes (not the 4-byte scalar), so the ranged read
    // fetched exactly 16 bytes of the 6 * 16 byte buffer.
    let d = d.borrow();
    let Some(Residency::Resident(state)) = d.residency.get(token.0) else {
        panic!("live resident buffer")
    };
    assert_eq!(state.kind.width(), 16);
}

#[test]
fn g15_fresh_vector_output_defers_host_storage_and_tracks_ranged_readback() {
    use std::mem::size_of;

    let d = dispatcher(2);
    let input = vector_tensor(2);
    let hook: ResidencyHook = d.clone();
    let mut args = [Value::Tensor(Rc::clone(&input))];
    let result = hook
        .borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch")
        .expect("fresh output");
    let Value::Tensor(output) = result else {
        panic!("expected output tensor")
    };
    d.borrow_mut().flush().expect("flush output launch");

    let backing = output.borrow().data.clone();
    assert_eq!(backing.backing_bytes(), 0, "fresh vec2 has no host arrays");
    assert_eq!(d.borrow().receipt().host_fresh_output_bytes, 0);
    let Value::Vector(first) = backing.get(0).expect("synthesized zero") else {
        panic!("expected vector")
    };
    let Value::Vector(second) = backing.get(1).expect("another synthesized zero") else {
        panic!("expected vector")
    };
    assert!(
        !Rc::ptr_eq(&first, &second),
        "zero vectors do not alias each other"
    );
    first.borrow_mut()[0] = Value::Float(99.0);
    assert_eq!(
        lanes_of(&backing.get(0).expect("independent zero")),
        vec![0.0; 2]
    );
    assert_eq!(
        lanes_of(&input.borrow().data.get(0).expect("input stays intact")),
        (0..2).map(|lane| lane_value(0, lane)).collect::<Vec<_>>(),
        "fresh output storage does not alias its input"
    );

    // Seed known nonzero device bytes so this fresh output proves a ranged
    // readback, followed by a separate read of an untouched neighbor.
    let token = output
        .borrow()
        .device_residency()
        .expect("resident output")
        .0;
    let handle = match d.borrow().residency.get(token.0) {
        Some(Residency::Resident(state)) => state.handle,
        Some(Residency::Streamed(_)) | None => panic!("live resident buffer"),
    };
    let bytes: Vec<u8> = (0..6)
        .flat_map(|element| {
            (0..2).flat_map(move |lane| (lane_value(element, lane) as f32).to_le_bytes())
        })
        .collect();
    d.borrow_mut()
        .session
        .write(handle, 0, &bytes)
        .expect("seed output bytes");

    assert_eq!(
        lanes_of(&output.borrow().value_at(2).expect("read element 2")),
        (0..2).map(|lane| lane_value(2, lane)).collect::<Vec<_>>()
    );
    let lane_backing_bytes = 6 * (1 + 2) * size_of::<Value>();
    assert_eq!(backing.backing_bytes(), lane_backing_bytes);
    assert_eq!(
        d.borrow().receipt().host_fresh_output_bytes,
        lane_backing_bytes as u64,
        "vector arrays are included in fresh-output accounting"
    );
    assert_eq!(
        lanes_of(
            &output
                .borrow()
                .value_at(3)
                .expect("read untouched neighbor")
        ),
        (0..2).map(|lane| lane_value(3, lane)).collect::<Vec<_>>()
    );
    let transfers = d.borrow().transfers();
    assert_eq!((transfers.downloads, transfers.downloaded_elements), (2, 2));
    assert_eq!(transfers.downloaded_bytes, 2 * 2 * size_of::<f32>() as u64);
    assert!(
        d.borrow().peak_host_transfer_staging_bytes
            >= 2 * size_of::<f32>() + 3 * size_of::<Value>(),
        "vector decode staging includes the outer element and lane arrays"
    );
    assert_eq!(
        d.borrow().receipt().host_fresh_output_bytes,
        lane_backing_bytes as u64
    );

    // A host mutation first completes the stale ranges, then the next launch
    // uploads the mutated vector backing instead of reusing its old device data.
    let changed = Value::Vector(Rc::new(RefCell::new(vec![
        Value::Float(123.5),
        Value::Float(-45.25),
    ])));
    assert!(output.borrow().set_value_at(2, changed).is_some());
    let mut args = [Value::Tensor(Rc::clone(&output))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch after host mutation")
        .expect("second fresh output");
    d.borrow_mut().flush().expect("flush re-upload");
    let transfers = d.borrow().transfers();
    assert_eq!(transfers.uploads, 2, "host mutation causes re-upload");
    assert_eq!(
        transfers.uploaded_bytes,
        2 * 6 * 2 * size_of::<f32>() as u64
    );
}

#[test]
fn g15_fresh_vec2_and_vec4_outputs_start_without_host_storage() {
    for width in [2, 4] {
        let d = dispatcher(width as u64);
        let input = vector_tensor(width);
        let hook: ResidencyHook = d.clone();
        let mut args = [Value::Tensor(Rc::clone(&input))];
        let result = hook
            .borrow_mut()
            .dispatch(K, &mut args, Span::default())
            .expect("dispatch")
            .expect("fresh output");
        let Value::Tensor(output) = result else {
            panic!("expected output tensor")
        };
        d.borrow_mut().flush().expect("flush output launch");

        let output_data = output.borrow().data.clone();
        assert_eq!(output_data.backing_bytes(), 0, "vec{width} output");
        assert_eq!(d.borrow().receipt().host_fresh_output_bytes, 0);
        let Value::Vector(output_lanes) = output_data.get(0).expect("zero output") else {
            panic!("expected vector")
        };
        assert_eq!(
            output_lanes.borrow().as_slice(),
            vec![Value::Float(0.0); width].as_slice()
        );
        output_lanes.borrow_mut()[0] = Value::Float(99.0);
        assert_eq!(
            lanes_of(&output_data.get(0).expect("independent zero")),
            vec![0.0; width],
            "synthesized output vectors are not stored"
        );
        assert_eq!(
            lanes_of(&input.borrow().data.get(0).expect("input")),
            (0..width)
                .map(|lane| lane_value(0, lane))
                .collect::<Vec<_>>(),
            "fresh output does not alias its input"
        );
    }
}

#[test]
fn g15_host_vec3_is_refused_by_name_with_the_width() {
    let mut types = TypeTable::new();
    let ty = vector_ty(&mut types, 3);
    let unsupported = ElementKind::of(&types, ty).expect_err("width 3 is refused");
    assert_eq!(unsupported.vector_width, Some(3));

    let d = dispatcher(3);
    let tensor = vector_tensor(3);
    let hook: ResidencyHook = d.clone();
    let mut args = [Value::Tensor(Rc::clone(&tensor))];
    let error = hook
        .borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect_err("dispatch over a width-3 element fails closed");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert!(
        error
            .args
            .contains(&("vector_width".to_owned(), "3".to_owned())),
        "{:?}",
        error.args
    );
    assert_eq!(d.borrow().transfers().uploads, 0, "no upload");
}

#[test]
fn g15_host_scalar_element_layout_is_unchanged() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let kind = ElementKind::of(&types, f32_ty).expect("f32 scalar");
    assert_eq!((kind.lanes, kind.width()), (None, 4));
    let values = [Value::Float(1.5), Value::Float(-2.0)];
    let mut bytes = Vec::new();
    kind.encode(&values, &mut bytes).expect("encode");
    assert_eq!(
        bytes,
        [1.5_f32.to_le_bytes(), (-2.0_f32).to_le_bytes()].concat()
    );
    assert!(
        matches!(kind.decode(&bytes).expect("decodes")[..], [Value::Float(a), Value::Float(b)] if a == 1.5 && b == -2.0)
    );
    // A vector value against a scalar kind still fails closed.
    let lanes = Value::Vector(Rc::new(RefCell::new(vec![Value::Float(1.0)])));
    assert!(kind.encode(&[lanes], &mut Vec::new()).is_none());
}
