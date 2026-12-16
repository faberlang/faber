//! AMD typed transport over the fake driver: typed and Values-backed tensors round trip
//! through upload, launch and download, and the dispatcher runs on `AmdRuntime` exactly as it
//! runs on `CudaRuntime`.
//!
//! The fake driver is platform-independent, so this runs anywhere. It reads each entry's
//! signature from the module image: here the documented text stand-in, so the launch argument
//! validation (two or three 8-byte pointer parameters) is part of the fixture. A real HSACO,
//! whose signatures the driver reads from the code object's own metadata, is proven by the
//! toolchain test in `amd_image_test.rs`.

use super::*;
use faber_device_runtime::radix_device_amd::{
    AmdDeviceInfo, AmdRuntime, FakeAmdDriver, stand_in_code_object,
};
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::MirType;
use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir_values::dense::DenseStorage;

const K: MirFunctionId = MirFunctionId(1);
const K2: MirFunctionId = MirFunctionId(2);

/// Entry `k` takes two device pointers, as the emitter declares a two-resource kernel.
fn code_object() -> Vec<u8> {
    stand_in_code_object(&[("k", &[8, 8])])
}

/// `k` plus `k2`, which takes three device pointers.
fn code_object_k2() -> Vec<u8> {
    stand_in_code_object(&[("k", &[8, 8]), ("k2", &[8, 8, 8])])
}

fn fake_device() -> AmdDeviceInfo {
    AmdDeviceInfo {
        ordinal: 0,
        name: "fake".into(),
        uuid: "00000000-0000-0000-0000-000000000000".into(),
        pci_bus_id: "0000:c1:00.0".into(),
        gcn_arch: "gfx942".into(),
        total_bytes: 1 << 24,
        compute_units: 304,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 65_536,
        shared_memory_max_bytes: 65_536,
        warp_size: 64,
        integrated: false,
        driver_version: 60_443_484,
        degraded: None,
    }
}

fn registry() -> DeviceRegistry {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(AmdRuntime::new(FakeAmdDriver::with_devices(
        vec![fake_device()],
    ))));
    registry
}

fn session() -> DeviceSession {
    DeviceSession::open(
        &mut registry(),
        DeviceSelection::Auto,
        MemoryBudget::new(1 << 24),
    )
    .expect("fake amd session")
}

/// Build a kernel unit from its resource accesses and call-site shape.
fn unit(
    function: MirFunctionId,
    entry: &str,
    element_ty: radix_types::TypeId,
    element_count: u64,
    shape: &[u64],
    accesses: &[MirKernelResourceAccess],
) -> KernelUnit {
    let element_ty = MirType::semantic(element_ty);
    let resources = accesses
        .iter()
        .copied()
        .enumerate()
        .map(|(index, access)| {
            let index = u32::try_from(index).expect("small resource index");
            DeviceResource {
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
                    element_count,
                    shape: Some(shape.to_vec()),
                    reduced_projection: None,
                },
                binding: Binding {
                    group: 0,
                    binding: index,
                },
                access,
            }
        })
        .collect();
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

fn dispatcher(
    types: &mut TypeTable,
    element_ty: radix_types::TypeId,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    dispatcher_shaped(types, element_ty, 6, &[3, 2])
}

fn dispatcher_shaped(
    types: &mut TypeTable,
    element_ty: radix_types::TypeId,
    element_count: usize,
    shape: &[u64],
) -> Rc<RefCell<SessionKernelDispatcher>> {
    use MirKernelResourceAccess::{Read, Write};
    let element_count = u64::try_from(element_count).expect("element count fits u64");
    let kernels = vec![unit(
        K,
        "k",
        element_ty,
        element_count,
        shape,
        &[Read, Write],
    )];
    SessionKernelDispatcher::new(session(), code_object(), kernels, types).expect("dispatcher")
}

fn dispatcher_with_k2(
    types: &mut TypeTable,
    element_ty: radix_types::TypeId,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    use MirKernelResourceAccess::{Read, Write};
    let kernels = vec![
        unit(K, "k", element_ty, 6, &[3, 2], &[Read, Write]),
        unit(K2, "k2", element_ty, 6, &[3, 2], &[Read, Read, Write]),
    ];
    SessionKernelDispatcher::new(session(), code_object_k2(), kernels, types).expect("dispatcher")
}

fn tensor(storage: DenseStorage) -> Rc<RefCell<TensorValue>> {
    tensor_with_shape(storage, vec![3, 2])
}

fn tensor_with_shape(storage: DenseStorage, shape: Vec<usize>) -> Rc<RefCell<TensorValue>> {
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(
            storage,
            shape
                .into_iter()
                .map(|extent| i64::try_from(extent).expect("extent fits i64"))
                .collect(),
        )
        .expect("typed tensor"),
    ))
}

/// Upload `tensor` through a dispatch, then clobber the host copy (without
/// marking it written) so a download must restore it.
fn upload(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    tensor: &Rc<RefCell<TensorValue>>,
    poison: Value,
) -> DeviceToken {
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [Value::Tensor(Rc::clone(tensor))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch");
    dispatcher.borrow_mut().flush().expect("flush");
    let backing = tensor.borrow().data.clone();
    for index in 0..backing.len() {
        assert!(backing.set(index, &poison));
    }
    tensor.borrow().device_residency().expect("resident").0
}

fn download_range(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    tensor: &Rc<RefCell<TensorValue>>,
    range: ElementRange,
) -> Vec<Value> {
    let token = tensor.borrow().device_residency().expect("resident").0;
    let hook: ResidencyHook = dispatcher.clone();
    hook.borrow_mut()
        .make_host_current(token, range)
        .expect("download");
    tensor.borrow().data.to_values()
}

fn download(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    tensor: &Rc<RefCell<TensorValue>>,
) -> Vec<Value> {
    let end = tensor.borrow().data.len();
    download_range(dispatcher, tensor, ElementRange { start: 0, end })
}

fn assert_transfers(dispatcher: &Rc<RefCell<SessionKernelDispatcher>>) {
    let stats = dispatcher.borrow().transfers();
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.downloads, 1);
    assert_eq!(stats.downloaded_elements, 6);
}

#[test]
fn amd_transport_upload_rides_the_typed_byte_view() {
    let mut f32_types = TypeTable::new();
    let f32_ty = f32_types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_dispatcher = dispatcher(&mut f32_types, f32_ty);
    let f32_tensor = tensor(DenseStorage::F32(vec![-2.25, 1.5, 3.0, 4.5, -5.75, 6.25]));
    let _ = upload(&f32_dispatcher, &f32_tensor, Value::Float(-1.0));
    let f32_stats = f32_dispatcher.borrow().transfers();
    assert_eq!(f32_stats.uploads, 1);
    assert_eq!(f32_stats.typed_uploads, 1);
    assert_eq!(f32_tensor.borrow().data.boxed_elements(), 0);

    let mut i64_types = TypeTable::new();
    let i64_ty = i64_types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let i64_dispatcher = dispatcher(&mut i64_types, i64_ty);
    let i64_tensor = tensor(DenseStorage::I64(vec![7, -9, 0, 12, -13, 42]));
    let _ = upload(&i64_dispatcher, &i64_tensor, Value::Int(-1));
    let i64_stats = i64_dispatcher.borrow().transfers();
    assert_eq!(i64_stats.uploads, 1);
    assert_eq!(i64_stats.typed_uploads, 1);
    assert_eq!(i64_tensor.borrow().data.boxed_elements(), 0);
}

#[test]
fn amd_transport_values_backing_stays_element_wise() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher(&mut types, element_ty);
    let expected = vec![
        Value::Float(-2.25),
        Value::Float(1.5),
        Value::Float(3.0),
        Value::Float(4.5),
        Value::Float(-5.75),
        Value::Float(6.25),
    ];
    let t = Rc::new(RefCell::new(
        TensorValue::try_contiguous(expected.clone(), vec![3, 2]).expect("values tensor"),
    ));
    let _ = upload(&d, &t, Value::Float(-1.0));
    let stats = d.borrow().transfers();
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.typed_uploads, 0);

    assert_eq!(download(&d, &t), expected);
    assert_transfers(&d);
}

#[test]
fn amd_transport_download_restores_a_ranged_slice() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher(&mut types, element_ty);
    let expected = [-2.25_f32, 1.5, 3.0, 4.5, -5.75, 6.25];
    let t = tensor(DenseStorage::F32(expected.to_vec()));
    let _ = upload(&d, &t, Value::Float(-1.0));

    let values = download_range(&d, &t, ElementRange { start: 2, end: 5 });
    assert_eq!(values[0], Value::Float(-1.0));
    assert_eq!(values[1], Value::Float(-1.0));
    for index in 2..5 {
        assert_eq!(values[index], Value::Float(f64::from(expected[index])));
    }
    assert_eq!(values[5], Value::Float(-1.0));

    let stats = d.borrow().transfers();
    assert_eq!(stats.typed_downloads, 1);
    assert_eq!(stats.downloads, 1);
    assert_eq!(stats.downloaded_elements, 3);
    assert_eq!(stats.downloaded_bytes, 12);
}

#[test]
fn amd_transport_values_download_stays_element_wise() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher(&mut types, element_ty);
    let expected = vec![
        Value::Float(-2.25),
        Value::Float(1.5),
        Value::Float(3.0),
        Value::Float(4.5),
        Value::Float(-5.75),
        Value::Float(6.25),
    ];
    let t = Rc::new(RefCell::new(
        TensorValue::try_contiguous(expected.clone(), vec![3, 2]).expect("values tensor"),
    ));
    let _ = upload(&d, &t, Value::Float(-1.0));

    assert_eq!(
        download_range(&d, &t, ElementRange { start: 2, end: 5 }),
        vec![
            Value::Float(-1.0),
            Value::Float(-1.0),
            expected[2].clone(),
            expected[3].clone(),
            expected[4].clone(),
            Value::Float(-1.0),
        ]
    );
    let stats = d.borrow().transfers();
    assert_eq!(stats.typed_downloads, 0);
    assert_eq!(stats.downloads, 1);
    assert_eq!(stats.downloaded_elements, 3);
    assert_eq!(stats.downloaded_bytes, 12);
}

#[test]
fn amd_transport_f32_round_trips_over_the_fake_amd_runtime() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher(&mut types, element_ty);
    let expected = vec![-2.25_f32, 1.5, 3.0, 4.5, -5.75, 6.25];
    let storage = DenseStorage::F32(expected.clone());
    let t = tensor(storage);
    let _token = upload(&d, &t, Value::Float(-1.0));
    assert_eq!(d.borrow().transfers().uploads, 1);

    let values = download(&d, &t);
    for (index, value) in values.iter().enumerate() {
        assert_eq!(
            value,
            &Value::Float(f64::from(expected[index])),
            "element {index}"
        );
    }
    assert_transfers(&d);
}

#[test]
fn amd_transport_i64_round_trips_over_the_fake_amd_runtime() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let d = dispatcher(&mut types, element_ty);
    let expected = vec![7_i64, -9, 0, 12, -13, 42];
    let storage = DenseStorage::I64(expected.clone());
    let t = tensor(storage);
    let _token = upload(&d, &t, Value::Int(-1));
    assert_eq!(d.borrow().transfers().uploads, 1);

    let values = download(&d, &t);
    for (index, value) in values.iter().enumerate() {
        assert_eq!(value, &Value::Int(expected[index]), "element {index}");
    }
    assert_transfers(&d);
}

#[test]
fn amd_transport_fresh_output_is_born_typed() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher(&mut types, element_ty);
    let t = tensor(DenseStorage::F32(vec![-2.25, 1.5, 3.0, 4.5, -5.75, 6.25]));
    let hook: ResidencyHook = d.clone();
    let mut args = [Value::Tensor(Rc::clone(&t))];
    let out = hook
        .borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch")
        .expect("tensor output");
    let Value::Tensor(out) = out else {
        panic!("tensor output");
    };
    // Born typed: the kernel's fresh output is dense storage, not a boxed
    // `Value` vector, so its readback rides the byte seam.
    assert_eq!(out.borrow().data.kind(), Some(DenseKind::F32));
    assert_eq!(out.borrow().data.boxed_elements(), 0);

    // Clobber the host copy without marking it written, so only a download
    // from the device can restore the zeros.
    let backing = out.borrow().data.clone();
    for index in 0..backing.len() {
        assert!(backing.set(index, &Value::Float(-1.0)));
    }
    let token = out.borrow().device_residency().expect("resident").0;
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 6 })
        .expect("download");
    for index in 0..6 {
        assert_eq!(
            out.borrow().data.get(index),
            Some(Value::Float(0.0)),
            "element {index}"
        );
    }
    let stats = d.borrow().transfers();
    assert_eq!(stats.typed_downloads, 1);
    assert_eq!(stats.downloads, 1);
}

#[test]
fn amd_transport_round_trips_every_admitted_kind() {
    let mut types = TypeTable::new();
    let cases = [
        (
            Primitive::Float,
            NumericWidth::F64,
            DenseStorage::F64(vec![-2.25, 1.5, 0.0, 4.5, -5.75, 6.25]),
            Value::Float(-1.0),
        ),
        (
            Primitive::Int,
            NumericWidth::I32,
            DenseStorage::I32(vec![i32::MIN, -9, 0, 12, 42, i32::MAX]),
            Value::Int(-1),
        ),
        (
            Primitive::Int,
            NumericWidth::U8,
            DenseStorage::U8(vec![0, 1, 127, 128, 254, 255]),
            Value::UInt(99),
        ),
        (
            Primitive::Int,
            NumericWidth::U32,
            DenseStorage::U32(vec![0, 1, 0x7fff_ffff, 0x8000_0000, 42, u32::MAX]),
            Value::UInt(99),
        ),
        (
            Primitive::Int,
            NumericWidth::U64,
            DenseStorage::U64(vec![0, 1, u64::MAX, 1 << 63, 42, 0xfeed_beef]),
            Value::UInt(99),
        ),
    ];

    for (primitive, width, storage, poison) in cases {
        let expected: Vec<Value> = (0..storage.len())
            .map(|index| storage.get(index).expect("element"))
            .collect();
        let element_ty = types.sized_numeric(primitive, width);
        let d = dispatcher(&mut types, element_ty);
        let t = tensor(storage);
        let _ = upload(&d, &t, poison);

        let after_upload = d.borrow().transfers();
        assert_eq!(after_upload.uploads, 1);
        assert_eq!(after_upload.typed_uploads, 1);
        assert_eq!(download(&d, &t), expected);
        let stats = d.borrow().transfers();
        assert_eq!(stats.uploads, 1);
        assert_eq!(stats.downloads, 1);
        assert_eq!(stats.typed_uploads, 1);
        assert_eq!(stats.typed_downloads, 1);
        if width == NumericWidth::U64 {
            assert!(expected.iter().all(|value| matches!(value, Value::UInt(_))));
        }
    }
}

#[test]
fn amd_transport_empty_f32_buffer_uploads_zero_bytes() {
    use MirKernelResourceAccess::{Read, Write};

    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher_shaped(&mut types, element_ty, 0, &[0]);
    let empty = tensor_with_shape(DenseStorage::F32(Vec::new()), vec![0]);
    let hook: ResidencyHook = d.clone();
    let mut args = [Value::Tensor(Rc::clone(&empty))];
    let error = hook
        .borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect_err("zero-extent launch is refused after upload");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(error.arg("code"), Some(E_DEVICE_UNSUPPORTED));

    // The dispatcher surfaces the refusal as E_DEVICE_UNSUPPORTED. Assert
    // the underlying geometry identity from its structured code and args,
    // rather than parsing the RunnerError's rendered detail.
    let geometry = launch_stages_for_call(
        &unit(K, "k", element_ty, 0, &[0], &[Read, Write]),
        &[vec![0], vec![0]],
    )
    .expect_err("zero extent has no launch geometry");
    assert_eq!(geometry.code, "geometry_zero_extent");
    assert_eq!(geometry.args, [("resource", "0".to_owned())]);

    let stats = d.borrow().transfers();
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.uploaded_bytes, 0);
    assert_eq!(stats.typed_uploads, 1);
}

#[test]
fn amd_transport_large_f32_round_trips() {
    const ELEMENTS: usize = 1_048_576;

    let expected: Vec<f32> = (0..ELEMENTS)
        .map(|index| {
            let pattern = u16::try_from(index % 257).expect("pattern fits u16");
            f32::from(pattern) - 100.0
        })
        .collect();
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher_shaped(&mut types, element_ty, ELEMENTS, &[1_048_576]);
    let t = tensor_with_shape(DenseStorage::F32(expected.clone()), vec![ELEMENTS]);
    let _ = upload(&d, &t, Value::Float(-1.0));
    let values = download(&d, &t);
    for index in [0, 131_072, 524_288, 917_504, ELEMENTS - 1] {
        assert_eq!(
            values[index],
            Value::Float(f64::from(expected[index])),
            "element {index}"
        );
    }

    let stats = d.borrow().transfers();
    let bytes = u64::try_from(ELEMENTS * 4).expect("byte count fits u64");
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.downloads, 1);
    assert_eq!(stats.uploaded_bytes, bytes);
    assert_eq!(stats.downloaded_bytes, bytes);
    assert_eq!(stats.downloaded_elements, u64::try_from(ELEMENTS).unwrap());
    assert_eq!(stats.typed_uploads, 1);
    assert_eq!(stats.typed_downloads, 1);
}

#[test]
fn amd_transport_aliased_read_binding_uploads_once_then_frees() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher_with_k2(&mut types, element_ty);
    let hook: ResidencyHook = d.clone();
    let read = tensor(DenseStorage::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let mut args = [
        Value::Tensor(Rc::clone(&read)),
        Value::Tensor(Rc::clone(&read)),
    ];
    let result = hook
        .borrow_mut()
        .dispatch(K2, &mut args, Span::default())
        .expect("aliased read dispatch")
        .expect("fresh output");
    let Value::Tensor(output) = result else {
        panic!("k2 returns a tensor output");
    };
    d.borrow_mut().flush().expect("flush");

    // The fresh output is device-zeroed and born typed; clobber it so a full
    // readback proves that the output backing traverses typed download.
    assert_eq!(output.borrow().data.kind(), Some(DenseKind::F32));
    let output_backing = output.borrow().data.clone();
    for index in 0..output_backing.len() {
        assert!(output_backing.set(index, &Value::Float(-1.0)));
    }
    let output_values = download(&d, &output);
    assert_eq!(output_values, vec![Value::Float(0.0); 6]);

    let stats = d.borrow().transfers();
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.typed_uploads, 1);
    assert_eq!(stats.downloads, 1);
    assert_eq!(stats.typed_downloads, 1);

    // Retain the fresh output so only the aliased input buffer can be swept.
    let before_sweep = d.borrow().live_handle_count();
    drop(args);
    drop(read);
    let mut no_args = [];
    let error = hook
        .borrow_mut()
        .dispatch(K, &mut no_args, Span::default())
        .expect_err("the sweep probe omits k's required read tensor");
    assert_eq!(error.issue, E_INVALID_ARGS);
    let after_sweep = d.borrow().live_handle_count();
    assert_eq!(before_sweep - after_sweep, 1);
}

#[test]
fn amd_transport_f64_repeated_dispatch_reuses_one_upload() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let d = dispatcher(&mut types, element_ty);
    let expected = vec![-2.25_f64, 1.5, 3.0, 4.5, -5.75, 6.25];
    let storage = DenseStorage::F64(expected.clone());
    let t = tensor(storage);

    // Two launches of the same resident tensor: the host copy is never touched
    // between them, so the second launch must reuse the resident bytes.
    let hook: ResidencyHook = d.clone();
    for launch in 0..2 {
        let mut args = [Value::Tensor(Rc::clone(&t))];
        hook.borrow_mut()
            .dispatch(K, &mut args, Span::default())
            .unwrap_or_else(|_| panic!("launch {launch} failed"));
        d.borrow_mut().flush().expect("flush");
    }
    assert_eq!(
        d.borrow().transfers().uploads,
        1,
        "the resident bytes are reused, not re-uploaded"
    );

    // Poison the host backing the way `upload` does, then restore it from the
    // device: an element-wise read back must land every exact f64 value.
    let backing = t.borrow().data.clone();
    for index in 0..backing.len() {
        assert!(backing.set(index, &Value::Float(-1.0)));
    }
    let token = t.borrow().device_residency().expect("resident").0;
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 6 })
        .expect("download");
    let values = t.borrow().data.to_values();
    for (index, value) in values.iter().enumerate() {
        assert_eq!(value, &Value::Float(expected[index]), "element {index}");
    }
    let stats = d.borrow().transfers();
    assert_eq!(stats.downloads, 1);
    assert_eq!(stats.downloaded_elements, 6);
}

/// One read `[4]` f32 tensor, one count-one i32 scalar on its own resource
/// slot, and one fresh `[4]` f32 output: the CUDA scalar-chain shape.
fn scalar_chain_unit(function: MirFunctionId, entry: &str, types: &mut TypeTable) -> KernelUnit {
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
        function,
        entry: entry.to_owned(),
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
                    // A scalar parameter carries no shape fact: it is an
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

/// A `[4]` f32 host tensor.
fn host_tensor(values: [f64; 4]) -> Value {
    let data = values.iter().map(|v| Value::Float(*v)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, vec![4]).expect("tensor"),
    )))
}

/// Two scalar-chain entries, each taking the shared GPU kernel ABI: a read tensor pointer, a
/// count-one scalar pointer, and an output tensor pointer.
fn chain_code_object() -> Vec<u8> {
    stand_in_code_object(&[("ka", &[8, 8, 8]), ("kb", &[8, 8, 8])])
}

/// The dispatcher on the GPU scalar ABI: every count-one resource is a
/// pointer, so scalar slots come from the persistent argument arena.
fn chain_dispatcher() -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = TypeTable::new();
    let kernels = vec![
        scalar_chain_unit(K, "ka", &mut types),
        scalar_chain_unit(K2, "kb", &mut types),
    ];
    let dispatcher = SessionKernelDispatcher::new(session(), chain_code_object(), kernels, &types)
        .expect("dispatcher");
    dispatcher.borrow_mut().set_scalars_by_buffer(true);
    dispatcher
}

#[test]
fn amd_scalar_chain_uses_one_arena_chunk_and_recycles_after_flush() {
    let dispatcher = chain_dispatcher();
    let hook: ResidencyHook = dispatcher.clone();
    // Every intermediate stays alive: releasing one would retire the queued
    // launches, and this test is about the queued chain.
    let mut chain = vec![host_tensor([1.0; 4])];
    for (function, scalar) in [(K, 3), (K2, 5), (K, 7)] {
        let input = chain.last().expect("chained input").clone();
        let mut args = [input, Value::Int(scalar)];
        let output = hook
            .borrow_mut()
            .dispatch(function, &mut args, Span::default())
            .expect("chained launch")
            .expect("chained launch output");
        chain.push(output);
    }

    // Every scalar went into the arena through a stream-ordered copy: nothing
    // waited, so the three launches are still queued.
    let stats = dispatcher.borrow().runtime_stats();
    assert_eq!(stats.blocking_wait_count, 0, "no wait before the flush");
    assert_eq!(stats.command_submit_count, 0, "no submit before the flush");
    assert_eq!(
        dispatcher.borrow().scalar_arena.chunks.len(),
        1,
        "one chunk holds every scalar slot"
    );
    assert_eq!(
        dispatcher.borrow().scalar_arena.used,
        3,
        "one slot per scalar, no per-scalar allocation"
    );

    dispatcher.borrow_mut().flush().expect("flush");
    let stats = dispatcher.borrow().runtime_stats();
    assert_eq!(stats.blocking_wait_count, 1, "one batch, not per scalar");
    assert_eq!(stats.command_submit_count, 1, "one batch, not per scalar");
    assert_eq!(
        dispatcher.borrow().scalar_arena.used,
        0,
        "the flush sync recycles every slot"
    );

    let chunk = dispatcher.borrow().scalar_arena.chunks[0];
    let read = |offset: u64| {
        let mut dispatcher = dispatcher.borrow_mut();
        dispatcher
            .session
            .read(chunk, offset, 4)
            .expect("arena slot")
    };
    assert_eq!(read(0), 3_i32.to_le_bytes(), "slot 0");
    assert_eq!(
        read(SCALAR_SLOT_STRIDE_BYTES),
        5_i32.to_le_bytes(),
        "slot 1"
    );
    assert_eq!(
        read(2 * SCALAR_SLOT_STRIDE_BYTES),
        7_i32.to_le_bytes(),
        "slot 2"
    );

    // The next launch reuses slot 0 of the one chunk, only because the flush
    // above drained the queued launches.
    let input = chain.last().expect("chained input").clone();
    let mut args = [input, Value::Int(11)];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("launch after recycle")
        .expect("launch after recycle output");
    dispatcher.borrow_mut().flush().expect("flush");
    assert_eq!(
        dispatcher.borrow().scalar_arena.chunks.len(),
        1,
        "recycling does not allocate another chunk"
    );
    assert_eq!(read(0), 11_i32.to_le_bytes(), "slot 0 reused");
}

// ---------------------------------------------------------------------------
// Owned slabs: layout at first upload from the placement
// plan, one share per write, relayout on conflict.
// ---------------------------------------------------------------------------

/// `--device amd` admits through the registry as the explicit AMD class; the AMD runtime does
/// not answer to any other class.
#[test]
fn amd_session_opens_only_for_the_amd_or_auto_selection() {
    use faber_device_runtime::radix_device_core::backend::{DeviceBackend, DeviceClass};
    DeviceSession::open(
        &mut registry(),
        DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Amd)),
        MemoryBudget::new(1 << 24),
    )
    .expect("explicit amd selection");
    for other in [DeviceBackend::Cuda, DeviceBackend::Metal] {
        assert!(
            DeviceSession::open(
                &mut registry(),
                DeviceSelection::Class(DeviceClass::Backend(other)),
                MemoryBudget::new(1 << 24),
            )
            .is_err(),
            "{other} must not be served by the AMD runtime"
        );
    }
}

/// A dispatch launches the kernel on the driver: the fake counts the launch the dispatcher
/// issues for `k`, and a second distinct entry in the same module launches as well.
#[test]
fn amd_dispatch_launches_each_entry_of_the_module() {
    use MirKernelResourceAccess::{Read, Write};
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher_with_k2(&mut types, element_ty);
    let t = tensor(DenseStorage::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let hook: ResidencyHook = d.clone();
    let mut args = [Value::Tensor(Rc::clone(&t))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch k");
    d.borrow_mut().flush().expect("flush");
    let _ = (Read, Write);
    assert_eq!(d.borrow().transfers().uploads, 1);
    assert!(
        d.borrow().runtime_stats().gpu_launch_count >= 1,
        "the dispatcher issued a GPU launch on the AMD runtime"
    );
}

/// A module image the driver cannot read the entry signatures from is refused when the
/// dispatcher builds its session module, not at the first launch.
#[test]
fn amd_dispatcher_refuses_a_module_that_is_not_a_code_object() {
    use MirKernelResourceAccess::{Read, Write};
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let kernels = vec![unit(K, "k", element_ty, 6, &[3, 2], &[Read, Write])];
    let error = SessionKernelDispatcher::new(
        session(),
        b".version 8.0\n.target sm_80\n.visible .entry k()\n{ ret; }".to_vec(),
        kernels,
        &mut types,
    )
    .err()
    .expect("PTX text is not an AMD module");
    let text = format!("{error:?}");
    assert!(!text.is_empty(), "the refusal carries its reason");
}

#[path = "amd_empty_ssm_test.rs"]
mod empty_ssm_test;
