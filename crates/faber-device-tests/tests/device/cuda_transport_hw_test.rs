//! Physical CUDA receipt tests for typed dense transport.
//!
//! These are hardware qualifications in the ordinary test lane: each test
//! skips with a message when the CUDA driver library is unavailable, so the
//! physical results are reported (never `#[ignore]`d) on a CUDA box.

use super::*;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use faber_device_runtime::radix_device_cuda::{driver_library_present, system_runtime};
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

/// The real CUDA Driver API JIT-loads this PTX image; the `.u64` parameters
/// also let the dispatcher validate its input and output pointer arguments.
const PTX: &str = r"
.version 8.0
.target sm_80
.address_size 64
.visible .entry k(
    .param .u64 a,
    .param .u64 b
)
{
    ret;
}
";

const K2: MirFunctionId = MirFunctionId(2);

/// The three-resource image gives `k2` two read pointers (the same tensor
/// bound twice) plus its own fresh output pointer.
const PTX_K2: &str = r"
.version 8.0
.target sm_80
.address_size 64
.visible .entry k(
    .param .u64 a,
    .param .u64 b
)
{
    ret;
}
.visible .entry k2(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c
)
{
    ret;
}
";

fn skip_without_cuda_driver() -> bool {
    if driver_library_present() {
        false
    } else {
        eprintln!("SKIP: CUDA driver library is unavailable");
        true
    }
}

fn session_with_budget(budget: u64) -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(system_runtime()));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(budget),
    )
    .expect("physical CUDA session")
}

/// The ordinary hardware fixture budget; the large-buffer leg supplies a
/// larger budget because its input and fresh output each occupy at least 4 MiB.
fn session() -> DeviceSession {
    session_with_budget(4096)
}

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

fn dispatcher_with_budget(
    types: &TypeTable,
    element_ty: radix_types::TypeId,
    element_count: usize,
    budget: u64,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    use MirKernelResourceAccess::{Read, Write};

    let count = u64::try_from(element_count).expect("element count fits u64");
    let kernels = vec![unit(K, "k", element_ty, count, &[count], &[Read, Write])];
    SessionKernelDispatcher::new(
        session_with_budget(budget),
        PTX.as_bytes().to_vec(),
        kernels,
        types,
    )
    .expect("physical CUDA dispatcher")
}

fn dispatcher_with_k2(
    types: &TypeTable,
    element_ty: radix_types::TypeId,
    budget: u64,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    use MirKernelResourceAccess::{Read, Write};
    let kernels = vec![
        unit(K, "k", element_ty, 6, &[6], &[Read, Write]),
        unit(K2, "k2", element_ty, 6, &[6], &[Read, Read, Write]),
    ];
    SessionKernelDispatcher::new(
        session_with_budget(budget),
        PTX_K2.as_bytes().to_vec(),
        kernels,
        types,
    )
    .expect("physical CUDA dispatcher")
}

fn dispatcher(
    types: &TypeTable,
    element_ty: radix_types::TypeId,
    element_count: usize,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    use MirKernelResourceAccess::{Read, Write};

    let count = u64::try_from(element_count).expect("element count fits u64");
    let kernels = vec![unit(K, "k", element_ty, count, &[count], &[Read, Write])];
    SessionKernelDispatcher::new(session(), PTX.as_bytes().to_vec(), kernels, types)
        .expect("physical CUDA dispatcher")
}

fn tensor(storage: DenseStorage, element_count: usize) -> Rc<RefCell<TensorValue>> {
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(
            storage,
            vec![i64::try_from(element_count).expect("extent fits i64")],
        )
        .expect("typed tensor"),
    ))
}

/// Upload once, retire the launch, poison host storage and restore it from the
/// physical device. The no-op PTX kernel leaves the uploaded input untouched.
fn round_trip(
    types: &TypeTable,
    element_ty: radix_types::TypeId,
    storage: DenseStorage,
    poison: Value,
    budget: u64,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    let element_count = storage.len();
    let expected = storage.clone();
    let dispatcher = dispatcher_with_budget(types, element_ty, element_count, budget);
    let tensor = tensor(storage, element_count);
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [Value::Tensor(Rc::clone(&tensor))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("physical CUDA dispatch");
    assert_eq!(tensor.borrow().data.boxed_elements(), 0);
    dispatcher
        .borrow_mut()
        .flush()
        .expect("physical CUDA flush");

    let backing = tensor.borrow().data.clone();
    for index in 0..backing.len() {
        assert!(backing.set(index, &poison));
    }
    let token = tensor.borrow().device_residency().expect("resident").0;
    hook.borrow_mut()
        .make_host_current(
            token,
            ElementRange {
                start: 0,
                end: element_count,
            },
        )
        .expect("physical CUDA download");
    for index in 0..element_count {
        assert_eq!(
            tensor.borrow().data.get(index),
            expected.get(index),
            "element {index}"
        );
    }
    assert_eq!(tensor.borrow().data.boxed_elements(), 0);
    dispatcher
}

fn assert_typed_transfer_receipt(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    expected_bytes: usize,
) {
    let stats = dispatcher.borrow().transfers();
    let expected_bytes = u64::try_from(expected_bytes).expect("byte count fits u64");
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.downloads, 1);
    assert_eq!(stats.typed_uploads, 1);
    assert_eq!(stats.typed_downloads, 1);
    assert_eq!(stats.uploaded_bytes, expected_bytes);
    assert_eq!(stats.downloaded_bytes, expected_bytes);
    let receipt = dispatcher.borrow().receipt();
    assert_eq!(
        receipt.host_transfer_memory_scope,
        HostTransferMemoryScope::TransferStagingVecCapacities
    );
    assert!(receipt.peak_host_transfer_staging_bytes >= expected_bytes as usize);
    // The timings are deliberately API-call wall times measured with the
    // monotonic host clock; the printed receipt distinguishes them from the
    // runtime's device-allocation peak and from launch encoding.
    assert_eq!(
        receipt.transfer_timing.clock,
        TransferClock::MonotonicHostInstant
    );
    assert_eq!(
        receipt.transfer_timing.scope,
        TransferTimingScope::DeviceSessionWriteReadCalls
    );
    assert!(receipt.transfer_timing.write_api_ns > 0);
    assert!(receipt.transfer_timing.read_api_ns > 0);
}

#[test]
fn cuda_transport_hw_physical_round_trips_admitted_kinds() {
    if skip_without_cuda_driver() {
        return;
    }

    let cases = [
        (
            Primitive::Float,
            NumericWidth::F32,
            DenseStorage::F32(vec![-2.25, 1.5, 0.0, 4.5, -5.75, 6.25]),
            Value::Float(-1.0),
            4,
        ),
        (
            Primitive::Float,
            NumericWidth::F64,
            DenseStorage::F64(vec![-2.25, 1.5, 0.0, 4.5, -5.75, 6.25]),
            Value::Float(-1.0),
            8,
        ),
        (
            Primitive::Int,
            NumericWidth::I32,
            DenseStorage::I32(vec![i32::MIN, -9, 0, 12, 42, i32::MAX]),
            Value::Int(-1),
            4,
        ),
        (
            Primitive::Int,
            NumericWidth::I64,
            DenseStorage::I64(vec![i64::MIN, -9, 0, 12, 42, i64::MAX]),
            Value::Int(-1),
            8,
        ),
        (
            Primitive::Int,
            NumericWidth::U8,
            DenseStorage::U8(vec![0, 1, 127, 128, 254, 255]),
            Value::UInt(99),
            1,
        ),
        (
            Primitive::Int,
            NumericWidth::U32,
            DenseStorage::U32(vec![0, 1, 0x7fff_ffff, 0x8000_0000, 42, u32::MAX]),
            Value::UInt(99),
            4,
        ),
        (
            Primitive::Int,
            NumericWidth::U64,
            DenseStorage::U64(vec![0, 1, u64::MAX, 1 << 63, 42, 0xfeed_beef]),
            Value::UInt(99),
            8,
        ),
    ];

    let mut types = TypeTable::new();
    for (primitive, width, storage, poison, width_bytes) in cases {
        let element_count = storage.len();
        let element_ty = types.sized_numeric(primitive, width);
        let dispatcher = round_trip(&types, element_ty, storage, poison, 4096);
        assert_typed_transfer_receipt(&dispatcher, element_count * width_bytes);
    }
}

#[test]
fn cuda_transport_hw_physical_empty_and_large_f32() {
    const ELEMENTS: usize = 1_048_576;

    if skip_without_cuda_driver() {
        return;
    }

    // Exercise a real zero-byte allocation and write through the upload seam.
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let empty_dispatcher = dispatcher(&types, element_ty, 0);
    let empty = tensor(DenseStorage::F32(Vec::new()), 0);
    let hook: ResidencyHook = empty_dispatcher.clone();
    let mut args = [Value::Tensor(Rc::clone(&empty))];
    let error = hook
        .borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect_err("zero-extent launch is refused after the empty upload");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    let empty_stats = empty_dispatcher.borrow().transfers();
    assert_eq!(empty_stats.uploads, 1);
    assert_eq!(empty_stats.uploaded_bytes, 0);
    assert_eq!(empty_stats.typed_uploads, 1);

    let expected: Vec<f32> = (0..ELEMENTS)
        .map(|index| f32::from(u16::try_from(index % 257).expect("pattern fits u16")) - 100.0)
        .collect();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dispatcher = round_trip(
        &types,
        element_ty,
        DenseStorage::F32(expected.clone()),
        Value::Float(-1.0),
        16 << 20,
    );
    let stats = dispatcher.borrow().transfers();
    let bytes = u64::try_from(ELEMENTS * 4).expect("byte count fits u64");
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.downloads, 1);
    assert_eq!(stats.typed_uploads, 1);
    assert_eq!(stats.typed_downloads, 1);
    assert_eq!(stats.uploaded_bytes, bytes);
    assert_eq!(stats.downloaded_bytes, bytes);
    assert_typed_transfer_receipt(&dispatcher, ELEMENTS * 4);
}

#[test]
fn cuda_transport_hw_physical_aliased_binding_and_lifetime() {
    if skip_without_cuda_driver() {
        return;
    }

    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dispatcher = dispatcher_with_k2(&types, element_ty, 4096);
    let hook: ResidencyHook = dispatcher.clone();
    let read = tensor(DenseStorage::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 6);
    let mut args = [
        Value::Tensor(Rc::clone(&read)),
        Value::Tensor(Rc::clone(&read)),
    ];
    let result = hook
        .borrow_mut()
        .dispatch(K2, &mut args, Span::default())
        .expect("physical aliased read dispatch")
        .expect("fresh output");
    let Value::Tensor(output) = result else {
        panic!("k2 returns a tensor output");
    };
    dispatcher
        .borrow_mut()
        .flush()
        .expect("physical CUDA flush");

    // The fresh output is device-zeroed and born typed; clobber it so a full
    // readback proves the output backing traverses the typed download seam.
    assert_eq!(output.borrow().data.kind(), Some(DenseKind::F32));
    assert_eq!(output.borrow().data.boxed_elements(), 0);
    let output_backing = output.borrow().data.clone();
    for index in 0..output_backing.len() {
        assert!(output_backing.set(index, &Value::Float(-1.0)));
    }
    let token = output.borrow().device_residency().expect("resident").0;
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 6 })
        .expect("physical CUDA download");
    for index in 0..6 {
        assert_eq!(
            output.borrow().data.get(index),
            Some(Value::Float(0.0)),
            "element {index}"
        );
    }

    let stats = dispatcher.borrow().transfers();
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.typed_uploads, 1);
    assert_eq!(stats.downloads, 1);
    assert_eq!(stats.typed_downloads, 1);

    // Retain the fresh output so only the aliased input buffer can be swept.
    let before_sweep = dispatcher.borrow().live_handle_count();
    drop(args);
    drop(read);
    let mut no_args = [];
    let error = hook
        .borrow_mut()
        .dispatch(K, &mut no_args, Span::default())
        .expect_err("the sweep probe omits k's required read tensor");
    assert_eq!(error.issue, E_INVALID_ARGS);
    let after_sweep = dispatcher.borrow().live_handle_count();
    assert_eq!(before_sweep - after_sweep, 1);
}

#[test]
fn cuda_transport_hw_physical_receipt() {
    if skip_without_cuda_driver() {
        return;
    }

    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_dispatcher = round_trip(
        &types,
        f32_ty,
        DenseStorage::F32(vec![-2.25, 1.5, 3.0, 4.5, -5.75, 6.25]),
        Value::Float(-1.0),
        4096,
    );
    assert_typed_transfer_receipt(&f32_dispatcher, 6 * 4);
    // The receipt separates monotonic host API-call wall times and accounted
    // dispatcher staging capacities from CUDA's device-allocation high-water.
    eprintln!(
        "physical CUDA F32 receipt: {:#?}",
        f32_dispatcher.borrow().receipt()
    );

    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let i64_dispatcher = round_trip(
        &types,
        i64_ty,
        DenseStorage::I64(vec![7, -9, 0, 12, -13, 42]),
        Value::Int(-1),
        4096,
    );
    assert_typed_transfer_receipt(&i64_dispatcher, 6 * 8);
    eprintln!(
        "physical CUDA I64 receipt: {:#?}",
        i64_dispatcher.borrow().receipt()
    );
}

#[test]
fn cuda_transport_hw_first_use_zero_scratch_physical_receipts() {
    check_first_use_zero_argument(MirKernelResourceAccess::ReadWrite);
}

#[test]
fn cuda_transport_hw_first_use_zero_write_only_physical_receipts() {
    check_first_use_zero_argument(MirKernelResourceAccess::Write);
}

fn check_first_use_zero_argument(access: MirKernelResourceAccess) {
    use MirKernelResourceAccess::Read;
    if skip_without_cuda_driver() {
        return;
    }
    let mut types = TypeTable::new();
    let ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let kernels = vec![unit(K, "k", ty, 6, &[6], &[Read, access])];
    let dispatcher =
        SessionKernelDispatcher::new(session(), PTX.as_bytes().to_vec(), kernels, &types)
            .expect("dispatcher");
    let hook: ResidencyHook = dispatcher.clone();
    let input = tensor(DenseStorage::F32(vec![1.0; 6]), 6);
    let Value::Tensor(zeros) = radix_mir_values::tensor_value_filled(
        Value::Float(0.0),
        Some(DenseKind::F32),
        6,
        vec![6],
        Span::default(),
    )
    .expect("zeros") else {
        panic!("tensor")
    };
    assert!(zeros.borrow().data.is_deferred_zeros());
    let mut args = [Value::Tensor(input), Value::Tensor(Rc::clone(&zeros))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch");
    let stats = dispatcher.borrow().transfers();
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.uploaded_bytes, 24);
    assert_eq!(stats.first_use_bytes, 24);
    assert_eq!(stats.device_cleared_bytes, 24);
    dispatcher.borrow_mut().flush().expect("flush");
    let backing = zeros.borrow().data.clone();
    for index in 0..6 {
        assert!(backing.set(index, &Value::Float(-1.0)));
    }
    let token = zeros.borrow().device_residency().expect("resident").0;
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 6 })
        .expect("download");
    for index in 0..6 {
        assert_eq!(zeros.borrow().data.get(index), Some(Value::Float(0.0)));
    }
}

/// Times a large chunked download against the same bytes copied piece by piece
/// with blocking reads, and reports the overlap as `summed / chunked`. The
/// ratio is an observation on one CUDA host, never a gate: nothing here asserts
/// it, so a slow or quiet device still passes the correctness checks.
///
/// Ignored by default because it needs a physical CUDA device and a quiet host;
/// run it with `cargo test -p faber --features device-runtime -- --ignored
/// cuda_transport_hw_chunked_download_overlap --nocapture` on a CUDA box.
#[test]
#[ignore = "needs a physical CUDA device; times a chunked download against per-chunk copies"]
fn cuda_transport_hw_chunked_download_overlap() {
    const ELEMENTS: usize = 4 * 1_048_576; // 16 MiB of f32: sixteen 1 MiB chunks
    const CHUNK_BYTES: u64 = 1 << 20;

    if skip_without_cuda_driver() {
        return;
    }
    let expected: Vec<f32> = (0..ELEMENTS).map(|index| index as f32 * 0.25).collect();
    let read_bytes = u64::try_from(ELEMENTS * 4).expect("byte count fits u64");
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dispatcher = dispatcher_with_budget(&types, element_ty, ELEMENTS, 64 << 20);
    let t = tensor(DenseStorage::F32(expected.clone()), ELEMENTS);
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [Value::Tensor(Rc::clone(&t))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("physical CUDA dispatch");
    dispatcher
        .borrow_mut()
        .flush()
        .expect("physical CUDA flush");
    let backing = t.borrow().data.clone();
    for index in 0..backing.len() {
        assert!(backing.set(index, &Value::Float(-1.0)));
    }
    let token = t.borrow().device_residency().expect("resident").0;

    // The product path: reads at or above the threshold go through
    // `read_chunked`, then commit with one sync.
    let started = std::time::Instant::now();
    hook.borrow_mut()
        .make_host_current(
            token,
            ElementRange {
                start: 0,
                end: ELEMENTS,
            },
        )
        .expect("physical chunked download");
    let chunked = started.elapsed();
    for index in [0, 1_048_576, ELEMENTS - 1] {
        assert_eq!(
            t.borrow().data.get(index),
            Some(Value::Float(f64::from(expected[index]))),
            "element {index}"
        );
    }
    let stats = dispatcher.borrow().transfers();
    assert_eq!(stats.downloads, 1, "one download, not one per chunk");
    assert_eq!(stats.downloaded_bytes, read_bytes);

    // The same bytes copied one chunk at a time with blocking reads.
    let buffer = dispatcher
        .borrow_mut()
        .session
        .alloc(read_bytes)
        .expect("staging buffer");
    let mut copied = std::time::Duration::ZERO;
    let mut offset = 0u64;
    while offset < read_bytes {
        let len = CHUNK_BYTES.min(read_bytes - offset);
        let piece_started = std::time::Instant::now();
        dispatcher
            .borrow_mut()
            .session
            .read(buffer, offset, len)
            .expect("per-chunk blocking copy");
        copied = copied.saturating_add(piece_started.elapsed());
        offset += len;
    }
    let overlap = copied.as_secs_f64() / chunked.as_secs_f64();
    eprintln!(
        "chunked download {chunked:?}; summed per-chunk copies {copied:?}; overlap x{overlap:.2}"
    );
}
