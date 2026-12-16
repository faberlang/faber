//! Physical Metal qualification for typed dense transport.
//!
//! The ordinary test lane reports a skip when no Metal device is enumerated;
//! on a Mac with an Apple GPU this test launches an in-place identity kernel
//! over typed F32, I32, and U8 tensors, then checks the downloaded bytes and
//! the dispatcher's typed-transfer counters.

use super::*;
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

const K_F32: MirFunctionId = MirFunctionId(1);
const K_I32: MirFunctionId = MirFunctionId(2);
const K_U8: MirFunctionId = MirFunctionId(3);
const ELEMENTS: usize = 6;

/// The module prologue every fixture source starts with.
const MSL_HEADER: &str = r"
#include <metal_stdlib>
using namespace metal;
";

/// A typed entry performing a bit-preserving element-wise operation in place.
/// The byte-level identity is deliberate: it exercises the real Metal launch
/// while making the sequential input the exact round-trip oracle. The grid
/// rounds up to a whole workgroup, so each entry stops at `ELEMENTS` (6): a
/// lane past it would read and write back memory beyond the buffer, which can
/// belong to another test's live allocation.
const MSL_K_F32: &str = r"
kernel void k_f32(device float* data [[buffer(0)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= 6) { return; }
    data[i] = as_type<float>(as_type<uint>(data[i]) ^ 0u);
}
";

/// Writes only element 0, so a write-only binding leaves the rest untouched.
const MSL_K_PARTIAL_WRITE: &str = r"
kernel void k_partial_write(device float* data [[buffer(0)]],
                            uint i [[thread_position_in_grid]]) {
    if (i == 0) { data[0] = 7.0f; }
}
";

/// The I32 twin of the bit-preserving typed entry.
const MSL_K_I32: &str = r"
kernel void k_i32(device int* data [[buffer(0)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= 6) { return; }
    data[i] = data[i] ^ 0;
}
";

/// The U8 twin of the bit-preserving typed entry.
const MSL_K_U8: &str = r"
kernel void k_u8(device uchar* data [[buffer(0)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= 6) { return; }
    data[i] = data[i] ^ uchar(0);
}
";

/// The module source for a dispatcher that declares exactly `kernels`.
///
/// The Metal runtime requires a module's declared entries to equal the kernels
/// its source defines, so a fixture cannot hand one shared source to
/// dispatchers that declare different entry sets.
fn source(kernels: &[&str]) -> Vec<u8> {
    let mut text = MSL_HEADER.to_owned();
    for kernel in kernels {
        text.push_str(kernel);
    }
    text.into_bytes()
}

fn unit(function: MirFunctionId, entry: &str, element_ty: radix_types::TypeId) -> KernelUnit {
    use MirKernelResourceAccess::ReadWrite;

    let element_ty = MirType::semantic(element_ty);
    KernelUnit {
        function,
        entry: entry.to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![DeviceResource {
            buffer: BufferIdentity {
                id: BufferId(0),
                name: "typed_inout".to_owned(),
                role: BufferRole::InOut,
                storage: MirTensorStorageLayout::DeviceHandle,
                lifetime: BufferLifetime::PerProgram,
            },
            version: BufferVersion {
                version: 1,
                element_ty,
                element_count: ELEMENTS as u64,
                shape: Some(vec![ELEMENTS as u64]),
                reduced_projection: None,
            },
            binding: Binding {
                group: 0,
                binding: 0,
            },
            access: ReadWrite,
        }],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize {
                x: ELEMENTS as u64,
                y: 1,
                z: 1,
            },
            workgroup_count: MirKernelWorkgroupCount {
                x: ELEMENTS as u64,
                y: 1,
                z: 1,
            },
        },
    }
}

fn tensor(storage: DenseStorage) -> Rc<RefCell<TensorValue>> {
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(storage, vec![ELEMENTS as i64])
            .expect("typed contiguous tensor"),
    ))
}

fn round_trip(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    function: MirFunctionId,
    input: Rc<RefCell<TensorValue>>,
    poison: Value,
) {
    let expected = input
        .borrow()
        .data
        .as_le_bytes(0..ELEMENTS)
        .expect("typed oracle bytes");
    assert_eq!(input.borrow().data.boxed_elements(), 0);

    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [Value::Tensor(Rc::clone(&input))];
    hook.borrow_mut()
        .dispatch(function, &mut args, Span::default())
        .expect("physical Metal typed dispatch");
    assert_eq!(input.borrow().data.boxed_elements(), 0);
    dispatcher
        .borrow_mut()
        .flush()
        .expect("physical Metal kernel completion");

    // Force a device-to-host transfer rather than observing the original host
    // allocation, then compare the exact typed byte representation.
    let backing = input.borrow().data.clone();
    for index in 0..backing.len() {
        assert!(backing.set(index, &poison), "poison element {index}");
    }
    let token = input
        .borrow()
        .device_residency()
        .expect("resident tensor")
        .0;
    hook.borrow_mut()
        .make_host_current(
            token,
            ElementRange {
                start: 0,
                end: ELEMENTS,
            },
        )
        .expect("physical Metal typed download");

    assert_eq!(input.borrow().data.as_le_bytes(0..ELEMENTS), Some(expected));
    assert_eq!(input.borrow().data.boxed_elements(), 0);
}

#[test]
fn metal_transport_hw_physical_round_trips_typed_dense_kinds() {
    let Some(info) = faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
    else {
        eprintln!("no Metal device: skipped");
        return;
    };
    eprintln!(
        "physical Metal typed transport device: {} (registry ID {})",
        info.name, info.registry_id
    );
    let driver =
        faber_device_runtime::radix_device_metal::SystemMetalDriver::open(info.registry_id)
            .expect("open enumerated physical Metal device");
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(
        faber_device_runtime::radix_device_metal::MetalRuntime::new(driver),
    ));
    let session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(4096),
    )
    .expect("physical Metal session");

    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let kernels = vec![
        unit(K_F32, "k_f32", f32_ty),
        unit(K_I32, "k_i32", i32_ty),
        unit(K_U8, "k_u8", u8_ty),
    ];
    let dispatcher = SessionKernelDispatcher::new(
        session,
        source(&[MSL_K_F32, MSL_K_I32, MSL_K_U8]),
        kernels,
        &types,
    )
    .expect("physical Metal typed dispatcher");

    round_trip(
        &dispatcher,
        K_F32,
        tensor(DenseStorage::F32(vec![-2.25, 1.5, -0.0, 4.5, -5.75, 6.25])),
        Value::Float(-1.0),
    );
    round_trip(
        &dispatcher,
        K_I32,
        tensor(DenseStorage::I32(vec![i32::MIN, -9, 0, 12, 42, i32::MAX])),
        Value::Int(-1),
    );
    round_trip(
        &dispatcher,
        K_U8,
        tensor(DenseStorage::U8(vec![0, 1, 127, 128, 254, 255])),
        Value::UInt(99),
    );

    let stats = dispatcher.borrow().transfers();
    assert_eq!(stats.uploads, 3);
    assert_eq!(
        stats.typed_uploads, stats.uploads,
        "every upload used typed bytes"
    );
    assert_eq!(stats.downloads, 3);
    assert_eq!(
        stats.typed_downloads, stats.downloads,
        "every download used typed bytes"
    );
    assert_eq!(stats.uploaded_bytes, (ELEMENTS * (4 + 4 + 1)) as u64);
    assert_eq!(stats.downloaded_bytes, (ELEMENTS * (4 + 4 + 1)) as u64);
    assert_eq!(dispatcher.borrow().receipt().runtime.gpu_launch_count, 3);
    eprintln!(
        "physical Metal typed transport receipt: {:#?}",
        dispatcher.borrow().receipt()
    );
}

#[test]
fn metal_transport_hw_first_use_zero_scratch_physical_receipts() {
    let Some(info) = faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
    else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let driver =
        faber_device_runtime::radix_device_metal::SystemMetalDriver::open(info.registry_id)
            .expect("Metal driver");
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(
        faber_device_runtime::radix_device_metal::MetalRuntime::new(driver),
    ));
    let session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(4096),
    )
    .expect("Metal session");
    let mut types = TypeTable::new();
    let ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dispatcher = SessionKernelDispatcher::new(
        session,
        source(&[MSL_K_F32]),
        vec![unit(K_F32, "k_f32", ty)],
        &types,
    )
    .expect("dispatcher");
    let Value::Tensor(zeros) = radix_mir_values::tensor_value_filled(
        Value::Float(0.0),
        Some(DenseKind::F32),
        ELEMENTS,
        vec![ELEMENTS as i64],
        Span::default(),
    )
    .expect("zeros") else {
        panic!("tensor")
    };
    assert!(zeros.borrow().data.is_deferred_zeros());
    round_trip(&dispatcher, K_F32, zeros, Value::Float(-1.0));
    let stats = dispatcher.borrow().transfers();
    assert_eq!(stats.uploads, 0);
    assert_eq!(stats.uploaded_bytes, 0);
    assert_eq!(stats.first_use_bytes, 0);
    assert_eq!(stats.device_cleared_bytes, 24);
}

#[test]
fn metal_transport_hw_first_use_zero_write_only_physical_receipts() {
    let Some(info) = faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
    else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let driver =
        faber_device_runtime::radix_device_metal::SystemMetalDriver::open(info.registry_id)
            .expect("Metal driver");
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(
        faber_device_runtime::radix_device_metal::MetalRuntime::new(driver),
    ));
    let session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(4096),
    )
    .expect("Metal session");
    let mut types = TypeTable::new();
    let ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let mut kernel = unit(K_F32, "k_partial_write", ty);
    kernel.resources[0].buffer.role = BufferRole::Output;
    kernel.resources[0].access = MirKernelResourceAccess::Write;
    let dispatcher = SessionKernelDispatcher::new(
        session,
        source(&[MSL_K_PARTIAL_WRITE]),
        vec![kernel],
        &types,
    )
    .expect("dispatcher");
    let Value::Tensor(zeros) = radix_mir_values::tensor_value_filled(
        Value::Float(0.0),
        Some(DenseKind::F32),
        ELEMENTS,
        vec![ELEMENTS as i64],
        Span::default(),
    )
    .expect("zeros") else {
        panic!("tensor")
    };
    assert!(zeros.borrow().data.is_deferred_zeros());
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [Value::Tensor(Rc::clone(&zeros))];
    hook.borrow_mut()
        .dispatch(K_F32, &mut args, Span::default())
        .expect("dispatch");
    let stats = dispatcher.borrow().transfers();
    assert_eq!(stats.uploads, 0);
    assert_eq!(stats.uploaded_bytes, 0);
    assert_eq!(stats.first_use_bytes, 0);
    assert_eq!(stats.device_cleared_bytes, 24);
    dispatcher.borrow_mut().flush().expect("flush");
    let backing = zeros.borrow().data.clone();
    for index in 0..ELEMENTS {
        assert!(backing.set(index, &Value::Float(-1.0)));
    }
    let token = zeros.borrow().device_residency().expect("resident").0;
    hook.borrow_mut()
        .make_host_current(
            token,
            ElementRange {
                start: 0,
                end: ELEMENTS,
            },
        )
        .expect("download");
    for index in 0..ELEMENTS {
        let expected = if index == 0 { 7.0 } else { 0.0 };
        assert_eq!(zeros.borrow().data.get(index), Some(Value::Float(expected)));
    }
}
