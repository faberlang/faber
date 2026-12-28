//! CUDA typed transport over the fake driver: typed and Values-backed tensors
//! round trip through upload, launch and download.
//!
//! The fake driver is platform-independent, so this runs anywhere; it parses
//! the entry signatures from the PTX image, which is what makes the launch
//! argument validation (two or three 8-byte pointer parameters) part of the fixture.

use super::*;
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_cuda::{CudaDeviceInfo, CudaDriver, CudaRuntime, FakeCudaDriver};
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

/// Real PTX: the fake driver reads the entry signature from it, so the
/// dispatcher's two pointer arguments are validated against `.u64` params.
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

/// The three-resource image keeps `k` available for the post-sweep probe and
/// gives `k2` its own fake-driver-validated three-pointer signature.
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
.visible .entry kw(
    .param .u64 a,
    .param .u64 b
)
{
    ret;
}
";

const K2: MirFunctionId = MirFunctionId(2);

/// Two scalar-chain entries, each taking the CUDA kernel ABI: a read tensor
/// pointer, a count-one scalar pointer, and an output tensor pointer.
const SCALAR_CHAIN_PTX: &str = r"
.version 8.0
.target sm_80
.address_size 64
.visible .entry ka(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c
)
{
    ret;
}
.visible .entry kb(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c
)
{
    ret;
}
";

fn session() -> DeviceSession {
    session_over(FakeCudaDriver::with_devices(vec![CudaDeviceInfo {
        ordinal: 0,
        name: "fake".into(),
        uuid: "00000000-0000-0000-0000-000000000000".into(),
        total_bytes: 1 << 24,
        compute_capability: (12, 0),
        sm_count: 48,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 101_376,
        warp_size: 32,
        integrated: false,
        driver_version: 13_030,
        degraded: None,
    }]))
}

fn session_over(driver: FakeCudaDriver) -> DeviceSession {
    session_over_shared(SharedFakeCudaDriver::new(driver))
}

fn session_over_shared(driver: SharedFakeCudaDriver) -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(driver)));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(1 << 24),
    )
    .expect("fake cuda session")
}

/// A fake driver the test can still inspect after the session took ownership of
/// it: the session names a `DeviceRuntime`, so the only way back to the
/// driver's transfer log is a handle kept outside it.
struct SharedFakeCudaDriver {
    inner: std::sync::Arc<std::sync::Mutex<FakeCudaDriver>>,
    /// Inline arguments per launch, in parameter order: `Some` bytes for an
    /// inline argument, `None` for a buffer binding.
    inline_capture: Option<std::sync::Arc<std::sync::Mutex<Vec<Vec<Option<Vec<u8>>>>>>>,
}

impl SharedFakeCudaDriver {
    fn new(driver: FakeCudaDriver) -> Self {
        Self {
            inner: std::sync::Arc::new(std::sync::Mutex::new(driver)),
            inline_capture: None,
        }
    }

    fn new_capturing(
        driver: FakeCudaDriver,
    ) -> (
        Self,
        std::sync::Arc<std::sync::Mutex<Vec<Vec<Option<Vec<u8>>>>>>,
    ) {
        let capture = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        (
            Self {
                inner: std::sync::Arc::new(std::sync::Mutex::new(driver)),
                inline_capture: Some(std::sync::Arc::clone(&capture)),
            },
            capture,
        )
    }

    /// The same driver, for a test that inspects what the session launched.
    fn handle(&self) -> std::sync::Arc<std::sync::Mutex<FakeCudaDriver>> {
        std::sync::Arc::clone(&self.inner)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, FakeCudaDriver> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl radix_device_cuda::CudaDriver for SharedFakeCudaDriver {
    fn bound_ordinal(&self) -> Option<u32> {
        self.lock().bound_ordinal()
    }

    fn discover(&mut self) -> radix_device_cuda::CudaResult<Vec<CudaDeviceInfo>> {
        self.lock().discover()
    }

    fn bind(&mut self, ordinal: u32) -> radix_device_cuda::CudaResult<()> {
        self.lock().bind(ordinal)
    }

    fn load_module(
        &mut self,
        image: &[u8],
        entries: &[String],
    ) -> radix_device_cuda::CudaResult<radix_device_cuda::LoadedModule> {
        self.lock().load_module(image, entries)
    }

    fn alloc(&mut self, bytes: u64) -> radix_device_cuda::CudaResult<radix_device_cuda::HandleId> {
        self.lock().alloc(bytes)
    }

    fn memory_info(&mut self) -> radix_device_cuda::CudaResult<(u64, u64)> {
        self.lock().memory_info()
    }

    fn function_attributes(
        &mut self,
        module: radix_device_cuda::HandleId,
        entry: &str,
    ) -> radix_device_cuda::CudaResult<radix_device_cuda::FunctionAttributes> {
        self.lock().function_attributes(module, entry)
    }

    fn write(
        &mut self,
        id: radix_device_cuda::HandleId,
        offset: u64,
        bytes: &[u8],
    ) -> radix_device_cuda::CudaResult<()> {
        self.lock().write(id, offset, bytes)
    }

    fn write_async(
        &mut self,
        id: radix_device_cuda::HandleId,
        offset: u64,
        bytes: &[u8],
    ) -> radix_device_cuda::CudaResult<()> {
        self.lock().write_async(id, offset, bytes)
    }

    fn read_async(
        &mut self,
        id: radix_device_cuda::HandleId,
        offset: u64,
        len: u64,
    ) -> radix_device_cuda::CudaResult<radix_device_cuda::CudaTransferId> {
        self.lock().read_async(id, offset, len)
    }

    fn complete_readback(
        &mut self,
        transfer: radix_device_cuda::CudaTransferId,
    ) -> radix_device_cuda::CudaResult<Vec<u8>> {
        self.lock().complete_readback(transfer)
    }

    fn launch(
        &mut self,
        module: radix_device_cuda::HandleId,
        entry: &str,
        args: &[radix_device_cuda::DriverArg<'_>],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> radix_device_cuda::CudaResult<()> {
        let result = self.lock().launch(module, entry, args, grid, block);
        if let Some(capture) = &self.inline_capture {
            let bytes = args
                .iter()
                .map(|arg| match arg {
                    radix_device_cuda::DriverArg::Buffer(_) => None,
                    radix_device_cuda::DriverArg::Bytes(bytes) => Some(bytes.to_vec()),
                })
                .collect();
            capture
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(bytes);
        }
        result
    }

    fn read(
        &mut self,
        id: radix_device_cuda::HandleId,
        offset: u64,
        len: u64,
    ) -> radix_device_cuda::CudaResult<Vec<u8>> {
        self.lock().read(id, offset, len)
    }

    fn sync(&mut self) -> radix_device_cuda::CudaResult<()> {
        self.lock().sync()
    }

    fn release(&mut self, id: radix_device_cuda::HandleId) -> radix_device_cuda::CudaResult<()> {
        self.lock().release(id)
    }

    fn clear(&mut self, id: radix_device_cuda::HandleId) -> radix_device_cuda::CudaResult<()> {
        self.lock().clear(id)
    }

    fn clear_range(
        &mut self,
        id: radix_device_cuda::HandleId,
        offset: u64,
        len: u64,
    ) -> radix_device_cuda::CudaResult<()> {
        self.lock().clear_range(id, offset, len)
    }

    fn counters(&self) -> radix_device_cuda::DriverCounters {
        self.lock().counters()
    }

    fn gpu_timer_available(&self) -> Option<bool> {
        self.lock().gpu_timer_available()
    }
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
    dispatcher_over(session(), types, element_ty, element_count, shape)
}

fn dispatcher_over(
    session: DeviceSession,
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
    SessionKernelDispatcher::new(session, PTX.as_bytes().to_vec(), kernels, types)
        .expect("dispatcher")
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
    SessionKernelDispatcher::new(session(), PTX_K2.as_bytes().to_vec(), kernels, types)
        .expect("dispatcher")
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

fn fake_device(ordinal: u32, uuid: &str) -> CudaDeviceInfo {
    CudaDeviceInfo {
        ordinal,
        name: "fake".into(),
        uuid: uuid.into(),
        total_bytes: 1 << 24,
        compute_capability: (12, 0),
        sm_count: 48,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 101_376,
        warp_size: 32,
        integrated: false,
        driver_version: 13_030,
        degraded: None,
    }
}

/// A session over a CUDA runtime that spans `partitions` physical devices of
/// a fake machine with `devices` GPUs, admitted through the registry exactly
/// as `--device cuda --partitions N` does.
fn spanned_session(devices: u32, partitions: u32) -> Result<DeviceSession, String> {
    spanned_session_with_budget(
        devices,
        partitions,
        radix_device_core::policy::BudgetRequest::Derived,
    )
}

fn spanned_session_with_budget(
    devices: u32,
    partitions: u32,
    budget: radix_device_core::policy::BudgetRequest,
) -> Result<DeviceSession, String> {
    use radix_device_core::backend::{DeviceBackend, DeviceClass};
    use radix_device_core::runtime::DeviceRuntime;
    use radix_device_core::span::SpanningRuntime;
    let machine: Vec<CudaDeviceInfo> = (0..devices)
        .map(|ordinal| fake_device(ordinal, &format!("00000000-0000-0000-0000-{ordinal:012}")))
        .collect();
    let spanning = SpanningRuntime::across_devices(Box::new(move || {
        Ok(Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
            machine.clone(),
        ))) as Box<dyn DeviceRuntime>)
    }))
    .expect("first child");
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(spanning));
    let opened = registry
        .open_partitioned(
            DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Cuda)),
            budget,
            None,
            std::num::NonZeroU32::new(partitions).expect("nonzero"),
        )
        .map_err(|error| error.to_string())?;
    DeviceSession::from_opened(opened).map_err(|error| error.to_string())
}

/// `--device cuda --partitions 2` over two fake GPUs: the session reaches the
/// spanning runtime, and an upload and a ranged download return what was
/// written. The plain image carries no lane range, so launches stay whole.
#[test]
fn cuda_transport_round_trips_over_two_spanned_devices() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let kernels = vec![unit(
        K,
        "k",
        element_ty,
        6,
        &[3, 2],
        &[
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Write,
        ],
    )];
    let session = spanned_session(2, 2).expect("two partitions on two devices");
    let dispatcher =
        SessionKernelDispatcher::new(session, PTX.as_bytes().to_vec(), kernels, &mut types)
            .expect("dispatcher");
    let values = vec![-2.25, 1.5, 3.0, 4.5, -5.75, 6.25];
    let tensor = tensor(DenseStorage::F32(values.clone()));
    let _ = upload(&dispatcher, &tensor, Value::Float(-1.0));
    let restored = download(&dispatcher, &tensor);
    assert_eq!(
        restored,
        values
            .iter()
            .map(|value| Value::Float(f64::from(*value)))
            .collect::<Vec<_>>()
    );
}

/// More partitions than the fake machine has devices is refused by count,
/// before any session exists.
#[test]
fn cuda_spanned_session_is_refused_by_device_count() {
    let Err(message) = spanned_session(1, 2) else {
        panic!("two partitions on one device must be refused");
    };
    assert!(
        message.contains('2') && message.contains('1'),
        "the refusal names both counts: {message}"
    );
}

#[test]
fn cuda_transport_upload_rides_the_typed_byte_view() {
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
fn cuda_transport_values_backing_stays_element_wise() {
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
fn cuda_transport_values_chunked_large_download_decodes_each_piece() {
    // Just past the 4 MiB threshold, so the last chunk is a short remainder.
    const ELEMENTS: usize = 1_048_578;

    let expected: Vec<Value> = (0..ELEMENTS)
        .map(|index| Value::Float(index as f64 * 0.5))
        .collect();
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher_shaped(
        &mut types,
        element_ty,
        ELEMENTS,
        &[u64::try_from(ELEMENTS).expect("element count fits u64")],
    );
    let t = Rc::new(RefCell::new(
        TensorValue::try_contiguous(
            expected.clone(),
            vec![i64::try_from(ELEMENTS).expect("extent fits i64")],
        )
        .expect("values tensor"),
    ));
    let _ = upload(&d, &t, Value::Float(-1.0));
    let values = download(&d, &t);
    for index in 0..ELEMENTS {
        assert_eq!(values[index], expected[index], "element {index}");
    }

    let stats = d.borrow().transfers();
    assert_eq!(stats.downloads, 1, "one download, not one per chunk");
    assert_eq!(
        stats.typed_downloads, 0,
        "a values backing stays element-wise"
    );
    assert_eq!(stats.downloaded_bytes, u64::try_from(ELEMENTS * 4).unwrap());
    assert_eq!(stats.downloaded_elements, u64::try_from(ELEMENTS).unwrap());
}

#[test]
fn cuda_transport_download_restores_a_ranged_slice() {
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
fn cuda_transport_values_download_stays_element_wise() {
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
fn cuda_transport_f32_round_trips_over_the_fake_cuda_runtime() {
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
fn cuda_transport_i64_round_trips_over_the_fake_cuda_runtime() {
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
fn cuda_transport_fresh_output_is_born_typed() {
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
fn cuda_transport_round_trips_every_admitted_kind() {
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
fn cuda_transport_empty_f32_buffer_uploads_zero_bytes() {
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
fn cuda_transport_large_f32_round_trips() {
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
    for index in 0..ELEMENTS {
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
fn cuda_transport_chunked_large_download_enqueues_every_piece_first() {
    const ELEMENTS: usize = 1_310_723; // Five 1 MiB chunks and a three-element tail.
    const CHUNKS: u64 = 6;

    let expected: Vec<f32> = (0..ELEMENTS).map(|index| index as f32 * 0.5).collect();
    let shared = std::sync::Arc::new(std::sync::Mutex::new(FakeCudaDriver::with_devices(vec![
        fake_device(0, "00000000-0000-0000-0000-000000000000"),
    ])));
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher_over(
        session_over_shared(SharedFakeCudaDriver {
            inner: std::sync::Arc::clone(&shared),
            inline_capture: None,
        }),
        &mut types,
        element_ty,
        ELEMENTS,
        &[u64::try_from(ELEMENTS).expect("element count fits u64")],
    );
    let t = tensor_with_shape(DenseStorage::F32(expected.clone()), vec![ELEMENTS]);
    let _ = upload(&d, &t, Value::Float(-1.0));
    let values = download(&d, &t);
    assert_eq!(values.len(), expected.len());
    for (index, (value, expected)) in values.iter().zip(&expected).enumerate() {
        assert_eq!(
            *value,
            Value::Float(f64::from(*expected)),
            "element {index}"
        );
    }

    let bytes = u64::try_from(ELEMENTS * 4).expect("byte count fits u64");
    let stats = d.borrow().transfers();
    assert_eq!(stats.downloads, 1, "one download, not one per chunk");
    assert_eq!(stats.typed_downloads, 1);
    assert_eq!(stats.downloaded_bytes, bytes);
    assert_eq!(stats.downloaded_elements, u64::try_from(ELEMENTS).unwrap());

    let driver = shared.lock().expect("driver lock");
    let reads: Vec<_> = driver
        .transfer_ops()
        .iter()
        .filter(|op| matches!(op, radix_device_cuda::FakeTransferOp::Read { .. }))
        .collect();
    assert_eq!(
        reads.len(),
        usize::try_from(CHUNKS).expect("chunk count fits usize"),
        "one async read per chunk"
    );
    assert_eq!(driver.counters().async_reads, CHUNKS);
    let ops = driver.transfer_ops();
    let first_read = ops
        .iter()
        .position(|op| matches!(op, radix_device_cuda::FakeTransferOp::Read { .. }))
        .expect("a read");
    let first_complete = first_read
        + ops[first_read..]
            .iter()
            .position(|op| matches!(op, radix_device_cuda::FakeTransferOp::Complete { .. }))
            .expect("a completion");
    assert_eq!(
        first_complete - first_read,
        usize::try_from(CHUNKS).expect("chunk count fits usize"),
        "every chunk is enqueued before the first completion"
    );
    assert!(
        ops[first_read..first_complete]
            .iter()
            .all(|op| matches!(op, radix_device_cuda::FakeTransferOp::Read { .. })),
        "no blocking wait intervenes between the first read and the first completion"
    );
}

/// A chunked read that fails part-way completes the pieces it already
/// enqueued, so no pending readback is left behind.
#[test]
fn cuda_transport_chunked_read_drains_pending_pieces_on_error() {
    let shared = std::sync::Arc::new(std::sync::Mutex::new(FakeCudaDriver::with_devices(vec![
        fake_device(0, "00000000-0000-0000-0000-000000000000"),
    ])));
    let mut session = session_over_shared(SharedFakeCudaDriver {
        inner: std::sync::Arc::clone(&shared),
        inline_capture: None,
    });
    let buffer = session.alloc(4).expect("one chunk of buffer");
    session.write(buffer, 0, &[1, 2, 3, 4]).expect("write");
    let mut sunk = Vec::new();
    // The second piece runs past the allocation, so submission fails after the
    // first piece is already queued.
    session
        .read_chunked(buffer, 0, 8, 4, |offset, _| sunk.push(offset))
        .expect_err("the second piece is out of range");
    assert!(sunk.is_empty(), "a failed read hands no piece to the sink");

    let ops = shared.lock().expect("driver lock").transfer_ops().to_vec();
    let reads = ops
        .iter()
        .filter(|op| matches!(op, radix_device_cuda::FakeTransferOp::Read { .. }))
        .count();
    let completes = ops
        .iter()
        .filter(|op| matches!(op, radix_device_cuda::FakeTransferOp::Complete { .. }))
        .count();
    assert_eq!(reads, 1, "only the in-range piece was enqueued");
    assert_eq!(completes, 1, "and that piece was drained, not leaked");
}

/// A session read of 5 MiB names the typed backing; the dispatcher reached it.
#[test]
fn cuda_transport_aliased_read_binding_uploads_once_then_frees() {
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

/// The fake CUDA driver exposes both queued launches and actual buffer releases;
/// no physical device or kernel execution is involved in this lifecycle check.
#[test]
fn overlapping_views_keep_pending_read_resident_until_last_drop() {
    let driver = SharedFakeCudaDriver::new(FakeCudaDriver::with_devices(vec![fake_device(
        0,
        "00000000-0000-0000-0000-000000000000",
    )]));
    let observed = driver.handle();
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dispatcher = dispatcher_over(
        session_over_shared(driver),
        &mut types,
        element_ty,
        6,
        &[3, 2],
    );
    let base = tensor(DenseStorage::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let view = |offset| {
        Rc::new(RefCell::new(
            base.borrow().view(vec![2, 2], vec![2, 1], offset).unwrap(),
        ))
    };
    let first = view(0);
    let sibling = view(2);
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [Value::Tensor(Rc::clone(&first))];
    let output = hook
        .borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("submit read");
    let token = first.borrow().device_residency().unwrap().0;
    assert!(observed.lock().unwrap().pending_launches() > 0);
    let releases = observed.lock().unwrap().counters().buffer_releases;
    let live = dispatcher.borrow().live_handle_count();
    drop(args);
    drop(first);
    drop(base);
    dispatcher.borrow_mut().sweep();
    assert_eq!(
        observed.lock().unwrap().counters().buffer_releases,
        releases
    );
    assert!(observed.lock().unwrap().pending_launches() > 0);
    assert_eq!(dispatcher.borrow().live_handle_count(), live);

    dispatcher.borrow_mut().flush().expect("settle read");
    let backing = sibling.borrow().data.clone();
    for index in 0..backing.len() {
        assert!(backing.set(index, &Value::Float(-1.0)));
    }
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 6 })
        .expect("read sibling backing");
    for (index, expected) in [(2, 3.0), (3, 4.0), (4, 5.0), (5, 6.0)] {
        assert_eq!(
            sibling.borrow().read_physical(index),
            Some(Value::Float(expected))
        );
    }
    drop(backing);
    drop(sibling);
    dispatcher.borrow_mut().sweep();
    assert_eq!(dispatcher.borrow().live_handle_count(), live - 1);
    // CUDA parks the released allocation in its pool instead of freeing it.
    assert_eq!(
        observed.lock().unwrap().counters().buffer_releases,
        releases
    );
    dispatcher.borrow_mut().sweep();
    assert_eq!(dispatcher.borrow().live_handle_count(), live - 1);
    // CUDA parks the released allocation in its pool instead of freeing it.
    assert_eq!(
        observed.lock().unwrap().counters().buffer_releases,
        releases
    );
    let error = hook
        .borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 1 })
        .expect_err("stale token refused");
    assert_eq!(error.issue, E_DEVICE_INVALID_HANDLE);
    drop(output);
}

#[test]
fn cuda_transport_f64_repeated_dispatch_reuses_one_upload() {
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

/// The driver-load window rides the session's compile timing into the run
/// receipt: at least the fake driver's configured delay, unchanged by a
/// second launch of the same kernel (the module is cached), and distinct
/// from the Metal-only compile windows, which stay zero.
#[test]
fn cuda_driver_module_load_ns_covers_the_delay_once_and_metal_windows_stay_zero() {
    const DELAY_NS: u64 = 5_000_000;
    let driver = FakeCudaDriver::with_devices(vec![CudaDeviceInfo {
        ordinal: 0,
        name: "fake".into(),
        uuid: "00000000-0000-0000-0000-000000000000".into(),
        total_bytes: 1 << 24,
        compute_capability: (12, 0),
        sm_count: 48,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 101_376,
        warp_size: 32,
        integrated: false,
        driver_version: 13_030,
        degraded: None,
    }])
    .with_module_load_delay(std::time::Duration::from_nanos(DELAY_NS));
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher_over(session_over(driver), &mut types, element_ty, 6, &[3, 2]);
    let t = tensor(DenseStorage::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));

    let hook: ResidencyHook = d.clone();
    let mut args = [Value::Tensor(Rc::clone(&t))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("first launch");
    d.borrow_mut().flush().expect("flush after first launch");
    let after_first = d.borrow().receipt().driver_module_load_ns;
    assert!(
        after_first >= DELAY_NS,
        "the driver-load window covers the configured delay: {after_first}"
    );
    // The Metal source-to-library and pipeline windows are Metal-only.
    assert_eq!(d.borrow().module_compile_timing(), (0, 0));

    let mut args = [Value::Tensor(Rc::clone(&t))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("second launch reuses the compiled module");
    d.borrow_mut().flush().expect("flush after second launch");
    let after_second = d.borrow().receipt().driver_module_load_ns;
    assert_eq!(
        after_second, after_first,
        "a second launch of the same kernel loads no module"
    );
}

/// "Model" bytes are the first-use uploads only: a fresh `[3,2]` f32 tensor
/// sends 24 bytes once, and a stale re-upload after a host write grows
/// `uploaded_bytes` without growing `first_use_bytes` or its time window.
#[test]
fn first_use_upload_counters_cover_the_first_upload_and_not_a_stale_re_upload() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher(&mut types, element_ty);
    let t = tensor(DenseStorage::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let hook: ResidencyHook = d.clone();
    let mut args = [Value::Tensor(Rc::clone(&t))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("first launch");
    let first = d.borrow().transfers();
    assert_eq!(first.first_use_bytes, 24);
    assert!(first.first_use_bytes <= first.uploaded_bytes);
    let timing = d.borrow().receipt().transfer_timing;
    let first_use_write_api_ns = timing.first_use_write_api_ns;
    assert!(
        timing.first_use_write_api_ns <= timing.write_api_ns,
        "the first-use window is a subset of the total write window"
    );

    // A host write stales the device copy; the next launch re-uploads the
    // backing (24 more bytes), and the model figures must not grow.
    assert!(t.borrow().set_value_at(0, Value::Float(9.0)).is_some());
    let mut args = [Value::Tensor(Rc::clone(&t))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("second launch re-uploads");
    let second = d.borrow().transfers();
    assert_eq!(second.uploaded_bytes, first.uploaded_bytes + 24);
    assert_eq!(second.first_use_bytes, 24);
    let timing = d.borrow().receipt().transfer_timing;
    assert!(
        timing.first_use_write_api_ns <= timing.write_api_ns,
        "the stale re-upload adds write time outside the first-use window"
    );
    assert_eq!(
        timing.first_use_write_api_ns, first_use_write_api_ns,
        "the stale re-upload does not grow the first-use window"
    );
}

/// One read `[4]` f32 tensor, one count-one i32 scalar on its own resource
/// slot, and one fresh `[4]` f32 output: the CUDA scalar-chain shape.
fn scalar_chain_unit(function: MirFunctionId, entry: &str, types: &mut TypeTable) -> KernelUnit {
    scalar_chain_unit_with_width(function, entry, types, NumericWidth::I32)
}

/// [`scalar_chain_unit`] with the scalar parameter at `width`: the host slot's
/// element type, which the dispatcher's transport admits or refuses by width.
fn scalar_chain_unit_with_width(
    function: MirFunctionId,
    entry: &str,
    types: &mut TypeTable,
    width: NumericWidth,
) -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    let fractus_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let scalar_ty = MirType::semantic(types.sized_numeric(Primitive::Int, width));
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

/// The dispatcher on the CUDA scalar ABI: every count-one resource is a
/// pointer, so scalar slots come from the persistent argument arena.
fn chain_dispatcher() -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = TypeTable::new();
    let kernels = vec![
        scalar_chain_unit(K, "ka", &mut types),
        scalar_chain_unit(K2, "kb", &mut types),
    ];
    let dispatcher = SessionKernelDispatcher::new(
        session(),
        SCALAR_CHAIN_PTX.as_bytes().to_vec(),
        kernels,
        &types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_scalars_by_buffer(true);
    // The CUDA KIR override must not affect this legacy pointer entry.
    dispatcher.borrow_mut().set_cuda_kir_inline(true);
    dispatcher
}

#[test]
fn cuda_scalar_chain_uses_one_arena_chunk_and_recycles_after_flush() {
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

const SLAB_ROWS: usize = 8;
const SLAB_COLS: usize = 512;
const SLAB_BYTES: usize = SLAB_ROWS * SLAB_COLS * 4;

/// Kernel `k` (a lane grid writing two tensors) and `k2` (a single lane over
/// three), whose first resource is the program buffer `10`: a binding of the
/// same host array under another id, which a plan may place differently.
fn slab_units(types: &mut TypeTable) -> (Vec<KernelUnit>, radix_types::TypeId) {
    use MirKernelResourceAccess::{Read, Write};
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = [SLAB_ROWS as u64, SLAB_COLS as u64];
    let count = (SLAB_ROWS * SLAB_COLS) as u64;
    let mut k = unit(K, "k", element_ty, count, &shape, &[Write, Write]);
    k.plan = CollectionKernelPlan::LaneGrid {
        source_resource: Some(0),
        rank: 2,
        nested_workgroup: None,
        group_outer_axes: None,
        head_axes: vec![],
    };
    let mut k2 = unit(K2, "k2", element_ty, count, &shape, &[Read, Read, Write]);
    k2.plan = CollectionKernelPlan::SingleLane;
    k2.resources[0].buffer.id = BufferId(10);
    (vec![k, k2], element_ty)
}

fn slab_dispatcher(
    launchable: bool,
) -> (
    Rc<RefCell<SessionKernelDispatcher>>,
    Vec<KernelUnit>,
    Rc<RefCell<TensorValue>>,
) {
    let mut types = TypeTable::new();
    let (units, _) = slab_units(&mut types);
    let origins = [
        (
            0,
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
        ),
        (
            1,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
    ];
    let kernels: Vec<span_plan::PlacementKernel<'_>> = units
        .iter()
        .zip([
            span_plan::StaticSpan::Splits,
            span_plan::StaticSpan::Replicates,
        ])
        .zip(["k", "k2"])
        .map(|((unit, span), name)| span_plan::PlacementKernel {
            name,
            unit,
            span,
            slab_origins: if name == "k" { &origins } else { &[] },
            rows_per_workgroup: None,
            read_windows: None,
        })
        .collect();
    let plan = span_plan::PlacementPlan::build(
        &kernels,
        &[],
        |_| launchable,
        span_plan::PlacementLimits {
            min_budget: Some(SLAB_BYTES as u64 - 1),
            partitions: 2,
        },
    );
    let dispatcher = SessionKernelDispatcher::new(
        spanned_session_with_budget(
            2,
            2,
            radix_device_core::policy::BudgetRequest::Declared(SLAB_BYTES as u64 - 1),
        )
        .expect("two fake GPUs"),
        PTX_K2.as_bytes().to_vec(),
        units.clone(),
        &mut types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_placement(plan);
    let values: Vec<f32> = (0..SLAB_ROWS * SLAB_COLS).map(|i| i as f32 * 0.5).collect();
    let host = tensor_with_shape(DenseStorage::F32(values), vec![SLAB_ROWS, SLAB_COLS]);
    (dispatcher, units, host)
}

fn bind_as(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    host: &Rc<RefCell<TensorValue>>,
    entry: &str,
    resource: &DeviceResource,
) -> DeviceToken {
    dispatcher
        .borrow_mut()
        .bind_tensor_for(
            host,
            F32_KIND,
            Some((entry, resource)),
            radix::module::lexer::Span::default(),
            0,
        )
        .expect("binds")
        .0
}

const F32_KIND: ElementKind = ElementKind {
    scalar: ScalarKind::F32,
    lanes: None,
};

/// A slab uploads one owned share per write: the host stages one share, each
/// partition holds only its share, and a host read gathers the owners.
#[test]
fn a_slab_uploads_in_per_share_writes_and_gathers_on_read() {
    let (dispatcher, units, host) = slab_dispatcher(true);
    let expected = host.borrow().data.to_values();
    let token = bind_as(&dispatcher, &host, "k", &units[0].resources[0]);
    let receipt = dispatcher.borrow().receipt();
    let span = receipt.runtime.span.as_ref().expect("spanned");
    let rows = &span.placement;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].layout, radix_device_core::runtime::LayoutKind::Slab);
    assert_eq!(rows[0].axis, Some(0));
    assert_eq!(rows[0].align_rows, Some(1));
    assert_eq!(rows[0].shares, vec![SLAB_BYTES as u64 / 2; 2]);
    let capacity = span.capacity.as_ref().expect("capacity");
    assert_eq!(capacity.slab_bytes, SLAB_BYTES as u64);
    assert_eq!(capacity.replicated_bytes, 0);
    assert_eq!(
        capacity.peak_per_partition,
        vec![SLAB_BYTES as u64 / 2; 2],
        "no partition holds the whole tensor"
    );
    assert_eq!(span.host_scatters, 2, "one write per share");
    // Peak staging is one share, not the tensor.
    let staging = receipt.peak_host_transfer_staging_bytes;
    assert!((SLAB_BYTES / 2..SLAB_BYTES).contains(&staging), "{staging}");
    assert_eq!(receipt.transfers.uploaded_bytes, SLAB_BYTES as u64);
    // The host copy is clobbered, then the gather returns what was uploaded.
    let backing = host.borrow().data.clone();
    for index in 0..backing.len() {
        assert!(backing.set(index, &Value::Float(-1.0)));
    }
    let hook: ResidencyHook = dispatcher.clone();
    hook.borrow_mut()
        .make_host_current(
            token,
            ElementRange {
                start: 0,
                end: backing.len(),
            },
        )
        .expect("gather");
    assert_eq!(host.borrow().data.to_values(), expected);
}

/// A role without a launch form demotes the slab to a replica
/// and the placement row names the binding that kept it one.
#[test]
fn a_role_without_a_launch_form_stays_a_named_replica() {
    let (dispatcher, units, host) = slab_dispatcher(false);
    // Note: use an ample budget so only `!launchable` forces the replica.
    let _ = (dispatcher, units, host);
    let mut types = TypeTable::new();
    let (units, _) = slab_units(&mut types);
    let origins = [
        (
            0,
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
        ),
        (
            1,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
    ];
    let kernels: Vec<span_plan::PlacementKernel<'_>> = units
        .iter()
        .zip([
            span_plan::StaticSpan::Splits,
            span_plan::StaticSpan::Replicates,
        ])
        .zip(["k", "k2"])
        .map(|((unit, span), name)| span_plan::PlacementKernel {
            name,
            unit,
            span,
            slab_origins: if name == "k" { &origins } else { &[] },
            rows_per_workgroup: None,
            read_windows: None,
        })
        .collect();
    let plan = span_plan::PlacementPlan::build(
        &kernels,
        &[],
        |_| false,
        span_plan::PlacementLimits {
            min_budget: Some(SLAB_BYTES as u64 - 1),
            partitions: 2,
        },
    );
    let dispatcher = SessionKernelDispatcher::new(
        spanned_session(2, 2).expect("two fake GPUs"),
        PTX_K2.as_bytes().to_vec(),
        units.clone(),
        &mut types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_placement(plan);
    let values: Vec<f32> = (0..SLAB_ROWS * SLAB_COLS).map(|i| i as f32 * 0.5).collect();
    let host = tensor_with_shape(DenseStorage::F32(values), vec![SLAB_ROWS, SLAB_COLS]);
    bind_as(&dispatcher, &host, "k", &units[0].resources[0]);
    let receipt = dispatcher.borrow().receipt();
    let span = receipt.runtime.span.as_ref().expect("spanned");
    assert_eq!(
        span.placement[0].layout,
        radix_device_core::runtime::LayoutKind::Replica
    );
    let forced = span.placement[0].forced_by.as_deref().expect("forced_by");
    assert!(forced.starts_with("k binding 0"), "{forced}");
    assert_eq!(span.capacity.as_ref().expect("capacity").slab_bytes, 0);
}

/// Budget-aware placement (Design Step 2): a slab-eligible buffer stays a
/// replica when it fits comfortably inside the per-partition budget, and
/// records the budget reason on its placement row.
#[test]
fn a_small_slab_candidate_stays_a_replica_when_it_fits_the_budget() {
    let mut types = TypeTable::new();
    let (units, _) = slab_units(&mut types);
    let origins = [
        (
            0,
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
        ),
        (
            1,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
    ];
    let kernels: Vec<span_plan::PlacementKernel<'_>> = units
        .iter()
        .zip([
            span_plan::StaticSpan::Splits,
            span_plan::StaticSpan::Replicates,
        ])
        .zip(["k", "k2"])
        .map(|((unit, span), name)| span_plan::PlacementKernel {
            name,
            unit,
            span,
            slab_origins: if name == "k" { &origins } else { &[] },
            rows_per_workgroup: None,
            read_windows: None,
        })
        .collect();
    let plan = span_plan::PlacementPlan::build(
        &kernels,
        &[],
        |_| true,
        span_plan::PlacementLimits {
            min_budget: Some(SLAB_BYTES as u64 * 4),
            partitions: 2,
        },
    );
    let dispatcher = SessionKernelDispatcher::new(
        spanned_session(2, 2).expect("two fake GPUs"),
        PTX_K2.as_bytes().to_vec(),
        units.clone(),
        &mut types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_placement(plan);
    let values: Vec<f32> = (0..SLAB_ROWS * SLAB_COLS).map(|i| i as f32 * 0.5).collect();
    let host = tensor_with_shape(DenseStorage::F32(values), vec![SLAB_ROWS, SLAB_COLS]);
    bind_as(&dispatcher, &host, "k", &units[0].resources[0]);
    let receipt = dispatcher.borrow().receipt();
    let span = receipt.runtime.span.as_ref().expect("spanned");
    assert_eq!(
        span.placement[0].layout,
        radix_device_core::runtime::LayoutKind::Replica
    );
    let forced = span.placement[0].forced_by.as_deref().expect("forced_by");
    assert!(forced.contains("fits per-partition budget"), "{forced}");
    assert_eq!(span.capacity.as_ref().expect("capacity").slab_bytes, 0);
}

/// A later binding that places the same array another way moves it, and the
/// audit says so.
#[test]
fn a_conflicting_binding_relays_the_buffer_out_and_is_audited() {
    let mut types = TypeTable::new();
    let (units, _) = slab_units(&mut types);
    let origins = [
        (
            0,
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
        ),
        (
            1,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
    ];
    let kernels: Vec<span_plan::PlacementKernel<'_>> = units
        .iter()
        .zip([
            span_plan::StaticSpan::Splits,
            span_plan::StaticSpan::Replicates,
        ])
        .zip(["k", "k2"])
        .map(|((unit, span), name)| span_plan::PlacementKernel {
            name,
            unit,
            span,
            slab_origins: if name == "k" { &origins } else { &[] },
            rows_per_workgroup: None,
            read_windows: None,
        })
        .collect();
    let plan = span_plan::PlacementPlan::build(
        &kernels,
        &[],
        |_| true,
        span_plan::PlacementLimits {
            min_budget: Some(SLAB_BYTES as u64 - 1),
            partitions: 2,
        },
    );
    let dispatcher = SessionKernelDispatcher::new(
        spanned_session_with_budget(
            2,
            2,
            radix_device_core::policy::BudgetRequest::Declared(
                SLAB_BYTES as u64 + SLAB_BYTES as u64 / 2,
            ),
        )
        .expect("two fake GPUs"),
        PTX_K2.as_bytes().to_vec(),
        units.clone(),
        &mut types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_placement(plan);
    let values: Vec<f32> = (0..SLAB_ROWS * SLAB_COLS).map(|i| i as f32 * 0.5).collect();
    let host = tensor_with_shape(DenseStorage::F32(values), vec![SLAB_ROWS, SLAB_COLS]);
    let expected = host.borrow().data.to_values();
    // Hold one replica-sized buffer live so `host` exceeds the per-partition
    // budget as a replica and allocates as a slab; then release the pressure
    // so `k2` can relayout `host` to a replica.
    let pressure = dispatcher
        .borrow_mut()
        .session
        .alloc(SLAB_BYTES as u64)
        .expect("pressure alloc");
    let first = bind_as(&dispatcher, &host, "k", &units[0].resources[0]);
    dispatcher
        .borrow_mut()
        .session
        .release(pressure)
        .expect("release pressure");
    let moved = bind_as(&dispatcher, &host, "k2", &units[1].resources[0]);
    assert_ne!(first, moved, "a new allocation");
    let receipt = dispatcher.borrow().receipt();
    let span = receipt.runtime.span.as_ref().expect("spanned");
    assert_eq!(
        span.placement.len(),
        1,
        "the slab is gone: {:?}",
        span.placement
    );
    assert_eq!(
        span.placement[0].layout,
        radix_device_core::runtime::LayoutKind::Replica
    );
    assert!(
        receipt.span_avoidable.contains(&(
            "k2".to_owned(),
            span_plan::Avoidable::LayoutConflict {
                first_entry: "k".to_owned(),
                second_entry: "k2".to_owned(),
            }
        )),
        "{:?}",
        receipt.span_avoidable
    );
    // The same view, bound again, still finds its buffer; the data survived.
    assert_eq!(
        bind_as(&dispatcher, &host, "k2", &units[1].resources[0]),
        moved
    );
    let hook: ResidencyHook = dispatcher.clone();
    hook.borrow_mut()
        .make_host_current(
            moved,
            ElementRange {
                start: 0,
                end: SLAB_ROWS * SLAB_COLS,
            },
        )
        .expect("read back");
    assert_eq!(host.borrow().data.to_values(), expected);
}

/// Two disjoint written views of one slab-laid backing both keep their device
/// values when the first written bind relayouts the backing to a replica.
#[test]
fn two_disjoint_written_views_read_device_values_after_a_relayout() {
    use MirKernelResourceAccess::Write;
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let mut kw = unit(K, "kw", element_ty, 16, &[4, 4], &[Write, Write]);
    kw.plan = CollectionKernelPlan::LaneGrid {
        source_resource: Some(0),
        rank: 2,
        nested_workgroup: None,
        group_outer_axes: None,
        head_axes: vec![],
    };
    let origins = [(
        0,
        InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
    )];
    let kernels: Vec<span_plan::PlacementKernel<'_>> = vec![span_plan::PlacementKernel {
        name: "kw",
        unit: &kw,
        span: span_plan::StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: None,
    }];
    // One 64-byte replica exceeds the 63-byte partition budget, so the whole
    // backing settles as a slab.
    let plan = span_plan::PlacementPlan::build(
        &kernels,
        &[],
        |_| true,
        span_plan::PlacementLimits {
            min_budget: Some(63),
            partitions: 2,
        },
    );
    let dispatcher = SessionKernelDispatcher::new(
        spanned_session(2, 2).expect("two fake GPUs"),
        PTX_K2.as_bytes().to_vec(),
        vec![kw.clone()],
        &mut types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_placement(plan);

    let values: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
    let base = tensor_with_shape(DenseStorage::F32(values), vec![4, 4]);
    let expected = base.borrow().data.to_values();
    let old = bind_as(&dispatcher, &base, "kw", &kw.resources[0]);
    let receipt = dispatcher.borrow().receipt();
    let span = receipt.runtime.span.as_ref().expect("spanned");
    assert_eq!(
        span.placement[0].layout,
        radix_device_core::runtime::LayoutKind::Slab
    );

    // Elements 4..8 and 8..12: byte ranges 16..32 and 32..48 of one backing.
    let view = |offset: isize| {
        Rc::new(RefCell::new(
            base.borrow()
                .view(vec![2, 2], vec![2, 1], offset)
                .expect("view"),
        ))
    };
    let first = view(4);
    let second = view(8);
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [
        Value::Tensor(Rc::clone(&first)),
        Value::Tensor(Rc::clone(&second)),
    ];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch");
    dispatcher.borrow_mut().flush().expect("flush");

    let receipt = dispatcher.borrow().receipt();
    assert!(
        receipt.span_avoidable.contains(&(
            "kw".to_owned(),
            span_plan::Avoidable::LayoutConflict {
                first_entry: "kw".to_owned(),
                second_entry: "kw".to_owned(),
            }
        )),
        "{:?}",
        receipt.span_avoidable
    );
    let stats = dispatcher.borrow().transfers();
    assert_eq!(stats.uploads, 2, "the slab upload and the relayout upload");
    assert_eq!(stats.downloads, 1, "the relayout gathers the slab first");
    assert_eq!(stats.downloaded_elements, 16);
    let moved = first.borrow().device_residency().expect("resident").0;

    assert_ne!(old, moved);
    assert_eq!(dispatcher.borrow().residency.resolve(old.0), moved.0);

    // The host copy is clobbered, then the moved replica restores both ranges.
    let backing = base.borrow().data.clone();
    for index in 0..backing.len() {
        assert!(backing.set(index, &Value::Float(-1.0)));
    }
    hook.borrow_mut()
        .make_host_current(moved, ElementRange { start: 0, end: 16 })
        .expect("gather");
    for (view, offset) in [(&first, 4_usize), (&second, 8_usize)] {
        let view = view.borrow();
        for index in 0..4 {
            assert_eq!(
                view.read_physical(offset + index),
                Some(expected[offset + index].clone()),
                "view element {index}"
            );
        }
    }
    assert_eq!(bind_as(&dispatcher, &first, "kw", &kw.resources[0]), moved);
    let live = dispatcher.borrow().live_handle_count();
    drop(args);
    drop(first);
    drop(base);
    dispatcher.borrow_mut().sweep();
    assert_eq!(dispatcher.borrow().live_handle_count(), live);
    assert_eq!(dispatcher.borrow().residency.resolve(old.0), moved.0);
    drop(backing);
    drop(second);
    dispatcher.borrow_mut().sweep();
    assert_eq!(dispatcher.borrow().live_handle_count(), live - 1);
    assert!(dispatcher.borrow().residency.get_resolved(old.0).is_none());
    assert!(
        dispatcher
            .borrow()
            .residency
            .get_resolved(moved.0)
            .is_none()
    );
    let error = hook
        .borrow_mut()
        .make_host_current(old, ElementRange { start: 0, end: 1 })
        .expect_err("old relayout token is stale after last view drops");
    assert_eq!(error.issue, E_DEVICE_INVALID_HANDLE);
}

/// Without budget information a slab-eligible buffer is a replica, named as
/// such, rather than a slab: the policy never guesses a budget.
#[test]
fn an_unknown_budget_keeps_a_slab_candidate_a_replica() {
    let mut types = TypeTable::new();
    let (units, _) = slab_units(&mut types);
    let origins = [
        (
            0,
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
        ),
        (
            1,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
    ];
    let kernels: Vec<span_plan::PlacementKernel<'_>> = units
        .iter()
        .zip([
            span_plan::StaticSpan::Splits,
            span_plan::StaticSpan::Replicates,
        ])
        .zip(["k", "k2"])
        .map(|((unit, span), name)| span_plan::PlacementKernel {
            name,
            unit,
            span,
            slab_origins: if name == "k" { &origins } else { &[] },
            rows_per_workgroup: None,
            read_windows: None,
        })
        .collect();
    let plan = span_plan::PlacementPlan::build(
        &kernels,
        &[],
        |_| true,
        span_plan::PlacementLimits {
            min_budget: None,
            partitions: 2,
        },
    );
    let dispatcher = SessionKernelDispatcher::new(
        spanned_session(2, 2).expect("two fake GPUs"),
        PTX_K2.as_bytes().to_vec(),
        units.clone(),
        &mut types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_placement(plan);
    let values: Vec<f32> = (0..SLAB_ROWS * SLAB_COLS).map(|i| i as f32 * 0.5).collect();
    let host = tensor_with_shape(DenseStorage::F32(values), vec![SLAB_ROWS, SLAB_COLS]);
    bind_as(&dispatcher, &host, "k", &units[0].resources[0]);
    let receipt = dispatcher.borrow().receipt();
    let span = receipt.runtime.span.as_ref().expect("spanned");
    assert_eq!(
        span.placement[0].layout,
        radix_device_core::runtime::LayoutKind::Replica
    );
    let forced = span.placement[0].forced_by.as_deref().expect("forced_by");
    assert_eq!(forced, "budget unknown");
    assert_eq!(span.capacity.as_ref().expect("capacity").slab_bytes, 0);
}

/// A slab whose aligned owned rows cannot coincide with the split launch's
/// even lane shares stays a replica with the misalignment named: the planner
/// never emits a launch the runtime would refuse.
#[test]
fn misaligned_lane_shares_keep_a_slab_candidate_a_replica() {
    let mut types = TypeTable::new();
    let (units, _) = slab_units(&mut types);
    let origins = [
        (
            0,
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
        ),
        (
            1,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
    ];
    let kernels: Vec<span_plan::PlacementKernel<'_>> = units
        .iter()
        .zip([
            span_plan::StaticSpan::Splits,
            span_plan::StaticSpan::Replicates,
        ])
        .zip(["k", "k2"])
        .map(|((unit, span), name)| span_plan::PlacementKernel {
            name,
            unit,
            span,
            slab_origins: if name == "k" { &origins } else { &[] },
            rows_per_workgroup: None,
            read_windows: None,
        })
        .collect();
    let mut plan = span_plan::PlacementPlan::build(
        &kernels,
        &[],
        |_| true,
        span_plan::PlacementLimits {
            min_budget: Some(SLAB_BYTES as u64 - 1),
            partitions: 2,
        },
    );
    // 8 lanes at an alignment of 8 rows over 2 partitions: the slab owns 8/0
    // rows, the split launch takes 4/4 lanes.
    plan.force_verdict(
        BufferId(0),
        span_plan::Verdict::Slab {
            align_rows: 8,
            halo_bytes: 0,
        },
    );
    let dispatcher = SessionKernelDispatcher::new(
        spanned_session(2, 2).expect("two fake GPUs"),
        PTX_K2.as_bytes().to_vec(),
        units.clone(),
        &mut types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_placement(plan);
    let values: Vec<f32> = (0..SLAB_ROWS * SLAB_COLS).map(|i| i as f32 * 0.5).collect();
    let host = tensor_with_shape(DenseStorage::F32(values), vec![SLAB_ROWS, SLAB_COLS]);
    bind_as(&dispatcher, &host, "k", &units[0].resources[0]);
    let receipt = dispatcher.borrow().receipt();
    let span = receipt.runtime.span.as_ref().expect("spanned");
    assert_eq!(
        span.placement[0].layout,
        radix_device_core::runtime::LayoutKind::Replica
    );
    let forced = span.placement[0].forced_by.as_deref().expect("forced_by");
    assert_eq!(
        forced,
        "lane shares misaligned (8 lanes, align 8 rows, 2 partitions)"
    );
    assert_eq!(span.capacity.as_ref().expect("capacity").slab_bytes, 0);
}

/// Production dispatch evaluates all candidate bindings of a launch together via
/// `layouts_for_backings` / `choose_layouts`: two 6,000-byte budget-gated slab candidates
/// under an 8,000-byte budget across two partitions promote together to `Slab` (3,000 + 3,000 =
/// 6,000 <= 8,000) instead of greedily placing binding 0 as a 6,000-byte `Replica` and OOMing
/// when binding 1 allocates its 3,000-byte `Slab`.
#[test]
fn dispatch_promotes_pair_of_large_slab_candidates_together_under_budget() {
    use MirKernelResourceAccess::Read;

    const ROWS: usize = 1500;
    const BYTES: u64 = (ROWS * 4) as u64; // 6,000 B each
    const BUDGET: u64 = 8_000;

    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let mut k = unit(
        K,
        "k",
        element_ty,
        ROWS as u64,
        &[ROWS as u64],
        &[Read, Read],
    );
    k.plan = CollectionKernelPlan::LaneGrid {
        source_resource: Some(0),
        rank: 1,
        nested_workgroup: None,
        group_outer_axes: None,
        head_axes: vec![],
    };
    let origins = [
        (
            0,
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
        ),
        (
            1,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
    ];
    let gather_windows = [
        (
            0,
            radix_kir::program::ReadWindow {
                target: radix_kir::WriteTarget::Buffer("b0".to_owned()),
                relative: None,
                absolute: Some((radix_kir::Size::lit(0), radix_kir::Size::lit(BYTES))),
            },
        ),
        (
            1,
            radix_kir::program::ReadWindow {
                target: radix_kir::WriteTarget::Buffer("b1".to_owned()),
                relative: None,
                absolute: Some((radix_kir::Size::lit(0), radix_kir::Size::lit(BYTES))),
            },
        ),
    ];
    let kernels = [span_plan::PlacementKernel {
        name: "k",
        unit: &k,
        span: span_plan::StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: Some(&gather_windows),
    }];
    let plan = span_plan::PlacementPlan::build(
        &kernels,
        &[],
        |_| true,
        span_plan::PlacementLimits {
            min_budget: Some(BUDGET),
            partitions: 2,
        },
    );
    let dispatcher = SessionKernelDispatcher::new(
        spanned_session_with_budget(
            2,
            2,
            radix_device_core::policy::BudgetRequest::Declared(BUDGET),
        )
        .expect("two fake GPUs with 8000 B budget"),
        PTX_K2.as_bytes().to_vec(),
        vec![k.clone()],
        &mut types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_placement(plan);

    let a = tensor_with_shape(DenseStorage::F32(vec![1.0; ROWS]), vec![ROWS]);
    let b = tensor_with_shape(DenseStorage::F32(vec![2.0; ROWS]), vec![ROWS]);
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [Value::Tensor(Rc::clone(&a)), Value::Tensor(Rc::clone(&b))];
    // Both bindings are allocated and uploaded as slabs before launch preflight; the hand-written
    // non-KIR PTX fixture carries no KIR slab window proof, so launch preflight refuses with
    // `slab_buffer_in_launch` rather than OOMing at allocation time.
    let err = hook
        .borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect_err("non-KIR PTX fixture has no typed slab window proof");
    assert!(
        err.args
            .iter()
            .any(|(k, v)| k == "refusal" && v == "slab_buffer_in_launch"),
        "expected slab launch preflight refusal (not OOM): {err:?}"
    );

    let receipt = dispatcher.borrow().receipt();
    let span = receipt.runtime.span.as_ref().expect("spanned");
    assert_eq!(span.placement.len(), 2, "{:?}", span.placement);
    for row in &span.placement {
        assert_eq!(
            row.layout,
            radix_device_core::runtime::LayoutKind::Slab,
            "both large candidates must be slabbed: {:?}",
            span.placement
        );
        assert_eq!(row.shares, vec![BYTES / 2; 2]);
    }
    let capacity = span.capacity.as_ref().expect("capacity");
    assert_eq!(capacity.replicated_bytes, 0);
    assert_eq!(capacity.slab_bytes, BYTES * 2);
    assert_eq!(capacity.peak_per_partition, vec![BYTES; 2]);

    // When both replicas fit together under a 16,000 B budget, dispatch keeps both as Replicas
    // and completes the launch cleanly.
    const LARGE_BUDGET: u64 = 16_000;
    let large_plan = span_plan::PlacementPlan::build(
        &kernels,
        &[],
        |_| true,
        span_plan::PlacementLimits {
            min_budget: Some(LARGE_BUDGET),
            partitions: 2,
        },
    );
    let large_dispatcher = SessionKernelDispatcher::new(
        spanned_session_with_budget(
            2,
            2,
            radix_device_core::policy::BudgetRequest::Declared(LARGE_BUDGET),
        )
        .expect("two fake GPUs with 16000 B budget"),
        PTX_K2.as_bytes().to_vec(),
        vec![kernels[0].unit.clone()],
        &mut types,
    )
    .expect("dispatcher");
    large_dispatcher.borrow_mut().set_placement(large_plan);

    let a2 = tensor_with_shape(DenseStorage::F32(vec![1.0; ROWS]), vec![ROWS]);
    let b2 = tensor_with_shape(DenseStorage::F32(vec![2.0; ROWS]), vec![ROWS]);
    let hook2: ResidencyHook = large_dispatcher.clone();
    let mut args2 = [Value::Tensor(Rc::clone(&a2)), Value::Tensor(Rc::clone(&b2))];
    hook2
        .borrow_mut()
        .dispatch(K, &mut args2, Span::default())
        .expect("fitting replicas dispatch cleanly");
    large_dispatcher.borrow_mut().flush().expect("flush");
    let receipt2 = large_dispatcher.borrow().receipt();
    let span2 = receipt2.runtime.span.as_ref().expect("spanned");
    assert_eq!(span2.placement.len(), 2, "{:?}", span2.placement);
    for row in &span2.placement {
        assert_eq!(row.layout, radix_device_core::runtime::LayoutKind::Replica);
    }
    let cap2 = span2.capacity.as_ref().expect("capacity");
    assert_eq!(cap2.replicated_bytes, BYTES * 2);
    assert_eq!(cap2.slab_bytes, 0);
}

/// Aliased bindings that share one contiguous host backing must reconcile EVERY slot's layout
/// requirements: if slot 0 permits a `Slab` while a later aliased slot requires a whole `Replica`
/// or binds a partial view, the shared backing resolves cleanly to `Replica` without failing
/// preflight or forcing a slab layout onto the later binding.
#[test]
fn dispatch_reconciles_conflicting_aliased_bindings_to_replica() {
    use MirKernelResourceAccess::Read;

    const ROWS: usize = 32;
    const BYTES: u64 = (ROWS * 4) as u64;
    const BUDGET: u64 = 4_096;

    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let mut k = unit(
        K,
        "k",
        element_ty,
        ROWS as u64,
        &[ROWS as u64],
        &[Read, Read],
    );
    k.plan = CollectionKernelPlan::LaneGrid {
        source_resource: Some(0),
        rank: 1,
        nested_workgroup: None,
        group_outer_axes: None,
        head_axes: vec![],
    };
    let origins = [
        (
            0,
            InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
        ),
        (
            1,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
    ];
    let local_window = |name: &str| radix_kir::program::ReadWindow {
        target: radix_kir::WriteTarget::Buffer(name.to_owned()),
        relative: Some(radix_kir::program::RelativeRead {
            bytes_per_unit: radix_kir::Size::lit(4),
            before_bytes: radix_kir::Size::lit(0),
            after_bytes: radix_kir::Size::lit(0),
            align_rows: 1,
        }),
        absolute: None,
    };

    // Case 1: Slot 0 is a zero-halo LaneHaloRead (fast-path Slab), while aliased slot 1 has no
    // read window (forced Replica). Both bindings must reconcile to Replica and dispatch cleanly.
    let windows_one_replica = [(0, local_window("b0"))];
    let kernels_one_replica = [span_plan::PlacementKernel {
        name: "k",
        unit: &k,
        span: span_plan::StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: Some(&windows_one_replica),
    }];
    let plan_replica = span_plan::PlacementPlan::build(
        &kernels_one_replica,
        &[],
        |_| true,
        span_plan::PlacementLimits {
            min_budget: Some(BUDGET),
            partitions: 2,
        },
    );
    let dispatcher = SessionKernelDispatcher::new(
        spanned_session_with_budget(
            2,
            2,
            radix_device_core::policy::BudgetRequest::Declared(BUDGET),
        )
        .expect("two fake GPUs"),
        PTX_K2.as_bytes().to_vec(),
        vec![k.clone()],
        &mut types,
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_placement(plan_replica);

    let shared = tensor_with_shape(DenseStorage::F32(vec![1.0; ROWS]), vec![ROWS]);
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [
        Value::Tensor(Rc::clone(&shared)),
        Value::Tensor(Rc::clone(&shared)),
    ];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("aliased slab+replica slots must reconcile to Replica and dispatch cleanly");
    dispatcher.borrow_mut().flush().expect("flush");

    let receipt = dispatcher.borrow().receipt();
    let span = receipt.runtime.span.as_ref().expect("spanned");
    assert_eq!(span.placement.len(), 1, "one shared backing allocated");
    assert_eq!(
        span.placement[0].layout,
        radix_device_core::runtime::LayoutKind::Replica
    );
    let cap = span.capacity.as_ref().expect("capacity");
    assert_eq!(cap.replicated_bytes, BYTES);
    assert_eq!(cap.slab_bytes, 0);

    // Case 2: Both slots have Slab verdicts, slot 0 binds the whole tensor, and aliased slot 1
    // binds a partial view starting at offset 4 (16-byte aligned). Must reconcile to Replica.
    let windows_both_slab = [(0, local_window("b0")), (1, local_window("b1"))];
    let kernels_both_slab = [span_plan::PlacementKernel {
        name: "k",
        unit: &k,
        span: span_plan::StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: Some(&windows_both_slab),
    }];
    let plan_partial = span_plan::PlacementPlan::build(
        &kernels_both_slab,
        &[],
        |_| true,
        span_plan::PlacementLimits {
            min_budget: Some(BUDGET),
            partitions: 2,
        },
    );
    let dispatcher2 = SessionKernelDispatcher::new(
        spanned_session_with_budget(
            2,
            2,
            radix_device_core::policy::BudgetRequest::Declared(BUDGET),
        )
        .expect("two fake GPUs"),
        PTX_K2.as_bytes().to_vec(),
        vec![k],
        &mut types,
    )
    .expect("dispatcher2");
    dispatcher2.borrow_mut().set_placement(plan_partial);

    let base = tensor_with_shape(DenseStorage::F32(vec![2.0; ROWS]), vec![ROWS]);
    let partial = Rc::new(RefCell::new(
        base.borrow()
            .view(vec![16], vec![1], 4)
            .expect("partial view"),
    ));
    let hook2: ResidencyHook = dispatcher2.clone();
    let mut args2 = [
        Value::Tensor(Rc::clone(&base)),
        Value::Tensor(Rc::clone(&partial)),
    ];
    hook2
        .borrow_mut()
        .dispatch(K, &mut args2, Span::default())
        .expect("aliased whole+partial slots must reconcile to Replica and dispatch cleanly");
    dispatcher2.borrow_mut().flush().expect("flush");

    let receipt2 = dispatcher2.borrow().receipt();
    let span2 = receipt2.runtime.span.as_ref().expect("spanned");
    assert_eq!(span2.placement.len(), 1, "one shared backing allocated");
    assert_eq!(
        span2.placement[0].layout,
        radix_device_core::runtime::LayoutKind::Replica
    );
    let cap2 = span2.capacity.as_ref().expect("capacity");
    assert_eq!(cap2.replicated_bytes, BYTES);
    assert_eq!(cap2.slab_bytes, 0);
}

#[test]
fn cuda_transport_chunked_vec3_download_preserves_element_boundaries() {
    const ROWS: usize = 349_530;
    let mut types = TypeTable::new();
    let ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher(&mut types, ty);
    let kind = ElementKind {
        scalar: ScalarKind::F32,
        lanes: Some(3),
    };
    let bytes: Vec<u8> = (0..ROWS * 3)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let data = DenseCell::new(DenseStorage::Values(vec![Value::Int(-1); ROWS]));
    let mut dispatcher = d.borrow_mut();
    let handle = dispatcher.session.alloc(bytes.len() as u64).expect("alloc");
    dispatcher.session.write(handle, 0, &bytes).expect("write");
    dispatcher
        .download_chunked(
            handle,
            1,
            ((ROWS - 1) * 12) as u64,
            kind,
            &data,
            Span::default(),
            std::time::Instant::now(),
        )
        .expect("download");
    assert_eq!(data.get(0), Some(Value::Int(-1)));
    for i in 1..ROWS {
        let expected = Value::Vector(Rc::new(RefCell::new(
            (0..3)
                .map(|lane| Value::Float((i * 3 + lane) as f64))
                .collect(),
        )));
        assert_eq!(data.get(i), Some(expected), "element {i}");
    }
    assert_eq!(
        dispatcher.transfers().downloaded_elements,
        (ROWS - 1) as u64
    );
}

#[test]
fn cuda_transport_chunked_record_download_preserves_rows() {
    use radix::module::hir::DefId;
    use radix_mir::MirValidationContext;
    const ROWS: usize = 123_365;
    let mut types = TypeTable::new();
    let genus = types.intern(Type::Struct(DefId(21)));
    let f16 = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(32));
    let slots = types.bounded_array(i8_ty, capacity);
    let mut interner = radix::module::lexer::Interner::new();
    let (head, tail) = (interner.intern("d"), interner.intern("qs"));
    let mut ctx = MirValidationContext::new(&types);
    ctx.struct_fields.insert(
        DefId(21),
        [
            (head, MirType::semantic(f16)),
            (tail, MirType::semantic(slots)),
        ]
        .into_iter()
        .collect(),
    );
    ctx.struct_field_order.insert(DefId(21), vec![head, tail]);
    let layout = Arc::new(RecordLayout::resolve(genus, &ctx).expect("layout"));
    assert_eq!(layout.size(), 34);
    let bytes: Vec<u8> = (0..ROWS * 34)
        .map(|i| (i.wrapping_mul(37) % 251) as u8)
        .collect();
    let data = DenseCell::new(
        DenseStorage::from_record_bytes(layout, vec![0; bytes.len()]).expect("rows"),
    );
    let ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher(&mut types, ty);
    let mut dispatcher = d.borrow_mut();
    let handle = dispatcher.session.alloc(bytes.len() as u64).expect("alloc");
    dispatcher.session.write(handle, 0, &bytes).expect("write");
    dispatcher
        .download_chunked(
            handle,
            0,
            bytes.len() as u64,
            ElementKind::record(34),
            &data,
            Span::default(),
            std::time::Instant::now(),
        )
        .expect("download");
    data.with_le_bytes(0..ROWS, |actual| assert_eq!(&*actual, &bytes))
        .expect("record bytes");
    assert_eq!(dispatcher.transfers().downloaded_elements, ROWS as u64);
    assert_eq!(dispatcher.transfers().typed_downloads, 1);
}

#[test]
fn cuda_transport_chunked_typed_write_failure_is_reported() {
    const LEN: usize = (4 << 20) + 1;
    let mut types = TypeTable::new();
    let ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d = dispatcher(&mut types, ty);
    let data = DenseCell::new(DenseStorage::Bool(vec![false; LEN]));
    let mut bytes = vec![0; LEN];
    bytes[0] = 2;
    let mut dispatcher = d.borrow_mut();
    let handle = dispatcher.session.alloc(LEN as u64).expect("alloc");
    dispatcher.session.write(handle, 0, &bytes).expect("write");
    let result = dispatcher.download_chunked(
        handle,
        0,
        LEN as u64,
        ElementKind {
            scalar: ScalarKind::Bool,
            lanes: None,
        },
        &data,
        Span::default(),
        std::time::Instant::now(),
    );
    assert!(
        result.is_err(),
        "invalid boolean bytes must not report success"
    );
    assert_eq!(dispatcher.transfers().downloads, 0);
}

const K_INLINE: MirFunctionId = MirFunctionId(11);

/// The printed inline entry and a dispatcher over a capturing fake driver:
/// `k_inline` (two f32 buffers and one i32 scalar, folded into one constants
/// block) is KIR-owned, its module is the printed PTX text, and its constants
/// are bound inline. Returns the entry name, the block size, the driver handle,
/// the argument capture and the dispatcher.
fn printed_inline_entry() -> (
    String,
    usize,
    std::sync::Arc<std::sync::Mutex<FakeCudaDriver>>,
    std::sync::Arc<std::sync::Mutex<Vec<Vec<Option<Vec<u8>>>>>>,
    std::rc::Rc<std::cell::RefCell<SessionKernelDispatcher>>,
) {
    printed_inline_entry_with_scalar(radix_kir::ScalarType::I32, NumericWidth::I32)
}

/// [`printed_inline_entry`] with the scalar parameter at `scalar`: the printed
/// entry's parameter type, and `width` the matching host slot's element type.
fn printed_inline_entry_with_scalar(
    scalar: radix_kir::ScalarType,
    width: NumericWidth,
) -> (
    String,
    usize,
    std::sync::Arc<std::sync::Mutex<FakeCudaDriver>>,
    std::sync::Arc<std::sync::Mutex<Vec<Vec<Option<Vec<u8>>>>>>,
    std::rc::Rc<std::cell::RefCell<SessionKernelDispatcher>>,
) {
    use radix_kir::build::expr::{add, convert, lit_u32};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{Access as KirAccess, KernelTier, Launch as KirLaunch, ScalarType, Size, Type};
    let target = radix_kir::Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("emit");
    let b0 = kernel.buffer("b0", ScalarType::F32, KirAccess::Read);
    let scale = kernel.scalar("b1", Type::Scalar(scalar));
    let b2 = kernel.buffer("b2", ScalarType::F32, KirAccess::Write);
    kernel.store(
        b2.at(lit_u32(0)),
        add(b0.load(lit_u32(0)), convert(scale, ScalarType::F32)),
    );
    let mut program = ProgramBuilder::new("emit", &target, KernelTier::Default);
    program.stage(
        kernel.finish(),
        KirLaunch::linear(Size::lit(1), Size::lit(1)),
    );
    let program = program.build();
    radix_kir::validate(&program, &target).expect("validates");
    let _emitter = crate::device_kernels_cuda::replay::enter();
    let printed = crate::device_kernels_cuda::print(&program, &target).expect("a KIR stage prints");
    let text = printed.artifact.text().expect("PTX prints text").to_owned();
    let entry = printed.stages[0].entry.to_string();
    // A pointer-sized block must still be passed as bytes, not uploaded.
    let record = radix_kir::DispatchRecord::new(&program, &printed).expect("a dispatch record");
    let block_size = record.stages[0]
        .bindings
        .iter()
        .find_map(|binding| match &binding.source {
            radix_kir::BindingSource::Constants(block) => Some(block.size as usize),
            _ => None,
        })
        .expect("the folded scalar rides a constants block");
    assert_eq!(
        block_size, 8,
        "one scalar rounds up to a pointer-sized block"
    );
    assert!(
        text.contains(".param .align 8 .b8 "),
        "the printer declared no inline block:\n{text}"
    );
    assert!(
        !text.contains("__radix_constants"),
        "the printed entry kept the pointer marker:\n{text}"
    );

    let (shared, capture) =
        SharedFakeCudaDriver::new_capturing(FakeCudaDriver::with_devices(vec![CudaDeviceInfo {
            ordinal: 0,
            name: "fake".into(),
            uuid: "00000000-0000-0000-0000-000000000000".into(),
            total_bytes: 1 << 24,
            compute_capability: (12, 0),
            sm_count: 48,
            max_threads_per_block: 1024,
            shared_memory_min_bytes: 49_152,
            shared_memory_max_bytes: 101_376,
            warp_size: 32,
            integrated: false,
            driver_version: 13_030,
            degraded: None,
        }]));
    let driver = shared.handle();
    let mut types = TypeTable::new();
    let kernels = vec![scalar_chain_unit_with_width(
        K_INLINE, "k_inline", &mut types, width,
    )];
    // The PTX body is KIR's: the unit is KIR-owned, so the artifact declares
    // no entry and the class module compiles at its first selection.
    let dispatcher = SessionKernelDispatcher::with_kir_owned_and_records(
        session_over_shared(shared),
        Vec::new(),
        kernels,
        &BTreeSet::from(["k_inline".to_owned()]),
        &types,
        HashMap::new(),
    )
    .expect("dispatcher");
    dispatcher.borrow_mut().set_scalars_by_buffer(true);
    dispatcher.borrow_mut().set_cuda_kir_inline(true);
    dispatcher.borrow_mut().set_kir_units(super::KirRowUnits {
        units: BTreeMap::from([(
            "k_inline".to_owned(),
            super::kir_target::KirPrinted {
                function: K_INLINE,
                classes: vec![(record, 0)],
            },
        )]),
        modules: vec![radix_device_core::runtime::ModuleSource::new(
            text.into_bytes(),
            vec![entry.clone()],
        )],
        ..Default::default()
    });

    (entry, block_size, driver, capture, dispatcher)
}

/// An inline entry refuses a host value its parameter cannot carry before any
/// launch: a float for the i32 scalar is `E_INVALID_ARGS`, nothing reaches the
/// driver and no argument is captured, and the next well-formed call still
/// launches with its own bytes.
#[test]
fn printed_inline_entry_refuses_a_mismatched_scalar_before_launch() {
    let (_entry, block_size, driver, capture, dispatcher) = printed_inline_entry();
    let hook: ResidencyHook = dispatcher.clone();
    let input = host_tensor([1.0; 4]);
    let mut refused = [input.clone(), Value::Float(1.5)];
    let error = match hook
        .borrow_mut()
        .dispatch(K_INLINE, &mut refused, Span::default())
    {
        Err(error) => error,
        Ok(_) => panic!("a float must not encode an i32 parameter"),
    };
    assert_eq!(error.issue, E_INVALID_ARGS);
    {
        let driver = driver
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            driver.launches().is_empty(),
            "the refusal precedes any launch"
        );
    }
    assert!(
        capture
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty(),
        "the refused call captured no argument"
    );

    let mut accepted = [input, Value::Int(9.into())];
    hook.borrow_mut()
        .dispatch(K_INLINE, &mut accepted, Span::default())
        .expect("the inline entry launches")
        .expect("chain output");
    let launched = capture
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(launched.len(), 1);
    let mut expected = vec![0u8; block_size];
    expected[..4].copy_from_slice(&9i32.to_le_bytes());
    assert_eq!(launched[0][1].as_deref(), Some(expected.as_slice()));
}

/// An inline entry whose scalar parameter has no host transport encoding refuses
/// the call before any launch: the printer promotes a 16-bit integer's `ld.param`,
/// but the dispatcher admits only 8-bit integers and 32-/64-bit scalars, so an
/// i16 slot is `E_DEVICE_UNSUPPORTED_NOT_YET`, nothing reaches the driver and no
/// argument is captured.
#[test]
fn printed_inline_entry_refuses_an_unsupported_scalar_width_before_launch() {
    let (_entry, _block_size, driver, capture, dispatcher) =
        printed_inline_entry_with_scalar(radix_kir::ScalarType::I16, NumericWidth::I16);
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor([1.0; 4]), Value::Int(9.into())];
    let error = match hook
        .borrow_mut()
        .dispatch(K_INLINE, &mut args, Span::default())
    {
        Err(error) => error,
        Ok(_) => panic!("a 16-bit host slot must not reach an inline launch"),
    };
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED_NOT_YET);
    assert!(
        driver
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .launches()
            .is_empty(),
        "the refusal precedes any launch"
    );
    assert!(
        capture
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty(),
        "the refused call captured no argument"
    );
}

/// The CUDA KIR ABI carries the stage's constants block inline: the PTX printer
/// declares `.param .align 8 .b8 name[size]`, so the dispatcher binds the packed
/// bytes as an inline argument, not a constants upload. The fake driver captures
/// every argument in printed parameter order, so the block's exact bytes and the
/// absence of a second buffer binding are both visible.
#[test]
fn printed_inline_constants_arrive_as_parameter_bytes_without_an_upload() {
    let (entry, block_size, driver, capture, dispatcher) = printed_inline_entry();
    let hook: ResidencyHook = dispatcher.clone();
    let mut chain = vec![host_tensor([1.0; 4])];
    for scalar in [3i32, -5, 7] {
        let mut args = [
            chain.last().expect("input").clone(),
            Value::Int(scalar.into()),
        ];
        let output = hook
            .borrow_mut()
            .dispatch(K_INLINE, &mut args, Span::default())
            .expect("the inline entry launches")
            .expect("chain output");
        chain.push(output);
    }

    let launched = capture
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(launched.len(), 3);
    for (bytes, scalar) in launched.iter().zip([3i32, -5, 7]) {
        assert_eq!(bytes.len(), 3, "two buffers and one inline block");
        assert!(bytes[0].is_none(), "the tensor binds as a buffer");
        assert!(bytes[2].is_none(), "the output binds as a buffer");
        let mut expected = vec![0u8; block_size];
        expected[..4].copy_from_slice(&scalar.to_le_bytes());
        assert_eq!(bytes[1].as_deref(), Some(expected.as_slice()));
    }
    let driver = driver
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(driver.launches().len(), 3);
    for launch in driver.launches() {
        assert_eq!(launch.entry, entry);
        assert_eq!(
            launch.buffer_bindings.len(),
            2,
            "constants are not uploaded"
        );
    }
    for pair in driver.launches().windows(2) {
        assert_eq!(
            pair[0].buffer_bindings[1].handle,
            pair[1].buffer_bindings[0].handle
        );
    }

    drop(driver);
    drop(launched);
    // Batching is unchanged: the three launches are queued, and the flush performs the
    // batch's one wait and one submit.
    assert!(
        dispatcher.borrow().scalar_arena.chunks.is_empty(),
        "KIR scalar inputs never enter the arena"
    );
    let stats = dispatcher.borrow().runtime_stats();
    assert_eq!(stats.blocking_wait_count, 0, "no wait before the flush");
    assert_eq!(stats.command_submit_count, 0, "no submit before the flush");
    dispatcher.borrow_mut().flush().expect("flush");
    let stats = dispatcher.borrow().runtime_stats();
    assert_eq!(stats.blocking_wait_count, 1, "one wait for the batch");
    assert_eq!(stats.command_submit_count, 1, "one submit for the batch");
}
