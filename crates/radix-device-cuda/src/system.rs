//! The real CUDA Driver API binding.
//!
//! `libcuda` is dynamically loaded through `radix_device_core::dylib` and every symbol is resolved
//! once into a table of raw function pointers, so the crate needs no CUDA
//! toolkit at build time and a machine without a driver fails closed at
//! discovery. All `unsafe` in the crate is in this module and its test support.
//!
//! What this driver does differently from a launch-per-call adapter, and why:
//!
//! - **Entries are resolved once, at module load.** `cuModuleGetFunction` and
//!   `cuFuncGetParamInfo` run for each declared entry when the module is
//!   compiled; a launch is a map lookup and one `cuLaunchKernel`.
//! - **A launch never waits.** Kernels are enqueued on the compute (default)
//!   stream and the host waits only at a read, a sync, or a free, so a step of N
//!   launches costs one wait.
//! - **Transfers ride a second stream.** A stream-ordered upload or download
//!   copies through pinned host staging on a transfer stream, ordered against
//!   the compute stream with events, so a copy whose buffer no running kernel
//!   touches overlaps compute instead of serializing behind it.
//! - **Parameters are checked against the kernel's real signature.** The
//!   driver reads exactly `size` bytes from each parameter pointer; an
//!   unchecked launch is a host over-read.
//! - **Faults are classified.** An asynchronous kernel fault poisons the
//!   context and loses every buffer ([`CudaErrorClass::ContextLost`]); a bad
//!   launch configuration does not ([`CudaErrorClass::Rejected`]).

use radix_device_core::runtime::{
    BUFFER_BINDING_ALIGNMENT_BYTES, PeerEndpoint, PeerLinkClass, PeerSource, StreamEvent,
};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::batch_machine::{BatchMachine, Marker, StreamTag};
use crate::driver::{
    CudaDeviceInfo, CudaDriver, CudaError, CudaErrorClass, CudaResult, CudaTransferId, DriverArg,
    DriverCounters, EntrySignature, FunctionAttributes, GpuLaunchTiming, GpuStepTiming, HandleId,
    LoadedModule, check_compute_capability, validate_launch_args, validate_range,
};

type CuResult = i32;
type CuDevice = i32;
type CuDevicePtr = u64;
type CuEvent = *mut c_void;
type CuStream = *mut c_void;

/// One `kernelParams` entry. The pointer only addresses an argument value for
/// the duration of a synchronous `cuLaunchKernel`; the driver rebuilds every
/// entry before each launch, so moving the storage between threads is safe.
#[repr(transparent)]
#[derive(Clone, Copy)]
struct KernelParam(*mut c_void);

// SAFETY: see `KernelParam`; the driver never dereferences a stored entry.
unsafe impl Send for KernelParam {}

// Zero denotes exhaustion; once reached, no ID can ever be issued again.
static NEXT_RETAIN_ID: AtomicU64 = AtomicU64::new(1);

fn allocate_retain_id() -> u64 {
    allocate_retain_id_from(&NEXT_RETAIN_ID)
}

fn allocate_retain_id_from(counter: &AtomicU64) -> u64 {
    counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| {
            (id != 0).then(|| id.wrapping_add(1))
        })
        .unwrap_or(0)
}

thread_local! {
    static CURRENT_CTX: Cell<(usize, u64)> = const { Cell::new((0, 0)) };
}

/// The caller holds a retain on `context` until it is released.
fn make_current(api: &Api, context: *mut c_void, retain_id: u64) -> CuResult {
    CURRENT_CTX.with(|current| {
        let key = (context as usize, retain_id);
        if key.0 != 0 && key.1 != 0 && current.get() == key {
            return CUDA_SUCCESS;
        }
        // SAFETY: the caller retains the context for this call.
        let status = unsafe { (api.cu_ctx_set_current)(context) };
        if status == CUDA_SUCCESS && key.0 != 0 && key.1 != 0 {
            current.set(key);
        } else {
            current.set((0, 0));
        }
        status
    })
}

fn forget_current() {
    CURRENT_CTX.with(|current| current.set((0, 0)));
}

const CUDA_SUCCESS: CuResult = 0;
const CUDA_ERROR_INVALID_VALUE: CuResult = 1;
const CUDA_ERROR_OUT_OF_MEMORY: CuResult = 2;
const CUDA_ERROR_NOT_INITIALIZED: CuResult = 3;
const CUDA_ERROR_DEINITIALIZED: CuResult = 4;
const CUDA_ERROR_NO_DEVICE: CuResult = 100;
const CUDA_ERROR_INVALID_DEVICE: CuResult = 101;
const CUDA_ERROR_PEER_ACCESS_UNSUPPORTED: CuResult = 217;
const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CuResult = 704;
const CUDA_ERROR_INVALID_IMAGE: CuResult = 200;
const CUDA_ERROR_INVALID_CONTEXT: CuResult = 201;
const CUDA_ERROR_NO_BINARY_FOR_GPU: CuResult = 209;
const CUDA_ERROR_INVALID_PTX: CuResult = 218;
const CUDA_ERROR_UNSUPPORTED_PTX_VERSION: CuResult = 222;
const CUDA_ERROR_INVALID_SOURCE: CuResult = 300;
const CUDA_ERROR_OPERATING_SYSTEM: CuResult = 304;
const CUDA_ERROR_NOT_FOUND: CuResult = 500;
const CUDA_ERROR_ILLEGAL_ADDRESS: CuResult = 700;
const CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: CuResult = 701;
const CUDA_ERROR_LAUNCH_TIMEOUT: CuResult = 702;
const CUDA_ERROR_ASSERT: CuResult = 710;
const CUDA_ERROR_HARDWARE_STACK_ERROR: CuResult = 714;
const CUDA_ERROR_ILLEGAL_INSTRUCTION: CuResult = 715;
const CUDA_ERROR_MISALIGNED_ADDRESS: CuResult = 716;
const CUDA_ERROR_INVALID_ADDRESS_SPACE: CuResult = 717;
const CUDA_ERROR_INVALID_PC: CuResult = 718;
const CUDA_ERROR_LAUNCH_FAILED: CuResult = 719;
const CUDA_ERROR_SYSTEM_DRIVER_MISMATCH: CuResult = 803;
const CUDA_ERROR_UNKNOWN: CuResult = 999;

/// `CUjit_option`: the buffer that receives JIT error text, and its size.
const CU_JIT_ERROR_LOG_BUFFER: i32 = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: i32 = 6;

/// `CUdevice_attribute` values this driver probes.
const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 1;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
const CU_DEVICE_ATTRIBUTE_WARP_SIZE: i32 = 10;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
const CU_DEVICE_ATTRIBUTE_INTEGRATED: i32 = 18;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;

/// Size of the JIT error-log buffer; a PTX rejection names its line here.
const JIT_LOG_BYTES: usize = 8192;

/// Upper bound on a kernel's parameter count while walking its signature.
const MAX_KERNEL_PARAMS: usize = 4096;

/// `CU_FUNC_ATTRIBUTE` codes `cuFuncGetAttribute` reads, in the documented
/// Driver API numbering.
const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 0;
const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: i32 = 1;
const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: i32 = 3;
const CU_FUNC_ATTRIBUTE_NUM_REGS: i32 = 4;

/// Maximum peer copies bracketed by timestamp events between two blocking
/// calls before their dependency latency is no longer timed.
const MAX_DEPENDENCY_EVENTS: usize = 2048;
const MAX_FREE_EVENTS: usize = 128;

/// `CU_EVENT_DISABLE_TIMING`: an event used only to order streams.
const CU_EVENT_DISABLE_TIMING: u32 = 2;

/// `CU_STREAM_NON_BLOCKING`: do not implicitly synchronize against the
/// legacy default compute stream.
const CU_STREAM_NON_BLOCKING: u32 = 1;

/// Minimum size of a pinned host staging block: a scalar argument copy costs
/// one allocation for its whole batch, not one per write.
const STAGING_BLOCK_BYTES: usize = 64 * 1024;

/// `libcuda` names tried in order. The dynamic loader resolves the bare names
/// through its own search path; the absolute paths cover loaders whose cache
/// does not list the driver directory.
const LIBCUDA_CANDIDATES: &[&str] = &[
    "libcuda.so.1",
    "libcuda.so",
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    "/lib/x86_64-linux-gnu/libcuda.so.1",
    "/usr/lib64/libcuda.so.1",
    "/usr/lib/libcuda.so.1",
    "nvcuda.dll",
];

/// Opaque driver-owned token (`CUcontext`, `CUmodule`, `CUfunction`).
///
/// Never dereferenced here, only handed back to the Driver API. The driver is
/// thread-safe provided the owning context is current on the calling thread,
/// which every call re-asserts.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Opaque(*mut c_void);

// SAFETY: see the type docs; the pointer is an opaque token, not shared memory.
unsafe impl Send for Opaque {}

/// The CUDA Driver API symbols this binding calls, resolved once.
#[derive(Clone, Copy)]
#[allow(
    clippy::struct_field_names,
    reason = "each field is the function pointer for the correspondingly named Driver API symbol"
)]
struct Api {
    cu_init: unsafe extern "C" fn(u32) -> CuResult,
    cu_driver_get_version: unsafe extern "C" fn(*mut i32) -> CuResult,
    cu_device_get_count: unsafe extern "C" fn(*mut i32) -> CuResult,
    cu_device_get: unsafe extern "C" fn(*mut CuDevice, i32) -> CuResult,
    cu_device_get_uuid: unsafe extern "C" fn(*mut [u8; 16], CuDevice) -> CuResult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, i32, CuDevice) -> CuResult,
    cu_device_total_mem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    cu_device_get_attribute: unsafe extern "C" fn(*mut i32, i32, CuDevice) -> CuResult,
    cu_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, CuDevice) -> CuResult,
    cu_primary_ctx_release: unsafe extern "C" fn(CuDevice) -> CuResult,
    cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, u32) -> CuResult,
    cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_module_load_data_ex: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_void,
        u32,
        *mut i32,
        *mut *mut c_void,
    ) -> CuResult,
    cu_module_unload: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cu_module_get_function:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cu_memcpy_htod_async:
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, *mut c_void) -> CuResult,
    cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> CuResult,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cu_memcpy_dtoh_async:
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    cu_device_can_access_peer: unsafe extern "C" fn(*mut i32, CuDevice, CuDevice) -> CuResult,
    cu_ctx_enable_peer_access: unsafe extern "C" fn(*mut c_void, u32) -> CuResult,
    cu_memcpy_peer_async: unsafe extern "C" fn(
        CuDevicePtr,
        *mut c_void,
        CuDevicePtr,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> CuResult,
    cu_memcpy_dtod_async:
        unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, *mut c_void) -> CuResult,
    cu_stream_wait_event: unsafe extern "C" fn(*mut c_void, CuEvent, u32) -> CuResult,
    cu_memset_d8_async: unsafe extern "C" fn(CuDevicePtr, u8, usize, *mut c_void) -> CuResult,
    cu_event_create: unsafe extern "C" fn(*mut CuEvent, u32) -> CuResult,
    cu_event_record: unsafe extern "C" fn(CuEvent, *mut c_void) -> CuResult,
    cu_event_synchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
    cu_event_destroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    /// CUDA 12.3+. Absent on older drivers; module loading then fails closed.
    cu_func_get_param_info:
        Option<unsafe extern "C" fn(*mut c_void, usize, *mut usize, *mut usize) -> CuResult>,
    /// Absent only on drivers that predate every module entry point; the
    /// attribute query then reports [`CudaErrorClass::UnsupportedNotYet`].
    cu_func_get_attribute: Option<unsafe extern "C" fn(*mut i32, i32, *mut c_void) -> CuResult>,
    cu_get_error_name: Option<unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult>,
    cu_get_error_string: Option<unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult>,
}

/// Resolve a required symbol.
///
/// # Safety
///
/// `T` must be the exact function-pointer type of the named symbol.
unsafe fn required<T: Copy>(
    library: &radix_device_core::dylib::DynamicLibrary,
    name: &str,
) -> CudaResult<T> {
    // SAFETY: forwarded from the caller.
    unsafe { library.symbol::<T>(name) }.map_err(|error| {
        CudaError::new(
            CudaErrorClass::Unavailable,
            format!(
                "libcuda does not export {}: {error}",
                name.trim_end_matches('\0')
            ),
        )
    })
}

/// Resolve a symbol that older drivers lack.
///
/// # Safety
///
/// `T` must be the exact function-pointer type of the named symbol.
unsafe fn optional<T: Copy>(
    library: &radix_device_core::dylib::DynamicLibrary,
    name: &str,
) -> Option<T> {
    // SAFETY: forwarded from the caller.
    unsafe { library.symbol::<T>(name) }.ok()
}

impl Api {
    /// # Safety
    ///
    /// `library` must be a CUDA driver library: every symbol is transmuted to
    /// the Driver API's documented signature.
    unsafe fn resolve(library: &radix_device_core::dylib::DynamicLibrary) -> CudaResult<Self> {
        // SAFETY: the field types below are the documented Driver API
        // signatures of the named symbols.
        unsafe {
            Ok(Self {
                cu_init: required(library, "cuInit\0")?,
                cu_driver_get_version: required(library, "cuDriverGetVersion\0")?,
                cu_device_get_count: required(library, "cuDeviceGetCount\0")?,
                cu_device_get: required(library, "cuDeviceGet\0")?,
                cu_device_get_uuid: required(library, "cuDeviceGetUuid\0")?,
                cu_device_get_name: required(library, "cuDeviceGetName\0")?,
                cu_device_total_mem: required(library, "cuDeviceTotalMem_v2\0")?,
                cu_device_get_attribute: required(library, "cuDeviceGetAttribute\0")?,
                cu_primary_ctx_retain: required(library, "cuDevicePrimaryCtxRetain\0")?,
                cu_primary_ctx_release: required(library, "cuDevicePrimaryCtxRelease_v2\0")?,
                cu_ctx_set_current: required(library, "cuCtxSetCurrent\0")?,
                cu_ctx_synchronize: required(library, "cuCtxSynchronize\0")?,
                cu_stream_create: required(library, "cuStreamCreate\0")?,
                cu_stream_destroy: required(library, "cuStreamDestroy_v2\0")?,
                cu_stream_synchronize: required(library, "cuStreamSynchronize\0")?,
                cu_module_load_data_ex: required(library, "cuModuleLoadDataEx\0")?,
                cu_module_unload: required(library, "cuModuleUnload\0")?,
                cu_module_get_function: required(library, "cuModuleGetFunction\0")?,
                cu_launch_kernel: required(library, "cuLaunchKernel\0")?,
                cu_mem_alloc: required(library, "cuMemAlloc_v2\0")?,
                cu_mem_free: required(library, "cuMemFree_v2\0")?,
                cu_mem_get_info: required(library, "cuMemGetInfo_v2\0")?,
                cu_memcpy_htod: required(library, "cuMemcpyHtoD_v2\0")?,
                cu_memcpy_dtoh: required(library, "cuMemcpyDtoH_v2\0")?,
                cu_memcpy_htod_async: required(library, "cuMemcpyHtoDAsync_v2\0")?,
                cu_mem_host_alloc: required(library, "cuMemHostAlloc\0")?,
                // The driver API has no `_v2` of `cuMemFreeHost` (unlike
                // `cuMemAllocHost`); asking for one fails discovery.
                cu_mem_free_host: required(library, "cuMemFreeHost\0")?,
                cu_memcpy_dtoh_async: required(library, "cuMemcpyDtoHAsync_v2\0")?,
                cu_device_can_access_peer: required(library, "cuDeviceCanAccessPeer\0")?,
                cu_ctx_enable_peer_access: required(library, "cuCtxEnablePeerAccess\0")?,
                cu_memcpy_peer_async: required(library, "cuMemcpyPeerAsync\0")?,
                cu_memcpy_dtod_async: required(library, "cuMemcpyDtoDAsync_v2\0")?,
                cu_stream_wait_event: required(library, "cuStreamWaitEvent\0")?,
                cu_memset_d8_async: required(library, "cuMemsetD8Async\0")?,
                cu_event_create: required(library, "cuEventCreate\0")?,
                cu_event_record: required(library, "cuEventRecord\0")?,
                cu_event_synchronize: required(library, "cuEventSynchronize\0")?,
                cu_event_elapsed_time: required(library, "cuEventElapsedTime\0")?,
                cu_event_destroy: required(library, "cuEventDestroy_v2\0")?,
                cu_func_get_param_info: optional(library, "cuFuncGetParamInfo\0"),
                cu_func_get_attribute: optional(library, "cuFuncGetAttribute\0"),
                cu_get_error_name: optional(library, "cuGetErrorName\0"),
                cu_get_error_string: optional(library, "cuGetErrorString\0"),
            })
        }
    }

    /// The driver's own name and description of a result, when it has one.
    fn describe(&self, result: CuResult) -> String {
        let text =
            |getter: Option<unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult>| {
                let getter = getter?;
                let mut pointer: *const c_char = std::ptr::null();
                // SAFETY: the driver writes a pointer to a static NUL-terminated
                // string, or leaves it null on an unknown result.
                let status = unsafe { getter(result, &raw mut pointer) };
                if status != CUDA_SUCCESS || pointer.is_null() {
                    return None;
                }
                // SAFETY: non-null and NUL-terminated per the Driver API contract.
                Some(
                    unsafe { CStr::from_ptr(pointer) }
                        .to_string_lossy()
                        .into_owned(),
                )
            };
        match (text(self.cu_get_error_name), text(self.cu_get_error_string)) {
            (Some(name), Some(detail)) => format!("{name} ({detail}), CUresult {result}"),
            (Some(name), None) => format!("{name}, CUresult {result}"),
            _ => format!("CUresult {result}"),
        }
    }

    fn error(&self, result: CuResult, what: &str) -> CudaError {
        CudaError::new(
            classify_result(result),
            format!("{what} failed: {}", self.describe(result)),
        )
        .with_result(result)
        .with_arg("driver_call", what)
    }

    fn check(&self, result: CuResult, what: &str) -> CudaResult<()> {
        if result == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(self.error(result, what))
        }
    }
}

/// Map a raw `CUresult` onto the class the runtime reasons about.
///
/// The load-bearing split is *context-poisoning* versus *rejected*: an
/// asynchronous kernel fault destroys the context and every buffer in it,
/// while an invalid launch configuration or a refused PTX image leaves the
/// context exactly as it was.
#[must_use]
pub fn classify_result(result: i32) -> CudaErrorClass {
    match result {
        CUDA_ERROR_OUT_OF_MEMORY => CudaErrorClass::OutOfMemory,
        CUDA_ERROR_INVALID_VALUE
        | CUDA_ERROR_INVALID_IMAGE
        | CUDA_ERROR_NO_BINARY_FOR_GPU
        | CUDA_ERROR_INVALID_PTX
        | CUDA_ERROR_UNSUPPORTED_PTX_VERSION
        | CUDA_ERROR_INVALID_SOURCE
        | CUDA_ERROR_NOT_FOUND
        | CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES => CudaErrorClass::Rejected,
        CUDA_ERROR_ILLEGAL_ADDRESS
        | CUDA_ERROR_LAUNCH_TIMEOUT
        | CUDA_ERROR_ASSERT
        | CUDA_ERROR_HARDWARE_STACK_ERROR
        | CUDA_ERROR_ILLEGAL_INSTRUCTION
        | CUDA_ERROR_MISALIGNED_ADDRESS
        | CUDA_ERROR_INVALID_ADDRESS_SPACE
        | CUDA_ERROR_INVALID_PC
        | CUDA_ERROR_LAUNCH_FAILED
        | CUDA_ERROR_UNKNOWN
        | CUDA_ERROR_INVALID_CONTEXT
        | CUDA_ERROR_DEINITIALIZED => CudaErrorClass::ContextLost,
        CUDA_ERROR_NOT_INITIALIZED
        | CUDA_ERROR_NO_DEVICE
        | CUDA_ERROR_INVALID_DEVICE
        | CUDA_ERROR_OPERATING_SYSTEM
        | CUDA_ERROR_SYSTEM_DRIVER_MISMATCH => CudaErrorClass::Unavailable,
        _ => CudaErrorClass::Driver,
    }
}

/// Whether a CUDA driver library loads on this machine. It only loads the
/// library (no `cuInit`, no device query), so it is cheap enough to answer
/// before every run; discovery decides whether a device is usable.
#[must_use]
pub fn driver_library_present() -> bool {
    load_library().is_ok()
}

fn load_library() -> CudaResult<radix_device_core::dylib::DynamicLibrary> {
    let mut failures = Vec::new();
    for candidate in LIBCUDA_CANDIDATES {
        // SAFETY: loading the NVIDIA driver library runs its initializers,
        // which is the point; nothing here depends on their side effects.
        match unsafe { radix_device_core::dylib::DynamicLibrary::open(candidate) } {
            Ok(library) => return Ok(library),
            Err(error) => failures.push(format!("{candidate}: {error}")),
        }
    }
    Err(CudaError::new(
        CudaErrorClass::Unavailable,
        format!(
            "no CUDA driver library could be loaded ({})",
            failures.join("; ")
        ),
    ))
}

struct Loaded {
    api: Api,
    // Declared after `api` is irrelevant for drop order (the table is plain
    // pointers), but the library must outlive every call made through it.
    // Production tables retain their library; test tables use static functions.
    _library: Option<radix_device_core::dylib::DynamicLibrary>,
}

struct Bound {
    ordinal: u32,
    device: CuDevice,
    context: Opaque,
    retain_id: u64,
    transfer_stream: Opaque,
}

struct FunctionRecord {
    function: Opaque,
    signature: EntrySignature,
}

struct ModuleRecord {
    module: Opaque,
    functions: BTreeMap<String, FunctionRecord>,
}

struct BufferRecord {
    pointer: CuDevicePtr,
    len: u64,
    /// Latest compute completion that may still access this buffer.
    last_compute: Option<Marker<Opaque>>,
    /// Latest upload on the transfer stream, not yet consumed by compute.
    last_upload: Option<Marker<Opaque>>,
}

impl BufferRecord {
    fn compute_wait_for_upload(&self) -> Option<Marker<Opaque>> {
        self.last_upload
    }

    fn transfer_wait_for_compute(&self) -> Option<Marker<Opaque>> {
        self.last_compute
    }

    fn record_compute(&mut self, marker: Marker<Opaque>) {
        self.last_compute = Some(marker);
        self.last_upload = None;
    }
}

/// One driver-owned pinned host block: stream-ordered copies stage out of it.
struct StagingBlock {
    pointer: *mut u8,
    len: usize,
    next: usize,
    /// Sequence number of the last operation handed a slot in this block.
    /// Every operation tagged at or below it has finished once a later
    /// transfer-stream event completes, so the block may be reused.
    last_seq: u64,
}

// SAFETY: see `Opaque`; the pointer addresses pinned host memory owned by this
// driver and every access is bounded by `len` and the write that staged into
// it, never shared across threads except by moving the owning driver.
unsafe impl Send for StagingBlock {}

/// Pinned host destination and stream marker owned by one asynchronous read.
struct ReadbackRecord {
    pointer: *mut u8,
    len: usize,
    capacity: usize,
    /// Completion marker reserved when this readback was enqueued; completing
    /// it retires every transfer-stream event up to and including its `seq`.
    event: Option<Marker<Opaque>>,
}

// SAFETY: the pinned destination is owned by the driver and moved only with
// its event, which ensures it is not read or freed before the copy completes.
unsafe impl Send for ReadbackRecord {}

/// Host allocation retained after event-record failure while work may remain.
struct OrphanedReadback(*mut c_void);

// SAFETY: only the owning driver frees this pinned allocation after context
// synchronization during teardown.
unsafe impl Send for OrphanedReadback {}

/// A CUDA Driver API binding for exactly one device.
///
/// Construct with [`SystemCudaDriver::new`], which touches nothing; the
/// library loads at the first `discover` or `bind`.
pub struct SystemCudaDriver {
    loaded: Option<Loaded>,
    bound: Option<Bound>,
    modules: BTreeMap<HandleId, ModuleRecord>,
    buffers: BTreeMap<HandleId, BufferRecord>,
    next: u64,
    next_transfer: u64,
    /// Explicit batch state machine owning pending launches and stream events.
    batch: BatchMachine<Opaque>,
    /// Pinned host blocks that stream-ordered copies stage out of.
    staging: Vec<StagingBlock>,
    /// Owned pinned destinations for asynchronous readbacks.
    readbacks: BTreeMap<crate::driver::CudaTransferId, ReadbackRecord>,
    /// Failed completion-event setup can leave a transfer in flight; retain
    /// its destination until context teardown if stream synchronization fails.
    orphaned_readbacks: Vec<OrphanedReadback>,
    readback_pool: BTreeMap<usize, Vec<OrphanedReadback>>,
    readback_pool_bytes: usize,
    /// Per-launch GPU timing from the last retired batch.
    last_step: Option<GpuStepTiming>,
    stream_idle: crate::stream_bracket::StreamBracket<Opaque>,
    last_stream_gap_ns: Option<u64>,
    gpu_timing: bool,
    /// Whether timing events have worked since the driver was bound.
    gpu_timer_available: Option<bool>,
    counters: DriverCounters,
    /// Pooled timing-enabled events (`flags = 0`), reused across batches.
    timing_pool: Vec<Opaque>,
    /// Pooled stream-ordering events (`CU_EVENT_DISABLE_TIMING`), reused across
    /// transfers and untimed launches.
    ordering_pool: Vec<Opaque>,
    /// Active peer stream-ordering events currently checked out, keyed by their
    /// opaque handle value for O(log N) release. Strictly disjoint from
    /// `free_events`; both are destroyed at drop.
    order_events: BTreeMap<u64, Opaque>,
    /// Pooled peer stream-ordering events not currently recorded for a peer to
    /// wait on, capped at [`MAX_FREE_EVENTS`].
    free_events: Vec<Opaque>,
    /// Reused per-launch kernel argument storage. Each launch clears and
    /// refills it, so the hot path keeps its capacity instead of allocating
    /// fresh vectors per launch.
    launch_buffer_ids: Vec<HandleId>,
    launch_upload_events: Vec<Opaque>,
    launch_device_pointers: Vec<CuDevicePtr>,
    launch_params: Vec<KernelParam>,
    /// Whether a pair may copy device to device. Off, every pair is
    /// host-staged (a test topology).
    peer_links: bool,
    /// Measurement control: keep pinned copies and events, but enqueue copies
    /// on the compute stream to isolate the effect of the second stream.
    #[cfg(test)]
    transfers_on_compute_stream: bool,
}

impl SystemCudaDriver {
    #[must_use]
    pub fn new() -> Self {
        Self {
            loaded: None,
            bound: None,
            modules: BTreeMap::new(),
            buffers: BTreeMap::new(),
            next: 1,
            next_transfer: 1,
            batch: BatchMachine::new(),
            staging: Vec::new(),
            readbacks: BTreeMap::new(),
            orphaned_readbacks: Vec::new(),
            readback_pool: BTreeMap::new(),
            readback_pool_bytes: 0,
            last_step: None,
            stream_idle: crate::stream_bracket::StreamBracket::default(),
            last_stream_gap_ns: None,
            gpu_timing: false,
            gpu_timer_available: None,
            counters: DriverCounters::default(),
            timing_pool: Vec::new(),
            ordering_pool: Vec::new(),
            order_events: BTreeMap::new(),
            free_events: Vec::new(),
            launch_buffer_ids: Vec::new(),
            launch_upload_events: Vec::new(),
            launch_device_pointers: Vec::new(),
            launch_params: Vec::new(),
            peer_links: true,
            #[cfg(test)]
            transfers_on_compute_stream: false,
        }
    }

    /// A driver with no device-to-device copies: every pair, including two
    /// drivers on one device, is host-staged. Used to exercise the fallback on
    /// a machine whose devices could talk directly.
    #[must_use]
    pub fn without_peer_links(mut self) -> Self {
        self.peer_links = false;
        self
    }

    /// Load `libcuda` and `cuInit` once.
    fn ensure_loaded(&mut self) -> CudaResult<Api> {
        if let Some(loaded) = &self.loaded {
            return Ok(loaded.api);
        }
        let library = load_library()?;
        // SAFETY: the library was just loaded as the CUDA driver.
        let api = unsafe { Api::resolve(&library) }?;
        // SAFETY: `cuInit` takes only flags and may be called repeatedly.
        let status = unsafe { (api.cu_init)(0) };
        if status != CUDA_SUCCESS {
            let mut error = api.error(status, "cuInit");
            error.class = CudaErrorClass::Unavailable;
            return Err(error);
        }
        self.loaded = Some(Loaded {
            api,
            _library: Some(library),
        });
        Ok(api)
    }

    /// The API table with the bound context made current on this thread.
    fn current(&self) -> CudaResult<Api> {
        let loaded = self.loaded.as_ref().ok_or_else(|| {
            CudaError::new(CudaErrorClass::Driver, "the CUDA driver is not loaded")
        })?;
        let bound = self
            .bound
            .as_ref()
            .ok_or_else(|| CudaError::new(CudaErrorClass::Driver, "no CUDA device is bound"))?;
        // The context is retained for as long as `bound` lives.
        let status = make_current(&loaded.api, bound.context.0, bound.retain_id);
        loaded.api.check(status, "cuCtxSetCurrent")?;
        Ok(loaded.api)
    }

    /// Verify actual delivery in the requested direction; capability reporting
    /// alone can be wrong on PCIe topologies with broken peer routing.
    fn probe_peer_copy(&self, api: &Api, source_context: *mut c_void) -> CudaResult<bool> {
        let destination_context = self
            .bound
            .as_ref()
            .ok_or_else(|| CudaError::new(CudaErrorClass::Driver, "no CUDA device is bound"))?
            .context
            .0;
        let pattern: [u8; 64] =
            std::array::from_fn(|index| (index as u8).wrapping_mul(37).wrapping_add(91));
        let mut received = [0_u8; 64];
        let mut source = 0;
        let mut destination = 0;
        let mut copy_may_be_pending = false;
        let result = (|| {
            // Retain ID is unavailable for the other driver: force a context
            // switch and invalidate the thread-local context cache.
            api.check(
                make_current(api, source_context, 0),
                "cuCtxSetCurrent(source)",
            )?;
            // SAFETY: the peer's retained context remains live during probing;
            // both allocation outputs and host buffers are valid for their sizes.
            api.check(
                unsafe { (api.cu_mem_alloc)(&raw mut source, pattern.len()) },
                "cuMemAlloc(source probe)",
            )?;
            api.check(
                unsafe { (api.cu_memcpy_htod)(source, pattern.as_ptr().cast(), pattern.len()) },
                "cuMemcpyHtoD(source probe)",
            )?;
            self.current()?;
            api.check(
                unsafe { (api.cu_mem_alloc)(&raw mut destination, pattern.len()) },
                "cuMemAlloc(destination probe)",
            )?;
            api.check(
                unsafe {
                    (api.cu_memcpy_htod)(destination, received.as_ptr().cast(), received.len())
                },
                "cuMemcpyHtoD(destination probe)",
            )?;
            // A failed submission can still report an earlier asynchronous
            // error, so treat the copy as potentially enqueued until drained.
            copy_may_be_pending = true;
            api.check(
                unsafe {
                    (api.cu_memcpy_peer_async)(
                        destination,
                        destination_context,
                        source,
                        source_context,
                        pattern.len(),
                        std::ptr::null_mut(),
                    )
                },
                "cuMemcpyPeerAsync(probe)",
            )?;
            api.check(
                unsafe { (api.cu_ctx_synchronize)() },
                "cuCtxSynchronize(probe)",
            )?;
            copy_may_be_pending = false;
            api.check(
                unsafe {
                    (api.cu_memcpy_dtoh)(received.as_mut_ptr().cast(), destination, received.len())
                },
                "cuMemcpyDtoH(probe)",
            )?;
            Ok(received == pattern)
        })();
        // A failed submission or synchronization may still leave a copy in
        // flight. Drain before freeing either endpoint; if that fails, retain
        // the scratch allocations until their contexts are destroyed.
        if copy_may_be_pending {
            let drained = self.current().and_then(|_| {
                // SAFETY: the destination context is current.
                api.check(
                    unsafe { (api.cu_ctx_synchronize)() },
                    "cuCtxSynchronize(probe cleanup)",
                )
            });
            if let Err(error) = drained {
                return result.and(Err(error));
            }
        }
        // Free in the owning contexts, including after a failed operation.
        // Preserve failures rather than reporting an unverified link as peer.
        let mut cleanup = Ok(());
        if destination != 0 {
            cleanup = self.current().and_then(|_| {
                // SAFETY: allocation belongs to the current destination context.
                api.check(
                    unsafe { (api.cu_mem_free)(destination) },
                    "cuMemFree(destination probe)",
                )
            });
        }
        if source != 0 {
            let free_source = api
                .check(
                    make_current(api, source_context, 0),
                    "cuCtxSetCurrent(source cleanup)",
                )
                .and_then(|_| {
                    // SAFETY: allocation belongs to the current source context.
                    api.check(
                        unsafe { (api.cu_mem_free)(source) },
                        "cuMemFree(source probe)",
                    )
                });
            cleanup = cleanup.and(free_source);
        }
        let restore = self.current().map(|_| ());
        result.and_then(|delivered| cleanup.and(restore).map(|()| delivered))
    }

    /// The transfer stream of the bound context, or the same failure
    /// [`Self::current`] reports when no device is bound.
    fn transfer_stream(&self) -> CudaResult<Opaque> {
        self.bound
            .as_ref()
            .map(|bound| {
                #[cfg(test)]
                if self.transfers_on_compute_stream {
                    return Opaque(std::ptr::null_mut());
                }
                bound.transfer_stream
            })
            .ok_or_else(|| CudaError::new(CudaErrorClass::Driver, "no CUDA device is bound"))
    }

    fn mint(&mut self) -> CudaResult<HandleId> {
        let id = HandleId(self.next);
        self.next = self.next.checked_add(1).ok_or_else(|| {
            CudaError::new(CudaErrorClass::Driver, "CUDA handle id space exhausted")
        })?;
        Ok(id)
    }

    /// A live buffer by handle, or the uniform invalid-handle failure every
    /// buffer-copy path reports.
    fn buffer(&self, id: HandleId) -> CudaResult<&BufferRecord> {
        self.buffers.get(&id).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::InvalidHandle,
                format!("handle {} is not a live buffer", id.0),
            )
        })
    }

    fn buffer_mut(&mut self, id: HandleId) -> CudaResult<&mut BufferRecord> {
        self.buffers.get_mut(&id).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::InvalidHandle,
                format!("handle {} is not a live buffer", id.0),
            )
        })
    }

    /// Put the three per-launch scratch vectors back so their backing
    /// storage survives a failed launch; every early return after
    /// `launch` takes them goes through here.
    fn put_launch_scratch(
        &mut self,
        device_pointers: Vec<CuDevicePtr>,
        params: Vec<KernelParam>,
        buffer_ids: Vec<HandleId>,
    ) {
        self.launch_device_pointers = device_pointers;
        self.launch_params = params;
        self.launch_buffer_ids = buffer_ids;
    }

    fn record_buffer_use(&mut self, api: &Api, buffer_ids: &[HandleId]) -> CudaResult<()> {
        // The launch's timing end event is already a compute-completion event.
        // Reuse it for buffer dependencies; allocate a non-timing event only
        // when timing capture failed, avoiding a second event per launch.
        let completion = match self.batch.last_launch_end_event() {
            Some(event) => Ok((event, false)),
            None => self
                .ordering_event(api, std::ptr::null_mut())
                .map(|event| (event, true)),
        };
        if let Ok((event, transfer_owned)) = completion {
            // Every recorded completion event reserves a sequence number —
            // including a reused timing end event — so watermark liveness
            // retires the buffer markers cleanly on batch retirement.
            let seq = self.batch.reserve_seq();
            if transfer_owned {
                self.batch.push_transfer_event(event, StreamTag::Other, seq);
            }
            let marker = Marker {
                event,
                seq,
                stream: StreamTag::Other,
            };
            for &id in buffer_ids {
                self.buffer_mut(id)?.record_compute(marker);
            }
        } else {
            // The accepted launch has no event for future transfers; retire it
            // synchronously rather than leave a buffer dependency unordered.
            // SAFETY: waits for the accepted launch and all staged work.
            let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.cu_ctx_synchronize)()
            });
            api.check(status, "cuCtxSynchronize")?;
            self.retire(api);
        }
        Ok(())
    }

    /// A pinned host slot of `len` bytes for one stream-ordered copy.
    ///
    /// Blocks are handed out first-fit and never reused until [`Self::retire`]
    /// or a completed transfer-stream event retires them, so a copy still
    /// queued on the stream reads bytes nobody will overwrite.
    fn staging_slot(&mut self, api: &Api, len: usize, seq: u64) -> CudaResult<*mut u8> {
        for block in &mut self.staging {
            if block.len - block.next >= len {
                // SAFETY: `next + len` is inside the block, checked above, and
                // the block is pinned host memory of exactly `block.len` bytes.
                let slot = unsafe { block.pointer.add(block.next) };
                block.next += len;
                block.last_seq = seq;
                return Ok(slot);
            }
        }
        let capacity = len.max(STAGING_BLOCK_BYTES);
        let mut pointer: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer; flags 0 request the portable default, and
        // `capacity` bytes are allocated or the call reports failure.
        let status = unsafe { (api.cu_mem_host_alloc)(&raw mut pointer, capacity, 0) };
        api.check(status, "cuMemHostAlloc")?;
        let pointer = pointer.cast::<u8>();
        self.staging.push(StagingBlock {
            pointer,
            len: capacity,
            next: len,
            last_seq: seq,
        });
        Ok(pointer)
    }

    fn timing_event(&mut self, api: &Api) -> Option<Opaque> {
        let event = if let Some(event) = self.timing_pool.pop() {
            event.0
        } else {
            let mut event: CuEvent = std::ptr::null_mut();
            // SAFETY: `event` is a valid out-pointer and flags 0 request the
            // default timing-enabled event used for elapsed-time measurements.
            let status = unsafe { (api.cu_event_create)(&raw mut event, 0) };
            if status != CUDA_SUCCESS {
                return None;
            }
            event
        };
        // SAFETY: the event was created by this driver with timing enabled;
        // NULL selects the default stream, matching `cuLaunchKernel`.
        let status = unsafe { (api.cu_event_record)(event, std::ptr::null_mut()) };
        if status != CUDA_SUCCESS {
            // SAFETY: discard on record failure rather than returning to pool.
            unsafe { (api.cu_event_destroy)(event) };
            return None;
        }
        Some(Opaque(event))
    }

    fn take_ordering_event(&mut self, api: &Api, what: &str) -> CudaResult<Opaque> {
        if let Some(event) = self.ordering_pool.pop() {
            return Ok(event);
        }
        let mut event: CuEvent = std::ptr::null_mut();
        // SAFETY: valid out-pointer; ordering does not require timing.
        let status = unsafe { (api.cu_event_create)(&raw mut event, CU_EVENT_DISABLE_TIMING) };
        api.check(status, what)?;
        Ok(Opaque(event))
    }

    fn ordering_event(&mut self, api: &Api, stream: CuStream) -> CudaResult<Opaque> {
        let event = self.take_ordering_event(api, "cuEventCreate")?;
        // SAFETY: event was created by this driver and the stream belongs to
        // this context.
        let status = unsafe { (api.cu_event_record)(event.0, stream) };
        if status != CUDA_SUCCESS {
            // SAFETY: discard on record failure rather than returning to pool.
            unsafe { (api.cu_event_destroy)(event.0) };
            return Err(api.error(status, "cuEventRecord"));
        }
        Ok(event)
    }

    fn wait_events(
        events: impl IntoIterator<Item = Opaque>,
        mut wait: impl FnMut(Opaque) -> CudaResult<()>,
    ) -> CudaResult<()> {
        for event in events {
            wait(event)?;
        }
        Ok(())
    }

    fn wait_on_stream(api: &Api, stream: CuStream, event: Opaque) -> CudaResult<()> {
        // SAFETY: event was created by this driver and its context is current;
        // CUDA permits a stream to wait on an event from another stream.
        let status = unsafe { (api.cu_stream_wait_event)(stream, event.0, 0) };
        api.check(status, "cuStreamWaitEvent")
    }

    fn destroy_event(api: &Api, event: Opaque) {
        // SAFETY: event was created by this driver and is no longer needed.
        unsafe { (api.cu_event_destroy)(event.0) };
    }

    /// Read elapsed CUDA event time in nanoseconds. Event elapsed-time values
    /// are milliseconds as `f32`; preserve their fractional microseconds.
    // The guard below rejects every value a cast cannot carry (not finite, or
    // negative), so the truncation is the intended sub-nanosecond drop of a
    // measured duration, and the sign is already known positive.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn elapsed_ns(api: &Api, start: Opaque, end: Opaque) -> Option<u64> {
        let mut elapsed_ms = 0_f32;
        // SAFETY: both events came from this driver's default stream and have
        // completed before retirement; `elapsed_ms` is a valid out-pointer.
        let status = unsafe { (api.cu_event_elapsed_time)(&raw mut elapsed_ms, start.0, end.0) };
        (status == CUDA_SUCCESS && elapsed_ms.is_finite() && elapsed_ms >= 0.0)
            .then_some((elapsed_ms * 1_000_000.0) as u64)
    }

    /// Measure host time spent inside a CUDA API call that can block for
    /// device work. This is a monotonic host timer, distinct from CUDA event
    /// timings, which measure device execution.
    fn measure_blocking_wait<T>(counters: &mut DriverCounters, call: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let result = call();
        let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        counters.blocking_wait_ns = counters.blocking_wait_ns.saturating_add(elapsed_ns);
        result
    }

    fn record_timer_result(gpu_timer_available: &mut Option<bool>, available: bool) {
        if !available {
            *gpu_timer_available = Some(false);
        } else if gpu_timer_available.is_none() {
            *gpu_timer_available = Some(true);
        }
    }

    fn note_timer_result(&mut self, available: bool) {
        Self::record_timer_result(&mut self.gpu_timer_available, available);
    }

    /// Resolve each launch independently, retaining the first start event as
    /// the timing origin until every elapsed-time query has completed.
    fn resolve_launch_events<E: Copy>(
        events: Vec<(Option<E>, Option<E>)>,
        mut elapsed_ns: impl FnMut(E, E) -> Option<u64>,
        mut retire_event: impl FnMut(E),
        retain_last_end: bool,
    ) -> (Vec<Option<GpuLaunchTiming>>, Option<E>) {
        let origin = events.first().and_then(|(start, _)| *start);
        let last_index = events.len().checked_sub(1);
        let mut retained_end = None;
        let mut launches = Vec::with_capacity(events.len());
        for (index, (start, end)) in events.into_iter().enumerate() {
            let timing = match (start, end) {
                (Some(start), Some(end)) => {
                    let gpu_ns = elapsed_ns(start, end);
                    let start_us = origin.map_or(Some(0), |origin| {
                        elapsed_ns(origin, start).map(|nanos| nanos / 1_000)
                    });
                    start_us
                        .zip(gpu_ns)
                        .map(|(start_us, gpu_ns)| GpuLaunchTiming {
                            start_us,
                            gpu_us: gpu_ns / 1_000,
                            gpu_ns,
                        })
                }
                _ => None,
            };
            launches.push(timing);
            if let Some(start) = start
                && index != 0
            {
                retire_event(start);
            }
            if let Some(end) = end {
                if retain_last_end && Some(index) == last_index {
                    retained_end = Some(end);
                } else {
                    retire_event(end);
                }
            }
        }
        if let Some(origin) = origin {
            retire_event(origin);
        }
        (launches, retained_end)
    }

    /// Record that a blocking call returned successfully, so every launch
    /// queued before it has finished.
    fn retire(&mut self, api: &Api) {
        let retired = self.batch.retire();
        self.retire_dependencies(api, retired.dependency_events);
        if retired.launches > 0 {
            self.counters.command_submits += 1;
            self.counters.blocking_waits += 1;
        }
        // A completed context sync retires both streams: pinned blocks may now
        // be reused, watermark liveness invalidates prior buffer and readback
        // markers in O(1), and every ordering event returns to the pool.
        for block in &mut self.staging {
            block.next = 0;
        }
        self.ordering_pool.extend(retired.transfer_events);
        // Every accepted launch has an event slot, even when CUDA could not
        // allocate or record its events. Resolve independently so one failed
        // timestamp never makes a large retired batch untimed wholesale.
        let events = retired.step_events;
        if !events.is_empty() {
            self.last_step = None;
            let first_start = events.first().and_then(|(start, _)| *start);
            let last_end = events.last().and_then(|(_, end)| *end);
            let wall_ns = match first_start.zip(last_end) {
                Some((start, end)) => {
                    let elapsed = Self::elapsed_ns(api, start, end);
                    self.note_timer_result(elapsed.is_some());
                    elapsed
                }
                None => None,
            };
            self.last_stream_gap_ns = None;
            let old_end = self.stream_idle.retire(last_end, Some(0), |previous| {
                let gap = first_start.and_then(|start| Self::elapsed_ns(api, *previous, start));
                self.last_stream_gap_ns = gap;
                gap
            });
            let timing_pool = &mut self.timing_pool;
            let gpu_timer_available = &mut self.gpu_timer_available;
            let (launches, _) = Self::resolve_launch_events(
                events,
                |start, end| {
                    let elapsed = Self::elapsed_ns(api, start, end);
                    Self::record_timer_result(gpu_timer_available, elapsed.is_some());
                    elapsed
                },
                |event| timing_pool.push(event),
                true,
            );
            if let Some(event) = old_end {
                self.timing_pool.push(event);
            }
            if launches.iter().any(Option::is_some) || first_start.is_some() || last_end.is_some() {
                self.last_step = Some(GpuStepTiming { launches, wall_ns });
            }
        }
    }

    /// Read the dependency latency of every peer copy the blocking call that
    /// just returned finished, and return the timing events to the pool.
    fn retire_dependencies(&mut self, api: &Api, dependency_events: Vec<(Opaque, Opaque)>) {
        for (start, end) in dependency_events {
            let mut elapsed_ms = 0_f32;
            // SAFETY: both events were recorded on this driver's default
            // stream and have completed; `elapsed_ms` is a valid out-pointer.
            let status =
                unsafe { (api.cu_event_elapsed_time)(&raw mut elapsed_ms, start.0, end.0) };
            if status == CUDA_SUCCESS {
                // WHY: `cuEventElapsedTime` reports a measured duration in
                // milliseconds, so the value is non-negative and its
                // sub-microsecond remainder is the intended truncation.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let us = (elapsed_ms * 1000.0) as u64;
                let peer = &mut self.counters.peer;
                peer.timed += 1;
                peer.dependency_us = peer.dependency_us.saturating_add(us);
                peer.max_dependency_us = peer.max_dependency_us.max(us);
            }
            self.timing_pool.push(start);
            self.timing_pool.push(end);
        }
    }

    fn probe(api: &Api, ordinal: u32, driver_version: i32) -> CudaResult<CudaDeviceInfo> {
        const NAME_CAPACITY: i32 = 256;

        let index = i32::try_from(ordinal)
            .map_err(|_| CudaError::new(CudaErrorClass::Driver, "CUDA ordinal exceeds i32"))?;
        let mut device: CuDevice = 0;
        // SAFETY: `device` is a valid out-pointer.
        let status = unsafe { (api.cu_device_get)(&raw mut device, index) };
        api.check(status, &format!("cuDeviceGet({ordinal})"))?;

        let mut degraded: Option<String> = None;
        let mut note = |what: &str| {
            degraded.get_or_insert_with(|| format!("{what} could not be probed"));
        };

        let attribute = |attribute_code: i32, what: &str, note: &mut dyn FnMut(&str)| -> u32 {
            let mut value = 0_i32;
            // SAFETY: `value` is a valid out-pointer.
            let status =
                unsafe { (api.cu_device_get_attribute)(&raw mut value, attribute_code, device) };
            if let (CUDA_SUCCESS, Ok(value)) = (status, u32::try_from(value)) {
                value
            } else {
                note(what);
                0
            }
        };
        let major = attribute(
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            "compute capability",
            &mut note,
        );
        let minor = attribute(
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            "compute capability",
            &mut note,
        );
        let sm_count = attribute(
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            "multiprocessor count",
            &mut note,
        );
        let max_threads = attribute(
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            "threads per block",
            &mut note,
        );
        let shared_min = attribute(
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
            "shared memory per block",
            &mut note,
        );
        let shared_max = attribute(
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            "opt-in shared memory per block",
            &mut note,
        );
        let warp = attribute(CU_DEVICE_ATTRIBUTE_WARP_SIZE, "warp size", &mut note);
        let integrated = attribute(CU_DEVICE_ATTRIBUTE_INTEGRATED, "integrated flag", &mut note);

        let mut uuid_bytes = [0_u8; 16];
        // SAFETY: `uuid_bytes` is the 16-byte `CUuuid` the driver fills.
        let status = unsafe { (api.cu_device_get_uuid)(&raw mut uuid_bytes, device) };
        let uuid = if status == CUDA_SUCCESS {
            format_uuid(&uuid_bytes)
        } else {
            note("device UUID");
            String::new()
        };

        let mut name_buffer = [0 as c_char; NAME_CAPACITY as usize];
        // SAFETY: the capacity passed is the buffer's length.
        let status =
            unsafe { (api.cu_device_get_name)(name_buffer.as_mut_ptr(), NAME_CAPACITY, device) };
        let name = if status == CUDA_SUCCESS {
            name_buffer[name_buffer.len() - 1] = 0;
            // SAFETY: NUL-terminated just above.
            unsafe { CStr::from_ptr(name_buffer.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        } else {
            note("device name");
            String::new()
        };

        let mut total = 0_usize;
        // SAFETY: `total` is a valid out-pointer.
        let status = unsafe { (api.cu_device_total_mem)(&raw mut total, device) };
        let total_bytes = if status == CUDA_SUCCESS {
            total as u64
        } else {
            note("total memory");
            0
        };

        Ok(CudaDeviceInfo {
            ordinal,
            name,
            uuid,
            total_bytes,
            compute_capability: (major, minor),
            sm_count,
            max_threads_per_block: max_threads,
            shared_memory_min_bytes: shared_min,
            shared_memory_max_bytes: shared_max,
            warp_size: warp,
            integrated: integrated != 0,
            driver_version,
            degraded,
        })
    }

    /// Resolve one declared entry: its function and its parameter sizes.
    fn resolve_entry(api: &Api, module: Opaque, entry: &str) -> CudaResult<FunctionRecord> {
        let name = std::ffi::CString::new(entry).map_err(|_| {
            CudaError::new(
                CudaErrorClass::Rejected,
                format!("entry name `{entry}` contains a NUL byte"),
            )
        })?;
        let mut function: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer, live module, NUL-terminated name.
        let status =
            unsafe { (api.cu_module_get_function)(&raw mut function, module.0, name.as_ptr()) };
        if status == CUDA_ERROR_NOT_FOUND {
            return Err(CudaError::new(
                CudaErrorClass::Rejected,
                format!("declared entry `{entry}` is not in the module"),
            )
            .with_result(status));
        }
        api.check(status, &format!("cuModuleGetFunction({entry})"))?;

        let param_info = api.cu_func_get_param_info.ok_or_else(|| {
            // target: a driver before CUDA 12.3 has no cuFuncGetParamInfo
            CudaError::impossible(
                "this CUDA driver cannot report kernel parameter sizes (cuFuncGetParamInfo, \
                 CUDA 12.3+); launches cannot be checked, so none are allowed",
            )
        })?;
        let mut param_sizes = Vec::new();
        for index in 0..=MAX_KERNEL_PARAMS {
            let mut offset = 0_usize;
            let mut size = 0_usize;
            // SAFETY: valid function and out-pointers.
            let status = unsafe { param_info(function, index, &raw mut offset, &raw mut size) };
            if status == CUDA_ERROR_INVALID_VALUE {
                // The documented end-of-parameters marker.
                break;
            }
            api.check(status, &format!("cuFuncGetParamInfo({entry}, {index})"))?;
            if index == MAX_KERNEL_PARAMS {
                // target: the driver caps a kernel's parameter signature
                return Err(CudaError::impossible(format!(
                    "entry `{entry}` exceeds the {MAX_KERNEL_PARAMS}-parameter signature limit"
                )));
            }
            param_sizes.push(u32::try_from(size).map_err(|_| {
                CudaError::new(
                    CudaErrorClass::Driver,
                    format!("entry `{entry}` parameter {index} is {size} bytes wide"),
                )
            })?);
        }
        Ok(FunctionRecord {
            function: Opaque(function),
            signature: EntrySignature { param_sizes },
        })
    }
}

/// Canonical 8-4-4-4-12 lowercase UUID, the spelling `nvidia-smi` prints
/// after its `GPU-` prefix.
fn format_uuid(bytes: &[u8; 16]) -> String {
    let mut text = String::with_capacity(36);
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(index, 4 | 6 | 8 | 10) {
            text.push('-');
        }
        write!(text, "{byte:02x}").ok();
    }
    text
}

impl Default for SystemCudaDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl CudaDriver for SystemCudaDriver {
    fn begin_stream_idle(&mut self) {
        if let Some(event) = self.stream_idle.open() {
            self.timing_pool.push(event);
        }
        self.last_stream_gap_ns = None;
    }

    fn end_stream_idle(&mut self) {
        if let Some(event) = self.stream_idle.close().0 {
            self.timing_pool.push(event);
        }
        self.last_stream_gap_ns = None;
    }

    fn last_stream_gap_ns(&self) -> Option<u64> {
        self.last_stream_gap_ns
    }

    fn set_gpu_timing(&mut self, enabled: bool) {
        self.gpu_timing = enabled;
    }

    fn bound_ordinal(&self) -> Option<u32> {
        self.bound.as_ref().map(|bound| bound.ordinal)
    }

    fn discover(&mut self) -> CudaResult<Vec<CudaDeviceInfo>> {
        let api = self.ensure_loaded()?;
        let mut driver_version = 0_i32;
        // SAFETY: valid out-pointer.
        let status = unsafe { (api.cu_driver_get_version)(&raw mut driver_version) };
        api.check(status, "cuDriverGetVersion")?;
        let mut count = 0_i32;
        // SAFETY: valid out-pointer.
        let status = unsafe { (api.cu_device_get_count)(&raw mut count) };
        api.check(status, "cuDeviceGetCount")?;
        let count = u32::try_from(count).map_err(|_| {
            CudaError::new(
                CudaErrorClass::Unavailable,
                "cuDeviceGetCount returned a negative count",
            )
        })?;
        (0..count)
            .map(|ordinal| Self::probe(&api, ordinal, driver_version))
            .collect()
    }

    fn bind(&mut self, ordinal: u32) -> CudaResult<()> {
        if self.bound.is_some() {
            return Err(CudaError::new(
                CudaErrorClass::Rejected,
                "exactly one CUDA device per driver",
            ));
        }
        let api = self.ensure_loaded()?;
        let index = i32::try_from(ordinal)
            .map_err(|_| CudaError::new(CudaErrorClass::Rejected, "CUDA ordinal exceeds i32"))?;
        let mut device: CuDevice = 0;
        // SAFETY: valid out-pointer.
        let status = unsafe { (api.cu_device_get)(&raw mut device, index) };
        api.check(status, &format!("cuDeviceGet({ordinal})"))?;
        let mut major = 0_i32;
        // SAFETY: valid out-pointer.
        let status = unsafe {
            (api.cu_device_get_attribute)(
                &raw mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                device,
            )
        };
        api.check(status, "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)")?;
        let mut minor = 0_i32;
        // SAFETY: valid out-pointer.
        let status = unsafe {
            (api.cu_device_get_attribute)(
                &raw mut minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                device,
            )
        };
        api.check(status, "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)")?;
        let (Ok(major), Ok(minor)) = (u32::try_from(major), u32::try_from(minor)) else {
            return Err(CudaError::impossible(format!(
                "CUDA device compute capability ({major}, {minor}) is below the required sm_80 (8, 0) minimum"
            )));
        };
        check_compute_capability(major, minor)?;
        let mut context: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer; the retain is balanced in `Drop`.
        let status = unsafe { (api.cu_primary_ctx_retain)(&raw mut context, device) };
        api.check(status, "cuDevicePrimaryCtxRetain")?;
        let retain_id = allocate_retain_id();
        // The context was just retained.
        let status = make_current(&api, context, retain_id);
        if status != CUDA_SUCCESS {
            // SAFETY: balances the retain above.
            unsafe { (api.cu_primary_ctx_release)(device) };
            forget_current();
            return Err(api.error(status, "cuCtxSetCurrent"));
        }
        let mut stream: CuStream = std::ptr::null_mut();
        // SAFETY: valid out-pointer; non-blocking prevents legacy default-stream
        // synchronization from serializing transfers with compute.
        let status = unsafe { (api.cu_stream_create)(&raw mut stream, CU_STREAM_NON_BLOCKING) };
        if status != CUDA_SUCCESS {
            // SAFETY: balances the retained primary context above.
            unsafe { (api.cu_primary_ctx_release)(device) };
            forget_current();
            return Err(api.error(status, "cuStreamCreate"));
        }
        self.bound = Some(Bound {
            ordinal,
            device,
            context: Opaque(context),
            retain_id,
            transfer_stream: Opaque(stream),
        });
        Ok(())
    }

    fn load_module(&mut self, image: &[u8], entries: &[String]) -> CudaResult<LoadedModule> {
        let api = self.current()?;
        // PTX text must be NUL-terminated.
        let mut image = image.to_vec();
        image.push(0);
        let mut log = vec![0_u8; JIT_LOG_BYTES];
        let mut options = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut values: [*mut c_void; 2] = [log.as_mut_ptr().cast(), log.len() as *mut c_void];
        let mut module: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer, NUL-terminated image, and option/value
        // arrays of the stated length that outlive the call.
        let status = unsafe {
            (api.cu_module_load_data_ex)(
                &raw mut module,
                image.as_ptr().cast(),
                2,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        if status != CUDA_SUCCESS {
            let jit = String::from_utf8_lossy(&log)
                .split('\0')
                .next()
                .unwrap_or_default()
                .trim()
                .to_owned();
            let mut error = api.error(status, "cuModuleLoadDataEx");
            if !jit.is_empty() {
                write!(error.message, "; JIT log: {jit}").ok();
            }
            return Err(error);
        }
        let module = Opaque(module);
        let mut functions = BTreeMap::new();
        for entry in entries {
            match Self::resolve_entry(&api, module, entry) {
                Ok(record) => {
                    functions.insert(entry.clone(), record);
                }
                Err(error) => {
                    // Do not leak a module the caller will never see.
                    // SAFETY: the module was just loaded.
                    unsafe { (api.cu_module_unload)(module.0) };
                    return Err(error);
                }
            }
        }
        let id = self.mint()?;
        let signatures = functions
            .iter()
            .map(|(name, record)| (name.clone(), record.signature.clone()))
            .collect();
        self.modules.insert(id, ModuleRecord { module, functions });
        self.counters.module_loads += 1;
        Ok(LoadedModule {
            id,
            entries: signatures,
        })
    }

    fn memory_info(&mut self) -> CudaResult<(u64, u64)> {
        let api = self.current()?;
        let (mut free, mut total) = (0_usize, 0_usize);
        // SAFETY: both out-pointers are valid; the context is current.
        let status = unsafe { (api.cu_mem_get_info)(&raw mut free, &raw mut total) };
        api.check(status, "cuMemGetInfo")?;
        Ok((free as u64, total as u64))
    }

    fn function_attributes(
        &mut self,
        module: HandleId,
        entry: &str,
    ) -> CudaResult<FunctionAttributes> {
        let api = self.current()?;
        let record = self.modules.get(&module).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::InvalidHandle,
                format!("handle {} is not a live module", module.0),
            )
        })?;
        let function = record.functions.get(entry).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::Rejected,
                format!("entry `{entry}` was not declared when the module was compiled"),
            )
        })?;
        let get_attribute = api.cu_func_get_attribute.ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::UnsupportedNotYet,
                "libcuda does not export cuFuncGetAttribute",
            )
        })?;
        let query = |code: i32| -> CudaResult<u32> {
            let mut value: i32 = 0;
            // SAFETY: live function handle and a valid out-pointer; the
            // context is current.
            let status = unsafe { get_attribute(&raw mut value, code, function.function.0) };
            api.check(status, "cuFuncGetAttribute")?;
            u32::try_from(value).map_err(|_| {
                CudaError::new(
                    CudaErrorClass::Driver,
                    format!("cuFuncGetAttribute({code}) returned {value}"),
                )
            })
        };
        Ok(FunctionAttributes {
            max_threads_per_block: query(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            static_shared_bytes: query(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
            local_bytes: query(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
            registers: query(CU_FUNC_ATTRIBUTE_NUM_REGS)?,
        })
    }

    fn alloc(&mut self, bytes: u64) -> CudaResult<HandleId> {
        let api = self.current()?;
        let size = usize::try_from(bytes).map_err(|_| {
            CudaError::new(
                CudaErrorClass::OutOfMemory,
                "allocation exceeds the address space",
            )
        })?;
        let mut pointer: CuDevicePtr = 0;
        // SAFETY: valid out-pointer. `cuMemAlloc` rejects zero bytes, so an
        // empty tensor's buffer is backed by one byte and recorded as empty;
        // every range check sees length zero.
        let status = unsafe { (api.cu_mem_alloc)(&raw mut pointer, size.max(1)) };
        api.check(status, "cuMemAlloc")?;
        let id = match self.mint() {
            Ok(id) => id,
            Err(error) => {
                // SAFETY: the allocation was just made and is unowned.
                unsafe { (api.cu_mem_free)(pointer) };
                return Err(error);
            }
        };
        self.buffers.insert(
            id,
            BufferRecord {
                pointer,
                len: bytes,
                last_compute: None,
                last_upload: None,
            },
        );
        self.counters.buffer_allocations += 1;
        // `cuMemAlloc` memory is undefined; zero it stream-ordered so a fresh
        // allocation and a reused (pool) one have the same defined contents.
        if bytes != 0 {
            // SAFETY: the pointer was just allocated for `bytes` bytes; the
            // fill is enqueued on the default stream every launch uses, so it
            // is ordered after earlier work and before later work.
            let status =
                unsafe { (api.cu_memset_d8_async)(pointer, 0, size, std::ptr::null_mut()) };
            if let Err(error) = api.check(status, "cuMemsetD8Async") {
                self.buffers.remove(&id);
                // SAFETY: the allocation was just made and is unowned.
                unsafe { (api.cu_mem_free)(pointer) };
                return Err(error);
            }
            // The transfer stream does not order itself after the default
            // stream. A copy into this buffer would otherwise race the fill
            // above, which waits behind every queued launch, and land first
            // only to be zeroed: the buffer's compute marker makes a later
            // upload or download wait for the fill.
            if let Ok(event) = self.ordering_event(&api, std::ptr::null_mut()) {
                let seq = self.batch.reserve_seq();
                self.batch.push_transfer_event(event, StreamTag::Other, seq);
                self.buffer_mut(id)?.last_compute = Some(Marker {
                    event,
                    seq,
                    stream: StreamTag::Other,
                });
            } else {
                // No event to wait on: retire the fill before any copy.
                let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                    (api.cu_ctx_synchronize)()
                });
                api.check(status, "cuCtxSynchronize")?;
                self.retire(&api);
            }
        }
        Ok(id)
    }

    fn write(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> CudaResult<()> {
        let api = self.current()?;
        let (pointer, len) = {
            let buffer = self.buffer(id)?;
            (buffer.pointer, buffer.len)
        };
        validate_range("write", offset, bytes.len() as u64, len)?;
        // Synchronous transfers are an explicit batch boundary: finish both
        // streams before a pageable copy and retire staging/dependencies.
        // SAFETY: waits for all work in the current context.
        let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
            (api.cu_ctx_synchronize)()
        });
        api.check(status, "cuCtxSynchronize")?;
        self.retire(&api);
        // SAFETY: the range is inside the allocation, checked above, and the
        // host slice is valid for `bytes.len()` bytes.
        let status =
            unsafe { (api.cu_memcpy_htod)(pointer + offset, bytes.as_ptr().cast(), bytes.len()) };
        api.check(status, "cuMemcpyHtoD")?;
        Ok(())
    }

    fn write_async(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> CudaResult<()> {
        let api = self.current()?;
        let (pointer, len, last_compute) = {
            let buffer = self.buffer(id)?;
            (
                buffer.pointer,
                buffer.len,
                self.batch.live_event(buffer.transfer_wait_for_compute()),
            )
        };
        validate_range("write", offset, bytes.len() as u64, len)?;
        let transfer_stream = self.transfer_stream()?.0;
        // Do not overwrite a buffer while a prior kernel is still reading or
        // writing it; unrelated buffers remain free to overlap compute.
        Self::wait_events(last_compute, |event| {
            Self::wait_on_stream(&api, transfer_stream, event)
        })?;
        // Reserved before the copy is enqueued so the staging block and the
        // completion event share one number.
        let seq = self.batch.reserve_seq();
        let slot = self.staging_slot(&api, bytes.len(), seq)?;
        // SAFETY: the slot is pinned host memory not used by an earlier queued
        // copy; the source slice is valid for the copied length.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), slot, bytes.len()) };
        // SAFETY: the destination range is live and checked; the pinned source
        // remains allocated through retirement; the non-blocking transfer
        // stream can overlap the default compute stream.
        let status = unsafe {
            (api.cu_memcpy_htod_async)(pointer + offset, slot.cast(), bytes.len(), transfer_stream)
        };
        api.check(status, "cuMemcpyHtoDAsync")?;
        let event = match self.ordering_event(&api, transfer_stream) {
            Ok(event) => event,
            Err(_error) => {
                // Without a completion event, synchronously finish the upload
                // before allowing a later launch to observe the buffer.
                // SAFETY: the stream belongs to the current context.
                let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                    (api.cu_stream_synchronize)(transfer_stream)
                });
                api.check(status, "cuStreamSynchronize")?;
                // SAFETY: also retire kernels ordered on the compute stream.
                let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                    (api.cu_ctx_synchronize)()
                });
                api.check(status, "cuCtxSynchronize")?;
                self.retire(&api);
                // The transfer was accepted and completed successfully; keep
                // the operation successful so byte accounting reflects it.
                self.counters.async_writes += 1;
                return Ok(());
            }
        };
        self.batch
            .push_transfer_event(event, StreamTag::TransferStream, seq);
        self.buffer_mut(id)?.last_upload = Some(Marker {
            event,
            seq,
            stream: StreamTag::TransferStream,
        });
        self.counters.async_writes += 1;
        Ok(())
    }

    fn read_async(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<CudaTransferId> {
        let api = self.current()?;
        let (pointer, buffer_len, last_compute) = {
            let buffer = self.buffer(id)?;
            (
                buffer.pointer,
                buffer.len,
                self.batch.live_event(buffer.transfer_wait_for_compute()),
            )
        };
        validate_range("read", offset, len, buffer_len)?;
        let transfer_id = CudaTransferId(self.next_transfer);
        let next_transfer = self.next_transfer.checked_add(1).ok_or_else(|| {
            CudaError::new(CudaErrorClass::Driver, "CUDA transfer id space exhausted")
        })?;
        let size = usize::try_from(len).map_err(|_| {
            CudaError::new(
                CudaErrorClass::Rejected,
                "read length exceeds the address space",
            )
        })?;
        if size == 0 {
            self.next_transfer = next_transfer;
            self.readbacks.insert(
                transfer_id,
                ReadbackRecord {
                    pointer: std::ptr::null_mut(),
                    len: 0,
                    capacity: 0,
                    event: None,
                },
            );
            self.counters.async_reads += 1;
            return Ok(transfer_id);
        }
        let transfer_stream = self.transfer_stream()?.0;
        // The download waits only for the latest producer of this allocation;
        // independent compute remains free to overlap it.
        Self::wait_events(last_compute, |event| {
            Self::wait_on_stream(&api, transfer_stream, event)
        })?;

        let capacity = size.checked_next_power_of_two().unwrap_or(size);
        let host = if let Some(block) = self.readback_pool.get_mut(&capacity).and_then(Vec::pop) {
            self.readback_pool_bytes -= capacity;
            block.0
        } else {
            let mut pointer: *mut c_void = std::ptr::null_mut();
            // SAFETY: the out-pointer is valid and ownership remains with the driver.
            let status = unsafe { (api.cu_mem_host_alloc)(&raw mut pointer, capacity, 0) };
            api.check(status, "cuMemHostAlloc(readback)")?;
            pointer
        };

        // Reserved before the copy is enqueued so the completion event carries
        // the position that a completed readback retires through.
        let seq = self.batch.reserve_seq();
        // Acquire before enqueueing the copy so allocation failure cannot leave
        // an untracked transfer in flight.
        let event = match self.take_ordering_event(&api, "cuEventCreate(readback)") {
            Ok(event) => event,
            Err(error) => {
                // SAFETY: no copy has been enqueued against this allocation.
                unsafe { (api.cu_mem_free_host)(host) };
                return Err(error);
            }
        };
        // SAFETY: `host` is pinned and size bytes long; device range was
        // validated and the transfer stream belongs to this context.
        let status =
            unsafe { (api.cu_memcpy_dtoh_async)(host, pointer + offset, size, transfer_stream) };
        if let Err(error) = api.check(status, "cuMemcpyDtoHAsync") {
            // SAFETY: failed enqueue means this destination is not in use;
            // destroy the event on the error path rather than pooling it.
            unsafe {
                (api.cu_event_destroy)(event.0);
                (api.cu_mem_free_host)(host);
            }
            return Err(error);
        }
        // SAFETY: records the completion marker after the accepted copy on its
        // stream; the host allocation must remain alive until it completes.
        let status = unsafe { (api.cu_event_record)(event.0, transfer_stream) };
        if api.check(status, "cuEventRecord(readback)").is_err() {
            // Recover synchronously before freeing the staging allocation. If
            // recovery also fails, retain it until context teardown.
            let sync = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.cu_stream_synchronize)(transfer_stream)
            });
            match api.check(sync, "cuStreamSynchronize(readback recovery)") {
                Ok(()) => {
                    // The transfer completed despite losing its event marker.
                    // Keep the host destination until its caller takes the token.
                    unsafe { (api.cu_event_destroy)(event.0) };
                    self.next_transfer = next_transfer;
                    self.readbacks.insert(
                        transfer_id,
                        ReadbackRecord {
                            pointer: host.cast(),
                            len: size,
                            capacity,
                            event: None,
                        },
                    );
                    self.counters.async_reads += 1;
                    return Ok(transfer_id);
                }
                Err(recovery_error) => {
                    // SAFETY: event failed to record and is discarded on error.
                    unsafe { (api.cu_event_destroy)(event.0) };
                    self.orphaned_readbacks.push(OrphanedReadback(host));
                    return Err(recovery_error);
                }
            }
        }
        self.next_transfer = next_transfer;
        let marker = Marker {
            event,
            seq,
            stream: StreamTag::TransferStream,
        };
        self.batch
            .push_transfer_event(event, StreamTag::TransferStream, seq);
        let buffer = self.buffer_mut(id)?;
        buffer.last_upload = Some(marker);
        buffer.last_compute = Some(marker);
        self.readbacks.insert(
            transfer_id,
            ReadbackRecord {
                pointer: host.cast(),
                len: size,
                capacity,
                event: Some(marker),
            },
        );
        self.counters.async_reads += 1;
        Ok(transfer_id)
    }

    fn complete_readback(&mut self, transfer: CudaTransferId) -> CudaResult<Vec<u8>> {
        let api = self.current()?;
        let (pointer, len, capacity, marker) = self
            .readbacks
            .get(&transfer)
            .map(|record| (record.pointer, record.len, record.capacity, record.event))
            .ok_or_else(|| {
                CudaError::new(
                    CudaErrorClass::InvalidHandle,
                    format!("readback {} is unknown or already completed", transfer.0),
                )
            })?;
        let live_marker = marker.filter(|marker| self.batch.is_live(marker.seq, marker.stream));
        if let Some(marker) = live_marker {
            // SAFETY: event belongs to this context and marks this readback's
            // transfer-stream copy as complete.
            let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.cu_event_synchronize)(marker.event.0)
            });
            api.check(status, "cuEventSynchronize(readback)")?;
        }
        // Remove before freeing host memory so a `cuMemFreeHost` error cannot
        // leave a freed/dangling pointer in `self.readbacks` for double-free.
        let _removed = self.readbacks.remove(&transfer);
        // The transfer stream runs in order, so a completed transfer-stream
        // event proves every earlier transfer-stream operation finished. Raising
        // the transfer watermark retires every earlier buffer/readback marker in
        // O(1), and the drained transfer-stream events return to the pool.
        if let Some(marker) = live_marker {
            let retired = self.batch.retire_transfer_stream_through(marker.seq);
            self.ordering_pool.extend(retired);
            // Every transfer-stream operation staged in these blocks has finished,
            // so their pinned slots are free to reuse.
            for block in &mut self.staging {
                if block.last_seq <= marker.seq {
                    block.next = 0;
                }
            }
        }
        let mut bytes = vec![0_u8; len];
        if len != 0 {
            // SAFETY: the completion event has fired, so the pinned source is
            // no longer written by CUDA and both ranges have `len` bytes.
            unsafe { std::ptr::copy_nonoverlapping(pointer, bytes.as_mut_ptr(), len) };
            const MAX_PARKED_READBACK_BYTES: usize = 64 * 1024 * 1024;
            if capacity <= MAX_PARKED_READBACK_BYTES - self.readback_pool_bytes {
                self.readback_pool
                    .entry(capacity)
                    .or_default()
                    .push(OrphanedReadback(pointer.cast()));
                self.readback_pool_bytes += capacity;
            } else {
                // SAFETY: no queued copy can use the destination after its event.
                let status = unsafe { (api.cu_mem_free_host)(pointer.cast()) };
                api.check(status, "cuMemFreeHost(readback)")?;
            }
        }
        Ok(bytes)
    }

    fn launch(
        &mut self,
        module: HandleId,
        entry: &str,
        args: &[DriverArg<'_>],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> CudaResult<()> {
        let api = self.current()?;
        let record = self.modules.get(&module).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::InvalidHandle,
                format!("handle {} is not a live module", module.0),
            )
        })?;
        let function = record.functions.get(entry).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::Rejected,
                format!("entry `{entry}` was not declared when the module was compiled"),
            )
        })?;
        if grid.contains(&0) || block.contains(&0) {
            return Err(CudaError::new(
                CudaErrorClass::Rejected,
                "grid and block dimensions must be non-zero",
            ));
        }
        validate_launch_args(entry, &function.signature, args, |handle| {
            self.buffer(handle).map(|buffer| buffer.len).ok()
        })?;
        let function_handle = function.function;

        // `kernelParams` is an array of pointers to each parameter's value.
        // The device pointers are built first so the array can borrow them.
        // The scratch vectors are reused across launches; each is cleared and
        // refilled here, and their backing storage is put back afterwards.
        let mut device_pointers = std::mem::take(&mut self.launch_device_pointers);
        device_pointers.clear();
        let mut buffer_ids = std::mem::take(&mut self.launch_buffer_ids);
        buffer_ids.clear();
        let mut upload_events = std::mem::take(&mut self.launch_upload_events);
        upload_events.clear();
        for arg in args {
            if let DriverArg::Buffer(binding) = arg {
                // Validation above established that every buffer exists.
                if let Some(buffer) = self.buffers.get(&binding.handle) {
                    device_pointers.push(buffer.pointer + binding.offset);
                    if !buffer_ids.contains(&binding.handle) {
                        buffer_ids.push(binding.handle);
                        if let Some(event) = self.batch.live_event(buffer.compute_wait_for_upload())
                        {
                            upload_events.push(event);
                        }
                    }
                }
            }
        }
        // `validate_launch_args` checked every offset; this checks the addresses.
        // `cuMemAlloc` returns 256-byte-aligned bases, so a failure here means the
        // driver broke that contract, and it is refused before launch for the same
        // reason (a misaligned access is an asynchronous fault).
        if let Some(pointer) = device_pointers
            .iter()
            .find(|pointer| **pointer % BUFFER_BINDING_ALIGNMENT_BYTES != 0)
            .copied()
        {
            self.launch_device_pointers = device_pointers;
            self.launch_buffer_ids = buffer_ids;
            self.launch_upload_events = upload_events;
            return Err(CudaError::new(
                CudaErrorClass::Rejected,
                format!(
                    "entry `{entry}`: device pointer {pointer:#x} is not a multiple of \
                     {BUFFER_BINDING_ALIGNMENT_BYTES} bytes"
                ),
            ));
        }
        let mut params = std::mem::take(&mut self.launch_params);
        params.clear();
        let mut next_pointer = device_pointers.iter();
        params.extend(args.iter().map(|arg| {
            match arg {
                DriverArg::Buffer(_) => next_pointer
                    .next()
                    .map_or(KernelParam(std::ptr::null_mut()), |pointer| {
                        KernelParam(std::ptr::from_ref(pointer).cast_mut().cast())
                    }),
                DriverArg::Bytes(bytes) => KernelParam(bytes.as_ptr().cast_mut().cast()),
            }
        }));

        for &event in &upload_events {
            if let Err(error) = Self::wait_on_stream(&api, std::ptr::null_mut(), event) {
                self.launch_upload_events = upload_events;
                self.put_launch_scratch(device_pointers, params, buffer_ids);
                return Err(error);
            }
        }
        self.launch_upload_events = upload_events;

        let start_event = self.gpu_timing.then(|| self.timing_event(&api)).flatten();

        // SAFETY: the function belongs to a live module; the argument list
        // was validated against its signature, so the driver reads exactly
        // each parameter's width from a live pointer; `params`,
        // `device_pointers`, and the inline byte slices outlive the call.
        let status = unsafe {
            (api.cu_launch_kernel)(
                function_handle.0,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr().cast::<*mut c_void>(),
                std::ptr::null_mut(),
            )
        };
        if self.gpu_timing {
            self.note_timer_result(start_event.is_some());
        }
        if status != CUDA_SUCCESS {
            if let Some(start) = start_event {
                Self::destroy_event(&api, start);
            }
            self.put_launch_scratch(device_pointers, params, buffer_ids);
            return Err(api.error(status, &format!("cuLaunchKernel({entry})")));
        }
        let events = if let Some(start) = start_event {
            let end = self.timing_event(&api);
            self.note_timer_result(end.is_some());
            (Some(start), end)
        } else {
            (None, None)
        };
        self.batch.record_launch(events);
        self.counters.launches += 1;
        for id in &buffer_ids {
            match self.buffer_mut(*id) {
                Ok(buffer) => buffer.last_upload = None,
                Err(error) => {
                    self.put_launch_scratch(device_pointers, params, buffer_ids);
                    return Err(error);
                }
            }
        }
        if let Err(error) = self.record_buffer_use(&api, &buffer_ids) {
            self.put_launch_scratch(device_pointers, params, buffer_ids);
            return Err(error);
        }
        self.put_launch_scratch(device_pointers, params, buffer_ids);
        Ok(())
    }

    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        self.bound.as_ref().map(|bound| PeerEndpoint {
            device: bound.ordinal,
            context: bound.context.0 as usize as u64,
        })
    }

    fn link_to_peer(&mut self, peer: PeerEndpoint) -> CudaResult<PeerLinkClass> {
        let api = self.current()?;
        let Some(bound) = self.bound.as_ref() else {
            return Err(CudaError::new(
                CudaErrorClass::Driver,
                "no CUDA device is bound",
            ));
        };
        if !self.peer_links {
            return Ok(PeerLinkClass::HostStaged);
        }
        if peer.context == bound.context.0 as usize as u64 {
            return Ok(PeerLinkClass::SameDevice);
        }
        let peer_index = i32::try_from(peer.device)
            .map_err(|_| CudaError::new(CudaErrorClass::Rejected, "CUDA ordinal exceeds i32"))?;
        let mut peer_device: CuDevice = 0;
        // SAFETY: valid out-pointer.
        let status = unsafe { (api.cu_device_get)(&raw mut peer_device, peer_index) };
        api.check(status, &format!("cuDeviceGet({})", peer.device))?;
        let mut can_access = 0_i32;
        // SAFETY: valid out-pointer and two device handles this process holds.
        let status = unsafe {
            (api.cu_device_can_access_peer)(&raw mut can_access, bound.device, peer_device)
        };
        api.check(status, "cuDeviceCanAccessPeer")?;
        if can_access == 0 {
            return Ok(PeerLinkClass::HostStaged);
        }
        // SAFETY: the peer context is the other driver's retained primary
        // context, alive for as long as that driver is; this driver's own
        // context is current.
        let status = unsafe { (api.cu_ctx_enable_peer_access)(peer.context as *mut c_void, 0) };
        match status {
            CUDA_SUCCESS | CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
                if self.probe_peer_copy(&api, peer.context as *mut c_void)? {
                    Ok(PeerLinkClass::Peer)
                } else {
                    Ok(PeerLinkClass::HostStaged)
                }
            }
            CUDA_ERROR_PEER_ACCESS_UNSUPPORTED => Ok(PeerLinkClass::HostStaged),
            _ => Err(api.error(status, "cuCtxEnablePeerAccess")),
        }
    }

    fn peer_source(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<PeerSource> {
        let endpoint = self
            .peer_endpoint()
            .ok_or_else(|| CudaError::new(CudaErrorClass::Driver, "no CUDA device is bound"))?;
        let buffer = self.buffer(id)?;
        validate_range("peer source", offset, len, buffer.len)?;
        Ok(PeerSource {
            endpoint,
            address: buffer.pointer + offset,
            len,
        })
    }

    fn record_event(&mut self) -> CudaResult<StreamEvent> {
        let api = self.current()?;
        // A published peer event must cover uploads queued independently on
        // the transfer stream, even when no kernel consumed those buffers.
        let upload_events = self
            .buffers
            .values()
            .filter_map(|buffer| self.batch.live_event(buffer.compute_wait_for_upload()))
            .collect::<Vec<_>>();
        Self::wait_events(upload_events, |event| {
            Self::wait_on_stream(&api, std::ptr::null_mut(), event)
        })?;
        let event = if let Some(event) = self.free_events.pop() {
            event
        } else {
            let mut event: CuEvent = std::ptr::null_mut();
            // SAFETY: valid out-pointer; the event only orders streams.
            let status = unsafe { (api.cu_event_create)(&raw mut event, CU_EVENT_DISABLE_TIMING) };
            api.check(status, "cuEventCreate")?;
            Opaque(event)
        };
        // SAFETY: the event belongs to this driver's context, which is
        // current; NULL is the default stream every launch uses.
        let status = unsafe { (api.cu_event_record)(event.0, std::ptr::null_mut()) };
        if let Err(error) = api.check(status, "cuEventRecord") {
            if self.free_events.len() < MAX_FREE_EVENTS {
                self.free_events.push(event);
            } else {
                Self::destroy_event(&api, event);
            }
            return Err(error);
        }
        let key = event.0 as usize as u64;
        self.order_events.insert(key, event);
        Ok(StreamEvent(key))
    }

    fn wait_event(&mut self, event: StreamEvent) -> CudaResult<()> {
        let api = self.current()?;
        // SAFETY: the event was recorded by a driver in this process and is
        // not destroyed before the drivers drop; waiting on another context's
        // event is what `cuStreamWaitEvent` is for.
        let status =
            unsafe { (api.cu_stream_wait_event)(std::ptr::null_mut(), event.0 as CuEvent, 0) };
        api.check(status, "cuStreamWaitEvent")?;
        let transfer_stream = self.transfer_stream()?.0;
        if !transfer_stream.is_null() {
            // SAFETY: `transfer_stream` is `CU_STREAM_NON_BLOCKING` and does not
            // implicitly synchronize with the default compute stream. Ordering it
            // here ensures a subsequent `write_async` cannot overwrite a source
            // buffer while a peer consumer's `cuMemcpyPeerAsync` is still in flight.
            let status =
                unsafe { (api.cu_stream_wait_event)(transfer_stream, event.0 as CuEvent, 0) };
            api.check(status, "cuStreamWaitEvent")?;
        }
        self.batch.mark_async_op();
        Ok(())
    }

    fn release_event(&mut self, event: StreamEvent) {
        let Some(known) = self.order_events.remove(&event.0) else {
            return;
        };
        if self.free_events.len() < MAX_FREE_EVENTS {
            self.free_events.push(known);
        } else if let Ok(api) = self.current() {
            Self::destroy_event(&api, known);
        } else {
            // Keep the event so `Drop` still destroys it during teardown.
            self.free_events.push(known);
        }
    }

    fn copy_from_peer(
        &mut self,
        id: HandleId,
        offset: u64,
        source: &PeerSource,
        after: Option<StreamEvent>,
    ) -> CudaResult<()> {
        let api = self.current()?;
        let (pointer, len, last_upload) = {
            let buffer = self.buffer(id)?;
            (
                buffer.pointer,
                buffer.len,
                self.batch.live_event(buffer.compute_wait_for_upload()),
            )
        };
        validate_range("peer copy", offset, source.len, len)?;
        let size = usize::try_from(source.len).map_err(|_| {
            CudaError::new(
                CudaErrorClass::Rejected,
                "peer copy length exceeds the address space",
            )
        })?;
        let Some(bound) = self.bound.as_ref() else {
            return Err(CudaError::new(
                CudaErrorClass::Driver,
                "no CUDA device is bound",
            ));
        };
        let own_context = bound.context.0;
        // The destination might still have an upload queued on the transfer
        // stream. The compute stream must wait before the peer copy can replace
        // its bytes.
        Self::wait_events(last_upload, |event| {
            Self::wait_on_stream(&api, std::ptr::null_mut(), event)
        })?;
        // The dependency starts when this stream reaches the copy, before it
        // waits for the producer.
        let start = (self.gpu_timing
            && self.batch.dependency_event_count() < MAX_DEPENDENCY_EVENTS)
            .then(|| self.timing_event(&api))
            .flatten();
        let enqueued = (|| {
            if let Some(event) = after {
                // SAFETY: as in `wait_event`.
                let status = unsafe {
                    (api.cu_stream_wait_event)(std::ptr::null_mut(), event.0 as CuEvent, 0)
                };
                api.check(status, "cuStreamWaitEvent")?;
            }
            let (status, call) = if source.endpoint.context == own_context as usize as u64 {
                // SAFETY: both ranges are inside live allocations of this
                // context (the source was named by `peer_source` on a driver
                // sharing it), and NULL is the default stream.
                let status = unsafe {
                    (api.cu_memcpy_dtod_async)(
                        pointer + offset,
                        source.address,
                        size,
                        std::ptr::null_mut(),
                    )
                };
                (status, "cuMemcpyDtoDAsync")
            } else {
                // SAFETY: the destination range is inside this driver's
                // allocation, checked above; the source range was named by a
                // driver whose context is `source.endpoint.context`, alive
                // while that driver is.
                let status = unsafe {
                    (api.cu_memcpy_peer_async)(
                        pointer + offset,
                        own_context,
                        source.address,
                        source.endpoint.context as *mut c_void,
                        size,
                        std::ptr::null_mut(),
                    )
                };
                (status, "cuMemcpyPeerAsync")
            };
            api.check(status, call)
        })();
        if let Err(error) = enqueued {
            if let Some(start) = start {
                Self::destroy_event(&api, start);
            }
            return Err(error);
        }
        if let Some(start) = start {
            match self.timing_event(&api) {
                Some(end) => self.batch.push_dependency_event(start, end),
                None => Self::destroy_event(&api, start),
            }
        }
        self.counters.peer.copies += 1;
        self.counters.peer.bytes = self.counters.peer.bytes.saturating_add(source.len);
        self.batch.mark_async_op();
        self.buffer_mut(id)?.last_upload = None;
        if let Ok(event) = self.ordering_event(&api, std::ptr::null_mut()) {
            let seq = self.batch.reserve_seq();
            self.batch.push_transfer_event(event, StreamTag::Other, seq);
            self.buffer_mut(id)?.last_compute = Some(Marker {
                event,
                seq,
                stream: StreamTag::Other,
            });
        } else {
            // The accepted copy has no event for future downloads/uploads;
            // retire it synchronously before proceeding.
            let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.cu_ctx_synchronize)()
            });
            api.check(status, "cuCtxSynchronize")?;
            self.retire(&api);
        }
        Ok(())
    }

    fn read(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<Vec<u8>> {
        let api = self.current()?;
        let (pointer, buffer_len, last_compute) = {
            let buffer = self.buffer(id)?;
            (
                buffer.pointer,
                buffer.len,
                self.batch.live_event(buffer.transfer_wait_for_compute()),
            )
        };
        validate_range("read", offset, len, buffer_len)?;
        let size = usize::try_from(len).map_err(|_| {
            CudaError::new(
                CudaErrorClass::Rejected,
                "read length exceeds the address space",
            )
        })?;
        if size == 0 {
            // SAFETY: retire even an empty read as a synchronization point.
            let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.cu_ctx_synchronize)()
            });
            api.check(status, "cuCtxSynchronize")?;
            self.retire(&api);
            return Ok(Vec::new());
        }
        let transfer_stream = self.transfer_stream()?.0;
        // The copy stream waits only for the latest producer of this buffer;
        // unrelated compute remains eligible to overlap the download.
        Self::wait_events(last_compute, |event| {
            Self::wait_on_stream(&api, transfer_stream, event)
        })?;
        let seq = self.batch.reserve_seq();
        let slot = self.staging_slot(&api, size, seq)?;
        // SAFETY: pinned staging is writable and remains alive through stream
        // synchronization; the device range and length were validated.
        let status = unsafe {
            (api.cu_memcpy_dtoh_async)(slot.cast(), pointer + offset, size, transfer_stream)
        };
        api.check(status, "cuMemcpyDtoHAsync")?;
        self.batch.mark_async_op();
        // Preserve the established blocking-read contract and retire compute
        // timing/dependencies only after every accepted kernel has completed.
        // The context-wide sync below covers the transfer stream too, so the
        // download needs no stream wait of its own.
        // SAFETY: waits for the current context's remaining work.
        let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
            (api.cu_ctx_synchronize)()
        });
        api.check(status, "cuCtxSynchronize")?;
        // SAFETY: the context sync completed every stream, so the pinned slot
        // holds the requested bytes. Build the output before `retire`, which
        // hands the staging blocks back to the next transfer.
        let output = unsafe { std::slice::from_raw_parts(slot, size).to_vec() };
        self.retire(&api);
        Ok(output)
    }

    fn sync(&mut self) -> CudaResult<()> {
        if !self.batch.needs_sync() {
            return Ok(());
        }
        let api = self.current()?;
        // SAFETY: no arguments; waits for the current context's work.
        let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
            (api.cu_ctx_synchronize)()
        });
        api.check(status, "cuCtxSynchronize")?;
        self.retire(&api);
        Ok(())
    }

    fn release(&mut self, id: HandleId) -> CudaResult<()> {
        let api = self.current()?;
        if !self.buffers.contains_key(&id) && !self.modules.contains_key(&id) {
            return Err(CudaError::new(
                CudaErrorClass::InvalidHandle,
                format!("handle {} is unknown or already released", id.0),
            ));
        }
        // A buffer can be referenced by either stream. Retire both before
        // freeing its device allocation or the pinned memory used by copies.
        // SAFETY: waits for all work in the current context.
        let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
            (api.cu_ctx_synchronize)()
        });
        api.check(status, "cuCtxSynchronize")?;
        self.retire(&api);
        if let Some(buffer) = self.buffers.remove(&id) {
            // SAFETY: the pointer was allocated by this driver and is
            // forgotten here. Freeing waits for queued work that uses it.
            let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.cu_mem_free)(buffer.pointer)
            });
            api.check(status, "cuMemFree")?;
            self.counters.buffer_releases += 1;
            return Ok(());
        }
        if let Some(record) = self.modules.remove(&id) {
            // SAFETY: the module was loaded by this driver and is forgotten
            // here; unloading waits for queued work that uses it.
            let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.cu_module_unload)(record.module.0)
            });
            api.check(status, "cuModuleUnload")?;
            self.counters.module_releases += 1;
            return Ok(());
        }
        Err(CudaError::new(
            CudaErrorClass::InvalidHandle,
            format!("handle {} is unknown or already released", id.0),
        ))
    }

    fn clear(&mut self, id: HandleId) -> CudaResult<()> {
        let len = self.buffer(id)?.len;
        self.clear_range(id, 0, len)
    }

    fn clear_range(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<()> {
        let api = self.current()?;
        let (pointer, buffer_len, last_upload) = {
            let buffer = self.buffer(id)?;
            (
                buffer.pointer,
                buffer.len,
                self.batch.live_event(buffer.compute_wait_for_upload()),
            )
        };
        let base = pointer
            .checked_add(offset)
            .filter(|_| offset.checked_add(len).is_some_and(|end| end <= buffer_len))
            .ok_or_else(|| {
                CudaError::new(
                    CudaErrorClass::Rejected,
                    "clear range is outside the buffer",
                )
            })?;
        if len == 0 {
            return Ok(());
        }
        let size = usize::try_from(len).map_err(|_| {
            CudaError::new(
                CudaErrorClass::Rejected,
                "buffer length exceeds the address space",
            )
        })?;
        // The compute stream must not clear bytes before an earlier upload on
        // the transfer stream has finished writing them.
        Self::wait_events(last_upload, |event| {
            Self::wait_on_stream(&api, std::ptr::null_mut(), event)
        })?;
        // SAFETY: `base .. base + size` is a live allocation range; the fill is
        // enqueued after uploads and launches already queued on the compute
        // stream and before any later launch.
        let status = unsafe { (api.cu_memset_d8_async)(base, 0, size, std::ptr::null_mut()) };
        api.check(status, "cuMemsetD8Async")?;
        if let Ok(event) = self.ordering_event(&api, std::ptr::null_mut()) {
            let seq = self.batch.reserve_seq();
            self.batch.push_transfer_event(event, StreamTag::Other, seq);
            self.buffer_mut(id)?.record_compute(Marker {
                event,
                seq,
                stream: StreamTag::Other,
            });
        } else {
            // Without a completion event, finish the accepted clear
            // before allowing another stream to access the buffer.
            // SAFETY: waits for all work in the current context.
            let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.cu_ctx_synchronize)()
            });
            api.check(status, "cuCtxSynchronize")?;
            self.retire(&api);
        }
        Ok(())
    }

    fn counters(&self) -> DriverCounters {
        self.counters.clone()
    }

    fn last_step_gpu_times(&self) -> Vec<(u64, u64)> {
        self.last_step
            .as_ref()
            .map(|step| {
                step.launches
                    .iter()
                    .map(|timing| timing.map_or((0, 0), |timing| (timing.start_us, timing.gpu_us)))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn last_step_gpu_timing(&self) -> Option<GpuStepTiming> {
        self.last_step.clone()
    }

    fn gpu_timer_available(&self) -> Option<bool> {
        self.gpu_timer_available
    }
}

impl Drop for SystemCudaDriver {
    /// Best-effort teardown in dependency order: buffers, modules, then the
    /// context. Errors are ignored; the process is usually exiting, and a
    /// poisoned context frees everything when its last reference drops.
    fn drop(&mut self) {
        let (Some(loaded), Some(bound)) = (&self.loaded, &self.bound) else {
            return;
        };
        let api = loaded.api;
        // The context is retained until the release below.
        make_current(&api, bound.context.0, bound.retain_id);
        // SAFETY: drain compute and transfer work before releasing device or
        // pinned-host allocations; teardown remains best-effort.
        unsafe { (api.cu_ctx_synchronize)() };
        for (_, buffer) in std::mem::take(&mut self.buffers) {
            // SAFETY: allocated by this driver, forgotten here.
            unsafe { (api.cu_mem_free)(buffer.pointer) };
        }
        for (_, record) in std::mem::take(&mut self.modules) {
            // SAFETY: loaded by this driver, forgotten here.
            unsafe { (api.cu_module_unload)(record.module.0) };
        }
        for (_, record) in std::mem::take(&mut self.readbacks) {
            // Context synchronization above guarantees CUDA no longer writes
            // these destinations, even if their callers dropped the token.
            if record.len != 0 {
                unsafe { (api.cu_mem_free_host)(record.pointer.cast()) };
            }
        }
        for blocks in std::mem::take(&mut self.readback_pool).into_values() {
            for block in blocks {
                // SAFETY: pooled destinations have no pending transfers.
                unsafe { (api.cu_mem_free_host)(block.0) };
            }
        }
        for orphan in std::mem::take(&mut self.orphaned_readbacks) {
            // SAFETY: context synchronization above drained a copy whose event
            // could not be recorded, making the retained destination reusable.
            unsafe { (api.cu_mem_free_host)(orphan.0) };
        }
        for block in std::mem::take(&mut self.staging) {
            // SAFETY: allocated by `cuMemHostAlloc` in this driver, forgotten
            // here; freeing pinned host memory waits for queued copies.
            unsafe { (api.cu_mem_free_host)(block.pointer.cast()) };
        }
        if let Some(event) = self.stream_idle.close().0 {
            Self::destroy_event(&api, event);
        }
        let retired = self.batch.retire();
        for (start, end) in retired.step_events {
            if let Some(start) = start {
                Self::destroy_event(&api, start);
            }
            if let Some(end) = end {
                Self::destroy_event(&api, end);
            }
        }
        for (start, end) in retired.dependency_events {
            Self::destroy_event(&api, start);
            Self::destroy_event(&api, end);
        }
        for event in retired.transfer_events {
            Self::destroy_event(&api, event);
        }
        for event in std::mem::take(&mut self.timing_pool) {
            Self::destroy_event(&api, event);
        }
        for event in std::mem::take(&mut self.ordering_pool) {
            Self::destroy_event(&api, event);
        }
        for event in std::mem::take(&mut self.order_events).into_values() {
            Self::destroy_event(&api, event);
        }
        for event in std::mem::take(&mut self.free_events) {
            Self::destroy_event(&api, event);
        }
        // SAFETY: the stream was created in this context and is idle after the
        // synchronization above.
        unsafe { (api.cu_stream_destroy)(bound.transfer_stream.0) };
        // SAFETY: balances the retain taken in `bind`.
        unsafe { (api.cu_primary_ctx_release)(bound.device) };
        forget_current();
    }
}

#[cfg(test)]
#[path = "system_test.rs"]
mod tests;

#[cfg(test)]
#[path = "system_submission_test.rs"]
mod submission_tests;

#[cfg(test)]
#[path = "transfer_overlap_test.rs"]
mod transfer_overlap_tests;
