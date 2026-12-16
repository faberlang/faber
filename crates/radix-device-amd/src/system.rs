//! The real HIP runtime binding.
//!
//! `libamdhip64` is dynamically loaded through `radix_device_core::dylib` and every symbol is
//! resolved once into a table of raw function pointers, so the crate needs no
//! `ROCm` install at build time and a machine without one fails closed at
//! discovery. All `unsafe` in the crate is in this module and its test
//! support.
//!
//! The binding uses the HIP module API (`hipModuleLoadData`,
//! `hipModuleGetFunction`, `hipModuleLaunchKernel`) because the runtime loads
//! compiled code objects, never source. What it does, and where it differs
//! from the CUDA driver binding:
//!
//! - **Entries are resolved once, at module load.** `hipModuleGetFunction`
//!   runs for each declared entry when the module is compiled; a launch is a
//!   map lookup and one `hipModuleLaunchKernel`.
//! - **Parameter sizes come from the code object, not the runtime.** HIP has
//!   no `cuFuncGetParamInfo`, so the signature is read from the code object's
//!   metadata ([`crate::codeobject`]) before it is loaded, and a code object
//!   built for another `gfx` processor than the device is refused up front.
//! - **A launch never waits.** Kernels are enqueued on the driver's stream and
//!   the host waits only at a read, a sync, or a free, so a step of N launches
//!   costs one wait.
//! - **One stream.** Everything rides one non-blocking stream; the CUDA
//!   binding's second transfer stream with pinned staging (copy/compute
//!   overlap) is not built here. Stream order replaces the per-buffer event
//!   bookkeeping it needs, and a stream-ordered upload copies its bytes into
//!   driver-owned storage that lives until the next retirement, so a caller's
//!   slice is never read after the call returns.
//! - **Parameters are checked against the kernel's real signature.** The
//!   runtime reads exactly `size` bytes from each `kernelParams` pointer; an
//!   unchecked launch is a host over-read.
//! - **Faults are classified.** An asynchronous kernel fault (illegal
//!   address, assert, launch failure) leaves the context unusable
//!   ([`AmdErrorClass::ContextLost`]); a bad launch configuration does not
//!   ([`AmdErrorClass::Rejected`]).
//! - **No context handle.** The HIP runtime API has one primary context per
//!   device and makes it current per thread through `hipSetDevice`, which every
//!   call re-asserts. A peer endpoint's `context` is therefore a token derived
//!   from the ordinal: two drivers on one device share it, as primary contexts
//!   do.

use radix_device_core::runtime::{
    BUFFER_BINDING_ALIGNMENT_BYTES, PeerEndpoint, PeerLinkClass, PeerSource, StreamEvent,
};
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use crate::codeobject;
use crate::driver::{
    AmdDeviceInfo, AmdDriver, AmdError, AmdErrorClass, AmdResult, AmdTransferId, DriverArg,
    DriverCounters, EntrySignature, GpuLaunchTiming, GpuStepTiming, HandleId, LoadedModule,
    gfx_target, validate_launch_args, validate_range,
};

/// `hipError_t`. The values mirror the CUDA driver's where HIP kept the
/// spelling; each constant cites the `hip_runtime_api.h` enumerator.
///
/// Verified against the public headers (2026-11-11): every constant below equals the
/// `hipError_t` enumerator of the same name in `include/hip/hip_runtime_api.h` of
/// `ROCm/HIP` at tags `rocm-6.4.0` and `rocm-7.0.0` (compiled and printed, not read by
/// eye; 79 enumerators, none of the values below changed between the two tags).
type HipResult = i32;
type HipDevice = i32;
type HipEvent = *mut c_void;
type HipStream = *mut c_void;

const HIP_SUCCESS: HipResult = 0;
const HIP_ERROR_INVALID_VALUE: HipResult = 1;
/// `hipErrorOutOfMemory` (`hipErrorMemoryAllocation`).
const HIP_ERROR_OUT_OF_MEMORY: HipResult = 2;
/// `hipErrorNotInitialized` (`hipErrorInitializationError`).
const HIP_ERROR_NOT_INITIALIZED: HipResult = 3;
const HIP_ERROR_DEINITIALIZED: HipResult = 4;
const HIP_ERROR_INVALID_CONFIGURATION: HipResult = 9;
const HIP_ERROR_INSUFFICIENT_DRIVER: HipResult = 35;
/// `hipErrorPriorLaunchFailure`.
const HIP_ERROR_PRIOR_LAUNCH_FAILURE: HipResult = 53;
const HIP_ERROR_INVALID_DEVICE_FUNCTION: HipResult = 98;
const HIP_ERROR_NO_DEVICE: HipResult = 100;
const HIP_ERROR_INVALID_DEVICE: HipResult = 101;
const HIP_ERROR_INVALID_IMAGE: HipResult = 200;
const HIP_ERROR_INVALID_CONTEXT: HipResult = 201;
const HIP_ERROR_NO_BINARY_FOR_GPU: HipResult = 209;
const HIP_ERROR_PEER_ACCESS_UNSUPPORTED: HipResult = 217;
const HIP_ERROR_INVALID_KERNEL_FILE: HipResult = 218;
const HIP_ERROR_INVALID_SOURCE: HipResult = 300;
const HIP_ERROR_OPERATING_SYSTEM: HipResult = 304;
const HIP_ERROR_NOT_FOUND: HipResult = 500;
const HIP_ERROR_ILLEGAL_ADDRESS: HipResult = 700;
const HIP_ERROR_LAUNCH_OUT_OF_RESOURCES: HipResult = 701;
const HIP_ERROR_LAUNCH_TIMEOUT: HipResult = 702;
const HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED: HipResult = 704;
const HIP_ERROR_CONTEXT_IS_DESTROYED: HipResult = 709;
const HIP_ERROR_ASSERT: HipResult = 710;
const HIP_ERROR_LAUNCH_FAILURE: HipResult = 719;
const HIP_ERROR_NOT_SUPPORTED: HipResult = 801;
const HIP_ERROR_UNKNOWN: HipResult = 999;

/// `hipEventDisableTiming`: an event used only to order work.
const HIP_EVENT_DISABLE_TIMING: u32 = 2;
/// `hipStreamNonBlocking`: do not implicitly synchronize against the legacy
/// default stream.
const HIP_STREAM_NON_BLOCKING: u32 = 1;

/// Upper bound on a `hipDeviceProp_t`, in bytes. The real structure is under
/// 1.5 KiB; the probe buffer is oversized so a runtime whose structure grew
/// cannot write past it.
const PROPERTIES_BYTES: usize = 8192;

/// Verified against `include/hip/hip_runtime_api.h` of `ROCm/HIP` at tags `rocm-6.4.0` and
/// `rocm-7.0.0` (2026-11-11): the structure was compiled with `clang` and `offsetof` printed.
/// Both tags give `sizeof == 1472` and the offsets below exactly (`pciBusID` 584, `gcnArchName`
/// 1160, not used by offset); the 8192-byte probe buffer holds it with room. Also confirmed in
/// `ROCm/clr` `rocm-6.4.0`: `hipModuleLaunchKernel` reads `kernelParams[i]` as a pointer to the
/// i-th explicit argument, `desc.size_` bytes wide, for `i < signature.numParameters()`
/// (`hipamd/src/hip_module.cpp`), and the hidden arguments (`HiddenBlockCountX` and the other
/// implicit kernel arguments) are filled by the runtime itself
/// (`rocclr/device/rocm/rocvirtual.cpp`), so the explicit-argument sizes read from the code
/// object are the whole `kernelParams` contract.
///
/// Offsets into `hipDeviceProp_tR0600`, the `ROCm` 6+ layout (`name[256]`,
/// `hipUUID uuid`, `char luid[8]`, `unsigned luidDeviceNodeMask`, then
/// `size_t totalGlobalMem` aligned to 8, ...). The structure is bound by
/// offset rather than as a Rust `repr(C)` mirror because only these fields
/// matter and the tail of the structure has grown in every release; the
/// probe validates what it read (see [`parse_properties`]) and marks the
/// device degraded when the layout does not fit, rather than describing it
/// with wrong numbers.
mod props {
    pub const NAME: usize = 0;
    pub const NAME_BYTES: usize = 256;
    pub const TOTAL_GLOBAL_MEM: usize = 288;
    pub const SHARED_MEM_PER_BLOCK: usize = 296;
    pub const WARP_SIZE: usize = 308;
    pub const MAX_THREADS_PER_BLOCK: usize = 320;
    pub const MAJOR: usize = 360;
    pub const MULTI_PROCESSOR_COUNT: usize = 388;
    pub const INTEGRATED: usize = 396;
}

/// `libamdhip64` names tried in order. The dynamic loader resolves the bare
/// names through its own search path; the absolute paths cover installs whose
/// loader cache does not list the `ROCm` directory.
const LIBHIP_CANDIDATES: &[&str] = &[
    "libamdhip64.so",
    "libamdhip64.so.7",
    "libamdhip64.so.6",
    "/opt/rocm/lib/libamdhip64.so",
    "/opt/rocm/lib/libamdhip64.so.7",
    "/opt/rocm/lib/libamdhip64.so.6",
    "amdhip64.dll",
    "amdhip64_6.dll",
];

/// Maximum peer copies bracketed by timestamp events between two blocking
/// calls before their dependency latency is no longer timed.
const MAX_DEPENDENCY_EVENTS: usize = 2048;

/// A device address as the pointer HIP takes.
///
/// HIP exists only for 64-bit hosts, where every device address fits a
/// `usize`; the buffer table keeps addresses as `u64` so the peer protocol,
/// which carries them between drivers, has a fixed width.
fn device_ptr(address: u64) -> *mut c_void {
    usize::try_from(address).map_or(std::ptr::null_mut(), std::ptr::with_exposed_provenance_mut)
}

/// The event a [`StreamEvent`] token names: tokens are the event's address.
fn event_from_token(token: u64) -> HipEvent {
    usize::try_from(token).map_or(std::ptr::null_mut(), std::ptr::with_exposed_provenance_mut)
}

/// Event elapsed time in milliseconds (`hipEventElapsedTime`'s unit) as
/// nanoseconds. Every value the conversion cannot carry — a failed reading
/// (negative), NaN or infinity, a span past `u64` nanoseconds — gives `None`
/// rather than a cast's saturation; the sub-nanosecond remainder of a
/// measured duration is dropped, which is all the precision there is.
fn event_ms_to_ns(elapsed_ms: f32) -> Option<u64> {
    Duration::try_from_secs_f32(elapsed_ms / 1_000.0)
        .ok()
        .and_then(|elapsed| u64::try_from(elapsed.as_nanos()).ok())
}

/// Opaque runtime-owned token (`hipModule_t`, `hipFunction_t`, `hipStream_t`,
/// `hipEvent_t`).
///
/// Never dereferenced here, only handed back to the runtime. The HIP runtime
/// is thread-safe; the device is made current on the calling thread by every
/// call.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Opaque(*mut c_void);

// SAFETY: see the type docs; the pointer is an opaque token, not shared memory.
unsafe impl Send for Opaque {}

/// The HIP runtime symbols this binding calls, resolved once.
#[derive(Clone, Copy)]
#[allow(
    clippy::struct_field_names,
    reason = "each field is the function pointer for the correspondingly named HIP symbol"
)]
pub(crate) struct Api {
    hip_init: unsafe extern "C" fn(u32) -> HipResult,
    hip_runtime_get_version: unsafe extern "C" fn(*mut i32) -> HipResult,
    hip_get_device_count: unsafe extern "C" fn(*mut i32) -> HipResult,
    hip_set_device: unsafe extern "C" fn(HipDevice) -> HipResult,
    /// `hipGetDevicePropertiesR0600` when the runtime exports it, else the
    /// unversioned symbol; both are called with an oversized buffer.
    hip_get_device_properties: unsafe extern "C" fn(*mut c_void, HipDevice) -> HipResult,
    hip_device_get_pci_bus_id: unsafe extern "C" fn(*mut c_char, i32, HipDevice) -> HipResult,
    hip_device_get_uuid: Option<unsafe extern "C" fn(*mut [u8; 16], HipDevice) -> HipResult>,
    hip_device_synchronize: unsafe extern "C" fn() -> HipResult,
    hip_stream_create_with_flags: unsafe extern "C" fn(*mut HipStream, u32) -> HipResult,
    hip_stream_destroy: unsafe extern "C" fn(HipStream) -> HipResult,
    hip_stream_synchronize: unsafe extern "C" fn(HipStream) -> HipResult,
    hip_stream_wait_event: unsafe extern "C" fn(HipStream, HipEvent, u32) -> HipResult,
    hip_module_load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> HipResult,
    hip_module_unload: unsafe extern "C" fn(*mut c_void) -> HipResult,
    hip_module_get_function:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> HipResult,
    hip_module_launch_kernel: unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        HipStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HipResult,
    hip_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipResult,
    hip_free: unsafe extern "C" fn(*mut c_void) -> HipResult,
    hip_memcpy_htod: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> HipResult,
    hip_memcpy_htod_async:
        unsafe extern "C" fn(*mut c_void, *mut c_void, usize, HipStream) -> HipResult,
    hip_memcpy_dtoh_async:
        unsafe extern "C" fn(*mut c_void, *mut c_void, usize, HipStream) -> HipResult,
    hip_memcpy_dtod_async:
        unsafe extern "C" fn(*mut c_void, *mut c_void, usize, HipStream) -> HipResult,
    hip_memcpy_peer_async: unsafe extern "C" fn(
        *mut c_void,
        HipDevice,
        *mut c_void,
        HipDevice,
        usize,
        HipStream,
    ) -> HipResult,
    hip_memset_d8_async: unsafe extern "C" fn(*mut c_void, u8, usize, HipStream) -> HipResult,
    hip_device_can_access_peer: unsafe extern "C" fn(*mut i32, HipDevice, HipDevice) -> HipResult,
    hip_device_enable_peer_access: unsafe extern "C" fn(HipDevice, u32) -> HipResult,
    hip_event_create_with_flags: unsafe extern "C" fn(*mut HipEvent, u32) -> HipResult,
    hip_event_record: unsafe extern "C" fn(HipEvent, HipStream) -> HipResult,
    hip_event_synchronize: unsafe extern "C" fn(HipEvent) -> HipResult,
    hip_event_elapsed_time: unsafe extern "C" fn(*mut f32, HipEvent, HipEvent) -> HipResult,
    hip_event_destroy: unsafe extern "C" fn(HipEvent) -> HipResult,
    hip_get_error_name: Option<unsafe extern "C" fn(HipResult) -> *const c_char>,
    hip_get_error_string: Option<unsafe extern "C" fn(HipResult) -> *const c_char>,
}

/// Resolve a required symbol.
///
/// # Safety
///
/// `T` must be the exact function-pointer type of the named symbol.
unsafe fn required<T: Copy>(
    library: &radix_device_core::dylib::DynamicLibrary,
    name: &str,
) -> AmdResult<T> {
    // SAFETY: forwarded from the caller.
    unsafe { library.symbol::<T>(name) }.map_err(|error| {
        AmdError::new(
            AmdErrorClass::Unavailable,
            format!(
                "libamdhip64 does not export {}: {error}",
                name.trim_end_matches('\0')
            ),
        )
    })
}

/// Resolve a symbol that older runtimes lack.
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
    /// `library` must be a HIP runtime library: every symbol is transmuted to
    /// the runtime API's documented signature.
    unsafe fn resolve(library: &radix_device_core::dylib::DynamicLibrary) -> AmdResult<Self> {
        // SAFETY: the field types below are the documented HIP runtime
        // signatures of the named symbols (`hipDeviceptr_t` and `void*` are
        // both pointers; `hipError_t` is a C enum, an `int`).
        unsafe {
            let versioned: Option<unsafe extern "C" fn(*mut c_void, HipDevice) -> HipResult> =
                optional(library, "hipGetDevicePropertiesR0600\0");
            let properties = match versioned {
                Some(function) => function,
                None => required(library, "hipGetDeviceProperties\0")?,
            };
            Ok(Self {
                hip_init: required(library, "hipInit\0")?,
                hip_runtime_get_version: required(library, "hipRuntimeGetVersion\0")?,
                hip_get_device_count: required(library, "hipGetDeviceCount\0")?,
                hip_set_device: required(library, "hipSetDevice\0")?,
                hip_get_device_properties: properties,
                hip_device_get_pci_bus_id: required(library, "hipDeviceGetPCIBusId\0")?,
                hip_device_get_uuid: optional(library, "hipDeviceGetUuid\0"),
                hip_device_synchronize: required(library, "hipDeviceSynchronize\0")?,
                hip_stream_create_with_flags: required(library, "hipStreamCreateWithFlags\0")?,
                hip_stream_destroy: required(library, "hipStreamDestroy\0")?,
                hip_stream_synchronize: required(library, "hipStreamSynchronize\0")?,
                hip_stream_wait_event: required(library, "hipStreamWaitEvent\0")?,
                hip_module_load_data: required(library, "hipModuleLoadData\0")?,
                hip_module_unload: required(library, "hipModuleUnload\0")?,
                hip_module_get_function: required(library, "hipModuleGetFunction\0")?,
                hip_module_launch_kernel: required(library, "hipModuleLaunchKernel\0")?,
                hip_malloc: required(library, "hipMalloc\0")?,
                hip_free: required(library, "hipFree\0")?,
                hip_memcpy_htod: required(library, "hipMemcpyHtoD\0")?,
                hip_memcpy_htod_async: required(library, "hipMemcpyHtoDAsync\0")?,
                hip_memcpy_dtoh_async: required(library, "hipMemcpyDtoHAsync\0")?,
                hip_memcpy_dtod_async: required(library, "hipMemcpyDtoDAsync\0")?,
                hip_memcpy_peer_async: required(library, "hipMemcpyPeerAsync\0")?,
                hip_memset_d8_async: required(library, "hipMemsetD8Async\0")?,
                hip_device_can_access_peer: required(library, "hipDeviceCanAccessPeer\0")?,
                hip_device_enable_peer_access: required(library, "hipDeviceEnablePeerAccess\0")?,
                hip_event_create_with_flags: required(library, "hipEventCreateWithFlags\0")?,
                hip_event_record: required(library, "hipEventRecord\0")?,
                hip_event_synchronize: required(library, "hipEventSynchronize\0")?,
                hip_event_elapsed_time: required(library, "hipEventElapsedTime\0")?,
                hip_event_destroy: required(library, "hipEventDestroy\0")?,
                hip_get_error_name: optional(library, "hipGetErrorName\0"),
                hip_get_error_string: optional(library, "hipGetErrorString\0"),
            })
        }
    }

    /// The runtime's own name and description of a result, when it has one.
    fn describe(&self, result: HipResult) -> (String, Option<String>, Option<String>) {
        let text = |getter: Option<unsafe extern "C" fn(HipResult) -> *const c_char>| {
            let getter = getter?;
            // SAFETY: returns a pointer to a static NUL-terminated string, or
            // null on an unknown result.
            let pointer = unsafe { getter(result) };
            if pointer.is_null() {
                return None;
            }
            // SAFETY: non-null and NUL-terminated per the HIP API contract.
            Some(
                unsafe { CStr::from_ptr(pointer) }
                    .to_string_lossy()
                    .into_owned(),
            )
        };
        let name = text(self.hip_get_error_name);
        let detail = text(self.hip_get_error_string);
        let description = match (name.as_deref(), detail.as_deref()) {
            (Some(name), Some(detail)) => format!("{name} ({detail}), hipError_t {result}"),
            (Some(name), None) => format!("{name}, hipError_t {result}"),
            _ => format!("hipError_t {result}"),
        };
        (description, name, detail)
    }

    fn error(&self, result: HipResult, what: &str) -> AmdError {
        let (description, name, detail) = self.describe(result);
        let mut error = AmdError::new(
            classify_result(result),
            format!("{what} failed: {description}"),
        )
        .with_result(result)
        .with_arg("driver_call", what);
        if let Some(name) = name {
            error = error.with_arg("driver_error_name", name);
        }
        if let Some(detail) = detail {
            error = error.with_arg("driver_error_string", detail);
        }
        error
    }

    fn check(&self, result: HipResult, what: &str) -> AmdResult<()> {
        if result == HIP_SUCCESS {
            Ok(())
        } else {
            Err(self.error(result, what))
        }
    }
}

/// Map a raw `hipError_t` onto the class the runtime reasons about.
///
/// The load-bearing split is *context-poisoning* versus *rejected*: an
/// asynchronous kernel fault leaves the context unusable and loses every
/// buffer in it, while an invalid launch configuration or a refused code
/// object leaves the context exactly as it was. A result this table does not
/// list is a driver failure of unknown state, which is fatal.
#[must_use]
pub fn classify_result(result: i32) -> AmdErrorClass {
    match result {
        HIP_ERROR_OUT_OF_MEMORY => AmdErrorClass::OutOfMemory,
        HIP_ERROR_INVALID_VALUE
        | HIP_ERROR_INVALID_CONFIGURATION
        | HIP_ERROR_INVALID_DEVICE_FUNCTION
        | HIP_ERROR_INVALID_IMAGE
        | HIP_ERROR_NO_BINARY_FOR_GPU
        | HIP_ERROR_INVALID_KERNEL_FILE
        | HIP_ERROR_INVALID_SOURCE
        | HIP_ERROR_NOT_FOUND
        | HIP_ERROR_LAUNCH_OUT_OF_RESOURCES => AmdErrorClass::Rejected,
        HIP_ERROR_NOT_SUPPORTED => AmdErrorClass::Unsupported,
        HIP_ERROR_ILLEGAL_ADDRESS
        | HIP_ERROR_LAUNCH_TIMEOUT
        | HIP_ERROR_ASSERT
        | HIP_ERROR_LAUNCH_FAILURE
        | HIP_ERROR_PRIOR_LAUNCH_FAILURE
        | HIP_ERROR_CONTEXT_IS_DESTROYED
        | HIP_ERROR_UNKNOWN
        | HIP_ERROR_INVALID_CONTEXT
        | HIP_ERROR_DEINITIALIZED => AmdErrorClass::ContextLost,
        HIP_ERROR_NOT_INITIALIZED
        | HIP_ERROR_NO_DEVICE
        | HIP_ERROR_INVALID_DEVICE
        | HIP_ERROR_INSUFFICIENT_DRIVER
        | HIP_ERROR_OPERATING_SYSTEM => AmdErrorClass::Unavailable,
        _ => AmdErrorClass::Driver,
    }
}

/// Whether a HIP runtime library loads on this machine. It only loads the
/// library (no `hipInit`, no device query), so it is cheap enough to answer
/// before every run; discovery decides whether a device is usable.
#[must_use]
pub fn driver_library_present() -> bool {
    load_library(LIBHIP_CANDIDATES).is_ok()
}

fn load_library(candidates: &[&str]) -> AmdResult<radix_device_core::dylib::DynamicLibrary> {
    let mut failures = Vec::new();
    for candidate in candidates {
        // SAFETY: loading the HIP runtime runs its initializers, which is the
        // point; nothing here depends on their side effects.
        match unsafe { radix_device_core::dylib::DynamicLibrary::open(candidate) } {
            Ok(library) => return Ok(library),
            Err(error) => failures.push(format!("{candidate}: {error}")),
        }
    }
    Err(AmdError::new(
        AmdErrorClass::Unavailable,
        format!(
            "no HIP runtime library (libamdhip64) could be loaded; install ROCm \
             (tried {})",
            candidates.join(", ")
        ),
    )
    .with_arg("library", "libamdhip64")
    .with_arg("installation", "ROCm")
    .with_arg("load_failures", failures.join("; ")))
}

struct Loaded {
    api: Api,
    // The library must outlive every call made through the table. Production
    // tables retain their library; test tables use static functions.
    _library: Option<radix_device_core::dylib::DynamicLibrary>,
}

struct Bound {
    ordinal: u32,
    device: HipDevice,
    /// The `gcnArchName` probed at bind, for the code-object target check.
    gcn_arch: String,
    stream: Opaque,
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
    pointer: u64,
    len: u64,
}

/// An asynchronous readback: the owned destination and its completion event.
struct ReadbackRecord {
    bytes: Box<[u8]>,
    event: Option<Opaque>,
}

/// One event slot for every accepted launch. Missing event handles represent
/// a launch that could not be timed; they do not shift later launch timings.
type LaunchEvents = (Option<Opaque>, Option<Opaque>);

/// A HIP runtime binding for exactly one device.
///
/// Construct with [`SystemAmdDriver::new`], which touches nothing; the library
/// loads at the first `discover` or `bind`.
pub struct SystemAmdDriver {
    /// The library names `discover` and `bind` try, in order.
    candidates: &'static [&'static str],
    loaded: Option<Loaded>,
    bound: Option<Bound>,
    modules: BTreeMap<HandleId, ModuleRecord>,
    buffers: BTreeMap<HandleId, BufferRecord>,
    next: u64,
    next_transfer: u64,
    /// Launches enqueued since the host last observed the stream idle.
    pending: u64,
    /// Owned copies of stream-ordered uploads, alive until the next
    /// retirement so a queued copy never reads freed memory.
    staged: Vec<Box<[u8]>>,
    /// Owned destinations for asynchronous readbacks.
    readbacks: BTreeMap<AmdTransferId, ReadbackRecord>,
    /// Timestamp event slots for every launch enqueued since the host last
    /// observed the stream idle. Failed captures retain an untimed slot.
    step_events: Vec<LaunchEvents>,
    /// Per-launch GPU timing from the last retired batch.
    last_step: Option<GpuStepTiming>,
    /// Whether timing events have worked since the driver was bound.
    gpu_timer_available: Option<bool>,
    counters: DriverCounters,
    /// Every event this driver created to order streams, destroyed at drop.
    order_events: Vec<Opaque>,
    /// The ordering events not currently recorded for a peer to wait on.
    free_events: Vec<Opaque>,
    /// Timestamp event pairs around peer copies enqueued since the host last
    /// observed the stream idle: before the copy's wait, and after its copy.
    dependency_events: Vec<(Opaque, Opaque)>,
    /// A peer copy or event wait is queued, so a sync has something to wait
    /// for even with no launch pending.
    copies_pending: bool,
    /// Whether a pair may copy device to device. Off, every pair is
    /// host-staged (a test topology).
    peer_links: bool,
}

impl SystemAmdDriver {
    #[must_use]
    pub fn new() -> Self {
        Self {
            candidates: LIBHIP_CANDIDATES,
            loaded: None,
            bound: None,
            modules: BTreeMap::new(),
            buffers: BTreeMap::new(),
            next: 1,
            next_transfer: 1,
            pending: 0,
            staged: Vec::new(),
            readbacks: BTreeMap::new(),
            step_events: Vec::new(),
            last_step: None,
            gpu_timer_available: None,
            counters: DriverCounters::default(),
            order_events: Vec::new(),
            free_events: Vec::new(),
            dependency_events: Vec::new(),
            copies_pending: false,
            peer_links: true,
        }
    }

    /// A driver that looks for the HIP runtime under `candidates` instead of
    /// the standard names: how a test (or an install in an unusual place)
    /// points the binding somewhere else. Nothing is loaded until discovery.
    #[must_use]
    pub fn with_library_candidates(mut self, candidates: &'static [&'static str]) -> Self {
        self.candidates = candidates;
        self
    }

    /// A driver with no device-to-device copies: every pair, including two
    /// drivers on one device, is host-staged. Used to exercise the fallback on
    /// a machine whose devices could talk directly.
    #[must_use]
    pub fn without_peer_links(mut self) -> Self {
        self.peer_links = false;
        self
    }

    /// Load `libamdhip64` and `hipInit` once.
    fn ensure_loaded(&mut self) -> AmdResult<Api> {
        if let Some(loaded) = &self.loaded {
            return Ok(loaded.api);
        }
        let library = load_library(self.candidates)?;
        // SAFETY: the library was just loaded as the HIP runtime.
        let api = unsafe { Api::resolve(&library) }?;
        // SAFETY: `hipInit` takes only flags and may be called repeatedly.
        let status = unsafe { (api.hip_init)(0) };
        if status != HIP_SUCCESS {
            let mut error = api.error(status, "hipInit");
            error.class = AmdErrorClass::Unavailable;
            return Err(error);
        }
        self.loaded = Some(Loaded {
            api,
            _library: Some(library),
        });
        Ok(api)
    }

    /// The API table with the bound device made current on this thread.
    fn current(&self) -> AmdResult<Api> {
        let loaded = self
            .loaded
            .as_ref()
            .ok_or_else(|| AmdError::new(AmdErrorClass::Driver, "the HIP runtime is not loaded"))?;
        let bound = self
            .bound
            .as_ref()
            .ok_or_else(|| AmdError::new(AmdErrorClass::Driver, "no AMD device is bound"))?;
        // SAFETY: the device index was validated at bind.
        let status = unsafe { (loaded.api.hip_set_device)(bound.device) };
        loaded.api.check(status, "hipSetDevice")?;
        Ok(loaded.api)
    }

    fn stream(&self) -> AmdResult<HipStream> {
        self.bound
            .as_ref()
            .map(|bound| bound.stream.0)
            .ok_or_else(|| AmdError::new(AmdErrorClass::Driver, "no AMD device is bound"))
    }

    /// The token a peer endpoint carries as its `context`: the HIP runtime
    /// has one primary context per device, so the device index identifies it.
    fn context_token(ordinal: u32) -> u64 {
        u64::from(ordinal) + 1
    }

    fn mint(&mut self) -> AmdResult<HandleId> {
        let id = HandleId(self.next);
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| AmdError::new(AmdErrorClass::Driver, "AMD handle id space exhausted"))?;
        Ok(id)
    }

    /// A live buffer by handle, or the uniform invalid-handle failure every
    /// buffer-copy path reports.
    fn buffer(&self, id: HandleId) -> AmdResult<&BufferRecord> {
        self.buffers.get(&id).ok_or_else(|| {
            AmdError::new(
                AmdErrorClass::InvalidHandle,
                format!("handle {} is not a live buffer", id.0),
            )
        })
    }

    fn timing_event(api: &Api, stream: HipStream) -> Option<Opaque> {
        let mut event: HipEvent = std::ptr::null_mut();
        // SAFETY: `event` is a valid out-pointer and flags 0 request the
        // default timing-enabled event used for elapsed-time measurements.
        let status = unsafe { (api.hip_event_create_with_flags)(&raw mut event, 0) };
        if status != HIP_SUCCESS {
            return None;
        }
        // SAFETY: the event was just created by this driver on this device.
        let status = unsafe { (api.hip_event_record)(event, stream) };
        if status != HIP_SUCCESS {
            // SAFETY: the event was created above and is discarded on failure.
            unsafe { (api.hip_event_destroy)(event) };
            return None;
        }
        Some(Opaque(event))
    }

    fn destroy_event(api: &Api, event: Opaque) {
        // SAFETY: event was created by this driver and is no longer needed.
        unsafe { (api.hip_event_destroy)(event.0) };
    }

    /// Read elapsed HIP event time in nanoseconds. Event elapsed-time values
    /// are milliseconds as `f32`; preserve their fractional microseconds.
    fn elapsed_ns(api: &Api, start: Opaque, end: Opaque) -> Option<u64> {
        let mut elapsed_ms = 0_f32;
        // SAFETY: both events were recorded on this driver's stream and have
        // completed before retirement; `elapsed_ms` is a valid out-pointer.
        let status = unsafe { (api.hip_event_elapsed_time)(&raw mut elapsed_ms, start.0, end.0) };
        (status == HIP_SUCCESS)
            .then_some(elapsed_ms)
            .and_then(event_ms_to_ns)
    }

    /// Measure host time spent inside a HIP call that can block for device
    /// work. This is a monotonic host timer, distinct from event timings,
    /// which measure device execution.
    fn measure_blocking_wait<T>(counters: &mut DriverCounters, call: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let result = call();
        let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        counters.blocking_wait_ns = counters.blocking_wait_ns.saturating_add(elapsed_ns);
        result
    }

    /// Wait for the stream, then record that the host observed it idle.
    fn synchronize(&mut self, api: &Api) -> AmdResult<()> {
        let stream = self.stream()?;
        // SAFETY: the stream belongs to the current device.
        let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
            (api.hip_stream_synchronize)(stream)
        });
        api.check(status, "hipStreamSynchronize")?;
        self.retire(api);
        Ok(())
    }

    fn note_timer_result(&mut self, available: bool) {
        if !available {
            self.gpu_timer_available = Some(false);
        } else if self.gpu_timer_available.is_none() {
            self.gpu_timer_available = Some(true);
        }
    }

    /// Resolve each launch independently, retaining the first start event as
    /// the timing origin until every elapsed-time query has completed.
    fn resolve_launch_events<E: Copy>(
        events: Vec<(Option<E>, Option<E>)>,
        mut elapsed_ns: impl FnMut(E, E) -> Option<u64>,
        mut destroy_event: impl FnMut(E),
    ) -> Vec<Option<GpuLaunchTiming>> {
        let origin = events.first().and_then(|(start, _)| *start);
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
                destroy_event(start);
            }
            if let Some(end) = end {
                destroy_event(end);
            }
        }
        if let Some(origin) = origin {
            destroy_event(origin);
        }
        launches
    }

    /// Record that a blocking call returned successfully, so every launch
    /// queued before it has finished.
    fn retire(&mut self, api: &Api) {
        self.copies_pending = false;
        self.retire_dependencies(api);
        if self.pending > 0 {
            self.pending = 0;
            self.counters.command_submits += 1;
            self.counters.blocking_waits += 1;
        }
        // The stream is idle: queued copies have read their sources.
        self.staged.clear();
        for readback in self.readbacks.values_mut() {
            if let Some(event) = readback.event.take() {
                Self::destroy_event(api, event);
            }
        }
        // Every accepted launch has an event slot, even when HIP could not
        // allocate or record its events. Resolve independently so one failed
        // timestamp never makes a large retired batch untimed wholesale.
        let events = std::mem::take(&mut self.step_events);
        if !events.is_empty() {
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
            let launches = Self::resolve_launch_events(
                events,
                |start, end| {
                    let elapsed = Self::elapsed_ns(api, start, end);
                    self.note_timer_result(elapsed.is_some());
                    elapsed
                },
                |event| Self::destroy_event(api, event),
            );
            self.last_step = Some(GpuStepTiming { launches, wall_ns });
        }
    }

    /// Read the dependency latency of every peer copy the blocking call that
    /// just returned finished, and forget the events.
    fn retire_dependencies(&mut self, api: &Api) {
        for (start, end) in std::mem::take(&mut self.dependency_events) {
            // WHY: an elapsed time is a measured, non-negative duration in
            // milliseconds; its sub-microsecond remainder is the intended
            // truncation.
            if let Some(ns) = Self::elapsed_ns(api, start, end) {
                let us = ns / 1_000;
                let peer = &mut self.counters.peer;
                peer.timed += 1;
                peer.dependency_us = peer.dependency_us.saturating_add(us);
                peer.max_dependency_us = peer.max_dependency_us.max(us);
            }
            Self::destroy_event(api, start);
            Self::destroy_event(api, end);
        }
    }

    fn probe(api: &Api, ordinal: u32, runtime_version: i32) -> AmdResult<AmdDeviceInfo> {
        let index = i32::try_from(ordinal)
            .map_err(|_| AmdError::new(AmdErrorClass::Driver, "AMD ordinal exceeds i32"))?;
        let mut degraded: Option<String> = None;
        let mut note = |what: &str| {
            degraded.get_or_insert_with(|| format!("{what} could not be probed"));
        };

        // An 8-byte-aligned zeroed block: `hipDeviceProp_t` holds `size_t`.
        let mut block = vec![0_u64; PROPERTIES_BYTES / 8];
        // SAFETY: the block is larger than any `hipDeviceProp_t` and zeroed,
        // so a runtime whose structure is smaller leaves the rest zero.
        let status = unsafe { (api.hip_get_device_properties)(block.as_mut_ptr().cast(), index) };
        api.check(status, &format!("hipGetDeviceProperties({ordinal})"))?;
        let mut bytes = Vec::with_capacity(PROPERTIES_BYTES);
        for word in &block {
            bytes.extend_from_slice(&word.to_ne_bytes());
        }
        let parsed = match parse_properties(&bytes) {
            Ok(parsed) => parsed,
            Err(reason) => {
                note(&reason);
                Properties::default()
            }
        };

        let mut bus = [0 as c_char; 64];
        // SAFETY: the capacity passed is the buffer's length.
        let status = unsafe { (api.hip_device_get_pci_bus_id)(bus.as_mut_ptr(), 64, index) };
        let pci_bus_id = if status == HIP_SUCCESS {
            bus[bus.len() - 1] = 0;
            // SAFETY: NUL-terminated just above.
            unsafe { CStr::from_ptr(bus.as_ptr()) }
                .to_string_lossy()
                .to_ascii_lowercase()
        } else {
            note("PCI bus id");
            String::new()
        };

        let uuid = api.hip_device_get_uuid.map_or_else(String::new, |getter| {
            let mut raw = [0_u8; 16];
            // SAFETY: `raw` is the 16-byte `hipUUID` the runtime fills.
            let status = unsafe { getter(&raw mut raw, index) };
            if status == HIP_SUCCESS && raw.iter().any(|byte| *byte != 0) {
                format_uuid(&raw)
            } else {
                // An absent or all-zero UUID is not a device fact: the PCI id
                // is the identity.
                String::new()
            }
        });

        Ok(AmdDeviceInfo {
            ordinal,
            name: parsed.name,
            uuid,
            pci_bus_id,
            gcn_arch: parsed.gcn_arch,
            total_bytes: parsed.total_bytes,
            compute_units: parsed.compute_units,
            max_threads_per_block: parsed.max_threads_per_block,
            shared_memory_min_bytes: parsed.shared_memory_bytes,
            shared_memory_max_bytes: parsed.shared_memory_bytes,
            warp_size: parsed.warp_size,
            integrated: parsed.integrated,
            driver_version: runtime_version,
            degraded,
        })
    }

    /// Resolve one declared entry: its function, with the signature the code
    /// object's metadata declares.
    fn resolve_entry(
        api: &Api,
        module: Opaque,
        entry: &str,
        signature: &EntrySignature,
    ) -> AmdResult<FunctionRecord> {
        let name = std::ffi::CString::new(entry).map_err(|_| {
            AmdError::new(
                AmdErrorClass::Rejected,
                format!("entry name `{entry}` contains a NUL byte"),
            )
        })?;
        let mut function: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer, live module, NUL-terminated name.
        let status =
            unsafe { (api.hip_module_get_function)(&raw mut function, module.0, name.as_ptr()) };
        if status == HIP_ERROR_NOT_FOUND {
            return Err(AmdError::new(
                AmdErrorClass::Rejected,
                format!("declared entry `{entry}` is not in the module"),
            )
            .with_result(status));
        }
        api.check(status, &format!("hipModuleGetFunction({entry})"))?;
        Ok(FunctionRecord {
            function: Opaque(function),
            signature: signature.clone(),
        })
    }
}

/// The device facts read out of a `hipDeviceProp_t` block.
#[derive(Default)]
struct Properties {
    name: String,
    gcn_arch: String,
    total_bytes: u64,
    compute_units: u32,
    max_threads_per_block: u32,
    shared_memory_bytes: u32,
    warp_size: u32,
    integrated: bool,
}

fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let raw: [u8; 4] = bytes.get(at..at.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_ne_bytes(raw))
}

fn read_u64(bytes: &[u8], at: usize) -> Option<u64> {
    let raw: [u8; 8] = bytes.get(at..at.checked_add(8)?)?.try_into().ok()?;
    Some(u64::from_ne_bytes(raw))
}

/// A NUL-terminated string starting at `at`, at most `max` bytes.
fn c_string(bytes: &[u8], at: usize, max: usize) -> String {
    let window = bytes.get(at..).unwrap_or_default();
    let window = &window[..window.len().min(max)];
    let end = window
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(window.len());
    String::from_utf8_lossy(&window[..end]).into_owned()
}

/// The first `gfx` architecture name after the device name. `gcnArchName`
/// sits far into the structure, at an offset that moved between releases, so
/// it is found by content: a NUL-terminated string that parses as a numbered
/// `gfx` processor.
fn find_gcn_arch(bytes: &[u8]) -> Option<String> {
    let mut at = props::NAME_BYTES;
    while at + 3 < bytes.len() {
        if &bytes[at..at + 3] == b"gfx" && (at == 0 || bytes[at - 1] == 0) {
            let candidate = c_string(bytes, at, 64);
            if gfx_target(&candidate).is_some() {
                return Some(candidate);
            }
        }
        at += 1;
    }
    None
}

/// Read and validate a `hipDeviceProp_tR0600` block.
///
/// Every number is checked against what a GPU can be before it is believed:
/// a wavefront of 32 or 64 lanes, a power-of-two-sized workgroup limit within
/// 64..=4096, a nonzero compute-unit count and memory, and a `major` that
/// agrees with the architecture name. A block failing any check came from a
/// layout this binding does not know, and is reported rather than guessed.
fn parse_properties(bytes: &[u8]) -> Result<Properties, String> {
    let unreadable = || "device properties (block too short)".to_owned();
    let warp_size = read_u32(bytes, props::WARP_SIZE).ok_or_else(unreadable)?;
    let max_threads = read_u32(bytes, props::MAX_THREADS_PER_BLOCK).ok_or_else(unreadable)?;
    let units = read_u32(bytes, props::MULTI_PROCESSOR_COUNT).ok_or_else(unreadable)?;
    let total = read_u64(bytes, props::TOTAL_GLOBAL_MEM).ok_or_else(unreadable)?;
    let shared = read_u64(bytes, props::SHARED_MEM_PER_BLOCK).ok_or_else(unreadable)?;
    let major = read_u32(bytes, props::MAJOR).ok_or_else(unreadable)?;
    let integrated = read_u32(bytes, props::INTEGRATED).ok_or_else(unreadable)?;
    let gcn_arch = find_gcn_arch(bytes)
        .ok_or_else(|| "device properties (no gfx architecture name)".to_owned())?;
    let target = gfx_target(&gcn_arch)
        .ok_or_else(|| "device properties (unparsable gfx architecture name)".to_owned())?;
    let plausible = matches!(warp_size, 32 | 64)
        && (64..=4096).contains(&max_threads)
        && max_threads.is_power_of_two()
        && (1..=4096).contains(&units)
        && total > 0
        && shared <= total
        && integrated <= 1
        && major == target.major;
    if !plausible {
        return Err(
            "device properties (hipDeviceProp_t does not match the R0600 layout; \
             ROCm 6 or newer is required)"
                .to_owned(),
        );
    }
    Ok(Properties {
        name: c_string(bytes, props::NAME, props::NAME_BYTES),
        gcn_arch,
        total_bytes: total,
        compute_units: units,
        max_threads_per_block: max_threads,
        shared_memory_bytes: u32::try_from(shared)
            .map_err(|_| "device shared memory".to_owned())?,
        warp_size,
        integrated: integrated == 1,
    })
}

/// Canonical 8-4-4-4-12 lowercase UUID.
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

impl Default for SystemAmdDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl AmdDriver for SystemAmdDriver {
    fn bound_ordinal(&self) -> Option<u32> {
        self.bound.as_ref().map(|bound| bound.ordinal)
    }

    fn discover(&mut self) -> AmdResult<Vec<AmdDeviceInfo>> {
        let api = self.ensure_loaded()?;
        let mut version = 0_i32;
        // SAFETY: valid out-pointer.
        let status = unsafe { (api.hip_runtime_get_version)(&raw mut version) };
        api.check(status, "hipRuntimeGetVersion")?;
        let mut count = 0_i32;
        // SAFETY: valid out-pointer.
        let status = unsafe { (api.hip_get_device_count)(&raw mut count) };
        api.check(status, "hipGetDeviceCount")?;
        let count = u32::try_from(count).map_err(|_| {
            AmdError::new(
                AmdErrorClass::Unavailable,
                "hipGetDeviceCount returned a negative count",
            )
        })?;
        (0..count)
            .map(|ordinal| Self::probe(&api, ordinal, version))
            .collect()
    }

    fn bind(&mut self, ordinal: u32) -> AmdResult<()> {
        if self.bound.is_some() {
            return Err(AmdError::new(
                AmdErrorClass::Rejected,
                "exactly one AMD device per driver",
            ));
        }
        let api = self.ensure_loaded()?;
        let index = i32::try_from(ordinal)
            .map_err(|_| AmdError::new(AmdErrorClass::Rejected, "AMD ordinal exceeds i32"))?;
        let mut count = 0_i32;
        // SAFETY: valid out-pointer.
        let status = unsafe { (api.hip_get_device_count)(&raw mut count) };
        api.check(status, "hipGetDeviceCount")?;
        if index >= count {
            return Err(AmdError::new(
                AmdErrorClass::Rejected,
                format!("no AMD device with ordinal {ordinal} ({count} present)"),
            ));
        }
        // SAFETY: the index was checked against the device count.
        let status = unsafe { (api.hip_set_device)(index) };
        api.check(status, "hipSetDevice")?;
        // A device the probe cannot describe still binds; its arch is empty
        // and the code-object target check is then left to the runtime.
        let gcn_arch = Self::probe(&api, ordinal, 0)
            .map(|info| info.gcn_arch)
            .unwrap_or_default();
        let mut stream: HipStream = std::ptr::null_mut();
        // SAFETY: valid out-pointer; non-blocking prevents legacy default-stream
        // synchronization from serializing this stream against other work.
        let status =
            unsafe { (api.hip_stream_create_with_flags)(&raw mut stream, HIP_STREAM_NON_BLOCKING) };
        api.check(status, "hipStreamCreateWithFlags")?;
        self.bound = Some(Bound {
            ordinal,
            device: index,
            gcn_arch,
            stream: Opaque(stream),
        });
        Ok(())
    }

    fn load_module(&mut self, image: &[u8], entries: &[String]) -> AmdResult<LoadedModule> {
        let api = self.current()?;
        // Parameter sizes come from the code object: HIP cannot report them.
        let object = codeobject::parse(image)?;
        let device_arch = self.bound.as_ref().map(|bound| bound.gcn_arch.as_str());
        codeobject::check_target(&object, device_arch.filter(|arch| !arch.is_empty()))?;
        // Resolve the signatures first so a missing entry costs no load.
        let mut declared = Vec::with_capacity(entries.len());
        for entry in entries {
            let signature = object.kernels.get(entry).ok_or_else(|| {
                AmdError::new(
                    AmdErrorClass::Rejected,
                    format!("declared entry `{entry}` is not in the module"),
                )
            })?;
            declared.push((entry, signature));
        }
        let mut module: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer and an image that stays alive for the
        // call; `hipModuleLoadData` copies what it keeps.
        let status = unsafe { (api.hip_module_load_data)(&raw mut module, image.as_ptr().cast()) };
        api.check(status, "hipModuleLoadData")?;
        let module = Opaque(module);
        let mut functions = BTreeMap::new();
        for (entry, signature) in declared {
            match Self::resolve_entry(&api, module, entry, signature) {
                Ok(record) => {
                    functions.insert(entry.clone(), record);
                }
                Err(error) => {
                    // Do not leak a module the caller will never see.
                    // SAFETY: the module was just loaded.
                    unsafe { (api.hip_module_unload)(module.0) };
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

    fn alloc(&mut self, bytes: u64) -> AmdResult<HandleId> {
        let api = self.current()?;
        let stream = self.stream()?;
        let size = usize::try_from(bytes).map_err(|_| {
            AmdError::new(
                AmdErrorClass::OutOfMemory,
                "allocation exceeds the address space",
            )
        })?;
        let mut pointer: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer. A zero-byte request is backed by one byte
        // and recorded as empty; every range check sees length zero.
        let status = unsafe { (api.hip_malloc)(&raw mut pointer, size.max(1)) };
        api.check(status, "hipMalloc")?;
        let id = match self.mint() {
            Ok(id) => id,
            Err(error) => {
                // SAFETY: the allocation was just made and is unowned.
                unsafe { (api.hip_free)(pointer) };
                return Err(error);
            }
        };
        // `hipMalloc` memory is undefined; zero it stream-ordered so a fresh
        // allocation and a reused (pool) one have the same defined contents.
        if bytes != 0 {
            // SAFETY: the pointer was just allocated for `bytes` bytes; the
            // fill is enqueued on the stream every launch uses, so it is
            // ordered after earlier work and before later work.
            let status = unsafe { (api.hip_memset_d8_async)(pointer, 0, size, stream) };
            if let Err(error) = api.check(status, "hipMemsetD8Async") {
                // SAFETY: the allocation was just made and is unowned.
                unsafe { (api.hip_free)(pointer) };
                return Err(error);
            }
            self.copies_pending = true;
        }
        self.buffers.insert(
            id,
            BufferRecord {
                pointer: pointer as usize as u64,
                len: bytes,
            },
        );
        self.counters.buffer_allocations += 1;
        Ok(id)
    }

    fn write(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> AmdResult<()> {
        let api = self.current()?;
        let (pointer, len) = {
            let buffer = self.buffer(id)?;
            (buffer.pointer, buffer.len)
        };
        validate_range("write", offset, bytes.len() as u64, len)?;
        // A synchronous transfer is an explicit batch boundary: finish the
        // stream before a pageable copy and retire staging and dependencies.
        self.synchronize(&api)?;
        // SAFETY: the range is inside the allocation, checked above, and the
        // host slice is valid for `bytes.len()` bytes; the copy only reads it.
        let status = unsafe {
            (api.hip_memcpy_htod)(
                device_ptr(pointer + offset),
                bytes.as_ptr().cast_mut().cast(),
                bytes.len(),
            )
        };
        api.check(status, "hipMemcpyHtoD")
    }

    fn write_async(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> AmdResult<()> {
        let api = self.current()?;
        let stream = self.stream()?;
        let (pointer, len) = {
            let buffer = self.buffer(id)?;
            (buffer.pointer, buffer.len)
        };
        validate_range("write", offset, bytes.len() as u64, len)?;
        // The queued copy reads this owned copy, which lives until the stream
        // is next observed idle, so the caller's slice is free on return.
        let owned: Box<[u8]> = bytes.into();
        // SAFETY: the destination range is live and checked; `owned` is kept
        // in `staged` (its heap block does not move) past the copy.
        let status = unsafe {
            (api.hip_memcpy_htod_async)(
                device_ptr(pointer + offset),
                owned.as_ptr().cast_mut().cast(),
                owned.len(),
                stream,
            )
        };
        api.check(status, "hipMemcpyHtoDAsync")?;
        self.staged.push(owned);
        self.counters.async_writes += 1;
        self.copies_pending = true;
        Ok(())
    }

    fn read_async(&mut self, id: HandleId, offset: u64, len: u64) -> AmdResult<AmdTransferId> {
        let api = self.current()?;
        let stream = self.stream()?;
        let (pointer, buffer_len) = {
            let buffer = self.buffer(id)?;
            (buffer.pointer, buffer.len)
        };
        validate_range("read", offset, len, buffer_len)?;
        let transfer_id = AmdTransferId(self.next_transfer);
        let next_transfer = self.next_transfer.checked_add(1).ok_or_else(|| {
            AmdError::new(AmdErrorClass::Driver, "AMD transfer id space exhausted")
        })?;
        let size = usize::try_from(len).map_err(|_| {
            AmdError::new(
                AmdErrorClass::Rejected,
                "read length exceeds the address space",
            )
        })?;
        let mut bytes = vec![0_u8; size].into_boxed_slice();
        let mut event = None;
        if size != 0 {
            // Create the completion event before enqueueing the copy so an
            // event failure cannot leave an untracked transfer in flight.
            let mut raw: HipEvent = std::ptr::null_mut();
            // SAFETY: valid out-pointer; the event only marks completion.
            let status = unsafe {
                (api.hip_event_create_with_flags)(&raw mut raw, HIP_EVENT_DISABLE_TIMING)
            };
            api.check(status, "hipEventCreateWithFlags(readback)")?;
            // SAFETY: `bytes` is `size` long and stays owned by the readback
            // record (its heap block does not move) until the event fires;
            // the device range was validated.
            let status = unsafe {
                (api.hip_memcpy_dtoh_async)(
                    bytes.as_mut_ptr().cast(),
                    device_ptr(pointer + offset),
                    size,
                    stream,
                )
            };
            if let Err(error) = api.check(status, "hipMemcpyDtoHAsync") {
                Self::destroy_event(&api, Opaque(raw));
                return Err(error);
            }
            // SAFETY: records the completion marker after the accepted copy.
            let status = unsafe { (api.hip_event_record)(raw, stream) };
            if let Err(error) = api.check(status, "hipEventRecord(readback)") {
                // The copy is in flight against `bytes`: drain the stream
                // before the buffer can be dropped. If that also fails the
                // destination is leaked rather than freed under a live copy.
                // SAFETY: the stream belongs to the current device.
                let drained = unsafe { (api.hip_stream_synchronize)(stream) };
                if drained != HIP_SUCCESS {
                    std::mem::forget(bytes);
                }
                Self::destroy_event(&api, Opaque(raw));
                return Err(error);
            }
            event = Some(Opaque(raw));
        }
        self.next_transfer = next_transfer;
        self.readbacks
            .insert(transfer_id, ReadbackRecord { bytes, event });
        self.counters.async_reads += 1;
        self.copies_pending = true;
        Ok(transfer_id)
    }

    fn complete_readback(&mut self, transfer: AmdTransferId) -> AmdResult<Vec<u8>> {
        let api = self.current()?;
        let event = self
            .readbacks
            .get(&transfer)
            .map(|record| record.event)
            .ok_or_else(|| {
                AmdError::new(
                    AmdErrorClass::InvalidHandle,
                    format!("readback {} is unknown or already completed", transfer.0),
                )
            })?;
        if let Some(event) = event {
            // SAFETY: the event belongs to this device and marks this
            // readback's copy as complete.
            let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.hip_event_synchronize)(event.0)
            });
            api.check(status, "hipEventSynchronize(readback)")?;
            Self::destroy_event(&api, event);
        }
        let record = self.readbacks.remove(&transfer).ok_or_else(|| {
            AmdError::new(
                AmdErrorClass::InvalidHandle,
                "readback was already completed",
            )
        })?;
        Ok(record.bytes.into_vec())
    }

    fn launch(
        &mut self,
        module: HandleId,
        entry: &str,
        args: &[DriverArg<'_>],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> AmdResult<()> {
        let api = self.current()?;
        let stream = self.stream()?;
        let record = self.modules.get(&module).ok_or_else(|| {
            AmdError::new(
                AmdErrorClass::InvalidHandle,
                format!("handle {} is not a live module", module.0),
            )
        })?;
        let function = record.functions.get(entry).ok_or_else(|| {
            AmdError::new(
                AmdErrorClass::Rejected,
                format!("entry `{entry}` was not declared when the module was compiled"),
            )
        })?;
        if grid.contains(&0) || block.contains(&0) {
            return Err(AmdError::new(
                AmdErrorClass::Rejected,
                "grid and block dimensions must be non-zero",
            ));
        }
        validate_launch_args(entry, &function.signature, args, |handle| {
            self.buffer(handle).map(|buffer| buffer.len).ok()
        })?;

        // `kernelParams` is an array of pointers to each explicit parameter's
        // value; the hidden arguments are filled by the runtime. The device
        // pointers are built first so the array can borrow them.
        let device_pointers: Vec<u64> = args
            .iter()
            .filter_map(|arg| match arg {
                DriverArg::Buffer(binding) => self
                    .buffers
                    .get(&binding.handle)
                    .map(|buffer| buffer.pointer + binding.offset),
                DriverArg::Bytes(_) => None,
            })
            .collect();
        // `validate_launch_args` checked every offset; this checks the
        // addresses. `hipMalloc` returns bases at least 256-byte aligned, so a
        // failure here means the runtime broke that contract, and it is
        // refused before launch for the same reason (a misaligned access is an
        // asynchronous fault).
        if let Some(pointer) = device_pointers
            .iter()
            .find(|pointer| **pointer % BUFFER_BINDING_ALIGNMENT_BYTES != 0)
        {
            return Err(AmdError::new(
                AmdErrorClass::Rejected,
                format!(
                    "entry `{entry}`: device pointer {pointer:#x} is not a multiple of \
                     {BUFFER_BINDING_ALIGNMENT_BYTES} bytes"
                ),
            ));
        }
        let mut next_pointer = device_pointers.iter();
        let mut params: Vec<*mut c_void> = args
            .iter()
            .map(|arg| match arg {
                DriverArg::Buffer(_) => {
                    next_pointer.next().map_or(std::ptr::null_mut(), |pointer| {
                        std::ptr::from_ref(pointer).cast_mut().cast()
                    })
                }
                DriverArg::Bytes(bytes) => bytes.as_ptr().cast_mut().cast(),
            })
            .collect();

        let start_event = Self::timing_event(&api, stream);

        // SAFETY: the function belongs to a live module; the argument list
        // was validated against its signature, so the runtime reads exactly
        // each parameter's width from a live pointer; `params`,
        // `device_pointers`, and the inline byte slices outlive the call.
        let status = unsafe {
            (api.hip_module_launch_kernel)(
                function.function.0,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.note_timer_result(start_event.is_some());
        if status != HIP_SUCCESS {
            if let Some(start) = start_event {
                Self::destroy_event(&api, start);
            }
            return Err(api.error(status, &format!("hipModuleLaunchKernel({entry})")));
        }
        if let Some(start) = start_event {
            let end = Self::timing_event(&api, stream);
            self.note_timer_result(end.is_some());
            self.step_events.push((Some(start), end));
        } else {
            self.step_events.push((None, None));
        }
        self.counters.launches += 1;
        self.pending += 1;
        Ok(())
    }

    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        self.bound.as_ref().map(|bound| PeerEndpoint {
            device: bound.ordinal,
            context: Self::context_token(bound.ordinal),
        })
    }

    fn link_to_peer(&mut self, peer: PeerEndpoint) -> AmdResult<PeerLinkClass> {
        let api = self.current()?;
        let Some(bound) = self.bound.as_ref() else {
            return Err(AmdError::new(
                AmdErrorClass::Driver,
                "no AMD device is bound",
            ));
        };
        if !self.peer_links {
            return Ok(PeerLinkClass::HostStaged);
        }
        if peer.context == Self::context_token(bound.ordinal) {
            return Ok(PeerLinkClass::SameDevice);
        }
        let peer_index = i32::try_from(peer.device)
            .map_err(|_| AmdError::new(AmdErrorClass::Rejected, "AMD ordinal exceeds i32"))?;
        let mut can_access = 0_i32;
        // SAFETY: valid out-pointer and two device indexes this process holds.
        let status = unsafe {
            (api.hip_device_can_access_peer)(&raw mut can_access, bound.device, peer_index)
        };
        api.check(status, "hipDeviceCanAccessPeer")?;
        if can_access == 0 {
            return Ok(PeerLinkClass::HostStaged);
        }
        // SAFETY: this driver's device is current; enabling makes the peer's
        // memory addressable from it.
        let status = unsafe { (api.hip_device_enable_peer_access)(peer_index, 0) };
        match status {
            HIP_SUCCESS | HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED => Ok(PeerLinkClass::Peer),
            HIP_ERROR_PEER_ACCESS_UNSUPPORTED => Ok(PeerLinkClass::HostStaged),
            _ => Err(api.error(status, "hipDeviceEnablePeerAccess")),
        }
    }

    fn peer_source(&mut self, id: HandleId, offset: u64, len: u64) -> AmdResult<PeerSource> {
        let endpoint = self
            .peer_endpoint()
            .ok_or_else(|| AmdError::new(AmdErrorClass::Driver, "no AMD device is bound"))?;
        let buffer = self.buffer(id)?;
        validate_range("peer source", offset, len, buffer.len)?;
        Ok(PeerSource {
            endpoint,
            address: buffer.pointer + offset,
            len,
        })
    }

    fn record_event(&mut self) -> AmdResult<StreamEvent> {
        let api = self.current()?;
        let stream = self.stream()?;
        let event = if let Some(event) = self.free_events.pop() {
            event
        } else {
            let mut event: HipEvent = std::ptr::null_mut();
            // SAFETY: valid out-pointer; the event only orders work.
            let status = unsafe {
                (api.hip_event_create_with_flags)(&raw mut event, HIP_EVENT_DISABLE_TIMING)
            };
            api.check(status, "hipEventCreateWithFlags")?;
            let event = Opaque(event);
            self.order_events.push(event);
            event
        };
        // SAFETY: the event belongs to this driver's device, which is current.
        let status = unsafe { (api.hip_event_record)(event.0, stream) };
        if let Err(error) = api.check(status, "hipEventRecord") {
            self.free_events.push(event);
            return Err(error);
        }
        Ok(StreamEvent(event.0 as usize as u64))
    }

    fn wait_event(&mut self, event: StreamEvent) -> AmdResult<()> {
        let api = self.current()?;
        let stream = self.stream()?;
        // SAFETY: the event was recorded by a driver in this process and is
        // not destroyed before the drivers drop; waiting on another device's
        // event is what `hipStreamWaitEvent` is for.
        let status = unsafe { (api.hip_stream_wait_event)(stream, event_from_token(event.0), 0) };
        api.check(status, "hipStreamWaitEvent")?;
        self.copies_pending = true;
        Ok(())
    }

    fn release_event(&mut self, event: StreamEvent) {
        let raw = event_from_token(event.0);
        if let Some(known) = self.order_events.iter().find(|known| known.0 == raw) {
            self.free_events.push(*known);
        }
    }

    fn copy_from_peer(
        &mut self,
        id: HandleId,
        offset: u64,
        source: &PeerSource,
        after: Option<StreamEvent>,
    ) -> AmdResult<()> {
        let api = self.current()?;
        let stream = self.stream()?;
        let (pointer, len) = {
            let buffer = self.buffer(id)?;
            (buffer.pointer, buffer.len)
        };
        validate_range("peer copy", offset, source.len, len)?;
        let size = usize::try_from(source.len).map_err(|_| {
            AmdError::new(
                AmdErrorClass::Rejected,
                "peer copy length exceeds the address space",
            )
        })?;
        let Some(bound) = self.bound.as_ref() else {
            return Err(AmdError::new(
                AmdErrorClass::Driver,
                "no AMD device is bound",
            ));
        };
        let (own_ordinal, own_device) = (bound.ordinal, bound.device);
        // The dependency starts when this stream reaches the copy, before it
        // waits for the producer.
        let start = (self.dependency_events.len() < MAX_DEPENDENCY_EVENTS)
            .then(|| Self::timing_event(&api, stream))
            .flatten();
        let enqueued = (|| {
            if let Some(event) = after {
                // SAFETY: as in `wait_event`.
                let status =
                    unsafe { (api.hip_stream_wait_event)(stream, event_from_token(event.0), 0) };
                api.check(status, "hipStreamWaitEvent")?;
            }
            let destination = device_ptr(pointer + offset);
            let from = device_ptr(source.address);
            let (status, call) = if source.endpoint.context == Self::context_token(own_ordinal) {
                // SAFETY: both ranges are inside live allocations of this
                // device (the source was named by `peer_source` on a driver
                // sharing it).
                let status =
                    unsafe { (api.hip_memcpy_dtod_async)(destination, from, size, stream) };
                (status, "hipMemcpyDtoDAsync")
            } else {
                let source_device = i32::try_from(source.endpoint.device).map_err(|_| {
                    AmdError::new(AmdErrorClass::Rejected, "AMD ordinal exceeds i32")
                })?;
                // SAFETY: the destination range is inside this driver's
                // allocation, checked above; the source range was named by a
                // driver on `source_device`, alive while that driver is.
                let status = unsafe {
                    (api.hip_memcpy_peer_async)(
                        destination,
                        own_device,
                        from,
                        source_device,
                        size,
                        stream,
                    )
                };
                (status, "hipMemcpyPeerAsync")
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
            match Self::timing_event(&api, stream) {
                Some(end) => self.dependency_events.push((start, end)),
                None => Self::destroy_event(&api, start),
            }
        }
        self.counters.peer.copies += 1;
        self.counters.peer.bytes = self.counters.peer.bytes.saturating_add(source.len);
        self.copies_pending = true;
        Ok(())
    }

    fn read(&mut self, id: HandleId, offset: u64, len: u64) -> AmdResult<Vec<u8>> {
        let api = self.current()?;
        let stream = self.stream()?;
        let (pointer, buffer_len) = {
            let buffer = self.buffer(id)?;
            (buffer.pointer, buffer.len)
        };
        validate_range("read", offset, len, buffer_len)?;
        let size = usize::try_from(len).map_err(|_| {
            AmdError::new(
                AmdErrorClass::Rejected,
                "read length exceeds the address space",
            )
        })?;
        let mut output = vec![0_u8; size];
        if size != 0 {
            // SAFETY: `output` is `size` bytes and outlives the synchronize
            // below that completes the copy; the device range was validated.
            let status = unsafe {
                (api.hip_memcpy_dtoh_async)(
                    output.as_mut_ptr().cast(),
                    device_ptr(pointer + offset),
                    size,
                    stream,
                )
            };
            api.check(status, "hipMemcpyDtoHAsync")?;
        }
        // The blocking read retires every accepted launch (stream order puts
        // the copy after them) and any queued copy, even an empty one.
        self.synchronize(&api)?;
        Ok(output)
    }

    fn sync(&mut self) -> AmdResult<()> {
        if self.pending == 0 && !self.copies_pending {
            return Ok(());
        }
        let api = self.current()?;
        self.synchronize(&api)
    }

    fn release(&mut self, id: HandleId) -> AmdResult<()> {
        let api = self.current()?;
        if !self.buffers.contains_key(&id) && !self.modules.contains_key(&id) {
            return Err(AmdError::new(
                AmdErrorClass::InvalidHandle,
                format!("handle {} is unknown or already released", id.0),
            ));
        }
        // Queued work may reference the resource. Retire it before freeing.
        self.synchronize(&api)?;
        if let Some(buffer) = self.buffers.remove(&id) {
            // SAFETY: the pointer was allocated by this driver and is
            // forgotten here.
            let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.hip_free)(device_ptr(buffer.pointer))
            });
            api.check(status, "hipFree")?;
            self.counters.buffer_releases += 1;
            return Ok(());
        }
        if let Some(record) = self.modules.remove(&id) {
            // SAFETY: the module was loaded by this driver and is forgotten
            // here.
            let status = Self::measure_blocking_wait(&mut self.counters, || unsafe {
                (api.hip_module_unload)(record.module.0)
            });
            api.check(status, "hipModuleUnload")?;
            self.counters.module_releases += 1;
            return Ok(());
        }
        Err(AmdError::new(
            AmdErrorClass::InvalidHandle,
            format!("handle {} is unknown or already released", id.0),
        ))
    }

    fn clear(&mut self, id: HandleId) -> AmdResult<()> {
        let api = self.current()?;
        let stream = self.stream()?;
        let (pointer, len) = {
            let buffer = self.buffer(id)?;
            (buffer.pointer, buffer.len)
        };
        if len == 0 {
            return Ok(());
        }
        let size = usize::try_from(len).map_err(|_| {
            AmdError::new(
                AmdErrorClass::Rejected,
                "buffer length exceeds the address space",
            )
        })?;
        // SAFETY: the pointer is a live allocation of `len` bytes; the fill is
        // enqueued after uploads and launches already queued on the stream and
        // before any later launch.
        let status = unsafe { (api.hip_memset_d8_async)(device_ptr(pointer), 0, size, stream) };
        api.check(status, "hipMemsetD8Async")?;
        self.copies_pending = true;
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

impl Drop for SystemAmdDriver {
    /// Best-effort teardown in dependency order: drain the stream, then
    /// buffers, modules, events, and the stream. Errors are ignored; the
    /// process is usually exiting, and a poisoned context frees everything
    /// when the process ends.
    fn drop(&mut self) {
        let (Some(loaded), Some(bound)) = (&self.loaded, &self.bound) else {
            return;
        };
        let api = loaded.api;
        // SAFETY: the device index was validated at bind.
        unsafe { (api.hip_set_device)(bound.device) };
        // SAFETY: drain queued work before freeing anything it may touch;
        // teardown remains best-effort.
        unsafe { (api.hip_device_synchronize)() };
        for (_, buffer) in std::mem::take(&mut self.buffers) {
            // SAFETY: allocated by this driver, forgotten here.
            unsafe { (api.hip_free)(device_ptr(buffer.pointer)) };
        }
        for (_, record) in std::mem::take(&mut self.modules) {
            // SAFETY: loaded by this driver, forgotten here.
            unsafe { (api.hip_module_unload)(record.module.0) };
        }
        for (_, record) in std::mem::take(&mut self.readbacks) {
            // The device synchronization above guarantees HIP no longer
            // writes the destination, even if its caller dropped the token.
            if let Some(event) = record.event {
                Self::destroy_event(&api, event);
            }
        }
        for (start, end) in std::mem::take(&mut self.step_events) {
            if let Some(start) = start {
                Self::destroy_event(&api, start);
            }
            if let Some(end) = end {
                Self::destroy_event(&api, end);
            }
        }
        for (start, end) in std::mem::take(&mut self.dependency_events) {
            Self::destroy_event(&api, start);
            Self::destroy_event(&api, end);
        }
        for event in std::mem::take(&mut self.order_events) {
            Self::destroy_event(&api, event);
        }
        // SAFETY: the stream was created on this device and is idle after the
        // synchronization above.
        unsafe { (api.hip_stream_destroy)(bound.stream.0) };
    }
}

#[cfg(test)]
#[path = "system_test.rs"]
mod tests;

#[cfg(test)]
#[path = "system_mock_test.rs"]
mod mock_tests;
