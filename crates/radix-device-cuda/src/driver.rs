//! The injectable CUDA driver boundary: everything [`crate::CudaRuntime`]
//! needs from a CUDA driver, and nothing else.
//!
//! [`crate::SystemCudaDriver`] implements it over the real Driver API and
//! [`crate::FakeCudaDriver`] over host memory, so the runtime's sequencing,
//! budget, handle, and fault-attribution laws are proven on any machine and
//! the physical test only has to prove the driver itself.
//!
//! The driver, not the runtime, owns the checks that protect memory: a launch
//! argument list is validated against the entry's parameter sizes and every
//! buffer range against its allocation *inside the driver*, because the CUDA
//! driver reads exactly `size` bytes from each parameter pointer and writes
//! wherever a `cuMemcpy` is told to.

use radix_device_core::runtime::{
    BUFFER_BINDING_ALIGNMENT_BYTES, PeerCopyStats, PeerEndpoint, PeerLinkClass, PeerSource,
    StreamEvent,
};
use std::collections::BTreeMap;
use std::fmt;

/// What kind of failure a driver call reported. The runtime maps the class,
/// never the raw driver result, onto the device-runtime error contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaErrorClass {
    /// The allocation could not be satisfied. The context is intact.
    OutOfMemory,
    /// The request was rejected before it ran (bad launch geometry, a PTX
    /// image the driver refused, a wrong-sized argument). The context is intact.
    Rejected,
    /// A stale, unknown, or wrong-kind handle was named. Nothing was touched.
    InvalidHandle,
    /// The driver offers no such operation (for example a driver too old to
    /// report kernel parameter sizes).
    Unsupported,
    /// A valid operation this driver does not implement yet. Recoverable like
    /// [`CudaErrorClass::Unsupported`].
    UnsupportedNotYet,
    /// No usable driver or device.
    Unavailable,
    /// The context is poisoned: an asynchronous kernel fault (illegal
    /// address, assert, hardware exception) makes every later call fail and
    /// loses every resident buffer.
    ContextLost,
    /// Any other driver failure; the state is unknown.
    Driver,
}

/// A driver-level failure with its class and, when it came from the CUDA
/// Driver API, the raw `CUresult` for diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaError {
    pub class: CudaErrorClass,
    pub message: String,
    pub result: Option<i32>,
    /// Named facts behind the message; consumers identify a failure by class
    /// and these, never by the prose.
    pub args: Vec<(&'static str, String)>,
}

impl CudaError {
    pub fn new(class: CudaErrorClass, message: impl Into<String>) -> Self {
        Self {
            class,
            message: message.into(),
            result: None,
            args: Vec::new(),
        }
    }

    /// A feature this crate will never support (language rule, target or ABI
    /// limit, or operator ruling).
    pub fn impossible(message: impl Into<String>) -> Self {
        Self::new(CudaErrorClass::Unsupported, message)
    }

    /// A valid feature this crate has not implemented yet.
    pub fn not_yet(message: impl Into<String>) -> Self {
        Self::new(CudaErrorClass::UnsupportedNotYet, message)
    }

    /// Attach one named fact.
    #[must_use]
    pub fn with_arg(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.args.push((name, value.into()));
        self
    }

    #[must_use]
    pub fn with_result(mut self, result: i32) -> Self {
        self.result = Some(result);
        self
    }

    /// Stable code for the class, in the crate's `E_CUDA_*` family.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self.class {
            CudaErrorClass::OutOfMemory => crate::E_CUDA_OUT_OF_MEMORY,
            CudaErrorClass::Rejected => crate::E_CUDA_REJECTED,
            CudaErrorClass::InvalidHandle => crate::E_CUDA_INVALID_HANDLE,
            CudaErrorClass::Unsupported => crate::E_CUDA_UNSUPPORTED,
            CudaErrorClass::UnsupportedNotYet => crate::E_CUDA_UNSUPPORTED_NOT_YET,
            CudaErrorClass::Unavailable => crate::E_CUDA_UNAVAILABLE,
            CudaErrorClass::ContextLost => crate::E_CUDA_CONTEXT_LOST,
            CudaErrorClass::Driver => crate::E_CUDA_DRIVER,
        }
    }
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code(), self.message)
    }
}

impl std::error::Error for CudaError {}

pub type CudaResult<T> = Result<T, CudaError>;

/// Minimum CUDA compute capability required by emitted `.target sm_80` PTX.
pub const MIN_COMPUTE_CAPABILITY: (u32, u32) = (8, 0);

/// Refuse a device whose compute capability is below [`MIN_COMPUTE_CAPABILITY`]
/// (`sm_80`) with [`CudaErrorClass::Unsupported`].
pub fn check_compute_capability(major: u32, minor: u32) -> CudaResult<()> {
    if (major, minor) < MIN_COMPUTE_CAPABILITY {
        let (min_major, min_minor) = MIN_COMPUTE_CAPABILITY;
        return Err(CudaError::impossible(format!(
            "CUDA device compute capability ({major}, {minor}) (sm_{major}{minor}) is below the required sm_{min_major}{min_minor} ({min_major}, {min_minor}) minimum"
        ))
        .with_arg("compute_capability", format!("{major}.{minor}"))
        .with_arg("min_compute_capability", format!("{min_major}.{min_minor}")));
    }
    Ok(())
}

/// One enumerated CUDA device with the facts admission reads.
///
/// Every field is a probed fact. A probe that failed is recorded in
/// [`CudaDeviceInfo::degraded`] instead of being described with a zero, so
/// the registry refuses a device it could not fully describe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    /// Enumeration-order locator, never identity.
    pub ordinal: u32,
    pub name: String,
    /// Driver UUID, lowercase canonical 8-4-4-4-12 without the `GPU-` prefix.
    pub uuid: String,
    /// `cuDeviceTotalMem`, bytes.
    pub total_bytes: u64,
    pub compute_capability: (u32, u32),
    pub sm_count: u32,
    pub max_threads_per_block: u32,
    /// `MAX_SHARED_MEMORY_PER_BLOCK`.
    pub shared_memory_min_bytes: u32,
    /// `MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`.
    pub shared_memory_max_bytes: u32,
    pub warp_size: u32,
    /// `CU_DEVICE_ATTRIBUTE_INTEGRATED`.
    pub integrated: bool,
    /// `cuDriverGetVersion`, for example `13030` for CUDA 13.3.
    pub driver_version: i32,
    /// The first probe that failed, if any; a degraded device never admits.
    pub degraded: Option<String>,
}

/// Opaque driver-owned id of a loaded module or a device buffer. Modules and
/// buffers share one monotonic id space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HandleId(pub u64);

/// Driver-local id for an enqueued asynchronous readback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CudaTransferId(pub u64);

/// A bounded view of a device buffer bound as one pointer parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferBinding {
    pub handle: HandleId,
    pub offset: u64,
    pub span: u64,
}

/// One positional kernel argument.
///
/// `Buffer` becomes a device pointer (`base + offset`). `Bytes` is passed by
/// value and must be exactly as wide as the kernel's parameter, which is how
/// runtime extents travel with a launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverArg<'a> {
    Buffer(BufferBinding),
    Bytes(&'a [u8]),
}

/// Parameter sizes of one kernel entry, in declaration order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EntrySignature {
    pub param_sizes: Vec<u32>,
}

/// A module the driver loaded, with the signature of every declared entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedModule {
    pub id: HandleId,
    pub entries: BTreeMap<String, EntrySignature>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuLaunchTiming {
    /// GPU start time from the start of the retired step, in microseconds.
    pub start_us: u64,
    /// GPU duration, truncated to microseconds for the per-entry counters.
    pub gpu_us: u64,
    /// GPU duration in nanoseconds, retaining the event's sub-microsecond precision.
    pub gpu_ns: u64,
}

/// The per-launch timestamp measurements for the last retired batch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuStepTiming {
    /// One slot for every retired launch. Missing pairs or unreadable events
    /// are `None`, preserving launch alignment rather than discarding a batch.
    pub launches: Vec<Option<GpuLaunchTiming>>,
    /// First launch start to final launch completion, including device idle
    /// gaps between launches, when both boundary events were recorded.
    pub wall_ns: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DriverCounters {
    pub module_loads: u64,
    pub module_releases: u64,
    pub buffer_allocations: u64,
    pub buffer_releases: u64,
    pub launches: u64,
    /// Batches of launches retired by a blocking call: one per flush, never
    /// one per launch. CUDA enqueues eagerly on the stream, so this counts
    /// the point where the host observed a batch finish, which is the
    /// quantity the other device runtimes report.
    pub command_submits: u64,
    /// Blocking host waits that retired at least one launch.
    pub blocking_waits: u64,
    /// Host monotonic nanoseconds spent in explicit CUDA synchronization and
    /// release calls that may block. This can cover more calls than
    /// `blocking_waits`, which counts only batches that retire launches.
    pub blocking_wait_ns: u64,
    /// Stream-ordered copies enqueued without retiring queued launches.
    pub async_writes: u64,
    /// Device-to-host copies enqueued without waiting for completion.
    pub async_reads: u64,
    /// Device-to-device copies into this driver's buffers, and the dependency
    /// latency measured around them.
    pub peer: PeerCopyStats,
}

/// What the driver reports about one loaded entry's compiled kernel, as
/// `cuFuncGetAttribute` reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FunctionAttributes {
    /// Registers per thread (`CU_FUNC_ATTRIBUTE_NUM_REGS`).
    pub registers: u32,
    /// Static shared memory in bytes (`CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`).
    pub static_shared_bytes: u32,
    /// Local memory in bytes per thread (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`).
    pub local_bytes: u32,
    /// Maximum threads per block for this kernel
    /// (`CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK`).
    pub max_threads_per_block: u32,
}

/// Injectable boundary shared by the system driver and the sequencing fake.
pub trait CudaDriver: Send {
    /// Enable or disable GPU timestamp collection.
    fn set_gpu_timing(&mut self, _enabled: bool) {}

    /// The ordinal bound by [`CudaDriver::bind`], once bound.
    fn bound_ordinal(&self) -> Option<u32> {
        None
    }

    /// Enumerate every device. Binds nothing.
    ///
    /// # Errors
    ///
    /// [`CudaErrorClass::Unavailable`] when there is no usable driver.
    fn discover(&mut self) -> CudaResult<Vec<CudaDeviceInfo>>;

    /// Retain the device's primary context and make it current. Exactly one
    /// device is bound per driver.
    ///
    /// # Errors
    ///
    /// [`CudaErrorClass::Unsupported`] when the device's compute capability is
    /// below [`MIN_COMPUTE_CAPABILITY`] (`sm_80`), an unknown ordinal, an
    /// already-bound driver, or a driver failure.
    fn bind(&mut self, ordinal: u32) -> CudaResult<()>;

    /// Load a PTX image and resolve every declared entry once, so a launch
    /// never pays for a name lookup.
    ///
    /// # Errors
    ///
    /// [`CudaErrorClass::Rejected`] when the driver refuses the image or a
    /// declared entry is missing.
    fn load_module(&mut self, image: &[u8], entries: &[String]) -> CudaResult<LoadedModule>;

    /// # Errors
    ///
    /// [`CudaErrorClass::OutOfMemory`] when the device cannot satisfy it.
    fn alloc(&mut self, bytes: u64) -> CudaResult<HandleId>;

    /// The driver's own account of device memory for the bound device:
    /// `(free, total)` bytes, as `cuMemGetInfo` reports them. Free memory is
    /// whatever no process holds, including processes outside this runtime.
    ///
    /// # Errors
    ///
    /// [`CudaErrorClass::UnsupportedNotYet`] for a driver that cannot report
    /// it, or a driver failure.
    fn memory_info(&mut self) -> CudaResult<(u64, u64)> {
        Err(CudaError::not_yet(
            "this CUDA driver cannot report free memory",
        ))
    }

    /// The compiled kernel's resource use for one loaded entry.
    ///
    /// # Errors
    ///
    /// [`CudaErrorClass::UnsupportedNotYet`] for a driver that cannot report
    /// it, [`CudaErrorClass::InvalidHandle`] for an unknown module, and
    /// [`CudaErrorClass::Rejected`] for an entry the module was not loaded
    /// with.
    fn function_attributes(
        &mut self,
        _module: HandleId,
        _entry: &str,
    ) -> CudaResult<FunctionAttributes> {
        Err(CudaError::not_yet(
            "this CUDA driver cannot report kernel attributes",
        ))
    }

    /// # Errors
    ///
    /// An unknown buffer or a range outside it.
    fn write(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> CudaResult<()>;

    /// Copy bytes into a live buffer without waiting on previously queued
    /// launches: the copy is ordered on the stream after work already enqueued
    /// and before work enqueued after it. The default is the blocking write; a
    /// driver whose write retires the queue must override this. The source is
    /// borrowed only for the call, so an override must retain or copy it before
    /// returning if the transfer uses it asynchronously.
    ///
    /// Source bytes are copied into driver-owned storage before this returns;
    /// the caller may immediately reuse its host slice.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::write`]: an unknown buffer or a range
    /// outside it.
    fn write_async(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> CudaResult<()> {
        self.write(id, offset, bytes)
    }

    /// Enqueue a device-to-host copy and return its completion token. A
    /// successful submission owns all host staging until `complete_readback`.
    ///
    /// # Errors
    ///
    /// An unknown buffer, a range outside it, or a driver without async reads.
    fn read_async(&mut self, _id: HandleId, _offset: u64, _len: u64) -> CudaResult<CudaTransferId> {
        Err(CudaError::not_yet(
            "asynchronous readback is unsupported by this CUDA driver",
        ))
    }

    /// Wait for one submitted readback and return its owned bytes. The token
    /// is consumed only on success, allowing a caller to retry a transient
    /// completion failure.
    ///
    /// # Errors
    ///
    /// [`CudaErrorClass::UnsupportedNotYet`] when asynchronous readback
    /// completion is unavailable.
    fn complete_readback(&mut self, _transfer: CudaTransferId) -> CudaResult<Vec<u8>> {
        Err(CudaError::not_yet(
            "asynchronous readback completion is unsupported by this CUDA driver",
        ))
    }

    /// Enqueue one launch. Never waits for the kernel.
    ///
    /// # Errors
    ///
    /// An unknown module or entry, or arguments that do not match the entry's
    /// signature.
    fn launch(
        &mut self,
        module: HandleId,
        entry: &str,
        args: &[DriverArg<'_>],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> CudaResult<()>;

    /// Where this driver's buffers live, for another driver's device-to-device
    /// copy: the bound device and its context. `None` before [`Self::bind`], and
    /// for a driver with no peer operations (the default).
    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        None
    }

    /// How bytes reach this driver's buffers from the driver at `peer`,
    /// enabling peer access when the hardware has it. A pair with no peer
    /// access answers [`PeerLinkClass::HostStaged`]; the default does too.
    /// Idempotent.
    ///
    /// # Errors
    ///
    /// A driver failure while probing or enabling the link.
    fn link_to_peer(&mut self, _peer: PeerEndpoint) -> CudaResult<PeerLinkClass> {
        Ok(PeerLinkClass::HostStaged)
    }

    /// Name `[offset, offset + len)` of a live buffer for a peer's copy.
    /// Enqueues nothing.
    ///
    /// # Errors
    ///
    /// An unknown buffer, a range outside it, or a driver with no peer
    /// operations ([`CudaErrorClass::UnsupportedNotYet`]).
    fn peer_source(&mut self, _id: HandleId, _offset: u64, _len: u64) -> CudaResult<PeerSource> {
        Err(no_peer_operations())
    }

    /// Record an event at the end of the stream. Never waits.
    ///
    /// # Errors
    ///
    /// A driver failure, or a driver with no peer operations.
    fn record_event(&mut self) -> CudaResult<StreamEvent> {
        Err(no_peer_operations())
    }

    /// Make the stream wait on the device for `event`, which any driver may
    /// have recorded. Never waits on the host.
    ///
    /// # Errors
    ///
    /// A driver failure, or a driver with no peer operations.
    fn wait_event(&mut self, _event: StreamEvent) -> CudaResult<()> {
        Err(no_peer_operations())
    }

    /// Return an event this driver recorded to its pool; every wait on it was
    /// already enqueued.
    fn release_event(&mut self, _event: StreamEvent) {}

    /// Enqueue a copy of `source` into a live buffer, ordered on this stream,
    /// after `after` when given (the dependency latency is timed from before
    /// that wait). A source on this driver's own context copies inside the
    /// device; any other is a peer copy. Never waits on the host.
    ///
    /// # Errors
    ///
    /// An unknown buffer, a range outside it, a driver failure, or a driver
    /// with no peer operations.
    fn copy_from_peer(
        &mut self,
        _id: HandleId,
        _offset: u64,
        _source: &PeerSource,
        _after: Option<StreamEvent>,
    ) -> CudaResult<()> {
        Err(no_peer_operations())
    }

    /// Range-limited readback; waits for every queued launch.
    ///
    /// # Errors
    ///
    /// An unknown buffer, a range outside it, or an asynchronous fault from a
    /// queued launch.
    fn read(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<Vec<u8>>;

    /// Wait for every queued launch.
    ///
    /// # Errors
    ///
    /// An asynchronous fault from a queued launch.
    fn sync(&mut self) -> CudaResult<()>;

    /// # Errors
    ///
    /// An unknown or already-released handle.
    fn release(&mut self, id: HandleId) -> CudaResult<()>;

    /// Zero the whole buffer `id`, stream-ordered after the launches already
    /// enqueued and before anything enqueued later. The buffer pool clears a
    /// buffer with this before parking it for reuse, so a reused allocation
    /// has defined contents — zeros — exactly like a fresh one.
    ///
    /// # Errors
    ///
    /// An unknown buffer or a driver failure.
    fn clear(&mut self, id: HandleId) -> CudaResult<()>;

    /// Zero the byte range `[offset, offset + len)` of buffer `id`,
    /// stream-ordered like [`Self::clear`].
    ///
    /// # Errors
    ///
    /// An unknown buffer, a range outside it, or a driver failure.
    fn clear_range(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<()>;

    fn counters(&self) -> DriverCounters;

    /// Start retaining batch boundary events for stream idle accounting.
    fn begin_stream_idle(&mut self) {}

    /// Release any retained boundary event.
    fn end_stream_idle(&mut self) {}

    /// Gap from the previous retired batch to the last retired batch.
    fn last_stream_gap_ns(&self) -> Option<u64> {
        None
    }

    /// `(start_us, gpu_us)` per launch retired by the last blocking call.
    ///
    /// Kept as a compatibility view for driver implementations that predate
    /// [`GpuStepTiming`]. New implementations should preserve missing slots
    /// through `last_step_gpu_timing`.
    fn last_step_gpu_times(&self) -> Vec<(u64, u64)> {
        Vec::new()
    }

    /// Per-launch timing from the last retired batch. The default adapts the
    /// legacy complete-only timing view; implementations that can observe
    /// partial timing should override this to retain one slot per launch.
    fn last_step_gpu_timing(&self) -> Option<GpuStepTiming> {
        let times = self.last_step_gpu_times();
        (!times.is_empty()).then(|| GpuStepTiming {
            launches: times
                .into_iter()
                .map(|(start_us, gpu_us)| {
                    Some(GpuLaunchTiming {
                        start_us,
                        gpu_us,
                        gpu_ns: gpu_us.saturating_mul(1_000),
                    })
                })
                .collect(),
            wall_ns: None,
        })
    }

    /// Whether CUDA timing events are currently usable, if probed.
    fn gpu_timer_available(&self) -> Option<bool> {
        None
    }
}

fn no_peer_operations() -> CudaError {
    CudaError::not_yet("this CUDA driver has no device-to-device copies")
}

/// Check a launch's arguments against the entry's signature and the live
/// buffers before anything is enqueued.
///
/// `buffer_len` resolves a handle to its allocation length, `None` for an
/// unknown or non-buffer handle. A `Buffer` argument must land on an 8-byte
/// pointer parameter, stay inside its allocation and sit at an offset that is a
/// multiple of [`BUFFER_BINDING_ALIGNMENT_BYTES`]; a `Bytes` argument must be
/// exactly the parameter's width. The alignment is refused here, before anything
/// is enqueued, because a misaligned access is an asynchronous device fault that
/// loses the context (and an emitted body may load 16 bytes at a time on the
/// strength of it). The allocation's own base is aligned by `cuMemAlloc`.
///
/// # Errors
///
/// [`CudaErrorClass::Rejected`] for arity, width, alignment, or range mismatches
/// and [`CudaErrorClass::InvalidHandle`] for an unknown buffer.
pub fn validate_launch_args(
    entry: &str,
    signature: &EntrySignature,
    args: &[DriverArg<'_>],
    buffer_len: impl Fn(HandleId) -> Option<u64>,
) -> CudaResult<()> {
    if args.len() != signature.param_sizes.len() {
        return Err(CudaError::new(
            CudaErrorClass::Rejected,
            format!(
                "entry `{entry}` takes {} parameters, the launch supplied {}",
                signature.param_sizes.len(),
                args.len()
            ),
        ));
    }
    for (index, (arg, &width)) in args.iter().zip(&signature.param_sizes).enumerate() {
        match arg {
            DriverArg::Buffer(binding) => {
                if width != 8 {
                    return Err(CudaError::new(
                        CudaErrorClass::Rejected,
                        format!(
                            "entry `{entry}` parameter {index} is {width} bytes wide, \
                             a buffer binds as an 8-byte pointer"
                        ),
                    )
                    .with_arg("parameter_index", index.to_string())
                    .with_arg("parameter_width_bytes", width.to_string()));
                }
                let len = buffer_len(binding.handle).ok_or_else(|| {
                    CudaError::new(
                        CudaErrorClass::InvalidHandle,
                        format!(
                            "entry `{entry}` parameter {index} names handle {} \
                             which is not a live buffer",
                            binding.handle.0
                        ),
                    )
                })?;
                if binding.offset % BUFFER_BINDING_ALIGNMENT_BYTES != 0 {
                    return Err(CudaError::new(
                        CudaErrorClass::Rejected,
                        format!(
                            "entry `{entry}` parameter {index}: binding offset {} is not a \
                             multiple of {BUFFER_BINDING_ALIGNMENT_BYTES} bytes",
                            binding.offset
                        ),
                    ));
                }
                let end = binding.offset.checked_add(binding.span).ok_or_else(|| {
                    CudaError::new(
                        CudaErrorClass::Rejected,
                        format!("entry `{entry}` parameter {index}: buffer binding overflows"),
                    )
                })?;
                if end > len {
                    return Err(CudaError::new(
                        CudaErrorClass::Rejected,
                        format!(
                            "entry `{entry}` parameter {index}: binding ends at {end}, \
                             the allocation is {len} bytes"
                        ),
                    ));
                }
            }
            DriverArg::Bytes(bytes) => {
                if u32::try_from(bytes.len()).ok() != Some(width) {
                    return Err(CudaError::new(
                        CudaErrorClass::Rejected,
                        format!(
                            "entry `{entry}` parameter {index} is {width} bytes wide, \
                             the launch supplied {} inline bytes",
                            bytes.len()
                        ),
                    )
                    .with_arg("parameter_index", index.to_string())
                    .with_arg("parameter_width_bytes", width.to_string())
                    .with_arg("supplied_inline_bytes", bytes.len().to_string()));
                }
            }
        }
    }
    Ok(())
}

/// Check a buffer range against its allocation. Overflow and out-of-range
/// views are errors, never clamped.
///
/// # Errors
///
/// [`CudaErrorClass::Rejected`] when the range leaves the allocation.
pub fn validate_range(what: &str, offset: u64, len: u64, allocation_len: u64) -> CudaResult<()> {
    match offset.checked_add(len) {
        Some(end) if end <= allocation_len => Ok(()),
        _ => Err(CudaError::new(
            CudaErrorClass::Rejected,
            format!("{what} range {offset}+{len} is outside the {allocation_len}-byte buffer"),
        )),
    }
}
