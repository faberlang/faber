//! Metal driver internals, separated from the product-host/session layer.
//!
//! This crate intentionally contains no mmap implementation. Mapped inputs are
//! represented by an opaque contract and fail closed until the core-norma fs
//! leaf supplies the mapping implementation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub mod runtime;
pub mod tensor_ops;
pub mod window_machine;
pub use runtime::{set_report_counters, MetalRuntime};
pub use tensor_ops::{parse_os_product_version_major, MetalTensorOps};
pub use window_machine::SamplingPoint;

pub const E_METAL_UNAVAILABLE: &str = "E_METAL_UNAVAILABLE";
pub const E_METAL_UNSUPPORTED: &str = "E_METAL_UNSUPPORTED";
/// A valid operation this driver does not implement yet. The runtime still
/// maps it like [`E_METAL_UNSUPPORTED`], because no Metal not-yet refusal
/// reaches `PKG001` today.
pub const E_METAL_UNSUPPORTED_NOT_YET: &str = "E_METAL_UNSUPPORTED_not_yet";
pub const E_METAL_INVALID_HANDLE: &str = "E_METAL_INVALID_HANDLE";
pub const E_METAL_DRIVER: &str = "E_METAL_DRIVER";
/// The driver refused a module's source (a shader compile, entry lookup or pipeline failure).
/// The device and every resident buffer are untouched, so the failure is recoverable.
pub const E_METAL_COMPILE: &str = "E_METAL_COMPILE";
pub const E_METAL_OUT_OF_MEMORY: &str = "E_METAL_OUT_OF_MEMORY";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalError {
    pub code: &'static str,
    pub message: String,
    pub retryable: bool,
}

impl MetalError {
    fn new(code: &'static str, message: impl Into<String>, retryable: bool) -> Self {
        Self {
            code,
            message: message.into(),
            retryable,
        }
    }

    /// A valid feature this crate has not implemented yet.
    fn not_yet(message: impl Into<String>) -> Self {
        Self::new(E_METAL_UNSUPPORTED_NOT_YET, message, false)
    }
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for MetalError {}
pub type MetalResult<T> = Result<T, MetalError>;

/// The smallest buffer the driver asks Metal for. `newBufferWithLength:0`
/// returns nil, so an empty tensor (a zero extent is a legal run-time shape)
/// is backed by one byte; the runtime keeps the logical length, and no kernel
/// is launched over an empty buffer.
#[cfg(any(test, target_os = "macos"))]
const MIN_BUFFER_BYTES: u64 = 1;

/// Turn a failed allocation into `E_METAL_OUT_OF_MEMORY`. A failed allocation
/// is a nil object: dropping it would release nil and abort the process
/// ("null reference produced"), so it is forgotten instead.
#[cfg(any(test, target_os = "macos"))]
fn require_allocation<T>(allocation: T, failed: bool) -> MetalResult<T> {
    if failed {
        std::mem::forget(allocation);
        Err(MetalError::new(
            E_METAL_OUT_OF_MEMORY,
            "Metal could not allocate the requested buffer",
            false,
        ))
    } else {
        Ok(allocation)
    }
}

#[cfg(any(test, target_os = "macos"))]
fn require_contents<T>(contents: *mut T) -> MetalResult<*mut T> {
    if contents.is_null() {
        Err(MetalError::new(
            E_METAL_OUT_OF_MEMORY,
            "Metal buffer contents are unavailable",
            false,
        ))
    } else {
        Ok(contents)
    }
}

/// One enumerated Metal device, with the probed capability and memory facts
/// admission reads (donor pattern: `hosts` `MetalPhysicalDevice`, the
/// `physical_discovery_test.rs` probe). The report's enumeration order is
/// the locator; identity is the stable registry id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalDeviceInfo {
    pub name: String,
    pub registry_id: u64,
    /// `recommendedMaxWorkingSetSize` bytes (unified memory has no
    /// nvidia-smi-style tool report).
    pub api_total_bytes: u64,
    /// `MTLDevice.maxThreadsPerThreadgroup` width — the device-level
    /// threadgroup ceiling (the launch-time reject stays on the pipeline).
    pub max_threads_per_workgroup: u32,
    /// `MTLDevice.maxThreadgroupMemoryLength` (Metal has no opt-in tier).
    pub workgroup_shared_memory_min_bytes: u32,
    /// Same as min: Metal exposes one threadgroup-memory ceiling.
    pub workgroup_shared_memory_max_bytes: u32,
    /// Apple GPU simdgroup width (no device-level query; 32 on Apple Silicon).
    pub collective_width: u32,
    /// `MTLDevice.hasUnifiedMemory`.
    pub unified_memory: bool,
    /// Probed macOS major version (`kern.osproductversion`), or `0` if unprobed.
    pub macos_major: u32,
    /// Highest supported `MTLGPUFamilyApple*` number (e.g. `7`..`10`), or `0` if none/unprobed.
    pub apple_gpu_family: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetalEnvReport {
    pub devices: Vec<MetalDeviceInfo>,
    pub framework_paths: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DriverCounters {
    pub module_loads: u64,
    pub module_releases: u64,
    pub buffer_allocations: u64,
    pub staging_allocations: u64,
    pub buffer_releases: u64,
    /// Whole-buffer clears: the host fill through `clear` and the blit fill
    /// through `clear_on_device`. The buffer pool's lazy clear pays these on
    /// a dirty take, not on release.
    pub clears: u64,
    pub launches: u64,
    pub command_submits: u64,
    pub blocking_waits: u64,
    /// Wall nanoseconds the host spent blocked in `waitUntilCompleted`,
    /// including the window rotations that free sample storage mid-step.
    pub blocking_wait_ns: u64,
    /// GPU nanoseconds of completed command buffers (the command buffer's own
    /// start/end timestamps).
    pub gpu_busy_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct HandleId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleKind {
    Module,
    Buffer,
}

/// Registry records opaque ids and kind only; it never owns tensor payloads.
#[derive(Debug, Default)]
pub struct HandleRegistry {
    entries: BTreeMap<HandleId, HandleKind>,
    next: u64,
}

impl HandleRegistry {
    /// Insert a new handle of `kind` and return its freshly allocated id.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_DRIVER` when the handle id space is exhausted.
    pub fn insert(&mut self, kind: HandleKind) -> MetalResult<HandleId> {
        self.next = self.next.checked_add(1).ok_or_else(|| {
            MetalError::new(E_METAL_DRIVER, "Metal handle id space exhausted", false)
        })?;
        let id = HandleId(self.next);
        self.entries.insert(id, kind);
        Ok(id)
    }
    /// Check that `id` is a live handle of `expected` kind.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_INVALID_HANDLE` when `id` is unknown or its stored kind
    /// differs from `expected`.
    pub fn require(&self, id: HandleId, expected: HandleKind) -> MetalResult<()> {
        match self.entries.get(&id) {
            Some(kind) if *kind == expected => Ok(()),
            _ => Err(MetalError::new(
                E_METAL_INVALID_HANDLE,
                format!("unknown or wrong-kind handle {}", id.0),
                false,
            )),
        }
    }
    /// Remove `id` and return the kind it was registered under.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_INVALID_HANDLE` when `id` is not registered.
    pub fn release(&mut self, id: HandleId) -> MetalResult<HandleKind> {
        self.entries.remove(&id).ok_or_else(|| {
            MetalError::new(
                E_METAL_INVALID_HANDLE,
                format!("unknown handle {}", id.0),
                false,
            )
        })
    }
    pub fn live_count(&self) -> usize {
        self.entries.len()
    }
}

/// A view of one allocation handed to a kernel: `offset` bytes into `handle`,
/// `span` bytes long.
///
/// `span` is validated for composition only: [`validate_binding`] checks on
/// the CPU, before any encoder is touched, that `offset + span` stays inside
/// the allocation. That is a composition check, not an encode-time isolation bound.
/// Encoding binds `offset` alone (`set_buffer` takes no length), so the kernel
/// sees the allocation remainder from `offset`, not `span` bytes. Nothing here
/// bounds what the device reads or writes past `span`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferBinding {
    pub handle: HandleId,
    pub offset: u64,
    pub span: u64,
}

/// One positional Metal kernel argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverArg<'a> {
    Buffer(BufferBinding),
    Bytes(&'a [u8]),
}

/// Validate a composed view against its allocation before any encoder is
/// touched. Overflow and out-of-range views are errors, never clamped.
///
/// This is a CPU-side composition check, not an encode-time isolation bound:
/// it proves the requested `offset + span` fits the allocation, and the
/// encoder then binds `offset` only, so `span` is not enforced at encode. A
/// view that passes here is not confined to its `span` on the device.
///
/// # Errors
///
/// Returns `E_METAL_DRIVER` when `offset + span` overflows or the binding ends
/// past `allocation_len`.
pub fn validate_binding(binding: BufferBinding, allocation_len: u64) -> MetalResult<()> {
    let end = binding
        .offset
        .checked_add(binding.span)
        .ok_or_else(|| MetalError::new(E_METAL_DRIVER, "buffer binding range overflows", false))?;
    if end > allocation_len {
        return Err(MetalError::new(
            E_METAL_DRIVER,
            format!("buffer binding ends at {end}, allocation is {allocation_len} bytes"),
            false,
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedRegion {
    _private: (),
}

/// Injectable boundary shared by the platform driver and sequencing fake.
pub trait MetalDriver: Send {
    /// Registry identity selected when this driver was opened, when already bound.
    fn selected_registry_id(&self) -> Option<u64> {
        None
    }
    /// Enumerate every Metal device the driver can see.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_UNAVAILABLE` when no Metal device is enumerated.
    fn discover(&mut self) -> MetalResult<MetalEnvReport>;
    /// Compile MSL `source` and register it as a module handle.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_DRIVER` when `source` is not UTF-8, has no `kernel void`
    /// entry, fails to compile, or a compute pipeline cannot be created for an
    /// entry; also when the handle id space is exhausted.
    fn load_module(&mut self, source: &[u8]) -> MetalResult<HandleId>;
    /// Allocate `bytes` of device memory and register it as a buffer handle.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_OUT_OF_MEMORY` when the device cannot allocate the
    /// buffer, and `E_METAL_DRIVER` when `bytes` exceeds `u64` or the handle id
    /// space is exhausted.
    fn alloc(&mut self, bytes: usize) -> MetalResult<HandleId>;
    /// Write `bytes` into the buffer `id` at `offset`.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_INVALID_HANDLE` when `id` is not a live buffer,
    /// `E_METAL_DRIVER` when the write range falls outside the buffer or the
    /// driver cannot commit pending commands, and `E_METAL_OUT_OF_MEMORY` when
    /// the buffer contents are unavailable.
    fn write(&mut self, id: HandleId, offset: usize, bytes: &[u8]) -> MetalResult<()>;
    /// Encode a dispatch of `entry` in `module` over `grid` with `block` threads.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_INVALID_HANDLE` when `module` or a buffer argument is
    /// not a live handle, and `E_METAL_DRIVER` when `grid` or `block` contains
    /// a zero, `entry` is not UTF-8 or is unknown, the threadgroup volume
    /// exceeds the pipeline limit, or a buffer binding is invalid.
    fn launch(
        &mut self,
        module: HandleId,
        entry: &[u8],
        args: &[DriverArg<'_>],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> MetalResult<()>;

    /// Encode an ordered same-entry batch. `encoded` is the successful prefix
    /// length even when a later share fails; earlier dispatches stay pending.
    /// The default preserves ordinary launch behavior for non-batching drivers.
    ///
    /// # Errors
    ///
    /// As [`Self::launch`] for the first share that fails
    /// (`E_METAL_INVALID_HANDLE` when `module` or a buffer argument is not a
    /// live handle, `E_METAL_DRIVER` for a zero grid or block, an unknown or
    /// non-UTF-8 `entry`, a threadgroup volume over the pipeline limit, or an
    /// invalid buffer binding); the shares encoded before it stay pending.
    #[allow(clippy::too_many_arguments)]
    fn launch_same_entry(
        &mut self,
        module: HandleId,
        entry: &[u8],
        args: &[DriverArg<'_>],
        range_arg: usize,
        block: [u32; 3],
        shares: &[radix_device_core::runtime::ShareLaunch],
        encoded: &mut usize,
    ) -> MetalResult<()> {
        *encoded = 0;
        for share in shares {
            let share_args: Vec<DriverArg<'_>> = args
                .iter()
                .enumerate()
                .map(|(index, arg)| {
                    if index == range_arg {
                        DriverArg::Bytes(&share.range)
                    } else {
                        *arg
                    }
                })
                .collect();
            self.launch(module, entry, &share_args, share.grid, block)?;
            *encoded += 1;
        }
        Ok(())
    }

    /// Read `len` bytes from `offset` in the buffer `id`.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_INVALID_HANDLE` when `id` is not a live buffer,
    /// `E_METAL_DRIVER` when the read range falls outside the buffer or the
    /// driver cannot commit pending commands, and `E_METAL_OUT_OF_MEMORY` when
    /// the buffer contents are unavailable.
    fn read(&mut self, id: HandleId, offset: usize, len: usize) -> MetalResult<Vec<u8>>;
    /// Write `bytes` into the buffer `id` at `offset` in stream order: the
    /// bytes land after every command already encoded and before every launch
    /// encoded afterwards, without committing pending work or waiting. The
    /// default is the plain [`Self::write`].
    ///
    /// # Errors
    ///
    /// As [`Self::write`].
    fn write_async(&mut self, id: HandleId, offset: usize, bytes: &[u8]) -> MetalResult<()> {
        self.write(id, offset, bytes)
    }
    /// Submit pending commands without waiting where supported.
    ///
    /// # Errors
    ///
    /// Submission failures.
    fn submit(&mut self) -> MetalResult<()> {
        self.sync()
    }
    /// Commit and wait for pending commands.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_DRIVER` when the pending command buffer does not
    /// complete.
    fn sync(&mut self) -> MetalResult<()>;
    /// Release the module or buffer `id`. A buffer that open or in-flight
    /// work still names is retired behind a fence and reclaimed
    /// asynchronously once that work completes; release never commits or
    /// waits.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_INVALID_HANDLE` when `id` is not a live handle.
    fn release(&mut self, id: HandleId) -> MetalResult<()>;
    /// Zero the whole buffer `id`, ordered after the launches already encoded
    /// and before anything encoded later. The buffer pool clears a buffer
    /// with this before parking it for reuse, so a reused allocation reads
    /// exactly like a fresh one: zeros until a kernel or a host write fills
    /// it.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_INVALID_HANDLE` when `id` is not a live buffer and
    /// `E_METAL_DRIVER` when the fill cannot be encoded.
    fn clear(&mut self, id: HandleId) -> MetalResult<()>;
    /// Zero the byte range `[offset, offset + len)` of buffer `id`, ordered
    /// after the launches already encoded and before anything encoded later.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_INVALID_HANDLE` when `id` is not a live buffer,
    /// `E_METAL_DRIVER` when the range is outside it, and `E_METAL_DRIVER`
    /// when the fill cannot be encoded.
    fn clear_range(&mut self, id: HandleId, offset: usize, len: usize) -> MetalResult<()>;
    /// Zero the buffer `id` on the device, ordered after anything encoded
    /// before it: a fresh allocation that must read as zeros, with no host
    /// pass over its pages. A later host access orders after the fill as it
    /// does after a launch. The default is [`Self::clear`].
    ///
    /// # Errors
    ///
    /// As [`Self::clear`].
    fn clear_on_device(&mut self, id: HandleId) -> MetalResult<()> {
        self.clear(id)
    }
    /// Wrap a mapped host region as a driver handle.
    ///
    /// # Errors
    ///
    /// Always returns `E_METAL_UNSUPPORTED_NOT_YET`: mapped regions are
    /// unavailable until the core-norma fs leaf lands.
    fn wrap_mapped(&mut self, _region: &MappedRegion) -> MetalResult<HandleId> {
        Err(MetalError::not_yet(
            "mapped regions are unavailable until the core-norma fs leaf lands",
        ))
    }
    fn counters(&self) -> DriverCounters;

    /// Cumulative compilation sub-windows, if the driver observes them.
    fn module_compile_timing(&self) -> radix_device_core::runtime::ModuleCompileTiming {
        radix_device_core::runtime::ModuleCompileTiming::default()
    }
    /// `(start_us, gpu_us)` per launch of the last committed step, in
    /// device-clock microseconds, starts normalized so the first launch of the
    /// step reports 0; empty until a step commits or when the driver has no
    /// timestamp support. A step longer than the sample capacity is split into
    /// windows that are committed without a wait, so every launch is timed and
    /// no host wait is added: the timestamps are read back only at the commit
    /// point that already waits.
    fn last_step_gpu_times(&self) -> Vec<(u64, u64)> {
        Vec::new()
    }
    /// GPU nanoseconds of every completed command buffer, when the driver can
    /// read the device clock; 0 otherwise.
    fn gpu_busy_ns(&self) -> u64 {
        0
    }
    fn gpu_timer_available(&self) -> Option<bool> {
        None
    }
    fn gpu_sample_launch_capacity(&self) -> Option<u64> {
        None
    }
    /// Ask the driver to time every launch on the GPU (see
    /// [`MetalDriver::last_step_gpu_times`]). Per-launch timing is diagnostic:
    /// it costs a counter-sample attachment on every encoder and a second GPU
    /// round trip at every host observation point, so a driver keeps it off
    /// until a caller that reports it (run statistics) asks. Takes effect for
    /// launches encoded after the call; a driver with no timestamp support
    /// ignores it.
    fn set_gpu_timing(&mut self, _enabled: bool) {}
}

/// An owned argument recorded by [`FakeMetalDriver`] for launch assertions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FakeLaunchArg {
    Buffer,
    Bytes(Vec<u8>),
}

#[derive(Default)]
struct FakeBuffer {
    bytes: Vec<u8>,
}

/// Sequencing fake used to prove validation, handle lifetime, and sync rules.
#[derive(Default)]
pub struct FakeMetalDriver {
    handles: HandleRegistry,
    modules: BTreeMap<HandleId, BTreeSet<Vec<u8>>>,
    buffers: BTreeMap<HandleId, FakeBuffer>,
    report: MetalEnvReport,
    counters: DriverCounters,
    last_step_gpu_times: Vec<(u64, u64)>,
    gpu_timer_available: Option<bool>,
    pending: bool,
    submitted: u64,
    submission_events: u64,
    launch_wait: std::time::Duration,
    /// Test knob: every whole-buffer `clear` fails until cleared again.
    fail_clears: bool,
    gpu_timing: bool,
    gpu_timing_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    launch_capture: Option<std::sync::Arc<std::sync::Mutex<Vec<Vec<FakeLaunchArg>>>>>,
    /// Test knob: while the shared flag is set, every launch fails as a fatal driver error.
    fail_launches: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl FakeMetalDriver {
    pub fn with_devices(devices: Vec<MetalDeviceInfo>) -> Self {
        Self {
            report: MetalEnvReport {
                devices,
                ..MetalEnvReport::default()
            },
            ..Self::default()
        }
    }
    pub fn live_handles(&self) -> usize {
        self.handles.live_count()
    }
    pub fn has_pending_commands(&self) -> bool {
        self.pending
    }
    /// Number of command buffers submitted, including those not yet waited on.
    pub fn submission_events(&self) -> u64 {
        self.submission_events
    }
    /// Whether a caller asked this driver to time launches
    /// ([`MetalDriver::set_gpu_timing`]).
    pub fn gpu_timing_requested(&self) -> bool {
        self.gpu_timing
    }
    /// Test knob: mirror the timing request into `flag`, for a test that cannot
    /// reach the driver once a registry owns it.
    pub fn mirror_gpu_timing_request(
        &mut self,
        flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        self.gpu_timing_flag = Some(flag);
    }
    /// Test knob: report `times` as the last committed step's GPU timings.
    pub fn set_last_step_gpu_times(&mut self, times: Vec<(u64, u64)>) {
        if !times.is_empty() {
            self.gpu_timer_available = Some(true);
        }
        self.last_step_gpu_times = times;
    }
    pub fn set_gpu_timer_available(&mut self, available: Option<bool>) {
        self.gpu_timer_available = available;
    }
    /// Test knob: every launch blocks the host for `wait` and counts it as
    /// blocking-wait time, the way the system driver's mid-launch commit does.
    pub fn set_launch_wait(&mut self, wait: std::time::Duration) {
        self.launch_wait = wait;
    }
    /// Capture each launch's positional arguments for behavioral assertions.
    /// Buffers are represented by `Buffer`; inline byte arguments retain their contents.
    pub fn capture_launches(
        &mut self,
        capture: std::sync::Arc<std::sync::Mutex<Vec<Vec<FakeLaunchArg>>>>,
    ) {
        self.launch_capture = Some(capture);
    }

    /// Test knob: every whole-buffer `clear` fails, as a driver refusing the
    /// fill, until [`Self::set_fail_clears`] clears the knob again.
    pub fn set_fail_clears(&mut self, fail: bool) {
        self.fail_clears = fail;
    }
    /// Test knob: mirror a shared flag that makes every launch fail as a fatal
    /// driver error, for a test that cannot reach the driver once a registry
    /// owns it.
    pub fn mirror_fail_launches(&mut self, flag: std::sync::Arc<std::sync::atomic::AtomicBool>) {
        self.fail_launches = Some(flag);
    }
}

impl MetalDriver for FakeMetalDriver {
    fn discover(&mut self) -> MetalResult<MetalEnvReport> {
        Ok(self.report.clone())
    }
    fn load_module(&mut self, source: &[u8]) -> MetalResult<HandleId> {
        let (text, entries) = msl_source_and_entries(source)?;
        // A real MSL compile stops at an `#error` directive; the fake models that refusal.
        if text
            .lines()
            .any(|line| line.trim_start().starts_with("#error"))
        {
            return Err(MetalError::new(
                E_METAL_COMPILE,
                "MSL compile failed: #error",
                false,
            ));
        }
        let id = self.handles.insert(HandleKind::Module)?;
        let entries = entries.into_iter().map(String::into_bytes).collect();
        self.modules.insert(id, entries);
        self.counters.module_loads += 1;
        Ok(id)
    }
    fn alloc(&mut self, bytes: usize) -> MetalResult<HandleId> {
        let id = self.handles.insert(HandleKind::Buffer)?;
        self.buffers.insert(
            id,
            FakeBuffer {
                bytes: vec![0; bytes],
            },
        );
        self.counters.buffer_allocations += 1;
        Ok(id)
    }
    fn write(&mut self, id: HandleId, offset: usize, bytes: &[u8]) -> MetalResult<()> {
        self.handles.require(id, HandleKind::Buffer)?;
        let buffer = self.buffers.get_mut(&id).ok_or_else(|| {
            MetalError::new(E_METAL_INVALID_HANDLE, "buffer storage missing", false)
        })?;
        let end = offset
            .checked_add(bytes.len())
            .filter(|end| *end <= buffer.bytes.len())
            .ok_or_else(|| {
                MetalError::new(E_METAL_DRIVER, "write range is outside the buffer", false)
            })?;
        buffer.bytes[offset..end].copy_from_slice(bytes);
        Ok(())
    }
    fn launch(
        &mut self,
        module: HandleId,
        entry: &[u8],
        args: &[DriverArg<'_>],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> MetalResult<()> {
        self.handles.require(module, HandleKind::Module)?;
        if self
            .fail_launches
            .as_ref()
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::SeqCst))
        {
            return Err(MetalError::new(
                E_METAL_DRIVER,
                "launch failed (test knob)",
                false,
            ));
        }
        if !self.launch_wait.is_zero() {
            std::thread::sleep(self.launch_wait);
            self.counters.blocking_wait_ns +=
                u64::try_from(self.launch_wait.as_nanos()).unwrap_or(u64::MAX);
        }
        if grid.contains(&0) || block.contains(&0) {
            return Err(MetalError::new(
                E_METAL_DRIVER,
                "grid and block dimensions must be non-zero",
                false,
            ));
        }
        if !self
            .modules
            .get(&module)
            .is_some_and(|entries| entries.contains(entry))
        {
            return Err(MetalError::new(
                E_METAL_DRIVER,
                "unknown module entry point",
                false,
            ));
        }
        for arg in args {
            if let DriverArg::Buffer(binding) = arg {
                self.handles.require(binding.handle, HandleKind::Buffer)?;
                let len = self
                    .buffers
                    .get(&binding.handle)
                    .ok_or_else(|| {
                        MetalError::new(E_METAL_INVALID_HANDLE, "buffer storage missing", false)
                    })?
                    .bytes
                    .len() as u64;
                validate_binding(*binding, len)?;
            }
        }
        if let Some(capture) = &self.launch_capture {
            let captured = args
                .iter()
                .map(|arg| match arg {
                    DriverArg::Buffer(_) => FakeLaunchArg::Buffer,
                    DriverArg::Bytes(bytes) => FakeLaunchArg::Bytes(bytes.to_vec()),
                })
                .collect();
            if let Ok(mut launches) = capture.lock() {
                launches.push(captured);
            }
        }
        self.pending = true;
        self.counters.launches += 1;
        Ok(())
    }
    fn read(&mut self, id: HandleId, offset: usize, len: usize) -> MetalResult<Vec<u8>> {
        self.sync()?;
        self.handles.require(id, HandleKind::Buffer)?;
        let bytes = &self
            .buffers
            .get(&id)
            .ok_or_else(|| {
                MetalError::new(E_METAL_INVALID_HANDLE, "buffer storage missing", false)
            })?
            .bytes;
        let end = offset
            .checked_add(len)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| {
                MetalError::new(E_METAL_DRIVER, "read range is outside the buffer", false)
            })?;
        Ok(bytes[offset..end].to_vec())
    }
    fn submit(&mut self) -> MetalResult<()> {
        if self.pending {
            self.pending = false;
            self.submitted += 1;
            self.submission_events += 1;
        }
        Ok(())
    }
    fn sync(&mut self) -> MetalResult<()> {
        self.submit()?;
        if self.submitted > 0 {
            self.counters.command_submits += self.submitted;
            self.submitted = 0;
            self.counters.blocking_waits += 1;
        }
        Ok(())
    }
    fn release(&mut self, id: HandleId) -> MetalResult<()> {
        // Fake handles are released immediately; no driver buffer needs retirement.
        match self.handles.release(id)? {
            HandleKind::Module => {
                self.modules.remove(&id);
                self.counters.module_releases += 1;
            }
            HandleKind::Buffer => {
                self.buffers.remove(&id);
                self.counters.buffer_releases += 1;
            }
        }
        Ok(())
    }
    fn clear(&mut self, id: HandleId) -> MetalResult<()> {
        self.counters.clears += 1;
        if self.fail_clears {
            return Err(MetalError::new(
                E_METAL_DRIVER,
                "clear failed (test knob)",
                false,
            ));
        }
        self.handles.require(id, HandleKind::Buffer)?;
        let len = self
            .buffers
            .get(&id)
            .ok_or_else(|| {
                MetalError::new(E_METAL_INVALID_HANDLE, "buffer storage missing", false)
            })?
            .bytes
            .len();
        self.clear_range(id, 0, len)
    }
    fn clear_range(&mut self, id: HandleId, offset: usize, len: usize) -> MetalResult<()> {
        self.handles.require(id, HandleKind::Buffer)?;
        let buffer = self.buffers.get_mut(&id).ok_or_else(|| {
            MetalError::new(E_METAL_INVALID_HANDLE, "buffer storage missing", false)
        })?;
        let end = offset
            .checked_add(len)
            .filter(|end| *end <= buffer.bytes.len())
            .ok_or_else(|| {
                MetalError::new(E_METAL_DRIVER, "clear range is outside the buffer", false)
            })?;
        buffer.bytes[offset..end].fill(0);
        Ok(())
    }
    fn counters(&self) -> DriverCounters {
        self.counters.clone()
    }
    fn last_step_gpu_times(&self) -> Vec<(u64, u64)> {
        self.last_step_gpu_times.clone()
    }
    fn gpu_timer_available(&self) -> Option<bool> {
        self.gpu_timer_available
    }
    fn set_gpu_timing(&mut self, enabled: bool) {
        self.gpu_timing = enabled;
        if let Some(flag) = &self.gpu_timing_flag {
            flag.store(enabled, std::sync::atomic::Ordering::SeqCst);
        }
    }
    fn gpu_sample_launch_capacity(&self) -> Option<u64> {
        Some(GPU_SAMPLE_LAUNCH_CAPACITY)
    }
}

/// Real Metal API availability report. Enumeration preserves every device;
/// selection is made by the caller using the stable registry id. Every row
/// carries its probed capability and memory facts — admission reads exactly
/// this report, so it must never describe a device it did not probe.
#[cfg(target_os = "macos")]
pub fn system_devices() -> Vec<MetalDeviceInfo> {
    let macos_major = probe_macos_major();
    autoreleasepool(|| {
        metal::Device::all()
            .iter()
            .map(|device| {
                let shared = mtl_nsuinteger_as_u32(device.max_threadgroup_memory_length());
                let apple_gpu_family = probe_apple_gpu_family(device);
                MetalDeviceInfo {
                    name: device.name().to_owned(),
                    registry_id: device.registry_id(),
                    api_total_bytes: device.recommended_max_working_set_size(),
                    max_threads_per_workgroup: mtl_nsuinteger_as_u32(
                        device.max_threads_per_threadgroup().width,
                    ),
                    workgroup_shared_memory_min_bytes: shared,
                    workgroup_shared_memory_max_bytes: shared,
                    collective_width: METAL_COLLECTIVE_WIDTH,
                    unified_memory: device.has_unified_memory(),
                    macos_major,
                    apple_gpu_family,
                }
            })
            .collect()
    })
}

#[cfg(target_os = "macos")]
fn probe_macos_major() -> u32 {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut buf = [0u8; 64];
    let mut len = buf.len();
    let status = unsafe {
        sysctlbyname(
            c"kern.osproductversion".as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    if status != 0 || len == 0 {
        return 0;
    }
    let slice = &buf[..len.min(buf.len())];
    let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    std::str::from_utf8(&slice[..nul])
        .map(tensor_ops::parse_os_product_version_major)
        .unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn probe_apple_gpu_family(device: &metal::DeviceRef) -> u32 {
    use metal::objc::{sel, sel_impl};
    // MTLGPUFamilyApple7..10 raw NSInteger values: 1007..1010.
    for (family, raw) in [(10_u32, 1010_isize), (9, 1009), (8, 1008), (7, 1007)] {
        // The objc 0.2 `msg_send!` macro tests a `cargo-clippy` cfg that rustc does not know.
        #[allow(unexpected_cfgs)]
        let supported: bool = unsafe { metal::objc::msg_send![device, supportsFamily: raw] };
        if supported {
            return family;
        }
    }
    0
}

#[cfg(target_os = "macos")]
fn set_msl_4_language_version(options: &metal::CompileOptionsRef) {
    use metal::objc::{sel, sel_impl};
    // MTLLanguageVersion4_0 = (4 << 16) | 0 = 0x40000.
    const MTL_LANGUAGE_VERSION_4_0: usize = 0x40000;
    // The objc 0.2 `msg_send!` macro tests a `cargo-clippy` cfg that rustc does not know.
    #[allow(unexpected_cfgs)]
    unsafe {
        let _: () = metal::objc::msg_send![options, setLanguageVersion: MTL_LANGUAGE_VERSION_4_0];
    }
}

/// Apple GPU simdgroup width. Metal has no device-level query analogous to
/// CUDA `CU_DEVICE_ATTRIBUTE_WARP_SIZE`; simdgroups are 32 threads.
#[cfg(target_os = "macos")]
use metal::foreign_types::ForeignType;
#[cfg(target_os = "macos")]
use metal::objc::rc::autoreleasepool;

#[cfg(target_os = "macos")]
const METAL_COLLECTIVE_WIDTH: u32 = 32;

/// Validate a host write range against a buffer length before any bytes move.
/// Overflow and out-of-range writes are errors, never clamped.
///
/// # Errors
///
/// Returns `E_METAL_DRIVER` when `offset + bytes` overflows or ends past
/// `length`.
#[cfg(target_os = "macos")]
fn checked_write_range(length: u64, offset: usize, bytes: usize) -> MetalResult<()> {
    offset
        .checked_add(bytes)
        .filter(|end| *end as u64 <= length)
        .ok_or_else(|| {
            MetalError::new(E_METAL_DRIVER, "write range is outside the buffer", false)
        })?;
    Ok(())
}

#[cfg(target_os = "macos")]
fn mtl_nsuinteger_as_u32(value: metal::NSUInteger) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

#[cfg(target_os = "macos")]
struct MetalModule {
    pipelines: BTreeMap<String, metal::ComputePipelineState>,
}

#[cfg(target_os = "macos")]
struct MetalBufferSlot {
    buffer: metal::Buffer,
}

/// A released buffer the GPU may still name, held until its fence — the
/// newest command buffer that can reference it — completes. The queue is
/// serial, so once that command buffer finished, every earlier one did too
/// and nothing names the buffer any more. `None` fences a buffer no open or
/// in-flight command buffer can reference: reclaimable at once.
#[cfg(target_os = "macos")]
struct RetiredBuffer {
    _slot: MetalBufferSlot,
    fence: Option<metal::CommandBuffer>,
}

#[cfg(target_os = "macos")]
impl RetiredBuffer {
    /// Whether the fence finished (or never existed), so the slot can drop.
    fn reclaimable(&self) -> bool {
        self.fence.as_ref().is_none_or(command_buffer_finished)
    }
}

// Chunks remain writable beyond their bump offset even while earlier blits run.
#[cfg(target_os = "macos")]
const STAGING_CHUNK_BYTES: u64 = 4 * 1024 * 1024;

#[cfg(target_os = "macos")]
struct StagingChunk {
    buffer: metal::Buffer,
    used: u64,
    last_fence: Option<metal::CommandBuffer>,
    dedicated: bool,
}

#[cfg(target_os = "macos")]
#[derive(Default)]
struct StagingRing {
    chunks: Vec<StagingChunk>,
}

#[cfg(target_os = "macos")]
impl StagingRing {
    fn reserve(
        &mut self,
        device: &metal::Device,
        len: u64,
        counters: &mut DriverCounters,
    ) -> MetalResult<(usize, u64)> {
        if len <= STAGING_CHUNK_BYTES {
            for (index, chunk) in self.chunks.iter_mut().enumerate() {
                if chunk.dedicated {
                    continue;
                }
                let offset = (chunk.used + 15) & !15;
                if offset <= STAGING_CHUNK_BYTES - len {
                    chunk.used = offset + len;
                    return Ok((index, offset));
                }
            }
        }
        let dedicated = len > STAGING_CHUNK_BYTES;
        let buffer = autoreleasepool(|| {
            let buffer = device.new_buffer(
                if dedicated { len } else { STAGING_CHUNK_BYTES },
                metal::MTLResourceOptions::StorageModeShared,
            );
            let failed = buffer.as_ptr().is_null();
            require_allocation(buffer, failed)
        })?;
        counters.staging_allocations += 1;
        self.chunks.push(StagingChunk {
            buffer,
            used: len,
            last_fence: None,
            dedicated,
        });
        Ok((self.chunks.len() - 1, 0))
    }

    fn reset_terminal(&mut self) {
        self.chunks.retain_mut(|chunk| {
            if chunk
                .last_fence
                .as_ref()
                .is_none_or(command_buffer_finished)
            {
                if chunk.dedicated {
                    return false;
                }
                chunk.used = 0;
                chunk.last_fence = None;
            }
            true
        });
    }

    fn reset_all(&mut self) {
        self.chunks.retain_mut(|chunk| {
            if chunk.dedicated {
                return false;
            }
            chunk.used = 0;
            chunk.last_fence = None;
            true
        });
    }
}

/// Whether a command buffer status is terminal: the buffer completed or
/// failed, so the GPU no longer names anything its encoders bound.
#[cfg(target_os = "macos")]
fn command_buffer_status_is_terminal(status: metal::MTLCommandBufferStatus) -> bool {
    matches!(
        status,
        metal::MTLCommandBufferStatus::Completed | metal::MTLCommandBufferStatus::Error
    )
}

/// Whether a fence command buffer has finished, making the storage it held
/// reclaimable.
#[cfg(target_os = "macos")]
fn command_buffer_finished(command_buffer: &metal::CommandBuffer) -> bool {
    command_buffer_status_is_terminal(command_buffer.status())
}

/// The Metal counter set that carries per-command GPU timestamps.
#[cfg(target_os = "macos")]
const TIMESTAMP_COUNTER_SET: &str = "timestampCommon";

/// Legacy name of that same counter set, for devices that do not publish the
/// common set.
#[cfg(target_os = "macos")]
const LEGACY_TIMESTAMP_COUNTER_SET: &str = "timestamp";

/// Maximum launches sampled in one command buffer (one window). A longer step
/// is committed as several windows without a host wait.
pub const GPU_SAMPLE_LAUNCH_CAPACITY: u64 = 1024;

/// Launches an untimed window holds before it is committed without a wait. A
/// host encoding a long chain before reading one result would otherwise leave the
/// GPU idle until the read: committing every 256 launches keeps the GPU active
/// while encoding without splitting a deep model step into dozens of command
/// buffers. Timed windows keep `GPU_SAMPLE_LAUNCH_CAPACITY` (few sample buffers).
pub const UNTIMED_WINDOW_LAUNCHES: u64 = 256;

#[cfg(all(test, target_os = "macos"))]
use window_machine::launch_times_from_samples;
#[cfg(target_os = "macos")]
use window_machine::{
    CommitOutcome, OpenWindow, SealedWindow, SettledBatch, WindowConfig, WindowMachine, WindowOps,
};

/// One window's timestamp storage: the counter sample buffer the encoders
/// write, and a shared buffer it is resolved into. Apple GPUs keep stage
/// samples in a form only a blit `resolveCounters` can read (the host-side
/// `resolveCounterRange` returns zeros there), so the resolve is a GPU copy.
#[cfg(target_os = "macos")]
struct SampleStore {
    samples: metal::CounterSampleBuffer,
    resolved: metal::Buffer,
}

/// Windows committed without a wait before sample storage rotates: the oldest
/// window is waited for and its storage reused, so the queue keeps running and
/// no encode waits for the newest work. Each window holds a counter sample
/// buffer, and the device refuses new ones past a limit (32 live buffers on an
/// M5 Max, measured: "Cannot allocate sample buffer"). Half of that leaves
/// room for a second driver in the process.
#[cfg(target_os = "macos")]
const MAX_IN_FLIGHT_WINDOWS: usize = 16;

/// Sample slots in one sample buffer: two per encoded launch.
#[cfg(target_os = "macos")]
const COUNTER_SAMPLE_CAPACITY: u64 = GPU_SAMPLE_LAUNCH_CAPACITY * 2;

/// Driver-owned zero-fill kernel: 16-byte word stores, a byte tail for a
/// length that is not a multiple of 16, and a 64-bit `[offset, length]` range
/// supplied with `set_bytes`.
#[cfg(target_os = "macos")]
const ZERO_FILL_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void zero_fill(device uchar* bytes [[buffer(0)]],
                      constant ulong* range [[buffer(1)]],
                      uint gid [[thread_position_in_grid]]) {
    ulong start = range[0];
    ulong len = range[1];
    ulong end = start + len;
    ulong word_start = (start + 15ul) & ~15ul;
    ulong word_end = end & ~15ul;
    ulong word_count = word_end > word_start ? (word_end - word_start) / 16ul : 0ul;
    if (gid < word_count) {
        device uint4* words = reinterpret_cast<device uint4*>(bytes + word_start);
        words[gid] = uint4(0u, 0u, 0u, 0u);
    }
    if (gid == 0) {
        for (ulong i = start; i < word_start && i < end; ++i) {
            bytes[i] = 0;
        }
        for (ulong i = max(word_end, start); i < end; ++i) {
            bytes[i] = 0;
        }
    }
}
"#;

/// Effect adapter connecting [`WindowMachine`] to the live Metal queues,
/// device counter sets, and retired-resource pools.
#[cfg(target_os = "macos")]
struct MetalWindowOps<'a> {
    device: &'a metal::Device,
    queue: &'a metal::CommandQueue,
    resolve_queue: &'a metal::CommandQueue,
    counter_set: &'a mut Option<metal::CounterSet>,
    counters: &'a mut DriverCounters,
    pending_bound: &'a mut BTreeSet<HandleId>,
    retired_buffers: &'a mut Vec<RetiredBuffer>,
    retired_modules: &'a mut Vec<MetalModule>,
    staging: &'a mut StagingRing,
}

#[cfg(target_os = "macos")]
impl MetalWindowOps<'_> {
    fn new_sample_buffer(&self) -> Option<SampleStore> {
        let counter_set = self.counter_set.as_ref()?;
        autoreleasepool(|| {
            let descriptor = metal::CounterSampleBufferDescriptor::new();
            descriptor.set_counter_set(counter_set);
            descriptor.set_storage_mode(metal::MTLStorageMode::Shared);
            descriptor.set_sample_count(COUNTER_SAMPLE_CAPACITY);
            let samples = self
                .device
                .new_counter_sample_buffer_with_descriptor(&descriptor)
                .ok()?;
            let resolved = self.device.new_buffer(
                COUNTER_SAMPLE_CAPACITY * std::mem::size_of::<u64>() as u64,
                metal::MTLResourceOptions::StorageModeShared,
            );
            (!resolved.as_ptr().is_null()).then_some(SampleStore { samples, resolved })
        })
    }

    fn account_window(&mut self, window: &SealedWindow<metal::CommandBuffer, SampleStore>) -> bool {
        use metal::objc::{sel, sel_impl};
        if window.command_buffer.status() != metal::MTLCommandBufferStatus::Completed {
            return false;
        }
        let reference: &metal::CommandBufferRef = &window.command_buffer;
        // The objc 0.2 `msg_send!` macro tests a `cargo-clippy` cfg that rustc does not know.
        #[allow(unexpected_cfgs)]
        let (start, end): (f64, f64) = unsafe {
            (
                metal::objc::msg_send![reference, GPUStartTime],
                metal::objc::msg_send![reference, GPUEndTime],
            )
        };
        if start > 0.0 && end > start {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let nanos = ((end - start) * 1e9) as u64;
            self.counters.gpu_busy_ns = self.counters.gpu_busy_ns.saturating_add(nanos);
        }
        true
    }
}

#[cfg(target_os = "macos")]
impl WindowOps<metal::CommandBuffer, metal::ComputeCommandEncoder, SampleStore>
    for MetalWindowOps<'_>
{
    fn probe_sampling(&mut self) -> Option<(SamplingPoint, SampleStore)> {
        let point = if self
            .device
            .supports_counter_sampling(metal::MTLCounterSamplingPoint::AtStageBoundary)
        {
            SamplingPoint::StageBoundary
        } else if self
            .device
            .supports_counter_sampling(metal::MTLCounterSamplingPoint::AtDispatchBoundary)
        {
            SamplingPoint::DispatchBoundary
        } else {
            return None;
        };
        autoreleasepool(|| {
            let sets = self.device.counter_sets();
            let counter_set = sets
                .iter()
                .find(|set| set.name() == TIMESTAMP_COUNTER_SET)
                .or_else(|| {
                    sets.iter()
                        .find(|set| set.name() == LEGACY_TIMESTAMP_COUNTER_SET)
                })?;
            *self.counter_set = Some(counter_set.to_owned());
            let first = self.new_sample_buffer()?;
            Some((point, first))
        })
    }

    fn alloc_sample_store(&mut self) -> Option<SampleStore> {
        self.new_sample_buffer()
    }

    fn new_command_buffer(&mut self) -> metal::CommandBuffer {
        autoreleasepool(|| self.queue.new_command_buffer().to_owned())
    }

    fn new_serial_encoder(
        &mut self,
        command_buffer: &metal::CommandBuffer,
    ) -> metal::ComputeCommandEncoder {
        autoreleasepool(|| {
            command_buffer
                .compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Serial)
                .to_owned()
        })
    }

    fn end_encoder(&mut self, encoder: metal::ComputeCommandEncoder) {
        autoreleasepool(|| encoder.end_encoding());
    }

    fn commit_command_buffer(&mut self, command_buffer: &metal::CommandBuffer) {
        autoreleasepool(|| command_buffer.commit());
    }

    fn wait_and_resolve(
        &mut self,
        windows: Vec<SealedWindow<metal::CommandBuffer, SampleStore>>,
        point: Option<SamplingPoint>,
        is_full_settle: bool,
    ) -> SettledBatch<SampleStore> {
        autoreleasepool(|| {
            let window_count = windows.len() as u64;
            let waited = std::time::Instant::now();
            for window in &windows {
                window.command_buffer.wait_until_completed();
            }
            self.counters.blocking_wait_ns +=
                u64::try_from(waited.elapsed().as_nanos()).unwrap_or(u64::MAX);
            if is_full_settle {
                self.pending_bound.clear();
                self.retired_buffers.clear();
                self.retired_modules.clear();
                self.staging.reset_all();
            } else {
                self.retired_buffers
                    .retain(|retired| !retired.reclaimable());
            }
            let mut completed_ok = true;
            for window in &windows {
                if !self.account_window(window) {
                    completed_ok = false;
                }
            }
            let mut points = Vec::new();
            let mut resolves = Vec::new();
            if point == Some(SamplingPoint::StageBoundary) {
                for window in &windows {
                    let Some(store) = window.samples.as_ref().filter(|_| window.launches > 0)
                    else {
                        continue;
                    };
                    let length = window
                        .launches
                        .saturating_mul(2)
                        .min(COUNTER_SAMPLE_CAPACITY);
                    let resolve = autoreleasepool(|| {
                        let resolve = self.resolve_queue.new_command_buffer().to_owned();
                        let blit = resolve.new_blit_command_encoder();
                        blit.resolve_counters(
                            &store.samples,
                            metal::NSRange::new(0, length),
                            &store.resolved,
                            0,
                        );
                        blit.end_encoding();
                        resolve.commit();
                        resolve
                    });
                    resolves.push(resolve);
                }
                for resolve in &resolves {
                    resolve.wait_until_completed();
                }
            }
            let mut returned_stores = Vec::new();
            for window in windows {
                let Some(store) = window.samples else {
                    continue;
                };
                if window.launches > 0 {
                    let length = window
                        .launches
                        .saturating_mul(2)
                        .min(COUNTER_SAMPLE_CAPACITY);
                    if point == Some(SamplingPoint::StageBoundary) {
                        let contents = store.resolved.contents().cast::<u64>();
                        if !contents.is_null() {
                            // SAFETY: the shared buffer holds `COUNTER_SAMPLE_CAPACITY`
                            // u64 values and the resolve above wrote the first `length`.
                            points.extend_from_slice(unsafe {
                                std::slice::from_raw_parts(contents, length as usize)
                            });
                        }
                    } else {
                        let resolved_points = autoreleasepool(|| {
                            store
                                .samples
                                .resolve_counter_range(metal::NSRange::new(0, length))
                        });
                        points.extend(resolved_points);
                    }
                }
                returned_stores.push(store);
            }
            SettledBatch {
                completed_ok,
                points,
                returned_stores,
                window_count,
            }
        })
    }
}

/// System implementation of the injectable driver boundary. Encoding is lazy:
/// launch opens one command buffer; sync/readback and a write to a bound
/// buffer can commit it. Retired-buffer reclamation never commits: it
/// notices completed fences.
///
/// Queue order lets a launch encoded after another see its writes without a
/// host wait. A plain write into a bound buffer commits before changing
/// host-visible contents; `write_async` stages the bytes and blits them in
/// queue order, so the queue keeps running. Sealed windows left in flight
/// rotate one at a time when their sample storage is needed again, so the
/// only full waits are the host's observation points: a read, a sync, a fault
/// check. Release retires bound buffers and modules until the command buffer
/// that last names them completes; retired buffers reclaim asynchronously by
/// noticing that completion, with no byte cap and no host wait. Handle ids
/// are never reused, so a retired id cannot alias a later allocation.
/// Per-process Metal device, bounded command queues, and compiled pipeline cache shared
/// across logical partitions hosted by one worker process on the same physical Metal GPU.
///
/// Sharing `MTLDevice`, command queues, and compiled `MTLComputePipelineState`s keeps
/// `MTLCommandQueue` counts and MSL shader compilations bounded (`O(K / 64)` queues and
/// 1 compile per worker) while preserving strict per-partition private buffers, memory
/// budgets, window machines, and staging rings.
#[cfg(target_os = "macos")]
#[derive(Clone)]
pub struct SharedMetalContext {
    device: metal::Device,
    queue: metal::CommandQueue,
    resolve_queue: metal::CommandQueue,
    pipelines: std::sync::Arc<
        std::sync::Mutex<BTreeMap<Vec<u8>, BTreeMap<String, metal::ComputePipelineState>>>,
    >,
    zero_fill: std::sync::Arc<std::sync::Mutex<Option<metal::ComputePipelineState>>>,
    cache_hits: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

#[cfg(target_os = "macos")]
impl SharedMetalContext {
    /// Open one shared Metal context sized for `partitions` logical partitions on `registry_id`.
    ///
    /// Allocates a single window `MTLCommandQueue` and a separate counter-resolve
    /// `MTLCommandQueue`, each with `max(64, partitions * 4)` command-buffer slots so lazy
    /// per-partition encoding and counter resolves never exhaust Metal's default 64-buffer
    /// queue cap. Window launches stay on `1` queue per worker process while counter resolves
    /// stay independent of newer launch windows.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_UNAVAILABLE` when no physical device reports `registry_id`.
    pub fn open_for_partitions(registry_id: u64, partitions: u32) -> MetalResult<Self> {
        const SLOTS_PER_PARTITION: u64 = 4;
        autoreleasepool(|| {
            let device = metal::Device::all()
                .into_iter()
                .find(|device| device.registry_id() == registry_id)
                .ok_or_else(|| {
                    MetalError::new(
                        E_METAL_UNAVAILABLE,
                        format!("Metal device {registry_id} is unavailable"),
                        false,
                    )
                })?;
            let max_buffers = u64::from(partitions.max(1))
                .saturating_mul(SLOTS_PER_PARTITION)
                .max(64);
            let queue = device.new_command_queue_with_max_command_buffer_count(max_buffers);
            let resolve_queue = device.new_command_queue_with_max_command_buffer_count(max_buffers);
            Ok(Self {
                device,
                queue,
                resolve_queue,
                pipelines: std::sync::Arc::new(std::sync::Mutex::new(BTreeMap::new())),
                zero_fill: std::sync::Arc::new(std::sync::Mutex::new(None)),
                cache_hits: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            })
        })
    }

    /// Stable identity and measured module pipeline cache counters for this context.
    pub fn cache_snapshot(&self) -> (u64, u64, u64) {
        let cache = self
            .pipelines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pipelines = cache.values().map(|entries| entries.len() as u64).sum();
        (
            std::sync::Arc::as_ptr(&self.pipelines) as usize as u64,
            pipelines,
            self.cache_hits.load(std::sync::atomic::Ordering::Relaxed),
        )
    }
}

#[cfg(target_os = "macos")]
pub struct SystemMetalDriver {
    device: metal::Device,
    queue: metal::CommandQueue,
    /// Counter resolves are independent of newer launch windows and must not
    /// be ordered behind them on the window queue.
    resolve_queue: metal::CommandQueue,
    /// Optional per-process shared pipeline/queue context for multi-partition workers.
    shared: Option<SharedMetalContext>,
    modules: BTreeMap<HandleId, MetalModule>,
    buffers: BTreeMap<HandleId, MetalBufferSlot>,
    next: u64,
    /// Explicit window, serial-encoder, sampling, and step-timing state machine.
    windows: WindowMachine<metal::CommandBuffer, metal::ComputeCommandEncoder, SampleStore>,
    /// Buffers bound by a launch or blit encoded into the current step.
    pending_bound: BTreeSet<HandleId>,
    /// Released buffers open or in-flight work may still reference; dropped
    /// asynchronously once their fence completes.
    retired_buffers: Vec<RetiredBuffer>,
    /// Released modules open or in-flight work may still reference; dropped
    /// after a wait.
    retired_modules: Vec<MetalModule>,
    /// Shared staging chunks retained until their last GPU use completes.
    staging: StagingRing,
    /// The counter set the sample buffers are made from, once decided.
    counter_set: Option<metal::CounterSet>,
    /// Lazily compiled driver-owned kernel that zero-fills a buffer. It is not
    /// a user module: it has no handle and never enters `modules`.
    zero_fill_pipeline: Option<metal::ComputePipelineState>,
    counters: DriverCounters,
    compile_timing: radix_device_core::runtime::ModuleCompileTiming,
}

#[cfg(target_os = "macos")]
impl SystemMetalDriver {
    /// Open exactly the requested physical device. There is no implicit
    /// first-device fallback.
    ///
    /// # Errors
    ///
    /// Returns `E_METAL_UNAVAILABLE` when no physical device reports the
    /// requested `registry_id`.
    pub fn open(registry_id: u64) -> MetalResult<Self> {
        autoreleasepool(|| {
            let device = metal::Device::all()
                .into_iter()
                .find(|device| device.registry_id() == registry_id)
                .ok_or_else(|| {
                    MetalError::new(
                        E_METAL_UNAVAILABLE,
                        format!("Metal device {registry_id} is unavailable"),
                        false,
                    )
                })?;
            let queue = device.new_command_queue();
            let resolve_queue = device.new_command_queue();
            Ok(Self {
                device,
                queue,
                resolve_queue,
                shared: None,
                modules: BTreeMap::new(),
                buffers: BTreeMap::new(),
                next: 1,
                windows: WindowMachine::new(WindowConfig {
                    timed_window_cap: GPU_SAMPLE_LAUNCH_CAPACITY,
                    untimed_window_cap: UNTIMED_WINDOW_LAUNCHES,
                    max_in_flight: MAX_IN_FLIGHT_WINDOWS,
                }),
                pending_bound: BTreeSet::new(),
                retired_buffers: Vec::new(),
                retired_modules: Vec::new(),
                staging: StagingRing::default(),
                counter_set: None,
                zero_fill_pipeline: None,
                counters: DriverCounters::default(),
                compile_timing: radix_device_core::runtime::ModuleCompileTiming::default(),
            })
        })
    }

    /// Construct a private-buffer [`SystemMetalDriver`] sharing its `MTLDevice`, bounded
    /// window and counter-resolve command queues, and compiled pipeline cache from `shared`.
    #[must_use]
    pub fn open_shared(shared: &SharedMetalContext, _slot: usize) -> Self {
        Self {
            device: shared.device.clone(),
            queue: shared.queue.clone(),
            resolve_queue: shared.resolve_queue.clone(),
            shared: Some(shared.clone()),
            modules: BTreeMap::new(),
            buffers: BTreeMap::new(),
            next: 1,
            windows: WindowMachine::new(WindowConfig {
                timed_window_cap: GPU_SAMPLE_LAUNCH_CAPACITY,
                untimed_window_cap: UNTIMED_WINDOW_LAUNCHES,
                max_in_flight: MAX_IN_FLIGHT_WINDOWS,
            }),
            pending_bound: BTreeSet::new(),
            retired_buffers: Vec::new(),
            retired_modules: Vec::new(),
            staging: StagingRing::default(),
            counter_set: None,
            zero_fill_pipeline: None,
            counters: DriverCounters::default(),
            compile_timing: radix_device_core::runtime::ModuleCompileTiming::default(),
        }
    }

    /// Whether this driver could create its timestamp counter sample buffer,
    /// i.e. whether [`MetalDriver::last_step_gpu_times`] reports launches.
    #[must_use]
    pub fn counter_samples_enabled(&self) -> bool {
        self.windows.sampling_point().is_some()
    }

    /// Where this driver samples timestamps, once its first launch decided it.
    #[must_use]
    pub fn sampling_point(&self) -> Option<SamplingPoint> {
        self.windows.sampling_point()
    }

    #[cfg(test)]
    fn pending_compute(&self) -> Option<&metal::ComputeCommandEncoder> {
        match self.windows.open_window() {
            Some(OpenWindow::Untimed { serial_encoder, .. }) => serial_encoder.as_ref(),
            _ => None,
        }
    }

    #[cfg(test)]
    fn open_launch_count(&self) -> u64 {
        self.windows.open_window().map_or(0, OpenWindow::launches)
    }

    fn prepare_pipeline(
        &self,
        module: HandleId,
        entry: &[u8],
        block: [u32; 3],
    ) -> MetalResult<metal::ComputePipelineState> {
        let entry = std::str::from_utf8(entry)
            .map_err(|_| MetalError::new(E_METAL_DRIVER, "entry name is not UTF-8", false))?;
        let pipeline = self
            .modules
            .get(&module)
            .ok_or_else(|| {
                MetalError::new(
                    E_METAL_INVALID_HANDLE,
                    format!("unknown module {}", module.0),
                    false,
                )
            })?
            .pipelines
            .get(entry)
            .ok_or_else(|| {
                MetalError::new(
                    E_METAL_DRIVER,
                    format!("unknown Metal entry `{entry}`"),
                    false,
                )
            })?
            .to_owned();
        let block_volume = u128::from(block[0]) * u128::from(block[1]) * u128::from(block[2]);
        let max_threads = pipeline.max_total_threads_per_threadgroup();
        if block_volume > u128::from(max_threads) {
            return Err(MetalError::new(
                E_METAL_DRIVER,
                format!("threadgroup volume {block_volume} exceeds pipeline limit {max_threads}"),
                false,
            ));
        }
        Ok(pipeline)
    }

    /// Validate every buffer argument and resolve the Metal buffer it binds.
    /// One pass, run once per launch (and once per same-entry batch: every
    /// share binds the same arguments), so a bad binding is refused before
    /// anything is encoded and each argument costs one `buffers` lookup. The
    /// replacement argument a same-entry share supplies is not a binding, so
    /// its slot is `None`.
    fn resolve_launch_bindings(
        &self,
        args: &[DriverArg<'_>],
        replaced_range: Option<usize>,
    ) -> MetalResult<Vec<Option<metal::Buffer>>> {
        let mut resolved: Vec<Option<metal::Buffer>> = Vec::with_capacity(args.len());
        for (index, arg) in args.iter().enumerate() {
            let binding = match arg {
                DriverArg::Buffer(binding) if replaced_range != Some(index) => binding,
                _ => {
                    resolved.push(None);
                    continue;
                }
            };
            let slot = self.buffers.get(&binding.handle).ok_or_else(|| {
                MetalError::new(
                    E_METAL_INVALID_HANDLE,
                    format!("unknown buffer {}", binding.handle.0),
                    false,
                )
            })?;
            validate_binding(*binding, slot.buffer.length())?;
            resolved.push(Some(slot.buffer.clone()));
        }
        Ok(resolved)
    }

    /// Encode one dispatch with pipeline and common arguments already resolved.
    /// Untimed dispatches share a serial encoder; sampled dispatches keep their
    /// own encoder so stage-boundary timestamps still bracket one launch.
    fn encode_prepared_launch(
        &mut self,
        pipeline: &metal::ComputePipelineState,
        args: &[DriverArg<'_>],
        bindings: &[Option<metal::Buffer>],
        range: Option<(usize, &[u8])>,
        grid: [u32; 3],
        block: [u32; 3],
    ) -> MetalResult<()> {
        if grid.contains(&0) || block.contains(&0) {
            return Err(MetalError::new(
                E_METAL_DRIVER,
                "grid and block dimensions must be non-zero",
                false,
            ));
        }
        autoreleasepool(|| {
            let mut ops = MetalWindowOps {
                device: &self.device,
                queue: &self.queue,
                resolve_queue: &self.resolve_queue,
                counter_set: &mut self.counter_set,
                counters: &mut self.counters,
                pending_bound: &mut self.pending_bound,
                retired_buffers: &mut self.retired_buffers,
                retired_modules: &mut self.retired_modules,
                staging: &mut self.staging,
            };
            let window = self.windows.prepare_launch(&mut ops);
            let (encoder, per_launch_encoder, dispatch_samples): (
                &metal::ComputeCommandEncoderRef,
                bool,
                Option<(&metal::CounterSampleBuffer, u64)>,
            ) = match window {
                OpenWindow::Timed {
                    command_buffer,
                    samples,
                    launches,
                    point,
                } => {
                    let sample_slot = launches.saturating_mul(2);
                    let sampled = sample_slot.saturating_add(2) <= COUNTER_SAMPLE_CAPACITY;
                    if sampled && *point == SamplingPoint::StageBoundary {
                        let pass = metal::ComputePassDescriptor::new();
                        let attachment = metal::ComputePassSampleBufferAttachmentDescriptor::new();
                        attachment.set_sample_buffer(&samples.samples);
                        attachment.set_start_of_encoder_sample_index(sample_slot);
                        attachment.set_end_of_encoder_sample_index(sample_slot + 1);
                        pass.sample_buffer_attachments()
                            .set_object_at(0, Some(&attachment));
                        (
                            command_buffer.compute_command_encoder_with_descriptor(pass),
                            true,
                            None,
                        )
                    } else {
                        let dispatch_samples = (sampled
                            && *point == SamplingPoint::DispatchBoundary)
                            .then_some((&samples.samples, sample_slot));
                        (
                            command_buffer.new_compute_command_encoder(),
                            true,
                            dispatch_samples,
                        )
                    }
                }
                OpenWindow::Untimed {
                    command_buffer,
                    serial_encoder,
                    ..
                } => {
                    let encoder = serial_encoder.get_or_insert_with(|| {
                        command_buffer
                            .compute_command_encoder_with_dispatch_type(
                                metal::MTLDispatchType::Serial,
                            )
                            .to_owned()
                    });
                    (&**encoder, false, None)
                }
            };
            encoder.set_compute_pipeline_state(pipeline);
            for (index, arg) in args.iter().enumerate() {
                if let Some((_, bytes)) = range.filter(|(position, _)| *position == index) {
                    encoder.set_bytes(index as u64, bytes.len() as u64, bytes.as_ptr().cast());
                    continue;
                }
                match arg {
                    DriverArg::Buffer(binding) => {
                        // The resolution pass filled every slot it did not hand
                        // to the replaced range argument.
                        if let Some(buffer) = &bindings[index] {
                            encoder.set_buffer(index as u64, Some(buffer), binding.offset);
                        }
                    }
                    DriverArg::Bytes(bytes) => {
                        encoder.set_bytes(index as u64, bytes.len() as u64, bytes.as_ptr().cast());
                    }
                }
            }
            if let Some((samples, slot)) = dispatch_samples {
                encoder.sample_counters_in_buffer(samples, slot, false);
            }
            encoder.dispatch_thread_groups(
                metal::MTLSize::new(u64::from(grid[0]), u64::from(grid[1]), u64::from(grid[2])),
                metal::MTLSize::new(
                    u64::from(block[0]),
                    u64::from(block[1]),
                    u64::from(block[2]),
                ),
            );
            if let Some((samples, slot)) = dispatch_samples {
                encoder.sample_counters_in_buffer(samples, slot + 1, false);
            }
            if per_launch_encoder {
                encoder.end_encoding();
            }
        });
        self.pending_bound.extend(
            args.iter()
                .enumerate()
                .filter_map(|(index, arg)| match arg {
                    DriverArg::Buffer(binding)
                        if range.is_none_or(|(position, _)| position != index) =>
                    {
                        Some(binding.handle)
                    }
                    _ => None,
                }),
        );
        self.windows.record_launch_encoded();
        self.counters.launches += 1;
        // Encoding is the steady state of a long run: reclaim here so
        // retirement keeps pace even when no window ever seals.
        self.reclaim_retired_buffers();
        Ok(())
    }

    /// Compile and cache the driver-owned zero-fill pipeline on first use.
    fn zero_fill_pipeline(&mut self) -> MetalResult<metal::ComputePipelineState> {
        if let Some(pipeline) = &self.zero_fill_pipeline {
            return Ok(pipeline.clone());
        }
        let cached = self.shared.as_ref().and_then(|shared| {
            shared
                .zero_fill
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        });
        if let Some(cached) = cached {
            self.zero_fill_pipeline = Some(cached.clone());
            return Ok(cached);
        }
        let pipeline = autoreleasepool(|| {
            let options = metal::CompileOptions::new();
            options.set_fast_math_enabled(false);
            let library = self
                .device
                .new_library_with_source(ZERO_FILL_MSL, &options)
                .map_err(|message| {
                    MetalError::new(
                        E_METAL_COMPILE,
                        format!("internal zero-fill MSL compile failed: {message}"),
                        false,
                    )
                })?;
            let function = library.get_function("zero_fill", None).map_err(|message| {
                MetalError::new(
                    E_METAL_COMPILE,
                    format!("internal zero-fill entry lookup failed: {message}"),
                    false,
                )
            })?;
            self.device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|message| {
                    MetalError::new(
                        E_METAL_COMPILE,
                        format!("internal zero-fill pipeline creation failed: {message}"),
                        false,
                    )
                })
        })?;
        if let Some(shared) = &self.shared {
            *shared
                .zero_fill
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(pipeline.clone());
        }
        self.zero_fill_pipeline = Some(pipeline.clone());
        Ok(pipeline)
    }

    /// Encode the internal zero-fill dispatch on the untimed window's serial
    /// encoder. Returns `false` when the open window is timed, leaving the
    /// caller's blit path in place. The dispatch is not a user launch: it
    /// records no counter, launch count, or timed sample slot.
    fn try_encode_zero_fill(&mut self, buffer: &metal::Buffer, offset: u64, len: u64) -> bool {
        if !self.windows.internal_dispatch_is_untimed() {
            return false;
        }
        let Ok(pipeline) = self.zero_fill_pipeline() else {
            return false;
        };
        autoreleasepool(|| {
            let mut ops = MetalWindowOps {
                device: &self.device,
                queue: &self.queue,
                resolve_queue: &self.resolve_queue,
                counter_set: &mut self.counter_set,
                counters: &mut self.counters,
                pending_bound: &mut self.pending_bound,
                retired_buffers: &mut self.retired_buffers,
                retired_modules: &mut self.retired_modules,
                staging: &mut self.staging,
            };
            let Some(encoder) = self.windows.prepare_internal_dispatch(&mut ops) else {
                return false;
            };
            encoder.set_compute_pipeline_state(&pipeline);
            encoder.set_buffer(0, Some(buffer), 0);
            let range = [offset, len];
            encoder.set_bytes(
                1,
                std::mem::size_of_val(&range) as u64,
                range.as_ptr().cast(),
            );
            // One thread per 16-byte word, plus one group that also carries the
            // byte tail when the range is short or not a multiple of 16.
            const THREADS_PER_GROUP: u64 = 64;
            let groups = len.div_ceil(16).div_ceil(THREADS_PER_GROUP).max(1);
            encoder.dispatch_thread_groups(
                metal::MTLSize::new(groups, 1, 1),
                metal::MTLSize::new(THREADS_PER_GROUP, 1, 1),
            );
            true
        })
    }

    /// Drop retired buffers whose fence has finished. Reclamation is
    /// asynchronous: this never commits or waits, it only notices command
    /// buffers that already completed, so retained memory returns as the GPU
    /// drains the queue instead of at a host wait.
    fn reclaim_retired_buffers(&mut self) {
        self.retired_buffers
            .retain(|retired| !retired.reclaimable());
        self.staging.reset_terminal();
    }

    /// Copy `bytes` into the shared host-visible contents of buffer `id`, the
    /// plain immediate form. The caller has settled whatever could race it.
    fn copy_into_contents(&self, id: HandleId, offset: usize, bytes: &[u8]) -> MetalResult<()> {
        let slot = self.buffers.get(&id).ok_or_else(|| {
            MetalError::new(
                E_METAL_INVALID_HANDLE,
                format!("unknown buffer {}", id.0),
                false,
            )
        })?;
        checked_write_range(slot.buffer.length(), offset, bytes.len())?;
        if bytes.is_empty() {
            return Ok(());
        }
        let contents = require_contents(slot.buffer.contents().cast::<u8>())?;
        // SAFETY: the range was checked against the shared Metal buffer length.
        unsafe {
            contents
                .add(offset)
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        };
        Ok(())
    }

    pub fn device_name(&self) -> String {
        autoreleasepool(|| self.device.name().to_owned())
    }

    fn token(&mut self) -> MetalResult<HandleId> {
        let id = HandleId(self.next);
        self.next = self.next.checked_add(1).ok_or_else(|| {
            MetalError::new(E_METAL_DRIVER, "Metal handle id space exhausted", false)
        })?;
        Ok(id)
    }

    fn commit_pending(&mut self) -> MetalResult<()> {
        let outcome = autoreleasepool(|| {
            let mut ops = MetalWindowOps {
                device: &self.device,
                queue: &self.queue,
                resolve_queue: &self.resolve_queue,
                counter_set: &mut self.counter_set,
                counters: &mut self.counters,
                pending_bound: &mut self.pending_bound,
                retired_buffers: &mut self.retired_buffers,
                retired_modules: &mut self.retired_modules,
                staging: &mut self.staging,
            };
            self.windows.commit_step(&mut ops)
        });
        match outcome {
            CommitOutcome::NothingPending => Ok(()),
            CommitOutcome::Committed { submits } => {
                self.counters.command_submits += submits;
                self.counters.blocking_waits += 1;
                Ok(())
            }
            CommitOutcome::Failed { submits } => {
                self.counters.command_submits += submits;
                self.counters.blocking_waits += 1;
                Err(MetalError::new(
                    E_METAL_DRIVER,
                    "Metal command buffer did not complete",
                    false,
                ))
            }
        }
    }
}

#[cfg(target_os = "macos")]
impl Drop for SystemMetalDriver {
    fn drop(&mut self) {
        // A caller may discard unsubmitted work, but Metal still requires an
        // open encoder to end before its last owned reference is released.
        if let Some(encoder) = self.windows.take_pending_encoder() {
            autoreleasepool(|| encoder.end_encoding());
        }
    }
}

#[cfg(target_os = "macos")]
impl MetalDriver for SystemMetalDriver {
    fn selected_registry_id(&self) -> Option<u64> {
        Some(self.device.registry_id())
    }

    fn discover(&mut self) -> MetalResult<MetalEnvReport> {
        let devices = system_devices();
        if devices.is_empty() {
            return Err(MetalError::new(
                E_METAL_UNAVAILABLE,
                "no Metal device enumerated (MTLCopyAllDevices returned empty)",
                false,
            ));
        }
        Ok(MetalEnvReport {
            devices,
            framework_paths: Vec::new(),
        })
    }

    fn load_module(&mut self, source: &[u8]) -> MetalResult<HandleId> {
        let cached = self.shared.as_ref().and_then(|shared| {
            shared
                .pipelines
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(source)
                .cloned()
        });
        if let Some(cached) = cached {
            if let Some(shared) = &self.shared {
                shared
                    .cache_hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let id = self.token()?;
            self.modules.insert(id, MetalModule { pipelines: cached });
            self.counters.module_loads += 1;
            return Ok(id);
        }
        let raw_key = source;
        let (source, entries) = msl_source_and_entries(source)?;
        let pipelines = autoreleasepool(|| {
            let options = metal::CompileOptions::new();
            // Fast math stays off for the whole module: it conforms to the device float
            // contract (the default tier is IEEE-correct with three permitted deviations,
            // per `radix-kir`'s charter section "The default tier" and
            // `radix_syntax::KernelTier`: a kernel result is conforming inside
            // atol/rtol 1e-6, and an exact result is inside any tolerance), whole-module
            // fast math puts `exp` outside rtol 1e-6 for large |x| (tests/
            // metal_float_contract.rs), and it assumes no NaN or infinity. Correctly
            // rounded division is
            // 46% of A2's solve time (95% of the safe-to-relaxed difference; 132.7 -> 70.3 s,
            // and 139.56 -> 75.33 s on 2026-10-27), so relaxed math is selected
            // per operation from each kernel's tier by the emitter. The library-wide
            // fast-math option stays off so kernels of different tiers may share it.
            options.set_fast_math_enabled(false);
            if source.contains(tensor_ops::MPP_HEADER) {
                set_msl_4_language_version(&options);
            }
            let library_started = std::time::Instant::now();
            let library = self
                .device
                .new_library_with_source(source, &options)
                .map_err(|message| {
                    MetalError::new(
                        E_METAL_COMPILE,
                        format!("MSL compile failed: {message}"),
                        false,
                    )
                })?;
            self.compile_timing.library_compile_ns =
                self.compile_timing.library_compile_ns.saturating_add(
                    u64::try_from(library_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            let mut pipelines = BTreeMap::new();
            for entry in entries {
                let function = library.get_function(&entry, None).map_err(|message| {
                    MetalError::new(
                        E_METAL_COMPILE,
                        format!("Metal entry lookup failed for {entry}: {message}"),
                        false,
                    )
                })?;
                let pipeline_started = std::time::Instant::now();
                let pipeline = self
                    .device
                    .new_compute_pipeline_state_with_function(&function)
                    .map_err(|message| {
                        MetalError::new(
                            E_METAL_COMPILE,
                            format!("compute pipeline creation failed for {entry}: {message}"),
                            false,
                        )
                    })?;
                self.compile_timing.pipeline_compile_ns =
                    self.compile_timing.pipeline_compile_ns.saturating_add(
                        u64::try_from(pipeline_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                pipelines.insert(entry, pipeline);
            }
            Ok(pipelines)
        })?;
        if let Some(shared) = &self.shared {
            shared
                .pipelines
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(raw_key.to_vec(), pipelines.clone());
        }
        let id = self.token()?;
        self.modules.insert(id, MetalModule { pipelines });
        self.counters.module_loads += 1;
        Ok(id)
    }

    fn alloc(&mut self, bytes: usize) -> MetalResult<HandleId> {
        let length = u64::try_from(bytes).map_err(|_| {
            MetalError::new(E_METAL_DRIVER, "Metal buffer length exceeds u64", false)
        })?;
        let buffer = autoreleasepool(|| {
            let buffer = self.device.new_buffer(
                length.max(MIN_BUFFER_BYTES),
                metal::MTLResourceOptions::StorageModeShared,
            );
            let allocation_failed = buffer.as_ptr().is_null();
            require_allocation(buffer, allocation_failed)
        })?;
        let id = self.token()?;
        self.buffers.insert(id, MetalBufferSlot { buffer });
        self.counters.buffer_allocations += 1;
        Ok(id)
    }

    fn write(&mut self, id: HandleId, offset: usize, bytes: &[u8]) -> MetalResult<()> {
        // A host write into a buffer the open command buffer still binds would
        // be seen by launches encoded before it: wait for them first. A fresh
        // buffer (the common upload) is not bound and costs nothing.
        if self.pending_bound.contains(&id) {
            self.commit_pending()?;
        }
        self.copy_into_contents(id, offset, bytes)
    }

    /// Stream-ordered upload: the bytes are staged and blitted in queue
    /// order, so no encoded launch is interrupted and the host never waits.
    /// With nothing running and nothing open, the plain copy is already
    /// ordered and is used directly.
    fn write_async(&mut self, id: HandleId, offset: usize, bytes: &[u8]) -> MetalResult<()> {
        let length = {
            let slot = self.buffers.get(&id).ok_or_else(|| {
                MetalError::new(
                    E_METAL_INVALID_HANDLE,
                    format!("unknown buffer {}", id.0),
                    false,
                )
            })?;
            slot.buffer.length()
        };
        checked_write_range(length, offset, bytes.len())?;
        if bytes.is_empty() {
            return Ok(());
        }
        if !self.windows.has_pending_work() {
            return self.copy_into_contents(id, offset, bytes);
        }
        // Append to storage not named by earlier blits, preserving queue order.
        let (chunk, staging_offset) =
            self.staging
                .reserve(&self.device, bytes.len() as u64, &mut self.counters)?;
        let staging = self.staging.chunks[chunk].buffer.clone();
        let staging_contents = require_contents(staging.contents().cast::<u8>())?;
        // SAFETY: reserve guarantees this range fits and is not in use.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                staging_contents.add(staging_offset as usize),
                bytes.len(),
            )
        };
        let target = self
            .buffers
            .get(&id)
            .map(|slot| slot.buffer.clone())
            .ok_or_else(|| {
                MetalError::new(
                    E_METAL_INVALID_HANDLE,
                    format!("unknown buffer {}", id.0),
                    false,
                )
            })?;
        autoreleasepool(|| {
            let mut ops = MetalWindowOps {
                device: &self.device,
                queue: &self.queue,
                resolve_queue: &self.resolve_queue,
                counter_set: &mut self.counter_set,
                counters: &mut self.counters,
                pending_bound: &mut self.pending_bound,
                retired_buffers: &mut self.retired_buffers,
                retired_modules: &mut self.retired_modules,
                staging: &mut self.staging,
            };
            let open = self.windows.prepare_blit(&mut ops);
            let fence = open.to_owned();
            let blit = open.new_blit_command_encoder();
            blit.copy_from_buffer(
                &staging,
                staging_offset,
                &target,
                u64::try_from(offset).unwrap_or(u64::MAX),
                bytes.len() as u64,
            );
            blit.end_encoding();
            self.pending_bound.insert(id);
            self.staging.chunks[chunk].last_fence = Some(fence);
        });
        Ok(())
    }

    fn launch(
        &mut self,
        module: HandleId,
        entry: &[u8],
        args: &[DriverArg<'_>],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> MetalResult<()> {
        if grid.contains(&0) || block.contains(&0) {
            return Err(MetalError::new(
                E_METAL_DRIVER,
                "grid and block dimensions must be non-zero",
                false,
            ));
        }
        let pipeline = self.prepare_pipeline(module, entry, block)?;
        let bindings = self.resolve_launch_bindings(args, None)?;
        self.encode_prepared_launch(&pipeline, args, &bindings, None, grid, block)
    }

    /// PERF: Resolve common arguments once and share the untimed window's
    /// serial encoder across shares. Timed shares retain one encoder each.
    fn launch_same_entry(
        &mut self,
        module: HandleId,
        entry: &[u8],
        args: &[DriverArg<'_>],
        range_arg: usize,
        block: [u32; 3],
        shares: &[radix_device_core::runtime::ShareLaunch],
        encoded: &mut usize,
    ) -> MetalResult<()> {
        *encoded = 0;
        if shares.is_empty() {
            return Ok(());
        }
        if let Some(share) = shares.first() {
            if share.grid.contains(&0) || block.contains(&0) {
                return Err(MetalError::new(
                    E_METAL_DRIVER,
                    "grid and block dimensions must be non-zero",
                    false,
                ));
            }
        }
        let pipeline = self.prepare_pipeline(module, entry, block)?;
        let bindings = self.resolve_launch_bindings(args, Some(range_arg))?;
        for share in shares {
            self.encode_prepared_launch(
                &pipeline,
                args,
                &bindings,
                Some((range_arg, &share.range)),
                share.grid,
                block,
            )?;
            *encoded += 1;
        }
        Ok(())
    }

    fn read(&mut self, id: HandleId, offset: usize, len: usize) -> MetalResult<Vec<u8>> {
        // A committed command buffer may still be executing; settle every
        // window before reading shared MTLBuffer contents on the host.
        self.commit_pending()?;
        let slot = self.buffers.get(&id).ok_or_else(|| {
            MetalError::new(
                E_METAL_INVALID_HANDLE,
                format!("unknown buffer {}", id.0),
                false,
            )
        })?;
        let end = offset
            .checked_add(len)
            .filter(|end| *end as u64 <= slot.buffer.length())
            .ok_or_else(|| {
                MetalError::new(E_METAL_DRIVER, "read range is outside the buffer", false)
            })?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let contents = require_contents(slot.buffer.contents().cast::<u8>())?;
        // SAFETY: the read range was checked against the shared Metal buffer length,
        // and `to_vec` copies it out before the mapped slice can be invalidated.
        Ok(unsafe { std::slice::from_raw_parts(contents.add(offset), end - offset) }.to_vec())
    }

    fn submit(&mut self) -> MetalResult<()> {
        autoreleasepool(|| {
            let mut ops = MetalWindowOps {
                device: &self.device,
                queue: &self.queue,
                resolve_queue: &self.resolve_queue,
                counter_set: &mut self.counter_set,
                counters: &mut self.counters,
                pending_bound: &mut self.pending_bound,
                retired_buffers: &mut self.retired_buffers,
                retired_modules: &mut self.retired_modules,
                staging: &mut self.staging,
            };
            self.windows.seal_window(&mut ops);
        });
        Ok(())
    }

    fn sync(&mut self) -> MetalResult<()> {
        self.commit_pending()
    }

    fn release(&mut self, id: HandleId) -> MetalResult<()> {
        if !self.buffers.contains_key(&id) && !self.modules.contains_key(&id) {
            return Err(MetalError::new(
                E_METAL_INVALID_HANDLE,
                format!("unknown handle {}", id.0),
                false,
            ));
        }
        if let Some(slot) = self.buffers.remove(&id) {
            self.counters.buffer_releases += 1;
            if self.pending_bound.contains(&id) {
                // Open or in-flight work still names this buffer: fence it on
                // the newest command buffer that can reference it and reclaim
                // asynchronously once that work completes. No commit, no
                // wait, no byte cap.
                let fence = self.windows.newest_command_buffer().cloned();
                self.retired_buffers
                    .push(RetiredBuffer { _slot: slot, fence });
                self.reclaim_retired_buffers();
            }
            return Ok(());
        }
        if let Some(module) = self.modules.remove(&id) {
            self.counters.module_releases += 1;
            // Open or in-flight work may still run this module's pipelines:
            // keep it until the next settle, when every window has completed.
            if self.windows.has_pending_work() {
                self.retired_modules.push(module);
            }
            return Ok(());
        }
        Err(MetalError::new(
            E_METAL_INVALID_HANDLE,
            format!("unknown handle {}", id.0),
            false,
        ))
    }

    fn clear_on_device(&mut self, id: HandleId) -> MetalResult<()> {
        self.counters.clears += 1;
        let buffer = self
            .buffers
            .get(&id)
            .ok_or_else(|| {
                MetalError::new(
                    E_METAL_INVALID_HANDLE,
                    format!("unknown buffer {}", id.0),
                    false,
                )
            })?
            .buffer
            .clone();
        let length = buffer.length();
        if length == 0 {
            return Ok(());
        }
        if self.try_encode_zero_fill(&buffer, 0, length) {
            // A later host write or read of this buffer commits (and waits)
            // before touching it, as it does after a launch.
            self.pending_bound.insert(id);
            return Ok(());
        }
        autoreleasepool(|| {
            let mut ops = MetalWindowOps {
                device: &self.device,
                queue: &self.queue,
                resolve_queue: &self.resolve_queue,
                counter_set: &mut self.counter_set,
                counters: &mut self.counters,
                pending_bound: &mut self.pending_bound,
                retired_buffers: &mut self.retired_buffers,
                retired_modules: &mut self.retired_modules,
                staging: &mut self.staging,
            };
            let command_buffer = self.windows.prepare_blit(&mut ops);
            let blit = command_buffer.new_blit_command_encoder();
            blit.fill_buffer(&buffer, metal::NSRange::new(0, length), 0);
            blit.end_encoding();
        });
        // A later host write or read of this buffer commits (and waits)
        // before touching it, as it does after a launch.
        self.pending_bound.insert(id);
        Ok(())
    }

    fn clear(&mut self, id: HandleId) -> MetalResult<()> {
        self.counters.clears += 1;
        let buffer = self
            .buffers
            .get(&id)
            .ok_or_else(|| {
                MetalError::new(
                    E_METAL_INVALID_HANDLE,
                    format!("unknown buffer {}", id.0),
                    false,
                )
            })?
            .buffer
            .clone();
        let length = buffer.length();
        self.clear_range(id, 0, length as usize)
    }

    fn clear_range(&mut self, id: HandleId, offset: usize, len: usize) -> MetalResult<()> {
        let buffer = self
            .buffers
            .get(&id)
            .ok_or_else(|| {
                MetalError::new(
                    E_METAL_INVALID_HANDLE,
                    format!("unknown buffer {}", id.0),
                    false,
                )
            })?
            .buffer
            .clone();
        let length = buffer.length() as usize;
        if !offset.checked_add(len).is_some_and(|end| end <= length) {
            return Err(MetalError::new(
                E_METAL_DRIVER,
                "clear range is outside the buffer",
                false,
            ));
        }
        if self.pending_bound.contains(&id) {
            // Encoded or in-flight work still names this buffer: zero it on
            // the device, ordered after that work on the queue. A host write
            // now could race a launch that has not run yet.
            if self.try_encode_zero_fill(&buffer, offset as u64, len as u64) {
                // `pending_bound` already names this buffer, so a later host
                // write commits (and waits) before touching it.
                return Ok(());
            }
            autoreleasepool(|| {
                let mut ops = MetalWindowOps {
                    device: &self.device,
                    queue: &self.queue,
                    resolve_queue: &self.resolve_queue,
                    counter_set: &mut self.counter_set,
                    counters: &mut self.counters,
                    pending_bound: &mut self.pending_bound,
                    retired_buffers: &mut self.retired_buffers,
                    retired_modules: &mut self.retired_modules,
                    staging: &mut self.staging,
                };
                let command_buffer = self.windows.prepare_blit(&mut ops);
                let blit = command_buffer.new_blit_command_encoder();
                blit.fill_buffer(&buffer, metal::NSRange::new(offset as u64, len as u64), 0);
                blit.end_encoding();
            });
            // `pending_bound` already names this buffer, so a later host
            // write commits (and waits) before touching it.
            return Ok(());
        }
        // Nothing encoded or in flight names it — `pending_bound` is cleared
        // only after every in-flight command buffer completed — so zeroing
        // from the host is exact and costs no encoder.
        let contents = require_contents(buffer.contents().cast::<u8>())?;
        if len != 0 {
            // SAFETY: the range is inside the shared buffer and nothing
            // references it until the next encode.
            unsafe { std::ptr::write_bytes(contents.add(offset), 0, len) };
        }
        Ok(())
    }

    fn module_compile_timing(&self) -> radix_device_core::runtime::ModuleCompileTiming {
        self.compile_timing
    }

    fn counters(&self) -> DriverCounters {
        self.counters.clone()
    }

    fn last_step_gpu_times(&self) -> Vec<(u64, u64)> {
        self.windows.last_step().to_vec()
    }

    fn gpu_busy_ns(&self) -> u64 {
        self.counters.gpu_busy_ns
    }

    fn gpu_timer_available(&self) -> Option<bool> {
        self.windows.gpu_timer_available()
    }

    fn gpu_sample_launch_capacity(&self) -> Option<u64> {
        Some(GPU_SAMPLE_LAUNCH_CAPACITY)
    }

    fn set_gpu_timing(&mut self, enabled: bool) {
        self.windows.set_gpu_timing(enabled);
    }
}

/// UTF-8-decode MSL source and read its `kernel void` entry names. Both load
/// paths need the text and the names, so the two failures are reported here.
///
/// # Errors
///
/// Returns `E_METAL_DRIVER` when `source` is not UTF-8 or has no entry.
fn msl_source_and_entries(source: &[u8]) -> MetalResult<(&str, Vec<String>)> {
    let text = std::str::from_utf8(source).map_err(|_| {
        MetalError::new(
            E_METAL_DRIVER,
            "Metal module is not UTF-8 MSL source",
            false,
        )
    })?;
    let entries = msl_kernel_entry_names(text).ok_or_else(|| {
        MetalError::new(
            E_METAL_DRIVER,
            "Metal MSL source has no `kernel void` entry function",
            false,
        )
    })?;
    Ok((text, entries))
}

fn msl_kernel_entry_names(source: &str) -> Option<Vec<String>> {
    let bytes = source.as_bytes();
    let mut names = Vec::new();
    let mut cursor = 0;
    while cursor < bytes.len() {
        cursor = skip_msl_trivia(bytes, cursor);
        if cursor == bytes.len() {
            break;
        }
        if matches!(bytes[cursor], b'"' | b'\'') {
            cursor = skip_msl_literal(bytes, cursor);
            continue;
        }
        if is_msl_identifier_start(bytes[cursor]) {
            let start = cursor;
            cursor = msl_identifier_end(bytes, cursor);
            if &bytes[start..cursor] == b"kernel" {
                let void_start = skip_msl_trivia(bytes, cursor);
                let void_end = msl_identifier_end(bytes, void_start);
                if &bytes[void_start..void_end] == b"void" {
                    let name_start = skip_msl_trivia(bytes, void_end);
                    let name_end = msl_identifier_end(bytes, name_start);
                    if name_start == name_end {
                        return None;
                    }
                    names.push(source[name_start..name_end].to_owned());
                    cursor = name_end;
                }
            }
        } else {
            cursor += 1;
        }
    }
    (!names.is_empty()).then_some(names)
}

fn skip_msl_trivia(bytes: &[u8], mut cursor: usize) -> usize {
    loop {
        while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
            cursor += 1;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"//") {
            cursor += 2;
            while bytes.get(cursor).is_some_and(|byte| *byte != b'\n') {
                cursor += 1;
            }
        } else if bytes.get(cursor..cursor + 2) == Some(b"/*") {
            cursor += 2;
            while cursor + 1 < bytes.len() && &bytes[cursor..cursor + 2] != b"*/" {
                cursor += 1;
            }
            cursor = (cursor + 2).min(bytes.len());
        } else {
            return cursor;
        }
    }
}

fn skip_msl_literal(bytes: &[u8], mut cursor: usize) -> usize {
    let quote = bytes[cursor];
    cursor += 1;
    while cursor < bytes.len() {
        match bytes[cursor] {
            b'\\' => cursor = (cursor + 2).min(bytes.len()),
            byte if byte == quote => return cursor + 1,
            _ => cursor += 1,
        }
    }
    cursor
}

fn is_msl_identifier_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

fn msl_identifier_end(bytes: &[u8], mut cursor: usize) -> usize {
    while bytes
        .get(cursor)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        cursor += 1;
    }
    cursor
}

#[cfg(test)]
#[path = "fake_driver_test.rs"]
mod tests;

#[cfg(test)]
#[path = "lib_test.rs"]
mod failure_tests;

#[cfg(all(test, target_os = "macos"))]
#[path = "system_driver_hw_test.rs"]
mod system_driver_hw_test;
