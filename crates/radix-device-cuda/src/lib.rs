//! The in-process CUDA device runtime (gpu-reset, CUDA lane).
//!
//! [`CudaRuntime`] implements `radix-device-core`'s `DeviceRuntime` over the
//! CUDA Driver API, beside `radix-device-metal`. It replaces the
//! child-process CUDA host: there is no host binary, no process boundary,
//! and no per-launch round trip.
//!
//! Layers:
//!
//! - [`driver`]: the injectable [`CudaDriver`] boundary and its vocabulary.
//!   The driver owns the memory-protecting checks (argument widths against
//!   the kernel's real signature, buffer ranges against their allocation).
//! - [`system`]: [`SystemCudaDriver`], the real binding. `libcuda` is
//!   `dlopen`'d, so the crate builds anywhere and needs no CUDA toolkit; a
//!   machine without a driver fails closed at discovery.
//! - [`fake`]: [`FakeCudaDriver`], a host-memory driver that proves the
//!   runtime's laws on any machine.
//! - [`runtime`]: [`CudaRuntime`], handle identity, the byte budget, the
//!   compile cache, launch ids, and the mapping of driver failures onto the
//!   contract's recoverable and fatal errors.
//!
//! A kernel's launch geometry comes from the device program's launch plan
//! (`radix_kir_lower::device_program::generic_1d_workgroup`), the one place the
//! generic 1-D block size lives; this crate keeps no policy of its own.
//!
//! Modules are PTX text. The KIR PTX printer's output reaches here unchanged:
//! the driver JITs it for whatever the device is, so an `sm_80` image runs on
//! `sm_120` and no architecture is chosen in this crate.

pub mod batch_machine;
pub mod driver;
pub mod fake;
pub mod runtime;
pub mod stream_bracket;
pub mod system;

pub use driver::{
    BufferBinding, CudaDeviceInfo, CudaDriver, CudaError, CudaErrorClass, CudaResult,
    CudaTransferId, DriverArg, DriverCounters, EntrySignature, FunctionAttributes, GpuLaunchTiming,
    GpuStepTiming, HandleId, LoadedModule,
};
pub use fake::{FakeCudaDriver, FakeLaunch, FakePeerOp, FakeTransferOp, ptx_entry_signatures};
use radix_device_core::error::HostResult;
use radix_device_core::runtime::DeviceRuntime;
use radix_device_core::span::{ChildFactory, SpanningRuntime};
pub use runtime::CudaRuntime;
pub use system::{SystemCudaDriver, driver_library_present};

/// No usable CUDA driver or device.
pub const E_CUDA_UNAVAILABLE: &str = "E_CUDA_UNAVAILABLE";
/// The driver lacks an operation the runtime requires (for example a driver
/// too old to report kernel parameter sizes).
pub const E_CUDA_UNSUPPORTED: &str = "E_CUDA_UNSUPPORTED";
/// A valid operation this driver does not implement yet. Unlike
/// [`E_CUDA_UNSUPPORTED`] the runtime reports it as
/// `E_DEVICE_UNSUPPORTED_not_yet`, a gap rather than a permanent limit.
pub const E_CUDA_UNSUPPORTED_NOT_YET: &str = "E_CUDA_UNSUPPORTED_not_yet";
/// A stale, unknown, or wrong-kind handle.
pub const E_CUDA_INVALID_HANDLE: &str = "E_CUDA_INVALID_HANDLE";
/// A request rejected before it ran. Surfaces as `E_INVALID_ARGS` through
/// the runtime; this spelling is for driver-level diagnostics.
pub const E_CUDA_REJECTED: &str = "E_CUDA_REJECTED";
/// An allocation the device could not satisfy.
pub const E_CUDA_OUT_OF_MEMORY: &str = "E_CUDA_OUT_OF_MEMORY";
/// An asynchronous kernel fault poisoned the context: every later call fails
/// and every resident buffer is gone. Fatal to the session.
pub const E_CUDA_CONTEXT_LOST: &str = "E_CUDA_CONTEXT_LOST";
/// Any other driver failure; the state is unknown. Fatal to the session.
pub const E_CUDA_DRIVER: &str = "E_CUDA_DRIVER";

/// A CUDA runtime over the real driver, ready to register with a
/// `DeviceRegistry`. Nothing is loaded until discovery.
#[must_use]
pub fn system_runtime() -> CudaRuntime<SystemCudaDriver> {
    CudaRuntime::new(SystemCudaDriver::new())
}

/// A private-copy spanning runtime over `make`'s drivers: one
/// [`CudaRuntime`] per partition, each with its own driver (so its own
/// primary-context binding), built lazily as the partitions open. With
/// `across_devices` the registry admits one physical device per partition and
/// each child binds its partition's device; without it every partition binds
/// the one lowest-ordinal device (copies on one GPU, for tests).
fn spanning<D>(
    mut make: impl FnMut() -> D + Send + 'static,
    across_devices: bool,
) -> HostResult<SpanningRuntime>
where
    D: CudaDriver + 'static,
{
    let factory: ChildFactory =
        Box::new(move || Ok(Box::new(CudaRuntime::new(make())) as Box<dyn DeviceRuntime>));
    if across_devices {
        SpanningRuntime::across_devices(factory)
    } else {
        SpanningRuntime::new(factory)
    }
}

/// A CUDA runtime over the real driver that spans physical devices, ready to
/// register with a `DeviceRegistry` when `--partitions N` asks for more than
/// one partition: `N` partitions on the `N` lowest-ordinal healthy devices,
/// one runtime, driver and primary context each. Nothing is loaded until
/// discovery. One partition behaves as [`system_runtime`] does.
///
/// # Errors
///
/// The first child's construction failure (none today: construction loads
/// nothing).
pub fn system_spanning_runtime() -> HostResult<SpanningRuntime> {
    spanning(SystemCudaDriver::new, true)
}

/// The runtime `faber run --device cuda --partitions N` registers: the plain
/// [`system_runtime`] for one partition (exactly today's path), the
/// device-spanning runtime for more. A spanning construction that failed would
/// leave the plain runtime registered, which refuses more than one partition:
/// the request still fails closed.
#[must_use]
pub fn system_runtime_for_partitions(partitions: u32) -> Box<dyn DeviceRuntime> {
    if partitions > 1
        && let Ok(spanning) = system_spanning_runtime()
    {
        return Box::new(spanning);
    }
    Box::new(system_runtime())
}

/// Private copies of every buffer on the one lowest-ordinal device, one
/// runtime and driver per partition: the multi-partition transport on a
/// single-GPU machine. Rust-API only (the counterpart of Metal's
/// `PrivateCopies`); no CLI spelling reaches it.
///
/// # Errors
///
/// As [`system_spanning_runtime`].
pub fn system_private_copies_runtime() -> HostResult<SpanningRuntime> {
    spanning(SystemCudaDriver::new, false)
}

/// [`system_private_copies_runtime`] with every pair host-staged, as on a
/// machine whose GPUs have no peer link: the fallback transport on a
/// single-GPU machine. Rust-API only.
///
/// # Errors
///
/// As [`system_spanning_runtime`].
pub fn system_private_copies_host_staged_runtime() -> HostResult<SpanningRuntime> {
    spanning(|| SystemCudaDriver::new().without_peer_links(), false)
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
