//! The in-process AMD device runtime (HIP lane).
//!
//! [`AmdRuntime`] implements `radix-device-core`'s `DeviceRuntime` over the
//! HIP runtime API, beside `radix-device-metal` and `radix-device-cuda`. It
//! mirrors the CUDA crate layer for layer, so one contract holds for both
//! vendors: there is no host binary, no process boundary, and no per-launch
//! round trip.
//!
//! Layers:
//!
//! - [`driver`]: the injectable [`AmdDriver`] boundary and its vocabulary.
//!   The driver owns the memory-protecting checks (argument widths against
//!   the kernel's real signature, buffer ranges against their allocation).
//! - [`codeobject`]: kernel signatures read from a code object's own
//!   metadata. HIP, unlike the CUDA driver, cannot report a kernel's
//!   parameter sizes.
//! - [`system`]: [`SystemAmdDriver`], the real binding. `libamdhip64` is
//!   `dlopen`'d, so the crate builds anywhere and needs no `ROCm` install; a
//!   machine without one fails closed at discovery.
//! - [`fake`]: [`FakeAmdDriver`], a host-memory driver that proves the
//!   runtime's laws on any machine.
//! - [`runtime`]: [`AmdRuntime`], handle identity, the byte
//!   budget, the compile cache, launch ids, and the mapping of driver
//!   failures onto the contract's recoverable and fatal errors.
//!
//! A kernel's launch geometry comes from the device program's launch plan
//! (`radix_kir_lower::device_program::generic_1d_workgroup`), the one place the
//! generic 1-D block size lives; this crate keeps no policy of its own. The
//! wavefront width is 64 lanes on CDNA (gfx942) and 32 on RDNA: it is read
//! from the device (`warpSize`) and reported as the collective width, never
//! assumed.
//!
//! Modules are code objects (HSACO, an ELF image). Unlike PTX they are
//! machine code for one `gfx` processor, so the producing compiler must target
//! the device's processor; a mismatch is refused at load with both names.

pub mod codeobject;
pub mod driver;
pub mod fake;
pub mod runtime;
pub mod system;

pub use driver::{
    AmdDeviceInfo, AmdDriver, AmdError, AmdErrorClass, AmdResult, AmdTransferId, BufferBinding,
    DriverArg, DriverCounters, EntrySignature, GfxTarget, GpuLaunchTiming, GpuStepTiming, HandleId,
    LoadedModule, gfx_target,
};
pub use fake::{
    FakeAmdDriver, FakeLaunch, FakePeerOp, FakeTransferOp, STAND_IN_MAGIC, stand_in_code_object,
    stand_in_entry_signatures,
};
pub use runtime::AmdRuntime;
pub use system::{SystemAmdDriver, driver_library_present};

/// No usable HIP runtime or device.
pub const E_AMD_UNAVAILABLE: &str = "E_AMD_UNAVAILABLE";
/// The driver lacks an operation the runtime requires (for example a code
/// object whose kernel metadata cannot be read).
pub const E_AMD_UNSUPPORTED: &str = "E_AMD_UNSUPPORTED";
/// A valid operation this driver does not implement yet. Unlike
/// [`E_AMD_UNSUPPORTED`] the runtime reports it as
/// `E_DEVICE_UNSUPPORTED_not_yet`, a gap rather than a permanent limit.
pub const E_AMD_UNSUPPORTED_NOT_YET: &str = "E_AMD_UNSUPPORTED_not_yet";
/// A stale, unknown, or wrong-kind handle.
pub const E_AMD_INVALID_HANDLE: &str = "E_AMD_INVALID_HANDLE";
/// A request rejected before it ran. Surfaces as `E_INVALID_ARGS` through
/// the runtime; this spelling is for driver-level diagnostics.
pub const E_AMD_REJECTED: &str = "E_AMD_REJECTED";
/// An allocation the device could not satisfy.
pub const E_AMD_OUT_OF_MEMORY: &str = "E_AMD_OUT_OF_MEMORY";
/// An asynchronous kernel fault poisoned the context: every later call fails
/// and every resident buffer is gone. Fatal to the session.
pub const E_AMD_CONTEXT_LOST: &str = "E_AMD_CONTEXT_LOST";
/// Any other driver failure; the state is unknown. Fatal to the session.
pub const E_AMD_DRIVER: &str = "E_AMD_DRIVER";

/// An AMD runtime over the real HIP driver, ready to register with a
/// `DeviceRegistry`. Nothing is loaded until discovery.
#[must_use]
pub fn system_runtime() -> AmdRuntime<SystemAmdDriver> {
    AmdRuntime::new(SystemAmdDriver::new())
}
