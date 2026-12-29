//! Device, cluster, and GPU kernel orchestration runtime for Faber.
//!
//! Provides a single dependency edge (`faber-device-runtime`) for `crates/faber`
//! over the core, CPU, cluster, Metal, CUDA, and AMD device driver crates.

#![allow(clippy::result_large_err)]

pub use radix_device_amd;
pub use radix_device_cluster;
pub use radix_device_core;
pub use radix_device_cpu;
pub use radix_device_cuda;
#[cfg(target_os = "macos")]
pub use radix_device_metal;

/// Translation of discovery and admission facts into a neutral capability provider.
pub mod capability_provider;

/// Explicit cluster configuration, worker service, and package execution over opened workers.
pub mod cluster;
/// Device program orchestration, image compilation, KIR printing, and session dispatch.
pub mod device;
/// KIR inspection and target printer output (compile-time only).
#[cfg(feature = "device")]
pub mod device_kernels;
/// AMDGCN external plugin invocation for KIR kernel printing.
#[cfg(feature = "device")]
pub mod device_kernels_amd;
/// NVPTX external plugin invocation for KIR kernel printing.
#[cfg(feature = "device")]
pub mod device_kernels_cuda;
/// Metal external plugin invocation for KIR kernel printing.
#[cfg(feature = "device")]
pub mod device_kernels_metal;
/// Session-scoped verified capability cache for CUDA and Metal KIR emitters.
#[cfg(feature = "device")]
pub(crate) mod emitter_session;
/// Exit-status constants and diagnostic class tags shared with `faber`.
pub mod exit_status;
/// Product policy at the boundary between device selection and runtime admission.
pub mod host_factory;
/// Pre-fork CPU device image preparation for `faber test`.
#[cfg(all(feature = "run", feature = "mir-clif"))]
pub mod prepared_cpu;
/// Owned device-run receipts, transfer counters, streaming metrics, and KIR launch summaries.
pub mod receipt;
/// Registry sources for kernel-gated device routes.
pub mod registry_source;
/// Admitted device sessions, reachability filtering, and KIR-only admission refusal builders.
pub mod session;
/// System and CPU device-registry construction and worker/partition admission shapes.
pub mod system_registry;

#[cfg(test)]
pub mod test_support;

/// Install the host's compiler reentry command for locally spawned cluster workers.
/// Configure this before starting runtime work; it is shared across worker threads.
///
/// # Errors
/// Returns the callback if reentry was already configured.
pub fn configure_worker_reentry(
    factory: fn() -> std::io::Result<std::process::Command>,
) -> Result<(), fn() -> std::io::Result<std::process::Command>> {
    WORKER_REENTRY.set(factory)
}

static WORKER_REENTRY: std::sync::OnceLock<fn() -> std::io::Result<std::process::Command>> =
    std::sync::OnceLock::new();

fn worker_reentry_command() -> std::io::Result<std::process::Command> {
    match WORKER_REENTRY.get() {
        Some(factory) => factory(),
        None => Ok(std::process::Command::new(std::env::current_exe()?)),
    }
}
