//! CPU device dispatch for package test cases.
//!
//! Accepts a coherent `LoweredMirUnit` from package test linking and opens one fresh
//! single-partition CPU session per case. The returned reference-counted residency hook
//! owns the dispatcher used by the test runner; this module does not execute test functions
//! or collect test results. A session cannot be reused after its execution is torn down.
//!
//! Session/image failures return diagnostics rather than substituting reference execution.
//! Setup registers the shared CPU lane image but suppresses the normal discovery receipt
//! on stderr, keeping test reports separate from device discovery. Package linking and
//! function-identity remapping remain in `radix::program::mir`; the parent module supplies
//! session admission and image construction.

use super::{
    CpuDeviceShape, cpu_device_registry, default_cpu_workers, lowered_declares_kernels,
    open_device_session, session_dispatcher,
};
use radix::module::diagnostics::Diagnostic;
use radix::module::mir::LoweredMirUnit;
use radix::program::mir::DeviceSelection;
use radix_mir_runner::kernel_dispatch::ResidencyHook;
use std::num::NonZeroU32;
use std::path::Path;

/// Test whether validated MIR contains any compute-shader function.
///
/// Reads the lowered function metadata without opening a session or proving that a kernel
/// can be emitted for CPU dispatch. False lets the test consumer use its reference route;
/// an empty program is false as well.
#[must_use]
pub fn declares_kernels(lowered: &LoweredMirUnit<'_>) -> bool {
    lowered_declares_kernels(lowered)
}

/// Open a fresh CPU device session over `lowered` and return the kernel
/// dispatcher for one case execution. `workers` is the resolved total worker count;
/// `None` chooses half the available cores, at least one. No manifest worker lookup
/// happens here. `input` supplies package context and diagnostic locations.
///
/// The hook owns its session and must be used only with MIR from this lowered unit:
/// function, symbol, type, and resource identities are not portable between units.
/// Setup builds and installs the CPU image; it does not run the case or print a receipt.
/// Dropping the hook releases this dispatcher's ownership of the session.
///
/// # Errors
/// Returns diagnostics for session admission, image construction/compilation, missing
/// validation interner, timing overflow, or no eligible kernels (`E_DEVICE_NONE_ADMITTED`).
/// Individual omitted kernels remain named dispatcher refusals if a later call reaches them.
pub fn open_case_dispatcher(
    input: &Path,
    lowered: &LoweredMirUnit<'_>,
    workers: Option<NonZeroU32>,
) -> Result<ResidencyHook, Vec<Diagnostic>> {
    let workers = workers.or_else(default_cpu_workers);
    let mut registry = cpu_device_registry(workers);
    // `faber test` has no `--partitions`: one partition.
    let shape = CpuDeviceShape {
        workers,
        partitions: NonZeroU32::MIN,
    };
    let admitted = open_device_session(input, DeviceSelection::Cpu, &mut registry, shape)?;
    let built = session_dispatcher(input, admitted, lowered, &lowered.validated)?;
    let hook: ResidencyHook = built.dispatcher;
    Ok(hook)
}

/// Link analyzed test roots and lend the full lowering result to a device-test consumer.
///
/// Like `with_linked_test_package_mir` in the parent module, consumes `package` and uses
/// its roots plus `scope`'s remapping anchor and original function identities. No package
/// executable entry is required. The callback runs once after validation, borrowing both
/// the lowered program/companion metadata and the original-to-merged function map. Return
/// owned results in `R`; references into this scoped lowering cannot escape.
///
/// # Errors
/// Returns existing package errors or diagnostics for target qualification, invalid scope,
/// library linking, lowering, validation, or missing mapped test functions. The callback is
/// not called on failure; its own return value is wrapped unchanged in `Ok`.
pub fn with_linked_test_package_lowered_mir<R>(
    package: radix::program::analyze::AnalyzedProgram,
    scope: &radix::program::mir::TestPackageScope,
    config: &radix::module::driver::Config,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>, &radix::program::mir::TestFunctionIds) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_linked_test_package_lowered_mir(
        package,
        scope,
        config,
        &super::faber_mir_seams(),
        run,
    )
}
