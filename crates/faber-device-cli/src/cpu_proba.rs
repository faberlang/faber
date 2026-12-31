//! CPU device-session adapters for package tests (`runner` and `device-runtime` features).
//!
//! The test linker consumes already-analyzed, target-qualified package roots and lends a
//! coherent `LoweredMirUnit` plus an original-to-merged function lookup. Keep the validated
//! program, arenas, interner, and device-function metadata together: a bare MIR program is
//! not enough to build the dispatch image. Linking and remapping belong to `radix::program::mir`;
//! case selection, execution, and reporting belong to the test command and `proba`.
//!
//! Each dispatcher opener admits a fresh, single-partition CPU session, installs its image
//! in the process-wide CPU lane engine, and returns a reference-counted residency hook.
//! Setup can allocate runtime resources and compile the image, but does not execute a case
//! or print the normal discovery receipt. Session/image errors return diagnostics, never a
//! reference-execution fallback. The caller chooses the runner route for kernel-free units
//! and opens a new hook for every execution attempt because runner completion tears down
//! the previous session.

use crate::device_cli::mir_session::{
    CpuDeviceShape, cpu_device_registry, default_cpu_workers, open_device_session,
    session_dispatcher,
};
use crate::package::mir::{faber_mir_seams, lowered_declares_kernels};
use radix::module::diagnostics::Diagnostic;
use radix::module::mir::LoweredMirUnit;
use radix::program::mir::DeviceSelection;
use radix_mir_values::kernel_dispatch::ResidencyHook;
use std::num::NonZeroU32;
use std::path::Path;

/// Test whether the validated program contains any compute-shader function.
///
/// Reads lowered `shader_stage` metadata, not authored attributes or just the selected
/// case's reachable calls. True does not prove CPU image support or device admission; false
/// (including an empty program) lets the test consumer choose its ordinary runner route.
/// Does not open a session or mutate the lowered unit.
#[must_use]
pub fn declares_kernels(lowered: &LoweredMirUnit<'_>) -> bool {
    lowered_declares_kernels(lowered)
}

/// Open a CPU dispatcher for one execution attempt over `lowered`.
///
/// `workers` is the total worker count for one logical partition. `None` chooses half the
/// available parallelism, rounded down and clamped to `1..=u32::MAX`; a failed host query uses
/// one. Neither device selection nor worker defaults are read from a manifest here. `input`
/// supplies diagnostic context, not a source file to analyze.
///
/// The returned `Rc<RefCell<dyn KernelDispatcher>>` owns the session and must be used only
/// with this lowered unit: function, symbol, type, and resource identities are unit-local.
/// Image construction uses the unit's companion and device-function metadata as well as its
/// validation token. Setup installs the image in the shared CPU lane engine but neither
/// runs a case nor prints a discovery receipt. Runner completion finishes the session;
/// callers must reopen for each attempt, including repetitions. Dropping the hook releases
/// its ownership, not any other outstanding reference to the dispatcher.
///
/// # Errors
///
/// Returns diagnostics for session admission, image construction/compilation, missing
/// validation interner, timing overflow, or no eligible kernels (`E_DEVICE_NONE_ADMITTED` when
/// none was offered; an unsupported-kernel refusal with the unavailable exit class when the
/// offered kernels all refuse).
/// When some kernels are admitted, omitted or refused kernels remain named dispatcher
/// refusals if execution later reaches them; successful setup does not admit every call.
pub fn open_case_dispatcher(
    input: &Path,
    lowered: &LoweredMirUnit<'_>,
    workers: Option<NonZeroU32>,
) -> Result<ResidencyHook, Vec<Diagnostic>> {
    let workers = workers.or_else(default_cpu_workers);
    let mut registry = cpu_device_registry(workers);
    // Test execution exposes no partition setting. Keep the admission shape aligned with
    // the registry's total worker budget rather than deriving partitions from that count.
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
/// Consumes an already-analyzed, target-qualified `package` with coherent per-module arenas
/// and configuration. Its roots must be nonempty. `scope.remap_anchor` must name an analyzed
/// node; it supplies the merged identity/type space, not a required executable entry.
/// Linking retains the roots' local import closure and the anchor, and can read external
/// libraries through the product library cache. It does not reanalyze package source,
/// qualify the package, plan a CLI entry, open a device, or execute test functions.
///
/// Every `(module path, original DefId)` in `scope.functions` must resolve to exactly one
/// merged MIR function. The callback receives the validated lowered unit and that lookup
/// from the same linking run; an empty request yields an empty lookup, not an empty program.
/// It runs once on success, with its result wrapped unchanged in `Ok`. Return owned data in
/// `R`: neither borrow may escape the scoped lowering. This form retains image-building
/// metadata that the parent module's validated-program-only adapter does not expose.
///
/// # Errors
///
/// Returns existing package errors, execution-target contract mismatches, invalid root/anchor
/// scope, library linking, specialization, lowering, validation, or missing/ambiguous requested
/// function diagnostics. The callback is not called on failure.
///
/// # Panics
///
/// Panics from the callback or library-resolution callbacks propagate to the caller.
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
        &faber_mir_seams(),
        run,
    )
}

#[cfg(test)]
#[path = "cpu_proba_test.rs"]
mod tests;
