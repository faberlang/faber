//! Hand the linked CLIF runtime to the compiler for build-time `praefixum` evaluation.
//!
//! The compiler has no crate edge to `runtime/*`, so a process that links the runtime supplies what
//! an in-process evaluation needs: the runtime's symbol table, which resolves the JIT image's
//! imports, and the runtime's own host calls, which install the root arena and read the returned
//! cell. This module is the product side of that contract; the shims below adapt the runtime's
//! typed entry points to the compiler's opaque-pointer operations. Registration is process-wide and
//! idempotent, so the binary and a library embedding it may both call it. Code and data behind
//! these pointers are the linked runtime's, and outlive every image an evaluation builds.

use std::ffi::c_void;

use faber_rt_clif::{List, Map, Present, Record};
use radix::module::{ClifHostOps, ClifRuntimeTable, install_clif_host_ops, install_clif_runtime};

/// Register the linked runtime's symbols and host calls with the compiler.
///
/// Call once at process startup, before any compilation that may evaluate a `praefixum` site.
/// Nothing is checked or returned: the compiler's registration is first-write-wins, and a process
/// that skips this call refuses such a site by name instead of evaluating it elsewhere.
pub fn register_clif_runtime() {
    install_clif_runtime(ClifRuntimeTable::new(
        crate::package::clif_std::runtime_symbols(),
    ));
    install_clif_host_ops(host_ops());
    radix::program::mir::install_deferred_evaluator();
}

/// Return the full linked CLIF runtime and Norma symbol table for in-process JIT emission.
#[cfg(feature = "mir-clif")]
#[doc(hidden)]
pub fn clif_runtime_symbols() -> Vec<(&'static str, *const u8)> {
    crate::package::clif_std::runtime_symbols()
}

/// The runtime's evaluation entry points, adapted to the compiler's operations.
fn host_ops() -> ClifHostOps {
    ClifHostOps {
        run_with_arena: shared_run_with_arena,
        optional_cell: shared_optional_cell,
        text_string: shared_text_string,
        list_cells: shared_list_cells,
        map_cells: shared_map_cells,
        record_cells: shared_record_cells,
    }
}

/// # Safety
///
/// `body` receives the root arena pointer and must pass it only to emitted code of the matching
/// runtime ABI, which must stay callable for the duration of the call.
unsafe fn shared_run_with_arena(arguments: Vec<String>, body: &mut dyn FnMut(*const c_void)) {
    // SAFETY: the caller of `run_with_arena` obeys the runtime's arena contract.
    unsafe { faber_rt_clif::with_run_arena(arguments, |arena| body(arena)) }
}

/// # Safety
///
/// `handle` is null or a live present-optional allocation of this runtime.
unsafe fn shared_optional_cell(handle: *const c_void) -> Option<(i32, i64)> {
    // SAFETY: the caller passes a nullable live optional handle.
    unsafe { faber_rt_clif::optional_cell(handle.cast::<Present>()) }
}

/// # Safety
///
/// `handle` is a live text handle of this runtime.
unsafe fn shared_text_string(handle: *const c_void) -> String {
    // SAFETY: the caller passes a live text handle.
    unsafe { faber_rt_clif::text_string(handle.cast::<u8>()) }
}

/// # Safety
///
/// `handle` is a live list or tuple handle of this runtime.
unsafe fn shared_list_cells(handle: *const c_void) -> Vec<(i32, i64)> {
    // SAFETY: the caller passes a live list handle.
    unsafe { faber_rt_clif::list_cells(handle.cast::<List>()) }
}

/// # Safety
///
/// `handle` is a live map or ledger handle of this runtime.
unsafe fn shared_map_cells(handle: *const c_void) -> Vec<(i32, i64, i32, i64)> {
    // SAFETY: the caller passes a live map handle.
    unsafe { faber_rt_clif::map_cells(handle.cast::<Map>()) }
}

/// # Safety
///
/// `handle` is a live record handle of this runtime.
unsafe fn shared_record_cells(handle: *const c_void) -> Vec<(String, i32, i64)> {
    // SAFETY: the caller passes a live record handle.
    unsafe { faber_rt_clif::record_cells(handle.cast::<Record>()) }
}

/// Run one standalone `.fab` source file on the Cranelift JIT with the CPU device bridge enabled.
///
/// Builds the default standalone configuration with optional reader-locale override and
/// sequential host-kernel lowering, then delegates to [`super::cmd_run_clif_jit`] with
/// [`radix::program::mir::DeviceSelection::Cpu`] so dense tensors and device kernels execute
/// through the CPU session bridge. Compilation failures and program execution terminate the
/// current process with the standard product exit status.
#[cfg(feature = "run")]
pub fn run_standalone_clif_jit_on_cpu(
    input: &std::path::Path,
    locale: Option<&str>,
    host_kernels: bool,
    program_args: &[String],
) {
    let analysis =
        super::no_package_config_with_locale(radix::module::codegen::Target::MirClif, locale, None)
            .ok()
            .map(|(mut config, pack)| {
                if host_kernels {
                    config = config.with_host_kernels();
                }
                (config, pack)
            });
    super::cmd_run_clif_jit(
        input,
        locale,
        None,
        super::KernelPolicy::default(),
        analysis,
        radix::program::mir::DeviceSelection::Cpu,
        super::mir::CpuDeviceShape::default(),
        false,
        super::HostRunRouting {
            package: false,
            no_package: true,
        },
        program_args,
        None,
        radix::services::DiagnosticMode::Normal,
    );
}
