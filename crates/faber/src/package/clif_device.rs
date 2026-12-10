//! Device-session bridge for `faber run --target clif-jit` on kernel packages (K4).
//!
//! The Cranelift JIT compiles the host half of a kernel package against the
//! [`radix_mir_clif::abi::device`] symbol family; this module installs the
//! implementations behind those symbols before the image runs and removes them
//! after. The bridge owns two things for the image's lifetime: the CPU device
//! session's kernel dispatcher (the exact [`SessionKernelDispatcher`] the
//! interpreted `--device cpu` route drives, so launches, publication and fault
//! delivery follow one proven path) and a registry mapping nonzero `i64`
//! handles to host tensor values (the same `TensorValue` cells the runner
//! marshals, so element encoding, residency and shape failures are the
//! oracle's own behavior).
//!
//! Every symbol runs on the thread that runs the program entry; the state is
//! thread-local and the dispatcher is single-threaded (`Rc`), matching the
//! interpreter's ownership. Failures terminate the process through the
//! runtime's trap with the interpreter's message, mirroring how an internal
//! runner error ends an interpreted run; there is no recovery back into JIT
//! code.
//!
//! The default engine (no `--target`) prepares a kernel package once and builds its device image
//! and dispatcher once. If the JIT then refuses the host half at compile time, nothing has run,
//! and the interpreter runs the entry over that same preparation and dispatcher
//! ([`run_default_kernel_package`]); the package is never analyzed and lowered a second time to
//! interpret what was just prepared. The explicit target never falls back.

// `run` enables `test-device` in the private workspace; the public export removes it.
use std::cell::RefCell;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use faber_rt_clif::{Arena, List};
use radix::module::Diagnostic;
use radix::module::lexer::Span;
use radix::program::mir::DeviceSelection;
use radix_mir::{
    MirFunctionId, MirShapeBinding, MirShapeCheck, MirShapeExpr, MirShapeRelation, MirType,
};
use radix_mir_clif::abi::{self, device};
use radix_mir_values::dense::{DenseKind, DenseStorage, RecordLayout};
use radix_mir_values::kernel_dispatch::KernelDispatcher;
use radix_mir_values::tensor_edge::{
    BuiltinEdgePolicy, RunnerTensorEdgeDescriptor, TensorEdgeResolution,
};
use radix_mir_values::value::TensorValue;
use radix_mir_values::{
    DenseDecodeError, Value, decode_dense_tensor, exact_f64_sum,
    recoverable_shape_expression_value, tensor_value_filled, tensor_value_kind,
};
use radix_runtime_contract::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_BROADCAST_SHAPE, ERR_CREA_INVALID_SHAPE,
    ERR_ELEMENT_COUNT_OVERFLOW, ERR_INDEX_OUT_OF_BOUNDS, ERR_PONDE_INVALID_INDEX,
    ERR_SECTIO_WINDOW_BOUNDS, ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH, ERR_TENSOR_EDGE_NOT_SHIFTED,
    ERR_TENSOR_EDGE_POLICY_INVALID, ERR_TENSOR_EDGE_RANK_MISMATCH, tensor_flat_offset,
    tensor_shape_element_count, tensor_window_offset,
};

#[cfg(feature = "test-device")]
mod blocks;

#[cfg(all(test, feature = "test-device"))]
mod store_trap_test;

use super::clif_jit::{FailureRendering, run_device_image};
use super::clif_registry::{RootStack, Tensor, TensorRegistry};
#[cfg(feature = "test-device")]
use super::device::SessionKernelDispatcher;
#[cfg(feature = "test-device")]
use super::mir::{AdmittedDeviceSession, CpuDeviceShape, DeviceGpuTiming, DeviceRunReceipt};

#[path = "clif_tensor_rows.rs"]
mod tensor_rows;

#[path = "clif_tensor_indexed.rs"]
mod tensor_indexed;

#[path = "clif_device_cells.rs"]
mod cells;

#[path = "clif_device_packed_image.rs"]
mod packed_image;

#[path = "clif_device_lift.rs"]
mod lift;

#[path = "clif_device_views.rs"]
mod views;

// The `cells`, `lift` and `views` re-imports are read only by the in-crate
// device test modules, so a shipping (non-test) build sees them as unused.
#[allow(unused_imports)]
use cells::{
    byte_list_tensor, byte_view_tensor, cell_value, collect_if_due, encode_struct_from_spec,
    frame_enter, frame_leave, genus_struct_value, integer_cell_value, kind_from_code, list_cells,
    lookup_tensor, push_cell, read_text_cell, shape_argument_value, shape_from_list,
    sparse_nonzero_count, tensor_copy_into, tensor_create, tensor_create_lanes, tensor_empty,
    tensor_extremum, tensor_fill, tensor_fill_row, tensor_flat_failure, tensor_flatten,
    tensor_from_bytes, tensor_from_flat, tensor_from_flat_lanes, tensor_from_record_bytes,
    tensor_get, tensor_get_opt, tensor_get_rank1, tensor_handle, tensor_index,
    tensor_index_unchecked, tensor_kind_from_code, tensor_length, tensor_pin, tensor_rank,
    tensor_set, tensor_set_index_unchecked, tensor_slice_view_copy_into, tensor_sum, text_cell,
    value_cell,
};
#[allow(unused_imports)]
use lift::{
    lift_result_tensor, lift_result_value, lift_values, narrow_f64, tensor_arithmetic,
    tensor_float_extremum, tensor_fma, tensor_ldexp_scalar, tensor_ldexp_tensor, tensor_lift,
    tensor_map, tensor_map2, tensor_matmul, tensor_method, tensor_narrow_checked,
    tensor_narrow_failure, tensor_select, tensor_store, value_as_float,
};
use packed_image::{
    packed_tensor_from_bytes, packed_tensor_from_words, packed_tensor_to_bytes,
    packed_tensor_to_words,
};
#[allow(unused_imports)]
use views::{
    duplicate_tensor_value, reshape_tensor_view, slice_tensor_view, tensor_duplicate,
    tensor_expand, tensor_extent, tensor_limes_builtin, tensor_limes_custom, tensor_materialize,
    tensor_mean, tensor_reshape, tensor_shape, tensor_shape_check, tensor_shape_size,
    tensor_shaped_compare, tensor_shift, tensor_slice, tensor_slice_nd, tensor_transpose,
    tensor_whole_eq,
};

#[cfg(feature = "test-device")]
const CLIF_JIT_REFERENCE_KERNEL_DEVICE_UNAVAILABLE: &str =
    "clif_jit_reference_kernel_device_unavailable";

/// Build the structured refusal for `--device interpreter` when an explicit CLIF-JIT kernel route
/// has no device session. The issue and selection arguments identify this route independently of
/// the message text; the usage class retains its existing exit status.
#[cfg(feature = "test-device")]
fn clif_jit_reference_kernel_device_unavailable() -> Diagnostic {
    crate::exit_status::usage_diagnostic_error(
        "`--device interpreter` has no device session for kernel packages on `--target clif-jit`",
    )
    .with_arg("issue", CLIF_JIT_REFERENCE_KERNEL_DEVICE_UNAVAILABLE)
    .with_arg(crate::exit_status::DEVICE_ARG, "interpreter")
    .with_arg("target", "clif-jit")
}

/// The device-bridge half of `faber run --target clif-jit`.
///
/// `analysis` is the run command's Cranelift-targeted config result (with the
/// requested device mode already applied) and the diagnostics pack it selected;
/// a configuration failure is `None` and falls through, because the generic JIT
/// compile reports it. Preparation runs exactly like the interpreter's device
/// route. Kernel packages claim the device-session route; kernel-free tensor
/// programs use the same bridge without opening a session, and other kernel-free
/// units fall through to generic JIT compilation. The resolved device selection
/// and shape are used for admission; reference is refused for kernels because
/// it has no device session.
///
/// A unit that needs package preparation (`package_prep`) and fails to prepare would otherwise
/// reach the generic compile, which binds no `@ cli` operands, so nothing has run and this returns
/// reported here like any other preparation failure.
#[cfg(feature = "test-device")]
pub(super) fn run_if_kernel_package(
    analysis: Option<(
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    )>,
    input: &Path,
    program_args: &[String],
    selection: DeviceSelection,
    shape: CpuDeviceShape,
    diagnostic_mode: radix::services::DiagnosticMode,
    package_prep: bool,
    stats: bool,
    route_timing: &std::cell::Cell<Option<radix::program::mir::MirPreparationTiming>>,
) {
    let Some((config, pack)) = analysis else {
        // The generic compile reports the configuration failure.
        return;
    };
    let rendering = FailureRendering {
        mode: diagnostic_mode,
        pack: pack.clone(),
    };
    let outcome = run_clif_jit_on_device(
        &config,
        input,
        program_args,
        selection,
        shape,
        Route::Explicit {
            rendering: &rendering,
            stats,
            route_timing,
        },
        package_prep,
    );
    if stats && let DeviceJitOutcome::Refused(ref diagnostics) = outcome {
        crate::postprocess::print_diagnostics(diagnostics, diagnostic_mode, pack.as_ref());
        crate::exit_status::exit_for_run_diagnostic(&diagnostics[0]);
    }
    match outcome {
        DeviceJitOutcome::KernelFree => {}
        DeviceJitOutcome::PrepareFailed(diagnostics)
        | DeviceJitOutcome::Failed(diagnostics)
        | DeviceJitOutcome::HostDeclined(diagnostics)
        | DeviceJitOutcome::Refused(diagnostics) => {
            crate::postprocess::print_diagnostics(&diagnostics, diagnostic_mode, pack.as_ref());
            eprintln!("compilation failed");
            crate::exit_status::exit_for_compile_failure(&diagnostics);
        }
        DeviceJitOutcome::Ran(never) => match never {},
    }
}

/// What the default engine learned from one attempt at a kernel program.
#[cfg(feature = "test-device")]
pub(super) enum DefaultKernelRoute {
    /// The route did not claim the input: the prepared unit declares no kernel. The generic JIT
    /// compile follows; nothing has executed.
    NotClaimed,
    /// Preparation failed before claiming a non-package-prepared unit.
    PrepareFailed(Vec<Diagnostic>),
    /// The attempt failed before any program code ran: preparation, device admission or image
    /// construction. The caller reports these diagnostics and exits.
    Deferred(Vec<Diagnostic>),
    /// The JIT refused the host half of a kernel program: the `ENGINE001` refusal, which the
    /// caller reports. Nothing has run.
    Refused(Vec<Diagnostic>),
    /// The JIT refused a kernel-free program prepared as a package. Nothing has run and no
    /// device session exists, so the caller announces the refusal and interprets the input.
    HostDeclined(Vec<Diagnostic>),
}

/// The default engine's attempt at a kernel program on the resolved device (K4 as the default).
///
/// The host half JIT-compiles against the bridge and its kernels dispatch through the session the
/// interpreted route would open for `selection` and `shape`: the same admission, worker budget,
/// partition spanning and device image, so device selection rules, `--threads` and `--partitions`
/// mean what they mean there. The device receipt is printed once, immediately before the program
/// runs, whichever engine runs it. A successful attempt never returns; the accepted image owns the
/// process.
///
/// The package is prepared once. When the JIT refuses the host half, `ENGINE001` ends the run
/// before any program effects begin; the host program is never retried on the interpreter.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "test-device")]
pub(super) fn run_default_kernel_package(
    config: &radix::module::driver::Config,
    input: &Path,
    program_args: &[String],
    selection: DeviceSelection,
    shape: CpuDeviceShape,
    debug_note: bool,
    banner: super::clif_jit::EngineBanner,
    pre_exec_cleanup: Option<super::clif_jit::PreExecCleanup>,
    rendering: &FailureRendering,
    package_prep: bool,
    stats_reporter: Option<JitStatsReporter>,
    cluster: Option<&crate::package::cluster::ClusterTopology>,
) -> DefaultKernelRoute {
    match run_clif_jit_on_device(
        config,
        input,
        program_args,
        selection,
        shape,
        Route::Default {
            debug_note,
            banner,
            pre_exec_cleanup,
            rendering,
            stats_reporter,
            cluster,
        },
        package_prep,
    ) {
        // A package-prepared program that failed to prepare (a bad operand, say) must not fall
        // through to the generic compile, which binds no options: the interpreter reports it.
        DeviceJitOutcome::PrepareFailed(diagnostics) if package_prep => {
            DefaultKernelRoute::Deferred(diagnostics)
        }
        DeviceJitOutcome::PrepareFailed(diagnostics) => {
            DefaultKernelRoute::PrepareFailed(diagnostics)
        }
        DeviceJitOutcome::KernelFree => DefaultKernelRoute::NotClaimed,
        DeviceJitOutcome::HostDeclined(diagnostics) => {
            DefaultKernelRoute::HostDeclined(diagnostics)
        }
        // Admission and image failures are reported by the interpreter route's own preparation,
        // identically, before anything runs; its execution gate stays closed.
        DeviceJitOutcome::Failed(diagnostics) => DefaultKernelRoute::Deferred(diagnostics),
        DeviceJitOutcome::Refused(diagnostics) => DefaultKernelRoute::Refused(diagnostics),
        DeviceJitOutcome::Ran(never) => match never {},
    }
}

#[cfg(feature = "test-device")]
type JitStatsReporter = Rc<dyn Fn(DeviceRunReceipt, Option<radix_mir_values::RunnerStats>, i32)>;

/// Preparation and image-build clocks retained by the JIT bridge until device completion.
#[derive(Debug, Clone, Default)]
#[cfg(feature = "test-device")]
struct JitBuildPhases {
    host_compile_ns: u64,
    image_kernel_construction_ns: std::collections::BTreeMap<String, u64>,
    image_entry_sources: std::collections::BTreeMap<String, String>,
    prepare_ns: u64,
    package_analysis_ns: u64,
    mir_lowering_ns: u64,
    image_build_ns: u64,
    image_kernel_count: u64,
    image_build_ns_per_kernel: u64,
    image_emission_ns: u64,
    image_ptx_compile_ns: u64,
    metal_library_compile_ns: u64,
    metal_pipeline_compile_ns: u64,
    module_compile_ns: u64,
}

/// Which command route drives the bridge, and so when it reports and what a refusal means.
#[derive(Clone)]
#[cfg(feature = "test-device")]
enum Route<'a> {
    /// `--target clif-jit`: admission prints its receipt at once and every failure is final.
    Explicit {
        /// How a device failure the running program raises is rendered.
        rendering: &'a FailureRendering,
        /// Whether unmetered bridge execution must be refused.
        stats: bool,
        /// Route-selection preparation clocks for the host-only stats path.
        route_timing: &'a std::cell::Cell<Option<radix::program::mir::MirPreparationTiming>>,
    },
    /// The default engine: admission is silent, the receipt prints just before the program runs,
    /// and a refusal of the host half is an `ENGINE001` refusal.
    Default {
        /// The run `--debug` switch: name the engine on stderr when the image is accepted.
        debug_note: bool,
        /// Whether to emit the engine and device receipt banners on stderr.
        banner: super::clif_jit::EngineBanner,
        /// Optional staged temporary backing released before executing the JIT image.
        pre_exec_cleanup: Option<super::clif_jit::PreExecCleanup>,
        /// How a device failure the running program raises is rendered.
        rendering: &'a FailureRendering,
        /// Optional device report emitted after the JIT host completes its final flush.
        stats_reporter: Option<JitStatsReporter>,
        /// Optional validated GPU cluster topology replacing local device discovery.
        cluster: Option<&'a crate::package::cluster::ClusterTopology>,
    },
}

#[cfg(feature = "test-device")]
impl Route<'_> {
    /// How a device failure the running program raises is rendered.
    fn rendering(&self) -> &FailureRendering {
        match self {
            Self::Explicit { rendering, .. } | Self::Default { rendering, .. } => rendering,
        }
    }

    /// Whether this route emits the engine and device-receipt banners on stderr.
    const fn shows_banner(&self) -> bool {
        match self {
            Self::Explicit { .. } => true,
            Self::Default { banner, .. } => {
                matches!(banner, super::clif_jit::EngineBanner::Show)
            }
        }
    }

    /// Release any staged temporary file/directory before transferring control to user code.
    fn release_staged_cleanup(&self) {
        if let Self::Default {
            pre_exec_cleanup: Some(cleanup),
            ..
        } = self
        {
            drop(cleanup.borrow_mut().take());
        }
    }
}

/// The claimed-or-not outcome of one device-bridge JIT attempt.
#[cfg(feature = "test-device")]
enum DeviceJitOutcome {
    /// The prepared unit declares no kernel; the caller falls through to the
    /// generic kernel-free JIT compile, and nothing has executed here.
    KernelFree,
    /// The unit could not be prepared in the interpreter's shape, so no kernel was seen. The
    /// explicit target reports it; the default engine leaves it to the generic JIT compile.
    PrepareFailed(Vec<Diagnostic>),
    /// The route claimed the input (it declares a kernel) and failed before executing anything:
    /// device admission or image construction.
    Failed(Vec<Diagnostic>),
    /// The JIT lowering refused the host half, or a shape the bridge does not carry; nothing has
    /// executed. The explicit route carries the lowering's refusal; the default route carries the
    /// `ENGINE001` refusal that names it.
    Refused(Vec<Diagnostic>),
    /// The JIT lowering refused the host half of a kernel-free program prepared as a package, which
    /// has no device session to continue from. Nothing has executed; the default route interprets the input.
    HostDeclined(Vec<Diagnostic>),
    /// The image ran and owns the process exit; never constructed on failure.
    Ran(Infallible),
}

/// A failure of the prepared half: where it came from decides what the default route does next.
#[cfg(feature = "test-device")]
enum BoundFailure {
    /// Admission or image construction; the interpreted route reports it the same.
    Failed(Vec<Diagnostic>),
    /// A JIT refusal of the host half; nothing has run.
    Refused(Vec<Diagnostic>),
}

/// The JIT emission of the host half over the bridge: production uses
/// [`radix_mir_clif::emit_jit_with_device`]; a test substitutes a refusal so the route's handling
/// of a declined host half does not depend on which programs the JIT happens to decline.
#[cfg(feature = "test-device")]
type EmitHost = fn(
    &radix_mir::ValidatedMir<'_>,
    &radix::module::lexer::Interner,
    &[(&str, *const u8)],
    &radix_mir_clif::capability::DeviceRoute,
) -> Result<radix_mir_clif::JitProgram, radix_mir_clif::ClifError>;

/// Prepare a kernel package and run its host half as a JIT image over the
/// device-session bridge (K4): kernels dispatch through the device session the
/// interpreted route would open for `selection` and `shape`, tensors are
/// bridge-registry handles, and the entry shim finishes the session before the
/// run status.
///
/// The config is the run command's interpreter-shaped config with the
/// requested device mode; this function owns the JIT emission itself. Success never
/// returns: the accepted image owns the process. A package whose recorded constant CLI
/// status is nonzero with a non-integer entry is refused by name rather than dropping
/// the status on the JIT's zero-return convention.
///
/// # Errors
///
/// The outcome carries admission, preparation, image/dispatcher construction, or JIT
/// emission diagnostics; nothing has executed when any of them fire.
#[cfg(feature = "test-device")]
fn run_clif_jit_on_device(
    config: &radix::module::driver::Config,
    input: &Path,
    program_args: &[String],
    selection: DeviceSelection,
    shape: CpuDeviceShape,
    route: Route<'_>,
    package_prep: bool,
) -> DeviceJitOutcome {
    run_clif_jit_on_device_with(
        config,
        input,
        program_args,
        selection,
        shape,
        route,
        package_prep,
        radix_mir_clif::emit_jit_with_device,
    )
}

/// [`run_clif_jit_on_device`] over a chosen host-half emission step.
///
/// `package_prep` marks a unit that needs the interpreter's package preparation: its entry declares
/// an `@ cli` surface, or it is a lone file importing a sibling module. This preparation binds the
/// operands and options and links the imports exactly as the interpreter's package route does,
/// which the generic kernel-free compile cannot, so a kernel-free unit that needs it is
/// JIT-compiled here too, without a device session, rather than reported as
/// [`DeviceJitOutcome::KernelFree`].
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "test-device")]
fn run_clif_jit_on_device_with(
    config: &radix::module::driver::Config,
    input: &Path,
    program_args: &[String],
    selection: DeviceSelection,
    shape: CpuDeviceShape,
    route: Route<'_>,
    package_prep: bool,
    emit: EmitHost,
) -> DeviceJitOutcome {
    let input_path = crate::package::absolutize_path(input);
    let prepare_started = Instant::now();
    let mut host = radix_mir_values::StdioHost::with_argumenta(program_args.to_vec());
    let args = program_args.to_vec();
    let outcome = radix::program::mir::with_interpreted_bound_package_mir_with_timing(
        config,
        &input_path,
        &mut host,
        &crate::package::mir::faber_mir_seams(),
        |lowered, validated, exit_code, _host, preparation_timing| {
            let prepare_ns = wall_nanoseconds(prepare_started);
            if let Route::Explicit { route_timing, .. } = &route {
                route_timing.set(Some(preparation_timing));
            }
            if matches!(&route, Route::Explicit { stats: true, .. })
                && ((crate::package::mir::lowered_declares_kernels(lowered)
                    && has_reachable_kernels(validated, lowered))
                    || has_host_tensors(validated))
            {
                return Ok(DeviceJitOutcome::Refused(vec![
                    crate::engine_route::host_interpreter_diagnostic(
                        &crate::engine_route::HostFallback::Stats,
                    ),
                ]));
            }
            if !crate::package::mir::lowered_declares_kernels(lowered)
                || !has_reachable_kernels(validated, lowered)
            {
                if matches!(
                    &route,
                    Route::Default {
                        stats_reporter: Some(_),
                        ..
                    }
                ) {
                    return Ok(DeviceJitOutcome::KernelFree);
                }
                let host_tensors = has_host_tensors(validated);
                if !package_prep && !host_tensors {
                    return Ok(DeviceJitOutcome::KernelFree);
                }
                if host_tensors {
                    return Ok(run_bound_host_tensors(
                        &input_path,
                        validated,
                        exit_code,
                        &args,
                        &route,
                    ));
                }
                return Ok(run_bound_cli_host(
                    &input_path,
                    validated,
                    exit_code,
                    &args,
                    &route,
                ));
            }
            if crate::package::mir::lowered_declares_kernels(lowered)
                && selection == DeviceSelection::Interpreter
            {
                return Ok(DeviceJitOutcome::Failed(vec![
                    clif_jit_reference_kernel_device_unavailable(),
                ]));
            }
            let admitted = match &route {
                Route::Default {
                    cluster: Some(topology),
                    ..
                } => AdmittedDeviceSession::open_cluster(&input_path, topology.config.clone()),
                _ => open_selected_device_session(&input_path, selection, shape),
            };
            let mut admitted = match admitted {
                Ok(admitted) => admitted,
                Err(diagnostics) => {
                    return Ok(DeviceJitOutcome::Failed(clif_jit_refusal_diagnostics(
                        input,
                        validated,
                        diagnostics,
                    )));
                }
            };
            if matches!(&route, Route::Explicit { .. }) {
                eprintln!("{}", admitted.receipt);
            }
            admitted.deterministic_kernels = config.deterministic_kernels;
            admitted.providers_none = config.providers_none;
            admitted.stream_chunk_bytes = config.stream_chunk_bytes;
            match run_bound_clif_jit_on_device(
                &input_path,
                admitted,
                lowered,
                PreparedJitHost {
                    validated,
                    exit_code,
                    args: &args,
                    prepare_ns,
                },
                shape,
                &route,
                emit,
                preparation_timing,
            ) {
                Ok(never) => Ok(DeviceJitOutcome::Ran(never)),
                Err(BoundFailure::Failed(diagnostics)) => Ok(DeviceJitOutcome::Failed(diagnostics)),
                Err(BoundFailure::Refused(diagnostics)) => match &route {
                    Route::Explicit { .. } => Ok(DeviceJitOutcome::Refused(diagnostics)),
                    Route::Default { .. } => {
                        Ok(DeviceJitOutcome::Refused(vec![host_decline_refusal(
                            &diagnostics,
                        )]))
                    }
                },
            }
        },
    );
    match outcome {
        Ok(outcome) => outcome,
        Err(diagnostics) => DeviceJitOutcome::PrepareFailed(diagnostics),
    }
}

/// The default route's `ENGINE001` refusal for a host half the JIT declined over the bridge.
#[cfg(feature = "test-device")]
fn host_decline_refusal(refusal: &[Diagnostic]) -> Diagnostic {
    let reason = refusal.first().map_or_else(
        || "the JIT refused the host program".to_owned(),
        |diagnostic| diagnostic.message.clone(),
    );
    crate::engine_route::host_interpreter_diagnostic(
        &crate::engine_route::HostFallback::KernelHostDeclined(reason),
    )
}

/// Open, without printing, the device session the interpreted run route opens for `selection`.
///
/// This mirrors the interpreted route's admission policy: `cpu` shares one default-sized worker
/// budget across partitions, a GPU selection clears the worker count and keeps the partition
/// count (Metal partitions share one allocation owner, CUDA partitions are physical devices, AMD is one partition), and
/// `auto` considers GPUs only. The interpreted route opens the same sessions in
/// `package::mir::run_package_on_cpu_device_session`, `commands::run::run_on_device_session` and
/// `run_package_on_device_session_if_kernels`; keep the two in step.
///
/// # Errors
///
/// Returns the device admission diagnostics; `interpreter` has no session and is refused.
#[cfg(feature = "test-device")]
fn open_selected_device_session(
    input: &Path,
    selection: DeviceSelection,
    shape: CpuDeviceShape,
) -> Result<AdmittedDeviceSession, Vec<Diagnostic>> {
    use crate::package::mir::{MetalSpan, open_device_session};
    match selection {
        DeviceSelection::Cpu => {
            let cpu = CpuDeviceShape {
                workers: shape
                    .workers
                    .or_else(crate::package::mir::default_cpu_workers),
                ..shape
            };
            let mut registry = crate::package::mir::cpu_device_registry(cpu.workers);
            open_device_session(input, selection, &mut registry, cpu)
        }
        DeviceSelection::Metal | DeviceSelection::Cuda | DeviceSelection::Amd => {
            let metal_span = if shape.partitions.get() > 1 {
                MetalSpan::Shared
            } else {
                MetalSpan::Unspanned
            };
            let cuda_partitions = if selection == DeviceSelection::Cuda {
                shape.partitions.get()
            } else {
                1
            };
            let mut registry =
                crate::package::mir::system_device_registry_spanning(metal_span, cuda_partitions);
            open_selected_device_session_from_registry(input, selection, shape, &mut registry)
        }
        DeviceSelection::Auto => {
            let mut registry = crate::package::mir::system_device_registry();
            open_selected_device_session_from_registry(
                input,
                selection,
                CpuDeviceShape::default(),
                &mut registry,
            )
        }
        DeviceSelection::Interpreter => Err(vec![radix::program::mir::mir_diag(
            input,
            "the reference selection has no device session",
        )]),
    }
}

/// Open the selected device from an already constructed registry.
///
/// Shared by the explicit and default JIT routes after each has selected the same system GPU
/// runtimes. GPU routes do not inherit a CPU worker count; the requested partition shape remains.
#[cfg(feature = "test-device")]
fn open_selected_device_session_from_registry(
    input: &Path,
    selection: DeviceSelection,
    shape: CpuDeviceShape,
    registry: &mut radix_device_core::registry::DeviceRegistry,
) -> Result<AdmittedDeviceSession, Vec<Diagnostic>> {
    let shape = if matches!(
        selection,
        DeviceSelection::Metal | DeviceSelection::Cuda | DeviceSelection::Amd
    ) {
        CpuDeviceShape {
            workers: None,
            ..shape
        }
    } else {
        shape
    };
    crate::package::mir::open_device_session(input, selection, registry, shape)
}

/// Bind the preparation clock to the exact validated host and argument vector it measured.
#[cfg(feature = "test-device")]
struct PreparedJitHost<'a, 'mir> {
    validated: &'a radix_mir::ValidatedMir<'mir>,
    exit_code: Option<i32>,
    args: &'a [String],
    prepare_ns: u64,
}

/// The prepared half of [`run_clif_jit_on_device`]: build the dispatcher, emit
/// the JIT image against the bridge, install the bridge, and hand over.
#[cfg(feature = "test-device")]
fn run_bound_clif_jit_on_device(
    input: &Path,
    admitted: AdmittedDeviceSession,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    prepared: PreparedJitHost<'_, '_>,
    shape: CpuDeviceShape,
    route: &Route<'_>,
    emit: EmitHost,
    preparation_timing: radix::program::mir::MirPreparationTiming,
) -> Result<Infallible, BoundFailure> {
    let PreparedJitHost {
        validated,
        exit_code,
        args,
        prepare_ns,
    } = prepared;
    let interner = validated
        .validation()
        .interner
        .as_interner()
        .ok_or_else(|| {
            BoundFailure::Failed(vec![radix::program::mir::mir_diag(
                input,
                "device run requires interner context",
            )])
        })?;
    // The refusal is raised below, after the session is built, so it is reported after the same
    // admission and image checks as any other refusal.
    let status_refusal = constant_status_refusal(input, validated, interner, exit_code);
    // The interpreted device route refuses a unit with no entry function by name. The default
    // engine hands such a unit to it rather than JIT-run an empty program to a silent success.
    if matches!(&route, Route::Default { .. }) && has_no_entry(validated, interner) {
        return Err(BoundFailure::Failed(vec![radix::program::mir::mir_diag(
            input,
            radix_mir::names::NO_ENTRY_FUNCTION,
        )]));
    }
    let receipt = admitted.receipt.clone();
    let admit_ns = admitted.admit_ns;
    let (kernel_engine, workers, partitions) = match &route {
        Route::Default {
            cluster: Some(topology),
            ..
        } => (
            topology.engine_tag(),
            topology.worker_count(),
            topology
                .partition_count()
                .unwrap_or_else(|_| shape.partitions.get()),
        ),
        _ => {
            let kernel_engine = match admitted.backend {
                crate::package::device::DeviceImageBackend::Cpu => "cpu",
                crate::package::device::DeviceImageBackend::Metal
                | crate::package::device::DeviceImageBackend::MetalSpanned => "metal",
                crate::package::device::DeviceImageBackend::Cuda
                | crate::package::device::DeviceImageBackend::CudaSpanned => "cuda",
                crate::package::device::DeviceImageBackend::Amd => "amd",
            };
            let workers = if kernel_engine == "cpu" {
                shape
                    .workers
                    .or_else(crate::package::mir::default_cpu_workers)
                    .map_or(1, std::num::NonZeroU32::get)
            } else {
                0
            };
            (kernel_engine, workers, shape.partitions.get())
        }
    };
    // Run statistics arm per-launch GPU timing, exactly as the interpreted device route does;
    // the JIT host reports the same entries and timed/untimed counters.
    let mut admitted = admitted;
    if matches!(
        &route,
        Route::Default {
            stats_reporter: Some(_),
            ..
        }
    ) {
        admitted.arm_gpu_timing(true);
    }
    let dispatcher = crate::package::mir::session_dispatcher(input, admitted, lowered, validated)
        .map_err(|diagnostics| {
        BoundFailure::Failed(clif_jit_refusal_diagnostics(input, validated, diagnostics))
    })?;
    let image_kernel_count = dispatcher.image_kernel_count;
    let mut build_phases = JitBuildPhases {
        host_compile_ns: 0,
        prepare_ns,
        package_analysis_ns: preparation_timing.package_analysis_ns,
        mir_lowering_ns: preparation_timing.mir_lowering_ns,
        image_build_ns: dispatcher.image_build_ns,
        image_kernel_count,
        image_build_ns_per_kernel: if image_kernel_count == 0 {
            0
        } else {
            dispatcher.image_build_ns / image_kernel_count
        },
        image_emission_ns: dispatcher.image_timing.emission_ns,
        image_kernel_construction_ns: dispatcher.image_timing.kernel_construction_ns,
        image_entry_sources: dispatcher.image_entry_sources.clone(),
        image_ptx_compile_ns: dispatcher.image_timing.ptx_compile_ns,
        metal_library_compile_ns: dispatcher.metal_library_compile_ns,
        metal_pipeline_compile_ns: dispatcher.metal_pipeline_compile_ns,
        module_compile_ns: dispatcher.module_compile_ns,
    };
    if let Some(refusal) = status_refusal {
        return Err(BoundFailure::Refused(vec![refusal]));
    }
    let targets = dispatcher
        .dispatcher
        .borrow()
        .dispatch_targets()
        .into_iter()
        .collect::<handroll::FxHashSet<_>>();
    let mut symbols = faber_rt_clif::runtime_symbols();
    symbols.extend(bridge_symbols());
    let declined = dispatcher
        .dispatcher
        .borrow()
        .declined()
        .into_iter()
        .collect::<handroll::FxHashMap<_, _>>();
    let prelaunch_checks = dispatcher
        .dispatcher
        .borrow()
        .prelaunch_checks_map()
        .into_iter()
        .collect::<handroll::FxHashMap<_, _>>();
    let device_route = radix_mir_clif::capability::DeviceRoute {
        dispatch_targets: targets.clone(),
        prelaunch_checks,
        declined,
    };
    let host_compile_started = Instant::now();
    let program = match emit(validated, interner, &symbols, &device_route) {
        Ok(program) => program,
        Err(error) => {
            return Err(BoundFailure::Refused(vec![clif_refusal_diagnostic(
                input, &error,
            )]));
        }
    };
    let host_compile_ns = wall_nanoseconds(host_compile_started);
    build_phases.host_compile_ns = host_compile_ns;
    let image = radix::module::ClifJitOutput { program };
    if let Route::Default {
        debug_note, banner, ..
    } = &route
    {
        if *banner == super::clif_jit::EngineBanner::Show {
            eprintln!("engine: clif-jit");
            // The interpreted route prints this at admission; the default route holds it back until
            // the image is accepted, so a refused run prints no device receipt.
            eprintln!("{receipt}");
        }
        if *debug_note {
            eprintln!("debug: engine: clif-jit (default, device bridge)");
        }
    }
    if route.shows_banner() {
        eprintln!("kernels: {kernel_engine}, {workers} workers, {partitions} partitions");
    }
    let report = matches!(
        &route,
        Route::Default {
            debug_note: true,
            ..
        }
    );
    let stats_reporter = match &route {
        Route::Explicit { .. } => None,
        Route::Default { stats_reporter, .. } => stats_reporter.clone(),
    };
    let specs = build_dispatch_value_specs(validated, interner, &targets);
    let image_build_ns = dispatcher.image_build_ns;
    let module_compile_ns = dispatcher.module_compile_ns;
    // Move `dispatcher.dispatcher` into `BRIDGE` rather than cloning it: keeping a local `Rc`
    // on this frame would survive `device_finish`/`teardown_device_bridge` across `std::process::exit`
    // and prevent `WorkerProcess::drop` from closing and reaping spawned cluster workers.
    install(
        dispatcher.dispatcher,
        args.to_vec(),
        report,
        input.to_path_buf(),
        route.rendering().clone(),
        stats_reporter,
        specs,
        build_phases,
    );
    BRIDGE.with(|bridge| {
        if let Some(state) = bridge.borrow_mut().as_mut() {
            state.timing = Some(JitRunTiming {
                admit_ns,
                prepare_ns,
                image_build_ns,
                module_compile_ns,
                host_compile_ns,
                execution_started: Instant::now(),
            });
        }
    });
    route.release_staged_cleanup();
    // `run_image` never returns; `Ok` gives the closure its `Infallible` shape.
    #[allow(unreachable_code)]
    Ok(run_device_image(&image, args))
}

#[cfg(feature = "test-device")]
fn clif_jit_refusal_diagnostics(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    diagnostics: Vec<Diagnostic>,
) -> Vec<Diagnostic> {
    clif_jit_tensor_method_refusal(input, validated, &diagnostics)
        .map_or(diagnostics, |diagnostic| vec![diagnostic])
}

/// Give unsupported whole-tensor methods a target-specific refusal instead of exposing the CPU
/// device route's generic admission error. The CLIF JIT bridge currently has no whole-tensor
/// matmul or mean kernel facility; these methods must not be mistaken for runnable lane kernels.
#[cfg(feature = "test-device")]
fn clif_jit_tensor_method_refusal(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    diagnostics: &[Diagnostic],
) -> Option<Diagnostic> {
    if !diagnostics.iter().any(|diagnostic| {
        diagnostic.diagnostic_id()
            == Some(radix::module::diagnostics::DiagnosticId::DeviceNoneAdmitted)
    }) {
        return None;
    }
    clif_jit_tensor_method_diagnostic(input, validated, None)
}

/// Name a whole-tensor method when the host-only emitter reports its unsupported runtime call.
/// The capability pre-pass records the intrinsic in the refusal shape, so unrelated CLIF subset
/// failures retain their original diagnostic.
#[cfg(feature = "test-device")]
fn clif_jit_host_tensor_emission_refusal(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    error: &radix_mir_clif::ClifError,
) -> Diagnostic {
    let method_shape = match error.shape.as_str() {
        shape if shape.contains("TensorMatMul") => Some("TensorMatMul"),
        shape if shape.contains("TensorMean") => Some("TensorMean"),
        _ => None,
    };
    let named_not_yet = error.category == radix_mir_clif::capability::SLUG_CLIF_SUBSET
        || (error.category.starts_with("clif_") && error.category.ends_with("_not_yet"));
    if named_not_yet
        && let Some(method_shape) = method_shape
        && let Some(diagnostic) =
            clif_jit_tensor_method_diagnostic(input, validated, Some(method_shape))
    {
        return diagnostic;
    }
    clif_refusal_diagnostic(input, error)
}

/// Build a target-specific diagnostic for an unsupported whole-tensor operation. When
/// `expected_shape` is set, only the operation named by the emitter's refusal is considered.
#[cfg(feature = "test-device")]
fn clif_jit_tensor_method_diagnostic(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    expected_shape: Option<&str>,
) -> Option<Diagnostic> {
    let types = validated.validation().types.as_table();
    let operation = validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            let radix_mir::MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            match call.intrinsic {
                radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMatMul)
                    if expected_shape.is_none_or(|shape| shape == "TensorMatMul")
                        && matches!(
                            types.get(call.return_ty.semantic_id()),
                            radix_types::Type::Tensor(element, _)
                                if matches!(
                                    types.get(*element),
                                    radix_types::Type::SizedNumeric(
                                        radix_types::Primitive::Float,
                                        radix_types::NumericWidth::F32,
                                    )
                                )
                        ) =>
                {
                    Some((
                        "matmul",
                        "TensorMatMul",
                        "clif_jit_tensor_matmul_unsupported",
                    ))
                }
                radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMean)
                    if expected_shape.is_none_or(|shape| shape == "TensorMean")
                        && matches!(
                            types.get(call.return_ty.semantic_id()),
                            radix_types::Type::SizedNumeric(
                                radix_types::Primitive::Float,
                                radix_types::NumericWidth::F32,
                            )
                        ) =>
                {
                    Some(("mean", "TensorMean", "clif_jit_tensor_mean_unsupported"))
                }
                _ => None,
            }
        })?;
    let (method, shape, issue) = operation;
    Some(
        Diagnostic::codegen_error(&format!(
            "clif-jit does not support tensor {method} on its current execution route"
        ))
        .with_arg("issue", issue.to_owned())
        .with_arg("category", format!("tensor {method}"))
        .with_arg("shape", shape.to_owned())
        .with_arg(
            "detail",
            format!("the selected clif-jit image has no tensor {method} facility"),
        )
        .with_file(input.display().to_string()),
    )
}

/// A constant CLI status is only expressible when the entry itself returns the status; otherwise
/// the JIT's zero return would drop it silently, so a nonzero status with a non-integer entry is
/// refused by name.
#[cfg(feature = "test-device")]
fn constant_status_refusal(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    exit_code: Option<i32>,
) -> Option<Diagnostic> {
    exit_code.filter(|code| *code != 0).and_then(|_| {
        let types = validated.validation().types.as_table();
        let entry_returns_status =
            radix_mir::names::MirNames::new(validated.program(), types, interner)
                .explicit_entry_function()
                .is_some_and(|function| {
                    matches!(
                        types.get(function.return_ty.semantic_id()),
                        radix_types::Type::Primitive(radix_types::Primitive::Int)
                            | radix_types::Type::SizedNumeric(radix_types::Primitive::Int, _)
                    )
                });
        (!entry_returns_status).then(|| {
            radix::program::mir::mir_diag(
                input,
                "a constant CLI exit status with a non-integer entry is not carried by the \
                 clif-jit device route",
            )
        })
    })
}

/// Uncalled compute declarations need neither a session nor a native executor. Use the same
/// conservative static call edges as host capability checking, including function constants.
///
/// A unit with no entry has no call edges to follow: a kernel there is reachable only as a
/// device candidate, one the metadata admits as a public entry. A library whose kernels are all
/// private helpers has nothing for a device to launch.
#[cfg(feature = "test-device")]
fn has_reachable_kernels(
    validated: &radix_mir::ValidatedMir<'_>,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
) -> bool {
    let Some(interner) = validated.validation().interner.as_interner() else {
        return true;
    };
    let types = validated.validation().types.as_table();
    let names = radix_mir::names::MirNames::new(validated.program(), types, interner);
    let Some(entry) = names.explicit_entry_function() else {
        return validated.program().functions.iter().any(|function| {
            function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
                && lowered
                    .device_function_metadata
                    .get(&function.id)
                    .is_some_and(|row| row.entry_role() == Some(radix_mir::MirDeviceRole::Kernel))
        });
    };
    let reachable = radix_mir_clif::capability::reachable_from(validated.program(), Some(entry.id));
    validated.program().functions.iter().any(|function| {
        reachable.contains(&function.id)
            && function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
    })
}

/// Whether kernel-free MIR constructs a tensor that needs the host bridge.
#[cfg(feature = "test-device")]
fn has_host_tensors(validated: &radix_mir::ValidatedMir<'_>) -> bool {
    has_host_tensors_in(validated, None)
}

/// [`has_host_tensors`] restricted to the functions in `reachable`, or the whole program for
/// `None`: a test case needs the bridge only for tensors its own body can reach.
pub(super) fn has_host_tensors_in(
    validated: &radix_mir::ValidatedMir<'_>,
    reachable: Option<&handroll::FxHashSet<MirFunctionId>>,
) -> bool {
    let types = validated.validation().types.as_table();
    validated.program().functions.iter().any(|function| {
        if reachable.is_some_and(|set| !set.contains(&function.id)) {
            return false;
        }
        let tensor_parameter = function.params.iter().any(|parameter| {
            matches!(
                types.get(parameter.ty.semantic_id()),
                radix_types::Type::Tensor(..) | radix_types::Type::Sparse(..)
            )
        });
        let tensor_local = function.locals.iter().any(|local| {
            matches!(
                types.get(local.ty.semantic_id()),
                radix_types::Type::Tensor(..) | radix_types::Type::Sparse(..)
            )
        });
        let tensor_temp = function.temps.iter().any(|temp| {
            matches!(
                types.get(temp.ty.semantic_id()),
                radix_types::Type::Tensor(..) | radix_types::Type::Sparse(..)
            )
        });
        tensor_parameter
            || tensor_local
            || tensor_temp
            || function.blocks.iter().any(|block| {
                block
                    .statements
                    .iter()
                    .any(|statement| match &statement.kind {
                        radix_mir::MirStatementKind::Construct { aggregate, .. } => {
                            matches!(
                                aggregate.kind,
                                radix_mir::MirAggregateKind::Tensor
                                    | radix_mir::MirAggregateKind::SparseTensor
                            )
                        }
                        radix_mir::MirStatementKind::RuntimeCall { call, .. } => matches!(
                            call.intrinsic,
                            radix_mir::MirIntrinsic::TensorShapeCheck(_)
                                | radix_mir::MirIntrinsic::TensorShapeSize(_)
                                | radix_mir::MirIntrinsic::Collection(
                                    radix_mir::MirCollectionOp::TensorCreate
                                        | radix_mir::MirCollectionOp::TensorFlatten
                                        | radix_mir::MirCollectionOp::TensorFromFlat
                                        | radix_mir::MirCollectionOp::TensorGet
                                        | radix_mir::MirCollectionOp::TensorSet
                                        | radix_mir::MirCollectionOp::TensorShape
                                )
                        ),
                        _ => false,
                    })
            })
    })
}

/// Whether the unit has no explicit entry function.
#[cfg(feature = "test-device")]
fn has_no_entry(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
) -> bool {
    radix_mir::names::MirNames::new(
        validated.program(),
        validated.validation().types.as_table(),
        interner,
    )
    .explicit_entry_function()
    .is_none()
}

/// Compile and run a kernel-free tensor program against the host tensor bridge.
///
/// Tensor representation and collection intrinsics use the bridge ABI, but no device session is
/// needed unless the MIR declares and launches kernels. The empty route admits those host tensor
/// operations while refusing any kernel dispatch not backed by a session.
#[cfg(feature = "test-device")]
fn run_bound_host_tensors(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    exit_code: Option<i32>,
    args: &[String],
    route: &Route<'_>,
) -> DeviceJitOutcome {
    let Some(interner) = validated.validation().interner.as_interner() else {
        return DeviceJitOutcome::Failed(vec![radix::program::mir::mir_diag(
            input,
            "host tensor run requires interner context",
        )]);
    };
    if let Some(refusal) = constant_status_refusal(input, validated, interner, exit_code) {
        return DeviceJitOutcome::HostDeclined(vec![refusal]);
    }
    if matches!(route, Route::Default { .. }) && has_no_entry(validated, interner) {
        return DeviceJitOutcome::Failed(vec![radix::program::mir::mir_diag(
            input,
            radix_mir::names::NO_ENTRY_FUNCTION,
        )]);
    }
    let mut symbols = faber_rt_clif::runtime_symbols();
    symbols.extend(bridge_symbols());
    let device_route = radix_mir_clif::capability::DeviceRoute::default();
    let program =
        match radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &device_route) {
            Ok(program) => program,
            Err(error) => {
                return DeviceJitOutcome::HostDeclined(vec![
                    clif_jit_host_tensor_emission_refusal(input, validated, &error),
                ]);
            }
        };
    if matches!(
        route,
        Route::Default {
            banner: super::clif_jit::EngineBanner::Show,
            ..
        }
    ) {
        eprintln!("engine: clif-jit");
    }
    if let Route::Default {
        debug_note: true, ..
    } = route
    {
        eprintln!("debug: engine: clif-jit (default, host tensor bridge)");
    }
    install_host_tensors_with_record_specs(
        validated,
        interner,
        args.to_vec(),
        input.to_path_buf(),
        route.rendering().clone(),
    );
    route.release_staged_cleanup();
    run_device_image(&radix::module::ClifJitOutput { program }, args)
}

/// The host-only half of a kernel-free program that needs package preparation, JIT-compiled over
/// the unit the interpreter's route would run: its `@ cli` operands and options are bound into the
/// MIR by the same preparation, with the same errors for bad input, so the image sees the values
/// the interpreter would. No device session exists, so the plain host JIT emits the unit.
///
/// An accepted image owns the process and never returns. A refusal before execution is returned
/// as [`DeviceJitOutcome::HostDeclined`]; the default engine refuses a JIT host decline, while
/// the explicit target reports its compile-time result.
#[cfg(feature = "test-device")]
fn run_bound_cli_host(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    exit_code: Option<i32>,
    args: &[String],
    route: &Route<'_>,
) -> DeviceJitOutcome {
    let Some(interner) = validated.validation().interner.as_interner() else {
        return DeviceJitOutcome::Failed(vec![radix::program::mir::mir_diag(
            input,
            "host run requires interner context",
        )]);
    };
    if let Some(refusal) = constant_status_refusal(input, validated, interner, exit_code) {
        return DeviceJitOutcome::HostDeclined(vec![refusal]);
    }
    if matches!(&route, Route::Default { .. }) && has_no_entry(validated, interner) {
        return DeviceJitOutcome::Failed(vec![radix::program::mir::mir_diag(
            input,
            radix_mir::names::NO_ENTRY_FUNCTION,
        )]);
    }
    let program =
        match radix_mir_clif::emit_jit(validated, interner, &faber_rt_clif::runtime_symbols()) {
            Ok(program) => program,
            Err(error) => {
                return DeviceJitOutcome::HostDeclined(vec![clif_refusal_diagnostic(
                    input, &error,
                )]);
            }
        };
    let image = radix::module::ClifJitOutput { program };
    if matches!(
        &route,
        Route::Default {
            banner: super::clif_jit::EngineBanner::Show,
            ..
        }
    ) {
        eprintln!("engine: clif-jit");
    }
    if let Route::Default {
        debug_note: true, ..
    } = &route
    {
        eprintln!("debug: engine: clif-jit (default)");
    }
    route.release_staged_cleanup();
    // `run_image` never returns, so no `Ran` outcome is ever built.
    run_device_image(&image, args)
}

/// How a `faber test` case reaches device work from its forked child.
#[cfg(feature = "test-device")]
pub enum CaseDeviceSession<'a, 'mir> {
    /// No device session. A kernel call is refused by name; tensors run over the host bridge.
    Absent,
    /// A fresh CPU device session per case, built over the linked test package: the same session
    /// and dispatcher `faber run --device cpu` opens, so kernels launch on its workers.
    Cpu {
        /// Package path, used as diagnostic context for admission and image construction.
        input: &'a Path,
        /// The linked package lowering the session's device image is built from.
        lowered: &'a radix::module::mir::LoweredMirUnit<'mir>,
        /// Worker count; `None` takes the runtime default.
        workers: Option<std::num::NonZeroU32>,
        /// Enforce deterministic kernel lowering (`--deterministic` or manifest default).
        deterministic_kernels: bool,
        /// Disable native routine providers.
        providers_none: bool,
        /// Logical CPU partition count (default 1).
        partitions: std::num::NonZeroU32,
    },
}

/// Pre-compiled CPU device image plus its shared multi-entry host JIT bundle.
#[cfg(feature = "test-device")]
struct PreparedCpuBundle {
    image: crate::package::mir::cpu_proba::prepared_cpu::PreparedCpuDeviceImage,
    bundle: radix_mir_clif::JitBundle,
}

/// Pre-fork shared JIT compilation plan for a single `faber test` unit.
///
/// Built once on the single-threaded parent before any child process is forked. Eligible cases
/// sharing a route (plain host, host tensors, or CPU device session) compile their reachable
/// helper graph and entry shims once; forked children inherit the read-only executable pages via
/// copy-on-write and jump straight into their case entrypoint. Any case that declines, uses an
/// unsupported effect leaf, or falls outside a shared bundle falls back cleanly to per-child
/// [`run_test_case`] so refusal isolation is preserved.
#[cfg(feature = "test-device")]
pub struct UnitJitPlan {
    plain_host: Option<radix_mir_clif::JitBundle>,
    host_tensors: Option<radix_mir_clif::JitBundle>,
    cpu_session: Option<PreparedCpuBundle>,
}

/// The shared bundle a `faber test` case belongs to, decided by the pre-fork routing pre-pass.
#[cfg(feature = "test-device")]
enum CaseRouteBucket {
    /// No kernels and no host tensors: the plain host bundle.
    Plain,
    /// Host tensors without an admissible CPU kernel session: the host-tensor bridge bundle.
    Tensors,
    /// Kernels over an admissible CPU device session: the CPU session bundle.
    Cpu,
}

/// The per-case route classification the parent runs before fork; `None` declines the case.
///
/// A test substitutes a panicking classifier so the panic isolation of the pre-pass does not
/// depend on which programs the real analysis happens to panic on.
#[cfg(feature = "test-device")]
type ClassifyCaseRoute = fn(
    &radix_mir::ValidatedMir<'_>,
    &radix::module::lexer::Interner,
    bool,
    MirFunctionId,
) -> Option<CaseRouteBucket>;

/// Classify one case's reachable body into its shared bundle; `None` declines it.
#[cfg(feature = "test-device")]
fn classify_case_route(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    cpu_declares_kernels: bool,
    function: MirFunctionId,
) -> Option<CaseRouteBucket> {
    let program = validated.program();
    let reachable = radix_mir_clif::capability::reachable_from(program, Some(function));
    let routes =
        radix_mir_clif::capability::sermo_opened_routes_in(validated, interner, Some(&reachable));
    if radix_codegen_shared::reject_unsupported_leaf(
        &routes,
        radix::module::codegen::Target::MirClif,
    )
    .is_err()
    {
        return None;
    }
    let has_kernels = program.functions.iter().any(|candidate| {
        reachable.contains(&candidate.id)
            && candidate.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
    });
    let tensors = has_host_tensors_in(validated, Some(&reachable));
    Some(if !has_kernels && !tensors {
        CaseRouteBucket::Plain
    } else if has_kernels && cpu_declares_kernels {
        CaseRouteBucket::Cpu
    } else {
        CaseRouteBucket::Tensors
    })
}

#[cfg(feature = "test-device")]
impl UnitJitPlan {
    /// Prepare shared pre-fork JIT bundles for `cases_with_attempts` (each pair is a selected case
    /// MIR function ID and its planned execution attempt count).
    ///
    /// Routes with fewer than two planned attempts skip pre-fork compilation so single-case runs
    /// stay untouched. Any compiler decline or panic is caught cleanly, leaving those cases to the
    /// per-child fallback.
    #[must_use]
    pub fn prepare(
        validated: &radix_mir::ValidatedMir<'_>,
        interner: &radix::module::lexer::Interner,
        session: &CaseDeviceSession<'_, '_>,
        cases_with_attempts: &[(MirFunctionId, usize)],
    ) -> Self {
        Self::prepare_with(
            validated,
            interner,
            session,
            cases_with_attempts,
            classify_case_route,
        )
    }

    /// [`Self::prepare`] over a chosen per-case route classifier, so a test can stand in for the
    /// production classification.
    #[must_use]
    fn prepare_with(
        validated: &radix_mir::ValidatedMir<'_>,
        interner: &radix::module::lexer::Interner,
        session: &CaseDeviceSession<'_, '_>,
        cases_with_attempts: &[(MirFunctionId, usize)],
        classify: ClassifyCaseRoute,
    ) -> Self {
        let mut plan = Self {
            plain_host: None,
            host_tensors: None,
            cpu_session: None,
        };
        if cases_with_attempts.is_empty() {
            return plan;
        }
        let cpu_declares_kernels = matches!(
            session,
            CaseDeviceSession::Cpu { lowered, .. } if crate::package::mir::lowered_declares_kernels(lowered)
        );
        let mut plain_cases: Vec<(MirFunctionId, usize)> = Vec::new();
        let mut tensor_cases: Vec<(MirFunctionId, usize)> = Vec::new();
        let mut cpu_cases: Vec<(MirFunctionId, usize)> = Vec::new();

        for &(function, attempts) in cases_with_attempts {
            // WHY: the classification runs on the single-threaded parent before fork; when the
            // forked child ran the same analysis a panic was a per-case refusal, so a panic here
            // must exclude the case (per-child fallback) instead of aborting the whole run.
            let bucket = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                classify(validated, interner, cpu_declares_kernels, function)
            }))
            .ok()
            .flatten();
            match bucket {
                Some(CaseRouteBucket::Plain) => plain_cases.push((function, attempts)),
                Some(CaseRouteBucket::Tensors) => tensor_cases.push((function, attempts)),
                Some(CaseRouteBucket::Cpu) => cpu_cases.push((function, attempts)),
                None => {}
            }
        }

        let base_symbols = faber_rt_clif::runtime_symbols();
        if total_attempts(&plain_cases) >= 2 {
            plan.plain_host =
                try_emit_shared_bundle(validated, interner, &base_symbols, None, &plain_cases);
        }

        if total_attempts(&tensor_cases) >= 2 {
            let mut symbols = base_symbols.clone();
            symbols.extend(bridge_symbols());
            let default_route = radix_mir_clif::capability::DeviceRoute::default();
            plan.host_tensors = try_emit_shared_bundle(
                validated,
                interner,
                &symbols,
                Some(&default_route),
                &tensor_cases,
            );
        }

        if total_attempts(&cpu_cases) >= 2
            && let CaseDeviceSession::Cpu {
                input,
                lowered,
                workers,
                deterministic_kernels,
                providers_none,
                ..
            } = session
        {
            let prepared_image = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::package::mir::cpu_proba::prepared_cpu::prepare_cpu_device_image(
                    input,
                    lowered,
                    validated,
                    *workers,
                    *deterministic_kernels,
                    *providers_none,
                )
            }));
            if let Ok(Ok(image)) = prepared_image {
                let mut symbols = base_symbols;
                symbols.extend(bridge_symbols());
                if let Some(bundle) = try_emit_shared_bundle(
                    validated,
                    interner,
                    &symbols,
                    Some(image.device_route()),
                    &cpu_cases,
                ) {
                    plan.cpu_session = Some(PreparedCpuBundle { image, bundle });
                }
            }
        }

        plan
    }

    /// Execute `function` inside the forked child using a pre-compiled entrypoint when available,
    /// falling back to [`run_test_case`] otherwise. Never returns.
    pub fn run_test_case(
        &self,
        validated: &radix_mir::ValidatedMir<'_>,
        interner: &radix::module::lexer::Interner,
        function: MirFunctionId,
        session: &CaseDeviceSession<'_, '_>,
    ) -> Infallible {
        if let Some(bundle) = &self.plain_host
            && let Some(entry) = bundle.entry_for(function)
        {
            // SAFETY: `bundle` stays alive for the life of this forked child process.
            unsafe {
                super::clif_cases::run_precompiled_or_refuse(entry, || Ok(()));
            }
        }
        if let Some(bundle) = &self.host_tensors
            && let Some(entry) = bundle.entry_for(function)
        {
            let rendering = FailureRendering {
                mode: radix::services::DiagnosticMode::Diagnostics,
                pack: None,
            };
            // SAFETY: `bundle` stays alive for the life of this forked child process.
            unsafe {
                super::clif_cases::run_precompiled_or_refuse(entry, || {
                    install_host_tensors_with_record_specs(
                        validated,
                        interner,
                        Vec::new(),
                        PathBuf::new(),
                        rendering,
                    );
                    Ok(())
                });
            }
        }
        if let Some(cpu) = &self.cpu_session
            && let Some(entry) = cpu.bundle.entry_for(function)
            && let CaseDeviceSession::Cpu {
                input,
                workers,
                deterministic_kernels,
                providers_none,
                partitions,
                ..
            } = session
        {
            let rendering = FailureRendering {
                mode: radix::services::DiagnosticMode::Diagnostics,
                pack: None,
            };
            let diagnostics_text = |diagnostics: Vec<Diagnostic>| {
                diagnostics
                    .iter()
                    .map(|diagnostic| diagnostic.message.clone())
                    .collect::<Vec<_>>()
                    .join("; ")
            };
            // SAFETY: `cpu.bundle` stays alive for the life of this forked child process.
            unsafe {
                super::clif_cases::run_precompiled_or_refuse(entry, || {
                    let admitted = open_case_cpu_session(
                        input,
                        *workers,
                        *partitions,
                        *deterministic_kernels,
                        *providers_none,
                    )?;
                    let dispatcher = cpu
                        .image
                        .build_dispatcher(admitted, validated)
                        .map_err(diagnostics_text)?;
                    let specs = build_dispatch_value_specs(
                        validated,
                        interner,
                        &cpu.image.device_route().dispatch_targets,
                    );
                    install(
                        dispatcher,
                        Vec::new(),
                        false,
                        input.to_path_buf(),
                        rendering,
                        None,
                        specs,
                        JitBuildPhases::default(),
                    );
                    Ok(())
                });
            }
        }
        run_test_case(validated, interner, function, session)
    }

    /// Release all executable JIT memory mappings owned by this unit plan.
    ///
    /// # Safety
    ///
    /// Call only after every forked child using this plan has exited and been reaped, and no
    /// entry pointer from this plan will ever be invoked again.
    pub unsafe fn free_memory(self) {
        if let Some(bundle) = self.plain_host {
            // SAFETY: caller guarantees all children and callers have finished.
            unsafe { bundle.free_memory() };
        }
        if let Some(bundle) = self.host_tensors {
            // SAFETY: caller guarantees all children and callers have finished.
            unsafe { bundle.free_memory() };
        }
        if let Some(cpu) = self.cpu_session {
            // SAFETY: caller guarantees all children and callers have finished.
            unsafe { cpu.bundle.free_memory() };
        }
    }
}

#[cfg(feature = "test-device")]
fn total_attempts(cases: &[(MirFunctionId, usize)]) -> usize {
    cases.iter().map(|(_, count)| *count).sum()
}

/// Attempt to compile `cases` into one shared `JitBundle`. If the whole batch fails due to a
/// capability gap in a subset of cases, filter to individually capable cases and retry once so
/// valid siblings still share one compiled image while refused cases fall back individually.
#[cfg(feature = "test-device")]
fn try_emit_shared_bundle(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    symbols: &[(&str, *const u8)],
    device: Option<&radix_mir_clif::capability::DeviceRoute>,
    cases: &[(MirFunctionId, usize)],
) -> Option<radix_mir_clif::JitBundle> {
    let ids: Vec<MirFunctionId> = cases.iter().map(|(id, _)| *id).collect();
    let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        radix_mir_clif::emit_jit_functions(validated, interner, symbols, device, &ids)
    }));
    if let Ok(Ok(bundle)) = attempt {
        return Some(bundle);
    }
    let capable_cases: Vec<(MirFunctionId, usize)> = cases
        .iter()
        .copied()
        .filter(|(id, _)| {
            matches!(
                radix_mir_clif::capability::classify_clif_reachable(
                    validated,
                    Some(*id),
                    interner,
                    device,
                ),
                radix_types::vocabulary::Lowerability::Capable
            )
        })
        .collect();
    if capable_cases.len() == cases.len() || total_attempts(&capable_cases) < 2 {
        return None;
    }
    let filtered_ids: Vec<MirFunctionId> = capable_cases.iter().map(|(id, _)| *id).collect();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        radix_mir_clif::emit_jit_functions(validated, interner, symbols, device, &filtered_ids)
    }))
    .ok()
    .and_then(Result::ok)
}

/// The forked child's work for one `faber test` case: build the JIT image that enters `function`
/// and run it, or end the process refusing by name. Never returns.
///
/// Only what `function` reaches decides the route. A body with no kernels and no host tensors
/// takes the plain host JIT. Host tensors run over the bridge with no session. Kernels dispatch
/// through the CPU session when one is supplied, and are refused by name when it is not.
#[cfg(feature = "test-device")]
pub fn run_test_case(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    function: MirFunctionId,
    session: &CaseDeviceSession<'_, '_>,
) -> Infallible {
    super::clif_cases::run_image_or_refuse(|| {
        emit_test_case(validated, interner, function, session)
    })
}

/// Choose the route for one case's reachable body and emit its image; see [`run_test_case`].
#[cfg(feature = "test-device")]
fn emit_test_case(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    function: MirFunctionId,
    session: &CaseDeviceSession<'_, '_>,
) -> Result<radix_mir_clif::JitProgram, String> {
    let program = validated.program();
    let reachable = radix_mir_clif::capability::reachable_from(program, Some(function));
    let has_kernels = program.functions.iter().any(|candidate| {
        reachable.contains(&candidate.id)
            && candidate.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
    });
    let tensors = has_host_tensors_in(validated, Some(&reachable));
    // A native effect leaf the JIT's runtime does not serve is a target-capability refusal, named
    // as `faber run` names it, not a failure when the body reaches the leaf.
    let routes =
        radix_mir_clif::capability::sermo_opened_routes_in(validated, interner, Some(&reachable));
    radix_codegen_shared::reject_unsupported_leaf(&routes, radix::module::codegen::Target::MirClif)
        .map_err(|error| error.message)?;
    let mut symbols = faber_rt_clif::runtime_symbols();
    let refusal = |error: radix_mir_clif::ClifError| error.message;
    if !has_kernels && !tensors {
        return radix_mir_clif::emit_jit_function(validated, interner, &symbols, None, function)
            .map_err(refusal);
    }
    symbols.extend(bridge_symbols());
    let rendering = FailureRendering {
        mode: radix::services::DiagnosticMode::Diagnostics,
        pack: None,
    };
    // A session is for authored kernels. Elementwise tensor operations also lower to compute
    // functions, but the bridge serves them on the host with no session, as `faber run` does.
    let session_kernels = match session {
        CaseDeviceSession::Cpu {
            input,
            lowered,
            workers,
            deterministic_kernels,
            providers_none,
            partitions,
        } if has_kernels && crate::package::mir::lowered_declares_kernels(lowered) => Some((
            input,
            lowered,
            workers,
            *deterministic_kernels,
            *providers_none,
            *partitions,
        )),
        _ => None,
    };
    let Some((input, lowered, workers, deterministic_kernels, providers_none, partitions)) =
        session_kernels
    else {
        // Host tensors over the bridge with no session; a kernel call stays a named refusal.
        install_host_tensors_with_record_specs(
            validated,
            interner,
            Vec::new(),
            PathBuf::new(),
            rendering,
        );
        return radix_mir_clif::emit_jit_function(
            validated,
            interner,
            &symbols,
            Some(&radix_mir_clif::capability::DeviceRoute::default()),
            function,
        )
        .map_err(refusal);
    };
    let diagnostics_text = |diagnostics: Vec<Diagnostic>| {
        diagnostics
            .iter()
            .map(|diagnostic| diagnostic.message.clone())
            .collect::<Vec<_>>()
            .join("; ")
    };
    let admitted = open_case_cpu_session(
        input,
        *workers,
        partitions,
        deterministic_kernels,
        providers_none,
    )?;
    let dispatcher = crate::package::mir::session_dispatcher(input, admitted, lowered, validated)
        .map_err(diagnostics_text)?;
    let targets = dispatcher
        .dispatcher
        .borrow()
        .dispatch_targets()
        .into_iter()
        .collect::<handroll::FxHashSet<_>>();
    let declined = dispatcher
        .dispatcher
        .borrow()
        .declined()
        .into_iter()
        .collect::<handroll::FxHashMap<_, _>>();
    let prelaunch_checks = dispatcher
        .dispatcher
        .borrow()
        .prelaunch_checks_map()
        .into_iter()
        .collect::<handroll::FxHashMap<_, _>>();
    let device_route = radix_mir_clif::capability::DeviceRoute {
        dispatch_targets: targets.clone(),
        prelaunch_checks,
        declined,
    };
    let specs = build_dispatch_value_specs(validated, interner, &targets);
    install(
        Rc::clone(&dispatcher.dispatcher),
        Vec::new(),
        false,
        input.to_path_buf(),
        rendering,
        None,
        specs,
        JitBuildPhases::default(),
    );
    radix_mir_clif::emit_jit_function(validated, interner, &symbols, Some(&device_route), function)
        .map_err(refusal)
}

/// Admit a fresh CPU device session for a `faber test` case with the requested worker count,
/// logical partition count, and determinism policy.
#[cfg(feature = "test-device")]
pub(crate) fn open_case_cpu_session(
    input: &Path,
    workers: Option<std::num::NonZeroU32>,
    partitions: std::num::NonZeroU32,
    deterministic_kernels: bool,
    providers_none: bool,
) -> Result<crate::package::mir::AdmittedDeviceSession, String> {
    let diagnostics_text = |diagnostics: Vec<Diagnostic>| {
        diagnostics
            .iter()
            .map(|diagnostic| diagnostic.message.clone())
            .collect::<Vec<_>>()
            .join("; ")
    };
    let workers = workers.or_else(crate::package::mir::default_cpu_workers);
    let shape = CpuDeviceShape {
        workers,
        partitions,
    };
    let mut registry = crate::package::mir::cpu_device_registry(workers);
    let mut admitted =
        crate::package::mir::open_device_session(input, DeviceSelection::Cpu, &mut registry, shape)
            .map_err(diagnostics_text)?;
    admitted.deterministic_kernels = deterministic_kernels;
    admitted.providers_none = providers_none;
    Ok(admitted)
}

/// Render one Cranelift emission refusal with the driver's codegen envelope.
#[cfg(feature = "test-device")]
fn clif_refusal_diagnostic(input: &Path, error: &radix_mir_clif::ClifError) -> Diagnostic {
    Diagnostic::codegen_error(&error.message)
        .with_arg("issue", error.category.clone())
        .with_arg("category", error.category.clone())
        .with_arg("shape", error.shape.clone())
        .with_arg("detail", error.detail.clone())
        .with_file(input.display().to_string())
}

/// Monotonic wall nanoseconds, saturating after the clock's representable duration.
#[cfg(feature = "test-device")]
fn wall_nanoseconds(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Startup windows are measured before entry execution; the execution clock starts only once
/// the compiled host image and dispatcher are installed. Retained on device failure as well.
#[cfg(feature = "test-device")]
struct JitRunTiming {
    admit_ns: u64,
    prepare_ns: u64,
    image_build_ns: u64,
    module_compile_ns: u64,
    host_compile_ns: u64,
    execution_started: Instant,
}

/// Bridge state for one JIT run: the session dispatcher and the tensor registry.
struct BridgeState {
    /// The dispatcher the interpreted device route would drive, absent for host-only tensors.
    #[cfg(feature = "test-device")]
    dispatcher: Option<Rc<RefCell<SessionKernelDispatcher>>>,
    /// The tensors generated code holds by handle. A handle is freed once no root frame names it
    /// and it is not pinned, so the registry follows the tensors the program still uses.
    tensors: TensorRegistry,
    /// The frames generated code publishes its handles in.
    roots: RootStack,
    /// Program arguments captured for the `processus::argv` provider symbol.
    args: Vec<String>,
    /// Print the registry's counters when the session finishes (`--debug`).
    report: bool,
    /// The entry the run executes, which a device failure diagnostic names.
    input: PathBuf,
    /// How a device failure is rendered.
    rendering: FailureRendering,
    /// The `(expected, actual)` element counts of the latest flat list that did not fill its
    /// tensor shape, read back by generated code to word the conversion failure.
    flat_failure: Option<(usize, usize)>,
    /// The message of the latest checked integer narrowing's out-of-range cell, read back by
    /// generated code to word the conversion failure.
    narrow_failure: Option<String>,
    /// Dispatch-value metadata for genus and register-vector arguments.
    value_specs: DispatchValueSpecs,
    /// Optional receipt reporter for the completed JIT-host device session.
    #[cfg(feature = "test-device")]
    stats_reporter: Option<JitStatsReporter>,
    /// Startup and execution clocks, absent for host-only tensor bridges.
    #[cfg(feature = "test-device")]
    timing: Option<JitRunTiming>,
    /// Source preparation and device-image build phase clocks for this run.
    #[cfg(feature = "test-device")]
    build_phases: JitBuildPhases,
    /// The handled device blocks open across the run's generated frames.
    #[cfg(feature = "test-device")]
    blocks: blocks::BlockStack,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) enum GenusFieldKind {
    Scalar {
        cell_tag: i32,
    },
    Vector {
        lane_tag: i32,
        lanes: usize,
    },
    Array {
        lane_tag: i32,
        len: usize,
    },
    Struct(radix_types::TypeId),
    Optional {
        tag: i32,
        inner: Box<GenusFieldKind>,
    },
}

/// One dispatch target's by-value struct parameter: its definition and declaration-ordered
/// fields with the ABI cell tag and structural carrier each field carries, so the bridge can
/// rebuild the runner struct value from a runtime record handle and encode mutable structs back.
#[derive(Clone, PartialEq, Eq)]
struct GenusCellSpec {
    /// The struct definition the rebuilt value names.
    def: radix::module::hir::DefId,
    /// Struct display name for writing back records across the bridge.
    name: String,
    /// Declaration-ordered `(field, cell tag)` pairs.
    fields: Vec<(radix::module::lexer::Symbol, i32)>,
    /// Declaration-ordered resolved field names matching `fields`.
    field_names: Vec<String>,
    /// Declaration-ordered structural field kinds matching `fields`.
    field_kinds: Vec<GenusFieldKind>,
}

/// The scalar lane tag and fixed width of a by-value vector dispatch parameter.
struct VectorParamSpec {
    /// Runtime tag carried by each packed lane cell.
    lane_tag: i32,
    /// Declared lane count.
    lanes: usize,
}

#[derive(Default)]
struct DispatchValueSpecs {
    /// By-value struct parameters keyed by function id and non-lane parameter position.
    genus: std::collections::BTreeMap<u32, Vec<Option<GenusCellSpec>>>,
    /// Unambiguous schemas keyed by definition for struct-valued results.
    genus_defs: handroll::FxHashMap<radix::module::hir::DefId, GenusCellSpec>,
    /// Specialized schemas for nested values.
    genus_schemas: handroll::FxHashMap<radix_types::TypeId, GenusCellSpec>,
    /// By-value register-vector parameters keyed by function id and non-lane parameter position.
    vectors: std::collections::BTreeMap<u32, Vec<Option<VectorParamSpec>>>,
    /// Fixed record layouts keyed by semantic type id, plus cell schemas keyed by definition.
    record_layouts: handroll::FxHashMap<radix_types::TypeId, Arc<RecordLayout>>,
    record_cells: handroll::FxHashMap<radix::module::hir::DefId, RecordCellSpec>,
}

#[derive(Clone)]
struct RecordCellSpec {
    def: radix::module::hir::DefId,
    name: String,
    fields: Vec<(radix::module::lexer::Symbol, String, FieldCell)>,
}

#[derive(Clone, Copy)]
enum FieldCell {
    Scalar(i32),
    Array { lane_tag: i32, len: usize },
}

/// The ABI cell tag a scalar/tensor struct field's carrier uses, mirroring the generator's
/// `cell_tag`: narrow floats carry the width-preserving tag, every scalar integer width the
/// widened int tag, and tensors `TAG_TENSOR`.
fn genus_field_tag(ty: MirType, table: &radix_types::TypeTable) -> Option<i32> {
    use radix_types::{NumericWidth, Primitive, Type};
    let ty = peel_genus_aliases(table, ty.semantic_id());
    let tag = match table.get(ty) {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => abi::TAG_FLOAT32,
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::Primitive(Primitive::Float) => abi::TAG_FLOAT,
        Type::Primitive(Primitive::Int)
        | Type::SizedNumeric(Primitive::Int, _)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_) => abi::TAG_INT,
        Type::Primitive(Primitive::Bool) => abi::TAG_BOOL,
        Type::Primitive(Primitive::String) => abi::TAG_TEXT,
        Type::Tensor(..) => abi::TAG_TENSOR,
        _ => return None,
    };
    i32::try_from(tag).ok()
}

/// Record-tensor cells use the CLIF value carrier: floats narrower than binary64 arrive as
/// binary32, while all other fields keep the ordinary genus field tag.
fn record_field_cell_tag(ty: MirType, table: &radix_types::TypeTable) -> Option<i32> {
    use radix_types::{NumericWidth, Primitive, Type};
    let resolved = peel_genus_aliases(table, ty.semantic_id());
    let narrow_float = matches!(
        table.get(resolved),
        Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. }
            if *width != NumericWidth::F64
    );
    if narrow_float {
        i32::try_from(abi::TAG_FLOAT32).ok()
    } else {
        genus_field_tag(ty, table)
    }
}

/// Exact runtime cell carrier tag for bridge value decoding/writeback (distinguishing `u64`
/// unsigned carriers via `TAG_U64`).
fn genus_carrier_tag(ty: MirType, table: &radix_types::TypeTable) -> Option<i32> {
    use radix_types::{NumericWidth, Primitive, Type};
    let resolved = peel_genus_aliases(table, ty.semantic_id());
    if matches!(
        table.get(resolved),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
            | Type::ModularWord(NumericWidth::U64)
            | Type::SaturatingWord(NumericWidth::U64)
    ) {
        return i32::try_from(abi::TAG_U64).ok();
    }
    genus_field_tag(ty, table)
}

fn peel_genus_aliases(
    table: &radix_types::TypeTable,
    mut ty: radix_types::TypeId,
) -> radix_types::TypeId {
    while let radix_types::Type::Alias(_, inner) = table.get(ty) {
        ty = *inner;
    }
    ty
}

fn genus_field_tag_and_kind(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: Option<&radix::module::lexer::Interner>,
    ty: MirType,
    genus_defs: &mut handroll::FxHashMap<radix::module::hir::DefId, GenusCellSpec>,
    genus_schemas: &mut handroll::FxHashMap<radix_types::TypeId, GenusCellSpec>,
    visiting: &mut handroll::FxHashSet<radix::module::hir::DefId>,
) -> Option<(i32, GenusFieldKind)> {
    use radix_types::{IndexExpr, Type};
    let table = validated.validation().types.as_table();
    if let Some(tag) = genus_field_tag(ty, table) {
        let cell_tag = genus_carrier_tag(ty, table)?;
        return Some((tag, GenusFieldKind::Scalar { cell_tag }));
    }
    let resolved = peel_genus_aliases(table, ty.semantic_id());
    match table.get(resolved) {
        Type::Vector(element, width) => {
            let lanes = match table.get_index(*width) {
                IndexExpr::Literal(count) => usize::try_from(*count).ok(),
                _ => None,
            }?;
            let lane_tag = genus_carrier_tag(MirType::semantic(*element), table)?;
            let list_tag = i32::try_from(abi::TAG_LIST).ok()?;
            Some((list_tag, GenusFieldKind::Vector { lane_tag, lanes }))
        }
        Type::BoundedArray { element, capacity } => {
            let len = match table.get_index(*capacity) {
                IndexExpr::Literal(count) => usize::try_from(*count).ok(),
                _ => None,
            }?;
            let lane_tag = genus_carrier_tag(MirType::semantic(*element), table)?;
            let list_tag = i32::try_from(abi::TAG_LIST).ok()?;
            Some((list_tag, GenusFieldKind::Array { lane_tag, len }))
        }
        Type::Struct(_) | Type::Applied(..) => {
            build_struct_genus_spec(validated, interner, ty, genus_defs, genus_schemas, visiting)?;
            let struct_tag = i32::try_from(abi::TAG_STRUCT).ok()?;
            Some((struct_tag, GenusFieldKind::Struct(resolved)))
        }
        Type::Option(inner) => {
            let (tag, inner_kind) = genus_field_tag_and_kind(
                validated,
                interner,
                MirType::semantic(*inner),
                genus_defs,
                genus_schemas,
                visiting,
            )?;
            let opt_tag = i32::try_from(abi::TAG_OPT).ok()?;
            Some((
                opt_tag,
                GenusFieldKind::Optional {
                    tag,
                    inner: Box::new(inner_kind),
                },
            ))
        }
        _ => None,
    }
}

fn build_struct_genus_spec(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: Option<&radix::module::lexer::Interner>,
    ty: MirType,
    genus_defs: &mut handroll::FxHashMap<radix::module::hir::DefId, GenusCellSpec>,
    genus_schemas: &mut handroll::FxHashMap<radix_types::TypeId, GenusCellSpec>,
    visiting: &mut handroll::FxHashSet<radix::module::hir::DefId>,
) -> Option<GenusCellSpec> {
    let applied = radix_mir::class_param::applied_class_of_type(ty, validated.validation())?;
    let def = applied.def_id;
    if !visiting.insert(def) {
        return None;
    }
    let context = validated.validation();
    let Some(instantiated_fields) =
        radix_mir::class_param::applied_class_field_types(applied, context)
    else {
        visiting.remove(&def);
        return None;
    };
    let mut fields = Vec::with_capacity(instantiated_fields.len());
    let mut field_names = Vec::with_capacity(instantiated_fields.len());
    let mut field_kinds = Vec::with_capacity(instantiated_fields.len());
    for (field, ty) in instantiated_fields {
        let Some((tag, kind)) =
            genus_field_tag_and_kind(validated, interner, ty, genus_defs, genus_schemas, visiting)
        else {
            visiting.remove(&def);
            return None;
        };
        fields.push((field, tag));
        field_names.push(
            interner
                .map(|interner| interner.resolve(field).to_owned())
                .unwrap_or_default(),
        );
        field_kinds.push(kind);
    }
    visiting.remove(&def);
    let name = context
        .display_names
        .get(&def)
        .cloned()
        .unwrap_or_else(|| format!("def{}", def.0));
    let spec = GenusCellSpec {
        def,
        name,
        fields,
        field_names,
        field_kinds,
    };
    let key = peel_genus_aliases(context.types.as_table(), ty.semantic_id());
    genus_schemas.insert(key, spec.clone());
    // Once specializations disagree, never restore a definition-only fallback merely
    // because a later parameter happens to match one of them.
    if genus_schemas
        .values()
        .any(|other| other.def == def && other != &spec)
    {
        genus_defs.remove(&def);
    } else {
        genus_defs.insert(def, spec.clone());
    }
    Some(spec)
}

/// Collect packed dense row layouts and host cell schemas for every struct element type of a
/// tensor in the program. Structs with `f16`/`bf16` fields register a [`RecordCellSpec`] using
/// the binary32 carrier; vector/bits fields still omit the cell spec. Each resolved struct keeps
/// its [`RecordLayout`] so `raw -> tensor<Struct, [...]>` byte reinterpretation works.
fn record_tensor_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
) -> (
    handroll::FxHashMap<radix_types::TypeId, Arc<RecordLayout>>,
    handroll::FxHashMap<radix::module::hir::DefId, RecordCellSpec>,
) {
    use radix_types::{IndexExpr, Type};
    let context = validated.validation();
    let table = context.types.as_table();
    let mut layouts = handroll::FxHashMap::default();
    let mut cells = handroll::FxHashMap::default();
    for ty in table.types() {
        let Type::Tensor(element, _) = ty else {
            continue;
        };
        let resolved = peel_genus_aliases(table, *element);
        if !matches!(table.get(resolved), Type::Struct(_)) {
            continue;
        }
        let Ok(layout) = RecordLayout::resolve(*element, context) else {
            continue;
        };
        let def = layout.def();
        layouts.insert(*element, Arc::new(layout));
        let Some(order) = context.struct_field_order.get(&def) else {
            continue;
        };
        let Some(fields) = context.struct_fields.get(&def) else {
            continue;
        };
        let mut cell_fields = Vec::with_capacity(order.len());
        let mut valid = true;
        for &field in order {
            let Some(&field_ty) = fields.get(&field) else {
                valid = false;
                break;
            };
            let value_ty = peel_genus_aliases(table, field_ty.semantic_id());
            let field_cell = match table.get(value_ty) {
                Type::BoundedArray { element, capacity } => {
                    let len = match table.get_index(*capacity) {
                        IndexExpr::Literal(count) => usize::try_from(*count).ok(),
                        _ => None,
                    };
                    len.zip(record_field_cell_tag(MirType::semantic(*element), table))
                        .map(|(len, lane_tag)| FieldCell::Array { lane_tag, len })
                }
                _ => record_field_cell_tag(field_ty, table).map(FieldCell::Scalar),
            };
            let Some(field_cell) = field_cell else {
                valid = false;
                break;
            };
            cell_fields.push((field, interner.resolve(field).to_owned(), field_cell));
        }
        if !valid || cell_fields.len() != order.len() {
            continue;
        }
        let name = context
            .display_names
            .get(&def)
            .cloned()
            .unwrap_or_else(|| format!("def{}", def.0));
        cells.insert(
            def,
            RecordCellSpec {
                def,
                name,
                fields: cell_fields,
            },
        );
    }
    (layouts, cells)
}

fn build_dispatch_value_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    targets: &handroll::FxHashSet<radix_mir::MirFunctionId>,
) -> DispatchValueSpecs {
    let (record_layouts, record_cells) = record_tensor_specs(validated, interner);
    let mut genus_defs = handroll::FxHashMap::default();
    let mut genus_schemas = handroll::FxHashMap::default();
    let genus = genus_cell_specs_with_defs(
        validated,
        Some(interner),
        targets,
        &mut genus_defs,
        &mut genus_schemas,
    );
    DispatchValueSpecs {
        genus,
        genus_defs,
        genus_schemas,
        vectors: vector_param_specs(validated, targets),
        record_layouts,
        record_cells,
    }
}

#[allow(dead_code)]
fn genus_cell_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    targets: &handroll::FxHashSet<radix_mir::MirFunctionId>,
) -> std::collections::BTreeMap<u32, Vec<Option<GenusCellSpec>>> {
    let mut genus_defs = handroll::FxHashMap::default();
    genus_cell_specs_with_defs(
        validated,
        None,
        targets,
        &mut genus_defs,
        &mut handroll::FxHashMap::default(),
    )
}

fn genus_cell_specs_with_defs(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: Option<&radix::module::lexer::Interner>,
    targets: &handroll::FxHashSet<radix_mir::MirFunctionId>,
    genus_defs: &mut handroll::FxHashMap<radix::module::hir::DefId, GenusCellSpec>,
    genus_schemas: &mut handroll::FxHashMap<radix_types::TypeId, GenusCellSpec>,
) -> std::collections::BTreeMap<u32, Vec<Option<GenusCellSpec>>> {
    use radix_mir::MirParamMode;
    let mut specs = std::collections::BTreeMap::new();
    let mut visiting = handroll::FxHashSet::default();
    for function in &validated.program().functions {
        if !targets.contains(&function.id) {
            continue;
        }
        let params = function
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
            .collect::<Vec<_>>();
        let mut row = Vec::with_capacity(params.len());
        let mut any = false;
        for param in &params {
            visiting.clear();
            // A failed outer schema may already have registered nested schemas. Do not let
            // those partial registrations reject a later, otherwise valid specialization.
            let mut candidate_defs = genus_defs.clone();
            let mut candidate_schemas = genus_schemas.clone();
            let spec = build_struct_genus_spec(
                validated,
                interner,
                param.ty,
                &mut candidate_defs,
                &mut candidate_schemas,
                &mut visiting,
            );
            if spec.is_some() {
                *genus_defs = candidate_defs;
                *genus_schemas = candidate_schemas;
            }
            any |= spec.is_some();
            row.push(spec);
        }
        if any {
            specs.insert(function.id.0, row);
        }
    }
    specs
}

/// Collect by-value vector parameter layouts for dispatch targets. Unsupported lane types or
/// dynamic widths have no metadata, so a matching list-tag call fails closed at the bridge.
fn vector_param_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    targets: &handroll::FxHashSet<radix_mir::MirFunctionId>,
) -> std::collections::BTreeMap<u32, Vec<Option<VectorParamSpec>>> {
    use radix_mir::MirParamMode;
    use radix_types::{IndexExpr, Type};
    let table = validated.validation().types.as_table();
    let mut specs = std::collections::BTreeMap::new();
    for function in &validated.program().functions {
        if !targets.contains(&function.id) {
            continue;
        }
        let params = function
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
            .collect::<Vec<_>>();
        let mut row = Vec::with_capacity(params.len());
        let mut any = false;
        for param in params {
            let spec = match table.get(param.ty.semantic_id()) {
                Type::Vector(element, width) => {
                    let lanes = match table.get_index(*width) {
                        IndexExpr::Literal(count) => usize::try_from(*count).ok(),
                        _ => None,
                    };
                    lanes
                        .zip(genus_field_tag(MirType::semantic(*element), table))
                        .map(|(lanes, lane_tag)| VectorParamSpec { lane_tag, lanes })
                }
                _ => None,
            };
            any |= spec.is_some();
            row.push(spec);
        }
        if any {
            specs.insert(function.id.0, row);
        }
    }
    specs
}

thread_local! {
    /// Installed by [`install`] before the JIT image runs; taken back by [`clear`].
    static BRIDGE: RefCell<Option<BridgeState>> = const { RefCell::new(None) };
}

/// Install the bridge for a run; a previous install is replaced wholesale.
#[cfg(feature = "test-device")]
fn install(
    dispatcher: Rc<RefCell<SessionKernelDispatcher>>,
    args: Vec<String>,
    report: bool,
    input: PathBuf,
    rendering: FailureRendering,
    stats_reporter: Option<JitStatsReporter>,
    specs: DispatchValueSpecs,
    build_phases: JitBuildPhases,
) {
    install_bridge_with_build_phases(
        Some(dispatcher),
        args,
        report,
        input,
        rendering,
        stats_reporter,
        specs,
        build_phases,
    );
}

#[cfg(feature = "test-device")]
fn install_host_tensors_with_record_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    args: Vec<String>,
    input: PathBuf,
    rendering: FailureRendering,
) {
    let (record_layouts, record_cells) = record_tensor_specs(validated, interner);
    install_bridge(
        None,
        args,
        false,
        input,
        rendering,
        None,
        DispatchValueSpecs {
            record_layouts,
            record_cells,
            ..DispatchValueSpecs::default()
        },
    );
}

/// Install a tensor bridge with no device session; kernel-free tensor work is host execution.
#[allow(dead_code)]
#[cfg(feature = "test-device")]
fn install_host_tensors(args: Vec<String>, input: PathBuf, rendering: FailureRendering) {
    install_bridge(
        None,
        args,
        false,
        input,
        rendering,
        None,
        DispatchValueSpecs::default(),
    );
}

#[cfg(feature = "test-device")]
fn install_bridge(
    dispatcher: Option<Rc<RefCell<SessionKernelDispatcher>>>,
    args: Vec<String>,
    report: bool,
    input: PathBuf,
    rendering: FailureRendering,
    stats_reporter: Option<JitStatsReporter>,
    specs: DispatchValueSpecs,
) {
    install_bridge_with_build_phases(
        dispatcher,
        args,
        report,
        input,
        rendering,
        stats_reporter,
        specs,
        JitBuildPhases::default(),
    );
}

#[cfg(feature = "test-device")]
fn install_bridge_with_build_phases(
    dispatcher: Option<Rc<RefCell<SessionKernelDispatcher>>>,
    args: Vec<String>,
    report: bool,
    input: PathBuf,
    rendering: FailureRendering,
    stats_reporter: Option<JitStatsReporter>,
    specs: DispatchValueSpecs,
    build_phases: JitBuildPhases,
) {
    BRIDGE.with(|bridge| {
        *bridge.borrow_mut() = Some(BridgeState {
            dispatcher,
            tensors: TensorRegistry::new(),
            roots: RootStack::new(),
            args,
            report,
            input,
            rendering,
            flat_failure: None,
            narrow_failure: None,
            value_specs: specs,
            stats_reporter,
            timing: None,
            build_phases,
            blocks: blocks::BlockStack::default(),
        });
    });
}

/// Install the host tensor bridge without a device session.
#[cfg(not(feature = "test-device"))]
pub(super) fn install_public_host_tensors(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
) {
    let (record_layouts, record_cells) = record_tensor_specs(validated, interner);
    install_public_bridge(
        Vec::new(),
        PathBuf::new(),
        FailureRendering {
            mode: radix::services::DiagnosticMode::Diagnostics,
            pack: None,
        },
        DispatchValueSpecs {
            record_layouts,
            record_cells,
            ..DispatchValueSpecs::default()
        },
    );
}

#[cfg(all(test, not(feature = "test-device")))]
fn install_host_tensors(args: Vec<String>, input: PathBuf, rendering: FailureRendering) {
    install_public_bridge(args, input, rendering, DispatchValueSpecs::default());
}

#[cfg(not(feature = "test-device"))]
fn install_public_bridge(
    args: Vec<String>,
    input: PathBuf,
    rendering: FailureRendering,
    specs: DispatchValueSpecs,
) {
    BRIDGE.with(|bridge| {
        *bridge.borrow_mut() = Some(BridgeState {
            tensors: TensorRegistry::new(),
            roots: RootStack::new(),
            args,
            report: false,
            input,
            rendering,
            flat_failure: None,
            narrow_failure: None,
            value_specs: specs,
        });
    });
}

/// The bridge symbol family as a JIT runtime-table slice, paired with
/// [`radix_mir_clif::abi::device`] names.
pub(crate) fn bridge_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        (device::TENSOR_CREATE.name, tensor_create as *const u8),
        (device::TENSOR_STORE.name, tensor_store as *const u8),
        (
            device::TENSOR_CREATE_LANES.name,
            tensor_create_lanes as *const u8,
        ),
        (device::TENSOR_EMPTY.name, tensor_empty as *const u8),
        (device::BYTE_VIEW_TENSOR.name, byte_view_tensor as *const u8),
        (device::BYTE_LIST_TENSOR.name, byte_list_tensor as *const u8),
        (
            device::TENSOR_FROM_BYTES.name,
            tensor_from_bytes as *const u8,
        ),
        (
            device::TENSOR_FROM_RECORD_BYTES.name,
            tensor_from_record_bytes as *const u8,
        ),
        (device::TENSOR_FROM_FLAT.name, tensor_from_flat as *const u8),
        (
            device::TENSOR_FROM_FLAT_LANES.name,
            tensor_from_flat_lanes as *const u8,
        ),
        (
            device::TENSOR_FLAT_FAILURE.name,
            tensor_flat_failure as *const u8,
        ),
        (
            device::TENSOR_NARROW_CHECKED.name,
            tensor_narrow_checked as *const u8,
        ),
        (
            device::TENSOR_NARROW_FAILURE.name,
            tensor_narrow_failure as *const u8,
        ),
        (device::TENSOR_FLATTEN.name, tensor_flatten as *const u8),
        (
            device::PACKED_TENSOR_TO_WORDS.name,
            packed_tensor_to_words as *const u8,
        ),
        (
            device::PACKED_TENSOR_FROM_WORDS.name,
            packed_tensor_from_words as *const u8,
        ),
        (
            device::PACKED_TENSOR_TO_BYTES.name,
            packed_tensor_to_bytes as *const u8,
        ),
        (
            device::PACKED_TENSOR_FROM_BYTES.name,
            packed_tensor_from_bytes as *const u8,
        ),
        (device::TENSOR_LENGTH.name, tensor_length as *const u8),
        (device::TENSOR_GET.name, tensor_get as *const u8),
        (device::TENSOR_GET_RANK1.name, tensor_get_rank1 as *const u8),
        (device::TENSOR_INDEX.name, tensor_index as *const u8),
        (
            device::TENSOR_INDEX_UNCHECKED.name,
            tensor_index_unchecked as *const u8,
        ),
        (
            device::TENSOR_UNBACKED_SEED.name,
            cells::tensor_unbacked_seed as *const u8,
        ),
        (device::TENSOR_GET_OPT.name, tensor_get_opt as *const u8),
        (device::TENSOR_SET.name, tensor_set as *const u8),
        (
            device::TENSOR_SET_INDEX_UNCHECKED.name,
            tensor_set_index_unchecked as *const u8,
        ),
        (device::TENSOR_FILL.name, tensor_fill as *const u8),
        (device::TENSOR_FILL_ROW.name, tensor_fill_row as *const u8),
        (device::TENSOR_COPY_INTO.name, tensor_copy_into as *const u8),
        (
            device::TENSOR_SLICE_VIEW_COPY_INTO.name,
            tensor_slice_view_copy_into as *const u8,
        ),
        (device::TENSOR_RESHAPE.name, tensor_reshape as *const u8),
        (device::TENSOR_EXPAND.name, tensor_expand as *const u8),
        (device::TENSOR_SHIFT.name, tensor_shift as *const u8),
        (
            device::TENSOR_LIMES_BUILTIN.name,
            tensor_limes_builtin as *const u8,
        ),
        (
            device::TENSOR_LIMES_CUSTOM.name,
            tensor_limes_custom as *const u8,
        ),
        (device::TENSOR_TRANSPOSE.name, tensor_transpose as *const u8),
        (device::TENSOR_MEAN.name, tensor_mean as *const u8),
        (
            device::TENSOR_MATERIALIZE.name,
            tensor_materialize as *const u8,
        ),
        (device::TENSOR_SUM.name, tensor_sum as *const u8),
        (device::TENSOR_EXTREMUM.name, tensor_extremum as *const u8),
        (
            device::SPARSE_NONZERO_COUNT.name,
            sparse_nonzero_count as *const u8,
        ),
        (device::TENSOR_EXTENT.name, tensor_extent as *const u8),
        (device::TENSOR_RANK.name, tensor_rank as *const u8),
        (device::TENSOR_SHAPE.name, tensor_shape as *const u8),
        (device::TENSOR_SLICE_ND.name, tensor_slice_nd as *const u8),
        (device::TENSOR_CONCAT.name, tensor_concat as *const u8),
        (
            device::TENSOR_SLICE_AXIS.name,
            tensor_slice_axis as *const u8,
        ),
        (device::TENSOR_SLICE.name, tensor_slice as *const u8),
        (
            device::TENSOR_SHAPE_CHECK.name,
            tensor_shape_check as *const u8,
        ),
        (
            device::TENSOR_SHAPE_SIZE.name,
            tensor_shape_size as *const u8,
        ),
        (device::DEVICE_FLUSH.name, device_flush as *const u8),
        (device::FRAME_ENTER.name, frame_enter as *const u8),
        (device::FRAME_LEAVE.name, frame_leave as *const u8),
        (device::TENSOR_LIFT.name, tensor_lift as *const u8),
        (
            device::TENSOR_ARITHMETIC.name,
            tensor_arithmetic as *const u8,
        ),
        (device::TENSOR_SELECT.name, tensor_select as *const u8),
        (device::TENSOR_MATMUL.name, tensor_matmul as *const u8),
        (device::TENSOR_MAP.name, tensor_map as *const u8),
        (device::TENSOR_MAP2.name, tensor_map2 as *const u8),
        (
            device::TENSOR_LDEXP_SCALAR.name,
            tensor_ldexp_scalar as *const u8,
        ),
        (
            device::TENSOR_LDEXP_TENSOR.name,
            tensor_ldexp_tensor as *const u8,
        ),
        (device::TENSOR_FMA.name, tensor_fma as *const u8),
        (device::TENSOR_METHOD.name, tensor_method as *const u8),
        (
            device::TENSOR_ROWS.name,
            tensor_rows::tensor_rows as *const u8,
        ),
        (device::TENSOR_WHOLE_EQ.name, tensor_whole_eq as *const u8),
        (
            device::TENSOR_SHAPED_COMPARE.name,
            tensor_shaped_compare as *const u8,
        ),
        (device::TENSOR_DUPLICATE.name, tensor_duplicate as *const u8),
        (device::TENSOR_PIN.name, tensor_pin as *const u8),
        #[cfg(feature = "test-device")]
        (device::DEVICE_CALL.name, device_call as *const u8),
        #[cfg(feature = "test-device")]
        (device::DEVICE_TRY_CALL.name, device_try_call as *const u8),
        (device::DEVICE_FINISH.name, device_finish as *const u8),
        #[cfg(feature = "test-device")]
        (
            device::DEVICE_BLOCK_ENTER.name,
            blocks::device_block_enter as *const u8,
        ),
        #[cfg(feature = "test-device")]
        (
            device::DEVICE_BLOCK_DEPTH.name,
            blocks::device_block_depth as *const u8,
        ),
        #[cfg(feature = "test-device")]
        (
            device::DEVICE_BLOCK_OWNER.name,
            blocks::device_block_owner as *const u8,
        ),
        #[cfg(feature = "test-device")]
        (
            device::DEVICE_BLOCK_EXIT.name,
            blocks::device_block_exit as *const u8,
        ),
        #[cfg(feature = "test-device")]
        (
            device::DEVICE_BLOCK_DELIVER.name,
            blocks::device_block_deliver as *const u8,
        ),
        #[cfg(feature = "test-device")]
        (
            device::DEVICE_BLOCK_ERROR.name,
            blocks::device_block_error as *const u8,
        ),
        (device::ENTRY_ARGS.name, entry_args as *const u8),
    ]
}

/// Drop the thread-local device bridge (and its live dispatcher/worker guards) before process exit.
///
/// Safe to call whether or not a bridge is installed, and safe if invoked while `BRIDGE` is
/// already borrowed (in which case the active borrower is responsible for dropping `state.dispatcher`).
pub(super) fn teardown_device_bridge() {
    if BRIDGE
        .try_with(|bridge| {
            if let Ok(mut slot) = bridge.try_borrow_mut() {
                drop(slot.take());
            }
        })
        .is_err()
    {}
}

/// End the run through the runtime trap with the interpreter's own message text.
fn trap(arena: &Arena, message: &str) -> ! {
    teardown_device_bridge();
    let bytes = message.as_bytes();
    // SAFETY: the trap entry point takes readable bytes and never returns.
    unsafe {
        faber_rt_clif::__faber_clif_v1_trap(
            arena as *const Arena,
            bytes.as_ptr(),
            bytes.len() as i64,
        );
    }
}

/// End the run for a runner error the dispatcher or a residency read raised.
///
/// A device error (`E_DEVICE_*`) prints the packaged diagnostic the interpreted device route
/// prints, then exits with the error's own status class. Any other error ends the run through
/// the runtime's trap with its message, as before.
#[cfg(test)]
static EDGE_TEST_DIAGNOSTIC: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn fail_run(arena: &Arena, state: &mut BridgeState, error: &radix_mir_values::RunnerError) -> ! {
    #[cfg(test)]
    if EDGE_TEST_DIAGNOSTIC.load(std::sync::atomic::Ordering::Relaxed) {
        eprintln!("bridge diagnostic identity: {} {}", error.code, error.issue);
    }
    let is_device_error = error.issue.starts_with("E_DEVICE_");
    // Any failure (device error or cluster transport `E_INTERNAL`) exits before generated
    // code reaches DEVICE_FINISH. Capture the dispatcher's host-side counters whenever a
    // live dispatcher exists so --stats-file is still produced for failed runs, then drop
    // all device-session handles so spawned cluster workers close and reap cleanly.
    #[cfg(feature = "test-device")]
    {
        if let (Some(reporter), Some(dispatcher)) =
            (state.stats_reporter.as_ref(), state.dispatcher.as_ref())
            && let Ok(dispatcher) = dispatcher.try_borrow()
        {
            let receipt = dispatcher.receipt();
            emit_jit_device_stats(
                reporter,
                &receipt,
                state.timing.as_ref(),
                error.exit_status(),
                &state.build_phases,
            );
        }
        drop(state.dispatcher.take());
    }
    state.tensors = TensorRegistry::new();
    if !is_device_error {
        trap(arena, &error.message);
    }
    let diagnostic = radix::program::mir::mir_diag(&state.input, error.message.clone())
        .with_arg("issue", error.issue.clone())
        .with_arg("code", error.issue.clone())
        .with_arg("detail", error.message.clone())
        .with_arg("exit_status", error.exit_status().to_string())
        .with_arg("runtime_facts", serde_json::json!(error.args).to_string());
    faber_rt_clif::flush_output();
    crate::postprocess::print_diagnostics_or_compact(
        &[diagnostic],
        state.rendering.mode,
        state.rendering.pack.as_ref(),
        |diagnostics| {
            for diagnostic in diagnostics {
                eprintln!("error: {}: {}", error.issue, diagnostic.message);
            }
        },
    );
    std::process::exit(error.exit_status());
}

/// Run one closure against the installed bridge state, or trap when absent.
fn with_bridge<R>(arena: &Arena, body: impl FnOnce(&mut BridgeState) -> R) -> R {
    BRIDGE.with(|bridge| {
        let mut state = bridge.borrow_mut();
        let Some(state) = state.as_mut() else {
            trap(arena, "device bridge is not installed");
        };
        body(state)
    })
}

#[cfg(feature = "test-device")]
fn dispatch_argument_value(
    arena: &Arena,
    state: &BridgeState,
    function: MirFunctionId,
    index: usize,
    tag: i32,
    bits: i64,
) -> Value {
    if i64::from(tag) == abi::TAG_STRUCT {
        let spec = state
            .value_specs
            .genus
            .get(&function.0)
            .and_then(|row| row.get(index))
            .and_then(|slot| slot.as_ref())
            .unwrap_or_else(|| trap(arena, "device bridge is missing record cell metadata"));
        return genus_struct_value(arena, state, spec, bits);
    }
    if i64::from(tag) == abi::TAG_LIST
        && let Some(spec) = state
            .value_specs
            .vectors
            .get(&function.0)
            .and_then(|row| row.get(index))
            .and_then(|slot| slot.as_ref())
    {
        // SAFETY: the call's argument list owns this vector lane list for the dispatch.
        let cells = unsafe { list_cells(arena, bits as *mut List) };
        if cells.len() != spec.lanes {
            trap(arena, "device bridge vector lane count");
        }
        let lanes = cells
            .into_iter()
            .map(|(lane_tag, lane_bits)| {
                if lane_tag != spec.lane_tag {
                    trap(arena, "device bridge vector lane tag");
                }
                cell_value(arena, state, lane_tag, lane_bits)
            })
            .collect();
        return Value::Vector(Rc::new(RefCell::new(lanes)));
    }
    cell_value(arena, state, tag, bits)
}

/// Route one call through the kernel dispatcher and collect the result cells.
///
/// # Safety
///
/// `arguments` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
#[cfg(feature = "test-device")]
unsafe extern "C" fn device_call(
    arena: *const Arena,
    function: i64,
    mutable_mask: i64,
    arguments: *mut List,
) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let function = MirFunctionId(u32::try_from(function).unwrap_or(u32::MAX));
    with_bridge(arena, |state| {
        // SAFETY: caller holds the list live for the call.
        let cells = unsafe { list_cells(arena, arguments) };
        let named = cells
            .iter()
            .filter(|(tag, _)| *tag == abi::TAG_TENSOR as i32)
            .map(|(_, bits)| *bits)
            .collect::<Vec<_>>();
        collect_if_due(arena, state, &named);
        let mut values = cells
            .into_iter()
            .enumerate()
            .map(|(index, (tag, bits))| {
                dispatch_argument_value(arena, state, function, index, tag, bits)
            })
            .collect::<Vec<Value>>();
        let owner = state.blocks.take_owner();
        let Some(dispatcher) = state.dispatcher.as_ref() else {
            trap(arena, "kernel dispatch without a device session");
        };
        let dispatched = dispatcher
            .try_borrow_mut()
            .map_err(|_| {
                radix_mir_values::RunnerError::internal(
                    Span::default(),
                    "kernel dispatcher is busy",
                )
            })
            .and_then(|mut dispatcher| {
                dispatcher.set_launch_owner(owner);
                dispatcher.dispatch(function, &mut values, Span::default())
            });
        let result = match dispatched {
            Ok(result) => result,
            Err(error) => fail_run(arena, state, &error),
        };
        // A fresh runtime list from the live run arena.
        let results = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        for (index, value) in values.iter().enumerate() {
            if mutable_mask >> index & 1 == 1 {
                let spec = state
                    .value_specs
                    .genus
                    .get(&function.0)
                    .and_then(|row| row.get(index))
                    .and_then(Option::as_ref)
                    .cloned();
                let (tag, bits) = match spec {
                    Some(spec) => encode_struct_from_spec(arena, state, &spec, value),
                    None => value_cell(arena, state, value),
                };
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, results, tag, bits) };
            }
        }
        if let Some(result) = result {
            let (tag, bits) = value_cell(arena, state, &result);
            // SAFETY: fresh live list handle.
            unsafe { push_cell(arena, results, tag, bits) };
        }
        results
    })
}

/// Route one failable call through the kernel dispatcher, completing the launch and taking a
/// recoverable kernel fault at the call (the plain handled-block contract: a `⇥` kernel call
/// waits at the call).
///
/// The result list carries the [`device_call`] cells, then a status cell (`TAG_INT`, zero ok
/// or one faulted) and an error cell: the fault text as a `TAG_TEXT` payload when faulted,
/// otherwise a zero `TAG_INT` placeholder the ok path never reads. A dispatcher failure
/// (an unsupported or fatal-fault launch) terminates the run, as [`device_call`] does.
///
/// # Safety
///
/// `arguments` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
#[cfg(feature = "test-device")]
unsafe extern "C" fn device_try_call(
    arena: *const Arena,
    function: i64,
    mutable_mask: i64,
    arguments: *mut List,
) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let function = MirFunctionId(u32::try_from(function).unwrap_or(u32::MAX));
    with_bridge(arena, |state| {
        // SAFETY: caller holds the list live for the call.
        let cells = unsafe { list_cells(arena, arguments) };
        let named = cells
            .iter()
            .filter(|(tag, _)| *tag == abi::TAG_TENSOR as i32)
            .map(|(_, bits)| *bits)
            .collect::<Vec<_>>();
        collect_if_due(arena, state, &named);
        let mut values = cells
            .into_iter()
            .enumerate()
            .map(|(index, (tag, bits))| {
                dispatch_argument_value(arena, state, function, index, tag, bits)
            })
            .collect::<Vec<_>>();
        let owner = state.blocks.take_owner();
        let Some(dispatcher) = state.dispatcher.clone() else {
            trap(arena, "kernel dispatch without a device session");
        };
        let dispatched = dispatcher
            .try_borrow_mut()
            .map_err(|_| {
                radix_mir_values::RunnerError::internal(
                    Span::default(),
                    "kernel dispatcher is busy",
                )
            })
            .and_then(|mut dispatcher| {
                dispatcher.set_launch_owner(owner);
                dispatcher.dispatch(function, &mut values, Span::default())
            });
        let result = match dispatched {
            Ok(result) => result,
            Err(error) => {
                drop(dispatcher);
                fail_run(arena, state, &error);
            }
        };
        // A fresh runtime list from the live run arena.
        let results = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        for (index, value) in values.iter().enumerate() {
            if mutable_mask >> index & 1 == 1 {
                let spec = state
                    .value_specs
                    .genus
                    .get(&function.0)
                    .and_then(|row| row.get(index))
                    .and_then(Option::as_ref)
                    .cloned();
                let (tag, bits) = match spec {
                    Some(spec) => encode_struct_from_spec(arena, state, &spec, value),
                    None => value_cell(arena, state, value),
                };
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, results, tag, bits) };
            }
        }
        if let Some(result) = result {
            let (tag, bits) = value_cell(arena, state, &result);
            // SAFETY: fresh live list handle.
            unsafe { push_cell(arena, results, tag, bits) };
        }
        // Complete queued work (deferred producers, fused reductions), then take the
        // first recoverable fault at the call; a fault surfaced by the flush that is
        // fatal came back as the flush error above.
        let flushed = dispatcher
            .try_borrow_mut()
            .map_err(|_| {
                radix_mir_values::RunnerError::internal(
                    Span::default(),
                    "kernel dispatcher is busy",
                )
            })
            .and_then(|mut dispatcher| KernelDispatcher::flush(&mut *dispatcher));
        if let Err(error) = flushed {
            drop(dispatcher);
            fail_run(arena, state, &error);
        }
        let fault = dispatcher
            .try_borrow_mut()
            .map_err(|_| {
                radix_mir_values::RunnerError::internal(
                    Span::default(),
                    "kernel dispatcher is busy",
                )
            })
            .and_then(|mut dispatcher| KernelDispatcher::deliver_faults(&mut *dispatcher))
            .ok()
            .flatten();
        // A fault an earlier launch of an enclosing block left behind is not this call's:
        // it unwinds to its own block at that block's next delivery point.
        let fault = match fault {
            Some(fault) if fault.owner != owner => {
                state.blocks.carry(fault);
                None
            }
            other => other,
        };
        let (status_tag, status_bits, error_tag, error_bits) = match fault {
            Some(fault) => (
                abi::TAG_INT as i32,
                1,
                abi::TAG_TEXT as i32,
                text_cell(fault.text.as_bytes()),
            ),
            None => (abi::TAG_INT as i32, 0, abi::TAG_INT as i32, 0),
        };
        // SAFETY: fresh live list handle.
        unsafe { push_cell(arena, results, status_tag, status_bits) };
        // SAFETY: fresh live list handle.
        unsafe { push_cell(arena, results, error_tag, error_bits) };
        results
    })
}

/// Make queued device work observable before host output, as the interpreter's output delivery
/// point does: a fatal fault an earlier launch recorded ends the run here.
#[unsafe(no_mangle)]
#[cfg(feature = "test-device")]
unsafe extern "C" fn device_flush(arena: *const Arena) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let Some(dispatcher) = state.dispatcher.as_ref() else {
            return;
        };
        let flushed = dispatcher
            .try_borrow_mut()
            .map_err(|_| {
                radix_mir_values::RunnerError::internal(
                    Span::default(),
                    "kernel dispatcher is busy",
                )
            })
            .and_then(|mut dispatcher| KernelDispatcher::flush(&mut *dispatcher));
        if let Err(error) = flushed {
            fail_run(arena, state, &error);
        }
    });
}

/// Finish the session at program end.
#[unsafe(no_mangle)]
#[cfg(feature = "test-device")]
unsafe extern "C" fn device_finish(arena: *const Arena) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        if state.report {
            let stats = state.tensors.stats();
            eprintln!(
                "debug: device bridge tensors: created {}, freed {}, peak {}, live {}, collections {}",
                stats.created, stats.freed, stats.peak, stats.live, stats.collections
            );
        }
        let Some(dispatcher) = state.dispatcher.clone() else {
            return;
        };
        let finished = dispatcher
            .try_borrow_mut()
            .map_err(|_| {
                radix_mir_values::RunnerError::internal(
                    Span::default(),
                    "kernel dispatcher is busy",
                )
            })
            .and_then(|mut dispatcher| dispatcher.finish());
        if let Err(error) = finished {
            drop(dispatcher);
            fail_run(arena, state, &error);
        }
        let leftover = dispatcher.try_borrow_mut().ok().and_then(|mut dispatcher| {
            KernelDispatcher::deliver_faults(&mut *dispatcher)
                .ok()
                .flatten()
        });
        if let Some(reporter) = state.stats_reporter.clone() {
            let Ok(receipt) = dispatcher
                .try_borrow()
                .map(|dispatcher| dispatcher.receipt())
            else {
                drop(dispatcher);
                state.tensors = TensorRegistry::new();
                drop(state.dispatcher.take());
                trap(arena, "kernel dispatcher is busy");
            };
            let exit = if leftover.is_some() { 70 } else { 0 };
            emit_jit_device_stats(
                &reporter,
                &receipt,
                state.timing.as_ref(),
                exit,
                &state.build_phases,
            );
        }
        // Release all device-session handles now so any locally spawned cluster worker processes
        // receive `Message::Close` and are reaped cleanly before returning or trapping.
        drop(dispatcher);
        state.tensors = TensorRegistry::new();
        drop(state.dispatcher.take());
        if let Some(fault) = state.blocks.take_carried().or(leftover) {
            trap(arena, &format!("unhandled kernel fault: {}", fault.text));
        }
    });
}

/// A host-only bridge has no queued device work to flush or finish.
#[cfg(not(feature = "test-device"))]
unsafe extern "C" fn device_flush(_arena: *const Arena) {}

#[cfg(not(feature = "test-device"))]
unsafe extern "C" fn device_finish(_arena: *const Arena) {}

/// Build the JIT-host device artifact from the completed dispatcher snapshot. This reads only
/// host-side counters after the final flush, including GPU durations when statistics armed sampling.
#[cfg(feature = "test-device")]
fn emit_jit_device_stats(
    reporter: &JitStatsReporter,
    receipt: &super::device::DispatcherReceipt,
    timing: Option<&JitRunTiming>,
    exit: i32,
    phases: &JitBuildPhases,
) {
    let runtime = receipt.runtime.clone();
    let gpu_timing = if runtime.timed_launch_count == 0 {
        DeviceGpuTiming::Unavailable
    } else if runtime.untimed_launch_count == 0 {
        DeviceGpuTiming::PerLaunch
    } else {
        DeviceGpuTiming::Partial
    };
    let device_receipt = DeviceRunReceipt {
        admit_ns: timing.map_or(0, |timing| timing.admit_ns),
        prepare_ns: timing.map_or(phases.prepare_ns, |timing| timing.prepare_ns),
        host_compile_ns: timing.map_or(phases.host_compile_ns, |timing| timing.host_compile_ns),
        package_analysis_ns: phases.package_analysis_ns,
        mir_lowering_ns: phases.mir_lowering_ns,
        image_build_ns: timing.map_or(phases.image_build_ns, |timing| timing.image_build_ns),
        image_kernel_count: phases.image_kernel_count,
        image_build_ns_per_kernel: phases.image_build_ns_per_kernel,
        image_emission_ns: phases.image_emission_ns,
        image_kernel_construction_ns: phases.image_kernel_construction_ns.clone(),
        image_entry_sources: phases.image_entry_sources.clone(),
        image_ptx_compile_ns: phases.image_ptx_compile_ns,
        metal_library_compile_ns: phases.metal_library_compile_ns,
        metal_pipeline_compile_ns: phases.metal_pipeline_compile_ns,
        module_compile_ns: timing
            .map_or(phases.module_compile_ns, |timing| timing.module_compile_ns),
        execution_ns: timing.map_or(0, |timing| wall_nanoseconds(timing.execution_started)),
        runtime,
        uploads: receipt.transfers.uploads,
        downloads: receipt.transfers.downloads,
        uploaded_bytes: receipt.transfers.uploaded_bytes,
        device_cleared_bytes: receipt.transfers.device_cleared_bytes,
        downloaded_bytes: receipt.transfers.downloaded_bytes,
        host_encode_ns: receipt.host_encode_ns,
        launch_plan_ns: receipt.launch_plan_ns,
        launch_submit_ns: receipt.launch_submit_ns,
        host_blocked_ns: receipt.host_blocked_ns,
        transfer_write_api_ns: receipt.transfer_timing.write_api_ns,
        transfer_read_api_ns: receipt.transfer_timing.read_api_ns,
        cuda_driver_module_load_ns: receipt.driver_module_load_ns,
        model_upload_ns: receipt.transfer_timing.first_use_write_api_ns,
        model_bytes_uploaded: receipt.transfers.first_use_bytes,
        host_fresh_output_bytes: receipt.host_fresh_output_bytes,
        gpu_timing,
        span_avoidable: receipt
            .span_avoidable
            .iter()
            .map(|(entry, class)| crate::package::mir::SpanAvoidable {
                entry: entry.clone(),
                kind: class.kind().as_str(),
                avoidable: class.name(),
                detail: Some(class.detail()),
            })
            .collect(),
        kir_launches: crate::package::mir::kir_launches(&receipt),
        kir_not_yet: crate::package::mir::kir_not_yet(&receipt),
        kir_stage_launches: receipt.kir_stage_launches,
        old_path: crate::package::mir::old_path(&receipt),
        stream: receipt.stream.clone(),
    };
    reporter(device_receipt, None, exit);
}

/// The process argument vector as one fresh list of text cells.
#[unsafe(no_mangle)]
unsafe extern "C" fn entry_args(arena: *const Arena) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        // A fresh runtime list from the live run arena.
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        for argument in &state.args {
            let handle = text_cell(argument.as_bytes());
            // SAFETY: fresh live list handle.
            unsafe { push_cell(arena, list, abi::TAG_TEXT as i32, handle) };
        }
        list
    })
}

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_ad_companion_test.rs"]
mod ad_companion_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_fill_jit_test.rs"]
mod fill_jit_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_fill_test.rs"]
mod fill_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_route_test.rs"]
mod route_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_edge_test.rs"]
mod edge_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_edge_jit_test.rs"]
mod clif_device_edge_jit_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_tensor_rows_test.rs"]
mod tensor_rows_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_narrow_test.rs"]
mod narrow_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_packed_test.rs"]
mod packed_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_matmul_test.rs"]
mod matmul_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_log_test.rs"]
mod log_test;

#[cfg(all(feature = "interpreter", test, feature = "test-device"))]
#[path = "clif_device_test.rs"]
mod tests;

unsafe extern "C" fn tensor_concat(
    arena: *const Arena,
    axis: i64,
    peers_ptr: *const i64,
    peer_count: i64,
) -> i64 {
    // SAFETY: generated code passes its live root arena and a valid stack array of peer handles.
    let arena = unsafe { &*arena };
    let Ok(axis) = usize::try_from(axis) else {
        trap(arena, "tensor concat axis must be non-negative");
    };
    let Ok(count) = usize::try_from(peer_count) else {
        trap(arena, "tensor concat peer count must be non-negative");
    };
    let handles = if count == 0 {
        &[]
    } else {
        // SAFETY: `peers_ptr` points to `count` i64 handles in the caller's stack slot.
        unsafe { std::slice::from_raw_parts(peers_ptr, count) }
    };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, handles);
        let peer_rcs: Vec<_> = handles
            .iter()
            .map(|&h| lookup_tensor(arena, state, h))
            .collect();
        let peer_borrows: Vec<_> = peer_rcs.iter().map(|rc| rc.borrow()).collect();
        let peer_refs: Vec<_> = peer_borrows.iter().map(|b| &**b).collect();
        let result = radix_mir_values::tensor_concat::concat_axis(&peer_refs, axis)
            .unwrap_or_else(|err| trap(arena, &err.message()));
        tensor_handle(state, &Rc::new(RefCell::new(result)))
    })
}

unsafe extern "C" fn tensor_slice_axis(
    arena: *const Arena,
    axis: i64,
    index: i64,
    source_handle: i64,
    witnesses_ptr: *const i64,
    witness_count: i64,
) -> i64 {
    // SAFETY: generated code passes its live root arena and a valid stack array of witness handles.
    let arena = unsafe { &*arena };
    let Ok(axis) = usize::try_from(axis) else {
        trap(arena, "tensor slice axis must be non-negative");
    };
    let Ok(index) = usize::try_from(index) else {
        trap(arena, "tensor slice index must be non-negative");
    };
    let Ok(count) = usize::try_from(witness_count) else {
        trap(arena, "tensor slice witness count must be non-negative");
    };
    let witness_handles = if count == 0 {
        &[]
    } else {
        // SAFETY: `witnesses_ptr` points to `count` i64 handles in the caller's stack slot.
        unsafe { std::slice::from_raw_parts(witnesses_ptr, count) }
    };
    with_bridge(arena, |state| {
        let mut all_handles = Vec::with_capacity(1 + witness_handles.len());
        all_handles.push(source_handle);
        all_handles.extend_from_slice(witness_handles);
        collect_if_due(arena, state, &all_handles);
        let source_rc = lookup_tensor(arena, state, source_handle);
        let source_borrow = source_rc.borrow();
        let witness_rcs: Vec<_> = witness_handles
            .iter()
            .map(|&h| lookup_tensor(arena, state, h))
            .collect();
        let witness_borrows: Vec<_> = witness_rcs.iter().map(|rc| rc.borrow()).collect();
        let witness_refs: Vec<_> = witness_borrows.iter().map(|b| &**b).collect();
        let result =
            radix_mir_values::tensor_concat::slice_axis(&source_borrow, &witness_refs, axis, index)
                .unwrap_or_else(|err| trap(arena, &err.message()));
        tensor_handle(state, &Rc::new(RefCell::new(result)))
    })
}

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_e0478_test.rs"]
mod e0478_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_gemv_jit_test.rs"]
mod gemv_jit_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_softmax_jit_test.rs"]
mod softmax_jit_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_stats_test.rs"]
mod stats_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_packed_residency_test.rs"]
mod packed_residency_test;

#[cfg(all(test, feature = "test-device"))]
#[path = "clif_device_prepass_test.rs"]
mod prepass_test;
