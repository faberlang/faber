//! Device-session bridge for `faber-device-runtime` (`run` and `test --device cpu`).
//!
//! Layers kernel dispatch, handled `do device` blocks, device stats reporting, and
//! `CaseDeviceSession::Cpu` on top of `crate::package::host_bridge`'s host-tensor ABI.
#![allow(dead_code)]

use std::cell::RefCell;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

use crate::faber_rt_clif::{Arena, List};
use crate::package::host_bridge::{
    self, BridgeHooks, ValueSpecs as DispatchValueSpecs, build_dispatch_value_specs,
    clif_jit_host_tensor_emission_refusal, clif_jit_tensor_method_diagnostic,
    clif_refusal_diagnostic, constant_status_refusal, has_host_tensors, has_host_tensors_in,
    has_no_entry, has_reachable_kernels, host_tensor_bridge_symbols,
    install_host_tensors_with_record_specs,
};
use crate::package::{
    FailureRendering, run_device_image, run_device_image_with_capability_provider,
};
use faber_device_runtime::device::SessionKernelDispatcher;
use faber_device_runtime::receipt::{DeviceGpuTiming, DeviceRunReceipt};
use radix::module::Diagnostic;
use radix::module::lexer::Span;
use radix::program::mir::DeviceSelection;
use radix_mir::MirFunctionId;
use radix_mir_clif::abi;
use radix_mir_clif::abi::device as device_abi;
use radix_mir_values::kernel_dispatch::KernelDispatcher;

use crate::device_cli::mir_session::{AdmittedDeviceSession, CpuDeviceShape};

const CLIF_JIT_REFERENCE_KERNEL_DEVICE_UNAVAILABLE: &str =
    "clif_jit_reference_kernel_device_unavailable";

#[path = "clif_device_blocks.rs"]
mod blocks;

/// Build the structured refusal for `--device interpreter` when an explicit CLIF-JIT kernel route
/// has no device session. The issue and selection arguments identify this route independently of
/// the message text; the usage class retains its existing exit status.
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
pub fn run_if_kernel_package(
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
            if diagnostic_mode == radix::services::DiagnosticMode::Normal
                && diagnostics
                    .iter()
                    .all(|d| d.issue() == Some("cli_argument_error"))
                && !diagnostics.is_empty()
            {
                for diagnostic in &diagnostics {
                    eprintln!("{}", diagnostic.message);
                }
            } else {
                crate::postprocess::print_diagnostics(&diagnostics, diagnostic_mode, pack.as_ref());
                eprintln!("compilation failed");
            }
            crate::exit_status::exit_for_compile_failure(&diagnostics);
        }
        DeviceJitOutcome::Ran(never) => match never {},
    }
}

/// What the default engine learned from one attempt at a kernel program.
pub enum DefaultKernelRoute {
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
pub fn run_default_kernel_package(
    config: &radix::module::driver::Config,
    input: &Path,
    program_args: &[String],
    selection: DeviceSelection,
    shape: CpuDeviceShape,
    debug_note: bool,
    banner: crate::package::EngineBanner,
    pre_exec_cleanup: Option<crate::package::PreExecCleanup>,
    rendering: &FailureRendering,
    package_prep: bool,
    stats_reporter: Option<JitStatsReporter>,
    cluster: Option<&faber_cluster_runtime::ClusterTopology>,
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

pub type JitStatsReporter =
    Rc<dyn Fn(DeviceRunReceipt, Option<radix_mir_values::RunnerStats>, i32)>;

/// Preparation and image-build clocks retained by the JIT bridge until device completion.
#[derive(Debug, Clone, Default)]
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
    kir_prepare: Option<faber_device_runtime::receipt::KirSessionPrepareReceipt>,
    module_compile_ns: u64,
    step_counts: std::collections::BTreeMap<u32, (String, u64)>,
}

/// Initialize every recognized function, including functions not entered during this run.
fn initial_step_counts(
    ids: &[MirFunctionId],
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
) -> std::collections::BTreeMap<u32, (String, u64)> {
    ids.iter()
        .map(|id| {
            let name = validated
                .program()
                .functions
                .iter()
                .find(|f| f.id == *id)
                .and_then(|f| f.name)
                .map_or_else(
                    || format!("f{}", id.0),
                    |name| interner.resolve(name).to_owned(),
                );
            (id.0, (name, 0))
        })
        .collect()
}

/// Which command route drives the bridge, and so when it reports and what a refusal means.
#[derive(Clone)]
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
        banner: crate::package::EngineBanner,
        /// Optional staged temporary backing released before executing the JIT image.
        pre_exec_cleanup: Option<crate::package::PreExecCleanup>,
        /// How a device failure the running program raises is rendered.
        rendering: &'a FailureRendering,
        /// Optional device report emitted after the JIT host completes its final flush.
        stats_reporter: Option<JitStatsReporter>,
        /// Optional validated GPU cluster topology replacing local device discovery.
        cluster: Option<&'a faber_cluster_runtime::ClusterTopology>,
    },
}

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
                matches!(banner, crate::package::EngineBanner::Show)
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
enum BoundFailure {
    /// Admission or image construction; the interpreted route reports it the same.
    Failed(Vec<Diagnostic>),
    /// A JIT refusal of the host half; nothing has run.
    Refused(Vec<Diagnostic>),
}

/// The JIT emission of the host half over the bridge: production uses
/// [`radix_mir_clif::emit_jit_with_device`]; a test substitutes a refusal so the route's handling
/// of a declined host half does not depend on which programs the JIT happens to decline.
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
        &crate::device_cli::mir_session::device_mir_seams(),
        |lowered, validated, exit_code, _host, preparation_timing| {
            let prepare_ns = wall_nanoseconds(prepare_started);
            if let Route::Explicit { route_timing, .. } = &route {
                route_timing.set(Some(preparation_timing));
            }
            if matches!(&route, Route::Explicit { stats: true, .. })
                && ((crate::device_cli::mir_session::lowered_declares_kernels(lowered)
                    && has_reachable_kernels(validated, lowered))
                    || has_host_tensors(validated))
            {
                return Ok(DeviceJitOutcome::Refused(vec![
                    crate::engine_route::host_interpreter_diagnostic(
                        &crate::engine_route::HostFallback::Stats,
                    ),
                ]));
            }
            if !crate::device_cli::mir_session::lowered_declares_kernels(lowered)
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
            if crate::device_cli::mir_session::lowered_declares_kernels(lowered)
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
                } => faber_cluster_runtime::open_cluster_topology_session(
                    &input_path,
                    (*topology).clone(),
                ),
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
fn open_selected_device_session(
    input: &Path,
    selection: DeviceSelection,
    shape: CpuDeviceShape,
) -> Result<AdmittedDeviceSession, Vec<Diagnostic>> {
    use crate::device_cli::mir_session::{MetalSpan, open_device_session};
    match selection {
        DeviceSelection::Cpu => {
            let cpu = CpuDeviceShape {
                workers: shape
                    .workers
                    .or_else(crate::device_cli::mir_session::default_cpu_workers),
                ..shape
            };
            let mut registry = crate::device_cli::mir_session::cpu_device_registry(cpu.workers);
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
            let mut registry = crate::device_cli::mir_session::system_device_registry_spanning(
                metal_span,
                cuda_partitions,
            );
            open_selected_device_session_from_registry(input, selection, shape, &mut registry)
        }
        DeviceSelection::Auto => {
            let mut registry = crate::device_cli::mir_session::system_device_registry();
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
fn open_selected_device_session_from_registry(
    input: &Path,
    selection: DeviceSelection,
    shape: CpuDeviceShape,
    registry: &mut faber_device_runtime::session::DeviceRegistry,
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
    crate::device_cli::mir_session::open_device_session(input, selection, registry, shape)
}

/// Bind the preparation clock to the exact validated host and argument vector it measured.
struct PreparedJitHost<'a, 'mir> {
    validated: &'a radix_mir::ValidatedMir<'mir>,
    exit_code: Option<i32>,
    args: &'a [String],
    prepare_ns: u64,
}

/// The prepared half of [`run_clif_jit_on_device`]: build the dispatcher, emit
/// the JIT image against the bridge, install the bridge, and hand over.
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
                faber_device_runtime::device::DeviceImageBackend::Cpu => "cpu",
                faber_device_runtime::device::DeviceImageBackend::Metal
                | faber_device_runtime::device::DeviceImageBackend::MetalSpanned => "metal",
                faber_device_runtime::device::DeviceImageBackend::Cuda
                | faber_device_runtime::device::DeviceImageBackend::CudaSpanned => "cuda",
                faber_device_runtime::device::DeviceImageBackend::Amd => "amd",
            };
            let workers = if kernel_engine == "cpu" {
                shape
                    .workers
                    .or_else(crate::device_cli::mir_session::default_cpu_workers)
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
    let dispatcher =
        crate::device_cli::mir_session::session_dispatcher(input, admitted, lowered, validated)
            .map_err(|diagnostics| {
                BoundFailure::Failed(clif_jit_refusal_diagnostics(input, validated, diagnostics))
            })?;
    let capability_provider = dispatcher.capability_provider.clone();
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
        kir_prepare: dispatcher.kir_prepare,
        module_compile_ns: dispatcher.module_compile_ns,
        step_counts: initial_step_counts(&dispatcher.step_ids, validated, interner),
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
    let mut symbols = crate::package::clif_std::runtime_symbols();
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
        counted_functions: dispatcher.step_ids.iter().copied().collect(),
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
        if *banner == crate::package::EngineBanner::Show {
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
    DEVICE_BRIDGE.with(|bridge| {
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
    Ok(run_device_image_with_capability_provider(
        &image,
        args,
        capability_provider,
    ))
}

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
    let mut symbols = crate::package::clif_std::runtime_symbols();
    symbols.extend(host_tensor_bridge_symbols());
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
            banner: crate::package::EngineBanner::Show,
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
    let program = match radix_mir_clif::emit_jit(
        validated,
        interner,
        &crate::package::clif_std::runtime_symbols(),
    ) {
        Ok(program) => program,
        Err(error) => {
            return DeviceJitOutcome::HostDeclined(vec![clif_refusal_diagnostic(input, &error)]);
        }
    };
    let image = radix::module::ClifJitOutput { program };
    if matches!(
        &route,
        Route::Default {
            banner: crate::package::EngineBanner::Show,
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
    /// An explicitly admitted Metal device session per case, opened only inside the
    /// forked per-case child through `registry_factory`. The factory is invoked lazily
    /// by [`open_case_metal_session`] in the child, never in the forking parent, and a
    /// registry with no Metal runtime is an explicit refusal with no CPU fallback.
    Metal {
        /// Package path, used as diagnostic context for admission and image construction.
        input: &'a Path,
        /// The linked package lowering the session's device image is built from.
        lowered: &'a radix::module::mir::LoweredMirUnit<'mir>,
        /// Builds a fresh device registry for this case's Metal session.
        registry_factory: CaseMetalRegistryFactory,
        /// Enforce deterministic kernel lowering (`--deterministic` or manifest default).
        deterministic_kernels: bool,
        /// Disable native routine providers.
        providers_none: bool,
    },
}

/// Builds the device registry an explicit Metal case session is admitted from.
pub type CaseMetalRegistryFactory = fn() -> faber_device_runtime::session::DeviceRegistry;

/// Pre-compiled CPU device image plus its shared multi-entry host JIT bundle.
struct PreparedCpuBundle {
    image: faber_device_runtime::prepared_cpu::PreparedCpuDeviceImage,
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
pub struct UnitJitPlan {
    plain_host: Option<radix_mir_clif::JitBundle>,
    host_tensors: Option<radix_mir_clif::JitBundle>,
    cpu_session: Option<PreparedCpuBundle>,
}

/// The shared bundle a `faber test` case belongs to, decided by the pre-fork routing pre-pass.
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
type ClassifyCaseRoute = fn(
    &radix_mir::ValidatedMir<'_>,
    &radix::module::lexer::Interner,
    bool,
    MirFunctionId,
) -> Option<CaseRouteBucket>;

/// Classify one case's reachable body into its shared bundle; `None` declines it.
fn classify_case_route(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    session_declares_kernels: bool,
    function: MirFunctionId,
) -> Option<CaseRouteBucket> {
    let program = validated.program();
    let reachable = radix_mir_clif::capability::device_reachable_from_entries(program, &[function]);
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
    } else if has_kernels && session_declares_kernels {
        // The device-session bucket: shared pre-fork bundling exists only for the CPU
        // session, so a Metal case classified here declines the shared bundle and
        // falls back to the per-child executor that opens Metal inside the child.
        CaseRouteBucket::Cpu
    } else {
        CaseRouteBucket::Tensors
    })
}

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
        // Only metadata is read here: neither a CPU nor a Metal session is opened in
        // the forking parent, and no GPU route enters the shared plan.
        let session_declares_kernels = match session {
            CaseDeviceSession::Cpu { lowered, .. } | CaseDeviceSession::Metal { lowered, .. } => {
                crate::device_cli::mir_session::lowered_declares_kernels(lowered)
            }
            CaseDeviceSession::Absent => false,
        };
        let mut plain_cases: Vec<(MirFunctionId, usize)> = Vec::new();
        let mut tensor_cases: Vec<(MirFunctionId, usize)> = Vec::new();
        let mut cpu_cases: Vec<(MirFunctionId, usize)> = Vec::new();

        for &(function, attempts) in cases_with_attempts {
            // WHY: the classification runs on the single-threaded parent before fork; when the
            // forked child ran the same analysis a panic was a per-case refusal, so a panic here
            // must exclude the case (per-child fallback) instead of aborting the whole run.
            let bucket = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                classify(validated, interner, session_declares_kernels, function)
            }))
            .ok()
            .flatten();
            match bucket {
                Some(CaseRouteBucket::Plain) => plain_cases.push((function, attempts)),
                Some(CaseRouteBucket::Tensors) => tensor_cases.push((function, attempts)),
                // A Metal kernel case declines the shared bundle: it is opened only
                // inside the per-case child, so the parent never initialises Metal.
                Some(CaseRouteBucket::Cpu) if matches!(session, CaseDeviceSession::Cpu { .. }) => {
                    cpu_cases.push((function, attempts));
                }
                Some(CaseRouteBucket::Cpu) | None => {}
            }
        }

        let base_symbols = crate::package::clif_std::runtime_symbols();
        if total_attempts(&plain_cases) >= 2 {
            plan.plain_host =
                try_emit_shared_bundle(validated, interner, &base_symbols, None, &plain_cases);
        }

        if total_attempts(&tensor_cases) >= 2 {
            let mut symbols = base_symbols.clone();
            symbols.extend(host_tensor_bridge_symbols());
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
                faber_device_runtime::prepared_cpu::prepare_cpu_device_image(
                    input,
                    *lowered,
                    validated,
                    *workers,
                    *deterministic_kernels,
                    *providers_none,
                    &cpu_cases.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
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
                crate::package::run_precompiled_or_refuse(entry, || Ok(()));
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
                crate::package::run_precompiled_or_refuse(entry, || {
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
                crate::package::run_precompiled_with_capability_provider_or_refuse(entry, || {
                    let admitted = open_case_cpu_session(
                        input,
                        *workers,
                        *partitions,
                        *deterministic_kernels,
                        *providers_none,
                    )?;
                    let capability_provider = admitted.capability_provider.clone();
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
                    Ok(capability_provider)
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

fn total_attempts(cases: &[(MirFunctionId, usize)]) -> usize {
    cases.iter().map(|(_, count)| *count).sum()
}

/// Attempt to compile `cases` into one shared `JitBundle`. If the whole batch fails due to a
/// capability gap in a subset of cases, filter to individually capable cases and retry once so
/// valid siblings still share one compiled image while refused cases fall back individually.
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
/// through the supplied CPU or Metal session when one is supplied, and are refused by name
/// when it is not.
pub fn run_test_case(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    function: MirFunctionId,
    session: &CaseDeviceSession<'_, '_>,
) -> Infallible {
    crate::package::run_image_with_capability_provider_or_refuse(|| {
        emit_test_case(validated, interner, function, session)
    })
}

/// Choose the route for one case's reachable body and emit its image; see [`run_test_case`].
fn emit_test_case(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    function: MirFunctionId,
    session: &CaseDeviceSession<'_, '_>,
) -> Result<
    (
        radix_mir_clif::JitProgram,
        Option<faber_leaf_core::machine_capability::CapabilityProvider>,
    ),
    String,
> {
    let program = validated.program();
    let reachable = radix_mir_clif::capability::device_reachable_from_entries(program, &[function]);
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
    let mut symbols = crate::package::clif_std::runtime_symbols();
    let refusal = |error: radix_mir_clif::ClifError| error.message;
    if !has_kernels && !tensors {
        return radix_mir_clif::emit_jit_function(validated, interner, &symbols, None, function)
            .map(|program| (program, None))
            .map_err(refusal);
    }
    let rendering = FailureRendering {
        mode: radix::services::DiagnosticMode::Diagnostics,
        pack: None,
    };
    // A session is for authored kernels. Elementwise tensor operations also lower to compute
    // functions, but the bridge serves them on the host with no session, as `faber run` does.
    // This runs inside the per-case child, so a Metal session opened here never
    // initialises Metal in the forking parent.
    let session_kernels = match session {
        CaseDeviceSession::Cpu {
            input,
            lowered,
            workers,
            deterministic_kernels,
            providers_none,
            partitions,
        } if has_kernels && crate::device_cli::mir_session::lowered_declares_kernels(lowered) => {
            Some((
                input,
                lowered,
                open_case_cpu_session(
                    input,
                    *workers,
                    *partitions,
                    *deterministic_kernels,
                    *providers_none,
                )?,
            ))
        }
        CaseDeviceSession::Metal {
            input,
            lowered,
            registry_factory,
            deterministic_kernels,
            providers_none,
        } if has_kernels && crate::device_cli::mir_session::lowered_declares_kernels(lowered) => {
            Some((
                input,
                lowered,
                open_case_metal_session(
                    input,
                    *registry_factory,
                    *deterministic_kernels,
                    *providers_none,
                )?,
            ))
        }
        _ => None,
    };
    let Some((input, lowered, admitted)) = session_kernels else {
        // Host tensors over the bridge with no session; a kernel call stays a named refusal.
        symbols.extend(host_tensor_bridge_symbols());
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
        .map(|program| (program, None))
        .map_err(refusal);
    };
    symbols.extend(bridge_symbols());
    let diagnostics_text = |diagnostics: Vec<Diagnostic>| {
        diagnostics
            .iter()
            .map(|diagnostic| diagnostic.message.clone())
            .collect::<Vec<_>>()
            .join("; ")
    };
    let dispatcher = crate::device_cli::mir_session::session_dispatcher_for_entries(
        input,
        admitted,
        lowered,
        validated,
        Some(&[function]),
    )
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
        counted_functions: dispatcher.step_ids.iter().copied().collect(),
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
        JitBuildPhases {
            step_counts: initial_step_counts(&dispatcher.step_ids, validated, interner),
            ..JitBuildPhases::default()
        },
    );
    let capability_provider = dispatcher.capability_provider.clone();
    radix_mir_clif::emit_jit_function(validated, interner, &symbols, Some(&device_route), function)
        .map(|program| (program, capability_provider))
        .map_err(refusal)
}

/// Admit a fresh CPU device session for a `faber test` case with the requested worker count,
/// logical partition count, and determinism policy.
pub fn open_case_cpu_session(
    input: &Path,
    workers: Option<std::num::NonZeroU32>,
    partitions: std::num::NonZeroU32,
    deterministic_kernels: bool,
    providers_none: bool,
) -> Result<crate::device_cli::mir_session::AdmittedDeviceSession, String> {
    let diagnostics_text = |diagnostics: Vec<Diagnostic>| {
        diagnostics
            .iter()
            .map(|diagnostic| diagnostic.message.clone())
            .collect::<Vec<_>>()
            .join("; ")
    };
    let workers = workers.or_else(crate::device_cli::mir_session::default_cpu_workers);
    let shape = CpuDeviceShape {
        workers,
        partitions,
    };
    let mut registry = crate::device_cli::mir_session::cpu_device_registry(workers);
    let mut admitted = crate::device_cli::mir_session::open_device_session(
        input,
        DeviceSelection::Cpu,
        &mut registry,
        shape,
    )
    .map_err(diagnostics_text)?;
    admitted.deterministic_kernels = deterministic_kernels;
    admitted.providers_none = providers_none;
    Ok(admitted)
}

/// Admit a fresh Metal device session for one `faber test` case from a caller-supplied
/// registry factory, mirroring [`open_case_cpu_session`] and the ordinary selected
/// Metal opener. Called only inside the per-case child. A registry with no Metal
/// runtime is an explicit refusal: admission fails by name here and no CPU session
/// is opened as a fallback.
pub fn open_case_metal_session(
    input: &Path,
    registry_factory: CaseMetalRegistryFactory,
    deterministic_kernels: bool,
    providers_none: bool,
) -> Result<crate::device_cli::mir_session::AdmittedDeviceSession, String> {
    let diagnostics_text = |diagnostics: Vec<Diagnostic>| {
        diagnostics
            .iter()
            .map(|diagnostic| diagnostic.message.clone())
            .collect::<Vec<_>>()
            .join("; ")
    };
    let mut registry = registry_factory();
    let mut admitted = crate::device_cli::mir_session::open_device_session(
        input,
        DeviceSelection::Metal,
        &mut registry,
        CpuDeviceShape::default(),
    )
    .map_err(diagnostics_text)?;
    eprintln!("{}", admitted.receipt);
    admitted.deterministic_kernels = deterministic_kernels;
    admitted.providers_none = providers_none;
    Ok(admitted)
}

/// Render one Cranelift emission refusal with the driver's codegen envelope.

fn wall_nanoseconds(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Startup windows are measured before entry execution; the execution clock starts only once
/// the compiled host image and dispatcher are installed. Retained on device failure as well.
struct JitRunTiming {
    admit_ns: u64,
    prepare_ns: u64,
    image_build_ns: u64,
    module_compile_ns: u64,
    host_compile_ns: u64,
    execution_started: Instant,
}

/// Bridge state for one JIT run: the session dispatcher and the tensor registry.

/// Device-session half of the active JIT bridge, layered over `crate::package::host_bridge`.
struct BridgeState {
    dispatcher: Option<Rc<RefCell<SessionKernelDispatcher>>>,
    report: bool,
    stats_reporter: Option<JitStatsReporter>,
    timing: Option<JitRunTiming>,
    build_phases: JitBuildPhases,
    blocks: blocks::BlockStack,
    host_profile: Option<HostProfile>,
}

#[derive(Default)]
struct HostProfile {
    count: u32,
    start: Option<Instant>,
    previous_end: Option<Instant>,
    prepare_ns: u128,
    dispatch_ns: u128,
    encode_ns: u128,
    gap_ns: u128,
}

impl HostProfile {
    fn record(
        &mut self,
        start: Instant,
        prepare_start: Instant,
        prepared: Instant,
        dispatched: Instant,
        end: Instant,
    ) {
        let window_start = *self.start.get_or_insert(start);
        if let Some(previous_end) = self.previous_end {
            self.gap_ns += start.duration_since(previous_end).as_nanos();
        }
        self.prepare_ns += prepared.duration_since(prepare_start).as_nanos();
        self.dispatch_ns += dispatched.duration_since(prepared).as_nanos();
        self.encode_ns += end.duration_since(dispatched).as_nanos();
        self.previous_end = Some(end);
        self.count += 1;
        if self.count == 256 {
            eprintln!(
                "host_profile count={} prepare_ns={} dispatch_ns={} encode_ns={} span_ns={} gap_ns={}",
                self.count,
                self.prepare_ns,
                self.dispatch_ns,
                self.encode_ns,
                end.duration_since(window_start).as_nanos(),
                self.gap_ns
            );
            *self = Self::default();
        }
    }
}

thread_local! {
    static DEVICE_BRIDGE: RefCell<Option<BridgeState>> = const { RefCell::new(None) };
    static HOST_PROFILE_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct DeviceBridgeHooksImpl;

impl BridgeHooks for DeviceBridgeHooksImpl {
    fn on_fail(&mut self, arena: *const Arena, exit_status: i32) {
        // SAFETY: `fail_run` passes the live root arena pointer.
        let arena = unsafe { &*arena };
        DEVICE_BRIDGE.with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut()
                && let Some(mut state) = slot.take()
            {
                emit_and_drop_dispatcher(arena, &mut state, exit_status);
            }
        });
    }

    fn on_trap(&mut self, _arena: *const Arena) {
        DEVICE_BRIDGE.with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut()
                && let Some(mut state) = slot.take()
            {
                drop(state.dispatcher.take());
            }
        });
    }

    fn on_teardown(&mut self) {
        DEVICE_BRIDGE.with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut()
                && let Some(mut state) = slot.take()
            {
                drop(state.dispatcher.take());
            }
        });
    }
}

/// Snapshot the dispatcher receipt to the test receipt hook, when one is installed.
///
/// `device_finish` is not reached when a later assertion aborts the process
/// directly (`__faber_clif_v1_abort_text` exits), so dispatch paths snapshot
/// after each launch; a later snapshot simply overwrites the earlier one.
fn snapshot_receipt_hook(dispatcher: &Rc<RefCell<SessionKernelDispatcher>>) {
    if let Some(hook) = device_test_hooks::receipt_hook()
        && let Ok(receipt) = dispatcher.try_borrow().map(|d| d.receipt())
    {
        hook(&receipt);
    }
}

fn emit_and_drop_dispatcher(arena: &Arena, state: &mut BridgeState, exit: i32) {
    collect_step_counts(arena as *const Arena, &mut state.build_phases);
    if let Some(dispatcher) = state.dispatcher.as_ref() {
        snapshot_receipt_hook(dispatcher);
    }
    if let Some(reporter) = state.stats_reporter.clone()
        && let Some(dispatcher) = state.dispatcher.as_ref()
        && let Ok(receipt) = dispatcher.try_borrow().map(|d| d.receipt())
    {
        emit_jit_device_stats(
            &reporter,
            &receipt,
            state.timing.as_ref(),
            exit,
            &state.build_phases,
        );
    }
    drop(state.dispatcher.take());
}

#[allow(clippy::too_many_arguments)]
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
        dispatcher,
        args,
        report,
        input,
        rendering,
        specs,
        stats_reporter,
        None,
        build_phases,
    );
}

#[allow(clippy::too_many_arguments)]
fn install_bridge(
    dispatcher: Rc<RefCell<SessionKernelDispatcher>>,
    args: Vec<String>,
    report: bool,
    input: PathBuf,
    rendering: FailureRendering,
    specs: DispatchValueSpecs,
    stats_reporter: Option<JitStatsReporter>,
    timing: Option<JitRunTiming>,
) {
    install_bridge_with_build_phases(
        dispatcher,
        args,
        report,
        input,
        rendering,
        specs,
        stats_reporter,
        timing,
        JitBuildPhases::default(),
    );
}

#[allow(clippy::too_many_arguments)]
fn install_bridge_with_build_phases(
    dispatcher: Rc<RefCell<SessionKernelDispatcher>>,
    args: Vec<String>,
    report: bool,
    input: PathBuf,
    rendering: FailureRendering,
    specs: DispatchValueSpecs,
    stats_reporter: Option<JitStatsReporter>,
    timing: Option<JitRunTiming>,
    build_phases: JitBuildPhases,
) {
    let host_profile_enabled = faber_device_runtime::device::metal_schedule::fused_enabled()
        && std::env::var_os("FABER_TEST_HOST_PROFILE").is_some_and(|value| value == "1");
    HOST_PROFILE_ENABLED.with(|enabled| enabled.set(host_profile_enabled));
    DEVICE_BRIDGE.with(|cell| {
        *cell.borrow_mut() = Some(BridgeState {
            dispatcher: Some(dispatcher),
            report,
            stats_reporter,
            timing,
            build_phases,
            blocks: blocks::BlockStack::default(),
            host_profile: host_profile_enabled.then(HostProfile::default),
        });
    });
    host_bridge::install_with_hooks(
        args,
        report,
        input,
        rendering,
        specs,
        Box::new(DeviceBridgeHooksImpl),
    );
}

fn install_host_tensors(args: Vec<String>, input: PathBuf, rendering: FailureRendering) {
    host_bridge::install_device_host_bridge(
        args,
        false,
        input,
        rendering,
        DispatchValueSpecs::default(),
        None,
    );
}

/// Complete symbol table for Cranelift JIT execution over the device-session bridge.
pub fn bridge_symbols() -> Vec<(&'static str, *const u8)> {
    let device_syms: [(&'static str, *const u8); 11] = [
        (
            device_abi::DEVICE_CALL.name,
            device_call as *const () as *const u8,
        ),
        (
            device_abi::DEVICE_TRY_CALL.name,
            device_try_call as *const () as *const u8,
        ),
        (
            device_abi::DEVICE_FLUSH.name,
            device_flush as *const () as *const u8,
        ),
        (
            device_abi::DEVICE_FINISH.name,
            device_finish as *const () as *const u8,
        ),
        (
            device_abi::STEP_ENTRY.name,
            step_entry as *const () as *const u8,
        ),
        (
            device_abi::DEVICE_BLOCK_ENTER.name,
            blocks::device_block_enter as *const () as *const u8,
        ),
        (
            device_abi::DEVICE_BLOCK_DEPTH.name,
            blocks::device_block_depth as *const () as *const u8,
        ),
        (
            device_abi::DEVICE_BLOCK_OWNER.name,
            blocks::device_block_owner as *const () as *const u8,
        ),
        (
            device_abi::DEVICE_BLOCK_EXIT.name,
            blocks::device_block_exit as *const () as *const u8,
        ),
        (
            device_abi::DEVICE_BLOCK_DELIVER.name,
            blocks::device_block_deliver as *const () as *const u8,
        ),
        (
            device_abi::DEVICE_BLOCK_ERROR.name,
            blocks::device_block_error as *const () as *const u8,
        ),
    ];
    let mut symbols: Vec<(&'static str, *const u8)> = host_tensor_bridge_symbols()
        .into_iter()
        .filter(|(name, _)| !device_syms.iter().any(|(d, _)| d == name))
        .collect();
    symbols.extend(device_syms);
    symbols
}

/// Explicitly drop the active device session and host bridge before process exit.
pub fn teardown_device_bridge() {
    host_bridge::teardown_device_bridge();
    DEVICE_BRIDGE.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut()
            && let Some(mut state) = slot.take()
        {
            drop(state.dispatcher.take());
        }
    });
}

fn text_cell(bytes: &[u8]) -> i64 {
    host_bridge::encode_text_cell(bytes)
}

fn trap(arena: &Arena, message: &str) -> ! {
    DEVICE_BRIDGE.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut()
            && let Some(mut state) = slot.take()
        {
            drop(state.dispatcher.take());
        }
    });
    host_bridge::trap_bridge(arena, message)
}

fn fail_run(arena: &Arena, state: &mut BridgeState, error: &radix_mir_values::RunnerError) -> ! {
    emit_and_drop_dispatcher(arena, state, 70);
    host_bridge::clear_bridge_tensors(arena);
    host_bridge::fail_bridge_run(arena, error)
}

fn with_bridge<R>(arena: &Arena, body: impl FnOnce(&mut BridgeState) -> R) -> R {
    DEVICE_BRIDGE.with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            host_bridge::trap_bridge(arena, "device bridge re-entered");
        };
        let Some(state) = slot.as_mut() else {
            host_bridge::trap_bridge(arena, "device bridge is not installed");
        };
        body(state)
    })
}

/// Route one call through the kernel dispatcher and collect the result cells.
///
/// # Safety
///
/// `arguments` is a live runtime list handle for the call.
unsafe extern "C" fn device_call(
    arena: *const Arena,
    function: i64,
    mutable_mask: i64,
    arguments: *mut List,
) -> *mut List {
    let start = HOST_PROFILE_ENABLED.with(|enabled| enabled.get().then(Instant::now));
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let function = MirFunctionId(u32::try_from(function).unwrap_or(u32::MAX));
    with_bridge(arena, |state| {
        if state.build_phases.step_counts.contains_key(&function.0) {
            record_step(arena as *const Arena, function.0);
        }
        let prepare_start = start.map(|_| Instant::now());
        // SAFETY: caller holds `arguments` live for the call.
        let mut values =
            unsafe { host_bridge::prepare_dispatch_arguments(arena, function, arguments) };
        let prepared = start.map(|_| Instant::now());
        let owner = state.blocks.take_owner();
        let Some(dispatcher) = state.dispatcher.as_ref() else {
            host_bridge::trap_bridge(arena, "kernel dispatch without a device session");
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
        let dispatch_end = start.map(|_| Instant::now());
        let encoded = host_bridge::encode_dispatch_results(
            arena,
            function,
            mutable_mask,
            &values,
            result.as_ref(),
        );
        snapshot_receipt_hook(dispatcher);
        if let (
            Some(profile),
            Some(start),
            Some(prepare_start),
            Some(prepared),
            Some(dispatch_end),
        ) = (
            &mut state.host_profile,
            start,
            prepare_start,
            prepared,
            dispatch_end,
        ) {
            profile.record(start, prepare_start, prepared, dispatch_end, Instant::now());
        }
        encoded
    })
}

/// Route one failable call through the kernel dispatcher, completing the launch and taking a
/// recoverable kernel fault at the call.
///
/// # Safety
///
/// `arguments` is a live runtime list handle for the call.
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
        if state.build_phases.step_counts.contains_key(&function.0) {
            record_step(arena as *const Arena, function.0);
        }
        // SAFETY: caller holds `arguments` live for the call.
        let mut values =
            unsafe { host_bridge::prepare_dispatch_arguments(arena, function, arguments) };
        let owner = state.blocks.take_owner();
        let Some(dispatcher) = state.dispatcher.clone() else {
            host_bridge::trap_bridge(arena, "kernel dispatch without a device session");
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
        let results = host_bridge::encode_dispatch_results(
            arena,
            function,
            mutable_mask,
            &values,
            result.as_ref(),
        );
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
        snapshot_receipt_hook(&dispatcher);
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
        unsafe { host_bridge::push_result_cell(arena, results, status_tag, status_bits) };
        // SAFETY: fresh live list handle.
        unsafe { host_bridge::push_result_cell(arena, results, error_tag, error_bits) };
        results
    })
}

/// Make queued device work observable before host output.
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
        snapshot_receipt_hook(dispatcher);
    });
}

/// Finish the session at program end.
unsafe extern "C" fn device_finish(arena: *const Arena) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_step_counts(arena as *const Arena, &mut state.build_phases);
        host_bridge::report_bridge_tensor_stats(arena);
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
                host_bridge::clear_bridge_tensors(arena);
                drop(state.dispatcher.take());
                host_bridge::trap_bridge(arena, "kernel dispatcher is busy");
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
        if let Some(hook) = device_test_hooks::receipt_hook()
            && let Ok(receipt) = dispatcher
                .try_borrow()
                .map(|dispatcher| dispatcher.receipt())
        {
            hook(&receipt);
        }
        drop(dispatcher);
        host_bridge::clear_bridge_tensors(arena);
        drop(state.dispatcher.take());
        if let Some(fault) = state.blocks.take_carried().or(leftover) {
            host_bridge::trap_bridge(arena, &format!("unhandled kernel fault: {}", fault.text));
        }
    });
}

/// Build the JIT-host device artifact from the completed dispatcher snapshot. This reads only
/// host-side counters after the final flush, including GPU durations when statistics armed sampling.
fn emit_jit_device_stats(
    reporter: &JitStatsReporter,
    receipt: &faber_device_runtime::device::DispatcherReceipt,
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
    let kir_launches = crate::device_cli::mir_session::kir_launches(&receipt);
    let old_path = crate::device_cli::mir_session::old_path(&receipt);
    let kir_prepare = phases
        .kir_prepare
        .clone()
        .map(|prep| prep.with_launched_entries(&kir_launches, &old_path));
    let device_receipt = DeviceRunReceipt {
        step_counts: phases
            .step_counts
            .iter()
            .map(|(&id, (name, count))| (id, name.clone(), *count))
            .collect(),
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
            .map(
                |(entry, class)| faber_device_runtime::receipt::SpanAvoidable {
                    entry: entry.clone(),
                    kind: class.kind().as_str(),
                    avoidable: class.name(),
                    detail: Some(class.detail()),
                },
            )
            .collect(),
        kir_launches,
        kir_not_yet: crate::device_cli::mir_session::kir_not_yet(&receipt),
        kir_stage_launches: receipt.kir_stage_launches,
        old_path,
        stream: receipt.stream.clone(),
        kir_prepare,
    };
    reporter(device_receipt, None, exit);
}

/// Counts use the run arena as an identity: stepped generators execute on producer threads,
/// where the thread-local bridge is not installed. A run removes its row before reporting.
static STEP_COUNTS: std::sync::Mutex<
    Option<std::collections::BTreeMap<usize, std::collections::BTreeMap<u32, u64>>>,
> = std::sync::Mutex::new(None);

fn record_step(arena: *const Arena, id: u32) {
    let mut all = STEP_COUNTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let count = all
        .get_or_insert_with(Default::default)
        .entry(arena as usize)
        .or_default()
        .entry(id)
        .or_default();
    *count = count.saturating_add(1);
}

fn collect_step_counts(arena: *const Arena, phases: &mut JitBuildPhases) {
    let mut all = STEP_COUNTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(row) = all.as_mut().and_then(|all| all.remove(&(arena as usize))) {
        for (id, count) in row {
            if let Some((_, observed)) = phases.step_counts.get_mut(&id) {
                *observed = count;
            }
        }
    }
}

/// Record one designated host function entry for the current device run.
unsafe extern "C" fn step_entry(_arena: *const Arena, _function: i64) {
    if let Ok(id) = u32::try_from(_function) {
        record_step(_arena, id);
    }
}

/// The process argument vector as one fresh list of text cells.

#[doc(hidden)]
pub mod device_test_hooks {
    use super::{
        BoundFailure, CpuDeviceShape, DeviceJitOutcome, DeviceSelection, FailureRendering, Instant,
        Path, PreparedJitHost, Route, clif_jit_refusal_diagnostics,
        open_selected_device_session_from_registry, run_bound_clif_jit_on_device,
        run_clif_jit_on_device, run_default_kernel_package, wall_nanoseconds,
    };
    use radix::module::diagnostics::Diagnostic;
    use radix::module::driver::Config;
    use std::cell::Cell;
    use std::convert::Infallible;

    pub use super::DefaultKernelRoute;

    /// Lane-only probe for repeated runs through the regular JIT device bridge.
    pub fn install_resident_probe(
        session: &crate::device_cli::mir_session::SessionDispatcher,
        path: &Path,
        specs: super::DispatchValueSpecs,
    ) {
        super::install(
            session.dispatcher.clone(),
            Vec::new(),
            false,
            path.to_owned(),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
            None,
            specs,
            super::JitBuildPhases::default(),
        );
    }

    type ReceiptHook = fn(&faber_device_runtime::device::DispatcherReceipt);

    thread_local! {
        static TEST_RECEIPT_HOOK: Cell<Option<ReceiptHook>> = const { Cell::new(None) };
    }

    pub fn set_receipt_hook(hook: Option<ReceiptHook>) {
        TEST_RECEIPT_HOOK.with(|slot| slot.set(hook));
    }

    pub(super) fn receipt_hook() -> Option<ReceiptHook> {
        TEST_RECEIPT_HOOK.with(Cell::get)
    }

    /// Outcome of a test-only explicit CLIF-JIT device execution attempt.
    pub enum DeviceJitTestOutcome {
        /// Prepared unit declares no kernel and did not need package prep.
        KernelFree,
        /// Preparation, admission, image build, or JIT emission diagnostics.
        Diagnostics(Vec<Diagnostic>),
        /// The JIT image ran and terminated the process.
        Ran(Infallible),
    }

    impl From<DeviceJitOutcome> for DeviceJitTestOutcome {
        fn from(outcome: DeviceJitOutcome) -> Self {
            match outcome {
                DeviceJitOutcome::KernelFree => Self::KernelFree,
                DeviceJitOutcome::PrepareFailed(diagnostics)
                | DeviceJitOutcome::Failed(diagnostics)
                | DeviceJitOutcome::HostDeclined(diagnostics)
                | DeviceJitOutcome::Refused(diagnostics) => Self::Diagnostics(diagnostics),
                DeviceJitOutcome::Ran(never) => Self::Ran(never),
            }
        }
    }

    /// Run an explicit CLIF-JIT device session for integration tests.
    pub fn run_clif_jit_on_device_explicit(
        config: &Config,
        input: &Path,
        args: &[String],
        selection: DeviceSelection,
        shape: CpuDeviceShape,
    ) -> DeviceJitTestOutcome {
        let route_timing = Cell::new(None);
        let rendering = FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        };
        run_clif_jit_on_device(
            config,
            input,
            args,
            selection,
            shape,
            Route::Explicit {
                rendering: &rendering,
                stats: false,
                route_timing: &route_timing,
            },
            true,
        )
        .into()
    }

    /// Run an explicit CLIF-JIT device session against a caller-supplied registry.
    pub fn run_clif_jit_with_registry_explicit(
        config: &Config,
        input: &Path,
        args: &[String],
        selection: DeviceSelection,
        shape: CpuDeviceShape,
        mut registry: faber_device_runtime::session::DeviceRegistry,
    ) -> DeviceJitTestOutcome {
        let input_path = crate::package::absolutize_path(input);
        let prepare_started = Instant::now();
        let mut host = radix_mir_values::StdioHost::with_argumenta(args.to_vec());
        let route_timing = Cell::new(None);
        let rendering = FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        };
        let route = Route::Explicit {
            rendering: &rendering,
            stats: false,
            route_timing: &route_timing,
        };
        let outcome = radix::program::mir::with_interpreted_bound_package_mir_with_timing(
            config,
            &input_path,
            &mut host,
            &crate::device_cli::mir_session::device_mir_seams(),
            |lowered, validated, exit_code, _host, preparation_timing| {
                let prepare_ns = wall_nanoseconds(prepare_started);
                let mut admitted = match open_selected_device_session_from_registry(
                    &input_path,
                    selection,
                    shape,
                    &mut registry,
                ) {
                    Ok(admitted) => admitted,
                    Err(diagnostics) => {
                        return Ok(DeviceJitOutcome::Failed(clif_jit_refusal_diagnostics(
                            input,
                            validated,
                            diagnostics,
                        )));
                    }
                };
                eprintln!("{}", admitted.receipt);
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
                        args,
                        prepare_ns,
                    },
                    shape,
                    &route,
                    radix_mir_clif::emit_jit_with_device,
                    preparation_timing,
                ) {
                    Ok(never) => Ok(DeviceJitOutcome::Ran(never)),
                    Err(BoundFailure::Failed(diagnostics)) => {
                        Ok(DeviceJitOutcome::Failed(diagnostics))
                    }
                    Err(BoundFailure::Refused(diagnostics)) => {
                        Ok(DeviceJitOutcome::Refused(diagnostics))
                    }
                }
            },
        );
        match outcome {
            Ok(outcome) => outcome.into(),
            Err(diagnostics) => DeviceJitTestOutcome::Diagnostics(diagnostics),
        }
    }

    /// Run one named test case from a standalone file through the one-case executor
    /// over an explicitly admitted Metal session from `registry_factory`.
    ///
    /// This is the internal seam for a single already-lowered test function: the
    /// file is analyzed with no package manifest, the named case's linked lowering
    /// is built, and [`super::run_test_case`] executes it in this process (the
    /// per-case child). Metal is opened only inside that execution, never before
    /// it, and a registry with no Metal runtime refuses the case by name there
    /// rather than falling back to CPU. Analysis, linkage, or a missing case
    /// return diagnostics instead of running anything.
    pub fn run_single_test_case_on_metal_explicit(
        config: &Config,
        input: &Path,
        case_name: &str,
        registry_factory: super::CaseMetalRegistryFactory,
    ) -> DeviceJitTestOutcome {
        let input_path = crate::package::absolutize_path(input);
        let package = match crate::package::analyze_no_package_for_tests(config, &input_path) {
            Ok(package) => package,
            Err(diagnostics) => return DeviceJitTestOutcome::Diagnostics(diagnostics),
        };
        let mut selected = None;
        for unit in package.nodes.values() {
            if selected.is_some() {
                break;
            }
            let cases = proba::inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
            if let Some(case) = cases.into_iter().find(|case| case.name == case_name) {
                selected = Some((unit.path.clone(), case.def_id));
            }
        }
        let Some((unit_path, def_id)) = selected else {
            return DeviceJitTestOutcome::Diagnostics(vec![radix::program::mir::mir_diag(
                &input_path,
                format!(
                    "test case `{case_name}` was not found in {}",
                    input.display()
                ),
            )]);
        };
        // Link only the case unit's local closure, as the package test route does:
        // the scoped package's entry/remap anchor is the case unit itself.
        let Some((root_id, _)) = package.node_by_path(&unit_path) else {
            return DeviceJitTestOutcome::Diagnostics(vec![radix::program::mir::mir_diag(
                &input_path,
                format!("test case `{case_name}` unit was not found in the analyzed file"),
            )]);
        };
        let root_id = root_id.clone();
        let package = package.scoped_to_closure(&root_id);
        let functions = vec![(unit_path.clone(), def_id)];
        let scope = radix::program::mir::TestPackageScope::for_program(&package, functions);
        let outcome = crate::device_cli::cpu_proba::with_linked_test_package_lowered_mir(
            package,
            &scope,
            config,
            |lowered, function_ids| {
                let missing = |message: String| {
                    Err(vec![radix::program::mir::mir_diag(&input_path, message)])
                };
                let Some(function) = function_ids.get(&(unit_path.clone(), def_id)).copied() else {
                    return missing(format!(
                        "test case `{case_name}` has no lowered MIR function"
                    ));
                };
                let Some(interner) = lowered.validated.validation().interner.as_interner() else {
                    return missing(
                        "single test case lowering produced no interner context".to_owned(),
                    );
                };
                let session = super::CaseDeviceSession::Metal {
                    input: &input_path,
                    lowered,
                    registry_factory,
                    deterministic_kernels: config.deterministic_kernels,
                    providers_none: config.providers_none,
                };
                Ok(super::run_test_case(
                    &lowered.validated,
                    interner,
                    function,
                    &session,
                ))
            },
        );
        match outcome {
            Ok(Ok(never)) => DeviceJitTestOutcome::Ran(never),
            Ok(Err(diagnostics)) | Err(diagnostics) => {
                DeviceJitTestOutcome::Diagnostics(diagnostics)
            }
        }
    }

    /// Run the default kernel package route for integration tests.
    #[allow(clippy::too_many_arguments)]
    pub fn run_default_kernel_package_simple(
        config: &Config,
        input: &Path,
        program_args: &[String],
        selection: DeviceSelection,
        shape: CpuDeviceShape,
        debug_note: bool,
        banner: crate::package::EngineBanner,
        rendering: &FailureRendering,
        package_prep: bool,
    ) -> DefaultKernelRoute {
        run_default_kernel_package(
            config,
            input,
            program_args,
            selection,
            shape,
            debug_note,
            banner,
            None,
            rendering,
            package_prep,
            None,
            None,
        )
    }
}

#[cfg(test)]
#[path = "clif_device_bytes_tensor_test.rs"]
mod bytes_tensor_test;

#[cfg(test)]
#[path = "clif_device_e0478_test.rs"]
mod e0478_test;

#[cfg(test)]
#[path = "clif_device_empty_rope_jit_test.rs"]
mod empty_rope_jit_test;

#[cfg(test)]
#[path = "clif_device_prepass_test.rs"]
mod prepass_test;

#[cfg(test)]
#[path = "clif_device_route_test.rs"]
mod route_test;

#[cfg(test)]
#[path = "clif_device_softmax_jit_test.rs"]
mod softmax_jit_test;

#[cfg(test)]
#[path = "clif_device_stats_test.rs"]
mod stats_test;

#[cfg(test)]
#[path = "clif_device_gemv_jit_test.rs"]
mod gemv_jit_test;

#[cfg(test)]
#[path = "clif_reduction_timing_test.rs"]
mod reduction_timing_tests;
