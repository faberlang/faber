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
    ERR_ACCIPE_INVALID_INDEX, ERR_CREA_INVALID_SHAPE, ERR_ELEMENT_COUNT_OVERFLOW,
    ERR_INDEX_OUT_OF_BOUNDS, ERR_PONDE_INVALID_INDEX, ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH,
    ERR_TENSOR_EDGE_NOT_SHIFTED, ERR_TENSOR_EDGE_POLICY_INVALID, ERR_TENSOR_EDGE_RANK_MISMATCH,
    tensor_flat_offset, tensor_shape_element_count,
};

mod blocks;

#[cfg(test)]
mod store_trap_test;

use super::clif_jit::{FailureRendering, run_device_image};
use super::clif_registry::{RootStack, Tensor, TensorRegistry};
use super::device::SessionKernelDispatcher;
use super::mir::{AdmittedDeviceSession, CpuDeviceShape, DeviceGpuTiming, DeviceRunReceipt};

#[path = "clif_tensor_rows.rs"]
mod tensor_rows;

const CLIF_JIT_REFERENCE_KERNEL_DEVICE_UNAVAILABLE: &str =
    "clif_jit_reference_kernel_device_unavailable";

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
/// `analysis` is the run command's interpreter-shaped config result (with the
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
        },
        package_prep,
    );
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
pub(super) enum DefaultKernelRoute {
    /// The route did not claim the input: the prepared unit declares no kernel, or it could not
    /// be prepared in the interpreter's shape. The generic JIT compile follows and reports any
    /// source failure itself; nothing has executed.
    NotClaimed,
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
pub(super) fn run_default_kernel_package(
    config: &radix::module::driver::Config,
    input: &Path,
    program_args: &[String],
    selection: DeviceSelection,
    shape: CpuDeviceShape,
    debug_note: bool,
    rendering: &FailureRendering,
    package_prep: bool,
    stats_reporter: Option<JitStatsReporter>,
) -> DefaultKernelRoute {
    match run_clif_jit_on_device(
        config,
        input,
        program_args,
        selection,
        shape,
        Route::Default {
            debug_note,
            rendering,
            stats_reporter,
        },
        package_prep,
    ) {
        // A package-prepared program that failed to prepare (a bad operand, say) must not fall
        // through to the generic compile, which binds no options: the interpreter reports it.
        DeviceJitOutcome::PrepareFailed(diagnostics) if package_prep => {
            DefaultKernelRoute::Deferred(diagnostics)
        }
        DeviceJitOutcome::KernelFree | DeviceJitOutcome::PrepareFailed(_) => {
            DefaultKernelRoute::NotClaimed
        }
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

type JitStatsReporter = Rc<dyn Fn(DeviceRunReceipt, Option<radix_mir_values::RunnerStats>, i32)>;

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
    module_compile_ns: u64,
}

/// Which command route drives the bridge, and so when it reports and what a refusal means.
#[derive(Clone)]
enum Route<'a> {
    /// `--target clif-jit`: admission prints its receipt at once and every failure is final.
    Explicit {
        /// How a device failure the running program raises is rendered.
        rendering: &'a FailureRendering,
    },
    /// The default engine: admission is silent, the receipt prints just before the program runs,
    /// and a refusal of the host half is an `ENGINE001` refusal.
    Default {
        /// The run `--debug` switch: name the engine on stderr when the image is accepted.
        debug_note: bool,
        /// How a device failure the running program raises is rendered.
        rendering: &'a FailureRendering,
        /// Optional device report emitted after the JIT host completes its final flush.
        stats_reporter: Option<JitStatsReporter>,
    },
}

impl Route<'_> {
    /// How a device failure the running program raises is rendered.
    fn rendering(&self) -> &FailureRendering {
        match self {
            Self::Explicit { rendering } | Self::Default { rendering, .. } => rendering,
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
        &crate::package::mir::faber_mir_seams(),
        |lowered, validated, exit_code, _host, preparation_timing| {
            let prepare_ns = wall_nanoseconds(prepare_started);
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
            let admitted = open_selected_device_session(&input_path, selection, shape);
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
    let partitions = shape.partitions.get();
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
    let device_route = radix_mir_clif::capability::DeviceRoute {
        dispatch_targets: targets.clone(),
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
    if let Route::Default { debug_note, .. } = &route {
        eprintln!("engine: clif-jit");
        // The interpreted route prints this at admission; the default route holds it back until
        // the image is accepted, so a refused run prints no device receipt.
        eprintln!("{receipt}");
        if *debug_note {
            eprintln!("debug: engine: clif-jit (default, device bridge)");
        }
    }
    eprintln!("kernels: {kernel_engine}, {workers} workers, {partitions} partitions");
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
    let (record_layouts, record_cells) = record_tensor_specs(validated, interner);
    let specs = DispatchValueSpecs {
        genus: genus_cell_specs(validated, &targets),
        vectors: vector_param_specs(validated, &targets),
        record_layouts,
        record_cells,
    };
    install(
        Rc::clone(&dispatcher.dispatcher),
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
                image_build_ns: dispatcher.image_build_ns,
                module_compile_ns: dispatcher.module_compile_ns,
                host_compile_ns,
                execution_started: Instant::now(),
            });
        }
    });
    // `run_image` never returns; `Ok` gives the closure its `Infallible` shape.
    #[allow(unreachable_code)]
    Ok(run_device_image(&image, args))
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
    if !diagnostics
        .iter()
        .any(|diagnostic| diagnostic.issue() == Some("E_DEVICE_NONE_ADMITTED"))
    {
        return None;
    }
    clif_jit_tensor_method_diagnostic(input, validated, None)
}

/// Name a whole-tensor method when the host-only emitter reports its unsupported runtime call.
/// The capability pre-pass records the intrinsic in the refusal shape, so unrelated CLIF subset
/// failures retain their original diagnostic.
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
                                        radix_types::Primitive::Fractus,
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
                                radix_types::Primitive::Fractus,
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
                        radix_types::Type::Primitive(radix_types::Primitive::Numerus)
                            | radix_types::Type::SizedNumeric(radix_types::Primitive::Numerus, _)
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
fn has_host_tensors(validated: &radix_mir::ValidatedMir<'_>) -> bool {
    has_host_tensors_in(validated, None)
}

/// [`has_host_tensors`] restricted to the functions in `reachable`, or the whole program for
/// `None`: a test case needs the bridge only for tensors its own body can reach.
fn has_host_tensors_in(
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
                radix_types::Type::Tensor(..) | radix_types::Type::Sparsa(..)
            )
        });
        let tensor_local = function.locals.iter().any(|local| {
            matches!(
                types.get(local.ty.semantic_id()),
                radix_types::Type::Tensor(..) | radix_types::Type::Sparsa(..)
            )
        });
        let tensor_temp = function.temps.iter().any(|temp| {
            matches!(
                types.get(temp.ty.semantic_id()),
                radix_types::Type::Tensor(..) | radix_types::Type::Sparsa(..)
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
    if matches!(route, Route::Default { .. }) {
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
    if matches!(&route, Route::Default { .. }) {
        eprintln!("engine: clif-jit");
    }
    if let Route::Default {
        debug_note: true, ..
    } = &route
    {
        eprintln!("debug: engine: clif-jit (default)");
    }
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
    },
}

/// The forked child's work for one `faber test` case: build the JIT image that enters `function`
/// and run it, or end the process refusing by name. Never returns.
///
/// Only what `function` reaches decides the route. A body with no kernels and no host tensors
/// takes the plain host JIT. Host tensors run over the bridge with no session. Kernels dispatch
/// through the CPU session when one is supplied, and are refused by name when it is not.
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
        } if has_kernels && crate::package::mir::lowered_declares_kernels(lowered) => {
            Some((input, lowered, workers))
        }
        _ => None,
    };
    let Some((input, lowered, workers)) = session_kernels else {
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
    let workers = workers.or_else(crate::package::mir::default_cpu_workers);
    let shape = CpuDeviceShape {
        workers,
        partitions: std::num::NonZeroU32::MIN,
    };
    let mut registry = crate::package::mir::cpu_device_registry(workers);
    let admitted =
        crate::package::mir::open_device_session(input, DeviceSelection::Cpu, &mut registry, shape)
            .map_err(diagnostics_text)?;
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
    let device_route = radix_mir_clif::capability::DeviceRoute {
        dispatch_targets: targets.clone(),
        declined,
    };
    let (record_layouts, record_cells) = record_tensor_specs(validated, interner);
    let specs = DispatchValueSpecs {
        genus: genus_cell_specs(validated, &targets),
        vectors: vector_param_specs(validated, &targets),
        record_layouts,
        record_cells,
    };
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

/// Render one Cranelift emission refusal with the driver's codegen envelope.
fn clif_refusal_diagnostic(input: &Path, error: &radix_mir_clif::ClifError) -> Diagnostic {
    Diagnostic::codegen_error(&error.message)
        .with_arg("issue", error.category.clone())
        .with_arg("category", error.category.clone())
        .with_arg("shape", error.shape.clone())
        .with_arg("detail", error.detail.clone())
        .with_file(input.display().to_string())
}

/// Monotonic wall nanoseconds, saturating after the clock's representable duration.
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
struct BridgeState {
    /// The dispatcher the interpreted device route would drive, absent for host-only tensors.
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
    stats_reporter: Option<JitStatsReporter>,
    /// Startup and execution clocks, absent for host-only tensor bridges.
    timing: Option<JitRunTiming>,
    /// Source preparation and device-image build phase clocks for this run.
    build_phases: JitBuildPhases,
    /// The handled device blocks open across the run's generated frames.
    blocks: blocks::BlockStack,
}

/// One dispatch target's by-value struct parameter: its definition and declaration-ordered
/// fields with the ABI cell tag each field carries, so the bridge can rebuild the runner struct
/// value from a runtime record handle.
struct GenusCellSpec {
    /// The struct definition the rebuilt value names.
    def: radix::module::hir::DefId,
    /// Declaration-ordered `(field, cell tag)` pairs; only scalar field kinds are carried.
    fields: Vec<(radix::module::lexer::Symbol, i32)>,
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

/// The ABI cell tag a struct field's carrier uses, mirroring the generator's `cell_tag`:
/// narrow floats carry the width-preserving tag, every scalar integer width the widened int tag.
/// Peel aliases during metadata preparation, as the shared struct-layout resolver does; a
/// valid aliased field must not leave an admitted record call without bridge metadata.
fn genus_field_tag(ty: MirType, table: &radix_types::TypeTable) -> Option<i32> {
    use radix_types::{NumericWidth, Primitive, Type};
    let mut ty = ty.semantic_id();
    while let Type::Alias(_, inner) = table.get(ty) {
        ty = *inner;
    }
    let tag = match table.get(ty) {
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32) => abi::TAG_FLOAT32,
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64)
        | Type::Primitive(Primitive::Fractus) => abi::TAG_FLOAT,
        Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _) => {
            abi::TAG_INT
        }
        Type::Primitive(Primitive::Bivalens) => abi::TAG_BOOL,
        Type::Primitive(Primitive::Textus) => abi::TAG_TEXT,
        _ => return None,
    };
    i32::try_from(tag).ok()
}

/// Collect the by-value struct parameters of every dispatch target. A struct whose fields are
/// not all scalar cells is omitted (no spec), which the bridge reports by name if a call
/// actually marshals it.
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
        let mut resolved = *element;
        while let Type::Alias(_, inner) = table.get(resolved) {
            resolved = *inner;
        }
        if !matches!(table.get(resolved), Type::Struct(_)) {
            continue;
        }
        let Ok(layout) = RecordLayout::resolve(*element, context) else {
            continue;
        };
        let def = layout.def();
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
            let mut value_ty = field_ty.semantic_id();
            while let Type::Alias(_, inner) = table.get(value_ty) {
                value_ty = *inner;
            }
            let field_cell = match table.get(value_ty) {
                Type::BoundedArray { element, capacity } => {
                    let len = match table.get_index(*capacity) {
                        IndexExpr::Literal(count) => usize::try_from(*count).ok(),
                        _ => None,
                    };
                    len.zip(genus_field_tag(MirType::semantic(*element), table))
                        .map(|(len, lane_tag)| FieldCell::Array { lane_tag, len })
                }
                _ => genus_field_tag(field_ty, table).map(FieldCell::Scalar),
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
        layouts.insert(*element, Arc::new(layout));
    }
    (layouts, cells)
}

fn genus_cell_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    targets: &handroll::FxHashSet<radix_mir::MirFunctionId>,
) -> std::collections::BTreeMap<u32, Vec<Option<GenusCellSpec>>> {
    use radix_mir::MirParamMode;
    use radix_types::Type;
    let context = validated.validation();
    let table = context.types.as_table();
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
        for param in &params {
            let spec = match table.get(param.ty.semantic_id()) {
                Type::Struct(def) => {
                    let order = context.struct_field_order.get(def);
                    let fields = context.struct_fields.get(def);
                    order.zip(fields).and_then(|(order, fields)| {
                        let fields = order
                            .iter()
                            .map(|&name| {
                                let ty = fields.get(&name).copied()?;
                                let tag = genus_field_tag(ty, table)?;
                                Some((name, tag))
                            })
                            .collect::<Option<Vec<_>>>()?;
                        Some(GenusCellSpec { def: *def, fields })
                    })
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
        (device::TENSOR_LENGTH.name, tensor_length as *const u8),
        (device::TENSOR_GET.name, tensor_get as *const u8),
        (device::TENSOR_GET_RANK1.name, tensor_get_rank1 as *const u8),
        (device::TENSOR_INDEX.name, tensor_index as *const u8),
        (device::TENSOR_GET_OPT.name, tensor_get_opt as *const u8),
        (device::TENSOR_SET.name, tensor_set as *const u8),
        (device::TENSOR_FILL.name, tensor_fill as *const u8),
        (device::TENSOR_COPY_INTO.name, tensor_copy_into as *const u8),
        (device::TENSOR_RESHAPE.name, tensor_reshape as *const u8),
        (device::TENSOR_EXPAND.name, tensor_expand as *const u8),
        (device::TENSOR_SHIFT.name, tensor_shift as *const u8),
        (
            device::TENSOR_LIMES_BUILTIN.name,
            tensor_limes_builtin as *const u8,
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
        (device::TENSOR_METHOD.name, tensor_method as *const u8),
        (
            device::TENSOR_ROWS.name,
            tensor_rows::tensor_rows as *const u8,
        ),
        (device::TENSOR_WHOLE_EQ.name, tensor_whole_eq as *const u8),
        (device::TENSOR_DUPLICATE.name, tensor_duplicate as *const u8),
        (device::TENSOR_PIN.name, tensor_pin as *const u8),
        (device::DEVICE_CALL.name, device_call as *const u8),
        (device::DEVICE_TRY_CALL.name, device_try_call as *const u8),
        (device::DEVICE_FINISH.name, device_finish as *const u8),
        (
            device::DEVICE_BLOCK_ENTER.name,
            blocks::device_block_enter as *const u8,
        ),
        (
            device::DEVICE_BLOCK_DEPTH.name,
            blocks::device_block_depth as *const u8,
        ),
        (
            device::DEVICE_BLOCK_OWNER.name,
            blocks::device_block_owner as *const u8,
        ),
        (
            device::DEVICE_BLOCK_EXIT.name,
            blocks::device_block_exit as *const u8,
        ),
        (
            device::DEVICE_BLOCK_DELIVER.name,
            blocks::device_block_deliver as *const u8,
        ),
        (
            device::DEVICE_BLOCK_ERROR.name,
            blocks::device_block_error as *const u8,
        ),
        (device::ENTRY_ARGS.name, entry_args as *const u8),
    ]
}

/// End the run through the runtime trap with the interpreter's own message text.
fn trap(arena: &Arena, message: &str) -> ! {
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
fn fail_run(arena: &Arena, state: &BridgeState, error: &radix_mir_values::RunnerError) -> ! {
    if !error.issue.starts_with("E_DEVICE_") {
        trap(arena, &error.message);
    }
    // A device failure exits before generated code reaches DEVICE_FINISH. Capture the
    // dispatcher's host-side counters here so --stats-file is still produced for failed runs.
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

/// The dense backing kind for a wire code, or a trap for an unknown code.
fn kind_from_code(arena: &Arena, code: i64) -> DenseKind {
    match code {
        x if x == device::DENSE_KIND_F32 => DenseKind::F32,
        x if x == device::DENSE_KIND_F64 => DenseKind::F64,
        x if x == device::DENSE_KIND_I32 => DenseKind::I32,
        x if x == device::DENSE_KIND_I64 => DenseKind::I64,
        device::TENSOR_KIND_I8 | device::TENSOR_KIND_I16 | device::TENSOR_KIND_U16 => {
            DenseKind::I64
        }
        x if x == device::DENSE_KIND_U8 => DenseKind::U8,
        x if x == device::DENSE_KIND_U32 => DenseKind::U32,
        x if x == device::DENSE_KIND_U64 => DenseKind::U64,
        x if x == device::DENSE_KIND_BOOL => DenseKind::Bool,
        _ => trap(arena, "device bridge tensor element kind"),
    }
}

/// BF16, text and optional cells use the runner's boxed carrier, not a fictitious dense
/// kind. BF16's packed device bytes are encoded by the existing element transport at
/// binding time; an optional element's absent cell is the runner's none value.
fn tensor_kind_from_code(arena: &Arena, code: i64) -> Option<DenseKind> {
    if matches!(
        code,
        device::TENSOR_KIND_BF16 | device::TENSOR_KIND_TEXT | device::TENSOR_KIND_OPT
    ) {
        None
    } else {
        Some(kind_from_code(arena, code))
    }
}

/// Read every cell of a runtime list as `(tag, bits)`.
// SAFETY: `list` is a live runtime list handle for the whole call.
unsafe fn list_cells(arena: &Arena, list: *mut List) -> Vec<(i32, i64)> {
    // SAFETY: the caller holds the list live for the whole iteration.
    unsafe { list_cell_iter(arena, list).collect() }
}

/// Read cells without copying the list, notably while tracing aggregate tensor roots.
// SAFETY: `list` is a live runtime list handle for the whole iteration.
unsafe fn list_cell_iter(arena: &Arena, list: *mut List) -> impl Iterator<Item = (i32, i64)> + '_ {
    // SAFETY: the list entry points accept a live list handle; indexes are in range.
    let len = unsafe { faber_rt_clif::__faber_clif_v1_list_len(arena as *const Arena, list) };
    (0..len).map(move |index| {
        // SAFETY: live list handle, in-range index.
        let tag =
            unsafe { faber_rt_clif::__faber_clif_v1_list_tag(arena as *const Arena, list, index) };
        // SAFETY: live list handle, in-range index.
        let bits =
            unsafe { faber_rt_clif::__faber_clif_v1_list_get(arena as *const Arena, list, index) };
        (tag, bits)
    })
}

/// Rebuild one runner struct value from a runtime record handle: every field cell is read by
/// its declaration position and re-typed with the spec's tag, mirroring how the generator
/// stored the record. The struct definition names the value; field names come from the run
/// route's interner, matching the dispatcher's layout lookup.
fn genus_struct_value(arena: &Arena, spec: &GenusCellSpec, record_bits: i64) -> Value {
    let record = record_bits as *mut faber_rt_clif::Record;
    let mut fields = handroll::FxHashMap::default();
    for (position, (name, tag)) in spec.fields.iter().enumerate() {
        // SAFETY: the generator emitted a live record handle in this cell.
        let bits = unsafe {
            faber_rt_clif::__faber_clif_v1_record_get(
                arena as *const Arena,
                record,
                position as i64,
            )
        };
        let value = match *tag {
            t if t == abi::TAG_INT as i32 => Value::Int(bits),
            t if t == abi::TAG_FLOAT as i32 || t == abi::TAG_FLOAT32 as i32 => {
                Value::Float(f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes())))
            }
            t if t == abi::TAG_BOOL as i32 => Value::Bool(bits != 0),
            t if t == abi::TAG_TEXT as i32 => {
                Value::Str(radix_mir_values::value::Text::new(read_text_cell(bits)))
            }
            _ => trap(arena, "device bridge genus field tag"),
        };
        fields.insert(*name, value);
    }
    Value::Struct(spec.def, Rc::new(RefCell::new(fields)))
}

fn record_tensor_struct_value(
    arena: &Arena,
    state: &BridgeState,
    spec: &RecordCellSpec,
    record_bits: i64,
) -> Value {
    let record = record_bits as *mut faber_rt_clif::Record;
    let mut fields = handroll::FxHashMap::default();
    for (position, (name, _, cell)) in spec.fields.iter().enumerate() {
        let bits = unsafe {
            faber_rt_clif::__faber_clif_v1_record_get(
                arena as *const Arena,
                record,
                i64::try_from(position)
                    .unwrap_or_else(|_| trap(arena, "device bridge record field index")),
            )
        };
        let value = match cell {
            FieldCell::Scalar(tag) => cell_value(arena, state, *tag, bits),
            FieldCell::Array { lane_tag, len } => {
                let list = bits as *mut List;
                let values = unsafe { list_cells(arena, list) };
                if values.len() != *len {
                    trap(arena, "device bridge record array length");
                }
                let values = values
                    .into_iter()
                    .map(|(tag, bits)| {
                        if tag != *lane_tag {
                            trap(arena, "device bridge record array lane tag");
                        }
                        cell_value(arena, state, tag, bits)
                    })
                    .collect();
                Value::Array(Rc::new(RefCell::new(values)))
            }
        };
        fields.insert(*name, value);
    }
    Value::Struct(spec.def, Rc::new(RefCell::new(fields)))
}

/// Read one `[length][bytes]`-headed text cell as an owned string.
///
/// # Safety-free variant of the runtime's own reader: the handle layout is the ABI contract
/// documented on `TEXT_FROM_BITS` and every emitter text literal.
fn read_text_cell(bits: i64) -> String {
    let bytes = bits as *const u8;
    // SAFETY: the emitter stored a length word then the payload, both readable for the run.
    let len = unsafe { std::ptr::read_unaligned::<u64>(bytes as *const u64) } as usize;
    // SAFETY: `len` payload bytes follow the header.
    let slice = unsafe { std::slice::from_raw_parts(bytes.add(8), len) };
    String::from_utf8_lossy(slice).into_owned()
}

/// Decode integer payloads without conflating unsigned patterns with signed integers.
fn integer_cell_value(tag: i32, bits: i64) -> Option<Value> {
    if i64::from(tag) == abi::TAG_INT {
        Some(Value::Int(bits))
    } else if i64::from(tag) == abi::TAG_U64 {
        Some(Value::UInt(u64::from_ne_bytes(bits.to_ne_bytes())))
    } else {
        None
    }
}

/// Decode one tagged cell into a runner value; a tensor cell needs the registry.
fn cell_value(arena: &Arena, state: &BridgeState, tag: i32, bits: i64) -> Value {
    if let Some(value) = integer_cell_value(tag, bits) {
        return value;
    }
    match tag {
        t if t == abi::TAG_FLOAT as i32 || t == abi::TAG_FLOAT32 as i32 => {
            Value::Float(f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes())))
        }
        t if t == abi::TAG_BOOL as i32 => Value::Bool(bits != 0),
        t if t == abi::TAG_TEXT as i32 => {
            Value::Str(radix_mir_values::value::Text::new(read_text_cell(bits)))
        }
        t if t == abi::TAG_TENSOR as i32 => Value::Tensor(lookup_tensor(arena, state, bits)),
        t if t == abi::TAG_UNIT as i32 => Value::Unit,
        // An optional cell is the none optional (null bits) or a present box around
        // its inner carrier cell, the same decode the runtime's own display walks.
        t if t == abi::TAG_OPT as i32 => {
            // SAFETY: a `TAG_OPT` payload is null or a live present box from the runtime.
            match unsafe { faber_rt_clif::optional_cell(bits as *const faber_rt_clif::Present) } {
                None => Value::Nil,
                Some((tag, bits)) => cell_value(arena, state, tag, bits),
            }
        }
        // A register vector is a list of lane cells, each its own carrier.
        t if t == abi::TAG_LIST as i32 => {
            // SAFETY: the stored vector's lane list is live for the call.
            let lanes = unsafe { list_cells(arena, bits as *mut List) }
                .into_iter()
                .map(|(lane_tag, lane_bits)| cell_value(arena, state, lane_tag, lane_bits))
                .collect();
            Value::Vector(Rc::new(RefCell::new(lanes)))
        }
        _ => trap(arena, "device bridge cell tag"),
    }
}

/// Decode one operand cell of a shape descriptor's argument list.
///
/// The list carries every operand of the call in order, because a descriptor names its arguments
/// by position. A shape expression reads only numbers and tensors; an operand of another kind (a
/// record the function also takes, say) is never named by an encodable descriptor, so it
/// crosses as nil and keeps its position.
fn shape_argument_value(arena: &Arena, state: &BridgeState, tag: i32, bits: i64) -> Value {
    let readable = [
        abi::TAG_INT,
        abi::TAG_U64,
        abi::TAG_FLOAT,
        abi::TAG_FLOAT32,
        abi::TAG_BOOL,
        abi::TAG_TENSOR,
    ]
    .iter()
    .any(|known| *known == i64::from(tag));
    if readable {
        cell_value(arena, state, tag, bits)
    } else {
        Value::Nil
    }
}

/// The registry tensor for a handle, or a trap for a dead handle.
fn lookup_tensor(arena: &Arena, state: &BridgeState, handle: i64) -> Tensor {
    state
        .tensors
        .get(handle)
        .unwrap_or_else(|| trap(arena, "device bridge tensor handle"))
}

/// The handle for a tensor, registering it the first time it crosses the bridge.
fn tensor_handle(state: &mut BridgeState, tensor: &Tensor) -> i64 {
    state.tensors.handle(tensor)
}

/// Free the tensors nothing names, when enough were registered since the last time to pay for it.
///
/// Called before a registration that follows generated code's own publication of its roots, with
/// the handles of the call in progress as extra roots: a tensor that is only an argument of that
/// call is named nowhere else.
fn collect_if_due(arena: &Arena, state: &mut BridgeState, extra_roots: &[i64]) {
    if state.tensors.collection_due() {
        let mut aggregate_roots = Vec::new();
        let mut seen = handroll::FxHashSet::default();
        let mut words = state.roots.words();
        // Scalar-only frames keep the original streaming path: neither buffer allocates until
        // an aggregate is encountered. Share the visited set across slots and caller frames so
        // aliases of a tuple are traced just once per collection.
        let published = std::iter::from_fn(|| {
            loop {
                if let Some(root) = aggregate_roots.pop() {
                    return Some(root);
                }
                let word = words.next()?;
                if word >= 0 {
                    return Some(word);
                }
                let list = (word & !abi::device::AGGREGATE_ROOT_TAG) as *mut List;
                aggregate_tensor_roots(arena, list, &mut seen, &mut aggregate_roots);
            }
        });
        state
            .tensors
            .collect(published.chain(extra_roots.iter().copied()));
    }
}

/// Follow tensor cells in a published tuple list and any nested list aggregates.
///
/// Tuple lists live in the run arena, so the generated frame's marked list pointer keeps their
/// tensor handles reachable without pinning them for the entire run. The visited set also makes
/// this safe for cyclic list values.
fn aggregate_tensor_roots(
    arena: &Arena,
    aggregate: *mut List,
    seen: &mut handroll::FxHashSet<usize>,
    roots: &mut Vec<i64>,
) {
    let tensor_tag = i32::try_from(abi::TAG_TENSOR).unwrap_or_default();
    let list_tag = i32::try_from(abi::TAG_LIST).unwrap_or_default();
    let mut pending = Vec::new();
    let mut list = aggregate;
    loop {
        if !list.is_null() && seen.insert(list as usize) {
            // SAFETY: published tuple pointers and their nested list cells live in the run arena.
            for (tag, bits) in unsafe { list_cell_iter(arena, list) } {
                if tag == tensor_tag {
                    roots.push(bits);
                } else if tag == list_tag && bits != 0 {
                    pending.push(bits as *mut List);
                }
            }
        }
        let Some(next) = pending.pop() else {
            break;
        };
        list = next;
    }
}

/// Encode a runner value as one tagged cell; unsupported carriers trap, since
/// the lowering only marshals the cells the bridge defines.
fn value_cell(arena: &Arena, state: &mut BridgeState, value: &Value) -> (i32, i64) {
    match value {
        Value::Nil => (abi::TAG_OPT as i32, 0),
        Value::Int(bits) => (abi::TAG_INT as i32, *bits),
        Value::UInt(bits) => (abi::TAG_INT as i32, i64::from_ne_bytes(bits.to_ne_bytes())),
        Value::Float(bits) => (
            abi::TAG_FLOAT as i32,
            i64::from_ne_bytes(bits.to_bits().to_ne_bytes()),
        ),
        Value::Bool(set) => (abi::TAG_BOOL as i32, i64::from(*set)),
        Value::Str(text) => (
            abi::TAG_TEXT as i32,
            faber_rt_clif::text_from_utf8(arena, text.as_str().as_bytes()) as i64,
        ),
        Value::Tensor(tensor) => {
            let handle = tensor_handle(state, tensor);
            (abi::TAG_TENSOR as i32, handle)
        }
        Value::Struct(def, fields) => {
            let Some(spec) = state.value_specs.record_cells.get(def).cloned() else {
                trap(arena, "device bridge record cell layout");
            };
            let name = text_cell(spec.name.as_bytes()) as *const u8;
            let record = unsafe {
                faber_rt_clif::__faber_clif_v1_record_new(arena as *const Arena, name, 0)
            };
            for (position, (field, field_name, cell)) in spec.fields.iter().enumerate() {
                let Some(value) = fields.borrow().get(field).cloned() else {
                    trap(arena, "device bridge record field");
                };
                let (tag, bits) = match cell {
                    FieldCell::Scalar(_) => value_cell(arena, state, &value),
                    FieldCell::Array { lane_tag, len } => {
                        let Value::Array(items) = value else {
                            trap(arena, "device bridge record array field");
                        };
                        let items = items.borrow();
                        if items.len() != *len {
                            trap(arena, "device bridge record array length");
                        }
                        let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
                        for item in items.iter() {
                            let (tag, bits) = value_cell(arena, state, item);
                            if tag != *lane_tag {
                                trap(arena, "device bridge record array lane tag");
                            }
                            unsafe { push_cell(arena, list, tag, bits) };
                        }
                        (abi::TAG_LIST as i32, list as i64)
                    }
                };
                let field_text = text_cell(field_name.as_bytes()) as *const u8;
                unsafe {
                    faber_rt_clif::__faber_clif_v1_record_set(
                        arena as *const Arena,
                        record,
                        i64::try_from(position)
                            .unwrap_or_else(|_| trap(arena, "device bridge record field index")),
                        field_text,
                        tag,
                        bits,
                    )
                };
            }
            (abi::TAG_STRUCT as i32, record as i64)
        }
        // A tuple result (a backward companion's gradients) crosses as a runtime list of
        // cells, the representation generated code gives a tuple. Its tensors are not pinned:
        // tuple slots publish their list pointers as aggregate roots, and collection traces those
        // cells until the slot is overwritten. This keeps successive training-step gradients
        // collectible without freeing handles still reachable through a live tuple.
        Value::Tuple(parts) => {
            let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
            for part in parts {
                let (tag, bits) = value_cell(arena, state, part);
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, list, tag, bits) };
            }
            (abi::TAG_LIST as i32, list as i64)
        }
        // A vector cell crosses as a fresh list of its lane cells, the representation
        // generated code gives a register vector, so a host read never aliases the stored cell.
        Value::Vector(lanes) => {
            let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
            for lane in lanes.borrow().iter() {
                let (tag, bits) = value_cell(arena, state, lane);
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, list, tag, bits) };
            }
            (abi::TAG_LIST as i32, list as i64)
        }
        _ => trap(arena, "device bridge result carrier"),
    }
}

/// Read a runtime list of index cells as extents, mirroring the interpreter's
/// `shape_arg`: every cell is a nonnegative integer, or the named failure ends the run.
fn shape_from_list(arena: &Arena, list: *mut List, negative_message: &'static str) -> Vec<i64> {
    // SAFETY: caller holds the list live for the call.
    unsafe { list_cells(arena, list) }
        .into_iter()
        .map(|(tag, bits)| {
            if tag == abi::TAG_INT as i32 && bits >= 0 {
                bits
            } else {
                trap(arena, negative_message);
            }
        })
        .collect()
}

/// Push one tagged cell onto a runtime list through the runtime's own entry points.
// SAFETY: `list` is a live runtime list handle.
unsafe fn push_cell(arena: &Arena, list: *mut List, tag: i32, bits: i64) {
    // SAFETY: live list handle; the runtime owns cell storage.
    unsafe { faber_rt_clif::__faber_clif_v1_list_push(arena as *const Arena, list, tag, bits) };
}

/// One text cell payload: an eight-aligned `[length][bytes]` leak the runtime
/// may read for the rest of the process. Interpreted argv strings live just as
/// long, so the leak matches the oracle's behavior.
fn text_cell(bytes: &[u8]) -> i64 {
    debug_assert_eq!(abi::TEXT_HEADER, 8);
    let mut words = vec![0u64; 1 + bytes.len().div_ceil(8)];
    words[0] = bytes.len() as u64;
    for (index, byte) in bytes.iter().enumerate() {
        words[1 + index / 8] |= u64::from(*byte) << (8 * (index % 8));
    }
    Box::into_raw(words.into_boxed_slice()).cast::<u8>() as i64
}

/// Create one tensor from a fill cell, a shape list and an element kind code.
///
/// # Safety
///
/// `shape` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_create(
    arena: *const Arena,
    fill_tag: i32,
    fill_bits: i64,
    shape: *mut List,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let kind = tensor_kind_from_code(arena, kind);
    let shape = shape_from_list(arena, shape, ERR_CREA_INVALID_SHAPE);
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let fill = cell_value(arena, state, fill_tag, fill_bits);
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, ERR_CREA_INVALID_SHAPE));
        match tensor_value_filled(fill, kind, count, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor create result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Decode a byte list into a dense tensor, the bridge's `list<b8> ↦ tensor via le|be`.
///
/// The decoder is the interpreter's own ([`decode_dense_tensor`]), so both routes read the same
/// bytes the same way. A byte count that is not the shape's element count times the element
/// width returns the zero handle, which generated code routes as the conversion's recoverable
/// failure; a shape cell that is not a nonnegative integer, or a list cell that is not a byte,
/// ends the run.
///
/// # Safety
///
/// `bytes` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_from_bytes(
    arena: *const Arena,
    bytes: *mut List,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let small_kind = kind;
    let kind = kind_from_code(arena, kind);
    let shape = extents_from_list(arena, shape);
    // SAFETY: caller holds the byte list live for the call.
    let image: Vec<u8> = unsafe { list_cells(arena, bytes) }
        .into_iter()
        .map(|(_, bits)| {
            u8::try_from(bits).unwrap_or_else(|_| trap(arena, "list<b8> element is not a byte"))
        })
        .collect();
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        // `i8`, `i16` and `u16` decode into the widened `i64` backing: their stored width is a
        // checked-store property, not a storage one.
        let decoded = match small_kind {
            device::TENSOR_KIND_I8 | device::TENSOR_KIND_I16 | device::TENSOR_KIND_U16 => {
                decode_small_tensor(image, small_kind, flags & 1 != 0, shape)
            }
            _ => decode_dense_tensor(image, kind, flags & 1 != 0, shape),
        };
        match decoded {
            Ok(tensor) => tensor_handle(state, &Rc::new(RefCell::new(tensor))),
            Err(DenseDecodeError::Length) => 0,
            Err(DenseDecodeError::Strides) => {
                trap(arena, "tensor shape has unrepresentable strides")
            }
        }
    })
}

/// Decode fixed-layout little-endian record rows. Invalid byte counts return the zero handle so
/// generated conversion code can take its normal recovery path.
///
/// # Safety
/// `bytes` and `shape` are live runtime list handles.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_from_record_bytes(
    arena: *const Arena,
    bytes: *mut List,
    shape: *mut List,
    element_type: i64,
) -> i64 {
    let arena = unsafe { &*arena };
    let shape = extents_from_list(arena, shape);
    let image: Vec<u8> = unsafe { list_cells(arena, bytes) }
        .into_iter()
        .map(|(_, bits)| {
            u8::try_from(bits).unwrap_or_else(|_| trap(arena, "list<b8> element is not a byte"))
        })
        .collect();
    with_bridge(arena, move |state| {
        let Ok(element_type) = u32::try_from(element_type) else {
            return 0;
        };
        let Some(layout) = state
            .value_specs
            .record_layouts
            .get(&radix_types::TypeId(element_type))
            .cloned()
        else {
            trap(arena, "device bridge record tensor layout");
        };
        let size = layout.size();
        let rows = shape.iter().try_fold(1_usize, |acc, dim| {
            usize::try_from(*dim)
                .ok()
                .and_then(|dim| acc.checked_mul(dim))
        });
        let expected = rows.and_then(|rows| rows.checked_mul(size));
        if size == 0 || !image.len().is_multiple_of(size) || expected != Some(image.len()) {
            return 0;
        }
        collect_if_due(arena, state, &[]);
        let Some(storage) = DenseStorage::from_record_bytes(layout, image) else {
            return 0;
        };
        let Some(tensor) = TensorValue::try_contiguous_typed(storage, shape) else {
            return 0;
        };
        tensor_handle(state, &Rc::new(RefCell::new(tensor)))
    })
}

/// Decode a byte image of `i8`, `i16` or `u16` elements into the widened `i64` backing.
///
/// A byte count that is not the shape's element count times the element width is a length error,
/// the same as the dense decoder's.
fn decode_small_tensor(
    image: Vec<u8>,
    code: i64,
    big_endian: bool,
    shape: Vec<i64>,
) -> Result<TensorValue, DenseDecodeError> {
    let width: usize = if code == device::TENSOR_KIND_I8 { 1 } else { 2 };
    shape
        .iter()
        .try_fold(width, |acc, dim| {
            usize::try_from(*dim).ok().and_then(|d| acc.checked_mul(d))
        })
        .filter(|expected| *expected == image.len())
        .ok_or(DenseDecodeError::Length)?;
    let values: Vec<i64> = image
        .chunks_exact(width)
        .map(|chunk| match code {
            device::TENSOR_KIND_I8 => i64::from(i8::from_ne_bytes([chunk[0]])),
            _ => {
                let pair = [chunk[0], chunk[1]];
                let bits = if big_endian {
                    u16::from_be_bytes(pair)
                } else {
                    u16::from_le_bytes(pair)
                };
                if code == device::TENSOR_KIND_I16 {
                    i64::from(bits.cast_signed())
                } else {
                    i64::from(bits)
                }
            }
        })
        .collect();
    TensorValue::try_contiguous_typed(radix_mir_values::dense::DenseStorage::I64(values), shape)
        .ok_or(DenseDecodeError::Strides)
}

/// Read a shape list as extents: every cell a nonnegative integer, or the run ends.
fn extents_from_list(arena: &Arena, shape: *mut List) -> Vec<i64> {
    // SAFETY: caller holds the shape list live for the call.
    unsafe { list_cells(arena, shape) }
        .into_iter()
        .map(|(tag, bits)| match (tag == abi::TAG_INT as i32, bits) {
            (true, dim) if dim >= 0 => dim,
            (true, dim) => trap(arena, &format!("size lift must be non-negative: {dim}")),
            (false, _) => trap(arena, "tensor shape element is not numerus"),
        })
        .collect()
}

/// Build a tensor from a flat list of cells, the bridge's `TensorFromFlat`.
///
/// The exact form needs the list to fill the shape: a count mismatch records the counts and
/// returns the zero handle, which generated code routes as the conversion's recoverable failure
/// worded by [`tensor_flat_failure`]. The padded form fills a shorter list out with the given
/// cell and ends the run on a longer one, as the interpreter does.
///
/// # Safety
///
/// `flat` and `shape` are live runtime list handles for the call.
unsafe extern "C" fn tensor_from_flat(
    arena: *const Arena,
    flat: *mut List,
    shape: *mut List,
    kind: i64,
    fill_tag: i32,
    fill_bits: i64,
    flags: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let kind = tensor_kind_from_code(arena, kind);
    let shape = extents_from_list(arena, shape);
    // SAFETY: caller holds the flat list live for the call.
    let cells = unsafe { list_cells(arena, flat) };
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
        let mut data: Vec<Value> = cells
            .iter()
            .map(|&(tag, bits)| flat_cell_value(arena, state, tag, bits))
            .collect();
        if flags & 1 != 0 {
            if data.len() > count {
                trap(
                    arena,
                    radix_mir::list_tensor_conversion::LIST_TO_TENSOR_STRUCTA_COUNT_MSG,
                );
            }
            let fill = flat_cell_value(arena, state, fill_tag, fill_bits);
            data.resize(count, fill);
        } else if data.len() != count {
            state.flat_failure = Some((count, data.len()));
            return 0;
        }
        match tensor_value_kind(data, kind, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor from flat result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Decode one cell of a flat list that fills a tensor. A decimal handle is a `d64` list
/// element; the tensor stores its raw `i64` mantissa, so the handle takes the `d64` store
/// policy (half-even at scale 8, trapped outside the carrier) and crosses as that carrier.
fn flat_cell_value(arena: &Arena, state: &BridgeState, tag: i32, bits: i64) -> Value {
    if i64::from(tag) != abi::TAG_DEC {
        return cell_value(arena, state, tag, bits);
    }
    const SUFFIX: &[u8] = b" does not fit in `d64` (tensor from flat)";
    // SAFETY: a `TAG_DEC` payload is a live decimal handle from the runtime; the suffix is
    // static readable text of the given length.
    let raw = unsafe {
        faber_rt_clif::__faber_clif_v1_dec_cell(
            arena as *const Arena,
            bits as *const u8,
            SUFFIX.as_ptr(),
            SUFFIX.len() as i64,
        )
    };
    Value::Int(raw)
}

/// Create a vector-element tensor by repeating one fill vector, the bridge's vector-lane
/// `TensorCreate`.
///
/// The fill list carries one tagged scalar cell per lane; every logical cell becomes an
/// independent `Value::Vector` of those lanes, so the storage is the interpreter's boxed
/// construction and kernel binding encodes lanes on upload. The lane count must match the fill
/// list length.
///
/// # Safety
///
/// `fill` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_create_lanes(
    arena: *const Arena,
    fill: *mut List,
    shape: *mut List,
    lane_kind: i64,
    lanes: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let _lane_kind = kind_from_code(arena, lane_kind);
    let lanes = usize::try_from(lanes).unwrap_or_else(|_| trap(arena, "tensor lanes underflow"));
    let shape = shape_from_list(arena, shape, ERR_CREA_INVALID_SHAPE);
    // SAFETY: caller holds the fill list live for the call.
    let lane_cells = unsafe { list_cells(arena, fill) };
    if lane_cells.len() != lanes {
        trap(arena, "tensor create lane count");
    }
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let fill = Value::Vector(std::rc::Rc::new(std::cell::RefCell::new(
            lane_cells
                .iter()
                .map(|&(tag, bits)| cell_value(arena, state, tag, bits))
                .collect::<Vec<Value>>(),
        )));
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
        match tensor_value_kind(fill.repeated_stores(count), None, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor create result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Build a vector-element tensor from a flat list of lane lists, the bridge's vector-lane
/// `TensorFromFlat`.
///
/// Each cell of `flat` is a `TAG_LIST` handle of exactly `lanes` scalar cells and becomes one
/// `Value::Vector` element. A count mismatch against the shape records the counts and returns
/// the zero handle for `tensor_flat_failure`, exactly as the scalar symbol does.
///
/// # Safety
///
/// `flat` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_from_flat_lanes(
    arena: *const Arena,
    flat: *mut List,
    shape: *mut List,
    lane_kind: i64,
    lanes: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let _lane_kind = kind_from_code(arena, lane_kind);
    let lanes = usize::try_from(lanes).unwrap_or_else(|_| trap(arena, "tensor lanes underflow"));
    let shape = shape_from_list(arena, shape, ERR_CREA_INVALID_SHAPE);
    // SAFETY: caller holds the flat list live for the call.
    let cells = unsafe { list_cells(arena, flat) };
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
        if cells.len() != count {
            state.flat_failure = Some((count, cells.len()));
            return 0;
        }
        let mut data = Vec::with_capacity(cells.len());
        for (index, &(tag, bits)) in cells.iter().enumerate() {
            if tag != abi::TAG_LIST as i32 {
                trap(arena, "tensor from flat lane cell");
            }
            // SAFETY: the generator emitted a live lane-list handle in this cell.
            let lane_cells = unsafe { list_cells(arena, bits as *mut List) };
            if lane_cells.len() != lanes {
                trap(
                    arena,
                    &format!("tensor from flat lane count at element {index}"),
                );
            }
            data.push(Value::Vector(std::rc::Rc::new(std::cell::RefCell::new(
                lane_cells
                    .iter()
                    .map(|&(tag, bits)| cell_value(arena, state, tag, bits))
                    .collect::<Vec<Value>>(),
            ))));
        }
        match tensor_value_kind(data, None, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor from flat result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// A tensor's element count: the product of its extents, one for rank zero.
unsafe extern "C" fn tensor_length(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        borrow
            .shape
            .iter()
            .try_fold(1_usize, |count, extent| {
                usize::try_from(*extent)
                    .ok()
                    .and_then(|extent| count.checked_mul(extent))
            })
            .and_then(|count| i64::try_from(count).ok())
            .unwrap_or_else(|| trap(arena, "tensor element count overflows"))
    })
}

/// The interpreter's wording of the latest flat-list count mismatch.
unsafe extern "C" fn tensor_flat_failure(arena: *const Arena) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let (expected, actual) = state.flat_failure.unwrap_or_default();
        text_cell(
            format!("tensor conversion expected {expected} elements, got {actual}").as_bytes(),
        )
    })
}

/// Copy a tensor's logical cells into a fresh list tagged for its element type. A `TAG_LIST`
/// tag selects vector elements: each boxed vector becomes one lane-list cell, with every lane
/// tagged by its own runtime carrier.
///
/// # Safety
///
/// `arena` is the run's live root arena and `handle` names a tensor in the bridge registry.
unsafe extern "C" fn tensor_flatten(arena: *const Arena, handle: i64, tag: i32) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        let Some(values) = borrow.logical_values() else {
            match borrow.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, "tensor logical layout is invalid"),
            }
        };
        drop(borrow);
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        for value in &values {
            if let Value::Vector(lanes) = value {
                if tag != abi::TAG_LIST as i32 {
                    trap(arena, "tensor flatten vector cell tag");
                }
                let lane_list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
                for lane in lanes.borrow().iter() {
                    let (lane_tag, bits) = value_cell(arena, state, lane);
                    // SAFETY: fresh live lane-list handle.
                    unsafe { push_cell(arena, lane_list, lane_tag, bits) };
                }
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, list, tag, lane_list as i64) };
                continue;
            }
            // A decimal tensor cell is its raw carrier; a `list<d64>` holds decimal handles.
            if i64::from(tag) == abi::TAG_DEC
                && let Value::Int(raw) = value
            {
                let handle = faber_rt_clif::__faber_clif_v1_dec_stored(arena as *const Arena, *raw);
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, list, tag, handle as i64) };
                continue;
            }
            let (_, bits) = value_cell(arena, state, value);
            // SAFETY: fresh live list handle.
            unsafe { push_cell(arena, list, tag, bits) };
        }
        list
    })
}

/// The empty tensor aggregate: register one shapeless, dataless tensor.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_empty(arena: *const Arena) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[]);
        let tensor = Rc::new(RefCell::new(TensorValue::empty()));
        tensor_handle(state, &tensor)
    })
}

/// Open a root frame of `words` zeroed words for the calling function.
#[unsafe(no_mangle)]
unsafe extern "C" fn frame_enter(arena: *const Arena, words: i64) -> *mut i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        usize::try_from(words)
            .ok()
            .and_then(|count| state.roots.enter(count))
            .unwrap_or_else(|| trap(arena, "device bridge frame stack"))
    })
}

/// Close the root frame at `base`, and any above it.
#[unsafe(no_mangle)]
unsafe extern "C" fn frame_leave(arena: *const Arena, base: *mut i64) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| state.roots.leave(base));
}

/// Keep a tensor for the rest of the run: its handle was stored in a runtime aggregate.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_pin(arena: *const Arena, handle: i64) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        if !state.tensors.pin(handle) {
            trap(arena, "device bridge tensor handle");
        }
    });
}

/// Read one element by coordinate list; the bits carry the element's own value
/// form and the static call-site type selects the decode.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_get(arena: *const Arena, handle: i64, index: *mut List) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let index = shape_from_list(arena, index, ERR_ACCIPE_INVALID_INDEX);
    with_bridge(arena, move |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        let Some(offset) = tensor_flat_offset(&borrow.shape, &index) else {
            trap(arena, ERR_ACCIPE_INVALID_INDEX);
        };
        match borrow.value_at(offset) {
            Some(value) => value_cell(arena, state, &value).1,
            None => match borrow.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, ERR_ACCIPE_INVALID_INDEX),
            },
        }
    })
}

/// Checked rank-one host projection without a temporary coordinate list.
///
/// # Safety
/// The arena is live and the handle names a registered tensor.
unsafe extern "C" fn tensor_get_rank1(arena: *const Arena, handle: i64, index: i64) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let tensor = tensor.borrow();
        let [extent] = tensor.shape.as_slice() else {
            trap(arena, ERR_ACCIPE_INVALID_INDEX);
        };
        if index < 0 || index >= *extent {
            trap(arena, ERR_ACCIPE_INVALID_INDEX);
        }
        let index =
            usize::try_from(index).unwrap_or_else(|_| trap(arena, ERR_ACCIPE_INVALID_INDEX));
        match tensor.value_at(index) {
            Some(value) => value_cell(arena, state, &value).1,
            None => match tensor.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, ERR_ACCIPE_INVALID_INDEX),
            },
        }
    })
}

/// Read one element by linear logical index, without building a coordinate list.
/// `value_at` retains view addressing, edge policies and device-to-host coherence.
///
/// # Safety
///
/// `arena` is the live run arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_index(arena: *const Arena, handle: i64, index: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let index = usize::try_from(index).unwrap_or_else(|_| trap(arena, ERR_INDEX_OUT_OF_BOUNDS));
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        match borrow.value_at(index) {
            Some(value) => value_cell(arena, state, &value).1,
            None => match borrow.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, ERR_INDEX_OUT_OF_BOUNDS),
            },
        }
    })
}

/// Read one element by coordinate list as an optional; malformed coordinate cells still fail,
/// while a wrong-rank or out-of-range coordinate returns `nil`.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_get_opt(arena: *const Arena, handle: i64, index: *mut List) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let index = shape_from_list(arena, index, ERR_ACCIPE_INVALID_INDEX);
    with_bridge(arena, move |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let value = {
            let borrow = tensor.borrow();
            let Some(offset) = tensor_flat_offset(&borrow.shape, &index) else {
                return 0;
            };
            borrow.value_at(offset)
        };
        let Some(value) = value else {
            if let Some(error) = tensor.borrow().take_residency_error() {
                fail_run(arena, state, &error);
            }
            return 0;
        };
        let (tag, bits) = value_cell(arena, state, &value);
        faber_rt_clif::__faber_clif_v1_opt_some(arena as *const Arena, tag, bits) as i64
    })
}

/// Write one element by coordinate list.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_set(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
    value_tag: i32,
    value_bits: i64,
) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let index = shape_from_list(arena, index, ERR_PONDE_INVALID_INDEX);
    with_bridge(arena, move |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let (offset, record_def) = {
            let borrow = tensor.borrow();
            let Some(offset) = tensor_flat_offset(&borrow.shape, &index) else {
                trap(arena, ERR_PONDE_INVALID_INDEX);
            };
            let def = if borrow.data.record_size().is_some() {
                match borrow.value_at(offset) {
                    Some(Value::Struct(def, _)) => Some(def),
                    _ => trap(arena, "device bridge record tensor cell"),
                }
            } else {
                None
            };
            (offset, def)
        };
        let value = if let Some(def) = record_def {
            if value_tag != abi::TAG_STRUCT as i32 {
                trap(arena, "device bridge record cell tag");
            }
            let Some(spec) = state.value_specs.record_cells.get(&def).cloned() else {
                trap(arena, "device bridge record cell layout");
            };
            record_tensor_struct_value(arena, state, &spec, value_bits)
        } else {
            cell_value(arena, state, value_tag, value_bits)
        };
        let borrow = tensor.borrow();
        if borrow.set_value_at(offset, value).is_none() {
            match borrow.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, ERR_PONDE_INVALID_INDEX),
            }
        }
    })
}

/// Scalar fill keeps dropped-result aliases live, while a bound result owns fresh storage.
/// Both writes and failures go through the same residency-aware cells as coordinate stores.
///
/// # Safety
///
/// `arena` and `handle` belong to the running bridge.
unsafe extern "C" fn tensor_fill(
    arena: *const Arena,
    handle: i64,
    value_tag: i32,
    value_bits: i64,
    copy: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let tensor = lookup_tensor(arena, state, handle);
        let value = cell_value(arena, state, value_tag, value_bits);
        let snapshot = tensor.borrow().clone();
        let count = snapshot
            .logical_len()
            .unwrap_or_else(|| trap(arena, "tensor fill input layout is invalid"));
        if copy != 0 {
            return match tensor_value_filled(
                value,
                snapshot.data.kind(),
                count,
                snapshot.shape,
                Span::default(),
            ) {
                Ok(Value::Tensor(filled)) => tensor_handle(state, &filled),
                Ok(_) => trap(arena, "tensor fill result carrier"),
                Err(error) => trap(arena, &error.message),
            };
        }
        for index in 0..count {
            if snapshot.set_value_at(index, value.clone()).is_none() {
                match snapshot.take_residency_error() {
                    Some(error) => fail_run(arena, state, &error),
                    None => trap(arena, "tensor fill receiver is a lazy edge view"),
                }
            }
        }
        handle
    })
}

/// Copy tensor cells into the destination's existing backing.
///
/// # Safety
///
/// `destination` and `source` are live tensor handles in the bridge registry.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_copy_into(arena: *const Arena, destination: i64, source: i64) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let destination = lookup_tensor(arena, state, destination);
        let source = lookup_tensor(arena, state, source);
        if Rc::ptr_eq(&destination, &source) {
            return;
        }
        let (source_shape, values) = {
            let source = source.borrow();
            let Some(values) = source.logical_values() else {
                match source.take_residency_error() {
                    Some(error) => fail_run(arena, state, &error),
                    None => trap(arena, "tensor copy into source layout"),
                }
            };
            (source.shape.clone(), values)
        };
        let destination = destination.borrow().clone();
        if destination.shape != source_shape {
            trap(arena, ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH);
        }
        for (index, value) in values.into_iter().enumerate() {
            if destination.set_value_at(index, value).is_none() {
                match destination.take_residency_error() {
                    Some(error) => fail_run(arena, state, &error),
                    None => trap(arena, "tensor copy into destination layout"),
                }
            }
        }
    })
}

/// Sum a tensor's logical cells using the scalar carrier expected by its element type.
///
/// # Safety
///
/// `handle` names a live tensor in the bridge registry.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_sum(arena: *const Arena, handle: i64, kind: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let kind = tensor_kind_from_code(arena, kind).unwrap_or(DenseKind::F64);
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        // Dense row-major float backings sum their plain binary64 series directly; every
        // other layout, and every declined read, keeps the boxed path unchanged.
        if matches!(kind, DenseKind::F32 | DenseKind::F64) {
            if let Some(count) = borrow.logical_len() {
                if let Some(values) = borrow.float_prefix(count) {
                    let total =
                        exact_f64_sum(&values).unwrap_or_else(|error| trap(arena, &error.message));
                    return i64::from_ne_bytes(total.to_bits().to_ne_bytes());
                }
            }
        }
        let Some(values) = borrow.logical_values() else {
            match borrow.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, "tensor logical layout is invalid"),
            }
        };
        match kind {
            DenseKind::F32 | DenseKind::F64 => {
                let total = radix_mir_values::exact_float_sum(values)
                    .unwrap_or_else(|error| trap(arena, &error.message));
                i64::from_ne_bytes(total.to_bits().to_ne_bytes())
            }
            DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => {
                let mut total = 0_i128;
                for value in values {
                    let Value::Int(value) = value else {
                        trap(arena, "tensor sum element type mismatch");
                    };
                    total = total.checked_add(i128::from(value)).unwrap_or_else(|| {
                        trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW)
                    });
                }
                i64::try_from(total).unwrap_or_else(|_| {
                    trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW)
                })
            }
            DenseKind::U64 => {
                let mut total = 0_u128;
                for value in values {
                    let Value::UInt(value) = value else {
                        trap(arena, "tensor sum element type mismatch");
                    };
                    total = total.checked_add(u128::from(value)).unwrap_or_else(|| {
                        trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW)
                    });
                }
                let total = u64::try_from(total).unwrap_or_else(|_| {
                    trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW)
                });
                i64::from_ne_bytes(total.to_ne_bytes())
            }
            DenseKind::Bool => trap(arena, "tensor sum requires numeric elements"),
        }
    })
}

/// Read the runtime rank without allocating a shape list.
///
/// # Safety
///
/// `handle` names a live tensor in the bridge registry.
unsafe extern "C" fn tensor_rank(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        lookup_tensor(arena, state, handle).borrow().shape.len() as i64
    })
}

/// Count the logical numeric cells exactly as SparseNonzeroCount on the runner does.
/// No representation conversion or per-coordinate runtime call is needed.
///
/// # Safety
///
/// `handle` names a live tensor in the bridge registry.
unsafe extern "C" fn sparse_nonzero_count(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        let Some(values) = borrow.logical_values() else {
            match borrow.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, "tensor logical layout is invalid"),
            }
        };
        values.iter().fold(0_i64, |count, value| {
            count
                + match value {
                    Value::Int(value) => i64::from(*value != 0),
                    Value::Float(value) => i64::from(*value != 0.0),
                    _ => trap(arena, "sparse nonzero-count element is not numeric"),
                }
        })
    })
}

/// Fold logical cells in runner order; identity is used only if the tensor is empty.
///
/// # Safety
///
/// `handle` names a live tensor; `identity` is null or a live optional float cell.
unsafe extern "C" fn tensor_extremum(
    arena: *const Arena,
    handle: i64,
    maximum: i32,
    identity: *const faber_rt_clif::Present,
) -> *const faber_rt_clif::Present {
    // SAFETY: the run's arena is live for the duration of the call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let tensor = tensor.borrow();
        let values =
            tensor
                .logical_values()
                .unwrap_or_else(|| match tensor.take_residency_error() {
                    Some(error) => fail_run(arena, state, &error),
                    None => trap(arena, "tensor logical layout is invalid"),
                });
        let mut values = values.iter();
        let Some(first) = values.next() else {
            return identity;
        };
        let mut result = value_as_float(arena, first);
        for value in values {
            let value = value_as_float(arena, value);
            result = if maximum != 0 {
                result.max(value)
            } else {
                result.min(value)
            };
        }
        faber_rt_clif::__faber_clif_v1_opt_some(
            arena,
            i32::try_from(abi::TAG_FLOAT).unwrap_or_else(|_| trap(arena, "invalid float cell tag")),
            i64::from_ne_bytes(result.to_bits().to_ne_bytes()),
        )
    })
}

/// One bridge lift operand: a broadcast scalar cell, or a tensor's owned logical data.
enum LiftOperand {
    Scalar(Value),
    Tensor { shape: Vec<i64>, values: Vec<Value> },
}

/// Read one lift operand cell: a tensor tag resolves through the registry, any
/// other cell is the scalar the generated code marshalled.
fn lift_operand(arena: &Arena, state: &mut BridgeState, tag: i32, bits: i64) -> LiftOperand {
    if tag == abi::TAG_TENSOR as i32 {
        let tensor = lookup_tensor(arena, state, bits);
        let borrow = tensor.borrow();
        let Some(values) = borrow.logical_values() else {
            drop(borrow);
            trap(arena, "tensor lift layout is invalid");
        };
        let shape = borrow.shape.clone();
        drop(borrow);
        return LiftOperand::Tensor { shape, values };
    }
    LiftOperand::Scalar(cell_value(arena, state, tag, bits))
}

/// Broadcast a tensor pair whose shapes differ by one leading axis (`[B, D]` with `[D]`).
///
/// The lower-rank operand repeats along the new axis, so the pair then has one shape. Equal shapes
/// and scalar operands pass through; any other unequal pair is the shape mismatch the caller traps.
fn rank_extend_pair(
    arena: &Arena,
    left: LiftOperand,
    right: LiftOperand,
) -> (LiftOperand, LiftOperand) {
    let (
        LiftOperand::Tensor {
            shape: left_shape,
            values: left_values,
        },
        LiftOperand::Tensor {
            shape: right_shape,
            values: right_values,
        },
    ) = (&left, &right)
    else {
        return (left, right);
    };
    if left_shape == right_shape {
        return (left, right);
    }
    let left_higher = left_shape.len() >= right_shape.len();
    let (higher_shape, lower_shape, lower_values) = if left_higher {
        (left_shape, right_shape, right_values)
    } else {
        (right_shape, left_shape, left_values)
    };
    if higher_shape.len() != lower_shape.len() + 1 || lower_shape[..] != higher_shape[1..] {
        trap(arena, "tensor method shape mismatch");
    }
    let count = if left_higher {
        left_values.len()
    } else {
        right_values.len()
    };
    if lower_values.is_empty() && count != 0 {
        trap(arena, "tensor method shape mismatch");
    }
    let expanded = LiftOperand::Tensor {
        shape: higher_shape.clone(),
        values: (0..count)
            .map(|index| lower_values[index % lower_values.len()].clone())
            .collect(),
    };
    if left_higher {
        (left, expanded)
    } else {
        (expanded, right)
    }
}

/// One operand's float series; an integer scalar or cell converts by value.
fn lift_floats(arena: &Arena, operand: &LiftOperand, count: usize) -> Vec<f64> {
    match operand {
        LiftOperand::Scalar(value) => vec![value_as_float(arena, value); count],
        LiftOperand::Tensor { values, .. } => values
            .iter()
            .map(|value| value_as_float(arena, value))
            .collect(),
    }
}

/// One runner numeric value as its float form.
#[allow(clippy::cast_precision_loss)]
fn value_as_float(arena: &Arena, value: &Value) -> f64 {
    match value {
        Value::Float(float) => *float,
        Value::Int(bits) => *bits as f64,
        Value::UInt(bits) => *bits as f64,
        _ => trap(arena, "tensor lift element type mismatch"),
    }
}

/// One runner value as its boolean form; mask logic traps on any other cell.
fn value_as_bool(arena: &Arena, value: &Value) -> bool {
    match value {
        Value::Bool(flag) => *flag,
        _ => trap(arena, "tensor logic element type mismatch"),
    }
}

/// One operand's exact integer series.
fn lift_ints(arena: &Arena, operand: &LiftOperand, count: usize) -> Vec<i128> {
    match operand {
        LiftOperand::Scalar(value) => vec![value_as_int(arena, value); count],
        LiftOperand::Tensor { values, .. } => values
            .iter()
            .map(|value| value_as_int(arena, value))
            .collect(),
    }
}

/// One runner numeric value as its exact integer form.
fn value_as_int(arena: &Arena, value: &Value) -> i128 {
    match value {
        Value::Int(bits) => i128::from(*bits),
        Value::UInt(bits) => i128::from(*bits),
        _ => trap(arena, "tensor lift element type mismatch"),
    }
}

/// Round a binary significand right to nearest, with ties to even.
fn round_shift_right_even(value: u64, shift: u32) -> u64 {
    let retained = value >> shift;
    let remainder_mask = (1_u64 << shift) - 1;
    let remainder = value & remainder_mask;
    let halfway = 1_u64 << (shift - 1);
    retained + u64::from(remainder > halfway || (remainder == halfway && retained & 1 != 0))
}

/// Convert a binary64 value to binary32 using its bit layout rather than a narrowing cast.
fn f64_to_f32_bits(value: f64) -> u32 {
    let bits = value.to_bits();
    let sign = if bits >> 63 == 0 { 0 } else { 0x8000_0000 };
    let exponent_bits = (bits >> 52) & 0x7ff;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    if exponent_bits == 0x7ff {
        let payload = u32::try_from(fraction >> 29).unwrap_or_default();
        return sign
            | if fraction == 0 {
                0x7f80_0000
            } else {
                0x7fc0_0000 | payload
            };
    }
    if exponent_bits == 0 {
        return sign;
    }

    let mut exponent = i64::from(u32::try_from(exponent_bits).unwrap_or_default()) - 1023;
    let significand = (1_u64 << 52) | fraction;
    if exponent >= -126 {
        let mut rounded = round_shift_right_even(significand, 29);
        if rounded == 1_u64 << 24 {
            rounded >>= 1;
            exponent += 1;
        }
        if exponent > 127 {
            return sign | 0x7f80_0000;
        }
        let encoded_exponent = u32::try_from(exponent + 127).unwrap_or_default() << 23;
        let encoded_fraction = u32::try_from(rounded - (1_u64 << 23)).unwrap_or_default();
        sign | encoded_exponent | encoded_fraction
    } else if exponent < -150 {
        sign
    } else {
        let shift = u32::try_from(-(exponent + 97)).unwrap_or_default();
        let rounded = round_shift_right_even(significand, shift);
        sign | u32::try_from(rounded).unwrap_or_default()
    }
}

/// Narrow a binary64 carrier to its nearest-even binary32 value without `as`.
fn narrow_f64(value: f64) -> f32 {
    f32::from_bits(f64_to_f32_bits(value))
}

/// Build one result cell value under the result kind, applying the store width.
#[allow(clippy::cast_precision_loss)]
fn lift_result_value(arena: &Arena, kind: i64, float: Option<f64>, int: Option<i128>) -> Value {
    let overflow =
        move || -> ! { trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW) };
    let exact = || int.unwrap_or_else(|| overflow());
    match kind {
        device::DENSE_KIND_F32 | device::DENSE_KIND_F64 => {
            let value = float.or_else(|| int.map(|wide| wide as f64));
            let value = value.unwrap_or_else(|| trap(arena, "tensor lift element type mismatch"));
            let value = if kind == device::DENSE_KIND_F32 {
                f64::from(narrow_f64(value))
            } else {
                value
            };
            Value::Float(value)
        }
        device::TENSOR_KIND_I8
        | device::TENSOR_KIND_I16
        | device::TENSOR_KIND_U16
        | device::DENSE_KIND_U8
        | device::DENSE_KIND_U32
        | device::DENSE_KIND_U64
        | device::DENSE_KIND_I32
        | device::DENSE_KIND_I64 => {
            let (low, high, name) = match kind {
                device::TENSOR_KIND_I8 => (i128::from(i8::MIN), i128::from(i8::MAX), "i8"),
                device::TENSOR_KIND_I16 => (i128::from(i16::MIN), i128::from(i16::MAX), "i16"),
                device::TENSOR_KIND_U16 => (0, i128::from(u16::MAX), "u16"),
                device::DENSE_KIND_U8 => (0, i128::from(u8::MAX), "u8"),
                device::DENSE_KIND_U32 => (0, i128::from(u32::MAX), "u32"),
                device::DENSE_KIND_U64 => (0, i128::from(u64::MAX), "u64"),
                device::DENSE_KIND_I32 => (i128::from(i32::MIN), i128::from(i32::MAX), "i32"),
                device::DENSE_KIND_I64 => (i128::from(i64::MIN), i128::from(i64::MAX), "i64"),
                _ => trap(arena, "tensor lift element type mismatch"),
            };
            let value = exact();
            // WHY: the declared width applies at this finished-cell store and only here, so
            // a value outside the slot reports the store identity naming the slot's type
            // (unary minus over u8 lanes traps as `-200 does not fit in `u8``), while the
            // exact envelope itself was already checked by the widening arithmetic.
            if !(low..=high).contains(&value) {
                trap(
                    arena,
                    &format!("{value} does not fit in `{name}` (tensor element)"),
                );
            }
            if kind == device::DENSE_KIND_U64 {
                Value::UInt(u64::try_from(value).unwrap_or_else(|_| overflow()))
            } else {
                Value::Int(i64::try_from(value).unwrap_or_else(|_| overflow()))
            }
        }
        _ => trap(arena, "tensor lift element type mismatch"),
    }
}

/// Apply a unary math or activation operation and preserve the tensor's declared backing kind.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; `handle` names a registered tensor.
#[allow(clippy::cast_precision_loss)]
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_map(arena: *const Arena, handle: i64, op: i64, kind: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    if op == 104 {
        return tensor_convert_integer(arena, handle, kind);
    }
    let output_kind = tensor_kind_from_code(arena, kind);
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[handle]);
        let source = lookup_tensor(arena, state, handle);
        let (shape, values) = {
            let source = source.borrow();
            let values = source
                .logical_values()
                .unwrap_or_else(|| trap(arena, "tensor unary layout is invalid"));
            (source.shape.clone(), values)
        };
        let mapped = values
            .into_iter()
            .map(|value| {
                let result = match (op, value) {
                    (0, Value::Float(value)) => Value::Float(value.abs()),
                    (0, Value::Int(value)) if output_kind == Some(DenseKind::U64) => {
                        Value::UInt(value.unsigned_abs())
                    }
                    (0, Value::Int(value)) => Value::Int(
                        value
                            .checked_abs()
                            .unwrap_or_else(|| trap(arena, "integer overflow")),
                    ),
                    (0, Value::UInt(value)) => Value::UInt(value),
                    (100, Value::Float(value)) => Value::Float(value.max(0.0)),
                    (100, Value::Int(value)) => Value::Int(value.max(0)),
                    (101, Value::Float(value)) => {
                        let alpha = (2.0 / std::f64::consts::PI).sqrt();
                        let beta = 0.044_715;
                        Value::Float(
                            0.5 * value
                                * (1.0 + (alpha * (value + beta * (value * value * value))).tanh()),
                        )
                    }
                    (103, Value::Float(value)) => {
                        let result = value.exp();
                        if !result.is_finite() {
                            trap(arena, "tensor exp overflow");
                        }
                        Value::Float(result)
                    }
                    (102, Value::Float(value)) => Value::Float(value),
                    (102, Value::Int(value)) => Value::Float(value as f64),
                    (102, Value::UInt(value)) => Value::Float(value as f64),
                    (op @ 1..=21, Value::Float(value)) => {
                        let result = match op {
                            1 => value.sqrt(),
                            2 => value.cbrt(),
                            3 => value.exp(),
                            4 => value.ln(),
                            5 => value.log10(),
                            6 => value.sin(),
                            7 => value.cos(),
                            8 => value.tan(),
                            9 => value.asin(),
                            10 => value.acos(),
                            11 => value.atan(),
                            12 => value.sinh(),
                            13 => value.cosh(),
                            14 => value.tanh(),
                            15 => value.asinh(),
                            16 => value.acosh(),
                            17 => value.atanh(),
                            18 => value.exp2(),
                            19 => value.log2(),
                            20 => value.exp_m1(),
                            _ => value.ln_1p(),
                        };
                        Value::Float(result)
                    }
                    _ => trap(arena, "tensor unary element type mismatch"),
                };
                match (output_kind, result) {
                    (Some(DenseKind::F32), Value::Float(value)) if !matches!(op, 101 | 103) => {
                        Value::Float(f64::from(narrow_f64(value)))
                    }
                    (Some(DenseKind::U32), Value::Int(value)) if value >= 0 => {
                        Value::UInt(u64::from(
                            u32::try_from(value)
                                .unwrap_or_else(|_| trap(arena, "integer overflow")),
                        ))
                    }
                    (Some(DenseKind::U64), Value::Int(value)) if value >= 0 => Value::UInt(
                        u64::try_from(value).unwrap_or_else(|_| trap(arena, "integer overflow")),
                    ),
                    (_, result) => result,
                }
            })
            .collect::<Vec<_>>();
        match tensor_value_kind(mapped, output_kind, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor unary result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Elementwise binary tensor math over two equal-shape tensor handles:
/// `(left handle, right handle, op, kind) -> handle`. Op 0 is atan2 (`left`
/// carries `y`, `right` carries `x`) and op 1 is hypot. Each element pair
/// computes in binary64, a binary32 result kind narrows per element as the
/// unary bridge does, and a shape mismatch or a non-float cell traps.
unsafe extern "C" fn tensor_map2(
    arena: *const Arena,
    left_handle: i64,
    right_handle: i64,
    op: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let output_kind = tensor_kind_from_code(arena, kind);
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[left_handle, right_handle]);
        let left = lookup_tensor(arena, state, left_handle);
        let right = lookup_tensor(arena, state, right_handle);
        let (shape, ys) = {
            let left = left.borrow();
            let values = left
                .logical_values()
                .unwrap_or_else(|| trap(arena, "tensor binary layout is invalid"));
            (left.shape.clone(), values)
        };
        let xs = {
            let right = right.borrow();
            if right.shape != shape {
                trap(arena, "tensor binary operand shapes differ");
            }
            right
                .logical_values()
                .unwrap_or_else(|| trap(arena, "tensor binary layout is invalid"))
        };
        let mapped = ys
            .into_iter()
            .zip(xs)
            .map(|(y, x)| {
                let (Value::Float(y), Value::Float(x)) = (y, x) else {
                    trap(arena, "tensor binary element type mismatch");
                };
                let result = match op {
                    0 => y.atan2(x),
                    1 => y.hypot(x),
                    _ => trap(arena, "tensor binary operator"),
                };
                match output_kind {
                    Some(DenseKind::F32) => Value::Float(f64::from(narrow_f64(result))),
                    _ => Value::Float(result),
                }
            })
            .collect::<Vec<_>>();
        match tensor_value_kind(mapped, output_kind, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor binary result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// One integer-tensor conversion cell, or the message op 104 would trap with. Checked
/// narrowing records that message instead of trapping; the trapping conversion calls the same
/// rules so both routes word an out-of-range cell identically.
fn convert_integer_cell(
    value: Value,
    width: radix_types::NumericWidth,
    low: i128,
    high: i128,
) -> Result<Value, String> {
    use radix_types::NumericWidth;
    let (exact, source_kind) = match value {
        Value::Int(v) => (i128::from(v), "numerus"),
        Value::UInt(v) => (i128::from(v), "numerus"),
        Value::Float(v) => {
            let rounded = v.trunc();
            if !rounded.is_finite() {
                return Err(radix_runtime_contract::trap::text::conversion_out_of_range(
                    "fractus", "numerus",
                ));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let exact = if width == NumericWidth::U64 {
                if !(0.0..18_446_744_073_709_551_616.0).contains(&rounded) {
                    return Err(radix_runtime_contract::trap::text::conversion_out_of_range(
                        "fractus", "numerus",
                    ));
                }
                i128::from(rounded as u64)
            } else {
                if !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&rounded) {
                    return Err(radix_runtime_contract::trap::text::conversion_out_of_range(
                        "fractus", "numerus",
                    ));
                }
                i128::from(rounded as i64)
            };
            (exact, "fractus")
        }
        _ => return Err("tensor unary element type mismatch".to_owned()),
    };
    if !(low..=high).contains(&exact) {
        return Err(radix_runtime_contract::trap::text::conversion_out_of_range(
            source_kind,
            "numerus",
        ));
    }
    if width == NumericWidth::U64 {
        u64::try_from(exact)
            .map(Value::UInt)
            .map_err(|_| "integer tensor conversion unsigned carrier".to_owned())
    } else {
        i64::try_from(exact)
            .map(Value::Int)
            .map_err(|_| "integer tensor conversion signed carrier".to_owned())
    }
}

/// Explicit elementwise numeric conversion to a trapping fixed-width integer tensor.
/// Widening, float-to-int truncation, and checked narrowing follow the scalar rules:
/// non-finite floats and out-of-range cells trap rather than wrapping or saturating.
fn tensor_convert_integer(arena: &Arena, handle: i64, code: i64) -> i64 {
    use radix_types::NumericWidth;
    let width = match code {
        device::TENSOR_KIND_I8 => NumericWidth::I8,
        device::TENSOR_KIND_I16 => NumericWidth::I16,
        device::TENSOR_KIND_U16 => NumericWidth::U16,
        device::DENSE_KIND_I32 => NumericWidth::I32,
        device::DENSE_KIND_I64 => NumericWidth::I64,
        device::DENSE_KIND_U8 => NumericWidth::U8,
        device::DENSE_KIND_U32 => NumericWidth::U32,
        device::DENSE_KIND_U64 => NumericWidth::U64,
        _ => trap(arena, "integer tensor conversion kind"),
    };
    let (low, high) = width
        .integer_range()
        .unwrap_or_else(|| trap(arena, "integer tensor conversion kind"));
    let output_kind = kind_from_code(arena, code);
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[handle]);
        let source = lookup_tensor(arena, state, handle);
        let (shape, values) = {
            let source = source.borrow();
            let values = source
                .logical_values()
                .unwrap_or_else(|| trap(arena, "tensor unary layout is invalid"));
            (source.shape.clone(), values)
        };
        let converted = values
            .into_iter()
            .map(|value| {
                convert_integer_cell(value, width, low, high)
                    .unwrap_or_else(|message| trap(arena, &message))
            })
            .collect::<Vec<_>>();
        match tensor_value_kind(converted, Some(output_kind), shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor unary result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Narrow an integer tensor under a new target kind, reporting the first cell that does not fit
/// instead of trapping: `(handle, element kind code) -> handle`. A fitting tensor returns its
/// fresh handle; an out-of-range cell returns the zero handle and records the message op 104
/// would trap with for [`tensor_narrow_failure`].
///
/// # Safety
///
/// `handle` names a tensor in the bridge registry for the call.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_narrow_checked(arena: *const Arena, handle: i64, code: i64) -> i64 {
    use radix_types::NumericWidth;
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let width = match code {
        device::TENSOR_KIND_I8 => NumericWidth::I8,
        device::TENSOR_KIND_I16 => NumericWidth::I16,
        device::TENSOR_KIND_U16 => NumericWidth::U16,
        device::DENSE_KIND_I32 => NumericWidth::I32,
        device::DENSE_KIND_I64 => NumericWidth::I64,
        device::DENSE_KIND_U8 => NumericWidth::U8,
        device::DENSE_KIND_U32 => NumericWidth::U32,
        device::DENSE_KIND_U64 => NumericWidth::U64,
        _ => trap(arena, "integer tensor conversion kind"),
    };
    let (low, high) = width
        .integer_range()
        .unwrap_or_else(|| trap(arena, "integer tensor conversion kind"));
    let output_kind = kind_from_code(arena, code);
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[handle]);
        let source = lookup_tensor(arena, state, handle);
        let (shape, values) = {
            let source = source.borrow();
            let values = source
                .logical_values()
                .unwrap_or_else(|| trap(arena, "tensor unary layout is invalid"));
            (source.shape.clone(), values)
        };
        let mut converted = Vec::with_capacity(values.len());
        for value in values {
            match convert_integer_cell(value, width, low, high) {
                Ok(value) => converted.push(value),
                Err(message) => {
                    state.narrow_failure = Some(message);
                    return 0;
                }
            }
        }
        match tensor_value_kind(converted, Some(output_kind), shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor unary result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// The interpreter's wording of the latest checked integer narrowing's out-of-range cell.
unsafe extern "C" fn tensor_narrow_failure(arena: *const Arena) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let message = state.narrow_failure.take().unwrap_or_default();
        text_cell(message.as_bytes())
    })
}

/// Publish cells whose result-width policy has already been applied by `lift_result_value`.
/// F32 cells can be packed directly: asking `from_values_exact` to prove them again adds
/// a full scan, while keeping an inexact result boxed would violate the declared width.
fn lift_result_tensor(arena: &Arena, data: Vec<Value>, kind: DenseKind, shape: Vec<i64>) -> Tensor {
    if kind == DenseKind::F32 {
        let values = data
            .into_iter()
            .map(|value| match value {
                Value::Float(value) => narrow_f64(value),
                _ => trap(arena, "tensor lift element type mismatch"),
            })
            .collect();
        let tensor = TensorValue::try_contiguous_typed(
            radix_mir_values::dense::DenseStorage::F32(values),
            shape,
        )
        .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
        return Rc::new(RefCell::new(tensor));
    }
    match tensor_value_kind(data, Some(kind), shape, Span::default()) {
        Ok(Value::Tensor(tensor)) => tensor,
        Ok(_) => trap(arena, "tensor lift result carrier"),
        Err(error) => trap(arena, &error.message),
    }
}

/// Store an integer tensor under a declared element policy. The source remains unchanged;
/// every finished cell is checked before fresh backing is published to generated code.
///
/// # Safety
///
/// `arena` is live; `suffix` points to `length` bytes in the generated image.
unsafe extern "C" fn tensor_store(
    arena: *const Arena,
    handle: i64,
    code: i64,
    suffix: *const u8,
    length: i64,
) -> i64 {
    // SAFETY: the generated caller owns the arena and the static suffix bytes for this call.
    let arena = unsafe { &*arena };
    // SAFETY: the emitter supplies the exact length of its static suffix data.
    let suffix = unsafe { std::slice::from_raw_parts(suffix, length as usize) };
    let suffix = String::from_utf8_lossy(suffix);
    use radix_types::NumericWidth;
    let width = match code {
        device::TENSOR_KIND_I8 => NumericWidth::I8,
        device::TENSOR_KIND_I16 => NumericWidth::I16,
        device::TENSOR_KIND_U16 => NumericWidth::U16,
        device::DENSE_KIND_I32 => NumericWidth::I32,
        device::DENSE_KIND_I64 => NumericWidth::I64,
        device::DENSE_KIND_U8 => NumericWidth::U8,
        device::DENSE_KIND_U32 => NumericWidth::U32,
        device::DENSE_KIND_U64 => NumericWidth::U64,
        _ => trap(arena, "integer tensor store kind"),
    };
    let (low, high) = width
        .integer_range()
        .unwrap_or_else(|| trap(arena, "integer tensor store kind"));
    let kind = kind_from_code(arena, code);
    with_bridge(arena, |state| {
        let source = lookup_tensor(arena, state, handle);
        let source = source.borrow();
        let Some(values) = source.logical_values() else {
            match source.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, "tensor logical layout is invalid"),
            }
        };
        let shape = source.shape.clone();
        drop(source);
        let data = values
            .into_iter()
            .map(|value| {
                let exact = value_as_int(arena, &value);
                if !(low..=high).contains(&exact) {
                    trap(arena, &format!("{exact}{suffix}"));
                }
                if width == NumericWidth::U64 {
                    Value::UInt(
                        u64::try_from(exact).unwrap_or_else(|_| {
                            trap(arena, "integer tensor store unsigned carrier")
                        }),
                    )
                } else {
                    Value::Int(
                        i64::try_from(exact)
                            .unwrap_or_else(|_| trap(arena, "integer tensor store signed carrier")),
                    )
                }
            })
            .collect();
        collect_if_due(arena, state, &[handle]);
        match tensor_value_kind(data, Some(kind), shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "integer tensor store result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Tensor methods compute in binary64, then round binary32 result cells; explicit lifted
/// operators apply the same result-width rule. Keep this separate from existing lift paths so
/// their packing and hot loops are unchanged.
///
/// # Safety
/// `arena` is live and tensor-tagged operands are registered bridge handles.
unsafe extern "C" fn tensor_method(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    if !matches!(kind, device::DENSE_KIND_F32 | device::DENSE_KIND_F64) {
        // SAFETY: the method's operands obey the identical lift ABI.
        return unsafe {
            if op <= 2 {
                tensor_lift(arena, op, left_tag, left_bits, right_tag, right_bits, kind)
            } else {
                tensor_arithmetic(arena, op, left_tag, left_bits, right_tag, right_bits, kind)
            }
        };
    }
    // SAFETY: the generated caller owns the live arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[left_bits, right_bits]);
        if let Some(handle) = dense_float_method(
            arena, state, op, left_tag, left_bits, right_tag, right_bits, kind,
        ) {
            return handle;
        }
        let left = lift_operand(arena, state, left_tag, left_bits);
        let right = if op == 5 {
            LiftOperand::Scalar(Value::Float(0.0))
        } else {
            lift_operand(arena, state, right_tag, right_bits)
        };
        let (left, right) = rank_extend_pair(arena, left, right);
        let shape = match (&left, &right) {
            (LiftOperand::Tensor { shape: left, .. }, LiftOperand::Tensor { shape: right, .. }) => {
                if left != right {
                    trap(arena, "tensor method shape mismatch");
                }
                left.clone()
            }
            (LiftOperand::Tensor { shape, .. }, _) | (_, LiftOperand::Tensor { shape, .. }) => {
                shape.clone()
            }
            _ => trap(arena, "tensor method has no tensor operand"),
        };
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, "tensor method shape is invalid"));
        let left = lift_floats(arena, &left, count);
        let right = lift_floats(arena, &right, count);
        let data = left
            .into_iter()
            .zip(right)
            .map(|(left, right)| {
                let value = match op {
                    0 => left + right,
                    1 => left - right,
                    2 => left * right,
                    3 => left / right,
                    5 => -left,
                    _ => trap(arena, "tensor method operator"),
                };
                let value = if kind == device::DENSE_KIND_F32 {
                    f64::from(narrow_f64(value))
                } else {
                    value
                };
                Value::Float(value)
            })
            .collect();
        match tensor_value_kind(
            data,
            Some(kind_from_code(arena, kind)),
            shape,
            Span::default(),
        ) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor method result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// One fast-path operand series: a borrowed tensor prefix or one broadcast scalar.
enum DenseFloatSeries {
    Tensor(Vec<f64>),
    Scalar(f64),
}

impl DenseFloatSeries {
    fn read(&self, index: usize) -> f64 {
        match self {
            Self::Tensor(values) => values[index],
            Self::Scalar(value) => *value,
        }
    }
}

/// The dense-float form of [`tensor_method`]: read each tensor operand's row-major float
/// prefix directly ([`TensorValue::float_prefix`]), apply the operator elementwise in
/// binary64, and store the result as typed dense storage — no boxed carriers cross the
/// bridge. The stored values, traps, and result carrier are exactly what the boxed path
/// produces: binary64 keeps the computed bits, binary32 narrows each result through
/// [`narrow_f64`] as [`lift_result_value`] does. `None` declines anything else — rank
/// broadcasts, shape mismatches, non-float, boxed, deferred, or short backings, failed
/// synchronizations, or unrepresentable shapes — and the caller keeps its boxed path, so
/// every such run behaves exactly as before.
fn dense_float_method(
    arena: &Arena,
    state: &mut BridgeState,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> Option<i64> {
    let result_kind = match kind {
        x if x == device::DENSE_KIND_F64 => DenseKind::F64,
        x if x == device::DENSE_KIND_F32 => DenseKind::F32,
        _ => return None,
    };
    if !matches!(op, 0..=3 | 5) {
        return None;
    }
    let tensor_tag = abi::TAG_TENSOR as i32;
    let left_tensor = (left_tag == tensor_tag).then(|| lookup_tensor(arena, state, left_bits));
    // Negation carries a dummy scalar right operand; no tensor is lifted for it.
    let right_tensor = if op == 5 {
        None
    } else {
        (right_tag == tensor_tag).then(|| lookup_tensor(arena, state, right_bits))
    };
    let shape = match (&left_tensor, &right_tensor) {
        (Some(left), Some(right)) => {
            let left_shape = left.borrow().shape.clone();
            let right_shape = right.borrow().shape.clone();
            if left_shape != right_shape {
                // The boxed path decides between the rank broadcast and the mismatch trap.
                return None;
            }
            left_shape
        }
        (Some(left), None) => left.borrow().shape.clone(),
        (None, Some(right)) => right.borrow().shape.clone(),
        (None, None) => return None,
    };
    let count = tensor_shape_element_count(&shape)?;
    let left = match &left_tensor {
        Some(tensor) => DenseFloatSeries::Tensor(tensor.borrow().float_prefix(count)?),
        None => DenseFloatSeries::Scalar(value_as_float(
            arena,
            &cell_value(arena, state, left_tag, left_bits),
        )),
    };
    let right = match (&right_tensor, op) {
        (Some(tensor), _) => DenseFloatSeries::Tensor(tensor.borrow().float_prefix(count)?),
        (None, 5) => DenseFloatSeries::Scalar(0.0),
        (None, _) => DenseFloatSeries::Scalar(value_as_float(
            arena,
            &cell_value(arena, state, right_tag, right_bits),
        )),
    };
    let mut data = Vec::with_capacity(count);
    match op {
        0 => {
            for index in 0..count {
                data.push(left.read(index) + right.read(index));
            }
        }
        1 => {
            for index in 0..count {
                data.push(left.read(index) - right.read(index));
            }
        }
        2 => {
            for index in 0..count {
                data.push(left.read(index) * right.read(index));
            }
        }
        3 => {
            for index in 0..count {
                data.push(left.read(index) / right.read(index));
            }
        }
        _ => {
            for index in 0..count {
                data.push(-left.read(index));
            }
        }
    }
    let storage = match result_kind {
        DenseKind::F64 => DenseStorage::F64(data),
        DenseKind::F32 => DenseStorage::F32(data.into_iter().map(narrow_f64).collect()),
        _ => return None,
    };
    let tensor = TensorValue::try_contiguous_typed(storage, shape)?;
    Some(tensor_handle(state, &Rc::new(RefCell::new(tensor))))
}

/// Apply one floating operator to all cells after selecting it once for the whole lift.
/// Monomorphized operators keep division out of the existing add/subtract/multiply cell loops.
fn lift_float_values(
    arena: &Arena,
    kind_code: i64,
    left: &[f64],
    right: &[f64],
    count: usize,
    operator: impl Fn(f64, f64) -> f64,
) -> Vec<Value> {
    (0..count)
        .map(|index| {
            let value = operator(left[index], right[index]);
            lift_result_value(arena, kind_code, Some(value), None)
        })
        .collect()
}

/// Apply one elementwise operator over a tensor and a tensor or broadcast scalar:
/// (op, left tag, left bits, right tag, right bits, result element kind) -> handle.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; tensor tags name registry tensors.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_lift(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let kind_code = kind;
    let kind = kind_from_code(arena, kind_code);
    if !matches!(op, 0..=3) || (op == 3 && !matches!(kind, DenseKind::F32 | DenseKind::F64)) {
        trap(arena, "device bridge tensor lift operator");
    }
    let op = op;
    with_bridge(arena, move |state| {
        let left = lift_operand(arena, state, left_tag, left_bits);
        let right = lift_operand(arena, state, right_tag, right_bits);
        let (shape, extra) = match (&left, &right) {
            (LiftOperand::Tensor { shape: left, .. }, LiftOperand::Tensor { shape: right, .. }) => {
                if left != right {
                    trap(arena, "tensor lift shape");
                }
                (left.clone(), vec![left_bits, right_bits])
            }
            (LiftOperand::Tensor { shape, .. }, LiftOperand::Scalar(_)) => {
                let extra = vec![left_bits];
                (shape.clone(), extra)
            }
            (LiftOperand::Scalar(_), LiftOperand::Tensor { shape, .. }) => {
                let extra = vec![right_bits];
                (shape.clone(), extra)
            }
            (LiftOperand::Scalar(_), LiftOperand::Scalar(_)) => {
                trap(arena, "device bridge tensor lift operands")
            }
        };
        let count: usize = shape
            .iter()
            .try_fold(1_usize, |count, extent| {
                usize::try_from(*extent)
                    .ok()
                    .and_then(|extent| count.checked_mul(extent))
            })
            .unwrap_or_else(|| trap(arena, "tensor element count overflows"));
        let float_domain = matches!(kind, DenseKind::F32 | DenseKind::F64)
            || float_lifted(&left)
            || float_lifted(&right);
        let data: Vec<Value> = if float_domain {
            let left = lift_floats(arena, &left, count);
            let right = lift_floats(arena, &right, count);
            match op {
                0 => lift_float_values(arena, kind_code, &left, &right, count, |a, b| a + b),
                1 => lift_float_values(arena, kind_code, &left, &right, count, |a, b| a - b),
                2 => lift_float_values(arena, kind_code, &left, &right, count, |a, b| a * b),
                _ => lift_float_values(arena, kind_code, &left, &right, count, |a, b| a / b),
            }
        } else {
            let overflow = || trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW);
            let left = lift_ints(arena, &left, count);
            let right = lift_ints(arena, &right, count);
            (0..count)
                .map(|index| {
                    let (a, b) = (left[index], right[index]);
                    let exact = match op {
                        0 => a.checked_add(b),
                        1 => a.checked_sub(b),
                        _ => a.checked_mul(b),
                    }
                    .unwrap_or_else(|| overflow());
                    lift_result_value(arena, kind_code, None, Some(exact))
                })
                .collect()
        };
        collect_if_due(arena, state, &extra);
        let tensor = lift_result_tensor(arena, data, kind, shape);
        tensor_handle(state, &tensor)
    })
}

/// Apply one elementwise operator over a tensor and a tensor or broadcast scalar:
/// (op, left tag, left bits, right tag, right bits, result element kind) -> handle.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; tensor tags name registry tensors.
unsafe extern "C" fn tensor_arithmetic(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let kind_code = kind;
    let kind = kind_from_code(arena, kind_code);
    if !matches!(op, 3..=20) {
        trap(arena, "device bridge tensor lift operator");
    }
    if matches!(op, 9 | 10) && !matches!(kind, DenseKind::F32 | DenseKind::F64) {
        trap(arena, "tensor math requires a floating element type");
    }
    with_bridge(arena, move |state| {
        let left = lift_operand(arena, state, left_tag, left_bits);
        let right = if matches!(op, 5 | 9 | 10 | 17) {
            LiftOperand::Scalar(Value::Int(0))
        } else {
            lift_operand(arena, state, right_tag, right_bits)
        };
        let (shape, count, extra) = match (&left, &right) {
            (
                LiftOperand::Tensor {
                    shape: left,
                    values: a,
                },
                LiftOperand::Tensor {
                    shape: right,
                    values: b,
                },
            ) => {
                if left != right {
                    trap(
                        arena,
                        &format!("tensor lift shapes {left:?} and {right:?} differ"),
                    );
                }
                if a.len() != b.len() {
                    trap(arena, "tensor lift backing-length mismatch");
                }
                (left.clone(), a.len(), vec![left_bits, right_bits])
            }
            (LiftOperand::Tensor { shape, values }, LiftOperand::Scalar(_)) => {
                (shape.clone(), values.len(), vec![left_bits])
            }
            (LiftOperand::Scalar(_), LiftOperand::Tensor { shape, values }) => {
                (shape.clone(), values.len(), vec![right_bits])
            }
            (LiftOperand::Scalar(_), LiftOperand::Scalar(_)) => {
                trap(arena, "tensor lift has no tensor operand")
            }
        };
        if matches!(op, 11..=20) {
            let left_values = lift_values(&left, count);
            let right_values = lift_values(&right, count);
            let data = (0..count)
                .map(|index| match op {
                    11 | 12 => {
                        let equal = left_values[index] == right_values[index];
                        Value::Bool(if op == 11 { equal } else { !equal })
                    }
                    // The interpreter's own ordered comparison, so NaN, signed and unsigned
                    // mixes and bit patterns order exactly as there.
                    13 | 14 | 15 | 16 => radix_mir_values::value::compare_values(
                        left_values[index].clone(),
                        right_values[index].clone(),
                        match op {
                            13 => radix_mir::MirBinOp::Lt,
                            14 => radix_mir::MirBinOp::Gt,
                            15 => radix_mir::MirBinOp::LtEq,
                            _ => radix_mir::MirBinOp::GtEq,
                        },
                        Span::default(),
                    )
                    .unwrap_or_else(|error| trap(arena, &error.message)),
                    17 => Value::Bool(!value_as_bool(arena, &left_values[index])),
                    18 => Value::Bool(
                        value_as_bool(arena, &left_values[index])
                            && value_as_bool(arena, &right_values[index]),
                    ),
                    19 => Value::Bool(
                        value_as_bool(arena, &left_values[index])
                            || value_as_bool(arena, &right_values[index]),
                    ),
                    // Coalescing fills each `none` cell of the left tensor with the right
                    // carrier, the interpreter's per-element `vel` verdict: only the none
                    // value is absent, every present carrier crosses unchanged.
                    20 => {
                        if matches!(left_values[index], Value::Nil) {
                            right_values[index].clone()
                        } else {
                            left_values[index].clone()
                        }
                    }
                    _ => trap(arena, "device bridge tensor lift operator"),
                })
                .collect();
            collect_if_due(arena, state, &extra);
            return match tensor_value_kind(data, Some(kind), shape, Span::default()) {
                Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
                Ok(_) => trap(arena, "tensor comparison result carrier"),
                Err(error) => trap(arena, &error.message),
            };
        }
        let float_domain = matches!(op, 9 | 10) || float_lifted(&left) || float_lifted(&right);
        // True division converts the operands directly, just like mixed float arithmetic.
        // In particular, keep the full unsigned magnitude without per-cell result wrappers.
        let data: Vec<Value> = if float_domain || op == 6 {
            let left = lift_floats(arena, &left, count);
            let right = lift_floats(arena, &right, count);
            (0..count)
                .map(|index| {
                    let (a, b) = (left[index], right[index]);
                    let value = match op {
                        3 | 6 => {
                            // Integer true division traps on zero; float division stays IEEE.
                            if !float_domain && b == 0.0 {
                                trap(arena, "integer division failed");
                            }
                            a / b
                        }
                        4 => {
                            let remainder = a % b;
                            if remainder == 0.0 {
                                0.0_f64.copysign(b)
                            } else if (remainder < 0.0) != (b < 0.0) {
                                remainder + b
                            } else {
                                remainder
                            }
                        }
                        5 => -a,
                        7 => tensor_float_extremum(a, b, true),
                        8 => tensor_float_extremum(a, b, false),
                        9 => a.sqrt(),
                        _ => a.cbrt(),
                    };
                    lift_result_value(arena, kind_code, Some(value), None)
                })
                .collect()
        } else {
            let overflow = || trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW);
            let left = lift_ints(arena, &left, count);
            let right = lift_ints(arena, &right, count);
            (0..count)
                .map(|index| {
                    let (a, b) = (left[index], right[index]);
                    if matches!(op, 3 | 4) && b == 0 {
                        trap(arena, "integer division failed");
                    }
                    let exact = match op {
                        3 | 4 => {
                            let quotient = a.checked_div(b).unwrap_or_else(&overflow);
                            let remainder = a.checked_rem(b).unwrap_or_else(&overflow);
                            let adjust = remainder != 0 && ((remainder < 0) != (b < 0));
                            if op == 3 {
                                quotient - i128::from(adjust)
                            } else if adjust {
                                remainder + b
                            } else {
                                remainder
                            }
                        }
                        5 => a.checked_neg().unwrap_or_else(&overflow),
                        7 => a.max(b),
                        _ => a.min(b),
                    };
                    lift_result_value(arena, kind_code, None, Some(exact))
                })
                .collect()
        };
        collect_if_due(arena, state, &extra);
        let tensor = lift_result_tensor(arena, data, kind, shape);
        tensor_handle(state, &tensor)
    })
}

/// Select tensor lanes by a boolean mask: (mask tag, mask bits, then tag, then bits,
/// else tag, else bits, result element kind) -> handle.
///
/// The mask is a `TAG_TENSOR` cell of boolean cells; each branch is a tensor of the
/// mask's shape or a broadcast scalar. Every lane of both branches is read before the
/// verdict chooses the stored cell, mirroring the eager interpreter lift: neither side
/// is skipped, and the result keeps the mask's shape under the declared element kind.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; tensor tags name registry tensors.
unsafe extern "C" fn tensor_select(
    arena: *const Arena,
    mask_tag: i32,
    mask_bits: i64,
    then_tag: i32,
    then_bits: i64,
    else_tag: i32,
    else_bits: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let kind = kind_from_code(arena, kind);
    with_bridge(arena, move |state| {
        let mask = lift_operand(arena, state, mask_tag, mask_bits);
        let then_operand = lift_operand(arena, state, then_tag, then_bits);
        let else_operand = lift_operand(arena, state, else_tag, else_bits);
        let LiftOperand::Tensor {
            shape,
            values: mask_values,
        } = &mask
        else {
            trap(arena, "device bridge tensor select mask");
        };
        let count = mask_values.len();
        let mut extra = vec![mask_bits];
        let then_values = select_branch(arena, &then_operand, shape, count, then_bits, &mut extra);
        let else_values = select_branch(arena, &else_operand, shape, count, else_bits, &mut extra);
        let data = (0..count)
            .map(|index| {
                if value_as_bool(arena, &mask_values[index]) {
                    then_values[index].clone()
                } else {
                    else_values[index].clone()
                }
            })
            .collect();
        collect_if_due(arena, state, &extra);
        let tensor = lift_result_tensor(arena, data, kind, shape.clone());
        tensor_handle(state, &tensor)
    })
}

/// IEEE extrema propagate NaN and choose +0 for maximum and -0 for minimum.
fn tensor_float_extremum(a: f64, b: f64, maximum: bool) -> f64 {
    if a.is_nan() || b.is_nan() {
        return a + b;
    }
    // Only signed-zero ties can distinguish the two equal operands. Inclusive ordering
    // keeps the left operand exactly when its sign is the preferred zero sign.
    let pick_left = if maximum {
        if a.is_sign_positive() { a >= b } else { a > b }
    } else if a.is_sign_negative() {
        a <= b
    } else {
        a < b
    };
    if pick_left { a } else { b }
}

fn lift_values(operand: &LiftOperand, count: usize) -> Vec<Value> {
    match operand {
        LiftOperand::Scalar(value) => vec![value.clone(); count],
        LiftOperand::Tensor { values, .. } => values.clone(),
    }
}

/// One select branch's lane cells: a tensor branch must share the mask's shape and
/// backing length, and a scalar branch broadcasts. A tensor branch's handle joins the
/// collect list, because only the call in progress names it.
fn select_branch(
    arena: &Arena,
    operand: &LiftOperand,
    shape: &[i64],
    count: usize,
    bits: i64,
    extra: &mut Vec<i64>,
) -> Vec<Value> {
    match operand {
        LiftOperand::Tensor {
            shape: branch_shape,
            values,
        } => {
            if branch_shape != shape {
                trap(
                    arena,
                    &format!("tensor select shapes {branch_shape:?} and {shape:?} differ"),
                );
            }
            if values.len() != count {
                trap(arena, "tensor select backing-length mismatch");
            }
            extra.push(bits);
            values.clone()
        }
        LiftOperand::Scalar(value) => vec![value.clone(); count],
    }
}

/// Whether a lift operand carries float values.
fn float_lifted(operand: &LiftOperand) -> bool {
    match operand {
        LiftOperand::Scalar(Value::Float(_)) => true,
        LiftOperand::Scalar(_) => false,
        LiftOperand::Tensor { values, .. } => values
            .first()
            .is_some_and(|value| matches!(value, Value::Float(_))),
    }
}

/// Multiply a rank-two tensor by a rank-two tensor or a vector in the
/// interpreter's i/k/j accumulation order: (left, right, result kind) -> handle.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; both handles name registry tensors.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_matmul(arena: *const Arena, left: i64, right: i64, kind: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let kind_code = kind;
    let kind = kind_from_code(arena, kind_code);
    with_bridge(arena, move |state| {
        let overflow =
            move || -> ! { trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW) };
        let left_tensor = lookup_tensor(arena, state, left);
        let right_tensor = lookup_tensor(arena, state, right);
        let (l_shape, r_shape, l_values, r_values) = {
            let left = left_tensor.borrow();
            let right = right_tensor.borrow();
            let Some(l_values) = left.logical_values() else {
                drop(left);
                drop(right);
                trap(arena, "tensor matmul layout is invalid");
            };
            let Some(r_values) = right.logical_values() else {
                trap(arena, "tensor matmul layout is invalid");
            };
            (left.shape.clone(), right.shape.clone(), l_values, r_values)
        };
        // The interpreter's batched rules: a rank-two-to-four receiver, an
        // argument whose batch axes are a receiver prefix (a vector only beside
        // rank two), and agreeing contracted extents.
        if !(2..=4).contains(&l_shape.len()) {
            trap(arena, "tensor matmul requires rank-2..4 tensor receiver");
        }
        let vector_rhs = r_shape.len() == 1 && l_shape.len() == 2;
        if !vector_rhs && !(2..=l_shape.len()).contains(&r_shape.len()) {
            trap(arena, "tensor matmul requires rank-2..4 tensor argument");
        }
        let left_batch = &l_shape[..l_shape.len() - 2];
        let right_batch: &[i64] = if vector_rhs {
            &[]
        } else {
            &r_shape[..r_shape.len() - 2]
        };
        if right_batch.len() > left_batch.len() || left_batch[..right_batch.len()] != *right_batch {
            trap(
                arena,
                radix_runtime_contract::tensor::ERR_MATMUL_BATCH_DIMENSION,
            );
        }
        let rows = l_shape[l_shape.len() - 2];
        let inner = l_shape[l_shape.len() - 1];
        let inner_right = if vector_rhs {
            r_shape[0]
        } else {
            r_shape[r_shape.len() - 2]
        };
        if inner != inner_right {
            trap(arena, "tensor matmul inner dimension mismatch");
        }
        let columns = if vector_rhs {
            1
        } else {
            r_shape[r_shape.len() - 1]
        };
        let matrices = left_batch
            .iter()
            .try_fold(1_i64, |count, extent| count.checked_mul(*extent))
            .unwrap_or_else(|| trap(arena, "tensor element count overflows"));
        // The right's batch axes are a prefix: its matrices broadcast across
        // the left's remaining trailing axes.
        let trailing_repeat = left_batch[right_batch.len()..]
            .iter()
            .try_fold(1_i64, |count, extent| count.checked_mul(*extent))
            .unwrap_or_else(|| trap(arena, "tensor element count overflows"));
        let (rows, inner, columns) = (rows.max(0), inner.max(0), columns.max(0));
        let matrix_cells = (rows * columns) as usize;
        let data: Vec<Value> = if matches!(kind, DenseKind::F32 | DenseKind::F64)
            || l_values
                .first()
                .is_some_and(|value| matches!(value, Value::Float(_)))
            || r_values
                .first()
                .is_some_and(|value| matches!(value, Value::Float(_)))
        {
            let a: Vec<f64> = l_values
                .iter()
                .map(|value| value_as_float(arena, value))
                .collect();
            let b: Vec<f64> = r_values
                .iter()
                .map(|value| value_as_float(arena, value))
                .collect();
            let left_stride = (rows * inner) as usize;
            let right_stride = if vector_rhs {
                inner as usize
            } else {
                (inner * columns) as usize
            };
            let mut out = Vec::with_capacity(matrix_cells * matrices as usize);
            for batch in 0..matrices {
                let left_base = batch as usize * left_stride;
                let rhs_batch = (batch / trailing_repeat.max(1)) as usize;
                let right_base = rhs_batch * right_stride;
                if right_base + right_stride > b.len() {
                    trap(arena, "tensor matmul inner dimension mismatch");
                }
                let mut cells = vec![0.0_f64; matrix_cells];
                for i in 0..rows {
                    for kk in 0..inner {
                        let factor = a[left_base + (i * inner + kk) as usize];
                        for j in 0..columns {
                            let rhs = if vector_rhs {
                                b[right_base + kk as usize]
                            } else {
                                b[right_base + (kk * columns + j) as usize]
                            };
                            cells[(i * columns + j) as usize] += factor * rhs;
                        }
                    }
                }
                out.extend(
                    cells
                        .into_iter()
                        .map(|value| lift_result_value(arena, kind_code, Some(value), None)),
                );
            }
            out
        } else if kind == DenseKind::U64 {
            let unsigned = |value: &Value| -> u128 {
                match value {
                    Value::UInt(bits) => u128::from(*bits),
                    Value::Int(bits) if *bits >= 0 => u128::try_from(*bits).unwrap_or_default(),
                    _ => trap(arena, "tensor matmul element type mismatch"),
                }
            };
            let a: Vec<u128> = l_values.iter().map(|value| unsigned(value)).collect();
            let b: Vec<u128> = r_values.iter().map(|value| unsigned(value)).collect();
            let left_stride = (rows * inner) as usize;
            let right_stride = if vector_rhs {
                inner as usize
            } else {
                (inner * columns) as usize
            };
            let mut out = Vec::with_capacity(matrix_cells * matrices as usize);
            for batch in 0..matrices {
                let left_base = batch as usize * left_stride;
                let rhs_batch = (batch / trailing_repeat.max(1)) as usize;
                let right_base = rhs_batch * right_stride;
                if right_base + right_stride > b.len() {
                    trap(arena, "tensor matmul inner dimension mismatch");
                }
                let mut cells = vec![0_u128; matrix_cells];
                for i in 0..rows {
                    for kk in 0..inner {
                        let factor = a[left_base + (i * inner + kk) as usize];
                        for j in 0..columns {
                            let rhs = if vector_rhs {
                                b[right_base + kk as usize]
                            } else {
                                b[right_base + (kk * columns + j) as usize]
                            };
                            let product = factor.checked_mul(rhs).unwrap_or_else(|| overflow());
                            let next = cells[(i * columns + j) as usize]
                                .checked_add(product)
                                .unwrap_or_else(|| overflow());
                            if next > u128::from(u64::MAX) {
                                overflow();
                            }
                            cells[(i * columns + j) as usize] = next;
                        }
                    }
                }
                out.extend(cells.into_iter().map(|value| Value::UInt(value as u64)));
            }
            out
        } else {
            let a: Vec<i128> = l_values
                .iter()
                .map(|value| value_as_int(arena, value))
                .collect();
            let b: Vec<i128> = r_values
                .iter()
                .map(|value| value_as_int(arena, value))
                .collect();
            let left_stride = (rows * inner) as usize;
            let right_stride = if vector_rhs {
                inner as usize
            } else {
                (inner * columns) as usize
            };
            let mut out = Vec::with_capacity(matrix_cells * matrices as usize);
            for batch in 0..matrices {
                let left_base = batch as usize * left_stride;
                let rhs_batch = (batch / trailing_repeat.max(1)) as usize;
                let right_base = rhs_batch * right_stride;
                if right_base + right_stride > b.len() {
                    trap(arena, "tensor matmul inner dimension mismatch");
                }
                let mut cells = vec![0_i128; matrix_cells];
                for i in 0..rows {
                    for kk in 0..inner {
                        let factor = a[left_base + (i * inner + kk) as usize];
                        for j in 0..columns {
                            let rhs = if vector_rhs {
                                b[right_base + kk as usize]
                            } else {
                                b[right_base + (kk * columns + j) as usize]
                            };
                            let product = factor.checked_mul(rhs).unwrap_or_else(|| overflow());
                            let next = cells[(i * columns + j) as usize]
                                .checked_add(product)
                                .unwrap_or_else(|| overflow());
                            if !(i128::from(i64::MIN)..=i128::from(i64::MAX)).contains(&next) {
                                overflow();
                            }
                            cells[(i * columns + j) as usize] = next;
                        }
                    }
                }
                out.extend(
                    cells
                        .into_iter()
                        .map(|exact| lift_result_value(arena, kind_code, None, Some(exact))),
                );
            }
            out
        };
        collect_if_due(arena, state, &[left, right]);
        let mut shape = left_batch.to_vec();
        if vector_rhs {
            shape.push(rows);
        } else {
            shape.push(rows);
            shape.push(columns);
        }
        let tensor = lift_result_tensor(arena, data, kind, shape);
        tensor_handle(state, &tensor)
    })
}

/// Deep-copy a bridge tensor through the value API and preserve any failed residency read.
fn duplicate_tensor_value(source: &Tensor) -> Result<Value, radix_mir_values::RunnerError> {
    let copied = Value::Tensor(Rc::clone(source)).deep_copy();
    if let Some(error) = source.borrow().take_residency_error() {
        return Err(error);
    }
    Ok(copied)
}

/// Compare tensor shape and all logical cells with value equality.
///
/// # Safety
///
/// Both handles name live tensors in the bridge registry.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_whole_eq(arena: *const Arena, left: i64, right: i64) -> i8 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let left = lookup_tensor(arena, state, left);
        let right = lookup_tensor(arena, state, right);
        let left_borrow = left.borrow();
        let right_borrow = right.borrow();
        if left_borrow.shape != right_borrow.shape {
            return 0;
        }
        let Some(left_values) = left_borrow.logical_values() else {
            match left_borrow.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, "tensor equality layout is invalid"),
            }
        };
        let Some(right_values) = right_borrow.logical_values() else {
            match right_borrow.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, "tensor equality layout is invalid"),
            }
        };
        i8::from(left_values == right_values)
    })
}

/// Deep-copy one tensor: (handle) -> handle. A `copy` binding is independent
/// storage, so writes through one name never cross the other.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; the handle names a registry tensor.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_duplicate(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, move |state| {
        let source = lookup_tensor(arena, state, handle);
        let copied =
            duplicate_tensor_value(&source).unwrap_or_else(|error| fail_run(arena, state, &error));
        let Value::Tensor(tensor) = copied else {
            trap(arena, "tensor duplicate result carrier");
        };
        collect_if_due(arena, state, &[handle]);
        tensor_handle(state, &tensor)
    })
}

/// Share storage without forcing a device-resident tensor back to the host.
///
/// # Safety
/// The arena, tensor handle, and integer shape list are live for the call.
unsafe extern "C" fn tensor_reshape(arena: *const Arena, handle: i64, shape: *mut List) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        use radix_runtime_contract::tensor::{ERR_FORMA_ELEMENT_COUNT, ERR_FORMA_RESHAPE_COUNT};
        collect_if_due(arena, state, &[handle]);
        let shape = shape_from_list(arena, shape, ERR_FORMA_RESHAPE_COUNT);
        let source = lookup_tensor(arena, state, handle);
        let source = source.borrow();
        let count = source
            .logical_len()
            .unwrap_or_else(|| trap(arena, "tensor reshape input layout is invalid"));
        match tensor_shape_element_count(&shape) {
            Some(expected) if expected == count => {}
            Some(_) => trap(arena, ERR_FORMA_ELEMENT_COUNT),
            None => trap(arena, ERR_ELEMENT_COUNT_OVERFLOW),
        }
        let view = source
            .reshaped_view(shape)
            .unwrap_or_else(|| trap(arena, "tensor reshape requires a layout-preserving view"));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Broadcast as a shared-storage view; no cells are copied or downloaded.
///
/// # Safety
/// The arena, tensor handle and shape list are live for the call.
unsafe extern "C" fn tensor_expand(arena: *const Arena, handle: i64, shape: *mut List) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let shape = shape_from_list(arena, shape, ERR_CREA_INVALID_SHAPE);
        let source = lookup_tensor(arena, state, handle);
        let view = source
            .borrow()
            .expanded_view(shape)
            .unwrap_or_else(|| trap(arena, "tensor expanded shape is incompatible with receiver"));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Shift a tensor's logical coordinate space as a lazy view: (handle, signed shift list) -> handle.
///
/// The result shares the receiver's storage and records the displacement in its own edge history,
/// like the runner's `tensor_shift`; nothing is copied or read here. Reads resolve the shift
/// against the receiver's extents, so an unresolved shift yields optional holes and a resolved one
/// maps through its policy. A displacement whose rank differs from the receiver's is the runner's
/// named rank failure.
///
/// # Safety
///
/// The arena, tensor handle and shift list are live for the call.
unsafe extern "C" fn tensor_shift(arena: *const Arena, handle: i64, shift: *mut List) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        // SAFETY: the caller keeps the shift list live for this call.
        let shift = unsafe { list_cells(arena, shift) }
            .into_iter()
            .map(|(tag, bits)| {
                if tag == abi::TAG_INT as i32 {
                    i128::from(bits)
                } else {
                    trap(arena, ERR_TENSOR_EDGE_RANK_MISMATCH);
                }
            })
            .collect::<Vec<_>>();
        let source = lookup_tensor(arena, state, handle);
        let mut view = source.borrow().clone();
        if shift.len() != view.shape.len() {
            trap(arena, ERR_TENSOR_EDGE_RANK_MISMATCH);
        }
        view.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(shift));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Resolve the newest unresolved shift under one built-in edge policy: (handle, policy) -> handle.
///
/// Policy codes are `0` clamp, `1` reflect and `2` wrap, the runner's built-in mapping set. The
/// view stays lazy: only its coordinate lookup changes, so storage and residency are shared with
/// the receiver exactly as an unresolved shift's are.
///
/// # Safety
///
/// The arena and tensor handle are live for the call.
unsafe extern "C" fn tensor_limes_builtin(arena: *const Arena, handle: i64, policy: i64) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    let policy = match policy {
        0 => BuiltinEdgePolicy::Clamp,
        1 => BuiltinEdgePolicy::Reflect,
        2 => BuiltinEdgePolicy::Wrap,
        _ => trap(arena, ERR_TENSOR_EDGE_POLICY_INVALID),
    };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let source = lookup_tensor(arena, state, handle);
        let mut view = source.borrow().clone();
        if !view.resolve_edge_shift(TensorEdgeResolution::Builtin(policy)) {
            trap(arena, ERR_TENSOR_EDGE_NOT_SHIFTED);
        }
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Transpose the last two axes as a shared-storage view, without a readback.
///
/// # Safety
/// The arena and tensor handle are live for the call.
unsafe extern "C" fn tensor_transpose(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let source = lookup_tensor(arena, state, handle);
        let source = source.borrow();
        let view = source
            .transposed_view()
            .unwrap_or_else(|| trap(arena, "tensor transpose view is invalid"));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Mean uses binary64 accumulation in logical order, including NaN for empty input.
///
/// # Safety
/// The arena and tensor handle are live for the call.
#[allow(clippy::cast_precision_loss)]
unsafe extern "C" fn tensor_mean(arena: *const Arena, handle: i64) -> f64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let source = lookup_tensor(arena, state, handle);
        let source = source.borrow();
        // Bulk logical reads synchronize once and avoid revalidating the layout per cell.
        // Noncontiguous views still follow their logical order, not backing order.
        let values =
            source
                .logical_values()
                .unwrap_or_else(|| match source.take_residency_error() {
                    Some(error) => fail_run(arena, state, &error),
                    None => trap(arena, "tensor logical layout is invalid"),
                });
        let mut sum = 0.0;
        for value in &values {
            sum += value_as_float(arena, value);
        }
        sum / values.len() as f64
    })
}

/// Materialize a view using the shared typed deep-copy path, not a boxed cell walk.
///
/// # Safety
/// The arena and tensor handle are live for the call.
unsafe extern "C" fn tensor_materialize(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena_ref = unsafe { &*arena };
    with_bridge(arena_ref, |state| {
        let source = lookup_tensor(arena_ref, state, handle);
        let source = source.borrow();
        if source.has_unresolved_edge_shift() {
            trap(
                arena_ref,
                "tensor materialize cannot escape unresolved shifted edges",
            );
        }
    });
    // SAFETY: the same live arena and registered tensor handle.
    unsafe { tensor_duplicate(arena, handle) }
}

/// Read a tensor's extents as a fresh list of integer cells, one per axis in axis order.
///
/// # Safety
///
/// `arena` is the run's live root arena and `handle` names a tensor in the bridge registry.
unsafe extern "C" fn tensor_shape(arena: *const Arena, handle: i64) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        for extent in &borrow.shape {
            // SAFETY: fresh live list handle.
            unsafe { push_cell(arena, list, abi::TAG_INT as i32, *extent) };
        }
        list
    })
}

fn reshape_tensor_view(tensor: &TensorValue, shape: Vec<i64>) -> Result<TensorValue, &'static str> {
    let count = tensor
        .logical_len()
        .ok_or("tensor reshape input layout is invalid")?;
    let requested = tensor_shape_element_count(&shape)
        .ok_or(radix_runtime_contract::tensor::ERR_ELEMENT_COUNT_OVERFLOW)?;
    if requested != count {
        return Err(radix_runtime_contract::tensor::ERR_FORMA_ELEMENT_COUNT);
    }
    tensor
        .reshaped_view(shape)
        .ok_or("tensor reshape requires a layout-preserving view")
}

/// Slice and optionally drop axes, preserving shared storage and residency.
///
/// # Safety
/// All five descriptor lists are live for this call; `handle` is a bridge tensor.
unsafe extern "C" fn tensor_slice_nd(
    arena: *const Arena,
    handle: i64,
    starts: *mut List,
    ends: *mut List,
    steps: *mut List,
    keeps: *mut List,
    inclusives: *mut List,
) -> i64 {
    // SAFETY: the running image owns this arena throughout the call.
    let arena = unsafe { &*arena };
    let starts = shape_from_list(arena, starts, ERR_ACCIPE_INVALID_INDEX);
    let ends = shape_from_list(arena, ends, ERR_ACCIPE_INVALID_INDEX);
    let steps = shape_from_list(arena, steps, ERR_ACCIPE_INVALID_INDEX);
    let keeps = view_flags(arena, keeps);
    let inclusives = view_flags(arena, inclusives);
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let tensor = lookup_tensor(arena, state, handle);
        let view = slice_tensor_view(
            &tensor.borrow(),
            &starts,
            &ends,
            &steps,
            &keeps,
            &inclusives,
        )
        .unwrap_or_else(|message| trap(arena, message));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// A storage-sharing window over axis zero: `[start, end)` stepped by `step`.
///
/// The generated caller has checked the bounds and the step; an empty window keeps the source
/// offset, so a window at the end of the axis reads nothing past the backing.
///
/// # Safety
/// `handle` is a bridge tensor and `arena` is the run's live root arena.
unsafe extern "C" fn tensor_slice(
    arena: *const Arena,
    handle: i64,
    start: i64,
    end: i64,
    step: i64,
) -> i64 {
    // SAFETY: the running image owns this arena throughout the call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        let rank = borrow.shape.len();
        if rank == 0 {
            trap(arena, "tensor slice requires rank at least one");
        }
        let (start, end) = if start == end { (0, 0) } else { (start, end) };
        let mut starts = vec![0; rank];
        let mut ends = borrow.shape.clone();
        let mut steps = vec![1; rank];
        starts[0] = start;
        ends[0] = end;
        steps[0] = step;
        let keeps = vec![true; rank];
        let inclusives = vec![false; rank];
        let view = slice_tensor_view(&borrow, &starts, &ends, &steps, &keeps, &inclusives)
            .unwrap_or_else(|message| trap(arena, message));
        drop(borrow);
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

fn view_flags(arena: &Arena, list: *mut List) -> Vec<bool> {
    // SAFETY: the image holds the descriptor list live throughout the call.
    unsafe { list_cells(arena, list) }
        .into_iter()
        .map(|(tag, bits)| {
            if i64::from(tag) != abi::TAG_BOOL {
                trap(arena, "bivalens list type mismatch");
            }
            bits != 0
        })
        .collect()
}

/// The runner's checked strided-view law, including axis drops and inclusive endpoints.
fn slice_tensor_view(
    tensor: &TensorValue,
    starts: &[i64],
    ends: &[i64],
    steps: &[i64],
    keeps: &[bool],
    inclusives: &[bool],
) -> Result<TensorValue, &'static str> {
    let rank = tensor.shape.len();
    if [
        starts.len(),
        ends.len(),
        steps.len(),
        keeps.len(),
        inclusives.len(),
    ]
    .iter()
    .any(|len| *len != rank)
    {
        return Err(ERR_ACCIPE_INVALID_INDEX);
    }
    let mut shape = Vec::with_capacity(rank);
    let mut strides = Vec::with_capacity(rank);
    let mut offset = tensor.offset;
    for axis in 0..rank {
        let step = steps[axis];
        let start = starts[axis];
        let end = ends[axis]
            .checked_add(i64::from(inclusives[axis]))
            .ok_or("tensor slice-nd shape overflow")?;
        if step < 1
            || start < 0
            || start > end
            || end > tensor.shape[axis]
            || (!keeps[axis] && start >= tensor.shape[axis])
        {
            return Err(ERR_ACCIPE_INVALID_INDEX);
        }
        let step_stride = isize::try_from(step).map_err(|_| "tensor slice-nd stride overflow")?;
        let axis_stride = tensor.strides[axis];
        let delta = isize::try_from(start)
            .map_err(|_| "tensor slice-nd offset overflow")?
            .checked_mul(axis_stride)
            .ok_or("tensor slice-nd stride overflow")?;
        offset = offset
            .checked_add(delta)
            .ok_or("tensor slice-nd offset overflow")?;
        if keeps[axis] {
            let extent = usize::try_from(end - start)
                .map_err(|_| "tensor slice-nd shape overflow")?
                .div_ceil(usize::try_from(step).map_err(|_| "tensor slice-nd shape overflow")?);
            shape.push(i64::try_from(extent).map_err(|_| "tensor slice-nd shape overflow")?);
            strides.push(
                axis_stride
                    .checked_mul(step_stride)
                    .ok_or("tensor slice-nd stride overflow")?,
            );
        }
    }
    tensor
        .logical_view(shape, strides, offset)
        .ok_or("tensor slice-nd view exceeds backing storage")
}

/// Read one axis extent.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_extent(arena: *const Arena, handle: i64, axis: i32) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        borrow
            .shape
            .get(usize::try_from(axis).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or_else(|| trap(arena, "tensor extent axis is out of range for the carrier"))
    })
}

/// Evaluate a serialized shape-check descriptor against tagged call arguments.
///
/// # Safety
///
/// `descriptor` is `length` readable bytes and `arguments` a live list handle.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_shape_check(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    arguments: *mut List,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let length = usize::try_from(length).unwrap_or(0);
    // SAFETY: the lowering emitted the descriptor as module data; it is readable
    // for the image's lifetime.
    let bytes = if descriptor.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(descriptor, length) }
    };
    let check = decode_shape_check(arena, bytes);
    with_bridge(arena, |state| {
        // SAFETY: caller holds the list live for the call.
        let arguments = unsafe { list_cells(arena, arguments) }
            .into_iter()
            .map(|(tag, bits)| shape_argument_value(arena, state, tag, bits))
            .collect::<Vec<_>>();
        for binding in &check.size_bindings {
            if let Err(error) =
                recoverable_shape_expression_value(&binding.witness, &arguments, Span::default())
            {
                return faber_rt_clif::text_from_utf8(arena, error.message.as_bytes()) as i64;
            }
        }
        for relation in &check.relations {
            let left = match recoverable_shape_expression_value(
                &relation.left,
                &arguments,
                Span::default(),
            ) {
                Ok(value) => value,
                Err(error) => {
                    return faber_rt_clif::text_from_utf8(arena, error.message.as_bytes()) as i64;
                }
            };
            let right = match recoverable_shape_expression_value(
                &relation.right,
                &arguments,
                Span::default(),
            ) {
                Ok(value) => value,
                Err(error) => {
                    return faber_rt_clif::text_from_utf8(arena, error.message.as_bytes()) as i64;
                }
            };
            if left != right {
                let message = format!("tensor runtime shape mismatch: {left} != {right}");
                return faber_rt_clif::text_from_utf8(arena, message.as_bytes()) as i64;
            }
        }
        0
    })
}

/// Evaluate one shape extent against the tagged call arguments and return it as `f64`.
///
/// The descriptor is a shape check with no relations and a single size binding; its witness is
/// the extent. The interpreter's `TensorShapeSize` returns the checked extent as a float, and an
/// invalid extent terminates the run with the same failure message.
///
/// # Safety
///
/// `arena` is the run's live root arena, `descriptor` is readable for `length` bytes (or null when
/// `length` is zero), and `arguments` is a live runtime list.
unsafe extern "C" fn tensor_shape_size(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    arguments: *mut List,
) -> f64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let length = usize::try_from(length).unwrap_or(0);
    // SAFETY: the lowering emitted the descriptor as module data; it is readable
    // for the image's lifetime.
    let bytes = if descriptor.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(descriptor, length) }
    };
    let check = decode_shape_check(arena, bytes);
    let Some(binding) = check.size_bindings.first() else {
        trap(arena, "device bridge shape descriptor");
    };
    with_bridge(arena, |state| {
        // SAFETY: caller holds the list live for the call.
        let arguments = unsafe { list_cells(arena, arguments) }
            .into_iter()
            .map(|(tag, bits)| shape_argument_value(arena, state, tag, bits))
            .collect::<Vec<_>>();
        match recoverable_shape_expression_value(&binding.witness, &arguments, Span::default()) {
            Ok(extent) => extent as f64,
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Decode the descriptor encoding of `radix_mir_clif::abi::encode_shape_check`.
fn decode_shape_check(arena: &Arena, bytes: &[u8]) -> MirShapeCheck {
    /// Read four little-endian bytes or trap on a short descriptor.
    fn u32_at(arena: &Arena, bytes: &[u8], at: &mut usize) -> u32 {
        let Some(word) = bytes.get(*at..*at + 4) else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 4;
        u32::from_le_bytes([word[0], word[1], word[2], word[3]])
    }
    /// Read eight little-endian bytes or trap on a short descriptor.
    fn u64_at(arena: &Arena, bytes: &[u8], at: &mut usize) -> u64 {
        let Some(word) = bytes.get(*at..*at + 8) else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 8;
        u64::from_le_bytes([
            word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
        ])
    }
    /// Read sixteen little-endian bytes or trap on a short descriptor.
    fn i128_at(arena: &Arena, bytes: &[u8], at: &mut usize) -> i128 {
        let Some(word) = bytes.get(*at..*at + 16) else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 16;
        i128::from_le_bytes([
            word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7], word[8],
            word[9], word[10], word[11], word[12], word[13], word[14], word[15],
        ])
    }
    /// Read one recursive extent expression.
    fn expr(arena: &Arena, bytes: &[u8], at: &mut usize) -> MirShapeExpr {
        let Some(opcode) = bytes.get(*at).copied() else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 1;
        match opcode {
            0 => MirShapeExpr::Literal(u64_at(arena, bytes, at)),
            1 => MirShapeExpr::ScalarArgument {
                argument: u32_at(arena, bytes, at),
            },
            2 => MirShapeExpr::TensorAxis {
                argument: u32_at(arena, bytes, at),
                axis: u32_at(arena, bytes, at),
            },
            3 => {
                let count = u32_at(arena, bytes, at) as usize;
                let factors = (0..count)
                    .map(|_| expr(arena, bytes, at))
                    .collect::<Vec<_>>();
                MirShapeExpr::Product(factors)
            }
            4 => MirShapeExpr::Affine {
                base: Box::new(expr(arena, bytes, at)),
                offset: i128_at(arena, bytes, at),
            },
            5 => MirShapeExpr::Divide {
                numerator: Box::new(expr(arena, bytes, at)),
                divisor: u64_at(arena, bytes, at),
            },
            _ => trap(arena, "device bridge shape descriptor"),
        }
    }
    let mut at = 0usize;
    let relations_count = u32_at(arena, bytes, &mut at);
    let bindings_count = u32_at(arena, bytes, &mut at);
    let mut relations = Vec::with_capacity(relations_count as usize);
    for _ in 0..relations_count {
        let left = expr(arena, bytes, &mut at);
        let right = expr(arena, bytes, &mut at);
        relations.push(MirShapeRelation { left, right });
    }
    let mut size_bindings = Vec::with_capacity(bindings_count as usize);
    for _ in 0..bindings_count {
        let parameter = u32_at(arena, bytes, &mut at);
        let witness = expr(arena, bytes, &mut at);
        size_bindings.push(MirShapeBinding { parameter, witness });
    }
    MirShapeCheck {
        relations,
        size_bindings,
    }
}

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
            .unwrap_or_else(|| trap(arena, "device bridge genus cell metadata"));
        return genus_struct_value(arena, spec, bits);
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
                let (tag, bits) = value_cell(arena, state, value);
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
            Err(error) => fail_run(arena, state, &error),
        };
        // A fresh runtime list from the live run arena.
        let results = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        for (index, value) in values.iter().enumerate() {
            if mutable_mask >> index & 1 == 1 {
                let (tag, bits) = value_cell(arena, state, value);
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
            fail_run(arena, state, &error);
        }
        let leftover = dispatcher.try_borrow_mut().ok().and_then(|mut dispatcher| {
            KernelDispatcher::deliver_faults(&mut *dispatcher)
                .ok()
                .flatten()
        });
        if let Some(reporter) = state.stats_reporter.clone() {
            let receipt = dispatcher
                .try_borrow()
                .map(|dispatcher| dispatcher.receipt())
                .unwrap_or_else(|_| trap(arena, "kernel dispatcher is busy"));
            let exit = if leftover.is_some() { 70 } else { 0 };
            emit_jit_device_stats(
                &reporter,
                &receipt,
                state.timing.as_ref(),
                exit,
                &state.build_phases,
            );
        }
        if let Some(fault) = state.blocks.take_carried().or(leftover) {
            trap(arena, &format!("unhandled kernel fault: {}", fault.text));
        }
    });
}

/// Build the JIT-host device artifact from the completed dispatcher snapshot. This reads only
/// host-side counters after the final flush, including GPU durations when statistics armed sampling.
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
        host_fresh_output_bytes: receipt.host_fresh_output_bytes,
        gpu_timing,
        span_avoidable: Vec::new(),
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
        for argument in state.args.clone() {
            let handle = text_cell(argument.as_bytes());
            // SAFETY: fresh live list handle.
            unsafe { push_cell(arena, list, abi::TAG_TEXT as i32, handle) };
        }
        list
    })
}

#[cfg(test)]
#[path = "clif_device_route_test.rs"]
mod route_test;

#[cfg(test)]
#[path = "clif_device_edge_test.rs"]
mod edge_test;

#[cfg(test)]
#[path = "clif_device_narrow_test.rs"]
mod narrow_test;

#[cfg(all(feature = "interpreter", test))]
#[path = "clif_device_test.rs"]
mod tests;
