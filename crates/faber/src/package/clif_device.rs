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
//! code. `FABER_NATIVE_GRID_ONLY` still forces lane-grid kernels onto the
//! interpreted engine inside the dispatcher, unchanged by this bridge.
//!
//! The default engine (no `--target`) prepares a kernel package once and builds its device image
//! and dispatcher once. If the JIT then refuses the host half at compile time, nothing has run,
//! and the interpreter runs the entry over that same preparation and dispatcher
//! ([`run_default_kernel_package`]); the package is never analyzed and lowered a second time to
//! interpret what was just prepared. The explicit target never falls back.

use std::cell::RefCell;
use std::convert::Infallible;
use std::path::Path;
use std::rc::Rc;

use faber_rt_clif::{Arena, List};
use radix::module::Diagnostic;
use radix::module::lexer::Span;
use radix::program::mir::DeviceSelection;
use radix_mir::{MirFunctionId, MirShapeBinding, MirShapeCheck, MirShapeExpr, MirShapeRelation};
use radix_mir_clif::abi::{self, device};
use radix_mir_runner::dense::DenseKind;
use radix_mir_runner::kernel_dispatch::KernelDispatcher;
use radix_mir_runner::value::TensorValue;
use radix_mir_runner::{Value, recoverable_shape_expression_value, tensor_value_kind};
use radix_runtime_contract::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_CREA_INVALID_SHAPE, ERR_PONDE_INVALID_INDEX, tensor_flat_offset,
    tensor_shape_element_count,
};

use super::clif_jit::run_image;
use super::device::SessionKernelDispatcher;
use super::mir::{AdmittedDeviceSession, CpuDeviceShape, SessionDispatcher};

/// The device-bridge half of `faber run --target clif-jit`.
///
/// `analysis` is the run command's interpreter-shaped config result (with the
/// requested device mode already applied) and the diagnostics pack it selected;
/// a configuration failure is `None` and falls through, because the generic JIT
/// compile reports it. Preparation runs exactly like the interpreter's device
/// route, and only a unit that declares a compute-stage function claims the
/// route: a claimed failure prints and exits, a claimed run never returns, and
/// a kernel-free unit returns here so the caller continues with the generic
/// kernel-free JIT compile unchanged. The explicit target always runs on the CPU
/// device with its default shape.
pub(super) fn run_if_kernel_package(
    analysis: Option<(
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    )>,
    input: &Path,
    program_args: &[String],
    diagnostic_mode: radix::services::DiagnosticMode,
) {
    let Some((config, pack)) = analysis else {
        return;
    };
    let outcome = run_clif_jit_on_device(
        &config,
        input,
        program_args,
        DeviceSelection::Cpu,
        CpuDeviceShape::default(),
        Route::Explicit,
    );
    match outcome {
        DeviceJitOutcome::KernelFree => {}
        DeviceJitOutcome::PrepareFailed(diagnostics)
        | DeviceJitOutcome::Failed(diagnostics)
        | DeviceJitOutcome::Refused(diagnostics) => {
            crate::postprocess::print_diagnostics(&diagnostics, diagnostic_mode, pack.as_ref());
            eprintln!("compilation failed");
            crate::exit_status::exit_for_compile_failure(&diagnostics);
        }
        DeviceJitOutcome::Interpreted(_) => {
            unreachable!("the explicit route reports a refusal; only the default route resumes")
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
    /// The attempt failed before any program code ran for a reason the interpreted route reports
    /// itself, identically: preparation, device admission or image construction. Nothing is
    /// announced, because the interpreter route fails the same way without running the program.
    Deferred,
    /// The JIT refused the host half. The decline was announced and the interpreter has already
    /// run the program, over the preparation and device session the attempt had built; the result
    /// is the interpreted run's outcome, whose failure the caller reports as the device route does.
    Interpreted(Result<(), Vec<Diagnostic>>),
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
/// The package is prepared once. When the JIT refuses the host half, the refusal is announced
/// (`ENGINE001`), `before_interpreter` runs, and the interpreter then runs the entry over that same
/// preparation and the dispatcher already built, rather than preparing the package again.
pub(super) fn run_default_kernel_package(
    config: &radix::module::driver::Config,
    input: &Path,
    program_args: &[String],
    selection: DeviceSelection,
    shape: CpuDeviceShape,
    debug_note: bool,
    before_interpreter: &dyn Fn(),
) -> DefaultKernelRoute {
    match run_clif_jit_on_device(
        config,
        input,
        program_args,
        selection,
        shape,
        Route::Default {
            debug_note,
            before_interpreter,
        },
    ) {
        DeviceJitOutcome::KernelFree | DeviceJitOutcome::PrepareFailed(_) => {
            DefaultKernelRoute::NotClaimed
        }
        // Only the explicit route reports a refusal; the default route resumes on the interpreter
        // instead. Handing the input to the interpreter's own route is the safe reading.
        DeviceJitOutcome::Failed(_) | DeviceJitOutcome::Refused(_) => DefaultKernelRoute::Deferred,
        DeviceJitOutcome::Interpreted(result) => DefaultKernelRoute::Interpreted(result),
        DeviceJitOutcome::Ran(never) => match never {},
    }
}

/// Which command route drives the bridge, and so when it reports and what a refusal means.
#[derive(Clone, Copy)]
enum Route<'a> {
    /// `--target clif-jit`: admission prints its receipt at once and every failure is final.
    Explicit,
    /// The default engine: admission is silent, the receipt prints just before the program runs,
    /// and a refusal of the host half hands the run to the interpreter over the same preparation.
    Default {
        /// The run `--debug` switch: name the engine on stderr when the image is accepted.
        debug_note: bool,
        /// Product setup the interpreter route performs before it starts, run when the JIT's
        /// refusal hands the run to the interpreter.
        before_interpreter: &'a dyn Fn(),
    },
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
    /// executed and the diagnostics carry the refusal. Only the explicit route returns this.
    Refused(Vec<Diagnostic>),
    /// The default route's JIT refused the host half and the interpreter ran the entry over the
    /// same preparation; carries that run's outcome.
    Interpreted(Result<(), Vec<Diagnostic>>),
    /// The image ran and owns the process exit; never constructed on failure.
    Ran(Infallible),
}

/// A failure of the prepared half: where it came from decides what the default route does next.
enum BoundFailure {
    /// Admission or image construction; the interpreted route reports it the same.
    Failed(Vec<Diagnostic>),
    /// A JIT refusal of the host half. The device image and dispatcher were already built for it,
    /// so the refusal carries them for the interpreter to run over.
    Refused {
        /// The refusal text.
        diagnostics: Vec<Diagnostic>,
        /// The built session the interpreter continues from.
        resume: Box<Resume>,
    },
}

/// What a refused attempt keeps so the interpreter runs the same prepared unit: the live
/// dispatcher built for the JIT attempt and the admitted session's own facts.
struct Resume {
    /// The device image and dispatcher the interpreter's entry run drives.
    dispatcher: SessionDispatcher,
    /// The device discovery line, printed before the interpreter runs.
    receipt: String,
    /// Time spent admitting the session, in nanoseconds.
    admit_ns: u64,
    /// Whether the session was admitted to trace kernel calls.
    trace_kernels: bool,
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
) -> DeviceJitOutcome {
    run_clif_jit_on_device_with(
        config,
        input,
        program_args,
        selection,
        shape,
        route,
        radix_mir_clif::emit_jit_with_device,
    )
}

/// [`run_clif_jit_on_device`] over a chosen host-half emission step.
fn run_clif_jit_on_device_with(
    config: &radix::module::driver::Config,
    input: &Path,
    program_args: &[String],
    selection: DeviceSelection,
    shape: CpuDeviceShape,
    route: Route<'_>,
    emit: EmitHost,
) -> DeviceJitOutcome {
    let input_path = crate::package::absolutize_path(input);
    let mut host = radix_mir_runner::StdioHost::with_argumenta(program_args.to_vec());
    let args = program_args.to_vec();
    let outcome = radix::program::mir::with_interpreted_bound_package_mir(
        config,
        &input_path,
        &mut host,
        &crate::package::mir::faber_mir_seams(),
        |lowered, validated, exit_code, host| {
            if !crate::package::mir::lowered_declares_kernels(lowered) {
                return Ok(DeviceJitOutcome::KernelFree);
            }
            let admitted = match route {
                Route::Explicit => crate::package::mir::admit_device_session(
                    &input_path,
                    selection,
                    &mut crate::package::mir::cpu_device_registry(None),
                    shape,
                ),
                Route::Default { .. } => {
                    open_selected_device_session(&input_path, selection, shape)
                }
            };
            let admitted = match admitted {
                Ok(admitted) => admitted,
                Err(diagnostics) => return Ok(DeviceJitOutcome::Failed(diagnostics)),
            };
            match run_bound_clif_jit_on_device(
                &input_path,
                admitted,
                lowered,
                validated,
                exit_code,
                &args,
                route,
                emit,
            ) {
                Ok(never) => Ok(DeviceJitOutcome::Ran(never)),
                Err(BoundFailure::Failed(diagnostics)) => Ok(DeviceJitOutcome::Failed(diagnostics)),
                Err(BoundFailure::Refused {
                    diagnostics,
                    resume,
                }) => match route {
                    Route::Explicit => Ok(DeviceJitOutcome::Refused(diagnostics)),
                    Route::Default {
                        before_interpreter, ..
                    } => Ok(DeviceJitOutcome::Interpreted(resume_on_interpreter(
                        &input_path,
                        *resume,
                        &diagnostics,
                        lowered,
                        validated,
                        exit_code,
                        host,
                        before_interpreter,
                    ))),
                },
            }
        },
    );
    match outcome {
        Ok(outcome) => outcome,
        Err(diagnostics) => DeviceJitOutcome::PrepareFailed(diagnostics),
    }
}

/// Continue a refused default-route attempt on the interpreter, over the preparation in hand.
///
/// Announces the refusal (`ENGINE001`; under strict engine mode this ends the run), runs the
/// route's pre-interpreter setup, prints the device receipt the interpreted route prints at
/// admission, and then runs the entry over the dispatcher the attempt already built. No analysis,
/// lowering, admission or image construction repeats. Statistics are never requested on this
/// route, which the interpreter alone serves, so the run's measurements are discarded.
#[allow(clippy::too_many_arguments)]
fn resume_on_interpreter<H: radix_mir_runner::Host + ?Sized>(
    input: &Path,
    resume: Resume,
    refusal: &[Diagnostic],
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix_mir::ValidatedMir<'_>,
    exit_code: Option<i32>,
    host: &mut H,
    before_interpreter: &dyn Fn(),
) -> Result<(), Vec<Diagnostic>> {
    let reason = refusal.first().map_or_else(
        || "the JIT refused the host program".to_owned(),
        |diagnostic| diagnostic.message.clone(),
    );
    crate::engine_route::note_host_interpreter(
        &crate::engine_route::HostFallback::KernelHostDeclined(reason),
    );
    before_interpreter();
    eprintln!("{}", resume.receipt);
    crate::package::mir::run_dispatched_device_session(
        input,
        resume.dispatcher,
        resume.admit_ns,
        resume.trace_kernels,
        lowered,
        validated,
        exit_code,
        host,
        false,
        0,
    )
    .map(|_| ())
    .map_err(|failure| failure.diagnostics)
}

/// Open, without printing, the device session the interpreted run route opens for `selection`.
///
/// This mirrors the interpreted route's admission policy: `cpu` shares one default-sized worker
/// budget across partitions, a GPU selection clears the worker count and keeps the partition
/// count (Metal partitions share one allocation owner, CUDA partitions are physical devices), and
/// `auto` considers GPUs only. The interpreted route opens the same sessions in
/// `package::mir::run_package_on_cpu_device_session`, `commands::run::run_on_device_session` and
/// `run_package_on_device_session_if_kernels`; keep the two in step.
///
/// # Errors
///
/// Returns the device admission diagnostics; `reference` has no session and is refused.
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
                    .or_else(crate::package::mir::registry::default_cpu_workers),
                ..shape
            };
            let mut registry = crate::package::mir::cpu_device_registry(cpu.workers);
            open_device_session(input, selection, &mut registry, cpu)
        }
        DeviceSelection::Metal | DeviceSelection::Cuda => {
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
            let gpu = CpuDeviceShape {
                workers: None,
                ..shape
            };
            open_device_session(input, selection, &mut registry, gpu)
        }
        DeviceSelection::Auto => {
            let mut registry = crate::package::mir::system_device_registry();
            open_device_session(input, selection, &mut registry, CpuDeviceShape::default())
        }
        DeviceSelection::Reference => Err(vec![radix::program::mir::mir_diag(
            input,
            "the reference selection has no device session",
        )]),
    }
}

/// The prepared half of [`run_clif_jit_on_device`]: build the dispatcher, emit
/// the JIT image against the bridge, install the bridge, and hand over.
fn run_bound_clif_jit_on_device(
    input: &Path,
    admitted: AdmittedDeviceSession,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix_mir::ValidatedMir<'_>,
    exit_code: Option<i32>,
    args: &[String],
    route: Route<'_>,
    emit: EmitHost,
) -> Result<Infallible, BoundFailure> {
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
    // A constant CLI status is only expressible when the entry itself returns
    // the status; otherwise the JIT's zero return would drop it silently. The refusal is
    // raised below, after the session is built, so the interpreter can continue from it.
    let status_refusal = exit_code.filter(|code| *code != 0).and_then(|_| {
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
    });
    // The interpreted device route refuses a unit with no entry function by name. The default
    // engine hands such a unit to it rather than JIT-run an empty program to a silent success.
    if matches!(route, Route::Default { .. })
        && radix_mir::names::MirNames::new(
            validated.program(),
            validated.validation().types.as_table(),
            interner,
        )
        .explicit_entry_function()
        .is_none()
    {
        return Err(BoundFailure::Failed(vec![radix::program::mir::mir_diag(
            input,
            radix_mir::names::NO_ENTRY_FUNCTION,
        )]));
    }
    let receipt = admitted.receipt.clone();
    let admit_ns = admitted.admit_ns;
    let trace_kernels = admitted.trace_kernels;
    let dispatcher = crate::package::mir::session_dispatcher(input, admitted, lowered, validated)
        .map_err(BoundFailure::Failed)?;
    let refuse =
        |diagnostics: Vec<Diagnostic>, dispatcher: SessionDispatcher| BoundFailure::Refused {
            diagnostics,
            resume: Box::new(Resume {
                dispatcher,
                receipt: receipt.clone(),
                admit_ns,
                trace_kernels,
            }),
        };
    if let Some(refusal) = status_refusal {
        return Err(refuse(vec![refusal], dispatcher));
    }
    let targets = dispatcher
        .dispatcher
        .borrow()
        .dispatch_targets()
        .into_iter()
        .collect::<handroll::FxHashSet<_>>();
    let mut symbols = faber_rt_clif::runtime_symbols();
    symbols.extend(bridge_symbols());
    let device_route = radix_mir_clif::capability::DeviceRoute {
        dispatch_targets: targets,
    };
    let program = match emit(validated, interner, &symbols, &device_route) {
        Ok(program) => program,
        Err(error) => {
            return Err(refuse(
                vec![clif_refusal_diagnostic(input, &error)],
                dispatcher,
            ));
        }
    };
    let image = radix::module::ClifJitOutput { program };
    if let Route::Default { debug_note, .. } = route {
        // The interpreted route prints this at admission; the default route held it back so a
        // refusal above leaves the interpreter to print it once.
        eprintln!("{receipt}");
        if debug_note {
            eprintln!("debug: engine: clif-jit (default, device bridge)");
        }
    }
    install(Rc::clone(&dispatcher.dispatcher), args.to_vec());
    // `run_image` never returns; `Ok` gives the closure its `Infallible` shape.
    #[allow(unreachable_code)]
    Ok(run_image(&image, args))
}

/// Render one Cranelift emission refusal with the driver's codegen envelope.
fn clif_refusal_diagnostic(input: &Path, error: &radix_mir_clif::ClifError) -> Diagnostic {
    Diagnostic::codegen_error(&error.message)
        .with_arg("category", error.category.clone())
        .with_arg("shape", error.shape.clone())
        .with_arg("detail", error.detail.clone())
        .with_file(input.display().to_string())
}

/// Bridge state for one JIT run: the session dispatcher and the tensor registry.
struct BridgeState {
    /// The dispatcher the interpreted device route would drive.
    dispatcher: Rc<RefCell<SessionKernelDispatcher>>,
    /// Registry slots; a handle is the one-based index, zero is never live.
    tensors: Vec<Rc<RefCell<TensorValue>>>,
    /// Program arguments captured for the `processus::argv` provider symbol.
    args: Vec<String>,
}

thread_local! {
    /// Installed by [`install`] before the JIT image runs; taken back by [`clear`].
    static BRIDGE: RefCell<Option<BridgeState>> = const { RefCell::new(None) };
}

/// Install the bridge for a run; a previous install is replaced wholesale.
pub(crate) fn install(dispatcher: Rc<RefCell<SessionKernelDispatcher>>, args: Vec<String>) {
    BRIDGE.with(|bridge| {
        *bridge.borrow_mut() = Some(BridgeState {
            dispatcher,
            tensors: Vec::new(),
            args,
        });
    });
}

/// The bridge symbol family as a JIT runtime-table slice, paired with
/// [`radix_mir_clif::abi::device`] names.
pub(crate) fn bridge_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        (device::TENSOR_CREATE.name, tensor_create as *const u8),
        (device::TENSOR_EMPTY.name, tensor_empty as *const u8),
        (device::TENSOR_GET.name, tensor_get as *const u8),
        (device::TENSOR_SET.name, tensor_set as *const u8),
        (device::TENSOR_EXTENT.name, tensor_extent as *const u8),
        (
            device::TENSOR_SHAPE_CHECK.name,
            tensor_shape_check as *const u8,
        ),
        (device::DEVICE_CALL.name, device_call as *const u8),
        (device::DEVICE_FINISH.name, device_finish as *const u8),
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
        x if x == device::DENSE_KIND_U8 => DenseKind::U8,
        x if x == device::DENSE_KIND_U32 => DenseKind::U32,
        x if x == device::DENSE_KIND_U64 => DenseKind::U64,
        x if x == device::DENSE_KIND_BOOL => DenseKind::Bool,
        _ => trap(arena, "device bridge tensor element kind"),
    }
}

/// Read every cell of a runtime list as `(tag, bits)`.
// SAFETY: `list` is a live runtime list handle for the whole call.
unsafe fn list_cells(arena: &Arena, list: *mut List) -> Vec<(i32, i64)> {
    // SAFETY: the list entry points accept a live list handle; indexes are in range.
    let len = unsafe { faber_rt_clif::__faber_clif_v1_list_len(arena as *const Arena, list) };
    (0..len)
        .map(|index| {
            // SAFETY: live list handle, in-range index.
            let tag = unsafe {
                faber_rt_clif::__faber_clif_v1_list_tag(arena as *const Arena, list, index)
            };
            // SAFETY: live list handle, in-range index.
            let bits = unsafe {
                faber_rt_clif::__faber_clif_v1_list_get(arena as *const Arena, list, index)
            };
            (tag, bits)
        })
        .collect()
}

/// Decode one tagged cell into a runner value; a tensor cell needs the registry.
fn cell_value(arena: &Arena, state: &BridgeState, tag: i32, bits: i64) -> Value {
    match tag {
        t if t == abi::TAG_INT as i32 => Value::Int(bits),
        t if t == abi::TAG_FLOAT as i32 || t == abi::TAG_FLOAT32 as i32 => {
            Value::Float(f64::from_bits(bits as u64))
        }
        t if t == abi::TAG_BOOL as i32 => Value::Bool(bits != 0),
        t if t == abi::TAG_TENSOR as i32 => Value::Tensor(lookup_tensor(arena, state, bits)),
        _ => trap(arena, "device bridge cell tag"),
    }
}

/// The registry tensor for a handle, or a trap for a dead handle.
fn lookup_tensor(arena: &Arena, state: &BridgeState, handle: i64) -> Rc<RefCell<TensorValue>> {
    let index = usize::try_from(handle)
        .ok()
        .and_then(|one| one.checked_sub(1));
    index
        .and_then(|index| state.tensors.get(index).cloned())
        .unwrap_or_else(|| trap(arena, "device bridge tensor handle"))
}

/// The handle for a tensor, registering it the first time it crosses the bridge.
fn tensor_handle(state: &mut BridgeState, tensor: &Rc<RefCell<TensorValue>>) -> i64 {
    state
        .tensors
        .iter()
        .position(|registered| Rc::ptr_eq(registered, tensor))
        .map(|index| index as i64 + 1)
        .unwrap_or_else(|| {
            state.tensors.push(Rc::clone(tensor));
            state.tensors.len() as i64
        })
}

/// Encode a runner value as one tagged cell; unsupported carriers trap, since
/// the lowering only marshals the cells the bridge defines.
fn value_cell(arena: &Arena, state: &mut BridgeState, value: &Value) -> (i32, i64) {
    match value {
        Value::Int(bits) => (abi::TAG_INT as i32, *bits),
        Value::UInt(bits) => (abi::TAG_INT as i32, *bits as i64),
        Value::Float(bits) => (abi::TAG_FLOAT as i32, bits.to_bits() as i64),
        Value::Bool(set) => (abi::TAG_BOOL as i32, i64::from(*set)),
        Value::Tensor(tensor) => {
            let handle = tensor_handle(state, tensor);
            (abi::TAG_TENSOR as i32, handle)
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
    let kind = kind_from_code(arena, kind);
    let shape = shape_from_list(arena, shape, ERR_CREA_INVALID_SHAPE);
    with_bridge(arena, move |state| {
        let fill = cell_value(arena, state, fill_tag, fill_bits);
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, ERR_CREA_INVALID_SHAPE));
        match tensor_value_kind(vec![fill; count], Some(kind), shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor create result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// The empty tensor aggregate: register one shapeless, dataless tensor.
#[unsafe(no_mangle)]
unsafe extern "C" fn tensor_empty(arena: *const Arena) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = Rc::new(RefCell::new(TensorValue::empty()));
        tensor_handle(state, &tensor)
    })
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
                Some(error) => trap(arena, &error.message),
                None => trap(arena, ERR_ACCIPE_INVALID_INDEX),
            },
        }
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
        let value = cell_value(arena, state, value_tag, value_bits);
        let borrow = tensor.borrow();
        let Some(offset) = tensor_flat_offset(&borrow.shape, &index) else {
            trap(arena, ERR_PONDE_INVALID_INDEX);
        };
        if borrow.set_value_at(offset, value).is_none() {
            match borrow.take_residency_error() {
                Some(error) => trap(arena, &error.message),
                None => trap(arena, ERR_PONDE_INVALID_INDEX),
            }
        }
    })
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
) -> i32 {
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
            .map(|(tag, bits)| cell_value(arena, state, tag, bits))
            .collect::<Vec<_>>();
        for binding in &check.size_bindings {
            if let Err(error) =
                recoverable_shape_expression_value(&binding.witness, &arguments, Span::default())
            {
                trap(arena, &error.message);
            }
        }
        for relation in &check.relations {
            let left = match recoverable_shape_expression_value(
                &relation.left,
                &arguments,
                Span::default(),
            ) {
                Ok(value) => value,
                Err(error) => trap(arena, &error.message),
            };
            let right = match recoverable_shape_expression_value(
                &relation.right,
                &arguments,
                Span::default(),
            ) {
                Ok(value) => value,
                Err(error) => trap(arena, &error.message),
            };
            if left != right {
                trap(
                    arena,
                    &format!("tensor runtime shape mismatch: {left} != {right}"),
                );
            }
        }
    });
    0
}

/// Decode the descriptor encoding of `radix_mir_clif::abi::encode_shape_check`.
fn decode_shape_check(arena: &Arena, bytes: &[u8]) -> MirShapeCheck {
    /// Read four little-endian bytes or trap on a short descriptor.
    fn u32_at(arena: &Arena, bytes: &[u8], at: &mut usize) -> u32 {
        let Some(word) = bytes.get(*at..*at + 4) else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 4;
        u32::from_le_bytes(word.try_into().expect("four bytes"))
    }
    /// Read eight little-endian bytes or trap on a short descriptor.
    fn u64_at(arena: &Arena, bytes: &[u8], at: &mut usize) -> u64 {
        let Some(word) = bytes.get(*at..*at + 8) else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 8;
        u64::from_le_bytes(word.try_into().expect("eight bytes"))
    }
    /// Read sixteen little-endian bytes or trap on a short descriptor.
    fn i128_at(arena: &Arena, bytes: &[u8], at: &mut usize) -> i128 {
        let Some(word) = bytes.get(*at..*at + 16) else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 16;
        i128::from_le_bytes(word.try_into().expect("sixteen bytes"))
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
        let mut values = unsafe { list_cells(arena, arguments) }
            .into_iter()
            .map(|(tag, bits)| cell_value(arena, state, tag, bits))
            .collect::<Vec<_>>();
        let dispatched = state
            .dispatcher
            .try_borrow_mut()
            .map_err(|_| {
                radix_mir_runner::RunnerError::internal(
                    Span::default(),
                    "kernel dispatcher is busy",
                )
            })
            .and_then(|mut dispatcher| dispatcher.dispatch(function, &mut values, Span::default()));
        let result = match dispatched {
            Ok(result) => result,
            // A device error keeps its stable `E_DEVICE_*` code in the line, as the interpreted
            // route's compact rendering does; the trap exits with the fault's status.
            Err(error) if error.issue.starts_with("E_DEVICE_") => {
                trap(arena, &format!("{}: {}", error.issue, error.message))
            }
            Err(error) => trap(arena, &error.message),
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

/// Finish the session at program end.
#[unsafe(no_mangle)]
unsafe extern "C" fn device_finish(arena: *const Arena) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let finished = state
            .dispatcher
            .try_borrow_mut()
            .map_err(|_| {
                radix_mir_runner::RunnerError::internal(
                    Span::default(),
                    "kernel dispatcher is busy",
                )
            })
            .and_then(|mut dispatcher| dispatcher.finish());
        if let Err(error) = finished {
            trap(arena, &error.message);
        }
        let leftover = state
            .dispatcher
            .try_borrow_mut()
            .ok()
            .and_then(|mut dispatcher| {
                KernelDispatcher::deliver_faults(&mut *dispatcher)
                    .ok()
                    .flatten()
            });
        if let Some(fault) = leftover {
            trap(arena, &format!("unhandled kernel fault: {}", fault.text));
        }
    });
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
#[path = "clif_device_test.rs"]
mod tests;
