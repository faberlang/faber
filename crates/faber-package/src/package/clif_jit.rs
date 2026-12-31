//! Cranelift JIT compilation and process-owning execution for `faber run`.
//!
//! Package-shaped inputs use `package_compile_result`; other files use the module
//! compiler. Both select the MIR Cranelift target with `ClifEngine::Jit`, so the
//! compiler still owns analyzed-HIR lowering, MIR validation, capability refusal,
//! and code generation. This module supplies the explicit runtime-symbol table
//! from the runtime already linked into Faber. It does not write object output,
//! invoke a system linker, or build a runtime archive.
//!
//! Compilation first returns an image or an unprinted failure. The explicit JIT
//! command reports failures and never falls back. The command layer may also try
//! the default engine for eligible runs: a host compile-time decline returns a
//! [`DefaultDecline`] for the route policy to refuse. Nothing here ever hands a program to the
//! interpreter. Once an image starts, no fallback is possible; retrying
//! would duplicate program output and effects.
//!
//! Accepted images keep their executable code alive across the runtime call.
//! The runtime installs arguments and a root arena, then flushes output and returns
//! a status, or exits on a trap/uncaught failure. This module exits on normal
//! return as well, so successful execution never returns to its caller. These
//! entry points own process termination, not an isolated/reentrant execution
//! session for an embedding application. Reader and diagnostic locale selection
//! remain separate configuration inputs. `commands::run` owns engine eligibility
//! and the host-decline refusal policy; this module only distinguishes compile decline
//! from the irreversible handoff to an accepted image.

use std::path::{Path, PathBuf};

use radix::module::codegen::Target;
use radix::module::driver::DiagnosticPolicy;
use radix::module::{ClifEngine, ClifRuntimeTable, CompileResult, Diagnostic, Output};

use super::cmd::{package_compile_result, use_package_compiler_with_locale};

/// A JIT compile result before this module prints diagnostics or starts execution.
/// The image variant, not target identity alone, authorizes process handoff.
enum JitCompile {
    /// The compiler returned a runnable image. The explicit target reports its
    /// diagnostics; the default engine intentionally discards them.
    Accepted {
        /// Compiler diagnostics retained for the explicit command; may be empty.
        diagnostics: Vec<Diagnostic>,
        /// Executable code and entry pointer, kept alive until execution ends.
        image: radix::module::ClifJitOutput,
        /// Diagnostic rendering pack, or `None` when configuration supplies none.
        locale_pack: Option<radix::module::locale::LocalePack>,
    },
    /// The compile declined the program (a named capability refusal, or any
    /// other compile-time failure); its diagnostics are carried, not printed.
    Declined {
        /// Unprinted compiler diagnostics; may be empty for an unexpected output.
        diagnostics: Vec<Diagnostic>,
        /// Pack selected during configuration for any eventual diagnostic rendering.
        locale_pack: Option<radix::module::locale::LocalePack>,
    },
    /// Configuration failed before compilation (for example an unknown locale).
    /// No rendering pack is carried because configuration did not return one.
    ConfigFailed(Box<Diagnostic>),
}

/// Compile `input` through the JIT route without printing or executing program code.
///
/// Package routing uses the same target-aware predicate as object compilation;
/// package inputs are made absolute before configuration and package compilation.
/// Both routes receive `device_mode` and the symbols of the runtime linked into
/// Faber. Only `Output::ClifJit` is accepted: absent or unexpected output declines,
/// even if the diagnostic vector is empty. Configuration failure is kept separate
/// because no diagnostic locale pack was returned. The caller owns reporting and
/// fallback policy; this function does not invoke an interpreter on failure.
fn compile_jit(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: crate::package::KernelPolicy,
    routing: crate::package::HostRunRouting,
    import_base_override: Option<(PathBuf, PathBuf)>,
    program_args: &[String],
    diagnostic_policy: &DiagnosticPolicy,
) -> JitCompile {
    let target = Target::MirClif;
    let is_package = !routing.no_package
        && use_package_compiler_with_locale(target, input, routing.package, locale);
    let input_path: PathBuf = if is_package {
        crate::package::absolutize_path(input)
    } else {
        input.to_path_buf()
    };
    let resolved = if routing.no_package {
        crate::package::no_package_config_with_locale(target, locale, diagnostics_locale)
    } else {
        crate::package::config_with_locale(target, &input_path, locale, diagnostics_locale)
    };
    let (config, locale_pack) = match resolved {
        Ok(pair) => pair,
        Err(diagnostic) => return JitCompile::ConfigFailed(diagnostic),
    };
    let mut config = kernel
        .apply(
            config,
            (!routing.no_package).then_some(input_path.as_path()),
        )
        .with_clif_engine(ClifEngine::Jit(ClifRuntimeTable::new(
            crate::package::clif_std::runtime_symbols(),
        )));
    config = config.with_diagnostic_policy(diagnostic_policy.clone());
    config.import_base_override = import_base_override;
    let result: CompileResult = if is_package {
        package_compile_result(&config, &input_path, target, program_args, None)
    } else {
        radix::program::emit::compile_file_clif(
            &config,
            &input_path,
            &crate::package::mir::faber_mir_seams(),
            Some(program_args),
        )
    };
    match result.output {
        Some(Output::ClifJit(image)) => JitCompile::Accepted {
            diagnostics: result.diagnostics,
            image,
            locale_pack,
        },
        _ => JitCompile::Declined {
            diagnostics: result.diagnostics,
            locale_pack,
        },
    }
}

/// Print the program's generated help or declared version and exit zero when requested.
///
/// The MIR routes never parse `--help`: the request is recognized from the entry's CLI plan,
/// which applies the same rule as the generated Rust parser, and the text comes from the one
/// shared help renderer, so it matches what the source targets print. It goes to stdout and the
/// process exits with status zero before anything compiles or runs. Any other outcome returns:
/// no request, no `@ cli` entry, or a program that does not analyze (the normal run reports
/// that). `config` is the interpreter-shaped configuration the package routes prepare with;
/// without one nothing is checked. Reads sources and libraries only when an argument spells a
/// help or version option.
pub fn exit_with_cli_help_if_requested(
    config: Option<&radix::module::driver::Config>,
    input: &Path,
    program_args: &[String],
) {
    use std::io::Write;
    let Some(config) = config else { return };
    if !program_args
        .iter()
        .any(|argument| argument == "--help" || argument == "-h" || argument == "--version")
    {
        return;
    }
    let input_path = crate::package::absolutize_path(input);
    let Ok(Some(text)) = radix::program::mir::cli_help_request(
        config,
        &input_path,
        program_args,
        &crate::package::mir::faber_mir_seams(),
    ) else {
        return;
    };
    let mut stdout = std::io::stdout().lock();
    drop(writeln!(stdout, "{text}"));
    drop(stdout.flush());
    std::process::exit(0);
}

/// `faber run --target clif-jit`: compile `input` in memory, run it with
/// `program_args` and exit with the program's own status.
///
/// A compile failure, including a shape the CLIF subset declines, prints the
/// diagnostics and exits exactly as `faber build --target clif` does. The
/// explicit target never falls back to running the program elsewhere. Configuration failures
/// also report and exit.
///
/// `package_prep` marks an entry that declares an `@ cli` surface or a lone file importing a
/// sibling module: such a unit is prepared like the interpreter's package route, which binds the
/// operands and options and links the imports. If that preparation fails (a missing or malformed
/// operand), the compile failure is reported with its usage status; nothing has run. Every other
/// path diverges.
/// `locale` overrides source-reader selection, `diagnostics_locale` selects message
/// rendering, and `None` leaves each to product configuration policy. Relative
/// `input` paths are accepted; package routing normalizes them before compilation.
/// `device_mode` is forwarded to compiler configuration, not proof that the JIT
/// supports every requested device operation; unsupported shapes still decline.
/// `analysis` is the caller's Cranelift-targeted configuration for the kernel-package
/// device route, or `None` when that configuration failed (the generic compile then
/// reports the failure); builds without the device runtime ignore it.
///
/// Compilation reads source/package/locale inputs. On acceptance, compile advisories not
/// suppressed by the run diagnostic policy are rendered with `diagnostic_mode` before program
/// execution. `program_args` are copied into runtime argument state without adding arguments.
/// Program I/O and other accepted runtime effects happen in this process.
/// Ordinary return uses the program status; runtime traps may terminate directly.
/// Termination does not unwind the caller's stack.
#[allow(clippy::too_many_arguments)]
pub fn cmd_run_clif_jit(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: crate::package::KernelPolicy,
    analysis: Option<(
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    )>,
    selection: radix::program::mir::DeviceSelection,
    shape: crate::package::mir::CpuDeviceShape,
    package_prep: bool,
    routing: crate::package::HostRunRouting,
    program_args: &[String],
    stats_reporter: Option<Box<dyn FnOnce((u64, u64, u64, u64, u64, i32))>>,
    diagnostic_mode: radix::services::DiagnosticMode,
) {
    cmd_run_clif_jit_with_script_path(
        input,
        None,
        locale,
        diagnostics_locale,
        kernel,
        analysis,
        selection,
        shape,
        package_prep,
        routing,
        program_args,
        stats_reporter,
        diagnostic_mode,
    );
}

/// Like [`cmd_run_clif_jit`], installing `script_path` on `norma:process.script_path()` when
/// executing the accepted JIT image.
#[allow(clippy::too_many_arguments)]
pub fn cmd_run_clif_jit_with_script_path(
    input: &Path,
    script_path: Option<&Path>,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: crate::package::KernelPolicy,
    analysis: Option<(
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    )>,
    selection: radix::program::mir::DeviceSelection,
    shape: crate::package::mir::CpuDeviceShape,
    package_prep: bool,
    routing: crate::package::HostRunRouting,
    program_args: &[String],
    stats_reporter: Option<Box<dyn FnOnce((u64, u64, u64, u64, u64, i32))>>,
    diagnostic_mode: radix::services::DiagnosticMode,
) {
    let wall_started = std::time::Instant::now();
    let route_timing = std::cell::Cell::new(None);
    let diagnostic_policy = analysis
        .as_ref()
        .map(|(config, _)| config.diagnostic_policy.clone())
        .unwrap_or_default();
    let isolated_scratch = if routing.no_package {
        Some(
            tempfile::Builder::new()
                .prefix("faber-run-clif-")
                .tempdir()
                .unwrap_or_else(|error| {
                    eprintln!("error: could not create JIT run scratch directory: {error}");
                    crate::exit_status::exit_cant_create();
                }),
        )
    } else {
        None
    };
    let effective_input = if let Some(dir) = isolated_scratch.as_ref() {
        match crate::package::stage_no_package_source(input, dir.path()) {
            Ok(staged) => staged,
            Err(diag) => {
                drop(isolated_scratch);
                crate::package::build_recipe::report_and_exit_mode(
                    std::slice::from_ref(&*diag),
                    None,
                    diagnostic_mode,
                );
            }
        }
    } else {
        input.to_path_buf()
    };
    if stats_reporter.is_some() && (routing.no_package || package_prep) {
        refuse_stats(diagnostic_mode);
    }
    exit_with_cli_help_if_requested(
        analysis.as_ref().map(|(config, _)| config),
        &effective_input,
        program_args,
    );
    // Kernel packages use the device-session bridge route. Kernel-free tensor programs use the
    // host tensor bridge without device admission; prepared CLI-only units use the same package
    // binding path, while other kernel-free inputs fall through to generic JIT compilation.
    // Claimed failures are final on this explicit target.
    let _pending_script_path = PendingScriptPathGuard::new(script_path);
    if try_kernel_route(
        KernelEntry::Explicit {
            analysis,
            diagnostic_mode,
            selection,
            shape,
            package_prep,
            no_package: routing.no_package,
            stats: stats_reporter.is_some(),
            route_timing: &route_timing,
        },
        &effective_input,
        program_args,
    )
    .is_err()
    {
        drop(isolated_scratch);
        return;
    }
    eprintln!("engine: clif-jit");
    if let Some(stats_reporter) = stats_reporter {
        drop(isolated_scratch);
        run_clif_jit_with_stats(
            &effective_input,
            script_path,
            locale,
            diagnostics_locale,
            kernel,
            program_args,
            stats_reporter,
            diagnostic_mode,
            &diagnostic_policy,
            wall_started,
            route_timing.get(),
        );
    }
    let mut compiled = compile_jit(
        &effective_input,
        locale,
        diagnostics_locale,
        kernel,
        routing,
        None,
        program_args,
        &diagnostic_policy,
    );
    if routing.no_package {
        match &mut compiled {
            JitCompile::ConfigFailed(diagnostic) => {
                crate::package::remap_staged_diagnostic_paths(
                    std::slice::from_mut(&mut **diagnostic),
                    &effective_input,
                    input,
                );
            }
            JitCompile::Declined { diagnostics, .. } | JitCompile::Accepted { diagnostics, .. } => {
                crate::package::remap_staged_diagnostic_paths(diagnostics, &effective_input, input);
            }
        }
    }
    drop(isolated_scratch);
    match compiled {
        JitCompile::ConfigFailed(diagnostic) => crate::package::build_recipe::report_and_exit_mode(
            std::slice::from_ref(&*diagnostic),
            None,
            diagnostic_mode,
        ),
        JitCompile::Declined {
            diagnostics,
            locale_pack,
        } => {
            if diagnostic_mode == radix::services::DiagnosticMode::Normal
                && !diagnostics.is_empty()
                && diagnostics
                    .iter()
                    .all(|d| d.issue() == Some("cli_argument_error"))
            {
                for diagnostic in &diagnostics {
                    eprintln!("{}", diagnostic.message);
                }
            } else {
                crate::postprocess::print_diagnostics(
                    &diagnostics,
                    diagnostic_mode,
                    locale_pack.as_ref(),
                );
                eprintln!("compilation failed");
            }
            crate::exit_status::exit_for_compile_failure(&diagnostics);
        }
        JitCompile::Accepted {
            diagnostics,
            image,
            locale_pack,
        } => {
            print_accepted_diagnostics(
                diagnostics,
                &diagnostic_policy,
                diagnostic_mode,
                locale_pack.as_ref(),
            );
            run_image_with_script_path(&image, program_args, script_path);
        }
    }
}

/// Apply advisory suppression at the source, before execution, not to captured program output.
/// Warning promotion is enforced by the run preflight; compile refusals are reported separately.
pub(super) fn print_accepted_diagnostics(
    mut diagnostics: Vec<Diagnostic>,
    policy: &DiagnosticPolicy,
    mode: radix::services::DiagnosticMode,
    pack: Option<&radix::module::locale::LocalePack>,
) {
    radix::program::analyze::apply_remaining_diagnostic_policy(&mut diagnostics, policy);
    crate::postprocess::print_diagnostics(&diagnostics, mode, pack);
}

fn refuse_stats(mode: radix::services::DiagnosticMode) -> ! {
    let diagnostic =
        crate::engine_route::host_interpreter_diagnostic(&crate::engine_route::HostFallback::Stats);
    crate::postprocess::print_diagnostics(std::slice::from_ref(&diagnostic), mode, None);
    crate::exit_status::exit_for_run_diagnostic(&diagnostic);
}

/// Compile, execute, and report a cold-start artifact for a kernel-free host JIT run.
///
/// The package-MIR emitter owns distinct source-analysis, lowering, and backend clocks. Inputs that
/// need CLI/package binding or interpreter-only staging are refused by the caller rather than
/// producing misleading phase values. An accepted compile reports its retained advisories
/// before starting the image, with the same suppression policy as an untimed run.
#[allow(clippy::too_many_arguments)]
fn run_clif_jit_with_stats(
    input: &Path,
    script_path: Option<&Path>,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: crate::package::KernelPolicy,
    program_args: &[String],
    stats_reporter: Box<dyn FnOnce((u64, u64, u64, u64, u64, i32))>,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostic_policy: &DiagnosticPolicy,
    wall_started: std::time::Instant,
    route_timing: Option<radix::program::mir::MirPreparationTiming>,
) -> ! {
    use std::time::Instant;
    let target = radix::module::codegen::Target::MirClif;
    let (config, locale_pack) =
        match crate::package::config_with_locale(target, input, locale, diagnostics_locale) {
            Ok(pair) => pair,
            Err(diagnostic) => crate::package::build_recipe::report_and_exit_mode(
                std::slice::from_ref(&*diagnostic),
                None,
                diagnostic_mode,
            ),
        };
    let config = kernel
        .apply(config, Some(input))
        .with_diagnostic_policy(diagnostic_policy.clone())
        .with_clif_engine(radix::module::ClifEngine::Jit(
            radix::module::ClifRuntimeTable::new(crate::package::clif_std::runtime_symbols()),
        ));
    let compiled = match radix::program::emit::compile_package_clif_with_timing(
        &config,
        input,
        &crate::package::mir::faber_mir_seams(),
        program_args,
    ) {
        Ok(compiled) => compiled,
        Err(diagnostics) => {
            crate::postprocess::print_diagnostics(
                &diagnostics,
                diagnostic_mode,
                locale_pack.as_ref(),
            );
            eprintln!("compilation failed");
            crate::exit_status::exit_for_compile_failure(&diagnostics);
        }
    };
    let radix::program::emit::TimedClifCompile {
        output,
        timing,
        host_compile_ns,
        diagnostics,
    } = compiled;
    print_accepted_diagnostics(
        diagnostics,
        diagnostic_policy,
        diagnostic_mode,
        locale_pack.as_ref(),
    );
    let radix::module::Output::ClifJit(image) = output else {
        eprintln!("error: timed CLIF-JIT compilation produced no runnable image");
        crate::exit_status::exit_software();
    };
    if !image.program.has_entry() {
        eprintln!("error: {}", radix_mir::names::NO_ENTRY_FUNCTION);
        crate::exit_status::exit_software();
    }
    let script_path_arg = script_path.map(|path| path.to_string_lossy().into_owned());
    let execution_started = Instant::now();
    // SAFETY: the owned JIT image keeps its entry and runtime symbols alive through this call.
    let status = unsafe {
        faber_rt_clif::run_program_with_script_path(
            program_args.to_vec(),
            script_path_arg,
            image.program.incipit(),
        )
    };
    let execution_ns = u64::try_from(execution_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let wall_ms = u64::try_from(wall_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let timing = combined_preparation_timing(route_timing, timing);
    stats_reporter((
        timing.package_analysis_ns,
        timing.mir_lowering_ns,
        host_compile_ns,
        execution_ns,
        wall_ms,
        status,
    ));
    crate::exit_status::exit_with(status);
}

fn combined_preparation_timing(
    route: Option<radix::program::mir::MirPreparationTiming>,
    compile: radix::program::mir::MirPreparationTiming,
) -> radix::program::mir::MirPreparationTiming {
    let route = route.unwrap_or_default();
    radix::program::mir::MirPreparationTiming {
        package_analysis_ns: route
            .package_analysis_ns
            .saturating_add(compile.package_analysis_ns),
        mir_lowering_ns: route
            .mir_lowering_ns
            .saturating_add(compile.mir_lowering_ns),
    }
}

#[cfg(test)]
#[path = "clif_jit_timing_test.rs"]
mod timing_tests;

/// Whether the default JIT engine announces its engine/device banner on stderr before execution.
///
/// `faber run` shows the banner so interactive/CI runs name the active engine; `faber shell` /
/// `fsh` stays quiet so script stderr belongs exclusively to the script and real diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineBanner {
    /// Emit `engine: clif-jit` (and kernel receipt lines when a device session opens) on stderr.
    Show,
    /// Suppress engine and device-receipt banners on stderr.
    Quiet,
}

/// Temporary backing storage for a staged single-file or inline shell source, released immediately
/// before JIT execution begins so user code never sees or leaks the staging path.
pub enum StagedScratch {
    /// An isolated temporary directory (used by `--no-package` and staged inline/stdin runs).
    Dir(tempfile::TempDir),
}

/// Shared handle that drops [`StagedScratch`] right before any `run_image` / `run_device_image`
/// handoff that terminates the process via `std::process::exit`.
pub type PreExecCleanup = std::rc::Rc<std::cell::RefCell<Option<StagedScratch>>>;

/// How the default engine left a run it did not execute on the JIT.
///
/// Only a compile-time outcome produces one of these; an accepted image owns the process and never
/// returns. No variant runs the program on the interpreter.
#[derive(Debug)]
pub enum DefaultDecline {
    /// The JIT, or its kernel-package route, declined. The caller refuses the run with `ENGINE001`
    /// naming the reason.
    Announce(crate::engine_route::HostFallback),
    /// The run failed before any program code ran: the input does not compile or configure, a
    /// package operand does not bind, a device cannot be admitted, or the kernel-package route
    /// refused its preparation. The caller reports these diagnostics and exits.
    Refused(Vec<Diagnostic>),
}

/// How a device failure raised while the JIT image runs is rendered: the same diagnostic mode and
/// locale pack the interpreted device route prints its failures with.
#[derive(Clone)]
pub struct FailureRendering {
    /// Expanded or compact diagnostics.
    pub mode: radix::services::DiagnosticMode,
    /// The diagnostics locale pack, or the embedded default.
    pub pack: Option<radix::module::locale::LocalePack>,
}

/// Kernel-package routing facts for the default engine: the interpreter-shaped configuration the
/// device route prepares with, the resolved device selection and the worker/partition shape.
pub struct KernelRouting<'a> {
    /// Interpreter-shaped analysis configuration (reader locale, safe-kernel tier, device mode).
    pub config: &'a radix::module::driver::Config,
    /// The resolved device selection; never `interpreter`, which the caller keeps on the oracle.
    pub selection: radix::program::mir::DeviceSelection,
    /// CPU workers and partitions the device session is opened with.
    pub shape: crate::package::mir::CpuDeviceShape,
    /// Why the JIT must prepare this unit like the interpreter's package route (it declares an
    /// `@ cli` entry, or is a lone file importing a sibling module), or `None`. A kernel-free
    /// program is then compiled over that preparation instead of the generic compile, which binds
    /// no operands and links no sibling imports. A build with no device runtime has no such route
    /// and declines with this reason.
    pub package_prep: Option<crate::engine_route::HostFallback>,
    /// How a device failure the JIT-run program raises is rendered, as the interpreter's route
    /// renders it.
    pub rendering: &'a FailureRendering,
    /// Whether a run artifact was requested. A kernel-free input that needs host-only stats uses
    /// the interpreter, which owns the ordinary host meter.
    pub stats: bool,
}

/// The clif-jit half of `faber run` without `--target`.
///
/// A program that declares kernels (`kernels` is `Some`) first takes the kernel-package route:
/// the host half JIT-compiles against the device-session bridge and kernels dispatch through the
/// same session the interpreted device route opens, on the resolved device with its worker and
/// partition shape. Any other program compiles through the same route as [`cmd_run_clif_jit`].
/// When the compiler returns a JIT image the program runs exactly as the explicit target runs
/// it and this function never returns. A [`DefaultDecline`] means the lane declined at compile
/// time and nothing program-visible has run; the caller refuses every decline it names.
/// [`DefaultDecline::Refused`] carries the kernel package route's own refusal. The route is decided only from the
/// compile-time result: a program that accepted and then trapped or exited
/// nonzero on the JIT owns its process inside `run_image` and is never re-run, so there is no
/// double output and no second side effect.
///
/// `note` (the run `--debug` switch) names the engine on stderr on acceptance; the note never
/// writes stdout. The caller decides whether this route is eligible; this function does not
/// inspect other run options. Locale overrides have the same meanings as for
/// `cmd_run_clif_jit`. An accepted image discards compile diagnostics, including warnings,
/// before execution. Declining can still read/analyze/compile inputs, but never executes
/// program code.
#[allow(clippy::too_many_arguments)]
pub fn run_default_engine_or_decline(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: crate::package::KernelPolicy,
    routing: crate::package::HostRunRouting,
    program_args: &[String],
    note: bool,
    banner: EngineBanner,
    kernels: Option<&KernelRouting<'_>>,
) -> DefaultDecline {
    run_default_engine_or_decline_with_script_path(
        input,
        None,
        locale,
        diagnostics_locale,
        kernel,
        routing,
        program_args,
        note,
        banner,
        kernels,
    )
}

/// Like [`run_default_engine_or_decline`], installing `script_path` on `norma:process.script_path()`
/// when executing the accepted JIT image.
#[allow(clippy::too_many_arguments)]
pub fn run_default_engine_or_decline_with_script_path(
    input: &Path,
    script_path: Option<&Path>,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: crate::package::KernelPolicy,
    routing: crate::package::HostRunRouting,
    program_args: &[String],
    note: bool,
    banner: EngineBanner,
    kernels: Option<&KernelRouting<'_>>,
) -> DefaultDecline {
    let isolated_scratch = if routing.no_package {
        match tempfile::Builder::new().prefix("faber-run-clif-").tempdir() {
            Ok(dir) => Some(dir),
            Err(error) => {
                return DefaultDecline::Refused(vec![
                    Diagnostic::io_error(input, &error).with_bridged_id(
                        radix::module::diagnostics::DiagnosticId::SourceStageFailed,
                    ),
                ]);
            }
        }
    } else {
        None
    };
    let effective_input = if let Some(dir) = isolated_scratch.as_ref() {
        match crate::package::stage_no_package_source(input, dir.path()) {
            Ok(staged) => staged,
            Err(diag) => {
                drop(isolated_scratch);
                return DefaultDecline::Refused(vec![*diag]);
            }
        }
    } else {
        input.to_path_buf()
    };
    run_default_engine_with_staged(
        &effective_input,
        script_path,
        routing.no_package.then_some(input),
        isolated_scratch.map(StagedScratch::Dir),
        locale,
        diagnostics_locale,
        kernel,
        routing,
        program_args,
        note,
        banner,
        kernels,
    )
}

/// Execute an already-staged temporary source file (such as `faber shell -c` / `-e` / `-`) on the
/// default JIT engine, dropping `scratch` before process exit and remapping any pre-execution
/// diagnostics back to `display_path`.
#[allow(clippy::too_many_arguments)]
pub fn run_staged_engine_or_decline(
    staged_input: &Path,
    display_path: &Path,
    scratch: StagedScratch,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: crate::package::KernelPolicy,
    routing: crate::package::HostRunRouting,
    program_args: &[String],
    note: bool,
    banner: EngineBanner,
    kernels: Option<&KernelRouting<'_>>,
) -> DefaultDecline {
    run_default_engine_with_staged(
        staged_input,
        None,
        Some(display_path),
        Some(scratch),
        locale,
        diagnostics_locale,
        kernel,
        routing,
        program_args,
        note,
        banner,
        kernels,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_default_engine_with_staged(
    effective_input: &Path,
    script_path: Option<&Path>,
    remap_display: Option<&Path>,
    scratch: Option<StagedScratch>,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: crate::package::KernelPolicy,
    routing: crate::package::HostRunRouting,
    program_args: &[String],
    note: bool,
    banner: EngineBanner,
    kernels: Option<&KernelRouting<'_>>,
) -> DefaultDecline {
    let cleanup = scratch.map(|guard| std::rc::Rc::new(std::cell::RefCell::new(Some(guard))));
    exit_with_cli_help_if_requested(
        kernels.map(|routing| routing.config),
        effective_input,
        program_args,
    );
    let _pending_script_path = PendingScriptPathGuard::new(script_path);
    if let Some(kernel_routing) = kernels
        && let Err(mut decline) = try_kernel_route(
            KernelEntry::Default {
                routing: kernel_routing,
                note,
                banner,
                pre_exec_cleanup: cleanup.clone(),
                allow_direct_host: !kernel_routing.stats && remap_display.is_none(),
            },
            effective_input,
            program_args,
        )
    {
        if let Some(display) = remap_display
            && let DefaultDecline::Refused(diagnostics) = &mut decline
        {
            crate::package::remap_staged_diagnostic_paths(diagnostics, effective_input, display);
        }
        if let Some(guard) = &cleanup {
            drop(guard.borrow_mut().take());
        }
        return decline;
    }
    let mut compiled = compile_jit(
        effective_input,
        locale,
        diagnostics_locale,
        kernel,
        routing,
        kernels.and_then(|k| k.config.import_base_override.clone()),
        program_args,
        &kernels
            .map(|k| k.config.diagnostic_policy.clone())
            .unwrap_or_default(),
    );
    if let Some(display) = remap_display {
        match &mut compiled {
            JitCompile::ConfigFailed(diagnostic) => {
                crate::package::remap_staged_diagnostic_paths(
                    std::slice::from_mut(&mut **diagnostic),
                    effective_input,
                    display,
                );
            }
            JitCompile::Declined { diagnostics, .. } | JitCompile::Accepted { diagnostics, .. } => {
                crate::package::remap_staged_diagnostic_paths(
                    diagnostics,
                    effective_input,
                    display,
                );
            }
        }
    }
    if let Some(guard) = &cleanup {
        drop(guard.borrow_mut().take());
    }
    let (diagnostics, locale_pack) = match compiled {
        JitCompile::Accepted { image, .. } => {
            if banner == EngineBanner::Show {
                eprintln!("engine: clif-jit");
            }
            if note {
                eprintln!("debug: engine: clif-jit (default)");
            }
            // Keep compile warnings on the explicit target's reporting surface. The
            // default route must not add engine-dependent diagnostics to program stderr.
            run_image_with_script_path(&image, program_args, script_path);
        }
        JitCompile::ConfigFailed(diagnostic) => {
            return DefaultDecline::Refused(vec![*diagnostic]);
        }
        JitCompile::Declined {
            diagnostics,
            locale_pack,
        } => (diagnostics, locale_pack),
    };
    drop(locale_pack);
    decline_for(&diagnostics)
}

/// Whether `diagnostic` is a `clif-jit`-specific backend decline (valid MIR was lowered, and
/// only the Cranelift JIT lane declined it) rather than a source, MIR-lowering, AIR, or
/// configuration failure that no run engine can accept.
fn is_clif_engine_decline(diagnostic: &Diagnostic) -> bool {
    if diagnostic.diagnostic_id()
        == Some(radix::module::diagnostics::DiagnosticId::LaneRequiresMirBackedTarget)
        || diagnostic.code == Some("TARGETLANE001")
    {
        return true;
    }
    if diagnostic.args.iter().any(|arg| arg.name == "category")
        && diagnostic.args.iter().any(|arg| arg.name == "shape")
        && diagnostic.args.iter().any(|arg| arg.name == "detail")
    {
        return true;
    }
    diagnostic
        .issue()
        .is_some_and(|issue| issue.starts_with("leaf_unsupported_on_target"))
}

/// Classify a compile-time decline: source, MIR-lowering, AIR, and configuration failures are
/// reported directly with their own diagnostic and exit status (typically `E1765` / exit `65`),
/// while a `clif-jit`-specific backend decline becomes `ENGINE001` (`E0051`, exit `69`).
fn decline_for(diagnostics: &[Diagnostic]) -> DefaultDecline {
    let mut errors = diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error());
    let Some(first) = errors.next() else {
        return DefaultDecline::Announce(crate::engine_route::HostFallback::JitDeclined(
            "the compiler produced no executable image".to_owned(),
        ));
    };
    if let Some(clif_decline) = std::iter::once(first)
        .chain(errors)
        .find(|diagnostic| is_clif_engine_decline(diagnostic))
    {
        return DefaultDecline::Announce(crate::engine_route::HostFallback::JitDeclined(
            clif_decline.message.clone(),
        ));
    }
    DefaultDecline::Refused(diagnostics.to_vec())
}

/// Which command is entering the kernel-package route.
#[allow(dead_code)] // Builds without the device runtime have no route to read these fields.
enum KernelEntry<'a> {
    /// `--target clif-jit`: a claimed failure prints and exits, and nothing falls back.
    Explicit {
        /// The run command's interpreter-shaped configuration, `None` if it failed to build.
        analysis: Option<(
            radix::module::driver::Config,
            Option<radix::module::locale::LocalePack>,
        )>,
        /// Resolved device selection; reference has no device session and is refused for kernels.
        selection: radix::program::mir::DeviceSelection,
        /// Requested worker and partition shape for device-session admission.
        shape: crate::package::mir::CpuDeviceShape,
        /// How a claimed failure's diagnostics are rendered.
        diagnostic_mode: radix::services::DiagnosticMode,
        /// The entry declares an `@ cli` surface the JIT must bind.
        package_prep: bool,
        /// `--no-package` isolated staging needs caller-owned path remapping.
        no_package: bool,
        /// Refuse bridge routes that cannot report host cold-start phases.
        stats: bool,
        /// Preparation clocks from route selection, if it reaches validated MIR.
        route_timing: &'a std::cell::Cell<Option<radix::program::mir::MirPreparationTiming>>,
    },
    /// The default engine: a refused host half is refused with `ENGINE001`.
    Default {
        /// The resolved device facts and interpreter setup.
        routing: &'a KernelRouting<'a>,
        /// The run `--debug` switch.
        note: bool,
        /// Whether to emit the engine and device receipt banners on stderr.
        banner: EngineBanner,
        /// Optional staged temporary backing released before executing the JIT image.
        pre_exec_cleanup: Option<PreExecCleanup>,
        /// Whether kernel-free, tensor-free programs may JIT-compile and run directly in one pass.
        allow_direct_host: bool,
    },
}

/// Try the kernel-package route.
///
/// Prepare the unit once. Kernel packages open the device session and execute the host half over
/// the bridge. Kernel-free tensor programs execute over the bridge without device admission, while
/// other kernel-free units return to generic JIT compilation. A claimed failure prints and exits;
/// an accepted run never returns. The explicit target never returns an `Err`.
fn try_kernel_route(
    entry: KernelEntry<'_>,
    input: &Path,
    program_args: &[String],
) -> Result<(), DefaultDecline> {
    #[cfg(all(feature = "mir-clif", feature = "run"))]
    {
        use super::clif_device::{
            HostJitOutcome, HostRoute, run_clif_jit_host_only, run_host_package_explicit,
        };
        return match entry {
            KernelEntry::Explicit {
                analysis,
                diagnostic_mode,
                package_prep,
                no_package,
                stats,
                route_timing,
                ..
            } => {
                if stats && analysis.is_none() {
                    refuse_stats(diagnostic_mode);
                }
                let needs_device = run_host_package_explicit(
                    analysis,
                    input,
                    program_args,
                    diagnostic_mode,
                    package_prep,
                    no_package,
                    stats,
                    route_timing,
                );
                if needs_device {
                    return Err(DefaultDecline::Announce(
                        crate::engine_route::HostFallback::NoDeviceRuntime,
                    ));
                }
                if stats && route_timing.get().is_none() {
                    refuse_stats(diagnostic_mode);
                }
                Ok(())
            }
            KernelEntry::Default {
                routing,
                note,
                banner,
                pre_exec_cleanup,
                allow_direct_host,
            } => match run_clif_jit_host_only(
                routing.config,
                input,
                program_args,
                HostRoute::Default {
                    debug_note: note,
                    banner,
                    pre_exec_cleanup,
                    rendering: routing.rendering,
                    allow_direct_host,
                },
                routing.package_prep.is_some(),
            ) {
                HostJitOutcome::RequiresDevicePlugin => Err(DefaultDecline::Announce(
                    crate::engine_route::HostFallback::NoDeviceRuntime,
                )),
                HostJitOutcome::KernelFree if routing.stats => Err(DefaultDecline::Announce(
                    crate::engine_route::HostFallback::Stats,
                )),
                HostJitOutcome::KernelFree => Ok(()),
                HostJitOutcome::PrepareFailed(diagnostics) if routing.stats => {
                    Err(DefaultDecline::Refused(diagnostics))
                }
                HostJitOutcome::PrepareFailed(_) => Ok(()),
                HostJitOutcome::Failed(diagnostics) | HostJitOutcome::Refused(diagnostics) => {
                    Err(DefaultDecline::Refused(diagnostics))
                }
                HostJitOutcome::HostDeclined(diagnostics) => Err(DefaultDecline::Announce(
                    crate::engine_route::HostFallback::JitDeclined(
                        diagnostics.first().map_or_else(
                            || "the JIT refused the host program".to_owned(),
                            |diagnostic| diagnostic.message.clone(),
                        ),
                    ),
                )),
            },
        };
    }
    #[cfg(not(all(feature = "mir-clif", feature = "run")))]
    {
        let _program_args = program_args;
        match entry {
            KernelEntry::Explicit { .. } => Ok(()),
            KernelEntry::Default { routing, .. } => {
                if routing.stats {
                    Err(DefaultDecline::Announce(
                        crate::engine_route::HostFallback::Stats,
                    ))
                } else if let Some(reason) = &routing.package_prep {
                    Err(DefaultDecline::Announce(reason.clone()))
                } else {
                    match super::mir::package_declares_kernels(routing.config, input) {
                        Ok(true) => Err(DefaultDecline::Announce(
                            crate::engine_route::HostFallback::NoDeviceRuntime,
                        )),
                        Ok(false) | Err(_) => Ok(()),
                    }
                }
            }
        }
    }
}

thread_local! {
    static PENDING_SCRIPT_PATH: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Scoped guard that stages an optional script path for [`run_device_image`] on the calling
/// thread and restores the previous value when dropped.
pub struct PendingScriptPathGuard(Option<PathBuf>);

impl PendingScriptPathGuard {
    /// Install `script_path` as the pending path for any device-bridge image handoff on this thread.
    #[must_use]
    pub fn new(script_path: Option<&Path>) -> Self {
        let previous =
            PENDING_SCRIPT_PATH.with(|slot| slot.replace(script_path.map(Path::to_path_buf)));
        Self(previous)
    }
}

impl Drop for PendingScriptPathGuard {
    fn drop(&mut self) {
        let previous = self.0.take();
        PENDING_SCRIPT_PATH.with(|slot| *slot.borrow_mut() = previous);
    }
}

/// Hand the process to the JIT image and exit with the program's own status.
///
/// The runtime returns on normal completion after arena cleanup and stdout
/// flushing; this function then exits explicitly. Runtime traps and uncaught
/// failures can exit before that return. No Rust panic is required for either path.
pub fn run_image(image: &radix::module::ClifJitOutput, program_args: &[String]) -> ! {
    run_image_with_script_path(image, program_args, None)
}

/// Hand the process to the JIT image with an optional script path for `norma:process.script_path()`.
pub fn run_image_with_script_path(
    image: &radix::module::ClifJitOutput,
    program_args: &[String],
    script_path: Option<&Path>,
) -> ! {
    run_image_with_entry_policy(image, program_args, script_path, true, None)
}

/// Hand a plain host JIT image to the runtime, enforcing an explicit entry function
/// and taking any staged script path for `norma:process.script_path()`.
pub(super) fn run_host_image(image: &radix::module::ClifJitOutput, program_args: &[String]) -> ! {
    let script_path = PENDING_SCRIPT_PATH.with(|slot| slot.borrow_mut().take());
    run_image_with_entry_policy(image, program_args, script_path.as_deref(), true, None)
}

/// Hand a device-route image to the runtime; explicit device programs may intentionally be
/// library-shaped (for example, a kernel declaration with no host `incipit`). Default-device
/// callers perform their own runner-compatible entry check before this handoff.
pub fn run_device_image(image: &radix::module::ClifJitOutput, program_args: &[String]) -> ! {
    run_device_image_with_capability_provider(image, program_args, None)
}

/// Hand a device-route image to the runtime with an optional session-scoped capability provider.
pub fn run_device_image_with_capability_provider(
    image: &radix::module::ClifJitOutput,
    program_args: &[String],
    capability_provider: Option<faber_leaf_core::machine_capability::CapabilityProvider>,
) -> ! {
    let script_path = PENDING_SCRIPT_PATH.with(|slot| slot.borrow_mut().take());
    run_image_with_entry_policy(
        image,
        program_args,
        script_path.as_deref(),
        false,
        capability_provider,
    )
}

fn run_image_with_entry_policy(
    image: &radix::module::ClifJitOutput,
    program_args: &[String],
    script_path: Option<&Path>,
    require_entry: bool,
    capability_provider: Option<faber_leaf_core::machine_capability::CapabilityProvider>,
) -> ! {
    // MIR's runner refuses a library-shaped unit before invoking the always-present host shim;
    // that shim alone would otherwise return zero and incorrectly make an entry-less program pass.
    if require_entry && !image.program.has_entry() {
        eprintln!("error: {}", radix_mir::names::NO_ENTRY_FUNCTION);
        crate::exit_status::exit_with(crate::exit_status::SOFTWARE);
    }
    let script_path_arg = script_path.map(|path| path.to_string_lossy().into_owned());
    // SAFETY: `incipit` is this program's own `faber_clif_incipit`, a
    // C-ABI `(arena pointer) -> i32` function. `run_program_with_capability_provider` supplies a
    // live root arena, initializes process-wide runtime state, and scopes the optional capability
    // provider after startup reset. The borrowed image keeps the entry callable for the whole call,
    // and its registered runtime symbols point into the runtime linked into this process. Both
    // stay alive whether execution returns a status or terminates the process directly.
    let status = unsafe {
        faber_rt_clif::run_program_with_capability_provider(
            program_args.to_vec(),
            script_path_arg,
            capability_provider,
            image.program.incipit(),
        )
    };
    // `std::process::exit` skips thread-local destructors, so explicitly tear down the bridge
    // first to send `Message::Close` and reap any locally spawned cluster worker processes.
    super::clif_device::teardown_device_bridge();
    crate::exit_status::exit_with(status);
}
