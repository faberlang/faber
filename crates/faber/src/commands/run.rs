#![cfg(feature = "runner")]

//! Execution routing for source paths, command strings, the REPL, and the hidden FMIR image runner.
//!
//! With `runner` enabled, parsed CLI arguments enter here and produce process effects, not compiler
//! artifacts. `radix` owns analysis, coherent HIR/MIR companion state, lowering, and validation;
//! `faber_cli::package` owns package, compiled-target, cluster, and device orchestration. This
//! module resolves product options, supplies stdio hosts/arguments, and reports execution outcomes.
//!
//! `cmd_run` first absolutizes the input without canonicalizing it and rejects recognized built
//! FMIR filenames. Cluster placement takes precedence over ordinary engine selection and requires
//! the CPU device-session route. Otherwise an explicit target delegates to its engine; an absent
//! compiled-target feature is a usage error. With no target, eligible inputs try Cranelift JIT when
//! compiled in; a program that declares kernels runs its host half on the JIT against the device
//! session the resolved `--device`, `--threads` and `--partitions` select. Only a compile-time
//! decline permits interpretation: an execution failure is never retried. Runner-only options,
//! ZIP archives, CLI entries, and certain imports prevent this JIT attempt. Every landing on the
//! interpreter other than `--device reference` is announced once (`ENGINE001`) before the program
//! starts, and `--strict-engine` or `[run] strict-engine` turns it into a refusal.
//!
//! Interpretation accepts packages, manifestless files, and extracted ZIP packages. Parsed numeric
//! CLI counts must be positive; route resolution checks device/worker/partition compatibility
//! before interpreter launch. Package services carry analyzed state through MIR validation; this
//! module retains configuration and run/statistics outcomes, not independently assembled arenas.
//! A device refusal is final, not permission for silent reference fallback. `None` from a device
//! attempt means no execution occurred and reference interpretation may proceed.
//!
//! Effects include source/manifest reads, temporary extraction, optional statistics writes,
//! process-wide runner configuration, and program/host effects. Compiled routes can launch tools;
//! device and cluster routes can prepare images and open runtimes or worker connections.
//! Diagnostics go to stderr and failures generally exit through `faber_cli::exit_status`. Reporting
//! statistics is diagnostic measurement, not a performance guarantee. Archive guards need explicit
//! drops before process exit; some early/fatal paths bypass cleanup. `crate::script` owns
//! interpreted exit/abort trapping and always serves `-c` and the REPL. Built images instead enter
//! through `cmd_fmir_run_image` and the package image services.

use crate::cli::{FmirRunArgs, ReplArgs, RunArgs};
use crate::script::{
    interpret_source, interpret_source_or_exit, print_run_source_error, raw_exit_code,
    status_for_run_source_error,
};
use faber_cli::exit_status;
use faber_cli::input_shape::locale_without_package_error;
use faber_cli::package::{self, DeviceChoice};
use radix::module::diagnostics::Diagnostic;
use radix::module::mir::StdioHost;
use radix::program::mir::DeviceSelection;
use std::fs;
use std::io;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use super::run_stats::{self, RunStatsArtifact};

/// Execute a source path after input-shape checks and engine/device-route selection.
///
/// The caller supplies parsed `RunArgs` with positive worker/partition counts and has already
/// installed library lookup policy. FMIR filename and reader-locale shape checks precede routing;
/// these checks do not certify that the source exists or is valid. Cluster placement, when given,
/// takes precedence over ordinary engine dispatch and permits only the CPU runner route.
///
/// Explicit compiled engines own their configuration and never return; runner-only option checks
/// below dispatch do not apply to those engines. The runner resolves device/worker/partition
/// compatibility before launch. Its optional shuffle seed configures process-wide iteration order
/// only once. `--no-diagnostics` selects compact output, not silence. Forwarded `args.args`
/// contains program arguments only; this adapter does not prepend the tool's argv.
///
/// Returns on successful interpreted completion; input errors, execution failures, and engines that
/// own the process can exit instead. Requested statistics writes may replace an execution status
/// with a reporting failure. Denial-code names are validated, but neither those codes nor
/// `deny_warnings` are installed as an interpreter warning policy here.
pub(super) fn cmd_run(args: RunArgs) {
    if matches!(args.target, Some(crate::cli::RunTarget::Runner)) {
        eprintln!(
            "error: `runner` is no longer a `faber run` target; use `--device reference` to select the MIR runner"
        );
        exit_status::exit_usage();
    }
    crate::commands::validate_deny_codes(&args.deny);
    let diagnostic_mode = if args.no_diagnostics {
        radix::services::DiagnosticMode::Normal
    } else {
        radix::services::DiagnosticMode::Diagnostics
    };
    // Package discovery and execution require absolute inputs; resolve the
    // caller-relative path before any route selection or package handoff.
    let input_path = package::absolutize_path(&args.path);
    if let Some(message) = fmir_image_input_error(&input_path) {
        eprintln!("error: {message}");
        exit_status::exit_usage();
    }
    if let Some(message) = locale_without_package_error(
        args.locale.as_deref(),
        &[args.path.display().to_string()],
        false,
    ) {
        eprintln!("error: {message}");
        exit_status::exit_usage();
    }

    // Fallbacks are announced (or, under strict engine mode, refused) from several depths of the
    // run, so the policy and the pack that renders it are installed once, before any route.
    faber_cli::engine_route::configure(
        package::resolve_strict_engine(args.strict_engine, &input_path),
        analysis_config(
            &input_path,
            args.locale.as_deref(),
            args.diagnostics_locale.as_deref(),
            args.device_mode.to_compiler(),
        )
        .ok()
        .and_then(|(_, pack)| pack),
    );

    // Cluster topology owns placement and admission; letting an ordinary engine claim the run
    // first would ignore the requested worker endpoints and their budgets.
    if args.cluster.is_some() {
        #[cfg(feature = "device-runtime")]
        {
            run_cluster(&args, &input_path, diagnostic_mode);
            return;
        }
        #[cfg(not(feature = "device-runtime"))]
        {
            eprintln!("error: cluster execution requires device-runtime");
            exit_status::exit_usage();
        }
    }

    // `Some` is a fallback to the interpreter that is announced before it starts; `None` is the
    // oracle (`--device reference`), or a failure the interpreter route reports without running.
    let fallback = match args.target {
        // An explicit interpreter and a default-engine decline converge here; keep their execution
        // and failure handling shared so fallback cannot acquire different semantics.
        Some(crate::cli::RunTarget::Runner) => None,
        #[cfg(feature = "hir-ts")]
        Some(crate::cli::RunTarget::Ts) => package::cmd_run_ts(
            &input_path,
            args.locale.as_deref(),
            args.diagnostics_locale.as_deref(),
            args.device_mode.to_compiler(),
            &args.args,
            diagnostic_mode,
        ),
        #[cfg(not(feature = "hir-ts"))]
        Some(crate::cli::RunTarget::Ts) => {
            eprintln!(
                "error: this faber build has no TypeScript target; rebuild with feature `hir-ts`"
            );
            exit_status::exit_usage();
        }
        #[cfg(feature = "hir-go")]
        Some(crate::cli::RunTarget::Go) => package::cmd_run_go(
            &input_path,
            args.locale.as_deref(),
            args.diagnostics_locale.as_deref(),
            args.device_mode.to_compiler(),
            &args.args,
            diagnostic_mode,
        ),
        #[cfg(not(feature = "hir-go"))]
        Some(crate::cli::RunTarget::Go) => {
            eprintln!("error: this faber build has no Go target; rebuild with feature `hir-go`");
            exit_status::exit_usage();
        }
        #[cfg(feature = "mir-llvm")]
        Some(crate::cli::RunTarget::LlvmHost) => package::cmd_run_llvm_host(
            &input_path,
            args.locale.as_deref(),
            args.diagnostics_locale.as_deref(),
            args.device_mode.to_compiler(),
            args.safe,
            &args.args,
            diagnostic_mode,
        ),
        #[cfg(not(feature = "mir-llvm"))]
        Some(crate::cli::RunTarget::LlvmHost) => {
            eprintln!(
                "error: this faber build has no LLVM target; rebuild with feature `mir-llvm`"
            );
            exit_status::exit_usage();
        }
        #[cfg(feature = "mir-clif")]
        Some(crate::cli::RunTarget::ClifJit) => package::cmd_run_clif_jit(
            &input_path,
            args.locale.as_deref(),
            args.diagnostics_locale.as_deref(),
            args.device_mode.to_compiler(),
            analysis_config(
                &input_path,
                args.locale.as_deref(),
                args.diagnostics_locale.as_deref(),
                args.device_mode.to_compiler(),
            )
            .ok(),
            &args.args,
            diagnostic_mode,
        ),
        #[cfg(not(feature = "mir-clif"))]
        Some(crate::cli::RunTarget::ClifJit) => {
            eprintln!(
                "error: this faber build has no Cranelift target; rebuild with feature `mir-clif`"
            );
            exit_status::exit_usage();
        }
        // The default engine tries the Cranelift JIT first and falls back to the MIR interpreter on
        // any compile-time decline. Explicit reference runs stay on the interpreter.
        None => match default_engine_route(&args, &input_path, diagnostic_mode) {
            EngineRoute::Interpret(fallback) => fallback,
            EngineRoute::Finished => return,
        },
    };

    if let Some(seed) = args.shuffle_seed {
        if !radix::module::mir::configure_shuffle_seed(seed) {
            eprintln!("note: shuffle seed already configured; the first value stays in effect");
        }
    }
    enable_device_counter_report(args.debug);

    // Resolve device policy before interpretation so unsupported combinations produce a structured
    // refusal instead of launching with a silently ignored worker or partition count.
    let (selection, workers) = match resolve_route_options(&args, &input_path) {
        Ok(options) => options,
        Err(diagnostic) => {
            let status = exit_status::status_for_run_diagnostic(&diagnostic);
            eprint_run_diagnostics(
                std::slice::from_ref(diagnostic.as_ref()),
                diagnostic_mode,
                None,
                eprint_route_diagnostics,
            );
            std::process::exit(status);
        }
    };

    if let Some(reason) = &fallback {
        faber_cli::engine_route::note_host_interpreter(reason);
    }

    interpret_path(
        &input_path,
        &args.args,
        args.locale.as_deref(),
        args.diagnostics_locale.as_deref(),
        args.device_mode.to_compiler(),
        args.safe,
        selection,
        cpu_device_shape(&args, workers),
        args.stats,
        args.stats_file.as_ref(),
        diagnostic_mode,
    );
}

/// What the no-target route's JIT attempt left for `cmd_run` to do.
enum EngineRoute {
    /// The interpreter route follows. `Some` names why the host half executes on the slow MIR
    /// interpreter, to be announced before it starts; `None` is the oracle (`--device reference`)
    /// or a failure the interpreter route reports itself without running anything.
    Interpret(Option<faber_cli::engine_route::HostFallback>),
    /// The run is over: the JIT refused the host half of a kernel program and the interpreter
    /// already ran it, over the package preparation the JIT attempt had made. A failure of that
    /// run has been reported and ended the process.
    Finished,
}

/// Run the no-target route's JIT attempt, or say why the run belongs to the interpreter.
///
/// `EngineRoute::Interpret(None)` means the interpreter route follows without an announcement:
/// `--device reference` is the oracle by request, and a route-resolution, configuration, source or
/// device-admission failure is reported by the interpreter route itself before any program code
/// runs. `Interpret(Some(_))` names why the host half will execute on the slow MIR interpreter.
/// An accepted JIT image owns the process and never returns.
///
/// Options only the interpreter serves (statistics, shuffle seeds, ZIP archives, recognized CLI
/// entries, and manifestless files with sibling imports) skip the attempt with their reason. Every
/// other input is attempted: a program that declares kernels runs its host half on the JIT against
/// the device session the resolved `--device`, `--threads` and `--partitions` select, and any
/// other program compiles as one host program. Nothing here prepares the package a second time to
/// choose the route: the kernel route decides from its single preparation, and when it must
/// interpret a kernel program it does so over that same preparation (`Finished`).
///
/// A declined attempt can still read and analyze inputs but never executes program code, except
/// the kernel route's own interpreter run. Cluster placement is handled before this helper is
/// called.
fn default_engine_route(
    args: &RunArgs,
    input_path: &Path,
    diagnostic_mode: radix::services::DiagnosticMode,
) -> EngineRoute {
    use faber_cli::engine_route::HostFallback;
    // Route-resolution failures stay with the interpreter path so its normal reporting owns them.
    let Ok((selection, workers)) = resolve_route_options(args, input_path) else {
        return EngineRoute::Interpret(None);
    };
    if selection == DeviceSelection::Reference {
        return EngineRoute::Interpret(None);
    }
    if args.stats || args.stats_file.is_some() {
        return EngineRoute::Interpret(Some(HostFallback::Stats));
    }
    if args.shuffle_seed.is_some() {
        return EngineRoute::Interpret(Some(HostFallback::ShuffleSeed));
    }
    if super::archive::is_zip_archive(input_path) {
        return EngineRoute::Interpret(Some(HostFallback::Archive));
    }
    #[cfg(feature = "mir-clif")]
    {
        // The interpreter's package CLI route binds authored operands and options. The JIT route
        // does not bind those option values, so running there could silently use defaults.
        if input_declares_cli_entry(input_path) {
            return EngineRoute::Interpret(Some(HostFallback::CliEntry));
        }
        // A lone `.fab` file that imports a sibling module links through the package route on
        // the interpreter (`norma:` and kernel imports are its exceptions); the single-file clif
        // compile resolves no file imports, so those files keep the interpreter rather than
        // silently unlink them.
        if package::manifestless_file_declares_non_kernel_import(input_path) {
            return EngineRoute::Interpret(Some(HostFallback::FileImports));
        }
        // A test-only file has nothing to run; the interpreter route names that refusal, so the
        // JIT must not silently run its empty program.
        if package::manifestless_file_is_test_only(input_path) {
            return EngineRoute::Interpret(None);
        }
        let Ok((config, diagnostics_locale_pack)) = script_package_config(
            input_path,
            args.locale.as_deref(),
            args.diagnostics_locale.as_deref(),
            args.device_mode.to_compiler(),
            args.safe,
        ) else {
            return EngineRoute::Interpret(None);
        };
        let counters = || enable_device_counter_report(args.debug);
        let routing = package::KernelRouting {
            config: &config,
            selection,
            shape: cpu_device_shape(args, workers),
            before_interpreter: &counters,
        };
        match package::run_default_engine_or_decline(
            input_path,
            args.locale.as_deref(),
            args.diagnostics_locale.as_deref(),
            args.device_mode.to_compiler(),
            &args.args,
            args.debug,
            Some(&routing),
        ) {
            package::DefaultDecline::Announce(reason) => EngineRoute::Interpret(Some(reason)),
            package::DefaultDecline::Silent => EngineRoute::Interpret(None),
            package::DefaultDecline::Interpreted(Ok(())) => EngineRoute::Finished,
            // The interpreted device route's failure, reported as `interpret_path` reports it.
            package::DefaultDecline::Interpreted(Err(diagnostics)) => {
                eprint_run_diagnostics(
                    &diagnostics,
                    diagnostic_mode,
                    diagnostics_locale_pack.as_ref(),
                    eprint_route_diagnostics,
                );
                exit_status::exit_for_run_diagnostics(&diagnostics);
            }
        }
    }
    #[cfg(not(feature = "mir-clif"))]
    {
        let _ = (workers, diagnostic_mode);
        EngineRoute::Interpret(Some(HostFallback::NoJitInBuild))
    }
}

/// Turn on Metal's end-of-run counters report when `--debug` asks for it.
///
/// Only the interpreter route reports them, so this runs when the interpreter is about to start:
/// from `cmd_run` for an interpreter run, and from the kernel route when the JIT's refusal hands
/// the run to the interpreter. Without the Metal device runtime it does nothing.
fn enable_device_counter_report(debug: bool) {
    let _ = debug;
    #[cfg(all(feature = "device-runtime", target_os = "macos"))]
    if debug {
        radix_device_metal::set_report_counters(true);
    }
}

/// Return source-run refusal guidance for existing files ending in `.fmir` or `.fmir.txt`.
///
/// This is a case-sensitive name check, not an image parser. `None` means the path is not a file,
/// has no UTF-8 filename, or has neither suffix; it does not prove runnable source. Binary images
/// name the hidden `faber __fmir-run` loader, while text images only recommend running source.
pub(super) fn fmir_image_input_error(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    let name = path.file_name()?.to_str()?;
    let shown = path.display();
    if name.ends_with(".fmir") {
        Some(format!(
            "`{shown}` is a built FMIR image, not a runnable input for `faber run`; run the package source with `faber run <package>`, or execute the image with `faber __fmir-run {shown}`"
        ))
    } else if name.ends_with(".fmir.txt") {
        Some(format!(
            "`{shown}` is a built FMIR text image, not a runnable input for `faber run`; run the package source with `faber run <package>`"
        ))
    } else {
        None
    }
}

/// Run an absolute source/package path through explicit CPU cluster placement.
///
/// The caller has checked input shape and supplied `args.cluster`; this handler also refuses its
/// absence. No explicit run target is accepted. Device selection must resolve to CPU
/// (from CLI or manifest), with validated workers/partitions. The cluster service reads topology,
/// checks requested counts against it, opens worker endpoints, and owns package MIR preparation
/// and execution. This path does not extract ZIP inputs or attempt ordinary JIT/device fallback.
///
/// Reader/message locales and safe-kernel policy use the ordinary script configuration. Requested
/// statistics metadata is collected before launch; completed or partially failed runs use the same
/// reporting helpers as local device sessions. Program arguments are passed to the stdio host.
/// Shuffle-seed installation and local debug-counter configuration in `cmd_run` are bypassed.
///
/// Setup errors are reduced to message text and reissued as `PKG001` diagnostics with issue
/// `cluster_configuration_invalid`; the original diagnostic's structured class is not preserved.
/// Execution failures keep the service diagnostics and are not retried. Diagnostics go to stderr;
/// success returns, while failures and artifact-write errors terminate the process.
#[cfg(feature = "device-runtime")]
fn run_cluster(args: &crate::cli::RunArgs, path: &Path, mode: radix::services::DiagnosticMode) {
    let fail = |message: String| -> ! {
        let diagnostic = Diagnostic::error(message.clone())
            .with_code("PKG001")
            .with_arg("issue", "cluster_configuration_invalid")
            .with_arg("detail", message);
        eprint_run_diagnostics(
            std::slice::from_ref(&diagnostic),
            mode,
            None,
            eprint_route_diagnostics,
        );
        exit_status::exit_for_run_diagnostic(&diagnostic);
    };
    if args.target.is_some() {
        fail("cluster placement requires the device-session execution route".into());
    }
    let (selection, workers) =
        resolve_route_options(args, path).unwrap_or_else(|error| fail(error.message.clone()));
    if selection != DeviceSelection::Cpu {
        fail("this cluster prototype requires an explicit cpu device; another class is never substituted".into());
    }
    let topology = args
        .cluster
        .as_deref()
        .unwrap_or_else(|| fail("cluster topology is absent".into()));
    let (config, pack) = script_package_config(
        path,
        args.locale.as_deref(),
        args.diagnostics_locale.as_deref(),
        args.device_mode.to_compiler(),
        args.safe,
    )
    .unwrap_or_else(|error| fail(error.message.clone()));
    let collect = args.stats || args.stats_file.is_some();
    let metadata = if collect {
        Some(run_stats::package_metadata(path).unwrap_or_else(|e| fail(e.message.clone())))
    } else {
        None
    };
    let mut host = StdioHost::with_argumenta(args.args.clone());
    faber_cli::engine_route::note_host_interpreter(&faber_cli::engine_route::HostFallback::Cluster);
    let started = Instant::now();
    match package::cluster::run_package(
        &config,
        path,
        topology,
        args.partitions,
        workers.map(std::num::NonZeroU32::get),
        &mut host,
        collect,
    ) {
        Ok(run) => {
            if let Err(diagnostics) = finish_device_run(
                run,
                metadata,
                started,
                args.stats,
                args.stats_file.as_ref(),
                &mut io::stdout(),
                0,
            ) {
                eprint_run_diagnostics(&diagnostics, mode, pack.as_ref(), eprint_route_diagnostics);
                exit_status::exit_for_run_diagnostics(&diagnostics);
            }
        }
        Err(failure) => {
            let diagnostics = finish_failed_device_run(
                failure,
                metadata,
                started,
                args.stats,
                args.stats_file.as_ref(),
                &mut io::stdout(),
            );
            eprint_run_diagnostics(&diagnostics, mode, pack.as_ref(), eprint_route_diagnostics);
            exit_status::exit_for_run_diagnostics(&diagnostics);
        }
    }
}

/// Execute the interpreter branch on an absolute source/package/archive path.
///
/// Called only after cluster routing, explicit engines, and any eligible default JIT attempt have
/// left the run to the interpreter. `program_args` excludes the tool's argv; locale options select
/// reader and message packs independently. `selection` and `cpu` must already have passed route
/// validation. `stats` enables stdout artifacts; `stats_file == None` disables only the file sink.
/// A bare-source route refuses either statistics request before executing user code, even if the
/// script adapter would later choose package execution for an import or CLI annotation.
///
/// ZIP extraction precedes package routing. The guard must outlive execution and diagnostic
/// remapping; ordinary return and explicit drops remove its tree best-effort. Configuration exits
/// and fatal exits inside reporting/execution can bypass that cleanup. Device attempts, when
/// enabled, precede reference interpretation for both packages and plain files. Only a declined
/// attempt permits the next route; a claimed runtime failure is final.
///
/// Package routes delegate linking, lowering, and execution to the program service. Plain files
/// are read as UTF-8 and passed to `crate::script` with a matching session/host; the adapter can
/// itself select package execution. Returns on successful completion; failures print and exit.
/// Statistics are emitted before reporting errors carried in a measured outcome, so failed runs
/// can retain measurements. Artifact-write failures can replace the execution exit status.
fn interpret_path(
    path: &Path,
    program_args: &[String],
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    safe: bool,
    selection: DeviceSelection,
    cpu: package::mir::CpuDeviceShape,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    diagnostic_mode: radix::services::DiagnosticMode,
) {
    let stats_requested = stats || stats_file.is_some();
    if super::archive::is_zip_archive(path) {
        let archive = match super::archive::extract_package_archive(path) {
            Ok(archive) => archive,
            Err(diagnostic) => {
                eprint_run_diagnostics(
                    std::slice::from_ref(diagnostic.as_ref()),
                    diagnostic_mode,
                    None,
                    eprint_archive_diagnostics,
                );
                exit_status::exit_for_run_diagnostic(diagnostic.as_ref());
            }
        };
        let (config, diagnostics_locale_pack) = match script_package_config(
            archive.package_input(),
            locale,
            diagnostics_locale,
            device_mode,
            safe,
        ) {
            Ok(config) => config,
            Err(diagnostic) => {
                eprint_run_diagnostics(
                    std::slice::from_ref(diagnostic.as_ref()),
                    diagnostic_mode,
                    None,
                    eprint_archive_diagnostics,
                );
                exit_status::exit_for_run_diagnostic(diagnostic.as_ref());
            }
        };
        // Keep the extraction guard alive through execution and diagnostic remapping. Explicit
        // drops on exit paths matter because process termination bypasses the guard's destructor.
        let mut host = StdioHost::with_argumenta(program_args.to_vec());
        #[cfg(feature = "device-runtime")]
        if let Some(result) = try_device_session(
            &config,
            archive.package_input(),
            selection,
            cpu,
            &mut host,
            stats,
            stats_file,
        ) {
            if let Err(mut diagnostics) = result {
                archive.remap_diagnostics(&mut diagnostics);
                eprint_run_diagnostics(
                    &diagnostics,
                    diagnostic_mode,
                    diagnostics_locale_pack.as_ref(),
                    eprint_archive_diagnostics,
                );
                drop(archive);
                exit_status::exit_for_run_diagnostics(&diagnostics);
            }
            drop(archive);
            return;
        }
        if stats_requested {
            let metadata = match run_stats::package_metadata(archive.package_input()) {
                Ok(metadata) => metadata,
                Err(diagnostic) => {
                    eprint_run_diagnostics(
                        std::slice::from_ref(diagnostic.as_ref()),
                        diagnostic_mode,
                        None,
                        eprint_archive_diagnostics,
                    );
                    drop(archive);
                    exit_status::exit_for_run_diagnostic(diagnostic.as_ref());
                }
            };
            let started = Instant::now();
            match radix::program::mir::run_package_mir_with_selection_and_stats(
                &config,
                archive.package_input(),
                selection,
                &package::mir::faber_mir_seams(),
                &mut host,
            ) {
                Err(mut diagnostics) => {
                    archive.remap_diagnostics(&mut diagnostics);
                    eprint_run_diagnostics(
                        &diagnostics,
                        diagnostic_mode,
                        diagnostics_locale_pack.as_ref(),
                        eprint_archive_diagnostics,
                    );
                    eprint_device_run_note(&diagnostics);
                    drop(archive);
                    exit_status::exit_for_run_diagnostics(&diagnostics);
                }
                Ok(outcome) => {
                    let exit = outcome.result.as_ref().err().map_or(0, |diagnostics| {
                        exit_status::status_for_run_diagnostics(diagnostics)
                    });
                    let artifact = RunStatsArtifact::new(
                        metadata,
                        outcome.stats,
                        elapsed_wall_ms(started),
                        exit,
                    );
                    if let Err(error) = run_stats::emit(&artifact, stats, stats_file) {
                        drop(archive);
                        run_stats::exit_for_emit_error("run statistics", &error);
                    }
                    if let Err(mut diagnostics) = outcome.result {
                        archive.remap_diagnostics(&mut diagnostics);
                        eprint_run_diagnostics(
                            &diagnostics,
                            diagnostic_mode,
                            diagnostics_locale_pack.as_ref(),
                            eprint_archive_diagnostics,
                        );
                        eprint_device_run_note(&diagnostics);
                        drop(archive);
                        exit_status::exit_for_run_diagnostics(&diagnostics);
                    }
                }
            }
        } else if let Err(mut diagnostics) = radix::program::mir::run_package_mir_with_selection(
            &config,
            archive.package_input(),
            selection,
            &package::mir::faber_mir_seams(),
            &mut host,
        ) {
            archive.remap_diagnostics(&mut diagnostics);
            eprint_run_diagnostics(
                &diagnostics,
                diagnostic_mode,
                diagnostics_locale_pack.as_ref(),
                eprint_archive_diagnostics,
            );
            eprint_device_run_note(&diagnostics);
            drop(archive);
            exit_status::exit_for_run_diagnostics(&diagnostics);
        }
        return;
    }

    if is_package_interpret_input(path) {
        let (config, diagnostics_locale_pack) =
            match script_package_config(path, locale, diagnostics_locale, device_mode, safe) {
                Ok(config) => config,
                Err(diagnostic) => {
                    eprint_run_diagnostics(
                        std::slice::from_ref(diagnostic.as_ref()),
                        diagnostic_mode,
                        None,
                        super::eprint_compile_diagnostics,
                    );
                    exit_status::exit_for_run_diagnostic(diagnostic.as_ref());
                }
            };
        let mut host = StdioHost::with_argumenta(program_args.to_vec());
        // Device selection precedes reference execution. A session refusal must not be mistaken
        // for an unsupported route and retried after any part of the program has run.
        #[cfg(feature = "device-runtime")]
        if let Some(result) =
            try_device_session(&config, path, selection, cpu, &mut host, stats, stats_file)
        {
            if let Err(diagnostics) = result {
                eprint_run_diagnostics(
                    &diagnostics,
                    diagnostic_mode,
                    diagnostics_locale_pack.as_ref(),
                    eprint_route_diagnostics,
                );
                exit_status::exit_for_run_diagnostics(&diagnostics);
            }
            return;
        }
        if stats_requested {
            let metadata = match run_stats::package_metadata(path) {
                Ok(metadata) => metadata,
                Err(diagnostic) => {
                    eprint_run_diagnostics(
                        std::slice::from_ref(diagnostic.as_ref()),
                        diagnostic_mode,
                        None,
                        super::eprint_compile_diagnostics,
                    );
                    exit_status::exit_for_run_diagnostic(diagnostic.as_ref());
                }
            };
            let started = Instant::now();
            match radix::program::mir::run_package_mir_with_selection_and_stats(
                &config,
                path,
                selection,
                &package::mir::faber_mir_seams(),
                &mut host,
            ) {
                Err(diagnostics) => {
                    eprint_run_diagnostics(
                        &diagnostics,
                        diagnostic_mode,
                        diagnostics_locale_pack.as_ref(),
                        super::eprint_compile_diagnostics,
                    );
                    eprint_device_run_note(&diagnostics);
                    exit_status::exit_for_run_diagnostics(&diagnostics);
                }
                Ok(outcome) => {
                    let exit = outcome.result.as_ref().err().map_or(0, |diagnostics| {
                        exit_status::status_for_run_diagnostics(diagnostics)
                    });
                    let artifact = RunStatsArtifact::new(
                        metadata,
                        outcome.stats,
                        elapsed_wall_ms(started),
                        exit,
                    );
                    if let Err(error) = run_stats::emit(&artifact, stats, stats_file) {
                        run_stats::exit_for_emit_error("run statistics", &error);
                    }
                    if let Err(diagnostics) = outcome.result {
                        eprint_run_diagnostics(
                            &diagnostics,
                            diagnostic_mode,
                            diagnostics_locale_pack.as_ref(),
                            super::eprint_compile_diagnostics,
                        );
                        eprint_device_run_note(&diagnostics);
                        exit_status::exit_for_run_diagnostics(&diagnostics);
                    }
                }
            }
        } else if let Err(diagnostics) = radix::program::mir::run_package_mir_with_selection(
            &config,
            path,
            selection,
            &package::mir::faber_mir_seams(),
            &mut host,
        ) {
            eprint_run_diagnostics(
                &diagnostics,
                diagnostic_mode,
                diagnostics_locale_pack.as_ref(),
                super::eprint_compile_diagnostics,
            );
            eprint_device_run_note(&diagnostics);
            exit_status::exit_for_run_diagnostics(&diagnostics);
        }
        return;
    }

    // Statistics need package identity/metadata. Refuse this bare-source branch before executing
    // any user code rather than accepting a request whose artifact would then be silently absent.
    if stats_requested {
        eprintln!(
            "error: run statistics require a package input; stats are not supported for a single `.fab` file"
        );
        exit_status::exit_usage();
    }
    let source = match fs::read_to_string(path) {
        Ok(source) => source,
        Err(err) => super::eprint_io_error(path, &err),
    };
    super::refuse_test_only_source(&path.display().to_string(), &source);

    let (config, diagnostics_locale_pack) =
        match script_package_config(path, locale, diagnostics_locale, device_mode, safe) {
            Ok(config) => config,
            Err(diagnostic) => {
                eprint_run_diagnostics(
                    std::slice::from_ref(diagnostic.as_ref()),
                    diagnostic_mode,
                    None,
                    super::eprint_compile_diagnostics,
                );
                exit_status::exit_for_run_diagnostic(diagnostic.as_ref());
            }
        };
    // Without device-runtime support this branch cannot honor an explicit GPU for a program
    // that actually declares kernels. Kernel-free source is still ordinary host code and may use
    // any device spelling without opening a device.
    #[cfg(not(feature = "device-runtime"))]
    if !matches!(
        selection,
        DeviceSelection::Auto | DeviceSelection::Reference | DeviceSelection::Cpu
    ) && package::mir::package_declares_kernels(&config, path).unwrap_or(true)
    {
        eprintln!(
            "error: explicit device selection `{}` cannot be served for a kernel program without device-runtime support",
            selection.spelling()
        );
        exit_status::exit_usage();
    }
    // A manifestless file can declare kernels too. Give the enabled device session the same
    // opportunity as a package before selecting the script runner's host-kernel lowering.
    #[cfg(feature = "device-runtime")]
    {
        let mut device_host = StdioHost::with_argumenta(program_args.to_vec());
        if let Some(result) = try_device_session(
            &config,
            path,
            selection,
            cpu,
            &mut device_host,
            stats,
            stats_file,
        ) {
            if let Err(diagnostics) = result {
                eprint_run_diagnostics(
                    &diagnostics,
                    diagnostic_mode,
                    diagnostics_locale_pack.as_ref(),
                    eprint_route_diagnostics,
                );
                exit_status::exit_for_run_diagnostics(&diagnostics);
            }
            return;
        }
    }
    let config = match selection.kernel_lowering() {
        radix::module::mir::KernelLowering::Host => config.with_host_kernels(),
        radix::module::mir::KernelLowering::Device => config,
    };
    let session = radix::module::driver::Session::new(config);
    let mut host = StdioHost::with_argumenta(program_args.to_vec());
    let result = crate::script::run_with_session(
        &session,
        &path.display().to_string(),
        &source,
        &mut host,
        selection,
    );
    exit_interpreted(result, diagnostic_mode, diagnostics_locale_pack.as_ref());
}

/// Convert a single-file script result to the integer process status without printing or exiting.
///
/// Normal completion gives zero; an explicit program exit preserves its eight-bit status from the
/// script adapter. Frontend diagnostics use `faber_cli::exit_status` classification (source errors
/// normally yield `DATA_ERROR`); MIR failures yield `FAILURE`. A stepper failure uses its first
/// error's runtime exit class, or `FAILURE` when empty. This is not a blanket error-to-one mapping.
pub(super) fn single_file_run_process_code(
    result: Result<ExitCode, radix::module::mir::RunSourceError>,
) -> i32 {
    match result {
        Ok(status) => raw_exit_code(status),
        Err(error) => status_for_run_source_error(&error),
    }
}

/// Print a failed single-source result, then exit only when its classified status is nonzero.
/// A successful zero status returns to normal command completion; no program is run here.
fn exit_interpreted(
    result: Result<ExitCode, radix::module::mir::RunSourceError>,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
) {
    if let Err(error) = &result {
        print_run_source_error_with_mode(error, diagnostic_mode, diagnostics_locale_pack);
    }
    let code = single_file_run_process_code(result);
    if code != 0 {
        std::process::exit(code);
    }
}

/// Milliseconds since a monotonic start, truncated below a millisecond and saturated at `u64::MAX`.
/// Used for artifact wall windows, not as a sum of overlapping device/host phase timers.
fn elapsed_wall_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Build interpreter reader configuration and an optional diagnostic-rendering pack for `input`.
///
/// This helper resolves CLI reader override, package fallback, then product `en`; it does not read
/// source frontmatter itself. Without a CLI override, the embedded loader/development locale root
/// lets downstream per-file selection put frontmatter ahead of that fallback. Do not preinstall an
/// explicit product-default reader, because it would mask the manifest/per-file selection.
///
/// Message selection is independent: an explicit diagnostic locale wins, otherwise the package
/// reader pack is cloned before per-file frontmatter is considered. `None` means catalog fallback
/// for renderers accepting it; successful product resolution currently supplies `Some(pack)`.
/// The TypeScript target identity configures analysis, not source emission. The supplied admission
/// mode is installed, and `safe` or the package's safe-kernel setting enables safe kernels.
///
/// # Errors
///
/// Returns package-discovery, manifest, or locale-resolution diagnostics without printing/exiting.
fn script_package_config(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    safe: bool,
) -> Result<
    (
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    ),
    Box<Diagnostic>,
> {
    analysis_config(input, locale, diagnostics_locale, device_mode).map(
        |(config, diagnostics_locale_pack)| {
            let config = config.with_dev_locale_root();
            let config = if package::resolve_safe_kernels(safe, input) {
                config.with_safe_kernels()
            } else {
                config
            };
            (config, diagnostics_locale_pack)
        },
    )
}

/// The interpreter-shaped analysis configuration shared by the script runner and the
/// clif-jit device route: TypeScript target identity (analysis only, no emission), the
/// requested reader and diagnostics locales, and the supplied admission mode.
///
/// # Errors
///
/// Returns package-discovery, manifest, or locale-resolution diagnostics without printing/exiting.
fn analysis_config(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
) -> Result<
    (
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    ),
    Box<Diagnostic>,
> {
    package::config_with_locale(
        radix::module::Target::HirTypeScript,
        input,
        locale,
        diagnostics_locale,
    )
    .map(|(config, diagnostics_locale_pack)| {
        (
            config.with_device_mode(device_mode),
            diagnostics_locale_pack,
        )
    })
}

/// Probe the entry for an `@ cli` root using the script runner's declaration predicate.
///
/// A single `.fab` file is its own entry; other paths use package discovery. Discovery/read failure
/// or an unrecognized declaration returns false without diagnostics, leaving the actual run to
/// report errors. Detection uses `crate::script::source_declares_cli_entry`, whose reader is the
/// product default; recognition under other reader locales is not verified by this probe.
#[cfg(feature = "mir-clif")]
fn input_declares_cli_entry(input_path: &Path) -> bool {
    let entry = if is_single_fab_file(input_path) {
        input_path.to_path_buf()
    } else {
        match package::discover_package(input_path) {
            Ok(spec) => spec.entry,
            Err(_) => return false,
        }
    };
    fs::read_to_string(&entry).is_ok_and(|source| {
        crate::script::source_declares_cli_entry(&entry.display().to_string(), &source)
    })
}

/// Whether an interpreted path needs the package-MIR dispatcher for discovery/import linking.
///
/// True for a directory, a `faber.toml` filename (even if absent), or an existing file beneath a
/// manifest. Also true for an existing `.fab` with a detected non-kernel, non-`norma:` import.
/// The import probe uses the default reader and suppresses read/parse failures; detection under
/// other reader locales is not verified here. `norma:` imports are linked by
/// `script::run_with_session` even when this is false. This does not certify a valid program or
/// classify archives; `interpret_path` handles archives first.
pub(super) fn is_package_interpret_input(path: &Path) -> bool {
    package::is_manifest_backed_or_directory_package_input(path)
        || package::manifestless_file_declares_non_kernel_import(path)
}

/// Whether `path` is an existing file with exactly the UTF-8 extension `fab`.
/// This shape test does not exclude manifest-backed files or inspect imports/content; it is not
/// interchangeable with the package-versus-single-source routing predicate.
#[cfg(any(test, feature = "mir-clif"))]
pub(super) fn is_single_fab_file(path: &Path) -> bool {
    path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("fab")
}

/// Probe device-session eligibility without executing: GPUs select a session only when host-form
/// package preparation finds kernels; `reference` never does; `auto`/`cpu` likewise require kernels.
///
/// Preparation errors leave automatic/CPU ownership to their existing fallback. For explicit
/// GPUs, an error retains the device route so it can report its diagnostics; a confirmed absence
/// of kernels lets the caller use ordinary host execution without opening hardware. Automatic
/// device admission never selects the CPU device. Normal `auto`/`cpu` execution uses its prepared
/// unit to decide and execute together; this separate probe is for engine gating or error fallback,
/// not a reusable proof that admission will succeed.
#[cfg(feature = "device-runtime")]
fn device_session_selected(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
) -> bool {
    match selection {
        DeviceSelection::Metal | DeviceSelection::Cuda => {
            package::mir::package_declares_kernels(config, input).unwrap_or(true)
        }
        DeviceSelection::Reference => false,
        DeviceSelection::Auto | DeviceSelection::Cpu => {
            package::mir::package_declares_kernels(config, input).unwrap_or(false)
        }
    }
}

/// Attempt an in-process device session, preserving the distinction between no route and failure.
///
/// `None` permits host interpretation because nothing ran. `Some(Ok(()))` means execution and
/// requested reporting finished; `Some(Err(diagnostics))` is final and must not be retried.
/// `reference` declines immediately; a GPU session is opened only if a kernel probe claims the
/// program. Normal `auto`/`cpu` preparation uses the same lowered unit for kernel detection and
/// execution; preparation-error fallback is owned by the package service. The `cpu` shape supplies
/// CPU workers and CPU/GPU partitions; GPU helpers clear the worker count, while automatic GPU
/// execution uses its default shape.
///
/// Program output goes through `host`; statistics may write stdout/files and artifact-write failure
/// exits. Other preparation, admission, image-build, and execution failures are returned.
#[cfg(feature = "device-runtime")]
#[allow(clippy::too_many_arguments)]
fn try_device_session(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
    cpu: package::mir::CpuDeviceShape,
    host: &mut StdioHost,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
) -> Option<Result<(), Vec<Diagnostic>>> {
    match selection {
        DeviceSelection::Reference => None,
        DeviceSelection::Cpu => run_cpu_on_device_session_with(
            config,
            input,
            cpu,
            host,
            stats,
            stats_file,
            &mut io::stdout(),
        ),
        DeviceSelection::Metal | DeviceSelection::Cuda => {
            run_gpu_on_device_session(config, input, selection, cpu, host, stats, stats_file)
        }
        DeviceSelection::Auto => {
            // Built only once the package is known to declare kernels: a kernel-free program
            // must not open the GPUs.
            let mut registry = package::mir::LazySystemRegistry::new(
                package::mir::MetalSpan::Unspanned,
                1,
            );
            run_auto_on_device_session_with(
                config,
                input,
                &mut registry,
                host,
                stats,
                stats_file,
                &mut io::stdout(),
            )
        }
    }
}

/// Attempt automatic GPU admission using an injected registry, host, and reporting sink.
///
/// A kernel-free package yields `None` before execution; preparation/admission/execution failures
/// that belong to the device route yield `Some(Err(_))`. A metadata error is claimed only when the
/// independent kernel probe selects a session, otherwise reference execution reports its own error.
/// Admission can mutate the registry. `out` receives human device notes; artifact destinations
/// still come from `stats` and `stats_file`, so it is not a capture of all command output.
#[cfg(feature = "device-runtime")]
#[allow(clippy::too_many_arguments)]
fn run_auto_on_device_session_with<H: radix_mir_runner::Host + ?Sized>(
    config: &radix::module::driver::Config,
    input: &Path,
    registry: &mut impl package::mir::RegistrySource,
    host: &mut H,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
) -> Option<Result<(), Vec<Diagnostic>>> {
    run_gpu_on_device_session_if_kernels_with(
        config,
        input,
        DeviceSelection::Auto,
        registry,
        host,
        stats,
        stats_file,
        out,
        package::mir::CpuDeviceShape::default(),
    )
}

/// Attempt an explicit GPU session (`metal` or `cuda`) over the system registry.
///
/// Prepares the package once and decides on that unit: a package that declares no kernels yields
/// `None` without opening a device, so the caller runs it on the host engine. Multiple Metal
/// partitions request shared spanning; CUDA partitions request that many physical devices. GPU
/// sessions clear CPU worker settings but retain the partition count. Requested artifact-write
/// failures terminate the process.
#[cfg(feature = "device-runtime")]
fn run_gpu_on_device_session(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
    shape: package::mir::CpuDeviceShape,
    host: &mut StdioHost,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
) -> Option<Result<(), Vec<Diagnostic>>> {
    let metal_span = if shape.partitions.get() > 1 {
        package::mir::MetalSpan::Shared
    } else {
        package::mir::MetalSpan::Unspanned
    };
    // `--partitions N` on CUDA puts each partition on its own physical device.
    let cuda_partitions = if selection == DeviceSelection::Cuda {
        shape.partitions.get()
    } else {
        1
    };
    let mut registry = package::mir::LazySystemRegistry::new(metal_span, cuda_partitions);
    run_gpu_on_device_session_if_kernels_with(
        config,
        input,
        selection,
        &mut registry,
        host,
        stats,
        stats_file,
        &mut io::stdout(),
        package::mir::CpuDeviceShape {
            workers: None,
            ..shape
        },
    )
}

/// Attempt a GPU session for `selection` with an injected registry source, host and note sink.
///
/// Returns `None` when the package declares no kernels (nothing ran, no device was opened);
/// preparation, admission, image and execution failures of a claimed run are final. Statistics
/// metadata is read before the run; a metadata failure is claimed only when the kernel probe
/// selects a session for `selection`. Artifact destinations come from `stats` and `stats_file`.
#[cfg(feature = "device-runtime")]
#[allow(clippy::too_many_arguments)]
fn run_gpu_on_device_session_if_kernels_with<H: radix_mir_runner::Host + ?Sized>(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut impl package::mir::RegistrySource,
    host: &mut H,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
    shape: package::mir::CpuDeviceShape,
) -> Option<Result<(), Vec<Diagnostic>>> {
    let stats_requested = stats || stats_file.is_some();
    let metadata = if stats_requested {
        match run_stats::package_metadata(input) {
            Ok(metadata) => Some(metadata),
            // Metadata failure precedes any run: keep the route the package
            // would have taken (device reports it, the host route reports its own).
            Err(diagnostic) => {
                return device_session_selected(config, input, selection)
                    .then(|| Err(vec![*diagnostic]));
            }
        }
    } else {
        None
    };
    let started = Instant::now();
    match package::mir::run_package_on_gpu_session_if_kernels(
        config,
        input,
        selection,
        registry,
        host,
        stats_requested,
        shape,
    ) {
        Ok(None) => None,
        Ok(Some(run)) => Some(finish_device_run(
            run, metadata, started, stats, stats_file, out, 0,
        )),
        Err(failure) => Some(Err(finish_failed_device_run(
            failure, metadata, started, stats, stats_file, out,
        ))),
    }
}

/// Attempt a CPU device session with the requested workers/partitions and injected host/note sink.
///
/// Returns `None` only when the device route does not claim the input; a claimed failure is final.
/// Package services select the default worker count when absent and run kernels through the device
/// session, not the sequential reference path. Metadata ownership and artifact effects match the
/// automatic GPU helper; `out` captures human notes, not JSON artifact or program output.
#[cfg(feature = "device-runtime")]
fn run_cpu_on_device_session_with<H: radix_mir_runner::Host + ?Sized>(
    config: &radix::module::driver::Config,
    input: &Path,
    cpu: package::mir::CpuDeviceShape,
    host: &mut H,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
) -> Option<Result<(), Vec<Diagnostic>>> {
    let stats_requested = stats || stats_file.is_some();
    let metadata = if stats_requested {
        match run_stats::package_metadata(input) {
            Ok(metadata) => Some(metadata),
            Err(diagnostic) => {
                return device_session_selected(config, input, DeviceSelection::Cpu)
                    .then(|| Err(vec![*diagnostic]));
            }
        }
    } else {
        None
    };
    let started = Instant::now();
    match package::mir::run_package_on_cpu_device_session(config, input, cpu, host, stats_requested)
    {
        Ok(None) => None,
        Ok(Some(run)) => Some(finish_device_run(
            run, metadata, started, stats, stats_file, out, 0,
        )),
        Err(failure) => Some(Err(finish_failed_device_run(
            failure, metadata, started, stats, stats_file, out,
        ))),
    }
}

/// Human marker identifying a device-session statistics report, not a guarantee of GPU timings.
/// Emitted only when both package metadata and collected runner statistics are present.
#[cfg(feature = "device-runtime")]
const DEVICE_STATS_MARKER: &str = "device: dispatched (measured)";

/// Run an explicit device session with an injected registry/host/note sink and default shape.
///
/// Uses the same explicit-session route as `run_on_device_session`, but with one partition and no
/// worker override. Requested statistics have its output and fatal write-failure policy; `out`
/// captures only human reporting notes, not host output or the JSON artifact. Used by route tests.
///
/// # Errors
///
/// Returns preparation/admission/execution diagnostics without retrying, including metadata errors
/// before launch and failures carrying partial measurements after launch.
#[cfg(feature = "device-runtime")]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn run_on_device_session_with<H: radix_mir_runner::Host + ?Sized>(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    host: &mut H,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
) -> Result<(), Vec<Diagnostic>> {
    run_on_device_session_shaped_with(
        config,
        input,
        selection,
        registry,
        host,
        stats,
        stats_file,
        out,
        package::mir::CpuDeviceShape::default(),
    )
}

/// Run an explicit session with an injected registry and an already-resolved partition shape.
///
/// Statistics metadata, when requested, is obtained before timing/launch; metadata failure returns
/// immediately. Package services own MIR preparation, validation, and admission. Post-launch
/// failures retain partial measurements for reporting, while pre-launch failures carry none.
/// Registry admission and host execution may mutate their inputs; program effects are not rolled
/// back. Artifact-write failures terminate the process.
///
/// # Errors
///
/// Returns metadata or package-service diagnostics. A post-launch failure can emit a statistics
/// artifact first; it is not a signal to retry on another engine.
#[cfg(feature = "device-runtime")]
#[allow(clippy::too_many_arguments)]
fn run_on_device_session_shaped_with<H: radix_mir_runner::Host + ?Sized>(
    config: &radix::module::driver::Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    host: &mut H,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
    shape: package::mir::CpuDeviceShape,
) -> Result<(), Vec<Diagnostic>> {
    let stats_requested = stats || stats_file.is_some();
    let metadata = if stats_requested {
        Some(run_stats::package_metadata(input).map_err(|diagnostic| vec![*diagnostic])?)
    } else {
        None
    };
    let started = Instant::now();
    match package::mir::run_package_on_device_session_shaped(
        config,
        input,
        selection,
        registry,
        host,
        stats_requested,
        shape,
    ) {
        Ok(run) => finish_device_run(run, metadata, started, stats, stats_file, out, 0),
        Err(failure) => Err(finish_failed_device_run(
            failure, metadata, started, stats, stats_file, out,
        )),
    }
}

/// A device run that failed after it started executing still emits its stats
/// artifact with the run's sysexits class, the host meter and device receipt
/// up to the failure; the caller then reports the returned diagnostics. A
/// failure before launch has nothing to report. `metadata == None` or absent runner statistics
/// suppresses artifact emission; no missing measurements are synthesized. Never re-executes the
/// program. Artifact-emission errors that return are appended, while fatal write failures exit.
#[cfg(feature = "device-runtime")]
fn finish_failed_device_run(
    failure: package::mir::DeviceSessionFailure,
    metadata: Option<run_stats::PackageMetadata>,
    started: Instant,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
) -> Vec<Diagnostic> {
    let package::mir::DeviceSessionFailure { diagnostics, run } = failure;
    if let Some(run) = run {
        // The run's own failure is the one reported: `finish_device_run`
        // exits the process itself when the artifact cannot be written, so
        // anything it does return is added to that failure.
        if let Err(artifact) = finish_device_run(
            run,
            metadata,
            started,
            stats,
            stats_file,
            out,
            exit_status::status_for_run_diagnostics(&diagnostics),
        ) {
            return diagnostics.into_iter().chain(artifact).collect();
        }
    }
    diagnostics
}

/// Report a completed or partially failed session without running more program code.
///
/// Both package `metadata` and collected runner stats must be present to emit anything. `exit` is
/// recorded in the artifact, including a failed run's classified status. Host wall milliseconds and
/// cold-start/device counters are attached without summing overlapping phase timers.
///
/// Human marker/peak-note writes to `out` are best effort. With stdout JSON enabled the peak note
/// goes to stderr; otherwise it goes to `out`. The actual artifact uses `run_stats::emit` and exits
/// on write failure. The current implementation otherwise always returns `Ok(())`, including when
/// either prerequisite for emission is absent.
#[cfg(feature = "device-runtime")]
fn finish_device_run(
    run: package::mir::DeviceSessionRun,
    metadata: Option<run_stats::PackageMetadata>,
    started: Instant,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    out: &mut dyn io::Write,
    exit: i32,
) -> Result<(), Vec<Diagnostic>> {
    let package::mir::DeviceSessionRun {
        stats: run_stats_value,
        phases,
        device,
        ..
    } = run;
    if let (Some(metadata), Some(runner_stats)) = (metadata, run_stats_value) {
        writeln!(out, "{DEVICE_STATS_MARKER}").ok();
        // `--stats` frames JSON on stdout alongside the device marker and any program output.
        // Keep the extra human peak note on stderr in that mode, rather than between those records.
        // In file-only mode the peak note remains on `out`; it is also retained in the artifact.
        let peak_note = format!(
            "device: peak allocated {} bytes",
            device.runtime.peak_allocated_bytes
        );
        if stats {
            eprintln!("{peak_note}");
        } else {
            writeln!(out, "{peak_note}").ok();
        }
        let mut artifact =
            RunStatsArtifact::new(metadata, runner_stats, elapsed_wall_ms(started), exit)
                .with_cold_start(run_stats::ColdStartMetadata {
                    image_build_ns: phases.image_build_ns,
                    emission_ns: phases.image_emission_ns,
                    ptx_compile_ns: phases.image_ptx_compile_ns,
                    module_compile_ns: phases.module_compile_ns,
                    execution_ns: phases.execution_ns,
                });
        artifact.device = Some(run_stats::DeviceMetadata::from_receipt(&device));
        if let Err(error) = run_stats::emit(&artifact, stats, stats_file) {
            run_stats::exit_for_emit_error("run statistics", &error);
        }
    }
    Ok(())
}

/// Resolve device selection, then CPU workers, then partition compatibility before launch.
///
/// Device precedence is CLI, manifest, then `auto`. Worker precedence is CLI, applicable CPU
/// manifest default, then `None` (let the device choose its default). Explicit threads require CPU;
/// explicit partitions require CPU, Metal, or CUDA. Positive numeric CLI values are a parsing
/// precondition, not revalidated here. Stats do not restrict device selection.
///
/// # Errors
///
/// Returns the first package configuration or incompatible-option diagnostic without printing.
/// Manifest thread defaults are consulted only for CPU selection; an explicit CLI override follows
/// the package resolver's precedence rather than validating every unused manifest value.
fn resolve_route_options(
    args: &RunArgs,
    input_path: &Path,
) -> Result<(DeviceSelection, Option<std::num::NonZeroU32>), Box<Diagnostic>> {
    let selection = package::resolve_device_selection(args.device, input_path)?;
    let workers = package::resolve_cpu_threads(args.threads, selection, input_path)?;
    ensure_partitions_cpu_route(args.partitions, selection)?;
    Ok((selection, workers))
}

/// Construct session shape after route validation: resolved CPU workers and explicit partitions.
///
/// `workers == None` defers the worker default to the device helper. Absent or zero partitions use
/// one here, although CLI parsing excludes zero. CPU uses both fields; Metal/CUDA consume the
/// partition count while clearing workers. This helper does not validate selection compatibility.
fn cpu_device_shape(
    args: &RunArgs,
    workers: Option<std::num::NonZeroU32>,
) -> package::mir::CpuDeviceShape {
    package::mir::CpuDeviceShape {
        workers,
        partitions: args
            .partitions
            .and_then(std::num::NonZeroU32::new)
            .unwrap_or(std::num::NonZeroU32::MIN),
    }
}

/// Reject explicit partitions for `auto` and `reference`, which cannot honor partition shape.
/// `None` or CPU/Metal/CUDA selection succeeds; this checks route compatibility, not the numeric
/// count. Failure is a usage-class diagnostic carrying `E_PARTITIONS_REQUIRES_CPU` and device name,
/// despite the issue's historical CPU-only spelling.
///
/// # Errors
///
/// Returns a structured usage diagnostic for an explicit count on an incompatible selection.
fn ensure_partitions_cpu_route(
    partitions: Option<u32>,
    selection: DeviceSelection,
) -> Result<(), Box<Diagnostic>> {
    if partitions.is_none()
        || matches!(
            selection,
            DeviceSelection::Cpu | DeviceSelection::Metal | DeviceSelection::Cuda
        )
    {
        return Ok(());
    }
    Err(Box::new(
        exit_status::usage_diagnostic_error(
            "`--partitions` is valid only with `--device cpu`, `--device metal` or `--device cuda`",
        )
        .with_arg("issue", "E_PARTITIONS_REQUIRES_CPU")
        .with_arg("device", selection.spelling()),
    ))
}

/// Apply the chosen diagnostic renderer/locale only to frontend diagnostics.
/// MIR and stepper errors retain the script adapter's plain messages; frontend locale notes are
/// normalized first so the same explanatory note is not repeated for each downstream error.
fn print_run_source_error_with_mode(
    error: &radix::module::mir::RunSourceError,
    mode: radix::services::DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
) {
    match error {
        radix::module::mir::RunSourceError::Frontend(diagnostics) => {
            let ordered = radix::services::normalize_locale002_notes(diagnostics.clone());
            faber_cli::postprocess::print_diagnostics(&ordered, mode, diagnostics_locale_pack);
        }
        _ => print_run_source_error(error),
    }
}

/// Print compact route diagnostics in order, retaining recognized structured refusal issues.
///
/// Errors with `E_DEVICE_`, `E_BACKEND_`, `E_THREADS_`, `E_PARTITIONS_`, or `E_NO_` issue prefixes
/// display that issue before the message; other errors show only the message. Non-errors use the
/// warning prefix. This renderer does not classify status or synthesize missing diagnostic facts.
fn eprint_route_diagnostics(diagnostics: &[Diagnostic]) {
    for diag in diagnostics {
        if diag.is_error() {
            match diag.issue() {
                Some(code)
                    if code.starts_with("E_DEVICE_")
                        || code.starts_with("E_BACKEND_")
                        || code.starts_with("E_THREADS_")
                        || code.starts_with("E_PARTITIONS_")
                        || code.starts_with("E_NO_") =>
                {
                    eprintln!("error: {code}: {}", diag.message);
                }
                _ => eprintln!("error: {}", diag.message),
            }
        } else {
            eprintln!("warning: {}", diag.message);
        }
    }
}

/// Suggest build/host-driver execution after a recognized package device-route failure.
/// Matches device/backend issue prefixes or the legacy `device section` message text, so it is
/// guidance rather than a structured capability check. It neither builds an artifact nor retries.
fn eprint_device_run_note(diagnostics: &[Diagnostic]) {
    let device_failure = diagnostics.iter().any(|diag| {
        let issue = diag.issue().unwrap_or_default();
        issue.starts_with("E_DEVICE_")
            || issue.starts_with("E_BACKEND_")
            || diag.message.contains("device section")
    });
    if device_failure {
        eprintln!(
            "note: this package declares a device program that executes through the host driver; if it cannot be run here, build the artifact with `faber build` and run the generated entrypoint through the host driver"
        );
    }
}

/// Print compact archive diagnostics using already-remapped filenames when present.
/// Empty file identity omits the location; this helper performs no extraction-path remapping and
/// leaves status classification to the caller.
fn eprint_archive_diagnostics(diagnostics: &[Diagnostic]) {
    for diagnostic in diagnostics {
        let level = if diagnostic.is_error() {
            "error"
        } else {
            "warning"
        };
        if diagnostic.file.is_empty() {
            eprintln!("{level}: {}", diagnostic.message);
        } else {
            eprintln!("{level}: {}: {}", diagnostic.file, diagnostic.message);
        }
    }
}

/// Execute an in-memory `-c`/`--command` source with the forwarded arguments and stdio host.
/// Uses the script runner, not default JIT routing. The diagnostic identity is `command-line`;
/// script errors and nonzero explicit exits terminate the process through the script adapter.
pub(super) fn cmd_eval(source: &str, args: Vec<String>) {
    let mut host = StdioHost::with_argumenta(args);
    interpret_source_or_exit("command-line", source, &mut host);
}

/// Read REPL lines and reinterpret the entire accumulated source after each nonempty input.
///
/// Uses one stdio host with forwarded arguments, but no incremental compiler or persistent value
/// environment: earlier statements execute again, including their side effects. Erroneous appended
/// source is retained in the buffer and diagnostics are printed without ending the loop. Empty
/// lines are ignored; `:quit`, `:exit`, or EOF returns. A stdin read failure exits with `NO_INPUT`.
/// `interpret_source` discards successful script exit statuses, so they do not end the REPL.
pub(super) fn cmd_repl(args: ReplArgs) {
    let mut host = StdioHost::with_argumenta(args.args);
    let mut buffer = String::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        faber_cli::io_buf::write_prompt(&mut stdout, "faber> ");
        let mut line = String::new();
        match stdin.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => {
                eprintln!("error: cannot read repl input: {err}");
                exit_status::exit_no_input();
            }
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, ":quit" | ":exit") {
            break;
        }

        if !buffer.is_empty() && !buffer.ends_with('\n') {
            buffer.push('\n');
        }
        buffer.push_str(trimmed);
        buffer.push('\n');

        if let Err(error) = interpret_source("repl", &buffer, &mut host) {
            print_run_source_error(&error);
        }
    }
}

/// Load and run a binary FMIR image through the hidden image-specific command.
///
/// Image route discovery supplies the declared device selection unless the CLI overrides it.
/// Package services own image reconstruction/validation and host-device routing; this command
/// supplies argv and prints stable route diagnostics plus load/execution failure context before
/// exiting. It does not treat an image as source or try another engine after a refusal.
///
/// Successful execution returns unless the program/host exits the process itself.
pub(super) fn cmd_fmir_run_image(args: FmirRunArgs) {
    // Read the image route before choosing the host path; filename shape alone cannot establish
    // whether an image carries a device program or which selection it recorded.
    let decision = match radix::program::mir::fmir_image_route_decision(
        &args.image,
        &package::mir::faber_mir_seams(),
    ) {
        Ok(decision) => decision,
        Err(diagnostics) => {
            eprint_route_diagnostics(&diagnostics);
            eprintln!("fmir image load failed");
            exit_status::exit_for_run_diagnostics(&diagnostics);
        }
    };
    let selection = args
        .device
        .map_or(decision.declared_selection, DeviceChoice::selection);
    let mut host = StdioHost::with_argumenta(args.args);
    // Leave device-bearing versus host-only reconstruction to the image service so a CLI override
    // cannot accidentally bypass image admission/validation by constructing a different host here.
    if let Err(diagnostics) = radix::program::mir::run_fmir_image_path_with_selection(
        &args.image,
        Some(selection),
        &package::mir::faber_mir_seams(),
        &mut host,
    ) {
        eprint_route_diagnostics(&diagnostics);
        eprintln!("fmir image execution failed");
        exit_status::exit_for_run_diagnostics(&diagnostics);
    }
}

#[cfg(test)]
#[path = "run_test.rs"]
mod tests;

#[cfg(all(test, feature = "device-runtime", target_os = "macos"))]
#[path = "run_device_test.rs"]
mod run_device_tests;

#[cfg(all(test, feature = "device-runtime", target_os = "macos"))]
#[path = "run_device_hw_test.rs"]
mod run_device_hw_tests;

/// Render diagnostics under CLI mode while preserving message-only package refusals.
/// `compact` renders the whole batch in normal mode and message-only package refusals in expanded
/// mode; other expanded diagnostics use the selected pack or catalog templates when the pack is
/// `None`. This prints only; callers own path remapping, guard cleanup, and status classification.
/// Renderer failure can itself terminate the process with `SOFTWARE`.
fn eprint_run_diagnostics(
    diagnostics: &[Diagnostic],
    mode: radix::services::DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
    compact: fn(&[Diagnostic]),
) {
    faber_cli::postprocess::print_diagnostics_or_compact(
        diagnostics,
        mode,
        diagnostics_locale_pack,
        compact,
    );
}
