#![cfg(feature = "run")]
#![cfg_attr(feature = "device-runtime", allow(dead_code))]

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
//! session the resolved `--device`, `--threads` and `--partitions` select. A host JIT compile
//! decline is refused before interpretation; an execution failure is never retried. Every route
//! that would land on the MIR interpreter without `--device interpreter` (a JIT decline, runner-only
//! options, ZIP archives, cluster placement) is refused with `ENGINE001` before any program code
//! runs, and the runner's program-execution gate stays closed unless the run selected
//! `--device interpreter`, so no unnamed route can reach the interpreter either. `--device
//! reference` explicitly selects the interpreter without an ENGINE diagnostic.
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
//! interpreted exit/abort trapping and always serves `-c` and the REPL; built images are refused.

use crate::cli::RunArgs;
use faber_cli::exit_status;
use faber_cli::input_shape::locale_without_package_error;
use faber_cli::package;
use radix::module::diagnostics::Diagnostic;
use radix::program::mir::DeviceSelection;
use std::fs;
use std::path::Path;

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
/// with a reporting failure. Denial-code names are validated, and `--deny-warnings` / `--deny`
/// promote matching warnings to compile failures before any execution route launches.
pub(super) fn cmd_run(
    args: &RunArgs,
    ir_cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) {
    if matches!(args.target, Some(crate::cli::RunTarget::Interpreter)) {
        eprintln!(
            "error: `runner` is no longer a `faber run` target; the MIR interpreter is no longer available"
        );
        exit_status::exit_usage();
    }
    let external_emitter_run = matches!(
        args.target,
        Some(
            crate::cli::RunTarget::Go
                | crate::cli::RunTarget::Swift
                | crate::cli::RunTarget::Python
                | crate::cli::RunTarget::Isa
        )
    );
    #[cfg(feature = "hir-fhir")]
    install_run_ir_cache(args, ir_cache_mode);
    #[cfg(feature = "device-runtime")]
    if !external_emitter_run {
        faber_cli::device_cli::run_cmd::cmd_run(args);
        return;
    }
    crate::commands::validate_diagnostic_args(&args.diagnostics);
    let diagnostic_policy = args.diagnostics.diagnostic_policy();
    let diagnostic_mode = if args.diagnostics.no_diagnostics {
        radix::services::DiagnosticMode::Normal
    } else {
        radix::services::DiagnosticMode::Diagnostics
    };
    // Package discovery and execution require absolute inputs; resolve the
    // caller-relative path before any route selection or package handoff.
    let input_path = package::absolutize_path(&args.path);
    if package::manifestless_file_is_unsupported_ir_only(&input_path) {
        eprintln!("error: cannot run an IR-only file; S-expression IR input is not supported");
        exit_status::exit_usage();
    }
    if args.routing.no_package {
        if input_path.is_dir()
            || input_path
                .file_name()
                .is_some_and(|name| name == "faber.toml")
            || input_path
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|ext| ext == "scena" || ext == "fmir")
            || is_zip_archive(&input_path)
        {
            eprintln!(
                "error: `run --no-package` requires a single source file, not a package directory, manifest, archive, or image"
            );
            exit_status::exit_usage();
        }
    }
    if let Some(message) = fmir_image_input_error(&input_path) {
        eprintln!("error: {message}");
        exit_status::exit_usage();
    }
    if let Some(message) = locale_without_package_error(
        args.source.locale.as_deref(),
        &[args.path.display().to_string()],
        args.routing.package,
    ) {
        eprintln!("error: {message}");
        exit_status::exit_usage();
    }
    if !args.routing.no_package {
        super::warn_ignored_root_main(&input_path, args.source.locale.as_deref());
    }
    // Resolve and validate the package's transfer policy at the CLI boundary. Under `--no-package`,
    // skip manifest discovery and use only the CLI value.
    let stream_chunk_bytes = if args.routing.no_package {
        args.stream_chunk_bytes.and_then(std::num::NonZeroU64::new)
    } else {
        match package::resolve_stream_chunk_bytes(args.stream_chunk_bytes, &input_path) {
            Ok(bytes) => bytes,
            Err(diagnostic) => {
                let status = exit_status::status_for_run_diagnostic(&diagnostic);
                eprint_run_diagnostics(
                    std::slice::from_ref(diagnostic.as_ref()),
                    if args.diagnostics.no_diagnostics {
                        radix::services::DiagnosticMode::Normal
                    } else {
                        radix::services::DiagnosticMode::Diagnostics
                    },
                    None,
                    eprint_route_diagnostics,
                );
                std::process::exit(status);
            }
        }
    };

    // Explicit compiled targets own dispatch and do not return. Name them before handing off.
    // `clif-jit` announces itself inside `cmd_run_clif_jit` once it confirms execution stays on
    // the public host (otherwise the device plugin announces it once).
    if args.cluster.is_none() {
        match args.target {
            Some(crate::cli::RunTarget::Go) => eprintln!("engine: compiled (go)"),
            Some(crate::cli::RunTarget::Swift) => eprintln!("engine: compiled (swift)"),
            Some(crate::cli::RunTarget::Python) => eprintln!("engine: compiled (python)"),
            Some(crate::cli::RunTarget::Isa) => eprintln!("engine: compiled (isa)"),
            _ => {}
        }
    }

    // Interpreter landings are refused from several depths of the run, so the pack that renders
    // the refusal is installed once, before any route.
    faber_cli::engine_route::configure(
        analysis_config(
            radix::module::Target::HirTypeScript,
            &input_path,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
            args.kernel.device_mode.to_compiler(),
            args.routing.no_package,
        )
        .ok()
        .and_then(|(_, pack)| pack),
    );
    // Single-file preparation resolves the implicit console through the module resolver,
    // including during diagnostic-policy analysis, even without authored imports.
    super::configure_embedded_library_fallback_if_needed(true);
    match args.target {
        Some(crate::cli::RunTarget::Go) => {
            super::emitter_plugin::dispatch_external_run("go", args, &input_path, ir_cache_mode)
        }
        Some(crate::cli::RunTarget::Swift) => {
            super::emitter_plugin::dispatch_external_run("swift", args, &input_path, ir_cache_mode)
        }
        Some(crate::cli::RunTarget::Python) => {
            super::emitter_plugin::dispatch_external_run("python", args, &input_path, ir_cache_mode)
        }
        Some(crate::cli::RunTarget::Isa) => {
            super::emitter_plugin::dispatch_external_run("isa", args, &input_path, ir_cache_mode)
        }
        _ => {}
    }

    let effective_diagnostic_policy =
        enforce_run_diagnostic_policy(&input_path, args, &diagnostic_policy, diagnostic_mode);

    let kernel = package::KernelPolicy {
        device_mode: args.kernel.device_mode.to_compiler(),
        safe: args.kernel.safe,
        deterministic: args.kernel.deterministic,
        providers: args.kernel.providers.map(crate::cli::Providers::choice),
    };
    let host_routing = package::HostRunRouting {
        package: args.routing.package,
        no_package: args.routing.no_package,
    };
    // `Some` names an interpreter landing that is refused before execution; `None` is the oracle
    // (`--device interpreter`), or a failure the interpreter route reports itself.
    let fallback = match args.target {
        // An explicit interpreter and non-JIT fallback reasons converge here. Host JIT declines
        // are refused by the shared diagnostic path before interpretation begins.
        Some(crate::cli::RunTarget::Interpreter) => None,
        Some(crate::cli::RunTarget::Go) => {
            super::emitter_plugin::dispatch_external_run("go", args, &input_path, ir_cache_mode)
        }
        Some(crate::cli::RunTarget::Swift) => {
            super::emitter_plugin::dispatch_external_run("swift", args, &input_path, ir_cache_mode)
        }
        Some(crate::cli::RunTarget::Python) => {
            super::emitter_plugin::dispatch_external_run("python", args, &input_path, ir_cache_mode)
        }
        Some(crate::cli::RunTarget::Isa) => {
            super::emitter_plugin::dispatch_external_run("isa", args, &input_path, ir_cache_mode)
        }
        #[cfg(feature = "mir-clif")]
        // Returning means a package-prepared unit (CLI entry, sibling imports) failed to prepare
        // before anything ran; the interpreter route below reports that failure, text and status.
        Some(crate::cli::RunTarget::ClifJit) => {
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
            let stats_reporter = if args.requests_run_stats() {
                let package = match run_stats::package_metadata(&input_path) {
                    Ok(metadata) => metadata,
                    Err(diagnostic) => {
                        let status = exit_status::status_for_run_diagnostic(&diagnostic);
                        eprint_run_diagnostics(
                            std::slice::from_ref(&*diagnostic),
                            diagnostic_mode,
                            None,
                            eprint_route_diagnostics,
                        );
                        std::process::exit(status);
                    }
                };
                let stats_file = args.stats_file.clone();
                let stdout_stats = args.stats;
                Some(Box::new(
                    move |(
                        analysis_ns,
                        lowering_ns,
                        host_compile_ns,
                        execution_ns,
                        wall_ms,
                        status,
                    )| {
                        let cold_start = run_stats::ColdStartMetadata {
                            host_compile_ns,
                            package_analysis_ns: analysis_ns,
                            mir_lowering_ns: lowering_ns,
                            image_kernel_construction_ns: std::collections::BTreeMap::new(),
                            image_build_ns: 0,
                            image_kernel_count: 0,
                            image_build_ns_per_kernel: 0,
                            emission_ns: 0,
                            ptx_compile_ns: 0,
                            metal_library_compile_ns: 0,
                            metal_pipeline_compile_ns: 0,
                            module_compile_ns: 0,
                            cuda_driver_module_load_ns: 0,
                            model_upload_ns: 0,
                            model_bytes_uploaded: 0,
                            kir_prepare: None,
                            session_reuse: false,
                            execution_ns,
                        };
                        let artifact = RunStatsArtifact::new(
                            package,
                            radix_mir_values::RunnerStats::default(),
                            wall_ms,
                            status,
                        )
                        .with_engine("clif-jit", None, None)
                        .with_cold_start(cold_start);
                        if let Err(error) =
                            run_stats::emit(&artifact, stdout_stats, stats_file.as_ref())
                        {
                            run_stats::exit_for_emit_error("run statistics", &error);
                        }
                    },
                )
                    as Box<dyn FnOnce((u64, u64, u64, u64, u64, i32))>)
            } else {
                None
            };
            package::cmd_run_clif_jit_with_script_path(
                &input_path,
                Some(&input_path),
                args.source.locale.as_deref(),
                args.diagnostics.diagnostics_locale.as_deref(),
                kernel,
                clif_jit_analysis_config(
                    &input_path,
                    args.source.locale.as_deref(),
                    args.diagnostics.diagnostics_locale.as_deref(),
                    kernel.device_mode,
                    args.routing.no_package,
                )
                .ok()
                .map(|(config, pack)| {
                    let path_for_manifest =
                        (!args.routing.no_package).then_some(input_path.as_path());
                    let mut config = kernel.apply(config, path_for_manifest);
                    // The device route reads its streaming chunk size from here, not from the
                    // host runner's switch set.
                    config.stream_chunk_bytes = stream_chunk_bytes;
                    (
                        config.with_diagnostic_policy(effective_diagnostic_policy.clone()),
                        pack,
                    )
                }),
                selection,
                cpu_device_shape(&args, workers),
                !args.routing.no_package
                    && (args.routing.package
                        || package_prep_reason(&input_path, args.source.locale.as_deref())
                            .is_some()),
                host_routing,
                &args.args,
                stats_reporter,
                diagnostic_mode,
            );
            // `cmd_run_clif_jit` returns only when the prepared unit declares reachable compute
            // kernels that require an external device runtime plugin.
            super::device_plugin::forward_to_device_plugin(
                super::device_plugin::backend_name_for_selection(selection),
                &super::device_plugin::raw_cli_args(),
            );
        }
        #[cfg(not(feature = "mir-clif"))]
        Some(crate::cli::RunTarget::ClifJit) => {
            eprintln!(
                "error: this faber build has no Cranelift target; rebuild with feature `mir-clif`"
            );
            exit_status::exit_usage();
        }
        // The default engine tries the Cranelift JIT first. An accepted image owns the run, while
        // compile-time host declines are refused by default; explicit reference runs stay on the
        // interpreter without an ENGINE diagnostic.
        None => default_engine_route(
            &args,
            &input_path,
            diagnostic_mode,
            &effective_diagnostic_policy,
        ),
    };

    // Resolve device policy first so unsupported combinations produce a structured refusal
    // instead of launching with a silently ignored worker or partition count.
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
        if matches!(
            reason,
            faber_cli::engine_route::HostFallback::NoDeviceRuntime
        ) {
            let backend = super::device_plugin::backend_name_for_selection(selection);
            if super::device_plugin::find_device_plugin(backend).is_some() {
                super::device_plugin::forward_to_device_plugin(
                    backend,
                    &super::device_plugin::raw_cli_args(),
                );
            }
            eprintln!(
                "error: {}",
                super::device_plugin::missing_device_plugin_message(backend)
            );
            exit_status::exit_unavailable();
        }
        faber_cli::engine_route::refuse_host_interpreter(reason);
    }
    // Every other route has run the program or exited. What remains is the interpreter, which
    // only an explicit `--device interpreter` request selects.
    if selection != DeviceSelection::Interpreter {
        eprintln!("error: the run left no engine to execute the program");
        exit_status::exit_software();
    }
    {
        // Without the interpreter no route consumes the worker count.
        let _workers = workers;
        eprintln!("error: the MIR interpreter is no longer available");
        exit_status::exit_unavailable();
    }
}

/// Decide whether the no-target route runs JIT, explicitly interprets, or refuses.
///
/// `None` means the interpreter route follows: `--device interpreter` is the oracle by request, and
/// a route-resolution, configuration, source or device-admission failure is reported by the
/// interpreter route itself before any program code runs (the closed execution gate refuses any
/// other landing). `Some(_)` names a host interpreter landing, which the caller refuses.
/// An accepted JIT image owns the process and never returns.
///
/// Options only the interpreter serves (shuffle seeds and ZIP archives) skip the attempt with their
/// reason. Statistics on kernel packages ride the JIT device-session bridge; kernel-free inputs
/// with stats have no native meter and are refused. A program that declares an `@ cli` entry, or
/// a lone file that imports a sibling module, is attempted too: the JIT route prepares it like the
/// interpreter's package route, which binds the authored operands and options and links the
/// imports, and a bad operand ends the run with the interpreter route's own report. Every other
/// input is attempted: a program that declares kernels runs its host half on the JIT against
/// the device session the resolved `--device`, `--threads` and `--partitions` select, and any
/// other program compiles as one host program. Nothing here prepares the package a second time to
/// choose the route: the kernel route decides from its single preparation.
///
/// A declined attempt can read and analyze inputs but never executes host program code. A
/// kernel-host decline is refused by the device route. Cluster placement is refused before this
/// helper is called.
fn default_engine_route(
    args: &RunArgs,
    input_path: &Path,
    diagnostic_mode: radix::services::DiagnosticMode,
    effective_diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
) -> Option<faber_cli::engine_route::HostFallback> {
    use faber_cli::engine_route::HostFallback;
    let stream_chunk_bytes = if args.routing.no_package {
        args.stream_chunk_bytes.and_then(std::num::NonZeroU64::new)
    } else {
        package::resolve_stream_chunk_bytes(args.stream_chunk_bytes, input_path)
            .ok()
            .flatten()
    };
    let (selection, shape) = {
        // Route-resolution failures stay with the error reporting path so normal reporting owns them.
        let Ok((selection, workers)) = resolve_route_options(args, input_path) else {
            return None;
        };
        (selection, cpu_device_shape(args, workers))
    };
    if selection == DeviceSelection::Interpreter {
        return None;
    }
    if matches!(
        selection,
        DeviceSelection::Metal
            | DeviceSelection::Cuda
            | DeviceSelection::Amd
            | DeviceSelection::Cpu
    ) {
        super::device_plugin::forward_to_device_plugin(
            super::device_plugin::backend_name_for_selection(selection),
            &super::device_plugin::raw_cli_args(),
        );
    }
    if args.shuffle_seed.is_some() {
        return Some(HostFallback::ShuffleSeed);
    }
    if is_zip_archive(input_path) {
        return Some(HostFallback::Archive);
    }
    #[cfg(feature = "mir-clif")]
    {
        // A test-only file has nothing to run; name that refusal, so the JIT does not silently
        // run its empty program.
        if package::manifestless_file_is_test_only(input_path) {
            if let Ok(source) = fs::read_to_string(input_path) {
                super::refuse_test_only_source(&input_path.display().to_string(), &source);
            }
            return None;
        }
        let (config, diagnostics_locale_pack) = match script_package_config(
            input_path,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
            args.kernel.device_mode.to_compiler(),
            KernelSwitches {
                safe: args.kernel.safe,
                deterministic: args.kernel.deterministic,
                providers: args.kernel.providers.map(crate::cli::Providers::choice),
                stream_chunk_bytes,
                no_package: args.routing.no_package,
            },
        ) {
            Ok(pair) => pair,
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
        let config = config.with_diagnostic_policy(effective_diagnostic_policy.clone());
        let stats_requested = args.requests_run_stats();
        let rendering = package::FailureRendering {
            mode: diagnostic_mode,
            pack: diagnostics_locale_pack.clone(),
        };
        let routing = package::KernelRouting {
            config: &config,
            selection,
            shape,
            package_prep: if args.routing.no_package {
                None
            } else if args.routing.package {
                package_prep_reason(input_path, args.source.locale.as_deref())
                    .or(Some(faber_cli::engine_route::HostFallback::FileImports))
            } else {
                package_prep_reason(input_path, args.source.locale.as_deref())
            },
            rendering: &rendering,
            stats: stats_requested,
        };
        let kernel = package::KernelPolicy {
            device_mode: args.kernel.device_mode.to_compiler(),
            safe: args.kernel.safe,
            deterministic: args.kernel.deterministic,
            providers: args.kernel.providers.map(crate::cli::Providers::choice),
        };
        let host_routing = package::HostRunRouting {
            package: args.routing.package,
            no_package: args.routing.no_package,
        };
        match package::run_default_engine_or_decline_with_script_path(
            input_path,
            Some(input_path),
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
            kernel,
            host_routing,
            &args.args,
            args.debug,
            package::EngineBanner::Show,
            Some(&routing),
        ) {
            package::DefaultDecline::Announce(reason) => Some(reason),
            // A failure the route met before any program code ran: a source, configuration,
            // operand or device-admission error, reported with the diagnostics it carries.
            package::DefaultDecline::Refused(diagnostics) => {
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
        Some(HostFallback::NoJitInBuild)
    }
}

/// Whether `path` is a regular file with the exact Unicode extension `zip`.
fn is_zip_archive(path: &Path) -> bool {
    path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("zip")
}

/// Return source-run refusal guidance for existing files ending in `.fmir` or `.fmir.txt`.
///
/// This is a case-sensitive name check, not an image parser. `None` means the path is not a file,
/// has no UTF-8 filename, or has neither suffix; it does not prove runnable source. Both image
/// forms recommend running the package source instead.
pub(super) fn fmir_image_input_error(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    let name = path.file_name()?.to_str()?;
    let shown = path.display();
    if name.ends_with(".fmir") {
        Some(format!(
            "`{shown}` is a built FMIR image, not a runnable input for `faber run`; run the package source with `faber run <package>`"
        ))
    } else if name.ends_with(".fmir.txt") {
        Some(format!(
            "`{shown}` is a built FMIR text image, not a runnable input for `faber run`; run the package source with `faber run <package>`"
        ))
    } else {
        None
    }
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
    switches: KernelSwitches,
) -> Result<
    (
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    ),
    Box<Diagnostic>,
> {
    analysis_config(
        radix::module::Target::HirTypeScript,
        input,
        locale,
        diagnostics_locale,
        device_mode,
        switches.no_package,
    )
    .map(|(config, diagnostics_locale_pack)| {
        let config = switches.apply(config, input);
        (config, diagnostics_locale_pack)
    })
}

/// Resolve the run's diagnostic policy for reporting. When it can promote a non-error to an
/// error, analyze the source under that policy before launching any execution engine.
fn enforce_run_diagnostic_policy(
    input_path: &Path,
    args: &RunArgs,
    cli_policy: &radix::module::driver::DiagnosticPolicy,
    diagnostic_mode: radix::services::DiagnosticMode,
) -> radix::module::driver::DiagnosticPolicy {
    let effective_policy = if args.routing.no_package {
        cli_policy.clone()
    } else {
        match package::resolve_diagnostic_policy(cli_policy, input_path) {
            Ok(policy) => policy,
            Err(diagnostic) => {
                eprint_run_diagnostics(
                    std::slice::from_ref(diagnostic.as_ref()),
                    diagnostic_mode,
                    None,
                    eprint_route_diagnostics,
                );
                exit_status::exit_for_run_diagnostic(diagnostic.as_ref());
            }
        }
    };
    if !effective_policy.may_promote_to_error() {
        return effective_policy;
    }
    if is_zip_archive(input_path) {
        return effective_policy;
    }
    let check_path = input_path;
    let target_spelling = match args.target {
        Some(crate::cli::RunTarget::Go) => "go",
        Some(crate::cli::RunTarget::Swift) => "swift",
        Some(crate::cli::RunTarget::Python) => "python",
        Some(crate::cli::RunTarget::Isa) => "isa",
        Some(crate::cli::RunTarget::ClifJit) => "clif",
        Some(crate::cli::RunTarget::Interpreter) => "stepper",
        None => match args.device {
            Some(package::DeviceChoice::Interpreter) => "stepper",
            _ => "clif",
        },
    };
    let Some(target) = radix::module::codegen::Target::from_spelling(target_spelling) else {
        return effective_policy;
    };
    let Ok((config, diagnostics_locale_pack)) = (if args.routing.no_package {
        single_file_run_config(
            target,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
            args.kernel.device_mode.to_compiler(),
        )
    } else {
        package::config_with_locale(
            target,
            check_path,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
        )
    }) else {
        return effective_policy;
    };
    let kernel = package::KernelPolicy {
        device_mode: args.kernel.device_mode.to_compiler(),
        safe: args.kernel.safe,
        deterministic: args.kernel.deterministic,
        providers: args.kernel.providers.map(crate::cli::Providers::choice),
    };
    let config = kernel
        .apply(config, (!args.routing.no_package).then_some(check_path))
        .with_diagnostic_policy(effective_policy.clone());
    let mut diagnostics = if args.routing.no_package {
        let Ok(source) = std::fs::read_to_string(check_path) else {
            return effective_policy;
        };
        let name = check_path.display().to_string();
        radix::services::check_diagnostics_for_source_with_config(
            &name, &source, false, None, None, &config,
        )
        .diagnostics
    } else {
        package::run_package_preflight_with_hook(
            &config,
            check_path,
            diagnostics_locale_pack.as_ref(),
        )
    };
    diagnostics = radix::services::normalize_locale002_notes(diagnostics);
    diagnostics = faber_cli::postprocess::drop_declared_locale002_notes(diagnostics);
    radix::program::analyze::apply_remaining_diagnostic_policy(&mut diagnostics, &effective_policy);
    if diagnostics.iter().any(Diagnostic::is_error) {
        eprint_run_diagnostics(
            &diagnostics,
            diagnostic_mode,
            diagnostics_locale_pack.as_ref(),
            eprint_route_diagnostics,
        );
        exit_status::exit_for_compile_failure(&diagnostics);
    }
    effective_policy
}

fn single_file_run_config(
    target: radix::module::Target,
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
    let (config, diag_pack) =
        package::no_package_config_with_locale(target, locale, diagnostics_locale)?;
    Ok((config.with_device_mode(device_mode), diag_pack))
}

fn clif_jit_analysis_config(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    no_package: bool,
) -> Result<
    (
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    ),
    Box<Diagnostic>,
> {
    analysis_config(
        radix::module::Target::MirClif,
        input,
        locale,
        diagnostics_locale,
        device_mode,
        no_package,
    )
}

fn analysis_config(
    target: radix::module::Target,
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    no_package: bool,
) -> Result<
    (
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    ),
    Box<Diagnostic>,
> {
    if no_package {
        return single_file_run_config(target, locale, diagnostics_locale, device_mode);
    }
    package::config_with_locale(target, input, locale, diagnostics_locale).map(
        |(config, diagnostics_locale_pack)| {
            (
                config.with_device_mode(device_mode),
                diagnostics_locale_pack,
            )
        },
    )
}

/// The kernel switches of `faber run`: `--safe`, `--deterministic` and the optional streaming
/// chunk size, each also resolved against its `[device]` package setting unless `--no-package` is set.
#[derive(Debug, Clone, Copy)]
struct KernelSwitches {
    safe: bool,
    deterministic: bool,
    providers: Option<package::ProvidersChoice>,
    stream_chunk_bytes: Option<std::num::NonZeroU64>,
    no_package: bool,
}

impl KernelSwitches {
    /// `config` with each switch the flag or the manifest turns on.
    fn apply(
        self,
        config: radix::module::driver::Config,
        input: &Path,
    ) -> radix::module::driver::Config {
        let mut config = config;
        config.stream_chunk_bytes = self.stream_chunk_bytes;
        config.providers_none = if self.no_package {
            self.providers.unwrap_or(package::ProvidersChoice::Auto)
        } else {
            package::resolve_providers(self.providers, input)
        } == package::ProvidersChoice::None;
        let safe = if self.no_package {
            self.safe
        } else {
            package::resolve_safe_kernels(self.safe, input)
        };
        let deterministic = if self.no_package {
            self.deterministic
        } else {
            package::resolve_deterministic_kernels(self.deterministic, input)
        };
        let config = if safe {
            config.with_safe_kernels()
        } else {
            config
        };
        if deterministic {
            config.with_deterministic_kernels()
        } else {
            config
        }
    }
}

/// Probe the entry for an `@ cli` root using the script runner's declaration predicate.
///
/// A single `.fab` file is its own entry; other paths use package discovery. Discovery/read failure
/// or an unrecognized declaration returns false without diagnostics, leaving the actual run to
/// report errors. Detection uses `crate::source_probe::source_declares_cli_entry`, whose reader is the
/// product default; recognition under other reader locales is not verified by this probe. The JIT
/// routes use the answer to prepare the entry like the interpreter's package route, which binds
/// the authored operands and options.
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
        crate::source_probe::source_declares_cli_entry(&entry.display().to_string(), &source)
    })
}

/// Why a JIT run of `input_path` must be prepared like the interpreter's package route, or `None`.
///
/// The generic single-input compile binds no `@ cli` operands or options and resolves no sibling
/// imports of a lone `.fab` file (`norma:` and kernel imports are its exceptions). A unit that
/// needs either is prepared by the package route instead, which does both. The reason names what
/// the interpreter would have been left to do, for builds that cannot prepare that way.
#[cfg(feature = "mir-clif")]
pub(super) fn package_prep_reason(
    input_path: &Path,
    cli_locale: Option<&str>,
) -> Option<faber_cli::engine_route::HostFallback> {
    use faber_cli::engine_route::HostFallback;
    if input_declares_cli_entry(input_path) {
        Some(HostFallback::CliEntry)
    } else if package::manifestless_file_declares_non_kernel_import_with_locale(
        input_path, cli_locale,
    ) || package::manifestless_file_is_hir_only(input_path)
    {
        Some(HostFallback::FileImports)
    } else {
        None
    }
}

/// Whether `path` is an existing file with exactly the UTF-8 extension `fab`.
/// This shape test does not exclude manifest-backed files or inspect imports/content; it is not
/// interchangeable with the package-versus-single-source routing predicate.
#[cfg(any(test, feature = "mir-clif"))]
pub(super) fn is_single_fab_file(path: &Path) -> bool {
    path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("fab")
}

/// Resolve device selection, then CPU workers, then partition compatibility before launch.
///
/// Device precedence is CLI, manifest, then `cpu`. Worker precedence is CLI, applicable CPU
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
    let (selection, workers) = if args.routing.no_package {
        let selection = args
            .device
            .map_or(DeviceSelection::Cpu, package::DeviceChoice::selection);
        let workers = if let Some(threads) = args.threads {
            if selection != DeviceSelection::Cpu {
                return Err(Box::new(Diagnostic::from_id_bridged_with_message(
                    radix::module::diagnostics::DiagnosticId::CliThreadsRequiresCpuDevice,
                    "`--threads` requires `--device cpu`",
                )));
            }
            std::num::NonZeroU32::new(threads)
        } else {
            None
        };
        (selection, workers)
    } else {
        let selection = package::resolve_device_selection(args.device, input_path)?;
        let workers = package::resolve_cpu_threads(args.threads, selection, input_path)?;
        (selection, workers)
    };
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

/// Reject explicit partitions for `auto` and `interpreter`, which cannot honor partition shape.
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
    // AMD spanning is not built: one partition is the whole device, and a larger count is
    // refused by name rather than by the generic "valid only with" list.
    if selection == DeviceSelection::Amd {
        return match partitions {
            Some(count) if count > 1 => Err(Box::new(
                exit_status::usage_diagnostic_error(format!(
                    "`--device amd` does not support `--partitions {count}`: spanning one logical device across several AMD GPUs is not built; use one partition"
                ))
                .with_arg("issue", "E_AMD_PARTITIONS")
                .with_arg("device", "amd")
                .with_arg("partitions", count.to_string()),
            )),
            _ => Ok(()),
        };
    }
    Err(Box::new(
        exit_status::usage_diagnostic_error(
            "`--partitions` is valid only with `--device cpu`, `--device metal` or `--device cuda`",
        )
        .with_arg("issue", "E_PARTITIONS_REQUIRES_CPU")
        .with_arg(exit_status::DEVICE_ARG, selection.spelling()),
    ))
}

/// Print compact route diagnostics in order, retaining recognized structured refusal issues.
///
/// Errors with `E_DEVICE_`, `E_BACKEND_`, `E_THREADS_`, `E_PARTITIONS_`, or `E_NO_` issue prefixes
/// display that issue before the message; other errors show only the message. Non-errors use the
/// warning prefix. This renderer does not classify status or synthesize missing diagnostic facts.
pub(super) fn eprint_route_diagnostics(diagnostics: &[Diagnostic]) {
    for diag in diagnostics {
        if diag.is_error() {
            match diag.issue() {
                Some(code)
                    if code.starts_with("E_DEVICE_")
                        || code.starts_with("E_BACKEND_")
                        || code.starts_with("E_THREADS_")
                        || code.starts_with("E_PARTITIONS_")
                        || code.starts_with("E_CLUSTER_")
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

#[cfg(feature = "hir-fhir")]
fn install_run_ir_cache(
    args: &RunArgs,
    ir_cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) {
    let input_path = package::absolutize_path(&args.path);
    let Some(cache_mode) = super::check_ir_cache::run_cache_mode(ir_cache_mode, args, &input_path)
    else {
        return;
    };
    let target_spelling = match args.target {
        Some(crate::cli::RunTarget::ClifJit) | None => "clif",
        _ => return,
    };
    super::phase_counts::begin_from_env("run", target_spelling);
    super::phase_counts::set_package_mode(true);
    super::phase_counts::set_ir_cache_enabled(true);
    exit_status::set_before_exit_hook(super::phase_counts::finish_if_active);

    package::set_run_preflight_hook(move |config, path, locale_pack| {
        super::check_ir_cache::try_run_package_preflight_cached(
            cache_mode,
            path,
            config,
            locale_pack,
        )
        .unwrap_or_else(|| {
            super::phase_counts::measure_preflight(|| {
                radix::program::analyze::check_package(
                    config,
                    path,
                    &package::faber_analysis_seams(),
                )
            })
        })
    });

    if cache_mode == radix::program::ir_cache::CacheControlMode::Bypass {
        super::phase_counts::record_ir_cache_miss("bypassed");
        return;
    }

    let cli_policy = args.diagnostics.diagnostic_policy();
    let Ok(effective_policy) = package::resolve_diagnostic_policy(&cli_policy, &input_path) else {
        return;
    };
    if effective_policy.may_promote_to_error() {
        // `enforce_run_diagnostic_policy` will invoke the installed hook once.
        return;
    }
    let Some(target) = radix::module::codegen::Target::from_spelling(target_spelling) else {
        return;
    };
    let Ok((config, diagnostics_locale_pack)) = package::config_with_locale(
        target,
        &input_path,
        args.source.locale.as_deref(),
        args.diagnostics.diagnostics_locale.as_deref(),
    ) else {
        return;
    };
    let kernel = package::KernelPolicy {
        device_mode: args.kernel.device_mode.to_compiler(),
        safe: args.kernel.safe,
        deterministic: args.kernel.deterministic,
        providers: args.kernel.providers.map(crate::cli::Providers::choice),
    };
    let config = kernel
        .apply(config, Some(&input_path))
        .with_diagnostic_policy(effective_policy);
    drop(super::check_ir_cache::try_run_package_preflight_cached(
        cache_mode,
        &input_path,
        &config,
        diagnostics_locale_pack.as_ref(),
    ));
}

#[cfg(test)]
#[path = "run_analysis_test.rs"]
mod run_analysis_tests;

#[cfg(all(test, feature = "hir-faber"))]
#[path = "run_test.rs"]
mod tests;

/// Render diagnostics under CLI mode while preserving message-only package refusals.
/// `compact` renders the whole batch in normal mode and message-only package refusals in expanded
/// mode; other expanded diagnostics use the selected pack or catalog templates when the pack is
/// `None`. This prints only; callers own path remapping, guard cleanup, and status classification.
/// Renderer failure can itself terminate the process with `SOFTWARE`.
pub(super) fn eprint_run_diagnostics(
    diagnostics: &[Diagnostic],
    mode: radix::services::DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
    compact: fn(&[Diagnostic]),
) {
    if mode == radix::services::DiagnosticMode::Normal
        && !diagnostics.is_empty()
        && diagnostics
            .iter()
            .all(|d| d.issue() == Some("cli_argument_error"))
    {
        for diagnostic in diagnostics {
            eprintln!("{}", diagnostic.message);
        }
        return;
    }
    if let Some(lines) = runner_trap_lines(diagnostics) {
        for line in lines {
            eprintln!("{line}");
        }
        return;
    }
    faber_cli::postprocess::print_diagnostics_or_compact(
        diagnostics,
        mode,
        diagnostics_locale_pack,
        compact,
    );
}

/// Reduce package-wrapped runner traps to the shared one-line stderr contract.
/// Other package diagnostics (including explicit abort reports) keep their renderer.
fn runner_trap_lines(diagnostics: &[Diagnostic]) -> Option<Vec<String>> {
    if diagnostics.is_empty() {
        return None;
    }
    diagnostics
        .iter()
        .map(|diagnostic| {
            let class = diagnostic
                .args
                .iter()
                .find(|arg| arg.name == "exit_status")?
                .value
                .parse::<u8>()
                .ok()?;
            let is_trap_class = radix_runtime_contract::trap::TRAP_TABLE
                .iter()
                .any(|row| row.class == class);
            (faber_cli::postprocess::is_package_diagnostic(diagnostic)
                && is_trap_class
                && !diagnostic
                    .message
                    .starts_with(radix_runtime_contract::trap::ABORT_LINE_PREFIX))
            .then(|| radix_runtime_contract::trap::trap_line(&diagnostic.message))
        })
        .collect()
}
