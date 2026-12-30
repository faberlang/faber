#![allow(dead_code)]

//! Execution routing for source paths, command strings, the REPL, and the hidden FMIR image runner.
//!
//! With `runner` enabled, parsed CLI arguments enter here and produce process effects, not compiler
//! artifacts. `radix` owns analysis, coherent HIR/MIR companion state, lowering, and validation;
//! `crate::package` owns package, compiled-target, cluster, and device orchestration. This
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
//! Diagnostics go to stderr and failures generally exit through `crate::exit_status`. Reporting
//! statistics is diagnostic measurement, not a performance guarantee. Archive guards need explicit
//! drops before process exit; some early/fatal paths bypass cleanup. `crate::script` owns
//! interpreted exit/abort trapping and always serves `-c` and the REPL; built images are refused.

use crate::cli_surface::RunArgs;
use crate::exit_status;
use crate::input_shape::locale_without_package_error;
use crate::package;
use radix::module::diagnostics::Diagnostic;
use radix::program::mir::DeviceSelection;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use crate::device_cli::run_stats::{self, RunStatsArtifact};

fn validate_env_cluster_device(
    choice: package::DeviceChoice,
    cluster_device: Option<&str>,
) -> Result<(), Box<Diagnostic>> {
    let normalized_cluster_device = cluster_device
        .map(|raw| raw.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let incompatible_class = match (choice, normalized_cluster_device.as_deref()) {
        (package::DeviceChoice::Interpreter | package::DeviceChoice::Amd, _) => Some("cuda/metal"),
        (package::DeviceChoice::Cpu, Some("cuda" | "fake-cuda")) => Some("cuda"),
        (package::DeviceChoice::Cpu, Some("metal")) => Some("metal"),
        (package::DeviceChoice::Cpu, None | Some("cpu")) => Some("cuda/metal"),
        (package::DeviceChoice::Metal, Some("cuda" | "fake-cuda")) => Some("cuda"),
        (package::DeviceChoice::Cuda, Some("metal")) => Some("metal"),
        _ => None,
    };
    if let Some(expected_device) = incompatible_class {
        return Err(Box::new(
            exit_status::usage_diagnostic_error(format!(
                "`--device {}` does not match GPU cluster topology device class `{expected_device}`",
                choice.selection().spelling()
            ))
            .with_arg("issue", "E_CLUSTER_DEVICE_MISMATCH")
            .with_arg(exit_status::DEVICE_ARG, choice.selection().spelling()),
        ));
    }
    Ok(())
}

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
pub fn cmd_run(args: &RunArgs) {
    if matches!(
        args.target,
        Some(crate::cli_surface::RunTarget::Interpreter)
    ) {
        eprintln!(
            "error: `runner` is no longer a `faber run` target; the MIR interpreter is no longer available"
        );
        exit_status::exit_usage();
    }
    crate::device_cli::validate_diagnostic_args(&args.diagnostics);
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
                .is_some_and(|ext| ext == crate::run_stats::ROUTE || ext == "fmir")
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
    if !args.routing.no_package {}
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
                exit_status::exit_with(status);
            }
        }
    };

    // Explicit compiled targets own dispatch and do not return. Name them before handing off.
    if args.cluster.is_none() {
        match args.target {
            Some(crate::cli_surface::RunTarget::Go) => eprintln!("engine: compiled (go)"),
            Some(crate::cli_surface::RunTarget::Swift) => eprintln!("engine: compiled (swift)"),
            Some(crate::cli_surface::RunTarget::Python) => {
                eprintln!("engine: compiled (python)")
            }
            Some(crate::cli_surface::RunTarget::Isa) => {
                eprintln!("engine: compiled (isa)")
            }
            Some(crate::cli_surface::RunTarget::ClifJit) => eprintln!("engine: clif-jit"),
            _ => {}
        }
    }

    // Interpreter landings are refused from several depths of the run, so the pack that renders
    // the refusal is installed once, before any route.
    crate::engine_route::configure(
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
    crate::library::configure_embedded_library_home_if_unset();
    match args.target {
        Some(crate::cli_surface::RunTarget::Go) => {
            eprintln!("error: external emitter targets are handled by `faber`");
            exit_status::exit_usage();
        }
        Some(crate::cli_surface::RunTarget::Swift) => {
            eprintln!("error: external emitter targets are handled by `faber`");
            exit_status::exit_usage();
        }
        Some(crate::cli_surface::RunTarget::Python) => {
            eprintln!("error: external emitter targets are handled by `faber`");
            exit_status::exit_usage();
        }
        Some(crate::cli_surface::RunTarget::Isa) => {
            eprintln!("error: external emitter targets are handled by `faber`");
            exit_status::exit_usage();
        }
        _ => {}
    }

    let effective_diagnostic_policy =
        enforce_run_diagnostic_policy(&input_path, args, &diagnostic_policy, diagnostic_mode);

    // Cluster topology owns placement and admission; validate it before any ordinary engine route.
    // GPU clusters route directly into the `clif-jit` device bridge; legacy CPU clusters remain
    // refused with `ENGINE001` so no silent interpreter fallback occurs.
    if let Some(cluster_path) = args.cluster.as_deref() {
        {
            fn validate_gpu_cluster_options(
                args: &RunArgs,
                topology: &faber_device_runtime::cluster::ClusterTopology,
            ) -> Result<(), Box<Diagnostic>> {
                if let Some(target) = args.target
                    && target != crate::cli_surface::RunTarget::ClifJit
                {
                    return Err(Box::new(
                        exit_status::usage_diagnostic_error(
                            "GPU `--cluster` execution is only supported on the `clif-jit` engine",
                        )
                        .with_arg("issue", "E_CLUSTER_TARGET"),
                    ));
                }
                let expected_device = if topology.is_cuda() { "cuda" } else { "metal" };
                if let Some(choice) = args.device {
                    let compatible = (topology.is_cuda() && choice == package::DeviceChoice::Cuda)
                        || (topology.is_metal() && choice == package::DeviceChoice::Metal);
                    if !compatible {
                        return Err(Box::new(
                            exit_status::usage_diagnostic_error(format!(
                                "`--device {}` does not match GPU cluster topology device class `{expected_device}`",
                                choice.selection().spelling()
                            ))
                            .with_arg("issue", "E_CLUSTER_DEVICE_MISMATCH")
                            .with_arg(exit_status::DEVICE_ARG, choice.selection().spelling()),
                        ));
                    }
                }
                if args.threads.is_some() {
                    return Err(Box::new(
                        exit_status::usage_diagnostic_error(
                            "`--threads` requires `--device cpu` and cannot be combined with a GPU `--cluster`",
                        )
                        .with_arg("issue", "E_CLUSTER_THREADS"),
                    ));
                }
                let topology_partitions = topology.partition_count().map_err(|detail| {
                    Box::new(
                        exit_status::usage_diagnostic_error(format!(
                            "invalid cluster partition count: {detail}"
                        ))
                        .with_arg("issue", "E_CLUSTER_CONFIG"),
                    )
                })?;
                if let Some(requested) = args.partitions
                    && requested != topology_partitions
                {
                    return Err(Box::new(
                        exit_status::usage_diagnostic_error(format!(
                            "`--partitions {requested}` does not match cluster topology partition count {topology_partitions}"
                        ))
                        .with_arg("issue", "E_CLUSTER_PARTITIONS_MISMATCH")
                        .with_arg("partitions", requested.to_string()),
                    ));
                }
                Ok(())
            }

            let is_env_cluster = cluster_path == Path::new("env");
            let env_bootstrap_error = |detail: &str| {
                if let Some(requested) = args.partitions
                    && detail.contains("`--partitions")
                {
                    exit_status::usage_diagnostic_error(detail.to_owned())
                        .with_arg("issue", "E_CLUSTER_PARTITIONS_MISMATCH")
                        .with_arg("partitions", requested.to_string())
                } else {
                    exit_status::usage_diagnostic_error(format!(
                        "invalid `--cluster env` configuration: {detail}"
                    ))
                    .with_arg("issue", "E_CLUSTER_CONFIG")
                }
            };
            let topology = if is_env_cluster {
                // Validate static CLI flags and rendezvous env contract before opening sockets.
                if let Some(target) = args.target
                    && target != crate::cli_surface::RunTarget::ClifJit
                {
                    let diagnostic = exit_status::usage_diagnostic_error(
                        "GPU `--cluster` execution is only supported on the `clif-jit` engine",
                    )
                    .with_arg("issue", "E_CLUSTER_TARGET");
                    eprint_run_diagnostics(
                        std::slice::from_ref(&diagnostic),
                        diagnostic_mode,
                        None,
                        eprint_route_diagnostics,
                    );
                    exit_status::exit_for_run_diagnostic(&diagnostic);
                }
                if args.threads.is_some() {
                    let diagnostic = exit_status::usage_diagnostic_error(
                        "`--threads` requires `--device cpu` and cannot be combined with a GPU `--cluster`",
                    )
                    .with_arg("issue", "E_CLUSTER_THREADS");
                    eprint_run_diagnostics(
                        std::slice::from_ref(&diagnostic),
                        diagnostic_mode,
                        None,
                        eprint_route_diagnostics,
                    );
                    exit_status::exit_for_run_diagnostic(&diagnostic);
                }
                if let Some(choice) = args.device
                    && let Err(diagnostic) =
                        validate_env_cluster_device(choice, args.cluster_device.as_deref())
                {
                    eprint_run_diagnostics(
                        std::slice::from_ref(diagnostic.as_ref()),
                        diagnostic_mode,
                        None,
                        eprint_route_diagnostics,
                    );
                    exit_status::exit_for_run_diagnostic(diagnostic.as_ref());
                }
                let env_options = faber_device_runtime::cluster::EnvBootstrapOptions {
                    cli_device: args
                        .device
                        .map(|choice| choice.selection().spelling().to_owned()),
                    cluster_device: args.cluster_device.clone(),
                    cluster_mesh: args.cluster_mesh.clone(),
                    local_partitions: args.local_partitions,
                    expected_partitions: args
                        .partitions
                        .and_then(|count| usize::try_from(count).ok()),
                    token_file: args.token_file.clone(),
                    join_timeout_ms: args.join_timeout_ms,
                    partition_budget_bytes: args.partition_budget_bytes,
                    worker_port: args.worker_port,
                    advertise_addr: args.advertise_addr.clone(),
                };
                match faber_device_runtime::cluster::ClusterTopology::validate_env(&env_options) {
                    Ok(true) => {}
                    Ok(false) => {
                        crate::engine_route::refuse_host_interpreter(
                            &crate::engine_route::HostFallback::Cluster,
                        );
                    }
                    Err(detail) => {
                        let diagnostic = env_bootstrap_error(&detail);
                        eprint_run_diagnostics(
                            std::slice::from_ref(&diagnostic),
                            diagnostic_mode,
                            None,
                            eprint_route_diagnostics,
                        );
                        exit_status::exit_for_run_diagnostic(&diagnostic);
                    }
                }
                match faber_device_runtime::cluster::ClusterTopology::from_env(&env_options) {
                    Ok(topology) => topology,
                    Err(detail) => {
                        let diagnostic = env_bootstrap_error(&detail);
                        eprint_run_diagnostics(
                            std::slice::from_ref(&diagnostic),
                            diagnostic_mode,
                            None,
                            eprint_route_diagnostics,
                        );
                        exit_status::exit_for_run_diagnostic(&diagnostic);
                    }
                }
            } else {
                match faber_device_runtime::cluster::ClusterTopology::read(cluster_path) {
                    Ok(topology) => topology,
                    Err(detail) => {
                        let diagnostic = exit_status::usage_diagnostic_error(format!(
                            "invalid cluster configuration `{}`: {detail}",
                            cluster_path.display()
                        ))
                        .with_arg("issue", "E_CLUSTER_CONFIG");
                        eprint_run_diagnostics(
                            std::slice::from_ref(&diagnostic),
                            diagnostic_mode,
                            None,
                            eprint_route_diagnostics,
                        );
                        exit_status::exit_for_run_diagnostic(&diagnostic);
                    }
                }
            };
            if !topology.is_gpu() {
                // CPU cluster placement ran the host program on the MIR interpreter and its workers
                // ran kernels on the interpreted lane engine: refused, never a silent interpreter run.
                crate::engine_route::refuse_host_interpreter(
                    &crate::engine_route::HostFallback::Cluster,
                );
            }
            if let Err(diagnostic) = validate_gpu_cluster_options(&args, &topology) {
                eprint_run_diagnostics(
                    std::slice::from_ref(diagnostic.as_ref()),
                    diagnostic_mode,
                    None,
                    eprint_route_diagnostics,
                );
                exit_status::exit_for_run_diagnostic(diagnostic.as_ref());
            }
            topology.stage();
            let fallback = default_engine_route(
                &args,
                &input_path,
                diagnostic_mode,
                &effective_diagnostic_policy,
            );
            drop(faber_device_runtime::cluster::ClusterTopology::take_staged());
            if let Some(reason) = &fallback {
                crate::engine_route::refuse_host_interpreter(reason);
            }
            eprintln!("error: GPU cluster run left no engine to execute the program");
            exit_status::exit_software();
        }
    }

    let kernel = package::KernelPolicy {
        device_mode: args.kernel.device_mode.to_compiler(),
        safe: args.kernel.safe,
        deterministic: args.kernel.deterministic,
        providers: args
            .kernel
            .providers
            .map(crate::cli_surface::Providers::choice),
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
        Some(crate::cli_surface::RunTarget::Interpreter) => None,
        Some(crate::cli_surface::RunTarget::Go) => {
            eprintln!("error: external emitter targets are handled by `faber`");
            exit_status::exit_usage();
        }
        Some(crate::cli_surface::RunTarget::Swift) => {
            eprintln!("error: external emitter targets are handled by `faber`");
            exit_status::exit_usage();
        }
        Some(crate::cli_surface::RunTarget::Python) => {
            eprintln!("error: external emitter targets are handled by `faber`");
            exit_status::exit_usage();
        }
        Some(crate::cli_surface::RunTarget::Isa) => {
            eprintln!("error: external emitter targets are handled by `faber`");
            exit_status::exit_usage();
        }
        // Returning means a package-prepared unit (CLI entry, sibling imports) failed to prepare
        // before anything ran; the interpreter route below reports that failure, text and status.
        Some(crate::cli_surface::RunTarget::ClifJit) => {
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
                    exit_status::exit_with(status);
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
                        exit_status::exit_with(status);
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
            cmd_run_clif_jit_with_device(
                &input_path,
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
            None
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
            exit_status::exit_with(status);
        }
    };

    if let Some(reason) = &fallback {
        crate::engine_route::refuse_host_interpreter(reason);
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
) -> Option<crate::engine_route::HostFallback> {
    use crate::engine_route::HostFallback;
    let stream_chunk_bytes = if args.routing.no_package {
        args.stream_chunk_bytes.and_then(std::num::NonZeroU64::new)
    } else {
        package::resolve_stream_chunk_bytes(args.stream_chunk_bytes, input_path)
            .ok()
            .flatten()
    };
    let (mut selection, mut shape) = if args.cluster.is_some() {
        (
            DeviceSelection::Auto,
            crate::device_cli::mir_session::CpuDeviceShape::default(),
        )
    } else {
        // Route-resolution failures stay with the interpreter path so its normal reporting owns them.
        let Ok((selection, workers)) = resolve_route_options(args, input_path) else {
            return None;
        };
        (selection, cpu_device_shape(args, workers))
    };
    if selection == DeviceSelection::Interpreter {
        return None;
    }
    if args.shuffle_seed.is_some() {
        return Some(HostFallback::ShuffleSeed);
    }
    if is_zip_archive(input_path) {
        return Some(HostFallback::Archive);
    }
    {
        // A test-only file has nothing to run; name that refusal, so the JIT does not silently
        // run its empty program.
        if package::manifestless_file_is_test_only(input_path) {
            if let Ok(source) = fs::read_to_string(input_path) {
                crate::device_cli::refuse_test_only_source(
                    &input_path.display().to_string(),
                    &source,
                );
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
                providers: args
                    .kernel
                    .providers
                    .map(crate::cli_surface::Providers::choice),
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
                exit_status::exit_with(status);
            }
        };
        let config = config.with_diagnostic_policy(effective_diagnostic_policy.clone());
        let stats_requested = args.requests_run_stats();

        let device = {
            let cluster = match faber_device_runtime::cluster::ClusterTopology::take_staged() {
                Some(topology) => Some(topology),
                None => match args.cluster.as_deref() {
                    Some(path) => {
                        match faber_device_runtime::cluster::ClusterTopology::read(path) {
                            Ok(topology) => Some(topology),
                            Err(detail) => {
                                let diagnostic = exit_status::usage_diagnostic_error(format!(
                                    "invalid cluster configuration `{}`: {detail}",
                                    path.display()
                                ))
                                .with_arg("issue", "E_CLUSTER_CONFIG");
                                eprint_run_diagnostics(
                                    std::slice::from_ref(&diagnostic),
                                    diagnostic_mode,
                                    None,
                                    eprint_route_diagnostics,
                                );
                                exit_status::exit_for_run_diagnostic(&diagnostic);
                            }
                        }
                    }
                    None => None,
                },
            };
            let cluster_summary = cluster.as_ref().map(|topology| {
                selection = if topology.is_cuda() {
                    DeviceSelection::Cuda
                } else {
                    DeviceSelection::Metal
                };
                let partitions = topology.partition_count().unwrap_or(1);
                shape = crate::device_cli::mir_session::CpuDeviceShape {
                    workers: None,
                    partitions: std::num::NonZeroU32::new(partitions)
                        .unwrap_or(std::num::NonZeroU32::MIN),
                };
                (topology.engine_tag(), topology.worker_count(), partitions)
            });
            let stats_metadata = if stats_requested {
                match run_stats::package_metadata(input_path) {
                    Ok(metadata) => Some(metadata),
                    Err(_) => return Some(HostFallback::Stats),
                }
            } else {
                None
            };
            let stats_started = Instant::now();
            let stats_reporter = stats_metadata.map(|metadata| {
                let stdout_stats = args.stats;
                let stats_file = args.stats_file.clone();
                let started = stats_started;
                std::rc::Rc::new(
                    move |device: faber_device_runtime::receipt::DeviceRunReceipt,
                          host: Option<radix_mir_values::RunnerStats>,
                          exit: i32| {
                        let mut artifact = RunStatsArtifact::new(
                            metadata.clone(),
                            host.unwrap_or_default(),
                            elapsed_wall_ms(started),
                            exit,
                        );
                        let kernel_engine = (device.runtime.launch_count > 0
                            || device.runtime.cpu_partitions.is_some()
                            || device.runtime.cluster.is_some()
                            || device.runtime.span.is_some())
                        .then(|| {
                            if let Some((engine, workers, partitions)) = cluster_summary {
                                return run_stats::KernelEngineMetadata {
                                    engine: engine.to_owned(),
                                    workers,
                                    partitions,
                                };
                            }
                            let cpu = device.runtime.cpu_partitions.as_ref();
                            let partitions = cpu
                                .map(|coverage| coverage.partitions)
                                .or_else(|| {
                                    device.runtime.span.as_ref().map(|span| span.partitions)
                                })
                                .unwrap_or(1);
                            run_stats::KernelEngineMetadata {
                                engine: if cpu.is_some() { "cpu" } else { "gpu" }.to_owned(),
                                workers: cpu.map_or(0, |coverage| {
                                    u32::try_from(coverage.workers).unwrap_or(u32::MAX)
                                }),
                                partitions: u32::try_from(partitions).unwrap_or(u32::MAX),
                            }
                        });
                        artifact = artifact
                            .with_engine("clif-jit", None, kernel_engine)
                            .with_cold_start(run_stats::ColdStartMetadata {
                                host_compile_ns: device.host_compile_ns,
                                package_analysis_ns: device.package_analysis_ns,
                                mir_lowering_ns: device.mir_lowering_ns,
                                image_kernel_construction_ns: device
                                    .image_kernel_construction_ns
                                    .clone(),
                                image_build_ns: device.image_build_ns,
                                image_kernel_count: device.image_kernel_count,
                                image_build_ns_per_kernel: device.image_build_ns_per_kernel,
                                emission_ns: device.image_emission_ns,
                                ptx_compile_ns: device.image_ptx_compile_ns,
                                metal_library_compile_ns: device.metal_library_compile_ns,
                                metal_pipeline_compile_ns: device.metal_pipeline_compile_ns,
                                module_compile_ns: device.module_compile_ns,
                                cuda_driver_module_load_ns: device.cuda_driver_module_load_ns,
                                model_upload_ns: device.model_upload_ns,
                                model_bytes_uploaded: device.model_bytes_uploaded,
                                kir_prepare: run_stats::device_kir_prepare_metadata_from_receipt(
                                    &device,
                                ),
                                session_reuse: false,
                                execution_ns: device.execution_ns,
                            });
                        artifact.device_step_counts = device
                            .step_counts
                            .iter()
                            .map(|(function_id, name, count)| run_stats::DeviceStepCount {
                                function_id: *function_id,
                                name: name.clone(),
                                count: *count,
                            })
                            .collect();
                        artifact.device = Some(run_stats::device_metadata_from_receipt(&device));
                        let launch_note = format!(
                            "device: launches cpu={} gpu={} total={}",
                            device.runtime.cpu_launch_count,
                            device.runtime.gpu_launch_count,
                            device.runtime.launch_count
                        );
                        let peak_note = format!(
                            "device: peak allocated {} bytes",
                            device.runtime.peak_allocated_bytes
                        );
                        let stream_note = (device.stream.launches > 0).then(|| {
                            let idle = device
                                .stream
                                .inter_chunk_idle_ns
                                .map_or_else(|| "untimed".to_owned(), |ns| format!("{ns}ns"));
                            format!(
                                "device: stream launches={} chunks={} chunk_bytes={} idle={idle}",
                                device.stream.launches,
                                device.stream.chunks,
                                device.stream.chunk_bytes
                            )
                        });
                        if stdout_stats {
                            let mut stdout = io::stdout().lock();
                            drop(writeln!(stdout, "device: dispatched (measured)"));
                            drop(stdout.flush());
                            eprintln!("{launch_note}");
                            eprintln!("{peak_note}");
                            if let Some(note) = &stream_note {
                                eprintln!("{note}");
                            }
                        } else {
                            println!("device: dispatched (measured)");
                            println!("{launch_note}");
                            println!("{peak_note}");
                            if let Some(note) = &stream_note {
                                println!("{note}");
                            }
                        }
                        if let Err(error) =
                            run_stats::emit(&artifact, stdout_stats, stats_file.as_ref())
                        {
                            run_stats::exit_for_emit_error("run statistics", &error);
                        }
                    },
                )
                    as std::rc::Rc<
                        dyn Fn(
                            faber_device_runtime::receipt::DeviceRunReceipt,
                            Option<radix_mir_values::RunnerStats>,
                            i32,
                        ),
                    >
            });
            faber_device_runtime::cluster::KernelDeviceRouting {
                stats_reporter,
                cluster,
            }
        };
        let rendering = package::FailureRendering {
            mode: diagnostic_mode,
            pack: diagnostics_locale_pack.clone(),
        };
        let routing = DeviceKernelRouting {
            config: &config,
            selection,
            shape,
            package_prep: if args.routing.no_package {
                None
            } else if args.routing.package {
                package_prep_reason(input_path, args.source.locale.as_deref())
                    .or(Some(crate::engine_route::HostFallback::FileImports))
            } else {
                package_prep_reason(input_path, args.source.locale.as_deref())
            },
            rendering: &rendering,
            stats: stats_requested,
            device,
        };
        let kernel = package::KernelPolicy {
            device_mode: args.kernel.device_mode.to_compiler(),
            safe: args.kernel.safe,
            deterministic: args.kernel.deterministic,
            providers: args
                .kernel
                .providers
                .map(crate::cli_surface::Providers::choice),
        };
        let host_routing = package::HostRunRouting {
            package: args.routing.package,
            no_package: args.routing.no_package,
        };
        match run_default_engine_with_device(
            input_path,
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
pub fn fmir_image_input_error(path: &Path) -> Option<String> {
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
        Some(crate::cli_surface::RunTarget::Go) => "go",
        Some(crate::cli_surface::RunTarget::Swift) => "swift",
        Some(crate::cli_surface::RunTarget::Python) => "python",
        Some(crate::cli_surface::RunTarget::Isa) => "isa",
        Some(crate::cli_surface::RunTarget::ClifJit) => "clif",
        Some(crate::cli_surface::RunTarget::Interpreter) => "stepper",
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
        providers: args
            .kernel
            .providers
            .map(crate::cli_surface::Providers::choice),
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
    diagnostics = crate::postprocess::drop_declared_locale002_notes(diagnostics);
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
pub fn package_prep_reason(
    input_path: &Path,
    cli_locale: Option<&str>,
) -> Option<crate::engine_route::HostFallback> {
    use crate::engine_route::HostFallback;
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
pub fn is_single_fab_file(path: &Path) -> bool {
    path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("fab")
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
) -> crate::device_cli::mir_session::CpuDeviceShape {
    crate::device_cli::mir_session::CpuDeviceShape {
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
pub fn eprint_route_diagnostics(diagnostics: &[Diagnostic]) {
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

/// Render diagnostics under CLI mode while preserving message-only package refusals.
/// `compact` renders the whole batch in normal mode and message-only package refusals in expanded
/// mode; other expanded diagnostics use the selected pack or catalog templates when the pack is
/// `None`. This prints only; callers own path remapping, guard cleanup, and status classification.
/// Renderer failure can itself terminate the process with `SOFTWARE`.
pub fn eprint_run_diagnostics(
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
    crate::postprocess::print_diagnostics_or_compact(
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
            (crate::postprocess::is_package_diagnostic(diagnostic)
                && is_trap_class
                && !diagnostic
                    .message
                    .starts_with(radix_runtime_contract::trap::ABORT_LINE_PREFIX))
            .then(|| radix_runtime_contract::trap::trap_line(&diagnostic.message))
        })
        .collect()
}

/// Device-enabled kernel routing mirroring `crate::package::KernelRouting` plus device stats/cluster.
struct DeviceKernelRouting<'a> {
    config: &'a radix::module::driver::Config,
    selection: radix::program::mir::DeviceSelection,
    shape: crate::device_cli::mir_session::CpuDeviceShape,
    package_prep: Option<crate::engine_route::HostFallback>,
    rendering: &'a package::FailureRendering,
    stats: bool,
    device: faber_device_runtime::cluster::KernelDeviceRouting,
}

#[allow(clippy::too_many_arguments)]
fn cmd_run_clif_jit_with_device(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: package::KernelPolicy,
    analysis: Option<(
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    )>,
    selection: radix::program::mir::DeviceSelection,
    shape: crate::device_cli::mir_session::CpuDeviceShape,
    package_prep: bool,
    routing: package::HostRunRouting,
    program_args: &[String],
    stats_reporter: Option<Box<dyn FnOnce((u64, u64, u64, u64, u64, i32))>>,
    diagnostic_mode: radix::services::DiagnosticMode,
) {
    let route_timing = std::cell::Cell::new(None);
    let isolated_scratch = if routing.no_package {
        Some(
            tempfile::Builder::new()
                .prefix("faber-run-clif-")
                .tempdir()
                .unwrap_or_else(|error| {
                    eprintln!("error: could not create JIT run scratch directory: {error}");
                    exit_status::exit_cant_create();
                }),
        )
    } else {
        None
    };
    let effective_input = if let Some(dir) = isolated_scratch.as_ref() {
        match package::stage_no_package_source(input, dir.path()) {
            Ok(staged) => staged,
            Err(diag) => {
                drop(isolated_scratch);
                crate::postprocess::print_diagnostics(
                    std::slice::from_ref(&*diag),
                    diagnostic_mode,
                    None,
                );
                exit_status::exit_for_diagnostic(&diag);
            }
        }
    } else {
        input.to_path_buf()
    };
    if stats_reporter.is_some() && (routing.no_package || package_prep) {
        let diagnostic = crate::engine_route::host_interpreter_diagnostic(
            &crate::engine_route::HostFallback::Stats,
        );
        crate::postprocess::print_diagnostics(
            std::slice::from_ref(&diagnostic),
            diagnostic_mode,
            None,
        );
        exit_status::exit_for_run_diagnostic(&diagnostic);
    }
    package::exit_with_cli_help_if_requested(
        analysis.as_ref().map(|(config, _)| config),
        &effective_input,
        program_args,
    );
    let _pending_script_path = package::PendingScriptPathGuard::new(Some(input));
    crate::device_cli::clif_device::run_if_kernel_package(
        analysis.clone(),
        &effective_input,
        program_args,
        selection,
        shape,
        diagnostic_mode,
        package_prep,
        stats_reporter.is_some(),
        &route_timing,
    );
    drop(_pending_script_path);
    drop(isolated_scratch);
    package::cmd_run_clif_jit_with_script_path(
        input,
        Some(input),
        locale,
        diagnostics_locale,
        kernel,
        analysis,
        selection,
        package::mir::CpuDeviceShape {
            workers: shape.workers,
            partitions: shape.partitions,
        },
        package_prep,
        routing,
        program_args,
        stats_reporter,
        diagnostic_mode,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_default_engine_with_device(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: package::KernelPolicy,
    routing: package::HostRunRouting,
    program_args: &[String],
    note: bool,
    banner: package::EngineBanner,
    kernels: Option<&DeviceKernelRouting<'_>>,
) -> package::DefaultDecline {
    let isolated_scratch = if routing.no_package {
        match tempfile::Builder::new().prefix("faber-run-clif-").tempdir() {
            Ok(dir) => Some(dir),
            Err(error) => {
                return package::DefaultDecline::Refused(vec![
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
        match package::stage_no_package_source(input, dir.path()) {
            Ok(staged) => staged,
            Err(diag) => {
                drop(isolated_scratch);
                return package::DefaultDecline::Refused(vec![*diag]);
            }
        }
    } else {
        input.to_path_buf()
    };
    let cleanup = isolated_scratch.map(|dir| {
        std::rc::Rc::new(std::cell::RefCell::new(Some(package::StagedScratch::Dir(
            dir,
        ))))
    });
    package::exit_with_cli_help_if_requested(
        kernels.map(|routing| routing.config),
        &effective_input,
        program_args,
    );
    let _pending_script_path = package::PendingScriptPathGuard::new(Some(input));
    if let Some(kernel_routing) = kernels {
        let route_outcome = crate::device_cli::clif_device::run_default_kernel_package(
            kernel_routing.config,
            &effective_input,
            program_args,
            kernel_routing.selection,
            kernel_routing.shape,
            note,
            banner,
            cleanup.clone(),
            kernel_routing.rendering,
            kernel_routing.package_prep.is_some(),
            kernel_routing.device.stats_reporter.clone(),
            kernel_routing.device.cluster.as_ref(),
        );
        let decline = match route_outcome {
            crate::device_cli::clif_device::DefaultKernelRoute::NotClaimed
                if kernel_routing.stats =>
            {
                Some(package::DefaultDecline::Announce(
                    crate::engine_route::HostFallback::Stats,
                ))
            }
            crate::device_cli::clif_device::DefaultKernelRoute::NotClaimed => None,
            crate::device_cli::clif_device::DefaultKernelRoute::PrepareFailed(diagnostics)
                if kernel_routing.stats =>
            {
                Some(package::DefaultDecline::Refused(diagnostics))
            }
            crate::device_cli::clif_device::DefaultKernelRoute::PrepareFailed(_) => None,
            crate::device_cli::clif_device::DefaultKernelRoute::Deferred(diagnostics)
            | crate::device_cli::clif_device::DefaultKernelRoute::Refused(diagnostics) => {
                Some(package::DefaultDecline::Refused(diagnostics))
            }
            crate::device_cli::clif_device::DefaultKernelRoute::HostDeclined(diagnostics) => Some(
                package::DefaultDecline::Announce(crate::engine_route::HostFallback::JitDeclined(
                    diagnostics.first().map_or_else(
                        || "the JIT refused the host program".to_owned(),
                        |diagnostic| diagnostic.message.clone(),
                    ),
                )),
            ),
        };
        if let Some(mut decline) = decline {
            if routing.no_package
                && let package::DefaultDecline::Refused(diagnostics) = &mut decline
            {
                package::remap_staged_diagnostic_paths(diagnostics, &effective_input, input);
            }
            if let Some(guard) = &cleanup {
                drop(guard.borrow_mut().take());
            }
            return decline;
        }
    }
    drop(_pending_script_path);
    if let Some(guard) = &cleanup {
        drop(guard.borrow_mut().take());
    }
    let host_kernels = kernels.map(|k| package::KernelRouting {
        config: k.config,
        selection: k.selection,
        shape: package::mir::CpuDeviceShape {
            workers: k.shape.workers,
            partitions: k.shape.partitions,
        },
        package_prep: k.package_prep.clone(),
        rendering: k.rendering,
        stats: k.stats,
    });
    package::run_default_engine_or_decline_with_script_path(
        input,
        Some(input),
        locale,
        diagnostics_locale,
        kernel,
        routing,
        program_args,
        note,
        banner,
        host_kernels.as_ref(),
    )
}

#[cfg(test)]
#[path = "run_cmd_test.rs"]
mod run_cmd_test;
