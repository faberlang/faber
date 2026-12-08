#![cfg(feature = "run")]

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

#[cfg(feature = "interpreter")]
use crate::cli::ReplArgs;
use crate::cli::RunArgs;
#[cfg(feature = "interpreter")]
use crate::script::{
    interpret_source, interpret_source_or_exit, print_run_source_error, raw_exit_code,
    status_for_run_source_error,
};
use faber_cli::exit_status;
use faber_cli::input_shape::locale_without_package_error;
use faber_cli::package;
#[cfg(feature = "interpreter")]
use faber_cli::package::DeviceChoice;
use radix::module::diagnostics::Diagnostic;
#[cfg(feature = "interpreter")]
use radix::module::mir::StdioHost;
use radix::program::mir::DeviceSelection;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
#[cfg(feature = "interpreter")]
use std::process::ExitCode;
use std::time::Instant;

use super::run_stats::{self, RunStatsArtifact};

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
#[path = "run_device_route.rs"]
mod device_route;
#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
use device_route::try_device_session;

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
pub(super) fn cmd_run(args: &RunArgs) {
    if matches!(args.target, Some(crate::cli::RunTarget::Interpreter)) {
        eprintln!(
            "error: `runner` is no longer a `faber run` target; use `--device interpreter` to select the MIR interpreter"
        );
        exit_status::exit_usage();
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
            || super::archive::is_zip_archive(&input_path)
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
    if args.cluster.is_none() {
        match args.target {
            Some(crate::cli::RunTarget::Python) => eprintln!("engine: compiled (python)"),
            Some(crate::cli::RunTarget::C) => eprintln!("engine: compiled (c)"),
            Some(crate::cli::RunTarget::Swift) => eprintln!("engine: compiled (swift)"),
            Some(crate::cli::RunTarget::Go) => eprintln!("engine: compiled (go)"),
            Some(crate::cli::RunTarget::Ts) => eprintln!("engine: compiled (typescript)"),
            Some(crate::cli::RunTarget::ClifJit) => eprintln!("engine: clif-jit"),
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
    let effective_diagnostic_policy =
        enforce_run_diagnostic_policy(&input_path, args, &diagnostic_policy, diagnostic_mode);
    #[cfg(not(feature = "mir-clif"))]
    drop(effective_diagnostic_policy);

    // Cluster topology owns placement and admission; validate it before any ordinary engine route.
    // GPU clusters route directly into the `clif-jit` device bridge; legacy CPU clusters remain
    // refused with `ENGINE001` so no silent interpreter fallback occurs.
    if let Some(cluster_path) = args.cluster.as_deref() {
        #[cfg(feature = "device-runtime")]
        {
            fn validate_gpu_cluster_options(
                args: &RunArgs,
                topology: &package::cluster::ClusterTopology,
            ) -> Result<(), Box<Diagnostic>> {
                if let Some(target) = args.target
                    && target != crate::cli::RunTarget::ClifJit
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
                    let compatible = matches!(choice, package::DeviceChoice::Auto)
                        || (topology.is_cuda() && choice == package::DeviceChoice::Cuda)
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
                    && target != crate::cli::RunTarget::ClifJit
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
                if let Some(choice) = args.device {
                    let normalized_cluster_device = args
                        .cluster_device
                        .as_deref()
                        .map(|raw| raw.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty());
                    let incompatible_class = match (choice, normalized_cluster_device.as_deref()) {
                        (package::DeviceChoice::Interpreter | package::DeviceChoice::Amd, _) => {
                            Some("cuda/metal")
                        }
                        (package::DeviceChoice::Cpu, Some("cuda" | "fake-cuda")) => Some("cuda"),
                        (package::DeviceChoice::Cpu, Some("metal")) => Some("metal"),
                        (package::DeviceChoice::Metal, Some("cuda" | "fake-cuda")) => Some("cuda"),
                        (package::DeviceChoice::Cuda, Some("metal")) => Some("metal"),
                        _ => None,
                    };
                    if let Some(expected_device) = incompatible_class {
                        let diagnostic = exit_status::usage_diagnostic_error(format!(
                            "`--device {}` does not match GPU cluster topology device class `{expected_device}`",
                            choice.selection().spelling()
                        ))
                        .with_arg("issue", "E_CLUSTER_DEVICE_MISMATCH")
                        .with_arg(exit_status::DEVICE_ARG, choice.selection().spelling());
                        eprint_run_diagnostics(
                            std::slice::from_ref(&diagnostic),
                            diagnostic_mode,
                            None,
                            eprint_route_diagnostics,
                        );
                        exit_status::exit_for_run_diagnostic(&diagnostic);
                    }
                }
                let env_options = package::cluster::EnvBootstrapOptions {
                    cli_device: args
                        .device
                        .map(|choice| choice.selection().spelling().to_owned()),
                    cluster_device: args.cluster_device.clone(),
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
                match package::cluster::ClusterTopology::validate_env(&env_options) {
                    Ok(true) => {}
                    Ok(false) => {
                        faber_cli::engine_route::refuse_host_interpreter(
                            &faber_cli::engine_route::HostFallback::Cluster,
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
                match package::cluster::ClusterTopology::from_env(&env_options) {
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
                match package::cluster::ClusterTopology::read(cluster_path) {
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
                faber_cli::engine_route::refuse_host_interpreter(
                    &faber_cli::engine_route::HostFallback::Cluster,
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
            let fallback = default_engine_route(&args, &input_path, diagnostic_mode);
            drop(package::cluster::ClusterTopology::take_staged());
            if let Some(reason) = &fallback {
                faber_cli::engine_route::refuse_host_interpreter(reason);
            }
            eprintln!("error: GPU cluster run left no engine to execute the program");
            exit_status::exit_software();
        }
        #[cfg(not(feature = "device-runtime"))]
        {
            drop(cluster_path);
            eprintln!("error: cluster execution requires device-runtime");
            exit_status::exit_usage();
        }
    }

    // Emitted host programs take their worker policy to code generation, while the interpreter's
    // device routes continue to resolve device workers below. Partitions have no emitted-device
    // meaning and are deliberately ignored on these five host targets.
    let emitted_workers = match args.target {
        Some(
            crate::cli::RunTarget::Python
            | crate::cli::RunTarget::C
            | crate::cli::RunTarget::Swift
            | crate::cli::RunTarget::Go
            | crate::cli::RunTarget::Ts,
        ) => resolve_emitted_host_workers(&args, &input_path),
        _ => radix::module::driver::HostWorkerCount::RuntimeDefault,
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
    // `Some` names an interpreter landing that is refused before execution; `None` is the oracle
    // (`--device interpreter`), or a failure the interpreter route reports itself.
    let fallback = match args.target {
        // An explicit interpreter and non-JIT fallback reasons converge here. Host JIT declines
        // are refused by the shared diagnostic path before interpretation begins.
        Some(crate::cli::RunTarget::Interpreter) => None,
        Some(crate::cli::RunTarget::Python) => package::cmd_run_python(
            &input_path,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
            kernel,
            emitted_workers,
            host_routing,
            &args.args,
            diagnostic_mode,
        ),
        Some(crate::cli::RunTarget::C) => package::cmd_run_c(
            &input_path,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
            kernel,
            emitted_workers,
            host_routing,
            &args.args,
            diagnostic_mode,
        ),
        Some(crate::cli::RunTarget::Swift) => package::cmd_run_swift(
            &input_path,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
            kernel,
            emitted_workers,
            host_routing,
            &args.args,
            diagnostic_mode,
        ),
        #[cfg(feature = "hir-ts")]
        Some(crate::cli::RunTarget::Ts) => package::cmd_run_ts(
            &input_path,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
            kernel,
            emitted_workers,
            host_routing,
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
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
            kernel,
            emitted_workers,
            host_routing,
            &args.args,
            diagnostic_mode,
        ),
        #[cfg(not(feature = "hir-go"))]
        Some(crate::cli::RunTarget::Go) => {
            eprintln!("error: this faber build has no Go target; rebuild with feature `hir-go`");
            exit_status::exit_usage();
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
            package::cmd_run_clif_jit(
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
                        config.with_diagnostic_policy(effective_diagnostic_policy),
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
        None => default_engine_route(&args, &input_path, diagnostic_mode),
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
        faber_cli::engine_route::refuse_host_interpreter(reason);
    }
    // Every other route has run the program or exited. What remains is the interpreter, which
    // only an explicit `--device interpreter` request selects.
    if selection != DeviceSelection::Interpreter {
        eprintln!("error: the run left no engine to execute the program");
        exit_status::exit_software();
    }
    #[cfg(feature = "interpreter")]
    {
        if let Some(seed) = args.shuffle_seed {
            if !radix::module::mir::configure_shuffle_seed(seed) {
                eprintln!("note: shuffle seed already configured; the first value stays in effect");
            }
        }
        enable_device_counter_report(args.debug);
        // The only route that opens the interpreter: the caller asked for it by name.
        eprintln!("engine: interpreter");
        open_interpreter();
        interpret_path(
            &input_path,
            &args.args,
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
            selection,
            cpu_device_shape(&args, workers),
            args.stats,
            args.stats_file.as_ref(),
            diagnostic_mode,
            "interpreter",
            args.routing,
        );
    }
    #[cfg(not(feature = "interpreter"))]
    {
        // Without the interpreter no route consumes the worker count.
        let _workers = workers;
        eprintln!("error: this faber build has no interpreter; rebuild with feature `interpreter`");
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
) -> Option<faber_cli::engine_route::HostFallback> {
    use faber_cli::engine_route::HostFallback;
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
            package::mir::CpuDeviceShape::default(),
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
    if super::archive::is_zip_archive(input_path) {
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
        let stats_requested = args.requests_run_stats();
        #[cfg(not(feature = "device-runtime"))]
        if stats_requested {
            return Some(HostFallback::Stats);
        }
        #[cfg(feature = "device-runtime")]
        let device = {
            let cluster = match package::cluster::ClusterTopology::take_staged() {
                Some(topology) => Some(topology),
                None => match args.cluster.as_deref() {
                    Some(path) => match package::cluster::ClusterTopology::read(path) {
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
                    },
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
                shape = package::mir::CpuDeviceShape {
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
                    move |device: package::mir::DeviceRunReceipt,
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
                                session_reuse: false,
                                execution_ns: device.execution_ns,
                            });
                        artifact.device = Some(run_stats::DeviceMetadata::from_receipt(&device));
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
                            package::mir::DeviceRunReceipt,
                            Option<radix_mir_values::RunnerStats>,
                            i32,
                        ),
                    >
            });
            package::cluster::KernelDeviceRouting {
                stats_reporter,
                cluster,
            }
        };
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
            #[cfg(feature = "device-runtime")]
            device,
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
        match package::run_default_engine_or_decline(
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
    #[cfg(not(feature = "mir-clif"))]
    {
        Some(HostFallback::NoJitInBuild)
    }
}

#[cfg(feature = "interpreter")]
/// Turn on Metal's end-of-run counters report when `--debug` asks for it.
///
/// Only the interpreter route reports them, so this runs from `cmd_run` when the interpreter is
/// about to start. Without the Metal device runtime it does nothing.
fn enable_device_counter_report(debug: bool) {
    let _debug = debug;
    #[cfg(all(feature = "device-runtime", target_os = "macos"))]
    if debug {
        radix_device_metal::set_report_counters(true);
    }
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

#[cfg(feature = "interpreter")]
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
    switches: KernelSwitches,
    selection: DeviceSelection,
    cpu: package::mir::CpuDeviceShape,
    stats: bool,
    stats_file: Option<&std::path::PathBuf>,
    diagnostic_mode: radix::services::DiagnosticMode,
    host_engine: &str,
    routing: crate::cli::PackageRoutingArgs,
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
        let (config, diagnostics_locale_pack) = match runner_package_config(
            archive.package_input(),
            locale,
            diagnostics_locale,
            device_mode,
            switches,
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
                    )
                    .with_engine(host_engine, None, None)
                    .with_cold_start(run_stats::ColdStartMetadata {
                        host_compile_ns: 0,
                        package_analysis_ns: outcome.timing.package_analysis_ns,
                        mir_lowering_ns: outcome.timing.mir_lowering_ns,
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
                        session_reuse: false,
                        execution_ns: 0,
                    });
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

    let package_shaped = if routing.no_package {
        false
    } else {
        routing.package || is_package_interpret_input_with_locale(path, locale)
    };
    if package_shaped {
        let (config, diagnostics_locale_pack) =
            match runner_package_config(path, locale, diagnostics_locale, device_mode, switches) {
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
                    )
                    .with_engine(host_engine, None, None)
                    .with_cold_start(run_stats::ColdStartMetadata {
                        host_compile_ns: 0,
                        package_analysis_ns: outcome.timing.package_analysis_ns,
                        mir_lowering_ns: outcome.timing.mir_lowering_ns,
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
                        session_reuse: false,
                        execution_ns: 0,
                    });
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
        match runner_package_config(path, locale, diagnostics_locale, device_mode, switches) {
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
        DeviceSelection::Auto | DeviceSelection::Interpreter | DeviceSelection::Cpu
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

#[cfg(feature = "interpreter")]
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

#[cfg(feature = "interpreter")]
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
    let archive_guard = if super::archive::is_zip_archive(input_path) {
        match super::archive::extract_package_archive(input_path) {
            Ok(archive) => Some(archive),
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
    } else {
        None
    };
    let check_path = archive_guard
        .as_ref()
        .map_or(input_path, |archive| archive.package_input());
    let target_spelling = match args.target {
        Some(crate::cli::RunTarget::Python) => "python",
        Some(crate::cli::RunTarget::C) => "c",
        Some(crate::cli::RunTarget::Swift) => "swift",
        Some(crate::cli::RunTarget::Go) => "go",
        Some(crate::cli::RunTarget::Ts) => "ts",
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
        radix::program::analyze::check_package(
            &config,
            check_path,
            &package::faber_analysis_seams(),
        )
    };
    diagnostics = radix::services::normalize_locale002_notes(diagnostics);
    diagnostics = faber_cli::postprocess::drop_declared_locale002_notes(diagnostics);
    radix::module::apply_diagnostic_policy(&mut diagnostics, &effective_policy);
    if diagnostics.iter().any(Diagnostic::is_error) {
        if let Some(archive) = archive_guard {
            archive.remap_diagnostics(&mut diagnostics);
            eprint_run_diagnostics(
                &diagnostics,
                diagnostic_mode,
                diagnostics_locale_pack.as_ref(),
                eprint_route_diagnostics,
            );
            drop(archive);
        } else {
            eprint_run_diagnostics(
                &diagnostics,
                diagnostic_mode,
                diagnostics_locale_pack.as_ref(),
                eprint_route_diagnostics,
            );
        }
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

#[cfg(feature = "interpreter")]
/// Build the MIR runner's interpreter analysis configuration for a source/package path.
///
/// This installs the MIR-stepper identity for reference execution.
fn runner_analysis_config(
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
    let target = radix::module::Target::MirStepper;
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

#[cfg(feature = "interpreter")]
/// Build runner configuration with package locales, development packs, and safe-kernel policy.
fn runner_package_config(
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
    runner_analysis_config(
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

#[cfg(all(test, feature = "interpreter"))]
/// Whether an interpreted path needs the package-MIR dispatcher for discovery/import linking.
///
/// True for a directory, a `faber.toml` filename (even if absent), or an existing file beneath a
/// manifest. Also true for an existing `.fab` with a detected non-kernel, non-`norma:` import.
/// The import probe lexes the top-level source once with the file's frontmatter locale, or the
/// supplied CLI locale, and suppresses read/lex failures. It does not resolve imports or certify
/// a valid program. `norma:` imports are linked by `script::run_with_session` even when this is
/// false. This does not classify archives; `interpret_path` handles archives first.
pub(super) fn is_package_interpret_input(path: &Path) -> bool {
    is_package_interpret_input_with_locale(path, None)
}

#[cfg(feature = "interpreter")]
fn is_package_interpret_input_with_locale(path: &Path, cli_locale: Option<&str>) -> bool {
    package::is_manifest_backed_or_directory_package_input(path)
        || package::manifestless_file_declares_non_kernel_import_with_locale(path, cli_locale)
        || package::manifestless_file_is_hir_only(path)
}

/// Whether `path` is an existing file with exactly the UTF-8 extension `fab`.
/// This shape test does not exclude manifest-backed files or inspect imports/content; it is not
/// interchangeable with the package-versus-single-source routing predicate.
#[cfg(any(test, feature = "mir-clif"))]
pub(super) fn is_single_fab_file(path: &Path) -> bool {
    path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("fab")
}

/// Resolve the emitted-host worker option without changing device-route policy.
///
/// An explicit/reference manifest selection remains incompatible with an explicit CLI
/// `--threads`, preserving the named `E_THREADS_REQUIRES_CPU` refusal. Otherwise the emitted
/// target uses the shared flag > manifest > runtime-default order; device partitions are ignored.
fn resolve_emitted_host_workers(
    args: &RunArgs,
    input_path: &Path,
) -> radix::module::driver::HostWorkerCount {
    let fail = |diagnostic: Box<Diagnostic>| -> ! {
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
    };
    if args.routing.no_package {
        if args.threads.is_some() && matches!(args.device, Some(package::DeviceChoice::Interpreter))
        {
            eprintln!("error: `--threads` cannot be used with `--device interpreter`");
            exit_status::exit_usage();
        }
        return args.threads.and_then(std::num::NonZeroU32::new).map_or(
            radix::module::driver::HostWorkerCount::RuntimeDefault,
            radix::module::driver::HostWorkerCount::Fixed,
        );
    }
    let selection = match package::resolve_device_selection(args.device, input_path) {
        Ok(selection) => selection,
        Err(diagnostic) => fail(diagnostic),
    };
    if args.threads.is_some() && selection == DeviceSelection::Interpreter {
        let error = package::resolve_cpu_threads(args.threads, selection, input_path)
            .expect_err("explicit threads on reference must be refused");
        fail(error);
    }
    let workers = match package::resolve_emitted_host_threads(args.threads, input_path) {
        Ok(workers) => workers,
        Err(diagnostic) => fail(diagnostic),
    };
    workers.map_or(
        radix::module::driver::HostWorkerCount::RuntimeDefault,
        radix::module::driver::HostWorkerCount::Fixed,
    )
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
            .map_or(DeviceSelection::Auto, package::DeviceChoice::selection);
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

#[cfg(feature = "interpreter")]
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

#[cfg(feature = "interpreter")]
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

#[cfg(feature = "interpreter")]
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

#[cfg(feature = "interpreter")]
/// Execute an in-memory `-c`/`--command` source with the forwarded arguments and stdio host.
/// Uses the script runner, not default JIT routing. The diagnostic identity is `command-line`;
/// script errors and nonzero explicit exits terminate the process through the script adapter.
pub(super) fn cmd_eval(source: &str, device: Option<DeviceChoice>, args: Vec<String>) {
    require_explicit_interpreter(device, &faber_cli::engine_route::HostFallback::Script);
    let mut host = StdioHost::with_argumenta(args);
    interpret_source_or_exit("command-line", source, &mut host);
}

#[cfg(feature = "interpreter")]
/// Close the MIR runner's program-execution gate for the whole process: any program entry that
/// would start on the interpreter is refused with `ENGINE001` and the unavailable exit status.
/// Only an explicit `--device interpreter` request opens it again ([`open_interpreter`]).
pub(super) fn close_interpreter() {
    radix_mir_interpreter::close_program_execution(|| {
        faber_cli::engine_route::refuse_host_interpreter(
            &faber_cli::engine_route::HostFallback::Unrequested,
        );
    });
}

#[cfg(feature = "interpreter")]
/// Open the gate: the command explicitly asked for the interpreter (`--device interpreter`).
fn open_interpreter() {
    radix_mir_interpreter::open_program_execution();
}

#[cfg(feature = "interpreter")]
/// Open the MIR interpreter for a command that runs only there, or refuse (`ENGINE001`) unless the
/// caller selected `--device interpreter` by name.
pub(super) fn require_explicit_interpreter(
    device: Option<DeviceChoice>,
    reason: &faber_cli::engine_route::HostFallback,
) {
    if device != Some(DeviceChoice::Interpreter) {
        faber_cli::engine_route::refuse_host_interpreter(reason);
    }
    open_interpreter();
}

#[cfg(feature = "interpreter")]
/// Read REPL lines and reinterpret the entire accumulated source after each nonempty input.
///
/// Uses one stdio host with forwarded arguments, but no incremental compiler or persistent value
/// environment: earlier statements execute again, including their side effects. Erroneous appended
/// source is retained in the buffer and diagnostics are printed without ending the loop. Empty
/// lines are ignored; `:quit`, `:exit`, or EOF returns. A stdin read failure exits with `NO_INPUT`.
/// `interpret_source` discards successful script exit statuses, so they do not end the REPL.
pub(super) fn cmd_repl(args: ReplArgs) {
    require_explicit_interpreter(args.device, &faber_cli::engine_route::HostFallback::Script);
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

#[cfg(test)]
#[path = "run_analysis_test.rs"]
mod run_analysis_tests;

#[cfg(all(test, feature = "interpreter", feature = "hir-faber"))]
#[path = "run_test.rs"]
mod tests;

#[cfg(all(
    test,
    feature = "interpreter",
    feature = "device-runtime",
    target_os = "macos"
))]
#[path = "run_device_test.rs"]
mod run_device_tests;

#[cfg(all(
    test,
    feature = "interpreter",
    feature = "device-runtime",
    target_os = "macos"
))]
#[path = "run_device_hw_test.rs"]
mod run_device_hw_tests;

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
