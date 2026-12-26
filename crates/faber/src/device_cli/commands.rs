//! In-tree CLI entry points for worker, device-kernel inspection, GPU text emission,
//! device-targeted checks, and kernel-bearing shell scripts.

use std::ffi::OsString;
use std::path::Path;

use crate::cli_surface::{
    BuildArgs, CheckArgs, ControllerArgs, DeviceKernelsArgs, EmitArgs, FaberCliTarget, Providers,
    RunArgs, WorkerArgs,
};
use crate::device_cli::{
    device_advice, device_kernels, metal_text, run_cmd, validate_diagnostic_args,
};
use crate::exit_status;
use crate::package;
use radix::module::codegen::Target;
use radix::services::{CheckCommand, DiagnosticMode};

/// Run a cluster worker daemon (`faber worker --config ...` or `faber worker --join ...`).
pub fn cmd_worker(args: &WorkerArgs) {
    let result = if let Some(config) = &args.config {
        faber_device_runtime::cluster::run_worker_file(config)
    } else if let Some(join) = &args.join {
        let device = args.device.clone().unwrap_or_else(|| "cuda".to_owned());
        faber_device_runtime::cluster::run_worker_join(
            &faber_device_runtime::cluster::WorkerJoinOptions {
                join: join.clone(),
                device,
                bind: args.bind.clone(),
                token_file: args.token_file.clone(),
                local_partitions: args.local_partitions,
                join_timeout_ms: args.join_timeout_ms,
                partition_budget_bytes: args.partition_budget_bytes,
            },
        )
    } else {
        Err("either --config <FILE> or --join <HOST:PORT> is required".to_owned())
    };
    if let Err(error) = result {
        eprintln!("worker: {error}");
        std::process::exit(1);
    }
}

/// Run a recursive sub-cluster controller daemon (`faber controller ...`).
pub fn cmd_controller(args: &ControllerArgs) {
    let device = args.device.clone().unwrap_or_else(|| "cuda".to_owned());
    let result = faber_device_runtime::cluster::run_controller(
        &faber_device_runtime::cluster::ControllerJoinOptions {
            join: args.join.clone(),
            listen: args.listen.clone(),
            mesh_slice: args.mesh_slice.clone(),
            device,
            bind: args.bind.clone(),
            token_file: args.token_file.clone(),
            rank: args.rank,
            join_timeout_ms: args.join_timeout_ms,
        },
    );
    if let Err(error) = result {
        eprintln!("controller: {error}");
        std::process::exit(1);
    }
}

/// Inspect lowered device kernels (`faber debug device-kernels <input>`).
pub fn cmd_debug_device_kernels(args: &DeviceKernelsArgs) {
    let input = vec![args.input.to_string_lossy().into_owned()];
    let config = single_file_locale_config(&input, None, None)
        .0
        .with_target(Target::MirStepper);
    match device_kernels::inspect(&config, &args.input) {
        Ok(text) => print!("{text}"),
        Err(diagnostics) => {
            for diag in &diagnostics {
                let location = if diag.line.is_some() {
                    format!("{}: ", diag.display_location())
                } else {
                    String::new()
                };
                if diag.is_error() {
                    eprintln!("error: {location}{}", diag.message);
                } else {
                    eprintln!("warning: {location}{}", diag.message);
                }
            }
            exit_status::exit_for_diagnostics(&diagnostics);
        }
    }
}

fn single_file_locale_config(
    input: &[String],
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
) -> (
    radix::module::Config,
    Option<radix::module::locale::LocalePack>,
) {
    let code_pack = match package::locale_pack_for_emit_with_diagnostic(input, locale) {
        Ok(pack) => pack,
        Err(diagnostic) => {
            eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
            exit_status::exit_for_diagnostic(&diagnostic);
        }
    };
    let diag_pack = match diagnostics_locale {
        Some(loc) => match package::locale_pack_for_emit_with_diagnostic(input, Some(loc)) {
            Ok(pack) => pack,
            Err(diagnostic) => {
                eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                exit_status::exit_for_diagnostic(&diagnostic);
            }
        },
        None => code_pack.clone(),
    };
    let mut config = package::product_locale_base();
    if let Some(pack) = code_pack {
        config = if locale.is_some() {
            config.with_resolved_locale_pack(pack)
        } else {
            config.with_locale_pack(pack)
        };
    }
    (config, diag_pack)
}

/// Emit PTX text for a source file or package (`faber emit --target ptx-text`).
pub fn cmd_emit_ptx(args: &EmitArgs, diagnostic_policy: &radix::module::driver::DiagnosticPolicy) {
    if args.input.len() > 1 {
        eprintln!("error: `ptx-text` accepts one input");
        exit_status::exit_usage();
    }
    let original = args
        .input
        .first()
        .filter(|s| !s.is_empty() && s.as_str() != "-")
        .map(Path::new);
    if args.routing.package && original.is_none() {
        eprintln!("error: `emit --package` requires a package path, not stdin");
        exit_status::exit_usage();
    }
    if args.routing.no_package
        && original.is_some_and(|p| p.is_dir() || p.file_name().is_some_and(|n| n == "faber.toml"))
    {
        eprintln!(
            "error: `emit --no-package` requires a single source file, not a directory or manifest"
        );
        exit_status::exit_usage();
    }
    if args.routing.no_package || original.is_none() {
        crate::library::configure_embedded_library_home_if_unset();
    }
    let scratch = tempfile::tempdir().unwrap_or_else(|error| {
        eprintln!("error: cannot stage source: {error}");
        exit_status::exit_cant_create();
    });
    let stdin_path = scratch.path().join("stdin.fab");
    let source = match original {
        Some(path) => path,
        None => {
            use std::io::Read;
            let mut text = String::new();
            std::io::stdin()
                .read_to_string(&mut text)
                .unwrap_or_else(|error| {
                    eprintln!("error: cannot read stdin: {error}");
                    exit_status::exit_data_error();
                });
            std::fs::write(&stdin_path, text).unwrap_or_else(|error| {
                eprintln!("error: cannot stage stdin: {error}");
                exit_status::exit_cant_create();
            });
            &stdin_path
        }
    };
    let staged = if args.routing.no_package || original.is_none() {
        Some(
            package::stage_no_package_source(source, scratch.path()).unwrap_or_else(|diagnostic| {
                crate::postprocess::print_diagnostics(
                    &[*diagnostic],
                    args.diagnostics.diagnostic_mode(),
                    None,
                );
                exit_status::exit_data_error();
            }),
        )
    } else {
        None
    };
    let input = staged.as_deref().unwrap_or(source);
    let input_list = vec![input.display().to_string()];
    let (mut config, diagnostic_pack) = single_file_locale_config(
        &input_list,
        args.source.locale.as_deref(),
        args.diagnostics
            .diagnostics_locale
            .as_deref()
            .or(args.source.locale.as_deref()),
    );
    config = config.with_target(Target::MirStepper);
    if let Some(home) = args.library.library_home.as_deref() {
        config = config.with_library_home(package::absolutize_path(home));
    }
    let policy = if staged.is_some() {
        diagnostic_policy.clone()
    } else {
        package::resolve_diagnostic_policy(diagnostic_policy, input).unwrap_or_else(|diagnostic| {
            eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
            exit_status::exit_for_diagnostic(&diagnostic);
        })
    };
    let kernel = package::KernelPolicy {
        device_mode: args.kernel.device_mode.to_compiler(),
        safe: args.kernel.safe,
        deterministic: args.kernel.deterministic,
        providers: args.kernel.providers.map(Providers::choice),
    };
    let config = kernel.apply(
        config.with_diagnostic_policy(policy),
        if staged.is_some() { None } else { original },
    );
    match device_kernels::emit_ptx(&config, input) {
        Ok(text) => match &args.output {
            Some(path) => crate::postprocess::write_text_artifact(path, &text),
            None => print!("{text}"),
        },
        Err(mut diagnostics) => {
            if let Some(staged) = staged.as_deref() {
                package::remap_staged_diagnostic_paths(
                    &mut diagnostics,
                    staged,
                    original.unwrap_or(Path::new("<stdin>")),
                );
            }
            crate::postprocess::print_diagnostics(
                &diagnostics,
                args.diagnostics.diagnostic_mode(),
                diagnostic_pack.as_ref(),
            );
            exit_status::exit_for_diagnostics(&diagnostics);
        }
    }
}

/// Emit Metal shader source for a source file or package (`faber emit --target metal`).
pub fn cmd_emit_metal_text(
    args: &EmitArgs,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
) {
    let original = args
        .input
        .first()
        .filter(|s| !s.is_empty() && s.as_str() != "-")
        .map(Path::new);
    let is_stdin = original.is_none();
    if args.routing.package && is_stdin {
        eprintln!("error: `emit --package` requires a package path, not stdin");
        exit_status::exit_usage();
    }
    if args.routing.no_package || is_stdin {
        crate::library::configure_embedded_library_home_if_unset();
    }
    let scratch = if args.routing.no_package || is_stdin {
        Some(
            tempfile::Builder::new()
                .prefix("faber-emit-single-")
                .tempdir()
                .unwrap_or_else(|error| {
                    eprintln!("error: cannot stage source: {error}");
                    exit_status::exit_cant_create();
                }),
        )
    } else {
        None
    };
    let stdin_path;
    let source = match original {
        Some(path) => path,
        None => {
            use std::io::Read;
            let mut text = String::new();
            std::io::stdin()
                .read_to_string(&mut text)
                .unwrap_or_else(|error| {
                    eprintln!("error: cannot read stdin: {error}");
                    exit_status::exit_data_error();
                });
            let Some(dir) = scratch.as_ref() else {
                eprintln!("error: cannot allocate scratch directory for stdin");
                exit_status::exit_cant_create();
            };
            stdin_path = dir.path().join("main.fab");
            std::fs::write(&stdin_path, text).unwrap_or_else(|error| {
                eprintln!("error: cannot stage stdin: {error}");
                exit_status::exit_cant_create();
            });
            stdin_path.as_path()
        }
    };
    let staged = scratch.as_ref().map(|dir| {
        package::stage_no_package_source(source, dir.path()).unwrap_or_else(|diagnostic| {
            crate::postprocess::print_diagnostics(
                &[*diagnostic],
                args.diagnostics.diagnostic_mode(),
                None,
            );
            exit_status::exit_data_error();
        })
    });
    let effective = staged
        .as_deref()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| package::absolutize_path(source));
    let (config, diagnostic_pack) = if staged.is_some() {
        let (cfg, pack) = single_file_locale_config(
            &[],
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
        );
        (cfg.with_target(Target::MirMetal), pack)
    } else {
        match package::config_with_locale(
            Target::MirMetal,
            &effective,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
        ) {
            Ok(pair) => pair,
            Err(diag) => {
                package::fail_with_diagnostic(&package::attach_path_diagnostic_context(diag))
            }
        }
    };
    let kernel = package::KernelPolicy {
        device_mode: args.kernel.device_mode.to_compiler(),
        safe: args.kernel.safe,
        deterministic: args.kernel.deterministic,
        providers: args.kernel.providers.map(Providers::choice),
    };
    let policy = if staged.is_some() {
        diagnostic_policy.clone()
    } else {
        package::resolve_diagnostic_policy(diagnostic_policy, &effective).unwrap_or_else(|diag| {
            eprintln!("{}", radix::module::diagnostics::render_plain(&diag));
            exit_status::exit_for_diagnostic(&diag);
        })
    };
    let config = kernel.apply(
        config.with_diagnostic_policy(policy),
        if staged.is_some() {
            None
        } else {
            Some(effective.as_path())
        },
    );
    let metal_output = match metal_text::compile_package_metal_text_output(&config, &effective) {
        Ok(output) => output,
        Err(mut diagnostics) => {
            if let Some(staged_path) = staged.as_deref() {
                package::remap_staged_diagnostic_paths(
                    &mut diagnostics,
                    staged_path,
                    original.unwrap_or(Path::new("<stdin>")),
                );
            }
            crate::postprocess::print_diagnostics(
                &diagnostics,
                args.diagnostics.diagnostic_mode(),
                diagnostic_pack.as_ref(),
            );
            exit_status::exit_for_diagnostics(&diagnostics);
        }
    };
    if args.reflection {
        let output = radix::Output::MetalText(metal_output);
        let reflection_json = match radix::services::output_reflection_json(&output) {
            Ok(Some(json)) => json,
            Ok(None) => {
                eprintln!("error: target does not expose GPU reflection metadata");
                exit_status::exit_usage();
            }
            Err(err) => {
                eprintln!("error: failed to serialize GPU reflection metadata: {err}");
                exit_status::exit_software();
            }
        };
        if let Some(path) = &args.output {
            crate::postprocess::write_text_artifact(path, &reflection_json);
        } else {
            println!("{reflection_json}");
        }
        return;
    }
    let code = crate::postprocess::postprocess_code(
        metal_output.code,
        Target::MirMetal,
        args.format,
        args.linter,
    );
    if let Some(path) = &args.output {
        crate::postprocess::write_text_artifact(path, &code);
    } else {
        print!("{code}");
    }
}

/// Build Metal shader output for a package (`faber build --target metal`).
pub fn cmd_build_metal_text(args: &BuildArgs) {
    validate_diagnostic_args(&args.diagnostics);
    let input_path = package::absolutize_path(Path::new(&args.input));
    let (config, locale_pack) = match package::config_with_locale(
        Target::MirMetal,
        &input_path,
        args.source.locale.as_deref(),
        args.diagnostics.diagnostics_locale.as_deref(),
    ) {
        Ok(pair) => pair,
        Err(diag) => package::fail_with_diagnostic(&package::attach_path_diagnostic_context(diag)),
    };
    let kernel = package::KernelPolicy {
        device_mode: args.kernel.device_mode.to_compiler(),
        safe: args.kernel.safe,
        deterministic: args.kernel.deterministic,
        providers: args.kernel.providers.map(Providers::choice),
    };
    let config = kernel.apply(
        config.with_diagnostic_policy(args.diagnostics.diagnostic_policy()),
        Some(&input_path),
    );
    let code = match metal_text::compile_package_metal_text(&config, &input_path) {
        Ok(code) => code,
        Err(diagnostics) => {
            package::report_diagnostics_and_exit_mode(
                &diagnostics,
                locale_pack.as_ref(),
                "metal package build failed",
                args.diagnostics.diagnostic_mode(),
            );
        }
    };
    let out_dir = args
        .out_dir
        .clone()
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    if let Err(err) = std::fs::create_dir_all(&out_dir) {
        eprintln!(
            "error: failed to create output directory `{}`: {err}",
            out_dir.display()
        );
        exit_status::exit_cant_create();
    }
    let stem = input_path
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("main");
    let out_file = out_dir.join(format!("{stem}.metal"));
    crate::postprocess::write_text_artifact(&out_file, &code);
}

/// Check a package with `--device` advice and/or `--target metal`.
pub fn cmd_check_device(args: CheckArgs) {
    validate_diagnostic_args(&args.diagnostics);
    let diagnostic_policy = args.diagnostics.diagnostic_policy();
    let diagnostic_mode = if args.diagnostics.no_diagnostics {
        DiagnosticMode::Normal
    } else {
        DiagnosticMode::Diagnostics
    };
    let kernel = package::KernelPolicy {
        device_mode: args.kernel.device_mode.to_compiler(),
        safe: args.kernel.safe,
        deterministic: args.kernel.deterministic,
        providers: args.kernel.providers.map(Providers::choice),
    };
    let check_target = args.target.map(FaberCliTarget::to_radix);
    let command = CheckCommand {
        device_mode: kernel.device_mode,
        input: args.input,
        package: args.routing.package,
        permissive: args.permissive,
        diagnostic_policy,
        diagnostic_mode,
        diagnostics_locale_pack: None,
        locale: args.source.locale,
        diagnostics_locale: args.diagnostics.diagnostics_locale,
        edition: args
            .edition
            .as_deref()
            .and_then(radix::module::Edition::parse),
    };
    let refusal_step: Option<package::CheckTargetRefusalStep> =
        if check_target == Some(Target::MirMetal) {
            Some(check_metal_text_refusal)
        } else {
            None
        };
    let advice_request = args.device.map(|device| package::DeviceAdviceRequest {
        json: args.json,
        device,
        partitions: args.partitions,
    });
    let advice_target = advice_request.map(device_advice::advice_target);
    let advice_hook_closure =
        |config: &radix::module::Config,
         input_path: &Path,
         mode: DiagnosticMode,
         locale_pack: Option<&radix::module::locale::LocalePack>| {
            if let Some((device, partitions)) = advice_target {
                device_advice::print_device_advice(
                    config,
                    input_path,
                    device,
                    partitions,
                    args.json,
                    mode,
                    locale_pack,
                );
            }
        };
    let advice_hook: Option<package::DeviceAdviceHook<'_>> = advice_target
        .is_some()
        .then_some(&advice_hook_closure as package::DeviceAdviceHook<'_>);
    package::cmd_check_package_with_advice_hook(
        &command,
        args.complexity_budget,
        args.kernel_complexity_budget,
        args.lower,
        args.json,
        check_target,
        refusal_step,
        kernel,
        args.routing.no_package,
        advice_hook,
    );
}

fn check_metal_text_refusal(
    target: Target,
    command: &CheckCommand,
    input_path: &Path,
    locale_pack: Option<&radix::module::locale::LocalePack>,
    kernel: package::KernelPolicy,
) {
    let (config, _) = match package::config_with_locale(
        target,
        input_path,
        command.locale.as_deref(),
        command.diagnostics_locale.as_deref(),
    ) {
        Ok(pair) => pair,
        Err(diag) => package::fail_with_diagnostic(&package::attach_path_diagnostic_context(diag)),
    };
    let config = kernel.apply(config, Some(input_path));
    if let Err(diagnostics) = metal_text::compile_package_metal_text(&config, input_path) {
        package::report_diagnostics_and_exit_mode(
            &diagnostics,
            locale_pack,
            "metal package check failed",
            command.diagnostic_mode,
        );
    }
}

/// Run a kernel-bearing script path handed off from `faber shell` / `fsh`.
pub fn cmd_shell_file(path: &Path, script_args: &[String], device: Option<package::DeviceChoice>) {
    let run_args = RunArgs {
        path: path.to_path_buf(),
        args: script_args.to_vec(),
        target: None,
        source: Default::default(),
        diagnostics: Default::default(),
        kernel: Default::default(),
        routing: Default::default(),
        library: Default::default(),
        shuffle_seed: None,
        debug: false,
        no_ir_cache: false,
        stats: false,
        stats_file: None,
        device,
        threads: None,
        partitions: None,
        stream_chunk_bytes: None,
        cluster: None,
        cluster_device: None,
        cluster_mesh: None,
        local_partitions: None,
        token_file: None,
        join_timeout_ms: None,
        partition_budget_bytes: None,
        worker_port: None,
        advertise_addr: None,
    };
    run_cmd::cmd_run(&run_args);
}

/// Legacy raw-arg shell file runner helper.
pub fn cmd_shell_raw(raw: &[OsString]) {
    let Some(first) = raw.first() else {
        eprintln!("error: `faber shell` requires a script path for device execution");
        exit_status::exit_usage();
    };
    let script_args: Vec<String> = raw
        .iter()
        .skip(1)
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
    cmd_shell_file(Path::new(first), &script_args, None);
}
