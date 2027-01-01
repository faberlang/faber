//! Pass-bearing `faber emit` orchestration for single-unit HIR pipelines.
//!
//! Invoked when `EmitArgs.passes` is non-empty, leaving zero-pass `faber emit`
//! dispatch untouched. Enforces early route/flag validation and full preflight
//! planning (`pass_plan::plan_hir_pass_chain`) before any frontend analysis or
//! `transform` subprocess runs, prepares the single unit (including stdin `-`)
//! at most once, executes the ordered pass pipeline over checked `HirArtifact`
//! values, and delivers the final artifact once to either built-in `--target hir`
//! or a single-HIR external/linked emitter without reading or writing transformed
//! IR/output caches.

use std::io::Write as _;
use std::path::Path;

use faber_cli::emitter_protocol::{Failure, canonical_external_target, valid_name};
use faber_cli::exit_status;

use super::pass_plan::{PassPlan, PlannedTerminalTarget, plan_hir_pass_chain};
use super::phase_counts;

#[cfg(feature = "hir-fhir")]
use std::io::Read as _;
#[cfg(feature = "hir-fhir")]
use std::process::{Command, Stdio};

#[cfg(feature = "hir-fhir")]
use faber_cli::emitter_protocol::{
    Capabilities, NegotiatedTier, PassProviderIdentity, RequiredFeature, WireFamily,
    faber_emitter_api, in_process_emitter, plugin_exit_failure_status, render_plugin_stderr,
    unsupported_emission,
};

#[cfg(feature = "hir-fhir")]
use super::pass_pipeline;
#[cfg(feature = "hir-fhir")]
use super::pass_process::TransformLimits;

fn exit_with(status: i32) -> ! {
    std::process::exit(phase_counts::finish_if_active(status))
}

fn refuse_usage(message: &str) -> ! {
    eprintln!("error: {message}");
    exit_with(exit_status::USAGE)
}

/// Dispatch a pass-bearing `faber emit` invocation (`!args.passes.is_empty()`).
pub fn dispatch_pass_emit(args: &crate::cli::EmitArgs) -> ! {
    let target_label = if args.target.eq_ignore_ascii_case("hir") {
        "hir"
    } else {
        canonical_external_target(&args.target)
    };
    phase_counts::begin_from_env("emit", target_label);

    validate_pass_emit_args(args);

    let plan = match plan_hir_pass_chain(&args.passes, &args.target, false) {
        Ok(plan) => plan,
        Err(err) => {
            let failure = err.to_failure();
            failure.report();
            exit_with(failure.status);
        }
    };

    if matches!(
        plan.terminal(),
        Some(PlannedTerminalTarget::ExternalEmitter { .. })
    ) {
        phase_counts::record_plugin_capability_probe();
    }
    phase_counts::set_package_mode(false);

    match run_planned_pass_emit(args, &plan) {
        Ok(()) => {
            if let Err(error) = std::io::stdout().flush()
                && error.kind() != std::io::ErrorKind::BrokenPipe
            {
                eprintln!("error: cannot write emit output: {error}");
                exit_with(exit_status::CANT_CREATE);
            }
            exit_with(0);
        }
        Err(failure) => {
            failure.report();
            exit_with(failure.status);
        }
    }
}

fn validate_pass_emit_args(args: &crate::cli::EmitArgs) {
    if args.input.len() != 1 {
        refuse_usage("HIR `--pass` requires a single source file or `-`");
    }
    let input = &args.input[0];
    let is_package_input = args.routing.package
        || (input != "-"
            && (Path::new(input).is_dir()
                || Path::new(input)
                    .file_name()
                    .is_some_and(|name| name == "faber.toml")));
    if is_package_input {
        refuse_usage(
            "HIR `--pass` does not support package inputs yet; pass a single `.fab` file or `-`",
        );
    }

    if args.with_tests {
        refuse_usage("`--with-tests` is not supported with HIR `--pass`");
    }
    if args.cache {
        refuse_usage("`--cache` is not supported with HIR `--pass`");
    }
    if args.hir_format.is_some() {
        refuse_usage("`--hir-format` is not supported with HIR `--pass`");
    }
    if args.internal_standalone_air
        || args.internal_mir_arena
        || args.internal_hir_host_float_widen
        || args.internal_hir_canonical
        || args.internal_lir_canonical
    {
        refuse_usage("internal lowering options are not supported with HIR `--pass`");
    }
    if args.reflection {
        refuse_usage("`--reflection` is not supported with HIR `--pass`");
    }
    if args.experimental_bfab {
        refuse_usage("`--experimental-bfab` is not supported with HIR `--pass`");
    }
    if args.asm {
        refuse_usage("`--asm` is not supported with HIR `--pass`");
    }
    if args.kir_target.is_some() {
        refuse_usage("`--kir-target` is not supported with HIR `--pass`");
    }
    if let Err(refusal) = faber_cli::emitter_protocol::resolve_output_destination(
        args.output.is_some(),
        args.out_dir.is_some(),
    ) {
        let failure = refusal.into_failure();
        failure.report();
        exit_with(failure.status);
    }
    if args.out_dir.is_some() {
        refuse_usage("`--out-dir` is not supported with HIR `--pass`");
    }
    if args.format || args.linter {
        refuse_usage("`--format` and `--linter` are not supported with HIR `--pass`");
    }

    for pass_name in &args.passes {
        if !valid_name(pass_name) {
            refuse_usage(&format!("invalid pass name `{pass_name}`"));
        }
    }

    if args.target.eq_ignore_ascii_case("hir") {
        if args.emit_library {
            refuse_usage("`--library` is not supported for `--target hir`");
        }
        if args.threads.is_some() {
            refuse_usage("`--threads` is not supported for `--target hir`");
        }
        validate_diagnostic_selectors("--allow", &args.diagnostics.allow);
        validate_diagnostic_selectors("--warn", &args.diagnostics.warn);
        validate_diagnostic_selectors("--deny", &args.diagnostics.deny);
    } else if !super::emitter_plugin::is_builtin_target(&args.target) {
        super::emitter_plugin::validate::validate_emit_args(&args.target, args);
    }
}

fn validate_diagnostic_selectors(flag: &str, selectors: &[String]) {
    for selector in selectors {
        if !radix::module::is_known_diagnostic_selector(selector) {
            refuse_usage(&format!(
                "unknown diagnostic code or group '{selector}' passed to {flag}"
            ));
        }
    }
}

#[cfg(feature = "hir-fhir")]
fn run_planned_pass_emit(args: &crate::cli::EmitArgs, plan: &PassPlan) -> Result<(), Failure> {
    let Some(terminal) = plan.terminal() else {
        return Err(Failure::new(
            exit_status::SOFTWARE,
            "pass plan has no terminal target",
        ));
    };

    let host_float_widen = match terminal {
        PlannedTerminalTarget::BuiltinHir => false,
        PlannedTerminalTarget::ExternalEmitter {
            capabilities,
            negotiated_hir,
            ..
        } => {
            if args.emit_library && !capabilities.supports_emit_library {
                return Err(Failure::new(
                    exit_status::USAGE,
                    "`--library` is not supported for this target",
                ));
            }
            negotiated_hir.family != WireFamily::Canonical && capabilities.host_float_widen
        }
    };

    let input = args.input.first().map_or("-", String::as_str);
    let stdin_bytes = if input == "-" {
        let mut bytes = Vec::new();
        std::io::stdin().read_to_end(&mut bytes).map_err(|error| {
            Failure::new(exit_status::NO_INPUT, format!("cannot read stdin: {error}"))
        })?;
        Some(bytes)
    } else {
        None
    };

    let prepared =
        super::emit_hir::prepare_pass_input_hir(args, stdin_bytes.as_deref(), host_float_widen)?;

    if let PlannedTerminalTarget::ExternalEmitter {
        canonical_target,
        capabilities,
        negotiated_hir,
        ..
    } = terminal
    {
        check_terminal_hir_admission(
            &prepared.artifact,
            canonical_target,
            capabilities,
            *negotiated_hir,
        )?;
    }

    let pipeline_output = pass_pipeline::execute_unit_pass_pipeline(
        plan,
        &prepared.artifact,
        TransformLimits::default(),
    )
    .map_err(|err| err.to_failure())?;

    match terminal {
        PlannedTerminalTarget::BuiltinHir => deliver_builtin_hir(
            &pipeline_output.artifact,
            prepared.edition.as_deref(),
            args.output.as_deref(),
        ),
        PlannedTerminalTarget::ExternalEmitter {
            canonical_target,
            identity,
            capabilities,
            negotiated_hir,
        } => {
            check_terminal_hir_admission(
                &pipeline_output.artifact,
                canonical_target,
                capabilities,
                *negotiated_hir,
            )?;
            deliver_external_hir(
                canonical_target,
                identity,
                capabilities,
                *negotiated_hir,
                &pipeline_output.artifact,
                args.emit_library,
                args.output.as_deref(),
            )
        }
    }
}

#[cfg(not(feature = "hir-fhir"))]
fn run_planned_pass_emit(_args: &crate::cli::EmitArgs, _plan: &PassPlan) -> Result<(), Failure> {
    faber_cli::package::target_gate::exit_target_not_in_this_build(
        radix::module::codegen::Target::HirFhir,
    );
}

#[cfg(feature = "hir-fhir")]
fn check_terminal_hir_admission(
    artifact: &radix_hir_fhir::HirArtifact,
    canonical_target: &str,
    capabilities: &Capabilities,
    negotiated_hir: NegotiatedTier,
) -> Result<(), Failure> {
    if negotiated_hir.family == WireFamily::Canonical {
        let reqs = radix_hir_fhir::compute_required_feature_tags(artifact)
            .into_iter()
            .map(RequiredFeature::new)
            .collect::<Vec<_>>();
        capabilities
            .check_tier_features(negotiated_hir, &reqs)
            .map_err(|diag| Failure::coded(&diag))?;
    } else if !capabilities.supports_rational {
        super::emitter_plugin::reject_hir_artifact_rational(artifact, canonical_target)?;
    }
    Ok(())
}

#[cfg(feature = "hir-fhir")]
fn encode_framed_hir_document(
    artifact: &radix_hir_fhir::HirArtifact,
    edition: Option<&str>,
    canonical: bool,
) -> Result<String, Failure> {
    let mut payload = if canonical {
        radix_hir_fhir::encode_canonical_sexp(artifact)
    } else {
        radix_hir_fhir::encode_sexp(artifact)
    }
    .map_err(|error| {
        Failure::new(
            exit_status::SOFTWARE,
            format!("failed to encode transformed HIR document: {error}"),
        )
    })?;
    if !payload.ends_with('\n') {
        payload.push('\n');
    }
    let digest = radix::module::driver::portable_hir_payload_digest(&payload);
    let mut out = String::with_capacity(payload.len() + 128);
    out.push_str("+++ toml\nlocale = \"en\"\n");
    if let Some(edition) = edition {
        let trimmed = edition.trim();
        if !trimmed.is_empty() {
            out.push_str("edition = ");
            out.push_str(&toml::Value::String(trimmed.to_owned()).to_string());
            out.push('\n');
        }
    }
    out.push_str("\n+++ sexp hir sha256:");
    out.push_str(&digest);
    out.push('\n');
    out.push_str(&payload);
    Ok(out)
}

#[cfg(feature = "hir-fhir")]
fn deliver_builtin_hir(
    artifact: &radix_hir_fhir::HirArtifact,
    edition: Option<&str>,
    output: Option<&Path>,
) -> Result<(), Failure> {
    let doc = encode_framed_hir_document(artifact, edition, false)?;
    write_output_destination(output, doc.as_bytes())
}

#[cfg(feature = "hir-fhir")]
fn deliver_external_hir(
    canonical_target: &str,
    identity: &PassProviderIdentity,
    capabilities: &Capabilities,
    negotiated_hir: NegotiatedTier,
    artifact: &radix_hir_fhir::HirArtifact,
    emit_library: bool,
    output: Option<&Path>,
) -> Result<(), Failure> {
    let library = emit_library && capabilities.supports_emit_library;
    let canonical_wire = negotiated_hir.family == WireFamily::Canonical;

    let (exit_success, exit_code, status_display, stdout, stderr, write_result) =
        if let Some(emitter) = in_process_emitter(&identity.path) {
            phase_counts::record_plugin_launch();
            let document;
            let emitter_input = if emitter.supports_sealed_ir() {
                faber_emitter_api::EmitterInput::SealedIr(artifact)
            } else {
                document = encode_framed_hir_document(artifact, None, canonical_wire)?;
                faber_emitter_api::EmitterInput::Document(&document)
            };
            let request = faber_emitter_api::EmitterRequest {
                verb: faber_emitter_api::EmitterVerb::Emit,
                input: emitter_input,
                options: faber_emitter_api::EmitterOptions {
                    library,
                    output_format: faber_emitter_api::OutputFormat::Default,
                    ..faber_emitter_api::EmitterOptions::default()
                },
            };
            match emitter.execute(request) {
                Ok(payload) => (
                    true,
                    Some(0),
                    "exit status: 0".to_owned(),
                    payload.bytes,
                    Vec::new(),
                    Ok(()),
                ),
                Err(err) => {
                    let status = i32::from(err.status());
                    (
                        false,
                        Some(status),
                        format!("exit status: {status}"),
                        Vec::new(),
                        err.to_stderr_bytes(),
                        Ok(()),
                    )
                }
            }
        } else {
            let document = encode_framed_hir_document(artifact, None, canonical_wire)?;
            let mut plugin_args = vec!["emit".to_owned()];
            if library {
                plugin_args.push("--library".to_owned());
            }
            let mut command = Command::new(&identity.path);
            command
                .env_remove(phase_counts::ENV_VAR)
                .args(&plugin_args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            phase_counts::record_plugin_launch();
            let mut child = command.spawn().map_err(|error| {
                Failure::new(
                    exit_status::UNAVAILABLE,
                    format!("cannot run `{} emit`: {error}", identity.path.display()),
                )
            })?;
            let plugin_stdout = child.stdout.take();
            let plugin_stderr = child.stderr.take();
            let stdout_thread = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
                let mut buffer = Vec::new();
                if let Some(mut pipe) = plugin_stdout {
                    pipe.read_to_end(&mut buffer)?;
                }
                Ok(buffer)
            });
            let stderr_thread = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
                let mut buffer = Vec::new();
                if let Some(mut pipe) = plugin_stderr {
                    pipe.read_to_end(&mut buffer)?;
                }
                Ok(buffer)
            });
            let write_result = match child.stdin.take() {
                Some(mut pipe) => pipe.write_all(document.as_bytes()),
                None => Err(std::io::Error::other("plugin stdin unavailable")),
            };
            let result = child.wait().map_err(|error| {
                Failure::new(
                    exit_status::UNAVAILABLE,
                    format!(
                        "cannot wait for `{}` emit: {error}",
                        identity.path.display()
                    ),
                )
            })?;
            let stdout = stdout_thread
                .join()
                .map_err(|_| Failure::new(exit_status::SOFTWARE, "plugin stdout reader panicked"))?
                .map_err(|error| {
                    Failure::new(
                        exit_status::SOFTWARE,
                        format!("cannot read plugin stdout: {error}"),
                    )
                })?;
            let stderr = stderr_thread
                .join()
                .map_err(|_| Failure::new(exit_status::SOFTWARE, "plugin stderr reader panicked"))?
                .map_err(|error| {
                    Failure::new(
                        exit_status::SOFTWARE,
                        format!("cannot read plugin stderr: {error}"),
                    )
                })?;
            (
                result.success(),
                result.code(),
                result.to_string(),
                stdout,
                stderr,
                write_result,
            )
        };

    if let Some(diagnostic) = unsupported_emission(canonical_target, exit_code, &stdout, &stderr) {
        return Err(Failure::unsupported(&diagnostic));
    }
    let refused = render_plugin_stderr(&stderr).map_err(|error| {
        Failure::new(
            exit_status::SOFTWARE,
            format!("cannot write plugin diagnostics: {error}"),
        )
    })?;
    if !exit_success || refused {
        return Err(Failure::new(
            plugin_exit_failure_status(exit_code),
            format!(
                "`{} emit` failed with {status_display}{}",
                identity.path.display(),
                if refused { " (plugin refusal)" } else { "" }
            ),
        ));
    }
    write_result.map_err(|error| {
        Failure::new(
            exit_status::SOFTWARE,
            format!("cannot write the plugin document: {error}"),
        )
    })?;

    write_output_destination(output, &stdout)
}

#[cfg(feature = "hir-fhir")]
fn write_output_destination(output: Option<&Path>, bytes: &[u8]) -> Result<(), Failure> {
    if let Some(path) = output {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|error| {
                Failure::new(
                    exit_status::CANT_CREATE,
                    format!("cannot create `{}`: {error}", parent.display()),
                )
            })?;
        }
        std::fs::write(path, bytes).map_err(|error| {
            Failure::new(
                exit_status::CANT_CREATE,
                format!("cannot write `{}`: {error}", path.display()),
            )
        })?;
        phase_counts::record_persisted_write();
    } else if let Err(error) = std::io::stdout().lock().write_all(bytes)
        && error.kind() != std::io::ErrorKind::BrokenPipe
    {
        return Err(Failure::new(
            exit_status::CANT_CREATE,
            format!("cannot write output: {error}"),
        ));
    }
    Ok(())
}
