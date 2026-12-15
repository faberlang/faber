//! Schema-1 AIR document emission, `--cache` refresh, and `debug air` inspection.
//!
//! One `device` feature gate pair covers the whole AIR CLI surface so open-core
//! boundary accounting stays flat with the prior `debug air` gates.

use std::path::Path;

use faber_cli::exit_status;
use faber_cli::package::{self, KernelPolicy};
use radix::module::driver::DiagnosticPolicy;

#[cfg(feature = "device")]
mod imp {
    use super::*;

    /// Handle `faber emit --target air [--cache] <file.fab>`.
    pub(crate) fn cmd_emit_portable_air(
        args: &crate::cli::EmitArgs,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
    ) {
        if args.kir_target.is_some()
            || args.format
            || args.linter
            || args.reflection
            || args.threads.is_some()
            || args.routing.package
            || args.routing.no_package
            || args.diagnostics.diagnostics_locale.is_some()
            || args.input.len() != 1
        {
            eprintln!(
                "error: `emit --target air` accepts one source file or stdin and no package-routing, diagnostics-locale, KIR profile, postprocessing, reflection or threads options"
            );
            exit_status::exit_usage();
        }
        if args.cache {
            if args.output.is_some() {
                eprintln!(
                    "error: `emit --target air --cache` rewrites the input file in place and cannot be combined with `-o` / `--output`"
                );
                exit_status::exit_usage();
            }
            if args.input[0] == "-" {
                eprintln!(
                    "error: `emit --target air --cache` requires an authored file path, not stdin"
                );
                exit_status::exit_usage();
            }
            let path = Path::new(&args.input[0]);
            if path.is_dir() || path.file_name().is_some_and(|name| name == "faber.toml") {
                eprintln!(
                    "error: `emit --target air --cache` requires a single `.fab` source file, not a directory or manifest"
                );
                exit_status::exit_usage();
            }
            cmd_refresh_portable_air_cache(args, path, diagnostic_policy, kernel);
            return;
        }
        cmd_emit_portable_air_document(args, diagnostic_policy, kernel);
    }

    fn cmd_emit_portable_air_document(
        args: &crate::cli::EmitArgs,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
    ) {
        super::super::configure_embedded_library_fallback_if_needed(true);
        let (name, source) = super::super::read_source(&args.input);
        let path = args
            .input
            .first()
            .filter(|s| s.as_str() != "-")
            .map(Path::new);
        let effective_policy = match path {
            Some(path) => package::resolve_diagnostic_policy(diagnostic_policy, path)
                .unwrap_or_else(|diagnostic| {
                    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                    exit_status::exit_for_diagnostic(&diagnostic);
                }),
            None => diagnostic_policy.clone(),
        };
        let mut config = package::product_locale_base()
            .with_target(radix::module::codegen::Target::MirStepper)
            .with_diagnostic_policy(effective_policy);
        if let Some(home) = args.library.library_home.as_deref() {
            config = config.with_library_home(package::absolutize_path(home));
        }
        if let Some(locale) = args.source.locale.as_deref() {
            match package::locale_pack_for_emit_with_diagnostic(&args.input, Some(locale)) {
                Ok(Some(pack)) => config = config.with_resolved_locale_pack(pack),
                Ok(None) => {}
                Err(diagnostic) => {
                    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                    exit_status::exit_for_diagnostic(&diagnostic);
                }
            }
        }
        let config = kernel.apply(config, path);
        let emit = if args.internal_standalone_air && args.emit_library {
            radix::services::emit_standalone_air_library_document
        } else if args.internal_standalone_air {
            radix::services::emit_standalone_air_document
        } else {
            radix::services::emit_portable_air_document
        };
        match emit(&name, &source, config) {
            Ok(output) => {
                if let Some(path) = &args.output {
                    faber_cli::postprocess::write_text_artifact(path, &output.text);
                } else {
                    use std::io::Write;
                    if let Err(error) = std::io::stdout().lock().write_all(output.text.as_bytes())
                        && error.kind() != std::io::ErrorKind::BrokenPipe
                    {
                        eprintln!("error: failed to write AIR document: {error}");
                        exit_status::exit_cant_create();
                    }
                }
            }
            Err(messages) => {
                for message in messages {
                    eprintln!("{message}");
                }
                exit_status::exit_data_error();
            }
        }
    }

    fn cmd_refresh_portable_air_cache(
        args: &crate::cli::EmitArgs,
        path: &Path,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
    ) {
        super::super::configure_embedded_library_fallback_if_needed(true);
        let source = std::fs::read_to_string(path).unwrap_or_else(|error| {
            eprintln!("error: failed to read '{}': {error}", path.display());
            exit_status::exit_no_input();
        });
        let effective_policy = package::resolve_diagnostic_policy(diagnostic_policy, path)
            .unwrap_or_else(|diagnostic| {
                eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                exit_status::exit_for_diagnostic(&diagnostic);
            });
        let mut config = package::product_locale_base()
            .with_target(radix::module::codegen::Target::MirStepper)
            .with_diagnostic_policy(effective_policy);
        if let Some(home) = args.library.library_home.as_deref() {
            config = config.with_library_home(package::absolutize_path(home));
        }
        if let Some(locale) = args.source.locale.as_deref() {
            match package::locale_pack_for_emit_with_diagnostic(&args.input, Some(locale)) {
                Ok(Some(pack)) => config = config.with_resolved_locale_pack(pack),
                Ok(None) => {}
                Err(diagnostic) => {
                    eprintln!("{}", radix::module::diagnostics::render_plain(&diagnostic));
                    exit_status::exit_for_diagnostic(&diagnostic);
                }
            }
        }
        let config = kernel.apply(config, Some(path));
        match radix::services::refresh_portable_air_cache(&config, path, &source) {
            Ok(output) => {
                if let Err(error) = std::fs::write(path, output.text.as_bytes()) {
                    eprintln!("error: failed to write '{}': {error}", path.display());
                    exit_status::exit_cant_create();
                }
            }
            Err(messages) => {
                for message in messages {
                    eprintln!("{message}");
                }
                exit_status::exit_data_error();
            }
        }
    }

    /// Analyze source and print lowered AIR primal graphs and synthesized backward companions
    /// without bridging to MIR or executing user code.
    pub(crate) fn cmd_inspect_air(input: &[String], library_home: Option<&Path>) {
        super::super::configure_embedded_library_fallback_if_needed(true);
        let (name, source) = super::super::read_source(input);
        let config = super::super::single_file_locale_config(input);
        let config = match library_home {
            Some(home) => config.with_library_home(package::absolutize_path(home)),
            None => config,
        };
        match radix::services::air_output_for_source_with_config(&name, &source, config) {
            Ok(output) => print!("{output}"),
            Err(messages) => {
                for message in messages {
                    eprintln!("{message}");
                }
                exit_status::exit_data_error();
            }
        }
    }
}

#[cfg(not(feature = "device"))]
mod imp {
    use super::*;

    pub(crate) fn cmd_emit_portable_air(
        _args: &crate::cli::EmitArgs,
        _diagnostic_policy: &DiagnosticPolicy,
        _kernel: KernelPolicy,
    ) {
        eprintln!("error: `emit --target air` requires the `device` feature");
        exit_status::exit_unavailable();
    }

    pub(crate) fn cmd_inspect_air(_input: &[String], _library_home: Option<&Path>) {
        eprintln!("error: `debug air` requires the `device` feature");
        exit_status::exit_unavailable();
    }
}

pub(super) use imp::{cmd_emit_portable_air, cmd_inspect_air};
