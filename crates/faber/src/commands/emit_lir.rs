//! Schema-1 LIR document emission and stamped `--cache` refresh.
//!
//! One `lir` feature gate covers the route. The document target profile is
//! fixed inside the service; this command takes no host or target flag.

use faber_cli::exit_status;
use faber_cli::package::KernelPolicy;
use radix::module::driver::DiagnosticPolicy;

#[cfg(feature = "lir")]
mod imp {
    use std::path::Path;

    use faber_cli::package;

    use super::*;

    /// Handle `faber emit --target lir [--cache] <file.fab>`.
    pub(crate) fn cmd_emit_portable_lir(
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
                "error: `emit --target lir` accepts one source file or stdin and no package-routing, diagnostics-locale, KIR profile, postprocessing, reflection or threads options"
            );
            exit_status::exit_usage();
        }
        if args.cache {
            if args.output.is_some() {
                eprintln!(
                    "error: `emit --target lir --cache` rewrites the input file in place and cannot be combined with `-o` / `--output`"
                );
                exit_status::exit_usage();
            }
            if args.input[0] == "-" {
                eprintln!(
                    "error: `emit --target lir --cache` requires an authored file path, not stdin"
                );
                exit_status::exit_usage();
            }
            let path = Path::new(&args.input[0]);
            if path.is_dir() || path.file_name().is_some_and(|name| name == "faber.toml") {
                eprintln!(
                    "error: `emit --target lir --cache` requires a single `.fab` source file, not a directory or manifest"
                );
                exit_status::exit_usage();
            }
            cmd_refresh_portable_lir_cache(args, path, diagnostic_policy, kernel);
            return;
        }
        cmd_emit_portable_lir_document(args, diagnostic_policy, kernel);
    }

    fn build_lir_config(
        args: &crate::cli::EmitArgs,
        path: Option<&Path>,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
    ) -> radix::module::driver::Config {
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
        kernel.apply(config, path)
    }

    fn cmd_emit_portable_lir_document(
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
        let config = build_lir_config(args, path, diagnostic_policy, kernel);
        let emitted = if let Some(file_path) = path
            && !has_stamped_lir_cache(&source)
        {
            emit_linked_lir_document(file_path, config)
        } else {
            radix::services::emit_portable_lir_document(&name, &source, config).map(|o| o.text)
        };
        match emitted {
            Ok(text) => {
                // Soft diagnostics are retained on the single-unit path and not printed,
                // matching `emit --target air`.
                if let Some(path) = &args.output {
                    faber_cli::postprocess::write_text_artifact(path, &text);
                } else {
                    use std::io::Write;
                    if let Err(error) = std::io::stdout().lock().write_all(text.as_bytes())
                        && error.kind() != std::io::ErrorKind::BrokenPipe
                    {
                        eprintln!("error: failed to write LIR document: {error}");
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

    fn has_stamped_lir_cache(source: &str) -> bool {
        radix::module::driver::split_frontmatter(source)
            .ok()
            .and_then(|split| split.lir_section().and_then(|sec| sec.digest))
            .is_some()
    }

    fn emit_linked_lir_document(
        path: &Path,
        config: radix::module::driver::Config,
    ) -> Result<String, Vec<String>> {
        let abs_path = package::absolutize_path(path);
        match package::with_interpreted_lowered_package_mir(&config, &abs_path, |lowered| {
            radix::services::lower_validated_mir_to_lir_document(&lowered.validated)
        }) {
            Ok(result) => result,
            Err(diagnostics) => Err(diagnostics
                .iter()
                .map(radix::module::diagnostics::render_plain)
                .collect()),
        }
    }

    #[derive(Debug)]
    pub(super) struct CacheRefreshError {
        pub(super) status: i32,
        pub(super) messages: Vec<String>,
    }

    pub(super) fn refresh_portable_lir_cache_file(
        path: &Path,
        max_bytes: u64,
        build_config: impl FnOnce() -> radix::module::driver::Config,
    ) -> Result<(), CacheRefreshError> {
        let source = super::super::source::read_source_file_with_limit(path, max_bytes).map_err(
            |error| CacheRefreshError {
                status: error.status,
                messages: vec![format!("error: {}", error.message)],
            },
        )?;
        let config = build_config();
        let output = radix::services::refresh_portable_lir_cache(&config, path, &source).map_err(
            |messages| CacheRefreshError {
                status: exit_status::DATA_ERROR,
                messages,
            },
        )?;
        let refreshed_bytes = u64::try_from(output.text.len()).unwrap_or(u64::MAX);
        if refreshed_bytes > max_bytes {
            return Err(CacheRefreshError {
                status: exit_status::DATA_ERROR,
                messages: vec![format!(
                    "error: refreshing LIR cache for `{}` would produce {refreshed_bytes} bytes, exceeding the {max_bytes}-byte limit; file left unchanged",
                    path.display()
                )],
            });
        }
        if output.text != source
            && let Err(error) = std::fs::write(path, output.text.as_bytes())
        {
            return Err(CacheRefreshError {
                status: exit_status::CANT_CREATE,
                messages: vec![format!(
                    "error: failed to write '{}': {error}",
                    path.display()
                )],
            });
        }
        Ok(())
    }

    fn cmd_refresh_portable_lir_cache(
        args: &crate::cli::EmitArgs,
        path: &Path,
        diagnostic_policy: &DiagnosticPolicy,
        kernel: KernelPolicy,
    ) {
        super::super::configure_embedded_library_fallback_if_needed(true);
        if let Err(error) = refresh_portable_lir_cache_file(
            path,
            radix::program::source_files::MAX_PACKAGE_SOURCE_BYTES,
            || build_lir_config(args, Some(path), diagnostic_policy, kernel),
        ) {
            for message in error.messages {
                eprintln!("{message}");
            }
            std::process::exit(error.status);
        }
    }
}

#[cfg(not(feature = "lir"))]
mod imp {
    use super::*;

    pub(crate) fn cmd_emit_portable_lir(
        _args: &crate::cli::EmitArgs,
        _diagnostic_policy: &DiagnosticPolicy,
        _kernel: KernelPolicy,
    ) {
        eprintln!("error: `emit --target lir` requires the `lir` feature");
        exit_status::exit_unavailable();
    }
}

pub(super) use imp::cmd_emit_portable_lir;

#[cfg(all(test, feature = "lir"))]
#[path = "emit_lir_test.rs"]
mod tests;
