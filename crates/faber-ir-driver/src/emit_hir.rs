//! Product-side portable HIR document emission, explicit cache refresh,
//! read-only verification, and source-mode debug payload handlers.
//!
//! All four entry points construct the same locale/edition/policy config and
//! delegate source selection, freshness stamping, canonical serialization, and
//! byte-for-byte verification to `radix::services` rather than implementing
//! CLI-local hashing or cache selection.

use std::path::Path;

use faber_cli::exit_status;
use faber_cli::package::{self, KernelPolicy};
use radix::diagnostics::Edition;
use radix::module::codegen::Target;
use radix::module::driver::DiagnosticPolicy;

/// Wire format requested for an executable standalone HIR emit.
#[cfg(feature = "hir-fhir")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EmitHirWireFormat {
    /// Default legacy portable HIR (schema 169).
    Legacy,
    /// Canonical HIR `format 1`.
    CanonicalV1,
    /// Opt-in Format 2 HIR spike writer.
    Format2,
}

/// Shared configuration inputs for portable HIR emit, refresh, and verification.
#[cfg(feature = "hir-fhir")]
struct PortableHirConfigRequest<'a> {
    input: &'a [String],
    file_path: Option<&'a Path>,
    locale: Option<&'a str>,
    diagnostics_locale: Option<&'a str>,
    diagnostic_policy: &'a DiagnosticPolicy,
    edition: Option<Edition>,
    kernel: KernelPolicy,
    no_package: bool,
    library_home: Option<&'a Path>,
}

/// Build the shared compiler configuration and optional diagnostic locale pack
/// for portable HIR operations.
#[cfg(feature = "hir-fhir")]
fn build_portable_hir_config(
    request: &PortableHirConfigRequest<'_>,
) -> (
    radix::module::Config,
    Option<radix::module::locale::LocalePack>,
) {
    match try_build_portable_hir_config(request) {
        Ok(pair) => pair,
        Err(failure) => {
            failure.report();
            exit_status::exit_with(failure.status);
        }
    }
}

#[cfg(feature = "hir-fhir")]
fn try_build_portable_hir_config(
    request: &PortableHirConfigRequest<'_>,
) -> Result<
    (
        radix::module::Config,
        Option<radix::module::locale::LocalePack>,
    ),
    super::emitter_plugin::Failure,
> {
    let locale_input: &[String] = if request.no_package || request.file_path.is_none() {
        &[]
    } else {
        request.input
    };
    let code_pack = package::locale_pack_for_emit_with_diagnostic(locale_input, request.locale)
        .map_err(|diagnostic| {
            let message = if diagnostic.issue() == Some("package_path_missing") {
                radix::module::diagnostics::render_plain(&diagnostic)
            } else {
                diagnostic.message.clone()
            };
            super::emitter_plugin::Failure {
                message,
                status: exit_status::status_for_diagnostic(&diagnostic),
                rendered: diagnostic.issue() == Some("package_path_missing"),
            }
        })?;
    let diagnostic_pack = match request.diagnostics_locale {
        Some(locale) => package::locale_pack_for_emit_with_diagnostic(locale_input, Some(locale))
            .map_err(|diagnostic| {
            super::emitter_plugin::Failure::new(
                exit_status::status_for_diagnostic(&diagnostic),
                diagnostic.message.clone(),
            )
        })?,
        None => code_pack.clone(),
    };
    let effective_policy = match request.file_path {
        Some(path) if !request.no_package => {
            package::resolve_diagnostic_policy(request.diagnostic_policy, path).map_err(
                |diagnostic| {
                    let diagnostic = *diagnostic;
                    super::emitter_plugin::Failure {
                        message: radix::module::diagnostics::render_plain(&diagnostic),
                        status: exit_status::status_for_diagnostic(&diagnostic),
                        rendered: true,
                    }
                },
            )?
        }
        _ => request.diagnostic_policy.clone(),
    };
    let mut base = package::product_locale_base()
        .with_target(Target::HirFhir)
        .with_diagnostic_policy(effective_policy);
    if let Some(edition) = request.edition {
        base = base.with_edition(edition);
    }
    if let Some(home) = request.library_home {
        base = base.with_library_home(package::absolutize_path(home));
    }
    let base = request
        .kernel
        .apply(base, request.file_path.filter(|_| !request.no_package));
    let config = match code_pack {
        Some(pack) if request.locale.is_some() => base.with_resolved_locale_pack(pack),
        Some(pack) => base.with_locale_pack(pack),
        None => base,
    };
    Ok((config, diagnostic_pack))
}

/// Validate the explicit Format 2 HIR opt-in before analysis or any output write.
///
/// The spike accepts only `--hir-format 2` with `--target hir` and one standalone
/// source file or stdin; package, cache, legacy/canonical transport, postprocessing,
/// and plugin options are usage errors rather than being ignored or combined.
pub fn validate_hir_format_args(args: &crate::cli::EmitArgs, target: crate::cli::FaberCliTarget) {
    let Some(format) = args.hir_format else {
        return;
    };
    if target != crate::cli::FaberCliTarget::HirDocument {
        eprintln!("error: `--hir-format` is supported only with `emit --target hir`");
        exit_status::exit_usage();
    }
    if format != 2 {
        eprintln!(
            "error: `--hir-format` accepts only `2` for the Format 2 HIR spike (got `{format}`)"
        );
        exit_status::exit_usage();
    }
    if args.cache {
        eprintln!("error: `--hir-format 2` cannot be combined with `--cache`");
        exit_status::exit_usage();
    }
    if args.internal_hir_canonical || args.internal_hir_host_float_widen {
        eprintln!(
            "error: `--hir-format 2` cannot be combined with `--internal-hir-canonical` or `--internal-hir-host-float-widen`"
        );
        exit_status::exit_usage();
    }
    if args.routing.package {
        eprintln!(
            "error: `--hir-format 2` requires one standalone source file or stdin and cannot be combined with `--package`"
        );
        exit_status::exit_usage();
    }
    if args.kir_target.is_some()
        || args.format
        || args.linter
        || args.reflection
        || args.threads.is_some()
        || args.internal_standalone_air
        || args.internal_mir_arena
        || args.internal_lir_canonical
    {
        eprintln!(
            "error: `--hir-format 2` cannot be combined with `--kir-target`, `--format`, `--linter`, `--reflection`, `--threads`, or internal lowering options"
        );
        exit_status::exit_usage();
    }
    if args.input.len() != 1 {
        eprintln!("error: `--hir-format 2` requires one standalone source file or stdin");
        exit_status::exit_usage();
    }
    let first = &args.input[0];
    if first != "-" {
        let path = std::path::Path::new(first);
        if path.is_dir() || path.file_name().is_some_and(|name| name == "faber.toml") {
            eprintln!(
                "error: `--hir-format 2` requires a single `.fab` source file or stdin, not a directory or manifest"
            );
            exit_status::exit_usage();
        }
    }
}

/// Handle `faber emit --target hir [--cache] <file.fab>`.
pub fn cmd_emit_portable_hir(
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
        || args.input.len() != 1
    {
        eprintln!(
            "error: `emit --target hir` accepts one input and no `--package`, `--kir-target`, `--format`, `--linter`, `--reflection`, or `--threads` options"
        );
        exit_status::exit_usage();
    }
    if args.cache {
        if args.output.is_some() {
            eprintln!(
                "error: `emit --target hir --cache` rewrites the input file in place and cannot be combined with `-o` / `--output`"
            );
            exit_status::exit_usage();
        }
        if args.input[0] == "-" {
            eprintln!(
                "error: `emit --target hir --cache` requires an authored file path, not stdin"
            );
            exit_status::exit_usage();
        }
        let path = Path::new(&args.input[0]);
        if path.is_dir() || path.file_name().is_some_and(|name| name == "faber.toml") {
            eprintln!(
                "error: `emit --target hir --cache` requires a single `.fab` source file, not a directory or manifest"
            );
            exit_status::exit_usage();
        }
        cmd_refresh_portable_hir_cache(args, path, diagnostic_policy, kernel);
        return;
    }
    cmd_emit_portable_hir_document(args, diagnostic_policy, kernel);
}

#[cfg(feature = "hir-fhir")]
fn cmd_emit_portable_hir_document(
    args: &crate::cli::EmitArgs,
    diagnostic_policy: &DiagnosticPolicy,
    kernel: KernelPolicy,
) {
    super::configure_embedded_library_fallback_if_needed(true);
    let (name, source) = super::read_source(&args.input);
    let file_path = args
        .input
        .first()
        .filter(|first| first.as_str() != "-")
        .map(Path::new);
    let mode = super::diagnostic_mode(args.diagnostics.no_diagnostics);
    let (config, diagnostic_pack) = build_portable_hir_config(&PortableHirConfigRequest {
        input: &args.input,
        file_path,
        locale: args.source.locale.as_deref(),
        diagnostics_locale: args.diagnostics.diagnostics_locale.as_deref(),
        diagnostic_policy,
        edition: None,
        kernel,
        no_package: args.routing.no_package,
        library_home: args.library.library_home.as_deref(),
    });
    let wire_format = if args.hir_format == Some(2) {
        EmitHirWireFormat::Format2
    } else if args.internal_hir_canonical {
        EmitHirWireFormat::CanonicalV1
    } else {
        EmitHirWireFormat::Legacy
    };
    let result = emit_executable_hir(
        &config,
        &name,
        &source,
        args.internal_hir_host_float_widen,
        wire_format,
    );
    match result {
        Ok(output) => {
            if !output.diagnostics.is_empty() {
                faber_cli::postprocess::print_diagnostics(
                    &output.diagnostics,
                    mode,
                    diagnostic_pack.as_ref(),
                );
            }
            if let Some(path) = &args.output {
                faber_cli::postprocess::write_text_artifact(path, &output.text);
            } else {
                use std::io::Write;
                if let Err(error) = std::io::stdout().lock().write_all(output.text.as_bytes())
                    && error.kind() != std::io::ErrorKind::BrokenPipe
                {
                    eprintln!("error: failed to write portable HIR document: {error}");
                    exit_status::exit_cant_create();
                }
            }
        }
        Err(diagnostics) => {
            faber_cli::postprocess::print_diagnostics(&diagnostics, mode, diagnostic_pack.as_ref());
            exit_status::exit_for_compile_failure(&diagnostics);
        }
    }
}

#[cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
fn emit_executable_hir(
    config: &radix::module::Config,
    name: &str,
    source: &str,
    widen: bool,
    wire_format: EmitHirWireFormat,
) -> Result<radix::services::PortableHirOutput, Vec<radix::diagnostics::Diagnostic>> {
    if wire_format == EmitHirWireFormat::Format2 {
        return radix::services::emit_executable_format2_hir_document(config, name, source);
    }
    let canonical_v1 = wire_format == EmitHirWireFormat::CanonicalV1;
    if Path::new(name).is_file() {
        let standalone = if canonical_v1 {
            radix::services::try_emit_executable_canonical_hir_document(config, name, source)?
        } else {
            radix::services::try_emit_executable_hir_document(config, name, source, widen)?
        };
        if let Some(output) = standalone {
            return Ok(output);
        }
        let mut package = radix::program::analyze::analyze_package(
            config,
            Path::new(name),
            &package::faber_analysis_seams(),
        )?;
        radix::program::qualify::evaluate_emitter_initializers(&mut package, config)?;
        let node = package
            .entry
            .as_ref()
            .and_then(|entry| package.nodes.get(entry))
            .ok_or_else(|| {
                vec![radix::diagnostics::Diagnostic::error(
                    "package entry is missing",
                )]
            })?;
        let text = if canonical_v1 {
            radix::services::encode_canonical_hir_package_document(
                name,
                &node.analysis,
                None,
                false,
            )?
        } else {
            radix::services::encode_portable_hir_package_document(
                name,
                &node.analysis,
                config,
                widen,
            )?
        };
        Ok(radix::services::PortableHirOutput {
            text,
            diagnostics: package.diagnostics,
        })
    } else if canonical_v1 {
        radix::services::emit_executable_canonical_hir_document(config, name, source)
    } else {
        radix::services::emit_executable_hir_document(config, name, source, widen)
    }
}

#[cfg(all(feature = "hir-fhir", not(feature = "mir-clif")))]
fn emit_executable_hir(
    config: &radix::module::Config,
    name: &str,
    source: &str,
    widen: bool,
    wire_format: EmitHirWireFormat,
) -> Result<radix::services::PortableHirOutput, Vec<radix::diagnostics::Diagnostic>> {
    match wire_format {
        EmitHirWireFormat::Format2 => {
            radix::services::emit_executable_format2_hir_document(config, name, source)
        }
        EmitHirWireFormat::CanonicalV1 => {
            radix::services::emit_executable_canonical_hir_document(config, name, source)
        }
        EmitHirWireFormat::Legacy => {
            radix::services::emit_executable_hir_document(config, name, source, widen)
        }
    }
}

#[cfg(not(feature = "hir-fhir"))]
fn cmd_emit_portable_hir_document(
    _args: &crate::cli::EmitArgs,
    _diagnostic_policy: &DiagnosticPolicy,
    _kernel: KernelPolicy,
) {
    package::target_gate::exit_target_not_in_this_build(Target::HirFhir);
}

#[cfg(feature = "hir-fhir")]
fn cmd_refresh_portable_hir_cache(
    args: &crate::cli::EmitArgs,
    path: &Path,
    diagnostic_policy: &DiagnosticPolicy,
    kernel: KernelPolicy,
) {
    super::configure_embedded_library_fallback_if_needed(true);
    let source = std::fs::read_to_string(path).unwrap_or_else(|error| {
        eprintln!("error: failed to read '{}': {error}", path.display());
        exit_status::exit_no_input();
    });
    let mode = super::diagnostic_mode(args.diagnostics.no_diagnostics);
    let (config, diagnostic_pack) = build_portable_hir_config(&PortableHirConfigRequest {
        input: &args.input,
        file_path: Some(path),
        locale: args.source.locale.as_deref(),
        diagnostics_locale: args.diagnostics.diagnostics_locale.as_deref(),
        diagnostic_policy,
        edition: None,
        kernel,
        no_package: args.routing.no_package,
        library_home: args.library.library_home.as_deref(),
    });
    match radix::services::refresh_portable_hir_cache(&config, path, &source) {
        Ok(output) => {
            if !output.diagnostics.is_empty() {
                faber_cli::postprocess::print_diagnostics(
                    &output.diagnostics,
                    mode,
                    diagnostic_pack.as_ref(),
                );
            }
            if let Err(error) = std::fs::write(path, output.text.as_bytes()) {
                eprintln!("error: failed to write '{}': {error}", path.display());
                exit_status::exit_cant_create();
            }
        }
        Err(diagnostics) => {
            faber_cli::postprocess::print_diagnostics(&diagnostics, mode, diagnostic_pack.as_ref());
            exit_status::exit_for_compile_failure(&diagnostics);
        }
    }
}

#[cfg(not(feature = "hir-fhir"))]
fn cmd_refresh_portable_hir_cache(
    _args: &crate::cli::EmitArgs,
    _path: &Path,
    _diagnostic_policy: &DiagnosticPolicy,
    _kernel: KernelPolicy,
) {
    package::target_gate::exit_target_not_in_this_build(Target::HirFhir);
}

/// Handle read-only `faber check --verify-hir <file.fab>`.
pub fn cmd_verify_portable_hir(
    args: &crate::cli::CheckArgs,
    diagnostic_policy: &DiagnosticPolicy,
    cli_edition: Option<Edition>,
    kernel: KernelPolicy,
) {
    if args.routing.package || args.input.len() != 1 || args.input[0] == "-" {
        eprintln!(
            "error: `check --verify-hir` requires a single `.fab` file path (not stdin or `--package`)"
        );
        exit_status::exit_usage();
    }
    let path = Path::new(&args.input[0]);
    if path.is_dir() || path.file_name().is_some_and(|name| name == "faber.toml") {
        eprintln!(
            "error: `check --verify-hir` requires a single `.fab` file, not a directory or manifest"
        );
        exit_status::exit_usage();
    }
    cmd_verify_portable_hir_inner(args, path, diagnostic_policy, cli_edition, kernel);
}

#[cfg(feature = "hir-fhir")]
fn cmd_verify_portable_hir_inner(
    args: &crate::cli::CheckArgs,
    path: &Path,
    diagnostic_policy: &DiagnosticPolicy,
    cli_edition: Option<Edition>,
    kernel: KernelPolicy,
) {
    super::configure_embedded_library_fallback_if_needed(true);
    let source = std::fs::read_to_string(path).unwrap_or_else(|error| {
        eprintln!("error: failed to read '{}': {error}", path.display());
        exit_status::exit_no_input();
    });
    let mode = super::diagnostic_mode(args.diagnostics.no_diagnostics);
    let (config, diagnostic_pack) = build_portable_hir_config(&PortableHirConfigRequest {
        input: &args.input,
        file_path: Some(path),
        locale: args.source.locale.as_deref(),
        diagnostics_locale: args.diagnostics.diagnostics_locale.as_deref(),
        diagnostic_policy,
        edition: cli_edition,
        kernel,
        no_package: args.routing.no_package,
        library_home: None,
    });
    match radix::services::verify_portable_hir_cache(&config, path, &source) {
        Ok(diagnostics) => {
            if !diagnostics.is_empty() {
                faber_cli::postprocess::print_diagnostics(
                    &diagnostics,
                    mode,
                    diagnostic_pack.as_ref(),
                );
            }
        }
        Err(radix::services::PortableHirVerifyFailure::MissingSource(diagnostics))
        | Err(radix::services::PortableHirVerifyFailure::AnalysisFailed(diagnostics)) => {
            faber_cli::postprocess::print_diagnostics(&diagnostics, mode, diagnostic_pack.as_ref());
            exit_status::exit_for_compile_failure(&diagnostics);
        }
        Err(radix::services::PortableHirVerifyFailure::MissingCache(reason)) => {
            eprintln!(
                "error: portable HIR verification failed for '{}': {reason}",
                path.display()
            );
            exit_status::exit_data_error();
        }
        Err(radix::services::PortableHirVerifyFailure::StaleStamp { stored, expected }) => {
            eprintln!(
                "error: stale portable HIR cache in '{}': stored sha256:{stored}, expected sha256:{expected}",
                path.display()
            );
            exit_status::exit_data_error();
        }
        Err(radix::services::PortableHirVerifyFailure::PayloadMismatch) => {
            eprintln!(
                "error: portable HIR verification failed for '{}': cached payload bytes differ from fresh canonical serialization",
                path.display()
            );
            exit_status::exit_data_error();
        }
    }
}

#[cfg(not(feature = "hir-fhir"))]
fn cmd_verify_portable_hir_inner(
    _args: &crate::cli::CheckArgs,
    _path: &Path,
    _diagnostic_policy: &DiagnosticPolicy,
    _cli_edition: Option<Edition>,
    _kernel: KernelPolicy,
) {
    package::target_gate::exit_target_not_in_this_build(Target::HirFhir);
}

/// Handle source-mode `faber debug hir <file.fab>` by printing the canonical
/// S-expression HIR payload rather than inspection JSON.
#[cfg(feature = "hir-fhir")]
pub fn cmd_debug_portable_hir(input: &[String]) {
    super::configure_embedded_library_fallback_if_needed(true);
    let (name, source) = super::read_source(input);
    let config = super::single_file_locale_config(input).with_target(Target::HirFhir);
    match radix::services::debug_portable_hir_payload(&config, &name, &source) {
        Ok(output) => {
            if !output.diagnostics.is_empty() {
                faber_cli::postprocess::print_diagnostics(
                    &output.diagnostics,
                    radix::services::DiagnosticMode::Normal,
                    None,
                );
            }
            use std::io::Write;
            if let Err(error) = std::io::stdout().lock().write_all(output.text.as_bytes())
                && error.kind() != std::io::ErrorKind::BrokenPipe
            {
                eprintln!("error: failed to write portable HIR payload: {error}");
                exit_status::exit_cant_create();
            }
        }
        Err(diagnostics) => {
            faber_cli::postprocess::print_diagnostics(
                &diagnostics,
                radix::services::DiagnosticMode::Normal,
                None,
            );
            exit_status::exit_for_compile_failure(&diagnostics);
        }
    }
}

#[cfg(not(feature = "hir-fhir"))]
pub fn cmd_debug_portable_hir(input: &[String]) {
    let (name, source) = super::read_source(input);
    super::print_inspection(&radix::services::hir_inspection_for_source_with_config(
        &name,
        &source,
        &super::single_file_locale_config(input),
    ));
}

/// Prepare a validated in-memory [`radix_hir_fhir::HirArtifact`] directly
/// in-process for sealed-IR emitters, avoiding both a child `faber emit --target hir`
/// process and `+++ sexp hir` serialization/deserialization.
#[cfg(feature = "hir-fhir")]
pub(super) fn prepare_sealed_hir_artifact(
    input: &str,
    stdin: Option<&[u8]>,
    library_home: Option<&Path>,
    host_float_widen: bool,
) -> Result<radix_hir_fhir::HirArtifact, super::emitter_plugin::Failure> {
    super::configure_embedded_library_fallback_if_needed(true);
    let (name, source, file_path) = match stdin {
        Some(bytes) => {
            let text = std::str::from_utf8(bytes).map_err(|error| {
                super::emitter_plugin::Failure::new(
                    exit_status::DATA_ERROR,
                    format!("stdin is not valid UTF-8: {error}"),
                )
            })?;
            ("<stdin>".to_owned(), text.to_owned(), None)
        }
        None => {
            let path = Path::new(input);
            let text = std::fs::read_to_string(path).map_err(|error| {
                super::emitter_plugin::Failure::new(
                    exit_status::NO_INPUT,
                    format!("cannot read `{}`: {error}", path.display()),
                )
            })?;
            (input.to_owned(), text, Some(path))
        }
    };
    let input_vec = vec![input.to_owned()];
    let locale_input: &[String] = if file_path.is_none() { &[] } else { &input_vec };
    let code_pack = package::locale_pack_for_emit_with_diagnostic(locale_input, None).map_err(
        |diagnostic| {
            let rendered = if diagnostic.issue() == Some("package_path_missing") {
                radix::module::diagnostics::render_plain(&diagnostic)
            } else {
                diagnostic.message.clone()
            };
            super::emitter_plugin::Failure::new(
                exit_status::status_for_diagnostic(&diagnostic),
                rendered,
            )
        },
    )?;
    let diagnostic_pack = code_pack.clone();
    let default_policy = DiagnosticPolicy::default();
    let effective_policy = match file_path {
        Some(path) => {
            package::resolve_diagnostic_policy(&default_policy, path).map_err(|diagnostic| {
                faber_cli::postprocess::print_diagnostics(
                    std::slice::from_ref(&diagnostic),
                    radix::services::DiagnosticMode::Normal,
                    diagnostic_pack.as_ref(),
                );
                super::emitter_plugin::Failure::new(
                    exit_status::status_for_diagnostic(&diagnostic),
                    radix::module::diagnostics::render_plain(&diagnostic),
                )
            })?
        }
        None => default_policy,
    };
    let mut base = package::product_locale_base()
        .with_target(Target::HirFhir)
        .with_diagnostic_policy(effective_policy);
    if let Some(home) = library_home {
        base = base.with_library_home(package::absolutize_path(home));
    }
    let base = KernelPolicy::default().apply(base, file_path);
    let config = match code_pack {
        Some(pack) => base.with_locale_pack(pack),
        None => base,
    };
    let prepared =
        prepare_executable_hir_artifact_with_fallback(&config, &name, &source, host_float_widen)
            .map_err(|diagnostics| {
                faber_cli::postprocess::print_diagnostics(
                    &diagnostics,
                    radix::services::DiagnosticMode::Normal,
                    diagnostic_pack.as_ref(),
                );
                super::emitter_plugin::Failure::new(
                    exit_status::status_for_compile_failure(&diagnostics),
                    "preparing the HIR tier failed",
                )
            })?;
    if !prepared.diagnostics.is_empty() {
        faber_cli::postprocess::print_diagnostics(
            &prepared.diagnostics,
            radix::services::DiagnosticMode::Normal,
            diagnostic_pack.as_ref(),
        );
    }
    Ok(prepared.artifact)
}

/// Prepared single-unit HIR artifact plus source frontmatter edition for pass pipelines.
#[cfg(feature = "hir-fhir")]
pub(super) struct PreparedPassInputHir {
    pub(super) artifact: radix_hir_fhir::HirArtifact,
    pub(super) edition: Option<String>,
    pub(super) warning_replay_stderr: Option<Vec<u8>>,
}

/// Resolve the exact compiler configuration and optional diagnostic locale pack used by
/// single-unit HIR pass preparation (`prepare_pass_input_hir`).
#[cfg(feature = "hir-fhir")]
pub(super) fn resolve_pass_input_config(
    args: &crate::cli::EmitArgs,
    file_path: Option<&Path>,
) -> Result<
    (
        radix::module::Config,
        Option<radix::module::locale::LocalePack>,
    ),
    super::emitter_plugin::Failure,
> {
    let diagnostic_policy = args.diagnostics.diagnostic_policy();
    let kernel = KernelPolicy {
        device_mode: args.kernel.device_mode.to_compiler(),
        safe: args.kernel.safe,
        deterministic: args.kernel.deterministic,
        providers: args.kernel.providers.map(crate::cli::Providers::choice),
    };
    try_build_portable_hir_config(&PortableHirConfigRequest {
        input: &args.input,
        file_path,
        locale: args.source.locale.as_deref(),
        diagnostics_locale: args.diagnostics.diagnostics_locale.as_deref(),
        diagnostic_policy: &diagnostic_policy,
        edition: None,
        kernel,
        no_package: args.routing.no_package,
        library_home: args.library.library_home.as_deref(),
    })
}

/// Prepare one single-file or stdin unit's [`radix_hir_fhir::HirArtifact`] once
/// for pass-bearing `faber emit`, honoring full CLI policy, locale, kernel,
/// library-home, and `host_float_widen` options.
#[cfg(feature = "hir-fhir")]
pub(super) fn prepare_pass_input_hir(
    args: &crate::cli::EmitArgs,
    stdin: Option<&[u8]>,
    host_float_widen: bool,
) -> Result<PreparedPassInputHir, super::emitter_plugin::Failure> {
    super::configure_embedded_library_fallback_if_needed(true);
    let input = args.input.first().map_or("-", String::as_str);
    let (name, source, file_path) = match stdin {
        Some(bytes) => {
            let text = std::str::from_utf8(bytes).map_err(|error| {
                super::emitter_plugin::Failure::new(
                    exit_status::DATA_ERROR,
                    format!("stdin is not valid UTF-8: {error}"),
                )
            })?;
            ("<stdin>".to_owned(), text.to_owned(), None)
        }
        None => {
            let path = Path::new(input);
            let text = std::fs::read_to_string(path).map_err(|error| {
                super::emitter_plugin::Failure::new(
                    exit_status::NO_INPUT,
                    format!("cannot read `{}`: {error}", path.display()),
                )
            })?;
            (input.to_owned(), text, Some(path))
        }
    };
    let edition = radix::module::driver::split_frontmatter(&source)
        .ok()
        .and_then(|split| split.frontmatter_text)
        .and_then(|text| radix::module::driver::parse_file_frontmatter(text).ok())
        .and_then(|frontmatter| frontmatter.edition().map(str::to_owned));
    let mode = super::diagnostic_mode(args.diagnostics.no_diagnostics);
    let (config, diagnostic_pack) = resolve_pass_input_config(args, file_path)?;
    let prepared = super::phase_counts::measure_preflight(|| {
        prepare_executable_hir_artifact_with_fallback(&config, &name, &source, host_float_widen)
    })
    .map_err(|diagnostics| {
        faber_cli::postprocess::print_diagnostics(&diagnostics, mode, diagnostic_pack.as_ref());
        super::emitter_plugin::Failure {
            message: "preparing the HIR tier failed".to_owned(),
            status: exit_status::status_for_compile_failure(&diagnostics),
            rendered: true,
        }
    })?;
    let warning_replay_stderr = if prepared.diagnostics.is_empty() {
        Some(Vec::new())
    } else {
        faber_cli::postprocess::print_diagnostics(
            &prepared.diagnostics,
            mode,
            diagnostic_pack.as_ref(),
        );
        faber_cli::postprocess::render_warning_replay_text(
            &prepared.diagnostics,
            mode,
            diagnostic_pack.as_ref(),
        )
        .map(String::into_bytes)
    };
    Ok(PreparedPassInputHir {
        artifact: prepared.artifact,
        edition,
        warning_replay_stderr,
    })
}

#[cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
fn prepare_executable_hir_artifact_with_fallback(
    config: &radix::module::Config,
    name: &str,
    source: &str,
    host_float_widen: bool,
) -> Result<radix::services::PreparedPortableHirArtifact, Vec<radix::diagnostics::Diagnostic>> {
    if Path::new(name).is_file() {
        if let Some(prepared) = radix::services::try_prepare_executable_hir_artifact(
            config,
            name,
            source,
            host_float_widen,
        )? {
            return Ok(prepared);
        }
        let mut package = radix::program::analyze::analyze_package(
            config,
            Path::new(name),
            &package::faber_analysis_seams(),
        )?;
        radix::program::qualify::evaluate_emitter_initializers(&mut package, config)?;
        let node = package
            .entry
            .as_ref()
            .and_then(|entry| package.nodes.get(entry))
            .ok_or_else(|| {
                vec![radix::diagnostics::Diagnostic::error(
                    "package entry is missing",
                )]
            })?;
        let artifact = radix::services::prepare_portable_hir_package_artifact(
            name,
            &node.analysis,
            config,
            host_float_widen,
        )?;
        Ok(radix::services::PreparedPortableHirArtifact {
            artifact,
            diagnostics: package.diagnostics,
        })
    } else {
        radix::services::prepare_executable_hir_artifact(config, name, source, host_float_widen)
    }
}

#[cfg(all(feature = "hir-fhir", not(feature = "mir-clif")))]
fn prepare_executable_hir_artifact_with_fallback(
    config: &radix::module::Config,
    name: &str,
    source: &str,
    host_float_widen: bool,
) -> Result<radix::services::PreparedPortableHirArtifact, Vec<radix::diagnostics::Diagnostic>> {
    radix::services::prepare_executable_hir_artifact(config, name, source, host_float_widen)
}
