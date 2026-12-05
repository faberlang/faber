//! Product-side single-file emission, locale policy, and import-dependent analysis retry.
//!
//! Command dispatch selects this route only after target availability and package routing checks.
//! Compiler services own source loading, semantic analysis, HIR/MIR dispatch, and artifact
//! contents; this module resolves product reader/diagnostic packs, installs library target bindings
//! for WGSL, and passes successful output to `faber_cli::postprocess` for sinks and optional tools.
//! HIR and its arenas/side tables remain together inside driver-owned analysis carriers; the retry
//! consumes the entry node's analysis rather than reconstructing it from a bare HIR module.
//!
//! An import-reaching compile-time initializer can require the linked package analysis that the
//! single-file front end lacks. Only the structured `praefixum_import_unavailable` issue triggers
//! one retry, and only for a path-shaped `.fab` input with no output. The retry retains the entry
//! module's coherent analyzed state and emits that module, not a whole-package artifact.
//!
//! Input is an `EmitCommand`; text, EVM deployment bytes, or reflection JSON go to stdout or the
//! requested path. This is not a native-object writer or execution route. Locale, analysis, and
//! binding failures produce diagnostics and no usable output. CLI misuse exits with `USAGE`; other
//! failure paths select data, software, unavailable, or write-error statuses. Reading sources and
//! manifests, writing artifacts, and optional formatter/linter subprocesses are product effects,
//! not responsibilities of the leaf emitters. The retry helpers also serve `check --target`, which
//! discards their artifact rather than writing it.

use std::path::Path;

use crate::cli::FaberCliTarget;
use radix::module::codegen::{OutputMode, Target};
use radix::services::EmitCommand;

/// Borrowed compilation identity used when a single-file result needs package analysis.
///
/// Carries the entry input and its target/output-mode/module-name choices, but no output sink,
/// warning policy, or feature-specific emit options. `check --target` can therefore reuse the
/// retry without constructing an emit request. The slice and optional name must remain alive
/// until the retry completes; the view owns no analyzed state.
#[derive(Clone, Copy)]
pub(super) struct PackageAnalysisRetry<'a> {
    /// Input arguments; only the first is considered. Empty, stdin, directory, and non-`.fab`
    /// candidates cannot trigger the retry.
    pub input: &'a [String],
    /// Backend target the re-emission compiles for.
    pub target: Target,
    /// Output mode controlling entry-point emission.
    pub output_mode: OutputMode,
    /// Explicit library-mode module name; `None` retains the driver's default naming policy.
    pub module_name: Option<&'a str>,
    /// Explicit emitted-host worker policy, if selected.
    pub host_worker_count: Option<radix::module::driver::HostWorkerCount>,
}

impl<'a> From<&'a EmitCommand> for PackageAnalysisRetry<'a> {
    /// Borrow compilation identity only; output sinks and postprocessing never enter the retry.
    fn from(command: &'a EmitCommand) -> Self {
        Self {
            input: &command.input,
            target: command.target,
            output_mode: command.output_mode,
            module_name: command.module_name.as_deref(),
            host_worker_count: None,
        }
    }
}

// Count entry into package analysis rather than match diagnostic prose. Thread-local storage
// prevents parallel tests from observing each other's retry attempts.
#[cfg(test)]
thread_local! {
    static PACKAGE_ANALYSIS_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Read this thread's retry-entry counter without changing it.
#[cfg(test)]
pub(crate) fn package_analysis_entries() -> usize {
    PACKAGE_ANALYSIS_ENTRIES.with(std::cell::Cell::get)
}

/// Start an independent retry assertion on this test thread.
#[cfg(test)]
pub(crate) fn reset_package_analysis_entries() {
    PACKAGE_ANALYSIS_ENTRIES.with(|entries| entries.set(0));
}

/// Apply the Faber-source route's package prohibition, then use the shared locale-aware emitter.
///
/// Dispatch must supply a Faber target already checked for availability; this function does not
/// validate the target identity. Package mode exits with `USAGE`. Otherwise its effects and exit
/// behavior are those of `cmd_emit_with_locale`, including optional output files and tools.
pub fn cmd_emit_faber(
    command: EmitCommand,
    format: bool,
    linter: bool,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    kernel: faber_cli::package::KernelPolicy,
    no_package: bool,
) {
    if command.package {
        eprintln!("error: package Faber emit is not supported; use single-file input");
        faber_cli::exit_status::exit_usage();
    }

    // The `faber` re-emission target is not an emitted host target, so dispatch
    // has already refused `--threads` for it.
    cmd_emit_with_locale(
        command,
        None,
        format,
        linter,
        diagnostic_policy,
        kernel,
        no_package,
    );
}

/// Build the package config the KIR document route lowers with.
///
/// The shared emit CLI's `library_home` override is made absolute and placed on
/// the config, where package analysis resolves provider imports from it instead
/// of consulting the process-wide ambient setting. `None` leaves the slot unset,
/// so import resolution keeps falling back to that ambient setting.
#[cfg(feature = "run")]
pub(super) fn kir_emit_config(
    command: &EmitCommand,
    library_home: Option<&Path>,
) -> radix::module::Config {
    let config = super::single_file_locale_config(&command.input).with_target(command.target);
    match library_home {
        Some(home) => config.with_library_home(faber_cli::package::absolutize_path(home)),
        None => config,
    }
}

/// Emit the canonical KIR S-expression document of a single file or package.
///
/// `profile` names the built-in KIR target row whose complete descriptor the
/// document embeds; the route does not print target source, so the profile's
/// printer feature is irrelevant. Lowering always goes through package analysis
/// (the device-kernel route), so `--package` / `--no-package` do not select a
/// different lane. `library_home` is the shared emit CLI's override; it is made
/// absolute and placed on the package config so provider imports resolve from
/// the requested home instead of the ambient setting alone. The caller has
/// refused sink options the document cannot honor. Refusal or lowering
/// diagnostics go to stderr and select the exit status; a successful document
/// goes to `command.output` or stdout.
#[cfg(all(feature = "run", feature = "device", feature = "device-runtime"))]
pub fn cmd_emit_kir(
    command: EmitCommand,
    profile: &str,
    kernel: faber_cli::package::KernelPolicy,
    library_home: Option<&Path>,
) {
    let Some(input_path) = command
        .input
        .first()
        .filter(|first| !first.is_empty() && first.as_str() != "-")
        .map(Path::new)
    else {
        eprintln!("error: `emit --target kir` requires a file or package path, not stdin");
        faber_cli::exit_status::exit_usage();
    };
    let config = kir_emit_config(&command, library_home);
    let config = kernel.apply(config, Some(input_path));
    match faber_cli::package::device_kernels::emit_documents(&config, input_path, profile) {
        Ok(text) => match command.output {
            Some(path) => faber_cli::postprocess::write_text_artifact(&path, &text),
            None => print!("{text}"),
        },
        Err(diagnostics) => {
            faber_cli::postprocess::print_diagnostics(&diagnostics, command.diagnostic_mode, None);
            faber_cli::exit_status::exit_for_diagnostics(&diagnostics);
        }
    }
}

/// Emit a single-unit postcard FHIR artifact without entering package emission.
///
/// The FHIR envelope belongs to `faber build`; this route only accepts one `.fab` file. It
/// preserves the compiler's single-unit source identity and uses the product locale loader so
/// source frontmatter remains available in installed builds.
#[cfg(feature = "hir-fhir")]
pub fn cmd_emit_fhir(
    command: EmitCommand,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    kernel: faber_cli::package::KernelPolicy,
    no_package: bool,
) {
    use std::path::PathBuf;

    let input_path = if command.input.is_empty() || command.input[0] == "-" {
        eprintln!("error: FHIR emission requires a file path input (stdin not supported)");
        faber_cli::exit_status::exit_usage();
    } else {
        PathBuf::from(&command.input[0])
    };
    if input_path
        .extension()
        .is_none_or(|extension| extension != "fab")
    {
        eprintln!(
            "error: FHIR emission requires a .fab input file; got '{}'",
            input_path.display()
        );
        faber_cli::exit_status::exit_usage();
    }
    let source = std::fs::read_to_string(&input_path).unwrap_or_else(|error| {
        eprintln!("error: failed to read '{}': {error}", input_path.display());
        faber_cli::exit_status::exit_no_input();
    });

    let locale_input: &[String] = if no_package { &[] } else { &command.input };
    let code_pack = match faber_cli::package::locale_pack_for_emit_with_diagnostic(
        locale_input,
        command.locale.as_deref(),
    ) {
        Ok(pack) => pack,
        Err(diagnostic) => report_locale_diagnostic(&diagnostic),
    };
    let diagnostic_pack = match command.diagnostics_locale.as_deref() {
        Some(locale) => {
            match faber_cli::package::locale_pack_for_emit_with_diagnostic(
                locale_input,
                Some(locale),
            ) {
                Ok(pack) => pack,
                Err(diagnostic) => report_locale_diagnostic(&diagnostic),
            }
        }
        None => code_pack.clone(),
    };
    let content_hash = {
        let mut hasher = handroll::Sha256::new();
        hasher.update(source.as_bytes());
        hasher.finalize_hex()
    };
    let relative_path = input_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("unknown.fab")
        .to_owned();
    let output_path = command
        .output
        .unwrap_or_else(|| input_path.with_extension("fhir"));
    let effective_policy = if no_package {
        diagnostic_policy.clone()
    } else {
        match faber_cli::package::resolve_diagnostic_policy(diagnostic_policy, &input_path) {
            Ok(policy) => policy,
            Err(diagnostic) => {
                let diagnostic = *diagnostic;
                faber_cli::postprocess::print_diagnostics(
                    std::slice::from_ref(&diagnostic),
                    command.diagnostic_mode,
                    diagnostic_pack.as_ref(),
                );
                faber_cli::exit_status::exit_for_diagnostic(&diagnostic);
            }
        }
    };
    let locale_base = kernel.apply(
        emit_locale_base()
            .with_target(radix::Target::HirFhir)
            .with_diagnostic_policy(effective_policy),
        (!no_package).then_some(input_path.as_path()),
    );
    let config = match code_pack {
        Some(pack) if command.locale.is_some() => locale_base.with_resolved_locale_pack(pack),
        Some(pack) => locale_base.with_locale_pack(pack),
        None => locale_base,
    };
    let session = radix::Session::new(config);
    let analyzed =
        match radix::program::analyze_prepared_program_path(&session, &input_path, &source) {
            Ok(unit) => {
                if !unit.diagnostics.is_empty() {
                    faber_cli::postprocess::print_diagnostics(
                        &unit.diagnostics,
                        command.diagnostic_mode,
                        diagnostic_pack.as_ref(),
                    );
                }
                unit
            }
            Err(diagnostics) => {
                faber_cli::postprocess::print_diagnostics(
                    &diagnostics,
                    command.diagnostic_mode,
                    diagnostic_pack.as_ref(),
                );
                eprintln!("error: analysis failed for '{}'", input_path.display());
                faber_cli::exit_status::exit_data_error();
            }
        };
    let artifact =
        radix::module::hir::serialize::from_analyzed(&analyzed, &content_hash, &relative_path);
    let bytes = postcard::to_allocvec(&artifact).unwrap_or_else(|error| {
        eprintln!("error: postcard serialization failed: {error}");
        faber_cli::exit_status::exit_software();
    });
    write_fhir_bytes(&output_path, &bytes);
    eprintln!("wrote {} bytes to {}", bytes.len(), output_path.display());
}

#[cfg(not(feature = "hir-fhir"))]
pub fn cmd_emit_fhir(
    _command: EmitCommand,
    _diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    _kernel: faber_cli::package::KernelPolicy,
    _no_package: bool,
) {
    faber_cli::package::target_gate::exit_target_not_in_this_build(Target::HirFhir);
}

/// Write an opaque FHIR payload, creating its parent directory when necessary.
#[cfg(feature = "hir-fhir")]
fn write_fhir_bytes(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(error) = std::fs::create_dir_all(parent)
    {
        eprintln!("error: failed to create '{}': {error}", parent.display());
        faber_cli::exit_status::exit_cant_create();
    }
    std::fs::write(path, bytes).unwrap_or_else(|error| {
        eprintln!("error: failed to write '{}': {error}", path.display());
        faber_cli::exit_status::exit_cant_create();
    });
}

/// Preserve structured missing-path rendering; other locale failures use their message alone.
/// Always terminates with the diagnostic's classified status before compilation can start.
fn report_locale_diagnostic(diagnostic: &radix::module::diagnostics::Diagnostic) -> ! {
    if diagnostic.issue() == Some("package_path_missing") {
        eprintln!("{}", radix::module::diagnostics::render_plain(diagnostic));
    } else {
        eprintln!("error: {}", diagnostic.message);
    }
    faber_cli::exit_status::exit_for_diagnostic(diagnostic);
}

/// Merge each library root's `[target.<spelling>]` bindings (read by Faber,
/// opaque to the compiler) into one map, collecting load diagnostics from the
/// roots that cannot be read.
///
/// Roots are visited in path order; later maps replace earlier values for duplicate keys.
/// Successful roots still contribute when others fail, so callers must reject the returned
/// diagnostics rather than use a partially loaded map as a successful configuration. Empty roots
/// yield empty results. The same overwrite rule applies independently to function, type, and
/// annotation bindings; duplicate keys are not diagnosed here.
pub(super) fn merge_library_target_bindings(
    roots: &std::collections::BTreeSet<std::path::PathBuf>,
    target_spelling: &str,
) -> (
    radix::module::driver::TargetBindings,
    Vec<radix::module::diagnostics::Diagnostic>,
) {
    let mut merged = radix::module::driver::TargetBindings::default();
    let mut load_errors = Vec::new();
    for root in roots {
        match faber_cli::package::load_target_bindings(root, target_spelling) {
            Ok(bindings) => {
                merged.functions.extend(bindings.functions);
                merged.types.extend(bindings.types);
                merged.annotations.extend(bindings.annotations);
            }
            Err(diagnostics) => load_errors.extend(diagnostics),
        }
    }
    (merged, load_errors)
}

/// Find the nearest manifest-bearing ancestor of a resolved library interface path.
///
/// The scan includes `interface_path` itself; callers normally supply a file, so its containing
/// directory is the first useful candidate. Returns `None` if no candidate contains `faber.toml`.
/// This checks presence only, without manifest validation or path canonicalization.
#[allow(dead_code)]
pub(super) fn library_root_of_interface(interface_path: &Path) -> Option<std::path::PathBuf> {
    interface_path
        .ancestors()
        .find(|ancestor| ancestor.join("faber.toml").is_file())
        .map(Path::to_path_buf)
}

/// Every library package root reachable through an analyzed program's
/// expanded library imports, deduped by directory. Imports whose interface
/// path has no manifest ancestor are skipped. Walks all analyzed nodes, not just the entry, and
/// returns lexical path identities without canonicalizing filesystem aliases.
pub(super) fn library_package_roots(
    package: &radix::program::analyze::AnalyzedProgram,
) -> std::collections::BTreeSet<std::path::PathBuf> {
    let mut roots = std::collections::BTreeSet::new();
    for node in package.nodes.values() {
        for import in &node.expanded_library_imports {
            if let Some(root) = library_root_of_interface(&import.module.interface_path) {
                roots.insert(root);
            }
        }
    }
    roots
}

/// Install the library `[target.<spelling>]` bindings on the retry's Config.
///
/// The package-analysis retry re-emits the entry module after the single-file
/// route refused an import-reaching `comptime`. Only WGSL consumes target
/// bindings; every other target keeps the config untouched. A manifest that
/// cannot be read fails the emit with its load diagnostics.
///
/// # Errors
///
/// Returns all binding-load diagnostics instead of installing a partial merged map. For non-WGSL
/// targets this performs no binding reads and returns the configuration unchanged.
pub(super) fn config_with_library_bindings(
    config: radix::module::driver::Config,
    target: Target,
    package: &radix::program::analyze::AnalyzedProgram,
) -> Result<radix::module::driver::Config, Vec<radix::module::diagnostics::Diagnostic>> {
    if target != Target::MirWgsl {
        return Ok(config);
    }
    let roots = library_package_roots(package);
    let (bindings, diagnostics) = merge_library_target_bindings(&roots, &target.to_string());
    if diagnostics.is_empty() {
        Ok(config.with_target_bindings(bindings))
    } else {
        Err(diagnostics)
    }
}

/// Single-file `wgsl-text` emit: each imported library's `[target.wgsl-text]`
/// bindings (read by Faber, opaque to the compiler) are merged and installed.
/// Binding-load diagnostics are collected outside the service callback because it returns only
/// maps. Any such diagnostic clears the compiled output, preventing partial bindings from escaping.
fn compile_wgsl_with_library_bindings(
    command: &EmitCommand,
    input: &[String],
    code_pack: Option<&radix::module::locale::LocalePack>,
    locale_base: &radix::module::driver::Config,
) -> radix::CompileResult {
    let target_spelling = command.target.to_string();
    // The service callback can return bindings but not load failures. Keep failures out-of-band
    // until it returns, then discard any artifact produced using an incomplete binding map.
    let load_errors = std::cell::RefCell::new(Vec::new());
    let resolve = |roots: &std::collections::BTreeSet<std::path::PathBuf>| {
        let (merged, diagnostics) = merge_library_target_bindings(roots, &target_spelling);
        load_errors.borrow_mut().extend(diagnostics);
        merged
    };
    let mut result = radix::services::compile_cli_input_with_library_bindings(
        input,
        command.package,
        command.target,
        code_pack,
        command.output_mode,
        command.module_name.as_deref(),
        &resolve,
        Some(locale_base),
    );
    let errors = load_errors.into_inner();
    if !errors.is_empty() {
        result.output = None;
        result.diagnostics.extend(errors);
    }
    result
}

/// Compile the normal single-file emitter, including the import-analysis retry used by `emit`.
pub(super) fn compile_regular_single_file_emit(
    command: &EmitCommand,
    threads: Option<u32>,
    code_pack: Option<&radix::module::locale::LocalePack>,
    locale_base: &radix::module::Config,
    no_package: bool,
) -> radix::CompileResult {
    // Under `--no-package`, stage a path-backed source file into an isolated per-invocation
    // temporary directory so the CLI input compiler cannot discover sibling modules or ancestor
    // manifests.
    let mut isolated_scratch = None;
    let mut staged_input = None;
    let mut staged_pair = None;
    if no_package
        && let Some(first) = command.input.first()
        && !first.is_empty()
        && first != "-"
    {
        let scratch = match tempfile::Builder::new()
            .prefix("faber-emit-single-")
            .tempdir()
        {
            Ok(dir) => dir,
            Err(error) => {
                return radix::CompileResult {
                    output: None,
                    diagnostics: vec![
                        radix::module::diagnostics::Diagnostic::io_error(Path::new(first), &error)
                            .with_bridged_id(
                                radix::module::diagnostics::DiagnosticId::SourceStageFailed,
                            ),
                    ],
                };
            }
        };
        let staged =
            match faber_cli::package::stage_no_package_source(Path::new(first), scratch.path()) {
                Ok(path) => path,
                Err(diag) => {
                    drop(scratch);
                    return radix::CompileResult {
                        output: None,
                        diagnostics: vec![*diag],
                    };
                }
            };
        staged_input = Some(vec![staged.display().to_string()]);
        staged_pair = Some((staged, std::path::PathBuf::from(first)));
        isolated_scratch = Some(scratch);
    }
    let effective_input: &[String] = staged_input.as_deref().unwrap_or(&command.input);

    // A fixed count bakes into the emitted host targets; the dispatch has
    // already refused `--threads` for every other target. Without the flag the
    // target keeps its existing worker policy, so this lane is unchanged.
    let host_worker_count = threads
        .and_then(std::num::NonZeroU32::new)
        .map(radix::module::driver::HostWorkerCount::Fixed);
    let mut result = if command.target == radix::module::codegen::Target::MirWgsl {
        compile_wgsl_with_library_bindings(command, effective_input, code_pack, locale_base)
    } else if let Some(host_worker_count) = host_worker_count {
        radix::services::compile_cli_input_with_host_workers(
            effective_input,
            command.package,
            command.target,
            code_pack,
            command.output_mode,
            command.module_name.as_deref(),
            Some(locale_base),
            host_worker_count,
        )
    } else {
        radix::services::compile_cli_input_with_locale_pack(
            effective_input,
            command.package,
            command.target,
            code_pack,
            command.output_mode,
            command.module_name.as_deref(),
            Some(locale_base),
        )
    };
    if let Some((staged, original)) = staged_pair.as_ref() {
        faber_cli::package::remap_staged_diagnostic_paths(
            &mut result.diagnostics,
            staged,
            original,
        );
    }
    drop(isolated_scratch);
    if no_package {
        result
    } else {
        retry_single_file_via_package_analysis(
            PackageAnalysisRetry {
                host_worker_count,
                ..PackageAnalysisRetry::from(command)
            },
            code_pack,
            result,
        )
    }
}

/// Build the single-file emitter's locale-loader base without reading source.
///
/// Installs the product's embedded reader packs for frontmatter locale lookup while retaining
/// default root discovery. A development checkout can use its workspace locale root; an installed
/// binary without that root can still resolve frontmatter via the loader. Compiler input services
/// copy the locale root/loader from this base, not its target or other configuration.
pub(super) fn emit_locale_base() -> radix::module::driver::Config {
    faber_cli::package::product_locale_base()
}

/// Compile single-file CLI input with product locale resolution and write its selected artifact.
///
/// Dispatch must have rejected unavailable/in-memory targets and selected the non-package route.
/// Package mode is rejected here; empty input or `-` is delegated to the compiler's stdin handling.
/// Reader-pack selection and diagnostic-pack selection are separate. Emit's resolver chooses the
/// requested reader ID, or `en` when absent, using a path input for pack lookup. The compile
/// service installs that pack as a fallback, so source frontmatter can still override it. Without a
/// diagnostics override, rendering uses a clone of that fallback pack, not necessarily the reader
/// ultimately selected by frontmatter. The preloaded `diagnostics_locale_pack` command field is
/// not read here. Package/install pack lookup stays at this boundary, not in compiler leaves.
///
/// Reports diagnostics before consuming output; missing output exits with `DATA_ERROR`.
/// `reflection` bypasses normal artifact postprocessing and requires `runner` plus target metadata.
/// Otherwise an output path uses the artifact writer; stdout receives raw EVM init bytes or
/// postprocessed text. `format`/`linter` may launch external tools through postprocessing and are
/// rejected for EVM. Usage, locale, serialization, feature, and write failures terminate the
/// process through the corresponding CLI status helpers; no `Result` is returned to the caller.
/// Optional formatter/linter failures are best effort: postprocessing warns and retains the last
/// successful text rather than rejecting the compilation.
pub fn cmd_emit_with_locale(
    command: EmitCommand,
    threads: Option<u32>,
    format: bool,
    linter: bool,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    kernel: faber_cli::package::KernelPolicy,
    no_package: bool,
) {
    if command.target == radix::Target::MirEvm && (format || linter) {
        eprintln!("error: evm emits binary bytecode; format and linter options are unsupported");
        faber_cli::exit_status::exit_usage();
    }
    if command.package {
        eprintln!("error: package emit must use the package compiler route");
        faber_cli::exit_status::exit_usage();
    }

    // Faber owns locale → pack resolution (install layout + package manifests
    // live here, not in radix). Code pack drives emit surface; diagnostic pack
    // drives message rendering (`--diagnostics-locale` when set). The base
    // config hands the compile lane the product's pack sources — the embedded
    // reader packs serve a declared frontmatter locale on an installed binary
    // with no workspace `locale/` tree.
    let input_path = if no_package {
        None
    } else {
        command
            .input
            .first()
            .filter(|first| !first.is_empty() && first.as_str() != "-")
            .map(Path::new)
    };
    let effective_policy = match input_path {
        Some(path) => {
            match faber_cli::package::resolve_diagnostic_policy(diagnostic_policy, path) {
                Ok(policy) => policy,
                Err(diagnostic) => {
                    let diagnostic = *diagnostic;
                    faber_cli::postprocess::print_diagnostics(
                        std::slice::from_ref(&diagnostic),
                        command.diagnostic_mode,
                        None,
                    );
                    faber_cli::exit_status::exit_for_diagnostic(&diagnostic);
                }
            }
        }
        None => diagnostic_policy.clone(),
    };
    let locale_base = kernel.apply(
        emit_locale_base().with_diagnostic_policy(effective_policy),
        input_path,
    );
    let locale_input: &[String] = if no_package { &[] } else { &command.input };
    let code_pack = match faber_cli::package::locale_pack_for_emit_with_diagnostic(
        locale_input,
        command.locale.as_deref(),
    ) {
        Ok(pack) => pack,
        Err(diagnostic) => report_locale_diagnostic(&diagnostic),
    };
    let diagnostic_pack = match command.diagnostics_locale.as_deref() {
        Some(locale) => {
            match faber_cli::package::locale_pack_for_emit_with_diagnostic(
                locale_input,
                Some(locale),
            ) {
                Ok(pack) => pack,
                Err(diagnostic) => report_locale_diagnostic(&diagnostic),
            }
        }
        None => code_pack.clone(),
    };

    if command.target == radix::module::codegen::Target::HirFhir {
        emit_fhir_single_file(
            &command,
            code_pack.as_ref(),
            diagnostic_pack.as_ref(),
            &locale_base,
        );
        return;
    }

    let result = if let Some(diagnostic) = typescript_test_only_source_diagnostic(&command) {
        radix::CompileResult {
            output: None,
            diagnostics: vec![diagnostic],
        }
    } else {
        compile_regular_single_file_emit(
            &command,
            threads,
            code_pack.as_ref(),
            &locale_base,
            no_package,
        )
    };

    faber_cli::postprocess::print_diagnostics(
        &result.diagnostics,
        command.diagnostic_mode,
        diagnostic_pack.as_ref(),
    );

    let Some(output) = result.output else {
        eprintln!("compilation failed");
        faber_cli::exit_status::exit_data_error();
    };

    if command.reflection {
        #[cfg(not(feature = "run"))]
        super::exit_runner_feature_unavailable("emit --reflection");
        #[cfg(feature = "run")]
        {
            let reflection_json = match radix::services::output_reflection_json(&output) {
                Ok(Some(json)) => json,
                Ok(None) => {
                    eprintln!("error: target does not expose GPU reflection metadata");
                    faber_cli::exit_status::exit_usage();
                }
                Err(err) => {
                    eprintln!("error: failed to serialize GPU reflection metadata: {err}");
                    faber_cli::exit_status::exit_software();
                }
            };
            if let Some(path) = command.output {
                faber_cli::postprocess::write_text_artifact(&path, &reflection_json);
            } else {
                println!("{reflection_json}");
            }
            return;
        }
    }

    if let Some(path) = command.output {
        faber_cli::postprocess::write_output_artifact(
            &path,
            output,
            command.target,
            format,
            linter,
        );
        return;
    }

    #[cfg(feature = "mir-evm")]
    if let radix::Output::Evm(out) = output {
        use std::io::Write;
        if let Err(error) = std::io::stdout().lock().write_all(&out.init) {
            eprintln!("error: failed to write EVM deployment bytecode: {error}");
            faber_cli::exit_status::exit_cant_create();
        }
        return;
    }

    let code = faber_cli::postprocess::postprocess_code(
        radix::services::output_code(output),
        command.target,
        format,
        linter,
    );
    print!("{code}");
}

pub(super) fn typescript_test_only_source_diagnostic(
    command: &EmitCommand,
) -> Option<radix::module::diagnostics::Diagnostic> {
    if command.target != radix::module::codegen::Target::HirTypeScript {
        return None;
    }
    let path = retry_input_path(&command.input)?;
    let source = std::fs::read_to_string(path).ok()?;
    let split = radix::module::driver::split_frontmatter(&source).ok()?;
    if !split.is_test_only() {
        return None;
    }
    Some(
        radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
            radix::module::diagnostics::DiagnosticId::TestOnlySource,
            "this file holds only a `+++ faber test` section; there is no program to build or run",
        )
        .with_file(path.display().to_string())
        .with_arg("remediation", "use_faber_test"),
    )
}

/// Serialize a single source file to the direct FHIR artifact format.
///
/// FHIR is a compiler artifact rather than a normal `Output` variant: the direct `radix emit`
/// route analyzes the source, snapshots its HIR, and writes postcard bytes. Keep this single-file
/// path separate from package FHIR emission and from the compiler's artifact-dispatch refusal.
#[cfg(feature = "hir-fhir")]
fn emit_fhir_single_file(
    command: &EmitCommand,
    code_pack: Option<&radix::module::locale::LocalePack>,
    diagnostic_pack: Option<&radix::module::locale::LocalePack>,
    locale_base: &radix::module::driver::Config,
) {
    use std::path::PathBuf;

    if command.input.is_empty() || command.input[0] == "-" {
        eprintln!("error: FHIR emission requires a file path input (stdin not supported)");
        faber_cli::exit_status::exit_usage();
    }
    let input_path = PathBuf::from(&command.input[0]);
    if input_path
        .extension()
        .is_none_or(|extension| extension != "fab")
    {
        eprintln!(
            "error: FHIR emission requires a .fab input file; got '{}'",
            input_path.display()
        );
        faber_cli::exit_status::exit_usage();
    }
    let source = std::fs::read_to_string(&input_path).unwrap_or_else(|error| {
        eprintln!("error: failed to read '{}': {error}", input_path.display());
        faber_cli::exit_status::exit_no_input();
    });
    let content_hash = handroll::sha256_hex(source.as_bytes());
    let relative_path = input_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("unknown.fab")
        .to_owned();
    let output_path = command
        .output
        .clone()
        .unwrap_or_else(|| input_path.with_extension("fhir"));

    let mut config = locale_base
        .clone()
        .with_target(radix::module::codegen::Target::HirFhir);
    if let Some(pack) = code_pack {
        config = if command.locale.is_some() {
            config.with_resolved_locale_pack(pack.clone())
        } else {
            config.with_locale_pack(pack.clone())
        };
    }
    let session = radix::Session::new(config);
    let analyzed =
        match radix::program::analyze_prepared_program_path(&session, &input_path, &source) {
            Ok(analyzed) => {
                if !analyzed.diagnostics.is_empty() {
                    faber_cli::postprocess::print_diagnostics(
                        &analyzed.diagnostics,
                        command.diagnostic_mode,
                        diagnostic_pack,
                    );
                }
                analyzed
            }
            Err(diagnostics) => {
                faber_cli::postprocess::print_diagnostics(
                    &diagnostics,
                    command.diagnostic_mode,
                    diagnostic_pack,
                );
                eprintln!("error: analysis failed for '{}'", input_path.display());
                faber_cli::exit_status::exit_data_error();
            }
        };
    let artifact =
        radix::module::hir::serialize::from_analyzed(&analyzed, &content_hash, &relative_path);
    let bytes = postcard::to_allocvec(&artifact).unwrap_or_else(|error| {
        eprintln!("error: postcard serialization failed: {error}");
        faber_cli::exit_status::exit_software();
    });
    if let Some(parent) = output_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).unwrap_or_else(|error| {
            eprintln!(
                "error: failed to create output directory '{}': {error}",
                parent.display()
            );
            faber_cli::exit_status::exit_cant_create();
        });
    }
    std::fs::write(&output_path, &bytes).unwrap_or_else(|error| {
        eprintln!(
            "error: failed to write FHIR artifact '{}': {error}",
            output_path.display()
        );
        faber_cli::exit_status::exit_cant_create();
    });
    eprintln!("wrote {} bytes to {}", bytes.len(), output_path.display());
}

#[cfg(not(feature = "hir-fhir"))]
fn emit_fhir_single_file(
    _command: &EmitCommand,
    _code_pack: Option<&radix::module::locale::LocalePack>,
    _diagnostic_pack: Option<&radix::module::locale::LocalePack>,
    _locale_base: &radix::module::driver::Config,
) {
    super::package::target_gate::exit_target_not_in_this_build(
        radix::module::codegen::Target::HirFhir,
    );
}

/// When the single-file route refused an import-reaching
/// `comptime` initializer (`praefixum_import_unavailable`), run the package
/// analysis once over the same input and emit the entry module from that
/// analysis.
///
/// The issue is the structured identity, never prose; the retry runs once and
/// its result, success or failure, replaces the single-file result, including its diagnostics.
/// Without that issue, or with any existing output, the original result is returned unchanged.
/// Stdin, directory, empty, and non-`.fab` inputs never retry. Other simultaneous diagnostics do
/// not suppress the retry. This helper does not recurse, print diagnostics, or write artifacts.
pub(super) fn retry_single_file_via_package_analysis(
    retry: PackageAnalysisRetry<'_>,
    code_pack: Option<&radix::module::locale::LocalePack>,
    single_file: radix::CompileResult,
) -> radix::CompileResult {
    let Some(path) = retry_input_path(retry.input) else {
        return single_file;
    };
    if single_file.output.is_some() {
        return single_file;
    }
    if !single_file.diagnostics.iter().any(|diagnostic| {
        diagnostic.diagnostic_id()
            == Some(radix::module::diagnostics::DiagnosticId::ComptimeImportUnavailable)
    }) {
        return single_file;
    }
    emit_through_package_analysis(retry, code_pack, path)
}

/// The `.fab` path a retry may act on: stdin, an empty input and directories
/// stay on the single-file route. Only the first argument is inspected, and a nonexistent `.fab`
/// path remains eligible: the later package/source loader owns its I/O diagnostic.
fn retry_input_path(input: &[String]) -> Option<&Path> {
    let first = input.first()?;
    if first.is_empty() || first == "-" {
        return None;
    }
    let path = Path::new(first.as_str());
    if path.extension().and_then(std::ffi::OsStr::to_str) != Some("fab") {
        return None;
    }
    if path.is_dir() {
        return None;
    }
    Some(path)
}

/// Analyze the package import closure and emit only the requested entry module.
///
/// The package analysis evaluates the deferred `comptime` sites against the
/// linked local import closure; the entry node's analyzed module then travels
/// the same analysis-to-output tail as the single-file route, with the retry's target, reader pack,
/// output mode and module name. `input` must identify that source file; it is made absolute before
/// package discovery. Reads sources/manifests but does not write output.
///
/// Analysis, binding-load, or source-read failures return a `CompileResult` without output. Missing
/// entry identity/node also returns no output with the package diagnostics. On emission success or
/// failure, package diagnostics are appended to those from `compile_analyzed`. The initial
/// single-file result is not retained by this operation.
pub(super) fn emit_through_package_analysis(
    retry: PackageAnalysisRetry<'_>,
    code_pack: Option<&radix::module::locale::LocalePack>,
    input: &Path,
) -> radix::CompileResult {
    #[cfg(test)]
    PACKAGE_ANALYSIS_ENTRIES.with(|entries| entries.set(entries.get() + 1));

    // Package discovery requires an absolute input: a raw `c.fab` lexically
    // resolves its package root to the empty path and refuses every local
    // import as `package_import_escape`.
    let input = faber_cli::package::absolutize_path(input);
    let config = package_analysis_config(retry, code_pack);
    let mut package = match radix::program::analyze::analyze_package(
        &config,
        &input,
        &faber_cli::package::faber_analysis_seams(),
    ) {
        Ok(package) => package,
        Err(diagnostics) => {
            return radix::CompileResult {
                output: None,
                diagnostics,
            };
        }
    };
    let config = match config_with_library_bindings(config, retry.target, &package) {
        Ok(config) => config,
        Err(diagnostics) => {
            return radix::CompileResult {
                output: None,
                diagnostics,
            };
        }
    };
    let source = match std::fs::read_to_string(&input) {
        Ok(source) => source,
        Err(err) => {
            return radix::CompileResult {
                output: None,
                diagnostics: vec![
                    radix::module::diagnostics::Diagnostic::io_error(&input, &err).with_bridged_id(
                        radix::module::diagnostics::DiagnosticId::SourceReadFailed,
                    ),
                ],
            };
        }
    };
    let Some(entry) = package.entry.clone() else {
        return radix::CompileResult {
            output: None,
            diagnostics: package.diagnostics,
        };
    };
    let Some(node) = package.nodes.remove(&entry) else {
        return radix::CompileResult {
            output: None,
            diagnostics: package.diagnostics,
        };
    };
    let name = input.display().to_string();
    // Move the whole analyzed carrier: its HIR, interner, type arena, and semantic side tables
    // must remain from the same analysis run when compile_analyzed performs target qualification.
    let session = radix::module::driver::Session::new(config);
    let mut result =
        radix::module::driver::compile_analyzed(&session, &name, &source, node.analysis);
    result.diagnostics.extend(package.diagnostics);
    result
}

/// The single-file route's `Config` shape, rebuilt for the retry: target,
/// output mode, module name and non-explicit reader pack.
///
/// This builds from defaults, not the failed compilation's full config: only fields in the retry
/// view are carried over. In particular, the caller's warning policy and explicit-reader flag are
/// not preserved. `None` pack leaves reader selection to source/default policy; `Some` is a
/// fallback, so each file's own frontmatter can still win. No files are read here.
pub(super) fn package_analysis_config(
    retry: PackageAnalysisRetry<'_>,
    code_pack: Option<&radix::module::locale::LocalePack>,
) -> radix::module::driver::Config {
    let config = faber_cli::package::product_locale_base()
        .with_target(retry.target)
        .with_output_mode(retry.output_mode);
    let config = match retry.module_name {
        Some(name) => config.with_module_name(Some(name.to_owned())),
        None => config,
    };
    let config = match retry.host_worker_count {
        Some(count) => config.with_host_worker_count(count),
        None => config,
    };
    match code_pack {
        Some(pack) => config.with_locale_pack(pack.clone()),
        None => config,
    }
}

/// Identify the Faber-source target for dispatch; does not imply backend availability or support.
pub fn is_faber_emit(target: FaberCliTarget) -> bool {
    target.is_faber()
}
