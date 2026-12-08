//! Product policy and dispatch for filesystem-backed `build`, `check`, and `emit` commands.
//!
//! Service command values enter here; artifact paths, emitted output, or a check verdict leave
//! through the command's output streams. This module owns input-shape routing, target precedence,
//! diagnostic presentation, output placement, and process termination. Parsing, analyzed HIR and
//! its companion arenas, package linking, MIR lowering, and validation stay in `radix::module` and
//! `radix::program`; target builders and Cargo integration live in neighbouring `package` modules.
//! HIR and MIR identities remain compiler-owned: lowered callbacks consume matching arenas and
//! metadata rather than resolving names from emitted text.
//!
//! Argument-based package entry points require a path, not stdin, and use only the first input.
//! They resolve relative paths before package discovery. An explicit build/check target overrides
//! a manifest target, but does not hide a malformed manifest. Routing predicates select a compiler
//! path, not a capability guarantee: compile-time feature gates and downstream target refusals
//! remain separate checks. Plain checking does not prove backend acceptance; permissive checking
//! can even accept specific unresolved-name/import errors without a fully successful analysis.
//!
//! Fatal command failures print to stderr and terminate using `exit_status` classification;
//! compilation helpers can instead return diagnostics with no output. Builds may create
//! directories, overwrite generated files, take build locks, and invoke external toolchains.
//! Successful builds print an artifact path to stdout; emission prints source/reflection or
//! writes a requested file. Formatting and linting use `crate::postprocess` and may launch tools.
//! Device advice can prepare images but does not execute the user's program. Its text reports
//! use stderr; JSON Lines use stdout while ordinary diagnostics and the check verdict stay on
//! stderr. File writes and already printed reports are not rolled back after a later failure.
//!
//! Start with `use_package_compiler` for emission routing or `use_package_compiler_for_build` for
//! linking-aware routing, then follow `cmd_build`, `cmd_check_package`, or `cmd_emit_package`.
//! Locale selection is in `package::locale`, target availability in `package::target_gate`, and
//! compiler artifact assembly in `radix::program::emit` and `radix::program::mir`.

use radix::module::CompileResult;
use radix::module::codegen::Target;
use radix::services::DiagnosticMode;
use std::fs;
use std::path::{Path, PathBuf};

use crate::input_shape::{diagnostics_locale_without_package_error, locale_without_package_error};

#[cfg(feature = "hir-rust")]
use super::cargo::{
    emit_generated_crate_with_runtime_plan, invoke_cargo_build, invoke_cargo_build_library,
};
#[cfg(feature = "hir-rust")]
use super::manifest::FaberManifest;
use super::manifest_build_target_for_input;
#[cfg(feature = "hir-rust")]
use super::package_host_selection_diagnostic;
#[cfg(any(feature = "hir-rust", feature = "hir-ts"))]
use super::read_manifest;
use super::{MANIFEST_FILE, config_with_locale};

/// Adapt compiler-discovered layouts to the command's output-directory policy.
///
/// Source discovery remains in `radix::program::discovery`; only generated paths are relocated.
pub(super) mod build_layout {
    use std::path::Path;

    use radix::program::discovery::BuildLayout;

    use crate::package::{MANIFEST_FILE, absolutize_path};

    /// Discover source-side package paths and choose where generated build files belong.
    ///
    /// Requires an absolute `input`; `out_dir` may be relative to the product's resolution base.
    /// A manifest-backed package owns its `target/` tree, regardless of `out_dir`. A regular
    /// non-manifest file with no ancestor `faber.toml` instead puts its generated project and
    /// `target/` below the absolute `out_dir`. The original binary name, `package_root`, and
    /// `manifest_path` are retained so downstream source and dependency lookup do not move.
    /// Directory inputs retain the discovered layout too. This function reads discovery inputs
    /// but does not create the returned directories.
    ///
    /// # Errors
    ///
    /// Returns a discovery diagnostic when the input or its manifest cannot yield a build layout.
    pub(in crate::package) fn discover_build_layout(
        input: &Path,
        out_dir: &Path,
    ) -> Result<BuildLayout, Box<radix::module::Diagnostic>> {
        let layout = crate::package::discover_build_layout(input)?;
        if !is_manifestless_single_file(input) {
            return Ok(layout);
        }
        let relocated =
            BuildLayout::from_package_root(absolutize_path(out_dir), layout.binary_name());
        Ok(BuildLayout {
            package_root: layout.package_root,
            manifest_path: layout.manifest_path,
            ..relocated
        })
    }

    /// Whether an existing regular file has no manifest in any ancestor directory.
    ///
    /// The file itself must not be named `faber.toml`; its extension is not checked. Supply an
    /// absolute path so all containing directories are examined. Metadata probes use `is_file`/
    /// `exists`, so unreadable or missing paths do not produce diagnostics here. This is a layout
    /// heuristic, not manifest validation.
    pub(in crate::package) fn is_manifestless_single_file(input: &Path) -> bool {
        input.is_file()
            && input.file_name().and_then(|name| name.to_str()) != Some(MANIFEST_FILE)
            && !input
                .ancestors()
                .skip(1)
                .any(|dir| dir.join(MANIFEST_FILE).exists())
    }
}
/// Choose where a native `clif` build writes its object and executable.
///
/// Any manifest-backed package build (directory, `faber.toml`, or a source file
/// inside a package with an ancestor `faber.toml`) names its executable after
/// the package layout (`[package] name`). With no explicit destination, a
/// directory or manifest-file input links inside the package's
/// `target/faber/clif`, beside the object the artifact plan already declares,
/// so a package directory named like its executable cannot collide with
/// `./<name>` in the caller's directory. An explicit `--out-dir` writes that
/// same package executable name into `out_dir`. A manifestless single-file
/// build keeps writing to `out_dir` under the input's file stem. Returns the
/// linker directory and executable name; creates nothing.
///
/// # Errors
///
/// Returns a discovery diagnostic when a package layout cannot be read.
#[cfg(feature = "mir-clif")]
fn clif_link_destination(
    input_path: &Path,
    out_dir: &Path,
    out_dir_explicit: bool,
    is_package: bool,
) -> Result<(PathBuf, String), Box<radix::module::Diagnostic>> {
    let package_directory_input = input_path.is_dir()
        || input_path.file_name().and_then(|name| name.to_str()) == Some(MANIFEST_FILE);
    if is_package && !build_layout::is_manifestless_single_file(input_path) {
        let layout = super::discover_build_layout(input_path)?;
        let link_dir = if !out_dir_explicit && package_directory_input {
            layout.generated_crate_root.join("clif")
        } else {
            out_dir.to_path_buf()
        };
        return Ok((link_dir, layout.binary_name().to_owned()));
    }
    let stem = input_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .unwrap_or("out")
        .to_owned();
    Ok((out_dir.to_path_buf(), stem))
}

/// Command-local layout discovery, including relocation for manifestless files.
#[cfg(any(
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-c",
    feature = "hir-python",
    feature = "mir-wasm"
))]
pub(super) use build_layout::discover_build_layout;

/// Report an internal compiler-output mismatch and terminate with the software-error class.
///
/// The caller has received an output variant that its selected build route cannot consume; this
/// is not a source diagnostic. Prints `message` to stderr and does not return or unwind.
fn fail(message: &str) -> ! {
    eprintln!("{message}");
    crate::exit_status::exit_software();
}

/// Print the compilation-failure summary and terminate after diagnostics were reported.
///
/// The caller must print `diagnostics` first; this function does not render them again. Error
/// diagnostics determine the exit class through `exit_status::exit_for_compile_failure`. An empty
/// slice, or one without a classified error, falls back to the source-data error class. It never
/// returns and does not unwind the caller's stack.
pub fn fail_compilation(diagnostics: &[radix::module::Diagnostic]) -> ! {
    eprintln!("compilation failed");
    crate::exit_status::exit_for_compile_failure(diagnostics);
}

/// Exit when a build target was requested but this `faber` binary lacks its feature.
///
/// Taking `Target` rather than a CLI spelling keeps the refusal's target name canonical, even
/// when the caller accepted an alias. Rendering and the unavailable exit class belong to the gate.
#[cfg(any(
    not(feature = "hir-fhir"),
    not(feature = "mir-wasm"),
    not(feature = "mir-metal"),
    not(feature = "hir-go"),
    not(feature = "hir-python"),
))]
fn exit_target_feature_unavailable(target: Target) -> ! {
    super::target_gate::exit_target_not_in_this_build(target)
}

/// Refuse a MIR package operation when this binary has no runner integration.
///
/// Prints rebuild guidance to stderr and terminates with the unavailable exit class.
#[cfg(not(feature = "run"))]
fn exit_runner_feature_unavailable() -> ! {
    eprintln!(
        "error: MIR package commands are not available in this faber build; rebuild with feature `runner`"
    );
    crate::exit_status::exit_unavailable();
}

/// Render one fatal diagnostic to stderr and terminate using its exit classification.
///
/// Uncoded I/O diagnostics use the plain renderer. Diagnostics carrying all of `path`, `base`,
/// and `artifact` retain their own message and optional display label; otherwise coded I/O uses
/// the plain renderer and non-I/O uses the message alone. No locale pack is consulted here.
/// Severity is not a success test: callers must invoke this only for a failure. It never returns
/// and does not unwind the caller's stack.
pub fn fail_with_diagnostic(diag: &radix::module::Diagnostic) -> ! {
    let has_path_context = ["path", "base", "artifact"]
        .iter()
        .all(|name| diag.args.iter().any(|arg| arg.name == *name));
    if diag.phase == radix::module::diagnostics::DiagnosticPhase::Io && diag.code.is_none() {
        eprintln!("{}", radix::module::diagnostics::render_plain(diag));
    } else if has_path_context {
        if let Some(label) = diag.display_label() {
            eprintln!("error[{label}]: {}", diag.message);
        } else {
            eprintln!("error: {}", diag.message);
        }
    } else if diag.phase == radix::module::diagnostics::DiagnosticPhase::Io {
        eprintln!("{}", radix::module::diagnostics::render_plain(diag));
    } else {
        eprintln!("error: {}", diag.message);
    }
    crate::exit_status::exit_for_diagnostic(diag);
}

/// Report a fatal diagnostic batch in normal mode and append a summary.
///
/// Uses the same rendering and exit-classification policy as `report_diagnostics_and_exit_mode`,
/// with `DiagnosticMode::Normal`.
fn report_diagnostics_and_exit(
    diagnostics: &[radix::module::Diagnostic],
    locale_pack: Option<&radix::module::locale::LocalePack>,
    message: &str,
) -> ! {
    crate::postprocess::print_diagnostics(diagnostics, DiagnosticMode::Normal, locale_pack);
    eprintln!("{message}");
    crate::exit_status::exit_for_diagnostics(diagnostics);
}

/// Print a fatal diagnostic batch and summary to stderr, then terminate without unwinding.
///
/// `mode` selects normal or expanded rendering through `crate::postprocess::print_diagnostics`.
/// `locale_pack` is the diagnostic-message pack, not a reader-language override; `None` selects
/// the renderer's built-in messages. Rendering failure terminates with the software-error class
/// before the summary. Otherwise `message` is printed even for an empty diagnostic slice, and
/// error diagnostics determine the exit class; an empty or warning-only slice uses the generic
/// failure class. Callers must already have decided that the operation failed.
pub fn report_diagnostics_and_exit_mode(
    diagnostics: &[radix::module::Diagnostic],
    locale_pack: Option<&radix::module::locale::LocalePack>,
    message: &str,
    mode: DiagnosticMode,
) -> ! {
    crate::postprocess::print_diagnostics(diagnostics, mode, locale_pack);
    eprintln!("{message}");
    crate::exit_status::exit_for_diagnostics(diagnostics);
}

/// Build the requested source input and print the resulting artifact path to stdout.
///
/// Resolves `command.input` against package policy: an explicit target wins over the manifest,
/// then `use_package_compiler_for_build` chooses package or module compilation. A manifest is
/// still read when the target is explicit. The selected target must be compiled into this binary;
/// EVM is refused because it is an emit-only route. Single-file input `-` is read from stdin and
/// compiled in memory. Reader and diagnostic locales are resolved separately, and the warning
/// policy is installed before compilation. `safe` is combined with the manifest setting to select
/// the default kernel tier.
///
/// Package artifact routes may write MIR/FHIR images or one linked Wasm binary; source-target builders
/// may assemble multi-file projects and run their toolchain. Rust package builds emit a generated
/// crate plus dependency crates and hold a build lock through Cargo invocation. When `-o` is
/// explicit, the completed Rust artifact is also copied there while generated sources and Cargo's
/// original output remain under the package's `target/` tree. A non-package Rust input also uses
/// Cargo when its analyzed runtime plan requires a generated crate. Other outputs are postprocessed
/// and written as one file, except native `clif` objects, which are linked into an executable.
/// Success therefore promises the selected route's artifact, not necessarily an executable.
/// Output-directory overrides are interpreted by the selected builder, not uniformly by this
/// dispatcher.
///
/// `format` and `linter` request postprocessing on routes that support it; they do not change
/// semantic analysis. Optional postprocessing failures warn and retain the last successful text.
/// The handler does not run the resulting program. Returning normally means the artifact path
/// was printed, not that an emitted image/source file was linked or is runnable on this host.
///
/// # Failures
///
/// Compilation and required build-tool failures print diagnostics and terminate the process.
/// Invalid command shapes use the usage class, missing features the unavailable class, and direct
/// output-write failures the cannot-create class. An unexpected Cranelift output variant is an
/// internal software error. Generated files can remain after any later compilation/tool failure.
pub fn cmd_build(
    command: radix::services::BuildCommand,
    format: bool,
    linter: bool,
    safe: bool,
    deterministic: bool,
    no_package: bool,
) {
    let setup = resolve_build_setup(&command, no_package);
    let (config, locale_pack) = resolve_build_config(&command, &setup, safe, deterministic);
    let context = BuildContext {
        command: &command,
        config: &config,
        locale_pack: locale_pack.as_ref(),
        input_path: &setup.input_path,
        target: setup.target,
        is_package: setup.is_package,
        postprocess: BuildPostprocess { format, linter },
    };

    if let Some(route) = package_build_route(context.is_package, context.target) {
        match route {
            PackageBuildRoute::Scena => build_scena_artifact(&context),
            PackageBuildRoute::Fhir => build_fhir_package(&context),
            PackageBuildRoute::Wasm => build_wasm_package(&context),
            PackageBuildRoute::Metal => build_metal_text_package(&context),
            PackageBuildRoute::TypeScript => build_typescript_package(&context),
            PackageBuildRoute::Go => build_go_package(&context),
            PackageBuildRoute::C => build_c_package(&context),
            PackageBuildRoute::Python => build_python_package(&context),
        }
        return;
    }

    let stdin_source = if !context.is_package && command.input == "-" {
        let mut source = String::new();
        if let Err(err) = std::io::Read::read_to_string(&mut std::io::stdin(), &mut source) {
            eprintln!("error: failed to read stdin: {err}");
            crate::exit_status::exit_no_input();
        }
        Some(source)
    } else {
        None
    };
    let source_admitted = !context.is_package
        && (stdin_source.is_some() || std::fs::read_to_string(context.input_path).is_ok());
    if source_admitted {
        // The standalone compiler resolves imports through the shared module resolver. Wait until
        // the target and input are admitted (including a successful stdin/file read) before the
        // embedded runtime's full table can be materialized.
        crate::library::configure_embedded_library_home_if_unset();
    }
    let result = if context.is_package {
        package_compile_result(&config, context.input_path, context.target, &[])
    } else {
        let compiler = radix::module::Compiler::new(config.clone());
        let compile_path = |path: &Path| {
            standalone_linked_compile_result(&config, path)
                .unwrap_or_else(|| compiler.compile(path))
        };
        match stdin_source.as_deref() {
            Some(source) => compiler.compile_str("<stdin>", source),
            None if setup.no_package => {
                let scratch = tempfile::Builder::new()
                    .prefix("faber-build-single-")
                    .tempdir()
                    .unwrap_or_else(|error| {
                        eprintln!("error: could not create build scratch directory: {error}");
                        crate::exit_status::exit_cant_create();
                    });
                let staged =
                    match super::stage_no_package_source(context.input_path, scratch.path()) {
                        Ok(staged) => staged,
                        Err(diag) => {
                            drop(scratch);
                            fail_with_diagnostic(&diag);
                        }
                    };
                let mut compiled = compile_path(&staged);
                super::remap_staged_diagnostic_paths(
                    &mut compiled.diagnostics,
                    &staged,
                    context.input_path,
                );
                drop(scratch);
                compiled
            }
            None => compile_path(context.input_path),
        }
    };

    crate::postprocess::print_diagnostics(
        &result.diagnostics,
        command.diagnostic_mode,
        context.locale_pack,
    );

    let Some(output) = result.output else {
        fail_compilation(&result.diagnostics);
    };

    match output_build_route(context.is_package, context.target) {
        OutputBuildRoute::Clif => build_clif_output(&context, output),
        OutputBuildRoute::PackageRust => {
            build_package_rust_output(&context, output, setup.host_worker_count);
        }
        OutputBuildRoute::SingleFileRust => {
            if let Some(code) =
                build_single_file_rust_output(&context, output, stdin_source.as_deref())
            {
                write_emitted_code(&context, &code);
            }
        }
        OutputBuildRoute::EmittedFile => write_emitted_output(&context, output),
    }
}

/// Build inputs resolved before semantic analysis.
struct BuildSetup {
    no_package: bool,
    target: Target,
    is_package: bool,
    input_path: PathBuf,
    host_worker_count: Option<radix::module::driver::HostWorkerCount>,
}

/// Resolve the build's input shape, target, feature availability, and worker policy.
///
/// Invalid command shapes terminate with the usage class, an unavailable target with the
/// unavailable class, and an invalid interpreter recipe with its diagnostic. The returned
/// layout is not proof that the selected backend can build the input.
fn resolve_build_setup(command: &radix::services::BuildCommand, no_package: bool) -> BuildSetup {
    if let Some(message) = locale_without_package_error(
        command.locale.as_deref(),
        std::slice::from_ref(&command.input),
        command.package,
    ) {
        eprintln!("error: {message}");
        crate::exit_status::exit_usage();
    }

    if let Some(message) = diagnostics_locale_without_package_error(
        command.diagnostics_locale.as_deref(),
        std::slice::from_ref(&command.input),
        command.package,
    ) {
        eprintln!("error: {message}");
        crate::exit_status::exit_usage();
    }

    let raw_input_path = PathBuf::from(&command.input);
    if no_package
        && (raw_input_path.is_dir()
            || raw_input_path
                .file_name()
                .is_some_and(|name| name == MANIFEST_FILE))
    {
        eprintln!(
            "error: `build --no-package` requires a single source file, not a package directory or manifest"
        );
        crate::exit_status::exit_usage();
    }
    let target = if no_package {
        command.target
    } else {
        resolve_build_target(command, &raw_input_path)
    };
    if !super::target_gate::target_compiled_in(target) {
        super::target_gate::exit_target_not_in_this_build(target);
    }
    if let Some(requirement) = super::target_recipe::interpreter_requirement(target.as_str()) {
        if let Err(diagnostic) = super::python_version::check_interpreter_requirement(&requirement)
        {
            fail_with_diagnostic(&diagnostic);
        }
    }
    if target == Target::AirStableHlo {
        eprintln!(
            "error: stablehlo is an emit-only target; use faber emit --target stablehlo, not build"
        );
        crate::exit_status::exit_usage();
    }
    let host_worker_count = if emitted_host_target(target) {
        let workers = if no_package {
            command.threads.and_then(std::num::NonZeroU32::new)
        } else {
            match super::resolve_emitted_host_threads(command.threads, &raw_input_path) {
                Ok(workers) => workers,
                Err(diag) => fail_with_diagnostic(&diag),
            }
        };
        Some(workers.map_or(
            radix::module::driver::HostWorkerCount::RuntimeDefault,
            radix::module::driver::HostWorkerCount::Fixed,
        ))
    } else {
        if command.threads.is_some() {
            eprintln!(
                "error: `build --threads` is valid only for emitted host targets `python`, `c`, `swift`, `go`, `ts` or `rust`"
            );
            crate::exit_status::exit_usage();
        }
        None
    };
    let is_package = !no_package
        && use_package_compiler_for_build_with_locale(
            target,
            &raw_input_path,
            command.package,
            command.locale.as_deref(),
        );
    let input_path = if is_package {
        super::absolutize_path(&raw_input_path)
    } else {
        raw_input_path
    };
    BuildSetup {
        no_package,
        target,
        is_package,
        input_path,
        host_worker_count,
    }
}

/// Resolve the compiler configuration shared by every build route.
///
/// Policy, kernel, deterministic, device, and host-worker selections are merged here so route
/// helpers only consume the finished config. A malformed policy or locale selection terminates
/// through its structured diagnostic.
fn resolve_build_config(
    command: &radix::services::BuildCommand,
    setup: &BuildSetup,
    safe: bool,
    deterministic: bool,
) -> (
    radix::module::Config,
    Option<radix::module::locale::LocalePack>,
) {
    let target = setup.target;
    let input_path = &setup.input_path;
    let diagnostic_policy = if setup.no_package {
        command.diagnostic_policy.clone()
    } else {
        match super::resolve_diagnostic_policy(&command.diagnostic_policy, input_path) {
            Ok(policy) => policy,
            Err(diag) => {
                let diag = super::attach_path_diagnostic_context(diag);
                fail_with_diagnostic(&diag)
            }
        }
    };
    let safe = if setup.no_package {
        safe
    } else {
        super::resolve_safe_kernels(safe, input_path)
    };
    let deterministic = if setup.no_package {
        deterministic
    } else {
        super::resolve_deterministic_kernels(deterministic, input_path)
    };
    let (config, locale_pack) = if setup.is_package {
        match config_with_locale(
            target,
            input_path,
            command.locale.as_deref(),
            command.diagnostics_locale.as_deref(),
        ) {
            Ok((config, locale_pack)) => (
                config.with_diagnostic_policy(diagnostic_policy),
                locale_pack,
            ),
            Err(diag) => {
                let diag = super::attach_path_diagnostic_context(diag);
                fail_with_diagnostic(&diag)
            }
        }
    } else if command.locale.is_some() || command.diagnostics_locale.is_some() {
        let resolved = if setup.no_package {
            super::locale::no_package_config_with_locale(
                target,
                command.locale.as_deref(),
                command.diagnostics_locale.as_deref(),
            )
        } else {
            super::locale::single_file_build_config_with_locale(
                target,
                input_path,
                command.locale.as_deref(),
                command.diagnostics_locale.as_deref(),
            )
        };
        match resolved {
            Ok((config, locale_pack)) => (
                config.with_diagnostic_policy(diagnostic_policy),
                locale_pack,
            ),
            Err(diag) => {
                let diag = super::attach_path_diagnostic_context(diag);
                fail_with_diagnostic(&diag)
            }
        }
    } else {
        let config = match super::locale::default_config_with_locale(target) {
            Ok(config) => config.with_diagnostic_policy(diagnostic_policy),
            Err(diag) => fail_with_diagnostic(&diag),
        };
        let locale_pack = config.locale_pack.clone();
        (config, locale_pack)
    };
    let config = config.with_device_mode(command.device_mode);
    let config = if safe {
        config.with_safe_kernels()
    } else {
        config
    };
    let config = if deterministic {
        config.with_deterministic_kernels()
    } else {
        config
    };
    let config = match setup.host_worker_count {
        Some(count) => config.with_host_worker_count(count),
        None => config,
    };
    (config, locale_pack)
}

/// Resolved inputs shared by the build route helpers.
struct BuildContext<'a> {
    command: &'a radix::services::BuildCommand,
    config: &'a radix::module::Config,
    locale_pack: Option<&'a radix::module::locale::LocalePack>,
    input_path: &'a Path,
    target: Target,
    is_package: bool,
    postprocess: BuildPostprocess,
}

/// Postprocessing requests carried by a build route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BuildPostprocess {
    format: bool,
    linter: bool,
}

/// Package artifact routes selected before semantic compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackageBuildRoute {
    Scena,
    Fhir,
    Wasm,
    Metal,
    TypeScript,
    Go,
    C,
    Python,
}

/// Select the package artifact route for a target, or `None` for an ordinary output route.
///
/// Only the targets listed here have a package artifact builder; every other target takes the
/// ordinary output route. It selects a route, not feature availability or program acceptance; the
/// product feature gate and each builder remain separate checks.
fn package_build_route(is_package: bool, target: Target) -> Option<PackageBuildRoute> {
    if !is_package {
        return None;
    }
    if target == Target::MirScena {
        Some(PackageBuildRoute::Scena)
    } else if target == Target::HirFhir {
        Some(PackageBuildRoute::Fhir)
    } else if target == Target::MirWasm {
        Some(PackageBuildRoute::Wasm)
    } else if target == Target::MirMetal {
        Some(PackageBuildRoute::Metal)
    } else if target == Target::HirTypeScript {
        Some(PackageBuildRoute::TypeScript)
    } else if target == Target::HirGo {
        Some(PackageBuildRoute::Go)
    } else if target == Target::HirC {
        Some(PackageBuildRoute::C)
    } else if target == Target::HirPython {
        Some(PackageBuildRoute::Python)
    } else {
        None
    }
}

/// Output routes selected after semantic compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputBuildRoute {
    Clif,
    PackageRust,
    SingleFileRust,
    EmittedFile,
}

/// Select the artifact route for a compiled output.
///
/// Only `clif` and Rust have dedicated output builders; every other target writes one emitted
/// file. The route does not prove that the output variant matches the target.
fn output_build_route(is_package: bool, target: Target) -> OutputBuildRoute {
    if target == Target::MirClif {
        OutputBuildRoute::Clif
    } else if target == Target::HirRust {
        if is_package {
            OutputBuildRoute::PackageRust
        } else {
            OutputBuildRoute::SingleFileRust
        }
    } else {
        OutputBuildRoute::EmittedFile
    }
}

fn build_scena_artifact(_context: &BuildContext) {
    #[cfg(feature = "run")]
    {
        let artifact = match radix::program::mir::build_package_mir_artifact(
            _context.config,
            _context.input_path,
            &[],
            &super::mir::faber_mir_seams(),
        ) {
            Ok(artifact) => artifact,
            Err(diagnostics) => report_diagnostics_and_exit_mode(
                &diagnostics,
                _context.locale_pack,
                "scena artifact build failed",
                _context.command.diagnostic_mode,
            ),
        };
        println!("{}", artifact.manifest_path.display());
    }
}

fn build_fhir_package(context: &BuildContext) {
    #[cfg(not(feature = "hir-fhir"))]
    exit_target_feature_unavailable(context.target);
    #[cfg(feature = "hir-fhir")]
    {
        let artifact = match radix::program::fhir::build_package_fhir(
            context.config,
            context.input_path,
            &super::faber_analysis_seams(),
        ) {
            Ok(artifact) => artifact,
            Err(diagnostics) => report_diagnostics_and_exit_mode(
                &diagnostics,
                context.locale_pack,
                "fhir package build failed",
                context.command.diagnostic_mode,
            ),
        };
        println!("{}", artifact.root.display());
    }
}

// Package Wasm builds emit one linked, instantiable `.wasm` binary for the
// whole package and print its path. The merged package-MIR consumer links
// sibling and Norma library bodies, so cross-module calls and exports
// resolve inside the artifact; only `faber_rt_v1` host rows stay imports.
// The target spelling stays `wasm-text`; binary encoding is in-tree.
fn build_wasm_package(context: &BuildContext) {
    #[cfg(not(feature = "mir-wasm"))]
    exit_target_feature_unavailable(context.target);
    #[cfg(feature = "mir-wasm")]
    {
        let output_dir = match discover_build_layout(context.input_path, &context.command.out_dir) {
            Ok(layout) => layout.cargo_target_dir.join("faber").join("wasm"),
            Err(d) => fail_with_diagnostic(&d),
        };
        let options = radix::program::wasm::PackageWasmOptions::new(output_dir);
        let build = match radix::program::wasm::build_package_wasm_binary(
            context.config,
            context.input_path,
            &options,
            &super::mir::faber_mir_seams(),
        ) {
            Ok(build) => build,
            Err(diagnostics) => report_diagnostics_and_exit_mode(
                &diagnostics,
                context.locale_pack,
                "wasm package build failed",
                context.command.diagnostic_mode,
            ),
        };
        crate::postprocess::print_diagnostics(
            &build.diagnostics,
            context.command.diagnostic_mode,
            context.locale_pack,
        );
        println!("{}", build.binary_path.display());
    }
}

// `.fab` metal-text builds use the package lane. The interpreted
// merged consumer instantiates library imports so concrete imported device
// kernels join the device program KIR lowers; the single-file lane has no
// registrations and fails the empty-kernels gate.
fn build_metal_text_package(context: &BuildContext) {
    #[cfg(not(feature = "mir-metal"))]
    exit_target_feature_unavailable(Target::MirMetal);
    #[cfg(feature = "mir-metal")]
    {
        let code = match compile_package_metal_text(context.config, context.input_path) {
            Ok(code) => code,
            Err(diagnostics) => report_diagnostics_and_exit_mode(
                &diagnostics,
                context.locale_pack,
                "metal-text package build failed",
                context.command.diagnostic_mode,
            ),
        };
        write_emitted_code(context, &code);
    }
}

// Browser products use the TypeScript target and a separate product build
// path.
fn build_typescript_package(_context: &BuildContext) {
    #[cfg(feature = "hir-ts")]
    {
        let layout = match discover_build_layout(_context.input_path, &_context.command.out_dir) {
            Ok(l) => l,
            Err(d) => fail_with_diagnostic(&d),
        };
        if layout.manifest_path.exists() {
            let manifest = read_manifest(&layout.manifest_path)
                .unwrap_or_else(|diag| fail_with_diagnostic(&diag));
            if let Some(product) = manifest.product.as_ref() {
                match super::build_browser_product_with_postprocess(
                    _context.config,
                    _context.input_path,
                    product,
                    _context.postprocess.format,
                    _context.postprocess.linter,
                ) {
                    Ok(build) => {
                        println!("{}", build.esm_entry.display());
                        return;
                    }
                    Err(diag) => fail_with_diagnostic(&diag),
                }
            }
        }
        // Otherwise the package is a Node program: write a self-contained
        // project under target/faber/ts, compile it with the backend recipe
        // and print the launcher.
        match super::ts_build::build_ts_program(_context.config, _context.input_path, &layout) {
            Ok(program) => {
                println!("{}", program.launcher.display());
            }
            Err(diagnostics) => super::build_recipe::report_and_exit_mode(
                &diagnostics,
                _context.locale_pack,
                _context.command.diagnostic_mode,
            ),
        }
    }
}

// Package Go builds write target/faber/go (module, vendored runtime) and
// run the backend recipe's build command. The multi-module file collection
// travels inside the compile result itself.
fn build_go_package(_context: &BuildContext) {
    #[cfg(feature = "hir-go")]
    {
        let layout = match discover_build_layout(_context.input_path, &_context.command.out_dir) {
            Ok(l) => l,
            Err(d) => fail_with_diagnostic(&d),
        };
        match super::go_build::go_program::build_go_program(
            _context.config,
            _context.input_path,
            &layout,
            _context.postprocess.format,
            _context.postprocess.linter,
            _context.locale_pack,
            _context.command.diagnostic_mode,
        ) {
            Ok(program) => {
                println!("{}", program.binary.display());
            }
            Err(failure) => failure.exit(_context.locale_pack, _context.command.diagnostic_mode),
        }
    }
}

// C builds need the complete module set and embedded header-only runtime at the link
// step; the generic single-output path below cannot supply sibling translation units.
fn build_c_package(context: &BuildContext) {
    #[cfg(not(feature = "hir-c"))]
    super::target_gate::exit_target_not_in_this_build(context.target);
    #[cfg(feature = "hir-c")]
    {
        let layout = match discover_build_layout(context.input_path, &context.command.out_dir) {
            Ok(l) => l,
            Err(d) => fail_with_diagnostic(&d),
        };
        match super::c_build::build_c_program(
            context.config,
            context.input_path,
            &layout,
            context.command.release,
            context.locale_pack,
            context.command.diagnostic_mode,
        ) {
            Ok(program) => {
                println!("{}", program.binary.display());
            }
            Err(failure) => failure.exit(context.locale_pack, context.command.diagnostic_mode),
        }
    }
}

// Package Python builds write target/faber/python: the entry main.py
// plus every sibling unit as its own importable module file (imports
// spelled by the per-unit emitter), and print the entry. An explicit
// --out-dir relocates the module set. No backend recipe runs: python3
// executes the entry directly.
fn build_python_package(context: &BuildContext) {
    #[cfg(not(feature = "hir-python"))]
    exit_target_feature_unavailable(context.target);
    #[cfg(feature = "hir-python")]
    {
        let layout = match discover_build_layout(context.input_path, &context.command.out_dir) {
            Ok(l) => l,
            Err(d) => fail_with_diagnostic(&d),
        };
        match super::python_build::build_python_program(
            context.config,
            context.input_path,
            &layout,
            &context.command.out_dir,
            context.postprocess.format,
            context.postprocess.linter,
            context.locale_pack,
            context.command.diagnostic_mode,
        ) {
            Ok(entry) => {
                println!("{}", entry.display());
            }
            Err(diagnostics) => super::build_recipe::report_and_exit_mode(
                &diagnostics,
                context.locale_pack,
                context.command.diagnostic_mode,
            ),
        }
    }
}

// Native `clif` builds: the compiler emits an object, Faber links it
// against the runtime archive with the system C linker.
fn build_clif_output(_context: &BuildContext, _output: radix::module::Output) {
    #[cfg(feature = "mir-clif")]
    {
        let radix::module::Output::ClifObject(object) = _output else {
            fail("clif compilation produced no object");
        };
        let _build_lock = if _context.is_package {
            let layout = match super::discover_build_layout(_context.input_path) {
                Ok(layout) => layout,
                Err(diagnostic) => fail_with_diagnostic(&diagnostic),
            };
            Some(
                match super::build_lock::lock_generated_crate_build(&layout) {
                    Ok(lock) => lock,
                    Err(diagnostic) => fail_with_diagnostic(&diagnostic),
                },
            )
        } else {
            None
        };
        let (link_dir, stem) = match clif_link_destination(
            _context.input_path,
            &_context.command.out_dir,
            _context.command.out_dir_explicit,
            _context.is_package,
        ) {
            Ok(destination) => destination,
            Err(diagnostic) => fail_with_diagnostic(&diagnostic),
        };
        match super::clif_build::link_executable(&object.bytes, &link_dir, &stem) {
            Ok(path) => println!("{}", path.display()),
            Err(diagnostic) => fail_with_diagnostic(&diagnostic),
        }
    }
}

// Package Rust builds own a generated crate under target/faber/ and let
// Cargo place artifacts in sibling debug/release directories.
fn build_package_rust_output(
    _context: &BuildContext,
    _output: radix::module::Output,
    _host_worker_count: Option<radix::module::driver::HostWorkerCount>,
) {
    #[cfg(feature = "hir-rust")]
    {
        let layout = match discover_build_layout(_context.input_path, &_context.command.out_dir) {
            Ok(l) => l,
            Err(d) => fail_with_diagnostic(&d),
        };
        // The per-package advisory lock spans the full emit + cargo
        // sequence (library crates, generated crate snapshot, Cargo invocation)
        // so concurrent builds of this package cannot interleave files from
        // different runtime plans. Dropped when the block ends.
        let _build_lock = match super::build_lock::lock_generated_crate_build(&layout) {
            Ok(lock) => lock,
            Err(d) => fail_with_diagnostic(&d),
        };
        let meta = if layout.manifest_path.exists() {
            read_manifest(&layout.manifest_path).ok()
        } else {
            None
        };
        let mut runtime_plan = match radix::program::emit::package_rust_runtime_plan(
            _context.config,
            _context.input_path,
            &super::faber_analysis_seams(),
            super::rust_runtime_plan_for_package,
        ) {
            Ok(plan) => plan,
            Err(diagnostics) => report_diagnostics_and_exit_mode(
                &diagnostics,
                _context.locale_pack,
                "runtime plan failed",
                _context.command.diagnostic_mode,
            ),
        };
        if let Some(diagnostic) =
            package_host_selection_diagnostic(&runtime_plan, &layout.manifest_path)
        {
            report_diagnostics_and_exit_mode(
                &[diagnostic],
                _context.locale_pack,
                "runtime plan failed",
                _context.command.diagnostic_mode,
            );
        }
        // Emit native-binding library crates before the application crate links them.
        match super::library_link::emit_linked_library_crates(
            &layout.package_root,
            &layout,
            _host_worker_count,
        ) {
            Ok(linked) => {
                runtime_plan.library_path_deps = linked
                    .into_iter()
                    .map(|lib| (lib.crate_name, lib.crate_root))
                    .collect();
            }
            Err(diagnostics) => report_diagnostics_and_exit_mode(
                &diagnostics,
                _context.locale_pack,
                "library dependency graph failed",
                _context.command.diagnostic_mode,
            ),
        }
        let package_code = crate::postprocess::postprocess_code(
            radix::services::output_code(_output),
            _context.target,
            _context.postprocess.format,
            _context.postprocess.linter,
        );
        let binary_path = emit_crate_and_build(
            &layout,
            &package_code,
            meta.as_ref(),
            &runtime_plan,
            _context.command.release,
        );
        let artifact_path = if _context.command.out_dir_explicit {
            match copy_package_rust_artifact(&binary_path, &_context.command.out_dir) {
                Ok(path) => path,
                Err(diagnostic) => fail_with_diagnostic(&diagnostic),
            }
        } else {
            binary_path
        };
        println!("{}", artifact_path.display());
    }
}

// Single-file Rust builds that need the `faber` runtime / tokio (from HIR facts,
// not emitted-text sniffing) emit a generated Cargo crate under
// `target/faber/`. Programs without those deps keep the bare `.rs` path.
fn build_single_file_rust_output(
    _context: &BuildContext,
    _output: radix::module::Output,
    _stdin_source: Option<&str>,
) -> Option<String> {
    #[cfg(feature = "hir-rust")]
    {
        let code = radix::services::output_code(_output);
        match single_file_rust_runtime_plan(_context.config, _context.input_path, _stdin_source) {
            Ok(plan) if plan.requires_generated_crate() => {
                let package_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                let stem = _context
                    .input_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("faber_out");
                let layout =
                    radix::program::discovery::BuildLayout::from_package_root(&package_root, stem);
                // Same per-package lock as package builds: the emit + cargo
                // sequence shares `target/faber/` under the current directory.
                let _build_lock = match super::build_lock::lock_generated_crate_build(&layout) {
                    Ok(lock) => lock,
                    Err(d) => fail_with_diagnostic(&d),
                };
                let generated_code = crate::postprocess::postprocess_code(
                    code.clone(),
                    _context.target,
                    _context.postprocess.format,
                    _context.postprocess.linter,
                );
                let binary_path = emit_crate_and_build(
                    &layout,
                    &generated_code,
                    None,
                    &plan,
                    _context.command.release,
                );
                println!("{}", binary_path.display());
                None
            }
            Ok(_) => Some(code),
            Err(diagnostics) => report_diagnostics_and_exit_mode(
                &diagnostics,
                _context.locale_pack,
                "runtime plan failed",
                _context.command.diagnostic_mode,
            ),
        }
    }
    #[cfg(not(feature = "hir-rust"))]
    {
        Some(radix::services::output_code(_output))
    }
}

/// Write a compiled output as one emitted file on a target without a dedicated builder.
fn write_emitted_output(context: &BuildContext, output: radix::module::Output) {
    let code = radix::services::output_code(output);
    write_emitted_code(context, &code);
}

/// Postprocess and write already-emitted code to the target's output path, then print it.
fn write_emitted_code(context: &BuildContext, code: &str) {
    let output_path = radix::services::build_output_path(
        &context.command.out_dir,
        context.input_path,
        context.target,
        context.is_package,
    );
    let code = crate::postprocess::postprocess_code(
        code.to_owned(),
        context.target,
        context.postprocess.format,
        context.postprocess.linter,
    );
    write_output_file(&output_path, code.as_bytes());
    println!("{}", output_path.display());
}

/// Write a generated Rust crate and build its binary or library artifact with Cargo.
///
/// Callers hold the layout's build lock across this operation so crate files and the runtime
/// plan cannot be interleaved with another build. `code` is already postprocessed; `meta == None`
/// omits optional manifest metadata. `plan.is_library_crate()` selects the library invocation and
/// `release` selects the build profile. Returns the builder's artifact path, which need not name
/// a binary. Emission or Cargo failures are reported and terminate the process.
#[cfg(feature = "hir-rust")]
fn emit_crate_and_build(
    layout: &radix::program::discovery::BuildLayout,
    code: &str,
    meta: Option<&FaberManifest>,
    plan: &super::RustRuntimePlan,
    release: bool,
) -> PathBuf {
    if let Err(d) = emit_generated_crate_with_runtime_plan(layout, code, meta, plan) {
        fail_with_diagnostic(&d);
    }
    let built = if plan.is_library_crate() {
        invoke_cargo_build_library(layout, release)
    } else {
        invoke_cargo_build(layout, release)
    };
    match built {
        Ok(path) => path,
        Err(d) => fail_with_diagnostic(&d),
    }
}

/// Copy a completed package Rust artifact to an explicitly selected output directory.
///
/// This accepts both executable and library artifact paths. Cargo's package-local artifact and
/// generated source tree are retained. If the requested destination is already the Cargo artifact,
/// no self-copy is attempted. The returned path is the destination that the CLI reports.
///
/// # Errors
///
/// Returns a diagnostic if the artifact has no filename, the output directory cannot be created,
/// or the artifact cannot be copied.
#[cfg(feature = "hir-rust")]
fn copy_package_rust_artifact(
    artifact_path: &Path,
    out_dir: &Path,
) -> Result<PathBuf, Box<radix::module::Diagnostic>> {
    let Some(file_name) = artifact_path.file_name() else {
        return Err(Box::new(crate::package_diagnostic_error(format!(
            "cannot publish Rust artifact without a filename: '{}'",
            artifact_path.display()
        ))));
    };
    let destination = out_dir.join(file_name);
    if crate::package::absolutize_path(artifact_path)
        == crate::package::absolutize_path(&destination)
    {
        return Ok(destination);
    }
    fs::create_dir_all(out_dir).map_err(|error| {
        Box::new(crate::package_diagnostic_error(format!(
            "failed to create Rust artifact output directory '{}': {error}",
            out_dir.display()
        )))
    })?;
    fs::copy(artifact_path, &destination).map_err(|error| {
        Box::new(crate::package_diagnostic_error(format!(
            "failed to copy Rust artifact '{}' to '{}': {error}",
            artifact_path.display(),
            destination.display()
        )))
    })?;
    Ok(destination)
}

/// Create parent directories and overwrite a single output file with `bytes`.
///
/// Writes directly rather than atomically; no rollback is attempted after a partial write.
/// Directory-creation and write failures print the affected path and terminate with the
/// cannot-create exit class rather than returning a compiler diagnostic.
fn write_output_file(output_path: &Path, bytes: &[u8]) {
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent).unwrap_or_else(|err| {
            eprintln!("error: failed to create '{}': {}", parent.display(), err);
            crate::exit_status::exit_cant_create();
        });
    }
    fs::write(output_path, bytes).unwrap_or_else(|err| {
        eprintln!(
            "error: failed to write '{}': {}",
            output_path.display(),
            err
        );
        crate::exit_status::exit_cant_create();
    });
}

/// Reads UTF-8 source from a regular input path, or accepts the already-read stdin source, and
/// uses matching prepared analysis so HIR and its type arena come from the same session. Runtime
/// and regex dependencies are collected from those facts rather than guessed from emitted text;
/// an async entry or any async function requests Tokio. No entry means a library crate. Host
/// selection, non-runtime routes, and library path dependencies are left empty on this non-package
/// route. Read and analysis failures return diagnostics without printing them or writing a crate.
#[cfg(feature = "hir-rust")]
fn single_file_rust_runtime_plan(
    config: &radix::module::Config,
    input_path: &Path,
    source_override: Option<&str>,
) -> Result<super::RustRuntimePlan, Vec<radix::module::Diagnostic>> {
    use radix::module::driver::Session;
    use radix::program::{analyze_prepared_program_name, analyze_prepared_program_path};
    use std::fs;

    let source = match source_override {
        Some(source) => source.to_owned(),
        None => fs::read_to_string(input_path).map_err(|err| {
            vec![crate::package_diagnostic_error(format!(
                "failed to read '{}': {err}",
                input_path.display()
            ))]
        })?,
    };
    let session = Session::new(config.clone());
    let analysis = if input_path == Path::new("-") {
        analyze_prepared_program_name(&session, "<stdin>", &source)
    } else {
        analyze_prepared_program_path(&session, input_path, &source)
    }?;
    let needs = radix_hir_rust::needs::collect_rust_needs(
        &analysis.hir,
        &analysis.types,
        std::collections::BTreeSet::new(),
        None,
    );
    let needs_tokio = analysis.hir.entry_is_async
        || analysis.hir.items.iter().any(
            |item| matches!(&item.kind, radix::module::hir::HirItemKind::Function(f) if f.is_async),
        );
    Ok(super::RustRuntimePlan {
        needs_faber: needs.needs_faber_runtime,
        needs_tokio,
        needs_regex: needs.needs_regex,
        host: None,
        non_runtime_routes: std::collections::BTreeSet::new(),
        library_path_deps: Vec::new(),
        // A file with no entry point cannot be a binary crate: build a library.
        crate_root: if analysis.hir.entry.is_none() {
            super::RustCrateRoot::Library
        } else {
            super::RustCrateRoot::Binary
        },
    })
}

/// Whether a compiler target is named by one of the emitted-host spellings in the CLI registry.
///
/// The registry supplies compiler identity and user-facing names; product feature names and
/// private target enum variants are deliberately not repeated here.
/// Whether the target is one of the emitters that bake a host worker count
/// into the generated program (`python`, `c`, `swift`, `go`, `ts`, `rust`). The build
/// and emit commands use this to gate their `--threads` flag.
pub fn emitted_host_target(target: Target) -> bool {
    ["python", "c", "swift", "go", "ts", "rust"]
        .into_iter()
        .any(|name| super::target_gate::target_for_cli_spelling(name) == Some(target))
}
fn resolve_build_target(command: &radix::services::BuildCommand, input_path: &Path) -> Target {
    // A declared `[build] target` wins over the default. An omitted one does not fall back to the
    // portable FHIR identity that checking uses: a binary package builds a native executable
    // through the default target. A library keeps its FHIR package image, because it has no
    // entry for an executable.
    let declared = match super::manifest_declared_build_target(input_path) {
        Ok(target) => target,
        Err(diag) => fail_with_diagnostic(&diag),
    };
    let is_library = match super::manifest_declares_library(input_path) {
        Ok(is_library) => is_library,
        Err(diag) => fail_with_diagnostic(&diag),
    };
    if command.target_explicit {
        return command.target;
    }
    match declared {
        Some(target) => target,
        None if is_library => Target::HirFhir,
        None => command.target,
    }
}

/// Recognize target-independent package shapes for semantic checking.
///
/// Existing directories, paths named `faber.toml`, and `.fab` paths qualify so checks can resolve
/// imports through the package loader. File existence is not required for the latter two shapes;
/// discovery reports missing inputs later. The argument wrapper, not this predicate, excludes
/// stdin, and the command caller handles forced package mode.
fn should_treat_as_package(path: &std::path::Path) -> bool {
    path.is_dir()
        || path.file_name().and_then(|name| name.to_str()) == Some(MANIFEST_FILE)
        || path.extension().is_some_and(|ext| ext == "fab")
}

/// Target-aware package routing shared by emission and explicit-target check probes.
///
/// `force_package`, an existing directory, or a path named `faber.toml` selects the package
/// compiler for any target. Otherwise only a `.fab` extension can qualify. Rust, package-image,
/// and selected MIR targets use package discovery even for a lone file so imports can participate
/// in graph analysis; Metal text emission needs the merged consumer's device registrations.
/// Other targets retain the module route unless the Cranelift import probe below accepts them.
/// This is a routing decision, not an inventory of implemented package artifact builders.
///
/// Cranelift uses the package-MIR object route when the file declares a non-kernel, non-`norma:`
/// import: an entry-only object cannot link sibling definitions. The probe uses the file's
/// frontmatter locale or the supplied locale and lexes once, scanning only top-level import
/// source strings; read and lexical failures return false. It does not perform import resolution.
/// C keeps its single-file emit/refusal route here; only the build predicate
/// widens it for linking.
///
/// Relative paths are interpreted against the current directory, not normalized here. Neither a
/// manifest name nor the extension-only cases require existence. A true result does not establish
/// valid input, successful discovery, or target availability; false does not establish invalid
/// input. The argument wrapper additionally excludes empty input and stdin. This predicate emits
/// no diagnostics, creates no files, and does not compile the source.
pub fn use_package_compiler(target: Target, path: &std::path::Path, force_package: bool) -> bool {
    use_package_compiler_with_locale(target, path, force_package, None)
}

pub fn use_package_compiler_with_locale(
    target: Target,
    path: &std::path::Path,
    force_package: bool,
    locale: Option<&str>,
) -> bool {
    if force_package {
        return true;
    }
    if path.is_dir() || path.file_name().and_then(|name| name.to_str()) == Some(MANIFEST_FILE) {
        return true;
    }
    if path.extension().is_some_and(|ext| ext == "fab")
        && matches!(
            target,
            Target::HirRust
                | Target::MirScena
                | Target::HirFhir
                | Target::MirWasm
                | Target::MirMetal
        )
    {
        return true;
    }
    if super::is_runnable_source_file(path) {
        // A lone file (`.fab` or extensionless script) that imports a sibling module is
        // package-shaped for the native `clif` lane: a single-file object carries no linked
        // sibling code, so the imported call would decline as CODEGEN001
        // (`external definition call`). The package emitter links the
        // import graph, the same route `faber run` already interprets such
        // files through. Files without such imports keep the single-file
        // route. The `c` target keeps its single-file emit route and its
        // named import refusal here; only `faber build` widens the rule
        // (`use_package_compiler_for_build`).
        if target == Target::MirClif
            && super::manifestless_file_declares_non_kernel_import_with_locale(path, locale)
        {
            return true;
        }
        // A `norma:` library import is package-shaped for `clif` as well: the package emitter
        // links the library's source bodies into the program, while the single-file route
        // leaves every library call a provider call, which the object declines.
        if target == Target::MirClif
            && super::manifestless_file_declares_norma_import_with_locale(path, locale)
        {
            return true;
        }
    }
    false
}

/// Build-only package routing: [`use_package_compiler`] plus the C, Go and
/// TypeScript builds' wider rule.
///
/// `faber build --target c`, `--target go` and `--target ts` send a lone
/// importing `.fab` to the package builder, because a build must link/compile
/// sibling modules: a single translation unit or emitted file carries no
/// sibling code. Emit and check keep the shared single-file route.
///
/// A `norma:` import widens the Go and TypeScript builds too: their package
/// builders carry the provider module and its namespace binding, which
/// single-file emission does not supply (a lone Go file imports `norma:time`
/// whole but emits only an undeclared namespace reference).
///
/// The extra cases use the same source-reading import probe as `clif`: kernel
/// imports alone do not widen the route, and probe failures do not become
/// diagnostics here. Paths follow the shared predicate's current-directory
/// policy; no directories or artifacts are created. Like the shared predicate,
/// a true result does not prove target availability or input validity. This
/// differs from semantic package detection, which admits `.fab` for any target.
pub fn use_package_compiler_for_build(
    target: Target,
    path: &std::path::Path,
    force_package: bool,
) -> bool {
    use_package_compiler_for_build_with_locale(target, path, force_package, None)
}

pub fn use_package_compiler_for_build_with_locale(
    target: Target,
    path: &std::path::Path,
    force_package: bool,
    locale: Option<&str>,
) -> bool {
    if use_package_compiler_with_locale(target, path, force_package, locale) {
        return true;
    }
    matches!(target, Target::HirC | Target::HirGo | Target::HirTypeScript)
        && path.extension().is_some_and(|ext| ext == "fab")
        && (super::manifestless_file_declares_non_kernel_import_with_locale(path, locale)
            || ((target == Target::HirTypeScript || target.as_str() == "go")
                && super::manifestless_file_declares_norma_import_with_locale(path, locale)))
}

/// Emit-specific routing that preserves the direct compiler lane for one import-free `.fab` input.
///
/// Rust retains package discovery for a lone file with any declared import, including selective
/// imports from sibling and `norma:` modules whose emitted `crate::...` paths need package module
/// assembly. FHIR and Wasm text retain their direct single-file lane. Metal text always takes the
/// package lane: its single-file route was the old Metal emitter's lane, and the merged consumer
/// is the one that joins imported concrete device registrations before emission.
/// Explicit `--package`, directories, and manifest inputs retain package routing. All other target
/// decisions continue through [`use_package_compiler_from_args`].
pub fn use_package_compiler_for_emit_from_args(
    target: Target,
    input: &[String],
    force_package: bool,
) -> bool {
    if !force_package && !input.is_empty() && input[0] != "-" {
        let path = super::absolutize_path(std::path::Path::new(&input[0]));
        let direct_file_target = matches!(target.as_str(), "rust" | "fhir" | "wasm-text");
        if direct_file_target
            && !path.is_dir()
            && path.extension().is_some_and(|extension| extension == "fab")
        {
            if target.as_str() != "rust" || !super::manifestless_file_declares_import(&path) {
                return false;
            }
        }
    }

    use_package_compiler_from_args(target, input, force_package)
}

/// CLI-argument variant of [`use_package_compiler`].
///
/// Empty `input` and a first argument of `-` return false even when `force_package` is true:
/// package discovery requires filesystem paths. Otherwise only `input[0]` is used, made absolute
/// against the product's resolution base, and passed to [`use_package_compiler`]. Additional
/// arguments are ignored. Filesystem probes and import-probe failures follow that predicate's
/// contract; this helper neither prints diagnostics nor validates the input list's arity.
pub fn use_package_compiler_from_args(
    target: Target,
    input: &[String],
    force_package: bool,
) -> bool {
    if input.is_empty() || input[0] == "-" {
        return false;
    }
    let path = super::absolutize_path(std::path::Path::new(&input[0]));
    use_package_compiler(target, &path, force_package)
}

/// Detect package-shaped arguments for checking independently of the selected target.
///
/// An empty list or first argument of `-` returns false, because stdin has no package discovery
/// path. Otherwise only the first argument is absolutized and tested: existing directories,
/// manifest names, and `.fab` extensions qualify. The latter two do not require an existing file.
/// Extra arguments are ignored, and forced package mode must be handled by the caller. This
/// predicate reports no diagnostics and does not prove that discovery or checking will succeed.
pub fn should_treat_as_package_from_args(input: &[String]) -> bool {
    if input.is_empty() || input[0] == "-" {
        return false;
    }
    let path = super::absolutize_path(std::path::Path::new(&input[0]));
    should_treat_as_package(&path)
}

/// Command-layer hook for the `check --target T` refusal step.
///
/// The callback receives the selected target, original check command, absolute input path, and
/// optional diagnostic-message pack (`None` uses built-in messages). It must report and terminate
/// on target refusal, and return only when its probe succeeds. The product callback compiles or
/// prepares the target route but discards its returned output; it does not link/run a finished
/// program. Discarding that output does not undo compiler-side writes: the Wasm package route
/// still emits module files. C file checks follow emit routing rather than the wider C build route.
///
/// `cmd_check_package` invokes this only after analysis and requested lowering/advice succeed,
/// before printing `ok`, and only for an explicit or qualifying manifest-declared target. Keeping
/// printing and termination in the callback avoids making compiler analysis own CLI exit policy.
/// Shared kernel-execution policy flags threaded from CLI commands into compiler configs.
#[derive(Debug, Clone, Copy, Default)]
pub struct KernelPolicy {
    /// Device compilation mode (`explicit` vs `automatic`).
    pub device_mode: radix::module::driver::DeviceMode,
    /// Require the safe kernel tier (merged with manifest `[kernel].safe` when a path is present).
    pub safe: bool,
    /// Require deterministic kernel lowering (merged with manifest `[kernel].deterministic`).
    pub deterministic: bool,
    /// Native routine provider override.
    pub providers: Option<super::ProvidersChoice>,
}

impl KernelPolicy {
    /// Apply device mode, safe-kernel policy, and deterministic-kernel policy to `config`.
    pub fn apply(
        self,
        config: radix::module::Config,
        input_path: Option<&Path>,
    ) -> radix::module::Config {
        let safe = match input_path {
            Some(path) => super::resolve_safe_kernels(self.safe, path),
            None => self.safe,
        };
        let deterministic = match input_path {
            Some(path) => super::resolve_deterministic_kernels(self.deterministic, path),
            None => self.deterministic,
        };
        let mut config = config.with_device_mode(self.device_mode);
        config.providers_none = match input_path {
            Some(path) => super::resolve_providers(self.providers, path),
            None => self.providers.unwrap_or(super::ProvidersChoice::Auto),
        } == super::ProvidersChoice::None;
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

pub type CheckTargetRefusalStep = fn(
    Target,
    &radix::services::CheckCommand,
    &Path,
    Option<&radix::module::locale::LocalePack>,
    KernelPolicy,
);

/// Analyze a filesystem-backed package and report `ok` to stderr on success.
///
/// Requires a nonempty `command.input` whose first element is not `-`; only that element is
/// used and it is absolutized before discovery. Invalid input shape terminates with the usage
/// class. Reader and diagnostic locale selection is delegated to `config_with_locale`; the
/// command's already-loaded `diagnostics_locale_pack` is not used by this path. `command.package`
/// does not choose semantic routing here: the caller has already selected package checking. It
/// remains available to the optional target-refusal callback for that callback's compiler route.
///
/// `complexity_budget` and `kernel_complexity_budget` are independent CLI overrides for the
/// ordinary and advisory kernel-entry budgets. `None` falls back to the corresponding manifest
/// `[check]` key, then the driver's default. `check_target` overrides the manifest for analysis;
/// a manifest without a declared target supplies FHIR, while no manifest falls back to `clif` (`MirClif`).
/// A malformed manifest remains fatal despite a CLI override.
///
/// Target refusal is eligible for an explicit `check_target` or a manifest-declared build target
/// on a non-library package. A library's declaration selects its consumers' target, not an entry
/// artifact, so plain library checking stays analysis-only. Implicit defaults never trigger a
/// refusal probe. Eligible targets are feature-gated here; `refusal_step == None` skips the
/// compilation probe even for an eligible target. With `Some`, the callback must report/terminate
/// on failure and return only on success; no returned artifact is retained.
///
/// Warning policy is applied before permissive classification. `command.permissive` treats only
/// undefined-variable/type/function/member and absent-import codes as nonfatal, displaying them
/// as warnings in normal mode but retaining their original severity in expanded output. Uncoded
/// errors and all other codes remain fatal.
///
/// With no fatal errors, `lower` requests validated package MIR without execution (`runner` is
/// required), and `device == Some` requests region and device-image advice before target refusal.
/// `device == None` skips both advice reports. These operations can reanalyze the source; the
/// initial successful check does not itself supply lowered MIR. CLI option conflicts are enforced
/// by the command parser, not by this function. Manifest, analysis, lowering, or refusal failures
/// print diagnostics and terminate using their classified status; advice-only rows are nonfatal.
/// Device choice/feature validation happens before analysis, even when the source would fail.
///
/// Device reports use JSON Lines on stdout when `device.json` is true, otherwise text on stderr.
/// This affects advice only: ordinary diagnostics, lowering failures, and the final `ok` remain
/// on stderr. Region reports may already have been printed if a subsequent image/advice probe
/// fails. A normal return means this command's selected checks passed, including its permissive
/// policy; it is not by itself a certificate of fully typed HIR or executable target output.
pub fn cmd_check_package(
    command: &radix::services::CheckCommand,
    complexity_budget: Option<u32>,
    kernel_complexity_budget: Option<u32>,
    lower: bool,
    device: Option<DeviceAdviceRequest>,
    check_target: Option<Target>,
    refusal_step: Option<CheckTargetRefusalStep>,
    kernel: KernelPolicy,
) {
    cmd_check_package_with_routing(
        command,
        complexity_budget,
        kernel_complexity_budget,
        lower,
        device,
        check_target,
        refusal_step,
        kernel,
        false,
    );
}

/// Package and isolated single-file (`--no-package`) checking with optional lowering and device
/// advice probes.
#[allow(clippy::too_many_arguments)]
pub fn cmd_check_package_with_routing(
    command: &radix::services::CheckCommand,
    complexity_budget: Option<u32>,
    kernel_complexity_budget: Option<u32>,
    lower: bool,
    device: Option<DeviceAdviceRequest>,
    check_target: Option<Target>,
    refusal_step: Option<CheckTargetRefusalStep>,
    kernel: KernelPolicy,
    no_package: bool,
) {
    if command.input.is_empty() || command.input[0] == "-" {
        eprintln!("error: package checking requires a path input");
        crate::exit_status::exit_usage();
    }
    let json = device.is_some_and(|request| request.json);
    let advice_target = device.map(advice_target);

    let input_path = super::absolutize_path(std::path::Path::new(&command.input[0]));
    let routing = resolve_check_routing(&input_path, no_package, check_target, lower);
    if let Some(target) = routing.refusal_target
        && !super::target_gate::target_compiled_in(target)
    {
        super::target_gate::exit_target_not_in_this_build(target);
    }
    let (config, locale_pack) = resolve_check_config(
        command,
        &input_path,
        no_package,
        &routing,
        complexity_budget,
        kernel_complexity_budget,
        kernel,
    );

    let mut isolated_scratch = if no_package {
        Some(
            tempfile::Builder::new()
                .prefix("faber-check-single-")
                .tempdir()
                .unwrap_or_else(|error| {
                    eprintln!("error: could not create check scratch directory: {error}");
                    crate::exit_status::exit_cant_create();
                }),
        )
    } else {
        None
    };
    let effective_input = if let Some(scratch) = isolated_scratch.as_ref() {
        match super::stage_no_package_source(&input_path, scratch.path()) {
            Ok(staged) => staged,
            Err(diag) => {
                drop(isolated_scratch);
                fail_with_diagnostic(&diag);
            }
        }
    } else {
        input_path.clone()
    };
    let mut diagnostics = radix::program::analyze::check_package(
        &config,
        &effective_input,
        &super::faber_analysis_seams(),
    );
    if no_package {
        super::remap_staged_diagnostic_paths(&mut diagnostics, &effective_input, &input_path);
    }
    diagnostics = radix::services::normalize_locale002_notes(diagnostics);
    diagnostics = crate::postprocess::drop_declared_locale002_notes(diagnostics);
    radix::module::apply_diagnostic_policy(&mut diagnostics, &config.diagnostic_policy);

    let verdict =
        render_check_diagnostics(&diagnostics, command, &input_path, locale_pack.as_ref());
    let fatal_errors = verdict.fatal_errors;

    // Backend probes come after the fatal-error decision: a recovered or permissively
    // accepted analysis is not itself a MIR validation token or a target capability proof.
    if fatal_errors == 0 && lower {
        #[cfg(not(feature = "run"))]
        {
            drop(isolated_scratch);
            exit_runner_feature_unavailable();
        }
        #[cfg(feature = "run")]
        lower_checked_package(
            &config,
            &effective_input,
            &input_path,
            no_package,
            command.diagnostic_mode,
            locale_pack.as_ref(),
            &mut isolated_scratch,
        );
    }

    if fatal_errors == 0 && advice_target.is_some() {
        print_region_report(
            &config,
            &effective_input,
            command.diagnostic_mode,
            json,
            locale_pack.as_ref(),
        );
    }

    if fatal_errors == 0
        && let Some((device, partitions)) = advice_target
    {
        print_device_advice(
            &config,
            &effective_input,
            device,
            partitions,
            json,
            command.diagnostic_mode,
            locale_pack.as_ref(),
        );
    }

    drop(isolated_scratch);

    if fatal_errors == 0
        && let (Some(target), Some(step)) = (routing.refusal_target, refusal_step)
    {
        // The target-refusal step is command glue (it prints and exits), so
        // the command layer owns it and hands it in as a seam, in the style
        // of `EmissionSeams`.
        step(target, command, &input_path, locale_pack.as_ref(), kernel);
    }

    if fatal_errors == 0 {
        eprintln!("ok: {}", input_path.display());
    } else {
        crate::exit_status::exit_for_compile_failure(&verdict.fatal_diagnostics);
    }
}

/// Resolved check routing: the analysis target and any eligible backend refusal probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CheckRouting {
    check_target: Target,
    target_explicit: bool,
    refusal_target: Option<Target>,
}

/// Read the manifest's build/check targets and choose the check routing.
///
/// Manifest failures terminate through their structured diagnostic. The library probe is read
/// only when a declaration with no explicit target can choose it, so ordinary checking does not
/// add a manifest read.
fn resolve_check_routing(
    input_path: &Path,
    no_package: bool,
    check_target: Option<Target>,
    lower: bool,
) -> CheckRouting {
    let (manifest_target, declared_manifest_target) = if no_package {
        (None, None)
    } else {
        let manifest_target = match manifest_build_target_for_input(input_path) {
            Ok(target) => target,
            Err(diag) => fail_with_diagnostic(&diag),
        };
        let declared_manifest_target = match super::manifest_declared_build_target(input_path) {
            Ok(declared) => declared,
            Err(diag) => fail_with_diagnostic(&diag),
        };
        (manifest_target, declared_manifest_target)
    };
    let declared_manifest_library = if check_target.is_none() && declared_manifest_target.is_some()
    {
        match super::manifest_declares_library(input_path) {
            Ok(library) => library,
            Err(diag) => fail_with_diagnostic(&diag),
        }
    } else {
        false
    };
    route_check(
        lower,
        check_target,
        manifest_target,
        declared_manifest_target,
        declared_manifest_library,
    )
}

/// Pure target-routing decision for checking, exhaustively over the supplied declarations.
///
/// Only an explicit target or a manifest declaration requests a backend refusal probe; an
/// implicit analysis default does not. A library declaration is exempt unless an explicit target
/// asks for the full refusal surface, and a lowered stepper request uses the runner's MIR
/// admission rather than an emitted artifact.
fn route_check(
    lower: bool,
    requested_target: Option<Target>,
    manifest_target: Option<Target>,
    declared_manifest_target: Option<Target>,
    declared_manifest_library: bool,
) -> CheckRouting {
    let target_explicit = requested_target.is_some() || declared_manifest_target.is_some();
    let refusal_target = if lower && requested_target == Some(Target::MirStepper) {
        None
    } else if let Some(target) = requested_target {
        Some(target)
    } else {
        match declared_manifest_target {
            Some(target) if !declared_manifest_library => Some(target),
            Some(_) => None,
            None => None,
        }
    };
    let check_target = requested_target
        .or(manifest_target)
        .unwrap_or(Target::MirClif);
    CheckRouting {
        check_target,
        target_explicit,
        refusal_target,
    }
}

/// Resolve the check's compiler configuration, including budgets and kernel policy.
///
/// CLI budgets beat the manifest `[check]` keys, which beat the driver defaults. A malformed
/// manifest or locale selection terminates through its structured diagnostic.
fn resolve_check_config(
    command: &radix::services::CheckCommand,
    input_path: &Path,
    no_package: bool,
    routing: &CheckRouting,
    complexity_budget: Option<u32>,
    kernel_complexity_budget: Option<u32>,
    kernel: KernelPolicy,
) -> (
    radix::module::Config,
    Option<radix::module::locale::LocalePack>,
) {
    let config_result = if no_package {
        super::no_package_config_with_locale(
            routing.check_target,
            command.locale.as_deref(),
            command.diagnostics_locale.as_deref(),
        )
    } else {
        config_with_locale(
            routing.check_target,
            input_path,
            command.locale.as_deref(),
            command.diagnostics_locale.as_deref(),
        )
    };
    match config_result {
        Ok((config, pack)) => {
            let diagnostic_policy = if no_package {
                command.diagnostic_policy.clone()
            } else {
                match super::resolve_diagnostic_policy(&command.diagnostic_policy, input_path) {
                    Ok(policy) => policy,
                    Err(diag) => {
                        let diag = super::attach_path_diagnostic_context(diag);
                        fail_with_diagnostic(&diag)
                    }
                }
            };
            let config = config
                .with_target_explicit(routing.target_explicit)
                .with_diagnostic_policy(diagnostic_policy);
            // Each CLI flag beats its manifest `[check]` key, which beats the baked
            // default; the two budgets never borrow each other's layers.
            let check = if no_package {
                None
            } else {
                super::manifest::manifest_check_section(input_path)
            };
            let budget = complexity_budget.or_else(|| check.as_ref()?.complexity_budget);
            let kernel_budget =
                kernel_complexity_budget.or_else(|| check.as_ref()?.kernel_complexity_budget);
            let config = match budget {
                Some(budget) => config.with_complexity_budget(budget),
                None => config,
            };
            let config = match kernel_budget {
                Some(budget) => config.with_kernel_complexity_budget(budget),
                None => config,
            };
            let config = match command.edition {
                Some(edition) => config.with_explicit_edition(edition),
                None => config,
            };
            let manifest_input = (!no_package).then_some(input_path);
            (kernel.apply(config, manifest_input), pack)
        }
        Err(diag) => {
            let diag = super::attach_path_diagnostic_context(diag);
            fail_with_diagnostic(&diag)
        }
    }
}

/// Fatal-error classification after diagnostic presentation and permissive downgrading.
struct CheckVerdict {
    fatal_errors: usize,
    fatal_diagnostics: Vec<radix::module::diagnostics::Diagnostic>,
}

/// Present check diagnostics and classify which errors keep the command fatal.
///
/// Expanded mode renders every diagnostic before permissive downgrading, so displayed
/// severities stay original. Normal mode renders downgraded errors as warnings. The verdict
/// counts only errors that remain fatal; the permissive warning is printed here.
fn render_check_diagnostics(
    diagnostics: &[radix::module::diagnostics::Diagnostic],
    command: &radix::services::CheckCommand,
    input_path: &Path,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) -> CheckVerdict {
    if command.diagnostic_mode == DiagnosticMode::Diagnostics && !diagnostics.is_empty() {
        match locale_pack {
            Some(pack) => {
                match radix::module::diagnostics::render_expanded_diagnostics_with_pack(
                    diagnostics,
                    pack,
                ) {
                    Ok(rendered) => eprintln!("{rendered}"),
                    Err(err) => {
                        eprintln!("error: failed to render reader-pack diagnostics: {err}");
                        crate::exit_status::exit_software();
                    }
                }
            }
            None => eprintln!(
                "{}",
                radix::module::diagnostics::render_expanded_diagnostics(diagnostics)
            ),
        }
        crate::postprocess::print_explain_footer(diagnostics);
    }

    let mut fatal_errors = 0usize;
    let mut fatal_diagnostics = Vec::new();
    let mut downgraded = 0usize;
    // Permissive mode changes the command's verdict and normal-mode display, not the
    // original diagnostics. Expanded rendering above therefore retains error severities.
    for diag in diagnostics {
        let downgraded_error =
            command.permissive && diag.is_error() && is_permissive_check_diagnostic(diag);
        if command.diagnostic_mode == DiagnosticMode::Normal {
            let display = if downgraded_error {
                diag.clone()
                    .with_severity(radix::module::diagnostics::Severity::Warning)
            } else {
                diag.clone()
            };
            eprintln!("{}", radix::module::diagnostics::render_plain(&display));
        }
        if diag.is_error() {
            if downgraded_error {
                downgraded += 1;
            } else {
                fatal_errors += 1;
                fatal_diagnostics.push(diag.clone());
            }
        }
    }

    if command.permissive && downgraded > 0 {
        eprintln!(
            "warning:{}: downgraded {} unresolved/import-driven semantic error(s) in permissive mode",
            input_path.display(),
            downgraded
        );
    }

    CheckVerdict {
        fatal_errors,
        fatal_diagnostics,
    }
}

/// Stable summary marker for a package that passes checking but fails a MIR/device probe.
///
/// Printed after detailed diagnostics by the lowering and device-advice failure path. Consumers
/// can distinguish this from an ordinary semantic-check failure without matching diagnostic prose;
/// the actual summary line also contains the input path and an `error:` prefix.
pub const CHECKS_BUT_DOES_NOT_LOWER: &str = "checks but does not lower";

/// Lower every selected checking unit and validate its MIR without executing it.
///
/// Uses the package-MIR driver's interpreted checking route, which plans the CLI surface without
/// a runtime argument vector. Directory/manifest inputs with no entry node select each analyzed
/// module separately; an explicit source file stays a single request. The initial semantic check
/// does not lend its analysis to this helper, so preparation and linking happen again.
///
/// Collects failures across all selected units before printing diagnostics and the
/// `CHECKS_BUT_DOES_NOT_LOWER` summary, then exits with the classified compile-failure status.
/// Successful lowering produces no artifact and no report here; `cmd_check_package` owns `ok`.
#[cfg(feature = "run")]
fn lower_checked_package(
    config: &radix::module::Config,
    effective_input: &Path,
    display_input: &Path,
    no_package: bool,
    mode: DiagnosticMode,
    locale_pack: Option<&radix::module::locale::LocalePack>,
    isolated_scratch: &mut Option<tempfile::TempDir>,
) {
    let mut diagnostics = Vec::new();
    for unit in lowering_units(config, effective_input) {
        if let Err(errors) = super::mir::with_check_lowered_package_mir(config, &unit.path, |_| ())
        {
            diagnostics.extend(errors);
        }
    }
    if diagnostics.is_empty() {
        return;
    }
    if no_package {
        super::remap_staged_diagnostic_paths(&mut diagnostics, effective_input, display_input);
    }
    drop(isolated_scratch.take());
    exit_does_not_lower(&diagnostics, display_input, mode, locale_pack);
}

/// Report a failed MIR/device probe with [`CHECKS_BUT_DOES_NOT_LOWER`] and terminate.
///
/// Expanded mode uses `locale_pack` when present and prints an explain footer; `None` selects
/// built-in messages. Normal mode uses plain diagnostics. Rendering failure exits as a software
/// error; otherwise the diagnostic batch determines the compile-failure exit class.
#[cfg(feature = "run")]
fn exit_does_not_lower(
    diagnostics: &[radix::module::diagnostics::Diagnostic],
    input_path: &Path,
    mode: DiagnosticMode,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) -> ! {
    if mode == DiagnosticMode::Diagnostics {
        let rendered = match locale_pack {
            Some(pack) => {
                radix::module::diagnostics::render_expanded_diagnostics_with_pack(diagnostics, pack)
                    .unwrap_or_else(|err| {
                        eprintln!("error: failed to render reader-pack diagnostics: {err}");
                        crate::exit_status::exit_software();
                    })
            }
            None => radix::module::diagnostics::render_expanded_diagnostics(diagnostics),
        };
        eprintln!("{rendered}");
        crate::postprocess::print_explain_footer(diagnostics);
    } else {
        for diag in diagnostics {
            eprintln!("{}", radix::module::diagnostics::render_plain(diag));
        }
    }
    eprintln!(
        "error: {}: {CHECKS_BUT_DOES_NOT_LOWER}",
        input_path.display()
    );
    crate::exit_status::exit_for_compile_failure(diagnostics);
}

/// Requested device, partition topology, and report encoding for compile-time kernel advice.
///
/// `cmd_check_package` validates the device choice before analysis, then uses the request only if
/// checking has no fatal diagnostics. Advice lowers device code and prepares device images
/// without running the program; it does not prove that matching hardware is installed. Both
/// `runner` and `device-runtime` integration are required to accept the request.
#[derive(Debug, Clone, Copy)]
pub struct DeviceAdviceRequest {
    /// Concrete device to advise for: CPU, Metal, or CUDA.
    ///
    /// `Auto` and `Interpreter` are representable choices but are rejected with a usage error.
    pub device: super::DeviceChoice,
    /// Requested logical partition count; `None` means one unspanned partition.
    ///
    /// Callers must supply a positive count. The CLI parser enforces this; the command helper
    /// forwards a provided value without checking it again.
    pub partitions: Option<u32>,
    /// Emit advice as JSON Lines on stdout instead of human-readable reports on stderr.
    ///
    /// Each line has `schema_version`, `kind`, and `data`; eligibility, ordinary advice, and
    /// placement text use distinct kinds. Placement lines remain text inside their JSON payload,
    /// not structured placement facts. `false` uses the command's diagnostic rendering mode.
    /// This flag does not redirect ordinary check diagnostics, failures, or the final `ok`.
    pub json: bool,
}

/// Normalize an advice request to a concrete device and a default partition count of one.
///
/// `Auto` and `Interpreter` cannot select a device for this static probe and terminate with a usage
/// error. A supplied partition count is forwarded unchanged; positivity is the caller's contract.
#[cfg(all(feature = "run", feature = "device-runtime"))]
fn advice_target(request: DeviceAdviceRequest) -> (super::device::AdviceDevice, u32) {
    use super::DeviceChoice;
    use super::device::AdviceDevice;
    let device = match request.device {
        DeviceChoice::Cpu => AdviceDevice::Cpu,
        DeviceChoice::Metal => AdviceDevice::Metal,
        DeviceChoice::Cuda => AdviceDevice::Cuda,
        DeviceChoice::Amd => {
            if request.partitions.unwrap_or(1) > 1 {
                let refusal =
                    super::host_factory::amd_partitions_refusal(request.partitions.unwrap_or(1));
                eprintln!("error: {}", refusal.message);
                crate::exit_status::exit_usage();
            }
            AdviceDevice::Amd
        }
        DeviceChoice::Auto | DeviceChoice::Interpreter => {
            eprintln!(
                "error: `check --device` names the device to advise for: cpu, metal, cuda or amd"
            );
            crate::exit_status::exit_usage();
        }
    };
    (device, request.partitions.unwrap_or(1))
}

/// Refuse advice requests before checking when the required integration is absent.
///
/// The placeholder device type keeps the feature-disabled command path type-correct; no value
/// is returned because the request terminates with the unavailable exit class.
#[cfg(not(all(feature = "run", feature = "device-runtime")))]
fn advice_target(_: DeviceAdviceRequest) -> ((), u32) {
    eprintln!("error: `check --device` needs a faber built with the device runtime");
    crate::exit_status::exit_unavailable();
}

/// Prepare device-image, partition-sync, and placement advice for every lowering unit.
///
/// Requires a concrete `device` and positive `partitions` from `advice_target`. Lowering and image
/// preparation consume coherent validated MIR through the checking driver; no device execution
/// occurs. Either the outer lowering result or the inner advice result can fail. Both failure
/// sets are accumulated and reported through `exit_does_not_lower`, before any rows from this
/// helper are printed. Earlier region reports from the command are not retracted.
///
/// On success, sorts reports and removes adjacent duplicates so library modules sharing kernels
/// need not repeat identical rows. Advice and sync audits become informational diagnostics;
/// placement stays a separate text table. `json` writes versioned JSON Lines to stdout, including
/// a `placement_text` payload only for nonempty placement. Otherwise `mode` chooses plain or
/// expanded diagnostics on stderr, with `locale_pack` used only by expanded rendering. Advice
/// rows do not fail checking, but an expanded-render error terminates as a software error.
#[cfg(all(feature = "run", feature = "device-runtime"))]
fn print_device_advice(
    config: &radix::module::Config,
    input_path: &Path,
    device: super::device::AdviceDevice,
    partitions: u32,
    json: bool,
    mode: DiagnosticMode,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) {
    let mut advice = Vec::new();
    let mut audit = Vec::new();
    let mut placement = Vec::new();
    let mut failures = Vec::new();
    for unit in lowering_units(config, input_path) {
        match super::mir::with_check_lowered_package_mir(config, &unit.path, |lowered| {
            let rows = super::device::split_advice(lowered, device, partitions)?;
            let syncs = super::device::span_audit(lowered, device, partitions)?;
            let table = super::device::placement_table(lowered, device, partitions)?;
            Ok((rows, syncs, table))
        }) {
            Ok(Ok((rows, syncs, table))) => {
                advice.extend(rows);
                audit.extend(syncs);
                placement.extend(table);
            }
            Ok(Err(mut errors)) | Err(mut errors) => {
                // Each failure locates against its own unit's entry file,
                // never the CLI input: a manifest or directory is not
                // source text, and reading it as one fabricates locations.
                super::device::attach_dependency_cycle_locations(&mut errors, &unit.entry);
                failures.extend(errors);
            }
        }
    }
    if !failures.is_empty() {
        exit_does_not_lower(&failures, input_path, mode, locale_pack);
    }
    // A library's modules lower one by one and may share kernels.
    advice.sort_by(|a, b| a.kernel.cmp(&b.kernel));
    advice.dedup();
    audit.sort();
    audit.dedup();
    placement.sort();
    placement.dedup();
    let file = input_path.display().to_string();
    let diagnostics: Vec<_> = advice
        .iter()
        .map(|row| super::device::advice_diagnostic(row, device, partitions, &file))
        .chain(
            audit
                .iter()
                .map(|row| super::device::audit_diagnostic(row, device, partitions, &file)),
        )
        .collect();
    if json {
        for diagnostic in &diagnostics {
            super::device_eligibility_report::print_json("diagnostic", diagnostic);
        }
        if !placement.is_empty() {
            super::device_eligibility_report::print_json(
                "placement_text",
                serde_json::json!({
                    "partitions": partitions, "lines": placement,
                }),
            );
        }
        return;
    }
    if mode == DiagnosticMode::Diagnostics {
        if !diagnostics.is_empty() {
            let rendered = match locale_pack {
                Some(pack) => radix::module::diagnostics::render_expanded_diagnostics_with_pack(
                    &diagnostics,
                    pack,
                )
                .unwrap_or_else(|err| {
                    eprintln!("error: failed to render reader-pack diagnostics: {err}");
                    crate::exit_status::exit_software();
                }),
                None => radix::module::diagnostics::render_expanded_diagnostics(&diagnostics),
            };
            eprintln!("{rendered}");
        }
    } else {
        for diag in &diagnostics {
            eprintln!("{}", radix::module::diagnostics::render_plain(diag));
        }
    }
    // The placement table is a table, not a diagnostic: one line per tensor.
    if !placement.is_empty() {
        eprintln!("placement ({partitions} partitions):");
        for line in &placement {
            eprintln!("  {line}");
        }
    }
}

/// Reanalyze a package for device eligibility, kernel-tier, and device-region reports.
///
/// Eligibility rows retain callable identity, dependencies, and refusal reasons from each node's
/// analyzed facts; kernel and region rows use `INFO001`. Region text describes shared bindings,
/// loop/outside launches, and host syncs. These rows are advisory, not target acceptance proofs.
/// Nodes are visited in source-path order. Empty binding lists render as `none`; an unreadable
/// source is treated as empty for line counting, so region locations then display line one.
///
/// `json` writes eligibility records immediately and queued kernel/region diagnostics afterwards
/// as versioned JSON Lines on stdout. Text mode writes stderr; expanded eligibility diagnostics
/// use `locale_pack` when supplied, while other rows use the built-in renderer. Analysis failure
/// silently omits this optional report; image-advice preparation is a separate subsequent probe.
/// A supplied pack's rendering failure terminates with the software-error class.
fn print_region_report(
    config: &radix::module::Config,
    input_path: &Path,
    mode: DiagnosticMode,
    json: bool,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) {
    // Reporting must use the same package facts as eligibility and region analysis; source text
    // alone cannot recover dependency identities. This optional report leaves hard failures to
    // the command's semantic check and subsequent lowering/image probe.
    let Ok(package) = radix::program::analyze::analyze_package(
        config,
        input_path,
        &super::faber_analysis_seams(),
    ) else {
        return;
    };
    let mut rows = Vec::new();
    let mut nodes: Vec<_> = package.nodes.values().collect();
    nodes.sort_by(|a, b| a.path.cmp(&b.path));
    for node in nodes {
        let analysis = &node.analysis;
        for eligibility in super::device_eligibility_report::rows(analysis, &node.path) {
            let diagnostic = eligibility.diagnostic();
            if json {
                super::device_eligibility_report::print_json(
                    "device_eligibility",
                    serde_json::json!({
                        "diagnostic": diagnostic, "eligibility": eligibility,
                    }),
                );
            } else {
                rows.push(diagnostic);
            }
        }
        // One row per kernel with its tier: the author's `@ kernel relaxed`
        // or `@ kernel unsafe`, or the default tier. Under `--safe` the
        // analysis already reads every kernel as the default tier.
        for kernel in &analysis.kernel_requirements.kernels {
            let message = format!("kernel {}: {} tier", kernel.name, kernel.tier.label());
            let mut row = radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
                radix::module::diagnostics::DiagnosticId::KernelSerializedOnDevice,
                message,
            )
            .with_phase(radix::module::diagnostics::DiagnosticPhase::Codegen);
            row.file = node.path.display().to_string();
            rows.push(row);
        }
        let regions = &analysis.kernel_requirements.regions;
        if regions.is_empty() {
            continue;
        }
        let source = std::fs::read_to_string(&node.path).unwrap_or_default();
        for region in regions {
            let line = 1 + source
                .as_bytes()
                .iter()
                .take(region.span.start as usize)
                .filter(|byte| **byte == b'\n')
                .count();
            let render =
                |bindings: &[radix::module::semantic::passes::device_region::RegionBinding]| {
                    if bindings.is_empty() {
                        return "none".to_owned();
                    }
                    bindings
                        .iter()
                        .map(|binding| format!("{}: {}", binding.name, binding.ty))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
            let facts = &region.facts;
            let launches = if facts.guarded_launches > 0 {
                format!(
                    "{} (up to {})",
                    facts.loop_launches,
                    facts.loop_launches + facts.guarded_launches
                )
            } else {
                facts.loop_launches.to_string()
            };
            let message = format!(
                "device region at line {line}: inputs [{}]; in-outs [{}]; launches per iteration {launches}, {} outside the loop; {} host syncs",
                render(&facts.inputs),
                render(&facts.in_outs),
                facts.other_launches,
                region.host_syncs,
            );
            let mut row = radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
                radix::module::diagnostics::DiagnosticId::KernelSerializedOnDevice,
                message,
            )
            .with_phase(radix::module::diagnostics::DiagnosticPhase::Codegen);
            row.file = node.path.display().to_string();
            rows.push(row);
        }
    }
    for row in &rows {
        if !json
            && mode == DiagnosticMode::Diagnostics
            && row.diagnostic_id()
                == Some(radix::module::diagnostics::DiagnosticId::DeviceEligibility)
            && let Some(pack) = locale_pack
        {
            let rendered = radix::module::diagnostics::render_expanded_diagnostics_with_pack(
                std::slice::from_ref(row),
                pack,
            )
            .unwrap_or_else(|error| {
                eprintln!("error: failed to render eligibility report: {error}");
                crate::exit_status::exit_software();
            });
            eprintln!("{rendered}");
            continue;
        }
        if json {
            super::device_eligibility_report::print_json("diagnostic", row);
            continue;
        }
        match mode {
            DiagnosticMode::Diagnostics => {
                eprintln!(
                    "{}",
                    radix::module::diagnostics::render_expanded_diagnostics(std::slice::from_ref(
                        row
                    ))
                );
            }
            DiagnosticMode::Normal => {
                eprintln!("{}", radix::module::diagnostics::render_plain(row));
            }
        }
    }
}

/// Type-compatible no-op for feature-disabled builds; `advice_target` rejects requests first.
#[cfg(not(all(feature = "run", feature = "device-runtime")))]
fn print_device_advice(
    _: &radix::module::Config,
    _: &Path,
    _: (),
    _: u32,
    _: bool,
    _: DiagnosticMode,
    _: Option<&radix::module::locale::LocalePack>,
) {
}

/// Driver input and source-location context for one package-check lowering request.
///
/// These paths can differ: a manifest selects the package graph, but cycle spans refer to the
/// package entry's source file. They are paths, not identities into a lowered MIR arena.
#[cfg(feature = "run")]
struct LoweringUnit {
    /// Input passed to the package-MIR driver: source file, directory, or manifest.
    path: PathBuf,
    /// Source file used to attach device-cycle locations; falls back to `path` on discovery error.
    entry: PathBuf,
}

/// Select lowering requests without treating a manifest's bytes as entry-source text.
///
/// An existing non-manifest file is passed through without graph analysis. Other inputs are
/// analyzed: a graph with an entry becomes one package request with that node's source location;
/// an entryless graph becomes one request per node, possibly none. No node-order guarantee is
/// established here. The caller supplies the command's resolved path and analysis configuration.
///
/// Analysis errors are suppressed only for selection: a fallback request retains `input_path`
/// as both paths so the lowering driver can diagnose the failed input. Thus `entry` is verified
/// source text only after successful selection, not in that fallback. No output files or advice
/// are produced by selection itself.
#[cfg(feature = "run")]
fn lowering_units(config: &radix::module::Config, input_path: &Path) -> Vec<LoweringUnit> {
    let input_unit = || LoweringUnit {
        path: input_path.to_path_buf(),
        entry: input_path.to_path_buf(),
    };
    if input_path.is_file()
        && input_path
            .file_name()
            .is_none_or(|name| name != MANIFEST_FILE)
    {
        return vec![input_unit()];
    }
    match radix::program::analyze::analyze_package(
        config,
        input_path,
        &super::faber_analysis_seams(),
    ) {
        Ok(package) if !package.nodes.values().any(|node| node.is_entry) => package
            .nodes
            .values()
            .map(|node| LoweringUnit {
                path: node.path.clone(),
                entry: node.path.clone(),
            })
            .collect(),
        Ok(package) => {
            // An entry package lowers from the input form (the manifest),
            // but its entry function sits in the marked entry node's file —
            // the one the driver's `prepared.entry_path` names.
            let entry = package
                .nodes
                .values()
                .find(|node| node.is_entry)
                .map_or_else(|| input_path.to_path_buf(), |node| node.path.clone());
            vec![LoweringUnit {
                path: input_path.to_path_buf(),
                entry,
            }]
        }
        _ => vec![input_unit()],
    }
}

/// Compile package-shaped arguments for inspection and print or write the selected output.
///
/// Requires the path-backed input contract of [`compile_package_input`]; EVM package emission is
/// refused with a usage error. Most targets use that helper, while `metal-text` uses the merged
/// package-MIR consumer so imported device registrations participate in emission. Unlike building,
/// this handler does not materialize a generated Cargo crate or link/run a finished program.
/// Compilation is file-free: the Wasm package emit returns the merged module's WAT text, and the
/// linked `.wasm` binary is written only by the build command.
///
/// With `command.reflection`, emits reflection JSON instead of source and rejects targets that
/// expose no reflection; the reflection path requires `runner` integration. Compilation precedes
/// this check, so an unsupported reflection request can still incur compiler-side effects. An
/// explicit output path receives text (or JSON), with parent directories created by postprocessing.
/// Otherwise source goes to stdout without an added newline; reflection JSON gets a final newline.
/// `format` and `linter` apply to source, not reflection, and tool failures only warn. This package
/// adapter does not forward `command.output_mode`, `module_name`, or `diagnostics_locale_pack`;
/// configuration and message packs are resolved from the target, path, and locale flags instead.
///
/// Non-reflection output uses the shared text conversion, including for native Cranelift objects.
/// That conversion returns empty text for object payloads: this handler currently does not preserve
/// their bytes on stdout or at an output path. Native builds use the object-aware linker route.
///
/// # Failures
///
/// Diagnostics go to stderr. Compiler diagnostics follow `command.diagnostic_mode` except merged
/// Metal compile failures, which use normal mode. Missing compiler output terminates via
/// [`fail_compilation`]; invalid input/reflection requests, unavailable integration, serialization,
/// and output-write failures terminate in their respective exit classes. The caller owns the
/// general compiled-in target gate; this handler additionally gates its Metal and reflection
/// integrations. No partial compiler result is returned, but prior file writes are not rolled back.
pub fn cmd_emit_package(
    command: radix::services::EmitCommand,
    threads: Option<u32>,
    format: bool,
    linter: bool,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    kernel: KernelPolicy,
) {
    // `.fab` metal-text emits take the package lane's merged
    // consumer, mirroring the build branch — radix-program::emit has no
    // MirMetal artifact plan and reports the input as unsupported.
    if use_package_compiler_from_args(command.target, &command.input, command.package)
        && command.target == Target::MirMetal
    {
        #[cfg(not(feature = "mir-metal"))]
        exit_target_feature_unavailable(Target::MirMetal);
        #[cfg(feature = "mir-metal")]
        {
            let path = super::absolutize_path(std::path::Path::new(&command.input[0]));
            let (config, locale_pack) = match config_with_locale(
                command.target,
                &path,
                command.locale.as_deref(),
                command.diagnostics_locale.as_deref(),
            ) {
                Ok(selection) => selection,
                Err(diag) => {
                    let diag = super::attach_path_diagnostic_context(diag);
                    fail_with_diagnostic(&diag)
                }
            };
            let effective_policy = match super::resolve_diagnostic_policy(diagnostic_policy, &path)
            {
                Ok(policy) => policy,
                Err(diag) => {
                    let diag = super::attach_path_diagnostic_context(diag);
                    fail_with_diagnostic(&diag)
                }
            };
            let config = kernel.apply(config.with_diagnostic_policy(effective_policy), Some(&path));
            let code = match compile_package_metal_text(&config, &path) {
                Ok(code) => code,
                Err(diagnostics) => report_diagnostics_and_exit(
                    &diagnostics,
                    locale_pack.as_ref(),
                    "metal-text package emit failed",
                ),
            };
            if command.reflection {
                eprintln!("error: target does not expose GPU reflection metadata");
                crate::exit_status::exit_usage();
            }
            let code = crate::postprocess::postprocess_code(code, command.target, format, linter);
            if let Some(out) = command.output {
                crate::postprocess::write_text_artifact(&out, &code);
            } else {
                print!("{code}");
            }
            return;
        }
    }
    let (result, locale_pack) = compile_package_input(
        &command.input,
        command.package,
        command.target,
        command.locale.as_deref(),
        command.diagnostics_locale.as_deref(),
        // A fixed count bakes into the emitted host targets; the dispatch has
        // already refused `--threads` for every other target.
        threads
            .and_then(std::num::NonZeroU32::new)
            .map(radix::module::driver::HostWorkerCount::Fixed),
        diagnostic_policy,
        kernel,
    );

    crate::postprocess::print_diagnostics(
        &result.diagnostics,
        command.diagnostic_mode,
        locale_pack.as_ref(),
    );

    let Some(output) = result.output else {
        fail_compilation(&result.diagnostics);
    };

    if command.reflection {
        #[cfg(not(feature = "run"))]
        exit_runner_feature_unavailable();
        #[cfg(feature = "run")]
        {
            let reflection_json = match radix::services::output_reflection_json(&output) {
                Ok(Some(json)) => json,
                Ok(None) => {
                    eprintln!("error: target does not expose GPU reflection metadata");
                    crate::exit_status::exit_usage();
                }
                Err(err) => {
                    eprintln!("error: failed to serialize GPU reflection metadata: {err}");
                    crate::exit_status::exit_software();
                }
            };
            if let Some(path) = command.output {
                crate::postprocess::write_text_artifact(&path, &reflection_json);
            } else {
                println!("{reflection_json}");
            }
            return;
        }
    }

    if let Some(path) = command.output {
        crate::postprocess::write_output_artifact(&path, output, command.target, format, linter);
        return;
    }

    let code = crate::postprocess::postprocess_code(
        radix::services::output_code(output),
        command.target,
        format,
        linter,
    );
    print!("{code}");
}

/// Route a package build to the emitter that owns the target.
///
/// `clif` is emitted by the package-MIR native emitter, whose capability classifier names a
/// package shape outside the supported subset. `config.clif_engine` selects an object or JIT
/// payload; build callers retain the default object engine and link it separately. Every other
/// target keeps the plan-driven package emitter. This adapter does not select dedicated image,
/// merged-consumer, or multi-file build routes on the caller's behalf.
///
/// Requires an absolute `input_path` and a `target` matching `config.target`. The separate `target`
/// argument selects this adapter's special route; `config.target` drives compilation. The result
/// owns its output and diagnostics; this adapter does not print them. Compilation is file-free:
/// Wasm emits the merged module's WAT text here, while the linked `.wasm` binary is the separate
/// build command's artifact. Unsupported package shapes and compile failures return no output with
/// diagnostics rather than falling back to the module compiler. The caller owns feature gating and
/// failure presentation. `argumenta` are the run's CLI values for the `clif` arm; the target-driven
/// arms and build callers pass an empty vector.
#[cfg_attr(not(feature = "mir-clif"), allow(unused_variables))]
pub(super) fn package_compile_result(
    config: &radix::module::Config,
    input_path: &Path,
    target: Target,
    argumenta: &[String],
) -> CompileResult {
    #[cfg(feature = "mir-clif")]
    if target == Target::MirClif {
        return radix::program::emit::compile_package_clif_with_arguments(
            config,
            input_path,
            &super::mir::faber_mir_seams(),
            argumenta,
        );
    }
    #[cfg(feature = "mir-sexp")]
    if target == Target::MirSexp {
        return radix::program::emit::compile_package_sexp(
            config,
            input_path,
            &super::mir::faber_mir_seams(),
        );
    }
    if let Some(result) = compile_wasm_result(config, input_path, target, true) {
        return result;
    }
    radix::program::emit::compile_package(config, input_path, &super::faber_emission_seams())
}

/// Compile a path-backed standalone MIR target that may need the carried console graph.
/// Inputs without synthesized I/O still use the ordinary module emitter. Object emission has
/// no argument vector: the linked CLI entry validates its descriptor during compilation and
/// binds required operands from process arguments when the emitted program runs.
pub fn standalone_linked_compile_result(
    config: &radix::module::Config,
    input: &Path,
) -> Option<CompileResult> {
    #[cfg(feature = "mir-clif")]
    if config.target == Target::MirClif {
        return Some(radix::program::emit::compile_file_clif(
            config,
            input,
            &super::mir::faber_mir_seams(),
            None,
        ));
    }
    compile_wasm_result(config, input, config.target, false)
}

fn compile_wasm_result(
    _config: &radix::module::Config,
    _input: &Path,
    _target: Target,
    _package: bool,
) -> Option<CompileResult> {
    #[cfg(feature = "mir-wasm")]
    if _target == Target::MirWasm {
        let seams = super::mir::faber_mir_seams();
        return Some(if _package {
            radix::program::emit::compile_package_wasm(_config, _input, &seams)
        } else {
            radix::program::wasm::compile_file_wasm_text(_config, _input, &seams)
        });
    }
    None
}

/// Compile a lone `.fab` file that imports sibling modules through the
/// package-MIR `clif` emitter — the route `faber build -t clif` gives it.
/// A single-file object carries no linked sibling code, so the imported call
/// would decline as CODEGEN001 `external definition call`; the package-MIR
/// emitter links the import graph and lowers the call internally.
///
/// The corpus `clif` lane uses this seam so its file-mode rows exercise the
/// same object the product builds for the same input.
///
/// Accepts relative or absolute paths; source discovery, locale selection, analysis, MIR linking,
/// validation, and native emission happen behind this call. It does not require the caller to have
/// pre-probed imports. Success carries an unlinked native object in `CompileResult.output`; this
/// helper neither prints diagnostics nor writes/links the returned object. It resolves default
/// product locale policy without CLI overrides and retains the default object engine.
///
/// # Errors
///
/// Input, locale, unsupported-shape, linking, lowering/validation, or emission failures return
/// diagnostics and `output == None`; configuration failures are path-contextualized before return.
/// Here linking means joining compiler definitions, not invoking a native system linker.
#[cfg(feature = "mir-clif")]
pub fn compile_clif_package_input(input: &Path) -> CompileResult {
    let path = super::absolutize_path(input);
    let (config, _) = match config_with_locale(Target::MirClif, &path, None, None) {
        Ok(selection) => selection,
        Err(diagnostic) => {
            let diagnostic = super::attach_path_diagnostic_context(diagnostic);
            return CompileResult {
                output: None,
                diagnostics: vec![*diagnostic],
            };
        }
    };
    package_compile_result(&config, &path, Target::MirClif, &[])
}

/// Emit Metal Shading Language source from a package entry and its linked imports.
///
/// Requires an absolute `input_path` and a `config` selecting the Metal target with the desired
/// reader locale and analysis policy. Uses interpreted package linking so imported concrete device
/// instances join the merged program, with check-only CLI planning: emit has no argument vector,
/// and only the kernels' Metal is printed, so a required `@ operand` receives its typed stand-in
/// instead of rejecting the surface. The source is the KIR Metal library for the package's device
/// kernels, printed by the same printer a Metal session compiles; it is not the retired
/// MIR-to-Metal emitter's text. Kernels are lowered through the recipes KIR launches, so a kernel
/// KIR does not take, or one the Metal requirement rows refuse, is named rather than silently
/// omitted. Returns owned source only, discarding reflection metadata. This does not execute the
/// program or write a finished artifact. Diagnostics are returned without rendering or process
/// termination.
///
/// The function exists even without the runner integration so callers can handle unavailable
/// targets through the same diagnostic result. Such a build returns `target_not_in_this_build`
/// naming `config.target`; callers must supply the matching target rather than relying on a
/// runtime check. The unused-variable allowance supports that feature-disabled implementation.
///
/// # Errors
///
/// Returns package-analysis, MIR lowering/validation, device-program construction, or
/// emission-refusal diagnostics. A refused Metal requirement row carries
/// `kernel_target_requirements_not_met`; a kernel no KIR recipe takes carries
/// `E_DEVICE_UNSUPPORTED`, both located at `input_path`. A build without the KIR Metal route
/// returns the target-gate diagnostic instead.
#[allow(unused_variables)]
pub fn compile_package_metal_text(
    config: &radix::module::Config,
    input_path: &Path,
) -> Result<String, Vec<radix::module::Diagnostic>> {
    // The run and device lanes carry the KIR lowering and device-program construction
    // the Metal text is printed from; a build without them answers with the target gate.
    #[cfg(not(all(feature = "run", feature = "kir", feature = "device-runtime")))]
    {
        Err(vec![super::target_gate::target_not_in_this_build(
            config.target,
        )])
    }
    #[cfg(all(feature = "run", feature = "kir", feature = "device-runtime"))]
    {
        // Check-mode planning: the emit command carries no runtime arguments, and the printed
        // artifact is kernels-only, so a required CLI operand stands in typed rather than refusing
        // a host surface this target never emits.
        let determinism = if config.deterministic_kernels {
            radix_kir::Determinism::Deterministic
        } else {
            radix_kir::Determinism::Bounded
        };
        super::mir::with_check_lowered_package_mir(config, input_path, |lowered| {
            metal_text_kir_source(lowered, input_path, determinism)
        })?
    }
}

/// A printed KIR Metal library and kernel entries it could not print.
///
/// The command path rejects any refusal; the test-only measurement driver can observe the
/// successfully printed modules without changing the command's fail-closed contract.
#[cfg(all(feature = "run", feature = "kir", feature = "device-runtime"))]
pub(crate) struct MetalTextLibrary {
    pub(crate) text: String,
    #[cfg(test)]
    pub(crate) entries: Vec<(radix_mir::MirFunctionId, String)>,
    pub(crate) refused: Vec<(radix_mir::MirFunctionId, String)>,
}

/// The KIR Metal library text for `lowered`'s device kernels.
///
/// The requirement rows stop a kernel Metal cannot carry before anything prints, and a kernel no
/// KIR recipe takes is refused by name: Metal launches only through KIR, so there is no older body
/// for a text artifact to carry.
#[cfg(all(feature = "run", feature = "kir", feature = "device-runtime"))]
fn metal_text_kir_source(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    input_path: &Path,
    determinism: radix_kir::Determinism,
) -> Result<String, Vec<radix::module::Diagnostic>> {
    // KIR has no ranged-store policy lowering. Coordinate refinements are erased
    // during Metal analysis, but authored ranged cells must still fail closed.
    radix_codegen_shared::reject_ranged_int_type(
        &lowered.validated.validation().types,
        radix::Target::MirMetal,
    )
    .map_err(|error| {
        vec![
            radix::module::diagnostics::Diagnostic::codegen_error(&error.message)
                .with_args(error.args)
                .with_file(input_path.display().to_string()),
        ]
    })?;
    let library = metal_text_kir_library_with_determinism(lowered, input_path, determinism)?;
    if let Some((_, reason)) = library.refused.first() {
        return Err(vec![
            crate::package_diagnostic_error(reason.clone())
                .with_file(input_path.display().to_string())
                .with_arg("issue", "E_DEVICE_UNSUPPORTED")
                .with_arg("code", "E_DEVICE_UNSUPPORTED")
                .with_arg("detail", reason.clone()),
        ]);
    }
    Ok(library.text)
}

/// Print the available modules while retaining KIR's refused entry records.
///
/// Requirement-row refusals remain errors before printing; only per-entry KIR refusals are
/// returned alongside partial text. This helper does not alter the user-facing emitter contract.
#[cfg(all(feature = "run", feature = "kir", feature = "device-runtime"))]
#[allow(dead_code)]
pub(crate) fn metal_text_kir_library(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    input_path: &Path,
) -> Result<MetalTextLibrary, Vec<radix::module::Diagnostic>> {
    metal_text_kir_library_with_determinism(lowered, input_path, radix_kir::Determinism::Bounded)
}

#[cfg(all(feature = "run", feature = "kir", feature = "device-runtime"))]
fn metal_text_kir_library_with_determinism(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    input_path: &Path,
    determinism: radix_kir::Determinism,
) -> Result<MetalTextLibrary, Vec<radix::module::Diagnostic>> {
    let diag = |message: String| {
        vec![crate::package_diagnostic_error(message).with_file(input_path.display().to_string())]
    };
    let Some((device, _, _, emissions)) = super::device::device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        &lowered.device_function_metadata,
        // The Metal image's own plans: shared-input GEMV, resident transposes and a product or row
        // operation split from the computation fused around it. Metal-text prints that program's
        // KIR, not a differently planned one.
        &radix_kir_lower::device_program::DeviceProgramBuildOptions {
            shared_input_gemv: true,
            resident_transposes: true,
            split_recipes: true,
        },
        None,
    )?
    else {
        return Err(diag(
            "metal-text requires at least one device kernel".to_owned(),
        ));
    };
    // A compute-stage function still needs a metadata row admitting it as a kernel entry, so a
    // program whose every function fails that gate builds a device program with no kernels.
    // Printing an empty library would silently omit those functions; refuse as for a program with
    // no device body at all.
    if device.kernels.is_empty() {
        return Err(diag(
            "metal-text requires at least one device kernel".to_owned(),
        ));
    }
    // The Metal requirement rows refuse a kernel by name before printing, exactly as the run and
    // image routes refuse it; a refused width names its entry-source line beside the message.
    if let Some((id, reason)) = super::device::metal_refused_kernels(lowered)
        .iter()
        .find(|(id, _)| device.kernels.iter().any(|kernel| kernel.function == *id))
    {
        let located = lowered
            .device_function_metadata
            .get(id)
            .and_then(|row| row.width_refusal)
            .and_then(|refusal| super::device::width_refusal_location(input_path, refusal))
            .map_or_else(|| reason.clone(), |at| format!("{reason} ({at})"));
        let kernel = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == *id)
            .and_then(|function| function.name)
            .map_or_else(
                || id.0.to_string(),
                |name| lowered.interner.resolve(name).to_owned(),
            );
        return Err(vec![
            crate::package_diagnostic_error(located.clone())
                .with_file(input_path.display().to_string())
                .with_arg("issue", super::device::TARGET_REQUIREMENTS_ISSUE)
                .with_arg("target", "Metal")
                .with_arg("kernel", kernel)
                .with_arg("detail", located),
        ]);
    }
    let emissions: std::collections::BTreeMap<String, radix_kir_lower::KernelEmission> = device
        .kernels
        .iter()
        .zip(emissions)
        .map(|(unit, emission)| (unit.entry.clone(), emission))
        .collect();
    let target = radix_kir::Target::metal();
    let Some(kir_device) = super::device::nominal_device(&target) else {
        return Err(diag(
            "the Metal KIR target has no nominal device".to_owned(),
        ));
    };
    let mut sink = super::device::ModuleSink::default();
    let mut units = super::device::kir_session_units(
        super::device::KirProgram {
            units: &device.kernels,
            emissions: &emissions,
            functions: &lowered.validated.program().functions,
            validation: lowered.validated.validation(),
            metadata: &lowered.device_function_metadata,
        },
        super::device::KirSelection {
            providers_none: false,
            determinism,
            device: kir_device,
            spanned: false,
            gpu_library: None,
        },
        &mut sink,
    )
    .map_err(diag)?;
    let owned: std::collections::BTreeSet<String> = device
        .kernels
        .iter()
        .map(|unit| unit.entry.clone())
        .collect();
    super::device::refuse_unlaunched_kir_owned(&mut units, &device.kernels, &owned);
    let (modules, _) = sink.finish();
    let mut text = String::new();
    for module in modules {
        let source = std::str::from_utf8(module.source())
            .map_err(|_| diag("the Metal printer returned text that is not UTF-8".to_owned()))?;
        text.push_str(source);
    }
    Ok(MetalTextLibrary {
        text,
        #[cfg(test)]
        entries: device
            .kernels
            .iter()
            .map(|unit| (unit.function, unit.entry.clone()))
            .collect(),
        refused: units.refused,
    })
}

/// Compile a path-backed package request and retain its diagnostic-message locale pack.
///
/// Only `input[0]` is used; it must exist as an argument and must not be `-`. The path is made
/// absolute, then [`use_package_compiler_from_args`] must accept its shape for `target` or
/// `force_package`. Extra input arguments are ignored. Forced mode bypasses shape selection, not
/// discovery, manifest validation, or target qualification. `target` is passed directly to the
/// config; this helper does not resolve a manifest build-target override itself.
///
/// `locale` and `diagnostics_locale` are optional overrides passed to `config_with_locale`;
/// `None` lets that helper apply its normal reader/message defaults. The returned optional pack
/// accompanies `CompileResult.diagnostics` for presentation: `None` means built-in rendering.
/// `clif` uses the linked package-MIR emitter; other targets use `radix::program::emit` with the
/// product emission seams. This is not the build-only routing rule for C. No postprocessing or
/// final linking is performed here, and Wasm emits the merged package WAT without writing files.
/// This is a single-stream adapter:
/// Go siblings are folded by the compiler; Python packages with sibling modules are refused rather
/// than returning an entry stream that cannot resolve them. Targets with separate artifact builders
/// can still be refused after the shape predicate selected package compilation.
///
/// # Errors
///
/// Invalid argument shape prints a usage error and terminates; locale/configuration failure prints
/// a path-context diagnostic and terminates with its classified status. After configuration
/// succeeds, compiler failures are returned as diagnostics with `output == None`, without printing
/// them. Success returns the owned backend output; callers remain responsible for target
/// availability and result handling. A later failure does not roll back compiler-side file writes.
pub fn compile_package_input(
    input: &[String],
    force_package: bool,
    target: Target,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    host_worker_count: Option<radix::module::driver::HostWorkerCount>,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    kernel: KernelPolicy,
) -> (CompileResult, Option<radix::module::locale::LocalePack>) {
    if input.is_empty() || input[0] == "-" {
        eprintln!("error: package compilation requires a path input");
        crate::exit_status::exit_usage();
    }

    let path = super::absolutize_path(std::path::Path::new(&input[0]));
    let package = use_package_compiler_from_args(target, input, force_package);
    if !package {
        eprintln!("error: expected a package directory, manifest, or entry file");
        crate::exit_status::exit_usage();
    }

    let (config, locale_pack) = match config_with_locale(target, &path, locale, diagnostics_locale)
    {
        Ok(selection) => selection,
        Err(diag) => {
            let diag = super::attach_path_diagnostic_context(diag);
            fail_with_diagnostic(&diag)
        }
    };
    let config = match host_worker_count {
        Some(count) => config.with_host_worker_count(count),
        None => config,
    };
    let effective_policy = match super::resolve_diagnostic_policy(diagnostic_policy, &path) {
        Ok(policy) => policy,
        Err(diag) => {
            let diag = super::attach_path_diagnostic_context(diag);
            fail_with_diagnostic(&diag)
        }
    };
    let config = kernel.apply(config.with_diagnostic_policy(effective_policy), Some(&path));
    // The package emitter owns target routing, including the `clif` object and
    // `sexp` merged-program lanes that have no plan-driven package assembly.
    (
        package_compile_result(&config, &path, target, &[]),
        locale_pack,
    )
}

/// Limit permissive checking to undefined names/members and absent imports.
///
/// Missing or unknown codes stay fatal: without a named allowlist entry, treating an arbitrary
/// semantic or package failure as recoverable would make the check's success verdict misleading.
/// Classification uses the code, not localized prose or the diagnostic phase.
fn is_permissive_check_diagnostic(diag: &radix::module::diagnostics::Diagnostic) -> bool {
    use radix::module::diagnostics::SemanticErrorKind;
    matches!(
        diag.semantic_kind(),
        Some(
            SemanticErrorKind::VariableUndefined
                | SemanticErrorKind::TypeUndefined
                | SemanticErrorKind::FunctionUndefined
                | SemanticErrorKind::MemberUndefined
                | SemanticErrorKind::ImportAbsent
        )
    )
}

#[cfg(test)]
#[path = "cmd_test.rs"]
mod tests;
