//! Product policy and orchestration for filesystem-backed Faber packages.
//!
//! This module exposes package commands and adapters around `radix-program`.
//! Discovery resolves paths and manifests; analysis seams supply reader packs,
//! product manifest validation, and library resolution; emission seams supply
//! feature-enabled source assembly. Parsing, semantic analysis, graph linking,
//! HIR/MIR representations, and artifact planning belong to the compiler crates,
//! not to this facade. An analyzed package must keep each node's HIR and semantic
//! side tables together; these adapters do not make raw HIR emission-ready.
//!
//! Public path helpers accept CLI-relative inputs and normalize them before
//! entering compiler discovery. This is lexical normalization, not filesystem
//! canonicalization. Manifest and lockfile loading normally return diagnostics;
//! routing predicates instead document where read/discovery failures become a
//! conservative choice. A successful path specification is not an analyzed or
//! target-qualified program. Library resolvers combine explicit configuration,
//! product-owned location probes, declared dependencies, and permitted lock rows.
//!
//! Submodules own build effects: generated Rust crates use `target/faber` with
//! Cargo artifacts in the package's `target` directory; other output families
//! have their own layouts and tools. Commands can write files, launch tools,
//! print diagnostics, and terminate the process. Pure configuration adapters
//! here do not launch tools; runtime extraction may populate a cache on disk.
//! See `cmd` for command routing, `manifest` and `locale` for policy, `mir` for
//! execution preparation, and feature-gated builders for artifact delivery. The test-only
//! `packed_projection` inventory selects kernel plans; it is not a production execution route.

// Diagnostics cross a CLI boundary rather than a hot library path, so returning
// the full error value is preferable to obscuring its structured facts.
#![allow(clippy::result_large_err)]

/// Target-binding verification and runtime-shape contracts.
pub mod binding;
mod binding_manifest;
#[cfg(feature = "hir-rust")]
mod binding_probe;
#[cfg(any(feature = "hir-rust", feature = "mir-clif"))]
mod build_lock;
mod build_recipe;
#[cfg(feature = "hir-c")]
mod c_build;
#[cfg(feature = "hir-rust")]
mod cargo;
#[cfg(feature = "mir-clif")]
/// Native object/runtime linking for the Cranelift build route.
pub(crate) mod clif_build;

#[cfg(all(feature = "mir-clif", feature = "run"))]
mod clif_cases;
#[cfg(all(feature = "mir-clif", feature = "run"))]
mod clif_device;
#[cfg(all(feature = "mir-clif", feature = "run", feature = "test-device"))]
/// Per-case JIT image routing for `faber test`, owned by `clif_device`.
pub use clif_device::{CaseDeviceSession, UnitJitPlan, run_test_case};
#[cfg(all(feature = "mir-clif", feature = "run", not(feature = "test-device")))]
mod clif_cases_public;
#[cfg(all(feature = "mir-clif", feature = "run", not(feature = "test-device")))]
pub use clif_cases_public::{CaseDeviceSession, UnitJitPlan, run_test_case};
#[cfg(feature = "mir-clif")]
mod clif_host;
#[cfg(all(feature = "mir-clif", feature = "run"))]
mod clif_jit;
#[cfg(feature = "mir-clif")]
/// CLIF runtime registration for build-time `praefixum` evaluation, owned by `clif_host`.
pub use clif_host::register_clif_runtime;
#[cfg(all(feature = "mir-clif", feature = "run"))]
mod clif_registry;
#[cfg(feature = "device-runtime")]
/// Explicit cluster configuration, worker service, and package execution over opened workers.
pub mod cluster;
mod cmd;
// The composite plan documents mirror private KIR lowering records; they compile only
// with the `kir` lane that carries the `radix-kir-lower` dependency.
#[cfg(feature = "kir")]
pub(crate) mod composite_plan;
#[cfg(feature = "device-runtime")]
mod device;
mod device_eligibility_report;
#[cfg(all(feature = "run", feature = "device", feature = "device-runtime"))]
/// Private KIR inspection and target printer output (compile-time only).
pub mod device_kernels;
mod dispatch;
mod embedded_locale;
/// Extraction of runtime support sources embedded in this binary.
pub(crate) mod embedded_runtime;
#[cfg(feature = "hir-fhir")]
mod fhir;
/// GitHub source package downloads.
pub mod github_install;
#[cfg(feature = "hir-go")]
mod go_build;
#[cfg(feature = "hir-go")]
mod go_recipe;
#[cfg(feature = "device-runtime")]
mod host_factory;
#[cfg(feature = "run")]
mod host_run;
#[cfg(all(test, feature = "run", feature = "kir", feature = "device-runtime"))]
#[path = "inference_metal_admission_test.rs"]
mod inference_metal_admission_test;
#[cfg(all(feature = "run", feature = "kir"))]
mod kir_build;
#[cfg(all(feature = "run", feature = "kir"))]
/// Compile-only KIR emission for built-in target profiles.
pub mod kir_document;
pub mod leaf_screen;
#[cfg(feature = "hir-rust")]
mod library_link;
/// Managed local source-library snapshots.
pub mod local_install;
mod locale;
mod manifest;
#[cfg(all(test, feature = "run", feature = "kir", feature = "device-runtime"))]
#[path = "metal_text_measure_test.rs"]
mod metal_text_measure_test;
/// Package MIR preparation and runner-facing orchestration.
pub mod mir;
#[cfg(any(feature = "hir-ts", feature = "hir-swift"))]
mod module_order;
#[cfg(all(test, feature = "kir"))]
// Projection-plan fixtures have no production caller; keep their module test-only.
mod packed_projection;
#[cfg(feature = "hir-ts")]
mod product;
#[cfg(feature = "hir-python")]
mod python_build;
/// Supported-version check and interpreter discovery for emitted programs.
pub mod python_version;
#[cfg(feature = "hir-rust")]
mod runtime_dependency;
#[cfg(any(feature = "hir-rust", feature = "hir-go", feature = "hir-ts"))]
mod runtime_sources;
#[cfg(feature = "hir-rust")]
mod rust_runtime_dependency;
/// Product-side checks that a selected backend is compiled into this binary.
pub mod target_gate;
/// Interpreter requirements exposed by standard target recipes.
pub mod target_recipe;
mod temp_dir;
mod test_route;
// Source build orchestration and its tests require the optional TypeScript backend.
#[cfg(feature = "hir-swift")]
mod swift_package;
#[cfg(all(test, feature = "hir-swift"))]
#[path = "swift_package_test.rs"]
mod swift_package_test;
#[cfg(feature = "hir-ts")]
mod ts_build;
#[cfg(feature = "hir-ts")]
mod ts_package;
#[cfg(all(test, feature = "hir-ts"))]
#[path = "ts_package_test.rs"]
mod ts_package_test;
#[cfg(feature = "hir-ts")]
mod ts_project;
#[cfg(feature = "hir-ts")]
mod ts_recipe;
#[cfg(feature = "hir-ts")]
mod ts_runtime;

#[cfg(feature = "hir-rust")]
#[cfg(test)]
/// Test-only binding-shape verification owned by `binding`.
pub(crate) use binding::verify_library_binding_shapes;

/// Map a native architecture/OS pair to the embedded runtime's archive triple.
///
/// Accepts Rust's architecture and OS spellings. `None` means the pair is not
/// in the `macOS`/`Linux` `aarch64`/`x86_64` table, not that a toolchain was probed and
/// failed. Linux entries select `GNU` triples; this is not cross-compilation or
/// host-environment detection.
pub(crate) fn host_target_triple(arch: &str, os: &str) -> Option<String> {
    match (arch, os) {
        ("aarch64", "macos") => Some("aarch64-apple-darwin".to_owned()),
        ("x86_64", "macos") => Some("x86_64-apple-darwin".to_owned()),
        ("aarch64", "linux") => Some("aarch64-unknown-linux-gnu".to_owned()),
        ("x86_64", "linux") => Some("x86_64-unknown-linux-gnu".to_owned()),
        _ => None,
    }
}

/// Binding loading and verification owned by the public `binding` module.
pub use binding::{
    load_target_bindings, verify_library_bindings, verify_library_bindings_with_diagnostic_policy,
};
#[cfg(feature = "hir-rust")]
/// Rust runtime selection and package diagnostics owned by `cargo`.
pub(crate) use cargo::{
    RustCrateRoot, RustRuntimePlan, package_host_selection_diagnostic,
    rust_runtime_plan_for_package,
};
#[cfg(feature = "hir-rust")]
#[cfg(test)]
/// Test access to generated-crate writing and Cargo invocations owned by `cargo`.
pub(crate) use cargo::{
    emit_generated_crate_with_runtime_plan, invoke_cargo_build, invoke_cargo_build_library,
};
// Generated-crate emission is exposed only for package tests; production uses
// the runtime-plan-aware orchestration in `cargo`.
#[cfg(feature = "hir-rust")]
#[cfg(test)]
/// Test access to default generated-crate emission owned by `cargo`.
pub use cargo::emit_generated_crate;
#[cfg(all(feature = "mir-clif", feature = "run"))]
/// Forked per-case JIT execution of `faber test`, owned by `clif_cases`.
pub use clif_cases::{
    ForkAttemptSpec, JitCaseExecutor, run_attempts_parallel, run_image_or_refuse,
};
#[cfg(all(feature = "mir-clif", feature = "run"))]
/// JIT execution and pre-execution fallback policy owned by `clif_jit`.
pub use clif_jit::{
    DefaultDecline, EngineBanner, FailureRendering, KernelRouting, StagedScratch, cmd_run_clif_jit,
    run_default_engine_or_decline, run_staged_engine_or_decline,
};
#[cfg(feature = "mir-clif")]
/// Cranelift package compilation entry point owned by `cmd`.
pub use cmd::compile_clif_package_input;
/// Package command routing, checking, and build entry points owned by `cmd`.
pub use cmd::{
    CHECKS_BUT_DOES_NOT_LOWER, CheckTargetRefusalStep, DeviceAdviceRequest, KernelPolicy,
    cmd_build, cmd_check_package, cmd_check_package_with_routing, cmd_emit_package,
    emitted_host_target, should_treat_as_package_from_args, use_package_compiler,
    use_package_compiler_for_build, use_package_compiler_for_emit_from_args,
    use_package_compiler_from_args,
};
/// Package compilation and process-level diagnostic reporting owned by `cmd`.
pub use cmd::{
    compile_package_input, compile_package_metal_text, fail_compilation, fail_with_diagnostic,
    report_diagnostics_and_exit_mode, standalone_linked_compile_result,
};
#[cfg(feature = "hir-go")]
/// Generated Go program execution owned by `go_build::go_program`.
pub use go_build::go_program::cmd_run_go;
#[cfg(feature = "hir-go")]
#[cfg(test)]
/// Test access to Go layout, source materialization, and builds owned by `go_build`.
pub(crate) use go_build::{GoBuildLayout, emit_go_module, invoke_go_build_default};
#[cfg(feature = "run")]
pub use host_run::{run_c as cmd_run_c, run_python as cmd_run_python, run_swift as cmd_run_swift};
/// Manifest device inputs owned by `manifest`.
pub(crate) use manifest::manifest_device_inputs;
/// Manifest reader-locale selection owned by `manifest`.
pub(crate) use manifest::manifest_locale;
/// Emitted-host worker resolution owned by `manifest`.
pub use manifest::resolve_emitted_host_threads;
/// Product manifest validation owned by `manifest`.
pub(crate) use manifest::validate_manifest;
/// Manifest data and product policy owned by `manifest`; the build-target helper is aliased here.
pub use manifest::{
    DeviceChoice, FaberManifest, ManifestProduct, ManifestProductEmit, ManifestProductKind,
    ManifestProductShaders, ManifestProductWasm, ProvidersChoice, manifest_declared_build_target,
    manifest_declares_library, manifest_package_build_target as manifest_build_target_for_input,
    read_manifest, resolve_deterministic_kernels, resolve_diagnostic_policy, resolve_format_width,
    resolve_providers, resolve_safe_kernels,
};
#[cfg(feature = "run")]
/// Runner device/provider configuration resolution owned by `manifest`.
pub use manifest::{
    manifest_device_choice, manifest_device_stream_chunk_bytes, resolve_amd_device_libs,
    resolve_cpu_threads, resolve_cuda_libdevice, resolve_device_selection,
    resolve_stream_chunk_bytes,
};
#[cfg(any(feature = "run", feature = "mir-clif"))]
/// Validated package MIR consumer boundary owned by the public `mir` module.
pub use mir::{with_interpreted_lowered_package_mir, with_lowered_package_mir};
#[cfg(feature = "hir-ts")]
/// Staged browser build with optional source postprocessing owned by `product`.
pub(crate) use product::build_browser_product_with_postprocess;
#[cfg(test)]
#[cfg(feature = "hir-ts")]
/// Browser product test entry points owned by `product`.
pub(crate) use product::{build_browser_product, build_browser_product_static_assets};
use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use radix::module::driver::Config;
use radix::program::discovery::PackageSpec;
use radix::program::library::{LibraryInterfaceCache, LibraryResolver, LockedLibraryPackage};
use std::path::{Path, PathBuf};
/// Unique staging-path allocation owned by `temp_dir`.
pub(crate) use temp_dir::unique_temp_sibling;
/// Package test analysis and source filtering owned by `test_route`.
pub use test_route::{analyze_package_for_tests, test_source_filter_for_input};
#[cfg(feature = "hir-ts")]
pub use {
    ts_build::cmd_run_ts,
    ts_project::{TsProjectFile, TsProjectFiles, plan_ts_project},
};

/// Package-routing override forwarded to emitted-host `faber run --target` launchers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostRunRouting {
    /// Force package compilation (`--package`).
    pub package: bool,
    /// Force standalone single-file compilation without package discovery (`--no-package`).
    pub no_package: bool,
}

/// Copy a single source file into an isolated scratch subdirectory so `--no-package` builds
/// cannot discover ancestor manifests or sibling modules.
///
/// # Errors
///
/// Returns `IO001` if reading the input source, creating the staging directory, or writing the
/// staged file fails.
pub fn stage_no_package_source(input: &Path, scratch: &Path) -> Result<PathBuf, Box<Diagnostic>> {
    let source = std::fs::read_to_string(input).map_err(|err| {
        Box::new(
            Diagnostic::io_error(input, &err)
                .with_bridged_id(radix::module::diagnostics::DiagnosticId::SourceReadFailed),
        )
    })?;
    let source_dir = scratch.join("no-package-source");
    std::fs::create_dir_all(&source_dir).map_err(|err| {
        Box::new(
            Diagnostic::io_error(&source_dir, &err)
                .with_bridged_id(radix::module::diagnostics::DiagnosticId::SourceStageFailed),
        )
    })?;
    let file_name = input
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("main.fab"));
    let staged = source_dir.join(file_name);
    std::fs::write(&staged, source).map_err(|err| {
        Box::new(
            Diagnostic::io_error(&staged, &err)
                .with_bridged_id(radix::module::diagnostics::DiagnosticId::SourceStageFailed),
        )
    })?;
    Ok(staged)
}

/// Rewrite diagnostic file paths that point at a temporary `--no-package` staging copy back to
/// the caller's original source path before the staging directory is deleted.
pub fn remap_staged_diagnostic_paths(
    diagnostics: &mut [Diagnostic],
    staged: &Path,
    original: &Path,
) {
    let staged_display = staged.display().to_string();
    let staged_canonical = staged
        .canonicalize()
        .ok()
        .map(|path| path.display().to_string());
    let original_display = original.display().to_string();
    for diag in diagnostics {
        let matches_staged = diag.file == staged_display
            || staged_canonical
                .as_deref()
                .is_some_and(|canonical| diag.file == canonical);
        if matches_staged {
            diag.file = original_display.clone();
        }
    }
}

/// Obtain a repository-shaped cache root containing the embedded runtime files.
///
/// First use can create directories and extract files; later calls reuse a
/// digest-named completed extraction. `None` means extraction or its completion
/// check failed, without a diagnostic. The returned path is a shared cache,
/// not an owned temporary directory for callers to remove. This public wrapper
/// also serves the CLI binary, which cannot access crate-visible library items.
#[must_use]
pub fn embedded_runtime_root() -> Option<PathBuf> {
    embedded_runtime::embedded_runtime_root()
}

/// The Faber cache directory, for build output that has no checkout to live in.
/// A public wrapper for the CLI binary, like `embedded_runtime_root`.
#[must_use]
pub fn cache_dir() -> PathBuf {
    embedded_runtime::cache_dir()
}

/// Resolve the analysis target used by a package execution route.
///
/// A MIR-backed `config.target` wins; otherwise an existing manifest supplies
/// its explicit or implicit build target. Only an input without a manifest
/// falls back to `MirClif`. A manifest default can therefore select a HIR
/// artifact target: this function resolves policy, not executable capability or
/// backend availability. The caller must still admit the selected route.
///
/// Manifest discovery/loading happens before the explicit-target preference,
/// so an explicit MIR target does not bypass a malformed package manifest.
///
/// # Errors
///
/// Returns discovery, manifest-read, or target-selection diagnostics from
/// `manifest_build_target_for_input`; never substitutes a default on error.
pub fn executed_lane_analysis_target(
    config: &Config,
    input: &Path,
) -> Result<Target, Box<Diagnostic>> {
    let manifest_target = manifest_build_target_for_input(input)?;
    if is_mir_backed_target(config.target) {
        return Ok(config.target);
    }
    match manifest_target {
        Some(target) => Ok(target),
        None => Ok(Target::MirClif),
    }
}

/// Positive set of MIR-backed configuration targets honored by execution routing.
///
/// HIR artifacts are excluded. Membership does not assert that a backend feature
/// is enabled or that a particular execution engine supports the target.
fn is_mir_backed_target(target: Target) -> bool {
    matches!(
        target,
        Target::MirStepper
            | Target::MirWasm
            | Target::MirClif
            | Target::MirMetal
            | Target::MirSexp
            | Target::MirScena
    )
}

/// Built-in locale inventory and decompression owned by `embedded_locale`.
pub(crate) use embedded_locale::{EMBEDDED_LOCALE_IDS, load_embedded_locale_pack};
/// Reader-locale discovery owned by `locale`.
pub use locale::available_locales;
/// Embedded pack-loader callback construction owned by `locale`.
pub use locale::embedded_locale_pack_loader;
/// Emission keyword-surface selection owned by `locale`.
pub use locale::locale_pack_for_emit;
/// Locale-aware configuration and pack resolution owned by `locale`.
pub use locale::{
    DEFAULT_CODE_LOCALE, config_with_locale, default_config_with_locale,
    embedded_conversion_locale_pack, load_locale_pack_for_input,
    locale_pack_for_emit_with_diagnostic, no_package_config_with_locale, product_locale_base,
};

/// Package manifest filename used by product discovery and policy adapters.
pub(super) const MANIFEST_FILE: &str = "faber.toml";

/// Lexically normalize the current directory, using `.` if querying it fails.
///
/// The fallback preserves a usable diagnostic base but is not guaranteed absolute.
fn resolution_base() -> std::path::PathBuf {
    radix::program::paths::normalize_path(
        &std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")),
    )
}

/// Construct a missing-manifest I/O diagnostic for an input resolved against CWD.
///
/// Does not inspect the path: the caller decides that it is missing. Supplies
/// `package_path_missing`, normalized `path`, `base`, and `artifact` facts using
/// the platform message for OS error 2. No output is printed.
pub fn missing_package_path_diagnostic(path: &Path) -> Box<Diagnostic> {
    let path = absolutize_path(path);
    let base = resolution_base();
    let error = std::io::Error::from_raw_os_error(2);
    Box::new(
        crate::package_diagnostic_error(format!(
            "cannot read manifest resolved against '{}' (path '{}'): {error}",
            base.display(),
            path.display()
        ))
        .with_phase(radix::module::diagnostics::DiagnosticPhase::Io)
        .with_file(path.display().to_string())
        .with_arg("issue", "package_path_missing")
        .with_arg("path", path.display().to_string())
        .with_arg("base", base.display().to_string())
        .with_arg("artifact", "manifest"),
    )
}

/// Enrich a reader-pack read diagnostic with product-level path facts.
///
/// A diagnostic already carrying all of `path`, `base`, and `artifact`, or whose
/// message lacks the recognized reader-pack spelling, is returned unchanged.
/// Otherwise the quoted pack path supplies the file and parent-directory base;
/// path facts and `locale_pack_missing` are appended, and the message is rewritten
/// when its read-error suffix can be found. Existing arguments are not deduplicated.
/// This is a text-format adapter, not another filesystem probe or diagnostic print.
pub fn attach_path_diagnostic_context(mut diagnostic: Box<Diagnostic>) -> Box<Diagnostic> {
    if ["path", "base", "artifact"]
        .iter()
        .all(|name| diagnostic.args.iter().any(|arg| arg.name == *name))
    {
        return diagnostic;
    }

    // This boundary recognizes an existing diagnostic format rather than rereading the pack:
    // a second probe could observe different filesystem state and hide the original failure.
    let Some(pack_path) = locale_pack_path_from_diagnostic(&diagnostic.message) else {
        return diagnostic;
    };
    let base = pack_path.parent().unwrap_or_else(|| Path::new("."));
    let read_marker = ": cannot read reader pack '";
    if let Some(read_start) = diagnostic.message.find(read_marker) {
        let read_start = read_start + read_marker.len();
        if let Some(error_start) = diagnostic.message[read_start..].find("': ") {
            let error_start = read_start + error_start + 3;
            diagnostic.message = format!(
                "cannot read locale pack '{}' resolved against '{}': {}",
                pack_path.display(),
                base.display(),
                &diagnostic.message[error_start..]
            );
        }
    }
    diagnostic.file = pack_path.display().to_string();
    diagnostic
        .args
        .push(radix::module::diagnostics::DiagnosticArg::new(
            "issue",
            "locale_pack_missing",
        ));
    diagnostic
        .args
        .push(radix::module::diagnostics::DiagnosticArg::new(
            "path",
            pack_path.display().to_string(),
        ));
    diagnostic
        .args
        .push(radix::module::diagnostics::DiagnosticArg::new(
            "base",
            base.display().to_string(),
        ));
    diagnostic
        .args
        .push(radix::module::diagnostics::DiagnosticArg::new(
            "artifact",
            "locale pack",
        ));
    diagnostic
}

/// Extract a quoted pack path from the recognized reader-pack error message.
///
/// `None` leaves an unrelated or differently formatted diagnostic untouched.
fn locale_pack_path_from_diagnostic(message: &str) -> Option<PathBuf> {
    if !message.contains("cannot read reader pack") {
        return None;
    }
    let marker = " pack '";
    let start = message.find(marker)? + marker.len();
    let end = message[start..].find("':")? + start;
    Some(PathBuf::from(&message[start..end]))
}

/// Resolve a CLI path against CWD and remove lexical `.`/`..` components.
///
/// Absolute inputs retain their root. This neither canonicalizes symlinks nor
/// requires the path to exist, and a failed CWD query falls back to `.` rather
/// than returning an error. Resolving before normalization keeps a relative `.`
/// from becoming an empty compiler-discovery input. Ambient path policy belongs
/// here rather than in the explicit-input package compiler API.
pub fn absolutize_path(path: &Path) -> std::path::PathBuf {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        resolution_base().join(path)
    };
    radix::program::paths::normalize_path(&path)
}

/// Discover the package containing `input`, reading and validating its manifest
/// when it is manifest-backed.
///
/// Accepts a directory, manifest, or entry file, including relative paths. The
/// compiler discovers the source graph shape; this wrapper additionally reads
/// and applies product validation if the discovered manifest still exists. It
/// returns a path specification, not analyzed HIR, and creates no output files.
/// Legacy manifestless discovery remains available through the compiler.
///
/// # Errors
///
/// Returns the discovery diagnostic when the package cannot be located, or the
/// manifest diagnostic when a present manifest cannot be read or validated.
pub fn discover_package(input: &Path) -> Result<PackageSpec, Box<Diagnostic>> {
    let path = absolutize_path(input);
    let spec =
        match radix::program::discovery::discover_package_with_base(&path, &resolution_base()) {
            Ok(spec) => spec,
            Err(diagnostic) if diagnostic.issue() == Some("package_path_missing") => {
                return Err(missing_package_path_diagnostic(&path));
            }
            Err(diagnostic) => return Err(diagnostic),
        };
    if spec.manifest_backed {
        let manifest_path = spec.package_root.join(MANIFEST_FILE);
        if manifest_path.exists() {
            let manifest = read_manifest(&manifest_path)?;
            validate_manifest(&manifest, &manifest_path)?;
        }
    }
    Ok(spec)
}

/// Product routing decision for a `faber test` input.
///
/// This classifies where the command should continue, not whether discovery or
/// analysis has succeeded. `test_input_route` suppresses discovery errors so
/// the chosen route can issue its own diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestInputRoute {
    /// Bare single-file MIR runner (no package graph).
    SingleFile,
    /// Package analysis + linking, including a single file under a package root.
    Package,
    /// Directory discovered without a manifest; report guidance rather than use `main.fab`.
    ManifestLessDirectory,
}

/// Guidance text for testing a directory discovered without a package manifest.
///
/// This is message text, not a diagnostic code or a filesystem check.
pub const MANIFEST_LESS_TEST_MESSAGE: &str =
    "no faber.toml found; testing a library requires a package root";

/// Recognize an existing `.fab` file or an extensionless regular script file.
pub(crate) fn is_runnable_source_file(path: &Path) -> bool {
    path.is_file()
        && matches!(
            path.extension().and_then(std::ffi::OsStr::to_str),
            Some("fab") | None
        )
}

/// Recognize an existing `.fab`, `.proba`, or extensionless regular-file input.
fn is_test_source_file(path: &Path) -> bool {
    path.is_file()
        && matches!(
            path.extension().and_then(std::ffi::OsStr::to_str),
            Some("fab" | "proba") | None
        )
}

/// Select the `faber test` route for `path`.
///
/// A single `.fab`, `.proba`, or extensionless script uses package analysis, whether or not a
/// manifest backs it, so imports resolve and a standalone file loads only its own closure. The
/// `--no-package` override forces the single-file route for source-file inputs. A directory without
/// `faber.toml` is rejected with [`MANIFEST_LESS_TEST_MESSAGE`] instead of the legacy `main.fab`
/// fallback.
///
/// The override applies only to existing source files. Discovery errors fall
/// back to `SingleFile` for such files and `Package` for other inputs, allowing
/// the command route to diagnose them; this function never returns diagnostics.
pub fn test_input_route(path: &Path, no_package: bool) -> TestInputRoute {
    let path = absolutize_path(path);
    if is_test_source_file(&path) && no_package {
        return TestInputRoute::SingleFile;
    }
    match discover_package(&path) {
        Ok(spec) if spec.manifest_backed => TestInputRoute::Package,
        Ok(_) if is_test_source_file(&path) => TestInputRoute::Package,
        Ok(_) if path.is_dir() => TestInputRoute::ManifestLessDirectory,
        _ if is_test_source_file(&path) => TestInputRoute::SingleFile,
        _ => TestInputRoute::Package,
    }
}

/// Derive package and generated-Cargo paths for a CLI input without writing them.
///
/// Relative paths are resolved against CWD. The compiler derives a sanitized
/// package/binary name from the manifest or a legacy directory name; this does
/// not perform the product validation done by `discover_package`, nor imply
/// that the selected target will use Cargo.
///
/// # Errors
///
/// Returns layout-discovery I/O or manifest-read diagnostics.
pub fn discover_build_layout(
    input: &Path,
) -> Result<radix::program::discovery::BuildLayout, Box<Diagnostic>> {
    radix::program::discovery::discover_build_layout(&absolutize_path(input))
}

/// Recognize a manifest filename, directory, or file below a manifest as package input.
///
/// Resolves relative inputs before delegating to compiler discovery's predicate.
/// Naming `faber.toml` is sufficient even if absent; other files must exist.
/// This performs filesystem probes but neither reads nor validates a manifest.
pub fn is_manifest_backed_or_directory_package_input(input: &Path) -> bool {
    radix::program::discovery::is_manifest_backed_or_directory_package_input(&absolutize_path(
        input,
    ))
}

/// Heuristically detect a top-level import outside `faber:` and `norma:`.
///
/// Used to choose graph-aware compilation when runnable output needs imported
/// definitions linked rather than left external. Despite the name, this does
/// not check for a manifest: callers decide whether the heuristic is appropriate.
/// Only existing `.fab` files are read, using the source frontmatter locale when present and
/// otherwise the default `en` reader pack. CLI locale overrides are supplied by callers that
/// have one. This is a routing probe, not semantic validation; failures return false.
///
/// Returns false on source-read, peeling, selected-reader-pack, or lexical failure. This is not
/// semantic validation and does not print the suppressed read/lexical diagnostics.
/// Whether an existing `.fab` file's only Faber section is a test.
///
/// Reads and splits the file with the default reader after extension and
/// existence checks. Read, peel, or split failure returns false so the actual
/// command path reports the error; this probe never diagnoses.
pub fn manifestless_file_is_test_only(path: &Path) -> bool {
    if !is_runnable_source_file(path) {
        return false;
    }
    let Ok(raw_source) = std::fs::read_to_string(path) else {
        return false;
    };
    radix::module::driver::split_frontmatter(&raw_source)
        .map(|split| split.is_test_only())
        .unwrap_or(false)
}

/// Whether a source file contains IR sections but no runnable source program.
pub fn manifestless_file_is_ir_only(path: &Path) -> bool {
    if !is_runnable_source_file(path) {
        return false;
    }
    std::fs::read_to_string(path)
        .ok()
        .and_then(|source| {
            radix::module::driver::split_frontmatter(&source)
                .ok()
                .map(|split| split.is_ir_only())
        })
        .unwrap_or(false)
}

/// Whether a source file is an IR-only `+++ sexp hir` document supported by this build.
pub fn manifestless_file_is_hir_only(
    #[cfg_attr(not(feature = "hir-fhir"), allow(unused_variables))] path: &Path,
) -> bool {
    #[cfg(not(feature = "hir-fhir"))]
    {
        false
    }
    #[cfg(feature = "hir-fhir")]
    {
        if !is_runnable_source_file(path) {
            return false;
        }
        std::fs::read_to_string(path)
            .ok()
            .and_then(|source| {
                radix::module::driver::split_frontmatter(&source)
                    .ok()
                    .map(|split| split.is_ir_only() && split.hir_section().is_some())
            })
            .unwrap_or(false)
    }
}

/// Whether a source file is an IR-only document whose tier `faber run` cannot load.
pub fn manifestless_file_is_unsupported_ir_only(path: &Path) -> bool {
    manifestless_file_is_ir_only(path) && !manifestless_file_is_hir_only(path)
}

pub fn manifestless_file_declares_non_kernel_import(path: &Path) -> bool {
    manifestless_file_declares_non_kernel_import_with_locale(path, None)
}

pub fn manifestless_file_declares_non_kernel_import_with_locale(
    path: &Path,
    cli_locale: Option<&str>,
) -> bool {
    manifestless_file_declares_import_matching_with_locale(path, cli_locale, |import_path| {
        !radix::module::kernel::is_kernel_import_path(import_path)
            && !import_path.starts_with("norma:")
    })
}

/// Whether an existing `.fab` file declares an import of a `norma:` library module.
///
/// A routing probe like [`manifestless_file_declares_non_kernel_import_with_locale`]: read,
/// locale, or lexical failures return false without diagnostics.
pub fn manifestless_file_declares_norma_import_with_locale(
    path: &Path,
    cli_locale: Option<&str>,
) -> bool {
    manifestless_file_declares_import_matching_with_locale(path, cli_locale, |import_path| {
        import_path.starts_with("norma:")
    })
}

/// Whether an existing `.fab` file declares any import, including kernel and `norma:` modules.
///
/// This is a routing probe rather than semantic validation. Read, locale, or lexical failures
/// return false without diagnostics; source frontmatter selects the reader pack unless a CLI
/// locale is supplied.
pub(crate) fn manifestless_file_declares_import(path: &Path) -> bool {
    manifestless_file_declares_import_matching_with_locale(path, None, |_| true)
}

fn manifestless_file_declares_import_matching_with_locale(
    path: &Path,
    cli_locale: Option<&str>,
    include: impl Fn(&str) -> bool,
) -> bool {
    if !is_runnable_source_file(path) {
        return false;
    }
    let Ok(raw_source) = std::fs::read_to_string(path) else {
        return false;
    };
    let display_name = path.display().to_string();
    let Ok(peeled) = radix::module::driver::peel_raw_source(&display_name, &raw_source) else {
        return false;
    };
    let locale = peeled
        .frontmatter
        .as_ref()
        .and_then(|frontmatter| frontmatter.locale())
        .or(cli_locale);
    let code_pack = if let Some(locale) = locale {
        load_locale_pack_for_input(path, Some(locale))
            .ok()
            .flatten()
    } else {
        default_config_with_locale(Target::HirTypeScript)
            .ok()
            .and_then(|config| config.locale_pack)
    };
    let Some(code_pack) = code_pack else {
        return false;
    };

    // Routing is decided before either run's normal compile/parse or the package command's
    // compile/parse, so their parse result cannot be passed here. Keep this pre-parse probe to
    // one lexer pass; routing only needs import keywords and their source strings.
    let lex = radix::module::lexer::lex_with_locale_pack(peeled.body, &code_pack);
    if !lex.success() {
        return false;
    }
    let significant: Vec<usize> = lex
        .tokens
        .iter()
        .enumerate()
        .filter_map(|(index, token)| (!token.kind.is_trivia()).then_some(index))
        .collect();
    let mut brace_depth = 0_usize;
    for (position, &index) in significant.iter().enumerate() {
        if brace_depth == 0
            && keyword_identity(&lex, index) == Some("importa")
            && import_source_after(&lex, &significant, position)
                .is_some_and(|source| include(source))
        {
            return true;
        }
        match &lex.tokens[index].kind {
            radix::module::lexer::TokenKind::LBrace => brace_depth += 1,
            radix::module::lexer::TokenKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
            _ => {}
        }
    }
    false
}

/// Resolve a lexed word through the selected reader pack's canonical keyword identity.
fn keyword_identity(lex: &radix::module::lexer::LexResult, index: usize) -> Option<&str> {
    let radix::module::lexer::TokenKind::Ident(symbol) = &lex.tokens.get(index)?.kind else {
        return None;
    };
    lex.reader_keyword_latin_keys
        .get(lex.interner.resolve(*symbol))
        .map(String::as_str)
}

/// Find the source string of a sugar, target, or record-form import without parsing its bindings.
fn import_source_after<'a>(
    lex: &'a radix::module::lexer::LexResult,
    significant: &[usize],
    import: usize,
) -> Option<&'a str> {
    let first = *significant.get(import + 1)?;
    if lex.tokens[first].kind == radix::module::lexer::TokenKind::LBrace {
        let mut field = import + 2;
        while let Some(&index) = significant.get(field) {
            if lex.tokens[index].kind == radix::module::lexer::TokenKind::RBrace
                || lex.tokens[index].kind == radix::module::lexer::TokenKind::Eof
            {
                break;
            }
            if keyword_identity(lex, index) == Some("ex") {
                let equals = *significant.get(field + 1)?;
                let value = *significant.get(field + 2)?;
                if lex.tokens[equals].kind == radix::module::lexer::TokenKind::Eq {
                    if let radix::module::lexer::TokenKind::String(symbol) = &lex.tokens[value].kind
                    {
                        return Some(lex.interner.resolve(*symbol));
                    }
                }
            }
            field += 1;
        }
        return None;
    }

    let source = *significant.get(import + 2)?;
    let follows_source_marker = keyword_identity(lex, first) == Some("ex");
    let is_target_slot = matches!(
        &lex.tokens[first].kind,
        radix::module::lexer::TokenKind::Ident(_)
    ) && keyword_identity(lex, first).is_none();
    if !follows_source_marker && !is_target_slot {
        return None;
    }
    match &lex.tokens[source].kind {
        radix::module::lexer::TokenKind::String(symbol) => Some(lex.interner.resolve(*symbol)),
        _ => None,
    }
}

// Count calls on this thread so route tests can detect repeated cache preparation.
#[cfg(test)]
thread_local! {
    /// Number of `library_cache_with_config` calls on this test thread.
    pub(crate) static LIBRARY_CACHE_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Construct a library-interface cache using this config and product locale loading.
///
/// The cache is returned for later preparation; construction does not analyze
/// interfaces. Tests also increment the thread-local preparation counter.
pub(crate) fn library_cache_with_config(config: &Config) -> LibraryInterfaceCache {
    #[cfg(test)]
    LIBRARY_CACHE_BUILDS.with(|builds| builds.set(builds.get() + 1));
    LibraryInterfaceCache::with_config(config).with_locale_loader(load_locale_pack_for_input)
}

#[cfg(feature = "hir-rust")]
/// Construct a default-config interface cache with the same product locale loader.
pub(crate) fn library_cache_default() -> LibraryInterfaceCache {
    LibraryInterfaceCache::with_config(&product_locale_base())
        .with_locale_loader(load_locale_pack_for_input)
}

/// Choose explicit `library_home` or the product's default library-location probe.
///
/// This is independent of reader-pack location. The compiler receives a resolver
/// with an explicit home rather than performing ambient workspace discovery.
pub(crate) fn library_resolver_from_config(
    config: &radix::module::driver::Config,
) -> LibraryResolver {
    if let Some(path) = config.library_home.as_ref() {
        return crate::library::with_embedded_norma_fallback(LibraryResolver::new(path.clone()));
    }
    crate::library::default_library_resolver()
}

/// Providers whose lock rows may be used without manifest dependency entries.
///
/// All other undeclared rows are excluded so a lockfile alone cannot expose an
/// arbitrary interface root for import. Absolute interface roots are permitted
/// by the lock format and are resolved by the lockfile API.
const PLATFORM_DEFAULT_PROVIDERS: &[&str] = &["norma"];

/// Build a library resolver for a package root, attaching `faber.toml`
/// dependencies and `faber.lock` interface roots when present.
///
/// `package_root` must identify the package directory; it is not absolutized or
/// discovered here. Without a manifest file the config/default resolver is
/// returned unchanged. Otherwise dependencies are validated against the optional
/// lock before only declared or platform-default rows are installed.
///
/// A package declaring its own library provider can resolve self-imports from
/// its source root; an existing locked provider entry takes precedence. Reads
/// manifests and locks but does not fetch dependencies or load their interfaces.
///
/// # Errors
///
/// Returns the diagnostics when the manifest or lockfile cannot be read, when
/// the lock fails dependency validation, or when the lock index cannot be built.
pub fn library_resolver_for_package(
    config: &radix::module::driver::Config,
    package_root: &std::path::Path,
) -> Result<LibraryResolver, Vec<Diagnostic>> {
    let resolver = library_resolver_from_config(config);
    let manifest_path = package_root.join(MANIFEST_FILE);
    if !manifest_path.is_file() {
        return Ok(resolver);
    }
    let manifest = match read_manifest(&manifest_path) {
        Ok(manifest) => manifest,
        Err(diag) => return Err(vec![*diag]),
    };
    let lock = match radix::program::lockfile::read_lock(package_root) {
        Ok(lock) => lock,
        Err(diag) => return Err(vec![*diag]),
    };
    let lock_diags = radix::program::lockfile::validate_dependencies_against_lock(
        package_root,
        &manifest.dependencies,
        lock.as_ref(),
    );
    if lock_diags.iter().any(Diagnostic::is_error) {
        return Err(lock_diags);
    }

    let mut locked = std::collections::BTreeMap::new();
    if let Some(lock) = lock.as_ref() {
        let lock_index = radix::program::lockfile::lock_index(
            &package_root.join(radix::program::lockfile::LOCK_FILE),
            lock,
        )?;
        for package in lock_index.values() {
            let declared = manifest.dependencies.contains_key(&package.name)
                || PLATFORM_DEFAULT_PROVIDERS.contains(&package.name.as_str());
            // Lock entries alone must not grant import visibility to undeclared providers.
            // The platform provider is the only implicit exception in this product policy.
            if !declared {
                continue;
            }
            locked.insert(
                package.name.clone(),
                LockedLibraryPackage {
                    name: package.name.clone(),
                    version: package.version.clone(),
                    interface_root: package.interface_root_path_for(package_root),
                },
            );
        }
    }
    // A library package's checkout name need not match its provider name.
    // Resolve provider self-imports from its own source root in that case,
    // while retaining the authority of an existing lock entry.
    if let Some(library) = manifest.library.as_ref() {
        locked
            .entry(library.provider.clone())
            .or_insert_with(|| LockedLibraryPackage {
                name: manifest.package.name.clone(),
                version: manifest.package.version.clone(),
                interface_root: package_root.join(&manifest.paths.source),
            });
    }
    Ok(resolver.with_package_lock(manifest.dependencies, locked))
}

/// Supply product callbacks for package analysis in `radix-program`.
///
/// Constructing this value has no I/O effects. When invoked, its callbacks load
/// reader packs, validate product manifest policy, and resolve package libraries;
/// those operations can return their own diagnostics. Graph analysis itself
/// remains compiler-owned.
pub fn faber_analysis_seams() -> radix::program::analyze::AnalysisSeams {
    radix::program::analyze::AnalysisSeams {
        locale_loader: load_locale_pack_for_input,
        manifest_validator: validate_product_manifest_for_spec,
        resolver_for_package: library_resolver_for_package,
    }
}

/// Supply analysis callbacks and feature-enabled package source assemblers.
///
/// Go, TypeScript, Swift, and Python hooks own their package source assembly; each is present
/// only with its matching backend feature. Shared dispatch and Rust assembly remain in `radix-program`.
/// This only constructs callback values: compilation, file writing, and diagnostics occur when a
/// consumer invokes the hooks under their respective contracts. A hook's presence does not itself
/// admit a target or provide a build/run route.
pub fn faber_emission_seams() -> radix::program::emit::EmissionSeams {
    let seams = radix::program::emit::EmissionSeams::with_analysis(faber_analysis_seams());
    #[cfg(feature = "mir-wasm")]
    let seams = radix::program::emit::EmissionSeams {
        mir: Some(mir::faber_mir_seams()),
        ..seams
    };
    #[cfg(feature = "hir-go")]
    let seams = radix::program::emit::EmissionSeams {
        emit_go: go_build::generate_package_go_result,
        ..seams
    };
    #[cfg(feature = "hir-ts")]
    let seams = radix::program::emit::EmissionSeams {
        emit_ts: ts_package::generate_package_ts_result,
        ..seams
    };
    #[cfg(feature = "hir-swift")]
    let seams = radix::program::emit::EmissionSeams {
        emit_swift: swift_package::generate_package_swift_result,
        ..seams
    };
    #[cfg(feature = "hir-python")]
    let seams = radix::program::emit::EmissionSeams {
        emit_python: python_build::package::generate_package_python_emission,
        ..seams
    };
    seams
}

/// Read/validate a discovered spec's product manifest, discarding the loaded value.
///
/// Delegates manifest-presence policy and diagnostics to `manifest_for_spec`.
fn validate_product_manifest_for_spec(spec: &PackageSpec) -> Result<(), Box<Diagnostic>> {
    manifest::manifest_for_spec(spec).map(|_| ())
}

#[cfg(test)]
mod test_support;

#[cfg(test)]
mod library_resolver_lock_test;

#[cfg(test)]
mod frontmatter_integration_test;

#[cfg(test)]
mod proba_integration_test;

#[cfg(all(feature = "run", test))]
mod proba_runner_test;

#[cfg(all(feature = "interpreter", test))]
#[path = "imported_conversation_recv_test.rs"]
mod imported_conversation_recv_test;

#[cfg(all(feature = "interpreter", test))]
#[path = "../package_test.rs"]
mod tests;

#[cfg(all(feature = "mir-clif", test))]
#[path = "../package_clif_cli_test.rs"]
mod package_clif_cli_test;

#[cfg(all(feature = "run", feature = "mir-clif", test))]
#[path = "../package_bisect_jit_test.rs"]
mod package_bisect_jit_test;

#[cfg(all(test, feature = "hir-go"))]
mod go_struct_error_test;

#[cfg(all(test, feature = "hir-go"))]
mod go_kernel_product_test;

#[cfg(all(test, feature = "hir-go"))]
mod go_imported_kernel_generic_test;

#[cfg(test)]
#[path = "../package_text_contract_test.rs"]
mod text_contract_tests;

// Exercise CPU-only route selection specifically when the device runtime is absent.
#[cfg(all(test, not(feature = "device-runtime")))]
#[path = "feature_isolation_test.rs"]
mod feature_isolation_test;
