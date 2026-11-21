//! Native C toolchain orchestration for a complete package module set.
//!
//! `radix::program::c::build_package_c` owns package analysis, warning policy,
//! cross-module C naming/arena agreement, and translation-unit emission. This
//! module supplies its output directory, compiles every returned unit separately,
//! and links their objects into one host executable. It does not lower HIR/MIR,
//! resolve imports, or implement the C runtime, which is header-only in
//! `runtime/c/faber.h` and extracted from the sources embedded in Faber.
//!
//! The caller supplies a C configuration and a layout for the same package.
//! Output goes under the layout's Cargo target directory in `faber/c`: sources,
//! `obj/` objects, and a `bin/` executable. Compiler lookup precedes extraction
//! and emission; a missing runtime may still leave extracted cache files. There
//! is no per-package lock or transactional publication here, so callers must
//! coordinate concurrent builds that share these paths. No rollback or cleanup
//! restores overwritten outputs; failures can leave partial files or stale
//! artifacts, and a previous executable is not guaranteed to survive linking.
//!
//! Compilation diagnostics are printed before returning their failure; tool
//! diagnostics are returned unprinted. Successful analysis diagnostics and C
//! compiler stderr are forwarded to the user. Child stdout is discarded; tools
//! have no deadline. `cmd` chooses the route and layout, prints a successful
//! artifact path, and uses `CBuildFailure::exit` for process-level failure policy.

use radix::module::diagnostics::Diagnostic;
use radix::program::discovery::BuildLayout;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Host compiler drivers in preference order, not three retry attempts.
/// `gcc` and `clang` permit hosts without a `cc` alias; after a file is selected,
/// a launch or compilation failure does not try the next driver.
const COMPILERS: [&str; 3] = ["cc", "gcc", "clang"];

/// Native executable produced by a successful compile-and-link sequence.
///
/// Success records the chosen path, not an execution or portability proof.
#[derive(Debug)]
pub(crate) struct CProgram {
    /// Executable under the layout's `faber/c/bin/`, named by `binary_name()`.
    /// The file is not opened or run after the linker reports success.
    pub(crate) binary: PathBuf,
}

/// A failed build, preserving whether diagnostics have already reached stderr.
/// Neither variant promises cleanup or removal of a previous executable.
#[derive(Debug)]
pub(crate) enum CBuildFailure {
    /// Analysis, planning, or C emission failed. `build_c_program` has already
    /// printed this diagnostic batch; retain it for compile-failure exit policy.
    Compilation(Vec<Diagnostic>),
    /// Compiler/runtime discovery, output-directory creation, or a C tool step
    /// failed. The boxed diagnostic has not yet been printed by this builder.
    Tool(Box<Diagnostic>),
}

impl CBuildFailure {
    /// Report any still-unprinted failure and terminate without unwinding.
    ///
    /// Compilation failures print only the summary and derive status from their
    /// retained diagnostics. Tool failures render with `diagnostic_mode` and the
    /// optional locale pack, then use the shared diagnostic-status policy.
    /// `None` means no pack is available, not that reporting is suppressed.
    pub(crate) fn exit(
        self,
        locale_pack: Option<&radix::module::locale::LocalePack>,
        diagnostic_mode: radix::services::DiagnosticMode,
    ) -> ! {
        match self {
            Self::Compilation(diagnostics) => {
                eprintln!("compilation failed");
                crate::exit_status::exit_for_compile_failure(&diagnostics)
            }
            Self::Tool(diagnostic) => crate::package::build_recipe::report_and_exit_mode(
                std::slice::from_ref(&*diagnostic),
                locale_pack,
                diagnostic_mode,
            ),
        }
    }
}

/// Construct an unprinted package diagnostic carrying the caller's stable issue.
fn issue(message: impl Into<String>, issue: &str) -> Box<Diagnostic> {
    Box::new(crate::package_diagnostic_error(message).with_arg("issue", issue))
}

/// Select the first driver file on process `PATH`, or `c_compiler_unavailable`.
/// No process is launched and executable permissions are not tested here.
fn find_compiler() -> Result<PathBuf, Box<Diagnostic>> {
    find_compiler_on_path(std::env::var_os("PATH").as_deref())
}

/// Use an explicit `PATH`-shaped value without mutating process environment.
/// `None` searches nowhere; driver preference takes priority over directory order
/// across different driver names. File-only lookup delegates to `build_recipe`.
fn find_compiler_on_path(path: Option<&std::ffi::OsStr>) -> Result<PathBuf, Box<Diagnostic>> {
    for compiler in COMPILERS {
        if let Some(found) = crate::package::build_recipe::find_tool(compiler, path) {
            return Ok(found);
        }
    }
    Err(issue(
        "building a C package needs `cc`, `gcc` or `clang` on PATH, and none was found",
        "c_compiler_unavailable",
    ))
}

/// Materialize embedded support sources and select their `runtime/c` directory.
/// Returns `c_runtime_unavailable` if extraction yields no root or the include
/// directory is absent. This checks the directory, not `faber.h` itself: a missing
/// header inside an existing directory is diagnosed later by the C compiler.
fn runtime_include_dir() -> Result<PathBuf, Box<Diagnostic>> {
    let root = crate::package::embedded_runtime::embedded_runtime_root().ok_or_else(|| {
        Box::new(
            crate::package_diagnostic_error(
                "the embedded C runtime could not be materialized: no embedded runtime root",
            )
            .with_arg("issue", "c_runtime_unavailable")
            .with_arg("detail", "no embedded runtime root"),
        )
    })?;
    let include = root.join("runtime").join("c");
    if include.is_dir() {
        Ok(include)
    } else {
        Err(Box::new(
            crate::package_diagnostic_error(format!(
                "the embedded C runtime could not be materialized: no header directory at {}",
                include.display()
            ))
            .with_arg("issue", "c_runtime_unavailable")
            .with_arg(
                "detail",
                format!("no header directory at {}", include.display()),
            ),
        ))
    }
}

fn compiler_output_directory_error(
    path: &Path,
    compiler: &Path,
    step: &str,
    step_issue: &str,
    error: &std::io::Error,
) -> Box<Diagnostic> {
    let detail = format!("failed to create '{}': {error}", path.display());
    Box::new(
        crate::package_diagnostic_error(detail.clone())
            .with_arg("issue", step_issue)
            .with_arg("step", step)
            .with_arg("compiler", compiler.display().to_string())
            .with_arg("detail", detail),
    )
}

/// Run one compile/link step with captured output and no timeout or shell.
///
/// Spawn/wait or nonzero status failures carry `step_issue`, `step`, `compiler`,
/// and `detail`; rejection includes stderr, not stdout. On success, return stderr
/// decoded with UTF-8 replacement and trimmed at the end. The caller forwards it
/// so warnings are not silently lost; stdout is discarded on either outcome.
fn run_compiler(
    compiler: &Path,
    args: &[&std::ffi::OsStr],
    step: &str,
    step_issue: &str,
) -> Result<String, Box<Diagnostic>> {
    let output = Command::new(compiler)
        .args(args)
        .output()
        .map_err(|error| {
            Box::new(
                crate::package_diagnostic_error(format!(
                    "cannot run the C compiler '{}': {error}",
                    compiler.display()
                ))
                .with_arg("issue", step_issue)
                .with_arg("step", step)
                .with_arg("compiler", compiler.display().to_string())
                .with_arg("detail", error.to_string()),
            )
        })?;
    if !output.status.success() {
        return Err(Box::new(
            crate::package_diagnostic_error(format!(
                "{step} with '{}' failed: {}",
                compiler.display(),
                String::from_utf8_lossy(&output.stderr).trim_end()
            ))
            .with_arg("issue", step_issue)
            .with_arg("step", step)
            .with_arg("compiler", compiler.display().to_string())
            .with_arg(
                "detail",
                String::from_utf8_lossy(&output.stderr)
                    .trim_end()
                    .to_string(),
            ),
        ));
    }
    Ok(String::from_utf8_lossy(&output.stderr)
        .trim_end()
        .to_string())
}

/// Emit a package's C translation units, compile each, and link a host binary.
///
/// `config` must select the C target with the desired reader and warning policy;
/// `input` identifies a discoverable package and `layout` must describe that same
/// package. The caller coordinates access to shared output paths. `release`
/// chooses `-O2` instead of `-O0`; it does not change the artifact directory or add
/// a cross-compilation target. The link always uses the selected compiler driver
/// and `-lm`, with no manifest build/run recipe or extra user flags applied here.
///
/// Source output is rooted at `layout.cargo_target_dir/faber/c`. Existing outputs
/// may be overwritten; neither failure nor success removes old object files.
/// Successful analysis diagnostics use `diagnostic_mode` and `locale_pack`
/// (`None` means no rendering pack); C tool stderr is forwarded separately.
/// Returning `CProgram` proves only that every invoked tool exited successfully.
///
/// # Errors
///
/// Returns `Compilation` for analysis/planning/emission diagnostics, already
/// printed. Returns an unprinted `Tool` diagnostic for `c_compiler_unavailable`,
/// `c_runtime_unavailable`, `c_compile_failed`, or `c_link_failed`. The first
/// failure stops the sequence; no tool is retried and no rollback is attempted.
pub(crate) fn build_c_program(
    config: &radix::module::driver::Config,
    input: &Path,
    layout: &BuildLayout,
    release: bool,
    locale_pack: Option<&radix::module::locale::LocalePack>,
    diagnostic_mode: radix::services::DiagnosticMode,
) -> Result<CProgram, CBuildFailure> {
    let tool = |diagnostic: Box<Diagnostic>| CBuildFailure::Tool(diagnostic);
    let compiler = find_compiler().map_err(tool)?;
    let include = runtime_include_dir().map_err(tool)?;
    let c_root = layout.cargo_target_dir.join("faber").join("c");
    let options = match config.host_worker_count {
        Some(count) => {
            radix::program::c::CPackageOptions::new(c_root.clone()).with_host_worker_count(count)
        }
        None => radix::program::c::CPackageOptions::new(c_root.clone()),
    };
    let build = match radix::program::c::build_package_c(
        config,
        input,
        &options,
        &crate::package::faber_analysis_seams(),
    ) {
        Ok(build) => build,
        Err(diagnostics) => {
            crate::postprocess::print_diagnostics(&diagnostics, diagnostic_mode, locale_pack);
            return Err(CBuildFailure::Compilation(diagnostics));
        }
    };
    // The C emitter has already baked the worker policy into the entry translation unit.
    // The compiler has applied warning policy already. Only surviving warnings
    // reach this path; printing them here preserves diagnostics on successful builds.
    crate::postprocess::print_diagnostics(&build.diagnostics, diagnostic_mode, locale_pack);

    let optimize = if release { "-O2" } else { "-O0" };
    let obj_dir = c_root.join("obj");
    std::fs::create_dir_all(&obj_dir).map_err(|error| {
        tool(compiler_output_directory_error(
            &obj_dir,
            &compiler,
            "compiling",
            "c_compile_failed",
            &error,
        ))
    })?;
    let mut objects = Vec::with_capacity(build.units.len());
    for unit in &build.units {
        let stem = unit
            .path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("unit");
        let object = obj_dir.join(format!("{stem}.o"));
        let args: Vec<&std::ffi::OsStr> = vec![
            std::ffi::OsStr::new("-pthread"),
            optimize.as_ref(),
            std::ffi::OsStr::new("-c"),
            unit.path.as_os_str(),
            std::ffi::OsStr::new("-I"),
            include.as_os_str(),
            std::ffi::OsStr::new("-o"),
            object.as_os_str(),
        ];
        let warnings =
            run_compiler(&compiler, &args, "compiling", "c_compile_failed").map_err(tool)?;
        forward_compiler_warnings(&warnings);
        objects.push(object);
    }

    let bin_dir = c_root.join("bin");
    std::fs::create_dir_all(&bin_dir).map_err(|error| {
        tool(compiler_output_directory_error(
            &bin_dir,
            &compiler,
            "linking",
            "c_link_failed",
            &error,
        ))
    })?;
    let binary = bin_dir.join(layout.binary_name());
    // Use the builder's exact unit set, not a directory glob: stale objects from
    // renamed or removed modules must never contribute symbols to this link.
    let mut args: Vec<&std::ffi::OsStr> = objects.iter().map(|object| object.as_os_str()).collect();
    args.push(std::ffi::OsStr::new("-pthread"));
    args.push(std::ffi::OsStr::new("-lm"));
    args.push(std::ffi::OsStr::new("-o"));
    args.push(binary.as_os_str());
    let warnings = run_compiler(&compiler, &args, "linking", "c_link_failed").map_err(tool)?;
    forward_compiler_warnings(&warnings);
    Ok(CProgram { binary })
}

/// Forward nonempty, already-decoded tool stderr with one trailing newline.
/// This bypasses diagnostic localization/modes because it is the host compiler's
/// own report; `run_compiler` has already removed its trailing whitespace.
fn forward_compiler_warnings(stderr: &str) {
    if !stderr.is_empty() {
        eprintln!("{stderr}");
    }
}

#[cfg(all(feature = "interpreter", test))]
#[path = "c_build_test.rs"]
mod tests;
