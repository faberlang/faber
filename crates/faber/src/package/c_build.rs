//! Native C package build.
//!
//! The compiler emits one C translation unit per package module
//! ([`radix::program::c::build_package_c`]); this module compiles the unit
//! set with the host C compiler and links the binary. The runtime is
//! header-only (`runtime/c/faber.h`, embedded in the faber binary), so the
//! compile needs only the include path and the link needs `-lm`.
//!
//! The C compiler is probed from PATH as `cc`, then `gcc`, then `clang`; a
//! host with none of them fails closed with a named issue before any file is
//! written.

use radix::module::diagnostics::Diagnostic;
use radix::program::discovery::BuildLayout;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The C compilers a package build accepts, in probe order. `cc` is the
/// platform's mandated driver (clang on macOS, often gcc on Linux); naming
/// `gcc` and `clang` keeps the need's promise on hosts without a `cc`
/// alias.
const COMPILERS: [&str; 3] = ["cc", "gcc", "clang"];

/// A built C program: its binary path.
#[derive(Debug)]
pub(crate) struct CProgram {
    pub(crate) binary: PathBuf,
}

/// Why a C program did not build.
#[derive(Debug)]
pub(crate) enum CBuildFailure {
    /// The package did not compile; its diagnostics were already collected.
    Compilation(Vec<Diagnostic>),
    /// Emission succeeded but a tool step failed; one named diagnostic.
    Tool(Box<Diagnostic>),
}

impl CBuildFailure {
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

fn issue(message: impl Into<String>, issue: &str) -> Box<Diagnostic> {
    Box::new(crate::package_diagnostic_error(message).with_arg("issue", issue))
}

/// The first C compiler on PATH, or the named refusal.
fn find_compiler() -> Result<PathBuf, Box<Diagnostic>> {
    find_compiler_on_path(std::env::var_os("PATH").as_deref())
}

/// [`find_compiler`] over a caller-supplied `PATH`-shaped value, so the
/// unavailable-compiler refusal is testable without mutating the process
/// environment.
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

/// The embedded `runtime/c` include directory, materialized from the binary's
/// embedded runtime sources.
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

/// Run the C compiler for one step, failing with its stderr on rejection.
/// On success the captured stderr is returned — compile warnings — for the
/// caller to forward: the build's own contract is that warnings reach the
/// user, and capturing them silently would hide them.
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

/// Build the package at `input` to a native binary: emit the per-module C
/// translation units under `target/faber/c`, compile each, and link the
/// binary. A missing compiler or runtime fails by name before any file is
/// written; the package analysis's surviving warnings are printed and the C
/// compiler's own warnings go to stderr.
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
    let options = radix::program::c::CPackageOptions::new(c_root.clone());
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
    // The analysis passed under the caller's warn policy; its warnings ride
    // the successful build (the Python adapter's shape) instead of vanishing.
    crate::postprocess::print_diagnostics(&build.diagnostics, diagnostic_mode, locale_pack);

    let optimize = if release { "-O2" } else { "-O0" };
    let obj_dir = c_root.join("obj");
    std::fs::create_dir_all(&obj_dir).map_err(|error| {
        tool(issue(
            format!("failed to create '{}': {error}", obj_dir.display()),
            "c_compile_failed",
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
        tool(issue(
            format!("failed to create '{}': {error}", bin_dir.display()),
            "c_link_failed",
        ))
    })?;
    let binary = bin_dir.join(layout.binary_name());
    let mut args: Vec<&std::ffi::OsStr> = objects.iter().map(|object| object.as_os_str()).collect();
    args.push(std::ffi::OsStr::new("-lm"));
    args.push(std::ffi::OsStr::new("-o"));
    args.push(binary.as_os_str());
    let warnings = run_compiler(&compiler, &args, "linking", "c_link_failed").map_err(tool)?;
    forward_compiler_warnings(&warnings);
    Ok(CProgram { binary })
}

/// A successful compile or link step's captured stderr, forwarded verbatim:
/// the C compiler's warnings reach the user exactly as the build's own
/// diagnostics do.
fn forward_compiler_warnings(stderr: &str) {
    if !stderr.is_empty() {
        eprintln!("{stderr}");
    }
}

#[cfg(test)]
#[path = "c_build_test.rs"]
mod tests;
