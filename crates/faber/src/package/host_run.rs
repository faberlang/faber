//! Run source through emitted Python, C, and Swift host programs.
//!
//! Go and TypeScript own dedicated build/run modules because they require project recipes. These
//! adapters keep their generated files in unique temporary directories, attach the resolved
//! worker policy to the code-generation config, and forward the emitted program's exit status.

use radix::module::codegen::Target;
use radix::module::driver::{Config, HostWorkerCount};
use std::path::Path;
use std::process::Command;

fn config(
    target: Target,
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    workers: HostWorkerCount,
    diagnostic_mode: radix::services::DiagnosticMode,
) -> (Config, Option<radix::module::locale::LocalePack>) {
    let (config, pack) = match super::config_with_locale(target, input, locale, diagnostics_locale)
    {
        Ok(pair) => pair,
        Err(diag) => crate::package::build_recipe::report_and_exit_mode(
            std::slice::from_ref(&*diag),
            None,
            diagnostic_mode,
        ),
    };
    (
        config
            .with_device_mode(device_mode)
            .with_host_worker_count(workers),
        pack,
    )
}

fn scratch() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("faber-emitted-run-")
        .tempdir()
        .unwrap_or_else(|error| {
            eprintln!("error: could not create emitted-program scratch directory: {error}");
            crate::exit_status::exit_cant_create();
        })
}

fn launch(program: &str, path: &Path, args: &[String], cwd: &Path) -> ! {
    match Command::new(program)
        .arg(path)
        .args(args)
        .current_dir(cwd)
        .status()
    {
        Ok(status) => std::process::exit(crate::package::build_recipe::exit_code_of(status)),
        Err(error) => {
            eprintln!("error: failed to execute `{program}`: {error}");
            crate::exit_status::exit_unavailable();
        }
    }
}

/// Build and run the Python package/file emitter.
#[cfg(feature = "hir-python")]
pub fn run_python(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    workers: HostWorkerCount,
    args: &[String],
    diagnostic_mode: radix::services::DiagnosticMode,
) -> ! {
    let target = registered_target("python");
    let requirement = match super::target_recipe::interpreter_requirement(target.as_str()) {
        Some(requirement) => requirement,
        None => {
            eprintln!("error: target recipe has no interpreter requirement");
            crate::exit_status::exit_software();
        }
    };
    let interpreter = match super::python_version::check_interpreter_requirement(&requirement) {
        Ok(interpreter) => interpreter,
        Err(diag) => crate::package::build_recipe::report_and_exit_mode(
            std::slice::from_ref(&diag),
            None,
            diagnostic_mode,
        ),
    };
    let input = super::absolutize_path(input);
    let (config, pack) = config(
        target,
        &input,
        locale,
        diagnostics_locale,
        device_mode,
        workers,
        diagnostic_mode,
    );
    let scratch = scratch();
    let layout = match super::cmd::build_layout::discover_build_layout(&input, scratch.path()) {
        Ok(layout) => layout,
        Err(diag) => crate::package::build_recipe::report_and_exit_mode(
            std::slice::from_ref(&*diag),
            pack.as_ref(),
            diagnostic_mode,
        ),
    };
    let entry = match super::python_build::build_python_program(
        &config,
        &input,
        &layout,
        scratch.path(),
        false,
        false,
        pack.as_ref(),
        diagnostic_mode,
    ) {
        Ok(entry) => entry,
        Err(diagnostics) => crate::package::build_recipe::report_and_exit_mode(
            &diagnostics,
            pack.as_ref(),
            diagnostic_mode,
        ),
    };
    match Command::new(&interpreter)
        .arg(&entry)
        .args(args)
        .current_dir(&std::env::current_dir().unwrap_or_else(|_| layout.package_root.clone()))
        .status()
    {
        Ok(status) => std::process::exit(crate::package::build_recipe::exit_code_of(status)),
        Err(error) => {
            eprintln!(
                "error: faber python target failed to run '{}': {error}",
                interpreter.display()
            );
            crate::exit_status::exit_unavailable();
        }
    }
}

/// Build and run the C package emitter.
#[cfg(feature = "hir-c")]
pub fn run_c(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    workers: HostWorkerCount,
    args: &[String],
    diagnostic_mode: radix::services::DiagnosticMode,
) -> ! {
    let input = super::absolutize_path(input);
    let target = registered_target("c");
    let (config, pack) = config(
        target,
        &input,
        locale,
        diagnostics_locale,
        device_mode,
        workers,
        diagnostic_mode,
    );
    let scratch = scratch();
    let layout = match super::cmd::build_layout::discover_build_layout(&input, scratch.path()) {
        Ok(layout) => layout,
        Err(diag) => crate::package::build_recipe::report_and_exit_mode(
            std::slice::from_ref(&*diag),
            pack.as_ref(),
            diagnostic_mode,
        ),
    };
    let program = match super::c_build::build_c_program(
        &config,
        &input,
        &layout,
        false,
        pack.as_ref(),
        diagnostic_mode,
    ) {
        Ok(program) => program,
        Err(failure) => failure.exit(pack.as_ref(), diagnostic_mode),
    };
    match Command::new(&program.binary)
        .args(args)
        .current_dir(std::env::current_dir().unwrap_or_else(|_| layout.package_root.clone()))
        .status()
    {
        Ok(status) => std::process::exit(crate::package::build_recipe::exit_code_of(status)),
        Err(error) => {
            eprintln!(
                "error: failed to execute '{}': {error}",
                program.binary.display()
            );
            crate::exit_status::exit_unavailable();
        }
    }
}

/// Compile and run the Swift source output.
#[cfg(feature = "hir-swift")]
pub fn run_swift(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    workers: HostWorkerCount,
    args: &[String],
    diagnostic_mode: radix::services::DiagnosticMode,
) -> ! {
    let input = super::absolutize_path(input);
    let target = registered_target("swift");
    let (config, pack) = config(
        target,
        &input,
        locale,
        diagnostics_locale,
        device_mode,
        workers,
        diagnostic_mode,
    );
    let result = if super::cmd::use_package_compiler(target, &input, false) {
        super::cmd::package_compile_result(&config, &input, target)
    } else {
        radix::module::Compiler::new(config.clone()).compile(&input)
    };
    crate::postprocess::print_diagnostics(&result.diagnostics, diagnostic_mode, pack.as_ref());
    let Some(output) = result.output else {
        crate::package::cmd::fail_compilation(&result.diagnostics);
    };
    let source = radix::services::output_code(output);
    let scratch = scratch();
    let output = scratch.path().join("faber-run.swift");
    if let Err(error) = std::fs::write(&output, source) {
        eprintln!("error: failed to write '{}': {error}", output.display());
        crate::exit_status::exit_cant_create();
    }
    launch(
        "swift",
        &output,
        args,
        &std::env::current_dir()
            .unwrap_or_else(|_| input.parent().unwrap_or(Path::new(".")).to_path_buf()),
    )
}

#[cfg(not(feature = "hir-python"))]
pub fn run_python(
    _: &Path,
    _: Option<&str>,
    _: Option<&str>,
    _: radix::module::driver::DeviceMode,
    _: HostWorkerCount,
    _: &[String],
    _: radix::services::DiagnosticMode,
) -> ! {
    unavailable("python")
}

#[cfg(not(feature = "hir-c"))]
pub fn run_c(
    _: &Path,
    _: Option<&str>,
    _: Option<&str>,
    _: radix::module::driver::DeviceMode,
    _: HostWorkerCount,
    _: &[String],
    _: radix::services::DiagnosticMode,
) -> ! {
    unavailable("c")
}

#[cfg(not(feature = "hir-swift"))]
pub fn run_swift(
    _: &Path,
    _: Option<&str>,
    _: Option<&str>,
    _: radix::module::driver::DeviceMode,
    _: HostWorkerCount,
    _: &[String],
    _: radix::services::DiagnosticMode,
) -> ! {
    unavailable("swift")
}

#[allow(dead_code)]
fn unavailable(name: &str) -> ! {
    crate::package::target_gate::exit_target_not_in_this_build(registered_target(name))
}

fn registered_target(name: &str) -> Target {
    match super::target_gate::target_for_cli_spelling(name) {
        Some(target) => target,
        None => {
            eprintln!("error: Faber has no `{name}` target registered");
            crate::exit_status::exit_unavailable();
        }
    }
}
