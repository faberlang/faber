//! Run source through emitted Python, C, and Swift host programs.
//!
//! Go and TypeScript own dedicated build/run modules because they require project recipes. These
//! adapters keep their generated files in unique temporary directories, attach the resolved
//! worker policy to the code-generation config, and forward the emitted program's exit status.

use super::{HostRunRouting, stage_no_package_source};
use radix::module::codegen::Target;
use radix::module::driver::{Config, HostWorkerCount};
use std::path::Path;
use std::process::Command;

fn config(
    target: Target,
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    kernel: super::KernelPolicy,
    workers: HostWorkerCount,
    routing: HostRunRouting,
    diagnostic_mode: radix::services::DiagnosticMode,
) -> (Config, Option<radix::module::locale::LocalePack>) {
    let resolved = if routing.no_package {
        super::no_package_config_with_locale(target, locale, diagnostics_locale)
    } else {
        super::config_with_locale(target, input, locale, diagnostics_locale)
    };
    let (config, pack) = match resolved {
        Ok(pair) => pair,
        Err(diag) => crate::package::build_recipe::report_and_exit_mode(
            std::slice::from_ref(&*diag),
            None,
            diagnostic_mode,
        ),
    };
    (
        kernel
            .apply(config, (!routing.no_package).then_some(input))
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

#[allow(dead_code)]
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
    kernel: super::KernelPolicy,
    workers: HostWorkerCount,
    routing: HostRunRouting,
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
        kernel,
        workers,
        routing,
        diagnostic_mode,
    );
    let scratch = scratch();
    let effective_input = if routing.no_package {
        match stage_no_package_source(&input, scratch.path()) {
            Ok(staged) => staged,
            Err(diag) => {
                drop(scratch);
                crate::package::build_recipe::report_and_exit_mode(
                    std::slice::from_ref(&*diag),
                    pack.as_ref(),
                    diagnostic_mode,
                );
            }
        }
    } else {
        input.clone()
    };
    let layout =
        match super::cmd::build_layout::discover_build_layout(&effective_input, scratch.path()) {
            Ok(layout) => layout,
            Err(diag) => {
                drop(scratch);
                crate::package::build_recipe::report_and_exit_mode(
                    std::slice::from_ref(&*diag),
                    pack.as_ref(),
                    diagnostic_mode,
                );
            }
        };
    let entry = match super::python_build::build_python_program(
        &config,
        &effective_input,
        &layout,
        scratch.path(),
        false,
        false,
        pack.as_ref(),
        diagnostic_mode,
    ) {
        Ok(entry) => entry,
        Err(mut diagnostics) => {
            if routing.no_package {
                super::remap_staged_diagnostic_paths(&mut diagnostics, &effective_input, &input);
            }
            drop(scratch);
            crate::package::build_recipe::report_and_exit_mode(
                &diagnostics,
                pack.as_ref(),
                diagnostic_mode,
            );
        }
    };
    let result = Command::new(&interpreter)
        .arg(&entry)
        .args(args)
        .current_dir(&std::env::current_dir().unwrap_or_else(|_| layout.package_root.clone()))
        .status();
    drop(scratch);
    match result {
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
    kernel: super::KernelPolicy,
    workers: HostWorkerCount,
    routing: HostRunRouting,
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
        kernel,
        workers,
        routing,
        diagnostic_mode,
    );
    let scratch = scratch();
    let effective_input = if routing.no_package {
        match stage_no_package_source(&input, scratch.path()) {
            Ok(staged) => staged,
            Err(diag) => {
                drop(scratch);
                crate::package::build_recipe::report_and_exit_mode(
                    std::slice::from_ref(&*diag),
                    pack.as_ref(),
                    diagnostic_mode,
                );
            }
        }
    } else {
        input.clone()
    };
    let layout =
        match super::cmd::build_layout::discover_build_layout(&effective_input, scratch.path()) {
            Ok(layout) => layout,
            Err(diag) => {
                drop(scratch);
                crate::package::build_recipe::report_and_exit_mode(
                    std::slice::from_ref(&*diag),
                    pack.as_ref(),
                    diagnostic_mode,
                );
            }
        };
    let program = match super::c_build::build_c_program(
        &config,
        &effective_input,
        &layout,
        false,
        pack.as_ref(),
        diagnostic_mode,
    ) {
        Ok(program) => program,
        Err(failure) => {
            drop(scratch);
            failure.exit(pack.as_ref(), diagnostic_mode);
        }
    };
    let result = Command::new(&program.binary)
        .args(args)
        .current_dir(std::env::current_dir().unwrap_or_else(|_| layout.package_root.clone()))
        .status();
    drop(scratch);
    match result {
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
    kernel: super::KernelPolicy,
    workers: HostWorkerCount,
    routing: HostRunRouting,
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
        kernel,
        workers,
        routing,
        diagnostic_mode,
    );
    let result = if !routing.no_package
        && super::cmd::use_package_compiler(target, &input, routing.package)
    {
        super::cmd::package_compile_result(&config, &input, target, &[])
    } else if routing.no_package {
        let source = match std::fs::read_to_string(&input) {
            Ok(source) => source,
            Err(error) => {
                let diag = radix::module::Diagnostic::io_error(&input, &error)
                    .with_bridged_id(radix::module::diagnostics::DiagnosticId::SourceReadFailed);
                crate::package::build_recipe::report_and_exit_mode(
                    std::slice::from_ref(&diag),
                    pack.as_ref(),
                    diagnostic_mode,
                );
            }
        };
        radix::module::Compiler::new(config.clone())
            .compile_str(&input.display().to_string(), &source)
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
        drop(scratch);
        eprintln!("error: failed to write '{}': {error}", output.display());
        crate::exit_status::exit_cant_create();
    }
    let cwd = std::env::current_dir()
        .unwrap_or_else(|_| input.parent().unwrap_or(Path::new(".")).to_path_buf());
    let status = Command::new("swift")
        .arg(&output)
        .args(args)
        .current_dir(&cwd)
        .status();
    drop(scratch);
    match status {
        Ok(status) => std::process::exit(crate::package::build_recipe::exit_code_of(status)),
        Err(error) => {
            eprintln!("error: failed to execute `swift`: {error}");
            crate::exit_status::exit_unavailable();
        }
    }
}

#[cfg(not(feature = "hir-python"))]
pub fn run_python(
    _: &Path,
    _: Option<&str>,
    _: Option<&str>,
    _: super::KernelPolicy,
    _: HostWorkerCount,
    _: HostRunRouting,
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
    _: super::KernelPolicy,
    _: HostWorkerCount,
    _: HostRunRouting,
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
    _: super::KernelPolicy,
    _: HostWorkerCount,
    _: HostRunRouting,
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
