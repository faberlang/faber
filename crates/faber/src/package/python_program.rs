//! Python-target execution for `faber run`.
//!
//! The interpreter is resolved and version-checked before package compilation, then that same
//! executable runs the generated entry. Package-owned builds use their normal target tree;
//! manifestless inputs are redirected beneath a process-specific temporary root.

use std::path::{Path, PathBuf};
use std::process::Command;

use radix::module::codegen::Target;

/// Build a Python package and run its emitted entry with the selected interpreter.
///
/// Python 3.9 is the minimum supported interpreter. A refusal includes the found and required
/// versions; successful execution inherits standard streams and forwards program arguments.
pub fn cmd_run_python(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    program_args: &[String],
    diagnostic_mode: radix::services::DiagnosticMode,
) -> ! {
    let interpreter = match super::python_version::check_python_interpreter() {
        Ok(interpreter) => interpreter,
        Err(diagnostic) => super::build_recipe::report_and_exit_mode(
            std::slice::from_ref(&diagnostic),
            None,
            diagnostic_mode,
        ),
    };
    let input = super::absolutize_path(input);
    let (config, locale_pack) =
        match super::config_with_locale(Target::HirPython, &input, locale, diagnostics_locale) {
            Ok(pair) => pair,
            Err(diagnostic) => super::build_recipe::report_and_exit_mode(
                std::slice::from_ref(&*diagnostic),
                None,
                diagnostic_mode,
            ),
        };
    let config = config.with_device_mode(device_mode);
    let scratch = run_scratch_root(std::process::id());
    let layout = match super::cmd::discover_build_layout(&input, &scratch) {
        Ok(layout) => layout,
        Err(diagnostic) => super::build_recipe::report_and_exit_mode(
            std::slice::from_ref(&*diagnostic),
            locale_pack.as_ref(),
            diagnostic_mode,
        ),
    };
    let entry = match super::python_build::build_python_program(
        &config,
        &input,
        &layout,
        Path::new("."),
        false,
        false,
        locale_pack.as_ref(),
        diagnostic_mode,
    ) {
        Ok(entry) => entry,
        Err(diagnostics) => super::build_recipe::report_and_exit_mode(
            &diagnostics,
            locale_pack.as_ref(),
            diagnostic_mode,
        ),
    };
    let cwd = std::env::current_dir().unwrap_or_else(|_| layout.package_root.clone());
    match Command::new(&interpreter)
        .arg(entry)
        .args(program_args)
        .current_dir(cwd)
        .status()
    {
        Ok(status) => std::process::exit(super::build_recipe::exit_code_of(status)),
        Err(error) => {
            let diagnostic = crate::package_diagnostic_error(format!(
                "faber python target failed to run '{}': {error}",
                interpreter.display()
            ))
            .with_arg("issue", "package_python_run_failed");
            super::build_recipe::report_and_exit_mode(
                std::slice::from_ref(&diagnostic),
                locale_pack.as_ref(),
                diagnostic_mode,
            )
        }
    }
}

/// Process-specific scratch base used for manifestless source runs.
fn run_scratch_root(process_id: u32) -> PathBuf {
    std::env::temp_dir().join(format!("faber-run-python-{process_id}"))
}
