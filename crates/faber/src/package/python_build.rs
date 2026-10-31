//! Package Python builds: write the compiler's planned module set and the
//! entry, then print the entry path.
//!
//! The compiler owns the assembly ([`radix::program::emit::
//! compile_package_result`]): every sibling unit is emitted as its own
//! importable module file with the imports the per-unit emitter spells
//! (`import planum as geometry`), and the entry travels as the compile
//! output. The build writes the set under `target/faber/python` — an
//! explicit `--out-dir` relocates it — with the entry as `main.py`, so
//! running `python3 main.py` resolves the sibling imports from the same
//! directory (or a nested package directory, which Python 3 treats as a
//! namespace package).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use radix::module::diagnostics::Diagnostic;
use radix::program::discovery::BuildLayout;

use super::faber_emission_seams;

const PYTHON_TARGET: radix::module::codegen::Target = radix::module::codegen::Target::HirPython;

/// The entry file every Python package build writes.
const ENTRY_FILE: &str = "main.py";

/// Write the package's Python module set and return the entry path.
///
/// Compilation diagnostics are printed here (the Go adapter's shape) so the
/// caller only reports the failure exit.
pub(crate) fn build_python_program(
    config: &radix::module::driver::Config,
    input: &Path,
    layout: &BuildLayout,
    out_dir: &Path,
    format: bool,
    linter: bool,
    locale_pack: Option<&radix::module::locale::LocalePack>,
    diagnostic_mode: radix::services::DiagnosticMode,
) -> Result<PathBuf, Vec<Diagnostic>> {
    let result =
        radix::program::emit::compile_package_result(config, input, &faber_emission_seams());
    crate::postprocess::print_diagnostics(
        &result.compile_result.diagnostics,
        diagnostic_mode,
        locale_pack,
    );
    let Some(output) = result.compile_result.output else {
        return Err(result.compile_result.diagnostics);
    };
    let entry_code = match output {
        radix::module::Output::Python(python) => python.code,
        _ => {
            return Err(vec![
                crate::package_diagnostic_error(
                    "python package compilation produced no Python output",
                )
                .with_file(input.display().to_string())
                .with_arg("issue", "package_python_emit_failed")
                .with_arg("target", "python"),
            ]);
        }
    };
    let output_dir = python_output_dir(layout, out_dir);
    write_python_module_set(
        &output_dir,
        &entry_code,
        &result.python_modules,
        format,
        linter,
    )
    .map_err(|diag| vec![diag])?;
    Ok(output_dir.join(ENTRY_FILE))
}

/// Where the module set lands: the package's `target/faber/python`, or the
/// caller's explicit `--out-dir` (the CLI default `.` means no relocation was
/// requested, matching the manifest-backed Go and TypeScript builds that own
/// their `target/` tree).
fn python_output_dir(layout: &BuildLayout, out_dir: &Path) -> PathBuf {
    if out_dir == Path::new(".") {
        layout.cargo_target_dir.join("faber").join("python")
    } else {
        out_dir.to_path_buf()
    }
}

/// Write the entry and every sibling module file, removing stale `.py` files
/// a previous build of this package left behind.
fn write_python_module_set(
    output_dir: &Path,
    entry_code: &str,
    modules: &[(String, String)],
    format: bool,
    linter: bool,
) -> Result<(), Diagnostic> {
    fs::create_dir_all(output_dir).map_err(|err| {
        crate::package_diagnostic_error(format!(
            "failed to create Python module root '{}': {err}",
            output_dir.display()
        ))
        .with_arg("issue", "package_python_emit_failed")
        .with_arg("target", "python")
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        )
    })?;
    remove_stale_owned_python_files(output_dir, modules)?;
    for (file, code) in modules {
        let path = output_dir.join(file);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|err| {
                crate::package_diagnostic_error(format!(
                    "failed to create Python module dir '{}': {err}",
                    parent.display()
                ))
                .with_arg("issue", "package_python_emit_failed")
                .with_arg("target", "python")
                .with_arg(
                    crate::exit_status::CLASS_ARG,
                    crate::exit_status::CLASS_CANT_CREATE,
                )
            })?;
        }
        write_python_file(&path, code, format, linter)?;
    }
    let entry = output_dir.join(ENTRY_FILE);
    write_python_file(&entry, entry_code, format, linter)?;
    Ok(())
}

/// One emitted Python file, through the shared postprocess seam (a no-op for
/// Python until a formatter or linter joins the target).
fn write_python_file(
    path: &Path,
    code: &str,
    format: bool,
    linter: bool,
) -> Result<(), Diagnostic> {
    let code = crate::postprocess::postprocess_code(code.to_owned(), PYTHON_TARGET, format, linter);
    fs::write(path, code).map_err(|err| {
        crate::package_diagnostic_error(format!("failed to write '{}': {err}", path.display()))
            .with_arg("issue", "package_python_emit_failed")
            .with_arg("target", "python")
            .with_arg(
                crate::exit_status::CLASS_ARG,
                crate::exit_status::CLASS_CANT_CREATE,
            )
    })
}

/// Delete `.py` files under `output_dir` this build does not own, so a
/// renamed or removed unit cannot linger and shadow the new module set.
/// Directories left empty by the sweep go too (best effort).
fn remove_stale_owned_python_files(
    output_dir: &Path,
    modules: &[(String, String)],
) -> Result<(), Diagnostic> {
    let owned: BTreeSet<String> = std::iter::once(ENTRY_FILE.to_owned())
        .chain(modules.iter().map(|(file, _)| file.replace('\\', "/")))
        .collect();
    let mut dirs: Vec<PathBuf> = vec![output_dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        let entries = fs::read_dir(&dir).map_err(|err| {
            crate::package_diagnostic_error(format!(
                "failed to read Python module dir '{}': {err}",
                dir.display()
            ))
            .with_arg("issue", "package_python_emit_failed")
            .with_arg("target", "python")
        })?;
        for entry in entries {
            let entry = entry.map_err(|err| {
                crate::package_diagnostic_error(format!(
                    "failed to inspect Python module dir '{}': {err}",
                    dir.display()
                ))
                .with_arg("issue", "package_python_emit_failed")
                .with_arg("target", "python")
            })?;
            let path = entry.path();
            if path.is_dir() {
                dirs.push(path);
                continue;
            }
            if path.extension().and_then(|ext| ext.to_str()) != Some("py") {
                continue;
            }
            let relative = path
                .strip_prefix(output_dir)
                .map_or_else(|_| path.clone(), |rel| rel.to_path_buf());
            let name = relative.to_string_lossy().replace('\\', "/");
            if owned.contains(&name) {
                continue;
            }
            fs::remove_file(&path).map_err(|err| {
                crate::package_diagnostic_error(format!(
                    "failed to remove stale '{}': {err}",
                    path.display()
                ))
                .with_arg("issue", "package_python_emit_failed")
                .with_arg("target", "python")
                .with_arg(
                    crate::exit_status::CLASS_ARG,
                    crate::exit_status::CLASS_CANT_CREATE,
                )
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "python_build_test.rs"]
mod tests;
