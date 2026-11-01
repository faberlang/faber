//! Package Python builds: write the compiler's planned module set and the
//! entry, then print the entry path.
//!
//! The assembly (`package`) emits every sibling unit as its own importable
//! module file with the imports the per-unit emitter spells
//! (`import planum as geometry`) and travels to the dispatch through the
//! [`radix::program::emit::EmissionSeams::emit_python`] seam; this module
//! writes the set under `target/faber/python` — an explicit `--out-dir`
//! relocates it — with the entry as `main.py`, so running `python3 main.py`
//! resolves the sibling imports from the same directory (or a nested package
//! directory, which Python 3 treats as a namespace package).

pub(crate) mod package;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use radix::module::diagnostics::Diagnostic;
use radix::program::discovery::BuildLayout;
use serde_json::json;

use super::faber_emission_seams;

const PYTHON_TARGET: radix::module::codegen::Target = radix::module::codegen::Target::HirPython;

/// The entry file every Python package writes: the compiler's assembly
/// constant (it refuses sibling modules whose identity writes this file).
const ENTRY_FILE: &str = radix::program::PYTHON_ENTRY_FILE;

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

/// Write the entry and every sibling module file, then record the set as
/// this build's owned files. Stale files from the previous build (a unit
/// renamed or removed since) go first, deleted only when the previous
/// build's record names them.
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
    let owned: BTreeSet<String> = std::iter::once(ENTRY_FILE.to_owned())
        .chain(modules.iter().map(|(file, _)| file.replace('\\', "/")))
        .collect();
    remove_previously_owned_python_files(output_dir, &owned)?;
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
    write_owned_record(output_dir, &owned)?;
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

/// Delete the previous build's files this build no longer writes, then the
/// directories it emptied (best effort: a non-owned leftover such as
/// `__pycache__` keeps its directory).
///
/// The record — not the directory listing — names what may go: a `.py` the
/// record does not list (a user's file in a shared `--out-dir`) is never
/// touched, a record this build cannot read cleans nothing, a recorded
/// name cleanup cannot confine to the output root (absolute, `..`, or
/// symlinked out of it) deletes nothing, and a recorded name that has
/// become a symlink unlinks the link itself, never the file it points at.
fn remove_previously_owned_python_files(
    output_dir: &Path,
    owned: &BTreeSet<String>,
) -> Result<(), Diagnostic> {
    let Some(previous) = read_owned_record(output_dir) else {
        return Ok(());
    };
    // Confinement is judged on the canonical filesystem, so a symlinked
    // output root (macOS `/tmp`) compares exactly against the candidate
    // paths below.
    let Ok(root) = fs::canonicalize(output_dir) else {
        return Ok(());
    };
    let mut emptied_dirs: Vec<PathBuf> = Vec::new();
    for file in previous {
        if owned.contains(&file) {
            continue;
        }
        // WHY: the record is this build's own output, so a recorded name
        // may delete only what [`confined_owned_file`] can confine to the
        // output root — a hand-edited record naming anything else (a
        // `C:\victim.py`, a `link/victim.py` under a planted parent
        // symlink) deletes nothing.
        let Some((path, parent)) = confined_owned_file(&root, output_dir, &file) else {
            continue;
        };
        // The recorded name is unlinked, never dereferenced: a stale module
        // name that has become a symlink loses the link, and the file it
        // now names (the previous build never wrote a symlink) keeps its
        // bytes. A directory or other non-file at a recorded name is not
        // this build's output and stays.
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_file() || meta.is_symlink() => {}
            _ => continue,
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
        emptied_dirs.push(parent);
    }
    // Deepest first, so a nested module directory disappears before its
    // parent is judged empty. The output root itself is never removed.
    emptied_dirs.sort_by(|a, b| b.components().cmp(a.components()));
    emptied_dirs.dedup();
    for dir in emptied_dirs {
        if dir == root {
            continue;
        }
        // A directory that still holds files is simply kept.
        match fs::remove_dir(&dir) {
            Err(err)
                if !matches!(
                    err.kind(),
                    std::io::ErrorKind::DirectoryNotEmpty | std::io::ErrorKind::NotFound
                ) =>
            {
                return Err(crate::package_diagnostic_error(format!(
                    "failed to remove stale '{}': {err}",
                    dir.display()
                ))
                .with_arg("issue", "package_python_emit_failed")
                .with_arg("target", "python")
                .with_arg(
                    crate::exit_status::CLASS_ARG,
                    crate::exit_status::CLASS_CANT_CREATE,
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Resolve one recorded file to what cleanup may delete: a plain relative
/// `.py` name — every component `Normal`, no backslash — whose canonical
/// location stays inside the canonical output root. Returns the recorded
/// path itself, so a name turned into a symlink unlinks the link and never
/// what it points at, plus the canonical directory the link lives in for
/// empty-directory cleanup. Anything else a hand-edited record might name
/// (an absolute path, a `..` walk, a Windows drive such as `C:\victim.py`,
/// or a segment such as `link/` that symlinks out of the root) is not this
/// build's output and deletes nothing.
fn confined_owned_file(root: &Path, output_dir: &Path, file: &str) -> Option<(PathBuf, PathBuf)> {
    if file.is_empty() || !file.ends_with(".py") || file.contains('\\') {
        return None;
    }
    if !Path::new(file)
        .components()
        .all(|component| matches!(component, std::path::Component::Normal(_)))
    {
        return None;
    }
    let path = output_dir.join(file);
    let canonical = fs::canonicalize(&path).ok()?;
    canonical.strip_prefix(root).ok()?;
    let parent = fs::canonicalize(path.parent()?).ok()?;
    Some((path, parent))
}

/// The owned-file record's path inside the output directory:
/// `.faber-python-modules.json`, the JSON list of files the previous build
/// of this package wrote. Cleanup deletes only files the record names, so a
/// build never touches a `.py` it did not write — the output directory can
/// be a user-supplied `--out-dir`.
fn owned_record_path(output_dir: &Path) -> PathBuf {
    output_dir.join(".faber-python-modules.json")
}

/// The files the previous build recorded, or `None` when no readable record
/// exists (first build, or a record another writer clobbered).
fn read_owned_record(output_dir: &Path) -> Option<Vec<String>> {
    let raw = fs::read_to_string(owned_record_path(output_dir)).ok()?;
    let record = serde_json::from_str::<serde_json::Value>(&raw).ok()?;
    let files = record.get("files")?.as_array()?;
    Some(
        files
            .iter()
            .filter_map(|file| file.as_str().map(str::to_owned))
            .collect(),
    )
}

/// Record this build's owned files, so the next build can clean exactly them.
fn write_owned_record(output_dir: &Path, owned: &BTreeSet<String>) -> Result<(), Diagnostic> {
    let record = json!({"files": owned.iter().collect::<Vec<_>>()});
    fs::write(owned_record_path(output_dir), format!("{record}\n")).map_err(|err| {
        crate::package_diagnostic_error(format!(
            "failed to write '{}': {err}",
            owned_record_path(output_dir).display()
        ))
        .with_arg("issue", "package_python_emit_failed")
        .with_arg("target", "python")
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        )
    })
}

#[cfg(test)]
#[path = "python_build_test.rs"]
mod tests;
