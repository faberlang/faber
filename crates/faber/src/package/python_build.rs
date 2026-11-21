//! Persist the Python entry and sibling modules returned by package compilation.
//!
//! `python_build::package` assembles analyzed HIR through the Python emission seam in
//! `faber_emission_seams`; this module owns only delivery of that result. It requires Python
//! output with compiler-planned relative sibling paths and writes `main.py`, those siblings,
//! and `.faber-python-modules.json`. The default root is the layout's `target/faber/python`;
//! an explicit output directory relocates the whole set. Python resolves sibling imports from
//! the entry's directory, including nested namespace packages; no stream concatenation occurs.
//!
//! Absent or wrong-family output is refused before any output-directory mutation. Compilation
//! diagnostics are printed; write/cleanup failures are returned as package diagnostics. Stale
//! recorded modules are removed before new files are written, with the ownership record last.
//! Cleanup checks recorded paths, but writes trust compiler paths and the output tree. Updates
//! are neither transactional nor locked: a failed build can leave a partial set, and callers
//! must serialize builds sharing a directory. Python postprocessing currently launches no tools;
//! this builder neither checks Python syntax nor runs the entry. `package::cmd` reports its path.

/// In-memory assembly behind the compiler's Python package-emission callback.
pub(crate) mod package;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use radix::module::diagnostics::Diagnostic;
use radix::program::discovery::BuildLayout;
use serde_json::json;

use super::faber_emission_seams;

/// Target passed to shared source postprocessing; callers must also configure Python emission.
const PYTHON_TARGET: radix::module::codegen::Target = radix::module::codegen::Target::HirPython;

/// The entry file every Python package writes: the compiler's assembly
/// constant (it refuses sibling modules whose identity writes this file).
const ENTRY_FILE: &str = radix::program::PYTHON_ENTRY_FILE;

/// Compile and write a Python module set, returning its `main.py` path without running it.
///
/// The caller supplies a Python-target configuration, discovery layout, and output directory;
/// `.` selects the layout-owned default. `format` and `linter` pass through shared
/// postprocessing. The optional locale pack affects diagnostic rendering only. Compilation
/// diagnostics are printed before inspecting output; on absent output, those same diagnostics
/// are also returned. A caller that renders the returned batch will therefore print it again.
/// An empty sibling list is valid and writes only the entry and ownership record. The returned
/// path keeps the output root's spelling and may be relative; success proves the writes finished,
/// not that an interpreter has accepted the source. Sibling paths and names must already have
/// passed assembly's collision checks, and the output tree must be trusted against symlink
/// redirection during writes. Only stale-file deletion uses the confinement checks below.
///
/// # Errors
/// Returns compiler diagnostics when output is absent, one package diagnostic for a wrong
/// output family, or one filesystem diagnostic for writing/cleanup failure. Filesystem errors
/// carry the cannot-create exit classification. No rollback is attempted after partial writes.
///
/// Diagnostic rendering in expanded mode may terminate the process on a rendering failure.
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
    // Warning policy can suppress the primary output while leaving sibling files in the
    // envelope. Never publish those siblings unless the primary result is usable too.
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

/// Remove stale recorded modules, write siblings and entry, then replace the ownership record.
///
/// Compiler-supplied paths are trusted for writes. The ownership set normalizes `\` to `/`
/// only for recording/comparison; it is not a write-path validator. Cleanup precedes writes so
/// renamed modules cannot shadow the new package. The old record stays until all writes
/// succeed, but neither files nor record replacement are transactional or locked. Module bodies
/// are UTF-8 source, and list order determines overwrite order if the assembly contract is broken;
/// the ownership set deduplicates names for cleanup, not for write validation.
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

/// Postprocess one emitted file and overwrite its destination.
///
/// Python currently passes through shared postprocessing unchanged. That seam owns any tool
/// warnings; a write failure here returns a cannot-create package diagnostic without printing.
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

/// Delete stale recorded `.py` names, then attempt to remove their empty parent directories.
///
/// Only names absent from `owned` are considered; no readable record or canonical output root
/// means no cleanup. Candidate paths must pass `confined_owned_file`. Regular files and
/// symlinks are unlinked by recorded name, never by canonical target; other entry kinds stay.
/// A recorded name that is still in `owned` is not inspected here; subsequent writes overwrite
/// it under the compiler-path trust contract rather than reusing this deletion check.
/// A dangling symlink or one whose target is outside the root fails the candidate check and
/// stays. Files absent from the record are not enumerated for deletion.
///
/// Directory cleanup considers immediate parents only, deepest first, and tolerates nonempty
/// or missing directories. Other removal errors stop the build; prior deletions are not undone.
/// Canonicalization and deletion are separate operations, not a race-free filesystem boundary.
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
        // The record can be hand-edited; do not treat every stored string as an owned path.
        // Check lexical form and canonical candidate location before unlinking the name.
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
    // Order candidate parents deepest first if several levels are represented in the record.
    // Only immediate parents collected above are tried; no recursive ancestor pruning occurs.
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

/// Check a recorded name and return its lexical path plus canonical immediate parent.
///
/// Requires a nonempty `.py` suffix, no backslashes, only normal path components, and an
/// existing candidate whose canonical target is under canonical `root`. Returns `None` on
/// any failed check or canonicalization, including dangling symlinks. The returned deletion
/// path preserves a final symlink so cleanup unlinks the name rather than its target.
/// The parent is canonicalized separately for directory cleanup; both the candidate target
/// and parent must remain under `root`. These checks apply to stale deletions,
/// not to module writes or the ownership record's own path.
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
    parent.strip_prefix(root).ok()?;
    Some((path, parent))
}

/// Path of `.faber-python-modules.json`, which records intended ownership for stale cleanup.
///
/// The record, rather than a directory listing, supplies deletion candidates so a shared
/// `--out-dir` can contain unrelated files. It is ordinary editable JSON, not an authenticated
/// ownership proof; cleanup separately checks candidate names and canonical targets.
fn owned_record_path(output_dir: &Path) -> PathBuf {
    output_dir.join(".faber-python-modules.json")
}

/// Read string entries from the previous record's `files` array.
///
/// `None` means a missing/unreadable file, invalid JSON, or a missing/non-array `files` field;
/// cleanup then does nothing. Non-string array elements are silently ignored, so `Some([])`
/// is also possible. Names are checked for deletion only by the cleanup consumer.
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

/// Overwrite the JSON ownership record with a deterministic, sorted `files` array.
///
/// Called after module writes succeed. Returns a cannot-create diagnostic on failure; the
/// record is written directly rather than atomically replaced, so interruption can invalidate it.
/// It records names only, not file hashes: later cleanup cannot distinguish a generated file from
/// user edits at the same recorded name.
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

#[cfg(all(feature = "interpreter", test))]
#[path = "python_build_test.rs"]
mod tests;
