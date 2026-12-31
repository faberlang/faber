//! File and directory extraction of `+++ latex explain` sections for `faber explain --path`.
//!
//! Splits `.fab` files via `radix::module::driver::split_frontmatter` without lexing, parsing,
//! or compiling Faber code. Single-file inputs validate their sections strictly; directory walks
//! recursively visit `.fab` files in deterministic sorted order, skipping build/VCS directories
//! (`.git`, `target`, `node_modules`) and ignoring files that do not carry a `+++ latex explain`
//! marker so bulk extraction works over trees containing intentional frontmatter-reject fixtures.

use crate::explain::ExplainError;
use faber_package::io_buf::writeln_buf;
use radix::module::driver::split_frontmatter;
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

/// Extracted `+++ latex explain` payload from one `.fab` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FileExplanation {
    /// Display path of the source file with forward-slash separators.
    pub path: String,

    /// Verbatim trimmed LaTeX payload from the file's `+++ latex explain` section.
    pub latex: String,
}

/// Failure reading or splitting files during `faber explain --path`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExplainPathError {
    /// A caller-supplied path does not exist.
    NotFound(PathBuf),
    /// A filesystem read or directory traversal failed.
    Io {
        /// Path whose read failed.
        path: PathBuf,
        /// Underlying OS error message.
        message: String,
    },
    /// A `.fab` file carrying `+++ latex explain` (or explicitly targeted) had invalid markers.
    InvalidFrontmatter {
        /// Path whose section markers failed validation.
        path: PathBuf,
        /// Splitter diagnostic text.
        message: String,
    },
}

impl std::fmt::Display for ExplainPathError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(path) => write!(f, "path does not exist: {}", path.display()),
            Self::Io { path, message } => write!(f, "cannot read '{}': {message}", path.display()),
            Self::InvalidFrontmatter { path, message } => {
                write!(f, "{}: {message}", path.display())
            }
        }
    }
}

impl std::error::Error for ExplainPathError {}

/// Extract non-empty `+++ latex explain` sections from the supplied files and directories.
///
/// Directories are walked recursively in sorted path order, skipping `.git`, `target`, and
/// `node_modules`. Files without a non-empty `+++ latex explain` section are omitted.
///
/// # Errors
///
/// Returns [`ExplainPathError::NotFound`] for a missing input path, [`ExplainPathError::Io`] on
/// filesystem read errors, or [`ExplainPathError::InvalidFrontmatter`] when an explicit file or
/// a directory file declaring `+++ latex explain` has invalid section markers.
pub fn collect_path_explanations(
    paths: &[PathBuf],
) -> Result<Vec<FileExplanation>, ExplainPathError> {
    let mut results = Vec::new();
    for path in paths {
        if !path.exists() {
            return Err(ExplainPathError::NotFound(path.clone()));
        }
        if path.is_dir() {
            let mut files = Vec::new();
            collect_fab_files(path, &mut files)?;
            files.sort();
            for file in files {
                if let Some(entry) = extract_file(&file, false)? {
                    results.push(entry);
                }
            }
        } else if let Some(entry) = extract_file(path, true)? {
            results.push(entry);
        }
    }
    Ok(results)
}

/// Render extracted file explanations as plain text with per-file headers.
#[must_use]
pub fn render_path_plain(entries: &[FileExplanation]) -> String {
    let mut out = String::new();
    for (index, entry) in entries.iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        writeln_buf(&mut out, format_args!("=== {} ===", entry.path));
        out.push('\n');
        writeln_buf(&mut out, &entry.latex);
    }
    out
}

/// Render extracted file explanations as a pretty JSON array without a trailing newline.
///
/// # Errors
///
/// Returns [`ExplainError`] if JSON serialization fails.
pub fn render_path_json(entries: &[FileExplanation]) -> Result<String, ExplainError> {
    serde_json::to_string_pretty(entries)
        .map_err(|err| ExplainError::new(format!("failed to render JSON: {err}")))
}

fn collect_fab_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), ExplainPathError> {
    let entries = fs::read_dir(dir).map_err(|err| ExplainPathError::Io {
        path: dir.to_path_buf(),
        message: err.to_string(),
    })?;
    let mut children = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| ExplainPathError::Io {
            path: dir.to_path_buf(),
            message: err.to_string(),
        })?;
        children.push(entry.path());
    }
    children.sort();
    for path in children {
        if path.is_dir() {
            let skipped = path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| matches!(name, ".git" | "target" | "node_modules"));
            if !skipped {
                collect_fab_files(&path, out)?;
            }
        } else if path.is_file() && path.extension().is_some_and(|ext| ext == "fab") {
            out.push(path);
        }
    }
    Ok(())
}

fn extract_file(
    path: &Path,
    explicit_file: bool,
) -> Result<Option<FileExplanation>, ExplainPathError> {
    let source = fs::read_to_string(path).map_err(|err| ExplainPathError::Io {
        path: path.to_path_buf(),
        message: err.to_string(),
    })?;
    if !explicit_file && !has_latex_explain_marker(&source) {
        return Ok(None);
    }
    let split = split_frontmatter(&source).map_err(|err| ExplainPathError::InvalidFrontmatter {
        path: path.to_path_buf(),
        message: err.to_string(),
    })?;
    let Some(explain) = split.explain_section() else {
        return Ok(None);
    };
    let latex = explain.content.trim();
    if latex.is_empty() {
        return Ok(None);
    }
    Ok(Some(FileExplanation {
        path: display_path(path),
        latex: latex.to_owned(),
    }))
}

fn has_latex_explain_marker(source: &str) -> bool {
    source
        .lines()
        .any(|line| line.strip_suffix('\r').unwrap_or(line) == "+++ latex explain")
}

fn display_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}
