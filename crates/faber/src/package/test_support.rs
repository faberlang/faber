//! Shared assertions and owned temporary directories for package tests.
//!
//! Diagnostic predicates inspect structured arguments rather than localized prose. Path
//! comparison uses canonical paths where available and lexical normalization otherwise.
//! `TestDir` keeps the underlying `tempfile::TempDir` alive while exposing path conveniences;
//! dropping it attempts recursive cleanup. Helpers may read metadata or create directories
//! but do not compile packages or change process-wide working directories.

use radix::module::diagnostics::{Diagnostic, DiagnosticArg};
use std::ops::Deref;
use std::path::{Path, PathBuf};

/// Compare canonical paths where possible, falling back independently to lexical normalization.
///
/// Existing symlink aliases can compare equal, but hard-link identity is not tested. Unreadable
/// or nonexistent paths do not produce errors; mixed canonical/fallback paths can still differ
/// even when they would name the same future file.
pub fn paths_equivalent(left: &Path, right: &Path) -> bool {
    // Fixtures often compare existing parents with not-yet-created outputs; lack of a
    // canonical path must not make those comparisons depend on redundant `.` components.
    fn comparison_path(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| radix::program::paths::normalize_path(path))
    }

    comparison_path(left) == comparison_path(right)
}
use tempfile::TempDir;

/// Test exact membership of an `issue` argument, independent of diagnostic message or code.
///
/// Returns false when no matching argument exists; it does not require the issue to be unique.
pub fn diagnostic_has_issue(diag: &Diagnostic, issue: &str) -> bool {
    diag.args.contains(&DiagnosticArg::new("issue", issue))
}

/// Test exact name/value membership in a diagnostic's structured arguments.
///
/// Converts `value` to owned text and compares arguments, not localized or rendered output.
pub fn diagnostic_has_arg(diag: &Diagnostic, name: &'static str, value: impl Into<String>) -> bool {
    diag.args.contains(&DiagnosticArg::new(name, value))
}

/// Own a test directory while borrowing it as a `Path` through `Deref` and `AsRef`.
///
/// Dropping the wrapper delegates best-effort recursive removal to `TempDir`. Converting to
/// `PathBuf` copies the path only and does not extend the directory's lifetime; path equality
/// implementations are lexical, unlike `paths_equivalent`.
pub struct TestDir {
    /// Cleanup owner; path conversions deliberately borrow or copy rather than transfer it.
    inner: TempDir,
}

impl TestDir {
    /// Borrow the directory path for at most the lifetime of this cleanup owner.
    pub fn path(&self) -> &Path {
        self.inner.path()
    }
}

impl Deref for TestDir {
    /// Borrowed filesystem path; dereferencing does not release directory ownership.
    type Target = Path;

    fn deref(&self) -> &Path {
        self.inner.path()
    }
}

impl AsRef<Path> for TestDir {
    fn as_ref(&self) -> &Path {
        self.inner.path()
    }
}

impl From<&TestDir> for PathBuf {
    fn from(dir: &TestDir) -> PathBuf {
        dir.path().to_path_buf()
    }
}

impl PartialEq<PathBuf> for TestDir {
    fn eq(&self, other: &PathBuf) -> bool {
        self.path() == other.as_path()
    }
}

impl PartialEq<TestDir> for PathBuf {
    fn eq(&self, other: &TestDir) -> bool {
        self.as_path() == other.path()
    }
}

impl std::fmt::Debug for TestDir {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("TestDir").field(&self.path()).finish()
    }
}

/// Create an automatically cleaned host temporary directory prefixed with `faber-{label}-`.
///
/// The label distinguishes fixtures; `tempfile` supplies uniqueness and platform creation
/// policy. The caller must keep the returned owner alive while using derived paths.
///
/// # Panics
/// Panics if the temporary directory cannot be created, treating host setup failure as a test
/// failure rather than a package diagnostic.
pub fn test_temp_dir(label: &str) -> TestDir {
    let inner = tempfile::Builder::new()
        .prefix(&format!("faber-{label}-"))
        .tempdir()
        .expect("create temp dir");
    TestDir { inner }
}
