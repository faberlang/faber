//! Shared assertions and owned temporary directories for package tests.
//!
//! Diagnostic predicates inspect structured arguments rather than localized prose. Path
//! comparison uses canonical paths where available and lexical normalization otherwise.
//! `TestDir` keeps the underlying `tempfile::TempDir` alive while exposing path conveniences;
//! dropping it attempts recursive cleanup. Its equality operators compare path spellings, not the
//! filesystem-aware relation tested by `paths_equivalent`. Helpers may read metadata or create
//! directories but do not compile packages or change process-wide working directories. This module
//! is compiled only for tests by `package/mod.rs`; it supplies fixture ownership and predicates,
//! not production path-containment checks or a diagnostic admission policy. Assertions remain
//! the caller's responsibility: matching one argument says nothing about diagnostic severity,
//! output suppression, or which compiler phase produced it.

use radix::module::diagnostics::{Diagnostic, DiagnosticArg};
use std::ops::Deref;
use std::path::{Path, PathBuf};

/// The text a `.fab` file expects on stdout, from its own `+++ text stdout` section: normalized with
/// the section whitespace rule and ended by one newline.
///
/// # Panics
///
/// Panics when the file cannot be read or has no stdout section.
pub fn stdout_section(fab: &Path) -> String {
    let source = std::fs::read_to_string(fab)
        .unwrap_or_else(|error| panic!("read {}: {error}", fab.display()));
    radix::module::driver::stream_section_text(
        &source,
        radix::module::driver::SectionStream::Stdout,
    )
    .unwrap_or_else(|| panic!("{} has no +++ stdout section", fab.display()))
}

/// [`stdout_section`] split into lines.
pub fn stdout_section_lines(fab: &Path) -> Vec<String> {
    stdout_section(fab).lines().map(str::to_owned).collect()
}

/// Compare canonical paths where possible, falling back independently to lexical normalization.
///
/// Existing symlink aliases can compare equal, but hard-link identity is not tested. Unreadable
/// or nonexistent paths do not produce errors; mixed canonical/fallback paths can still differ
/// even when they would name the same future file. Relative paths still depend on the process
/// working directory. The lexical fallback removes parent components without following
/// symlinks and can equate spellings that would resolve differently on the filesystem; use
/// this predicate for fixture comparisons, never as an authorization or containment check.
/// In particular, lexical normalization discards unmatched leading `..` components instead of
/// preserving their filesystem meaning. Each path is probed separately with no snapshot or cache;
/// callers must keep fixture paths stable if they need a repeatable comparison.
pub fn paths_equivalent(left: &Path, right: &Path) -> bool {
    /// Resolve existing symlink aliases for comparison, but normalize lexically when a fixture
    /// has not created the path yet so redundant `.` components do not affect assertions.
    fn comparison_path(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| radix::program::paths::normalize_path(path))
    }

    comparison_path(left) == comparison_path(right)
}
use tempfile::TempDir;

/// Test exact membership of an `issue` argument, independent of diagnostic message or code.
///
/// Returns false when no matching argument exists; it does not require the issue to be unique.
/// Diagnostic code and severity must be asserted separately when they matter to a test.
pub fn diagnostic_has_issue(diag: &Diagnostic, issue: &str) -> bool {
    diag.args.contains(&DiagnosticArg::new("issue", issue))
}

/// Test exact name/value membership in a diagnostic's structured arguments.
///
/// Converts `value` to owned text and compares arguments, not localized or rendered output.
/// A matching pair suffices even when other arguments use the same name with different values;
/// this helper does not assert uniqueness or choose a diagnostic's effective argument value.
pub fn diagnostic_has_arg(diag: &Diagnostic, name: &'static str, value: impl Into<String>) -> bool {
    diag.args.contains(&DiagnosticArg::new(name, value))
}

/// Own a test directory while borrowing it as a `Path` through `Deref` and `AsRef`.
///
/// Dropping the wrapper delegates best-effort recursive removal to `TempDir`. Converting to
/// `PathBuf` copies the path only and does not extend the directory's lifetime; path equality
/// implementations are lexical, unlike `paths_equivalent`. Keep the owner, not just a derived
/// path, in scope until all fixture users finish. There is no wrapper method to persist or
/// explicitly close the directory, and drop-time cleanup failures are not reported by it.
pub struct TestDir {
    /// Cleanup owner; path conversions deliberately borrow or copy rather than transfer it.
    inner: TempDir,
}

impl TestDir {
    /// Borrow the directory path for at most the lifetime of this cleanup owner.
    ///
    /// This does not probe existence: tests can remove or replace the directory while the owner
    /// remains alive, and the wrapper still returns its original path.
    pub fn path(&self) -> &Path {
        self.inner.path()
    }
}

impl Deref for TestDir {
    /// Borrowed filesystem path; dereferencing does not release directory ownership.
    type Target = Path;

    /// Borrow the path without changing the cleanup owner's lifetime or filesystem state.
    fn deref(&self) -> &Path {
        self.inner.path()
    }
}

impl AsRef<Path> for TestDir {
    /// Borrow the same path as `path`; no canonicalization or existence check occurs.
    fn as_ref(&self) -> &Path {
        self.inner.path()
    }
}

impl From<&TestDir> for PathBuf {
    /// Copy only the spelling; dropping the `TestDir` owner still attempts directory cleanup.
    fn from(dir: &TestDir) -> PathBuf {
        dir.path().to_path_buf()
    }
}

impl PartialEq<PathBuf> for TestDir {
    /// Compare stored spellings, without canonicalization or filesystem identity checks.
    fn eq(&self, other: &PathBuf) -> bool {
        self.path() == other.as_path()
    }
}

impl PartialEq<TestDir> for PathBuf {
    /// Mirror `TestDir == PathBuf` using lexical path equality in the opposite direction.
    fn eq(&self, other: &TestDir) -> bool {
        self.as_path() == other.path()
    }
}

impl std::fmt::Debug for TestDir {
    /// Show the directory path without exposing cleanup internals or reading its contents.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("TestDir").field(&self.path()).finish()
    }
}

/// Create an automatically cleaned host temporary directory prefixed with `faber-{label}-`.
///
/// The label distinguishes fixtures; `tempfile` supplies uniqueness and platform creation
/// policy. The caller must keep the returned owner alive while using derived paths. Background
/// workers using the fixture must finish before it is dropped; owning a copied path does not
/// keep the fixture alive.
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
