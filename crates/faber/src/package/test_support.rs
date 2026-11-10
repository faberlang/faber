//! Shared fixtures and assertions for package tests.

use radix::module::diagnostics::{Diagnostic, DiagnosticArg};
use std::ops::Deref;
use std::path::{Path, PathBuf};

/// Read the expected stdout from a `.fab` file's `+++ text stdout` section.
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

/// Read the expected stdout section as lines.
pub fn stdout_section_lines(fab: &Path) -> Vec<String> {
    stdout_section(fab).lines().map(str::to_owned).collect()
}

/// Compare paths canonically when possible, falling back to lexical normalization.
///
/// This is suitable for fixture comparisons, not authorization or containment checks. Existing
/// symlink aliases can compare equal; hard-link identity is not tested. Fallback normalization
/// does not follow symlinks and discards unmatched leading `..` components. Relative paths depend
/// on the current directory, and each path is probed independently.
pub fn paths_equivalent(left: &Path, right: &Path) -> bool {
    fn comparison_path(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| radix::program::paths::normalize_path(path))
    }

    comparison_path(left) == comparison_path(right)
}

use tempfile::TempDir;

/// Test exact membership of an `issue` diagnostic argument.
///
/// Returns false when no matching argument exists; diagnostic code and severity must be checked
/// separately when they matter.
pub fn diagnostic_has_issue(diag: &Diagnostic, issue: &str) -> bool {
    diag.args.contains(&DiagnosticArg::new("issue", issue))
}

/// Test exact name/value membership in a diagnostic's structured arguments.
pub fn diagnostic_has_arg(diag: &Diagnostic, name: &'static str, value: impl Into<String>) -> bool {
    diag.args.contains(&DiagnosticArg::new(name, value))
}

/// Own a temporary directory while exposing its path through `Deref` and `AsRef`.
///
/// Dropping the wrapper delegates best-effort recursive cleanup to `TempDir`. A copied path does
/// not extend the directory's lifetime. Equality compares path spellings, unlike
/// [`paths_equivalent`].
pub struct TestDir {
    inner: TempDir,
}

impl TestDir {
    /// Borrow the directory path.
    pub fn path(&self) -> &Path {
        self.inner.path()
    }
}

impl Deref for TestDir {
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

/// Create a cleaned-up host temporary directory prefixed with `faber-{label}-`.
///
/// # Panics
///
/// Panics if the temporary directory cannot be created.
pub fn test_temp_dir(label: &str) -> TestDir {
    let inner = tempfile::Builder::new()
        .prefix(&format!("faber-{label}-"))
        .tempdir()
        .expect("create temp dir");
    TestDir { inner }
}
