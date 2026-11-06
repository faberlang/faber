//! Python interpreter discovery and the minimum supported runtime version.
//!
//! Build and run commands use the resolved `python3` executable, rather than trusting whatever
//! interpreter happens to be invoked later through a changed working directory or `PATH`.

use std::path::{Path, PathBuf};
use std::process::Command;

use radix::module::diagnostics::Diagnostic;

/// The emitted CLI backend uses built-in generic annotations such as `list[str]`,
/// which require Python 3.9 (PEP 585).
pub const MINIMUM_PYTHON_VERSION: &str = "3.9";

/// Parse a Python major/minor version such as `3.9` or `3.14`.
fn parse_version(version: &str) -> Option<(u32, u32)> {
    let mut pieces = version.trim().split('.');
    let major = pieces.next()?.parse().ok()?;
    let minor = pieces.next()?.parse().ok()?;
    if pieces.next().is_some() {
        return None;
    }
    Some((major, minor))
}

fn minimum_version() -> (u32, u32) {
    parse_version(MINIMUM_PYTHON_VERSION).expect("minimum Python version is valid")
}

/// Resolve `python3` from PATH, query its version once, and refuse an unsupported interpreter.
///
/// The returned path names the same resolved executable that was queried, so callers that run
/// emitted source need not perform a second PATH lookup. A version refusal names both versions.
pub fn check_python_interpreter() -> Result<PathBuf, Diagnostic> {
    let path = std::env::var_os("PATH");
    let candidate = super::build_recipe::find_tool("python3", path.as_deref()).ok_or_else(|| {
        crate::package_diagnostic_error(format!(
            "faber python target requires Python {MINIMUM_PYTHON_VERSION} or newer; found no python3 on PATH"
        ))
    })?;
    let interpreter = candidate.canonicalize().unwrap_or(candidate);
    check_python_interpreter_at(&interpreter)?;
    Ok(interpreter)
}

/// Query and validate an explicitly resolved executable. Kept separate so refusal tests can use
/// an isolated fake interpreter without changing the process-wide PATH.
pub(crate) fn check_python_interpreter_at(interpreter: &Path) -> Result<(), Diagnostic> {
    let output = Command::new(interpreter)
        .args([
            "-c",
            "import sys; print('%d.%d' % (sys.version_info[0], sys.version_info[1]))",
        ])
        .output()
        .map_err(|error| {
            crate::package_diagnostic_error(format!(
                "faber python target could not query Python {MINIMUM_PYTHON_VERSION} requirement using '{}': {error}",
                interpreter.display()
            ))
        })?;
    if !output.status.success() {
        return Err(crate::package_diagnostic_error(format!(
            "faber python target could not query Python {MINIMUM_PYTHON_VERSION} requirement using '{}' (exit {})",
            interpreter.display(),
            output.status
        )));
    }
    let found = String::from_utf8_lossy(&output.stdout);
    let found = found.trim();
    let parsed = parse_version(found).ok_or_else(|| {
        crate::package_diagnostic_error(format!(
            "faber python target could not parse the version reported by '{}': {found:?}",
            interpreter.display()
        ))
    })?;
    if parsed < minimum_version() {
        return Err(crate::package_diagnostic_error(format!(
            "faber python target requires Python {MINIMUM_PYTHON_VERSION} or newer; found {found}"
        ))
        .with_arg("issue", "python_version_unsupported")
        .with_arg("required", MINIMUM_PYTHON_VERSION)
        .with_arg("found", found));
    }
    Ok(())
}

#[cfg(test)]
#[path = "python_version_test.rs"]
mod tests;
