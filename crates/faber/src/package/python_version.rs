//! Python interpreter discovery and the minimum supported runtime version.
//!
//! Build and run commands use the resolved `python3` executable, rather than trusting whatever
//! interpreter happens to be invoked later through a changed working directory or `PATH`.

use std::path::{Path, PathBuf};
use std::process::Command;

use radix::module::diagnostics::Diagnostic;

/// The executable and version contract declared by a target recipe.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InterpreterRequirement {
    pub program: &'static str,
    pub minimum_version: &'static str,
    pub target_label: &'static str,
    pub version_label: &'static str,
}

/// Parse a major/minor interpreter version such as `3.9` or `3.14`.
fn parse_version(version: &str) -> Option<(u32, u32)> {
    let mut pieces = version.trim().split('.');
    let major = pieces.next()?.parse().ok()?;
    let minor = pieces.next()?.parse().ok()?;
    if pieces.next().is_some() {
        return None;
    }
    Some((major, minor))
}

/// Resolve the recipe's executable from PATH, query its version once, and refuse an older one.
///
/// The returned path names the same resolved executable that was queried, so callers that run
/// emitted source need not perform a second PATH lookup. A version refusal names both versions.
pub fn check_interpreter_requirement(
    requirement: &InterpreterRequirement,
) -> Result<PathBuf, Diagnostic> {
    let path = std::env::var_os("PATH");
    let candidate = super::build_recipe::find_tool(requirement.program, path.as_deref())
        .ok_or_else(|| {
            crate::package_diagnostic_error(format!(
                "{} requires {} {} or newer; found no {} on PATH",
                requirement.target_label,
                requirement.version_label,
                requirement.minimum_version,
                requirement.program
            ))
        })?;
    let interpreter = candidate.canonicalize().unwrap_or(candidate);
    check_interpreter_requirement_at(&interpreter, requirement)?;
    Ok(interpreter)
}

/// Query and validate an explicitly resolved executable. Kept separate so refusal tests can use
/// an isolated fake interpreter without changing the process-wide PATH.
pub(crate) fn check_interpreter_requirement_at(
    interpreter: &Path,
    requirement: &InterpreterRequirement,
) -> Result<(), Diagnostic> {
    let output = Command::new(interpreter)
        .args([
            "-c",
            "import sys; print('%d.%d' % (sys.version_info[0], sys.version_info[1]))",
        ])
        .output()
        .map_err(|error| {
            crate::package_diagnostic_error(format!(
                "{} could not query {} {} requirement using '{}': {error}",
                requirement.target_label,
                requirement.version_label,
                requirement.minimum_version,
                interpreter.display()
            ))
        })?;
    if !output.status.success() {
        return Err(crate::package_diagnostic_error(format!(
            "{} could not query {} {} requirement using '{}' (exit {})",
            requirement.target_label,
            requirement.version_label,
            requirement.minimum_version,
            interpreter.display(),
            output.status
        )));
    }
    let found = String::from_utf8_lossy(&output.stdout);
    let found = found.trim();
    let parsed = parse_version(found).ok_or_else(|| {
        crate::package_diagnostic_error(format!(
            "{} could not parse the version reported by '{}': {found:?}",
            requirement.target_label,
            interpreter.display()
        ))
    })?;
    let minimum = parse_version(requirement.minimum_version).ok_or_else(|| {
        crate::package_diagnostic_error(format!(
            "{} declares an invalid minimum {} version: {:?}",
            requirement.target_label, requirement.version_label, requirement.minimum_version
        ))
    })?;
    if parsed < minimum {
        return Err(crate::package_diagnostic_error(format!(
            "{} requires {} {} or newer; found {found}",
            requirement.target_label, requirement.version_label, requirement.minimum_version
        ))
        .with_arg("issue", "python_version_unsupported")
        .with_arg("required", requirement.minimum_version)
        .with_arg("found", found));
    }
    Ok(())
}

#[cfg(test)]
#[path = "python_version_test.rs"]
mod tests;
