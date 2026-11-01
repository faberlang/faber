//! Package-contained manifest path resolution.
//!
//! This module owns the security boundary between manifest-relative paths
//! and the host filesystem: every package-contained member path a manifest
//! contributes (`[paths]` source root, `[paths]` entry) is lexically
//! normalized here and then proven — following symlinks, via
//! canonicalization — to stay inside the package root. Import templates are
//! deliberately not members: they may name directories outside the package
//! (`../common/gnu`), so `discovery.rs` resolves them without this check.
//! Package graph normalization remains in `paths.rs`.
//!
//! The only I/O is canonicalizing and probing the package tree; nothing is
//! created or written. Invalid paths return a structured diagnostic that
//! carries the manifest (the anchor file), an `issue` code, and the
//! offending path.

use std::fs;
use std::path::{Component, Path, PathBuf};

use radix_module::diagnostics::Diagnostic;

/// Resolve one manifest-relative member path to a path inside the package.
///
/// Contract: `relative` must be non-empty and relative, must not escape
/// through its own parent components, and — once symlinks are followed —
/// must stay under `package_root`. `anchor` names the file the path came
/// from (the manifest) and is used only as the diagnostic's file.
///
/// Containment is proven on the canonicalized nearest existing ancestor of
/// the candidate, so a symlink whose target leaves the package is refused
/// even though its lexical spelling stays inside; a member with no existing
/// ancestor at all has nothing to prove containment on and is refused
/// (`package_member_ancestor_missing`). The member itself does not need to
/// exist yet — only some ancestor must.
///
/// The returned path is `package_root` joined with the normalized member:
/// the caller's spelling of the root, not the canonical form, so callers and
/// diagnostics keep referring to the path as written.
///
/// # Errors
/// Returns a diagnostic (issues `package_member_empty`,
/// `package_member_absolute`, `package_member_parent_escape`,
/// `package_member_symlink_escape`, `package_member_ancestor_missing`,
/// `package_root_canonicalize_failed`, `package_member_canonicalize_failed`)
/// when the member is not a containable relative path.
pub fn resolve_package_member(
    package_root: &Path,
    relative: &str,
    anchor: &Path,
) -> Result<PathBuf, Diagnostic> {
    let normalized = normalize_member_path(relative, anchor)?;
    // The containment proof must run on canonical forms: the joined path's
    // lexical spelling says nothing about where a symlink along it points.
    let canonical_root = fs::canonicalize(package_root).map_err(|error| {
        Diagnostic::io_error(package_root, &error)
            .with_arg("issue", "package_root_canonicalize_failed")
    })?;
    let resolved = package_root.join(&normalized);
    let candidate = canonical_root.join(normalized);
    let existing = nearest_existing_ancestor(&candidate).ok_or_else(|| {
        path_diagnostic(
            anchor,
            relative,
            "package member has no existing ancestor",
            "package_member_ancestor_missing",
        )
    })?;
    let canonical_existing = fs::canonicalize(existing).map_err(|error| {
        Diagnostic::io_error(existing, &error)
            .with_arg("issue", "package_member_canonicalize_failed")
            .with_arg("path", relative.to_owned())
    })?;

    if !canonical_existing.starts_with(&canonical_root) {
        // The nearest existing step of the member resolves outside the
        // package: a symlink escape, refused rather than followed.
        return Err(path_diagnostic(
            anchor,
            relative,
            "package member resolves outside the package root",
            "package_member_symlink_escape",
        ));
    }

    Ok(resolved)
}

/// Lexically normalize a member path and refuse non-member shapes.
///
/// `.` components are dropped; a `..` component is allowed only while it
/// cancels a component already inside the member (so `a/../b` is fine but
/// `../a` escapes); absolute paths and Windows prefixes are refused. The
/// result is a plain sequence of normal components naming something, or a
/// diagnostic.
fn normalize_member_path(relative: &str, anchor: &Path) -> Result<PathBuf, Diagnostic> {
    if relative.trim().is_empty() {
        return Err(path_diagnostic(
            anchor,
            relative,
            "package member path must not be empty",
            "package_member_empty",
        ));
    }

    let path = Path::new(relative);
    if path.is_absolute() {
        return Err(path_diagnostic(
            anchor,
            relative,
            "package member path must be relative",
            "package_member_absolute",
        ));
    }

    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(segment) => normalized.push(segment),
            // `..` cancels the deepest open component when one is open;
            // with nothing open it would escape the member, not clamp.
            Component::ParentDir if normalized.pop() => {}
            Component::ParentDir => {
                return Err(path_diagnostic(
                    anchor,
                    relative,
                    "package member path escapes through its parent",
                    "package_member_parent_escape",
                ));
            }
            // Defensive: Windows prefixes and a stray root component are
            // absolute shapes the early `is_absolute` check cannot express.
            Component::RootDir | Component::Prefix(_) => {
                return Err(path_diagnostic(
                    anchor,
                    relative,
                    "package member path must be relative",
                    "package_member_absolute",
                ));
            }
        }
    }

    if normalized.as_os_str().is_empty() {
        return Err(path_diagnostic(
            anchor,
            relative,
            "package member path must name a file or directory",
            "package_member_empty",
        ));
    }
    Ok(normalized)
}

/// Walk up the candidate's ancestors until one exists on disk. The candidate
/// is anchored at the canonicalized package root, so an ancestor — the root
/// itself at worst — always exists; `None` is a defensive arm.
fn nearest_existing_ancestor(path: &Path) -> Option<&Path> {
    path.ancestors().find(|ancestor| ancestor.exists())
}

/// Shared shape for member-path failures: the anchor file (the manifest),
/// the issue code, and the offending path as diagnostic args.
fn path_diagnostic(
    anchor: &Path,
    path: &str,
    message: &'static str,
    issue: &'static str,
) -> Diagnostic {
    crate::package_diagnostic_error(format!("{message}: {path}"))
        .with_file(anchor.display().to_string())
        .with_arg("issue", issue)
        .with_arg("path", path.to_owned())
}

#[cfg(test)]
#[path = "member_path_test.rs"]
mod tests;
