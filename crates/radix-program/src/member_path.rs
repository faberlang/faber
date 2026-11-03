//! Lexical member normalization and best-effort filesystem containment for manifest paths.
//!
//! Discovery sends package source/entry members here, but resolves import templates elsewhere
//! because templates may deliberately leave the package. `resolve_package_member` accepts a
//! package root, relative member text, and diagnostic anchor; it returns the original root
//! spelling joined with normalized member components, not a canonicalized output path.
//!
//! Lexical checks reject empty, absolute, and parent-escaping members. Filesystem checks
//! canonicalize the root and the nearest ancestor for which `Path::exists` succeeds, rejecting
//! an ancestor outside the canonical root. This is a check at lookup time, not a sandbox:
//! dangling symlinks and later filesystem changes are not covered by that ancestor proof.
//! No paths are created or opened for use. Failures return one diagnostic; lexical/containment
//! errors name the anchor and offending text, while canonicalization errors name the failed
//! filesystem path. See `discovery.rs` for source-root and entry policy, and `paths.rs` for
//! graph path normalization without member containment.

use std::fs;
use std::path::{Component, Path, PathBuf};

use radix_module::diagnostics::Diagnostic;

/// Normalize a relative member and check its nearest existing ancestor's containment.
///
/// `relative` must name something after lexical normalization and must not climb above
/// its own component stack. `package_root` must be canonicalizable; it need not be passed
/// in canonical form. `anchor` supplies diagnostic context and is never read.
///
/// The candidate need not exist. The deepest ancestor whose `Path::exists` returns true
/// is canonicalized and required to lie under the canonical root. This rejects resolvable
/// outward symlinks, but a dangling symlink can be skipped by `exists`; containment through
/// such a component is not verified. No open handle prevents symlink replacement after
/// checking, so this is not a safe-open API against concurrent filesystem mutation.
///
/// Returns `package_root` joined with the lexical result, retaining the caller's root
/// spelling (and relativity). Whitespace is only used to reject an all-whitespace input;
/// other components are not trimmed. No existence or file-kind guarantee is made for
/// the returned member, and no file or directory is created.
///
/// # Errors
/// Returns a diagnostic (issues `package_member_empty`,
/// `package_member_absolute`, `package_member_parent_escape`,
/// `package_member_symlink_escape`, `package_member_ancestor_missing`,
/// `package_root_canonicalize_failed`, `package_member_canonicalize_failed`)
/// for invalid lexical shapes, failed root/ancestor canonicalization, no observable
/// existing ancestor, or an observed ancestor outside the root. Canonicalization errors
/// use I/O diagnostics rather than the manifest-anchored package-error shape.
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
        // Lexical membership is insufficient: an existing symlink can resolve outside
        // the root even when every component was a permitted relative component.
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
/// `../a` escapes). Components are interpreted using the host platform's `Path`
/// rules, including prefix rejection where those prefixes are recognized. This is
/// lexical cancellation before filesystem lookup, not traversal through `a` on disk.
/// The result has at least one normal component; a bare `.` or `a/..` is refused.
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

/// Find the deepest ancestor for which `Path::exists` succeeds, including the candidate.
/// The canonical root normally supplies a fallback. Probe errors and dangling symlinks
/// count as nonexistence; `None` can also reflect a changing filesystem after root lookup.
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
