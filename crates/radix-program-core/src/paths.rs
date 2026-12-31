//! Lexical path-key cleanup for discovery, import resolution, and package graph lookup.
//!
//! Accepts a host-platform `Path` and returns an owned `PathBuf`, removing `.` and attempting to
//! pop one accumulated component for each `..`. This pure operation neither accesses files nor
//! reports diagnostics. Callers choose the base directory and must apply the same policy when
//! producing and looking up keys. Containment checks belong in `member_path`; source loading in
//! `source_files` handles missing files. Equal keys are not proof of filesystem-object identity.

use std::path::{Component, Path, PathBuf};

/// Normalize lexical path components without consulting the filesystem.
///
/// Package compilation uses normalized paths as graph keys without requiring files to exist;
/// missing files can then be diagnosed by the loader rather than rejected by canonicalization.
///
/// Every `..` attempts `PathBuf::pop`, even if there is nothing to remove: leading or excess parent
/// components are discarded, not preserved: `../a` and `a` can produce the same key. Empty input
/// and paths reduced entirely by pops return an empty buffer. Relative input remains relative;
/// a root is not removed by a failed pop. Components other than `.` and `..` retain their OS-string
/// spelling without UTF-8 conversion or case folding.
///
/// This does not make a path absolute, follow symlinks, or check containment. In particular,
/// collapsing a symlink followed by `..` can differ from filesystem traversal, so the result must
/// not be used as a security or symlink-aware equivalence check.
#[must_use]
pub fn normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}
