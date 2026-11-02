//! Lexical path keys shared by package discovery, import resolution, and graph lookup.
//!
//! This pure transformation removes `.` and pops one accumulated component for each `..`. It does
//! not canonicalize files, follow symlinks, check containment, or produce an absolute path. Producers
//! and consumers of graph keys must apply the same policy; equal outputs are not proof that two
//! paths identify the same filesystem object.

use std::path::{Component, Path, PathBuf};

/// Normalize lexical path components without consulting the filesystem.
///
/// Package compilation uses normalized paths as graph keys without requiring files to exist;
/// missing files can then be diagnosed by the loader rather than rejected by canonicalization.
///
/// Every `..` attempts `PathBuf::pop`, even if there is nothing to remove: leading or excess parent
/// components are discarded, not preserved. Empty input and paths reduced entirely by pops return
/// an empty buffer. Relative input remains relative. In particular, this is not a containment or
/// symlink-aware equivalence check and must not be used as one.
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
