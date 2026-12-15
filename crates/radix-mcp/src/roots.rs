//! Workspace root confinement for read-only MCP filesystem tools.
//!
//! Ensures every file-reading tool (`faber_check_file`, navigation by `path`,
//! workspace `faber_doc`) can only inspect regular files inside explicitly
//! configured canonicalized root directories, preventing `../` traversal and
//! symlink escapes outside the workspace.

use std::fs;
use std::path::{Path, PathBuf};

/// Safety ceiling on the size of a single `.fab` file read through MCP (4 MiB).
pub const MAX_SOURCE_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Allowed canonicalized workspace root directories.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkspaceRoots {
    roots: Vec<PathBuf>,
}

impl WorkspaceRoots {
    /// Construct a [`WorkspaceRoots`] set by canonicalizing each supplied directory.
    ///
    /// # Errors
    ///
    /// Returns an error message if `roots` is empty, any root cannot be
    /// canonicalized, or any root is not a directory.
    pub fn new<I, P>(roots: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let mut canonical = Vec::new();
        for root in roots {
            let path = root.as_ref();
            let resolved = fs::canonicalize(path).map_err(|err| {
                format!(
                    "failed to canonicalize workspace root '{}': {err}",
                    path.display()
                )
            })?;
            if !resolved.is_dir() {
                return Err(format!(
                    "workspace root '{}' is not a directory",
                    path.display()
                ));
            }
            if !canonical.contains(&resolved) {
                canonical.push(resolved);
            }
        }
        if canonical.is_empty() {
            return Err("at least one workspace root directory is required".to_owned());
        }
        Ok(Self { roots: canonical })
    }

    /// Borrow the canonicalized allowed root directories.
    #[must_use]
    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    /// Resolve a caller-supplied path against the configured workspace roots and
    /// verify that the canonicalized target stays inside at least one root.
    ///
    /// Relative paths are resolved against the primary (first) workspace root.
    ///
    /// # Errors
    ///
    /// Returns an error message if no roots are configured, the path does not
    /// exist, resolves outside every configured root (including via symlinks),
    /// or is not a regular file.
    pub fn resolve_file(&self, requested: &str) -> Result<PathBuf, String> {
        let Some(primary_root) = self.roots.first() else {
            return Err("no workspace roots are configured for file access".to_owned());
        };
        let trimmed = requested.trim();
        if trimmed.is_empty() {
            return Err("path must not be empty".to_owned());
        }
        let raw_path = Path::new(trimmed);
        let candidate = if raw_path.is_absolute() {
            raw_path.to_path_buf()
        } else {
            primary_root.join(raw_path)
        };
        let canonical = fs::canonicalize(&candidate)
            .map_err(|err| format!("unable to resolve path '{trimmed}': {err}"))?;
        if !self.contains_canonical(&canonical) {
            return Err(format!(
                "path '{trimmed}' resolves outside allowed workspace roots"
            ));
        }
        let metadata = fs::metadata(&canonical)
            .map_err(|err| format!("unable to inspect path '{trimmed}': {err}"))?;
        if !metadata.is_file() {
            return Err(format!("path '{trimmed}' is not a regular file"));
        }
        if metadata.len() > MAX_SOURCE_FILE_BYTES {
            return Err(format!(
                "file '{trimmed}' exceeds maximum readable size of {MAX_SOURCE_FILE_BYTES} bytes"
            ));
        }
        Ok(canonical)
    }

    /// Resolve a workspace-confined file and read its UTF-8 source text.
    ///
    /// # Errors
    ///
    /// Returns an error message if confinement fails or the file is not valid UTF-8.
    pub fn read_utf8_file(&self, requested: &str) -> Result<(PathBuf, String), String> {
        let path = self.resolve_file(requested)?;
        let content = fs::read_to_string(&path)
            .map_err(|err| format!("unable to read UTF-8 file '{}': {err}", path.display()))?;
        Ok((path, content))
    }

    /// Format `canonical_path` relative to its owning workspace root when possible.
    #[must_use]
    pub fn display_relative(&self, canonical_path: &Path) -> String {
        for root in &self.roots {
            if let Ok(rel) = canonical_path.strip_prefix(root) {
                return rel.display().to_string();
            }
        }
        canonical_path.display().to_string()
    }

    fn contains_canonical(&self, canonical: &Path) -> bool {
        self.roots.iter().any(|root| canonical.starts_with(root))
    }
}
