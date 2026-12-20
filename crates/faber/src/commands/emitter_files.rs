//! Publish an opted-in package build. Validate the entire response and the
//! previous ownership list before replacing anything. Stage on the same volume
//! and restore displaced files if a later publication fails.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Error, ErrorKind};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    #[serde(default)]
    entry: Option<String>,
    files: Vec<Artifact>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    path: String,
    text: String,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Ownership {
    files: BTreeSet<String>,
}

/// Optional publication rules negotiated from target plugin capabilities.
#[derive(Clone, Copy, Default)]
pub(super) struct PublishOptions<'a> {
    /// Exact relative target manifest paths allowed alongside source files
    /// (for example, `Cargo.toml` or `Package.swift`).
    pub(super) allowed_manifests: &'a [&'a str],
    /// Whether bundles without a runnable `entry` artifact are permitted
    /// (for example, `--library --with-tests` or test-only packages).
    pub(super) allow_entryless: bool,
}

fn invalid(reason: &str) -> Error {
    Error::new(ErrorKind::InvalidData, reason)
}

fn is_safe_segment(part: &str, allow_interior_dots: bool) -> bool {
    if part.is_empty() {
        return false;
    }
    if allow_interior_dots {
        // Splitting on '.' rejects leading, trailing, and consecutive dots
        // (including `.` and `..`) while allowing interior dots such as `foo.test`.
        part.split('.').all(|sub| is_safe_segment(sub, false))
    } else {
        part.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    }
}

fn validate_rel_path(path: &str) -> io::Result<()> {
    let mut parts = path.split('/').peekable();
    while let Some(part) = parts.next() {
        let is_file = parts.peek().is_none();
        if !is_safe_segment(part, is_file) {
            return Err(invalid("invalid package artifact path"));
        }
    }
    Ok(())
}

fn validate_manifest_allowlist<'a>(
    allowed_manifests: &'a [&'a str],
) -> io::Result<BTreeSet<&'a str>> {
    let mut set = BTreeSet::new();
    let mut seen = BTreeSet::new();
    for &name in allowed_manifests {
        validate_rel_path(name)?;
        if Path::new(name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("fab"))
        {
            return Err(invalid("invalid package manifest allowlist entry"));
        }
        if !seen.insert(name.to_ascii_lowercase()) {
            return Err(invalid("duplicate package manifest allowlist entry"));
        }
        set.insert(name);
    }
    Ok(set)
}

fn validate(name: &str, extension: &str, allowed_manifests: &BTreeSet<&str>) -> io::Result<()> {
    if allowed_manifests.contains(name) {
        return Ok(());
    }
    let Some(stem) = name.strip_suffix(&format!(".{extension}")) else {
        return Err(invalid("wrong package file extension"));
    };
    validate_rel_path(stem)
}

fn exists(path: &Path, directory: bool) -> io::Result<bool> {
    match path.symlink_metadata() {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
        Ok(m) if if directory { m.is_dir() } else { m.is_file() } => Ok(true),
        Ok(_) => Err(invalid("unexpected package destination type")),
    }
}

fn destination(root: &Path, name: &str) -> io::Result<bool> {
    let path = root.join(name);
    for parent in path.ancestors().skip(1).take_while(|p| *p != root) {
        exists(parent, true)?;
    }
    exists(&path, false)
}

/// Only plain text files of the negotiated extension are accepted. A build
/// cannot replace files outside the preceding successful build's inventory.
#[cfg(test)]
pub(super) fn publish(
    root: &Path,
    target: &str,
    extension: &str,
    stdout: &[u8],
) -> io::Result<PathBuf> {
    publish_bundle(root, target, extension, PublishOptions::default(), stdout)?
        .ok_or_else(|| invalid("missing package entry artifact"))
}

/// Publish a validated package bundle with optional allowlisted target
/// manifests and optional entryless layout. All artifacts share the same
/// `.faber-<target>-modules.json` ownership index, unrelated-file protection,
/// and atomic rollback guarantees.
pub(super) fn publish_bundle(
    root: &Path,
    target: &str,
    extension: &str,
    options: PublishOptions<'_>,
    stdout: &[u8],
) -> io::Result<Option<PathBuf>> {
    let mut bundle: Bundle = serde_json::from_slice(stdout)?;
    if !target
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        || extension.is_empty()
        || !extension.bytes().all(|b| b.is_ascii_alphanumeric())
        || matches!(extension.to_ascii_lowercase().as_str(), "fab" | "toml")
    {
        return Err(invalid("invalid package build descriptor"));
    }
    let allowed_manifests = validate_manifest_allowlist(options.allowed_manifests)?;
    let mut next = Ownership::default();
    let mut seen = BTreeSet::new();
    for file in &bundle.files {
        validate(&file.path, extension, &allowed_manifests)?;
        if !seen.insert(file.path.to_ascii_lowercase()) {
            return Err(invalid("duplicate package output"));
        }
        next.files.insert(file.path.clone());
    }
    let entry = match bundle.entry.as_deref() {
        Some(entry) => {
            if !next.files.contains(entry) {
                return Err(invalid("missing package entry artifact"));
            }
            if allowed_manifests.contains(entry) {
                return Err(invalid("package entry cannot be a manifest file"));
            }
            Some(entry)
        }
        None if options.allow_entryless => None,
        None => return Err(invalid("missing package entry artifact")),
    };
    if bundle.files.is_empty() {
        return Err(invalid("missing package artifacts"));
    }
    let index_name = format!(".faber-{target}-modules.json");
    let index = root.join(&index_name);
    if !exists(root, true)? {
        fs::create_dir_all(root)?;
    }
    let mut old: Ownership = if exists(&index, false)? {
        serde_json::from_slice(&fs::read(&index)?)?
    } else {
        Ownership::default()
    };
    for name in &old.files {
        validate(name, extension, &allowed_manifests)?;
        destination(root, name)?;
    }
    for name in next.files.difference(&old.files) {
        if destination(root, name)? {
            return Err(invalid("package output would overwrite an unrelated file"));
        }
    }
    bundle.files.push(Artifact {
        path: index_name.clone(),
        text: serde_json::to_string(&next)?,
    });
    old.files.insert(index_name);
    let stage = tempfile::tempdir_in(root)?;
    for (i, file) in bundle.files.iter().enumerate() {
        let path = stage.path().join(i.to_string());
        fs::write(&path, &file.text)?;
        super::phase_counts::record_persisted_write();
        #[cfg(unix)]
        if entry == Some(file.path.as_str()) {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700))?;
        }
    }
    let mut moves = Vec::new();
    let mut relocate = |from: PathBuf, to: PathBuf| -> io::Result<()> {
        fs::rename(&from, &to)?;
        moves.push((from, to));
        Ok(())
    };
    let result = (|| -> io::Result<()> {
        for (i, name) in old.files.iter().enumerate() {
            if destination(root, name)? {
                relocate(root.join(name), stage.path().join(format!("old-{i}")))?;
            }
        }
        for (i, file) in bundle.files.iter().enumerate() {
            let path = root.join(&file.path);
            let parent = path
                .parent()
                .ok_or_else(|| invalid("package artifact lacks parent"))?;
            fs::create_dir_all(parent)?;
            relocate(stage.path().join(i.to_string()), path)?;
        }
        Ok(())
    })();
    if let Err(error) = result {
        for (from, to) in moves.into_iter().rev() {
            if let Err(e) = fs::rename(to, from) {
                return Err(Error::other(format!(
                    "rollback failed: {e}, saved files in {}",
                    stage.keep().display()
                )));
            }
        }
        return Err(error);
    }
    Ok(entry.map(|name| root.join(name)))
}

#[cfg(test)]
#[path = "emitter_files_test.rs"]
mod tests;
