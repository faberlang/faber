//! Read and validate the compiler projection of `faber.lock`.
//!
//! Installation and lock writing belong to the package manager. This module reads UTF-8
//! TOML, builds an owned name index, and compares declared dependency strings with locked
//! versions. It never installs packages, discovers a store root, or verifies snapshot content.
//! `read_lock` checks schema, duplicate names, and digest spelling, not installed paths;
//! `validate_dependencies_against_lock` separately probes paths for declared dependencies.
//!
//! Unknown fields are refused at both document and package level. Missing/non-file locks
//! produce `Ok(None)`; dependencies require a lock only when their declaration map is nonempty.
//! Digest absence is accepted for older documents; a present digest must be lowercase hex of
//! length 64, but its agreement with installed bytes is not verified here.
//!
//! Package and interface roots resolve relative to the application package root. Artifact and
//! target-manifest paths instead remain as written, so relative values use process CWD when
//! probed. There is no containment or canonicalization check. Parsing returns one diagnostic;
//! indexing and dependency validation can return batches with package `issue` arguments.
//! Filesystem read failures use I/O diagnostics. Nothing is written or executed. The product's
//! library resolver consumes interface roots; `artifact_plan` also reads this schema.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::package_diagnostic_error;
use radix_module::diagnostics::Diagnostic;
use serde::Deserialize;

/// File name of the package lock inside a package root.
///
/// Written by the package manager; the compiler reads it but never writes,
/// moves, or deletes it.
pub const LOCK_FILE: &str = "faber.lock";

/// One deserialized `faber.lock` document.
///
/// Deserialization rejects unknown keys but does not by itself check package uniqueness,
/// digest spelling, or installed paths. Use `read_lock` or `lock_index` for index validity,
/// then `validate_dependencies_against_lock` for declared dependency/path checks.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaberLock {
    /// Locked packages in file order; an absent `package` array defaults to empty.
    /// `lock_index` creates the cloned, name-sorted view and rejects duplicate names.
    #[serde(default, rename = "package")]
    pub packages: Vec<LockedPackage>,
}

/// One installed dependency recorded by the package manager.
///
/// Strings retain their TOML values without trimming, normalization, version parsing,
/// or target-compatibility checks. All string fields are required, even for source
/// packages that do not use artifact metadata; unused strings may be empty. Only
/// `content_sha256` is optional. Direct construction/deserialization does not establish
/// that a package is installed or that its name/digest passes index validation.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // full lock schema is retained for diagnostics and future link work
pub struct LockedPackage {
    /// Provider name an import spells before its `:` separator (the `norma`
    /// of `norma:solum`); also the key of the lock index.
    pub name: String,
    /// Locked version string, compared exactly with the declaration without semver parsing.
    pub version: String,
    /// Provenance of the install (for example `path`); recorded by the
    /// package manager and not interpreted by the compiler.
    pub source: String,
    /// Installed package directory. Relative values resolve against the application root.
    /// Validation checks directory existence, not the presence or contents of its manifest.
    pub package_root: String,
    /// Install kind. `source` and `lib` entries are compiled from interface
    /// source at build time; any other kind is prebuilt and must carry an
    /// `artifact` and `target_manifest` file.
    pub kind: String,
    /// Recorded prebuilt target language; this module does not check compatibility.
    pub target_language: String,
    /// Recorded prebuilt target triple; this module does not check host compatibility.
    pub target_triple: String,
    /// Prebuilt target-manifest path, used as written rather than application-root-relative.
    /// Checked with `is_file` only for kinds other than `source` and `lib`; may otherwise
    /// be empty. Contents are not validated here.
    pub target_manifest: String,
    /// Interface-source directory used by package library resolution.
    /// Relative values resolve against the application root; validation only checks `is_dir`.
    pub interface_root: String,
    /// Prebuilt artifact path, used as written. Checked with `is_file` for kinds other
    /// than `source` and `lib`; may be empty for those source-compiled kinds.
    pub artifact: String,
    /// Rust crate name of the linked package; retained schema.
    #[serde(rename = "crate")]
    pub crate_name: String,
    /// `rustc` version recorded for a prebuilt artifact; retained schema.
    pub rustc: String,
    /// Recorded SHA-256 over the installed package snapshot; absent for locks written
    /// before the field existed. A present value must be 64 lowercase hexadecimal
    /// characters when checked by `lock_index`, or produces
    /// `locked_content_sha256_malformed`. `None` means no recorded digest, not a failed
    /// hash computation. Installed bytes are never hashed here.
    #[serde(default)]
    pub content_sha256: Option<String>,
}

impl LockedPackage {
    /// The prebuilt artifact path exactly as recorded in the lock.
    ///
    /// Unlike [`Self::package_root_path`] this performs no application-root
    /// resolution or I/O. Absolute values are expected for prebuilt paths; a relative
    /// value nevertheless remains relative and is probed against process CWD during
    /// dependency validation. An empty string becomes an empty `PathBuf`.
    #[must_use]
    pub fn artifact_path(&self) -> PathBuf {
        PathBuf::from(&self.artifact)
    }

    /// The prebuilt package's target-manifest path exactly as recorded.
    ///
    /// Same no-resolution contract as [`Self::artifact_path`].
    #[must_use]
    pub fn target_manifest_path(&self) -> PathBuf {
        PathBuf::from(&self.target_manifest)
    }

    /// Resolve a lock path field against the **application** package root
    /// (the directory that contains `faber.lock`), not the process CWD.
    ///
    /// Absolute values pass through unchanged; relative values are joined without
    /// lexical normalization, containment checks, canonicalization, or filesystem access.
    /// An empty value resolves to the application root. A relative application root
    /// produces a relative result, so callers should supply their intended absolute base.
    #[must_use]
    pub fn resolve_path(app_package_root: &Path, locked_path: &str) -> PathBuf {
        let path = PathBuf::from(locked_path);
        if path.is_absolute() {
            path
        } else {
            app_package_root.join(path)
        }
    }

    /// This package's root directory, resolved against the application
    /// package root when the recorded value is relative. Does not check existence.
    #[must_use]
    pub fn package_root_path(&self, app_package_root: &Path) -> PathBuf {
        Self::resolve_path(app_package_root, &self.package_root)
    }

    /// This package's `.fab` interface directory, resolved against the
    /// application package root when the recorded value is relative. This is
    /// the value the library resolver uses for build-time resolution. No files are read.
    #[must_use]
    pub fn interface_root_path_for(&self, app_package_root: &Path) -> PathBuf {
        Self::resolve_path(app_package_root, &self.interface_root)
    }
}

/// Read `faber.lock` from a package root when present.
///
/// Probes `<package_root>/faber.lock` and, when it is a regular file (possibly through
/// a symlink), reads it as UTF-8. `Ok(None)` means `is_file` returned false: this also
/// covers non-files and metadata-probe failures, not just absence. Declared dependencies
/// are a separate caller check. `Some` proves schema/index validity only; it does not
/// establish path existence, dependency agreement, or content integrity.
///
/// # Errors
/// Returns an IO diagnostic when the file cannot be read,
/// `invalid_faber_lock` when the TOML does not deserialize into the lock
/// schema, and the last duplicate-name or malformed-digest finding from
/// [`lock_index`] when the loaded document fails index validation.
pub fn read_lock(package_root: &Path) -> Result<Option<FaberLock>, Box<Diagnostic>> {
    let path = package_root.join(LOCK_FILE);
    if !path.is_file() {
        return Ok(None);
    }
    let source =
        fs::read_to_string(&path).map_err(|err| Box::new(Diagnostic::io_error(&path, &err)))?;
    let lock = toml::from_str::<FaberLock>(&source).map_err(|err| {
        Box::new(
            package_diagnostic_error(format!("invalid {LOCK_FILE}: {err}"))
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_faber_lock"),
        )
    })?;
    if let Err(mut diagnostics) = lock_index(&path, &lock) {
        // The read API has room for one finding, unlike the index API's batch. Preserve
        // its last duplicate/digest finding; the fallback only guards a broken helper
        // invariant, since lock_index returns Err only for a nonempty batch.
        let diagnostic = diagnostics.pop().unwrap_or_else(|| {
            package_diagnostic_error("internal invariant: duplicate lock diagnostics are non-empty")
        });
        return Err(Box::new(diagnostic));
    }
    Ok(Some(lock))
}

/// Index locked packages by name.
///
/// Findings are collected across the whole lock before failing, so one pass
/// reports every duplicate name and every malformed digest. A duplicate name
/// is an error, never a merge: the map would keep the later entry, but it is
/// discarded whenever any finding exists. Keys are exact, case-sensitive names, and
/// successful values are owned clones sorted by name. Empty input yields an empty map.
/// `lock_path` is diagnostic context only; this function performs no I/O and checks
/// neither version syntax, kind spelling, nor recorded path existence.
///
/// # Errors
/// Returns one `duplicate_locked_package` finding for each occurrence after a name's
/// first appearance, and one `locked_content_sha256_malformed` finding per digest that
/// is not 64 lowercase hexadecimal characters.
pub fn lock_index(
    lock_path: &Path,
    lock: &FaberLock,
) -> Result<BTreeMap<String, LockedPackage>, Vec<Diagnostic>> {
    let mut map = BTreeMap::new();
    let mut diagnostics = Vec::new();
    for package in &lock.packages {
        if map.insert(package.name.clone(), package.clone()).is_some() {
            diagnostics.push(
                package_diagnostic_error(format!(
                    "{LOCK_FILE} contains duplicate package name `{}`",
                    package.name
                ))
                .with_file(lock_path.display().to_string())
                .with_arg("issue", "duplicate_locked_package")
                .with_arg("package", package.name.clone()),
            );
        }
        if let Some(digest) = &package.content_sha256
            && !is_canonical_sha256(digest)
        {
            diagnostics.push(
                package_diagnostic_error(format!(
                    "{LOCK_FILE} package `{}` has malformed `content_sha256` `{digest}`; expected 64 lowercase hexadecimal characters",
                    package.name
                ))
                .with_file(lock_path.display().to_string())
                .with_arg("issue", "locked_content_sha256_malformed")
                .with_arg("package", package.name.clone()),
            );
        }
    }
    if diagnostics.is_empty() {
        Ok(map)
    } else {
        Err(diagnostics)
    }
}

/// `content_sha256` shape per the `faber.lock` contract: exactly 64
/// lowercase hexadecimal characters.
fn is_canonical_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Validate declared exact dependencies against the lock.
///
/// For every `faber.toml` dependency: it must appear in the lock with the
/// same version, and its recorded `package_root` / `interface_root` (and for
/// prebuilt kinds `artifact` / `target_manifest`) must exist on disk. The
/// result is a diagnostic batch rather than a `Result` because callers merge
/// it with their own findings; an empty vector means no findings from these checks.
/// Comparisons are exact string equality, not version-range resolution. Filesystem
/// probes follow symlinks and check file/directory kind, not contents or containment.
///
/// An empty dependency map returns immediately without validating even a supplied lock.
/// Otherwise a missing lock yields only `missing_faber_lock`; index errors across the
/// entire lock return before dependency checks. Extra undeclared lock entries are not
/// path-checked. A version mismatch does not suppress that dependency's path findings.
#[must_use]
pub fn validate_dependencies_against_lock(
    package_root: &Path,
    dependencies: &BTreeMap<String, String>,
    lock: Option<&FaberLock>,
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    if dependencies.is_empty() {
        return diagnostics;
    }
    let Some(lock) = lock else {
        diagnostics.push(
            package_diagnostic_error(format!(
                "faber.toml declares dependencies but {} is missing; install packages with the package manager first",
                package_root.join(LOCK_FILE).display()
            ))
            .with_file(package_root.join(LOCK_FILE).display().to_string())
            .with_arg("issue", "missing_faber_lock"),
        );
        return diagnostics;
    };
    let index = match lock_index(&package_root.join(LOCK_FILE), lock) {
        Ok(index) => index,
        Err(diagnostics) => return diagnostics,
    };
    for (name, version) in dependencies {
        let Some(locked) = index.get(name) else {
            diagnostics.push(
                package_diagnostic_error(format!(
                    "dependency `{name} = \"{version}\"` is declared in faber.toml but missing from {LOCK_FILE}"
                ))
                .with_file(package_root.join(LOCK_FILE).display().to_string())
                .with_arg("issue", "dependency_missing_from_lock")
                .with_arg("package", name.clone())
                .with_arg("version", version.clone()),
            );
            continue;
        };
        if &locked.version != version {
            diagnostics.push(
                package_diagnostic_error(format!(
                    "dependency `{name}` version mismatch: faber.toml has `{version}`, {LOCK_FILE} has `{}`",
                    locked.version
                ))
                .with_file(package_root.join(LOCK_FILE).display().to_string())
                .with_arg("issue", "dependency_version_mismatch")
                .with_arg("package", name.clone()),
            );
        }
        validate_locked_paths(package_root, locked, &mut diagnostics);
    }
    diagnostics
}

/// Existence checks for one locked package's recorded paths.
///
/// `package_root` and `interface_root` are resolved against the application
/// package root; `artifact` and `target_manifest` are used as written (the
/// writer convention expects absolute paths for them). No contents are read and no
/// paths are canonicalized. Path findings append even after a version mismatch and
/// carry the package name, but no diagnostic file is attached here.
fn validate_locked_paths(
    app_package_root: &Path,
    locked: &LockedPackage,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let package_root = locked.package_root_path(app_package_root);
    if !package_root.is_dir() {
        diagnostics.push(
            package_diagnostic_error(format!(
                "locked package_root for `{}` is missing or not a directory: {}",
                locked.name,
                package_root.display()
            ))
            .with_arg("issue", "locked_package_root_missing")
            .with_arg("package", locked.name.clone()),
        );
    }
    let interface_root = locked.interface_root_path_for(app_package_root);
    if !interface_root.is_dir() {
        diagnostics.push(
            package_diagnostic_error(format!(
                "locked interface_root for `{}` is missing or not a directory: {}",
                locked.name,
                interface_root.display()
            ))
            .with_arg("issue", "locked_interface_root_missing")
            .with_arg("package", locked.name.clone()),
        );
    }
    // Source and library (`lib`) packages are compiled into the application
    // artifact graph at build time from their interface sources, so a
    // prebuilt `artifact` / `target_manifest` pair is required only for the
    // other kinds.
    let source_compiled = locked.kind == "source" || locked.kind == "lib";
    if source_compiled {
        return;
    }
    let artifact = locked.artifact_path();
    if !artifact.is_file() {
        diagnostics.push(
            package_diagnostic_error(format!(
                "locked artifact for `{}` is missing: {}",
                locked.name,
                artifact.display()
            ))
            .with_arg("issue", "locked_artifact_missing")
            .with_arg("package", locked.name.clone()),
        );
    }
    let target_manifest = locked.target_manifest_path();
    if !target_manifest.is_file() {
        diagnostics.push(
            package_diagnostic_error(format!(
                "locked target_manifest for `{}` is missing: {}",
                locked.name,
                target_manifest.display()
            ))
            .with_arg("issue", "locked_target_manifest_missing")
            .with_arg("package", locked.name.clone()),
        );
    }
}

#[cfg(test)]
#[path = "lockfile_test.rs"]
mod tests;
