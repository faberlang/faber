//! Compiler side of the package lockfile (`faber.lock`).
//!
//! The package manager installs packages and writes this file; compilation
//! only reads it. The compiler never discovers a package-manager store root
//! and never consults an environment variable for installs: every path comes
//! from the lock itself or is joined onto the application package root (the
//! directory that holds the lock), never onto the process working directory.
//!
//! Boundary: input is a package root; outputs are the deserialized
//! [`FaberLock`], a name-keyed index of its packages, and package diagnostics
//! (code `PKG001`, identified by `issue` argument). A missing lock is
//! `Ok(None)`, not an error: only a package whose `faber.toml` declares
//! dependencies requires one, and [`validate_dependencies_against_lock`]
//! says so when it matters.
//!
//! Invariants: deserialization is `deny_unknown_fields`, so a lock written
//! for a schema this compiler does not know fails closed instead of silently
//! dropping fields. Duplicate package names and malformed `content_sha256`
//! values are diagnostics, never merges. The compiler checks that recorded
//! paths exist before use; it never re-hashes or re-installs content.
//!
//! Consumers: the product's library resolver feeds `interface_root` entries
//! into package-level library resolution; dependency validation runs before
//! any build consumes a lock entry.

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
/// Unknown keys are rejected (`deny_unknown_fields`): a lock written for a
/// newer schema is a hard read error rather than a silently lossy load.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaberLock {
    /// Locked packages in file order; [`lock_index`] is the keyed view.
    #[serde(default, rename = "package")]
    pub packages: Vec<LockedPackage>,
}

/// One installed dependency recorded by the package manager.
///
/// Field values are exactly what the lock file carries. The lock records
/// absolute paths; the resolve helpers below still accept a relative value by
/// joining it onto the application package root, so a relocated checkout
/// keeps loading. The compiler interprets `name`, `version`, `kind`, and
/// the recorded paths; the rest is retained schema read by package-manager
/// tooling (see the `allow(dead_code)` note).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // full lock schema is retained for diagnostics and future link work
pub struct LockedPackage {
    /// Provider name an import spells before its `:` separator (the `norma`
    /// of `norma:solum`); also the key of the lock index.
    pub name: String,
    /// Exact version pin of the installed snapshot.
    pub version: String,
    /// Provenance of the install (for example `path`); recorded by the
    /// package manager and not interpreted by the compiler.
    pub source: String,
    /// Root directory of the installed package, containing its own manifest.
    pub package_root: String,
    /// Install kind. `source` and `lib` entries are compiled from interface
    /// source at build time; any other kind is prebuilt and must carry an
    /// `artifact` and `target_manifest` file.
    pub kind: String,
    /// Target language recorded for a prebuilt artifact; retained schema.
    pub target_language: String,
    /// Target triple recorded for a prebuilt artifact; retained schema.
    pub target_triple: String,
    /// Path to the prebuilt package's target manifest; existence is checked
    /// only for prebuilt kinds.
    pub target_manifest: String,
    /// Directory of `.fab` interface files; the root package-level library
    /// resolution reads locked modules from.
    pub interface_root: String,
    /// Path to the prebuilt package artifact; existence is checked only for
    /// prebuilt kinds.
    pub artifact: String,
    /// Rust crate name of the linked package; retained schema.
    #[serde(rename = "crate")]
    pub crate_name: String,
    /// `rustc` version recorded for a prebuilt artifact; retained schema.
    pub rustc: String,
    /// SHA-256 over the installed package snapshot (see the `faber.lock`
    /// contract); absent for locks written before the field existed. A
    /// present value must be 64 lowercase hexadecimal characters and is
    /// rejected with `locked_content_sha256_malformed` otherwise.
    #[serde(default)]
    pub content_sha256: Option<String>,
}

impl LockedPackage {
    /// The prebuilt artifact path exactly as recorded in the lock.
    ///
    /// Unlike [`Self::package_root_path`] this performs no application-root
    /// resolution: the lock contract records absolute paths here, and the
    /// existence check in `validate_locked_paths` uses the value as written.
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
    /// The lock records absolute paths; this fallback keeps a relocated
    /// checkout loadable when a writer recorded a relative path. Absolute
    /// values pass through unchanged.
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
    /// package root when the recorded value is relative.
    #[must_use]
    pub fn package_root_path(&self, app_package_root: &Path) -> PathBuf {
        Self::resolve_path(app_package_root, &self.package_root)
    }

    /// This package's `.fab` interface directory, resolved against the
    /// application package root when the recorded value is relative. This is
    /// the value the library resolver locks onto for build-time resolution.
    #[must_use]
    pub fn interface_root_path_for(&self, app_package_root: &Path) -> PathBuf {
        Self::resolve_path(app_package_root, &self.interface_root)
    }
}

/// Read `faber.lock` from a package root when present.
///
/// Effects: one file read. `Ok(None)` means the package root carries no
/// lock; callers that require one (declared dependencies) report that
/// themselves so the diagnostic can name the manifest, not this read.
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
        // Static invariant (safe by construction): `lock_index` returns `Err`
        // only with a non-empty diagnostics vector — it collects duplicate
        // package-name findings and errors only when at least one exists — so
        // popping the last finding is always sound.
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
/// discarded whenever any finding exists.
///
/// # Errors
/// Returns one `duplicate_locked_package` diagnostic per duplicated package
/// name and one `locked_content_sha256_malformed` diagnostic per digest that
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
/// it with their own findings; an empty vector is the only success.
///
/// A missing lock with declared dependencies is itself the first finding
/// (`missing_faber_lock`), naming the install step the operator owes.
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
/// lock contract records absolute paths for them).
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
