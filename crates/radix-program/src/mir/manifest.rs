//! Filesystem layout and lightweight metadata for source-backed package MIR artifacts.
//!
//! The route layer supplies prepared package paths and runtime requirements. This module
//! discovers the build root, creates output directories, and writes bytes; FMIR encoding and
//! decoding belong to `image`. Writes replace existing files and are not atomic. I/O failures
//! become diagnostics attributed to the supplied path; earlier writes are not rolled back.
//!
//! The scena manifest is a line-oriented record, not a parsed execution image. Admission checks
//! only required metadata markers. `routes::run_package_mir_artifact` then recompiles the stored
//! entry path; it does not execute MIR from this manifest or verify its source list. The prepared
//! package supplies entry/source identities and collected runtime names, not hashes or a validation
//! token. FMIR builders share the path and escaping helpers but own their schemas in `image` and
//! `radix-mir-fmir`. Relative path display is lexical, not a filesystem containment policy.

use super::{
    Diagnostic, PACKAGE_MIR_ARTIFACT_DIR, PACKAGE_MIR_ARTIFACT_VERSION, PACKAGE_MIR_TARGET_NAME,
    Path, PathBuf, PreparedPackageMir, fs, mir_diag, mir_issue_diag,
};

/// Discover the package root using the same input interpretation as other build routes.
///
/// Accepts a source file, package directory, or manifest path. Discovery may read the nearest
/// manifest for layout naming, but does not analyze source or create an output directory.
/// Absolute inputs are the product convention; relative paths remain relative.
///
/// # Errors
/// Returns the discovery diagnostic for a missing input or unreadable/malformed manifest.
pub(super) fn package_artifact_root(input: &Path) -> Result<PathBuf, Vec<Diagnostic>> {
    crate::discovery::discover_build_layout(input)
        .map(|layout| layout.package_root)
        .map_err(|diagnostic| vec![*diagnostic])
}

/// Create and return `<package_root>/target/faber-mir/<subdir>`.
///
/// An empty `subdir` selects the common artifact directory. Callers supply a trusted relative
/// subdirectory: this helper neither sanitizes it nor enforces containment within the root.
/// Existing directories are reused; creation is recursive and not rolled back on failure.
///
/// # Errors
/// Returns directory-creation diagnostics against `diagnostic_path`, not the output path.
pub(super) fn package_artifact_dir(
    package_root: &Path,
    diagnostic_path: &Path,
    subdir: &str,
) -> Result<PathBuf, Vec<Diagnostic>> {
    let artifact_root = package_root
        .join("target")
        .join(PACKAGE_MIR_ARTIFACT_DIR)
        .join(subdir);
    fs::create_dir_all(&artifact_root)
        .map_err(|error| vec![mir_diag(diagnostic_path, error.to_string())])?;
    Ok(artifact_root)
}

/// Replace `artifact_root.join(file)` with the supplied bytes and return that path.
///
/// Also used for the scena manifest, not just FMIR images. The directory must already exist;
/// callers supply a trusted filename. An empty byte slice creates or truncates to an empty file.
/// No encoding, admission, or content validation is performed.
///
/// # Errors
/// Returns write diagnostics at `diagnostic_path`; a failed write can leave a partial file.
pub(super) fn write_package_image(
    artifact_root: &Path,
    diagnostic_path: &Path,
    file: &str,
    bytes: impl AsRef<[u8]>,
) -> Result<PathBuf, Vec<Diagnostic>> {
    let image_path = artifact_root.join(file);
    fs::write(&image_path, bytes)
        .map_err(|error| vec![mir_diag(diagnostic_path, error.to_string())])?;
    Ok(image_path)
}

/// Render scena metadata without performing I/O or validating the prepared package again.
///
/// Uses a fixed `run_entry` name, preserves requirement order, and sorts displayed source paths
/// for stable output without deduplicating them. Empty vectors produce empty sections. Repeated
/// `requirement` and `file` lines are records, not TOML arrays; consumers here only test metadata
/// markers rather than parsing this as a TOML document. `package_root` controls lexical path
/// display and need not contain every source path.
pub(super) fn package_mir_manifest(
    prepared: &PreparedPackageMir<'_>,
    package_root: &Path,
) -> String {
    let entry = escape_manifest_value(&relative_or_display(package_root, &prepared.entry_path));
    let mut manifest = format!(
        "version = {PACKAGE_MIR_ARTIFACT_VERSION}\ntarget = \"{PACKAGE_MIR_TARGET_NAME}\"\nentry = \"{entry}\"\nentry_function = \"run_entry\"\n\n[runtime]\n"
    );
    for requirement in &prepared.runtime_requirements {
        manifest.push_str("requirement = \"");
        manifest.push_str(&escape_manifest_value(requirement));
        manifest.push_str("\"\n");
    }
    manifest.push_str("\n[sources]\n");
    let mut sources = prepared
        .source_paths
        .iter()
        .map(|source| relative_or_display(package_root, source))
        .collect::<Vec<_>>();
    sources.sort();
    for source in sources {
        manifest.push_str("file = \"");
        manifest.push_str(&escape_manifest_value(&source));
        manifest.push_str("\"\n");
    }
    manifest
}

/// Display `path` relative to `root` when it has that lexical prefix, otherwise display it whole.
///
/// Does not canonicalize, access the filesystem, or normalize `..`. Uses the platform path
/// display conversion, which can replace non-Unicode bytes; an equal root and path yields an
/// empty string. The result is for metadata and diagnostics, not a portable path identity.
#[must_use]
pub fn relative_or_display(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string()
}

/// Escape backslashes and double quotes for the manifest's quoted values.
///
/// Returns only the escaped contents, without surrounding quotes. Other characters, including
/// newlines and control characters, pass through unchanged; this is not a complete TOML
/// basic-string encoder for arbitrary input.
#[must_use]
pub fn escape_toml_basic_string(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Keep manifest values and public path writers on the same limited escaping policy.
pub(super) fn escape_manifest_value(value: &str) -> String {
    escape_toml_basic_string(value)
}

/// Admit a source-backed artifact when its required line markers are present.
///
/// Requires exact trimmed version and target lines, an entry-line prefix, and `[runtime]`.
/// Does not parse quoted values, enforce section placement, or verify entry/source contents.
/// A matching marker may coexist with contradictory lines; this is not a trust or integrity gate.
///
/// # Errors
/// Returns `package_mir_artifact_manifest_metadata_missing` at `path` when any marker is absent.
pub(super) fn validate_package_mir_manifest(
    manifest: &str,
    path: &Path,
) -> Result<(), Vec<Diagnostic>> {
    let has_version = manifest
        .lines()
        .any(|line| line.trim() == format!("version = {PACKAGE_MIR_ARTIFACT_VERSION}"));
    let has_target = manifest
        .lines()
        .any(|line| line.trim() == format!("target = \"{PACKAGE_MIR_TARGET_NAME}\""));
    let has_entry = manifest
        .lines()
        .any(|line| line.trim_start().starts_with("entry = \""));
    let has_runtime = manifest.lines().any(|line| line.trim() == "[runtime]");
    if has_version && has_target && has_entry && has_runtime {
        return Ok(());
    }
    Err(vec![mir_issue_diag(
        path,
        "package_mir_artifact_manifest_metadata_missing",
        "package MIR artifact manifest is missing required v1 metadata",
    )])
}
