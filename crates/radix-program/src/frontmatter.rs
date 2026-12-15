//! Package policy checks on already parsed `+++` frontmatter and Rust test selectors.
//!
//! Source peeling and TOML parsing belong to `radix_module::driver`; manifest parsing belongs
//! to `crate::manifest`. The source loader uses this module to reject the first string-valued
//! frontmatter setting that conflicts with package identity, build settings, or source paths.
//! Validation compares spellings without normalization and does not mutate either input.
//!
//! `source_files` runs conflict checks after peeling and before lexing; a conflict prevents that
//! source from loading. This is policy validation, not a TOML schema or locale-selection pass.
//! Manifest lookup probes only the source root and its parent, silently treating failed existence
//! checks as misses. Other helpers do no I/O and render no diagnostics: they return the first
//! conflict or an owned selection for `crate::rust_target`. Any set CLI selector suppresses all
//! entry-file defaults; an all-`None` CLI value still permits those defaults.

use std::path::{Path, PathBuf};

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::FileFrontmatter;

use crate::MANIFEST_FILE;
use crate::discovery::PackageSpec;
use crate::manifest::FaberManifest;

/// Optional selectors forwarded to Rust package test generation.
///
/// Each `None` leaves that dimension unset. `Default` sets all three to `None`; a `Some` value,
/// even an empty string, counts as explicit when merging entry-file defaults. This carrier does
/// not validate selector strings or implement matching. These fields describe source-harness
/// generation, not selection of package MIR tests.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RustTestSelection {
    /// Test-name selector, supplied by the caller rather than entry frontmatter.
    pub name: Option<String>,
    /// Suite selector; the entry file's `sectio` supplies a default when no CLI field is set.
    pub suite: Option<String>,
    /// Tag selector; only the first string in entry `probanda.tags` supplies a default.
    /// Non-string elements are skipped, and an empty string still counts as a tag.
    pub tag: Option<String>,
}

/// Locate an existing `faber.toml` at the source root or, failing that, its immediate parent.
///
/// Paths come from `spec`; this is not an ancestor search and does not consult `manifest_backed`.
/// The source-root candidate wins when both exist. `None` means neither existence probe succeeded,
/// including inaccessible candidates. A returned path has not been checked for regular-file status,
/// readability, or valid TOML; callers requiring a manifest must read and validate it separately.
#[must_use]
pub fn manifest_path_for_spec(spec: &PackageSpec) -> Option<PathBuf> {
    let direct = spec.source_root.join(MANIFEST_FILE);
    if direct.exists() {
        return Some(direct);
    }

    spec.source_root
        .parent()
        .map(|parent| parent.join(MANIFEST_FILE))
        .filter(|path| path.exists())
}

/// Compare exact string values, returning a package diagnostic only for a mismatch.
/// Labels become named arguments so callers can identify the conflicting fields without parsing
/// the human-readable message; equality is not target-alias or filesystem-path equivalence.
fn frontmatter_manifest_conflict(
    file: &str,
    frontmatter_label: &str,
    frontmatter_value: &str,
    manifest_label: &str,
    manifest_value: &str,
) -> Option<Diagnostic> {
    if frontmatter_value == manifest_value {
        return None;
    }
    Some(
        crate::package_diagnostic_error(format!(
            "frontmatter {frontmatter_label} `{frontmatter_value}` cannot override faber.toml {manifest_label} `{manifest_value}`"
        ))
        .with_file(file.to_owned())
        .with_arg("issue", "frontmatter_manifest_override")
        .with_arg("frontmatter", frontmatter_label)
        .with_arg("frontmatter_value", frontmatter_value)
        .with_arg("manifest", manifest_label)
        .with_arg("manifest_value", manifest_value),
    )
}

/// Check parsed file settings against the package manifest, returning only the first conflict.
///
/// Checks run in this order: build target, build kind, package name, package version, source path,
/// entry path. Only values exposed by the frontmatter's string accessors participate; this is not
/// frontmatter schema validation. Target and entry are compared only when the manifest supplies
/// them. An absent manifest target or entry allows the file setting without establishing a new
/// manifest value. Other compared fields include defaults already installed by manifest parsing.
///
/// `None` means no checked conflict, including absent frontmatter; it does not establish that all
/// frontmatter fields are valid. The caller decides whether to stop source loading.
///
/// # Errors
///
/// A mismatch yields `Some` containing `PKG001` with issue `frontmatter_manifest_override`,
/// field/value arguments, and `path` as the file label. The path is not opened, and neither input
/// is changed.
#[must_use]
pub fn validate_frontmatter_against_manifest(
    path: &Path,
    frontmatter: Option<&FileFrontmatter>,
    manifest: &FaberManifest,
) -> Option<Diagnostic> {
    let frontmatter = frontmatter?;
    let file = path.display().to_string();

    if let Some(target) = frontmatter.build_target() {
        // Only an explicit manifest target constrains this comparison. Do not
        // equate the absence of a target with any particular target spelling;
        // interpreting the file's setting belongs to later configuration policy.
        if let Some(manifest_target) = manifest.build.target.as_deref()
            && let Some(diag) = frontmatter_manifest_conflict(
                &file,
                "[build].target",
                target,
                "target",
                manifest_target,
            )
        {
            return Some(diag);
        }
    }
    if let Some(kind) = frontmatter.build_kind()
        && let Some(diag) =
            frontmatter_manifest_conflict(&file, "[build].kind", kind, "kind", &manifest.build.kind)
    {
        return Some(diag);
    }

    if let Some(name) = frontmatter.package_name()
        && let Some(diag) = frontmatter_manifest_conflict(
            &file,
            "[package].name",
            name,
            "name",
            &manifest.package.name,
        )
    {
        return Some(diag);
    }
    if let Some(version) = frontmatter.package_version()
        && let Some(diag) = frontmatter_manifest_conflict(
            &file,
            "[package].version",
            version,
            "version",
            &manifest.package.version,
        )
    {
        return Some(diag);
    }

    if let Some(source) = frontmatter.paths_source()
        && let Some(diag) = frontmatter_manifest_conflict(
            &file,
            "[paths].source",
            source,
            "paths.source",
            &manifest.paths.source,
        )
    {
        return Some(diag);
    }
    if let Some(entry) = frontmatter.paths_entry()
        && let Some(manifest_entry) = manifest.paths.entry.as_deref()
        && let Some(diag) = frontmatter_manifest_conflict(
            &file,
            "[paths].entry",
            entry,
            "paths.entry",
            manifest_entry,
        )
    {
        return Some(diag);
    }

    None
}

/// Choose explicit CLI selectors as a group, or use entry-file suite and first-tag defaults.
///
/// If any CLI field is `Some`, the entire CLI value is cloned without filling its other fields.
/// Otherwise an entry's `sectio` and first usable `probanda` tag provide suite/tag; frontmatter
/// never supplies a name. `None` is returned only when all resulting fields are unset. Empty
/// strings are not discarded. This operation does not read files or validate selector syntax.
#[allow(dead_code)] // used by the optional Rust package target; no-rust builds still parse the type
pub fn merge_entry_test_selection(
    cli: Option<&RustTestSelection>,
    entry: Option<&FileFrontmatter>,
) -> Option<RustTestSelection> {
    let mut selection = cli.cloned().unwrap_or_default();
    // Treat the CLI value as one selection, not three independent fallbacks:
    // filling a missing CLI dimension could accidentally narrow an explicit request.
    let cli_overrides =
        selection.name.is_some() || selection.suite.is_some() || selection.tag.is_some();

    if !cli_overrides && let Some(entry) = entry {
        selection.suite = entry.sectio().map(str::to_owned);
        selection.tag = entry.probanda_first_tag();
    }

    (selection.name.is_some() || selection.suite.is_some() || selection.tag.is_some())
        .then_some(selection)
}

#[cfg(test)]
#[path = "frontmatter_test.rs"]
mod tests;
