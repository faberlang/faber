//! Compiler view of the package manifest (`faber.toml`).
//!
//! Owns the compiler-relevant projection of the package manifest: package
//! identity, source paths, library identity, build target, locale,
//! dependencies, and per-target build tables, plus the helpers that map a
//! `[build] target` spelling to a compiler [`Target`] and reject unknown
//! `[target.<key>]` tables. Product-only sections (`[device]`, `[product]`,
//! `[format]`, `[dispatch]`) deliberately stay in faber's product view: this
//! projection tolerates them as unknown tables instead of re-declaring
//! product types, so both views parse the same file in one pass; faber
//! re-parses the file with `deny_unknown_fields` for its stricter surface.
//!
//! Boundary: [`read_manifest`] takes a manifest path on disk and returns the
//! deserialized struct; the mapping helpers take already-parsed values. The
//! declared sub-tables use `deny_unknown_fields`, so a misspelled field
//! inside a compiler table fails closed here, while the root struct does
//! not, so product tables pass through unread. Cross-field rules (name and
//! provider shape, entry presence, build kind, source-root set) are enforced
//! by manifest validation in `discovery.rs`, which is also the struct's main
//! consumer; `artifact_plan`, `library`, and `rust_target` read it for
//! target and library facts.
//!
//! Failures are structured diagnostics carrying the manifest path and an
//! `issue` argument. The only I/O is [`read_manifest`] reading one file;
//! nothing here runs tools or mutates shared state.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use radix_module::codegen::Target;
use radix_module::diagnostics::Diagnostic;
use serde::Deserialize;

/// Compiler projection of `faber.toml`.
///
/// Carries the fields whose meaning is required to construct and compile a
/// source package; every field except `package` defaults, so a minimal
/// manifest is just a `[package]` table with a name. Product-only sections
/// (`[device]`, `[product]`, `[format]`, `[dispatch]`) are not declared here
/// and are tolerated as unknown tables; faber's product view re-parses the
/// file with `deny_unknown_fields`.
#[derive(Debug, Deserialize)]
pub struct FaberManifest {
    /// Package identity used for generated crate metadata and binary naming.
    pub package: ManifestPackage,

    /// Source-layout settings for package graph discovery.
    #[serde(default)]
    pub paths: ManifestPaths,

    /// Source-library provider metadata.
    #[serde(default)]
    pub library: Option<ManifestLibrary>,

    /// Build settings accepted by the current package compiler.
    #[serde(default)]
    pub build: ManifestBuild,

    /// Code-locale settings used to select a source and diagnostic surface.
    ///
    /// Canonical TOML section is `[locale]`. The `reader` alias keeps
    /// manifests written before the section was renamed parsing; drop it
    /// once no manifest in the tree spells the section `[reader]`
    /// (sweep marker `LEGACY_READER_MANIFEST_ALIAS`).
    #[serde(default, alias = "reader")]
    pub locale: ManifestReader,

    /// Target-specific build and binding metadata, e.g. `[target.rust]`.
    #[serde(default)]
    pub target: BTreeMap<String, ManifestTarget>,

    /// Direct exact dependency pins (`name = "version"`). Resolved paths live in `faber.lock`.
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,
}

/// `[package]` metadata from `faber.toml`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestPackage {
    /// Human-authored package name; sanitized before it becomes a Cargo
    /// name. Manifest validation requires it non-empty and restricted to
    /// ASCII letters, digits, `_`, and `-`.
    pub name: String,

    /// Package version copied into the generated Cargo manifest. Defaults to
    /// `"0.1.0"`; must be non-empty after trimming (checked at validation).
    #[serde(default = "default_version")]
    pub version: String,

    /// Faber source edition, distinct from the generated Rust edition.
    /// Defaults to `"2026"`; must be non-empty after trimming.
    #[serde(default = "default_edition")]
    pub edition: String,
}

/// `[paths]` metadata that anchors package source discovery.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestPaths {
    /// Directory containing package source files, relative to the manifest.
    ///
    /// Supported values are `"src"` (the default) and `"."` (the package
    /// root, which resolves to the root itself rather than through member
    /// resolution). Any other value — nested roots such as
    /// `"components/faber"` or depth-1 customs such as `"lib"` — is rejected
    /// by manifest validation in `discovery.rs` until a usage contract for
    /// custom source roots exists.
    #[serde(default = "default_source_path")]
    pub source: String,

    /// Entry module path, relative to `source`; required for binary packages
    /// (`build.kind = "bin"`) and unused by library packages.
    pub entry: Option<String>,

    /// Directory holding provider checkouts (`<home>/gradus/src`, ...) for
    /// `provider:module` imports; relative to the manifest. The
    /// `--library-home` flag wins.
    #[serde(default)]
    pub library_home: Option<String>,

    /// Named import templates for `§name/rest` forms (values relative to package root).
    ///
    /// Example:
    /// ```toml
    /// [paths.templates]
    /// gnu = "../common/gnu"
    /// ```
    /// then `importa ex "§gnu/argv"` resolves under that directory.
    #[serde(default)]
    pub templates: BTreeMap<String, String>,
}

/// `[library]` metadata for source-library packages (those consumed through
/// `provider:module` imports). Required exactly when `build.kind = "lib"`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestLibrary {
    /// Provider prefix used by imports such as `provider:module/path`.
    /// Validated to the same segment shape as a package name (ASCII letters,
    /// digits, `_`, `-`).
    pub provider: String,
}

/// `[build]` metadata accepted by the package command surface.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestBuild {
    /// Backend target requested by the package. `None` selects the implicit
    /// portable default (FHIR package + derived FMIR run) per the FHIR
    /// package delivery; `Some("rust")` keeps the explicit Rust/Cargo route.
    /// `faber init` intentionally leaves this unset so fresh packages are
    /// portable by default. The value is trimmed, and the legacy
    /// `typescript` spelling is accepted as `ts` (see [`manifest_build_target`]).
    #[serde(default)]
    pub target: Option<String>,

    /// Backend targets supported by a library package. Required non-empty
    /// when `build.kind = "lib"`, and required empty for binary packages
    /// (both enforced at manifest validation).
    #[serde(default)]
    pub targets: Vec<String>,

    /// Package output kind: `"bin"` (the default, a binary application
    /// package whose entry is compiled to a runnable artifact) or `"lib"`
    /// (a source-library package consumed through `provider:module`
    /// imports). Any other value is rejected at manifest validation.
    #[serde(default = "default_build_kind")]
    pub kind: String,

    /// Generated Rust struct-field spelling policy (`Preserve` keeps the
    /// authored spelling, `SnakeCase` rewrites it); read by the Rust target
    /// leaf when the `hir-rust` feature is enabled.
    #[serde(default)]
    #[allow(dead_code)]
    // manifest compatibility: accepted even when the Rust target leaf is disabled
    pub rust_field_names: ManifestRustFieldNames,
}

/// `[locale]` metadata for package code-locale selection.
///
/// The type keeps its historical `ManifestReader` name and the `reader`
/// section alias (see [`FaberManifest::locale`]) so older manifests keep
/// parsing; rename both together once no manifest spells the section
/// `[reader]` (sweep marker `LEGACY_READER_MANIFEST_ALIAS`).
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ManifestReader {
    /// Locale id such as `en`, `la`, `th-TH`, or `zh-Hans`; selects the reader
    /// pack used to read this package's sources.
    pub locale: Option<String>,

    /// Optional locale pack path relative to the package root; the product's
    /// locale loader reads it to override the installed pack for this
    /// package's sources.
    pub pack: Option<String>,
}

/// `[target.<name>]` metadata for target-specific implementation data.
///
/// Keys are accepted build-target spellings only; [`validate_target_tables`]
/// rejects any other key, because a table nothing looks up would load as
/// empty bindings with nothing pointing back at the manifest.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ManifestTarget {
    /// Binding manifest path, relative to the package root: names the
    /// library binding manifest that declares this target's native
    /// bindings. A library package that declares one builds a native crate.
    pub bindings: Option<String>,

    /// Runtime host policy for generated applications. `native` is the only
    /// policy: it links the application against the native host runtime, so
    /// the generated artifact is a Cargo crate rather than a bare file.
    pub host: Option<ManifestRustHost>,

    /// Target dependency pins, e.g. `[target.rust.dependencies]`.
    pub dependencies: BTreeMap<String, String>,

    /// Build command line, replacing the backend recipe's `build` command
    /// line entirely rather than extending it.
    pub build: Option<Vec<String>>,

    /// Run command line, replacing the backend recipe's `run` command line
    /// entirely rather than extending it.
    pub run: Option<Vec<String>>,

    /// Compiler options of the backend recipe to change. Each key replaces
    /// the recipe's same key; unnamed keys keep the backend default.
    pub compiler_options: BTreeMap<String, serde_json::Value>,

    /// Extra tool flags, added to the backend recipe's build command line
    /// where the recipe places them (`{flags}`).
    pub flags: Vec<String>,

    /// Build tags, passed through the flag the backend recipe names for
    /// `tags` (for Go, `-tags`).
    pub tags: Vec<String>,

    /// Operating system to build for, set in the build tool's environment
    /// under the variable the backend recipe names for `os`.
    pub os: Option<String>,

    /// Architecture to build for, set in the build tool's environment under
    /// the variable the backend recipe names for `arch`.
    pub arch: Option<String>,
}

/// Runtime host policy for a generated Rust application, from
/// `[target.rust] host`.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ManifestRustHost {
    /// Build and link against the native host runtime; the generated
    /// artifact is a Cargo crate whose host provider serves the program's
    /// runtime routes.
    Native,
}

/// Generated Rust struct-field spelling policy, from
/// `[build] rust_field_names`.
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ManifestRustFieldNames {
    /// Keep the authored field spelling (the default).
    #[default]
    Preserve,
    /// Rewrite field names to `snake_case`.
    SnakeCase,
}

// `#[serde(default)]` on the struct field deserializes through this impl;
// the field defaults stay with the serde default functions below.
impl Default for ManifestPaths {
    fn default() -> Self {
        Self {
            source: default_source_path(),
            entry: None,
            library_home: None,
            templates: BTreeMap::new(),
        }
    }
}

// Same role as the `ManifestPaths` impl: one source of truth for the
// field defaults shared by serde and `Default::default()`.
impl Default for ManifestBuild {
    fn default() -> Self {
        Self {
            target: None,
            targets: Vec::new(),
            kind: default_build_kind(),
            rust_field_names: ManifestRustFieldNames::Preserve,
        }
    }
}

/// Serde default for `[package] version`.
fn default_version() -> String {
    "0.1.0".to_owned()
}

/// Serde default for `[package] edition`: the current Faber source edition.
fn default_edition() -> String {
    "2026".to_owned()
}

/// Serde default for `[paths] source`: the conventional `src` directory.
fn default_source_path() -> String {
    "src".to_owned()
}

/// Serde default for `[build] kind`: a binary application package.
fn default_build_kind() -> String {
    "bin".to_owned()
}

/// Whether a [`Target`] has a package build route the product can honour.
///
/// `MirStepper` (the internal MIR interpreter lane) and `MirAmd` (an
/// internal emit-family probe) are compiler-internal targets with no
/// `-t` spelling on the product CLI, so the manifest rejects them by name
/// instead of accepting a build nothing can execute.
fn is_manifest_build_target(target: Target) -> bool {
    !matches!(target, Target::MirStepper | Target::MirAmd)
}

/// The accepted `[build] target` spellings, in [`Target::ALL`] order — the
/// same vocabulary the product CLI accepts for `-t`, derived from the
/// variant universe instead of a second hand-typed list.
fn manifest_build_target_spellings() -> String {
    Target::ALL
        .iter()
        .copied()
        .filter(|target| is_manifest_build_target(*target))
        .map(|target| target.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Map a manifest `[build] target` value (or `None` for the implicit portable
/// default) to a compiler [`Target`].
///
/// `None` selects the portable FHIR package route. The value is trimmed, and
/// the legacy `typescript` spelling is accepted as `ts` so manifests already
/// in the wild keep parsing.
///
/// # Errors
/// Returns a structured diagnostic when the spelling names no target (issue
/// `package_build_target_unsupported`) or names an internal compiler target
/// with no package build route — `MirStepper` / `MirAmd` (issue
/// `package_build_target_internal`). Both list the accepted spellings.
pub fn manifest_build_target(target: Option<&str>, path: &Path) -> Result<Target, Box<Diagnostic>> {
    let Some(raw) = target.map(str::trim) else {
        return Ok(Target::HirFhir);
    };
    // `typescript` predates the canonical `ts` spelling; manifests already in
    // the wild keep parsing.
    let spelling = if raw == "typescript" { "ts" } else { raw };
    match Target::from_spelling(spelling) {
        None => Err(Box::new(
            crate::package_diagnostic_error(format!(
                "faber.toml build.target '{raw}' is not a build target; use one of: {}",
                manifest_build_target_spellings()
            ))
            .with_file(path.display().to_string())
            .with_arg("issue", "package_build_target_unsupported")
            .with_arg("target", raw.to_owned())
            .with_arg("accepted", manifest_build_target_spellings()),
        )),
        Some(target) if is_manifest_build_target(target) => Ok(target),
        // Only `MirStepper` / `MirAmd` reach this arm (the guard above takes
        // every eligible target).
        Some(internal) => Err(Box::new(
            crate::package_diagnostic_error(format!(
                "faber.toml build.target '{internal}' is an internal compiler target with no \
                 package build route; use one of: {}",
                manifest_build_target_spellings()
            ))
            .with_file(path.display().to_string())
            .with_arg("issue", "package_build_target_internal")
            .with_arg("target", internal.to_string())
            .with_arg("accepted", manifest_build_target_spellings()),
        )),
    }
}

/// Reject `[target.<key>]` tables whose key is not an accepted target
/// spelling.
///
/// Target tables are looked up by the canonical spelling of the target being
/// emitted, so a table under any other key is never read: its bindings would
/// load as empty and every bound call would fail as unbound with nothing
/// pointing at the manifest. The diagnostic names the key and lists the
/// accepted spellings (the `[build] target` vocabulary). No alias is accepted.
///
/// # Errors
/// Returns the first unknown `[target.<key>]` table as a structured
/// diagnostic.
pub fn validate_target_tables(
    targets: &BTreeMap<String, ManifestTarget>,
    path: &Path,
) -> Result<(), Box<Diagnostic>> {
    let Some(key) = targets
        .keys()
        .find(|key| !Target::from_spelling(key).is_some_and(is_manifest_build_target))
    else {
        return Ok(());
    };
    Err(Box::new(
        crate::package_diagnostic_error(format!(
            "faber.toml [target.{key}] is not a target; use one of: {}",
            manifest_build_target_spellings()
        ))
        .with_file(path.display().to_string())
        .with_arg("issue", "package_target_table_unknown")
        .with_arg("target", key.clone())
        .with_arg("accepted", manifest_build_target_spellings()),
    ))
}

/// Read and deserialize the compiler projection of a `faber.toml` manifest.
///
/// Product-only sections are tolerated (they are faber's product view);
/// unknown fields inside the declared compiler tables still fail closed.
///
/// # Errors
/// Returns an I/O diagnostic when the file cannot be read, and an
/// `invalid_package_manifest` diagnostic when the TOML text or a declared
/// field does not type-check.
pub fn read_manifest(path: &Path) -> Result<FaberManifest, Box<Diagnostic>> {
    let source =
        fs::read_to_string(path).map_err(|err| Box::new(Diagnostic::io_error(path, &err)))?;
    toml::from_str::<FaberManifest>(&source).map_err(|err| {
        Box::new(
            crate::package_diagnostic_error(format!("invalid faber.toml manifest: {err}"))
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_package_manifest"),
        )
    })
}

#[cfg(test)]
#[path = "manifest_test.rs"]
mod tests;
