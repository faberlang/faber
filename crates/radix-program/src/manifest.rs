//! Compiler-owned data projection and target-spelling checks for `faber.toml`.
//!
//! `read_manifest` reads one UTF-8 TOML file into owned settings, preserving authored
//! strings and relative paths. Deserialization establishes field shapes/defaults, not a
//! valid package: `discovery.rs` checks identity, build-kind, entry, and source-root rules,
//! then resolves member paths through `member_path`. Library loading and artifact planning
//! consume these settings later; this module neither loads source nor selects a runnable route.
//!
//! Root-level unknown sections are ignored so product-only settings can coexist with this
//! projection. Declared compiler subtables reject unknown fields. The product has its own
//! stricter manifest projection/validator; successful compiler parsing does not certify those
//! settings. Target helpers recognize names independently of compiled-in backend availability
//! and package-route support, and must be called separately from deserialization.
//!
//! Reads and spelling failures return diagnostics associated with the supplied manifest path;
//! spelling errors carry an `issue` argument, while filesystem failures use I/O diagnostics.
//! No files are written, tools launched, or shared state mutated. Package discovery in
//! `discovery.rs` is the next boundary for turning these raw values into source paths.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, Edition};
use radix_module::driver::{DiagnosticLevel, DiagnosticPolicy, DiagnosticRule, DiagnosticSelector};
use serde::Deserialize;

/// Compiler projection of `faber.toml`.
///
/// Carries the fields whose meaning is required to construct and compile a
/// source package; every field except `package` defaults, so a minimal
/// manifest can deserialize with just a `[package]` name. That does not satisfy
/// binary discovery, which also requires an entry. Unknown root keys are ignored,
/// including product-only sections, but compiler subtables reject unknown fields.
/// No strings, paths, dependency pins, or cross-field rules are validated by this type.
#[derive(Debug, Deserialize)]
pub struct FaberManifest {
    /// Package identity used for generated crate metadata and binary naming.
    pub package: ManifestPackage,

    /// Source-layout settings for package graph discovery.
    #[serde(default)]
    pub paths: ManifestPaths,

    /// Source-library provider metadata; `None` when the section is absent.
    /// Discovery requires it for `build.kind = "lib"`.
    #[serde(default)]
    pub library: Option<ManifestLibrary>,

    /// Optional executable plugin roles.
    #[serde(default)]
    pub emitter: Option<ManifestEmitter>,
    /// Optional source lifter role.
    #[serde(default)]
    pub lifter: Option<ManifestLifter>,
    /// Optional workspace member declarations.
    #[serde(default)]
    pub workspace: Option<ManifestWorkspace>,

    /// Build settings accepted by the current package compiler.
    #[serde(default)]
    pub build: ManifestBuild,

    /// Package reader-locale defaults, separate from diagnostic message locale policy.
    /// `[locale]` is canonical; `[reader]` is accepted for compatibility. Missing
    /// settings leave locale selection to the caller and per-file source policy.
    #[serde(default, alias = "reader")]
    pub locale: ManifestReader,

    /// Target-specific build and binding metadata, e.g. `[target.rust]`.
    /// Empty means no overrides. Keys need the separate `validate_target_tables` check.
    #[serde(default)]
    pub target: BTreeMap<String, ManifestTarget>,

    /// Direct dependency strings (`name = "version"`); empty means none declared.
    /// Intended as exact pins, but no version grammar is enforced here. Installed paths
    /// and exact version comparison belong to `lockfile`, not deserialization.
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,

    /// Package-level diagnostic enforcement overrides (`[diagnostics]`), mapping named
    /// groups (`deprecated`, `future-incompat`, `perf`, `style`, `all`) or registered
    /// catalog codes to `"allow" | "warn" | "deny"`. Validated by [`validate_diagnostics_table`].
    #[serde(default)]
    pub diagnostics: BTreeMap<String, String>,

    /// Package-level route prefix aliases (`[routes]`), mapping bare prefixes (such as `ui`)
    /// to canonical `@owner/pkg[/subpath]` route scopes. Validated by [`validate_routes_table`].
    #[serde(default)]
    pub routes: BTreeMap<String, String>,
}

/// Raw package metadata; discovery checks spelling and nonempty version/edition.
/// Construction/deserialization alone does not enforce those rules.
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
    /// Defaults to `"balbus"` ([`Edition::DEFAULT`]); validated against [`Edition`].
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
    /// resolution). Discovery rejects other values because later manifest lookup only
    /// probes the source root and its parent; accepting deeper roots would make that
    /// lookup incomplete. The stored value is not resolved by this type.
    #[serde(default = "default_source_path")]
    pub source: String,

    /// Entry module path, relative to `source`; required for binary packages
    /// (`build.kind = "bin"`). `None` is allowed for libraries; when present, even a
    /// library entry is resolved by discovery. Containment is under the package root,
    /// not necessarily under `source` after parent-component normalization.
    pub entry: Option<String>,

    /// Directory holding provider checkouts (`<home>/gradus/src`, ...) for
    /// `provider:module` imports; relative to the manifest. The
    /// `--library-home` flag wins at the product boundary. `None` supplies no override;
    /// neither resolution nor directory-existence checks occur in this data model.
    #[serde(default)]
    pub library_home: Option<String>,

    /// Named import templates for `§name/rest` forms (values relative to package root).
    ///
    /// Example:
    /// ```text
    /// [paths.templates]
    /// gnu = "../common/gnu"
    /// ```
    /// then `importa ex "§gnu/argv"` resolves under that directory. Empty adds no mounts;
    /// discovery resolves values separately and permits these mounts outside the package.
    #[serde(default)]
    pub templates: BTreeMap<String, String>,
}

/// `[library]` metadata for source-library packages (those consumed through
/// `provider:module` imports). Discovery requires this table when `build.kind = "lib"`;
/// parsing alone neither requires it nor refuses it for a binary.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestLibrary {
    /// Provider prefix used by imports such as `provider:module/path`.
    /// Validated to the same segment shape as a package name (ASCII letters,
    /// digits, `_`, `-`).
    pub provider: String,
}

/// Egress plugin declaration; consumers must validate its paths before use.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestEmitter {
    /// External target name.
    pub target: String,
    /// Plugin entry path relative to the package.
    pub entry: String,
}

/// Ingress plugin declaration; consumers must validate its paths before use.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestLifter {
    /// Foreign source language.
    pub language: String,
    /// Plugin entry path relative to the package.
    pub entry: String,
}

/// Workspace members, relative to the workspace root.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestWorkspace {
    /// Package member paths.
    pub members: Vec<String>,
}

/// `[build]` metadata accepted by the package command surface.
///
/// `kind` defaults to `bin`; it is validated as `bin` or `lib` and drives binary
/// entry-vs-library provider/target requirements. The target is optional: build and
/// package execution use it as a fallback when no target is explicitly selected,
/// while an explicit `--target` wins. `faber check` uses an explicit target for
/// analysis, but only a declared target (or flag) triggers its backend-refusal
/// probe. Dispatch providers additionally require the literal declared target
/// `rust`, independently of CLI override. See manifest validation and the package
/// command target resolvers for these checks.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestBuild {
    /// Optional single build-target spelling. `manifest_build_target` maps `None`
    /// to FHIR and accepts the legacy `typescript` spelling as `ts` after trimming.
    /// This field is not parsed into a target by deserialization, and a recognized
    /// spelling establishes neither backend availability nor an executable package route.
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
    /// imports). Any other value is rejected at manifest validation. This declaration
    /// does not certify that the requested backend can produce a runnable binary.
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
/// The type name and `[reader]` section alias preserve compatibility with older
/// manifests. Missing fields default independently to `None`; the product's locale
/// policy and source loader interpret them rather than this deserializer.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ManifestReader {
    /// Locale id such as `en`, `la`, `th-TH`, or `zh-Hans`; selects the reader
    /// pack used to read this package's sources. `None` leaves the choice to caller
    /// defaults and per-file metadata; it is not an implicit diagnostic-message locale.
    pub locale: Option<String>,

    /// Optional locale pack path relative to the package root; the product's
    /// locale loader reads it to override the installed pack for this
    /// package's sources. `None` uses normal pack resolution. The path is not resolved
    /// or checked for existence here.
    pub pack: Option<String>,
}

/// `[target.<name>]` metadata for target-specific implementation data.
///
/// Keys are accepted build-target spellings only; [`validate_target_tables`]
/// rejects any other key, because a table nothing looks up would load as
/// empty bindings with nothing pointing back at the manifest. Default construction
/// supplies no optional overrides and empty collections. Values are consumed by target
/// or product policy; parsing them does not prove that any backend uses them.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ManifestTarget {
    /// Opt in to generating a browser host for a Wasm package.
    pub browser: Option<bool>,
    /// Binding manifest path, relative to the package root: names the
    /// library binding manifest that declares this target's native
    /// bindings. `None` declares no binding manifest; no file is read here.
    pub bindings: Option<String>,

    /// Runtime host policy for generated applications. `native` is the only
    /// policy: it links the application against the native host runtime, so
    /// the generated artifact is a Cargo crate rather than a bare file. `None` leaves
    /// host policy unspecified; product validation restricts this setting to Rust.
    pub host: Option<ManifestRustHost>,

    /// Target dependency pins, e.g. `[target.rust.dependencies]`; empty adds none.
    /// Strings are retained without version validation.
    pub dependencies: BTreeMap<String, String>,

    /// Build command line, replacing the backend recipe's `build` command
    /// line entirely rather than extending it. `None` keeps the recipe default;
    /// `Some([])` remains an explicit empty command for the consumer to interpret.
    pub build: Option<Vec<String>>,

    /// Run command line, replacing the backend recipe's `run` command line
    /// entirely rather than extending it. `None` keeps the default; `Some([])` is
    /// preserved, not converted into absence or validated as executable.
    pub run: Option<Vec<String>>,

    /// Compiler options of the backend recipe to change. Each key replaces
    /// the recipe's same key; unnamed keys keep the backend default. Empty changes
    /// nothing; values are JSON-compatible data with no option-specific validation here.
    pub compiler_options: BTreeMap<String, serde_json::Value>,

    /// Extra tool flags, added to the backend recipe's build command line
    /// where the recipe places them (`{flags}`). Order is preserved; empty adds none.
    pub flags: Vec<String>,

    /// Build tags, passed through the flag the backend recipe names for
    /// `tags` (for Go, `-tags`). Empty adds no tags; interpretation is recipe-specific.
    pub tags: Vec<String>,

    /// Operating system to build for, set in the build tool's environment
    /// under the variable the backend recipe names for `os`. `None` supplies no override.
    pub os: Option<String>,

    /// Architecture to build for, set in the build tool's environment under
    /// the variable the backend recipe names for `arch`. `None` supplies no override.
    pub arch: Option<String>,

    /// Linker executable override for native builds (`[target.clif] linker = "..."` or
    /// `[target.llvm] linker = "..."`). `None` uses platform defaults; overridden by CLI `--linker`.
    pub linker: Option<String>,

    /// Optimization tier override for LLVM (`[target.llvm] opt = "none" | "basic" | "O2" | "O3"`).
    /// `None` uses `--release` or default `"none"`.
    pub opt: Option<String>,

    /// Optional LLVM `bin/` directory override (`[target.llvm] llvm_dir = "..."`).
    /// Honored only when `LLVM_HOME` is unset and no CLI override is provided.
    pub llvm_dir: Option<String>,

    /// Optional explicit `clang` path override (`[target.llvm] clang = "..."`).
    /// Honored only when `LLVM_HOME` is unset and no CLI override is provided.
    pub clang: Option<String>,

    /// Phase 4 reserved codegen-unit count (`[target.llvm] cgu_count = N`, `N >= 1`).
    pub cgu_count: Option<u32>,

    /// Phase 4 reserved ThinLTO toggle (`[target.llvm] thinlto = true`).
    pub thinlto: Option<bool>,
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
    Edition::DEFAULT.name().to_owned()
}

/// Validate and parse `[package] edition` from `faber.toml` into a typed [`Edition`].
///
/// Trims surrounding whitespace; matching is otherwise exact and lowercase-canonical.
/// `path` supplies diagnostic context only and no files are read.
///
/// # Errors
///
/// Returns a structured `PKG001` diagnostic when `raw` is empty or does not match a
/// supported [`Edition`] spelling (issue `package_edition_unsupported`, carrying
/// `edition` and `accepted`).
pub fn manifest_edition(raw: &str, path: &Path) -> Result<Edition, Box<Diagnostic>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        let accepted = Edition::accepted_names();
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml package.edition must not be empty")
                .with_file(path.display().to_string())
                .with_arg("issue", "package_edition_unsupported")
                .with_arg("edition", String::new())
                .with_arg("accepted", accepted),
        ));
    }
    Edition::parse(trimmed).ok_or_else(|| {
        let accepted = Edition::accepted_names();
        Box::new(
            crate::package_diagnostic_error(format!(
                "faber.toml package.edition '{trimmed}' is not supported; use one of: {accepted}"
            ))
            .with_file(path.display().to_string())
            .with_arg("issue", "package_edition_unsupported")
            .with_arg("edition", trimmed.to_owned())
            .with_arg("accepted", accepted),
        )
    })
}

/// Serde default for `[paths] source`: the conventional `src` directory.
fn default_source_path() -> String {
    "src".to_owned()
}

/// Serde default for `[build] kind`: a binary application package.
fn default_build_kind() -> String {
    "bin".to_owned()
}

/// Whether a recognized target identity may be declared in compiler manifest metadata.
///
/// `MirStepper` (the internal MIR interpreter lane) and `MirAmd` (an
/// internal emit-family probe) are compiler-internal targets with no
/// `-t` spelling on the product CLI, so the manifest rejects them by name
/// instead of accepting these internal identities. Other identities passing this filter
/// still need backend-availability and artifact-route admission later.
fn is_manifest_build_target(target: Target) -> bool {
    !matches!(target, Target::MirStepper | Target::MirAmd)
}

/// The accepted `[build] target` spellings, in [`Target::ALL`] order — the
/// declarable canonical vocabulary, derived from the variant universe rather than
/// a second list. It is not a list of available backends or runnable products.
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
/// in the wild keep parsing. Matching is otherwise exact and case-sensitive; an empty
/// string is not absence. `path` supplies diagnostic context only, and no files are read.
/// Success proves a declarable identity, not feature availability or package support.
///
/// # Errors
/// Returns a structured diagnostic when the spelling names no target (issue
/// `package_build_target_unsupported`) or names an internal compiler target
/// with no package build route — `MirStepper` / `MirAmd` (issue
/// `package_build_target_internal`). Both list the accepted spellings.
pub fn manifest_build_target(target: Option<&str>, path: &Path) -> Result<Target, Box<Diagnostic>> {
    manifest_build_target_for_edition(target, Edition::DEFAULT, path)
}

/// Edition-aware variant of [`manifest_build_target`].
///
/// The legacy `typescript` target alias is accepted in `balbus` (1.x) and retired in `hyginus`
/// (2.0), where callers must spell the canonical `"ts"`.
pub fn manifest_build_target_for_edition(
    target: Option<&str>,
    edition: Edition,
    path: &Path,
) -> Result<Target, Box<Diagnostic>> {
    let Some(raw) = target.map(str::trim) else {
        return Ok(Target::HirFhir);
    };
    // `typescript` predates the canonical `ts` spelling; accepted in balbus (1.x) and
    // hard-removed in hyginus (2.0) per ruling prior work.
    let spelling = if raw == "typescript" && edition < Edition::Hyginus {
        "ts"
    } else {
        raw
    };
    match Target::from_spelling(spelling) {
        None => {
            let accepted = manifest_build_target_spellings();
            Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml build.target '{raw}' is not a build target; use one of: {accepted}"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_build_target_unsupported")
                .with_arg("target", raw.to_owned())
                .with_arg("accepted", accepted),
            ))
        }
        Some(target) if is_manifest_build_target(target) => Ok(target),
        // Only `MirStepper` / `MirAmd` reach this arm (the guard above takes
        // every eligible target).
        Some(internal) => {
            let accepted = manifest_build_target_spellings();
            Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml build.target '{internal}' is an internal compiler target with no \
                     package build route; use one of: {accepted}"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_build_target_internal")
                .with_arg("target", internal.to_string())
                .with_arg("accepted", accepted),
            ))
        }
    }
}

/// Reject retired 1.x manifest aliases (`[reader]` -> `[locale]`) once `edition >= Edition::Hyginus`.
///
/// Called by both compiler and product `read_manifest` entry points so `[reader]` is rejected
/// uniformly under `hyginus` while staying accepted in `balbus`.
pub fn reject_retired_manifest_aliases(
    source: &str,
    edition_raw: &str,
    path: &Path,
) -> Result<(), Box<Diagnostic>> {
    let Ok(edition) = manifest_edition(edition_raw, path) else {
        return Ok(());
    };
    if edition < Edition::Hyginus {
        return Ok(());
    }
    if let Ok(table) = toml::from_str::<toml::Table>(source)
        && table.contains_key("reader")
    {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml [reader] was retired in edition 'hyginus'; use [locale] instead",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "package_reader_table_retired")
            .with_arg("edition", edition.name())
            .with_arg("replacement", "[locale]"),
        ));
    }
    Ok(())
}

/// Reject `[target.<key>]` tables whose key is not an accepted target
/// spelling.
///
/// Target tables are looked up by the canonical spelling of the target being
/// emitted, so a table under any other key is never read: its bindings would
/// load as empty and every bound call would fail as unbound with nothing
/// pointing at the manifest. The diagnostic names the key and lists the
/// accepted spellings (the `[build] target` vocabulary). An empty map succeeds. Keys
/// are not trimmed and do not accept aliases except `wasm` for `wasm-text`;
/// `typescript` is not accepted. Table values
/// are not checked. `path` is diagnostic context only, and no I/O occurs.
///
/// # Errors
/// Returns `package_target_table_unknown` for the first invalid key in `BTreeMap` order.
pub fn validate_target_tables(
    targets: &BTreeMap<String, ManifestTarget>,
    path: &Path,
) -> Result<(), Box<Diagnostic>> {
    let Some(key) = targets.keys().find(|key| {
        !matches!(key.as_str(), "wasm" | "llvm")
            && !Target::from_spelling(key).is_some_and(is_manifest_build_target)
    }) else {
        return Ok(());
    };
    let accepted = format!("{}, wasm, llvm", manifest_build_target_spellings());
    Err(Box::new(
        crate::package_diagnostic_error(format!(
            "faber.toml [target.{key}] is not a target; use one of: {accepted}"
        ))
        .with_file(path.display().to_string())
        .with_arg("issue", "package_target_table_unknown")
        .with_arg("target", key.clone())
        .with_arg("accepted", accepted),
    ))
}

/// Validate `[routes]` entries from `faber.toml`.
///
/// Rejects reserved or invalid prefix keys (`faber`, `runtime`, `norma`, or names containing
/// separators/quotes/`@`) and targets that are not canonical `@owner/pkg[/subpath]` scopes.
///
/// # Errors
/// Returns `package_route_alias_invalid` for the first invalid key or target in `BTreeMap` order.
pub fn validate_routes_table(
    routes: &BTreeMap<String, String>,
    path: &Path,
) -> Result<(), Box<Diagnostic>> {
    for (key, target) in routes {
        if !radix_module::semantic::passes::routes::route_alias_key_is_valid(key) {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml [routes] key '{key}' is reserved or invalid"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_route_alias_invalid")
                .with_arg("alias", key.clone()),
            ));
        }
        if !radix_module::semantic::passes::routes::route_alias_target_is_valid(target) {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml [routes] target '{target}' for '{key}' must be a canonical scope like '@owner/pkg'"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_route_alias_invalid")
                .with_arg("alias", key.clone())
                .with_arg("target", target.clone()),
            ));
        }
    }
    Ok(())
}

/// Build the package-level route alias table from `[dependencies]` scoped targets plus
/// explicit `[routes]` overrides (`[routes]` wins on key collision).
#[must_use]
pub fn manifest_route_aliases(manifest: &FaberManifest) -> BTreeMap<String, String> {
    let mut aliases = BTreeMap::new();
    for (dep_key, dep_val) in &manifest.dependencies {
        if radix_module::semantic::passes::routes::route_alias_key_is_valid(dep_key)
            && radix_module::semantic::passes::routes::route_alias_target_is_valid(dep_val)
        {
            aliases.insert(dep_key.clone(), dep_val.clone());
        }
    }
    for (alias, target) in &manifest.routes {
        aliases.insert(alias.clone(), target.clone());
    }
    aliases
}

/// Validate `[diagnostics]` entries from `faber.toml` and build the package-level
/// [`DiagnosticPolicy`].
///
/// Every key must be a known named diagnostic group (`deprecated`, `future-incompat`,
/// `perf`, `style`, `all`) or a registered catalog code (never a legacy `CODE:issue`
/// slug). Every value must be `"allow"`, `"warn"`, or `"deny"`.
///
/// Rules are ordered by selector specificity (`all` -> narrow named groups -> specific
/// codes) so individual code entries always override group entries regardless of TOML
/// key alphabetical order.
///
/// # Errors
/// Returns `package_diagnostic_selector_unknown` for an unrecognized key or
/// `package_diagnostic_level_invalid` for an invalid level string.
pub fn validate_diagnostics_table(
    diagnostics: &BTreeMap<String, String>,
    path: &Path,
) -> Result<DiagnosticPolicy, Box<Diagnostic>> {
    let mut rules = Vec::with_capacity(diagnostics.len());
    for (selector_raw, level_raw) in diagnostics {
        let Some(selector) = DiagnosticSelector::parse_known(selector_raw) else {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml [diagnostics] key '{selector_raw}' is not a known diagnostic group or code"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_diagnostic_selector_unknown")
                .with_arg("selector", selector_raw.clone()),
            ));
        };
        let Some(level) = DiagnosticLevel::parse(level_raw) else {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml [diagnostics] value '{level_raw}' for '{selector_raw}' is invalid; use one of: allow, warn, deny"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_diagnostic_level_invalid")
                .with_arg("selector", selector_raw.clone())
                .with_arg("level", level_raw.clone())
                .with_arg("accepted", "allow, warn, deny"),
            ));
        };
        rules.push(DiagnosticRule::new(selector, level));
    }
    rules.sort_by_key(|rule| rule.selector.specificity());
    Ok(DiagnosticPolicy {
        rules,
        ..DiagnosticPolicy::default()
    })
}

/// Load and validate a package's `[diagnostics]` policy for `input` if a `faber.toml`
/// manifest is discovered, merging `cli_policy` on top so CLI flags always override `faber.toml`.
///
/// When no manifest governs `input`, returns `Ok(cli_policy.clone())`. When a manifest is
/// present but unreadable, malformed, or contains an invalid `[diagnostics]` entry, fails
/// closed by returning the structured diagnostic rather than silently ignoring it.
///
/// # Errors
/// Returns the manifest I/O, parse, or `[diagnostics]` validation diagnostic.
pub fn resolve_package_diagnostic_policy(
    cli_policy: &DiagnosticPolicy,
    input: &Path,
) -> Result<DiagnosticPolicy, Box<Diagnostic>> {
    let Some(manifest_path) = crate::discovery::find_package_manifest_for_input(input) else {
        return Ok(cli_policy.clone());
    };
    let manifest = read_manifest(&manifest_path)?;
    let manifest_policy = validate_diagnostics_table(&manifest.diagnostics, &manifest_path)?;
    Ok(manifest_policy.with_overrides(cli_policy))
}

/// Parsed scoped library dependency target from `[dependencies]` (`@<owner>/<pkg>` with
/// optional `@<version>` pin).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedDependencyTarget {
    /// Repository or organization owner (e.g. `faberlang`).
    pub owner: String,
    /// Package name within the scope (e.g. `gradus`).
    pub package: String,
    /// Optional explicit version pin after the second `@` (e.g. `1.0.0`).
    pub version: Option<String>,
}

impl ScopedDependencyTarget {
    /// Canonical scoped provider identity (`@<owner>/<pkg>`), without any version pin.
    #[must_use]
    pub fn canonical_provider(&self) -> String {
        format!("@{}/{}", self.owner, self.package)
    }
}

/// Parse `@<owner>/<pkg>` or `@<owner>/<pkg>@<version>` from a `[dependencies]` value.
#[must_use]
pub fn parse_scoped_dependency_target(raw: &str) -> Option<ScopedDependencyTarget> {
    let rest = raw.strip_prefix('@')?;
    let (provider_part, version) = match rest.split_once('@') {
        Some((path, ver)) => {
            if ver.is_empty()
                || ver.contains('@')
                || !ver
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'+'))
            {
                return None;
            }
            (path, Some(ver.to_owned()))
        }
        None => (rest, None),
    };
    let canonical = format!("@{provider_part}");
    let (owner, package) = crate::library::parse_scoped_provider(&canonical)?;
    Some(ScopedDependencyTarget {
        owner: owner.to_owned(),
        package: package.to_owned(),
        version,
    })
}

/// Validate `[dependencies]` entries from `faber.toml` and return the package-local alias map
/// (`alias -> "@<owner>/<pkg>"`).
///
/// Accepts three forms without breaking existing manifests:
/// - Scoped alias: `mycode = "@owner/pkg"` or `gradus = "@faberlang/gradus@1.0.0"` (alias must
///   be a valid provider segment and must not shadow reserved `norma`).
/// - Direct scoped version pin: `"@owner/pkg" = "1.0.0"`.
/// - Legacy unscoped version pin: `name = "1.0.0"`.
///
/// # Errors
/// Returns a structured `PKG001` diagnostic on empty keys/values, aliasing `norma`, malformed
/// alias names, malformed scoped package keys, or malformed scoped target values.
pub fn validate_dependencies_table(
    dependencies: &BTreeMap<String, String>,
    path: &Path,
) -> Result<BTreeMap<String, String>, Box<Diagnostic>> {
    let mut aliases = BTreeMap::new();
    for (name, value) in dependencies {
        if name.trim().is_empty() {
            return Err(Box::new(
                crate::package_diagnostic_error("faber.toml [dependencies] key must not be empty")
                    .with_file(path.display().to_string())
                    .with_arg("issue", "invalid_dependency_key"),
            ));
        }
        if value.trim().is_empty() {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml dependency `{name}` version must be a non-empty exact string"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_dependency_value")
                .with_arg("dependency", name.clone()),
            ));
        }
        if value.starts_with('@') {
            if matches!(name.as_str(), "norma" | "faber") {
                return Err(Box::new(
                    crate::package_diagnostic_error(format!(
                        "faber.toml [dependencies] cannot alias reserved built-in library `{name}`"
                    ))
                    .with_file(path.display().to_string())
                    .with_arg("issue", "reserved_dependency_alias")
                    .with_arg("alias", name.clone()),
                ));
            }
            if !crate::library::is_valid_provider_segment(name) {
                return Err(Box::new(
                    crate::package_diagnostic_error(format!(
                        "faber.toml [dependencies] alias `{name}` must contain only ASCII letters, numbers, underscore, or hyphen"
                    ))
                    .with_file(path.display().to_string())
                    .with_arg("issue", "invalid_dependency_alias")
                    .with_arg("alias", name.clone()),
                ));
            }
            let Some(target) = parse_scoped_dependency_target(value) else {
                return Err(Box::new(
                    crate::package_diagnostic_error(format!(
                        "faber.toml [dependencies] target `{value}` for `{name}` is invalid; expected `@<owner>/<pkg>` or `@<owner>/<pkg>@<version>`"
                    ))
                    .with_file(path.display().to_string())
                    .with_arg("issue", "invalid_dependency_target")
                    .with_arg("alias", name.clone())
                    .with_arg("target", value.clone()),
                ));
            };
            aliases.insert(name.clone(), target.canonical_provider());
        } else if name.starts_with('@') && crate::library::parse_scoped_provider(name).is_none() {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml [dependencies] scoped package `{name}` is invalid; expected `@<owner>/<pkg>`"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_dependency_name")
                .with_arg("dependency", name.clone()),
            ));
        }
    }
    Ok(aliases)
}

/// Extract valid package-local `[dependencies]` aliases (`alias -> "@<owner>/<pkg>"`), ignoring
/// reserved `norma` and non-alias version pin rows.
#[must_use]
pub fn manifest_dependency_aliases(
    dependencies: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut aliases = BTreeMap::new();
    for (name, value) in dependencies {
        if matches!(name.as_str(), "norma" | "faber")
            || !crate::library::is_valid_provider_segment(name)
        {
            continue;
        }
        if let Some(target) = parse_scoped_dependency_target(value) {
            aliases.insert(name.clone(), target.canonical_provider());
        }
    }
    aliases
}

/// Extract legacy lock-managed `[dependencies]` entries (`name = "1.0.0"`), excluding scoped
/// aliases (`alias = "@owner/pkg[@ver]"`) and direct scoped pins (`"@owner/pkg" = "1.0.0"`)
/// that resolve through the managed library store without requiring `faber.lock`.
#[must_use]
pub fn lock_managed_dependencies(
    dependencies: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    dependencies
        .iter()
        .filter(|(name, value)| !name.starts_with('@') && !value.starts_with('@'))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

/// Read and deserialize the compiler projection of a `faber.toml` manifest.
///
/// Product-only sections are tolerated (they are faber's product view);
/// unknown fields inside the declared compiler tables still fail closed. The returned
/// value owns deserialized/defaulted settings; callers must separately validate target
/// spellings and discovery/product rules. Paths remain unresolved, and unknown root
/// sections are discarded rather than carried through for later serialization.
///
/// # Errors
/// Returns an I/O diagnostic when the file cannot be read, and an
/// `invalid_package_manifest` diagnostic when the TOML text or a declared
/// field does not type-check.
pub fn read_manifest(path: &Path) -> Result<FaberManifest, Box<Diagnostic>> {
    let source =
        fs::read_to_string(path).map_err(|err| Box::new(Diagnostic::io_error(path, &err)))?;
    let manifest = toml::from_str::<FaberManifest>(&source).map_err(|err| {
        Box::new(
            crate::package_diagnostic_error(format!("invalid faber.toml manifest: {err}"))
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_package_manifest"),
        )
    })?;
    reject_retired_manifest_aliases(&source, &manifest.package.edition, path)?;
    Ok(manifest)
}

#[cfg(test)]
#[path = "manifest_test.rs"]
mod tests;
