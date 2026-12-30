//! Resolve package inputs and describe generated Rust build paths.
//!
//! Discovery accepts a directory, `faber.toml`, or an explicit source-file path.
//! It reads compiler-view manifest metadata and returns `PackageSpec`; source
//! loading, import traversal, and semantic analysis belong to [`crate::analyze`].
//! An explicit file overrides the entry; source loading subsequently seeds that
//! entry rather than every sibling. Build layout discovery only derives Cargo
//! paths and reads the manifest name,
//! so it does not certify the source graph or validate all manifest policy.
//!
//! Callers should supply absolute paths resolved at the product boundary. This
//! module normalizes lexically (discarding leading `..` components), but does
//! not enforce absoluteness or choose a resolution base. The diagnostic `base`
//! argument explains an earlier product resolution; it is not used to join the
//! input. Relative filesystem probes use process CWD. Declared members normally
//! use `member_path` containment checks that canonicalize existing ancestors;
//! the `"."` source root is returned directly. Paths retain the root's
//! lexical spelling. Explicit file overrides are not containment-checked here,
//! and template paths deliberately may escape the package root.
//!
//! Missing inputs and invalid compiler metadata return diagnostics. Discovery
//! neither creates build directories nor verifies that the selected entry exists;
//! a library without an entry uses its source directory as the graph anchor.
//! Source loading in `analyze` checks the chosen entry; import resolution uses
//! the retained roots/templates. Product-specific policy enters later through
//! `AnalysisSeams` in `analyze`. No source is parsed and no tools are launched here.

use std::path::{Path, PathBuf};

use radix_module::diagnostics::Diagnostic;

use crate::MANIFEST_FILE;
use crate::manifest::{
    FaberManifest, manifest_build_target_for_edition, manifest_edition, read_manifest,
    validate_diagnostics_table, validate_routes_table, validate_target_tables,
};
use crate::member_path::resolve_package_member;
use crate::paths::normalize_path;

/// Package entrypoints resolved from either `faber.toml` or legacy path input.
///
/// The compiler keeps package discovery separate from build layout discovery:
/// this type describes the Faber source graph only, not the generated Cargo
/// crate that may later be emitted under `target/faber/`. Paths are lexical,
/// not canonical filesystem identities. Public fields also allow construction
/// without discovery; such a value carries no manifest-validation proof.
#[derive(Clone, Debug)]
pub struct PackageSpec {
    /// Directory containing `faber.toml`, or the legacy package root.
    /// Discovery normalizes its spelling without resolving symlinks.
    pub package_root: PathBuf,
    /// Root used for default module segments; frontmatter groups can override them.
    /// Discovery does not require this directory to exist.
    pub source_root: PathBuf,
    /// Selected source file, or `source_root` for a manifest library without an entry.
    /// Explicit file input overrides the manifest entry without checking source-root
    /// membership; declared entries must stay inside the package, not necessarily
    /// inside `source_root`. Existence is checked by loading.
    pub entry: PathBuf,
    /// Import templates (`§name/rest`) joined to `package_root` and normalized.
    /// Keys are retained as authored without validation here. Empty means no
    /// templates; values may name missing paths or escape the root.
    pub templates: std::collections::BTreeMap<String, PathBuf>,
    /// Whether discovery read and compiler-validated `package_root/faber.toml`.
    /// This does not imply product-policy validation. Only legacy manifestless
    /// inputs are `false`; consumers use this bit to distinguish an optional
    /// manifest from one whose disappearance must be diagnosed.
    pub manifest_backed: bool,
    /// Whether the caller named this exact source file rather than a directory or
    /// manifest entry. Standalone file inputs load only their own import closure;
    /// directory and manifest-backed inputs keep package-wide source discovery.
    pub explicit_file_input: bool,
    /// Optional anchor directory for relative imports (`./...`) authored in [`Self::entry`],
    /// used when a staged inline/stdin shell snippet lives outside the caller's working directory.
    pub entry_import_dir: Option<PathBuf>,
}

/// Layout for a package build: generated Rust crate under `target/faber/`,
/// Cargo artifacts under sibling `target/debug/` and `target/release/`.
///
/// This is a path-only description: fields do not prove any file exists, that
/// Cargo has run, or that discovery validated a manifest. Constructors use fixed
/// basenames and do not add a platform-specific executable suffix. Public fields
/// allow custom layouts; `binary_name` reads the debug binary's basename.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildLayout {
    /// Lexically normalized package root used to derive all default paths.
    pub package_root: PathBuf,

    /// Manifest path for manifest-backed packages; may not exist for legacy
    /// direct-file or directory inputs.
    pub manifest_path: PathBuf,

    /// Root of the generated Rust crate.
    pub generated_crate_root: PathBuf,

    /// Cargo manifest written for the generated Rust crate.
    pub generated_cargo_manifest: PathBuf,

    /// Rust entrypoint written from the assembled package code.
    pub generated_rust_entry: PathBuf,

    /// Cargo target directory shared by generated build/test invocations.
    pub cargo_target_dir: PathBuf,

    /// Expected debug binary path produced by Cargo.
    pub debug_binary: PathBuf,

    /// Expected release binary path produced by Cargo.
    pub release_binary: PathBuf,
}

impl BuildLayout {
    /// Derive paths from an explicit root and a manifest or fallback package name.
    ///
    /// Normalizes `root` lexically and applies `sanitize_crate_name` to the name.
    /// The generated crate is `target/faber`, and its Cargo target directory is
    /// the package's `target`. No files are read, validated, or created; a relative
    /// root remains relative.
    pub fn from_package_root(root: impl AsRef<Path>, package_name: &str) -> Self {
        let package_root = normalize_path(root.as_ref());
        let manifest_path = package_root.join(MANIFEST_FILE);
        let target_base = package_root.join("target");
        let generated_root = target_base.join("faber");
        let binary = sanitize_crate_name(package_name);

        let debug_binary = target_base.join("debug").join(&binary);
        let release_binary = target_base.join("release").join(&binary);

        Self {
            package_root,
            manifest_path,
            generated_crate_root: generated_root.clone(),
            generated_cargo_manifest: generated_root.join("Cargo.toml"),
            generated_rust_entry: generated_root.join("src").join("main.rs"),
            cargo_target_dir: target_base,
            debug_binary,
            release_binary,
        }
    }

    /// Borrow the UTF-8 basename of `debug_binary`, falling back to `"package"`.
    ///
    /// For constructed layouts this is the sanitized package name. Manually
    /// edited fields need not obey that naming policy; this accessor does not
    /// sanitize again or compare the debug and release paths.
    #[must_use]
    pub fn binary_name(&self) -> &str {
        self.debug_binary
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("package")
    }
}

/// Derive a conservative Cargo package and binary basename from arbitrary text.
///
/// ASCII alphanumerics become lowercase, `-` and `_` remain, and each other
/// character becomes `-`. Leading/trailing separators are removed; an empty
/// result becomes `"package"`. A leading digit gains `"p-"`. Internal separators
/// are not collapsed. The result may contain hyphens and is not necessarily a
/// Rust identifier; callers must not reuse it as a module name without conversion.
/// Different inputs can produce the same name; no uniqueness check is performed.
#[must_use]
pub fn sanitize_crate_name(name: &str) -> String {
    if name.trim().is_empty() {
        return "package".to_owned();
    }
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if c == '-' || c == '_' {
            out.push(c);
        } else {
            out.push('-');
        }
    }
    let mut s = out.trim_matches(|c: char| c == '-' || c == '_').to_owned();
    if s.is_empty() {
        "package".clone_into(&mut s);
    }
    if s.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        s = format!("p-{s}");
    }
    s
}

/// Discovery returns one spec or the first boxed diagnostic, not partial package state.
type PackageDiscoveryResult = Result<PackageSpec, Box<Diagnostic>>;

/// Preserve both the resolved path and invocation base when discovery finds no input.
/// `artifact = manifest` gives product rendering a consistent package-input label.
fn missing_package_path_diagnostic(path: &Path, base: &Path) -> Box<Diagnostic> {
    let base = if base.as_os_str().is_empty() {
        Path::new(".")
    } else {
        base
    };
    let error = std::io::Error::from_raw_os_error(2);
    Box::new(
        crate::package_diagnostic_error(format!(
            "cannot read manifest at '{}' resolved against '{}': {error}",
            path.display(),
            base.display()
        ))
        .with_phase(radix_module::diagnostics::DiagnosticPhase::Io)
        .with_file(path.display().to_string())
        .with_arg("issue", "package_path_missing")
        .with_arg("path", path.display().to_string())
        .with_arg("base", base.display().to_string())
        .with_arg("artifact", "manifest"),
    )
}

/// Decide whether an input has package-shaped routing before full discovery.
///
/// Returns true for any path named `faber.toml` (even missing), existing
/// directories, and existing files with an ancestor manifest. A directory probe
/// does not search ancestors: a directory without its own manifest still takes
/// legacy directory routing. File lookup takes the nearest existing manifest,
/// without testing its readability. This performs filesystem probes, not
/// manifest parsing or source validation. False does not mean invalid source:
/// a standalone file is still accepted by `discover_package`.
#[must_use]
pub fn is_manifest_backed_or_directory_package_input(input: &Path) -> bool {
    let input = normalize_path(input);
    if input.file_name().and_then(|name| name.to_str()) == Some(MANIFEST_FILE) {
        return true;
    }
    if input.is_dir() {
        return true;
    }
    input.is_file() && nearest_manifest_for_file(&input).is_some()
}

/// Locate the `faber.toml` governing `input` (explicit manifest file, directory containing
/// `faber.toml`, or nearest ancestor manifest for a source file), if one exists on disk.
#[must_use]
pub fn find_package_manifest_for_input(input: &Path) -> Option<PathBuf> {
    let input = normalize_path(input);
    if input.file_name().and_then(|name| name.to_str()) == Some(MANIFEST_FILE) {
        return input.is_file().then_some(input);
    }
    if input.is_dir() {
        let candidate = input.join(MANIFEST_FILE);
        return candidate.is_file().then_some(candidate);
    }
    if input.is_file() {
        return nearest_manifest_for_file(&input);
    }
    None
}

/// Discover source roots and entry selection from a package or legacy source input.
///
/// Delegates to `discover_package_with_base` with the input's nonempty parent
/// (or `.`) as diagnostic context. Inputs should already be absolute; discovery
/// normalizes but does not absolutize them. No source text is read here.
///
/// # Errors
/// Returns the first diagnostic for a missing input, unreadable/invalid manifest,
/// unsupported compiler metadata, or invalid source, entry, or template paths.
/// Success does not establish that the entry exists or that product policy passes.
pub fn discover_package(input: &Path) -> PackageDiscoveryResult {
    let base = input
        .parent()
        .filter(|base| !base.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    discover_package_with_base(input, base)
}

/// Discover a package while retaining the base used to resolve the CLI path.
///
/// `input` must already have been resolved by the caller; `base` only supplies
/// missing-input diagnostic context. A manifest or manifest-backed directory uses
/// its declared entry; a source-file input uses the nearest ancestor manifest's
/// metadata but overrides its entry with that file. This does not bypass validation
/// of the manifest's declared build configuration.
///
/// Without a manifest, a directory uses `<directory>/main.fab`; a file uses
/// itself and its parent as both roots. These fallback specs have no templates.
/// Entry existence and membership under the source root are not checked here for
/// explicit files. No source extension is required; any existing non-directory
/// input other than `faber.toml` takes file routing. A missing entry in a directory
/// fallback is left for source loading. No source text is parsed, and no
/// directories are created.
///
/// # Errors
/// Returns the first missing-input, manifest read/parse/validation, containment,
/// or template-path diagnostic. Template paths must be nonempty and relative,
/// but may escape the root; source and declared entry paths may not.
pub fn discover_package_with_base(input: &Path, base: &Path) -> PackageDiscoveryResult {
    let input = normalize_path(input);
    if !input.exists() {
        return Err(missing_package_path_diagnostic(&input, base));
    }

    if input.file_name().and_then(|name| name.to_str()) == Some(MANIFEST_FILE) {
        return parse_manifest(&input);
    }

    if input.is_dir() {
        let root = normalize_path(&input);
        let manifest = root.join(MANIFEST_FILE);
        if manifest.exists() {
            return parse_manifest(&manifest);
        }

        return Ok(PackageSpec {
            package_root: root.clone(),
            entry: root.join("main.fab"),
            source_root: root,
            templates: std::collections::BTreeMap::new(),
            manifest_backed: false,
            explicit_file_input: false,
            entry_import_dir: None,
        });
    }

    let entry = normalize_path(&input);
    if let Some(manifest) = nearest_manifest_for_file(&entry) {
        return parse_manifest_with_entry(&manifest, entry);
    }
    Ok(standalone_spec_for_file(&entry))
}

/// Construct a manifest-less single-file [`PackageSpec`] without probing for `faber.toml`.
///
/// Used by `--no-package` routes so nearby or ancestor manifests never alter source loading,
/// templates, locale policy, or test-section synthesis.
#[must_use]
pub fn standalone_spec_for_file(input: &Path) -> PackageSpec {
    let entry = normalize_path(input);
    let root = entry
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    PackageSpec {
        package_root: root.clone(),
        source_root: root,
        entry,
        templates: std::collections::BTreeMap::new(),
        manifest_backed: false,
        explicit_file_input: true,
        entry_import_dir: None,
    }
}

/// Use a manifest's declared entry, or its source root for an entryless library.
/// Entry resolution precedes templates so path failures have stable precedence.
fn parse_manifest(path: &Path) -> PackageDiscoveryResult {
    let (package_root, manifest, source_root) = read_validated_manifest(path)?;
    let entry = manifest
        .paths
        .entry
        .as_deref()
        .map(|entry| manifest_entry_path(&package_root, &manifest.paths.source, entry, path))
        .transpose()?
        .unwrap_or_else(|| source_root.clone());
    let templates = resolve_path_templates(&package_root, &manifest.paths.templates, path)?;
    Ok(PackageSpec {
        package_root,
        source_root,
        entry,
        templates,
        manifest_backed: true,
        explicit_file_input: false,
        entry_import_dir: None,
    })
}

/// Validate manifest metadata but retain the caller's explicit file selection.
/// The override skips manifest-entry path resolution, not build-policy checks.
fn parse_manifest_with_entry(path: &Path, entry: PathBuf) -> PackageDiscoveryResult {
    let (package_root, manifest, source_root) = read_validated_manifest(path)?;
    let templates = resolve_path_templates(&package_root, &manifest.paths.templates, path)?;
    Ok(PackageSpec {
        package_root,
        source_root,
        entry,
        templates,
        manifest_backed: true,
        explicit_file_input: false,
        entry_import_dir: None,
    })
}

/// Read and validate a manifest and resolve its source root.
///
/// Entry and template resolution stay with each caller to preserve diagnostic
/// ordering: `parse_manifest` resolves the entry before templates, while
/// `parse_manifest_with_entry` skips entry resolution entirely.
fn read_validated_manifest(
    path: &Path,
) -> Result<(PathBuf, FaberManifest, PathBuf), Box<Diagnostic>> {
    let manifest = read_manifest(path)?;
    let package_root = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    validate_compiler_manifest(&manifest, path)?;
    let source_root = resolve_source_root(&package_root, &manifest.paths.source, path)?;
    Ok((package_root, manifest, source_root))
}

/// Compiler-view manifest validation for discovery.
///
/// Check identity/provider spelling, the supported source-root set, entry/build
/// posture, and target tables before resolving member paths. Versions and
/// editions are checked for nonemptiness, not interpreted as version ranges or
/// supported-edition sets. Returns the first failure without reading source
/// files. Product-only device, formatting, dispatch, and locale policy belongs
/// to the caller's manifest validator.
fn validate_compiler_manifest(
    manifest: &FaberManifest,
    path: &Path,
) -> Result<(), Box<Diagnostic>> {
    if manifest.package.name.trim().is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml package.name must not be empty")
                .with_file(path.display().to_string()),
        ));
    }
    if !is_valid_provider_segment(&manifest.package.name) {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml package.name must contain only ASCII letters, numbers, underscore, or hyphen",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "invalid_package_name"),
        ));
    }

    if manifest.package.version.trim().is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml package.version must not be empty")
                .with_file(path.display().to_string()),
        ));
    }

    crate::manifest::manifest_edition(&manifest.package.edition, path)?;

    if manifest.paths.source.trim().is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml paths.source must not be empty")
                .with_file(path.display().to_string()),
        ));
    }

    // Later manifest lookup probes the source root and its parent. Restricting
    // roots to `src` and `.` keeps those probes complete instead of admitting a
    // layout whose validated manifest later appears to be missing.
    match manifest.paths.source.trim() {
        "src" | "." => {}
        unsupported => {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml paths.source '{unsupported}' is not supported: only \"src\" (the default) and \".\" (the package root) are allowed until a usage contract for custom source roots is decided"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_member_unsupported_source_root")
                .with_arg("source", unsupported.to_owned()),
            ));
        }
    }

    if let Some(entry) = manifest.paths.entry.as_deref()
        && entry.trim().is_empty()
    {
        return Err(Box::new(
            crate::package_diagnostic_error("faber.toml paths.entry must not be empty")
                .with_file(path.display().to_string()),
        ));
    }

    if let Some(library) = &manifest.library
        && !is_valid_provider_segment(&library.provider)
    {
        return Err(Box::new(
                crate::package_diagnostic_error(
                    "faber.toml library.provider must contain only ASCII letters, numbers, underscore, or hyphen",
                )
                .with_file(path.display().to_string())
                .with_arg("issue", "invalid_library_provider"),
            ));
    }

    match manifest.build.kind.as_str() {
        "bin" => validate_binary_build(manifest, path)?,
        "lib" => validate_library_build(manifest, path)?,
        kind => {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "faber.toml build.kind '{kind}' is not supported"
                ))
                .with_file(path.display().to_string())
                .with_arg("issue", "package_build_kind_unsupported")
                .with_arg("kind", kind.to_owned()),
            ));
        }
    }

    validate_target_tables(&manifest.target, path)?;
    validate_diagnostics_table(&manifest.diagnostics, path)?;
    validate_routes_table(&manifest.routes, path)?;
    crate::manifest::validate_dependencies_table(&manifest.dependencies, path)?;

    Ok(())
}

/// Binaries require an explicit entry and one optional target, never a target list.
/// Target spelling is checked here; backend feature availability is a later gate.
fn validate_binary_build(manifest: &FaberManifest, path: &Path) -> Result<(), Box<Diagnostic>> {
    if manifest.paths.entry.is_none() {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml paths.entry is required when build.kind = \"bin\"",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "missing_binary_entry"),
        ));
    }
    let edition = manifest_edition(&manifest.package.edition, path)?;
    manifest_build_target_for_edition(manifest.build.target.as_deref(), edition, path)?;
    if !manifest.build.targets.is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml build.targets is only valid when build.kind = \"lib\"",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "binary_targets_unsupported"),
        ));
    }
    Ok(())
}

/// Libraries require provider metadata and a nonempty list of recognized targets.
/// This validates declaration shape, not that every listed target can build the
/// graph. An optional entry and a singular `build.target` are not rejected here;
/// only library targets in `build.targets` are checked by this helper.
fn validate_library_build(manifest: &FaberManifest, path: &Path) -> Result<(), Box<Diagnostic>> {
    if manifest.library.is_none() {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml [library] is required when build.kind = \"lib\"",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "missing_library_table"),
        ));
    }
    if manifest.build.targets.is_empty() {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "faber.toml build.targets must not be empty when build.kind = \"lib\"",
            )
            .with_file(path.display().to_string())
            .with_arg("issue", "missing_library_targets"),
        ));
    }
    let edition = manifest_edition(&manifest.package.edition, path)?;
    for target in &manifest.build.targets {
        if target.trim().is_empty() {
            return Err(Box::new(
                crate::package_diagnostic_error(
                    "faber.toml build.targets entries must not be empty",
                )
                .with_file(path.display().to_string())
                .with_arg("issue", "empty_library_target"),
            ));
        }
        manifest_build_target_for_edition(Some(target), edition, path)?;
    }
    Ok(())
}

/// Provider/package names are single nonempty ASCII segments, not import paths.
/// Hyphens and underscores are accepted alongside letters and digits.
fn is_valid_provider_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-'))
}

/// Resolve named import mounts without the source-member containment restriction.
/// Values must be nonempty relative paths; targets need not exist at discovery time.
/// Names and raw nonempty path strings are retained without trimming. No symlink
/// containment proof is attempted for these deliberately external-capable mounts.
fn resolve_path_templates(
    package_root: &Path,
    templates: &std::collections::BTreeMap<String, String>,
    manifest_path: &Path,
) -> Result<std::collections::BTreeMap<String, PathBuf>, Box<Diagnostic>> {
    // Templates can mount shared source trees outside the package root, unlike
    // a declared entry or source root. Applying member containment here would
    // reject those cross-package mounts.
    let mut resolved = std::collections::BTreeMap::new();
    for (name, relative) in templates {
        if relative.trim().is_empty() {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "paths.templates.{name} must not be empty"
                ))
                .with_file(manifest_path.display().to_string())
                .with_arg("issue", "template_path_empty"),
            ));
        }
        if Path::new(relative).is_absolute() {
            return Err(Box::new(
                crate::package_diagnostic_error(format!(
                    "paths.templates.{name} must be a relative path, got `{relative}`"
                ))
                .with_file(manifest_path.display().to_string())
                .with_arg("issue", "template_path_absolute"),
            ));
        }
        let path = normalize_path(&package_root.join(relative));
        resolved.insert(name.clone(), path);
    }
    Ok(resolved)
}

/// Resolve `[paths].source` to a source root inside the package.
///
/// Normal discovery first restricts the manifest value to `"src"` (default) or
/// `"."` in `validate_compiler_manifest`. This public helper does not enforce that
/// set: direct callers can resolve any path accepted by `resolve_package_member`.
/// Except for the trimmed `"."` case, the path string is passed through untrimmed.
/// `manifest_path` locates member-shape diagnostics; I/O diagnostics can instead
/// name the root or failing ancestor.
///
/// `"."` returns `package_root` unchanged without probing or canonicalizing it.
/// A bare current-directory member would otherwise normalize to an empty path
/// and be rejected as naming nothing. Other values use the canonical containment
/// check but return paths spelled under the supplied root. The source root need
/// not exist, and no directory is created.
///
/// # Errors
///
/// For non-`.` values, returns member-path diagnostics for empty, absolute, or
/// escaping paths, failed root/ancestor canonicalization, or symlink escape.
/// The `"."` shortcut itself cannot return a diagnostic.
pub fn resolve_source_root(
    package_root: &Path,
    source: &str,
    manifest_path: &Path,
) -> Result<PathBuf, Box<Diagnostic>> {
    if source.trim() == "." {
        return Ok(package_root.to_path_buf());
    }
    resolve_package_member(package_root, source, manifest_path).map_err(Box::new)
}

/// Resolve entry relative to the declared source root, not the package root alone.
/// Absolute entries deliberately reach member validation so they receive its
/// absolute-path diagnostic instead of bypassing containment via `Path::join`.
/// Containment applies to the joined package-relative path: `src/../other.fab`
/// may leave the source root while still remaining a valid package member.
fn manifest_entry_path(
    package_root: &Path,
    source: &str,
    entry: &str,
    manifest_path: &Path,
) -> Result<PathBuf, Box<Diagnostic>> {
    if Path::new(entry).is_absolute() {
        return resolve_package_member(package_root, entry, manifest_path).map_err(Box::new);
    }
    let relative = Path::new(source).join(entry);
    let relative = relative.to_string_lossy();
    resolve_package_member(package_root, &relative, manifest_path).map_err(Box::new)
}

/// Discover a `BuildLayout` for the given input (directory, manifest file, or entry file).
///
/// Uses the same manifest/directory/ancestor lookup shapes as `discover_package`,
/// but reads only enough metadata for naming: it does not run compiler manifest
/// validation, resolve the entry, or check source containment. Manifest-backed
/// inputs use `package.name`; manifestless inputs use their root directory's
/// UTF-8 name or `"package"`. `BuildLayout::from_package_root` sanitizes that name.
/// No files or build directories are created, and relative inputs stay relative.
///
/// # Errors
/// Returns an I/O diagnostic for a missing input, or manifest read/parse errors.
/// Success describes prospective paths and does not certify a buildable package.
pub fn discover_build_layout(input: &Path) -> Result<BuildLayout, Box<Diagnostic>> {
    let display_path = input.to_path_buf();
    let input = normalize_path(input);
    if !input.exists() {
        return Err(Box::new(Diagnostic::io_error(
            &display_path,
            &std::io::Error::from_raw_os_error(2),
        )));
    }

    if input.file_name().and_then(|name| name.to_str()) == Some(MANIFEST_FILE) {
        let manifest = read_manifest(&input)?;
        let root = normalize_path(input.parent().unwrap_or_else(|| Path::new(".")));
        let name = manifest.package.name.clone();
        return Ok(BuildLayout::from_package_root(root, &name));
    }

    if input.is_dir() {
        let root = normalize_path(&input);
        let manifest = root.join(MANIFEST_FILE);
        if manifest.exists() {
            let m = read_manifest(&manifest)?;
            return Ok(BuildLayout::from_package_root(root, &m.package.name));
        }
        let name = root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("package")
            .to_owned();
        return Ok(BuildLayout::from_package_root(root, &name));
    }

    let entry = normalize_path(&input);
    if let Some(manifest) = nearest_manifest_for_file(&entry) {
        let m = read_manifest(&manifest)?;
        let root = manifest.parent().unwrap_or_else(|| Path::new("."));
        return Ok(BuildLayout::from_package_root(root, &m.package.name));
    }
    let root = entry
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let name = root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("package")
        .to_owned();
    Ok(BuildLayout::from_package_root(root, &name))
}

/// Find the nearest existing ancestor `faber.toml`, including the file's parent.
/// Existence, not readability or file type, selects it; parsing diagnoses failures
/// rather than silently continuing to a more distant manifest.
fn nearest_manifest_for_file(entry: &Path) -> Option<PathBuf> {
    let mut current = entry.parent();
    while let Some(dir) = current {
        let manifest = dir.join(MANIFEST_FILE);
        if manifest.exists() {
            return Some(manifest);
        }
        current = dir.parent();
    }
    None
}

#[cfg(test)]
#[path = "discovery_test.rs"]
mod tests;
