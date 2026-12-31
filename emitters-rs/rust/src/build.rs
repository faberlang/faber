//! External Rust artifact builder (`faber-emit-rust build`).
//!
//! Compiles single-file `+++ sexp hir` documents and multi-module `EmitterPackage`
//! v1 transport directories into native executables or `.rlib` libraries:
//! - Runtime-free crates compile directly with `rustc --edition 2021` (zero Cargo overhead).
//! - Crates referencing `faber::` or `tokio::` pre-build `faber`/`tokio` once
//!   into a content-hashed dependency cache and compile directly with parallel
//!   `rustc --edition 2021 --extern ...` invocations.
//! - Missing runtimes, unavailable toolchains, and compiler errors fail closed
//!   with structured [`BuildError`] diagnostics (never silent fallbacks).

use crate::document::{EmitError, decode_hir_document};
use crate::embedded_norma;
use crate::embedded_runtime::runtime_crate_dir;
use crate::loaded_adapter::{EmitOptions, emit_loaded_unit};
use crate::needs::collect_rust_needs;
use crate::package::{
    emit_emitter_package, emit_emitter_package_external_norma, load_rust_package_dir,
};
use radix_hir::{HirItemKind, HirModule};
use radix_hir_fhir::loaded::{LoadedProviderEntry, LoadedUnit};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};

/// Artifact kind produced by `faber-emit-rust build`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildKind {
    /// Native executable binary (`src/main.rs`, `--crate-type bin`).
    Binary,
    /// Rust library archive (`src/lib.rs`, `--crate-type rlib`).
    Library,
}

/// Options controlling Rust artifact compilation.
#[derive(Debug, Clone, Default)]
pub struct BuildOptions {
    /// Underlying HIR-to-Rust emission options.
    pub emit: EmitOptions,
    /// The compiler resolved the bundled Norma sources for this package.
    pub builtin_norma: bool,
    /// Optional Cargo/rustc crate name override.
    pub crate_name: Option<String>,
    /// Optional explicit `faber` Rust runtime crate path override.
    pub runtime_path: Option<PathBuf>,
    /// Optional Cargo target directory override (defaults to persistent cache).
    pub cargo_target_dir: Option<PathBuf>,
}

/// Built native artifact bytes plus metadata.
#[derive(Debug, Clone)]
pub struct BuiltArtifact {
    /// Whether the artifact is a binary executable or `.rlib` library.
    pub kind: BuildKind,
    /// Raw compiled artifact bytes ready to write to `-o` or stdout.
    pub bytes: Vec<u8>,
    /// Generated Rust source that was compiled.
    pub code: String,
}

/// Failure modes for `faber-emit-rust build`.
#[derive(Debug)]
pub enum BuildError {
    /// Underlying HIR document decoding, package validation, or Rust codegen failure.
    Emit(EmitError),
    /// Required `faber` Rust runtime crate could not be located.
    RuntimeNotFound(String),
    /// Required Rust toolchain executable (`rustc` or `cargo`) could not be launched.
    ToolchainUnavailable(String),
    /// `rustc` or `cargo` failed to compile the generated Rust crate.
    CompileFailed(String),
    /// Staging or artifact filesystem I/O failure.
    Io(String),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Emit(err) => err.fmt(f),
            Self::RuntimeNotFound(msg)
            | Self::ToolchainUnavailable(msg)
            | Self::CompileFailed(msg)
            | Self::Io(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for BuildError {}

impl From<EmitError> for BuildError {
    fn from(err: EmitError) -> Self {
        Self::Emit(err)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BuildPlan {
    crate_name: String,
    version: String,
    kind: BuildKind,
    needs_faber: bool,
    needs_norma: bool,
    needs_leaf: bool,
    needs_regex: bool,
    needs_tokio: bool,
}

/// Decode a single-file `+++ sexp hir` document, emit Rust, and compile to an artifact.
///
/// # Errors
///
/// Returns `BuildError` on HIR decoding/codegen errors, missing runtime, toolchain
/// launch failure, compilation failure, or staging I/O failure.
pub fn build_rust_document(input: &str) -> Result<BuiltArtifact, BuildError> {
    build_rust_document_with_options(input, &BuildOptions::default())
}

/// [`build_rust_document`] with explicit build options.
///
/// # Errors
///
/// Returns `BuildError` on HIR decoding/codegen errors, missing runtime, toolchain
/// launch failure, compilation failure, or staging I/O failure.
pub fn build_rust_document_with_options(
    input: &str,
    options: &BuildOptions,
) -> Result<BuiltArtifact, BuildError> {
    let unit = decode_hir_document(input).map_err(EmitError::from)?;
    build_rust_loaded_unit_with_options(&unit, options)
}

/// Compile an already-decoded [`LoadedUnit`] into a Rust binary or `.rlib`.
///
/// # Errors
///
/// Returns `BuildError` on codegen, runtime, toolchain, compilation, or I/O failure.
pub fn build_rust_loaded_unit_with_options(
    unit: &LoadedUnit,
    options: &BuildOptions,
) -> Result<BuiltArtifact, BuildError> {
    let kind = if unit.artifact.hir.entry.is_some() {
        BuildKind::Binary
    } else {
        BuildKind::Library
    };
    let (hir_regex, hir_tokio, hir_leaf) = collect_unit_build_needs(unit);
    let emitted = emit_loaded_unit(unit, &options.emit).map_err(EmitError::from)?;
    let plan = finalize_plan(
        options.crate_name.as_deref().unwrap_or("faber_program"),
        "0.1.0",
        kind,
        hir_regex,
        hir_tokio,
        hir_leaf,
        &emitted.code,
    );
    let bytes = compile_rust_source(&emitted.code, &plan, options)?;
    Ok(BuiltArtifact {
        kind,
        bytes,
        code: emitted.code,
    })
}

/// Load a version 1 `EmitterPackage` transport directory, assemble Rust, and compile.
///
/// Entryless library packages (`entry: null` or `[build] kind = "lib"`) compile
/// to an `.rlib` library archive; binary packages compile to a native executable.
///
/// # Errors
///
/// Returns `BuildError` on package validation/decoding/codegen errors, missing runtime,
/// toolchain launch failure, compilation failure, or staging I/O failure.
pub fn build_rust_package_dir(dir: &Path) -> Result<BuiltArtifact, BuildError> {
    build_rust_package_dir_with_options(dir, &BuildOptions::default())
}

/// [`build_rust_package_dir`] with explicit build options.
///
/// # Errors
///
/// Returns `BuildError` on package validation/decoding/codegen errors, missing runtime,
/// toolchain launch failure, compilation failure, or staging I/O failure.
pub fn build_rust_package_dir_with_options(
    dir: &Path,
    options: &BuildOptions,
) -> Result<BuiltArtifact, BuildError> {
    let (package, units) = load_rust_package_dir(dir).map_err(EmitError::from)?;
    build_rust_emitter_package_with_options(&package, units, options)
}

/// Assemble and compile an already-decoded `EmitterPackage` and its [`LoadedUnit`]s.
///
/// # Errors
///
/// Returns `BuildError` on codegen, runtime, toolchain, compilation, or I/O failure.
pub fn build_rust_emitter_package_with_options(
    package: &radix_hir_fhir::emitter_package::EmitterPackage,
    units: Vec<LoadedUnit>,
    options: &BuildOptions,
) -> Result<BuiltArtifact, BuildError> {
    let manifest_meta = parse_manifest_build_meta(package.manifest.as_deref());
    let kind = if package.entry.is_none() || manifest_meta.build_kind.as_deref() == Some("lib") {
        BuildKind::Library
    } else {
        BuildKind::Binary
    };

    let mut hir_regex = false;
    let mut hir_tokio = false;
    let mut hir_leaf = false;
    for unit in &units {
        let (r, t, l) = collect_unit_build_needs(unit);
        hir_regex |= r;
        hir_tokio |= t;
        hir_leaf |= l;
    }

    let emitted = if options.builtin_norma && embedded_norma::available() {
        emit_emitter_package_external_norma(package, units, &options.emit)?
    } else {
        emit_emitter_package(package, units, &options.emit)?
    };
    let raw_name = options
        .crate_name
        .as_deref()
        .or(manifest_meta.package_name.as_deref())
        .unwrap_or("faber_package");
    let version = manifest_meta.package_version.as_deref().unwrap_or("0.1.0");
    let plan = finalize_plan(
        raw_name,
        version,
        kind,
        hir_regex,
        hir_tokio,
        hir_leaf,
        &emitted.code,
    );
    let bytes = compile_rust_source(&emitted.code, &plan, options)?;
    Ok(BuiltArtifact {
        kind,
        bytes,
        code: emitted.code,
    })
}

fn collect_unit_build_needs(unit: &LoadedUnit) -> (bool, bool, bool) {
    let rust_needs = collect_rust_needs(&unit.artifact.hir, &unit.types, BTreeSet::new(), None);
    let mut needs_regex = rust_needs.needs_regex;
    let mut needs_tokio = hir_module_needs_tokio(&unit.artifact.hir);
    let mut needs_leaf = hir_needs_leaf(&unit.artifact.hir, &unit.interner);
    collect_provider_build_needs(
        &unit.provider_units,
        &mut needs_regex,
        &mut needs_tokio,
        &mut needs_leaf,
    );
    (needs_regex, needs_tokio, needs_leaf)
}

fn collect_provider_build_needs(
    providers: &BTreeMap<String, LoadedProviderEntry>,
    needs_regex: &mut bool,
    needs_tokio: &mut bool,
    needs_leaf: &mut bool,
) {
    for entry in providers.values() {
        let LoadedProviderEntry::Unit(provider) = entry else {
            continue;
        };
        let rust_needs = collect_rust_needs(
            &provider.artifact.hir,
            &provider.types,
            BTreeSet::new(),
            None,
        );
        *needs_regex |= rust_needs.needs_regex;
        *needs_tokio |= hir_module_needs_tokio(&provider.artifact.hir);
        *needs_leaf |= hir_needs_leaf(&provider.artifact.hir, &provider.interner);
        collect_provider_build_needs(&provider.nested, needs_regex, needs_tokio, needs_leaf);
    }
}

// Route families deliberately over-approximate the runtime registry: unknown operations
// in a native namespace still enable leaf. Keep the extra runtime families here because
// radix_target::Leaf is an admission table, not the dispatch registry.
fn hir_needs_leaf(hir: &HirModule, interner: &radix_lexer::Interner) -> bool {
    let mut routes = Vec::new();
    radix_codegen_shared::leaf_gate::collect_ad_routes(hir, interner, &mut routes);
    routes.iter().any(|route| {
        radix_target::Leaf::from_route(route).is_some()
            || [
                "faber:",
                "db:",
                "seratura:",
                "file_reader:",
                "package_fs:",
                "processus:",
            ]
            .iter()
            .any(|prefix| route.starts_with(prefix))
    })
}

fn hir_module_needs_tokio(hir: &HirModule) -> bool {
    hir.entry_is_async
        || hir
            .items
            .iter()
            .any(|item| matches!(&item.kind, HirItemKind::Function(function) if function.is_async))
}

fn source_references_crate(source: &str, crate_ident: &str) -> bool {
    let path_needle = format!("{crate_ident}::");
    let use_needle = format!("use {crate_ident};");
    let extern_needle = format!("extern crate {crate_ident};");
    source.lines().any(|line| {
        let trimmed = line.trim_start();
        !trimmed.starts_with("//")
            && (trimmed.contains(&path_needle)
                || trimmed.contains(&use_needle)
                || trimmed.contains(&extern_needle))
    })
}

fn finalize_plan(
    raw_name: &str,
    version: &str,
    kind: BuildKind,
    hir_regex: bool,
    hir_tokio: bool,
    hir_leaf: bool,
    code: &str,
) -> BuildPlan {
    let code_faber = source_references_crate(code, "faber");
    let needs_norma = source_references_crate(code, "faber_gen_norma");
    let code_tokio = source_references_crate(code, "tokio");
    let needs_tokio = hir_tokio || code_tokio;
    // Generated Norma uses `faber::Regex` / `faber::regex`, which are gated by
    // the runtime `regex` feature, even when the user program itself uses no regex.
    let needs_regex = needs_norma || hir_regex || code.contains("faber::regex");
    let needs_leaf = needs_norma || code.contains("faber::leaf") || hir_leaf;
    // Norma and the generated program must link the same runtime instance.
    let needs_faber = code_faber || needs_regex || needs_tokio || needs_norma;
    let mut crate_name = sanitize_crate_name(raw_name, needs_faber);
    if needs_norma && crate_name == "faber_gen_norma" {
        crate_name = "faber_artifact".to_owned();
    }
    let version = if version.trim().is_empty() {
        "0.1.0".to_owned()
    } else {
        version.trim().to_owned()
    };
    BuildPlan {
        crate_name,
        version,
        kind,
        needs_faber,
        needs_norma,
        needs_leaf,
        needs_regex,
        needs_tokio,
    }
}

fn sanitize_crate_name(raw: &str, avoid_faber_collision: bool) -> String {
    let mut name = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            name.push(ch.to_ascii_lowercase());
        } else {
            name.push('_');
        }
    }
    let trimmed = name.trim_matches('_');
    let cleaned = if trimmed.is_empty() {
        "faber_artifact".to_owned()
    } else if trimmed.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        format!("faber_{trimmed}")
    } else {
        trimmed.to_owned()
    };
    if avoid_faber_collision && cleaned == "faber" {
        return "faber_artifact".to_owned();
    }
    cleaned
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ManifestBuildMeta {
    package_name: Option<String>,
    package_version: Option<String>,
    build_kind: Option<String>,
}

fn parse_manifest_build_meta(manifest: Option<&str>) -> ManifestBuildMeta {
    let Some(text) = manifest else {
        return ManifestBuildMeta::default();
    };
    let mut meta = ManifestBuildMeta::default();
    let mut section = "";
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line;
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim().trim_matches('"');
        match (section, key) {
            ("[package]", "name") if !value.is_empty() => {
                meta.package_name = Some(value.to_owned());
            }
            ("[package]", "version") if !value.is_empty() => {
                meta.package_version = Some(value.to_owned());
            }
            ("[build]", "kind") if !value.is_empty() => {
                meta.build_kind = Some(value.to_owned());
            }
            _ => {}
        }
    }
    meta
}

fn compile_rust_source(
    code: &str,
    plan: &BuildPlan,
    options: &BuildOptions,
) -> Result<Vec<u8>, BuildError> {
    if !plan.needs_faber && !plan.needs_tokio {
        compile_standalone_rustc(code, plan)
    } else {
        compile_with_cargo(code, plan, options)
    }
}

fn compile_standalone_rustc(code: &str, plan: &BuildPlan) -> Result<Vec<u8>, BuildError> {
    let staging = tempfile::tempdir()
        .map_err(|err| BuildError::Io(format!("failed to create staging directory: {err}")))?;
    let root_file = match plan.kind {
        BuildKind::Binary => "main.rs",
        BuildKind::Library => "lib.rs",
    };
    let source_path = staging.path().join(root_file);
    fs::write(&source_path, code).map_err(|err| {
        BuildError::Io(format!(
            "failed to write staged Rust source `{}`: {err}",
            source_path.display()
        ))
    })?;

    let artifact_name = match plan.kind {
        BuildKind::Binary => binary_filename(&plan.crate_name),
        BuildKind::Library => format!("lib{}.rlib", plan.crate_name),
    };
    let artifact_path = staging.path().join(&artifact_name);

    let crate_type = match plan.kind {
        BuildKind::Binary => "bin",
        BuildKind::Library => "rlib",
    };

    let output = Command::new("rustc")
        .args([
            "--edition",
            "2021",
            "--crate-type",
            crate_type,
            "--crate-name",
            &plan.crate_name,
            "-o",
        ])
        .arg(&artifact_path)
        .arg(&source_path)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|err| {
            BuildError::ToolchainUnavailable(format!("failed to invoke `rustc`: {err}"))
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(BuildError::CompileFailed(format!(
            "`rustc` failed ({}): {}",
            output.status,
            compact_compiler_output(&stderr)
        )));
    }

    fs::read(&artifact_path).map_err(|err| {
        BuildError::Io(format!(
            "failed to read compiled artifact `{}`: {err}",
            artifact_path.display()
        ))
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedRustDeps {
    deps_dir: PathBuf,
    faber_rlib: Option<PathBuf>,
    #[serde(default)]
    norma_rlib: Option<PathBuf>,
    tokio_rlib: Option<PathBuf>,
    linked_libs: Vec<String>,
    linked_paths: Vec<String>,
}

impl CachedRustDeps {
    fn is_valid(&self, plan: &BuildPlan) -> bool {
        if !self.deps_dir.is_dir() {
            return false;
        }
        if plan.needs_faber && !self.faber_rlib.as_ref().is_some_and(|p| p.is_file()) {
            return false;
        }
        if plan.needs_norma && !self.norma_rlib.as_ref().is_some_and(|p| p.is_file()) {
            return false;
        }
        if plan.needs_tokio && !self.tokio_rlib.as_ref().is_some_and(|p| p.is_file()) {
            return false;
        }
        true
    }
}

fn rustc_version_signature() -> Result<&'static str, BuildError> {
    static VERSION: OnceLock<String> = OnceLock::new();
    if let Some(version) = VERSION.get() {
        return Ok(version.as_str());
    }
    let output = Command::new("rustc")
        .arg("-vV")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|err| {
            BuildError::ToolchainUnavailable(format!("failed to invoke `rustc -vV`: {err}"))
        })?;
    if !output.status.success() {
        return Err(BuildError::ToolchainUnavailable(format!(
            "`rustc -vV` failed ({})",
            output.status
        )));
    }
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    let _ = VERSION.set(text);
    Ok(VERSION.get().map_or("", String::as_str))
}

fn hash_tree_into(hasher: &mut handroll::sha256::Sha256, root: &Path) -> Result<(), BuildError> {
    let mut files = Vec::new();
    collect_hashable_files(root, root, &mut files)?;
    files.sort();
    for (rel, full) in files {
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        let bytes = fs::read(&full).map_err(|err| {
            BuildError::Io(format!(
                "failed to hash runtime file `{}`: {err}",
                full.display()
            ))
        })?;
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
        hasher.update(b"\0");
    }
    Ok(())
}

fn collect_hashable_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), BuildError> {
    let entries = fs::read_dir(dir).map_err(|err| {
        BuildError::Io(format!(
            "failed to read runtime directory `{}`: {err}",
            dir.display()
        ))
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| {
            BuildError::Io(format!(
                "failed to read directory entry in `{}`: {err}",
                dir.display()
            ))
        })?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "target" || name_str.starts_with('.') {
            continue;
        }
        let file_type = entry.file_type().map_err(|err| {
            BuildError::Io(format!("failed to inspect `{}`: {err}", path.display()))
        })?;
        if file_type.is_dir() {
            collect_hashable_files(root, &path, out)?;
        } else if file_type.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
    Ok(())
}

fn compute_deps_cache_key(
    runtime_path: Option<&Path>,
    norma_path: Option<&Path>,
    needs_leaf: bool,
    needs_regex: bool,
    needs_tokio: bool,
) -> Result<String, BuildError> {
    compute_deps_cache_key_with_version(
        runtime_path,
        norma_path,
        rustc_version_signature()?,
        needs_leaf,
        needs_regex,
        needs_tokio,
    )
}

fn compute_deps_cache_key_with_version(
    runtime_path: Option<&Path>,
    norma_path: Option<&Path>,
    version: &str,
    needs_leaf: bool,
    needs_regex: bool,
    needs_tokio: bool,
) -> Result<String, BuildError> {
    let mut hasher = handroll::sha256::Sha256::new();
    hasher.update(b"faber-emit-rust-deps-v3\0");
    hasher.update(version.as_bytes());
    hasher.update(b"\0");
    hasher.update([
        u8::from(needs_leaf),
        u8::from(needs_regex),
        u8::from(needs_tokio),
    ]);
    if let Some(rt) = runtime_path {
        hasher.update(rt.to_string_lossy().as_bytes());
        hasher.update(b"\0");
        hash_tree_into(&mut hasher, rt)?;
        // Also hash sibling `faber-leaf` crate and its leaf subcrates if present in extracted/workspace layout.
        if let Ok(manifest) = fs::read_to_string(rt.join("Cargo.toml")) {
            for line in manifest.lines() {
                if let Some(rest) = line.split("path = \"").nth(1)
                    && let Some(rel) = rest.split('"').next()
                {
                    let dep_dir = rt.join(rel);
                    if dep_dir.is_dir() {
                        hash_tree_into(&mut hasher, &dep_dir)?;
                        if dep_dir.file_name().is_some_and(|name| name == "faber-leaf")
                            && let Some(crates_dir) = dep_dir.parent()
                        {
                            for sibling in [
                                "faber-leaf-core",
                                "faber-leaf-db",
                                "faber-leaf-net",
                                "faber-leaf-routes",
                                "faber-channel-wire",
                            ] {
                                let sibling_dir = crates_dir.join(sibling);
                                if sibling_dir.is_dir() {
                                    hash_tree_into(&mut hasher, &sibling_dir)?;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(norma) = norma_path {
        hasher.update(b"norma\0");
        hash_tree_into(&mut hasher, norma)?;
    }
    let hex = hasher.finalize_hex();
    Ok(hex[..24].to_owned())
}

fn read_cached_deps_file(ready_path: &Path, plan: &BuildPlan) -> Option<CachedRustDeps> {
    let bytes = fs::read(ready_path).ok()?;
    let deps: CachedRustDeps = serde_json::from_slice(&bytes).ok()?;
    deps.is_valid(plan).then_some(deps)
}

// A shared lease covers the entire compiler invocation. Pruning is best effort and
// only runs with an exclusive lease, so another process never loses active files.
fn cache_lease(root: &Path, live: &Path) -> std::io::Result<std::fs::File> {
    std::fs::create_dir_all(root)?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join(".retention.lock"))?;
    if lock.try_lock().is_ok() {
        prune_cache(root, live);
        lock.unlock()?;
    }
    lock.lock_shared()?;
    Ok(lock)
}

fn prune_cache(root: &Path, live: &Path) {
    const TTL: std::time::Duration = std::time::Duration::from_secs(30 * 24 * 60 * 60);
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(key) = name.strip_prefix("rustc-deps-") else {
            continue;
        };
        if key.len() != 24 || !key.bytes().all(|b| b.is_ascii_hexdigit()) || path == live {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        if meta
            .modified()
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > TTL)
        {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

fn ensure_cached_deps(
    runtime_path: Option<&Path>,
    norma_path: Option<&Path>,
    plan: &BuildPlan,
    target_dir: &Path,
) -> Result<(CachedRustDeps, fs::File), BuildError> {
    let key = compute_deps_cache_key(
        runtime_path,
        norma_path,
        plan.needs_leaf,
        plan.needs_regex,
        plan.needs_tokio,
    )?;
    let slot_dir = target_dir.join(format!("rustc-deps-{key}"));
    let ready_path = slot_dir.join("ready.json");
    let lease = cache_lease(target_dir, &slot_dir).map_err(|e| BuildError::Io(e.to_string()))?;

    // 1. In-process cache fast path.
    static MEM_CACHE: OnceLock<Mutex<BTreeMap<PathBuf, CachedRustDeps>>> = OnceLock::new();
    let mem = MEM_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(guard) = mem.lock()
        && let Some(cached) = guard.get(&slot_dir)
        && cached.is_valid(plan)
    {
        return Ok((cached.clone(), lease));
    }

    // 2. On-disk cache fast path (zero Cargo invocations).
    if let Some(cached) = read_cached_deps_file(&ready_path, plan) {
        if let Ok(mut guard) = mem.lock() {
            guard.insert(slot_dir, cached.clone());
        }
        return Ok((cached, lease));
    }

    // 3. Cold path: build dependencies once under a per-slot file lock.
    fs::create_dir_all(&slot_dir).map_err(|err| {
        BuildError::Io(format!(
            "failed to create Rust deps cache directory `{}`: {err}",
            slot_dir.display()
        ))
    })?;
    let lock_path = target_dir.join(format!("rustc-deps-{key}.lock"));
    let lock_file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|err| {
            BuildError::Io(format!(
                "failed to open Rust deps cache lock `{}`: {err}",
                lock_path.display()
            ))
        })?;
    lock_file.lock().map_err(|err| {
        BuildError::Io(format!(
            "failed to lock Rust deps cache `{}`: {err}",
            lock_path.display()
        ))
    })?;

    if let Some(cached) = read_cached_deps_file(&ready_path, plan) {
        if let Ok(mut guard) = mem.lock() {
            guard.insert(slot_dir, cached.clone());
        }
        return Ok((cached, lease));
    }

    let staging = tempfile::tempdir()
        .map_err(|err| BuildError::Io(format!("failed to create staging directory: {err}")))?;
    let src_dir = staging.path().join("src");
    fs::create_dir_all(&src_dir).map_err(|err| {
        BuildError::Io(format!(
            "failed to create staged src directory `{}`: {err}",
            src_dir.display()
        ))
    })?;
    fs::write(src_dir.join("lib.rs"), "pub fn _faber_deps_stub() {}\n")
        .map_err(|err| BuildError::Io(format!("failed to write staged deps stub lib.rs: {err}")))?;

    let stub_plan = BuildPlan {
        crate_name: "faber_deps_stub".to_owned(),
        version: "0.1.0".to_owned(),
        kind: BuildKind::Library,
        needs_faber: plan.needs_faber,
        needs_norma: plan.needs_norma,
        needs_leaf: plan.needs_leaf,
        needs_regex: plan.needs_regex,
        needs_tokio: plan.needs_tokio,
    };
    let manifest_path = staging.path().join("Cargo.toml");
    let staged_norma = norma_path
        .map(|path| stage_norma_crate(path, staging.path(), runtime_path))
        .transpose()?;
    fs::write(
        &manifest_path,
        render_cargo_toml(&stub_plan, runtime_path, staged_norma.as_deref()),
    )
    .map_err(|err| {
        BuildError::Io(format!(
            "failed to write staged Cargo.toml `{}`: {err}",
            manifest_path.display()
        ))
    })?;

    let cargo_target = slot_dir.join("target");
    let output = Command::new("cargo")
        .args(["build", "--message-format=json", "--manifest-path"])
        .arg(&manifest_path)
        .arg("--target-dir")
        .arg(&cargo_target)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|err| {
            BuildError::ToolchainUnavailable(format!("failed to invoke `cargo`: {err}"))
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(BuildError::CompileFailed(format!(
            "`cargo build` (runtime deps) failed ({}): {}",
            output.status,
            compact_compiler_output(&stderr)
        )));
    }

    let mut faber_rlib: Option<PathBuf> = None;
    let mut norma_rlib: Option<PathBuf> = None;
    let mut tokio_rlib: Option<PathBuf> = None;
    let mut linked_libs = Vec::new();
    let mut linked_paths = Vec::new();
    let mut seen_libs = BTreeSet::new();
    let mut seen_paths = BTreeSet::new();

    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        match value.get("reason").and_then(serde_json::Value::as_str) {
            Some("compiler-artifact") => {
                let target_name = value
                    .get("target")
                    .and_then(|t| t.get("name"))
                    .and_then(serde_json::Value::as_str);
                let filenames = value.get("filenames").and_then(serde_json::Value::as_array);
                if let (Some(name), Some(files)) = (target_name, filenames) {
                    let rlib = files
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .find(|p| {
                            Path::new(p)
                                .extension()
                                .is_some_and(|ext| ext.eq_ignore_ascii_case("rlib"))
                        })
                        .map(PathBuf::from);
                    if name == "faber" && rlib.is_some() {
                        faber_rlib = rlib;
                    } else if name == "faber_gen_norma" && rlib.is_some() {
                        norma_rlib = rlib;
                    } else if name == "tokio" && rlib.is_some() {
                        tokio_rlib = rlib;
                    }
                }
            }
            Some("build-script-executed") => {
                if let Some(libs) = value
                    .get("linked_libs")
                    .and_then(serde_json::Value::as_array)
                {
                    for lib in libs.iter().filter_map(serde_json::Value::as_str) {
                        if !lib.is_empty() && seen_libs.insert(lib.to_owned()) {
                            linked_libs.push(lib.to_owned());
                        }
                    }
                }
                if let Some(paths) = value
                    .get("linked_paths")
                    .and_then(serde_json::Value::as_array)
                {
                    for path in paths.iter().filter_map(serde_json::Value::as_str) {
                        if !path.is_empty() && seen_paths.insert(path.to_owned()) {
                            linked_paths.push(path.to_owned());
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let cached = CachedRustDeps {
        deps_dir: cargo_target.join("debug").join("deps"),
        faber_rlib,
        norma_rlib,
        tokio_rlib,
        linked_libs,
        linked_paths,
    };
    if !cached.is_valid(plan) {
        return Err(BuildError::CompileFailed(
            "failed to locate required runtime or Norma `.rlib` artifacts after `cargo build`"
                .to_owned(),
        ));
    }

    let tmp_ready = slot_dir.join(format!("ready.json.tmp.{}", std::process::id()));
    let json = serde_json::to_vec_pretty(&cached)
        .map_err(|err| BuildError::Io(format!("failed to serialize deps cache: {err}")))?;
    fs::write(&tmp_ready, json).map_err(|err| {
        BuildError::Io(format!(
            "failed to write deps cache `{}`: {err}",
            tmp_ready.display()
        ))
    })?;
    fs::rename(&tmp_ready, &ready_path).map_err(|err| {
        BuildError::Io(format!(
            "failed to publish deps cache `{}`: {err}",
            ready_path.display()
        ))
    })?;

    if let Ok(mut guard) = mem.lock() {
        guard.insert(slot_dir, cached.clone());
    }
    drop(lock_file);
    Ok((cached, lease))
}

// The generated library shares the exact runtime crate used by the program.
// Staging its manifest lets Cargo resolve that dependency in the same build.
fn stage_norma_crate(
    source: &Path,
    staging: &Path,
    runtime_path: Option<&Path>,
) -> Result<PathBuf, BuildError> {
    let runtime = runtime_path.ok_or_else(|| {
        BuildError::RuntimeNotFound("the generated Norma library requires the Rust runtime".into())
    })?;
    let dir = staging.join("norma");
    fs::create_dir_all(dir.join("src"))
        .map_err(|err| BuildError::Io(format!("failed to stage Norma source: {err}")))?;
    fs::copy(source.join("src/lib.rs"), dir.join("src/lib.rs"))
        .map_err(|err| BuildError::Io(format!("failed to copy Norma source: {err}")))?;
    let manifest = format!(
        "[package]\nname = \"faber-gen-norma\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nfaber = {{ package = \"faber\", path = {}, default-features = false, features = [\"leaf\", \"regex\"] }}\n",
        toml_string(&runtime.display().to_string()),
    );
    fs::write(dir.join("Cargo.toml"), manifest)
        .map_err(|err| BuildError::Io(format!("failed to write Norma manifest: {err}")))?;
    Ok(dir)
}

fn compile_with_cargo(
    code: &str,
    plan: &BuildPlan,
    options: &BuildOptions,
) -> Result<Vec<u8>, BuildError> {
    let runtime_path = if plan.needs_faber {
        Some(match &options.runtime_path {
            Some(path) => validate_explicit_runtime_path(path)?,
            None => resolve_faber_runtime_path()?,
        })
    } else {
        None
    };
    let norma_path = if plan.needs_norma {
        Some(
            embedded_norma::norma_crate_dir(&faber_cache_dir())
                .map_err(|err| BuildError::Io(format!("failed to extract Norma source: {err}")))?
                .ok_or_else(|| {
                    BuildError::RuntimeNotFound("generated Norma source is unavailable".into())
                })?,
        )
    } else {
        None
    };

    let target_dir = options
        .cargo_target_dir
        .clone()
        .unwrap_or_else(default_cargo_target_dir);
    fs::create_dir_all(&target_dir).map_err(|err| {
        BuildError::Io(format!(
            "failed to create Cargo target cache directory `{}`: {err}",
            target_dir.display()
        ))
    })?;

    let (deps, _lease) = ensure_cached_deps(
        runtime_path.as_deref(),
        norma_path.as_deref(),
        plan,
        &target_dir,
    )?;
    compile_with_cached_rustc(code, plan, &deps)
}

fn compile_with_cached_rustc(
    code: &str,
    plan: &BuildPlan,
    deps: &CachedRustDeps,
) -> Result<Vec<u8>, BuildError> {
    let staging = tempfile::tempdir()
        .map_err(|err| BuildError::Io(format!("failed to create staging directory: {err}")))?;
    let root_file = match plan.kind {
        BuildKind::Binary => "main.rs",
        BuildKind::Library => "lib.rs",
    };
    let source_path = staging.path().join(root_file);
    fs::write(&source_path, code).map_err(|err| {
        BuildError::Io(format!(
            "failed to write staged Rust source `{}`: {err}",
            source_path.display()
        ))
    })?;

    let artifact_name = match plan.kind {
        BuildKind::Binary => binary_filename(&plan.crate_name),
        BuildKind::Library => format!("lib{}.rlib", plan.crate_name),
    };
    let artifact_path = staging.path().join(&artifact_name);
    let crate_type = match plan.kind {
        BuildKind::Binary => "bin",
        BuildKind::Library => "rlib",
    };

    let mut command = Command::new("rustc");
    command
        .args([
            "--edition",
            "2021",
            "--crate-type",
            crate_type,
            "--crate-name",
            &plan.crate_name,
        ])
        .arg("-L")
        .arg(format!("dependency={}", deps.deps_dir.display()));
    if let Some(faber_rlib) = &deps.faber_rlib {
        command
            .arg("--extern")
            .arg(format!("faber={}", faber_rlib.display()));
    }
    if plan.needs_norma
        && let Some(norma_rlib) = &deps.norma_rlib
    {
        command
            .arg("--extern")
            .arg(format!("faber_gen_norma={}", norma_rlib.display()));
    }
    if plan.needs_tokio
        && let Some(tokio_rlib) = &deps.tokio_rlib
    {
        command
            .arg("--extern")
            .arg(format!("tokio={}", tokio_rlib.display()));
    }
    for path in &deps.linked_paths {
        command.arg("-L").arg(path);
    }
    for lib in &deps.linked_libs {
        command.arg("-l").arg(lib);
    }
    command
        .arg("-o")
        .arg(&artifact_path)
        .arg(&source_path)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = command.output().map_err(|err| {
        BuildError::ToolchainUnavailable(format!("failed to invoke `rustc`: {err}"))
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(BuildError::CompileFailed(format!(
            "`rustc` failed ({}): {}",
            output.status,
            compact_compiler_output(&stderr)
        )));
    }

    fs::read(&artifact_path).map_err(|err| {
        BuildError::Io(format!(
            "failed to read compiled artifact `{}`: {err}",
            artifact_path.display()
        ))
    })
}

fn render_cargo_toml(
    plan: &BuildPlan,
    runtime_path: Option<&Path>,
    norma_path: Option<&Path>,
) -> String {
    let mut deps = String::new();
    if let Some(runtime_path) = runtime_path {
        let mut features = Vec::new();
        if plan.needs_leaf {
            features.push("\"leaf\"");
        }
        if plan.needs_regex {
            features.push("\"regex\"");
        }
        if plan.needs_tokio {
            features.push("\"tokio\"");
        }
        let features_part = if features.is_empty() {
            String::new()
        } else {
            format!(", features = [{}]", features.join(", "))
        };
        let _ = writeln!(
            deps,
            "faber = {{ package = \"faber\", path = {}, default-features = false{features_part} }}",
            toml_string(&runtime_path.display().to_string()),
        );
    }
    if plan.needs_tokio {
        deps.push_str("tokio = { version = \"1\", features = [\"rt\", \"net\", \"time\"] }\n");
    }
    if let Some(norma_path) = norma_path {
        let _ = writeln!(
            deps,
            "faber-gen-norma = {{ path = {} }}",
            toml_string(&norma_path.display().to_string()),
        );
    }

    let lib_section = if plan.kind == BuildKind::Library {
        format!(
            "\n[lib]\nname = {}\ncrate-type = [\"rlib\"]\n",
            toml_string(&plan.crate_name)
        )
    } else {
        String::new()
    };

    format!(
        "[package]\nname = {}\nversion = {}\nedition = \"2021\"\n{lib_section}\n[workspace]\n\n[dependencies]\n{deps}",
        toml_string(&plan.crate_name),
        toml_string(&plan.version),
    )
}

fn toml_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn binary_filename(crate_name: &str) -> String {
    #[cfg(windows)]
    {
        format!("{crate_name}.exe")
    }
    #[cfg(not(windows))]
    {
        crate_name.to_owned()
    }
}

fn compact_compiler_output(stderr: &str) -> String {
    const MAX_LEN: usize = 4096;
    let trimmed = stderr.trim();
    if trimmed.is_empty() {
        return "no compiler diagnostic output".to_owned();
    }
    if trimmed.len() <= MAX_LEN {
        trimmed.to_owned()
    } else {
        let mut end = MAX_LEN;
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}… (truncated)", &trimmed[..end])
    }
}

/// Resolve the local `faber` Rust runtime crate (`runtime/rust/Cargo.toml`).
///
/// Precedence:
/// 1. `FABER_RUNTIME_PATH` environment variable (direct crate dir or repo-shaped root);
///    if set and invalid, fails closed without falling back.
/// 2. Standard `~/.faber` dev-kit locations (`~/.faber/runtime/rust`,
///    `~/.faber/share/faber/runtime/rust`).
/// 3. The runtime this plugin carries, extracted to
///    `$XDG_CACHE_HOME/faber/emit-rust-runtime-<digest>` (or below `$HOME/.cache`).
///
/// # Errors
///
/// Returns `BuildError::RuntimeNotFound` if `FABER_RUNTIME_PATH` is invalid or the
/// carried runtime cannot be extracted.
pub fn resolve_faber_runtime_path() -> Result<PathBuf, BuildError> {
    let env_override = std::env::var_os("FABER_RUNTIME_PATH").filter(|value| !value.is_empty());
    let home = std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let cache_dir = faber_cache_dir();
    resolve_faber_runtime_from(env_override.as_deref(), home.as_deref(), &cache_dir)
}

fn resolve_faber_runtime_from(
    env_override: Option<&OsStr>,
    home: Option<&Path>,
    cache_dir: &Path,
) -> Result<PathBuf, BuildError> {
    if let Some(raw) = env_override {
        return validate_explicit_runtime_path(Path::new(raw));
    }

    if let Some(home) = home {
        for candidate in [
            home.join(".faber").join("runtime").join("rust"),
            home.join(".faber")
                .join("share")
                .join("faber")
                .join("runtime")
                .join("rust"),
        ] {
            if is_runtime_crate_dir(&candidate) {
                return Ok(fs::canonicalize(&candidate).unwrap_or(candidate));
            }
        }
    }

    runtime_crate_dir(cache_dir)
        .map(|dir| fs::canonicalize(&dir).unwrap_or(dir))
        .map_err(|error| {
            BuildError::RuntimeNotFound(format!(
                "cannot extract the `faber` Rust runtime crate into {}: {error}",
                cache_dir.display()
            ))
        })
}

fn validate_explicit_runtime_path(path: &Path) -> Result<PathBuf, BuildError> {
    if is_runtime_crate_dir(path) {
        return Ok(fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()));
    }
    let nested = path.join("runtime").join("rust");
    if is_runtime_crate_dir(&nested) {
        return Ok(fs::canonicalize(&nested).unwrap_or(nested));
    }
    Err(BuildError::RuntimeNotFound(format!(
        "FABER_RUNTIME_PATH `{}` does not contain a `faber` runtime crate (`Cargo.toml` or `runtime/rust/Cargo.toml`)",
        path.display()
    )))
}

fn is_runtime_crate_dir(dir: &Path) -> bool {
    let manifest = dir.join("Cargo.toml");
    if !manifest.is_file() {
        return false;
    }
    // Lightweight guard: ensure this Cargo.toml declares the `faber` runtime package.
    fs::read_to_string(&manifest).is_ok_and(|text| text.contains("name = \"faber\""))
}

fn faber_cache_dir() -> PathBuf {
    let nonempty = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    if let Some(dir) = nonempty("XDG_CACHE_HOME") {
        return PathBuf::from(dir).join("faber");
    }
    if let Some(home) = nonempty("HOME") {
        return PathBuf::from(home).join(".cache").join("faber");
    }
    std::env::temp_dir().join("faber")
}

fn default_cargo_target_dir() -> PathBuf {
    if let Some(dir) =
        std::env::var_os("FABER_EMIT_RUST_TARGET_DIR").filter(|value| !value.is_empty())
    {
        return PathBuf::from(dir);
    }
    faber_cache_dir().join("emit-rust-cargo-target")
}

#[cfg(test)]
#[path = "build_route_test.rs"]
mod route_tests;

#[cfg(test)]
#[path = "build_cache_test.rs"]
mod cache_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_cache_slots_are_pruned_without_removing_live_or_active_slots() {
        let root = tempfile::tempdir().unwrap();
        let old = root.path().join("rustc-deps-aaaaaaaaaaaaaaaaaaaaaaaa");
        let live = root.path().join("rustc-deps-bbbbbbbbbbbbbbbbbbbbbbbb");
        for dir in [&old] {
            std::fs::create_dir(&dir).unwrap();
            std::fs::write(dir.join("ready.json"), "ready").unwrap();
            let file = std::fs::File::open(dir).unwrap();
            file.set_times(std::fs::FileTimes::new().set_modified(
                std::time::SystemTime::now() - std::time::Duration::from_secs(31 * 24 * 60 * 60),
            ))
            .unwrap();
        }
        // A shared lease prevents pruning while a different slot is in use.
        let active = cache_lease(root.path(), &old).unwrap();
        std::fs::create_dir(&live).unwrap();
        std::fs::write(live.join("ready.json"), "ready").unwrap();
        std::fs::File::open(&live)
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(
                std::time::SystemTime::now() - std::time::Duration::from_secs(31 * 24 * 60 * 60),
            ))
            .unwrap();
        let concurrent = cache_lease(root.path(), &live).unwrap();
        assert!(old.is_dir());
        drop(concurrent);
        drop(active);
        // A subprocess being spawned by another test can briefly inherit a
        // file lock until exec closes its descriptor. Pruning is best effort.
        for _ in 0..100 {
            if !old.exists() {
                break;
            }
            let lease = cache_lease(root.path(), &live).unwrap();
            drop(lease);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _lease = cache_lease(root.path(), &live).unwrap();
        assert!(!old.exists());
        assert!(live.join("ready.json").is_file());
    }

    fn write_fake_runtime(root: &Path) {
        fs::create_dir_all(root).unwrap();
        fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"faber\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
    }

    #[test]
    fn sanitizes_crate_names_and_avoids_faber_collision() {
        assert_eq!(sanitize_crate_name("my-app", true), "my_app");
        assert_eq!(sanitize_crate_name("123pkg", true), "faber_123pkg");
        assert_eq!(sanitize_crate_name("faber", true), "faber_artifact");
        assert_eq!(sanitize_crate_name("faber", false), "faber");
        assert_eq!(sanitize_crate_name("---", false), "faber_artifact");
    }

    #[test]
    fn parses_manifest_metadata() {
        let meta = parse_manifest_build_meta(Some(
            "[package]\nname = \"sample-lib\"\nversion = \"1.2.3\"\n\n[build]\nkind = \"lib\"\n",
        ));
        assert_eq!(meta.package_name.as_deref(), Some("sample-lib"));
        assert_eq!(meta.package_version.as_deref(), Some("1.2.3"));
        assert_eq!(meta.build_kind.as_deref(), Some("lib"));
    }

    #[test]
    fn resolves_runtime_from_explicit_env_direct_or_repo_root() {
        let dir = tempfile::tempdir().unwrap();
        let direct = dir.path().join("direct");
        write_fake_runtime(&direct);
        let found = resolve_faber_runtime_from(Some(direct.as_os_str()), None, dir.path()).unwrap();
        assert_eq!(found, fs::canonicalize(&direct).unwrap());

        let repo = dir.path().join("repo");
        write_fake_runtime(&repo.join("runtime/rust"));
        let found = resolve_faber_runtime_from(Some(repo.as_os_str()), None, dir.path()).unwrap();
        assert_eq!(found, fs::canonicalize(repo.join("runtime/rust")).unwrap());

        let missing = dir.path().join("nonexistent");
        let err = resolve_faber_runtime_from(Some(missing.as_os_str()), None, dir.path())
            .expect_err("explicit invalid FABER_RUNTIME_PATH must fail closed");
        assert!(matches!(err, BuildError::RuntimeNotFound(_)));
    }

    #[test]
    fn resolves_runtime_from_home_devkit_or_the_carried_one() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let cache = dir.path().join("cache");

        // A runtime that some other Faber version left in the cache is not used.
        let stale = cache.join("faber-runtime-abc123");
        write_fake_runtime(&stale.join("runtime/rust"));
        fs::write(stale.join(".faber-runtime-complete"), "abc123").unwrap();
        let found = resolve_faber_runtime_from(None, Some(&home), &cache).unwrap();
        assert_eq!(
            found,
            fs::canonicalize(runtime_crate_dir(&cache).unwrap()).unwrap()
        );

        // ~/.faber/runtime/rust takes precedence over the carried one.
        let devkit = home.join(".faber/runtime/rust");
        write_fake_runtime(&devkit);
        let found = resolve_faber_runtime_from(None, Some(&home), &cache).unwrap();
        assert_eq!(found, fs::canonicalize(&devkit).unwrap());
    }

    #[test]
    fn renders_cargo_toml_for_binary_and_library_plans() {
        let runtime = Path::new("/tmp/faber-runtime/runtime/rust");
        let bin_plan = BuildPlan {
            crate_name: "demo".to_owned(),
            version: "1.0.0".to_owned(),
            kind: BuildKind::Binary,
            needs_faber: true,
            needs_norma: false,
            needs_leaf: true,
            needs_regex: true,
            needs_tokio: true,
        };
        let toml = render_cargo_toml(&bin_plan, Some(runtime), None);
        assert!(toml.contains("name = \"demo\""));
        assert!(
            toml.contains("default-features = false, features = [\"leaf\", \"regex\", \"tokio\"]")
        );
        assert!(toml.contains("tokio = { version = \"1\""));
        assert!(!toml.contains("[lib]"));

        let lib_plan = BuildPlan {
            crate_name: "kit".to_owned(),
            version: "0.1.0".to_owned(),
            kind: BuildKind::Library,
            needs_faber: true,
            needs_norma: false,
            needs_leaf: false,
            needs_regex: false,
            needs_tokio: false,
        };
        let lib_toml = render_cargo_toml(&lib_plan, Some(runtime), None);
        assert!(lib_toml.contains("[lib]\nname = \"kit\"\ncrate-type = [\"rlib\"]"));
        assert!(lib_toml.contains("default-features = false }"));
    }

    #[test]
    fn standalone_rustc_builds_runtime_free_binary_and_rlib() {
        let bin_plan = BuildPlan {
            crate_name: "hello_bin".to_owned(),
            version: "0.1.0".to_owned(),
            kind: BuildKind::Binary,
            needs_faber: false,
            needs_norma: false,
            needs_leaf: false,
            needs_regex: false,
            needs_tokio: false,
        };
        let bytes = compile_standalone_rustc("fn main() { println!(\"ok\"); }\n", &bin_plan)
            .expect("compile binary");
        assert!(!bytes.is_empty());

        let lib_plan = BuildPlan {
            crate_name: "hello_lib".to_owned(),
            version: "0.1.0".to_owned(),
            kind: BuildKind::Library,
            needs_faber: false,
            needs_norma: false,
            needs_leaf: false,
            needs_regex: false,
            needs_tokio: false,
        };
        let rlib = compile_standalone_rustc("pub fn value() -> i64 { 42 }\n", &lib_plan)
            .expect("compile rlib");
        assert!(
            rlib.starts_with(b"!<arch>\n"),
            "expected Unix ar archive header for .rlib"
        );
    }
}
