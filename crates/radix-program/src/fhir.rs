//! Emit analyzed source packages as FHIR bundles of `.fab` documents with embedded HIR.
//!
//! Package identity, dependency metadata, and links live in the bundle manifest. Each
//! unit retains its own HIR/type/symbol ID namespace. The writer assumes authored files
//! and manifests stay stable from analysis through writing; it does not run the entry.
#![allow(dead_code)] // Binary build/run and lib tests exercise different surfaces.

use crate::analyze::{AnalysisSeams, AnalyzedProgram, AnalyzedProgramNode};
use crate::discovery::PackageSpec;
use crate::import_graph::{ImportResolution, resolve_import};
use crate::source_files::FHIR_BUNDLE_DIR;
pub use radix_hir_fhir::SCHEMA_VERSION;
use radix_hir_fhir::{decode_sexp, encode_sexp};
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{Config, splice_hir_cache_section, split_frontmatter};
use radix_module::hir::HirItemKind;
use radix_module::hir::package::{
    FhirPackage, LibraryImportWire, LocalLinkWire, PackageDependencyWire, PackageIdentityWire,
    PackageUnitInput, build_package,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// File name of the manifest indexing the bundled `.fab` documents.
pub const BUNDLE_MANIFEST_FILE: &str = "faber-hir.toml";
/// Dependency record marker when no matching lock coordinate is available.
const FHIR_PACKAGE_UNLOCKED_LOCK_IDENTITY: &str = "unlocked";

pub use radix_hir_fhir::{BUNDLE_SCHEMA_VERSION, BundleManifest, BundleModule};

/// Locations returned after all bundle files have been written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageFhir {
    /// Bundle root, normally `<package>/target/faber-hir`.
    pub root: PathBuf,
    /// Bundle index at `root/faber-hir.toml`.
    pub package_path: PathBuf,
}

/// Analyze authored sources and replace `<package>/target/faber-hir` with a bundle.
///
/// Test sources are excluded. The writer copies the authored `faber.toml` verbatim,
/// or synthesizes one for manifestless input. It refreshes any existing HIR section
/// in place, preserving the authored text. Marker stamps follow the ordinary
/// source analyzer’s import-aware cache freshness check.
/// No package envelope or sidecar is emitted.
///
/// # Errors
/// Returns analysis, metadata, unit encoding, or filesystem diagnostics. Errors after
/// the output directory is replaced may leave a partial bundle.
pub fn build_package_fhir(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
) -> Result<PackageFhir, Vec<Diagnostic>> {
    let package = crate::analyze::analyze_package_forced_source(config, input, seams)?;
    let authored_manifest =
        manifest_for_spec(&package.spec).map_err(|diagnostic| vec![*diagnostic])?;
    let mut index = package_index(
        &package,
        authored_manifest.as_ref().map(|(_, manifest)| manifest),
    )?;
    let mut modules = BTreeMap::new();
    for unit in package.nodes.values() {
        let (mut record, source) = module_record(&package, unit)?;
        record.source_hash = bundle_prefix_hash(&source)
            .map_err(|error| vec![fhir_issue_diag(&unit.path, "fhir_encode_failed", error)])?;
        if modules
            .insert(record.path.clone(), (record, source, unit))
            .is_some()
        {
            return Err(vec![fhir_issue_diag(
                &unit.path,
                "fhir_package_invalid",
                "duplicate bundle module path",
            )]);
        }
    }

    let manifest_text = if let Some((path, _)) = &authored_manifest {
        fs::read(path).map_err(|error| {
            vec![fhir_issue_diag(
                path,
                "fhir_source_unreadable",
                error.to_string(),
            )]
        })?
    } else {
        synthesize_manifest(&index)
            .map_err(|error| {
                vec![fhir_issue_diag(
                    input,
                    "fhir_encode_failed",
                    error.to_string(),
                )]
            })?
            .into_bytes()
    };
    let root = reset_bundle_root(&package.spec.package_root)?;
    let package_path = root.join(BUNDLE_MANIFEST_FILE);
    write_bundle_file(&root.join(crate::MANIFEST_FILE), &manifest_text)?;
    for (mut record, source, unit) in modules.into_values() {
        let policy =
            if bundle_producer_is_neutral(config) && unit.analysis.embedded_inputs.is_empty() {
                unit.locale_pack
                    .as_ref()
                    .and_then(|reader| bundle_reader_policy(reader, &manifest_text))
            } else {
                None
            };
        let document = bundle_document(unit, &mut record, &source, policy.as_deref())?;
        write_bundle_file(&root.join(&record.path), document.as_bytes())?;
        index.modules.push(record);
    }
    let index_text = toml::to_string(&index).map_err(|error| {
        vec![fhir_issue_diag(
            input,
            "fhir_encode_failed",
            error.to_string(),
        )]
    })?;
    write_bundle_file(&package_path, index_text.as_bytes())?;
    Ok(PackageFhir { root, package_path })
}

/// Bundle cache refusal, distinguishing stale source caches from malformed packages.
#[derive(Debug)]
pub enum BundleLoadError {
    /// Source or an older schema requires source analysis.
    Stale(String),
    /// The bundle is malformed or cannot be read.
    Invalid(String),
}

impl std::fmt::Display for BundleLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stale(detail) | Self::Invalid(detail) => f.write_str(detail),
        }
    }
}

impl std::error::Error for BundleLoadError {}

/// Load a bundle and reconstruct its analyzed units without analyzing source.
///
/// The index binds each authored prefix and optional import-aware marker to the
/// bundled unit. An absent marker makes no freshness claim to the source analyzer;
/// the bundle loader checks the indexed source bytes of every packaged module.
/// External dependencies and package authenticity are not revalidated here.
///
/// # Errors
/// Returns a stale-cache error for missing or outdated HIR, and an invalid-bundle
/// error for malformed metadata, unsafe paths, or invalid unit contents.
pub fn load_bundle(
    root: &Path,
) -> Result<radix_module::hir::package::LoadedHirPackage, BundleLoadError> {
    use radix_module::hir::package::{
        LoadedHirModule, LoadedHirPackage, nucleum_metadata_from_loaded_modules,
    };
    let invalid = |error: String| BundleLoadError::Invalid(error);
    let text =
        fs::read_to_string(root.join(BUNDLE_MANIFEST_FILE)).map_err(|e| invalid(e.to_string()))?;
    let index: BundleManifest =
        toml::from_str(&text).map_err(|e: toml::de::Error| invalid(e.to_string()))?;
    let canonical_root = root.canonicalize().map_err(|e| invalid(e.to_string()))?;
    if index.modules.iter().all(|module| !module.is_entry) {
        let manifest = crate::manifest::read_manifest(&root.join(crate::MANIFEST_FILE))
            .map_err(|e| invalid(e.message.clone()))?;
        let entry = Path::new(&index.entry_path);
        if manifest.build.kind != "lib"
            || !entry
                .components()
                .all(|c| matches!(c, Component::Normal(_)))
            || !root
                .join(entry)
                .canonicalize()
                .is_ok_and(|path| path.starts_with(&canonical_root))
        {
            return Err(invalid(
                "entryless bundle is not a library with a safe source path".to_owned(),
            ));
        }
        radix_hir_fhir::package::validate_library_bundle_manifest(&index)
            .map_err(|e| invalid(e.to_string()))?;
    } else {
        radix_hir_fhir::validate_bundle_manifest(&index).map_err(|e| invalid(e.to_string()))?;
    }
    let mut modules = Vec::with_capacity(index.modules.len());
    for record in index.modules {
        let path = Path::new(&record.path);
        if path.as_os_str().is_empty()
            || !path.components().all(|c| matches!(c, Component::Normal(_)))
        {
            return Err(invalid(format!(
                "unsafe bundle module path: {}",
                record.path
            )));
        }
        let path = root
            .join(path)
            .canonicalize()
            .map_err(|e| invalid(e.to_string()))?;
        if !path.starts_with(&canonical_root) {
            return Err(invalid(format!(
                "bundle module escapes root: {}",
                record.path
            )));
        }
        if record.unit_schema_version < SCHEMA_VERSION {
            return Err(BundleLoadError::Stale(format!(
                "old unit schema: {}",
                record.path
            )));
        }
        if record.unit_schema_version != SCHEMA_VERSION {
            return Err(invalid(format!("unsupported unit schema: {}", record.path)));
        }
        let document = fs::read_to_string(path).map_err(|e| invalid(e.to_string()))?;
        let split = split_frontmatter(&document).map_err(|e| invalid(e.to_string()))?;
        let section = split
            .hir_section()
            .ok_or_else(|| BundleLoadError::Stale(format!("missing HIR: {}", record.path)))?;
        let start = document
            .split_inclusive('\n')
            .take(section.line - 1)
            .map(str::len)
            .sum::<usize>();
        let end = section.byte_offset as usize + section.content.len();
        if section.digest != record.freshness_stamp.as_deref()
            || !document[end..].trim().is_empty()
            || handroll::sha256_hex(document[..start].as_bytes()) != record.source_hash
        {
            return Err(BundleLoadError::Stale(format!(
                "stale HIR: {}",
                record.path
            )));
        }
        let artifact = decode_sexp(section.content).map_err(|e| match e {
            radix_hir_fhir::HirArtifactError::UnsupportedSchemaVersion { found, expected }
                if found < expected =>
            {
                BundleLoadError::Stale(format!("old unit schema: {}", record.path))
            }
            other => invalid(other.to_string()),
        })?;
        if artifact.source_identity.content_hash != record.source_hash
            || artifact.source_identity.relative_path != record.path
        {
            return Err(invalid(format!("unit identity mismatch: {}", record.path)));
        }
        let unit = radix_module::hir::artifact::load_package_unit_sexp(section.content)
            .map_err(|e| invalid(e.to_string()))?;
        modules.push(LoadedHirModule {
            relative_path: record.path,
            module_segments: record.module_segments,
            is_entry: record.is_entry,
            export_names: record.export_names,
            local_links: record.local_links,
            library_imports: record.library_imports,
            unit,
        });
    }
    let nucleum =
        nucleum_metadata_from_loaded_modules(&modules).map_err(|e| invalid(e.to_string()))?;
    Ok(LoadedHirPackage {
        identity: index.identity,
        entry_path: index.entry_path,
        entry_frontmatter: index.entry_frontmatter,
        dependencies: index.dependencies,
        modules,
        nucleum,
    })
}

fn package_index(
    package: &AnalyzedProgram,
    manifest: Option<&crate::manifest::FaberManifest>,
) -> Result<BundleManifest, Vec<Diagnostic>> {
    Ok(BundleManifest {
        bundle_schema_version: BUNDLE_SCHEMA_VERSION,
        identity: package_identity(package, manifest),
        entry_path: relative_path_of(&package.spec.package_root, &package.spec.entry),
        entry_frontmatter: package
            .entry_frontmatter
            .as_ref()
            .map(|frontmatter| frontmatter.as_table().to_string()),
        dependencies: dependency_records(package, manifest)?,
        modules: Vec::with_capacity(package.nodes.len()),
    })
}

fn module_record(
    package: &AnalyzedProgram,
    unit: &AnalyzedProgramNode,
) -> Result<(BundleModule, String), Vec<Diagnostic>> {
    let root = &package.spec.package_root;
    let relative = unit.path.strip_prefix(root).ok().filter(|path| {
        !path.as_os_str().is_empty()
            && !path.starts_with(FHIR_BUNDLE_DIR)
            && path
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
    });
    let Some(path) = relative.and_then(Path::to_str) else {
        return Err(vec![fhir_issue_diag(
            &unit.path,
            "fhir_package_invalid",
            "module has no safe package-relative bundle path",
        )]);
    };
    let source = fs::read_to_string(&unit.path).map_err(|error| {
        vec![fhir_issue_diag(
            &unit.path,
            "fhir_source_unreadable",
            format!("could not read source for FHIR package: {error}"),
        )]
    })?;
    let mut export_names = unit.export_names.clone();
    export_names.sort();
    export_names.dedup();
    let mut local_links = local_links_for_unit(package, unit, &package.library_resolver, root);
    local_links.sort_by(|left, right| left.binding.cmp(&right.binding));
    let mut library_imports = library_imports_for_unit(unit);
    library_imports.sort_by(|left, right| {
        (&left.binding, &left.package, &left.module).cmp(&(
            &right.binding,
            &right.package,
            &right.module,
        ))
    });
    Ok((
        BundleModule {
            path: path.to_owned(),
            module_segments: unit.module_segments.clone(),
            is_entry: unit.is_entry,
            export_names,
            local_links,
            library_imports,
            source_hash: handroll::sha256_hex(source.as_bytes()),
            freshness_stamp: None,
            unit_schema_version: SCHEMA_VERSION,
        },
        source,
    ))
}

// Bundle admission needs a target-neutral producer, not merely a matching source hash.
fn bundle_producer_is_neutral(config: &Config) -> bool {
    config.target == radix_module::codegen::Target::HirFhir
        && bundle_analysis_policy_is_neutral(config)
}

// Target qualification is reapplied at admission; the remaining analysis policy is not.
pub(crate) fn bundle_analysis_policy_is_neutral(config: &Config) -> bool {
    !config.edition_explicit
        && config.edition == radix_module::diagnostics::Edition::DEFAULT
        && config.diagnostic_policy == radix_module::driver::DiagnosticPolicy::default()
        && !config.identity_library_member_surfaces
        && !config.allow_bodyless_functions
        && config.import_path_templates.is_none()
        && config.complexity_budget.is_none()
        && config.kernel_complexity_budget.is_none()
        && !config.deny_kernel_tiers
        && !config.deterministic_kernels
        && !config.providers_none
        && !config.defer_imported_praefixum
        && config.preserve_imported_param_access_markers
        && !config.keep_authored_constants
        && config.cross_module_numeric_specialize == Default::default()
        && config.device_mode == radix_module::driver::DeviceMode::Explicit
        && !config.has_explicit_target_bindings()
        && config.lint_annotation_bindings.is_empty()
}

pub(crate) fn bundle_reader_policy(
    reader: &radix_module::locale::LocalePack,
    manifest: &[u8],
) -> Option<String> {
    let image = postcard::to_allocvec(&reader.to_image()).ok()?;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(image.len() as u64).to_be_bytes());
    bytes.extend_from_slice(&image);
    bytes.extend_from_slice(manifest);
    Some(format!("bundle-v1:{}", handroll::sha256_hex(&bytes)))
}

/// Hash the exact authored prefix that precedes the HIR marker in the resulting bundle.
fn bundle_prefix_hash(source: &str) -> Result<String, String> {
    let document = splice_hir_cache_section(source, None, "(placeholder)")
        .map_err(|error| error.to_string())?;
    let split = split_frontmatter(&document).map_err(|error| error.to_string())?;
    let section = split.hir_section().ok_or("missing HIR section")?;
    let start = document
        .split_inclusive('\n')
        .take(section.line - 1)
        .map(str::len)
        .sum::<usize>();
    Ok(handroll::sha256_hex(document[..start].as_bytes()))
}

fn bundle_document(
    unit: &AnalyzedProgramNode,
    record: &mut BundleModule,
    source: &str,
    policy: Option<&str>,
) -> Result<String, Vec<Diagnostic>> {
    let encode_error =
        |message: String| vec![fhir_issue_diag(&unit.path, "fhir_encode_failed", message)];
    let mut artifact = radix_module::hir::serialize::from_analyzed(
        &unit.analysis,
        &record.source_hash,
        &record.path,
    );
    artifact.analysis_stamp = 0;
    if let Some(policy) = policy {
        artifact.portable_policy = policy.to_owned();
    }
    // Package loads do not rerun import resolution; retain the analyzed provider units.
    let payload = encode_sexp(&artifact).map_err(|error| encode_error(error.to_string()))?;
    // Preserve the binary writer's unit-integrity gate on the actual portable representation.
    decode_sexp(&payload).map_err(|error| encode_error(error.to_string()))?;
    let split = split_frontmatter(source).map_err(|error| encode_error(error.to_string()))?;
    let body = radix_module::driver::body_after_hir_splice(source, &split);
    record.freshness_stamp = unit
        .portable_hir_import_digests
        .as_ref()
        .map(|digests| radix_module::driver::portable_hir_freshness_stamp(&body, digests));
    splice_hir_cache_section(source, record.freshness_stamp.as_deref(), &payload)
        .map_err(|error| encode_error(error.to_string()))
}

fn synthesize_manifest(index: &BundleManifest) -> Result<String, toml::ser::Error> {
    #[derive(Serialize)]
    struct Paths<'a> {
        source: &'static str,
        entry: &'a str,
    }
    #[derive(Serialize)]
    struct Manifest<'a> {
        package: &'a PackageIdentityWire,
        paths: Paths<'a>,
    }
    toml::to_string(&Manifest {
        package: &index.identity,
        paths: Paths {
            source: ".",
            entry: &index.entry_path,
        },
    })
}

fn reset_bundle_root(package_root: &Path) -> Result<PathBuf, Vec<Diagnostic>> {
    let target_dir = package_root.join("target");
    let bundle_dir = package_root.join(FHIR_BUNDLE_DIR);
    let dir_error = |error: std::io::Error| {
        vec![fhir_issue_diag(
            &bundle_dir,
            "fhir_artifact_dir_failed",
            error.to_string(),
        )]
    };
    // Do not follow a redirected `target` when clearing a previous output tree.
    match fs::symlink_metadata(&target_dir) {
        Ok(metadata) if metadata.is_dir() => (),
        Ok(_) => {
            return Err(vec![fhir_issue_diag(
                &target_dir,
                "fhir_artifact_dir_failed",
                "bundle output parent is not a directory",
            )]);
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
        Err(error) => return Err(dir_error(error)),
    }
    match fs::symlink_metadata(&bundle_dir) {
        Ok(metadata) if metadata.is_dir() => fs::remove_dir_all(&bundle_dir).map_err(dir_error)?,
        Ok(_) => fs::remove_file(&bundle_dir).map_err(dir_error)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
        Err(error) => return Err(dir_error(error)),
    }
    fs::create_dir_all(&bundle_dir).map_err(dir_error)?;
    Ok(bundle_dir)
}

fn write_bundle_file(path: &Path, bytes: &[u8]) -> Result<(), Vec<Diagnostic>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            vec![fhir_issue_diag(
                parent,
                "fhir_artifact_dir_failed",
                error.to_string(),
            )]
        })?;
    }
    fs::write(path, bytes).map_err(|error| {
        vec![fhir_issue_diag(
            path,
            "fhir_artifact_write_failed",
            error.to_string(),
        )]
    })
}

/// Assemble the old envelope for tests and the binary seam probe until they migrate to bundles.
///
/// # Errors
/// Returns analysis, metadata, and legacy unit-encoding diagnostics.
#[doc(hidden)]
pub fn assemble_legacy_fhir_package(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
) -> Result<FhirPackage, Vec<Diagnostic>> {
    let package = crate::analyze::analyze_package(config, input, seams)?;
    let manifest = manifest_for_spec(&package.spec).map_err(|diagnostic| vec![*diagnostic])?;
    let index = package_index(&package, manifest.as_ref().map(|(_, manifest)| manifest))?;
    let mut inputs = Vec::with_capacity(package.nodes.len());
    for unit in package.nodes.values() {
        let (record, _) = module_record(&package, unit)?;
        inputs.push(PackageUnitInput {
            relative_path: record.path,
            module_segments: record.module_segments,
            is_entry: record.is_entry,
            export_names: record.export_names,
            local_links: record.local_links,
            library_imports: record.library_imports,
            content_hash: record.source_hash,
            analysis: &unit.analysis,
        });
    }
    build_package(
        index.identity,
        &index.entry_path,
        index.entry_frontmatter,
        inputs,
        index.dependencies,
    )
    .map_err(|error| {
        vec![fhir_issue_diag(
            input,
            "fhir_package_invalid",
            error.to_string(),
        )]
    })
}

/// Return no manifest only for legacy manifestless input.
/// A manifest-backed spec must still have a discoverable, readable manifest;
/// losing it after discovery is an error rather than permission to use defaults.
fn manifest_for_spec(
    spec: &PackageSpec,
) -> Result<Option<(PathBuf, crate::manifest::FaberManifest)>, Box<Diagnostic>> {
    if !spec.manifest_backed {
        return Ok(None);
    }
    let Some(path) = crate::frontmatter::manifest_path_for_spec(spec) else {
        return Err(Box::new(
            crate::package_diagnostic_error(
                "package manifest faber.toml is missing after discovery validated it",
            )
            .with_file(
                spec.package_root
                    .join(crate::MANIFEST_FILE)
                    .display()
                    .to_string(),
            )
            .with_arg("issue", "package_manifest_missing_after_validation"),
        ));
    };
    crate::manifest::read_manifest(&path).map(|manifest| Some((path, manifest)))
}

/// Preserve manifest coordinates or supply legacy manifestless defaults.
/// The fallback uses the lossy root basename (or `"package"`), version `0.1.0`,
/// and edition `balbus`; these values are compatibility labels, not inferred history.
fn package_identity(
    package: &AnalyzedProgram,
    manifest: Option<&crate::manifest::FaberManifest>,
) -> PackageIdentityWire {
    match manifest {
        Some(manifest) => PackageIdentityWire {
            name: manifest.package.name.clone(),
            version: manifest.package.version.clone(),
            edition: manifest.package.edition.clone(),
        },
        None => PackageIdentityWire {
            name: package.spec.package_root.file_name().map_or_else(
                || "package".to_owned(),
                |name| name.to_string_lossy().into_owned(),
            ),
            version: "0.1.0".to_owned(),
            edition: radix_module::diagnostics::Edition::DEFAULT
                .name()
                .to_owned(),
        },
    }
}

/// Record declared dependencies in manifest-key order without fetching packages.
/// A matching lock record supplies version and source identity; otherwise the
/// manifest version and `"unlocked"` marker are used. Checksums are always `None`.
/// This does not compare manifest and locked versions or prove dependency content.
/// No manifest yields an empty vector; malformed/unreadable locks return diagnostics.
fn dependency_records(
    package: &AnalyzedProgram,
    manifest: Option<&crate::manifest::FaberManifest>,
) -> Result<Vec<PackageDependencyWire>, Vec<Diagnostic>> {
    let Some(manifest) = manifest else {
        return Ok(Vec::new());
    };
    let lock = crate::lockfile::read_lock(&package.spec.package_root)
        .map_err(|diagnostic| vec![*diagnostic])?;
    let locked_by_name = lock
        .as_ref()
        .map(|lock| {
            lock.packages
                .iter()
                .map(|entry| (entry.name.as_str(), entry))
                .collect::<BTreeMap<_, _>>()
        })
        .unwrap_or_default();
    let mut records = Vec::with_capacity(manifest.dependencies.len());
    for (name, manifest_version) in &manifest.dependencies {
        let locked = locked_by_name.get(name.as_str());
        records.push(PackageDependencyWire {
            name: name.clone(),
            version: locked.map_or_else(|| manifest_version.clone(), |entry| entry.version.clone()),
            lock_identity: locked.map_or_else(
                || FHIR_PACKAGE_UNLOCKED_LOCK_IDENTITY.to_owned(),
                |entry| entry.source.clone(),
            ),
            checksum: None,
        });
    }
    Ok(records)
}

/// Resolve this unit's HIR import paths with its interner and the package resolver.
/// Only local resolutions with targets under `package_root` produce records;
/// other resolution outcomes are skipped, not diagnosed again. Aliases override
/// imported names, and the first occurrence of a binding wins. Package assembly
/// later sorts the links; no unit-local IDs cross this boundary. This records
/// bindings from `import.items`, not package graph edges: an import with no items
/// adds no link, and no missing binding is inferred from its target's exports.
fn local_links_for_unit(
    package: &AnalyzedProgram,
    unit: &AnalyzedProgramNode,
    library_resolver: &crate::library::LibraryResolver,
    package_root: &Path,
) -> Vec<LocalLinkWire> {
    let mut links = Vec::new();
    let mut seen = BTreeSet::new();
    for item in &unit.analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let import_path = unit.analysis.interner.resolve(import.path);
        let (ImportResolution::Local(target) | ImportResolution::Template { path: target, .. }) =
            resolve_import(&package.spec, library_resolver, &unit.path, import_path)
        else {
            continue;
        };
        let Ok(relative) = target.strip_prefix(package_root) else {
            continue;
        };
        let relative = relative.to_string_lossy().into_owned();
        for import_item in &import.items {
            let binding = unit
                .analysis
                .interner
                .resolve(import_item.alias.unwrap_or(import_item.name))
                .to_owned();
            if seen.insert(binding.clone()) {
                links.push(LocalLinkWire {
                    binding,
                    target: relative.clone(),
                });
            }
        }
    }
    links
}

/// Copy already expanded library bindings into provider-qualified wire references.
/// Preserves recorded order here; the bundle writer sorts them. No library
/// source loading, filesystem-path embedding, or import resolution occurs.
fn library_imports_for_unit(unit: &AnalyzedProgramNode) -> Vec<LibraryImportWire> {
    unit.expanded_library_imports
        .iter()
        .map(|import| LibraryImportWire {
            binding: import.binding.clone(),
            package: import.module.package.clone(),
            module: import.module.module_path.clone(),
        })
        .collect()
}

/// Prefer a package-relative spelling, falling back to the supplied path verbatim.
/// Normal discovered paths are expected under `root`; this helper neither rejects
/// out-of-root input nor canonicalizes symlinks, and uses lossy UTF-8 conversion.
fn relative_path_of(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .into_owned()
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

/// Anchor a package diagnostic at the caller-facing source or artifact input path.
fn fhir_diag(path: &Path, message: impl Into<String>) -> Diagnostic {
    crate::package_diagnostic_error(message).with_file(path.display().to_string())
}

/// Add a stable machine-readable issue instead of relying on localized message text.
fn fhir_issue_diag(path: &Path, issue: &'static str, message: impl Into<String>) -> Diagnostic {
    fhir_diag(path, message).with_arg("issue", issue)
}

#[cfg(test)]
#[path = "fhir_pkg001_issue_test.rs"]
mod fhir_pkg001_issue_test;
