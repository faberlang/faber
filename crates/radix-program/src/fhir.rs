//! Assemble and write portable analyzed-HIR packages from source packages.
//!
//! This writer coordinates graph analysis in `analyze` and owns package identity,
//! dependency metadata, original-source hashes, and artifact writes. The module adapter in
//! `radix_module::hir::package` snapshots coherent analyses and normalizes record
//! ordering; `radix_hir_fhir` owns the wire schema and codecs. Loading belongs to
//! `radix_module::hir::package::load_package`, not a second source-analysis route.
//!
//! Inputs are a resolved package path, compiler configuration, and explicit
//! product analysis callbacks. Source files and metadata must remain stable
//! through assembly: original bytes are reread for hashes after analysis, and
//! snapshot consistency is not verified. Module identities remain package-relative;
//! unit-local HIR/type/symbol IDs are serialized with their own companion tables,
//! not merged into a package-wide ID namespace.
//!
//! Analysis errors stop writing. The live envelope is schema-v2 MessagePack,
//! written to `target/faber-fhir/package.fhirpkg`, followed by MIR attachment and
//! sidecar writing through `nucleum`. Envelope encoding checks embedded units but
//! does not run the decoder's whole-package integrity gate. Failures return
//! diagnostics without rollback: a directory, envelope, or truncated destination
//! may remain. Existing artifacts are overwritten. Analysis can evaluate
//! compile-time initializers; no target toolchain or emitted entry is launched.
#![allow(dead_code)] // Binary build/run and lib tests exercise different surfaces.

use crate::analyze::{AnalysisSeams, AnalyzedProgram, AnalyzedProgramNode};
use crate::discovery::PackageSpec;
use crate::import_graph::{ImportResolution, resolve_import};
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;
use radix_module::hir::HirItemKind;
use radix_module::hir::package::{
    LibraryImportWire, LocalLinkWire, PackageDependencyWire, PackageIdentityWire, PackageUnitInput,
    build_package_with_nucleum, encode_package_msgpack,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Package-root-relative artifact directory below `target`.
const FHIR_PACKAGE_ARTIFACT_DIR: &str = "faber-fhir";
/// Fixed envelope basename shared by repeated builds of a package.
const FHIR_PACKAGE_FILE: &str = "package.fhirpkg";
/// Dependency record marker when no matching lock coordinate is available.
const FHIR_PACKAGE_UNLOCKED_LOCK_IDENTITY: &str = "unlocked";

/// Locations of a completed FHIR envelope write and nucleum sidecar write.
///
/// The builder returns this only after both writes succeed, not after reading
/// them back or validating a complete load. Paths are rooted at the discovered
/// package; they are absolute only when the package root is absolute. Public
/// fields also allow caller-constructed values that prove no file exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageFhir {
    /// Artifact directory, normally `<package>/target/faber-fhir`.
    pub root: PathBuf,
    /// Written `MessagePack` envelope, normally `root/package.fhirpkg`.
    pub package_path: PathBuf,
    /// Nucleum metadata sidecar. On successful fragment-bearing builds, the
    /// fragment presence gate has required attached MIR bytes; this path alone
    /// is not a body-hash, version, or loaded-MIR validation token.
    /// The builder always returns `Some`, even without fragments; `None` denotes
    /// an absent sidecar only in a caller-constructed value.
    pub nucleum_path: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

/// Analyze source once, then write a `MessagePack` FHIR envelope and MIR sidecar.
///
/// `input` is an absolute source-file, package-directory, or `faber.toml` path
/// following discovery rules; relative paths are not rebased by this function.
/// Product locale, manifest, and resolver policy enters through `AnalysisSeams`.
/// Test sources are excluded, as in ordinary `analyze_package` analysis.
/// Assembly rereads the manifest, lockfile, and raw source bytes and constructs a
/// resolver again for local links. Keep those inputs stable until completion;
/// snapshot consistency with the analyzed HIR is not verified.
///
/// The envelope contains entry/frontmatter metadata, module segments and exports,
/// explicit local binding links, library references, dependencies, and per-unit
/// analyzed artifacts. The module adapter sorts records and normalizes live
/// analysis stamps for deterministic encoding with fixed inputs; this writer
/// adds source hashes over complete files, including frontmatter. Dependency
/// checksums are absent, and missing lock records use `"unlocked"` coordinates.
/// This records dependency coordinates without acquiring their artifacts or
/// verifying their contents. No legacy postcard package envelope is written.
/// Successful encoding checks embedded unit integrity, not the decoder's
/// package-wide entry, ordering, and local-link constraints; no read-back occurs.
///
/// Creates `<package>/target/faber-fhir`, overwrites `package.fhirpkg`, then
/// attempts canonical MIR attachment and writes `nucleum-fragments.bin`. Success
/// returns both paths. A sidecar is written even with no device items; without
/// fragments, attachment is a no-op and entry-only metadata can retain empty MIR
/// skeletons. Sidecar existence alone therefore does not prove importable bodies.
/// Analysis warnings alone do not stop this writer; it does not apply the source
/// compile wrappers' final warning-policy pass, and warnings are not returned
/// alongside the paths. It never executes the package entry.
///
/// # Limitations
///
/// Envelope device metadata uses package-relative module paths, but the delegated
/// MIR attachment currently matches node basenames. A fragment path containing
/// directories therefore receives no body from that attachment and fails the
/// canonical-fragment presence gate after the envelope has already been written.
///
/// # Errors
///
/// Returns analysis/resolver/manifest/lock diagnostics, source-read failures,
/// package or nucleum assembly errors, encoding failures, directory creation or
/// file-write errors, and canonical-MIR lowering failures. Source reads, envelope
/// assembly/encoding, and envelope filesystem failures carry named `fhir_*` issues;
/// delegated phases retain their own diagnostic identities. Errors do not roll
/// back writes: the envelope may already exist when MIR attachment or sidecar
/// writing fails. Supplied analysis-callback panics are not caught.
pub fn build_package_fhir(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
) -> Result<PackageFhir, Vec<Diagnostic>> {
    let mut package = crate::analyze::analyze_package(config, input, seams)?;
    if package
        .diagnostics
        .iter()
        .any(radix_module::Diagnostic::is_error)
    {
        return Err(package.diagnostics);
    }
    let package_root = package.spec.package_root.clone();
    let library_resolver = (seams.resolver_for_package)(config, &package_root)?;
    let manifest = manifest_for_spec(&package.spec).map_err(|diagnostic| vec![*diagnostic])?;

    let identity = package_identity(&package, manifest.as_ref());
    let entry_path = relative_path_of(&package_root, &package.spec.entry);
    let entry_frontmatter = package
        .entry_frontmatter
        .as_ref()
        .map(|frontmatter| frontmatter.as_table().to_string());
    let dependencies = dependency_records(&package, manifest.as_ref())?;

    let mut inputs = Vec::with_capacity(package.nodes.len());
    for unit in package.nodes.values() {
        let relative_path = relative_path_of(&package_root, &unit.path);
        // Hash the original bytes, not the peeled analysis body, so frontmatter
        // and other authored file content participate in the source identity.
        let source_bytes = fs::read(&unit.path).map_err(|error| {
            vec![fhir_issue_diag(
                &unit.path,
                "fhir_source_unreadable",
                format!("could not read source for FHIR package: {error}"),
            )]
        })?;
        let local_links = local_links_for_unit(&package, unit, &library_resolver, &package_root);
        inputs.push(PackageUnitInput {
            relative_path,
            module_segments: unit.module_segments.clone(),
            is_entry: unit.is_entry,
            export_names: unit.export_names.clone(),
            local_links,
            library_imports: library_imports_for_unit(unit),
            content_hash: sha256_hex(&source_bytes),
            analysis: &unit.analysis,
        });
    }

    let (fhir_package, mut nucleum) = build_package_with_nucleum(
        identity,
        &entry_path,
        entry_frontmatter,
        inputs,
        dependencies,
    )
    .map_err(|error| {
        vec![fhir_issue_diag(
            input,
            "fhir_package_invalid",
            error.to_string(),
        )]
    })?;
    let bytes = encode_package_msgpack(&fhir_package).map_err(|error| {
        vec![fhir_issue_diag(
            input,
            "fhir_encode_failed",
            format!("could not encode FHIR package: {error}"),
        )]
    })?;

    let artifact_root = package_root.join("target").join(FHIR_PACKAGE_ARTIFACT_DIR);
    fs::create_dir_all(&artifact_root).map_err(|error| {
        vec![fhir_issue_diag(
            input,
            "fhir_artifact_dir_failed",
            error.to_string(),
        )]
    })?;
    let package_path = artifact_root.join(FHIR_PACKAGE_FILE);
    fs::write(&package_path, &bytes).map_err(|error| {
        vec![fhir_issue_diag(
            input,
            "fhir_artifact_write_failed",
            error.to_string(),
        )]
    })?;
    // Body attachment and sidecar persistence happen after the envelope write.
    // A later failure must not be interpreted as absence of a package file on disk.
    crate::nucleum::attach_canonical_mir(&mut nucleum, &mut package.nodes, config.device_mode)?;
    let nucleum_path = crate::nucleum::write_nucleum_sidecar(&artifact_root, &nucleum)?;
    Ok(PackageFhir {
        root: artifact_root,
        package_path,
        nucleum_path: Some(nucleum_path),
    })
}

/// Return no manifest only for legacy manifestless input.
/// A manifest-backed spec must still have a discoverable, readable manifest;
/// losing it after discovery is an error rather than permission to use defaults.
fn manifest_for_spec(
    spec: &PackageSpec,
) -> Result<Option<crate::manifest::FaberManifest>, Box<Diagnostic>> {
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
    crate::manifest::read_manifest(&path).map(Some)
}

/// Preserve manifest coordinates or supply legacy manifestless defaults.
/// The fallback uses the lossy root basename (or `"package"`), version `0.1.0`,
/// and edition `2026`; these values are compatibility labels, not inferred history.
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
            edition: "2026".to_owned(),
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
/// Preserves recorded order here; the package adapter sorts them. No library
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

/// Hash original source bytes as lowercase SHA-256 hexadecimal for wire identity.
fn sha256_hex(bytes: &[u8]) -> String {
    handroll::sha256_hex(bytes)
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
