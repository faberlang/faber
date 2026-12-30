//! Scoped reconstruction of a manifest-backed package with two local modules
//! and one external provider from qualified canonical HIR snapshots.
//!
//! Extends the single-file `#2977` replay path (`link_snapshot_entry`) to the
//! two-local-module, one-external-provider package shape without modifying HIR
//! wire schemas or target checks:
//!
//! - Captures both local modules and the single external provider as canonical
//!   `format 1` HIR snapshots (compact S-exp and BFAB v1), omitting duplicate
//!   nested `provider_units` from the local modules so the external provider
//!   has a single authoritative handle.
//! - Reconstructs the package graph in memory with zero source or provider
//!   file reads, reusing verified provider links, real extracted
//!   `FileInterface`s (with device source bodies), per-module reader
//!   `LocalePack`s, route ownership (`RouteTable`), and device settings
//!   (`device_mode`, `keep_authored_constants`).
//! - Fails closed on missing, conflicting, stale, or wrong-shape handles
//!   without returning any partial graph.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix_hir_fhir::{
    CanonicalHirDocument, ExternalDefinitionMap, decode_canonical_bfab, decode_canonical_sexp,
    encode_canonical_bfab, encode_canonical_sexp_compact, validate_hir_artifact,
};
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{AnalyzedModule, CarriedProviderUnit, ProviderUnit, ProviderUnitView};
use radix_module::file_interface::{FileInterface, InterfaceLibraryIdentity};
use radix_module::hir::HirItemKind;
use radix_module::hir::artifact::{
    load_canonical_snapshot, reconstruct_package_unit_with_external_defs,
};
use radix_module::hir::serialize::{
    from_analyzed_with_omitted_providers, provider_closure_wire_digest,
};
use radix_module::locale::LocalePack;
use radix_module::semantic::passes::visibility_annotation::VisibilityTier;
use radix_types::DeviceMode;
use serde::{Deserialize, Serialize};

use super::module_graph::ModuleGraphBuilder;
use super::{AnalyzedProgram, AnalyzedProgramNode, ModuleId};
use crate::discovery::PackageSpec;
use crate::file_interface::{
    ExportIdentityContext, attach_device_source_bodies, extract_file_interface_with_identity,
};
use crate::paths::normalize_path;
use crate::route_table::{RouteOrigin, RouteTable, RouteTableBuilder};

/// Format version for the out-of-band qualified package evidence record.
pub const QUALIFIED_PACKAGE_EVIDENCE_VERSION: u8 = 1;

/// Scoped local module count accepted by this reconstruction path.
const EXPECTED_LOCAL_MODULES: usize = 2;

/// Package identity used by every module in a captured graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotPackageIdentity {
    /// Package name chosen during analysis.
    pub name: String,
    /// Manifest version, absent for standalone inputs.
    pub version: Option<String>,
}

impl SnapshotPackageIdentity {
    fn module_id(&self, segments: Vec<String>) -> ModuleId {
        ModuleId {
            package: crate::artifact_plan::PackageId {
                name: self.name.clone(),
                version: self.version.clone(),
            },
            segments,
        }
    }
}

fn capture_package_identity(
    program: &AnalyzedProgram,
) -> Result<SnapshotPackageIdentity, Vec<Diagnostic>> {
    let mut ids = program.nodes.keys();
    let first = ids
        .next()
        .ok_or_else(|| pkg_issue("unsupported_package_shape", "missing package identity"))?;
    if ids.any(|id| id.package != first.package) {
        return Err(pkg_issue(
            "conflicting_provider_handle",
            "local modules have different package identities",
        ));
    }
    Ok(SnapshotPackageIdentity {
        name: first.package.name.clone(),
        version: first.package.version.clone(),
    })
}

/// Canonical snapshot encoding selected for save/reload parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotEncoding {
    /// Compact canonical S-expression (`format 1`).
    CompactSexp,
    /// Canonical BFAB v1 binary framing.
    Bfab,
}

impl SnapshotEncoding {
    fn file_name(self) -> &'static str {
        match self {
            Self::CompactSexp => "compact",
            Self::Bfab => "bfab",
        }
    }
}

/// Target of a verified import binding inside a local module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum VerifiedLinkTarget {
    /// Relative path to a package-local module (e.g. `"src/helper.fab"`).
    Local(String),
    /// Import specifier for an external provider (e.g. `"ext:lib"`).
    ExternalProvider(String),
}

/// Verified import binding pairing the module's authored import specifier with
/// its resolved destination kind and target.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct VerifiedImportLink {
    /// Exact authored import specifier declared in the importing module.
    pub import_path: String,
    /// Verified destination kind and target for this binding.
    pub target: VerifiedLinkTarget,
}

/// Out-of-band verified evidence for one local module in the snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualifiedLocalModuleEvidence {
    /// Package-relative POSIX source path (e.g. `"src/main.fab"`).
    pub rel_path: String,
    /// Logical module identity segments.
    pub module_segments: Vec<String>,
    /// Whether this local module is the package entry module.
    pub is_entry: bool,
    /// SHA-256 hex digest of the raw source bytes when captured.
    pub source_hash: String,
    /// SHA-256 hex digest of the compact canonical S-exp payload.
    pub compact_digest: String,
    /// SHA-256 hex digest of the canonical BFAB v1 payload.
    pub bfab_digest: String,
    /// Content-addressed digest of this module's resolved `LocalePack` image.
    pub reader_digest: String,
    /// Sorted public export names captured from the live module interface.
    pub export_names: Vec<String>,
    /// Verified binding-name to `(import_path, link_target)` map for this module's imports.
    pub links: BTreeMap<String, VerifiedImportLink>,
}

/// Out-of-band verified evidence for the single external provider handle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualifiedProviderEvidence {
    /// Import specifier used by local modules (e.g. `"ext:lib"`).
    pub import_path: String,
    /// Canonical defining identity of the external provider module.
    pub identity: InterfaceLibraryIdentity,
    /// SHA-256 hex digest of the provider's raw source bytes when captured.
    pub source_hash: String,
    /// SHA-256 hex digest of the compact canonical S-exp payload.
    pub compact_digest: String,
    /// SHA-256 hex digest of the canonical BFAB v1 payload.
    pub bfab_digest: String,
    /// Content-addressed digest of the provider's resolved `LocalePack` image.
    pub reader_digest: String,
    /// Sorted public export names captured from the live provider interface.
    pub export_names: Vec<String>,
}

/// Out-of-band manifest binding a manifest-backed package's two local modules,
/// one external provider, reader images, route ownership metadata, and device
/// settings to their canonical HIR snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualifiedPackageEvidence {
    /// Schema version (`QUALIFIED_PACKAGE_EVIDENCE_VERSION`).
    pub version: u8,
    /// Manifest `[package].name` when declared.
    pub package_name: Option<String>,
    /// Package-relative source root (e.g. `"src"`).
    pub source_root: String,
    /// Package-relative entry module path (e.g. `"src/main.fab"`).
    pub entry_path: String,
    /// Package-level device compilation mode captured from analysis config.
    pub device_mode: DeviceMode,
    /// Whether authored constants were preserved across analysis/qualification.
    pub keep_authored_constants: bool,
    /// Optional content-addressed digest of the package-level fallback reader pack.
    pub package_reader_digest: Option<String>,
    /// Evidence rows for the two local modules.
    pub local_modules: Vec<QualifiedLocalModuleEvidence>,
    /// Evidence row for the single external provider handle.
    pub external_provider: QualifiedProviderEvidence,
}

/// Self-contained in-memory snapshot payload for one qualified package.
#[derive(Debug, Clone)]
pub struct QualifiedPackageSnapshot {
    /// Verified evidence manifest.
    pub evidence: QualifiedPackageEvidence,
    /// Content-addressed `LocalePack::to_image()` postcard bytes keyed by SHA-256 hex.
    pub reader_images: BTreeMap<String, Vec<u8>>,
    /// Compact canonical S-exp bytes keyed by module/provider logical key (`"local:0"`, `"local:1"`, `"provider"`).
    pub compact_payloads: BTreeMap<String, Vec<u8>>,
    /// Canonical BFAB v1 bytes keyed by the same logical keys.
    pub bfab_payloads: BTreeMap<String, Vec<u8>>,
}

/// Source-free reconstruction inputs for the single external provider handle.
#[derive(Clone)]
pub struct QualifiedProviderInput {
    /// Import specifier used by local modules (e.g. `"ext:lib"`).
    pub import_path: String,
    /// Canonical defining identity of the external provider module.
    pub identity: InterfaceLibraryIdentity,
    /// Full analyzed provider module (captured during cold analysis, never re-read from disk).
    pub analysis: AnalyzedModule,
    /// Raw source SHA-256 hex captured when the provider was analyzed.
    pub source_hash: String,
    /// Resolved reader pack for the external provider.
    pub locale_pack: LocalePack,
    /// Exported top-level symbol names of the provider.
    pub export_names: Vec<String>,
}

fn pkg_issue(issue: &'static str, message: impl Into<String>) -> Vec<Diagnostic> {
    vec![crate::package_diagnostic_error(message).with_arg("issue", issue)]
}

fn pkg_issue_file(
    issue: &'static str,
    file: impl Into<String>,
    message: impl Into<String>,
) -> Vec<Diagnostic> {
    vec![
        crate::package_diagnostic_error(message)
            .with_file(file)
            .with_arg("issue", issue),
    ]
}

fn sha256_hex(bytes: &[u8]) -> String {
    handroll::sha256_hex(bytes)
}

fn provider_virtual_path(source_root: &Path, import_path: &str) -> PathBuf {
    let sanitized: String = import_path
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect();
    normalize_path(
        &source_root
            .join(".carried")
            .join(format!("{sanitized}.fab")),
    )
}

fn provider_module_segments(import_path: &str) -> Vec<String> {
    let sanitized: String = import_path
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect();
    vec![".carried".to_owned(), sanitized]
}

fn resolve_relative_local_target(
    package_root: &Path,
    module_rel: &str,
    import_path: &str,
) -> Option<String> {
    if !import_path.starts_with("./") && !import_path.starts_with("../") {
        return None;
    }
    let module_abs = normalize_path(&package_root.join(module_rel));
    let base = module_abs.parent()?;
    let mut target_abs = base.join(import_path);
    if target_abs.extension().is_none() {
        target_abs.set_extension("fab");
    }
    let normalized = normalize_path(&target_abs);
    rel_posix_path(package_root, &normalized).ok()
}

fn single_provider_wire_digest(
    import_path: &str,
    carried: &CarriedProviderUnit,
) -> Result<String, Vec<Diagnostic>> {
    let mut view = ProviderUnitView::default();
    view.insert(import_path, carried.clone());
    provider_closure_wire_digest(&view, None, &mut BTreeMap::new()).map_err(|err| {
        pkg_issue_file(
            "conflicting_provider_handle",
            import_path,
            format!("failed to hash carried provider `{import_path}`: {err}"),
        )
    })
}

fn provider_input_as_carried(provider: &QualifiedProviderInput) -> CarriedProviderUnit {
    analyzed_as_carried(&provider.analysis)
}

fn analyzed_as_carried(unit: &AnalyzedModule) -> CarriedProviderUnit {
    CarriedProviderUnit::Unit(std::sync::Arc::new(std::sync::Mutex::new(ProviderUnit {
        hir: unit.hir.clone(),
        types: unit.types.clone(),
        interner: unit.interner.clone(),
        resolver: unit.resolver.clone(),
        tensor_edge_policies: unit.tensor_edge_policies.clone(),
        radix_lanes: unit.radix_lanes.clone(),
        kernel_eligibility: unit.kernel_eligibility.clone(),
        shape_obligations: unit.shape_obligations.clone(),
        diagnostics: Vec::new(),
        nested: unit.provider_units.clone(),
        local_constant_facts: unit.local_constant_facts.clone(),
    })))
}

fn verify_provider_input_matches_live(
    program: &AnalyzedProgram,
    provider: &QualifiedProviderInput,
) -> Result<(), Vec<Diagnostic>> {
    let mut expected_exports = provider.export_names.clone();
    expected_exports.sort();
    expected_exports.dedup();
    let actual_exports: Vec<String> =
        collect_export_surface(&provider.analysis.hir, &provider.analysis.interner)
            .into_keys()
            .collect();
    if expected_exports != actual_exports {
        return Err(pkg_issue_file(
            "conflicting_provider_handle",
            &provider.import_path,
            format!(
                "external provider `{}` declared exports do not match analyzed export surface",
                provider.import_path
            ),
        ));
    }
    if let Some(mod_identity) = &provider.analysis.module_identity
        && mod_identity != &provider.identity
    {
        return Err(pkg_issue_file(
            "conflicting_provider_handle",
            &provider.import_path,
            format!(
                "external provider `{}` module identity does not match supplied handle identity",
                provider.import_path
            ),
        ));
    }

    let mut matched_live_identity = false;
    for imp in program
        .nodes
        .values()
        .flat_map(|node| node.expanded_library_imports.iter())
    {
        let specifier = format!(
            "{}:{}",
            imp.module.import_provider,
            imp.module.module_path.join("/")
        );
        let canonical_specifier = format!(
            "{}:{}",
            imp.module.package,
            imp.module.module_path.join("/")
        );
        if specifier != provider.import_path && canonical_specifier != provider.import_path {
            continue;
        }
        if provider.identity.package.as_deref() != Some(imp.module.package.as_str())
            || provider.identity.module_path != imp.module.module_path
        {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                &provider.import_path,
                format!(
                    "external provider `{}` identity disagrees with resolved library import `{}`",
                    provider.import_path, canonical_specifier
                ),
            ));
        }
        matched_live_identity = true;
    }
    if !matched_live_identity {
        return Err(pkg_issue_file(
            "missing_provider_handle",
            &provider.import_path,
            format!(
                "external provider `{}` is not present in the package's resolved library imports",
                provider.import_path
            ),
        ));
    }

    let supplied_carried = provider_input_as_carried(provider);
    let supplied_digest = single_provider_wire_digest(&provider.import_path, &supplied_carried)?;
    let mut verified_carried_count = 0usize;
    for node in program.nodes.values() {
        let Some(live_carried) = node.analysis.provider_units.get(&provider.import_path) else {
            continue;
        };
        if matches!(live_carried, CarriedProviderUnit::Failed { .. }) {
            return Err(pkg_issue_file(
                "failed_provider_handle",
                &provider.import_path,
                format!(
                    "live carried provider `{}` failed during analysis",
                    provider.import_path
                ),
            ));
        }
        let live_digest = single_provider_wire_digest(&provider.import_path, live_carried)?;
        if live_digest != supplied_digest {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                &provider.import_path,
                format!(
                    "external provider `{}` content does not match live carried provider handle",
                    provider.import_path
                ),
            ));
        }
        verified_carried_count += 1;
    }
    if verified_carried_count == 0 {
        return Err(pkg_issue_file(
            "missing_provider_handle",
            &provider.import_path,
            format!(
                "no local module carries live provider `{}` to verify replacement handle",
                provider.import_path
            ),
        ));
    }
    Ok(())
}

fn rel_posix_path(root: &Path, path: &Path) -> Result<String, Vec<Diagnostic>> {
    let rel = path.strip_prefix(root).map_err(|_| {
        pkg_issue_file(
            "qualified_package_path_escape",
            path.display().to_string(),
            format!(
                "module path `{}` is outside package root `{}`",
                path.display(),
                root.display()
            ),
        )
    })?;
    let mut parts = Vec::new();
    for component in rel.components() {
        let std::path::Component::Normal(segment) = component else {
            return Err(pkg_issue_file(
                "qualified_package_path_escape",
                path.display().to_string(),
                format!("non-normal component in package path `{}`", rel.display()),
            ));
        };
        parts.push(segment.to_string_lossy().into_owned());
    }
    Ok(parts.join("/"))
}

fn store_reader_image(
    images: &mut BTreeMap<String, Vec<u8>>,
    pack: &LocalePack,
) -> Result<String, Vec<Diagnostic>> {
    let bytes = postcard::to_allocvec(&pack.to_image()).map_err(|err| {
        pkg_issue(
            "qualified_reader_encode_failed",
            format!(
                "failed to serialize reader pack `{}`: {err}",
                pack.metadata.id
            ),
        )
    })?;
    let digest = sha256_hex(&bytes);
    images.entry(digest.clone()).or_insert(bytes);
    Ok(digest)
}

fn load_reader_image(
    images: &BTreeMap<String, Vec<u8>>,
    expected_digest: &str,
    label: &str,
) -> Result<LocalePack, Vec<Diagnostic>> {
    let Some(bytes) = images.get(expected_digest) else {
        return Err(pkg_issue(
            "missing_provider_handle",
            format!("missing reader pack image `{expected_digest}` for {label}"),
        ));
    };
    let actual = sha256_hex(bytes);
    if actual != expected_digest {
        return Err(pkg_issue(
            "stale_provider_handle",
            format!(
                "reader pack digest mismatch for {label}: expected `{expected_digest}`, got `{actual}`"
            ),
        ));
    }
    LocalePack::from_postcard(bytes).map_err(|err| {
        pkg_issue(
            "stale_provider_handle",
            format!("invalid reader pack image for {label}: {err:?}"),
        )
    })
}

/// Collect the explicitly exported names and visibility tiers of an analyzed HIR module.
pub fn collect_export_surface(
    hir: &radix_module::hir::HirModule,
    interner: &radix_module::lexer::Interner,
) -> BTreeMap<String, VisibilityTier> {
    let mut exports = BTreeMap::new();
    for item in &hir.items {
        let Some(tier) =
            radix_module::semantic::passes::visibility_annotation::hir_item_export_tier(
                &item.annotations,
                interner,
            )
        else {
            continue;
        };
        let name = match &item.kind {
            HirItemKind::Function(function) => Some(function.name),
            HirItemKind::Struct(structure) => Some(structure.name),
            HirItemKind::Enum(enum_item) => Some(enum_item.name),
            HirItemKind::Interface(interface) => Some(interface.name),
            HirItemKind::TypeAlias(alias) => Some(alias.name),
            HirItemKind::Constant(constant) => Some(constant.name),
            HirItemKind::Space(space) => Some(space.name),
            HirItemKind::Schema(_) | HirItemKind::Import(_) => None,
        };
        if let Some(symbol) = name {
            exports.insert(interner.resolve(symbol).to_owned(), tier);
        }
    }
    exports
}

fn encode_unit_pair(
    unit: &AnalyzedModule,
    source_hash: &str,
    relative_path: &str,
    omitted_providers: &BTreeSet<String>,
) -> Result<(Vec<u8>, String, Vec<u8>, String), Vec<Diagnostic>> {
    let mut artifact =
        from_analyzed_with_omitted_providers(unit, source_hash, relative_path, omitted_providers);
    artifact.analysis_stamp = 0;
    validate_hir_artifact(&artifact).map_err(|err| {
        pkg_issue_file(
            "qualified_snapshot_invalid",
            relative_path,
            format!("HIR artifact validation failed for `{relative_path}`: {err}"),
        )
    })?;
    let compact = encode_canonical_sexp_compact(&artifact)
        .map_err(|err| {
            pkg_issue_file(
                "qualified_snapshot_encode_failed",
                relative_path,
                format!("compact canonical HIR encode failed for `{relative_path}`: {err}"),
            )
        })?
        .into_bytes();
    let bfab = encode_canonical_bfab(&artifact).map_err(|err| {
        pkg_issue_file(
            "qualified_snapshot_encode_failed",
            relative_path,
            format!("canonical BFAB encode failed for `{relative_path}`: {err}"),
        )
    })?;
    let compact_digest = sha256_hex(&compact);
    let bfab_digest = sha256_hex(&bfab);
    Ok((compact, compact_digest, bfab, bfab_digest))
}

fn decode_verified_unit(
    bytes: &[u8],
    expected_digest: &str,
    expected_source_hash: &str,
    expected_rel_path: &str,
    encoding: SnapshotEncoding,
    external_defs: Option<&ExternalDefinitionMap>,
    role: &str,
) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    let actual_digest = sha256_hex(bytes);
    if actual_digest != expected_digest {
        return Err(pkg_issue_file(
            "stale_provider_handle",
            expected_rel_path,
            format!(
                "{role} payload digest mismatch for `{expected_rel_path}`: expected `{expected_digest}`, got `{actual_digest}`"
            ),
        ));
    }
    let doc: CanonicalHirDocument = match encoding {
        SnapshotEncoding::CompactSexp => {
            let text = std::str::from_utf8(bytes).map_err(|err| {
                pkg_issue_file(
                    "stale_provider_handle",
                    expected_rel_path,
                    format!("{role} compact HIR payload is not valid UTF-8: {err}"),
                )
            })?;
            decode_canonical_sexp(text)
        }
        SnapshotEncoding::Bfab => decode_canonical_bfab(bytes),
    }
    .map_err(|err| {
        pkg_issue_file(
            "stale_provider_handle",
            expected_rel_path,
            format!("{role} canonical HIR decode failed for `{expected_rel_path}`: {err}"),
        )
    })?;
    if doc.artifact.source_identity.content_hash != expected_source_hash
        || doc.artifact.source_identity.relative_path != expected_rel_path
    {
        return Err(pkg_issue_file(
            "stale_provider_handle",
            expected_rel_path,
            format!(
                "{role} source identity mismatch for `{expected_rel_path}`: got (`{}`, `{}`)",
                doc.artifact.source_identity.relative_path,
                doc.artifact.source_identity.content_hash
            ),
        ));
    }
    if let Some(defs) = external_defs {
        reconstruct_package_unit_with_external_defs(doc.artifact, defs)
    } else {
        load_canonical_snapshot(doc)
    }
    .map_err(|err| {
        pkg_issue_file(
            "qualified_snapshot_invalid",
            expected_rel_path,
            format!("{role} HIR reconstruction failed for `{expected_rel_path}`: {err}"),
        )
    })
}

fn verify_snapshot_shape(evidence: &QualifiedPackageEvidence) -> Result<(), Vec<Diagnostic>> {
    if evidence.version != QUALIFIED_PACKAGE_EVIDENCE_VERSION {
        return Err(pkg_issue(
            "qualified_package_version_mismatch",
            format!(
                "unsupported qualified package evidence version `{}` (expected `{QUALIFIED_PACKAGE_EVIDENCE_VERSION}`)",
                evidence.version
            ),
        ));
    }
    if evidence.local_modules.len() != EXPECTED_LOCAL_MODULES {
        return Err(pkg_issue(
            "unsupported_package_shape",
            format!(
                "qualified package reconstruction expects exactly {EXPECTED_LOCAL_MODULES} local modules, got {}",
                evidence.local_modules.len()
            ),
        ));
    }
    let entry_count = evidence.local_modules.iter().filter(|m| m.is_entry).count();
    if entry_count != 1 {
        return Err(pkg_issue(
            "unsupported_package_shape",
            format!(
                "qualified package reconstruction expects exactly 1 entry module, got {entry_count}"
            ),
        ));
    }
    let mut paths = BTreeSet::new();
    let mut segments = BTreeSet::new();
    for module in &evidence.local_modules {
        if !paths.insert(module.rel_path.as_str()) {
            return Err(pkg_issue(
                "conflicting_provider_handle",
                format!("duplicate local module path `{}`", module.rel_path),
            ));
        }
        if !segments.insert(module.module_segments.clone()) {
            return Err(pkg_issue(
                "conflicting_provider_handle",
                format!(
                    "duplicate local module segments {:?}",
                    module.module_segments
                ),
            ));
        }
    }
    let provider_segments = provider_module_segments(&evidence.external_provider.import_path);
    if segments.contains(&provider_segments) {
        return Err(pkg_issue(
            "carried_provider_module_collision",
            format!(
                "external provider `{}` collides with a local module segment",
                evidence.external_provider.import_path
            ),
        ));
    }
    if evidence.external_provider.import_path.is_empty() {
        return Err(pkg_issue(
            "missing_provider_handle",
            "external provider import path is empty",
        ));
    }
    Ok(())
}

fn validate_carried_provider_absent_or_healthy(
    unit: &AnalyzedModule,
    rel_path: &str,
    expected_provider: &str,
    expected_exports: &BTreeSet<String>,
) -> Result<(), Vec<Diagnostic>> {
    for (import_path, carried) in unit.provider_units.iter() {
        match carried {
            CarriedProviderUnit::Failed { message } => {
                return Err(pkg_issue_file(
                    "failed_provider_handle",
                    rel_path,
                    format!("carried provider `{import_path}` failed: {message}"),
                ));
            }
            CarriedProviderUnit::Unit(guard_cell) => {
                if import_path == expected_provider
                    && let Ok(guard) = guard_cell.lock()
                {
                    let carried_exports: BTreeSet<String> =
                        collect_export_surface(&guard.hir, &guard.interner)
                            .into_keys()
                            .collect();
                    if &carried_exports != expected_exports {
                        return Err(pkg_issue_file(
                            "conflicting_provider_handle",
                            rel_path,
                            format!(
                                "carried provider `{import_path}` export surface conflicts with verified provider handle"
                            ),
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn extract_verified_interface(
    analysis: &AnalyzedModule,
    export_names: &[String],
    path_display: &str,
    identity: ExportIdentityContext,
) -> Result<FileInterface, Vec<Diagnostic>> {
    let mut interface =
        extract_file_interface_with_identity(analysis, export_names, path_display, Some(&identity))
            .map_err(|diag| vec![diag])?;
    attach_device_source_bodies(&mut interface, analysis);
    Ok(interface)
}

fn build_package_routes(
    nodes: &BTreeMap<ModuleId, AnalyzedProgramNode>,
    package_name: Option<&String>,
) -> Result<RouteTable, Vec<Diagnostic>> {
    let mut builder = RouteTableBuilder::default();
    for node in nodes.values() {
        let origin_package = node
            .analysis
            .module_identity
            .as_ref()
            .and_then(|identity| identity.package.clone())
            .or_else(|| package_name.cloned());
        let origin = RouteOrigin {
            package: origin_package,
            path: node.path.clone(),
        };
        builder.merge_module(&origin, &node.file_interface.routes);
    }
    builder.finish()
}

/// Capture a manifest-backed package with two local modules and one external provider
/// into canonical `format 1` HIR snapshots (compact S-exp and BFAB v1) plus verified
/// out-of-band evidence.
///
/// # Errors
/// Rejects non-manifest-backed packages, wrong module counts, missing reader packs,
/// unresolved import bindings, or invalid canonical HIR units.
pub fn capture_qualified_package_snapshot(
    program: &AnalyzedProgram,
    package_name: Option<String>,
    source_hashes: &BTreeMap<PathBuf, String>,
    provider: &QualifiedProviderInput,
) -> Result<QualifiedPackageSnapshot, Vec<Diagnostic>> {
    if !program.spec.manifest_backed {
        return Err(pkg_issue(
            "unsupported_package_shape",
            "qualified package capture requires a manifest-backed package",
        ));
    }
    if program.nodes.len() != EXPECTED_LOCAL_MODULES {
        return Err(pkg_issue(
            "unsupported_package_shape",
            format!(
                "qualified package capture expects exactly {EXPECTED_LOCAL_MODULES} local modules, got {}",
                program.nodes.len()
            ),
        ));
    }
    verify_provider_input_matches_live(program, provider)?;
    let path_to_rel: BTreeMap<PathBuf, String> = program
        .nodes
        .values()
        .map(|node| {
            Ok((
                node.path.clone(),
                rel_posix_path(&program.spec.package_root, &node.path)?,
            ))
        })
        .collect::<Result<_, Vec<Diagnostic>>>()?;
    let source_root_rel = rel_posix_path(&program.spec.package_root, &program.spec.source_root)?;
    let entry_rel = rel_posix_path(&program.spec.package_root, &program.spec.entry)?;

    let mut reader_images = BTreeMap::new();
    let package_reader_digest = match program.locale_pack.as_ref() {
        Some(pack) => Some(store_reader_image(&mut reader_images, pack)?),
        None => None,
    };

    let mut compact_payloads = BTreeMap::new();
    let mut bfab_payloads = BTreeMap::new();
    let mut local_modules = Vec::with_capacity(EXPECTED_LOCAL_MODULES);

    let omitted_all_local: BTreeSet<String> = program
        .nodes
        .values()
        .flat_map(|node| {
            node.analysis
                .provider_units
                .iter()
                .map(|(key, _)| key.to_owned())
        })
        .collect();

    for (idx, (module_id, node)) in program.nodes.iter().enumerate() {
        let rel_path = path_to_rel.get(&node.path).cloned().ok_or_else(|| {
            pkg_issue(
                "missing_provider_handle",
                "local module missing relative path",
            )
        })?;
        let Some(source_hash) = source_hashes.get(&node.path) else {
            return Err(pkg_issue_file(
                "missing_provider_handle",
                &rel_path,
                format!("missing source hash for local module `{rel_path}`"),
            ));
        };
        let Some(reader_pack) = node.locale_pack.as_ref().or(program.locale_pack.as_ref()) else {
            return Err(pkg_issue_file(
                "missing_provider_handle",
                &rel_path,
                format!("missing resolved reader pack for local module `{rel_path}`"),
            ));
        };
        let reader_digest = store_reader_image(&mut reader_images, reader_pack)?;
        let (compact, compact_digest, bfab, bfab_digest) =
            encode_unit_pair(&node.analysis, source_hash, &rel_path, &omitted_all_local)?;
        let key = format!("local:{idx}");
        compact_payloads.insert(key.clone(), compact);
        bfab_payloads.insert(key, bfab);

        let local_edges: BTreeMap<String, ModuleId> = program
            .imports
            .local_edges(module_id)
            .iter()
            .cloned()
            .collect();
        let mut links = BTreeMap::new();
        for item in &node.analysis.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let interner = &node.analysis.interner;
            let import_path = interner.resolve(import.path);
            let bindings: Vec<String> = if import.selective {
                vec![import_path.to_owned()]
            } else {
                import
                    .items
                    .iter()
                    .map(|entry| {
                        interner
                            .resolve(entry.alias.unwrap_or(entry.name))
                            .to_owned()
                    })
                    .collect()
            };
            for binding in bindings {
                if let Some(target_id) = local_edges.get(&binding) {
                    let Some(target_node) = program.nodes.get(target_id) else {
                        return Err(pkg_issue_file(
                            "missing_provider_handle",
                            &rel_path,
                            format!("missing target node for local binding `{binding}`"),
                        ));
                    };
                    let target_rel =
                        path_to_rel.get(&target_node.path).cloned().ok_or_else(|| {
                            pkg_issue_file(
                                "missing_provider_handle",
                                &rel_path,
                                format!("missing target path for local binding `{binding}`"),
                            )
                        })?;
                    links.insert(
                        binding,
                        VerifiedImportLink {
                            import_path: import_path.to_owned(),
                            target: VerifiedLinkTarget::Local(target_rel),
                        },
                    );
                } else if import_path == provider.import_path {
                    links.insert(
                        binding,
                        VerifiedImportLink {
                            import_path: import_path.to_owned(),
                            target: VerifiedLinkTarget::ExternalProvider(
                                provider.import_path.clone(),
                            ),
                        },
                    );
                } else {
                    return Err(pkg_issue_file(
                        "missing_provider_handle",
                        &rel_path,
                        format!(
                            "import `{import_path}` (binding `{binding}`) is outside the verified provider handle `{}`",
                            provider.import_path
                        ),
                    ));
                }
            }
        }
        let mut export_names = node.export_names.clone();
        export_names.sort();
        export_names.dedup();
        local_modules.push(QualifiedLocalModuleEvidence {
            rel_path,
            module_segments: node.module_segments.clone(),
            is_entry: node.is_entry,
            source_hash: source_hash.clone(),
            compact_digest,
            bfab_digest,
            reader_digest,
            export_names,
            links,
        });
    }

    let provider_reader_digest = store_reader_image(&mut reader_images, &provider.locale_pack)?;
    let (provider_compact, provider_compact_digest, provider_bfab, provider_bfab_digest) =
        encode_unit_pair(
            &provider.analysis,
            &provider.source_hash,
            &provider.import_path,
            &BTreeSet::new(),
        )?;
    compact_payloads.insert("provider".to_owned(), provider_compact);
    bfab_payloads.insert("provider".to_owned(), provider_bfab);

    let mut provider_exports = provider.export_names.clone();
    provider_exports.sort();
    provider_exports.dedup();

    let evidence = QualifiedPackageEvidence {
        version: QUALIFIED_PACKAGE_EVIDENCE_VERSION,
        package_name,
        source_root: source_root_rel,
        entry_path: entry_rel,
        device_mode: program.device_mode,
        keep_authored_constants: program.keep_authored_constants,
        package_reader_digest,
        local_modules,
        external_provider: QualifiedProviderEvidence {
            import_path: provider.import_path.clone(),
            identity: provider.identity.clone(),
            source_hash: provider.source_hash.clone(),
            compact_digest: provider_compact_digest,
            bfab_digest: provider_bfab_digest,
            reader_digest: provider_reader_digest,
            export_names: provider_exports,
        },
    };
    verify_snapshot_shape(&evidence)?;
    Ok(QualifiedPackageSnapshot {
        evidence,
        reader_images,
        compact_payloads,
        bfab_payloads,
    })
}

/// Write a [`QualifiedPackageSnapshot`] to a directory for fresh-process replay.
///
/// # Errors
/// Returns a package diagnostic on serialization or filesystem errors.
pub fn write_qualified_package_snapshot(
    dir: &Path,
    snapshot: &QualifiedPackageSnapshot,
) -> Result<(), Vec<Diagnostic>> {
    std::fs::create_dir_all(dir).map_err(|err| {
        pkg_issue(
            "qualified_snapshot_write_failed",
            format!(
                "failed to create snapshot directory `{}`: {err}",
                dir.display()
            ),
        )
    })?;
    let evidence_bytes = postcard::to_allocvec(&snapshot.evidence).map_err(|err| {
        pkg_issue(
            "qualified_snapshot_write_failed",
            format!("failed to serialize qualified package evidence: {err}"),
        )
    })?;
    std::fs::write(dir.join("evidence.postcard"), &evidence_bytes).map_err(|err| {
        pkg_issue(
            "qualified_snapshot_write_failed",
            format!("failed to write evidence.postcard: {err}"),
        )
    })?;
    std::fs::write(dir.join("evidence.key"), sha256_hex(&evidence_bytes)).map_err(|err| {
        pkg_issue(
            "qualified_snapshot_write_failed",
            format!("failed to write evidence.key: {err}"),
        )
    })?;
    let readers_dir = dir.join("readers");
    std::fs::create_dir_all(&readers_dir).map_err(|err| {
        pkg_issue(
            "qualified_snapshot_write_failed",
            format!("failed to create readers directory: {err}"),
        )
    })?;
    for (digest, bytes) in &snapshot.reader_images {
        std::fs::write(readers_dir.join(format!("{digest}.reader")), bytes).map_err(|err| {
            pkg_issue(
                "qualified_snapshot_write_failed",
                format!("failed to write reader image `{digest}`: {err}"),
            )
        })?;
    }
    for (key, bytes) in &snapshot.compact_payloads {
        let slot = dir.join(key.replace(':', "_"));
        std::fs::create_dir_all(&slot).map_err(|err| {
            pkg_issue(
                "qualified_snapshot_write_failed",
                format!("create slot failed: {err}"),
            )
        })?;
        std::fs::write(slot.join(SnapshotEncoding::CompactSexp.file_name()), bytes).map_err(
            |err| {
                pkg_issue(
                    "qualified_snapshot_write_failed",
                    format!("write compact payload failed: {err}"),
                )
            },
        )?;
    }
    for (key, bytes) in &snapshot.bfab_payloads {
        let slot = dir.join(key.replace(':', "_"));
        std::fs::create_dir_all(&slot).map_err(|err| {
            pkg_issue(
                "qualified_snapshot_write_failed",
                format!("create slot failed: {err}"),
            )
        })?;
        std::fs::write(slot.join(SnapshotEncoding::Bfab.file_name()), bytes).map_err(|err| {
            pkg_issue(
                "qualified_snapshot_write_failed",
                format!("write bfab payload failed: {err}"),
            )
        })?;
    }
    Ok(())
}

/// Read a [`QualifiedPackageSnapshot`] from disk without touching any source or provider files.
///
/// # Errors
/// Rejects missing, corrupted, or digest-mismatched snapshot metadata or payloads.
pub fn read_qualified_package_snapshot(
    dir: &Path,
    encoding: SnapshotEncoding,
) -> Result<QualifiedPackageSnapshot, Vec<Diagnostic>> {
    let key = std::fs::read_to_string(dir.join("evidence.key")).map_err(|err| {
        pkg_issue(
            "missing_provider_handle",
            format!("missing qualified snapshot evidence key: {err}"),
        )
    })?;
    let key = key.trim();
    let evidence_bytes = std::fs::read(dir.join("evidence.postcard")).map_err(|err| {
        pkg_issue(
            "missing_provider_handle",
            format!("missing qualified snapshot evidence record: {err}"),
        )
    })?;
    if sha256_hex(&evidence_bytes) != key {
        return Err(pkg_issue(
            "stale_provider_handle",
            "qualified snapshot evidence digest mismatch",
        ));
    }
    let evidence: QualifiedPackageEvidence =
        postcard::from_bytes(&evidence_bytes).map_err(|err| {
            pkg_issue(
                "stale_provider_handle",
                format!("invalid qualified snapshot evidence record: {err}"),
            )
        })?;
    verify_snapshot_shape(&evidence)?;

    let mut needed_readers = BTreeSet::new();
    if let Some(digest) = &evidence.package_reader_digest {
        needed_readers.insert(digest.clone());
    }
    needed_readers.insert(evidence.external_provider.reader_digest.clone());
    for module in &evidence.local_modules {
        needed_readers.insert(module.reader_digest.clone());
    }
    let mut reader_images = BTreeMap::new();
    let readers_dir = dir.join("readers");
    for digest in needed_readers {
        let bytes = std::fs::read(readers_dir.join(format!("{digest}.reader"))).map_err(|err| {
            pkg_issue(
                "missing_provider_handle",
                format!("missing reader pack image `{digest}`: {err}"),
            )
        })?;
        reader_images.insert(digest, bytes);
    }

    let mut compact_payloads = BTreeMap::new();
    let mut bfab_payloads = BTreeMap::new();
    let keys = ["local:0", "local:1", "provider"];
    for logical_key in keys {
        let slot = dir.join(logical_key.replace(':', "_"));
        let bytes = std::fs::read(slot.join(encoding.file_name())).map_err(|err| {
            pkg_issue(
                "missing_provider_handle",
                format!(
                    "missing `{logical_key}` {} payload: {err}",
                    encoding.file_name()
                ),
            )
        })?;
        match encoding {
            SnapshotEncoding::CompactSexp => {
                compact_payloads.insert(logical_key.to_owned(), bytes);
            }
            SnapshotEncoding::Bfab => {
                bfab_payloads.insert(logical_key.to_owned(), bytes);
            }
        }
    }

    Ok(QualifiedPackageSnapshot {
        evidence,
        reader_images,
        compact_payloads,
        bfab_payloads,
    })
}

/// Reconstruct a manifest-backed package (two local modules and one external provider)
/// from a [`QualifiedPackageSnapshot`] using zero source or provider file reads.
///
/// # Errors
/// Rejects missing, conflicting, stale, or wrong-shape provider handles, invalid HIR
/// snapshots, or duplicate `@ ad` route ownership. Never returns a partial graph.
pub fn reconstruct_qualified_package(
    snapshot: &QualifiedPackageSnapshot,
    virtual_package_root: &Path,
    encoding: SnapshotEncoding,
    expected_provider_digest: Option<&str>,
    external_defs: Option<&ExternalDefinitionMap>,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    let evidence = &snapshot.evidence;
    verify_snapshot_shape(evidence)?;

    let provider_ev = &evidence.external_provider;
    let (provider_payloads, local_payloads) = match encoding {
        SnapshotEncoding::CompactSexp => (&snapshot.compact_payloads, &snapshot.compact_payloads),
        SnapshotEncoding::Bfab => (&snapshot.bfab_payloads, &snapshot.bfab_payloads),
    };
    let expected_provider_payload_digest = match encoding {
        SnapshotEncoding::CompactSexp => &provider_ev.compact_digest,
        SnapshotEncoding::Bfab => &provider_ev.bfab_digest,
    };
    if let Some(expected) = expected_provider_digest
        && expected != expected_provider_payload_digest
    {
        return Err(pkg_issue(
            "stale_provider_handle",
            format!(
                "external provider `{}` digest `{expected_provider_payload_digest}` does not match expected handle `{expected}`",
                provider_ev.import_path
            ),
        ));
    }

    let Some(provider_bytes) = provider_payloads.get("provider") else {
        return Err(pkg_issue(
            "missing_provider_handle",
            format!(
                "missing external provider `{}` payload",
                provider_ev.import_path
            ),
        ));
    };
    let mut provider_unit = decode_verified_unit(
        provider_bytes,
        expected_provider_payload_digest,
        &provider_ev.source_hash,
        &provider_ev.import_path,
        encoding,
        external_defs,
        "external provider",
    )?;
    let provider_reader = load_reader_image(
        &snapshot.reader_images,
        &provider_ev.reader_digest,
        &provider_ev.import_path,
    )?;
    provider_unit.module_identity = Some(provider_ev.identity.clone());

    let package_root = normalize_path(virtual_package_root);
    let source_root = normalize_path(&package_root.join(&evidence.source_root));
    let entry_path = normalize_path(&package_root.join(&evidence.entry_path));
    let spec = PackageSpec {
        package_root: package_root.clone(),
        source_root: source_root.clone(),
        entry: entry_path.clone(),
        templates: BTreeMap::new(),
        manifest_backed: true,
        explicit_file_input: false,
        entry_import_dir: None,
    };

    let package_locale_pack = match &evidence.package_reader_digest {
        Some(digest) => Some(load_reader_image(
            &snapshot.reader_images,
            digest,
            "package",
        )?),
        None => None,
    };

    let provider_path = provider_virtual_path(&source_root, &provider_ev.import_path);
    let provider_segments = provider_module_segments(&provider_ev.import_path);
    let provider_id = ModuleId::for_spec(&spec, provider_segments.clone());
    let provider_export_surface =
        collect_export_surface(&provider_unit.hir, &provider_unit.interner);
    let provider_export_names: Vec<String> = provider_export_surface.keys().cloned().collect();
    let provider_export_set: BTreeSet<String> = provider_export_names.iter().cloned().collect();
    let expected_provider_set: BTreeSet<String> =
        provider_ev.export_names.iter().cloned().collect();
    if provider_export_set != expected_provider_set {
        return Err(pkg_issue_file(
            "conflicting_provider_handle",
            &provider_ev.import_path,
            format!(
                "external provider `{}` exported surface does not match verified evidence",
                provider_ev.import_path
            ),
        ));
    }
    let provider_interface = extract_verified_interface(
        &provider_unit,
        &provider_export_names,
        &provider_path.display().to_string(),
        ExportIdentityContext {
            provider: provider_ev.identity.provider.clone(),
            package: provider_ev.identity.package.clone(),
            module_path: provider_ev.identity.module_path.clone(),
        },
    )?;

    let mut graph = AnalyzedProgram::from_spec(spec.clone());
    graph.device_mode = evidence.device_mode;
    graph.keep_authored_constants = evidence.keep_authored_constants;
    graph.locale_pack = package_locale_pack;

    let mut rel_to_node_info: BTreeMap<
        String,
        (ModuleId, PathBuf, BTreeMap<String, VisibilityTier>),
    > = BTreeMap::new();
    let mut pending_locals = Vec::with_capacity(EXPECTED_LOCAL_MODULES);
    let mut seen_ids = BTreeSet::from([provider_id.clone()]);
    let mut seen_paths = BTreeSet::from([provider_path.clone()]);

    for (idx, module_ev) in evidence.local_modules.iter().enumerate() {
        let key = format!("local:{idx}");
        let Some(bytes) = local_payloads.get(&key) else {
            return Err(pkg_issue_file(
                "missing_provider_handle",
                &module_ev.rel_path,
                format!("missing local module `{}` payload", module_ev.rel_path),
            ));
        };
        let expected_digest = match encoding {
            SnapshotEncoding::CompactSexp => &module_ev.compact_digest,
            SnapshotEncoding::Bfab => &module_ev.bfab_digest,
        };
        let local_unit = decode_verified_unit(
            bytes,
            expected_digest,
            &module_ev.source_hash,
            &module_ev.rel_path,
            encoding,
            external_defs,
            "local module",
        )?;
        validate_carried_provider_absent_or_healthy(
            &local_unit,
            &module_ev.rel_path,
            &provider_ev.import_path,
            &provider_export_set,
        )?;
        let reader_pack = load_reader_image(
            &snapshot.reader_images,
            &module_ev.reader_digest,
            &module_ev.rel_path,
        )?;
        let module_path = normalize_path(&package_root.join(&module_ev.rel_path));
        let module_id = ModuleId::for_spec(&spec, module_ev.module_segments.clone());
        if !seen_ids.insert(module_id.clone()) || !seen_paths.insert(module_path.clone()) {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                &module_ev.rel_path,
                format!(
                    "module `{}` collides with another graph node",
                    module_ev.rel_path
                ),
            ));
        }
        let export_surface = collect_export_surface(&local_unit.hir, &local_unit.interner);
        let export_names: Vec<String> = export_surface.keys().cloned().collect();
        let file_interface = extract_verified_interface(
            &local_unit,
            &export_names,
            &module_path.display().to_string(),
            ExportIdentityContext {
                provider: "package".to_owned(),
                package: evidence.package_name.clone(),
                module_path: module_ev.module_segments.clone(),
            },
        )?;
        rel_to_node_info.insert(
            module_ev.rel_path.clone(),
            (module_id.clone(), module_path.clone(), export_surface),
        );
        pending_locals.push((
            module_ev,
            module_id,
            module_path,
            local_unit,
            file_interface,
            export_names,
            reader_pack,
        ));
    }

    // Only real local module paths belong in the source-closure builder;
    // synthetic `.carried/...` provider paths must never be recorded as source inputs.
    let local_path_to_id: BTreeMap<PathBuf, ModuleId> = rel_to_node_info
        .values()
        .map(|(id, path, _)| (path.clone(), id.clone()))
        .collect();
    let mut graph_builder = ModuleGraphBuilder::new(&local_path_to_id);
    let mut carried_links: BTreeMap<PathBuf, BTreeMap<String, PathBuf>> = BTreeMap::new();
    carried_links.insert(provider_path.clone(), BTreeMap::new());
    let mut entry_id = None;

    for (
        module_ev,
        module_id,
        module_path,
        local_unit,
        file_interface,
        export_names,
        reader_pack,
    ) in pending_locals
    {
        let Some(root) = graph_builder.record_root(&module_path) else {
            return Err(pkg_issue_file(
                "missing_provider_handle",
                &module_ev.rel_path,
                format!(
                    "missing graph mapping for local module `{}`",
                    module_ev.rel_path
                ),
            ));
        };
        let mut unit_links = BTreeMap::new();
        let mut namespace_exports = BTreeMap::new();

        for item in &local_unit.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let interner = &local_unit.interner;
            let import_path = interner.resolve(import.path);
            let bindings: Vec<String> = if import.selective {
                vec![import_path.to_owned()]
            } else {
                import
                    .items
                    .iter()
                    .map(|entry| {
                        interner
                            .resolve(entry.alias.unwrap_or(entry.name))
                            .to_owned()
                    })
                    .collect()
            };
            for binding in bindings {
                let Some(link) = module_ev.links.get(&binding) else {
                    return Err(pkg_issue_file(
                        "missing_provider_handle",
                        &module_ev.rel_path,
                        format!(
                            "missing verified link handle for import `{import_path}` (binding `{binding}`)"
                        ),
                    ));
                };
                if link.import_path != import_path {
                    return Err(pkg_issue_file(
                        "conflicting_provider_handle",
                        &module_ev.rel_path,
                        format!(
                            "binding `{binding}` declares import `{import_path}`, but verified link recorded `{}`",
                            link.import_path
                        ),
                    ));
                }
                match &link.target {
                    VerifiedLinkTarget::Local(target_rel) => {
                        let expected_local = resolve_relative_local_target(
                            &package_root,
                            &module_ev.rel_path,
                            import_path,
                        );
                        if expected_local.as_deref() != Some(target_rel.as_str()) {
                            return Err(pkg_issue_file(
                                "conflicting_provider_handle",
                                &module_ev.rel_path,
                                format!(
                                    "binding `{binding}` import `{import_path}` cannot link to local module `{target_rel}`"
                                ),
                            ));
                        }
                        let Some((target_id, target_path, target_exports)) =
                            rel_to_node_info.get(target_rel)
                        else {
                            return Err(pkg_issue_file(
                                "missing_provider_handle",
                                &module_ev.rel_path,
                                format!(
                                    "missing target local module `{target_rel}` for binding `{binding}`"
                                ),
                            ));
                        };
                        if target_id == &module_id {
                            return Err(pkg_issue_file(
                                "conflicting_provider_handle",
                                &module_ev.rel_path,
                                format!("self-referential link handle for binding `{binding}`"),
                            ));
                        }
                        unit_links.insert(binding.clone(), target_path.clone());
                        namespace_exports.insert(binding.clone(), target_exports.clone());
                        graph_builder.insert_local(&root, binding, target_path.clone());
                    }
                    VerifiedLinkTarget::ExternalProvider(target_import) => {
                        if target_import != &provider_ev.import_path
                            || import_path != provider_ev.import_path
                        {
                            return Err(pkg_issue_file(
                                "conflicting_provider_handle",
                                &module_ev.rel_path,
                                format!(
                                    "binding `{binding}` links `{import_path}` to conflicting provider `{target_import}` (expected `{}`)",
                                    provider_ev.import_path
                                ),
                            ));
                        }
                        unit_links.insert(binding.clone(), provider_path.clone());
                        namespace_exports.insert(binding.clone(), provider_export_surface.clone());
                        graph_builder.insert_local_without_provenance(
                            module_id.clone(),
                            binding,
                            provider_id.clone(),
                        );
                    }
                }
            }
        }

        // Reject any stale or dangling extra link entry not declared by this module.
        for binding in module_ev.links.keys() {
            if !unit_links.contains_key(binding) {
                return Err(pkg_issue_file(
                    "conflicting_provider_handle",
                    &module_ev.rel_path,
                    format!(
                        "verified link entry `{binding}` does not match any import in `{}`",
                        module_ev.rel_path
                    ),
                ));
            }
        }

        carried_links.insert(module_path.clone(), unit_links);
        if module_ev.is_entry {
            entry_id = Some(module_id.clone());
        }
        graph.nodes.insert(
            module_id,
            AnalyzedProgramNode {
                path: module_path,
                module_segments: module_ev.module_segments.clone(),
                is_entry: module_ev.is_entry,
                analysis: local_unit,
                file_interface,
                export_names,
                namespace_exports,
                portable_hir_import_digests: None,
                expanded_library_imports: Vec::new(),
                locale_pack: Some(reader_pack),
            },
        );
    }

    graph.nodes.insert(
        provider_id,
        AnalyzedProgramNode {
            path: provider_path,
            module_segments: provider_segments,
            is_entry: false,
            analysis: provider_unit,
            file_interface: provider_interface,
            export_names: provider_export_names,
            namespace_exports: BTreeMap::new(),
            portable_hir_import_digests: None,
            expanded_library_imports: Vec::new(),
            locale_pack: Some(provider_reader),
        },
    );

    let Some(entry_id) = entry_id else {
        return Err(pkg_issue(
            "unsupported_package_shape",
            "reconstructed package has no entry module",
        ));
    };
    graph.entry = Some(entry_id.clone());
    graph.roots.push(entry_id);
    graph.imports = graph_builder.finish();
    graph.carried_links = Some(carried_links);
    graph.routes = build_package_routes(&graph.nodes, evidence.package_name.as_ref())?;
    Ok(graph)
}

#[cfg(test)]
#[path = "analyze_carried_package_test.rs"]
mod tests;

#[path = "analyze_carried_package_local.rs"]
mod local;
pub use local::*;

#[path = "analyze_carried_package_multi.rs"]
mod multi;
pub use multi::*;
