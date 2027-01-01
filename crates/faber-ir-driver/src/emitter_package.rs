//! Per-module portable IR transport for external package emitters.
//!
//! A plugin is invoked as `emit <directory>` with empty stdin. `package.json`
//! contains the source manifest text, entry module, and a list of modules. Each
//! module has a package-relative source identity, module segments, a document
//! path relative to the transport directory, local import bindings and provider
//! coordinates. Each module document contains the requested host tiers. When KIR
//! is requested, `device` names a package-wide KIR document associated with all
//! host modules. Documents are IR-only `.fab` files, never source. The directory
//! is private and exists only for the duration of the plugin invocation. KIR-only
//! packages retain the original single-document stdin contract instead.
//!
//! `package.json` version 1 has `manifest` (original TOML text or null), `entry`
//! (source identity), `modules`, and `device` (relative document path or null).
//! Module records contain `source`, `segments`, `document`, `imports` (binding
//! and target source), and `providers` (binding, selectivity, provider, module
//! segments, and visibility). `device` belongs to the entire package, not to a
//! single source arena.
//!
//! Package MIR is schema 4 (`decode_self_contained`); single-input plugins may
//! explicitly request schema 4 or retain legacy program-only schema 2. A
//! descriptor declares the exact schema for the route it accepts. A Racket
//! consumer also requests the exact HIR schema and reads the entry HIR CLI
//! program; HIR and MIR identities belong to their respective unit arenas.
//! Older hosts reject single-input schema 4; missing or incompatible readers
//! fail closed. A compatible reader must request the compiler's exact HIR
//! version (161 in tree 1680812f0aa9cf608ce7c7e02df868ea40d1829d) and MIR 4;
//! no reader distribution or released compiler compatibility is established here.
//! File paths use this transport to retain provider links. Stdin uses a single bundle.
//! Each MIR section embeds its own types, layouts, symbols and validation facts.
//! Type, definition, symbol and function handles are not shared between files.
//! For MIR packages, `mir_providers` lists source-backed provider modules as
//! `provider`, `module` (segments) and `document`; their MIR-only documents
//! carry lowered bodies, including private dependencies. Match them to the
//! provider coordinates in each host module's `providers` list. No absolute
//! provider source paths are needed to consume the package.
//! Each local module and MIR provider record has `mir_links`, an object keyed
//! by the caller's decimal MIR definition ID. Each value names `document`,
//! `definition` (the owning unit's source ID) and `function` (its body ID).
//! Resolve these definition-based edges before considering external identities
//! embedded in the caller's validation metadata; native leaves need no provider
//! document. Direct function references remain local to their own document.
//! `mir_nominals` maps local imported nominal and variant definition IDs to
//! `document` and `definition` of their declaration, without equating equal
//! short names or arena indexes across files.

use super::emitter_plugin::{self, Failure, Tier};
use super::phase_counts;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub(super) fn relative_package_source(root: &Path, path: &Path) -> Result<String, Failure> {
    let path = path
        .strip_prefix(root)
        .map_err(|_| source_error("package module is outside the package root"))?;
    path.components()
        .map(|component| match component {
            std::path::Component::Normal(part) => part
                .to_str()
                .ok_or_else(|| source_error("package module path is not UTF-8")),
            _ => Err(source_error("invalid package module path")),
        })
        .collect::<Result<Vec<_>, _>>()
        .map(|parts| parts.join("/"))
}

/// Resolved identity of a direct carried import edge selected for local omission.
///
/// WHY: Equal raw spellings (such as `./helper`) and equal basenames (such as `util.fab`)
/// can resolve to distinct modules under different importers, so selection keys every
/// eligible edge by `(importer, target)` rather than basename or import spelling alone.
#[cfg_attr(not(any(test, feature = "hir-fhir")), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct LocalProviderEdgeKey {
    /// Package-root-relative POSIX source path of the importing module.
    pub(super) importer: String,
    /// Package-root-relative POSIX source path of the independently emitted target module.
    pub(super) target: String,
}

/// Reason a carried import edge is retained intact rather than selected as local.
#[cfg_attr(not(any(test, feature = "hir-fhir")), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RetainedProviderReason {
    /// External library module absent from `package.imports.local_edges`.
    LibraryOnly,
    /// Carried provider entry is `CarriedProviderUnit::Failed`.
    Failed,
    /// No carried entry exists for this spelling in the importer's `ProviderUnitView`.
    MissingCarriage,
    /// No local graph edge proves this import declaration resolves to a local document.
    Unproved,
    /// Conflicting targets share a binding, spelling, or package-relative source path.
    Ambiguous,
    /// Resolved local `ModuleId` has no corresponding node in `package.nodes`.
    MissingLocalDocument,
}

/// Graph-level work counters recorded during [`select_local_provider_edges`].
///
/// PERF: Selection inspects package nodes, direct local edges, direct `HirImport`
/// items, and top-level `ProviderUnitView` handles only; it never locks or walks
/// nested provider bodies.
#[cfg_attr(not(any(test, feature = "hir-fhir")), allow(dead_code))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct LocalProviderSelectionStats {
    pub(super) nodes_visited: usize,
    pub(super) local_edges_indexed: usize,
    pub(super) hir_imports_visited: usize,
    pub(super) carriage_lookups: usize,
    pub(super) eligible_pair_count: usize,
    pub(super) eligible_spelling_count: usize,
    pub(super) retained_count: usize,
}

/// Allowlist of proved local provider edges for a prepared package graph.
///
/// WHY: Downstream package serialization omits only entries explicitly proved here,
/// scoped to each importer's own `ProviderUnitView`, leaving library-only providers,
/// failures, unproved edges, and implicit entries intact.
#[cfg_attr(not(any(test, feature = "hir-fhir")), allow(dead_code))]
#[derive(Debug, Clone, Default)]
pub(super) struct LocalProviderSelection {
    eligible_edges: BTreeMap<LocalProviderEdgeKey, BTreeSet<String>>,
    by_importer: BTreeMap<String, BTreeMap<String, String>>,
    retained: BTreeMap<(String, String), RetainedProviderReason>,
    stats: LocalProviderSelectionStats,
}

#[cfg_attr(not(test), allow(dead_code))]
impl LocalProviderSelection {
    #[must_use]
    pub(super) fn target_for(&self, importer: &str, import_path: &str) -> Option<&str> {
        self.by_importer
            .get(importer)
            .and_then(|edges| edges.get(import_path))
            .map(String::as_str)
    }

    #[must_use]
    pub(super) fn spellings_for(&self, importer: &str, target: &str) -> Option<&BTreeSet<String>> {
        self.eligible_edges.get(&LocalProviderEdgeKey {
            importer: importer.to_owned(),
            target: target.to_owned(),
        })
    }

    /// Exact `import_path -> resolved_target` spellings proved for one importer.
    ///
    /// Keys match the importer's top-level `ProviderUnitView` entries so package-only
    /// serialization can skip eligible local edges before `provider_units_wire`
    /// descends into nested snapshots.
    #[cfg_attr(not(feature = "hir-fhir"), allow(dead_code))]
    #[must_use]
    pub(super) fn omittable_spellings(&self, importer: &str) -> Option<&BTreeMap<String, String>> {
        self.by_importer.get(importer)
    }

    #[must_use]
    pub(super) fn retained_reason(
        &self,
        importer: &str,
        import_path: &str,
    ) -> Option<&RetainedProviderReason> {
        self.retained
            .get(&(importer.to_owned(), import_path.to_owned()))
    }

    #[must_use]
    pub(super) fn eligible_edges(&self) -> &BTreeMap<LocalProviderEdgeKey, BTreeSet<String>> {
        &self.eligible_edges
    }

    #[must_use]
    pub(super) fn retained(&self) -> &BTreeMap<(String, String), RetainedProviderReason> {
        &self.retained
    }

    #[must_use]
    pub(super) fn stats(&self) -> LocalProviderSelectionStats {
        self.stats
    }
}

enum BindingTarget<'a> {
    Unique(&'a radix::program::analyze::ModuleId),
    Ambiguous,
}

enum CandidateTarget<'a> {
    Unique(&'a str),
    Retained(RetainedProviderReason),
}

impl<'a> CandidateTarget<'a> {
    fn merge(self, next: Self) -> Self {
        match (self, next) {
            (Self::Unique(a), Self::Unique(b)) if a == b => Self::Unique(a),
            (Self::Unique(_), Self::Unique(_))
            | (Self::Retained(RetainedProviderReason::Ambiguous), _)
            | (_, Self::Retained(RetainedProviderReason::Ambiguous))
            | (Self::Unique(_), Self::Retained(_))
            | (Self::Retained(_), Self::Unique(_)) => {
                Self::Retained(RetainedProviderReason::Ambiguous)
            }
            (Self::Retained(reason), Self::Retained(_)) => Self::Retained(reason),
        }
    }
}

fn index_local_binding_targets<'a>(
    edges: &'a [(String, radix::program::analyze::ModuleId)],
) -> BTreeMap<&'a str, BindingTarget<'a>> {
    let mut binding_targets: BTreeMap<&'a str, BindingTarget<'a>> = BTreeMap::new();
    for (binding, target) in edges {
        binding_targets
            .entry(binding.as_str())
            .and_modify(|existing| match existing {
                BindingTarget::Unique(prev) if *prev == target => {}
                BindingTarget::Unique(_) | BindingTarget::Ambiguous => {
                    *existing = BindingTarget::Ambiguous;
                }
            })
            .or_insert(BindingTarget::Unique(target));
    }
    binding_targets
}

fn resolve_hir_import_candidate<'a>(
    import: &radix::module::hir::HirImport,
    interner: &radix::module::lexer::Interner,
    import_path: &str,
    binding_targets: &BTreeMap<&str, BindingTarget<'a>>,
    module_sources: &'a BTreeMap<&'a radix::program::analyze::ModuleId, String>,
    source_counts: &BTreeMap<&str, usize>,
    library_coords: &mut Option<BTreeSet<(&'a str, String)>>,
    expanded_library_imports: &'a [radix::program::LibraryImportBinding],
) -> CandidateTarget<'a> {
    let mut target_from_binding = |binding: &str| -> CandidateTarget<'a> {
        match binding_targets.get(binding) {
            Some(BindingTarget::Unique(target_id)) => match module_sources.get(target_id) {
                Some(source) => {
                    if source_counts.get(source.as_str()).copied().unwrap_or(0) == 1 {
                        CandidateTarget::Unique(source.as_str())
                    } else {
                        CandidateTarget::Retained(RetainedProviderReason::Ambiguous)
                    }
                }
                None => CandidateTarget::Retained(RetainedProviderReason::MissingLocalDocument),
            },
            Some(BindingTarget::Ambiguous) => {
                CandidateTarget::Retained(RetainedProviderReason::Ambiguous)
            }
            None => {
                if let Some((provider, module)) = import_path.split_once(':') {
                    let coords = library_coords.get_or_insert_with(|| {
                        expanded_library_imports
                            .iter()
                            .map(|lib| {
                                (
                                    lib.module.package.as_str(),
                                    lib.module.module_path.join("/"),
                                )
                            })
                            .collect()
                    });
                    if coords.contains(&(provider, module.to_owned())) {
                        return CandidateTarget::Retained(RetainedProviderReason::LibraryOnly);
                    }
                }
                CandidateTarget::Retained(RetainedProviderReason::Unproved)
            }
        }
    };

    if import.selective {
        return target_from_binding(import_path);
    }
    if import.items.is_empty() {
        return CandidateTarget::Retained(RetainedProviderReason::Unproved);
    }
    let mut resolved: Option<CandidateTarget<'a>> = None;
    for item in &import.items {
        let binding = interner.resolve(item.alias.unwrap_or(item.name));
        let candidate = target_from_binding(binding);
        resolved = Some(match resolved {
            Some(prev) => prev.merge(candidate),
            None => candidate,
        });
    }
    resolved.unwrap_or(CandidateTarget::Retained(RetainedProviderReason::Unproved))
}

/// Derive which direct carried imports in `package` map unambiguously to independently
/// emitted local module documents.
///
/// EDGE: Does not alter `package` or any `ProviderUnit`. Handles relative paths,
/// template paths, selective imports, renamed namespace imports, distinct targets
/// sharing a basename, equal spellings under distinct parents, and library-only
/// providers without consulting the filesystem or locking carried provider arenas.
#[cfg_attr(not(any(test, feature = "hir-fhir")), allow(dead_code))]
pub(super) fn select_local_provider_edges(
    package: &radix::program::analyze::AnalyzedProgram,
) -> Result<LocalProviderSelection, Failure> {
    select_local_provider_edges_with_sources(package, None)
}

#[cfg_attr(not(any(test, feature = "hir-fhir")), allow(dead_code))]
fn select_local_provider_edges_with_sources(
    package: &radix::program::analyze::AnalyzedProgram,
    source_overrides: Option<&BTreeMap<radix::program::analyze::ModuleId, String>>,
) -> Result<LocalProviderSelection, Failure> {
    let root = &package.spec.package_root;
    let mut module_sources = BTreeMap::new();
    for (id, node) in &package.nodes {
        let source = match source_overrides.and_then(|map| map.get(id)) {
            Some(override_source) => override_source.clone(),
            None => relative_package_source(root, &node.path)?,
        };
        module_sources.insert(id, source);
    }
    let mut source_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for source in module_sources.values() {
        *source_counts.entry(source.as_str()).or_default() += 1;
    }

    let mut selection = LocalProviderSelection::default();
    for (id, node) in &package.nodes {
        selection.stats.nodes_visited += 1;
        let importer = match module_sources.get(id) {
            Some(source) => source.as_str(),
            None => continue,
        };
        let importer_ambiguous = source_counts.get(importer).copied().unwrap_or(0) != 1;
        let local_edges = package.imports.local_edges(id);
        selection.stats.local_edges_indexed += local_edges.len();
        let binding_targets = index_local_binding_targets(local_edges);
        let mut library_coords: Option<BTreeSet<(&str, String)>> = None;
        let mut candidates: BTreeMap<&str, CandidateTarget<'_>> = BTreeMap::new();

        for item in &node.analysis.hir.items {
            let radix::module::hir::HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            selection.stats.hir_imports_visited += 1;
            let import_path = node.analysis.interner.resolve(import.path);
            let candidate = if importer_ambiguous {
                CandidateTarget::Retained(RetainedProviderReason::Ambiguous)
            } else {
                resolve_hir_import_candidate(
                    import,
                    &node.analysis.interner,
                    import_path,
                    &binding_targets,
                    &module_sources,
                    &source_counts,
                    &mut library_coords,
                    &node.expanded_library_imports,
                )
            };
            match candidates.remove(import_path) {
                Some(prev) => {
                    candidates.insert(import_path, prev.merge(candidate));
                }
                None => {
                    candidates.insert(import_path, candidate);
                }
            }
        }

        for (import_path, candidate) in candidates {
            selection.stats.carriage_lookups += 1;
            match node.analysis.provider_units.get(import_path) {
                None => {
                    selection.retained.insert(
                        (importer.to_owned(), import_path.to_owned()),
                        RetainedProviderReason::MissingCarriage,
                    );
                }
                Some(radix::module::driver::CarriedProviderUnit::Failed { .. }) => {
                    selection.retained.insert(
                        (importer.to_owned(), import_path.to_owned()),
                        RetainedProviderReason::Failed,
                    );
                }
                Some(radix::module::driver::CarriedProviderUnit::Unit(_)) => match candidate {
                    CandidateTarget::Unique(target) => {
                        let key = LocalProviderEdgeKey {
                            importer: importer.to_owned(),
                            target: target.to_owned(),
                        };
                        selection
                            .eligible_edges
                            .entry(key)
                            .or_default()
                            .insert(import_path.to_owned());
                        selection
                            .by_importer
                            .entry(importer.to_owned())
                            .or_default()
                            .insert(import_path.to_owned(), target.to_owned());
                    }
                    CandidateTarget::Retained(reason) => {
                        selection
                            .retained
                            .insert((importer.to_owned(), import_path.to_owned()), reason);
                    }
                },
            }
        }
    }

    selection.stats.eligible_pair_count = selection.eligible_edges.len();
    selection.stats.eligible_spelling_count =
        selection.by_importer.values().map(BTreeMap::len).sum();
    selection.stats.retained_count = selection.retained.len();
    Ok(selection)
}

fn source_error(message: impl Into<String>) -> Failure {
    Failure::new(faber_cli::exit_status::DATA_ERROR, message)
}

fn diagnostics(errors: Vec<radix::module::diagnostics::Diagnostic>) -> Failure {
    Failure::new(
        faber_cli::exit_status::status_for_compile_failure(&errors),
        errors
            .iter()
            .map(radix::module::diagnostics::render_plain)
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

struct ModuleDocument {
    #[cfg(feature = "run")]
    path: std::path::PathBuf,
    name: String,
    record: serde_json::Value,
    tiers: Vec<(Tier, String)>,
}

struct PendingDocumentBytes {
    current: u64,
    peak: u64,
}

impl PendingDocumentBytes {
    fn new() -> Self {
        Self {
            current: 0,
            peak: 0,
        }
    }

    #[cfg_attr(
        not(any(test, feature = "hir-fhir", feature = "run")),
        allow(dead_code)
    )]
    fn push(&mut self, bytes: usize) {
        self.current = self.current.saturating_add(bytes as u64);
        if self.current > self.peak {
            self.peak = self.current;
            phase_counts::record_peak_pending_document_bytes(self.peak);
        }
    }

    fn release(&mut self, bytes: usize) {
        self.current = self.current.saturating_sub(bytes as u64);
    }
}

/// Provider-carriage policy for package HIR documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PackageProviderCarriage {
    /// Embed all carried provider units inside every module document (default).
    Full,
    /// Omit proved top-level local provider entries via [`select_local_provider_edges`],
    /// retaining library-only providers, nested library dependencies, failures,
    /// and unproved or implicit entries.
    OmitLocalDocuments,
}

/// S-expression / binary layout policy for package HIR documents.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum PackageHirLayout {
    /// Pretty-printed multi-line S-expression payload (default, legacy schema 169).
    #[default]
    Pretty,
    /// Compact single-line S-expression payload for plugins advertising `package_compact_hir`.
    Compact,
    /// Experimental BFAB v1 binary container for HIR-only plugins when opted in.
    BfabV1,
    /// Pretty-printed Canonical HIR `format 1` payload.
    CanonicalPretty,
    /// Compact single-line Canonical HIR `format 1` payload.
    CanonicalCompact,
    /// BFAB v1 container carrying Canonical HIR `format 1`.
    CanonicalBfabV1,
}

impl PackageHirLayout {
    pub(super) fn is_canonical(self) -> bool {
        matches!(
            self,
            Self::CanonicalPretty | Self::CanonicalCompact | Self::CanonicalBfabV1
        )
    }
}

#[cfg(feature = "hir-fhir")]
fn count_carried_provider_snapshots(
    view: &radix::module::driver::ProviderUnitView,
    omitted_top_level: Option<&BTreeSet<String>>,
) -> u64 {
    let mut count = 0u64;
    for (import_path, carried) in view.iter() {
        if omitted_top_level.is_some_and(|omitted| omitted.contains(import_path)) {
            continue;
        }
        if let Some(provider) = carried.lock_unit() {
            count += 1;
            count += count_carried_provider_snapshots(&provider.nested, None);
        }
    }
    count
}

#[cfg(feature = "hir-fhir")]
pub(super) fn prepare_package_module_hir_with_layout(
    source: &str,
    unit: &radix::module::driver::AnalyzedModule,
    config: &radix::Config,
    host_float_widen: bool,
    selection: Option<&LocalProviderSelection>,
    layout: PackageHirLayout,
) -> Result<radix::services::PreparedPortableHirPackageDocument, Failure> {
    match selection {
        None => {
            if phase_counts::is_active() {
                let provider_snapshots =
                    count_carried_provider_snapshots(&unit.provider_units, None);
                phase_counts::record_hir_snapshot_encoded(provider_snapshots, 0);
            }
            match layout {
                PackageHirLayout::Pretty => radix::services::prepare_portable_hir_package_document(
                    source,
                    unit,
                    config,
                    host_float_widen,
                ),
                PackageHirLayout::Compact => {
                    radix::services::prepare_portable_hir_package_document_compact(
                        source,
                        unit,
                        config,
                        host_float_widen,
                    )
                }
                PackageHirLayout::CanonicalPretty => {
                    radix::services::prepare_canonical_hir_package_document(
                        source, unit, None, false,
                    )
                }
                PackageHirLayout::CanonicalCompact => {
                    radix::services::prepare_canonical_hir_package_document(
                        source, unit, None, true,
                    )
                }
                PackageHirLayout::BfabV1 | PackageHirLayout::CanonicalBfabV1 => {
                    return Err(source_error(
                        "BFAB v1 package HIR cannot be encoded via text document helper",
                    ));
                }
            }
        }
        Some(selection) => {
            let omitted: BTreeSet<String> = selection
                .omittable_spellings(source)
                .map(|spellings| spellings.keys().cloned().collect())
                .unwrap_or_default();
            if phase_counts::is_active() {
                let provider_snapshots =
                    count_carried_provider_snapshots(&unit.provider_units, Some(&omitted));
                phase_counts::record_hir_snapshot_encoded(provider_snapshots, omitted.len() as u64);
            }
            match layout {
                PackageHirLayout::Pretty => {
                    radix::services::prepare_portable_hir_package_document_with_omitted_providers(
                        source,
                        unit,
                        config,
                        host_float_widen,
                        &omitted,
                    )
                }
                PackageHirLayout::Compact => {
                    radix::services::prepare_portable_hir_package_document_with_omitted_providers_compact(
                        source,
                        unit,
                        config,
                        host_float_widen,
                        &omitted,
                    )
                }
                PackageHirLayout::CanonicalPretty => {
                    radix::services::prepare_canonical_hir_package_document(
                        source,
                        unit,
                        Some(&omitted),
                        false,
                    )
                }
                PackageHirLayout::CanonicalCompact => {
                    radix::services::prepare_canonical_hir_package_document(
                        source,
                        unit,
                        Some(&omitted),
                        true,
                    )
                }
                PackageHirLayout::BfabV1 | PackageHirLayout::CanonicalBfabV1 => {
                    return Err(source_error(
                        "BFAB v1 package HIR cannot be encoded via text document helper",
                    ));
                }
            }
        }
    }
    .map_err(diagnostics)
}

#[cfg(feature = "hir-fhir")]
fn prepare_package_module_hir_bfab(
    source: &str,
    unit: &radix::module::driver::AnalyzedModule,
    config: &radix::Config,
    host_float_widen: bool,
    selection: Option<&LocalProviderSelection>,
    canonical_v1: bool,
) -> Result<radix::services::PreparedPortableHirBfabDocument, Failure> {
    let omitted = selection.map(|selection| {
        selection
            .omittable_spellings(source)
            .map(|spellings| spellings.keys().cloned().collect::<BTreeSet<String>>())
            .unwrap_or_default()
    });
    if phase_counts::is_active() {
        let provider_snapshots =
            count_carried_provider_snapshots(&unit.provider_units, omitted.as_ref());
        let omitted_count = omitted.as_ref().map_or(0, |set| set.len() as u64);
        phase_counts::record_hir_snapshot_encoded(provider_snapshots, omitted_count);
    }
    if canonical_v1 {
        radix::services::prepare_canonical_hir_package_bfab(source, unit, omitted.as_ref())
    } else {
        radix::services::prepare_portable_hir_package_bfab(
            source,
            unit,
            config,
            host_float_widen,
            omitted.as_ref(),
        )
    }
    .map_err(diagnostics)
}

#[cfg(feature = "hir-fhir")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn encode_package_module_hir(
    source: &str,
    unit: &radix::module::driver::AnalyzedModule,
    config: &radix::Config,
    host_float_widen: bool,
    selection: Option<&LocalProviderSelection>,
) -> Result<String, Failure> {
    encode_package_module_hir_with_layout(
        source,
        unit,
        config,
        host_float_widen,
        selection,
        PackageHirLayout::Pretty,
    )
}

#[cfg(feature = "hir-fhir")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn encode_package_module_hir_with_layout(
    source: &str,
    unit: &radix::module::driver::AnalyzedModule,
    config: &radix::Config,
    host_float_widen: bool,
    selection: Option<&LocalProviderSelection>,
    layout: PackageHirLayout,
) -> Result<String, Failure> {
    prepare_package_module_hir_with_layout(
        source,
        unit,
        config,
        host_float_widen,
        selection,
        layout,
    )
    .map(|prepared| prepared.text)
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn prepare(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir: bool,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
) -> Result<tempfile::TempDir, Failure> {
    prepare_with_carriage(
        input,
        library_home,
        hir,
        host_float_widen,
        mir,
        kir,
        build_output,
        browser_output,
        allow_entryless,
        target,
        supports_rational,
        PackageProviderCarriage::Full,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn prepare_with_carriage(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir: bool,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    carriage: PackageProviderCarriage,
) -> Result<tempfile::TempDir, Failure> {
    prepare_with_options(
        input,
        library_home,
        hir,
        host_float_widen,
        mir,
        kir,
        build_output,
        browser_output,
        allow_entryless,
        target,
        supports_rational,
        carriage,
        PackageHirLayout::Pretty,
    )
}

/// Provenance of [`radix::module::Config::locale_pack_loader`] for preflight reuse checks.
///
/// Only the embedded product loader produced by `faber_cli::package::product_locale_base`
/// is eligible for reuse because opaque closures cannot be compared for behavioral equality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LocaleLoaderKind {
    EmbeddedProduct,
    #[cfg_attr(not(test), allow(dead_code))]
    Other,
}

/// Exact effective configuration key proving an [`AnalyzedPreflightPackage`] matches
/// a subsequent package-preparation request.
///
/// `allow_entryless` is intentionally excluded because it is enforced on `package.entry`
/// after package analysis completes rather than changing analysis output.
#[allow(clippy::struct_excessive_bools)] // WHY: mirrors every independent policy field on `radix::module::Config`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PreflightPackageConfigKey {
    input: PathBuf,
    forced_source: bool,
    with_tests: bool,
    locale_loader: LocaleLoaderKind,
    has_locale_pack: bool,
    target: radix::module::codegen::Target,
    target_explicit: bool,
    edition: radix::module::Edition,
    edition_explicit: bool,
    faber_version: Option<radix::module::driver::FaberVersion>,
    emit_comments: bool,
    locale_root: Option<PathBuf>,
    library_home: Option<PathBuf>,
    library_home_managed: bool,
    norma_fallback_home: Option<PathBuf>,
    diagnostic_policy: radix::module::driver::DiagnosticPolicy,
    locale_pack_explicit: bool,
    identity_library_member_surfaces: bool,
    allow_bodyless_functions: bool,
    output_mode: radix::module::codegen::OutputMode,
    module_name: Option<String>,
    no_fuse: bool,
    kernel_lowering: radix::module::driver::KernelLowering,
    device_mode: radix::module::driver::DeviceMode,
    import_path_templates: Option<BTreeMap<String, String>>,
    complexity_budget: Option<u32>,
    kernel_complexity_budget: Option<u32>,
    header_comment_budget: Option<u32>,
    deny_kernel_tiers: bool,
    deterministic_kernels: bool,
    providers_none: bool,
    stream_chunk_bytes: Option<std::num::NonZeroU64>,
    normalize: BTreeSet<radix::module::diagnostics::MigrationId>,
    format_style: radix_codegen_shared::FormatStyle,
    format_width: Option<usize>,
    keep_authored_constants: bool,
    preserve_imported_param_access_markers: bool,
    defer_imported_praefixum: bool,
    cross_module_numeric_specialize: radix::module::driver::CrossModuleNumericSpecializePolicy,
    target_bindings: radix::module::driver::TargetBindings,
    target_bindings_explicit: bool,
    lint_annotation_bindings: BTreeMap<String, BTreeSet<String>>,
    host_worker_count: Option<radix::module::codegen::HostWorkerCount>,
    host_environment: radix::module::codegen::HostEnvironment,
    import_base_override: Option<(PathBuf, PathBuf)>,
    source_overlay: BTreeMap<PathBuf, String>,
    route_aliases: BTreeMap<String, String>,
    #[cfg(feature = "mir-clif")]
    clif_engine_is_object: bool,
}

impl PreflightPackageConfigKey {
    pub(super) fn from_config(
        input: &Path,
        config: &radix::module::Config,
        locale_loader: LocaleLoaderKind,
        forced_source: bool,
    ) -> Self {
        Self::from_config_for_mode(input, config, locale_loader, forced_source, false)
    }

    pub(super) fn from_config_for_mode(
        input: &Path,
        config: &radix::module::Config,
        locale_loader: LocaleLoaderKind,
        forced_source: bool,
        with_tests: bool,
    ) -> Self {
        Self {
            input: input.to_path_buf(),
            forced_source,
            with_tests,
            locale_loader,
            has_locale_pack: config.locale_pack.is_some(),
            target: config.target,
            target_explicit: config.target_explicit,
            edition: config.edition,
            edition_explicit: config.edition_explicit,
            faber_version: config.faber_version,
            emit_comments: config.emit_comments,
            locale_root: config.locale_root.clone(),
            library_home: config.library_home.clone(),
            library_home_managed: config.library_home_managed,
            norma_fallback_home: config.norma_fallback_home.clone(),
            diagnostic_policy: config.diagnostic_policy.clone(),
            locale_pack_explicit: config.locale_pack_explicit,
            identity_library_member_surfaces: config.identity_library_member_surfaces,
            allow_bodyless_functions: config.allow_bodyless_functions,
            output_mode: config.output_mode,
            module_name: config.module_name.clone(),
            no_fuse: config.no_fuse,
            kernel_lowering: config.kernel_lowering,
            device_mode: config.device_mode,
            import_path_templates: config.import_path_templates.clone(),
            complexity_budget: config.complexity_budget,
            kernel_complexity_budget: config.kernel_complexity_budget,
            header_comment_budget: config.header_comment_budget,
            deny_kernel_tiers: config.deny_kernel_tiers,
            deterministic_kernels: config.deterministic_kernels,
            providers_none: config.providers_none,
            stream_chunk_bytes: config.stream_chunk_bytes,
            normalize: config.normalize.clone(),
            format_style: config.format_style,
            format_width: config.format_width,
            keep_authored_constants: config.keep_authored_constants,
            preserve_imported_param_access_markers: config.preserve_imported_param_access_markers,
            defer_imported_praefixum: config.defer_imported_praefixum,
            cross_module_numeric_specialize: config.cross_module_numeric_specialize,
            target_bindings: config.target_bindings.clone(),
            target_bindings_explicit: config.target_bindings_explicit,
            lint_annotation_bindings: config.lint_annotation_bindings.clone(),
            host_worker_count: config.host_worker_count,
            host_environment: config.host_environment,
            import_base_override: config.import_base_override.clone(),
            source_overlay: config.source_overlay.clone(),
            route_aliases: config.route_aliases.clone(),
            #[cfg(feature = "mir-clif")]
            clif_engine_is_object: matches!(config.clif_engine, radix::module::ClifEngine::Object),
        }
    }

    #[cfg_attr(
        not(any(test, feature = "hir-fhir", feature = "run")),
        allow(dead_code)
    )]
    pub(super) fn matches(&self, other: &Self) -> bool {
        if self.forced_source || other.forced_source {
            return false;
        }
        if self.locale_loader != LocaleLoaderKind::EmbeddedProduct
            || other.locale_loader != LocaleLoaderKind::EmbeddedProduct
        {
            return false;
        }
        if self.has_locale_pack || other.has_locale_pack {
            return false;
        }
        #[cfg(feature = "mir-clif")]
        if !self.clif_engine_is_object || !other.clif_engine_is_object {
            return false;
        }
        self == other
    }
}

/// Analyzed package graph and retained library cache carried forward from external
/// preflight so package preparation can skip a second full package analysis when
/// effective configurations match.
pub(super) struct AnalyzedPreflightPackage {
    #[cfg_attr(
        not(any(test, feature = "hir-fhir", feature = "run")),
        allow(dead_code)
    )]
    config_key: PreflightPackageConfigKey,
    #[cfg_attr(
        not(any(test, feature = "hir-fhir", feature = "run")),
        allow(dead_code)
    )]
    package: radix::program::analyze::AnalyzedProgram,
    #[cfg_attr(
        not(any(test, feature = "hir-fhir", feature = "run")),
        allow(dead_code)
    )]
    library_cache: radix::program::library::LibraryInterfaceCache,
    #[cfg(feature = "hir-fhir")]
    frontend_skip_package: Option<radix::program::analyze::CapturedFrontendSkipPackage>,
    #[cfg(feature = "hir-fhir")]
    comptime_reads: BTreeMap<
        radix::program::ir_cache::LogicalModuleId,
        radix::program::ir_cache::ComptimeReadManifest,
    >,
    #[cfg(feature = "hir-fhir")]
    template_deps: Option<radix::program::ir_cache::PackageTemplateDeps>,
}

impl AnalyzedPreflightPackage {
    pub(super) fn new(
        config_key: PreflightPackageConfigKey,
        package: radix::program::analyze::AnalyzedProgram,
        library_cache: radix::program::library::LibraryInterfaceCache,
    ) -> Self {
        Self {
            config_key,
            package,
            library_cache,
            #[cfg(feature = "hir-fhir")]
            frontend_skip_package: None,
            #[cfg(feature = "hir-fhir")]
            comptime_reads: BTreeMap::new(),
            #[cfg(feature = "hir-fhir")]
            template_deps: None,
        }
    }

    #[cfg(feature = "hir-fhir")]
    pub(super) fn with_frontend_skip_package(
        mut self,
        captured: Option<radix::program::analyze::CapturedFrontendSkipPackage>,
    ) -> Self {
        self.frontend_skip_package = captured;
        self
    }

    #[cfg(feature = "hir-fhir")]
    pub(super) fn with_comptime_reads(
        mut self,
        comptime_reads: BTreeMap<
            radix::program::ir_cache::LogicalModuleId,
            radix::program::ir_cache::ComptimeReadManifest,
        >,
    ) -> Self {
        self.comptime_reads = comptime_reads;
        self
    }

    #[cfg(feature = "hir-fhir")]
    pub(super) fn with_template_deps(
        mut self,
        template_deps: Option<radix::program::ir_cache::PackageTemplateDeps>,
    ) -> Self {
        self.template_deps = template_deps;
        self
    }

    #[cfg_attr(
        not(any(test, feature = "hir-fhir", feature = "run")),
        allow(dead_code)
    )]
    pub(super) fn matches_key(&self, expected: &PreflightPackageConfigKey) -> bool {
        self.config_key.matches(expected)
    }

    #[cfg(feature = "hir-fhir")]
    pub(super) fn into_parts_with_captures(
        self,
    ) -> (
        radix::program::analyze::AnalyzedProgram,
        radix::program::library::LibraryInterfaceCache,
        Option<radix::program::analyze::CapturedFrontendSkipPackage>,
        BTreeMap<
            radix::program::ir_cache::LogicalModuleId,
            radix::program::ir_cache::ComptimeReadManifest,
        >,
        Option<radix::program::ir_cache::PackageTemplateDeps>,
    ) {
        (
            self.package,
            self.library_cache,
            self.frontend_skip_package,
            self.comptime_reads,
            self.template_deps,
        )
    }

    #[cfg(not(feature = "hir-fhir"))]
    #[cfg_attr(not(any(test, feature = "run")), allow(dead_code))]
    pub(super) fn into_parts(
        self,
    ) -> (
        radix::program::analyze::AnalyzedProgram,
        radix::program::library::LibraryInterfaceCache,
    ) {
        (self.package, self.library_cache)
    }
}

/// Build the portable, target-neutral package analysis config shared by external
/// preflight and package preparation. `input` must already be absolutized.
pub(super) fn package_analysis_config(
    input: &Path,
    library_home: Option<&Path>,
) -> radix::module::Config {
    // Analyze in the portable, target-neutral posture; backend qualification can
    // otherwise specialize or prune the HIR before it reaches the plugin.
    let mut config = faber_cli::package::apply_manifest_check_budgets(
        faber_cli::package::product_locale_base()
            .with_target(radix::module::codegen::Target::HirFhir),
        input,
        None,
        None,
    );
    if let Some(home) = library_home {
        config = config.with_library_home(faber_cli::package::absolutize_path(home));
    }
    config
}

/// Compute the `source_identity.content_hash` matching standalone
/// `prepare_executable_hir_artifact` and document emission for a single-file
/// preflight node.
///
/// Returns `None` when source cannot be read/peeled or when automatic preflight
/// selection did not capture import digests for a file with imports, signaling
/// the caller to fall back to standalone preparation.
#[cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
fn single_file_portable_hir_content_hash(
    input: &str,
    node: &radix::program::analyze::AnalyzedProgramNode,
) -> Option<String> {
    let raw_source = std::fs::read_to_string(&node.path).ok()?;
    let peeled = radix::module::driver::peel_raw_source(input, &raw_source).ok()?;
    if !peeled.has_program {
        return Some(String::new());
    }
    if let Some(digests) = node.portable_hir_import_digests.as_deref() {
        return Some(radix::module::driver::portable_hir_freshness_stamp(
            peeled.body,
            digests,
        ));
    }
    let has_imports = node
        .analysis
        .hir
        .items
        .iter()
        .any(|item| matches!(item.kind, radix::module::hir::HirItemKind::Import(_)))
        || !node.expanded_library_imports.is_empty()
        || !node.analysis.provider_units.is_empty();
    if has_imports {
        return None;
    }
    Some(radix::module::driver::portable_hir_freshness_stamp(
        peeled.body,
        &[],
    ))
}

/// Reuse a single-file preflight analysis to build a validated in-memory
/// [`radix_hir_fhir::HirArtifact`] without re-analyzing the source file.
///
/// Returns `Ok(None)` whenever the retained preflight package does not match
/// the exact config key, belongs to a manifest-backed package (where
/// standalone emission may apply manifest diagnostic/kernel overrides), or
/// cannot produce a `source_identity.content_hash` matching standalone and
/// document emission.
#[cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
pub(super) fn prepare_sealed_single_hir_from_preflight(
    input: &str,
    library_home: Option<&Path>,
    host_float_widen: bool,
    preflight_package: Option<AnalyzedPreflightPackage>,
) -> Result<Option<radix_hir_fhir::HirArtifact>, Failure> {
    let Some(reusable) = preflight_package else {
        return Ok(None);
    };
    let abs_input = faber_cli::package::absolutize_path(Path::new(input));
    let config = package_analysis_config(&abs_input, library_home);
    let prepare_key = PreflightPackageConfigKey::from_config(
        &abs_input,
        &config,
        LocaleLoaderKind::EmbeddedProduct,
        false,
    );
    if !reusable.matches_key(&prepare_key) {
        return Ok(None);
    }
    let (mut package, _library_cache, _, _, _) = reusable.into_parts_with_captures();
    if package.spec.manifest_backed {
        return Ok(None);
    }
    let Some(entry_id) = package.entry.as_ref() else {
        return Ok(None);
    };
    let Some(entry_node) = package.nodes.get(entry_id) else {
        return Ok(None);
    };
    let Some(content_hash) = single_file_portable_hir_content_hash(input, entry_node) else {
        return Ok(None);
    };
    radix::program::qualify::evaluate_emitter_initializers(&mut package, &config)
        .map_err(diagnostics)?;
    for diagnostic in &package.diagnostics {
        eprintln!("{}", radix::module::diagnostics::render_plain(diagnostic));
    }
    let Some(entry_id) = package.entry.as_ref() else {
        return Ok(None);
    };
    let Some(node) = package.nodes.get(entry_id) else {
        return Ok(None);
    };
    let artifact = radix::services::prepare_portable_hir_package_artifact_with_content_hash(
        input,
        &node.analysis,
        &config,
        host_float_widen,
        &content_hash,
    )
    .map_err(diagnostics)?;
    Ok(Some(artifact))
}

/// Prepare a validated in-memory `(EmitterPackage, Vec<HirArtifact>)` directly
/// for in-process sealed-IR HIR package emitters, bypassing `TempDir` staging,
/// `package.json` writes, and `+++ sexp hir` serialization/deserialization.
#[cfg(feature = "hir-fhir")]
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_sealed_hir_package(
    input: &str,
    library_home: Option<&Path>,
    host_float_widen: bool,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    hir_canonical: bool,
    carriage: PackageProviderCarriage,
    preflight_package: Option<AnalyzedPreflightPackage>,
) -> Result<
    (
        radix_hir_fhir::emitter_package::EmitterPackage,
        Vec<radix_hir_fhir::HirArtifact>,
    ),
    Failure,
> {
    let (pkg, artifacts, _warnings) = prepare_sealed_hir_package_inner(
        input,
        library_home,
        host_float_widen,
        build_output,
        browser_output,
        allow_entryless,
        target,
        supports_rational,
        hir_canonical,
        carriage,
        preflight_package,
        false,
    )?;
    Ok((pkg, artifacts))
}

/// Prepare a validated in-memory [`super::linked_pass::SealedHirPackage`] from a
/// workspace package path for HIR pass pipeline execution and target emission.
///
/// # Errors
///
/// Returns [`Failure`] if discovery, analysis, or HIR artifact construction fails.
#[cfg(feature = "hir-fhir")]
#[doc(hidden)]
pub fn prepare_sealed_hir_package_for_target(
    input: &str,
    library_home: Option<&Path>,
    target: &str,
) -> Result<super::linked_pass::SealedHirPackage, Failure> {
    super::configure_embedded_library_fallback_if_needed(true);
    let (package, artifacts) = prepare_sealed_hir_package(
        input,
        library_home,
        false,
        None,
        None,
        false,
        target,
        false,
        false,
        PackageProviderCarriage::Full,
        None,
    )?;
    Ok(super::linked_pass::SealedHirPackage { package, artifacts })
}

/// Prepare a validated in-memory `(EmitterPackage, Vec<HirArtifact>, warning_replay_stderr)`
/// once for package-mode HIR pass pipelines (`faber emit --package -p ...`),
/// recording the single graph analysis under `phase_counts::measure_preflight` and
/// capturing replayable warning bytes when clean.
#[cfg(feature = "hir-fhir")]
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_sealed_hir_package_for_passes_with_warnings(
    input: &str,
    library_home: Option<&Path>,
    host_float_widen: bool,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    hir_canonical: bool,
    carriage: PackageProviderCarriage,
) -> Result<
    (
        radix_hir_fhir::emitter_package::EmitterPackage,
        Vec<radix_hir_fhir::HirArtifact>,
        Option<Vec<u8>>,
    ),
    Failure,
> {
    prepare_sealed_hir_package_inner(
        input,
        library_home,
        host_float_widen,
        None,
        None,
        allow_entryless,
        target,
        supports_rational,
        hir_canonical,
        carriage,
        None,
        true,
    )
}

#[cfg(feature = "hir-fhir")]
#[allow(clippy::too_many_arguments)]
fn prepare_sealed_hir_package_inner(
    input: &str,
    library_home: Option<&Path>,
    host_float_widen: bool,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    hir_canonical: bool,
    carriage: PackageProviderCarriage,
    preflight_package: Option<AnalyzedPreflightPackage>,
    measure_as_preflight: bool,
) -> Result<
    (
        radix_hir_fhir::emitter_package::EmitterPackage,
        Vec<radix_hir_fhir::HirArtifact>,
        Option<Vec<u8>>,
    ),
    Failure,
> {
    let input = faber_cli::package::absolutize_path(Path::new(input));
    let config = package_analysis_config(&input, library_home);
    let prepare_key = PreflightPackageConfigKey::from_config(
        &input,
        &config,
        LocaleLoaderKind::EmbeddedProduct,
        false,
    );
    faber_cli::package::discover_package(&input).map_err(|diagnostic| {
        let status = if diagnostic.issue() == Some("package_path_missing") {
            faber_cli::exit_status::NO_INPUT
        } else {
            faber_cli::exit_status::DATA_ERROR
        };
        Failure::new(
            status,
            radix::module::diagnostics::render_plain(&diagnostic),
        )
    })?;
    let (mut package, _library_cache) = match preflight_package {
        Some(reusable) if reusable.matches_key(&prepare_key) => {
            let (pkg, cache, _, _, _) = reusable.into_parts_with_captures();
            (pkg, cache)
        }
        Some(_) | None => {
            let analyze = || {
                radix::program::analyze::analyze_package_retaining_library_cache(
                    &config,
                    &input,
                    &faber_cli::package::faber_analysis_seams(),
                )
            };
            if measure_as_preflight {
                phase_counts::measure_preflight(analyze)
            } else {
                phase_counts::measure_prepare(analyze)
            }
            .map_err(diagnostics)?
        }
    };
    #[cfg(feature = "mir-clif")]
    radix::program::qualify::evaluate_emitter_initializers(&mut package, &config)
        .map_err(diagnostics)?;
    if !supports_rational {
        use radix::module::codegen::input::CodegenAnalysis;
        for node in package.nodes.values() {
            node.analysis
                .reject_rational_route(target, false)
                .map_err(emitter_plugin::rational_failure)?;
        }
    }
    let warning_replay_stderr = if package.diagnostics.is_empty() {
        Some(Vec::new())
    } else {
        let mut buf = String::new();
        let mut cacheable_warnings = true;
        for diagnostic in &package.diagnostics {
            let line = radix::module::diagnostics::render_plain(diagnostic);
            eprintln!("{line}");
            if diagnostic.is_error()
                || diagnostic.severity != radix::module::diagnostics::Severity::Warning
                || !diagnostic.fixes.is_empty()
            {
                cacheable_warnings = false;
            } else if cacheable_warnings {
                buf.push_str(&line);
                buf.push('\n');
            }
        }
        cacheable_warnings.then(|| buf.into_bytes())
    };
    for output in [build_output, browser_output].into_iter().flatten() {
        for node in package.nodes.values() {
            emitter_plugin::check_build_collision(output, &node.path)?;
            for binding in &node.expanded_library_imports {
                emitter_plugin::check_build_collision(output, &binding.module.interface_path)?;
            }
        }
    }
    let root = &package.spec.package_root;
    let relative = |path: &Path| -> Result<String, Failure> { relative_package_source(root, path) };
    let is_entryless_lib = || -> Result<bool, Failure> {
        if !(package.spec.manifest_backed && !package.spec.explicit_file_input) {
            return Ok(false);
        }
        let manifest =
            faber_cli::package::read_manifest(&root.join("faber.toml")).map_err(|diagnostic| {
                source_error(radix::module::diagnostics::render_plain(&diagnostic))
            })?;
        Ok(manifest.build.kind == "lib" && manifest.paths.entry.is_none())
    };
    let entry = match package.entry.as_ref() {
        Some(entry) => Some(relative(
            &package
                .nodes
                .get(entry)
                .ok_or_else(|| source_error("package entry is missing"))?
                .path,
        )?),
        None if allow_entryless => {
            if !is_entryless_lib()? {
                return Err(source_error("package has no entry module"));
            }
            None
        }
        None => return Err(source_error("package has no entry module")),
    };
    let manifest = if package.spec.manifest_backed {
        Some(
            std::fs::read_to_string(root.join("faber.toml"))
                .map_err(|e| source_error(format!("cannot read package manifest: {e}")))?,
        )
    } else {
        None
    };
    let local_selection = if carriage == PackageProviderCarriage::OmitLocalDocuments {
        Some(select_local_provider_edges(&package)?)
    } else {
        None
    };
    let mut modules = Vec::with_capacity(package.nodes.len());
    let mut artifacts = Vec::with_capacity(package.nodes.len());
    for (index, (id, node)) in package.nodes.iter().enumerate() {
        let source = relative(&node.path)?;
        let document = format!("module-{index}.fab");
        let mut imports = Vec::new();
        for (binding, target_id) in package.imports.local_edges(id) {
            let target_node = package
                .nodes
                .get(target_id)
                .ok_or_else(|| source_error("package import target is missing"))?;
            let target_source = relative(&target_node.path)?;
            imports.push(radix_hir_fhir::emitter_package::EmitterImport {
                binding: binding.clone(),
                source: target_source,
            });
        }
        let providers = node
            .expanded_library_imports
            .iter()
            .map(|binding| radix_hir_fhir::emitter_package::EmitterProvider {
                binding: binding.binding.clone(),
                selective: binding.selective,
                provider: binding.module.package.clone(),
                module: binding.module.module_path.clone(),
                visibility: match binding.visibility {
                    radix::module::syntax::Visibility::Private => "private".to_owned(),
                    radix::module::syntax::Visibility::Public => "public".to_owned(),
                },
            })
            .collect();
        let omitted: Option<BTreeSet<String>> = local_selection.as_ref().map(|selection| {
            selection
                .omittable_spellings(&source)
                .map(|spellings| spellings.keys().cloned().collect())
                .unwrap_or_default()
        });
        if phase_counts::is_active() {
            let filter = omitted.as_ref().filter(|set| !set.is_empty());
            let provider_snapshots =
                count_carried_provider_snapshots(&node.analysis.provider_units, filter);
            let omitted_count = omitted.as_ref().map_or(0, |set| set.len() as u64);
            phase_counts::record_hir_snapshot_encoded(provider_snapshots, omitted_count);
        }
        let artifact =
            radix::services::prepare_portable_hir_package_artifact_with_omitted_providers(
                &source,
                &node.analysis,
                &config,
                host_float_widen,
                omitted.as_ref(),
            )
            .map_err(diagnostics)?;
        if hir_canonical && !supports_rational {
            let reqs = radix_hir_fhir::compute_required_features(&artifact);
            radix_codegen_shared::emitter_operation::check_required_features(
                target,
                "hir",
                "canonical",
                radix_hir_fhir::CANONICAL_FORMAT_VERSION,
                &reqs,
                &[],
            )
            .map_err(|diag| Failure::coded(&diag))?;
        } else if !supports_rational {
            emitter_plugin::reject_hir_artifact_rational(&artifact, target)?;
        }
        modules.push(radix_hir_fhir::emitter_package::EmitterModule {
            source,
            segments: id.segments.clone(),
            document,
            imports,
            providers,
            module_digest: None,
            kind: "module".to_owned(),
            owner: None,
            unit_id: None,
        });
        artifacts.push(artifact);
    }
    let envelope = radix_hir_fhir::emitter_package::EmitterPackage {
        version: 1,
        manifest,
        entry,
        modules,
        device: None,
        test_focus: None,
    };
    envelope.validate().map_err(source_error)?;
    Ok((envelope, artifacts, warning_replay_stderr))
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(all(test, feature = "private-tests")), allow(dead_code))]
pub(super) fn prepare_with_options(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir: bool,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    carriage: PackageProviderCarriage,
    hir_layout: PackageHirLayout,
) -> Result<tempfile::TempDir, Failure> {
    prepare_with_options_and_preflight(
        input,
        library_home,
        hir,
        host_float_widen,
        mir,
        kir,
        build_output,
        browser_output,
        allow_entryless,
        target,
        supports_rational,
        carriage,
        hir_layout,
        None,
    )
}

/// Opt-out-only internal toggle used by cold-path ablation benchmarks (`#321`).
///
/// Default behavior is unchanged whenever the variable is unset or not `"1"`.
pub(super) fn internal_ablation_disabled(var: &str) -> bool {
    std::env::var_os(var).is_some_and(|value| value == "1")
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(all(test, feature = "private-tests")), allow(dead_code))]
pub(super) fn prepare_with_options_and_preflight(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir: bool,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    carriage: PackageProviderCarriage,
    hir_layout: PackageHirLayout,
    preflight_package: Option<AnalyzedPreflightPackage>,
) -> Result<tempfile::TempDir, Failure> {
    prepare_with_options_and_preflight_and_cache(
        input,
        library_home,
        hir,
        host_float_widen,
        mir,
        kir,
        build_output,
        browser_output,
        allow_entryless,
        target,
        supports_rational,
        carriage,
        hir_layout,
        preflight_package,
        #[cfg(feature = "hir-fhir")]
        None,
        #[cfg(feature = "hir-fhir")]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn prepare_with_options_and_cache(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir: bool,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    carriage: PackageProviderCarriage,
    hir_layout: PackageHirLayout,
    #[cfg(feature = "hir-fhir")] cache_capture: Option<
        &mut super::ir_cache_driver::PreparedCacheCapture,
    >,
) -> Result<tempfile::TempDir, Failure> {
    prepare_with_options_and_preflight_and_cache(
        input,
        library_home,
        hir,
        host_float_widen,
        mir,
        kir,
        build_output,
        browser_output,
        allow_entryless,
        target,
        supports_rational,
        carriage,
        hir_layout,
        None,
        #[cfg(feature = "hir-fhir")]
        cache_capture,
        #[cfg(feature = "hir-fhir")]
        None,
    )
}

/// Opt-in test-emission planning options for [`prepare_for_tests`].
#[derive(Debug, Clone, Copy, Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct TestEmissionPlanOptions {
    /// Explicit CLI/caller focus request (`only` / `solum`).
    pub(super) requested_focus: bool,
    /// Suppress automatic activation of package-wide focus from source `only` marks.
    pub(super) forbid_only: bool,
}

/// Stage a test-aware package transport directory and return the package-wide test plan.
///
/// Unlike [`prepare`], this analyzes via `analyze_package_for_tests_retaining_library_cache`,
/// partitions preflight reuse by `with_tests = true`, bypasses unproven IR-cache paths, emits
/// `kind`, `owner`, safe `unit_id`, and `test_focus` in `package.json`, and keeps `::test`
/// spellings strictly off all transport paths (retained in
/// [`radix::program::test_plan::TestUnitPlan::diagnostic_path`]).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn prepare_for_tests(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir: bool,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    carriage: PackageProviderCarriage,
    hir_layout: PackageHirLayout,
    test_options: TestEmissionPlanOptions,
) -> Result<
    (
        tempfile::TempDir,
        radix::program::test_plan::PackageTestPlan,
    ),
    Failure,
> {
    prepare_for_tests_with_preflight(
        input,
        library_home,
        hir,
        host_float_widen,
        mir,
        kir,
        build_output,
        browser_output,
        allow_entryless,
        target,
        supports_rational,
        carriage,
        hir_layout,
        None,
        test_options,
    )
}

/// Like [`prepare_for_tests`], reusing an analyzed test-mode preflight package when its
/// `with_tests`-partitioned [`PreflightPackageConfigKey`] matches.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_for_tests_with_preflight(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir: bool,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    carriage: PackageProviderCarriage,
    hir_layout: PackageHirLayout,
    preflight_package: Option<AnalyzedPreflightPackage>,
    test_options: TestEmissionPlanOptions,
) -> Result<
    (
        tempfile::TempDir,
        radix::program::test_plan::PackageTestPlan,
    ),
    Failure,
> {
    let stream_hir_only = cfg!(feature = "hir-fhir")
        && hir
        && !mir
        && kir.is_none()
        && !internal_ablation_disabled("FABER_INTERNAL_DISABLE_STREAM_STAGING");
    let (temp, plan) = prepare_with_options_inner(
        input,
        library_home,
        hir,
        host_float_widen,
        mir,
        kir,
        build_output,
        browser_output,
        allow_entryless,
        target,
        supports_rational,
        carriage,
        hir_layout,
        stream_hir_only,
        preflight_package,
        Some(test_options),
        #[cfg(feature = "hir-fhir")]
        None,
        #[cfg(feature = "hir-fhir")]
        None,
        #[cfg(feature = "hir-fhir")]
        &mut write_document_with_digest,
        #[cfg(not(feature = "hir-fhir"))]
        &mut write_document,
    )?;
    let plan = plan.ok_or_else(|| source_error("missing package test plan"))?;
    Ok((temp, plan))
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(any(test, feature = "hir-fhir", feature = "run")),
    allow(dead_code)
)]
pub(super) fn prepare_with_options_and_preflight_and_cache(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir: bool,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    carriage: PackageProviderCarriage,
    hir_layout: PackageHirLayout,
    preflight_package: Option<AnalyzedPreflightPackage>,
    #[cfg(feature = "hir-fhir")] cache_capture: Option<
        &mut super::ir_cache_driver::PreparedCacheCapture,
    >,
    #[cfg(feature = "hir-fhir")] transport_reuse: Option<
        &mut super::ir_cache_driver::TransportReuseSession,
    >,
) -> Result<tempfile::TempDir, Failure> {
    let stream_hir_only = cfg!(feature = "hir-fhir")
        && hir
        && !mir
        && kir.is_none()
        && !internal_ablation_disabled("FABER_INTERNAL_DISABLE_STREAM_STAGING");
    prepare_with_options_inner(
        input,
        library_home,
        hir,
        host_float_widen,
        mir,
        kir,
        build_output,
        browser_output,
        allow_entryless,
        target,
        supports_rational,
        carriage,
        hir_layout,
        stream_hir_only,
        preflight_package,
        None,
        #[cfg(feature = "hir-fhir")]
        cache_capture,
        #[cfg(feature = "hir-fhir")]
        transport_reuse,
        #[cfg(feature = "hir-fhir")]
        &mut write_document_with_digest,
        #[cfg(not(feature = "hir-fhir"))]
        &mut write_document,
    )
    .map(|(temp, _)| temp)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_with_strategy_and_writer(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir: bool,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    carriage: PackageProviderCarriage,
    hir_layout: PackageHirLayout,
    stream_hir_only: bool,
    write_doc: &mut dyn FnMut(&Path, &str, &[(Tier, String)]) -> Result<(), Failure>,
) -> Result<tempfile::TempDir, Failure> {
    prepare_with_options_inner(
        input,
        library_home,
        hir,
        host_float_widen,
        mir,
        kir,
        build_output,
        browser_output,
        allow_entryless,
        target,
        supports_rational,
        carriage,
        hir_layout,
        stream_hir_only,
        None,
        None,
        #[cfg(feature = "hir-fhir")]
        None,
        #[cfg(feature = "hir-fhir")]
        None,
        #[cfg(feature = "hir-fhir")]
        &mut |root, doc, tiers, _| {
            write_doc(root, doc, tiers)?;
            Ok(None)
        },
        #[cfg(not(feature = "hir-fhir"))]
        write_doc,
    )
    .map(|(temp, _)| temp)
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "hir-fhir"), allow(unused_variables))]
#[cfg_attr(
    not(any(test, feature = "hir-fhir", feature = "run")),
    allow(dead_code)
)]
fn prepare_with_options_inner(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir: bool,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    carriage: PackageProviderCarriage,
    hir_layout: PackageHirLayout,
    stream_hir_only: bool,
    preflight_package: Option<AnalyzedPreflightPackage>,
    test_options: Option<TestEmissionPlanOptions>,
    #[cfg(feature = "hir-fhir")] cache_capture: Option<
        &mut super::ir_cache_driver::PreparedCacheCapture,
    >,
    #[cfg(feature = "hir-fhir")] transport_reuse: Option<
        &mut super::ir_cache_driver::TransportReuseSession,
    >,
    #[cfg(feature = "hir-fhir")] write_doc: &mut dyn FnMut(
        &Path,
        &str,
        &[(Tier, String)],
        Option<radix::program::ir_cache::PayloadEncoding>,
    ) -> Result<
        Option<radix::program::ir_cache::PayloadDigest>,
        Failure,
    >,
    #[cfg(not(feature = "hir-fhir"))] write_doc: &mut dyn FnMut(
        &Path,
        &str,
        &[(Tier, String)],
    ) -> Result<(), Failure>,
) -> Result<
    (
        tempfile::TempDir,
        Option<radix::program::test_plan::PackageTestPlan>,
    ),
    Failure,
> {
    let input = faber_cli::package::absolutize_path(Path::new(input));
    let config = package_analysis_config(&input, library_home);
    let prepare_key = PreflightPackageConfigKey::from_config_for_mode(
        &input,
        &config,
        LocaleLoaderKind::EmbeddedProduct,
        false,
        test_options.is_some(),
    );
    faber_cli::package::discover_package(&input).map_err(|diagnostic| {
        let status = if diagnostic.issue() == Some("package_path_missing") {
            faber_cli::exit_status::NO_INPUT
        } else {
            faber_cli::exit_status::DATA_ERROR
        };
        Failure::new(
            status,
            radix::module::diagnostics::render_plain(&diagnostic),
        )
    })?;
    // Partition preflight reuse strictly on `with_tests` via `PreflightPackageConfigKey`;
    // explicitly bypass unproven IR-cache capture and transport reuse in test mode.
    #[cfg(feature = "hir-fhir")]
    let cache_capture = if test_options.is_some() {
        None
    } else {
        cache_capture
    };
    #[cfg(feature = "hir-fhir")]
    let mut transport_reuse = if test_options.is_some() {
        None
    } else {
        transport_reuse
    };
    #[cfg(feature = "hir-fhir")]
    let (
        mut package,
        library_cache,
        mut captured_frontend_skip,
        captured_comptime_reads,
        mut captured_template_deps,
    ) = if test_options.is_some() {
        match preflight_package {
            Some(reusable) if reusable.matches_key(&prepare_key) => {
                reusable.into_parts_with_captures()
            }
            Some(_) | None => {
                let (pkg, cache) = phase_counts::measure_prepare(|| {
                    radix::program::analyze::analyze_package_for_tests_retaining_library_cache(
                        &config,
                        &input,
                        None,
                        &faber_cli::package::faber_analysis_seams(),
                    )
                })
                .map_err(diagnostics)?;
                (pkg, cache, None, BTreeMap::new(), None)
            }
        }
    } else {
        match preflight_package {
            Some(reusable) if reusable.matches_key(&prepare_key) => {
                reusable.into_parts_with_captures()
            }
            Some(_) | None => {
                if cache_capture.is_some()
                    && let Some(pkg_id) =
                        super::ir_cache_driver::package_instance_id_for_input(&input)
                {
                    let policy_digest = cache_capture
                        .as_deref()
                        .and_then(|capture| capture.policy_digest.clone());
                    phase_counts::measure_prepare(|| {
                        radix::program::analyze::analyze_package_capturing_skip_comptime_and_template_deps(
                            &config,
                            &input,
                            &faber_cli::package::faber_analysis_seams(),
                            &pkg_id,
                            policy_digest,
                        )
                    })
                    .map_err(diagnostics)?
                } else {
                    let (pkg, cache) = phase_counts::measure_prepare(|| {
                        radix::program::analyze::analyze_package_retaining_library_cache(
                            &config,
                            &input,
                            &faber_cli::package::faber_analysis_seams(),
                        )
                    })
                    .map_err(diagnostics)?;
                    (pkg, cache, None, BTreeMap::new(), None)
                }
            }
        }
    };
    #[cfg(feature = "hir-fhir")]
    if cache_capture.is_some()
        && captured_template_deps.is_none()
        && let Some(pkg_id) = super::ir_cache_driver::package_instance_id_for_input(&input)
    {
        let policy_digest = cache_capture
            .as_deref()
            .and_then(|capture| capture.policy_digest.clone());
        captured_template_deps =
            super::ir_cache_driver::capture_template_deps(pkg_id, &package, policy_digest);
    }
    #[cfg(not(feature = "hir-fhir"))]
    let (mut package, library_cache) = if test_options.is_some() {
        match preflight_package {
            Some(reusable) if reusable.matches_key(&prepare_key) => reusable.into_parts(),
            Some(_) | None => phase_counts::measure_prepare(|| {
                radix::program::analyze::analyze_package_for_tests_retaining_library_cache(
                    &config,
                    &input,
                    None,
                    &faber_cli::package::faber_analysis_seams(),
                )
            })
            .map_err(diagnostics)?,
        }
    } else {
        match preflight_package {
            Some(reusable) if reusable.matches_key(&prepare_key) => reusable.into_parts(),
            Some(_) | None => phase_counts::measure_prepare(|| {
                radix::program::analyze::analyze_package_retaining_library_cache(
                    &config,
                    &input,
                    &faber_cli::package::faber_analysis_seams(),
                )
            })
            .map_err(diagnostics)?,
        }
    };
    #[cfg(feature = "mir-clif")]
    radix::program::qualify::evaluate_emitter_initializers(&mut package, &config)
        .map_err(diagnostics)?;
    if !supports_rational {
        use radix::module::codegen::input::CodegenAnalysis;
        for node in package.nodes.values() {
            node.analysis
                .reject_rational_route(target, false)
                .map_err(emitter_plugin::rational_failure)?;
        }
    }
    for diagnostic in &package.diagnostics {
        eprintln!("{}", radix::module::diagnostics::render_plain(diagnostic));
    }
    #[cfg(feature = "hir-fhir")]
    let error_count = package.diagnostics.iter().filter(|d| d.is_error()).count();
    #[cfg(feature = "hir-fhir")]
    let warning_count = package.diagnostics.iter().filter(|d| !d.is_error()).count();
    #[cfg(feature = "hir-fhir")]
    let captured_diagnostic_replay = if cache_capture.is_some()
        && error_count == 0
        && warning_count > 0
        && hir
        && !mir
        && kir.is_none()
    {
        let root = &package.spec.package_root;
        super::ir_cache_driver::capture_diagnostic_replay_record(&package, &config, |path| {
            relative_package_source(root, path)
        })
    } else {
        None
    };
    #[cfg(feature = "hir-fhir")]
    let captured_device_demand = if (cache_capture.is_some() || transport_reuse.is_some())
        && error_count == 0
        && hir
        && !mir
        && kir.is_none()
    {
        super::ir_cache_driver::capture_device_demand_if_applicable(&package, &config)
    } else {
        None
    };
    for output in [build_output, browser_output].into_iter().flatten() {
        for node in package.nodes.values() {
            emitter_plugin::check_build_collision(output, &node.path)?;
            for binding in &node.expanded_library_imports {
                emitter_plugin::check_build_collision(output, &binding.module.interface_path)?;
            }
        }
    }
    let root = &package.spec.package_root;
    let relative = |path: &Path| -> Result<String, Failure> { relative_package_source(root, path) };
    #[cfg(feature = "hir-fhir")]
    let mut captured_comptime_by_source: BTreeMap<
        String,
        radix::program::ir_cache::ComptimeReadManifest,
    > = captured_comptime_reads
        .into_iter()
        .map(|(logical, manifest)| (logical.source_path, manifest))
        .collect();
    #[cfg(feature = "hir-fhir")]
    if let Some(session) = transport_reuse.as_deref_mut() {
        session.attach_comptime_plan_if_relevant(
            &config,
            &package,
            &captured_comptime_by_source,
            |path| relative_package_source(root, path).ok(),
        );
        session.attach_device_demand_plan_if_relevant(
            &config,
            &package,
            captured_device_demand.as_ref(),
        );
    }
    let test_plan = test_options
        .map(|opts| {
            radix::program::test_plan::classify_and_plan_package_tests(
                &package,
                |path| relative(path).map_err(|failure| failure.message),
                opts.requested_focus,
                opts.forbid_only,
            )
            .map_err(source_error)
        })
        .transpose()?;
    let test_units_by_id = test_plan
        .as_ref()
        .map(radix::program::test_plan::PackageTestPlan::units_by_id);
    let test_sources_by_id = test_plan
        .as_ref()
        .map(radix::program::test_plan::PackageTestPlan::sources_by_id);
    let is_entryless_lib = || -> Result<bool, Failure> {
        if !(package.spec.manifest_backed && !package.spec.explicit_file_input) {
            return Ok(false);
        }
        let manifest =
            faber_cli::package::read_manifest(&root.join("faber.toml")).map_err(|diagnostic| {
                source_error(radix::module::diagnostics::render_plain(&diagnostic))
            })?;
        Ok(manifest.build.kind == "lib" && manifest.paths.entry.is_none())
    };
    let entry = if let Some(plan) = &test_plan {
        let entry_unit = package
            .entry
            .as_ref()
            .and_then(|entry_id| test_units_by_id.as_ref()?.get(entry_id).copied());
        match entry_unit {
            Some(unit) if unit.kind == radix::program::test_plan::TestUnitKind::Module => {
                Some(unit.source.clone())
            }
            Some(_) | None if allow_entryless => {
                if is_entryless_lib()? || plan.has_test_units() {
                    None
                } else {
                    return Err(source_error("package has no entry module"));
                }
            }
            Some(_) | None => return Err(source_error("package has no entry module")),
        }
    } else {
        match package.entry.as_ref() {
            Some(entry) => Some(relative(
                &package
                    .nodes
                    .get(entry)
                    .ok_or_else(|| source_error("package entry is missing"))?
                    .path,
            )?),
            None if allow_entryless => {
                if !is_entryless_lib()? {
                    return Err(source_error("package has no entry module"));
                }
                None
            }
            None => return Err(source_error("package has no entry module")),
        }
    };
    let manifest = if package.spec.manifest_backed {
        Some(
            std::fs::read_to_string(root.join("faber.toml"))
                .map_err(|e| source_error(format!("cannot read package manifest: {e}")))?,
        )
    } else {
        None
    };
    let bfab_mode = hir
        && matches!(
            hir_layout,
            PackageHirLayout::BfabV1 | PackageHirLayout::CanonicalBfabV1
        );
    if bfab_mode && (mir || kir.is_some()) {
        return Err(Failure::new(
            faber_cli::exit_status::UNAVAILABLE,
            "experimental BFAB package HIR transport requires an HIR-only route",
        ));
    }
    #[cfg(feature = "hir-fhir")]
    let local_selection =
        if (hir || !supports_rational) && carriage == PackageProviderCarriage::OmitLocalDocuments {
            Some(select_local_provider_edges_with_sources(
                &package,
                test_sources_by_id.as_ref(),
            )?)
        } else {
            None
        };
    // On the HIR-only package path, allocate the private staging directory before
    // encoding modules so each completed document can be written and dropped
    // immediately before preparing the next module.
    let mut temp = if stream_hir_only || bfab_mode {
        Some(tempfile::tempdir().map_err(|e| transport_error("create", e))?)
    } else {
        None
    };
    #[cfg(feature = "hir-fhir")]
    let mut captured_hir_validated = hir || !supports_rational;
    #[cfg(feature = "hir-fhir")]
    let capture_enabled = cache_capture.is_some();
    #[cfg(feature = "hir-fhir")]
    let expected_encoding = match hir_layout {
        PackageHirLayout::Compact | PackageHirLayout::CanonicalCompact => {
            radix::program::ir_cache::PayloadEncoding::CompactText
        }
        PackageHirLayout::Pretty
        | PackageHirLayout::BfabV1
        | PackageHirLayout::CanonicalPretty
        | PackageHirLayout::CanonicalBfabV1 => radix::program::ir_cache::PayloadEncoding::Text,
    };
    #[cfg(feature = "hir-fhir")]
    let mut captured_modules = Vec::new();
    #[cfg(feature = "hir-fhir")]
    let mut captured_local_links = Vec::new();
    #[cfg(feature = "hir-fhir")]
    let mut captured_observed_imports = Vec::new();
    let mut modules = Vec::with_capacity(package.nodes.len());
    let mut pending_bytes = PendingDocumentBytes::new();
    #[cfg(feature = "hir-fhir")]
    let disable_typed_rational =
        internal_ablation_disabled("FABER_INTERNAL_DISABLE_TYPED_RATIONAL");
    for (index, (id, node)) in package.nodes.iter().enumerate() {
        let source = match test_sources_by_id.as_ref().and_then(|map| map.get(id)) {
            Some(safe_source) => safe_source.clone(),
            None => relative(&node.path)?,
        };
        let document = if bfab_mode {
            format!("module-{index}.bfab")
        } else {
            format!("module-{index}.fab")
        };
        let mut imports = Vec::new();
        #[cfg(feature = "hir-fhir")]
        let mut local_edges_map = BTreeMap::new();
        #[cfg(feature = "hir-fhir")]
        let mut local_edges_ambiguous = false;
        for (binding, target) in package.imports.local_edges(id) {
            let target_node = package
                .nodes
                .get(target)
                .ok_or_else(|| source_error("package import target is missing"))?;
            let target_source = match test_sources_by_id.as_ref().and_then(|map| map.get(target)) {
                Some(safe_source) => safe_source.clone(),
                None => relative(&target_node.path)?,
            };
            #[cfg(feature = "hir-fhir")]
            if capture_enabled {
                captured_local_links.push((source.clone(), binding.clone(), target_source.clone()));
            }
            #[cfg(feature = "hir-fhir")]
            if let Some(prev) = local_edges_map.insert(binding.clone(), target_source.clone())
                && prev != target_source
            {
                local_edges_ambiguous = true;
            }
            imports.push(serde_json::json!({"binding": binding, "source": target_source}));
        }
        let providers = node
            .expanded_library_imports
            .iter()
            .map(|binding| {
                serde_json::json!({
                    "binding": binding.binding, "selective": binding.selective,
                    "provider": binding.module.package, "module": binding.module.module_path,
                    "visibility": match binding.visibility {
                        radix::module::syntax::Visibility::Private => "private",
                        radix::module::syntax::Visibility::Public => "public",
                    },
                })
            })
            .collect::<Vec<_>>();
        #[cfg(feature = "hir-fhir")]
        let persisted_providers: Vec<radix::program::ir_cache::PersistedProviderBinding> =
            if capture_enabled || transport_reuse.is_some() {
                node.expanded_library_imports
                    .iter()
                    .map(
                        |binding| radix::program::ir_cache::PersistedProviderBinding {
                            binding: binding.binding.clone(),
                            selective: binding.selective,
                            provider: binding.module.package.clone(),
                            module: binding.module.module_path.clone(),
                            visibility: match binding.visibility {
                                radix::module::syntax::Visibility::Private => "private".to_owned(),
                                radix::module::syntax::Visibility::Public => "public".to_owned(),
                            },
                        },
                    )
                    .collect()
            } else {
                Vec::new()
            };
        #[cfg(feature = "hir-fhir")]
        let mut module_expected_digest: Option<radix::program::ir_cache::PayloadDigest> = None;
        #[cfg(feature = "hir-fhir")]
        let warning_free = error_count == 0 && warning_count == 0;
        #[cfg(feature = "hir-fhir")]
        let mut module_transport_reuse = None;
        let mut tiers = Vec::new();
        #[cfg(feature = "hir-fhir")]
        if bfab_mode {
            let prepared = prepare_package_module_hir_bfab(
                &source,
                &node.analysis,
                &config,
                host_float_widen,
                local_selection.as_ref(),
                hir_layout.is_canonical(),
            )?;
            if hir_layout.is_canonical() && !supports_rational {
                let reqs = radix_hir_fhir::compute_required_features(&prepared.artifact);
                radix_codegen_shared::emitter_operation::check_required_features(
                    target,
                    "hir",
                    "canonical",
                    radix_hir_fhir::CANONICAL_FORMAT_VERSION,
                    &reqs,
                    &[],
                )
                .map_err(|diag| Failure::coded(&diag))?;
            } else if !supports_rational {
                emitter_plugin::reject_hir_artifact_rational(&prepared.artifact, target)?;
            }
            let doc_bytes = prepared.bytes.len();
            pending_bytes.push(doc_bytes);
            if let Some(staging) = temp.as_ref() {
                let write_result = write_bfab_document(staging.path(), &document, &prepared.bytes);
                drop(prepared);
                pending_bytes.release(doc_bytes);
                write_result?;
            }
        } else if hir || !supports_rational {
            let mut reused_from_cache = false;
            let omitted_spellings: Option<BTreeSet<String>> =
                if hir && warning_free && !local_edges_ambiguous && transport_reuse.is_some() {
                    Some(
                        local_selection
                            .as_ref()
                            .and_then(|sel| sel.omittable_spellings(&source))
                            .map(|spellings| spellings.keys().cloned().collect())
                            .unwrap_or_default(),
                    )
                } else {
                    None
                };
            let attempt_pre_encode_reuse = omitted_spellings.is_some()
                && transport_reuse.as_deref().is_some_and(|session| {
                    session.can_attempt_reuse_for_package(package.nodes.len())
                });
            if attempt_pre_encode_reuse
                && let Some(omitted_spellings) = omitted_spellings.as_ref()
                && let Some(session) = transport_reuse.as_deref_mut()
            {
                let evidence = session.compute_module_evidence(
                    &source,
                    &node.analysis,
                    omitted_spellings,
                    local_edges_map.clone(),
                    persisted_providers.clone(),
                );
                if let Some(evidence) = evidence {
                    if let Some(staging) = temp.as_ref()
                        && let Some(reused_bytes) =
                            session.try_reuse_module(warning_free, &source, &evidence)
                    {
                        let doc_bytes = reused_bytes.len();
                        pending_bytes.push(doc_bytes);
                        let write_result =
                            std::fs::write(staging.path().join(&document), &reused_bytes)
                                .map_err(|e| transport_error("write", e));
                        pending_bytes.release(doc_bytes);
                        write_result?;
                        if capture_enabled {
                            module_expected_digest =
                                Some(radix::program::ir_cache::PayloadDigest::compute(
                                    &reused_bytes,
                                    expected_encoding,
                                ));
                        }
                        phase_counts::record_document_write(doc_bytes);
                        phase_counts::record_ir_cache_transport_reused();
                        reused_from_cache = true;
                    }
                    module_transport_reuse = Some(evidence);
                }
            }
            if !reused_from_cache {
                let prepared_text = {
                    let needs_single_pass_digests = module_transport_reuse.is_none()
                        && omitted_spellings.is_some()
                        && matches!(
                            hir_layout,
                            PackageHirLayout::Pretty | PackageHirLayout::Compact
                        );
                    let prepared = if needs_single_pass_digests
                        && let Some(omitted_ref) = omitted_spellings.as_ref()
                    {
                        if phase_counts::is_active() {
                            let filter = (!omitted_ref.is_empty()).then_some(omitted_ref);
                            let provider_snapshots = count_carried_provider_snapshots(
                                &node.analysis.provider_units,
                                filter,
                            );
                            phase_counts::record_hir_snapshot_encoded(
                                provider_snapshots,
                                omitted_ref.len() as u64,
                            );
                        }
                        let with_digests =
                            radix::services::prepare_portable_hir_package_document_with_wire_digests(
                                &source,
                                &node.analysis,
                                &config,
                                host_float_widen,
                                (!omitted_ref.is_empty()).then_some(omitted_ref),
                                matches!(hir_layout, PackageHirLayout::Compact),
                            )
                            .map_err(diagnostics)?;
                        if let Some(session) = transport_reuse.as_deref() {
                            module_transport_reuse = session
                                .build_module_evidence_from_wire_digests(
                                    &source,
                                    omitted_ref,
                                    local_edges_map,
                                    persisted_providers.clone(),
                                    &with_digests.own_unit_digest,
                                    &with_digests.retained_provider_closure_digest,
                                );
                        }
                        with_digests.document
                    } else {
                        prepare_package_module_hir_with_layout(
                            &source,
                            &node.analysis,
                            &config,
                            host_float_widen,
                            local_selection.as_ref(),
                            hir_layout,
                        )?
                    };
                    if hir_layout.is_canonical() && !supports_rational {
                        let reqs = radix_hir_fhir::compute_required_features(&prepared.artifact);
                        radix_codegen_shared::emitter_operation::check_required_features(
                            target,
                            "hir",
                            "canonical",
                            radix_hir_fhir::CANONICAL_FORMAT_VERSION,
                            &reqs,
                            &[],
                        )
                        .map_err(|diag| Failure::coded(&diag))?;
                    } else if !supports_rational {
                        if disable_typed_rational {
                            emitter_plugin::reject_document_rational(
                                Tier::Hir,
                                &prepared.text,
                                target,
                            )?;
                        } else {
                            emitter_plugin::reject_hir_artifact_rational(
                                &prepared.artifact,
                                target,
                            )?;
                        }
                    } else if capture_enabled {
                        phase_counts::record_hir_artifact_validation();
                        radix_hir_fhir::validate_hir_artifact(&prepared.artifact).map_err(
                            |error| {
                                Failure::new(
                                    faber_cli::exit_status::DATA_ERROR,
                                    format!("invalid HIR document: {error:?}"),
                                )
                            },
                        )?;
                    }
                    if hir { Some(prepared.text) } else { None }
                    // `prepared.artifact` is dropped here before writing or moving on.
                };
                if let Some(text) = prepared_text {
                    let doc_bytes = text.len();
                    pending_bytes.push(doc_bytes);
                    if let Some(staging) = temp.as_ref() {
                        let single_tier = [(Tier::Hir, text)];
                        let write_result = write_doc(
                            staging.path(),
                            &document,
                            &single_tier,
                            capture_enabled.then_some(expected_encoding),
                        );
                        drop(single_tier);
                        pending_bytes.release(doc_bytes);
                        module_expected_digest = write_result?;
                    } else {
                        tiers.push((Tier::Hir, text));
                    }
                }
            }
        } else if capture_enabled {
            captured_hir_validated = false;
        }
        #[cfg(not(feature = "hir-fhir"))]
        if hir {
            return Err(Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                "HIR preparation is unavailable",
            ));
        }
        #[cfg(feature = "hir-fhir")]
        let expose_module_digests = transport_reuse
            .as_deref()
            .is_some_and(super::ir_cache_driver::TransportReuseSession::expose_module_digests);
        #[cfg(feature = "hir-fhir")]
        let module_digest = if expose_module_digests {
            module_transport_reuse
                .as_ref()
                .and_then(radix::program::ir_cache::TransportReuseEvidence::verified_digest)
                .map(|digest| digest.as_str().to_owned())
        } else {
            None
        };
        #[cfg(feature = "hir-fhir")]
        if capture_enabled {
            collect_observed_hir_imports(
                &node.path,
                &node.analysis,
                &mut captured_observed_imports,
            );
            captured_modules.push(super::ir_cache_driver::CapturedModuleDocument {
                source: source.clone(),
                segments: id.segments.clone(),
                document: document.clone(),
                expected_digest: module_expected_digest,
                providers: persisted_providers,
                transport_reuse: module_transport_reuse,
                frontend_skip: captured_frontend_skip
                    .as_mut()
                    .and_then(|pkg| pkg.modules.remove(&source)),
                comptime_reads: captured_comptime_by_source.remove(&source),
            });
        }
        let mut record = serde_json::json!({
            "source": source, "segments": id.segments,
            "document": document, "imports": imports, "providers": providers,
        });
        if let Some(unit_plan) = test_units_by_id
            .as_ref()
            .and_then(|map| map.get(id).copied())
        {
            record["kind"] = serde_json::json!(unit_plan.kind.as_str());
            if let Some(owner) = &unit_plan.owner {
                record["owner"] = serde_json::json!(owner);
            }
            if unit_plan.kind != radix::program::test_plan::TestUnitKind::Module {
                record["unit_id"] = serde_json::json!(unit_plan.unit_id);
            }
        }
        #[cfg(feature = "hir-fhir")]
        if let Some(digest) = module_digest {
            record["module_digest"] = serde_json::json!(digest);
        }
        modules.push(ModuleDocument {
            #[cfg(feature = "run")]
            path: node.path.clone(),
            record,
            name: document,
            tiers,
        });
    }

    #[cfg(feature = "hir-fhir")]
    let captured_spec_and_meta = if cache_capture.is_some() {
        let (package_name, package_version, package_kind, edition) = if package.spec.manifest_backed
        {
            let parsed =
                faber_cli::package::read_manifest(&package.spec.package_root.join("faber.toml"))
                    .map_err(|diagnostic| {
                        source_error(radix::module::diagnostics::render_plain(&diagnostic))
                    })?;
            (
                parsed.package.name,
                parsed.package.version,
                Some(parsed.build.kind),
                parsed.package.edition,
            )
        } else {
            let name = package
                .spec
                .package_root
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .filter(|name| !name.is_empty())
                .unwrap_or("package")
                .to_owned();
            (name, "0.1.0".to_owned(), None, "balbus".to_owned())
        };
        Some((
            package.spec.clone(),
            package_name,
            package_version,
            package_kind,
            edition,
        ))
    } else {
        None
    };
    let temp = match temp.take() {
        Some(temp) => temp,
        None => tempfile::tempdir().map_err(|e| transport_error("create", e))?,
    };
    #[cfg(feature = "run")]
    let mir_providers = mir
        .then(|| {
            phase_counts::record_mir_package_prepared();
            let mir =
                radix::program::mir::prepare_external_mir_package(package, &config, library_cache)
                    .map_err(diagnostics)?;
            for diagnostic in &mir.diagnostics {
                eprintln!("{}", radix::module::diagnostics::render_plain(diagnostic));
            }
            add_mir_documents(
                temp.path(),
                &mut modules,
                mir,
                target,
                supports_rational,
                &mut pending_bytes,
            )
        })
        .transpose()?;
    #[cfg(not(feature = "run"))]
    let mir_providers: Option<Vec<serde_json::Value>> = {
        drop(library_cache);
        if mir {
            return Err(Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                "package MIR preparation is unavailable",
            ));
        }
        None
    };
    let mut module_records = Vec::with_capacity(modules.len());
    for (index, module) in modules.into_iter().enumerate() {
        if !stream_hir_only && !bfab_mode {
            let tier_bytes: usize = module.tiers.iter().map(|(_, text)| text.len()).sum();
            #[cfg(feature = "hir-fhir")]
            let write_result = write_doc(
                temp.path(),
                &module.name,
                &module.tiers,
                capture_enabled.then_some(expected_encoding),
            );
            #[cfg(not(feature = "hir-fhir"))]
            let write_result = write_doc(temp.path(), &module.name, &module.tiers);
            drop(module.tiers);
            pending_bytes.release(tier_bytes);
            #[cfg(feature = "hir-fhir")]
            {
                let digest = write_result?;
                if capture_enabled && let Some(captured) = captured_modules.get_mut(index) {
                    captured.expected_digest = digest;
                }
            }
            #[cfg(not(feature = "hir-fhir"))]
            write_result?;
        }
        module_records.push(module.record);
    }
    let device = if let Some(kir) = kir {
        write_document(temp.path(), "device.fab", &[(Tier::Kir, kir)])?;
        Some("device.fab")
    } else {
        None
    };
    let mut metadata = serde_json::json!({"version": 1, "manifest": manifest,
        "entry": entry, "modules": module_records, "device": device});
    if let Some(plan) = &test_plan {
        metadata["test_focus"] = serde_json::json!({
            "focused": plan.focused,
            "focused_units": plan.focused_units,
            "total_cases": plan.total_cases,
            "focused_cases": plan.focused_cases,
        });
    }
    if bfab_mode {
        metadata["hir_encoding"] = serde_json::json!("bfab");
        metadata["hir_bfab_version"] = serde_json::json!(radix_sexp::bfab::FORMAT_VERSION);
    }
    if let Some(providers) = mir_providers {
        metadata["mir_providers"] = providers.into();
    }
    write_validated_package_manifest(temp.path(), &metadata)?;
    #[cfg(feature = "hir-fhir")]
    if let (Some(capture), Some((spec, package_name, package_version, package_kind, edition))) =
        (cache_capture, captured_spec_and_meta)
    {
        capture.spec = spec;
        capture.package_name = package_name;
        capture.package_version = package_version;
        capture.package_kind = package_kind;
        capture.edition = edition;
        capture.manifest_toml = manifest;
        capture.entry = entry;
        capture.error_count = error_count;
        capture.warning_count = warning_count;
        capture.hir_validated = captured_hir_validated;
        capture.rational_checked = !supports_rational;
        capture.observed_imports = captured_observed_imports;
        capture.modules = captured_modules;
        capture.local_links = captured_local_links;
        capture.config = config;
        capture.frontend_skip_library_facts = captured_frontend_skip.map(|pkg| pkg.library_facts);
        capture.diagnostic_replay = captured_diagnostic_replay;
        capture.template_deps = captured_template_deps;
        capture.device_demand = captured_device_demand;
    }
    Ok((temp, test_plan))
}

/// Stage a package transport directory from a verified [`PinnedFrontendSkip`] (`#339`).
///
/// Only freshly analyzed modules carry `AnalyzedModule` and undergo HIR encoding. Skipped modules
/// forward their cryptographically verified cached `.fab` bytes directly from the pinned cache
/// generation alongside freshly computed `package.json` metadata and links.
#[cfg(feature = "hir-fhir")]
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_from_incremental_package(
    frontend_skip: &super::ir_cache_driver::PinnedFrontendSkip,
    host_float_widen: bool,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
    hir_layout: PackageHirLayout,
    expose_module_digests: bool,
    mut cache_capture: Option<&mut super::ir_cache_driver::PreparedCacheCapture>,
    mut transport_reuse: Option<&mut super::ir_cache_driver::TransportReuseSession>,
) -> Result<tempfile::TempDir, Failure> {
    use radix::program::analyze::IncrementalPackageNode;
    use radix::program::ir_cache::read_reusable_module_blob;

    let incremental = &frontend_skip.incremental;
    let root = &incremental.spec.package_root;
    let relative = |path: &Path| -> Result<String, Failure> { relative_package_source(root, path) };

    let mut module_sources = BTreeMap::new();
    let mut node_paths = BTreeMap::new();
    for (id, node) in &incremental.nodes {
        let path = match node {
            IncrementalPackageNode::Analyzed(analyzed) => &analyzed.path,
            IncrementalPackageNode::Skipped(skipped)
            | IncrementalPackageNode::ReloadedLazy(skipped) => &skipped.path,
        };
        let source = relative(path)?;
        module_sources.insert(id, source);
        node_paths.insert(id, path);
    }
    let mut source_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for source in module_sources.values() {
        *source_counts.entry(source.as_str()).or_default() += 1;
    }

    let entry = match incremental.entry.as_ref() {
        Some(entry_id) => Some(
            module_sources
                .get(entry_id)
                .cloned()
                .ok_or_else(|| source_error("package entry is missing"))?,
        ),
        None if allow_entryless
            && incremental.spec.manifest_backed
            && !incremental.spec.explicit_file_input =>
        {
            None
        }
        None => return Err(source_error("package has no entry module")),
    };
    let manifest = if incremental.spec.manifest_backed {
        Some(
            std::fs::read_to_string(root.join("faber.toml"))
                .map_err(|e| source_error(format!("cannot read package manifest: {e}")))?,
        )
    } else {
        None
    };

    let temp = tempfile::tempdir().map_err(|e| transport_error("create", e))?;
    let capture_enabled = cache_capture.is_some();
    let expected_encoding = match hir_layout {
        PackageHirLayout::Compact | PackageHirLayout::CanonicalCompact => {
            radix::program::ir_cache::PayloadEncoding::CompactText
        }
        PackageHirLayout::Pretty
        | PackageHirLayout::BfabV1
        | PackageHirLayout::CanonicalPretty
        | PackageHirLayout::CanonicalBfabV1 => radix::program::ir_cache::PayloadEncoding::Text,
    };
    let mut captured_modules = Vec::with_capacity(incremental.nodes.len());
    let mut captured_local_links = Vec::new();
    let mut captured_observed_imports = Vec::new();
    let mut module_records = Vec::with_capacity(incremental.nodes.len());
    let mut pending_bytes = PendingDocumentBytes::new();
    let disable_typed_rational =
        internal_ablation_disabled("FABER_INTERNAL_DISABLE_TYPED_RATIONAL");

    for (index, (id, node)) in incremental.nodes.iter().enumerate() {
        let source = module_sources
            .get(id)
            .cloned()
            .ok_or_else(|| source_error("package module source is missing"))?;
        let document = format!("module-{index}.fab");
        let mut imports = Vec::new();
        let mut local_edges_map = BTreeMap::new();
        let mut local_edges_ambiguous = false;
        for (binding, target_id) in incremental.imports.local_edges(id) {
            let target_source = module_sources
                .get(target_id)
                .ok_or_else(|| source_error("package import target is missing"))?
                .clone();
            if capture_enabled {
                captured_local_links.push((source.clone(), binding.clone(), target_source.clone()));
            }
            if let Some(prev) = local_edges_map.insert(binding.clone(), target_source.clone())
                && prev != target_source
            {
                local_edges_ambiguous = true;
            }
            imports.push(serde_json::json!({"binding": binding, "source": target_source}));
        }

        let expanded_libs = match node {
            IncrementalPackageNode::Analyzed(analyzed) => &analyzed.expanded_library_imports,
            IncrementalPackageNode::Skipped(skipped)
            | IncrementalPackageNode::ReloadedLazy(skipped) => &skipped.expanded_library_imports,
        };
        let providers: Vec<serde_json::Value> = expanded_libs
            .iter()
            .map(|binding| {
                serde_json::json!({
                    "binding": binding.binding, "selective": binding.selective,
                    "provider": binding.module.package, "module": binding.module.module_path,
                    "visibility": match binding.visibility {
                        radix::module::syntax::Visibility::Private => "private",
                        radix::module::syntax::Visibility::Public => "public",
                    },
                })
            })
            .collect();
        let persisted_providers: Vec<radix::program::ir_cache::PersistedProviderBinding> =
            if capture_enabled || transport_reuse.is_some() {
                expanded_libs
                    .iter()
                    .map(
                        |binding| radix::program::ir_cache::PersistedProviderBinding {
                            binding: binding.binding.clone(),
                            selective: binding.selective,
                            provider: binding.module.package.clone(),
                            module: binding.module.module_path.clone(),
                            visibility: match binding.visibility {
                                radix::module::syntax::Visibility::Private => "private".to_owned(),
                                radix::module::syntax::Visibility::Public => "public".to_owned(),
                            },
                        },
                    )
                    .collect()
            } else {
                Vec::new()
            };

        let module_digest = match node {
            IncrementalPackageNode::Skipped(skipped)
            | IncrementalPackageNode::ReloadedLazy(skipped) => {
                let bytes =
                    read_reusable_module_blob(&frontend_skip.pinned, &skipped.artifact, &source)
                        .map_err(|err| source_error(format!("cached blob invalid: {err}")))?;
                if bytes.len() as u64 != skipped.artifact.payload_digest.byte_len {
                    return Err(source_error(format!(
                        "cached blob byte length mismatch for `{source}`"
                    )));
                }
                let doc_bytes = bytes.len();
                pending_bytes.push(doc_bytes);
                let write_result = std::fs::write(temp.path().join(&document), &bytes)
                    .map_err(|e| transport_error("write", e));
                pending_bytes.release(doc_bytes);
                write_result?;
                phase_counts::record_document_write(doc_bytes);
                phase_counts::record_ir_cache_transport_reused();

                let digest = if expose_module_digests {
                    skipped
                        .transport_reuse
                        .verified_digest()
                        .map(|digest| digest.as_str().to_owned())
                } else {
                    None
                };

                if capture_enabled {
                    if skipped.artifact.payload_digest.encoding != expected_encoding {
                        return Err(source_error(format!(
                            "cached blob encoding mismatch for `{source}`"
                        )));
                    }
                    collect_observed_imports_from_contract(
                        &skipped.path,
                        &skipped.evidence.import_contract,
                        &mut captured_observed_imports,
                    );
                    captured_modules.push(super::ir_cache_driver::CapturedModuleDocument {
                        source: source.clone(),
                        segments: id.segments.clone(),
                        document: document.clone(),
                        expected_digest: Some(skipped.artifact.payload_digest.clone()),
                        providers: persisted_providers,
                        transport_reuse: Some(skipped.transport_reuse.clone()),
                        frontend_skip: Some(skipped.evidence.clone()),
                        comptime_reads: None,
                    });
                }
                digest
            }
            IncrementalPackageNode::Analyzed(analyzed) => {
                let omitted = omitted_spellings_for_analyzed_node(
                    &source,
                    id,
                    analyzed,
                    &incremental.imports,
                    &module_sources,
                    &source_counts,
                );
                let mut module_transport_reuse = None;
                if !local_edges_ambiguous && let Some(session) = transport_reuse.as_deref_mut() {
                    module_transport_reuse = session.compute_module_evidence(
                        &source,
                        &analyzed.analysis,
                        &omitted,
                        local_edges_map,
                        persisted_providers.clone(),
                    );
                }

                let prepared_text = {
                    if phase_counts::is_active() {
                        let provider_snapshots = count_carried_provider_snapshots(
                            &analyzed.analysis.provider_units,
                            Some(&omitted),
                        );
                        phase_counts::record_hir_snapshot_encoded(
                            provider_snapshots,
                            omitted.len() as u64,
                        );
                    }
                    let prepared = match hir_layout {
                        PackageHirLayout::Pretty => {
                            radix::services::prepare_portable_hir_package_document_with_omitted_providers(
                                &source,
                                &analyzed.analysis,
                                &frontend_skip.config,
                                host_float_widen,
                                &omitted,
                            )
                        }
                        PackageHirLayout::Compact => {
                            radix::services::prepare_portable_hir_package_document_with_omitted_providers_compact(
                                &source,
                                &analyzed.analysis,
                                &frontend_skip.config,
                                host_float_widen,
                                &omitted,
                            )
                        }
                        PackageHirLayout::BfabV1
                        | PackageHirLayout::CanonicalPretty
                        | PackageHirLayout::CanonicalCompact
                        | PackageHirLayout::CanonicalBfabV1 => {
                            return Err(source_error(
                                "BFAB v1 / canonical format 1 is unsupported with legacy frontend skip",
                            ));
                        }
                    }
                    .map_err(diagnostics)?;

                    if hir_layout.is_canonical() && !supports_rational {
                        let reqs = radix_hir_fhir::compute_required_features(&prepared.artifact);
                        radix_codegen_shared::emitter_operation::check_required_features(
                            target,
                            "hir",
                            "canonical",
                            radix_hir_fhir::CANONICAL_FORMAT_VERSION,
                            &reqs,
                            &[],
                        )
                        .map_err(|diag| Failure::coded(&diag))?;
                    } else if !supports_rational {
                        if disable_typed_rational {
                            emitter_plugin::reject_document_rational(
                                Tier::Hir,
                                &prepared.text,
                                target,
                            )?;
                        } else {
                            emitter_plugin::reject_hir_artifact_rational(
                                &prepared.artifact,
                                target,
                            )?;
                        }
                    } else if capture_enabled {
                        phase_counts::record_hir_artifact_validation();
                        radix_hir_fhir::validate_hir_artifact(&prepared.artifact).map_err(
                            |error| {
                                Failure::new(
                                    faber_cli::exit_status::DATA_ERROR,
                                    format!("invalid HIR document: {error:?}"),
                                )
                            },
                        )?;
                    }
                    prepared.text
                };

                let doc_bytes = prepared_text.len();
                pending_bytes.push(doc_bytes);
                let single_tier = [(Tier::Hir, prepared_text)];
                let write_result = write_document_with_digest(
                    temp.path(),
                    &document,
                    &single_tier,
                    capture_enabled.then_some(expected_encoding),
                );
                drop(single_tier);
                pending_bytes.release(doc_bytes);
                let expected_digest = write_result?;

                let digest = if expose_module_digests {
                    module_transport_reuse
                        .as_ref()
                        .and_then(radix::program::ir_cache::TransportReuseEvidence::verified_digest)
                        .map(|digest| digest.as_str().to_owned())
                } else {
                    None
                };

                if capture_enabled {
                    collect_observed_hir_imports(
                        &analyzed.path,
                        &analyzed.analysis,
                        &mut captured_observed_imports,
                    );
                    captured_modules.push(super::ir_cache_driver::CapturedModuleDocument {
                        source: source.clone(),
                        segments: id.segments.clone(),
                        document: document.clone(),
                        expected_digest,
                        providers: persisted_providers,
                        transport_reuse: module_transport_reuse,
                        frontend_skip: incremental.fresh_evidence.get(&analyzed.path).cloned(),
                        comptime_reads: None,
                    });
                }
                digest
            }
        };

        let mut record = serde_json::json!({
            "source": source, "segments": id.segments,
            "document": document, "imports": imports, "providers": providers,
        });
        if let Some(digest) = module_digest {
            record["module_digest"] = serde_json::json!(digest);
        }
        module_records.push(record);
    }

    let metadata = serde_json::json!({
        "version": 1,
        "manifest": manifest,
        "entry": entry,
        "modules": module_records,
        "device": serde_json::Value::Null,
    });
    write_validated_package_manifest(temp.path(), &metadata)?;

    if let Some(capture) = cache_capture.as_deref_mut() {
        capture.spec = incremental.spec.clone();
        capture.package_name = frontend_skip.package_name.clone();
        capture.package_version = frontend_skip.package_version.clone();
        capture.package_kind = frontend_skip.package_kind.clone();
        capture.edition = frontend_skip.edition.clone();
        capture.manifest_toml = manifest;
        capture.entry = entry;
        capture.error_count = 0;
        let replayed_warning_count = frontend_skip
            .diagnostic_replay
            .as_ref()
            .map_or(0, |record| record.warning_count() + record.info_count());
        capture.warning_count = replayed_warning_count;
        capture.hir_validated = true;
        capture.rational_checked = !supports_rational;
        capture.observed_imports = captured_observed_imports;
        capture.modules = captured_modules;
        capture.local_links = captured_local_links;
        capture.config = frontend_skip.config.clone();
        capture.frontend_skip_library_facts = Some(incremental.library_facts.clone());
        capture.diagnostic_replay = frontend_skip.diagnostic_replay.clone();
        capture.template_deps = frontend_skip.template_deps.clone();
    }
    Ok(temp)
}

#[cfg(feature = "hir-fhir")]
pub(super) fn omitted_spellings_for_analyzed_node(
    importer: &str,
    id: &radix::program::analyze::ModuleId,
    node: &radix::program::analyze::AnalyzedProgramNode,
    imports: &radix::program::analyze::ModuleGraph,
    module_sources: &BTreeMap<&radix::program::analyze::ModuleId, String>,
    source_counts: &BTreeMap<&str, usize>,
) -> BTreeSet<String> {
    let importer_ambiguous = source_counts.get(importer).copied().unwrap_or(0) != 1;
    let binding_targets = index_local_binding_targets(imports.local_edges(id));
    let mut library_coords: Option<BTreeSet<(&str, String)>> = None;
    let mut candidates: BTreeMap<&str, CandidateTarget<'_>> = BTreeMap::new();
    for item in &node.analysis.hir.items {
        let radix::module::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        let import_path = node.analysis.interner.resolve(import.path);
        let candidate = if importer_ambiguous {
            CandidateTarget::Retained(RetainedProviderReason::Ambiguous)
        } else {
            resolve_hir_import_candidate(
                import,
                &node.analysis.interner,
                import_path,
                &binding_targets,
                module_sources,
                source_counts,
                &mut library_coords,
                &node.expanded_library_imports,
            )
        };
        match candidates.remove(import_path) {
            Some(prev) => {
                candidates.insert(import_path, prev.merge(candidate));
            }
            None => {
                candidates.insert(import_path, candidate);
            }
        }
    }
    let mut omitted = BTreeSet::new();
    for (import_path, candidate) in candidates {
        if matches!(
            node.analysis.provider_units.get(import_path),
            Some(radix::module::driver::CarriedProviderUnit::Unit(_))
        ) && matches!(candidate, CandidateTarget::Unique(_))
        {
            omitted.insert(import_path.to_owned());
        }
    }
    omitted
}

#[cfg(feature = "hir-fhir")]
pub(super) fn collect_observed_imports_from_contract(
    from_file: &Path,
    contract: &radix::program::ir_cache::ResolvedImportContract,
    out: &mut Vec<radix::program::ir_cache::ObservedImport>,
) {
    use radix::program::ir_cache::{
        ContractEdgeOrigin, ImportBindingForm, ImportBindingKind, ObservedImport,
    };
    for binding in contract.namespace_bindings.values() {
        if binding.origin != ContractEdgeOrigin::DirectImport {
            continue;
        }
        if matches!(binding.binding_form, ImportBindingForm::Selective { .. }) {
            continue;
        }
        out.push(ObservedImport {
            from_file: from_file.to_path_buf(),
            specifier: binding.specifier.clone(),
            alias: binding.contract_key.clone(),
            import_kind: ImportBindingKind::Named,
        });
    }
    for sel in &contract.selective_imports {
        if sel.origin != ContractEdgeOrigin::DirectImport {
            continue;
        }
        out.push(ObservedImport {
            from_file: from_file.to_path_buf(),
            specifier: sel.specifier.clone(),
            alias: String::new(),
            import_kind: ImportBindingKind::Selective,
        });
    }
}

#[cfg(feature = "hir-fhir")]
pub(super) fn collect_observed_hir_imports(
    from_file: &Path,
    analysis: &radix::module::driver::AnalyzedModule,
    out: &mut Vec<radix::program::ir_cache::ObservedImport>,
) {
    use radix::program::ir_cache::{ImportBindingKind, ObservedImport};
    for item in &analysis.hir.items {
        let radix::module::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        let specifier = analysis.interner.resolve(import.path).to_owned();
        if import.selective {
            out.push(ObservedImport {
                from_file: from_file.to_path_buf(),
                specifier,
                alias: String::new(),
                import_kind: ImportBindingKind::Selective,
            });
            continue;
        }
        for binding in &import.items {
            let visible = binding.alias.unwrap_or(binding.name);
            out.push(ObservedImport {
                from_file: from_file.to_path_buf(),
                specifier: specifier.clone(),
                alias: analysis.interner.resolve(visible).to_owned(),
                import_kind: ImportBindingKind::Named,
            });
        }
    }
}

fn write_validated_package_manifest(
    root: &Path,
    metadata: &serde_json::Value,
) -> Result<(), Failure> {
    let manifest_json =
        super::pass_package_transport::validate_and_serialize_package_manifest(metadata)
            .map_err(source_error)?;
    std::fs::write(root.join("package.json"), &manifest_json)
        .map_err(|e| transport_error("write", e))?;
    phase_counts::record_manifest_write(manifest_json.len());
    Ok(())
}

fn transport_error(operation: &str, error: std::io::Error) -> Failure {
    Failure::new(
        faber_cli::exit_status::CANT_CREATE,
        format!("cannot {operation} package transport: {error}"),
    )
}

fn write_document(root: &Path, document: &str, tiers: &[(Tier, String)]) -> Result<(), Failure> {
    let text = emitter_plugin::bundle(tiers).map_err(Failure::from)?;
    std::fs::write(root.join(document), &text).map_err(|e| transport_error("write", e))?;
    phase_counts::record_document_write(text.len());
    Ok(())
}

#[cfg(feature = "hir-fhir")]
fn write_document_with_digest(
    root: &Path,
    document: &str,
    tiers: &[(Tier, String)],
    digest_encoding: Option<radix::program::ir_cache::PayloadEncoding>,
) -> Result<Option<radix::program::ir_cache::PayloadDigest>, Failure> {
    let text = emitter_plugin::bundle(tiers).map_err(Failure::from)?;
    let digest = digest_encoding.map(|encoding| {
        radix::program::ir_cache::PayloadDigest::compute(text.as_bytes(), encoding)
    });
    std::fs::write(root.join(document), &text).map_err(|e| transport_error("write", e))?;
    phase_counts::record_document_write(text.len());
    Ok(digest)
}

#[cfg(feature = "hir-fhir")]
fn write_bfab_document(root: &Path, document: &str, bytes: &[u8]) -> Result<(), Failure> {
    if !bytes.starts_with(radix_sexp::bfab::MAGIC) {
        return Err(source_error("refusing to write non-BFAB payload as .bfab"));
    }
    std::fs::write(root.join(document), bytes).map_err(|e| transport_error("write", e))?;
    phase_counts::record_document_write(bytes.len());
    Ok(())
}

#[cfg(feature = "run")]
fn add_mir_documents(
    root: &Path,
    modules: &mut [ModuleDocument],
    mir: radix::program::mir::ExternalMirPackage,
    target: &str,
    supports_rational: bool,
    pending_bytes: &mut PendingDocumentBytes,
) -> Result<Vec<serde_json::Value>, Failure> {
    use std::collections::BTreeMap;
    let radix::program::mir::ExternalMirPackage {
        modules: mut mir_modules,
        providers,
        ..
    } = mir;
    if !supports_rational {
        for unit in mir_modules
            .values()
            .chain(providers.values().map(|provider| &provider.unit))
        {
            emitter_plugin::reject_document_rational(
                Tier::Mir,
                &format!("+++ sexp mir\n{}\n", unit.text),
                target,
            )?;
        }
    }
    let names = modules
        .iter()
        .map(|module| (module.path.clone(), module.name.clone()))
        .chain(
            providers
                .keys()
                .enumerate()
                .map(|(index, path)| (path.clone(), format!("provider-{index}.fab"))),
        )
        .collect::<BTreeMap<_, _>>();
    let target_document = |path: &Path| {
        names
            .get(path)
            .ok_or_else(|| source_error("package MIR link target is missing"))
    };
    let nominal_records = |unit: &radix::program::mir::ExternalMirUnit| {
        unit.nominals
            .iter()
            .map(|(definition, link)| {
                Ok((
                    definition.to_string(),
                    serde_json::json!({
                        "document": target_document(&link.path)?, "definition": link.definition,
                    }),
                ))
            })
            .collect::<Result<serde_json::Map<_, _>, Failure>>()
    };
    let link_records = |unit: &radix::program::mir::ExternalMirUnit| {
        unit.links.iter().map(|(definition, link)| {
            Ok((definition.to_string(), serde_json::json!({
                "document": target_document(&link.path)?, "definition": link.definition, "function": link.function,
            })))
        }).collect::<Result<serde_json::Map<_, _>, Failure>>()
    };
    for module in modules {
        let unit = mir_modules
            .remove(&module.path)
            .ok_or_else(|| source_error("package module MIR is missing"))?;
        module.record["mir_links"] = link_records(&unit)?.into();
        module.record["mir_nominals"] = nominal_records(&unit)?.into();
        let mir_text = format!("+++ sexp mir\n{}\n", unit.text);
        pending_bytes.push(mir_text.len());
        module.tiers.push((Tier::Mir, mir_text));
    }
    let mut records = Vec::new();
    for (path, provider) in providers {
        let document = target_document(&path)?;
        let links = link_records(&provider.unit)?;
        write_document(
            root,
            document,
            &[(Tier::Mir, format!("+++ sexp mir\n{}\n", provider.unit.text))],
        )?;
        records.push(
            serde_json::json!({"provider": provider.provider, "module": provider.segments,
            "document": document, "mir_links": links, "mir_nominals": nominal_records(&provider.unit)?}),
        );
    }
    Ok(records)
}
