//! Thin LSP projection over [`radix_ide::DocumentIndex`] and per-workspace
//! semantic summary caching backed by `radix_program_cache::ir_cache`.
//!
//! Converts protocol-neutral byte spans, outline trees, and hover cards into
//! UTF-16 LSP [`DocumentSymbol`], [`Hover`], and [`Location`] values, and
//! tracks location-free [`SemanticInterfaceDigest`] entries so body-only edits
//! skip re-analyzing unaffected modules via `frontend_skip` and
//! `plan_invalidation`.

use crate::position::{LineIndex, range_for_text_span};
use crate::protocol::{
    DocumentSymbol, Hover, Location, LspDiagnostic, MarkupContent, Position, SymbolKind,
};
use radix_ide::{OutlineSymbol, SymbolKind as IdeSymbolKind, normalize_workspace_path};
use radix_module::diagnostics::Edition;
use radix_module::driver::{
    AnalyzeRequest, Config, FileFrontmatter, Session, analyze_source, peel_raw_source,
};
use radix_module::lexer::{LexOptions, lex_with_options};
use radix_module::parser::{ParseOptions, parse_with_options};
use radix_module::program::interface_snapshot::{
    ExportIdentityContext, extract_file_interface_with_identity,
};
use radix_module::program::{prepare_program_module, program_export_surface, program_region_name};
use radix_module::syntax::{StmtKind, Visibility};
use radix_program_cache::ir_cache::{
    ContractAccessSeam, DeclarationSummary, DigestFreshness, INVALIDATION_PLAN_SCHEMA_VERSION,
    ImportContractEligibility, InvalidationPlan, LogicalModuleId, PackageInstanceId,
    PackagePlanSnapshot, ProviderCarriageMode, ResolvedDependencyEdge, SemanticInterfaceDigest,
    Sha256Hex, SummaryEligibility, UnitKind, UnitSnapshot, UnprovableFreshnessReason,
    compute_non_device_semantic_digest, has_hir_comptime_or_kernel, has_hir_param_defaults,
    logical_module_id_for_source, plan_invalidation, summary_has_generic_or_default,
};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

/// LSP-facing wrapper around a [`radix_ide::DocumentIndex`] snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentIndex {
    inner: radix_ide::DocumentIndex,
    symbols: Vec<DocumentSymbol>,
}

impl DocumentIndex {
    /// Wrap a protocol-neutral [`radix_ide::DocumentIndex`] and pre-project its
    /// outline tree into UTF-16 LSP [`DocumentSymbol`] records.
    #[must_use]
    pub fn from_ide(raw_source: &str, inner: radix_ide::DocumentIndex) -> Self {
        let line_index = LineIndex::new(raw_source);
        let symbols = inner
            .outline_symbols()
            .iter()
            .map(|sym| convert_outline_symbol(&line_index, sym))
            .collect();
        Self { inner, symbols }
    }

    /// Return hierarchical document symbols for `textDocument/documentSymbol`.
    #[must_use]
    pub fn document_symbols(&self) -> &[DocumentSymbol] {
        &self.symbols
    }

    /// Borrow the underlying protocol-neutral [`radix_ide::DocumentIndex`].
    #[must_use]
    pub(crate) fn inner(&self) -> &radix_ide::DocumentIndex {
        &self.inner
    }

    /// Resolve `textDocument/hover` at `position` against `raw_source`.
    #[must_use]
    pub fn hover(&self, raw_source: &str, position: Position) -> Option<Hover> {
        let line_index = LineIndex::new(raw_source);
        let raw_byte = line_index.byte_at_position(position)?;
        let info = self.inner.hover_at_byte(raw_byte)?;
        Some(Hover {
            contents: MarkupContent {
                kind: "markdown".to_owned(),
                value: info.markdown,
            },
            range: Some(range_for_text_span(&line_index, info.span)),
        })
    }

    /// Resolve single-file `textDocument/definition` at `position`.
    #[must_use]
    pub fn definition(&self, uri: &str, raw_source: &str, position: Position) -> Option<Location> {
        let line_index = LineIndex::new(raw_source);
        let raw_byte = line_index.byte_at_position(position)?;
        let span = self.inner.definition_at_byte(raw_byte)?;
        Some(Location {
            uri: uri.to_owned(),
            range: range_for_text_span(&line_index, span),
        })
    }

    /// Resolve single-file `textDocument/references` at `position`.
    #[must_use]
    pub fn references(
        &self,
        uri: &str,
        raw_source: &str,
        position: Position,
        include_declaration: bool,
    ) -> Vec<Location> {
        let line_index = LineIndex::new(raw_source);
        let Some(raw_byte) = line_index.byte_at_position(position) else {
            return Vec::new();
        };
        self.inner
            .references_at_byte(raw_byte, include_declaration)
            .into_iter()
            .map(|span| Location {
                uri: uri.to_owned(),
                range: range_for_text_span(&line_index, span),
            })
            .collect()
    }
}

fn convert_outline_symbol(line_index: &LineIndex<'_>, sym: &OutlineSymbol) -> DocumentSymbol {
    DocumentSymbol {
        name: sym.name.clone(),
        detail: sym.detail.clone(),
        kind: convert_symbol_kind(sym.kind),
        range: range_for_text_span(line_index, sym.full_span),
        selection_range: range_for_text_span(line_index, sym.selection_span),
        children: sym
            .children
            .iter()
            .map(|child| convert_outline_symbol(line_index, child))
            .collect(),
    }
}

pub(crate) const fn convert_symbol_kind(kind: IdeSymbolKind) -> SymbolKind {
    match kind {
        IdeSymbolKind::Module => SymbolKind::Module,
        IdeSymbolKind::Class => SymbolKind::Class,
        IdeSymbolKind::Method => SymbolKind::Method,
        IdeSymbolKind::Field => SymbolKind::Field,
        IdeSymbolKind::Enum => SymbolKind::Enum,
        IdeSymbolKind::Interface => SymbolKind::Interface,
        IdeSymbolKind::Function => SymbolKind::Function,
        IdeSymbolKind::Variable => SymbolKind::Variable,
        IdeSymbolKind::Constant => SymbolKind::Constant,
        IdeSymbolKind::Struct => SymbolKind::Struct,
        IdeSymbolKind::EnumMember => SymbolKind::EnumMember,
        IdeSymbolKind::TypeParameter => SymbolKind::TypeParameter,
    }
}

/// Measurable cache activity recorded across workspace edits.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkspaceCacheMetrics {
    /// Cumulative number of module analyses executed.
    pub reanalyzed_modules: u64,
    /// Cumulative number of unaffected modules skipped via `frontend_skip` and `plan_invalidation`.
    pub skipped_modules: u64,
    /// Cumulative number of fail-closed fallbacks due to unprovable summaries, errors, or cycles.
    pub full_fallbacks: u64,
    /// Cumulative number of edits where a dirty module's provable semantic digest matched baseline.
    pub digest_hits: u64,
    /// Cumulative number of edits where a dirty module's semantic digest changed or was unprovable.
    pub digest_misses: u64,
    /// URIs re-analyzed during the most recent workspace update.
    pub last_reanalyzed_uris: Vec<String>,
    /// URIs skipped during the most recent workspace update.
    pub last_skipped_uris: Vec<String>,
    /// Most recent invalidation plan emitted by `radix_program_cache::ir_cache::plan_invalidation`.
    pub last_plan: Option<InvalidationPlan>,
}

/// Per-module cached declaration summary, location-free semantic digest, and fail-closed flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedModuleSummary {
    /// Client document URI.
    pub uri: String,
    /// Normalized filesystem path.
    pub path: PathBuf,
    /// Canonical logical module identity inside the workspace cache package.
    pub logical_id: LogicalModuleId,
    /// SHA-256 digest of the raw document text.
    pub source_sha256: Sha256Hex,
    /// Sorted public/internal export names observed when the summary was extracted.
    pub export_names: Vec<String>,
    /// Owned reloadable declaration summary, when extraction succeeded.
    pub summary: Option<DeclarationSummary>,
    /// Location-free fail-closed semantic freshness verdict.
    pub semantic_freshness: DigestFreshness,
    /// Eligibility status fed to `plan_invalidation` (stripped only for verified non-device subset).
    pub summary_eligibility: SummaryEligibility,
    /// Canonical digest of this module's import contract and frontmatter metadata (`None` fails closed).
    pub import_contract_digest: Option<Sha256Hex>,
    /// Import contract eligibility (`None` or `Unsupported` fails closed).
    pub import_contract_eligibility: Option<ImportContractEligibility>,
    /// Resolved direct local dependency edges (`binding -> logical module`).
    pub local_deps: BTreeMap<String, LogicalModuleId>,
    /// Normalized filesystem paths for resolved direct dependencies.
    pub local_dep_paths: BTreeMap<String, PathBuf>,
    /// Whether the analyzed document carried any error or warning diagnostics.
    pub has_errors_or_warnings: bool,
    /// Whether the module contains `@ nucleum` / device kernels.
    pub has_device_kernels: bool,
    /// Whether the module carries `@ nucleum` metadata or device regions.
    pub has_nucleum_items: bool,
    /// Whether the module contains `comptime` / `praefixum` expressions.
    pub has_comptime: bool,
    /// Whether the module exports generics, defaults, constants, or field-walk templates.
    pub has_generic_or_default_decl: bool,
    /// Whether the module declares CLI program metadata.
    pub has_cli_metadata: bool,
    /// Whether the module is a `.proba` / test-section root.
    pub is_test_root: bool,
    /// Latest LSP diagnostics associated with this cached module snapshot.
    pub cached_diagnostics: Vec<LspDiagnostic>,
    /// Latest LSP document index associated with this cached module snapshot.
    pub cached_index: Option<DocumentIndex>,
}

impl CachedModuleSummary {
    /// Return the verified location-free semantic digest, if provable.
    #[must_use]
    pub const fn semantic_digest(&self) -> Option<&SemanticInterfaceDigest> {
        self.semantic_freshness.digest()
    }

    /// Return `true` only when this entry is clean, eligible, and carries a provable digest.
    #[must_use]
    pub const fn is_provable(&self) -> bool {
        !self.has_errors_or_warnings
            && self.semantic_freshness.is_provable()
            && self.summary_eligibility.is_self_contained()
            && self.import_contract_digest.is_some()
    }

    fn to_unit_snapshot(&self) -> UnitSnapshot {
        let mut dependencies: Vec<ResolvedDependencyEdge> = self
            .local_deps
            .iter()
            .map(|(binding, target)| ResolvedDependencyEdge {
                binding: binding.clone(),
                target: target.clone(),
                access_seam: ContractAccessSeam::SamePackage,
                embedded_payload: false,
            })
            .collect();
        dependencies.sort();
        dependencies.dedup();

        UnitSnapshot {
            module: self.logical_id.clone(),
            kind: UnitKind::LocalModule,
            source_digest: Some(self.source_sha256.clone()),
            semantic_freshness: self.semantic_freshness.clone(),
            summary_eligibility: self.summary_eligibility.clone(),
            import_contract_digest: self.import_contract_digest.clone(),
            import_contract_eligibility: self.import_contract_eligibility.clone(),
            portable_hir_import_digests: None,
            dependencies,
            unknown_body_reads: Vec::new(),
            comptime_reads: None,
            export_names: self.export_names.clone(),
            namespace_exports: BTreeMap::new(),
            space_bodies_digest: None,
        }
    }
}

/// In-memory per-workspace cache of [`DeclarationSummary`] and [`SemanticInterfaceDigest`]
/// entries driving fail-closed incremental LSP re-analysis.
#[derive(Debug, Clone)]
pub struct WorkspaceSemanticCache {
    package: PackageInstanceId,
    root: Option<PathBuf>,
    entries: BTreeMap<PathBuf, CachedModuleSummary>,
    metrics: WorkspaceCacheMetrics,
}

impl Default for WorkspaceSemanticCache {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkspaceSemanticCache {
    /// Create an empty workspace semantic cache.
    #[must_use]
    pub fn new() -> Self {
        let package = PackageInstanceId {
            name: "workspace".to_owned(),
            version: "0.0.0".to_owned(),
            source_id: "lsp:memory".to_owned(),
        };
        Self {
            package,
            root: None,
            entries: BTreeMap::new(),
            metrics: WorkspaceCacheMetrics::default(),
        }
    }

    /// Record a workspace root directory used to compute normalized logical module IDs.
    ///
    /// Clears cached entries if the package identity changes so unrelated roots never alias.
    pub fn set_root(&mut self, root: PathBuf) {
        let normalized = normalize_workspace_path(&root);
        let source_id = format!("lsp:root:{}", normalized.to_string_lossy());
        if self.root.as_deref() == Some(normalized.as_path()) && self.package.source_id == source_id
        {
            return;
        }
        if let Ok(pkg) = PackageInstanceId::new("workspace", "0.0.0", source_id) {
            self.package = pkg;
            self.root = Some(normalized);
            self.entries.clear();
        }
    }

    /// Borrow cumulative and latest-edit cache metrics.
    #[must_use]
    pub const fn metrics(&self) -> &WorkspaceCacheMetrics {
        &self.metrics
    }

    /// Borrow mutable cache metrics (used by [`crate::server::Server`]).
    pub(crate) const fn metrics_mut(&mut self) -> &mut WorkspaceCacheMetrics {
        &mut self.metrics
    }

    /// Borrow the cached summary entry for `path`, if present.
    #[must_use]
    pub fn entry(&self, path: &Path) -> Option<&CachedModuleSummary> {
        self.entries.get(&normalize_workspace_path(path))
    }

    /// Borrow all cached entries keyed by normalized filesystem path.
    #[must_use]
    pub const fn entries(&self) -> &BTreeMap<PathBuf, CachedModuleSummary> {
        &self.entries
    }

    /// Insert or replace the cached summary for a module.
    pub fn insert(&mut self, entry: CachedModuleSummary) {
        self.entries.insert(entry.path.clone(), entry);
    }

    /// Remove a closed document from the cache.
    pub fn remove(&mut self, path: &Path) -> Option<CachedModuleSummary> {
        self.entries.remove(&normalize_workspace_path(path))
    }

    /// Find all cached paths that directly depend on `target_path`.
    #[must_use]
    pub fn direct_dependents(&self, target_path: &Path) -> Vec<PathBuf> {
        let normalized = normalize_workspace_path(target_path);
        self.entries
            .iter()
            .filter(|(_, entry)| {
                entry
                    .local_dep_paths
                    .values()
                    .any(|dep_path| dep_path == &normalized)
            })
            .map(|(path, _)| path.clone())
            .collect()
    }

    /// Derive a validated [`LogicalModuleId`] for `path`, returning `None` if it cannot be
    /// normalized safely.
    #[must_use]
    pub fn logical_id_for_path(&self, path: &Path) -> Option<LogicalModuleId> {
        let normalized = normalize_workspace_path(path);
        let rel = if let Some(root) = &self.root
            && let Ok(stripped) = normalized.strip_prefix(root)
        {
            relative_posix_string(stripped)
        } else {
            relative_posix_string(&normalized)
        }?;
        logical_module_id_for_source(&self.package, &rel).ok()
    }

    /// Build a [`PackagePlanSnapshot`] from `entries`.
    #[must_use]
    pub fn snapshot_from_entries(
        &self,
        entries: &BTreeMap<PathBuf, CachedModuleSummary>,
    ) -> PackagePlanSnapshot {
        let units = entries
            .values()
            .map(|entry| (entry.logical_id.clone(), entry.to_unit_snapshot()))
            .collect();
        PackagePlanSnapshot {
            schema_version: INVALIDATION_PLAN_SCHEMA_VERSION,
            package: self.package.clone(),
            carriage_mode: ProviderCarriageMode::OmitCarried,
            policy_fingerprint_digest: None,
            input_fingerprint: None,
            units,
            cycle_errors: Vec::new(),
            unsupported_package_seams: Vec::new(),
        }
    }

    /// Plan frontend invalidation between `baseline` and `current` using
    /// [`radix_program_cache::ir_cache::plan_invalidation`].
    #[must_use]
    pub fn plan(
        &self,
        baseline: &BTreeMap<PathBuf, CachedModuleSummary>,
        current: &BTreeMap<PathBuf, CachedModuleSummary>,
    ) -> InvalidationPlan {
        let base_snap = self.snapshot_from_entries(baseline);
        let cur_snap = self.snapshot_from_entries(current);
        plan_invalidation(Some(&base_snap), &cur_snap)
    }

    /// Extract a fail-closed [`CachedModuleSummary`] for one analyzed open document.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    #[must_use]
    pub fn extract_module_summary(
        &self,
        path: &Path,
        uri: &str,
        text: &str,
        compiler_config: &Config,
        overlays: &BTreeMap<PathBuf, String>,
        diagnostics: &[LspDiagnostic],
        index: Option<&DocumentIndex>,
    ) -> CachedModuleSummary {
        let normalized_path = normalize_workspace_path(path);
        let source_sha256 = Sha256Hex::of_bytes(text.as_bytes());
        let has_errors_or_warnings = !diagnostics.is_empty();
        let is_test_root = normalized_path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext == "proba")
            || index.is_some_and(|idx| idx.inner().has_test_section());

        let logical_id = self
            .logical_id_for_path(&normalized_path)
            .unwrap_or_else(|| LogicalModuleId {
                package: self.package.clone(),
                source_path: format!("__invalid__/{}", source_sha256.as_str()),
            });

        let (local_deps, local_dep_paths) = self.collect_local_deps(index);

        let mut entry = CachedModuleSummary {
            uri: uri.to_owned(),
            path: normalized_path.clone(),
            logical_id: logical_id.clone(),
            source_sha256,
            export_names: Vec::new(),
            summary: None,
            semantic_freshness: DigestFreshness::Unprovable(
                UnprovableFreshnessReason::InvalidSummary {
                    detail: "summary not yet computed".to_owned(),
                },
            ),
            summary_eligibility: SummaryEligibility::SelfContained,
            import_contract_digest: None,
            import_contract_eligibility: None,
            local_deps,
            local_dep_paths,
            has_errors_or_warnings,
            has_device_kernels: false,
            has_nucleum_items: false,
            has_comptime: false,
            has_generic_or_default_decl: false,
            has_cli_metadata: false,
            is_test_root,
            cached_diagnostics: diagnostics.to_vec(),
            cached_index: index.cloned(),
        };

        if self.logical_id_for_path(&normalized_path).is_none() {
            entry.semantic_freshness = unprovable("unnormalizable module path");
            return entry;
        }
        if has_errors_or_warnings {
            entry.semantic_freshness = unprovable("warning-bearing or error-bearing document");
            return entry;
        }
        if is_test_root {
            entry.semantic_freshness = unprovable("test root or dual-section document");
            return entry;
        }

        let name = normalized_path.display().to_string();
        let Ok(peeled) = peel_raw_source(&name, text) else {
            entry.semantic_freshness = unprovable("frontmatter peeling failed");
            return entry;
        };
        if !peeled.has_program || peeled.test.is_some() || !peeled.warnings.is_empty() {
            entry.semantic_freshness = unprovable("non-ordinary document sections");
            return entry;
        }
        if peeled
            .frontmatter
            .as_ref()
            .and_then(FileFrontmatter::routes_result)
            .is_some()
        {
            entry.semantic_freshness = unprovable("frontmatter routes present");
            return entry;
        }

        let mut config = compiler_config.clone();
        if !overlays.is_empty() {
            config = config.with_source_overlay(overlays.clone());
        }
        let session = Session::new(config);
        let Ok(prepared) = prepare_program_module(&normalized_path, text, &session) else {
            entry.semantic_freshness = unprovable("import contract preparation failed");
            return entry;
        };

        let edition = match peeled
            .frontmatter
            .as_ref()
            .and_then(FileFrontmatter::edition_result)
        {
            None => prepared.session.config.edition,
            Some(Ok(raw)) => match Edition::parse(raw) {
                Some(ed) => ed,
                None => {
                    entry.semantic_freshness = unprovable("unsupported edition in frontmatter");
                    return entry;
                }
            },
            Some(Err(())) => {
                entry.semantic_freshness = unprovable("invalid edition in frontmatter");
                return entry;
            }
        };
        let declared_locale = peeled
            .frontmatter
            .as_ref()
            .and_then(FileFrontmatter::locale);

        let pack = match prepared.session.config.locale_pack.clone() {
            Some(pack) => Some(pack),
            None => match radix_module::driver::default_code_pack(&prepared.session.config) {
                Ok(pack) => Some(pack),
                Err(_) => {
                    entry.semantic_freshness = unprovable("default locale pack unavailable");
                    return entry;
                }
            },
        };
        let lex_result = lex_with_options(
            peeled.body,
            pack.as_ref()
                .map(|p| p as &dyn radix_module::lexer::KeywordPack),
            LexOptions { edition },
        );
        if !lex_result.success() {
            entry.semantic_freshness = unprovable("lex errors during summary extraction");
            return entry;
        }
        let parse_result = parse_with_options(
            lex_result,
            ParseOptions {
                allow_bodyless_functions: false,
                edition,
            },
        );
        if !parse_result.success() {
            entry.semantic_freshness = unprovable("parse errors during summary extraction");
            return entry;
        }
        let Some(program) = parse_result.program else {
            entry.semantic_freshness = unprovable("missing parsed program");
            return entry;
        };
        let interner = parse_result.interner;
        let has_public_reexport = program.statements.iter().any(|stmt| {
            matches!(
                &stmt.kind,
                StmtKind::Import(decl) if decl.visibility == Visibility::Public
            )
        });
        if has_public_reexport {
            entry.semantic_freshness = unprovable("public import re-export requires full analysis");
            return entry;
        }
        let mut export_names: Vec<String> = program_export_surface(&program, &interner)
            .into_keys()
            .collect();
        export_names.sort();
        export_names.dedup();
        let region_name = program_region_name(&program, &interner);

        let analyzed = match analyze_source(
            &prepared.session,
            &name,
            text,
            AnalyzeRequest {
                cli_program: None,
                contract: prepared.contract,
            },
        ) {
            Ok(module) => module,
            Err(_) => {
                entry.has_errors_or_warnings = true;
                entry.semantic_freshness = unprovable("semantic analysis failed");
                return entry;
            }
        };
        if !analyzed.diagnostics.is_empty() {
            entry.has_errors_or_warnings = true;
            entry.semantic_freshness = unprovable("analysis emitted diagnostics");
            return entry;
        }

        let (has_comptime, has_hir_kernel) = has_hir_comptime_or_kernel(&analyzed.hir);
        let has_param_defaults = has_hir_param_defaults(&analyzed.hir);
        let has_device_kernels = has_hir_kernel || !analyzed.kernel_requirements.kernels.is_empty();
        let has_nucleum_items =
            has_device_kernels || !analyzed.kernel_requirements.regions.is_empty();
        let has_cli_metadata = analyzed.cli_program.is_some();

        entry.export_names.clone_from(&export_names);
        entry.has_comptime = has_comptime;
        entry.has_device_kernels = has_device_kernels;
        entry.has_nucleum_items = has_nucleum_items;
        entry.has_cli_metadata = has_cli_metadata;

        if has_cli_metadata {
            entry.semantic_freshness = unprovable("CLI program metadata present");
            return entry;
        }

        let export_identity = ExportIdentityContext {
            provider: "lsp".to_owned(),
            package: Some(self.package.source_id.clone()),
            module_path: logical_id
                .source_path
                .split('/')
                .map(str::to_owned)
                .collect(),
        };
        let Ok(file_interface) = extract_file_interface_with_identity(
            &analyzed,
            &export_names,
            &name,
            Some(&export_identity),
        ) else {
            entry.semantic_freshness = unprovable("file interface extraction failed");
            return entry;
        };
        let Ok(summary) = DeclarationSummary::from_file_interface(logical_id, &file_interface)
        else {
            entry.semantic_freshness = unprovable("declaration summary construction failed");
            return entry;
        };

        let has_generic_or_default_decl =
            has_param_defaults || summary_has_generic_or_default(&summary);
        entry.has_generic_or_default_decl = has_generic_or_default_decl;
        entry.summary_eligibility = summary.eligibility.clone();

        let digest_result = compute_non_device_semantic_digest(
            &summary,
            has_device_kernels,
            has_nucleum_items,
            has_comptime,
            has_generic_or_default_decl,
        );
        entry.summary = Some(summary);

        match digest_result {
            Ok(digest) => {
                entry.semantic_freshness = DigestFreshness::Provable(digest);
                entry.summary_eligibility = SummaryEligibility::SelfContained;
                entry.import_contract_digest = Some(compute_import_contract_digest(
                    region_name.as_deref(),
                    declared_locale,
                    edition,
                    &export_names,
                    &entry.local_deps,
                ));
                entry.import_contract_eligibility = Some(ImportContractEligibility::Eligible);
            }
            Err(reason) => {
                entry.semantic_freshness = unprovable(reason.to_string());
            }
        }
        entry
    }

    fn collect_local_deps(
        &self,
        index: Option<&DocumentIndex>,
    ) -> (BTreeMap<String, LogicalModuleId>, BTreeMap<String, PathBuf>) {
        let mut deps = BTreeMap::new();
        let mut dep_paths = BTreeMap::new();
        let Some(index) = index else {
            return (deps, dep_paths);
        };
        // Deduplicate aliases (e.g. `"math"` and `"./math"`) by canonicalized target path,
        // keeping the first sorted key for each unique dependency target.
        let mut seen_targets = BTreeMap::<PathBuf, String>::new();
        for (binding, target_path) in index.inner().resolved_imports() {
            let norm_target = normalize_workspace_path(target_path);
            if seen_targets.contains_key(&norm_target) {
                continue;
            }
            if let Some(target_id) = self.logical_id_for_path(&norm_target) {
                seen_targets.insert(norm_target.clone(), binding.clone());
                deps.insert(binding.clone(), target_id);
                dep_paths.insert(binding.clone(), norm_target);
            }
        }
        (deps, dep_paths)
    }
}

fn unprovable(detail: impl Into<String>) -> DigestFreshness {
    DigestFreshness::Unprovable(UnprovableFreshnessReason::InvalidSummary {
        detail: detail.into(),
    })
}

fn relative_posix_string(path: &Path) -> Option<String> {
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => {
                let text = part.to_str()?;
                if text.is_empty() || text.contains('\0') {
                    return None;
                }
                parts.push(text);
            }
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
            Component::ParentDir => {
                parts.pop()?;
            }
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}

fn compute_import_contract_digest(
    region_name: Option<&str>,
    locale: Option<&str>,
    edition: Edition,
    export_names: &[String],
    local_deps: &BTreeMap<String, LogicalModuleId>,
) -> Sha256Hex {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"faber.lsp.import-contract.v1\0");
    push_opt_str(&mut buf, region_name);
    push_opt_str(&mut buf, locale);
    push_str(&mut buf, &format!("{edition:?}"));
    buf.extend_from_slice(&(export_names.len() as u64).to_be_bytes());
    for name in export_names {
        push_str(&mut buf, name);
    }
    buf.extend_from_slice(&(local_deps.len() as u64).to_be_bytes());
    for (binding, target) in local_deps {
        push_str(&mut buf, binding);
        push_str(&mut buf, &target.package.name);
        push_str(&mut buf, &target.package.version);
        push_str(&mut buf, &target.package.source_id);
        push_str(&mut buf, &target.source_path);
    }
    Sha256Hex::of_bytes(&buf)
}

fn push_opt_str(buf: &mut Vec<u8>, value: Option<&str>) {
    match value {
        Some(text) => {
            buf.push(1);
            push_str(buf, text);
        }
        None => buf.push(0),
    }
}

fn push_str(buf: &mut Vec<u8>, value: &str) {
    buf.extend_from_slice(&(value.len() as u64).to_be_bytes());
    buf.extend_from_slice(value.as_bytes());
}
