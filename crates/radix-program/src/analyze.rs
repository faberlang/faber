//! Package source graphs and cross-module contracts over the single-module compiler.
//!
//! Path-based entry points discover a `PackageSpec` and prepare reader/library policy through
//! [`AnalysisSeams`]; spec-based entry points accept those inputs already prepared. Loading
//! produces parsed [`PackageFile`]s with default import names, resolved library bindings, and
//! file-local reader packs. Analysis orders local providers before importers, builds each
//! `ModuleImportContract`, and delegates semantic analysis and target qualification to the
//! `radix_module` driver. Parsing, typechecking, and backend emission are not reimplemented here.
//!
//! Callers supply normalized absolute paths and keep source, manifest, lock, library, and locale
//! data stable for the run; helpers do not make relative inputs absolute. Path keys use lexical
//! normalization, not filesystem identity. Each parsed body must retain its interner and source
//! offsets; each [`AnalyzedModule`] must retain its own HIR, type/symbol arenas, resolver, and side
//! tables. Parsed visibility surfaces are available before analysis, but typed file interfaces
//! are published in dependency order only after provider analysis succeeds. They carry portable
//! facts, not interchangeable arena-local IDs.
//!
//! Successful analysis returns an [`AnalyzedProgram`] with one node per loaded local module, local
//! and library import edges, entry/test roots, extracted interfaces, retained non-error
//! diagnostics, static routes, and the prepared resolver. Non-entry nodes have no executable HIR
//! entry block. This is not linked MIR or proof of backend availability. Artifact planning lives in
//! [`crate::artifact_plan`], output assembly in [`crate::emit`], and feature-enabled package MIR
//! preparation in `mir::driver`. [`crate::discovery`] owns source layout; [`crate::import_graph`]
//! owns import resolution, cycle checks, and CLI mount planning.
//!
//! Setup/loading failures return diagnostics without partial files or a program. During analysis,
//! failed providers suppress dependent work without adding cascading missing-interface errors;
//! independent modules can still be checked. Any retained error rejects the whole program. Loader
//! warnings are not carried on successful loading; module diagnostics and final-check diagnostics
//! are retained. Test analysis has a cooperative deadline, not cancellation of a running call.
//!
//! Loading, import preparation, and diagnostic context collection read files. Analysis may execute
//! compile-time initializers and temporarily replace the process panic hook through the evaluator.
//! These entry points do not render diagnostics, write build outputs, or launch target toolchains.
//! Product callbacks own their configuration and installed-data effects; their panics are not
//! caught here. Sessions and interface caches are run-scoped, with no persistent package cache.

#[path = "analyze_carried.rs"]
pub(crate) mod analyze_carried;
#[doc(hidden)]
pub use analyze_carried::link_snapshot_entry;
#[path = "analyze_frontend_skip.rs"]
mod analyze_frontend_skip;
/// Opt-in thread-local counters for package analysis phases.
#[path = "analyze_phase_counts.rs"]
pub mod phase_counts;

#[cfg(feature = "hir-fhir")]
pub use analyze_frontend_skip::analyze_package_with_frontend_skip_and_lazy_reload;
pub use analyze_frontend_skip::{
    CapturedFrontendSkipPackage, FrontendSkipAttempt, IncrementalPackageNode,
    IncrementalPackageProgram, SkippedProgramNode, analyze_package_capturing_frontend_skip,
    analyze_package_capturing_frontend_skip_and_template_deps, analyze_package_with_frontend_skip,
    preflight_external_emitter_node,
};

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Thirty-second wall-clock allowance for the test-analysis core.
///
/// The clock starts before source loading when test sources are enabled. Checks
/// after loading, before each unit, and after the unit loop return
/// `package_analysis_budget_exceeded` on expiry. This is cooperative: it neither
/// interrupts a call in progress nor covers initial discovery, resolver creation,
/// route merging, or final feature-specific validation. Production analysis has
/// no deadline here.
pub const PACKAGE_TEST_ANALYSIS_BUDGET: Duration = Duration::from_secs(30);

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::ProviderUnit;
use radix_module::driver::{
    AnalyzeRequest, AnalyzedModule, CarriedProviderUnit, Config, ModuleImportContract,
    PackageKernelTemplateAdmissions, ProviderUnitView, Session,
    analyze_source_forced_with_kernel_template_admissions,
    analyze_source_with_kernel_template_admissions,
};
use radix_module::lexer::{Interner, Span};
use radix_module::program::{provider_unit_for_peeled_target, provider_unit_for_target};
use radix_module::semantic::passes::visibility_annotation::VisibilityTier;
use radix_module::syntax::{ImportDecl, ImportKind, Program, StmtKind};

use crate::discovery::{PackageSpec, discover_build_layout, discover_package};
use crate::frontmatter::manifest_path_for_spec;
use crate::import_graph::{
    ImportResolution, build_mount_plan, detect_import_cycles, import_unsupported_diagnostic,
    library_import_binding, library_import_kind_diagnostic, resolve_import,
};
use crate::library::{
    LibraryHomeKind, LibraryIdentityKey, LibraryInterfaceCache, LibraryResolver, LocaleLoader,
    analysis_source_for_file, attach_library_provenance_with_links, expand_library_imports,
    library_cached_file_interface, library_identity, library_identity_key,
    library_interface_declaration_surface, library_interface_export_surface,
    library_interface_has_module, library_interface_source, library_module_region_name,
};
use crate::manifest::read_manifest;
use crate::modules::module_segments_for_file;
use crate::paths::normalize_path;
use crate::source_files::{
    LoadedPackageSource, append_test_section_source, is_proba_source_path, load_package_source,
    load_package_test_section, package_source_files,
};
use crate::test_sections::{self_import_path, self_import_source_line, test_section_unit_path};
use crate::test_source_filter::TestSourceFilter;
use crate::{LibraryImportBinding, PackageFile};
use radix_module::program::{program_declaration_surface, program_export_surface};

// Tests can exercise the portable error path when the driver falls back to
// the source frontend after package discovery selected a dual document.
#[cfg(test)]
thread_local! {
    static FORCE_PORTABLE_SOURCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn resolve_scoped_deprecations(
    diagnostics: &mut Vec<Diagnostic>,
    config: &Config,
    scopes: &[radix_module::semantic::ScopedPolicyDirective],
) {
    diagnostics.retain_mut(|diagnostic| {
        if diagnostic.diagnostic_id()
            != Some(radix_module::diagnostics::DiagnosticId::DeprecatedApiUse)
        {
            return true;
        }
        if let Some(severity) = config
            .diagnostic_policy
            .resolve_severity_with_scopes(diagnostic, scopes)
        {
            diagnostic.severity = severity;
            true
        } else {
            false
        }
    });
}

/// Apply policy to diagnostics not already resolved in their source scope.
pub fn apply_remaining_diagnostic_policy(
    diagnostics: &mut Vec<Diagnostic>,
    policy: &radix_module::driver::DiagnosticPolicy,
) {
    diagnostics.retain_mut(|diagnostic| {
        if diagnostic.diagnostic_id()
            == Some(radix_module::diagnostics::DiagnosticId::DeprecatedApiUse)
        {
            return true;
        }
        if let Some(severity) = policy.resolve_severity(diagnostic) {
            diagnostic.severity = severity;
            true
        } else {
            false
        }
    });
}

/// Package-qualified graph identity owned by [`crate::artifact_plan::ModuleId`].
///
/// Re-exported so analysis and artifact consumers use the same key type; HIR,
/// definition, type, and symbol identities remain local to each analyzed module.
pub use crate::artifact_plan::ModuleId;

/// Resolved local and library import edges for an [`AnalyzedProgram`].
///
/// Package loading resolves import declarations and expands library bindings;
/// this carrier stores the resulting edges without resolving them itself. Target
/// assembly and MIR linking use these edges rather than infer dependencies from
/// node order. The default graph is empty. Insertion preserves the first
/// occurrence of each binding/target pair; it does not check node membership,
/// reject competing targets for one binding, or detect cycles.
#[derive(Clone, Default)]
pub struct ModuleGraph {
    /// Local source edges: importer → `(binding, imported module)`.
    local: BTreeMap<ModuleId, Vec<(String, ModuleId)>>,
    /// Library edges: importer → expanded library bindings.
    library: BTreeMap<ModuleId, Vec<LibraryImportBinding>>,
}

impl ModuleGraph {
    /// Record a local import binding from importer `from` to provider `to`.
    ///
    /// An identical binding/target pair is ignored; other edges append in call
    /// order. Both IDs should use the enclosing program's identity namespace.
    /// Neither endpoint has to be present in a node map for insertion to succeed.
    pub fn insert_local(&mut self, from: ModuleId, binding: String, to: ModuleId) {
        let edges = self.local.entry(from).or_default();
        if !edges
            .iter()
            .any(|(existing, target)| existing == &binding && target == &to)
        {
            edges.push((binding, to));
        }
    }

    /// Record a resolved library binding for importer `from`.
    ///
    /// A matching binding name and resolved module keeps the first record,
    /// including its visibility and span; otherwise the record is appended.
    /// Resolution and expansion must be performed by the caller. `from` should
    /// use the enclosing program's identity namespace, but is not checked against
    /// its nodes. Insertion neither reads nor analyzes the library interface.
    pub fn insert_library(&mut self, from: ModuleId, binding: LibraryImportBinding) {
        let edges = self.library.entry(from).or_default();
        if !edges.iter().any(|existing| {
            existing.binding == binding.binding && existing.module == binding.module
        }) {
            edges.push(binding);
        }
    }

    /// Borrow the `(binding, target)` edges from `from` in insertion order.
    ///
    /// An unknown importer or one with no local imports returns an empty slice.
    /// The graph does not guarantee that any target has an analyzed node.
    pub fn local_edges(&self, from: &ModuleId) -> &[(String, ModuleId)] {
        self.local.get(from).map_or(&[], Vec::as_slice)
    }

    /// Iterate local targets in edge order, excluding library imports.
    ///
    /// Different bindings to the same target produce repeated IDs. An unknown
    /// importer or one with no local edges produces an empty iterator.
    pub fn local_successors(&self, from: &ModuleId) -> impl Iterator<Item = &ModuleId> {
        self.local_edges(from).iter().map(|(_, target)| target)
    }

    /// Collect roots and every transitively reachable local target.
    ///
    /// Roots are included even if they have no graph entry. The returned set is
    /// sorted by `ModuleId`, not traversal order; empty roots yield an empty set.
    /// A visited set makes repeated roots, shared dependencies, and cycles finite.
    /// Library edges are deliberately outside this closure.
    pub fn local_closure<'a, I>(&self, roots: I) -> BTreeSet<ModuleId>
    where
        I: IntoIterator<Item = &'a ModuleId>,
    {
        let mut seen = BTreeSet::new();
        let mut pending = VecDeque::new();
        for root in roots {
            if seen.insert(root.clone()) {
                pending.push_back(root.clone());
            }
        }
        while let Some(id) = pending.pop_front() {
            for successor in self.local_successors(&id) {
                if seen.insert(successor.clone()) {
                    pending.push_back(successor.clone());
                }
            }
        }
        seen
    }
}

/// Package graph with coherent per-module analysis and cross-module contracts.
///
/// Successful `analyze_package*` calls return one node per loaded local module,
/// no error diagnostics, an explicit entry/root selection, and the resolver used
/// for library analysis. Node-map order is identity order, not analysis order.
/// Library modules are represented by import bindings and carried analysis, not
/// additional local nodes. Provider emission can require a separate analysis
/// from the local node's analysis.
///
/// Fields are public for artifact reconstruction and test isolation, so a value
/// constructed or edited by a caller is not itself proof of successful analysis.
/// Keep each node's HIR, types, interner, resolver, and side tables together.
pub struct AnalyzedProgram {
    /// Discovered source layout and import templates, not an output layout.
    pub spec: PackageSpec,
    /// Loaded node matching `spec.entry`, or `None` for an entry-less graph.
    /// This does not imply that the node contains an executable HIR entry block.
    pub entry: Option<ModuleId>,
    /// Roots selected for linking or test discovery. Production prefers the
    /// entry, otherwise all nodes; test analysis selects `.proba` files and
    /// modules containing test functions, in identity order. May be empty.
    pub roots: Vec<ModuleId>,
    /// Local analyzed modules, keyed by package-qualified module identity.
    /// Successful source analysis rejects colliding module names before insertion.
    pub nodes: BTreeMap<ModuleId, AnalyzedProgramNode>,
    /// Resolved local edges and direct/expanded library bindings for the graph.
    pub imports: ModuleGraph,
    /// Frontmatter of the loaded file at `spec.entry`, or `None` if absent or
    /// there is no such file. Retained for test-selection merging and FHIR output;
    /// scoping to a test closure does not replace it with that root's frontmatter.
    // Some target-only builds have no consumer of the retained frontmatter.
    #[allow(dead_code)]
    pub entry_frontmatter: Option<radix_module::driver::FileFrontmatter>,
    /// Package diagnostics collected from successful module analysis and final
    /// checks, in collection order rather than source order. Successful analysis
    /// results contain no errors; an empty vector means no retained diagnostics.
    /// Module diagnostics are drained here before deferred evaluation and final
    /// checks, not independently rendered or promoted by warning policy.
    pub diagnostics: Vec<Diagnostic>,
    /// Analysis-prepared library resolver, including home and lock information.
    /// Linking reuses this value rather than rediscovering configuration.
    pub library_resolver: LibraryResolver,
    /// Static `@ ad` handlers from local nodes and their expanded library
    /// imports. An empty table means no handlers were retained. Test scoping
    /// clones the whole table rather than recomputing it for the closure.
    pub routes: crate::route_table::RouteTable,
    /// Effective device compilation mode used during package analysis, forwarded to
    /// post-specialization concrete numeric gates in package target emitters.
    pub device_mode: radix_types::DeviceMode,
    /// Whether authored constants are preserved across folding/store gates, forwarded
    /// from package analysis config to post-specialization concrete numeric gates.
    pub keep_authored_constants: bool,
    /// Package-level reader locale pack from analysis config, used as fallback when a
    /// specialized provider carries no file-specific pack.
    pub locale_pack: Option<radix_module::locale::LocalePack>,
    /// Explicit caller-path/binding-to-target-path links for carried providers
    /// expanded from a source-less portable HIR entry; `None` for normal packages.
    pub carried_links: Option<BTreeMap<PathBuf, BTreeMap<String, PathBuf>>>,
}

impl AnalyzedProgram {
    /// Construct an unvalidated empty graph for tests or artifact rehydration.
    ///
    /// Does no discovery or I/O. Entry, roots, nodes, imports, diagnostics, and
    /// routes start empty; no entry frontmatter is retained. The resolver has
    /// neither an explicit library home nor package locks. Callers populate the
    /// graph and validate the contracts needed by their consumer.
    #[must_use]
    pub fn from_spec(spec: PackageSpec) -> Self {
        Self {
            spec,
            entry: None,
            roots: Vec::new(),
            nodes: BTreeMap::new(),
            imports: ModuleGraph::default(),
            entry_frontmatter: None,
            diagnostics: Vec::new(),
            library_resolver: LibraryResolver::with_optional_home(None),
            routes: crate::route_table::RouteTable::default(),
            device_mode: radix_types::DeviceMode::default(),
            keep_authored_constants: false,
            locale_pack: None,
            carried_links: None,
        }
    }

    /// Clone only the nodes in `root`'s local import closure for an isolated test.
    ///
    /// Sets `entry` and the sole root to `root`, but does not change node
    /// `is_entry` flags, HIR entry blocks, or `spec.entry`. Imports, routes,
    /// diagnostics, frontmatter, and the resolver are cloned without filtering.
    /// Consumers must use the retained node set when deciding what to link. This
    /// is graph scoping, not re-analysis: the module analyses are cloned, while
    /// their reference-counted provider-emission carriage can remain shared.
    ///
    /// The source is unchanged. Callers normally choose an existing node; an
    /// unknown root is still installed as the entry/root, without creating a
    /// corresponding node or returning an error.
    #[must_use]
    pub fn scoped_to_closure(&self, root: &ModuleId) -> Self {
        let included = self.imports.local_closure(std::iter::once(root));
        Self {
            spec: self.spec.clone(),
            entry: Some(root.clone()),
            roots: vec![root.clone()],
            nodes: self
                .nodes
                .iter()
                .filter(|(id, _)| included.contains(*id))
                .map(|(id, node)| (id.clone(), node.clone()))
                .collect(),
            imports: self.imports.clone(),
            entry_frontmatter: self.entry_frontmatter.clone(),
            diagnostics: self.diagnostics.clone(),
            library_resolver: self.library_resolver.clone(),
            routes: self.routes.clone(),
            device_mode: self.device_mode,
            keep_authored_constants: self.keep_authored_constants,
            locale_pack: self.locale_pack.clone(),
            carried_links: self.carried_links.clone(),
        }
    }

    /// Borrow the node selected by `entry`.
    ///
    /// Returns `None` for an entry-less graph or a dangling entry ID. Does not
    /// consult `spec.entry`, node flags, or the presence of an executable block.
    // Go package assembly consumes this lookup directly.
    #[allow(dead_code)]
    #[must_use]
    pub fn entry_node(&self) -> Option<&AnalyzedProgramNode> {
        self.entry.as_ref().and_then(|id| self.nodes.get(id))
    }

    /// Find the first node whose stored path equals `path`.
    ///
    /// Comparison is lexical: no normalization, canonicalization, or filesystem
    /// access occurs. Returns `None` if absent; caller-created duplicate paths
    /// select the least `ModuleId` in map order.
    #[must_use]
    pub fn node_by_path(&self, path: &Path) -> Option<(&ModuleId, &AnalyzedProgramNode)> {
        self.nodes.iter().find(|(_, node)| node.path == path)
    }

    /// Mutable counterpart of `node_by_path`, with the same exact-path lookup.
    /// Keep the node's module identity and companion analysis state coherent
    /// when editing it; the map key is borrowed and cannot be changed here.
    pub(crate) fn node_by_path_mut(
        &mut self,
        path: &Path,
    ) -> Option<(&ModuleId, &mut AnalyzedProgramNode)> {
        self.nodes.iter_mut().find(|(_, node)| node.path == path)
    }

    /// Named remapping/type-identity host for a package test MIR link.
    ///
    /// Prefer `entry_node()`, then a node at `spec.entry`, then the least ID
    /// in `roots` if that ID has a node. Finally return `spec.entry` even if no
    /// node exists, so linking diagnoses the missing host rather than guessing.
    ///
    /// In a valid entry-less test graph, roots are test modules rather than
    /// arbitrary library callees. Package MIR lowering keeps the host's original
    /// definition IDs but rewrites sibling namespace calls to synthetic IDs;
    /// choosing a callee as host can leave those calls without a MIR function.
    /// No path existence check or graph mutation is performed.
    #[must_use]
    pub fn test_remap_anchor(&self) -> PathBuf {
        if let Some(node) = self.entry_node() {
            return node.path.clone();
        }
        if let Some((_, node)) = self.node_by_path(&self.spec.entry) {
            return node.path.clone();
        }
        if let Some(id) = self.roots.iter().min()
            && let Some(node) = self.nodes.get(id)
        {
            return node.path.clone();
        }
        self.spec.entry.clone()
    }
}

/// One graph node inside an [`AnalyzedProgram`].
///
/// Package path, identity, and interface metadata surround the module-coherent
/// [`AnalyzedModule`]; they are not another analysis stamp. Source analysis uses
/// normalized paths and clears non-entry modules' HIR entry blocks. Any semantic
/// mutation affecting exports must also update the extracted file interface.
#[derive(Clone)]
pub struct AnalyzedProgramNode {
    /// Lexically normalized source path used for diagnostics and graph lookups.
    /// Source analysis does not collapse symlink aliases into one node.
    pub path: PathBuf,
    /// Sanitized package module segments derived from frontmatter or source-root
    /// relative paths. Empty segments identify the source-root module; these
    /// match the enclosing node-map key when produced by source analysis.
    pub module_segments: Vec<String>,
    /// Whether this file matched the discovered entry path during analysis.
    /// Not recomputed when a program is scoped to a different root.
    pub is_entry: bool,
    /// HIR with its matching type/symbol arenas, resolver, and semantic side
    /// tables. Package diagnostics have been moved to the enclosing program.
    pub analysis: AnalyzedModule,
    /// Portable exported facts extracted from `analysis` for later importers.
    /// Runner-enabled deferred evaluation republishes these after folding. This
    /// is a snapshot: mutating `analysis` does not automatically refresh it.
    pub file_interface: radix_module::file_interface::FileInterface,
    /// Names in the parsed export surface, sorted by name; empty for no exports.
    /// Re-exported namespaces need not have a corresponding file export, so this
    /// can differ from the keys retained in `file_interface.exports`.
    pub export_names: Vec<String>,
    /// Import binding → exported name → visibility, supplied to module analysis.
    /// Includes local and expanded library imports, not this module's own exports;
    /// empty means no namespace export facts were installed.
    pub namespace_exports: BTreeMap<String, BTreeMap<String, VisibilityTier>>,
    /// Resolved direct-import digests captured during forced source analysis for a
    /// dual-document cache. `None` means freshness could not be established.
    pub portable_hir_import_digests: Option<Vec<String>>,
    /// Library import closure in dependency-first order, deduplicated by library
    /// identity. Empty when no library imports are reachable.
    pub expanded_library_imports: Vec<LibraryImportBinding>,
    /// Reader locale pack resolved for this file before lexing and analysis.
    pub locale_pack: Option<radix_module::locale::LocalePack>,
}

/// Product manifest validation callback, invoked before source loading.
///
/// Receives the discovered spec and returns `Ok(())` only if the product accepts
/// it. The Faber callback also rejects unknown product fields and missing
/// previously discovered manifests; compiler-view parsing happens separately.
///
/// # Errors
/// Return the manifest diagnostic on rejection. The loader forwards it as a
/// one-element error vector and does not continue loading sources.
pub type ManifestValidator = fn(&PackageSpec) -> Result<(), Box<Diagnostic>>;

/// Construct a resolver from effective configuration and the package root.
///
/// The product callback owns library-home policy, workspace probing, and lock
/// setup. Analysis uses the returned resolver throughout the run and retains a
/// clone in the resulting program for downstream linking. It is called after
/// effective reader selection and discovery by the path-based entry points;
/// callers of spec-based entry points supply a resolver directly instead.
///
/// # Errors
/// Return resolver/configuration diagnostics when setup cannot proceed. Analysis
/// forwards them unchanged and does not load the package graph.
pub type LibraryResolverForPackage = fn(&Config, &Path) -> Result<LibraryResolver, Vec<Diagnostic>>;

/// Product callbacks separating package analysis from product configuration policy.
///
/// The production Faber adapter is `faber_analysis_seams` in its package module.
/// Callers supply these function pointers explicitly; callbacks may read product
/// configuration or installed data. Supplying a no-op validator changes what is
/// checked, not the compiler's own source and import validation.
#[derive(Clone, Copy)]
pub struct AnalysisSeams {
    /// Load the selected reader pack for an input path and optional locale name.
    /// `Ok(None)` supplies no pack; per-file/library loading determines whether
    /// that is an allowed fallback or a missing declared locale error. The path
    /// anchors reader/package selection; `Some(name)` requests a declared locale,
    /// whereas `None` lets the callback apply its default selection policy.
    pub locale_loader: LocaleLoader,
    /// Apply product-view validation before compiler-view manifest loading.
    pub manifest_validator: ManifestValidator,
    /// Prepare library resolution after effective-config and package discovery.
    /// Spec-based entry points instead use their explicit resolver argument.
    pub resolver_for_package: LibraryResolverForPackage,
}

/// Discover and analyze a production package graph without emitting artifacts.
///
/// `input` is an absolute source-file, package-directory, or manifest path.
/// An existing config pack is preserved; otherwise the locale callback selects
/// one. Discovery and the resolver callback precede source loading, import/CLI
/// validation, dependency-ordered module analysis, and route merging. `.proba`
/// files are excluded and cannot be imported. Retained non-error diagnostics
/// accompany `Ok`; warning-promotion policy is left to later consumers. Analysis
/// success does not prove that a later backend can emit or lower the package.
/// Reads package/library data and may evaluate compile-time initializers;
/// does not modify the caller's config or write build outputs.
///
/// # Errors
/// Returns discovery, locale, manifest, resolver, loading, import/cycle/collision,
/// mounted-command, module-analysis, interface, provenance, or route diagnostics.
/// Enabled Rust/FHIR final checks may also reject. No partial program is returned;
/// independent modules may contribute diagnostics after another module fails.
pub fn analyze_package(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    analyze_package_retaining_library_cache(config, input, seams).map(|(package, _)| package)
}

/// Analyze every authored package unit without selecting a portable HIR cache.
///
/// Discovery, reader and edition selection, import resolution, and target policy match
/// [`analyze_package`]. A source-less IR unit cannot satisfy this request.
///
/// # Errors
/// Returns the same setup and analysis diagnostics as [`analyze_package`], including
/// a source-required diagnostic for a source-less unit.
pub fn analyze_package_forced_source(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    analyze_package_with_selection(config, input, seams, SourceSelection::Forced)
        .map(|(package, _)| package)
}

#[derive(Clone, Copy)]
enum SourceSelection {
    Automatic,
    Forced,
}

/// Redirect a staged inline/stdin entry's package and source roots to the caller's anchor
/// directory so relative imports (`./helper`) resolve and contain against CWD even when CWD is
/// read-only and the staged source lives in a temporary directory.
pub(crate) fn apply_import_base_override(config: &Config, spec: &mut PackageSpec) {
    if let Some((staged, anchor_dir)) = &config.import_base_override
        && normalize_path(staged) == spec.entry
    {
        let anchor = normalize_path(anchor_dir);
        spec.package_root.clone_from(&anchor);
        spec.source_root.clone_from(&anchor);
        spec.entry_import_dir = Some(anchor);
    }
}

/// Analyze as `analyze_package`, retaining the library-analysis cache for MIR.
///
/// Reuse requires the same analysis target, device mode, and locale-loader
/// callback; the cache's `analyzes_like` check enforces those at the preparation
/// boundary. The cache is tied to the run's stable library inputs, not a cache
/// that validates freshness on disk. Errors and filesystem effects are those of
/// the public analysis entry point.
///
/// # Errors
/// Returns package discovery, source analysis, or qualification diagnostics.
pub fn analyze_package_retaining_library_cache(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    analyze_package_with_selection(config, input, seams, SourceSelection::Automatic)
}

fn analyze_package_with_selection(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    selection: SourceSelection,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    analyze_package_spec_retaining_library_cache(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        seams,
        selection,
    )
}

/// Check every loaded package module and return diagnostics without codegen.
///
/// Uses `analyze_package` with the same absolute-path, config, callback, and
/// filesystem contracts. On success returns retained non-error diagnostics; on
/// failure returns the error vector, which may also include non-error diagnostics.
/// An empty result means analysis produced no retained diagnostics, not that every
/// backend can handle the graph. Compile-time evaluation can still occur even
/// though no output is generated; warning-promotion policy is not applied here.
#[must_use]
pub fn check_package(config: &Config, input: &Path, seams: &AnalysisSeams) -> Vec<Diagnostic> {
    match analyze_package(config, input, seams) {
        Ok(package) => package.diagnostics,
        Err(diagnostics) => diagnostics,
    }
}

/// Analyze a package for `faber test`: includes `*.proba` and optional path filters.
///
/// Uses the same absolute-path, discovery, locale, and resolver contracts as
/// [`analyze_package`], but loads test sources and selects test-bearing nodes as
/// roots. `None` or an empty filter imposes no test-path restriction. A named
/// `.proba` input replaces the filter's include patterns with its relative path
/// spelling while preserving excludes. This still uses pattern matching, not
/// exact-path identity: a root-level basename can also select nested tests of the
/// same name. The explicit file entry is always seeded; the filter controls the
/// additional test discovery. Product modules are not path-filtered; they remain
/// available through the entry or local import closure. Test sources themselves
/// may never be import targets.
///
/// Controls whether `faber test` package analysis discovers all package test roots or scopes
/// strictly to the named entry file and its transitive import closure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TestDiscoveryScope {
    /// Discover and analyze every test source in the package (directory or `--package`).
    #[default]
    PackageWide,
    /// Scope test discovery, `+++ faber test` synthesis, and analysis to the named file and its
    /// transitive local/library imports without loading unrelated sibling test files.
    SingleFile,
}

/// Analyze a package for tests with package-wide discovery.
///
/// The core has the cooperative [`PACKAGE_TEST_ANALYSIS_BUDGET`]. A successful
/// graph can have no test roots; actual test selection/linking/execution happens
/// later. This call may run compile-time initializers, not the test bodies.
///
/// # Errors
/// Returns the same analysis/setup failures as `analyze_package`, plus deadline
/// expiry diagnostics. No partial graph is returned on error.
pub fn analyze_package_for_tests(
    config: &Config,
    input: &Path,
    proba_filter: Option<&TestSourceFilter>,
    seams: &AnalysisSeams,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    analyze_package_for_tests_with_scope(
        config,
        input,
        proba_filter,
        TestDiscoveryScope::PackageWide,
        seams,
    )
}

/// Analyze a package for tests using the requested [`TestDiscoveryScope`].
///
/// # Errors
/// Returns the same analysis/setup failures as [`analyze_package_for_tests`].
pub fn analyze_package_for_tests_with_scope(
    config: &Config,
    input: &Path,
    proba_filter: Option<&TestSourceFilter>,
    test_scope: TestDiscoveryScope,
    seams: &AnalysisSeams,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    analyze_package_for_tests_retaining_library_cache_with_scope(
        config,
        input,
        proba_filter,
        test_scope,
        seams,
    )
    .map(|(package, _)| package)
}

/// Like [`analyze_package_for_tests`], retaining the analyzed library interface cache for
/// downstream phases (such as package test-emission transport).
///
/// # Errors
/// Returns the same analysis/setup failures as [`analyze_package_for_tests`].
pub fn analyze_package_for_tests_retaining_library_cache(
    config: &Config,
    input: &Path,
    proba_filter: Option<&TestSourceFilter>,
    seams: &AnalysisSeams,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    analyze_package_for_tests_retaining_library_cache_with_scope(
        config,
        input,
        proba_filter,
        TestDiscoveryScope::PackageWide,
        seams,
    )
}

/// Like [`analyze_package_for_tests_retaining_library_cache`], honoring `test_scope`.
///
/// # Errors
/// Returns the same analysis/setup failures as [`analyze_package_for_tests`].
pub fn analyze_package_for_tests_retaining_library_cache_with_scope(
    config: &Config,
    input: &Path,
    proba_filter: Option<&TestSourceFilter>,
    test_scope: TestDiscoveryScope,
    seams: &AnalysisSeams,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let owned_filter = if test_scope == TestDiscoveryScope::PackageWide {
        explicit_proba_path_filter(&spec, input, proba_filter)
    } else {
        None
    };
    let proba_filter = owned_filter.as_ref().or(proba_filter);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    analyze_package_spec_retaining_library_cache_with_scope(
        &config,
        spec,
        &library_resolver,
        true,
        proba_filter,
        test_scope,
        seams,
        SourceSelection::Automatic,
    )
}

/// Restrict discovery for a named test input, retaining existing excludes.
///
/// A named `.proba` restricts in every mode. A named `.fab` restricts only when
/// its package is not manifest-backed: a standalone file is its own run, while a
/// file under a manifest keeps the package-wide discovery `faber test` serves
/// there. Other inputs return `None`, leaving the caller's filter unchanged.
/// Patterns are relative to a directory source root, or the entry's parent
/// otherwise. The explicit file is a loader seed regardless of these patterns;
/// the generated filter restricts additional discovered tests, not that seed.
pub(crate) fn explicit_proba_path_filter(
    spec: &PackageSpec,
    input: &Path,
    existing: Option<&TestSourceFilter>,
) -> Option<TestSourceFilter> {
    let named_standalone_fab = !spec.manifest_backed
        && input.is_file()
        && input.extension().and_then(|extension| extension.to_str()) == Some("fab");
    if !is_proba_source_path(input) && !named_standalone_fab {
        return None;
    }
    let source_root = if spec.source_root.is_dir() {
        spec.source_root.clone()
    } else {
        spec.entry
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    };
    Some(TestSourceFilter::restricting_explicit_proba(
        existing,
        &source_root,
        input,
    ))
}

/// Clone configuration, loading a reader pack only if no pack is present.
///
/// Any existing pack wins, whether explicit or a default. Otherwise calls
/// `locale_loader(input, None)`; `Ok(Some(pack))` installs the pack and `Ok(None)`
/// leaves the clone unchanged. The callback interprets the input path and owns
/// any filesystem or product-policy effects; this function does no discovery.
///
/// # Errors
/// Wraps a loader failure in a one-element diagnostic vector.
pub fn effective_package_config(
    config: &Config,
    input: &Path,
    locale_loader: LocaleLoader,
) -> Result<Config, Vec<Diagnostic>> {
    if config.locale_pack.is_some() {
        return Ok(config.clone());
    }
    match locale_loader(input, None) {
        Ok(Some(pack)) => Ok(config.clone().with_locale_pack(pack)),
        Ok(None) => Ok(config.clone()),
        Err(diag) => Err(vec![*diag]),
    }
}

/// Resolve the package root for a package input, falling back to the input
/// path shape when no build layout is discoverable.
///
/// Reads discovery/layout data but creates no directories. On any discovery
/// failure, suppresses the diagnostic and returns an existing file's parent
/// (or `.` if unavailable), otherwise the input itself. This is a resolver-base
/// fallback, not validation that the returned path is a usable package root.
/// Pass an absolute input when the result must remain independent of the CWD.
#[must_use]
pub fn package_root_for_input(input: &Path) -> PathBuf {
    match discover_build_layout(input) {
        Ok(layout) => layout.package_root,
        Err(_) => {
            if input.is_file() {
                input
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf()
            } else {
                input.to_path_buf()
            }
        }
    }
}

/// Load and analyze an already-discovered package with a prepared resolver.
///
/// The caller supplies coherent, normalized absolute paths in `spec`, the desired
/// reader configuration, and a resolver for that package. Unlike the path-based
/// entry points, this does not call `effective_package_config`, discover a spec,
/// or invoke `seams.resolver_for_package`. It still validates the manifest and
/// uses `seams.locale_loader` for source and library packs.
///
/// `include_proba` enables test discovery, test-root selection, and the cooperative
/// deadline. `proba_filter` restricts only test paths; `None` or an empty filter
/// allows all discovered tests. Production mode rejects a test entry or import.
/// Successful nodes and diagnostic policy match [`analyze_package`]; the resolver
/// is cloned into the result, and no build outputs are written.
///
/// # Errors
/// Returns manifest, loading, graph/CLI, per-unit, interface/provenance, route,
/// or enabled final-validation diagnostics, plus deadline expiry in test mode.
/// Error-bearing partial graphs are discarded.
pub fn analyze_package_spec(
    config: &Config,
    spec: PackageSpec,
    library_resolver: &LibraryResolver,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    seams: &AnalysisSeams,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    analyze_package_spec_retaining_library_cache(
        config,
        spec,
        library_resolver,
        include_proba,
        proba_filter,
        seams,
        SourceSelection::Automatic,
    )
    .map(|(package, _)| package)
}

/// Preserve analyzed library interfaces for a downstream phase using the same
/// target, device mode, and locale policy. Only test-inclusive calls start a
/// deadline; setup in the path-based wrappers has already completed before this
/// clock starts.
fn analyze_package_spec_retaining_library_cache(
    config: &Config,
    spec: PackageSpec,
    library_resolver: &LibraryResolver,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    seams: &AnalysisSeams,
    selection: SourceSelection,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    analyze_package_spec_retaining_library_cache_with_scope(
        config,
        spec,
        library_resolver,
        include_proba,
        proba_filter,
        TestDiscoveryScope::PackageWide,
        seams,
        selection,
    )
}

#[allow(clippy::too_many_arguments)]
fn analyze_package_spec_retaining_library_cache_with_scope(
    config: &Config,
    spec: PackageSpec,
    library_resolver: &LibraryResolver,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    test_scope: TestDiscoveryScope,
    seams: &AnalysisSeams,
    selection: SourceSelection,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    let deadline = include_proba.then(|| Instant::now() + PACKAGE_TEST_ANALYSIS_BUDGET);
    analyze_package_spec_with_optional_skip_capture(
        config,
        spec,
        library_resolver,
        include_proba,
        proba_filter,
        test_scope,
        deadline,
        seams,
        selection,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn analyze_package_spec_with_deadline(
    config: &Config,
    spec: PackageSpec,
    library_resolver: &LibraryResolver,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    deadline: Option<Instant>,
    seams: &AnalysisSeams,
    selection: SourceSelection,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    analyze_package_spec_with_optional_skip_capture(
        config,
        spec,
        library_resolver,
        include_proba,
        proba_filter,
        TestDiscoveryScope::PackageWide,
        deadline,
        seams,
        selection,
        None,
    )
}

/// Analyze a package as [`analyze_package_retaining_library_cache`] while recording per-module
/// linked compile-time read closures and republished folded constant facts (G1, #345).
///
/// The returned map contains an entry for every module that executed deferred compile-time
/// evaluation (`praefixum` / `comptime`) and succeeded; modules that failed evaluation emit their
/// exact diagnostics with no stale or partial manifest recorded.
///
/// # Errors
///
/// Returns the exact same diagnostics as [`analyze_package_retaining_library_cache`].
pub fn analyze_package_capturing_comptime_reads(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &crate::ir_cache::PackageInstanceId,
) -> Result<
    (
        AnalyzedProgram,
        LibraryInterfaceCache,
        BTreeMap<crate::ir_cache::LogicalModuleId, crate::ir_cache::ComptimeReadManifest>,
    ),
    Vec<Diagnostic>,
> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let mut captured = BTreeMap::new();
    let (program, library_cache) = analyze_package_spec_with_captures(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        TestDiscoveryScope::PackageWide,
        None,
        seams,
        SourceSelection::Automatic,
        None,
        false,
        Some((root_package, &mut captured)),
    )?;
    Ok((program, library_cache, captured))
}

/// Analyze a package capturing both `#339` frontend-skip evidence (when eligible) and per-module
/// G1 linked compile-time read manifests (`#345`, `#601`) in a single analysis pass.
///
/// # Errors
///
/// Returns the exact same diagnostics as [`analyze_package_retaining_library_cache`].
pub fn analyze_package_capturing_skip_and_comptime_reads(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &crate::ir_cache::PackageInstanceId,
) -> Result<
    (
        AnalyzedProgram,
        LibraryInterfaceCache,
        Option<CapturedFrontendSkipPackage>,
        BTreeMap<crate::ir_cache::LogicalModuleId, crate::ir_cache::ComptimeReadManifest>,
    ),
    Vec<Diagnostic>,
> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let mut captured_skip: Option<CapturedFrontendSkipPackage> = None;
    let mut captured_comptime = BTreeMap::new();
    let (program, library_cache) = analyze_package_spec_with_captures(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        TestDiscoveryScope::PackageWide,
        None,
        seams,
        SourceSelection::Automatic,
        Some((root_package, &mut captured_skip)),
        false,
        Some((root_package, &mut captured_comptime)),
    )?;
    Ok((program, library_cache, captured_skip, captured_comptime))
}

/// Analyze a package capturing `#339` frontend-skip evidence (admitting G2-tracked local
/// generics/defaults/field-walks when clean), per-module G1 linked compile-time read manifests
/// (`#345`, `#601`), and a `#346` [`crate::ir_cache::PackageTemplateDeps`] snapshot (`#602`) in a
/// single analysis pass.
///
/// Fails closed: if `PackageTemplateDeps` capture fails or records any conservative miss reason,
/// `frontend_skip` is cleared to `None` while `comptime_reads` and `template_deps` are still
/// returned so exact-hit and comptime checks keep their full fail-closed signal.
///
/// # Errors
///
/// Returns the exact same diagnostics as [`analyze_package_retaining_library_cache`].
pub fn analyze_package_capturing_skip_comptime_and_template_deps(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &crate::ir_cache::PackageInstanceId,
    policy_digest: Option<crate::ir_cache::Sha256Hex>,
) -> Result<
    (
        AnalyzedProgram,
        LibraryInterfaceCache,
        Option<CapturedFrontendSkipPackage>,
        BTreeMap<crate::ir_cache::LogicalModuleId, crate::ir_cache::ComptimeReadManifest>,
        Option<crate::ir_cache::PackageTemplateDeps>,
    ),
    Vec<Diagnostic>,
> {
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let mut captured_skip: Option<CapturedFrontendSkipPackage> = None;
    let mut captured_comptime = BTreeMap::new();
    let (program, library_cache) = analyze_package_spec_with_captures(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        TestDiscoveryScope::PackageWide,
        None,
        seams,
        SourceSelection::Automatic,
        Some((root_package, &mut captured_skip)),
        true,
        Some((root_package, &mut captured_comptime)),
    )?;
    let template_deps = if !program.diagnostics.iter().any(Diagnostic::is_error) {
        crate::ir_cache::capture_template_deps_from_analyzed_program(
            root_package.clone(),
            &program,
            policy_digest,
        )
        .ok()
    } else {
        None
    };
    let safe_for_skip = template_deps
        .as_ref()
        .is_some_and(|deps| !deps.has_conservative_miss());
    if !safe_for_skip {
        captured_skip = None;
    }
    Ok((
        program,
        library_cache,
        captured_skip,
        captured_comptime,
        template_deps,
    ))
}

#[allow(clippy::too_many_arguments)]
fn analyze_package_spec_with_optional_skip_capture(
    config: &Config,
    spec: PackageSpec,
    library_resolver: &LibraryResolver,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    test_scope: TestDiscoveryScope,
    deadline: Option<Instant>,
    seams: &AnalysisSeams,
    selection: SourceSelection,
    capture_skip: Option<(
        &crate::ir_cache::PackageInstanceId,
        &mut Option<CapturedFrontendSkipPackage>,
    )>,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    analyze_package_spec_with_skip_mode(
        config,
        spec,
        library_resolver,
        include_proba,
        proba_filter,
        test_scope,
        deadline,
        seams,
        selection,
        capture_skip,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn analyze_package_spec_with_skip_mode(
    config: &Config,
    spec: PackageSpec,
    library_resolver: &LibraryResolver,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    test_scope: TestDiscoveryScope,
    deadline: Option<Instant>,
    seams: &AnalysisSeams,
    selection: SourceSelection,
    capture_skip: Option<(
        &crate::ir_cache::PackageInstanceId,
        &mut Option<CapturedFrontendSkipPackage>,
    )>,
    allow_template_deps: bool,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    analyze_package_spec_with_captures(
        config,
        spec,
        library_resolver,
        include_proba,
        proba_filter,
        test_scope,
        deadline,
        seams,
        selection,
        capture_skip,
        allow_template_deps,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn analyze_package_spec_with_captures(
    config: &Config,
    spec: PackageSpec,
    library_resolver: &LibraryResolver,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    test_scope: TestDiscoveryScope,
    deadline: Option<Instant>,
    seams: &AnalysisSeams,
    selection: SourceSelection,
    capture_skip: Option<(
        &crate::ir_cache::PackageInstanceId,
        &mut Option<CapturedFrontendSkipPackage>,
    )>,
    allow_template_deps: bool,
    #[cfg_attr(not(feature = "mir-clif"), allow(unused_mut, unused_variables))]
    mut capture_comptime: Option<(
        &crate::ir_cache::PackageInstanceId,
        &mut BTreeMap<crate::ir_cache::LogicalModuleId, crate::ir_cache::ComptimeReadManifest>,
    )>,
) -> Result<(AnalyzedProgram, LibraryInterfaceCache), Vec<Diagnostic>> {
    // Sharing one session's memo identity avoids repeating import-target parsing
    // and package-root discovery when loading and per-file analysis revisit paths.
    let session = Session::new(config.clone());
    let (files, mut portable_standalone, mut library_cache) = load_package_with_session_and_scope(
        &spec,
        library_resolver,
        &session,
        include_proba,
        proba_filter,
        test_scope,
        seams,
        matches!(selection, SourceSelection::Automatic),
    )?;
    if let Some(diagnostic) = analysis_deadline_diagnostic(&spec, deadline, None, "load") {
        return Err(vec![diagnostic]);
    }
    let entry_frontmatter = files
        .iter()
        .find(|file| file.path == spec.entry)
        .and_then(|file| file.frontmatter.clone());
    // Driver import validation must see the same template roots as package
    // resolution; otherwise a package-resolved §name/… import can be rejected.
    let mut config = config.clone();
    if let Some(manifest_path) = manifest_path_for_spec(&spec)
        && let Ok(manifest) = read_manifest(&manifest_path)
    {
        let mut merged_routes = crate::manifest::manifest_route_aliases(&manifest);
        merged_routes.extend(config.route_aliases);
        config.route_aliases = merged_routes;
    }
    if !spec.templates.is_empty() {
        let mut templates = BTreeMap::new();
        for (name, path) in &spec.templates {
            templates.insert(name.clone(), path.display().to_string());
        }
        config.import_path_templates = Some(templates);
    }
    // Re-wrap, not a fresh run: the templates-bearing config keeps the memo
    // identity the load phase already filled.
    let session = session.re_wrap(config);
    let mount_plan = build_mount_plan(&spec, &files)?;
    let mut diagnostics = Vec::new();
    library_cache.update_config(&session.config);
    let mut nodes = BTreeMap::new();
    // Under the neutral FHIR target the published nodes keep authored units,
    // while this parallel map holds every module's evaluated shadow, so a
    // deferred importer's linked evaluation reads evaluated providers without
    // touching the authored units a neutral artifact serializes.
    #[cfg(feature = "mir-clif")]
    let mut shadow_nodes = BTreeMap::<ModuleId, AnalyzedProgramNode>::new();
    let mut analyzed_interfaces_by_path = BTreeMap::new();
    // A failed provider already has an authoritative diagnostic. Importers
    // that depend on it cannot be analyzed, but should not add the secondary
    // "interface was not analyzed before importer" PKG001 that would hide the
    // provider's actual failure.
    let mut failed_interface_paths = BTreeSet::new();
    // Provider emission needs its own analysis contract. Share that carried
    // result (including failure markers) across every edge to the same path.
    let mut provider_carriage_minted: BTreeMap<(PathBuf, bool), CarriedProviderUnit> =
        BTreeMap::new();
    // Native-binding crates are derived from the package root and lockfile at
    // the compiler-owned consumer; no product seam or analyzed-package shell
    // is needed to carry this artifact-plan fact.
    let linked_library_crates = crate::artifact_plan::linked_library_crate_map(&spec.package_root);
    let path_to_id = files
        .iter()
        .map(|file| {
            (
                file.path.clone(),
                ModuleId::for_spec(&spec, file.module_segments.clone()),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let real_nodes = path_to_id
        .iter()
        .map(|(path, id)| (id.clone(), path.clone()))
        .collect::<BTreeMap<_, _>>();
    let files_by_path = files
        .iter()
        .map(|file| (file.path.clone(), file))
        .collect::<BTreeMap<_, _>>();
    // Visibility inventories can be read before providers typecheck. Typed
    // interfaces cannot: the dependency-first loop publishes those separately,
    // so an importer never substitutes a parsed declaration for a typed export.
    let export_surfaces_by_path = files
        .iter()
        .map(|file| {
            (
                file.path.clone(),
                program_export_surface(&file.program, &file.interner),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let declaration_surfaces_by_path = files
        .iter()
        .map(|file| {
            (
                file.path.clone(),
                program_declaration_surface(&file.program, &file.interner),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let package_name = manifest_path_for_spec(&spec)
        .and_then(|path| read_manifest(&path).ok())
        .map(|manifest| manifest.package.name);
    // Keep dependency edges even when a later module fails: deferred evaluation
    // needs the complete loaded graph while successful dependency nodes accrue.
    // Error-bearing graphs are still discarded at the package boundary.
    let mut imports = build_module_graph(&spec, &files, &path_to_id, library_resolver);
    let imported_local_paths: BTreeSet<PathBuf> = imports
        .local
        .values()
        .flatten()
        .filter_map(|(_, target_id)| real_nodes.get(target_id).cloned())
        .collect();
    let mut carried_links: Option<BTreeMap<PathBuf, BTreeMap<String, PathBuf>>> = None;

    for file in package_analysis_order(&spec, &files, &files_by_path, library_resolver) {
        if let Some(diagnostic) =
            analysis_deadline_diagnostic(&spec, deadline, Some(&file.path), "unit")
        {
            diagnostics.push(diagnostic);
            break;
        }
        let file_cli = mount_plan.module_cli.get(&file.path).cloned();
        let namespace_exports = match namespace_exports_for_file(
            &spec,
            file,
            &export_surfaces_by_path,
            library_resolver,
            &mut library_cache,
        ) {
            Ok(exports) => exports,
            Err(diag) => {
                diagnostics.push(diag);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        };
        let mut file_interfaces = match file_interfaces_for_file(
            &spec,
            file,
            &files_by_path,
            library_resolver,
            &mut library_cache,
            &analyzed_interfaces_by_path,
            &failed_interface_paths,
        ) {
            Ok(Some(interfaces)) => interfaces,
            Ok(None) => {
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
            Err(diag) => {
                diagnostics.push(diag);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        };
        let deprecated_console =
            if radix_module::semantic::deprecated_io::required(&file.program, &file.interner)
                .is_some()
            {
                match crate::library::install_deprecated_console(
                    &file.path,
                    &mut file_interfaces,
                    library_resolver,
                    &mut library_cache,
                ) {
                    Ok(console) => Some(console),
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        failed_interface_paths.insert(file.path.clone());
                        continue;
                    }
                }
            } else {
                None
            };
        let mut expanded_library_imports = file.expanded_library_imports.clone();
        expanded_library_imports.extend(deprecated_console.iter().cloned());
        crate::library::extend_deprecated_console_closure(
            &mut expanded_library_imports,
            &library_cache,
        );
        let selected_portable = portable_standalone.contains_key(&file.path);
        let analysis_source = if selected_portable {
            file.raw_source.clone()
        } else {
            match analysis_source_for_file(file, library_resolver, &mut library_cache) {
                Ok(source) => source,
                Err(diag) => {
                    diagnostics.push(diag);
                    failed_interface_paths.insert(file.path.clone());
                    continue;
                }
            }
        };
        let namespace_seams = namespace_seams_for_file(&spec, file, library_resolver);
        let namespace_declarations = match namespace_declarations_for_file(
            &spec,
            file,
            &declaration_surfaces_by_path,
            library_resolver,
            &mut library_cache,
        ) {
            Ok(declarations) => declarations,
            Err(diag) => {
                diagnostics.push(diag);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        };
        // Reader policy is file-local, but the memo identity remains package-wide.
        // Declared packs are explicit; product defaults remain eligible for the
        // driver's wrong-locale advisory rather than masking authored intent.
        let mut file_config = match file.locale_pack.as_ref() {
            Some(pack) if file.locale_declared => session
                .config
                .clone()
                .with_resolved_locale_pack(pack.clone()),
            Some(pack) => session.config.clone().with_locale_pack(pack.clone()),
            None => session.config.clone(),
        }
        .with_explicit_edition(file.edition);
        if let Some(routes_res) = file
            .frontmatter
            .as_ref()
            .and_then(radix_module::driver::FileFrontmatter::routes_result)
        {
            match routes_res {
                Ok(file_routes) => file_config.route_aliases.extend(file_routes),
                Err(message) => {
                    diagnostics.push(
                        crate::package_diagnostic_error(message)
                            .with_file(file.path.display().to_string())
                            .with_arg("issue", "frontmatter_routes_invalid"),
                    );
                    failed_interface_paths.insert(file.path.clone());
                    continue;
                }
            }
        }
        let library_roots: BTreeSet<PathBuf> = file
            .library_imports
            .iter()
            .chain(file.expanded_library_imports.iter())
            .filter_map(|import| {
                import
                    .module
                    .interface_path
                    .ancestors()
                    .find(|ancestor| ancestor.join(crate::MANIFEST_FILE).is_file())
                    .map(Path::to_path_buf)
            })
            .collect();
        for (route, symbols) in
            radix_module::program::compile::load_library_annotation_bindings_for_config(
                &file_config,
                &library_roots,
                None,
            )
        {
            file_config
                .lint_annotation_bindings
                .entry(route)
                .or_default()
                .extend(symbols);
        }
        // Import-reaching initializers need the linked package closure, which
        // the single-unit driver cannot evaluate here. Only the file session
        // defers to the package hook; provider emission uses the base session.
        // Without the Cranelift JIT (`mir-clif`), this package-level evaluation hook is unavailable.
        #[cfg(feature = "mir-clif")]
        let file_config = file_config.with_defer_imported_praefixum();
        let numeric_policy = crate::qualify::package_numeric_specialize_policy(file_config.target);
        let file_config = file_config.with_cross_module_numeric_specialize_policy(numeric_policy);
        let file_session = if selected_portable {
            // The selection was certified against this unchanged session. The
            // package-only deferral settings concern imports, which this narrow
            // path has already proved absent.
            session.re_wrap(session.config.clone())
        } else {
            session.re_wrap(file_config)
        };
        // A public kernel template can be demanded by a later importer even
        // without a same-unit caller. Supply the package export fact before
        // the driver's orphan check; a missing surface grants no admissions.
        let kernel_template_admissions = export_surfaces_by_path
            .get(&file.path)
            .map(PackageKernelTemplateAdmissions::from_export_surface)
            .unwrap_or_default();
        // The neutral target's evaluated shadow of this unit: `Some` when the
        // module has `comptime` sites whose values importers read through the
        // interface. The published node keeps the authored unit.
        #[cfg_attr(not(feature = "mir-clif"), allow(unused_mut))]
        let mut evaluated_shadow: Option<AnalyzedModule> = None;
        let analyze_unit = match selection {
            SourceSelection::Automatic => analyze_source_with_kernel_template_admissions,
            SourceSelection::Forced => analyze_source_forced_with_kernel_template_admissions,
        };
        #[cfg(test)]
        let analyze_unit = if selected_portable && FORCE_PORTABLE_SOURCE.replace(false) {
            analyze_source_forced_with_kernel_template_admissions
        } else {
            analyze_unit
        };
        let contract = ModuleImportContract {
            namespace_exports: namespace_exports.clone(),
            file_interfaces,
            namespace_seams,
            namespace_declarations,
            default_import_names: file.default_import_names.clone(),
            // A test-section unit self-imports its program section's public
            // items under the sibling specifier; only units with a program
            // section beside the tests get the implicit import.
            self_test_import: (crate::test_sections::is_test_section_unit_path(&file.path))
                .then(|| {
                    crate::test_sections::program_path_of_test_unit(&file.path)
                        .filter(|program_path| files_by_path.contains_key(program_path))
                        .and_then(|program_path| {
                            crate::test_sections::self_import_path(&program_path)
                        })
                })
                .flatten(),
            is_test_section: crate::test_sections::is_test_section_unit_path(&file.path),
        };
        #[cfg(feature = "hir-fhir")]
        let freshness_contract =
            matches!(selection, SourceSelection::Forced).then(|| contract.clone());
        let analyzed = if let Some(Some(unit)) = portable_standalone.remove(&file.path) {
            phase_counts::record_module_reused_portable();
            Ok(unit)
        } else {
            phase_counts::record_module_analyzed();
            analyze_unit(
                &file_session,
                &file.path.display().to_string(),
                &analysis_source,
                AnalyzeRequest {
                    cli_program: file_cli,
                    contract,
                },
                &kernel_template_admissions,
            )
        }
        .and_then(|unit| {
            // Importers read this module's exported constants while they are
            // analyzed, so under the neutral target (a manifest's implicit
            // portable default) its `comptime` constants still need values;
            // folding and the import binding stay with the consumer. The unit
            // itself stays authored for the neutral artifact, so evaluation
            // runs on a shadow clone and only the interface facts carry back.
            // Without the Cranelift JIT nothing evaluates here.
            if file_session.config.target == radix_module::codegen::Target::HirFhir {
                #[cfg(feature = "mir-clif")]
                if holds_deferred_praefixum(&unit) {
                    let mut shadow = unit.clone();
                    radix_module::driver::evaluate_praefixum_for_importers(
                        &mut shadow,
                        &file_session.config,
                        &file.path.display().to_string(),
                        &analysis_source,
                    )?;
                    evaluated_shadow = Some(shadow);
                }
            }
            Ok(unit)
        });
        let mut analysis = match analyzed {
            Ok(mut analysis) => {
                // Analysis received the peeled body. Restore physical line
                // numbers once here, while leaving spans body-relative for
                // interface snapshots and later source-context reconstruction.
                if !selected_portable {
                    radix_module::driver::adjust_diagnostic_lines_for_body(
                        &mut analysis.diagnostics,
                        &file.raw_source,
                        file.body_byte_offset,
                    );
                    // Section warnings already carry physical lines; append them after the adjustment.
                    analysis
                        .diagnostics
                        .extend(radix_module::driver::section_warning_diagnostics(
                            &file.path.display().to_string(),
                            &file.section_warnings,
                        ));
                }
                // Emission receives provider analyses with the import edge so
                // it can consume their facts without reopening the front end.
                // A carried failure remains a later emission refusal, not an
                // additional package-analysis diagnostic here. Preserve carried
                // providers already reconstructed from an IR-only artifact.
                if !selected_portable || analysis.provider_units.is_empty() {
                    analysis.provider_units = provider_carriage_for_file(
                        &spec,
                        file,
                        &files_by_path,
                        library_resolver,
                        &mut library_cache,
                        &session,
                        &mut provider_carriage_minted,
                    );
                }
                analysis
            }
            Err(mut file_diagnostics) => {
                if !selected_portable {
                    radix_module::driver::adjust_diagnostic_lines_for_body(
                        &mut file_diagnostics,
                        &file.raw_source,
                        file.body_byte_offset,
                    );
                    file_diagnostics.extend(radix_module::driver::section_warning_diagnostics(
                        &file.path.display().to_string(),
                        &file.section_warnings,
                    ));
                }
                // Portable selection leaves file.program empty. Reparse the same
                // peeled body and reader context used by the frontend on failure.
                let parsed = selected_portable
                    .then(|| {
                        radix_module::driver::peel_raw_source(
                            &file.path.display().to_string(),
                            &analysis_source,
                        )
                        .ok()
                        .map(|peeled| {
                            let lexed = radix_module::lexer::lex_with_options(
                                peeled.body,
                                file.locale_pack
                                    .as_ref()
                                    .map(|pack| pack as &dyn radix_module::lexer::KeywordPack),
                                radix_module::lexer::LexOptions {
                                    edition: file.edition,
                                },
                            );
                            radix_module::parser::parse_with_options(
                                lexed,
                                radix_module::parser::ParseOptions {
                                    allow_bodyless_functions: file_session
                                        .config
                                        .allow_bodyless_functions,
                                    edition: file.edition,
                                },
                            )
                        })
                    })
                    .flatten();
                let (program, interner) = parsed
                    .as_ref()
                    .and_then(|parsed| {
                        parsed
                            .program
                            .as_ref()
                            .map(|program| (program, &parsed.interner))
                    })
                    .unwrap_or((&file.program, &file.interner));
                let scopes = radix_module::semantic::faber_annotations::collect_and_validate(
                    program,
                    interner,
                    &mut Vec::new(),
                );
                resolve_scoped_deprecations(
                    &mut file_diagnostics,
                    &file_session.config,
                    &scopes.scoped_policies,
                );
                diagnostics.extend(file_diagnostics);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        };
        if let Some(console) = &deprecated_console {
            if let Err(diagnostic) = crate::library::carry_deprecated_console(
                &mut analysis,
                console,
                library_resolver,
                &mut library_cache,
            ) {
                diagnostics.push(diagnostic);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        }
        #[cfg(feature = "hir-fhir")]
        let portable_hir_import_digests = freshness_contract.as_ref().and_then(|contract| {
            radix_module::driver::portable_hir_imported_interface_digests(
                &analysis.hir,
                &analysis.interner,
                contract,
            )
        });
        #[cfg(not(feature = "hir-fhir"))]
        let portable_hir_import_digests = None;
        let provenance_imports = file.library_imports.clone();
        if let Err(diag) = attach_library_provenance_with_links(
            &mut analysis,
            &provenance_imports,
            library_resolver,
            &mut library_cache,
            Some(&linked_library_crates),
        ) {
            diagnostics.push(diag);
            failed_interface_paths.insert(file.path.clone());
            continue;
        }

        let is_entry = file.path == spec.entry;
        // Imported modules contribute declarations, not another executable entry.
        // The root alone receives the CLI plan assembled across mounted modules.
        if !is_entry {
            analysis.discard_imported_entry();
        }
        // Reuse this unit's completed analysis as provider carriage for any
        // downstream local importer instead of re-parsing and re-analyzing the
        // file through `provider_unit_for_target`. Mounted modules also carry
        // their package-checked unit so root CLI fields are preserved.
        if (!selected_portable && imported_local_paths.contains(&file.path))
            || mount_plan.module_cli.contains_key(&file.path)
        {
            provider_carriage_minted.insert(
                (file.path.clone(), false),
                carried_provider_unit_from_analyzed(&analysis),
            );
        }
        if is_entry && let Some(root_cli) = mount_plan.root_cli.clone() {
            // The mount plan has its own discovery interner; its symbols must not
            // be serialized as if they belonged to the entry analysis arena.
            analysis.cli_program = Some(radix_module::driver::retarget_cli_program_symbols(
                root_cli,
                &mut analysis.interner,
            ));
        }

        let export_names = export_surfaces_by_path
            .get(&file.path)
            .map(|surface| surface.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        let export_identity = crate::file_interface::ExportIdentityContext {
            provider: "package".to_owned(),
            package: package_name.clone(),
            module_path: file.module_segments.clone(),
        };
        analysis.module_identity = Some(radix_module::file_interface::InterfaceLibraryIdentity {
            provider: export_identity.provider.clone(),
            package: export_identity.package.clone(),
            module_path: export_identity.module_path.clone(),
        });
        let mut file_interface = match crate::file_interface::extract_file_interface_with_identity(
            evaluated_shadow.as_ref().unwrap_or(&analysis),
            &export_names,
            &file.path.display().to_string(),
            Some(&export_identity),
        ) {
            Ok(interface) => interface,
            Err(diag) => {
                diagnostics.push(diag);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        };
        if !selected_portable {
            crate::file_interface::attach_device_source_bodies(&mut file_interface, &analysis);
        }
        analyzed_interfaces_by_path.insert(file.path.clone(), file_interface.clone());
        // Targets without a cross-module specialization route keep templates only long enough
        // for `extract_file_interface_with_identity` to publish exported generic signatures to
        // importers (so cross-module calls fire `numeric_param_cross_module_unspecialized`), then
        // prune unreferenced templates from the provider's HIR.
        if !radix_module::driver::keeps_authored_form(file_session.config.target)
            && !file_session
                .config
                .target
                .supports_cross_module_numeric_specialize()
        {
            let selector = if file_session.config.target.is_source_language() {
                radix_module::semantic::passes::air_specialize::SpecializationSelector::NumericAll
            } else {
                radix_module::semantic::passes::air_specialize::SpecializationSelector::NumericHost
            };
            let removed = radix_module::semantic::passes::air_specialize::remove_unused_numeric_templates_in_module(
                &mut analysis.hir,
                &analysis.radix_lanes,
                selector,
            );
            analysis
                .presentation
                .loops
                .control_destinations
                .retain(|(id, _)| !removed.contains(id));
        }

        resolve_scoped_deprecations(
            &mut analysis.diagnostics,
            &file_session.config,
            &analysis.scoped_policies,
        );
        diagnostics.extend(std::mem::take(&mut analysis.diagnostics));
        // The deferred-site hook lowers MIR and needs these package identities
        // already attached to the unit it receives.
        analysis.package_import_identities = Some(package_import_identities_for_file(
            &spec,
            file,
            &files_by_path,
            library_resolver,
            &analyzed_interfaces_by_path,
        ));
        let module_id = ModuleId::for_spec(&spec, file.module_segments.clone());

        // Dependencies are now analyzed, so a deferred initializer can evaluate
        // against its linked local closure. Faber re-emission instead preserves
        // authored initializer bodies and bypasses this hook.
        //
        // Closure cloning/linking is paid per site only for modules that defer.
        // If many deferred sites make this costly, measure whether sharing one
        // link per module is worthwhile before widening the cache lifetime.
        //
        // Under the neutral target the published node keeps authored bodies, so
        // the evaluation and the facts it republishes (interface values,
        // provider carriage) come from the evaluated shadow, linked over shadow
        // nodes holding every module's evaluated view. Other targets evaluate
        // the published node itself, as before.
        #[cfg(feature = "mir-clif")]
        let is_evaluated_shadow = evaluated_shadow.is_some();
        #[cfg(feature = "mir-clif")]
        let (deferred_analysis, deferred_nodes): (
            &mut AnalyzedModule,
            &mut BTreeMap<ModuleId, AnalyzedProgramNode>,
        ) = if let Some(shadow) = evaluated_shadow.as_mut() {
            (shadow, &mut shadow_nodes)
        } else {
            (&mut analysis, &mut nodes)
        };
        #[cfg(feature = "mir-clif")]
        if file_session.config.target != radix_module::codegen::Target::HirFaber
            && holds_deferred_praefixum(deferred_analysis)
        {
            // The import-effect resolver answers from the analyzed nodes, so
            // the unit under evaluation must appear there. This node is the
            // template the final insertion below replaces with the evaluated
            // analysis.
            deferred_nodes.insert(
                module_id.clone(),
                AnalyzedProgramNode {
                    path: file.path.clone(),
                    module_segments: file.module_segments.clone(),
                    is_entry,
                    analysis: deferred_analysis.clone(),
                    file_interface: file_interface.clone(),
                    export_names: export_names.clone(),
                    namespace_exports: namespace_exports.clone(),
                    portable_hir_import_digests: None,
                    expanded_library_imports: expanded_library_imports.clone(),
                    locale_pack: file.locale_pack.clone(),
                },
            );
            // Capture transitive body/helper/constant/embedded-input reads BEFORE
            // `evaluate_deferred_module` replaces `HirExpressionKind::Comptime` nodes
            // with literals.
            let pre_eval_reads = capture_comptime.as_ref().map(|(root_pkg, _)| {
                crate::ir_cache::capture_comptime_reads_before_eval(
                    root_pkg,
                    &spec.package_root,
                    &imports,
                    deferred_nodes,
                    &module_id,
                    deferred_analysis,
                    &file.path,
                    is_evaluated_shadow,
                )
            });
            let deferred = crate::mir::praefixum_link::evaluate_deferred_module(
                &crate::mir::praefixum_link::DeferredLink {
                    spec: &spec,
                    imports: &imports,
                    nodes: deferred_nodes,
                    config: &file_session.config,
                    library_resolver,
                },
                &module_id,
                deferred_analysis,
                &file.path,
                &analysis_source,
                &mut library_cache,
            );
            if let Err(mut deferred_diagnostics) = deferred {
                deferred_nodes.remove(&module_id);
                analyzed_interfaces_by_path.remove(&file.path);
                radix_module::driver::adjust_diagnostic_lines_for_body(
                    &mut deferred_diagnostics,
                    &file.raw_source,
                    file.body_byte_offset,
                );
                diagnostics.extend(deferred_diagnostics);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
            // Later provider emission must see the folded values. Re-analysis
            // cannot reproduce this package-level fold in isolation, so carry
            // the evaluated unit, including its nested provider view. The
            // unit's own diagnostics already drained into the package above,
            // so the carried copy keeps none of them.
            let mut carriage = deferred_analysis.clone();
            std::mem::take(&mut carriage.diagnostics);
            provider_carriage_minted.insert(
                (file.path.clone(), false),
                carried_provider_unit_from_evaluated(carriage),
            );
            // The interface extracted above predates the fold: an exported
            // `comptime` constant still reads as non-constant there. Importers
            // read `analyzed_interfaces_by_path`, so republish the interface
            // from the evaluated analysis.
            file_interface = match crate::file_interface::extract_file_interface_with_identity(
                deferred_analysis,
                &export_names,
                &file.path.display().to_string(),
                Some(&export_identity),
            ) {
                Ok(interface) => interface,
                Err(diag) => {
                    diagnostics.push(diag);
                    analyzed_interfaces_by_path.remove(&file.path);
                    failed_interface_paths.insert(file.path.clone());
                    continue;
                }
            };
            crate::file_interface::attach_device_source_bodies(
                &mut file_interface,
                deferred_analysis,
            );
            analyzed_interfaces_by_path.insert(file.path.clone(), file_interface.clone());
            if let (Some(reads), Some((_, out))) = (pre_eval_reads, capture_comptime.as_mut())
                && let Ok(manifest) = reads.finalize_after_eval(&file_interface)
            {
                out.insert(manifest.module.clone(), manifest);
            }
        }

        #[cfg(feature = "mir-clif")]
        if file_session.config.target == radix_module::codegen::Target::HirFhir {
            // The published node keeps the authored unit; the shadow map takes
            // the evaluated view later deferred importers link against.
            let shadow = evaluated_shadow.take().unwrap_or_else(|| analysis.clone());
            shadow_nodes.insert(
                module_id.clone(),
                AnalyzedProgramNode {
                    path: file.path.clone(),
                    module_segments: file.module_segments.clone(),
                    is_entry,
                    analysis: shadow,
                    file_interface: file_interface.clone(),
                    export_names: export_names.clone(),
                    namespace_exports: namespace_exports.clone(),
                    portable_hir_import_digests: None,
                    expanded_library_imports: expanded_library_imports.clone(),
                    locale_pack: file.locale_pack.clone(),
                },
            );
        }
        let mut node_namespace_exports = namespace_exports;
        if selected_portable && !analysis.provider_units.is_empty() {
            let links_map = carried_links.get_or_insert_with(BTreeMap::new);
            let mut visited = BTreeSet::new();
            visited.insert(file.path.clone());
            let mut expand_ctx = analyze_carried::CarriedExpandCtx {
                spec: &spec,
                package_name: package_name.as_ref(),
                locale_pack: file.locale_pack.as_ref(),
                nodes: &mut nodes,
                real_nodes: &real_nodes,
                imports: &mut imports,
                carried_links: links_map,
                visited: &mut visited,
            };
            match analyze_carried::expand_carried_provider_nodes(
                &mut expand_ctx,
                &module_id,
                &file.path,
                &analysis,
            ) {
                Ok(expanded_exports) => {
                    node_namespace_exports = expanded_exports;
                }
                Err(expand_diags) => {
                    diagnostics.extend(expand_diags);
                    failed_interface_paths.insert(file.path.clone());
                    continue;
                }
            }
        }
        nodes.insert(
            module_id,
            AnalyzedProgramNode {
                path: file.path.clone(),
                module_segments: file.module_segments.clone(),
                is_entry,
                analysis,
                file_interface,
                export_names,
                namespace_exports: node_namespace_exports,
                portable_hir_import_digests,
                expanded_library_imports,
                locale_pack: file.locale_pack.clone(),
            },
        );
    }

    if let Some(diagnostic) = analysis_deadline_diagnostic(&spec, deadline, None, "package") {
        diagnostics.push(diagnostic);
    }
    // Route ownership is module-wide, not a consequence of which exports a
    // consumer happens to call. Merge after all surviving nodes are known, but
    // before admitting the graph, so duplicate providers also reject analysis.
    let routes = match program_route_table(
        &nodes,
        package_name.as_ref(),
        library_resolver,
        &mut library_cache,
    ) {
        Ok(routes) => routes,
        Err(route_diagnostics) => {
            diagnostics.extend(route_diagnostics);
            crate::route_table::RouteTable::default()
        }
    };
    if !diagnostics.iter().any(radix_module::Diagnostic::is_error) {
        diagnostics.extend(crate::route_table::unknown_call_diagnostics(
            &nodes,
            &routes,
            library_resolver,
            &mut library_cache,
        ));
    }
    if diagnostics.iter().any(radix_module::Diagnostic::is_error) {
        return Err(diagnostics);
    }

    let entry = files
        .iter()
        .find(|file| file.path == spec.entry)
        .map(|file| ModuleId::for_spec(&spec, file.module_segments.clone()))
        .filter(|id| nodes.get(id).is_some_and(|node| node.is_entry));
    let roots = program_roots(&spec, &nodes, include_proba);
    let mut program = AnalyzedProgram {
        spec,
        entry,
        roots,
        nodes,
        imports,
        entry_frontmatter,
        diagnostics,
        library_resolver: library_resolver.clone(),
        routes,
        device_mode: session.config.device_mode,
        keep_authored_constants: session.config.keep_authored_constants,
        locale_pack: session.config.locale_pack.clone(),
        carried_links,
    };

    #[cfg(feature = "hir-fhir")]
    {
        match crate::nucleum::metadata_for_program(&program) {
            Ok(_) => {}
            Err(diagnostic) => {
                program.diagnostics.push(diagnostic);
                return Err(std::mem::take(&mut program.diagnostics));
            }
        }
    }

    if let Some((root_package, out)) = capture_skip
        && !program.diagnostics.iter().any(Diagnostic::is_error)
        && !include_proba
    {
        let mut capture_lib_cache = library_cache;
        if let Ok(captured) = analyze_frontend_skip::capture_from_completed_program(
            root_package,
            &program.spec,
            package_name.as_deref(),
            &files,
            &files_by_path,
            &export_surfaces_by_path,
            &declaration_surfaces_by_path,
            &program.imports,
            &real_nodes,
            &program.nodes,
            library_resolver,
            &mut capture_lib_cache,
            allow_template_deps,
        ) {
            *out = Some(captured);
        }
        return Ok((program, capture_lib_cache));
    }

    Ok((program, library_cache))
}

/// Test whether the initializer-order scan succeeds and finds remaining sites.
///
/// The package hook uses this after driver analysis to detect deferred work.
/// This is not a cycle diagnostic: an ordering error returns `false`, just like
/// an empty site list; the earlier analysis is responsible for rejecting cycles.
#[cfg(feature = "mir-clif")]
pub(crate) fn holds_deferred_praefixum(analysis: &AnalyzedModule) -> bool {
    radix_module::semantic::passes::comptime::evaluation_order(&analysis.hir, &analysis.types)
        .is_ok_and(|sites| !sites.is_empty())
}

/// Clone an analyzed module's provider facts into a [`ProviderUnit`] without
/// cloning non-provider fields (`presentation`, `scoped_policies`, etc.).
pub(crate) fn provider_unit_from_analyzed(analysis: &AnalyzedModule) -> ProviderUnit {
    let mut diagnostics = analysis.diagnostics.clone();
    let _provider_summary = radix_module::cap_provider_diagnostics(&mut diagnostics);
    ProviderUnit {
        hir: analysis.hir.clone(),
        types: analysis.types.clone(),
        interner: analysis.interner.clone(),
        resolver: analysis.resolver.clone(),
        tensor_edge_policies: analysis.tensor_edge_policies.clone(),
        radix_lanes: analysis.radix_lanes.clone(),
        kernel_eligibility: analysis.kernel_eligibility.clone(),
        shape_obligations: analysis.shape_obligations.clone(),
        diagnostics,
        nested: analysis.provider_units.clone(),
        local_constant_facts: analysis.local_constant_facts.clone(),
    }
}

/// Clone an analyzed module's provider facts into shared emission carriage
/// without cloning non-provider fields (`presentation`, `scoped_policies`, etc.).
pub(crate) fn carried_provider_unit_from_analyzed(
    analysis: &AnalyzedModule,
) -> CarriedProviderUnit {
    CarriedProviderUnit::Unit(std::sync::Arc::new(std::sync::Mutex::new(
        provider_unit_from_analyzed(analysis),
    )))
}

/// Move an evaluated module's provider facts into shared emission carriage.
///
/// Keeps HIR, arenas, resolver, tensor/shape facts, diagnostics, and nested
/// providers together, using the same provider shape as `provider_unit_for_target`.
/// Other application-only fields are discarded. Sharing the already-folded
/// analysis avoids a provider re-analysis that lacks the package evaluation hook.
#[cfg(feature = "mir-clif")]
fn carried_provider_unit_from_evaluated(analysis: AnalyzedModule) -> CarriedProviderUnit {
    let AnalyzedModule {
        hir,
        types,
        interner,
        resolver,
        tensor_edge_policies,
        radix_lanes,
        kernel_eligibility,
        shape_obligations,
        mut diagnostics,
        local_constant_facts,
        provider_units,
        ..
    } = analysis;
    let _provider_summary = radix_module::cap_provider_diagnostics(&mut diagnostics);
    CarriedProviderUnit::Unit(std::sync::Arc::new(std::sync::Mutex::new(ProviderUnit {
        hir,
        types,
        interner,
        resolver,
        tensor_edge_policies,
        radix_lanes,
        kernel_eligibility,
        shape_obligations,
        diagnostics,
        nested: provider_units,
        local_constant_facts,
    })))
}

/// Merge static `@ ad` handlers from local nodes and expanded library imports.
///
/// Handlers link at module granularity even if no member is referenced. The
/// builder deduplicates repeated module paths and diagnoses routes supplied by
/// different modules. A cached-library analysis failure is skipped here, relying
/// on import analysis to have diagnosed it; route snapshot failures are collected
/// along with duplicate diagnostics. Cache population can read library data;
/// duplicate diagnostics may also read the defining sources for line context.
fn program_route_table(
    nodes: &BTreeMap<ModuleId, AnalyzedProgramNode>,
    package_name: Option<&String>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<crate::route_table::RouteTable, Vec<Diagnostic>> {
    use crate::route_table::{RouteOrigin, RouteTableBuilder};
    let mut builder = RouteTableBuilder::default();
    for node in nodes.values() {
        let origin = RouteOrigin {
            package: package_name.cloned(),
            path: node.path.clone(),
        };
        builder.merge_module(&origin, &node.file_interface.routes);
    }
    let mut interface_errors = Vec::new();
    for import in nodes
        .values()
        .flat_map(|node| node.expanded_library_imports.iter())
    {
        let Ok(analysis) =
            crate::library::library_cached_analysis(import, library_resolver, library_cache)
        else {
            continue;
        };
        let routes = match radix_module::semantic::passes::routes::route_exports(
            &analysis.hir,
            &analysis.types,
            &analysis.interner,
            &analysis.resolver,
            None,
        ) {
            Ok(routes) => routes,
            Err(err) => {
                interface_errors.push(
                    crate::package_diagnostic_error(format!(
                        "library `@ ad` route handler cannot be snapshotted: {err:?}"
                    ))
                    .with_file(import.module.interface_path.display().to_string())
                    .with_arg("issue", "ad_route_snapshot_failed"),
                );
                continue;
            }
        };
        let origin = RouteOrigin {
            package: Some(import.module.package.clone()),
            path: normalize_path(&import.module.interface_path),
        };
        builder.merge_module(&origin, &routes);
    }
    match builder.finish() {
        Ok(table) if interface_errors.is_empty() => Ok(table),
        Ok(_) => Err(interface_errors),
        Err(mut duplicates) => {
            duplicates.extend(interface_errors);
            Err(duplicates)
        }
    }
}

/// Produce an expiry diagnostic at a cooperative checkpoint.
///
/// `None` disables the check. At or after the deadline, attach `phase` and either
/// the current file or the package root. This does not cancel work in progress;
/// the budget argument is the standard test allowance, not an elapsed duration.
fn analysis_deadline_diagnostic(
    spec: &PackageSpec,
    deadline: Option<Instant>,
    path: Option<&Path>,
    phase: &str,
) -> Option<Diagnostic> {
    let deadline = deadline?;
    if Instant::now() < deadline {
        return None;
    }
    let path = path.unwrap_or(&spec.package_root);
    Some(
        crate::package_diagnostic_error(format!(
            "package test analysis exceeded the {}ms budget during {phase}",
            PACKAGE_TEST_ANALYSIS_BUDGET.as_millis()
        ))
        .with_file(path.display().to_string())
        .with_arg("issue", "package_analysis_budget_exceeded")
        .with_arg(
            "budget_ms",
            PACKAGE_TEST_ANALYSIS_BUDGET.as_millis().to_string(),
        )
        .with_arg("phase", phase),
    )
}

/// Select test-bearing nodes in test mode, otherwise prefer the package entry.
///
/// Production falls back to a node at an existing `spec.entry` file, then all
/// nodes. Test mode has no entry fallback: an empty test set gives no roots.
/// Map-derived results are in `ModuleId` order, independent of analysis order.
fn program_roots(
    spec: &PackageSpec,
    nodes: &BTreeMap<ModuleId, AnalyzedProgramNode>,
    include_proba: bool,
) -> Vec<ModuleId> {
    if include_proba {
        return nodes
            .iter()
            .filter(|(_, node)| node_is_test_root(node))
            .map(|(id, _)| id.clone())
            .collect();
    }
    if let Some((id, _)) = nodes.iter().find(|(_, node)| node.is_entry) {
        return vec![id.clone()];
    }
    if spec.entry.is_file()
        && let Some((id, _)) = nodes.iter().find(|(_, node)| node.path == spec.entry)
    {
        return vec![id.clone()];
    }
    nodes.keys().cloned().collect()
}

/// A `.proba` path or a synthesized test-section unit is a root even with no test
/// functions; ordinary modules are roots only when a top-level HIR function
/// carries test metadata. This does not select individual cases or interpret
/// ignored/focused test annotations.
fn node_is_test_root(node: &AnalyzedProgramNode) -> bool {
    if is_proba_source_path(&node.path)
        || crate::test_sections::is_test_section_unit_path(&node.path)
    {
        return true;
    }
    node.analysis.hir.items.iter().any(|item| {
        matches!(
            &item.kind,
            radix_module::hir::HirItemKind::Function(function) if function.test.is_some()
        )
    })
}

/// Snapshot resolved edges using the IDs assigned to loaded local files.
///
/// Target-qualified imports are backend dependencies, not source graph edges.
/// Missing local IDs and failed/unsupported resolution contribute no edge here;
/// the loader owns their diagnostics. Expanded library imports supplement the
/// direct declarations, with duplicate binding/module pairs suppressed.
fn build_module_graph(
    spec: &PackageSpec,
    files: &[PackageFile],
    path_to_id: &BTreeMap<PathBuf, ModuleId>,
    library_resolver: &LibraryResolver,
) -> ModuleGraph {
    let mut graph = ModuleGraph::default();
    for file in files {
        let Some(from) = path_to_id.get(&file.path).cloned() else {
            continue;
        };
        for stmt in &file.program.statements {
            let StmtKind::Import(decl) = &stmt.kind else {
                continue;
            };
            if decl.target.is_some() {
                continue;
            }
            let binding = import_binding(&file.interner, decl);
            let import_path = file.interner.resolve(decl.path);
            match resolve_import(spec, library_resolver, &file.path, import_path) {
                ImportResolution::Local(target)
                | ImportResolution::Template { path: target, .. } => {
                    if let Some(to) = path_to_id.get(&target).cloned() {
                        graph.insert_local(from.clone(), binding, to);
                    }
                }
                ImportResolution::Library(module) => {
                    if let Some(library) = library_import_binding(&file.interner, decl, module) {
                        graph.insert_library(from.clone(), library);
                    }
                }
                ImportResolution::Unsupported | ImportResolution::Error(_) => {}
            }
        }
        for import in &file.expanded_library_imports {
            graph.insert_library(from.clone(), import.clone());
        }
    }
    graph
}

/// Record one file's package/module identity and local binding-to-module map.
///
/// Only loaded local targets participate; library and target-qualified imports
/// have separate identity/provenance paths. If a target's analyzed interface
/// exports a device callable, retain that interface under the binding too. MIR
/// lowering needs it to recognize imported kernels and their fault boundaries
/// rather than treating calls as ordinary per-call synchronization points.
/// Dependency-first analysis makes successful target interfaces available here.
fn package_import_identities_for_file(
    spec: &PackageSpec,
    file: &PackageFile,
    files_by_path: &BTreeMap<PathBuf, &PackageFile>,
    library_resolver: &LibraryResolver,
    analyzed_interfaces: &BTreeMap<PathBuf, radix_module::file_interface::FileInterface>,
) -> radix_semantic::PackageImportIdentities {
    let product = crate::artifact_plan::package_id_from_spec(spec).name;
    let mut imports = BTreeMap::new();
    let mut device_interfaces = BTreeMap::new();
    for stmt in &file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let binding = import_binding(&file.interner, decl);
        let import_path = file.interner.resolve(decl.path);
        let (ImportResolution::Local(target) | ImportResolution::Template { path: target, .. }) =
            resolve_import(spec, library_resolver, &file.path, import_path)
        else {
            continue;
        };
        let Some(target_file) = files_by_path.get(&target).copied() else {
            continue;
        };
        if let Some(interface) = analyzed_interfaces.get(&target)
            && interface_bears_device(interface)
        {
            device_interfaces.insert(binding.clone(), interface.clone());
        }
        imports.insert(binding, target_file.module_segments.clone());
    }
    radix_semantic::PackageImportIdentities {
        product,
        module_segments: file.module_segments.clone(),
        imports,
        device_interfaces,
        method_targets: std::collections::HashMap::new(),
    }
}

/// Whether `interface` exports a device function (the same test the compile
/// path applies before recording a device interface).
fn interface_bears_device(interface: &radix_module::file_interface::FileInterface) -> bool {
    use radix_module::file_interface::FileExportKind;
    interface
        .exports
        .values()
        .any(|export| matches!(&export.kind, FileExportKind::Function(callable) if callable.device.is_some()))
}

/// Load, parse, and resolve a package source graph as [`PackageFile`]s.
///
/// Provide a discovered spec with normalized absolute paths, a resolver for that
/// package, and the intended reader config. This validates the product manifest,
/// reads the compiler manifest and sources, binds default import names, expands
/// library imports, merges library locale rows, and checks collisions/cycles.
/// Returned files are sorted by path, not dependency order; each parsed program
/// must remain paired with its own interner and source/body offsets. This is not
/// full semantic analysis, and it does not create an `AnalyzedProgram`.
///
/// `include_proba` enables test discovery. A nonempty `proba_filter` restricts
/// discovered test paths relative to the source root but never filters product
/// files. For directory entries it seeds only selected tests, with product files
/// reached through imports; file entries remain initial seeds. No restriction is
/// imposed by `None` or an empty filter. A file entry is always seeded, even
/// if the filter would exclude it from directory discovery. Discovery limits
/// apply before filtering. Test files may not be imported in either mode. This
/// loader has no deadline; analysis wrappers apply their own checks.
///
/// Creates a fresh session whose memo scope ends with this call. Full package
/// analysis instead shares its session with the internal loader. Only the locale
/// and manifest callbacks are used; the resolver is already supplied. Filesystem
/// reads occur, but no output files or external tool processes are created here.
///
/// # Errors
/// Returns manifest, I/O, lex/parse, import/library, locale-merge, module-name
/// collision, or cycle diagnostics. Load failures accumulate where possible;
/// no partial file vector is returned. Warning-only loader diagnostics are not
/// included in the success value.
pub fn load_package_with_config(
    spec: &PackageSpec,
    library_resolver: &LibraryResolver,
    config: &Config,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    seams: &AnalysisSeams,
) -> Result<Vec<PackageFile>, Vec<Diagnostic>> {
    let session = Session::new(config.clone());
    load_package_with_session(
        spec,
        library_resolver,
        &session,
        include_proba,
        proba_filter,
        seams,
        false,
    )
    .map(|(files, _, _)| files)
}

/// Load with the caller's session so library-locale package-root walks share
/// memo identity with later module analysis. Validation, file ordering, filtering,
/// and error policy match `load_package_with_config`; warnings collected locally
/// are dropped on success because the return type carries only files.
fn load_package_with_session(
    spec: &PackageSpec,
    library_resolver: &LibraryResolver,
    session: &Session,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    seams: &AnalysisSeams,
    #[cfg_attr(not(feature = "hir-fhir"), allow(unused_variables))] allow_portable_standalone: bool,
) -> Result<
    (
        Vec<PackageFile>,
        BTreeMap<PathBuf, Option<AnalyzedModule>>,
        LibraryInterfaceCache,
    ),
    Vec<Diagnostic>,
> {
    load_package_with_session_and_scope(
        spec,
        library_resolver,
        session,
        include_proba,
        proba_filter,
        TestDiscoveryScope::PackageWide,
        seams,
        allow_portable_standalone,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_package_with_session_and_scope(
    spec: &PackageSpec,
    library_resolver: &LibraryResolver,
    session: &Session,
    include_proba: bool,
    proba_filter: Option<&TestSourceFilter>,
    test_scope: TestDiscoveryScope,
    seams: &AnalysisSeams,
    #[cfg_attr(not(feature = "hir-fhir"), allow(unused_variables))] allow_portable_standalone: bool,
) -> Result<
    (
        Vec<PackageFile>,
        BTreeMap<PathBuf, Option<AnalyzedModule>>,
        LibraryInterfaceCache,
    ),
    Vec<Diagnostic>,
> {
    // Revalidate at load time: discovery does not guarantee that a manifest is
    // still readable. Product-only field validation belongs to this callback.
    if let Err(diag) = (seams.manifest_validator)(spec) {
        return Err(vec![*diag]);
    }
    // Source preparation needs the compiler view independently of product
    // validation, including frontmatter policy and bodyless library parsing.
    let compiler_manifest = match manifest_path_for_spec(spec) {
        Some(manifest_path) => Some(read_manifest(&manifest_path).map_err(|diag| vec![*diag])?),
        None => None,
    };
    let source_root_for_filter = if spec.source_root.is_dir() {
        spec.source_root.clone()
    } else {
        spec.entry
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    };
    let normalized_entry = normalize_path(&spec.entry);
    let proba_allowed = |path: &Path| -> bool {
        if !is_proba_source_path(path) {
            return true;
        }
        match proba_filter {
            Some(filter) if !filter.is_empty() => filter.allows_path(&source_root_for_filter, path),
            _ => true,
        }
    };
    let fab_test_section_allowed = |path: &Path| -> bool {
        if !include_proba {
            return false;
        }
        if test_scope == TestDiscoveryScope::SingleFile && !spec.entry.is_dir() {
            return normalize_path(path) == normalized_entry;
        }
        match proba_filter {
            Some(filter) if !filter.is_empty() => filter.allows_path(&source_root_for_filter, path),
            _ => true,
        }
    };

    let initial_files = if spec.entry.is_dir() {
        let all = package_source_files(&spec.entry, include_proba)?;
        // When `faber test --include/--exclude` selects proba files, seed only
        // those tests. Product modules enter via local import edges, so a
        // focused math.proba run does not compile the whole library graph.
        let proba_only_seed =
            include_proba && proba_filter.is_some_and(|filter| !filter.is_empty());
        if proba_only_seed {
            // Seed selected test roots only: `.proba` files, and `.fab` files the
            // filter names (their `+++ faber test` sections are test roots too).
            // Product modules still enter through imports.
            let fab_test_allowed = |path: &Path| -> bool {
                path.extension().and_then(|extension| extension.to_str()) == Some("fab")
                    && proba_filter
                        .is_some_and(|filter| filter.allows_path(&source_root_for_filter, path))
            };
            all.into_iter()
                .filter(|path| {
                    (is_proba_source_path(path) && proba_allowed(path)) || fab_test_allowed(path)
                })
                .collect::<Vec<_>>()
        } else {
            all.into_iter()
                .filter(|path| proba_allowed(path))
                .collect::<Vec<_>>()
        }
    } else {
        // Single-file entry: allow an explicit `.proba` path on the test path only.
        if is_proba_source_path(&spec.entry) && !include_proba {
            return Err(vec![
                crate::package_diagnostic_error(
                    ".proba files are test sources; use `faber test` to load them",
                )
                .with_file(spec.entry.display().to_string())
                .with_arg("issue", "proba_source_build_forbidden"),
            ]);
        }
        // Product graph starts at the entry file. A standalone explicit file or a
        // single-file-scoped test run seeds only that file and follows its
        // transitive import closure, so unrelated sibling files never enter the
        // graph. For directory and `--package` inputs, `faber test` also walks
        // `source_root` for `*.proba` and `.fab` files carrying `+++ faber test`.
        let mut files = vec![spec.entry.clone()];
        if include_proba
            && !spec.explicit_file_input
            && test_scope == TestDiscoveryScope::PackageWide
        {
            for path in package_source_files(&source_root_for_filter, true)? {
                if is_proba_source_path(&path) && proba_allowed(&path) {
                    files.push(path);
                } else if path != spec.entry
                    && path.extension().and_then(|extension| extension.to_str()) == Some("fab")
                    && fab_test_section_allowed(&path)
                    && path_has_test_section(&path)
                {
                    files.push(path);
                }
            }
        }
        files
    };
    let mut queue = VecDeque::from(initial_files);
    let mut seen = BTreeSet::new();
    let mut files = Vec::new();
    let mut portable_standalone = BTreeMap::new();
    let mut file_import_targets = Vec::new();
    let mut diagnostics = Vec::new();
    // Synthesized `+++ faber test` units wait here for their queue turn; their
    // import statements resolve like any file's, beside the real file.
    let mut synthetic_test_units: BTreeMap<PathBuf, (LoadedPackageSource, Vec<String>)> =
        BTreeMap::new();
    // Every path some import resolved to, with its first import edge. A test-only
    // file in this map is an attempted import of a file with no importable program.
    let mut imported_targets: BTreeMap<PathBuf, (PathBuf, Span)> = BTreeMap::new();

    while let Some(path) = queue.pop_front() {
        // Queue and side-table deduplication use lexical keys, despite the
        // variable name below. Separate symlink spellings can still become
        // separate package files; no filesystem canonicalization occurs here.
        let canonical = normalize_path(&path);
        if !seen.insert(canonical.clone()) {
            continue;
        }

        let (loaded, synthetic_segments) = if let Some((unit, segments)) =
            synthetic_test_units.remove(&canonical)
        {
            (unit, Some(segments))
        } else {
            #[cfg(feature = "hir-fhir")]
            let cached = if allow_portable_standalone
                && !include_proba
                && spec.explicit_file_input
                && !spec.manifest_backed
                && spec.templates.is_empty()
                && canonical == spec.entry
                && compiler_manifest.is_none()
            {
                crate::source_files::load_portable_standalone(
                    &canonical,
                    session,
                    seams.locale_loader,
                )?
            } else {
                None
            };
            #[cfg(not(feature = "hir-fhir"))]
            let cached = None;
            let loaded = if let Some((loaded, preloaded)) = cached {
                portable_standalone.insert(canonical.clone(), preloaded);
                Some(loaded)
            } else {
                load_package_source(
                    &canonical,
                    compiler_manifest.as_ref(),
                    &session.config,
                    seams.locale_loader,
                    &mut diagnostics,
                )
            };
            let Some(loaded) = loaded else {
                continue;
            };
            // A real file may carry a `+++ faber test` section. Test mode exposes
            // it as a synthesized unit; import of a test-only file is refused;
            // build-mode discovery skips test-only files entirely.
            let split = radix_module::driver::split_frontmatter(&loaded.raw_source).ok();
            let test_only = split.as_ref().is_some_and(|split| split.is_test_only())
                && !portable_standalone.contains_key(&canonical);
            if split.as_ref().is_some_and(|split| split.test.is_some())
                && fab_test_section_allowed(&canonical)
            {
                // The implicit self-import: the sibling selective import of the
                // program section's public top-level names, rendered in this
                // file's reader spellings and appended to the test source so the
                // tests see exactly what a separate file would see. Sugar, not
                // extra access: non-public names are not in the line, and a name
                // the tests declare themselves stays out of it too, so an
                // authored helper that shares an export's spelling wins.
                let unit_path = test_section_unit_path(&canonical);
                if let Some(mut unit) = load_package_test_section(
                    &unit_path,
                    &canonical,
                    &loaded.raw_source,
                    compiler_manifest.as_ref(),
                    &session.config,
                    seams.locale_loader,
                    &mut diagnostics,
                ) {
                    if !test_only {
                        // The program unit in the same file already owns its pre-lex section
                        // warnings; keep them off the synthesized test unit to avoid duplicates.
                        unit.section_warnings.clear();
                    }
                    if !test_only && let Some(specifier) = self_import_path(&canonical) {
                        let test_declared =
                            program_declaration_surface(&unit.program, &unit.interner);
                        // Authored imports bind names of their own: a member the
                        // test section imports selectively, or a module alias,
                        // owns that spelling, and the self-import line leaves it
                        // out so the authored binding wins instead of colliding
                        // as a duplicate definition.
                        let test_imported = import_bound_names(&unit.program, &unit.interner);
                        let exported = program_export_surface(&loaded.program, &loaded.interner)
                            .into_iter()
                            .filter(|(name, tier)| {
                                *tier == VisibilityTier::Public
                                    && !test_declared.contains_key(name)
                                    && !test_imported.contains(name)
                            })
                            .map(|(name, _)| name)
                            .collect::<Vec<_>>();
                        if let Some(line) = self_import_source_line(
                            &specifier,
                            &exported,
                            loaded.locale_pack.as_ref(),
                        ) && append_test_section_source(
                            &unit_path,
                            &canonical,
                            &loaded.raw_source,
                            &mut unit,
                            Some(&line),
                            compiler_manifest.as_ref(),
                            &session.config,
                            seams.locale_loader,
                            &mut diagnostics,
                        )
                        .is_none()
                        {
                            continue;
                        }
                    }
                    let segments = test_section_module_segments(
                        &spec.source_root,
                        &canonical,
                        loaded.frontmatter.as_ref(),
                        &spec.templates,
                    );
                    synthetic_test_units.insert(unit_path.clone(), (unit, segments));
                    queue.push_back(unit_path);
                }
            }
            if test_only {
                if let Some((importer, span)) = imported_targets.get(&canonical) {
                    diagnostics.push(test_only_import_forbidden_diagnostic(
                        &canonical, importer, *span,
                    ));
                } else if canonical == spec.entry && !include_proba {
                    // Non-test mode naming a test-only entry: no program to build or run.
                    diagnostics.push(test_only_entry_diagnostic(&canonical));
                }
                // Otherwise a discovered test-only file contributes no program unit:
                // `faber build` skips it, and test mode already synthesized its unit.
                continue;
            }
            (loaded, None)
        };

        let mut import_targets = Vec::new();
        for (index, stmt) in loaded.program.statements.iter().enumerate() {
            let StmtKind::Import(decl) = &stmt.kind else {
                continue;
            };
            if decl.target.is_some() {
                continue;
            }
            let import_path = loaded.interner.resolve(decl.path);
            match resolve_import(spec, library_resolver, &canonical, import_path) {
                ImportResolution::Local(target)
                | ImportResolution::Template { path: target, .. } => {
                    let target = normalize_path(&target);
                    imported_targets
                        .entry(target.clone())
                        .or_insert((canonical.clone(), decl.span));
                    import_targets.push((index, ImportTarget::Local(target.clone())));
                    // Test sources may import product `.fab` modules; never the reverse.
                    if is_proba_source_path(&target) {
                        diagnostics.push(
                            crate::package_diagnostic_error(
                                ".proba files are test sources and cannot be imported; move shared helpers to a .fab module",
                            )
                            .with_file(canonical.display().to_string())
                            .with_span(decl.span)
                            .with_arg("issue", "proba_import_forbidden")
                            .with_arg("import", import_path.to_owned()),
                        );
                    } else {
                        queue.push_back(target);
                    }
                }
                ImportResolution::Library(module) => {
                    import_targets.push((index, ImportTarget::Library(module)));
                }
                ImportResolution::Unsupported => {
                    diagnostics.push(import_unsupported_diagnostic(&canonical, decl, import_path));
                }
                ImportResolution::Error(diag) => {
                    diagnostics.push(import_error_at_decl(diag, &canonical, &loaded, decl));
                }
            }
        }

        files.push(PackageFile {
            module_segments: synthetic_segments.unwrap_or_else(|| {
                module_segments_for_file(
                    &spec.source_root,
                    &canonical,
                    loaded.frontmatter.as_ref(),
                    &spec.templates,
                )
            }),
            path: canonical,
            raw_source: loaded.raw_source,
            source: loaded.body,
            body_byte_offset: loaded.body_byte_offset,
            has_program: loaded.has_program,
            ir_sections: loaded.ir_sections,
            section_warnings: loaded.section_warnings,
            frontmatter: loaded.frontmatter,
            locale_pack: loaded.locale_pack,
            locale_declared: loaded.locale_declared,
            edition: loaded.edition,
            program: loaded.program,
            interner: loaded.interner,
            library_imports: Vec::new(),
            expanded_library_imports: Vec::new(),
            default_import_names: BTreeMap::new(),
        });
        file_import_targets.push(import_targets);
    }

    // Binding consumes statement indices retained during loading. Do not bind
    // a partially loaded graph: a missing provider could otherwise look like
    // a provider without a declared region name and change the default binding.
    if diagnostics.iter().any(radix_module::Diagnostic::is_error) {
        Err(diagnostics)
    } else {
        let mut library_cache = LibraryInterfaceCache::with_config(&session.config)
            .with_locale_loader(seams.locale_loader);
        bind_package_imports(
            &mut files,
            file_import_targets,
            &mut library_cache,
            &mut diagnostics,
        );
        for file in &mut files {
            file.expanded_library_imports = expand_library_imports(
                &file.library_imports,
                library_resolver,
                &mut library_cache,
                &mut diagnostics,
            );
            if let Err(diagnostic) = merge_library_locale_pack_for_file(session, file) {
                diagnostics.push(diagnostic);
            }
        }
        // Sorting must follow the index-aligned binding pass, which still pairs
        // each file with its import targets in queue order. Analysis later uses
        // dependency order instead of relying on this stable path order.
        files.sort_by(|a, b| a.path.cmp(&b.path));
        diagnostics.extend(crate::modules::detect_module_name_collisions(&files));
        diagnostics.extend(detect_import_cycles(spec, &files));
        if diagnostics.iter().any(radix_module::Diagnostic::is_error) {
            return Err(diagnostics);
        }
        Ok((files, portable_standalone, library_cache))
    }
}

/// Whether a readable `.fab` file carries a `+++ faber test` section.
///
/// A seeding probe for test discovery, not a validation: read and split failures
/// count as `false` so loading owns their diagnostics. This reads the whole file.
pub(crate) fn path_has_test_section(path: &Path) -> bool {
    std::fs::read_to_string(path).is_ok_and(|raw| {
        radix_module::driver::split_frontmatter(&raw)
            .map(|split| split.test.is_some())
            .unwrap_or(false)
    })
}

/// Named refusal for importing a file whose only Faber section is a test.
///
/// A test-only `.fab` declares no importable program; importing it is an error
/// even in test mode, matching the `.proba` rule it replaces.
fn test_only_import_forbidden_diagnostic(
    target: &std::path::Path,
    importer: &std::path::Path,
    span: Span,
) -> Diagnostic {
    crate::package_diagnostic_error(
        "a test-only file (its first section is `+++ faber test`) cannot be imported; move shared helpers to a module with a program section",
    )
    .with_file(importer.display().to_string())
    .with_span(span)
    .with_arg("issue", "test_only_import_forbidden")
    .with_arg("import", target.display().to_string())
    .with_arg("remediation", "move_shared_helpers_to_program_module")
}

/// Named refusal for a non-test run of a test-only entry file.
fn test_only_entry_diagnostic(path: &std::path::Path) -> Diagnostic {
    crate::package_diagnostic_error(
        "this file holds only a `+++ faber test` section; there is no program to build or run",
    )
    .with_file(path.display().to_string())
    .with_arg("issue", "test_only_source")
    .with_arg("remediation", "use_faber_test")
}

/// Module segments for a file's synthesized test-section unit: the file's own
/// segments with `_test` appended to the last, keeping the unit's [`ModuleId`]
/// distinct from the program's the way `stem.proba` becomes `stem_proba`.
pub(crate) fn test_section_module_segments(
    source_root: &std::path::Path,
    file: &std::path::Path,
    frontmatter: Option<&radix_module::driver::FileFrontmatter>,
    templates: &std::collections::BTreeMap<String, PathBuf>,
) -> Vec<String> {
    let mut segments = module_segments_for_file(source_root, file, frontmatter, templates);
    let stem = file
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "main".to_owned());
    match segments.last_mut() {
        Some(last) => *last = format!("{last}_test"),
        None => segments.push(format!("{stem}_test")),
    }
    segments
}

/// Resolved import target retained alongside its source statement index.
/// Binding is delayed until all loaded targets can supply their declared names.
enum ImportTarget {
    /// Normalized local path, looked up in the parsed files' region-name map.
    Local(PathBuf),
    /// Resolved library interface, whose region name is read through the cache.
    Library(crate::library::ResolvedLibraryModule),
}

/// Pin an import-resolution failure to its import declaration with a physical
/// line. A bare span renders its byte offset as the location (`main.fab:474`
/// for a 100-line file). Spans are body-relative, so the frontmatter's lines
/// are added back.
fn import_error_at_decl(
    diagnostic: Diagnostic,
    file: &Path,
    loaded: &crate::source_files::LoadedPackageSource,
    decl: &ImportDecl,
) -> Diagnostic {
    let mut diagnostic =
        diagnostic.with_source_context(&file.display().to_string(), &loaded.body, decl.span);
    radix_module::driver::adjust_diagnostic_lines_for_body(
        std::slice::from_mut(&mut diagnostic),
        &loaded.raw_source,
        loaded.body_byte_offset,
    );
    diagnostic
}

/// Bind every package file's imports once the whole source graph has loaded.
///
/// Default-named imports use the target's declared region name when available,
/// so binding must wait for all local parses and cached library region reads.
/// Explicit aliases are not replaced. The AST is rewritten in place and the
/// path-to-name map is retained for the driver's later parse of the same source.
/// Library bindings are built only after this rewrite so later binding-keyed
/// contracts agree with the AST. Library failures append diagnostics.
///
/// `file_import_targets` must have one vector per file in the same order, with
/// valid statement indices from that file's unchanged parse. The loader constructs
/// both vectors together; mismatches would truncate the zip or panic on indexing.
fn bind_package_imports(
    files: &mut [PackageFile],
    file_import_targets: Vec<Vec<(usize, ImportTarget)>>,
    library_cache: &mut LibraryInterfaceCache,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let local_regions = files
        .iter()
        .filter_map(|file| {
            radix_module::program::program_region_name(&file.program, &file.interner)
                .map(|region| (file.path.clone(), region))
        })
        .collect::<BTreeMap<_, _>>();
    for (file, targets) in files.iter_mut().zip(file_import_targets) {
        let mut names = BTreeMap::new();
        for (index, target) in &targets {
            let StmtKind::Import(decl) = &file.program.statements[*index].kind else {
                continue;
            };
            if decl.target.is_some() {
                continue;
            }
            if !radix_module::program::import_takes_default_name(decl) {
                continue;
            }
            let region = match target {
                ImportTarget::Local(path) => local_regions.get(path).cloned(),
                ImportTarget::Library(module) => {
                    match library_module_region_name(module, library_cache) {
                        Ok(region) => region,
                        Err(diagnostic) => {
                            diagnostics.push(diagnostic);
                            None
                        }
                    }
                }
            };
            if let Some(region) = region {
                names.insert(file.interner.resolve(decl.path).to_owned(), region);
            }
        }
        radix_module::program::apply_default_import_names(
            &mut file.program,
            &mut file.interner,
            &names,
        );
        for (index, target) in targets {
            let (StmtKind::Import(decl), ImportTarget::Library(module)) =
                (&file.program.statements[index].kind, target)
            else {
                continue;
            };
            if let Some(binding) = library_import_binding(&file.interner, decl, module) {
                file.library_imports.push(binding);
            } else {
                diagnostics.push(library_import_kind_diagnostic(
                    &file.path,
                    decl,
                    file.interner.resolve(decl.path),
                ));
            }
        }
        file.default_import_names = names;
    }
}

/// Merge library-owned member rows into the package file's consumer pack.
///
/// The source loader must lex and parse before it can resolve provider imports,
/// so this projection happens after library expansion but before any unit is
/// handed to semantic analysis. The same pack then drives the semantic import
/// projection and keeps the parser's source identities unchanged. No pack is a
/// no-op. Direct and expanded imports contribute distinct package roots through
/// the session memo; a merge/load failure becomes a file-local `LOCALE001` error.
fn merge_library_locale_pack_for_file(
    session: &Session,
    file: &mut PackageFile,
) -> Result<(), Diagnostic> {
    let Some(pack) = file.locale_pack.as_mut() else {
        return Ok(());
    };

    let roots = file
        .library_imports
        .iter()
        .chain(file.expanded_library_imports.iter())
        .filter_map(|import| {
            radix_module::program::find_package_root_with_session(
                session,
                &import.module.interface_path,
            )
        })
        .collect::<BTreeSet<_>>();
    let embedded_norma = file
        .library_imports
        .iter()
        .chain(file.expanded_library_imports.iter())
        .any(|import| {
            crate::stdlib_bundle::embedded_norma_module(&import.module.interface_path).is_some()
        });
    let merged = radix_module::locale::merge_library_locale_packs(pack, roots).and_then(|()| {
        if embedded_norma {
            crate::stdlib_bundle::merge_norma_locale(pack)
        } else {
            Ok(())
        }
    });
    merged.map_err(|err| {
        radix_module::diagnostics::Diagnostic::from_id_bridged_with_message(
            radix_module::diagnostics::DiagnosticId::LibraryLocalePackLoadFailed,
            format!(
                "failed to load library locale pack: {}",
                radix_module::locale::format_locale_pack_load_error(&err)
            ),
        )
        .with_phase(radix_module::diagnostics::DiagnosticPhase::Lex)
        .with_file(file.path.display().to_string())
    })
}

/// Return every loaded file once, with local dependencies before importers.
///
/// Starts in the supplied file order and traverses import declarations in source
/// order. The loader must already have rejected cycles; this walk only orders
/// files and silently ignores unresolved or unloaded targets. Library interfaces
/// have their own cache/expansion path rather than entries in this vector.
fn package_analysis_order<'a>(
    spec: &PackageSpec,
    files: &'a [PackageFile],
    files_by_path: &BTreeMap<PathBuf, &'a PackageFile>,
    library_resolver: &LibraryResolver,
) -> Vec<&'a PackageFile> {
    let mut seen = BTreeSet::new();
    let mut ordered = Vec::new();
    for file in files {
        visit_package_analysis_file(
            spec,
            file,
            files_by_path,
            library_resolver,
            &mut seen,
            &mut ordered,
        );
    }
    ordered
}

/// Postorder DFS over loaded local imports, marking paths before recursion.
///
/// Early marking bounds repeated visits and cycles, but does not diagnose cycles
/// or establish dependency-first order for cyclic input. Validation belongs to
/// loading. Target-qualified imports do not participate in source ordering.
fn visit_package_analysis_file<'a>(
    spec: &PackageSpec,
    file: &'a PackageFile,
    files_by_path: &BTreeMap<PathBuf, &'a PackageFile>,
    library_resolver: &LibraryResolver,
    seen: &mut BTreeSet<PathBuf>,
    ordered: &mut Vec<&'a PackageFile>,
) {
    if !seen.insert(file.path.clone()) {
        return;
    }
    for stmt in &file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let import_path = file.interner.resolve(decl.path);
        let (ImportResolution::Local(target) | ImportResolution::Template { path: target, .. }) =
            resolve_import(spec, library_resolver, &file.path, import_path)
        else {
            continue;
        };
        if let Some(target_file) = files_by_path.get(&target).copied() {
            visit_package_analysis_file(
                spec,
                target_file,
                files_by_path,
                library_resolver,
                seen,
                ordered,
            );
        }
    }
    ordered.push(file);
}

/// Build an import-path-keyed view of direct providers for later emission.
///
/// `minted` shares each target path/source-form pair's first result across the
/// package, including a `CarriedProviderUnit::Failed` marker. The boolean key is
/// `true` for a peeled library body and `false` for raw local source; conflating
/// them would lose the distinction in provider reader/frontmatter handling.
/// The provider entry point owns the provider config/analysis contract, which
/// can differ from the local node contract. The map remains within one run's
/// base session; it is not reusable with arbitrary config or changed source.
/// Local targets use the already-loaded raw source, including frontmatter;
/// libraries use the cached peeled interface body. Unresolved, unloaded,
/// target-qualified, or unreadable-library edges install no entry. Failures are
/// not propagated here: emission must reject a carried failure when needed.
/// Re-wrap `session` with the package's `library_resolver` homes so provider
/// contract discovery (`prepare_program_module` / `import_resolve`) resolves
/// `norma:*` and library imports the same way the package itself did.
fn provider_session_for_library_resolver(
    session: &Session,
    library_resolver: &LibraryResolver,
) -> Session {
    let mut config = session.config.clone();
    if config.library_home.is_none()
        && let Some(home) = library_resolver.library_home()
    {
        config.library_home = Some(home.to_path_buf());
        config.library_home_managed = library_resolver.home_kind() == LibraryHomeKind::Managed;
    }
    if config.norma_fallback_home.is_none()
        && let Some(fallback) = library_resolver.norma_fallback_home()
    {
        config.norma_fallback_home = Some(fallback.to_path_buf());
    }
    session.re_wrap(config)
}

fn provider_carriage_for_file(
    spec: &PackageSpec,
    file: &PackageFile,
    files_by_path: &BTreeMap<PathBuf, &PackageFile>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    session: &Session,
    minted: &mut BTreeMap<(PathBuf, bool), CarriedProviderUnit>,
) -> ProviderUnitView {
    let provider_session = provider_session_for_library_resolver(session, library_resolver);
    let mut view = ProviderUnitView::default();
    for stmt in &file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let import_path = file.interner.resolve(decl.path);
        match resolve_import(spec, library_resolver, &file.path, import_path) {
            ImportResolution::Local(target) | ImportResolution::Template { path: target, .. } => {
                let minted_key = (target.clone(), false);
                let carried = if let Some(existing) = minted.get(&minted_key) {
                    existing.clone()
                } else {
                    let Some(target_file) = files_by_path.get(&target) else {
                        continue;
                    };
                    phase_counts::record_provider_unit_minted();
                    let built = provider_unit_for_target(
                        &provider_session,
                        &target,
                        &target_file.raw_source,
                    );
                    minted.insert(minted_key, built.clone());
                    built
                };
                view.insert(import_path, carried);
            }
            ImportResolution::Library(module) => {
                let Some(import) = library_import_binding(&file.interner, decl, module) else {
                    continue;
                };
                let minted_key = (import.module.interface_path.clone(), true);
                let carried = if let Some(existing) = minted.get(&minted_key) {
                    existing.clone()
                } else if let Ok(cached) = crate::library::library_cached_provider_unit(
                    &import,
                    library_resolver,
                    library_cache,
                ) {
                    minted.insert(minted_key, cached.clone());
                    cached
                } else {
                    let Ok(source) = library_interface_source(&import.module, library_cache) else {
                        continue;
                    };
                    phase_counts::record_provider_unit_minted();
                    let built = provider_unit_for_peeled_target(
                        &provider_session,
                        &import.module.interface_path,
                        &source,
                    );
                    minted.insert(minted_key, built.clone());
                    built
                };
                view.insert(import_path, carried);
            }
            ImportResolution::Unsupported | ImportResolution::Error(_) => continue,
        }
    }
    view
}

/// One importer's interface-install state shared across recursive local walks.
struct LocalInterfaceInstallState<'a> {
    /// Successful providers published earlier in dependency order.
    analyzed_interfaces_by_path: &'a BTreeMap<PathBuf, radix_module::file_interface::FileInterface>,
    /// Providers already diagnosed, including importers skipped because of them.
    failed_interface_paths: &'a BTreeSet<PathBuf>,
    /// Local paths already traversed transitively for this consumer.
    visited: &'a mut BTreeSet<PathBuf>,
    /// Consumer binding → portable interface, including nominal dependencies.
    interfaces: &'a mut BTreeMap<String, radix_module::file_interface::FileInterface>,
    /// Library module identities already installed for this consumer, however
    /// they were reached. The first arrival picks the namespace key.
    installed_library_identities: BTreeSet<LibraryIdentityKey>,
    /// Library identity installed under each binding-keyed row, so a repeated
    /// arrival under the same producer binding skips instead of migrating the
    /// row to an inert key.
    binding_library_identities: BTreeMap<String, LibraryIdentityKey>,
    /// Bindings this consumer's own import statements own. Transitive local
    /// rows must not displace them.
    direct_bindings: BTreeSet<String>,
    /// Transitive local module parked at a producer binding, keyed by that
    /// binding. A later direct import moves it to a nonbinding path key.
    provisional_local_bindings: BTreeMap<String, PathBuf>,
}

/// Assemble direct and transitive file interfaces for one consumer's contract.
///
/// Local providers must already be analyzed. `Ok(Some(map))` supplies the complete
/// install, possibly empty. `Ok(None)` means a local dependency has already failed:
/// skip this importer without inventing another diagnostic. `Err` means a missing
/// supposedly-ready local interface or a library load/analysis failure. Direct
/// inserts overwrite the current binding; transitive inserts fill vacant names,
/// and a transitive library entry whose producer binding is already owned
/// installs under its provider-qualified module path instead (see
/// [`install_library_interface_entry`]). Expanded library entries are installed
/// last. Target-qualified imports are excluded, and resolution failures are left
/// to the loader's diagnostics.
fn file_interfaces_for_file(
    spec: &PackageSpec,
    file: &PackageFile,
    files_by_path: &BTreeMap<PathBuf, &PackageFile>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    analyzed_interfaces_by_path: &BTreeMap<PathBuf, radix_module::file_interface::FileInterface>,
    failed_interface_paths: &BTreeSet<PathBuf>,
) -> Result<Option<BTreeMap<String, radix_module::file_interface::FileInterface>>, Diagnostic> {
    let mut interfaces = BTreeMap::new();
    let mut transitive_visited: BTreeSet<PathBuf> = BTreeSet::new();
    let mut state = LocalInterfaceInstallState {
        analyzed_interfaces_by_path,
        failed_interface_paths,
        visited: &mut transitive_visited,
        interfaces: &mut interfaces,
        installed_library_identities: BTreeSet::new(),
        binding_library_identities: BTreeMap::new(),
        direct_bindings: BTreeSet::new(),
        provisional_local_bindings: BTreeMap::new(),
    };
    for stmt in &file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let binding = import_binding(&file.interner, decl);
        let import_path = file.interner.resolve(decl.path);
        match resolve_import(spec, library_resolver, &file.path, import_path) {
            ImportResolution::Local(target) | ImportResolution::Template { path: target, .. } => {
                if state.failed_interface_paths.contains(&target) {
                    return Ok(None);
                }
                // Only analyzed providers may satisfy the typed contract. A
                // missing entry outside the known-failure set is an ordering
                // violation, not an empty interface or a reason to re-analyze.
                let Some(interface) = state.analyzed_interfaces_by_path.get(&target).cloned()
                else {
                    return Err(crate::missing_local_interface_error(
                        import_path,
                        &file.path,
                        decl.span,
                    ));
                };
                // A local provider owns its binding outright: a library row that
                // reached the name first keeps its canonical registrations
                // under its provider-qualified path key. A provisional local
                // row at the same spelling is replaced; it is the same module
                // when this import is what reached it.
                state.provisional_local_bindings.remove(&binding);
                displace_library_row_for_owner(&mut state, &binding);
                state.direct_bindings.insert(binding.clone());
                state.interfaces.insert(binding, interface);
                if !install_transitive_local_interfaces(
                    spec,
                    &target,
                    files_by_path,
                    library_resolver,
                    library_cache,
                    &mut state,
                )? {
                    return Ok(None);
                }
            }
            ImportResolution::Library(module) => {
                let Some(import) = library_import_binding(&file.interner, decl, module) else {
                    continue;
                };
                if library_interface_has_module(&import, library_cache)? {
                    continue;
                }
                // A direct import owns its binding outright: install there even
                // when a transitive row already took the name — displaced to
                // its path key first, so its registrations survive — and record
                // the identity so the expanded closure cannot reinstall it.
                // A provisional local module keeps its nominals under a
                // nonbinding path key instead of being overwritten.
                if let Some(path) = state.provisional_local_bindings.remove(&binding) {
                    if let Some(local) = state.interfaces.remove(&binding) {
                        park_local_under_nonbinding_key(&mut state, &path, local);
                    }
                } else {
                    displace_library_row_for_owner(&mut state, &binding);
                }
                state.direct_bindings.insert(binding.clone());
                let identity = library_identity_key(&library_identity(&import.module));
                state.installed_library_identities.insert(identity.clone());
                state
                    .binding_library_identities
                    .insert(binding.clone(), identity);
                state.interfaces.insert(
                    binding,
                    library_cached_file_interface(&import, library_resolver, library_cache)?,
                );
            }
            ImportResolution::Unsupported | ImportResolution::Error(_) => {}
        }
    }
    for import in &file.expanded_library_imports {
        install_library_interface_entry(&mut state, import, library_resolver, library_cache)?;
    }
    Ok(Some(std::mem::take(state.interfaces)))
}

/// Install nominal dependencies reachable through a local provider's imports.
///
/// A package module's public surface can name sibling nominals through its
/// own imports (`list<attribute.BufferAttribute>` in a `data.BufferGeometry`
/// field); a consumer that imports only the outer module cannot remap those
/// fields without the sibling modules' nominal registrations. These interfaces
/// use the producer's binding spelling but add no consumer HIR import binding;
/// they matter only when a snapshot resolves a nominal through them. Existing
/// bindings are preserved by these transitive inserts. Later direct inserts in
/// the caller can overwrite them; the first transitive insertion otherwise wins.
///
/// The target's library imports (and their transitive leaves) install the
/// same way: a local module's public signature can name a library nominal the
/// consumer never imports — `⇥ fault.IoFault` on a loader whose caller
/// imports only the loader module. Without the library interface the
/// canonical-identity lookup misses (`NominalIdentityUnknown`) and the whole
/// export is skipped (WARN014), so the call types as unresolved. A closure
/// entry whose producer binding the consumer already owns — a local module
/// named like the leaf, above all — installs under its provider-qualified
/// module path instead of dropping, so its nominals stay resolvable
/// ([`install_library_interface_entry`]).
///
/// Returns `false` for an already-failed local provider, `Err` for an unexpectedly
/// missing local interface or library failure, and `true` when the walk completes.
/// An unloaded starting target is a no-op. The path-based visited set is shared
/// across this consumer's direct imports to bound recursion and repeated work.
fn install_transitive_local_interfaces(
    spec: &PackageSpec,
    target: &Path,
    files_by_path: &BTreeMap<PathBuf, &PackageFile>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    state: &mut LocalInterfaceInstallState<'_>,
) -> Result<bool, Diagnostic> {
    let Some(target_file) = files_by_path.get(target).copied() else {
        return Ok(true);
    };
    for stmt in &target_file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let binding = import_binding(&target_file.interner, decl);
        let import_path = target_file.interner.resolve(decl.path);
        let inner = match resolve_import(spec, library_resolver, &target_file.path, import_path) {
            ImportResolution::Local(inner) | ImportResolution::Template { path: inner, .. } => {
                inner
            }
            ImportResolution::Library(module) => {
                if let Some(import) = library_import_binding(&target_file.interner, decl, module) {
                    install_library_interface_entry(
                        state,
                        &import,
                        library_resolver,
                        library_cache,
                    )?;
                }
                continue;
            }
            ImportResolution::Unsupported | ImportResolution::Error(_) => continue,
        };
        if state.failed_interface_paths.contains(&inner) {
            return Ok(false);
        }
        if !state.visited.insert(inner.clone()) {
            continue;
        }
        let Some(interface) = state.analyzed_interfaces_by_path.get(&inner).cloned() else {
            return Err(crate::missing_local_interface_error(
                import_path,
                &target_file.path,
                decl.span,
            ));
        };
        // These registrations satisfy types named by a provider's signature;
        // they do not grant the consumer another source-level namespace import.
        // A provisional library row parked at the binding yields the name; a
        // direct import keeps it, and this module parks under a nonbinding
        // path key when it is a different interface. The library keeps its
        // canonical registrations either way.
        if state.direct_bindings.contains(&binding) {
            let same_module = state
                .interfaces
                .get(&binding)
                .is_some_and(|existing| same_interface_identity(existing, &interface));
            if !same_module {
                park_local_under_nonbinding_key(state, &inner, interface);
            }
        } else if state.binding_library_identities.contains_key(&binding) {
            displace_library_row_for_owner(state, &binding);
            state.interfaces.insert(binding.clone(), interface);
            state
                .provisional_local_bindings
                .insert(binding, inner.clone());
        } else {
            let vacant = !state.interfaces.contains_key(&binding);
            state.interfaces.entry(binding.clone()).or_insert(interface);
            if vacant {
                state
                    .provisional_local_bindings
                    .insert(binding, inner.clone());
            }
        }
        if !install_transitive_local_interfaces(
            spec,
            &inner,
            files_by_path,
            library_resolver,
            library_cache,
            state,
        )? {
            return Ok(false);
        }
    }
    for import in &target_file.expanded_library_imports {
        install_library_interface_entry(state, import, library_resolver, library_cache)?;
    }
    Ok(true)
}

/// Install one library interface into a consumer's contract map.
///
/// The producer-side binding installs the namespace when no earlier install has
/// taken that name. When the binding is already owned — by the consumer's
/// direct import or a local module above all — the interface still installs,
/// under its provider-qualified module path, instead of being dropped or
/// overwriting the owner. The inert path-keyed namespace keeps the module's
/// nominal declarations registering under their canonical identities, so other
/// installed interfaces whose signatures name those nominals remap instead of
/// failing (`NominalIdentityUnknown`) and skipping exports (WARN014); no
/// source spelling can reach a path key, because bindings are identifiers and
/// the key contains `/`. Mirrors `install_deprecated_console`'s path-keyed
/// dependency rows.
///
/// A module identity installs once per consumer regardless of how many imports
/// reach it; the first arrival picks the key.
/// Move a library interface parked at `binding` to its inert path key so a
/// direct or local row can own the binding without losing the library's
/// canonical nominal registrations. The key matches
/// [`install_library_interface_entry`]'s, so a later closure arrival of the
/// same module dedupes against the displaced row through the identity set.
fn same_interface_identity(
    existing: &radix_module::file_interface::FileInterface,
    incoming: &radix_module::file_interface::FileInterface,
) -> bool {
    match (&existing.identity, &incoming.identity) {
        (Some(existing), Some(incoming)) => existing == incoming,
        _ => false,
    }
}

/// Keep a local interface reachable for nominal remap without a source binding.
///
/// The key is the provider path. It contains `/`, and import bindings are
/// identifiers, so no source spelling selects this row.
fn park_local_under_nonbinding_key(
    state: &mut LocalInterfaceInstallState<'_>,
    path: &Path,
    interface: radix_module::file_interface::FileInterface,
) {
    let key = path.display().to_string();
    debug_assert!(
        key.contains('/'),
        "a nonbinding local key must not be an identifier"
    );
    state.interfaces.entry(key).or_insert(interface);
}

fn displace_library_row_for_owner(state: &mut LocalInterfaceInstallState<'_>, binding: &str) {
    let Some(identity) = state.binding_library_identities.remove(binding) else {
        return;
    };
    let Some(interface) = state.interfaces.remove(binding) else {
        return;
    };
    let inert_key = format!("{}/{}", identity.1, identity.2.join("/"));
    if !state.interfaces.contains_key(&inert_key) {
        state.interfaces.insert(inert_key, interface);
    }
}

fn install_library_interface_entry(
    state: &mut LocalInterfaceInstallState<'_>,
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Diagnostic> {
    let identity = library_identity_key(&library_identity(&import.module));
    if let Some(installed) = state.binding_library_identities.get(&import.binding)
        && installed == &identity
    {
        return Ok(());
    }
    if !state.installed_library_identities.insert(identity.clone()) {
        return Ok(());
    }
    let key = if state.interfaces.contains_key(&import.binding) {
        format!(
            "{}/{}",
            import.module.package,
            import.module.module_path.join("/")
        )
    } else {
        state
            .binding_library_identities
            .insert(import.binding.clone(), identity.clone());
        import.binding.clone()
    };
    let interface = library_cached_file_interface(import, library_resolver, library_cache)?;
    state.interfaces.insert(key, interface);
    Ok(())
}

/// Build binding-to-export-visibility maps for namespace access checking.
///
/// Local surfaces come from parsed declarations and need no prior semantic
/// analysis; library surfaces may load/cache interfaces and their public imports.
/// Expanded libraries are installed last and can replace an existing binding.
/// Missing local surfaces and failed/unsupported resolutions are omitted here;
/// library surface failures return a diagnostic. An empty map installs no facts.
fn namespace_exports_for_file(
    spec: &PackageSpec,
    file: &PackageFile,
    export_surfaces_by_path: &BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<BTreeMap<String, BTreeMap<String, VisibilityTier>>, Diagnostic> {
    let mut exports = BTreeMap::new();
    for stmt in &file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let binding = import_binding(&file.interner, decl);
        let import_path = file.interner.resolve(decl.path);
        match resolve_import(spec, library_resolver, &file.path, import_path) {
            ImportResolution::Local(target) | ImportResolution::Template { path: target, .. } => {
                let Some(surface) = export_surfaces_by_path.get(&target).cloned() else {
                    continue;
                };
                exports.insert(binding, surface);
            }
            ImportResolution::Library(module) => {
                let Some(import) = library_import_binding(&file.interner, decl, module) else {
                    continue;
                };
                exports.insert(
                    binding,
                    library_interface_export_surface(&import, library_resolver, library_cache)?,
                );
            }
            ImportResolution::Unsupported | ImportResolution::Error(_) => {}
        }
    }
    for import in &file.expanded_library_imports {
        exports.insert(
            import.binding.clone(),
            library_interface_export_surface(import, library_resolver, library_cache)?,
        );
    }
    Ok(exports)
}

/// Resolve bindings to same-package (`true`) or library (`false`) access seams.
///
/// Expanded library imports are also cross-package and are installed last.
/// Target-qualified and failed/unsupported imports have no entry. This reruns
/// import resolution against the prepared resolver; it does not construct a new
/// resolver or itself parse a manifest.
fn namespace_seams_for_file(
    spec: &PackageSpec,
    file: &PackageFile,
    library_resolver: &LibraryResolver,
) -> BTreeMap<String, bool> {
    let mut seams = BTreeMap::new();
    for stmt in &file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let binding = import_binding(&file.interner, decl);
        let import_path = file.interner.resolve(decl.path);
        match resolve_import(spec, library_resolver, &file.path, import_path) {
            ImportResolution::Local(_) | ImportResolution::Template { .. } => {
                seams.insert(binding, true);
            }
            ImportResolution::Library(_) => {
                seams.insert(binding, false);
            }
            ImportResolution::Unsupported | ImportResolution::Error(_) => {}
        }
    }
    for import in &file.expanded_library_imports {
        seams.insert(import.binding.clone(), false);
    }
    seams
}

/// Build declaration-visibility maps, retaining names absent from export surfaces.
///
/// Semantic analysis uses these to distinguish inaccessible declarations from
/// unknown members. Local maps come from parsed files; library maps may read the
/// cache and return load/analysis diagnostics. Missing local maps and unresolved
/// imports are omitted, and expanded libraries overwrite bindings last, as in
/// `namespace_exports_for_file`. An empty map means no declaration facts.
fn namespace_declarations_for_file(
    spec: &PackageSpec,
    file: &PackageFile,
    declaration_surfaces_by_path: &BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<BTreeMap<String, BTreeMap<String, VisibilityTier>>, Diagnostic> {
    let mut declarations = BTreeMap::new();
    for stmt in &file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let binding = import_binding(&file.interner, decl);
        let import_path = file.interner.resolve(decl.path);
        match resolve_import(spec, library_resolver, &file.path, import_path) {
            ImportResolution::Local(target) | ImportResolution::Template { path: target, .. } => {
                let Some(surface) = declaration_surfaces_by_path.get(&target).cloned() else {
                    continue;
                };
                declarations.insert(binding, surface);
            }
            ImportResolution::Library(module) => {
                let Some(import) = library_import_binding(&file.interner, decl, module) else {
                    continue;
                };
                declarations.insert(
                    binding,
                    library_interface_declaration_surface(
                        &import,
                        library_resolver,
                        library_cache,
                    )?,
                );
            }
            ImportResolution::Unsupported | ImportResolution::Error(_) => {}
        }
    }
    for import in &file.expanded_library_imports {
        declarations.insert(
            import.binding.clone(),
            library_interface_declaration_surface(import, library_resolver, library_cache)?,
        );
    }
    Ok(declarations)
}

/// Names one program's import statements bind locally in that unit.
///
/// Selective members are caller-owned value locals (`alias` wins over the
/// member spelling), and named imports bind their module namespace under the
/// alias or parsed name; both spellings are names the importing unit owns. A
/// wildcard tail is retired syntax and contributes nothing. The symbols must
/// belong to `interner`.
fn import_bound_names(program: &Program, interner: &Interner) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for stmt in &program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        match &decl.kind {
            ImportKind::Named { name, alias, .. } => {
                names.insert(
                    interner
                        .resolve(alias.as_ref().unwrap_or(name).name)
                        .to_owned(),
                );
            }
            ImportKind::Selective { members } => {
                for member in members {
                    names.insert(
                        interner
                            .resolve(member.alias.as_ref().unwrap_or(&member.name).name)
                            .to_owned(),
                    );
                }
            }
            ImportKind::Wildcard { .. } => {}
        }
    }
    names
}

/// Return the contract-table key for an import using its own parse's interner.
///
/// Named imports prefer an alias, wildcard imports use their required alias,
/// and selective imports use the path spelling because they bind no namespace.
/// Default region names must already have been applied by `bind_package_imports`
/// so every graph and semantic-contract table agrees on this spelling.
fn import_binding(interner: &Interner, decl: &ImportDecl) -> String {
    match &decl.kind {
        ImportKind::Named { name, alias, .. } => interner
            .resolve(alias.as_ref().unwrap_or(name).name)
            .to_owned(),
        ImportKind::Wildcard { alias } => interner.resolve(alias.name).to_owned(),
        // Without a namespace binding, semantic resolution looks up selective
        // members under the source import path rather than a local alias.
        ImportKind::Selective { .. } => interner.resolve(decl.path).to_owned(),
    }
}

#[cfg(test)]
#[path = "analyze_test.rs"]
mod tests;

#[cfg(test)]
#[path = "local_module_library_collision_test.rs"]
mod local_module_library_collision_test;

#[cfg(test)]
#[path = "default_import_name_test.rs"]
mod default_import_name_test;

#[cfg(test)]
#[path = "sinking_contract_collision_test.rs"]
mod sinking_contract_collision_test;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "sink_into_rust_tier_test.rs"]
mod sink_into_rust_tier_test;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "rust_tier_reference_regressions_test.rs"]
mod rust_tier_reference_regressions_test;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "rust_e0308_reference_regressions_test.rs"]
mod rust_e0308_reference_regressions_test;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "rust_inf_reference_test.rs"]
mod rust_inf_reference_test;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "rust_kernel_e1765_reference_regressions_test.rs"]
mod rust_kernel_e1765_reference_regressions_test;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "modifier_rust_tier_regressions_test.rs"]
mod modifier_rust_tier_regressions_test;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "handled_result_e0308_reference_regressions_test.rs"]
mod handled_result_e0308_reference_regressions_test;

/// Reject unbounded integer arenas before invoking an external emitter.
///
/// # Errors
/// Returns a named codegen diagnostic for the first module naming `inf`.
pub fn preflight_external_emitter(
    package: &AnalyzedProgram,
    target: &str,
    plugin: &str,
) -> Result<(), Diagnostic> {
    for node in package.nodes.values() {
        if target == "rust" {
            use radix_module::hir::visit::HirVisitor;
            let mut scan = RustEmitterCapabilityScan { found: None };
            scan.visit_program(&node.analysis.hir);
            if let Some((issue, span)) = scan.found {
                return Err(Diagnostic::codegen_error(issue)
                    .with_bridged_id(
                        radix_module::diagnostics::DiagnosticId::CodegenUnsupportedNotYet,
                    )
                    .with_arg("issue", issue)
                    .with_file(node.path.display().to_string())
                    .with_span(span));
            }
        }
        if let Err(error) =
            radix_codegen_shared::unbounded_gate::reject_unbounded_integer_for_plugin(
                &node.analysis.types,
                target,
                plugin,
            )
        {
            return Err(Diagnostic::codegen_error(&error.message)
                .with_file(node.path.display().to_string())
                .with_args(error.args));
        }
    }
    Ok(())
}

// Scan the analyzed source before an external Rust emitter sees its HIR.
struct RustEmitterCapabilityScan {
    found: Option<(&'static str, Span)>,
}

impl radix_module::hir::visit::HirVisitor for RustEmitterCapabilityScan {
    fn visit_expr(&mut self, expr: &radix_module::hir::HirExpression) {
        if self.found.is_some() {
            return;
        }
        if let radix_module::hir::HirExpressionKind::MapFields { space_map, .. } = &expr.kind {
            let issue = if *space_map {
                "rust_space_map_unsupported_not_yet"
            } else {
                "rust_field_map_unsupported_not_yet"
            };
            self.found = Some((issue, expr.span));
            return;
        }
        radix_module::hir::visit::walk_expr(self, expr);
    }

    fn visit_casu_arm(&mut self, arm: &radix_module::hir::HirMatchArm) {
        fn family(pattern: &radix_module::hir::HirPattern) -> bool {
            match pattern {
                radix_module::hir::HirPattern::Family { .. } => true,
                radix_module::hir::HirPattern::Or(patterns) => patterns.iter().any(family),
                _ => false,
            }
        }
        if self.found.is_none() && arm.patterns.iter().any(family) {
            self.found = Some(("rust_family_pattern_unsupported_not_yet", arm.span));
            return;
        }
        radix_module::hir::visit::walk_casu_arm(self, arm);
    }
}
