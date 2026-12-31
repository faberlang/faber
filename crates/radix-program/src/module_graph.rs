//! Indexed local and library import edge storage for analyzed package graphs.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::path::{Path, PathBuf};

/// Routing kind of one resolved source-closure edge.
///
/// `Template` edges retain the manifest template alias separately from the
/// import binding in [`SourceClosureEdge::template_alias`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SourceClosureEdgeKind {
    Local,
    Template,
    Library,
}

/// One resolved import edge in the source closure of an analyzed package.
///
/// Carries the importer path, visible binding, and resolved target path as
/// produced by the existing import resolver. Failed or unsupported
/// resolutions produce no edge; their diagnostics stay with the loader.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceClosureEdge {
    pub importer: PathBuf,
    pub binding: String,
    pub target: PathBuf,
    pub kind: SourceClosureEdgeKind,
    /// Manifest template alias for `Template` edges; `None` otherwise.
    pub template_alias: Option<String>,
}

impl SourceClosureEdge {
    pub fn local(importer: PathBuf, binding: String, target: PathBuf) -> Self {
        Self {
            importer,
            binding,
            target,
            kind: SourceClosureEdgeKind::Local,
            template_alias: None,
        }
    }

    pub fn template(importer: PathBuf, binding: String, alias: String, target: PathBuf) -> Self {
        Self {
            importer,
            binding,
            target,
            kind: SourceClosureEdgeKind::Template,
            template_alias: Some(alias),
        }
    }

    pub fn library(importer: PathBuf, binding: String, target: PathBuf) -> Self {
        Self {
            importer,
            binding,
            target,
            kind: SourceClosureEdgeKind::Library,
            template_alias: None,
        }
    }
}

/// Deterministic inventory of the resolved source closure of a package.
///
/// Roots are the loaded local file paths handed to [`ModuleGraphBuilder`],
/// covering entry files, implicit roots (such as test-section companions),
/// and every transitively loaded local/template provider. Edges are the
/// resolved local, template, and library imports, deduplicated by their
/// full tuple. Both collections are `BTreeSet`s, so iteration order is
/// stable regardless of discovery or insertion order.
///
/// # Empty vs. unavailable source information
///
/// An inventory produced by [`ModuleGraphBuilder`] starts complete
/// ([`Self::is_complete`] returns `true`): if zero roots and zero edges were
/// recorded, it genuinely represents an empty package graph. By contrast,
/// [`Self::default`] and any [`ModuleGraph`] touched by the raw
/// [`ModuleGraph::insert_local`] or [`ModuleGraph::insert_library`] setters
/// (or by [`ModuleGraphBuilder::insert_local_without_provenance`]) report
/// `is_complete() == false` because source-path provenance is missing or
/// incomplete. Callers must not treat an incomplete inventory as proof that
/// the package has no source inputs, and partial recoverable roots/edges are
/// exposed without synthesizing unavailable provider paths.
///
/// This inventory is observational: it never feeds cache selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceClosureInventory {
    roots: BTreeSet<PathBuf>,
    edges: BTreeSet<SourceClosureEdge>,
    complete: bool,
}

impl Default for SourceClosureInventory {
    /// An unbuilt inventory has no recorded provenance and is therefore
    /// incomplete rather than a known-empty source closure.
    fn default() -> Self {
        Self {
            roots: BTreeSet::new(),
            edges: BTreeSet::new(),
            complete: false,
        }
    }
}

impl SourceClosureInventory {
    pub(crate) fn complete_empty() -> Self {
        Self {
            roots: BTreeSet::new(),
            edges: BTreeSet::new(),
            complete: true,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.roots.is_empty() && self.edges.is_empty()
    }

    /// Whether every root and edge contributing to the graph has recorded
    /// source-path provenance.
    ///
    /// Returns `true` for graphs built solely through [`ModuleGraphBuilder`]
    /// with full path provenance (including a truly empty package). Returns
    /// `false` for [`Self::default`], raw `insert_*` graphs, and carried
    /// reconstructions where some provider source paths are unavailable.
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    fn mark_incomplete(&mut self) {
        self.complete = false;
    }

    fn record_root(&mut self, path: PathBuf) {
        self.roots.insert(path);
    }

    fn record_edge(&mut self, edge: SourceClosureEdge) {
        self.edges.insert(edge);
    }

    /// Loaded local file paths recorded as roots, in sorted order.
    pub fn roots(&self) -> &BTreeSet<PathBuf> {
        &self.roots
    }

    /// Resolved edges in sorted `(importer, binding, target, kind)` order.
    pub fn edges(&self) -> &BTreeSet<SourceClosureEdge> {
        &self.edges
    }

    /// Every source input: roots plus all edge targets, library included.
    pub fn inputs(&self) -> BTreeSet<PathBuf> {
        let mut inputs = self.roots.clone();
        inputs.extend(self.edges.iter().map(|edge| edge.target.clone()));
        inputs
    }

    /// Local inputs only: roots plus local/template edge targets.
    pub fn local_inputs(&self) -> BTreeSet<PathBuf> {
        let mut inputs = self.roots.clone();
        inputs.extend(
            self.edges
                .iter()
                .filter(|edge| edge.kind != SourceClosureEdgeKind::Library)
                .map(|edge| edge.target.clone()),
        );
        inputs
    }
}

use crate::LibraryImportBinding;
use crate::artifact_plan::ModuleId;
use crate::library::ResolvedLibraryModule;

#[derive(Clone, Default)]
struct LocalEdges {
    edges: Vec<(String, ModuleId)>,
    seen: HashSet<(String, ModuleId)>,
}

#[derive(Clone, Default)]
struct LibraryEdges {
    edges: Vec<LibraryImportBinding>,
    seen: HashSet<(String, ResolvedLibraryModule)>,
}

/// Resolved local and library import edges for an [`super::AnalyzedProgram`].
///
/// Package loading resolves import declarations and expands library bindings;
/// this carrier stores the resulting edges without resolving them itself. Target
/// assembly and MIR linking use these edges rather than infer dependencies from
/// node order. The default graph is empty. Insertion preserves the first
/// occurrence of each binding/target pair; it does not check node membership,
/// reject competing targets for one binding, or detect cycles.
///
/// Path-aware construction goes through [`ModuleGraphBuilder`], which binds
/// edge insertion to [`SourceClosureInventory`] recording in one step. The raw
/// [`Self::insert_local`] and [`Self::insert_library`] setters remain for
/// provenance-less reconstruction paths; calling them marks
/// [`Self::source_closure`] incomplete so an absent or partial inventory is
/// never mistaken for a known-empty source closure.
#[derive(Clone, Default)]
pub struct ModuleGraph {
    /// Local source edges: importer → insertion-ordered `(binding, imported module)` with O(1) dedup.
    local: BTreeMap<ModuleId, LocalEdges>,
    /// Library edges: importer → insertion-ordered expanded library bindings with O(1) dedup.
    library: BTreeMap<ModuleId, LibraryEdges>,
    /// Deterministic resolved-source inventory recorded by [`ModuleGraphBuilder`];
    /// marked incomplete when built via [`Self::default`], raw `insert_*`
    /// setters, or [`ModuleGraphBuilder::insert_local_without_provenance`].
    source_closure: SourceClosureInventory,
}

impl ModuleGraph {
    /// Record a local import binding from importer `from` to provider `to`.
    ///
    /// An identical binding/target pair is ignored; other edges append in call
    /// order. Both IDs should use the enclosing program's identity namespace.
    /// Neither endpoint has to be present in a node map for insertion to succeed.
    ///
    /// This raw setter does not record source-closure provenance and marks
    /// [`Self::source_closure`] incomplete so callers cannot mistake an absent
    /// inventory for a known-empty source closure. Path-aware graph
    /// construction should use [`ModuleGraphBuilder`].
    pub fn insert_local(&mut self, from: ModuleId, binding: String, to: ModuleId) {
        self.source_closure.mark_incomplete();
        self.insert_local_edge(from, binding, to);
    }

    fn insert_local_edge(&mut self, from: ModuleId, binding: String, to: ModuleId) {
        let entry = self.local.entry(from).or_default();
        if entry.seen.insert((binding.clone(), to.clone())) {
            entry.edges.push((binding, to));
        }
    }

    /// Record a resolved library binding for importer `from`.
    ///
    /// A matching binding name and resolved module keeps the first record,
    /// including its visibility and span; otherwise the record is appended.
    /// Resolution and expansion must be performed by the caller. `from` should
    /// use the enclosing program's identity namespace, but is not checked against
    /// its nodes. Insertion neither reads nor analyzes the library interface.
    ///
    /// This raw setter does not record source-closure provenance and marks
    /// [`Self::source_closure`] incomplete so callers cannot mistake an absent
    /// inventory for a known-empty source closure. Path-aware graph
    /// construction should use [`ModuleGraphBuilder`].
    pub fn insert_library(&mut self, from: ModuleId, binding: LibraryImportBinding) {
        self.source_closure.mark_incomplete();
        self.insert_library_edge(from, binding);
    }

    fn insert_library_edge(&mut self, from: ModuleId, binding: LibraryImportBinding) {
        let entry = self.library.entry(from).or_default();
        if entry
            .seen
            .insert((binding.binding.clone(), binding.module.clone()))
        {
            entry.edges.push(binding);
        }
    }

    /// Borrow the deterministic resolved source-closure inventory.
    ///
    /// Populated by [`ModuleGraphBuilder`] during package graph construction
    /// from loaded file paths and resolver results. Direct `insert_*` calls
    /// and [`ModuleGraphBuilder::insert_local_without_provenance`] mark it
    /// incomplete ([`SourceClosureInventory::is_complete`] returns `false`).
    pub fn source_closure(&self) -> &SourceClosureInventory {
        &self.source_closure
    }

    /// Borrow the `(binding, target)` edges from `from` in insertion order.
    ///
    /// An unknown importer or one with no local imports returns an empty slice.
    /// The graph does not guarantee that any target has an analyzed node.
    pub fn local_edges(&self, from: &ModuleId) -> &[(String, ModuleId)] {
        self.local
            .get(from)
            .map_or(&[], |entry| entry.edges.as_slice())
    }

    /// Iterate local targets across all importers in graph order.
    #[doc(hidden)]
    pub fn local_targets(&self) -> impl Iterator<Item = &ModuleId> {
        self.local
            .values()
            .flat_map(|entry| entry.edges.iter().map(|(_, target)| target))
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

/// Registered source-root handle returned by [`ModuleGraphBuilder::record_root`].
///
/// Private fields bind the resolved [`ModuleId`] to its recorded source path
/// so edge insertions cannot pair an ID with a different importer's path.
#[derive(Clone, Debug)]
pub(crate) struct SourceRoot {
    id: ModuleId,
    path: PathBuf,
}

/// Internal path-aware builder that binds [`ModuleGraph`] edge insertion to
/// [`SourceClosureInventory`] recording.
///
/// Preserves the insertion-ordered, O(1)-deduplicated edge index on
/// [`ModuleGraph`] and the deterministic sorted-set inventory semantics from
/// `#4087`/`#1874`.
///
/// Callers register each loaded file path via [`Self::record_root`]; files
/// absent from `path_to_id` are skipped without recording a root or edges.
/// Resolved local and template edges always record their source-closure edge
/// and insert into `ModuleGraph::local` when the target path is present in
/// `path_to_id`. Direct library edges always record their source-closure edge
/// and insert into `ModuleGraph::library` when a [`LibraryImportBinding`] is
/// supplied. Expanded library imports record both together.
pub(crate) struct ModuleGraphBuilder<'a> {
    graph: ModuleGraph,
    path_to_id: &'a BTreeMap<PathBuf, ModuleId>,
}

impl<'a> ModuleGraphBuilder<'a> {
    pub(crate) fn new(path_to_id: &'a BTreeMap<PathBuf, ModuleId>) -> Self {
        Self {
            graph: ModuleGraph {
                local: BTreeMap::new(),
                library: BTreeMap::new(),
                source_closure: SourceClosureInventory::complete_empty(),
            },
            path_to_id,
        }
    }

    /// Record `path` as a source root if it has a [`ModuleId`] in `path_to_id`.
    pub(crate) fn record_root(&mut self, path: &Path) -> Option<SourceRoot> {
        let id = self.path_to_id.get(path)?.clone();
        self.graph.source_closure.record_root(path.to_path_buf());
        Some(SourceRoot {
            id,
            path: path.to_path_buf(),
        })
    }

    /// Record a resolved local edge and insert its graph edge when mapped.
    pub(crate) fn insert_local(&mut self, root: &SourceRoot, binding: String, target: PathBuf) {
        if let Some(to) = self.path_to_id.get(&target).cloned() {
            self.graph
                .insert_local_edge(root.id.clone(), binding.clone(), to);
        }
        self.graph
            .source_closure
            .record_edge(SourceClosureEdge::local(root.path.clone(), binding, target));
    }

    /// Record a resolved template edge (retaining `alias`) and insert its graph
    /// edge when mapped.
    pub(crate) fn insert_template(
        &mut self,
        root: &SourceRoot,
        binding: String,
        alias: String,
        target: PathBuf,
    ) {
        if let Some(to) = self.path_to_id.get(&target).cloned() {
            self.graph
                .insert_local_edge(root.id.clone(), binding.clone(), to);
        }
        self.graph
            .source_closure
            .record_edge(SourceClosureEdge::template(
                root.path.clone(),
                binding,
                alias,
                target,
            ));
    }

    /// Record a resolved library edge and insert `library` into the graph when
    /// present.
    pub(crate) fn insert_library(
        &mut self,
        root: &SourceRoot,
        binding: String,
        target: PathBuf,
        library: Option<LibraryImportBinding>,
    ) {
        if let Some(library) = library {
            debug_assert_eq!(library.binding, binding);
            debug_assert_eq!(library.module.interface_path, target);
            self.graph.insert_library_edge(root.id.clone(), library);
        }
        self.graph
            .source_closure
            .record_edge(SourceClosureEdge::library(
                root.path.clone(),
                binding,
                target,
            ));
    }

    /// Insert a local linking edge whose source-path provenance is unavailable
    /// (for example, a carried external provider snapshot without its original
    /// interface path), marking [`SourceClosureInventory`] incomplete without
    /// synthesizing a source path.
    pub(crate) fn insert_local_without_provenance(
        &mut self,
        from: ModuleId,
        binding: String,
        to: ModuleId,
    ) {
        self.graph.insert_local_edge(from, binding, to);
        self.graph.source_closure.mark_incomplete();
    }

    /// Record and insert an expanded library import binding together.
    pub(crate) fn insert_expanded_library(
        &mut self,
        root: &SourceRoot,
        import: LibraryImportBinding,
    ) {
        let binding = import.binding.clone();
        let target = import.module.interface_path.clone();
        self.insert_library(root, binding, target, Some(import));
    }

    /// Consume the builder and return the populated [`ModuleGraph`].
    pub(crate) fn finish(self) -> ModuleGraph {
        self.graph
    }
}

#[cfg(test)]
#[path = "module_graph_test.rs"]
mod module_graph_test;
