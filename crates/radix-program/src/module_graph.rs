//! Indexed local and library import edge storage for analyzed package graphs.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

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
#[derive(Clone, Default)]
pub struct ModuleGraph {
    /// Local source edges: importer → insertion-ordered `(binding, imported module)` with O(1) dedup.
    local: BTreeMap<ModuleId, LocalEdges>,
    /// Library edges: importer → insertion-ordered expanded library bindings with O(1) dedup.
    library: BTreeMap<ModuleId, LibraryEdges>,
}

impl ModuleGraph {
    /// Record a local import binding from importer `from` to provider `to`.
    ///
    /// An identical binding/target pair is ignored; other edges append in call
    /// order. Both IDs should use the enclosing program's identity namespace.
    /// Neither endpoint has to be present in a node map for insertion to succeed.
    pub fn insert_local(&mut self, from: ModuleId, binding: String, to: ModuleId) {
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
    pub fn insert_library(&mut self, from: ModuleId, binding: LibraryImportBinding) {
        let entry = self.library.entry(from).or_default();
        if entry
            .seen
            .insert((binding.binding.clone(), binding.module.clone()))
        {
            entry.edges.push(binding);
        }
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
    pub(crate) fn local_targets(&self) -> impl Iterator<Item = &ModuleId> {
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

#[cfg(test)]
#[path = "module_graph_test.rs"]
mod module_graph_test;
