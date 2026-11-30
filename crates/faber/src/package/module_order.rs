//! Dependency-first local module ordering shared by package source folds.
//!
//! The walk is a DFS postorder over resolved local import edges. It is a shared
//! algorithm, not target policy: callers decide which units to emit and how to
//! name their outputs.

use std::collections::BTreeSet;

use radix::program::analyze::{AnalyzedProgram, ModuleId};

/// Append an import-graph DFS postorder using package-scoped module identities.
///
/// Mark before recursion to terminate cycles; this guarantees termination, not cycle rejection
/// or a true dependency ordering within a cycle. The caller owns `visited` and `order` so
/// disconnected graph components can share one traversal. Missing IDs may be appended and are
/// skipped by consumers that look up actual nodes.
pub(super) fn visit(
    package: &AnalyzedProgram,
    id: &ModuleId,
    visited: &mut BTreeSet<ModuleId>,
    order: &mut Vec<ModuleId>,
) {
    if !visited.insert(id.clone()) {
        return;
    }
    for successor in package.imports.local_successors(id) {
        visit(package, successor, visited, order);
    }
    order.push(id.clone());
}
