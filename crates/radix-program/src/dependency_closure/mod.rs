//! Read-only, non-mutating package dependency closure query over direct dependency facts.
//!
//! Builds per-module [`DependencyFactTable`]s on demand from an [`AnalyzedProgram`]
//! (without mutating HIR, diagnostics, source selection, MIR lowering, or emission)
//! and computes deterministic reachable sets from selected artifact roots:
//!
//! - executable entry (`ClosureRootSelection::for_entry` / `for_entry_conservative`),
//! - selected tests (`ClosureRootSelection::for_selected_tests`),
//! - retained library exports (`ClosureRootSelection::for_library_exports`),
//! - externally callable local `answer` route handlers,
//! - observable runtime constant initializers, and
//! - implicit side-table callbacks (such as custom tensor edge policies).
//!
//! Cross-module target translation follows local imports, namespace aliases,
//! selective imports, transitive re-exports, struct/space methods, nested
//! closures, and cross-module recursion. Compile-time demand
//! (`TypeSignature`, `CompileTimeType`, `DependencyPhase::CompileTime`) stays
//! distinct from runtime demand (bodies, constants, layouts, metadata, default
//! initializers, routes, and leaf services). Incomplete or absent evidence always
//! fails closed against the affected target set.

use std::collections::BTreeMap;

use radix_semantic::dependency_facts::{DependencyFactTable, DependencyModuleKey};

use crate::analyze::{AnalyzedProgram, ModuleId};

mod engine;
mod index;
mod index_hir;
mod reason_types;
mod roots;
mod translate;
mod translate_reexport;
mod types;
mod uncertainty;
mod uncertainty_routes;
mod uncertainty_types;

pub use types::{
    AffectedRetention, ClosureNode, ClosureOwnerKey, ClosureRoot, ClosureRootSelection,
    NodeReachability, PackageDependencyClosure, ReachabilityReason, ReachablePhase, ReexportHop,
    TranslationProvenance, UncertaintyRecord, UncertaintySource,
};

/// Compute the read-only package dependency closure over `package` from `roots`.
///
/// Builds each participating module's [`DependencyFactTable`] on demand without
/// mutating `package`, its HIR, diagnostics, or lowering state.
#[must_use]
pub fn compute_package_dependency_closure(
    package: &AnalyzedProgram,
    roots: &ClosureRootSelection,
) -> PackageDependencyClosure {
    compute_package_dependency_closure_with_tables(package, &BTreeMap::new(), roots)
}

/// Compute the package dependency closure over `package` supplemented by `extra_tables`.
///
/// Allows callers to supply pre-analyzed library module tables (or synthetic test
/// tables representing missing/incomplete evidence) alongside `package.nodes`.
/// If an entry in `extra_tables` matches an existing module key in `package`, it
/// supersedes that module's computed fact table for this query only.
#[must_use]
pub fn compute_package_dependency_closure_with_tables(
    package: &AnalyzedProgram,
    extra_tables: &BTreeMap<DependencyModuleKey, DependencyFactTable>,
    roots: &ClosureRootSelection,
) -> PackageDependencyClosure {
    let index = index::PackageClosureIndex::build(package, extra_tables);
    engine::run_closure(&index, roots)
}

/// Compute a dependency closure directly from standalone [`DependencyFactTable`]s.
///
/// Useful for inspecting library subgraphs or testing cross-module translation
/// and fail-closed uncertainty rules without constructing a full [`AnalyzedProgram`].
#[must_use]
pub fn compute_dependency_closure_from_tables(
    entry_module: Option<ModuleId>,
    tables: &BTreeMap<ModuleId, DependencyFactTable>,
    roots: &ClosureRootSelection,
) -> PackageDependencyClosure {
    let index = index::PackageClosureIndex::from_tables(entry_module, tables);
    engine::run_closure(&index, roots)
}

#[cfg(test)]
#[path = "dependency_closure_test.rs"]
mod tests;

#[cfg(test)]
#[path = "dependency_closure_regressions_test.rs"]
mod regression_tests;

#[cfg(all(test, feature = "package-mir"))]
#[path = "dependency_closure_compare_test.rs"]
mod compare_tests;
