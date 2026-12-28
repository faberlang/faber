//! Read-only, owner-indexed direct dependency facts for analyzed HIR.
//!
//! [`analyze_dependency_facts`] complements [`crate::function_facts::FunctionFactTable`]
//! and [`crate::resolved_use::ResolvedUseIndex`] without altering failure propagation,
//! callable discipline, diagnostics, or enabling any pruning.
//!
//! Key invariants:
//! - Functions, struct methods, constant initializers, module entry, and nested
//!   callables have distinct [`DependencyOwner`] keys so edges never migrate.
//! - Import declarations are stored in [`DependencyFactTable::imports`] separately
//!   from owner edges; merely declaring an import creates no owner dependency.
//! - Missing owner rows (`get(owner) == None`) denote absent evidence and must
//!   not authorize pruning; only present rows marked [`EvidenceStatus::Complete`]
//!   with empty edge sets are verified empty for the analyzed aspects.
//! - Calls inside handled regions (`fac`/`cape`, `capta`, `call ⊥ default`,
//!   `if ... catch`, and conversion recovery) are always recorded with
//!   [`DependencyEdgeProvenance::inside_handled_region`] set, even though
//!   `FunctionFact.call_edges` suppresses them for failure propagation.
//! - Every map and set in [`DependencyFactTable`] uses ordered collections so
//!   enumeration is deterministic regardless of input item order or hash seeds.

mod callables;
mod closures;
mod collector;
mod imports;
mod provenance;
mod remap;
mod routes;
mod routes_classify;
mod table;
mod type_cache;
mod type_refs;
mod types;

#[cfg(test)]
#[path = "callables_soundness_test.rs"]
mod callables_soundness_tests;
#[cfg(test)]
#[path = "callables_test.rs"]
mod callables_tests;
#[cfg(test)]
#[path = "provenance_test.rs"]
mod provenance_tests;
#[cfg(test)]
#[path = "routes_soundness_test.rs"]
mod routes_soundness_tests;
#[cfg(test)]
#[path = "routes_test.rs"]
mod routes_tests;
#[cfg(test)]
#[path = "dependency_facts_soundness_test.rs"]
mod soundness_tests;
#[cfg(test)]
#[path = "dependency_facts_test.rs"]
mod tests;
#[cfg(test)]
#[path = "type_refs_soundness_test.rs"]
mod type_refs_soundness_tests;
#[cfg(test)]
#[path = "type_refs_test.rs"]
mod type_refs_tests;

pub use collector::DependencyAnalysisInput;
pub use provenance::{
    DependencyEvidenceOrigin, DependencyFactInvalidation, DependencyFactProvenance,
    GAP_DEFAULT_OR_EMPTY, GAP_IMPORTED_AD_ROUTES, GAP_INVALIDATED_BY_MUTATION,
    GAP_LOSSY_RESOLVER_SYMBOLS, GAP_MISSING_PACKAGE_IDENTITIES, GAP_MISSING_PRESENTATION,
    GAP_REDUCED_PROVIDER_UNIT, GAP_UNVERIFIED_PROVIDER_REVISION, ValidatedDependencyFacts,
    compute_module_revision, compute_type_arena_revision, hash_provider_revisions,
};
pub use remap::{
    REMAP_OWNER_COLLISION_REASON, REMAP_TARGET_COLLISION_REASON, remap_dependency_facts,
};
pub use routes::{
    HostContractFact, HostContractOrigin, LocalHandlerDeclaration, LocalHandlerRegistration,
    RouteEvidence, RouteEvidenceKind, RouteIdentity, RouteOperandEvidence, RouteOperandRole,
    RouteOperandValue, StaticHandlerOp,
};
pub use table::{
    DependencyFactTable, ImportBindingKind, ImportDeclarationFact, IntrinsicCallFact,
    NestedCallableMetadata, OpenCallableKind, OpenCallableSet,
};
pub use type_refs::{TypeDemandRole, TypeDependencyFact};
pub use types::{
    DependencyEdge, DependencyEdgeKind, DependencyEdgeProvenance, DependencyModuleKey,
    DependencyOwner, DependencyPhase, DependencyTarget, EvidenceStatus, IncompleteEvidenceReason,
    OwnerDependencyRow,
};

/// Build deterministic, owner-indexed direct dependency facts for one analyzed unit.
///
/// This read-only analysis does not mutate HIR, emit diagnostics, access files,
/// alter `FunctionFactTable` or `ResolvedUseIndex`, or perform pruning.
#[must_use]
pub fn analyze_dependency_facts(input: &DependencyAnalysisInput<'_>) -> DependencyFactTable {
    collector::collect_dependency_facts(input)
}

/// Build direct dependency facts while reading pre-alias route spellings from `presentation`.
///
/// Identical to [`analyze_dependency_facts`] except that `HirExpressionKind::Route`
/// nodes also recover their authored pre-alias spelling when recorded in `presentation`.
#[must_use]
pub fn analyze_dependency_facts_with_presentation(
    input: &DependencyAnalysisInput<'_>,
    presentation: &radix_hir::HirPresentation,
) -> DependencyFactTable {
    collector::collect_dependency_facts_with_presentation(input, Some(presentation))
}
