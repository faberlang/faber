//! Mixed-build scheduling and on-demand lazy body reload helpers (F6, #344).
//!
//! Connects summary-only frontend skipping (`#339` F2) with transactional unit reconstruction
//! (`#343` F5) and package-scoped HIR validation (`#341` F4):
//!
//! 1. [`plan_mixed_build_nodes`] classifies every module into [`NodeExecutionPlan::SummarySkip`]
//!    (zero frontend analysis, zero HIR decode), [`NodeExecutionPlan::LazyReload`] (zero source
//!    analysis, validated cached HIR decode only because a freshly analyzed consumer demands its
//!    live `FileInterface` / `ProviderUnit`), or [`NodeExecutionPlan::FreshAnalyze`].
//! 2. [`reload_cached_provider`] reads only the single demanded provider's verified `.fab` blob
//!    from the pinned baseline generation, validates it through F5/F4 while keeping recursive
//!    local provider snapshots forbidden, attaches current live provider handles, and drops all
//!    partially constructed arenas on any failure.
//! 3. [`provider_unit_from_analyzed`] wraps a reconstructed [`AnalyzedModule`] as a coherent
//!    [`ProviderUnit`] handle for freshly analyzed consumers without re-analyzing the provider
//!    from source.

use std::collections::{BTreeMap, BTreeSet};

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{
    AnalyzeRequest, AnalyzedModule, PackageKernelTemplateAdmissions, ProviderUnit,
    ProviderUnitView, Session,
};

use super::exact_hit::PackageRouteKind;
use super::package_record::{PersistedModuleEntry, PersistedPackageAdmissionRecord};
use super::relocation::{ImportedReferenceTable, ProviderExportMap};
use super::transport_reuse::read_reusable_module_blob;
use super::unit_reconstruct::{
    ReconstructedUnit, UnitReconstructContext, UnitReconstructOutcome,
    reconstruct_package_unit_from_entry_with_external_providers,
};
use super::{ArtifactTier, PinnedGeneration};

/// Validated baseline bundle backing on-demand lazy body reload during mixed package builds.
pub struct LazyReloadContext<'a> {
    /// Pinned baseline generation whose verified blobs back both transport forwarding and lazy
    /// body reconstruction.
    pub pinned: &'a PinnedGeneration,
    /// Validated persisted admission record matching `pinned`.
    pub admission_record: &'a PersistedPackageAdmissionRecord,
    /// Expected package target name (for example `"wasm"`).
    pub expected_target: &'a str,
    /// Expected driver route kind (`Build` or `Emit`).
    pub expected_route: PackageRouteKind,
}

/// Per-module execution classification for a mixed incremental package build (`#344`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeExecutionPlan {
    /// Unchanged module satisfied solely by verified summaries and forwarded `.fab` bytes
    /// (zero frontend analysis and zero HIR decode).
    SummarySkip,
    /// Unchanged provider transitively demanded by at least one freshly analyzed consumer
    /// (zero source analysis; validated cached HIR reload supplies its live interface and
    /// `ProviderUnit` handle while its verified `.fab` bytes are still forwarded unchanged).
    LazyReload,
    /// Module that must run fresh frontend semantic analysis from source.
    FreshAnalyze,
}

/// Compute the minimal per-module execution plan for a mixed incremental package build.
///
/// Only unchanged modules transitively reachable from `must_analyze` along direct local import
/// edges are scheduled for [`NodeExecutionPlan::LazyReload`]; all other unchanged modules remain
/// [`NodeExecutionPlan::SummarySkip`] with zero HIR decode.
#[must_use]
pub fn plan_mixed_build_nodes(
    ordered_sources: &[String],
    local_edges_by_source: &BTreeMap<String, BTreeMap<String, String>>,
    must_analyze: &BTreeSet<String>,
) -> BTreeMap<String, NodeExecutionPlan> {
    let mut demanded: BTreeSet<String> = BTreeSet::new();
    let mut worklist: Vec<String> = Vec::new();
    for source in must_analyze {
        if let Some(edges) = local_edges_by_source.get(source) {
            for target in edges.values() {
                if !must_analyze.contains(target) && demanded.insert(target.clone()) {
                    worklist.push(target.clone());
                }
            }
        }
    }
    while let Some(current) = worklist.pop() {
        if let Some(edges) = local_edges_by_source.get(&current) {
            for target in edges.values() {
                if !must_analyze.contains(target) && demanded.insert(target.clone()) {
                    worklist.push(target.clone());
                }
            }
        }
    }

    let mut plan = BTreeMap::new();
    for source in ordered_sources {
        let decision = if must_analyze.contains(source) {
            NodeExecutionPlan::FreshAnalyze
        } else if demanded.contains(source) {
            NodeExecutionPlan::LazyReload
        } else {
            NodeExecutionPlan::SummarySkip
        };
        plan.insert(source.clone(), decision);
    }
    plan
}

/// Inputs required to lazily reconstruct one demanded unchanged provider unit.
pub struct LazyProviderReloadRequest<'a> {
    /// Active compilation session configured for this provider module.
    pub session: &'a Session,
    /// Per-unit analysis request carrying the current import contract.
    pub request: &'a AnalyzeRequest,
    /// Kernel template admissions for target admission checks.
    pub admissions: &'a PackageKernelTemplateAdmissions,
    /// Raw authored source text for diagnostic line context and frontmatter checks.
    pub source_text: &'a str,
    /// Live provider handles for already-available direct dependencies (local or external).
    pub current_providers: &'a ProviderUnitView,
    /// Verified non-local external library import spellings permitted in `artifact.provider_units`.
    ///
    /// Local provider spellings MUST never appear in this set.
    pub allowed_external_providers: &'a BTreeSet<String>,
    /// Optional F4 imported-reference relocation table for this module.
    ///
    /// When `None`, constructs an empty table bound to `entry.artifact.module` (standalone
    /// validation only; cross-module `DefId` entries are rejected by F4 validation).
    pub relocation_table: Option<&'a ImportedReferenceTable>,
    /// Optional current provider export map backing F4 relocation validation.
    ///
    /// When `None`, uses an empty [`ProviderExportMap`] so any non-empty relocation table fails
    /// closed with `IncompleteRelocation`.
    pub provider_exports: Option<&'a ProviderExportMap>,
}

/// Failure outcome of attempting to lazily reconstruct a demanded cached provider.
///
/// Strictly separates discardable cache failures ([`Self::Fallback`]) from genuine source or
/// target diagnostics ([`Self::Diagnostics`]).
#[derive(Debug)]
pub enum LazyReloadFailure {
    /// Cache entry or blob was missing, corrupt, stale, or failed validation; caller must fall
    /// back safely to fresh source analysis with zero leaked partial arenas.
    Fallback {
        /// Normalized package-relative source path of the demanded provider.
        source: String,
        /// Structured failure reason.
        detail: String,
    },
    /// Reconstruction succeeded structurally, but source peeling or target admission emitted
    /// genuine diagnostics that must be preserved verbatim.
    Diagnostics(Vec<Diagnostic>),
}

/// Lazily read, validate, and reconstruct a single demanded unchanged provider unit from the
/// pinned baseline generation via F5 (`unit_reconstruct`) and F4 (`hir_validation`).
///
/// Strictly transactional: on any failure, zero partial arenas escape.
///
/// # Errors
///
/// Returns [`LazyReloadFailure::Fallback`] for missing/corrupt/stale/ineligible cache state or
/// [`LazyReloadFailure::Diagnostics`] for genuine source/target refusals.
pub fn reload_cached_provider(
    lazy_ctx: &LazyReloadContext<'_>,
    source_path: &str,
    req: &LazyProviderReloadRequest<'_>,
) -> Result<ReconstructedUnit, LazyReloadFailure> {
    let record = lazy_ctx.admission_record;
    let Some(entry) = lookup_persisted_entry(record, source_path) else {
        return Err(LazyReloadFailure::Fallback {
            source: source_path.to_owned(),
            detail: "module absent from baseline admission record".to_owned(),
        });
    };
    let Some(artifact) = lazy_ctx.pinned.manifest().artifacts.iter().find(|cand| {
        cand.module.source_path == source_path
            && cand.tier == ArtifactTier::Hir
            && cand.payload_digest == entry.payload_digest
    }) else {
        return Err(LazyReloadFailure::Fallback {
            source: source_path.to_owned(),
            detail: "HIR artifact missing from pinned generation manifest".to_owned(),
        });
    };
    let bytes = match read_reusable_module_blob(lazy_ctx.pinned, artifact, source_path) {
        Ok(bytes) => bytes,
        Err(reason) => {
            return Err(LazyReloadFailure::Fallback {
                source: source_path.to_owned(),
                detail: reason.to_string(),
            });
        }
    };
    if bytes.len() as u64 != entry.payload_digest.byte_len {
        return Err(LazyReloadFailure::Fallback {
            source: source_path.to_owned(),
            detail: format!(
                "blob byte length mismatch: expected {}, found {}",
                entry.payload_digest.byte_len,
                bytes.len()
            ),
        });
    }

    let owned_relocation_table = if req.relocation_table.is_none() {
        match ImportedReferenceTable::new(entry.artifact.module.clone(), Vec::new()) {
            Ok(table) => Some(table),
            Err(err) => {
                return Err(LazyReloadFailure::Fallback {
                    source: source_path.to_owned(),
                    detail: format!("failed to construct relocation table: {err}"),
                });
            }
        }
    } else {
        None
    };
    let Some(relocation_table) = req.relocation_table.or(owned_relocation_table.as_ref()) else {
        return Err(LazyReloadFailure::Fallback {
            source: source_path.to_owned(),
            detail: "missing relocation table for lazy reload".to_owned(),
        });
    };
    let empty_provider_exports = ProviderExportMap::new();
    let provider_exports = req.provider_exports.unwrap_or(&empty_provider_exports);
    let reconstruct_ctx = UnitReconstructContext {
        session: req.session,
        request: req.request,
        admissions: req.admissions,
        expected_derivation_digest: &record.exact_key.derivation_digest,
        expected_policy_digest: &record.policy.digest,
        expected_target: lazy_ctx.expected_target,
        expected_route: lazy_ctx.expected_route,
        source_text: Some(req.source_text),
        provider_exports,
        current_providers: req.current_providers,
    };

    match reconstruct_package_unit_from_entry_with_external_providers(
        record,
        entry,
        &bytes,
        relocation_table,
        req.allowed_external_providers,
        &reconstruct_ctx,
    ) {
        UnitReconstructOutcome::Reconstructed(reconstructed) => Ok(reconstructed),
        UnitReconstructOutcome::FallbackToSource(reason) => Err(LazyReloadFailure::Fallback {
            source: source_path.to_owned(),
            detail: reason.to_string(),
        }),
        UnitReconstructOutcome::SourceError(diags) | UnitReconstructOutcome::TargetError(diags) => {
            Err(LazyReloadFailure::Diagnostics(diags))
        }
    }
}

/// Build a coherent [`ProviderUnit`] handle from a reconstructed [`AnalyzedModule`] so freshly
/// analyzed consumers reuse the lazily reloaded arena instead of re-analyzing from source.
#[must_use]
pub fn provider_unit_from_analyzed(unit: &AnalyzedModule) -> ProviderUnit {
    ProviderUnit {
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
    }
}

fn lookup_persisted_entry<'a>(
    record: &'a PersistedPackageAdmissionRecord,
    source_path: &str,
) -> Option<&'a PersistedModuleEntry> {
    record
        .manifest_metadata
        .modules
        .iter()
        .find(|candidate| candidate.source == source_path)
}

#[cfg(test)]
#[path = "lazy_reload_test.rs"]
mod lazy_reload_test;
