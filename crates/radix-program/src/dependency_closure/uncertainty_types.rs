//! Fail-closed uncertainty types for package dependency closure queries.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use radix_module::hir::DefId;
use radix_semantic::dependency_facts::DependencyModuleKey;

use super::types::ClosureOwnerKey;
use crate::analyze::ModuleId;

/// Location where incomplete or missing dependency evidence was encountered.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UncertaintySource {
    /// Reachable owner carrying an incomplete row or missing owner row.
    Owner(ClosureOwnerKey),
    /// Package module lacking a dependency fact table.
    Module(ModuleId),
    /// External module key lacking dependency evidence.
    ExternalModule(DependencyModuleKey),
}

/// Concrete target set affected by one fail-closed uncertainty record.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AffectedRetention {
    /// Finite candidates retained from an open callable call site.
    OpenCallableCandidates {
        /// Retained candidate owners.
        targets: BTreeSet<ClosureOwnerKey>,
        /// Open callable kind label.
        open_kind: String,
        /// Human-readable reason.
        reason: String,
    },
    /// Methods retained because receiver dispatch could not be statically closed.
    RetainApplicableMethods {
        /// Requested method name.
        method_name: String,
        /// Interface definition ID when dispatching through an interface.
        interface_def: Option<DefId>,
        /// Matching method owners retained across the package.
        retained: BTreeSet<ClosureOwnerKey>,
    },
    /// Broad callable retention triggered by an unresolved indirect call.
    RetainCallableSet {
        /// Explanation of why closure failed.
        reason: String,
        /// Retained callable owners (functions, methods, nested closures).
        retained: BTreeSet<ClosureOwnerKey>,
    },
    /// Known route's built-in leaf family retained due to unresolved route operands.
    RetainRouteFamily {
        /// Leaf family name (e.g. `"fs"`, `"stdio"`, `"channel"`).
        leaf_family: String,
        /// Canonical route spelling.
        canonical_route: String,
    },
    /// All local `answer` handlers retained due to dynamic lookup or dynamic route.
    RetainAllLocalHandlers {
        /// Explanation of why all local handlers were retained.
        reason: String,
        /// Retained local handler owners.
        retained: BTreeSet<ClosureOwnerKey>,
    },
    /// Arbitrary built-in routes may be demanded (e.g. `DynamicRoute`).
    RetainArbitraryBuiltins {
        /// Explanation of why built-in pruning is blocked.
        reason: String,
    },
    /// All owners in a module retained (e.g. missing owner row or unresolved import member).
    RetainModuleOwners {
        /// Affected module ID.
        module: ModuleId,
        /// Reason for whole-module retention.
        reason: String,
        /// Retained owner keys.
        retained: BTreeSet<ClosureOwnerKey>,
    },
    /// All declaration owners in a module retained (e.g. missing type metadata).
    RetainModuleDeclarations {
        /// Affected module ID.
        module: ModuleId,
        /// Reason for declaration retention.
        reason: String,
        /// Retained declaration keys.
        retained: BTreeSet<ClosureOwnerKey>,
    },
    /// All nested callables owned by `parent` retained.
    RetainNestedCallables {
        /// Enclosing parent owner.
        parent: ClosureOwnerKey,
        /// Retained nested callable owners.
        retained: BTreeSet<ClosureOwnerKey>,
    },
    /// Cross-module edge targeted a module lacking a dependency fact table.
    MissingModuleEvidence {
        /// Missing module identity.
        module: DependencyModuleKey,
        /// Optional member or qualified symbol hint.
        target_hint: Option<String>,
    },
    /// Reachable owner had no row in its module's `DependencyFactTable`.
    MissingOwnerRow {
        /// Owner missing its evidence row.
        owner: ClosureOwnerKey,
        /// Applicable module owners conservatively retained.
        module_retained: BTreeSet<ClosureOwnerKey>,
    },
    /// Unanalyzed or skipped HIR form forced conservative module retention.
    SkippedForm {
        /// Label of the skipped form.
        form: String,
        /// Applicable owners conservatively retained.
        retained: BTreeSet<ClosureOwnerKey>,
    },
}

impl AffectedRetention {
    const fn rank(&self) -> u8 {
        match self {
            Self::OpenCallableCandidates { .. } => 0,
            Self::RetainApplicableMethods { .. } => 1,
            Self::RetainCallableSet { .. } => 2,
            Self::RetainRouteFamily { .. } => 3,
            Self::RetainAllLocalHandlers { .. } => 4,
            Self::RetainArbitraryBuiltins { .. } => 5,
            Self::RetainModuleOwners { .. } => 6,
            Self::RetainModuleDeclarations { .. } => 7,
            Self::RetainNestedCallables { .. } => 8,
            Self::MissingModuleEvidence { .. } => 9,
            Self::MissingOwnerRow { .. } => 10,
            Self::SkippedForm { .. } => 11,
        }
    }
}

impl Ord for AffectedRetention {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (
                Self::OpenCallableCandidates {
                    targets: a_t,
                    open_kind: a_k,
                    reason: a_r,
                },
                Self::OpenCallableCandidates {
                    targets: b_t,
                    open_kind: b_k,
                    reason: b_r,
                },
            ) => a_k
                .cmp(b_k)
                .then_with(|| a_r.cmp(b_r))
                .then_with(|| a_t.cmp(b_t)),
            (
                Self::RetainApplicableMethods {
                    method_name: a_m,
                    interface_def: a_i,
                    retained: a_r,
                },
                Self::RetainApplicableMethods {
                    method_name: b_m,
                    interface_def: b_i,
                    retained: b_r,
                },
            ) => a_m
                .cmp(b_m)
                .then_with(|| a_i.map(|d| d.0).cmp(&b_i.map(|d| d.0)))
                .then_with(|| a_r.cmp(b_r)),
            (
                Self::RetainCallableSet {
                    reason: a_r,
                    retained: a_s,
                },
                Self::RetainCallableSet {
                    reason: b_r,
                    retained: b_s,
                },
            )
            | (
                Self::RetainAllLocalHandlers {
                    reason: a_r,
                    retained: a_s,
                },
                Self::RetainAllLocalHandlers {
                    reason: b_r,
                    retained: b_s,
                },
            ) => a_r.cmp(b_r).then_with(|| a_s.cmp(b_s)),
            (
                Self::RetainRouteFamily {
                    leaf_family: a_f,
                    canonical_route: a_c,
                },
                Self::RetainRouteFamily {
                    leaf_family: b_f,
                    canonical_route: b_c,
                },
            ) => a_f.cmp(b_f).then_with(|| a_c.cmp(b_c)),
            (
                Self::RetainArbitraryBuiltins { reason: a },
                Self::RetainArbitraryBuiltins { reason: b },
            ) => a.cmp(b),
            (
                Self::RetainModuleOwners {
                    module: a_m,
                    reason: a_r,
                    retained: a_s,
                },
                Self::RetainModuleOwners {
                    module: b_m,
                    reason: b_r,
                    retained: b_s,
                },
            )
            | (
                Self::RetainModuleDeclarations {
                    module: a_m,
                    reason: a_r,
                    retained: a_s,
                },
                Self::RetainModuleDeclarations {
                    module: b_m,
                    reason: b_r,
                    retained: b_s,
                },
            ) => a_m
                .cmp(b_m)
                .then_with(|| a_r.cmp(b_r))
                .then_with(|| a_s.cmp(b_s)),
            (
                Self::RetainNestedCallables {
                    parent: a_p,
                    retained: a_r,
                },
                Self::RetainNestedCallables {
                    parent: b_p,
                    retained: b_r,
                },
            ) => a_p.cmp(b_p).then_with(|| a_r.cmp(b_r)),
            (
                Self::MissingModuleEvidence {
                    module: a_m,
                    target_hint: a_h,
                },
                Self::MissingModuleEvidence {
                    module: b_m,
                    target_hint: b_h,
                },
            ) => a_m.cmp(b_m).then_with(|| a_h.cmp(b_h)),
            (
                Self::MissingOwnerRow {
                    owner: a_o,
                    module_retained: a_r,
                },
                Self::MissingOwnerRow {
                    owner: b_o,
                    module_retained: b_r,
                },
            ) => a_o.cmp(b_o).then_with(|| a_r.cmp(b_r)),
            (
                Self::SkippedForm {
                    form: a_f,
                    retained: a_r,
                },
                Self::SkippedForm {
                    form: b_f,
                    retained: b_r,
                },
            ) => a_f.cmp(b_f).then_with(|| a_r.cmp(b_r)),
            _ => self.rank().cmp(&other.rank()),
        }
    }
}

impl PartialOrd for AffectedRetention {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Structured record of incomplete or absent evidence encountered during closure.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UncertaintyRecord {
    /// Owner or module where the uncertainty originated.
    pub source: UncertaintySource,
    /// Structured label matching the `IncompleteEvidenceReason` or missing-evidence kind.
    pub reason_label: String,
    /// Target set conservatively retained as a result.
    pub affected: AffectedRetention,
}
