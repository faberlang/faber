//! Public data types for package-level dependency closure queries.
//!
//! All collections use ordered maps and sets (`BTreeMap` / `BTreeSet`) so
//! reachable sets, predecessor reason chains, and uncertainty records are
//! deterministic and invariant under input or module insertion permutation.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use radix_module::hir::DefId;
use radix_semantic::dependency_facts::{DependencyModuleKey, DependencyOwner, DependencyPhase};

pub use super::reason_types::{ReachabilityReason, ReexportHop, TranslationProvenance};
pub use super::uncertainty_types::{AffectedRetention, UncertaintyRecord, UncertaintySource};
use crate::analyze::ModuleId;

/// Canonical identity of one dependency owner inside a package module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClosureOwnerKey {
    /// Package-qualified owning module identity.
    pub module: ModuleId,
    /// Module-local owner identity (function, method, constant, entry, nested, declaration).
    pub owner: DependencyOwner,
}

impl ClosureOwnerKey {
    /// Construct a new owner key.
    #[must_use]
    pub const fn new(module: ModuleId, owner: DependencyOwner) -> Self {
        Self { module, owner }
    }
}

/// Reachable node in the package dependency closure graph.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClosureNode {
    /// Analyzed declaration, callable, constant initializer, entry, or nested closure.
    Owner(ClosureOwnerKey),
    /// Participating package module owning at least one reachable node.
    Module(ModuleId),
    /// Built-in leaf service family demanded by a reachable route (`"fs"`, `"stdio"`, etc.).
    Service(String),
    /// Canonical route identity demanded by a reachable route expression or handler.
    Route(String),
    /// Target belonging to a module whose dependency table is absent from the package graph.
    ExternalTarget {
        /// Owning external/missing module key.
        module: DependencyModuleKey,
        /// Optional member or qualified symbol hint.
        symbol: Option<String>,
    },
}

/// Root seed selected for a package dependency closure query.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ClosureRoot {
    /// Executable module entry body (`DependencyOwner::Entry`).
    Entry(ModuleId),
    /// Explicit owner key (function, method, constant, declaration, nested callable).
    Owner(ClosureOwnerKey),
    /// Selected test function identified by owning module and test name.
    Test {
        /// Owning module ID.
        module: ModuleId,
        /// Test case name or HIR function name.
        name: String,
    },
    /// Selected test function identified by owning module and HIR `DefId`.
    TestDef {
        /// Owning module ID.
        module: ModuleId,
        /// Local HIR function definition ID.
        def_id: DefId,
    },
    /// Retained exported symbol (function, type, const, or handler).
    Export {
        /// Owning module ID.
        module: ModuleId,
        /// Exported member name.
        name: String,
    },
    /// Externally callable local `answer` / `@ ad` route handler.
    LocalRouteHandler {
        /// Owning module ID.
        module: ModuleId,
        /// Canonical route string.
        route: String,
    },
    /// Observable runtime top-level constant initializer root.
    ConstantInit {
        /// Owning module ID.
        module: ModuleId,
        /// Local HIR constant definition ID.
        def_id: DefId,
    },
    /// Implicit callback retained by side-table metadata (e.g. tensor edge policy).
    ImplicitCallback {
        /// Owning module ID.
        module: ModuleId,
        /// Local callback definition ID.
        def_id: DefId,
        /// Callback role label (`"remap"`, `"transform"`, etc.).
        role: String,
    },
}

impl ClosureRoot {
    const fn rank(&self) -> u8 {
        match self {
            Self::Entry(_) => 0,
            Self::Owner(_) => 1,
            Self::Test { .. } => 2,
            Self::TestDef { .. } => 3,
            Self::Export { .. } => 4,
            Self::LocalRouteHandler { .. } => 5,
            Self::ConstantInit { .. } => 6,
            Self::ImplicitCallback { .. } => 7,
        }
    }
}

impl Ord for ClosureRoot {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Entry(a), Self::Entry(b)) => a.cmp(b),
            (Self::Owner(a), Self::Owner(b)) => a.cmp(b),
            (
                Self::Test {
                    module: am,
                    name: an,
                },
                Self::Test {
                    module: bm,
                    name: bn,
                },
            )
            | (
                Self::Export {
                    module: am,
                    name: an,
                },
                Self::Export {
                    module: bm,
                    name: bn,
                },
            ) => am.cmp(bm).then_with(|| an.cmp(bn)),
            (
                Self::TestDef {
                    module: am,
                    def_id: ad,
                },
                Self::TestDef {
                    module: bm,
                    def_id: bd,
                },
            )
            | (
                Self::ConstantInit {
                    module: am,
                    def_id: ad,
                },
                Self::ConstantInit {
                    module: bm,
                    def_id: bd,
                },
            ) => am.cmp(bm).then_with(|| ad.0.cmp(&bd.0)),
            (
                Self::LocalRouteHandler {
                    module: am,
                    route: ar,
                },
                Self::LocalRouteHandler {
                    module: bm,
                    route: br,
                },
            ) => am.cmp(bm).then_with(|| ar.cmp(br)),
            (
                Self::ImplicitCallback {
                    module: am,
                    def_id: ad,
                    role: ar,
                },
                Self::ImplicitCallback {
                    module: bm,
                    def_id: bd,
                    role: br,
                },
            ) => am
                .cmp(bm)
                .then_with(|| ad.0.cmp(&bd.0))
                .then_with(|| ar.cmp(br)),
            _ => self.rank().cmp(&other.rank()),
        }
    }
}

impl PartialOrd for ClosureRoot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Configuration describing which roots seed a dependency closure query.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClosureRootSelection {
    /// Include `package.entry` (when present) as an executable [`ClosureRoot::Entry`].
    pub use_program_entry: bool,
    /// Include every discovered HIR test function across participating modules.
    pub include_all_tests: bool,
    /// Selected `(module, test_name)` pairs.
    pub selected_tests: BTreeSet<(ModuleId, String)>,
    /// Selected test names matching any module's HIR test items.
    pub selected_test_names: BTreeSet<String>,
    /// Include all public exports from participating modules.
    pub include_public_exports: bool,
    /// Explicit `(module, export_name)` exports to retain.
    pub explicit_exports: BTreeSet<(ModuleId, String)>,
    /// Conservatively include externally callable local `answer` route handlers.
    pub include_local_route_handlers: bool,
    /// Conservatively include top-level constant initializer roots across modules.
    pub include_observable_initializers: bool,
    /// Conservatively include implicit side-table callbacks (e.g. custom edge policies).
    pub include_implicit_callbacks: bool,
    /// Additional explicit roots.
    pub explicit_roots: Vec<ClosureRoot>,
}

impl ClosureRootSelection {
    /// Empty root selection with no automatic roots enabled.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Root selection anchored at `package.entry` only (plus explicit roots if added).
    #[must_use]
    pub fn for_entry() -> Self {
        Self {
            use_program_entry: true,
            ..Self::default()
        }
    }

    /// Root selection conservatively retaining local handlers, initializers, and callbacks.
    #[must_use]
    pub fn for_entry_conservative() -> Self {
        Self {
            use_program_entry: true,
            include_local_route_handlers: true,
            include_observable_initializers: true,
            include_implicit_callbacks: true,
            ..Self::default()
        }
    }

    /// Root selection targeting specific test names across the package.
    #[must_use]
    pub fn for_selected_tests<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            selected_test_names: names.into_iter().map(Into::into).collect(),
            include_implicit_callbacks: true,
            ..Self::default()
        }
    }

    /// Root selection retaining all public exports across participating modules.
    #[must_use]
    pub fn for_library_exports() -> Self {
        Self {
            include_public_exports: true,
            include_local_route_handlers: true,
            include_implicit_callbacks: true,
            ..Self::default()
        }
    }
}

/// Phase reachability flags for a single closure node.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReachablePhase {
    /// Required for compile-time validation, signatures, aliases, or specialization.
    pub compile_time: bool,
    /// Required for runtime execution, layouts, metadata, initializers, or services.
    pub runtime: bool,
}

impl ReachablePhase {
    /// Record a demand phase, returning `true` if either flag changed from `false` to `true`.
    pub fn record(&mut self, phase: DependencyPhase) -> bool {
        match phase {
            DependencyPhase::CompileTime => {
                let changed = !self.compile_time;
                self.compile_time = true;
                changed
            }
            DependencyPhase::Runtime => {
                let changed = !self.runtime;
                self.runtime = true;
                changed
            }
        }
    }
}

/// Reachability state and deterministic predecessor reason for one node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeReachability {
    /// Compile-time vs runtime demand flags.
    pub phase: ReachablePhase,
    /// Deterministic predecessor reason recorded when this node was first reached.
    pub first_reason: ReachabilityReason,
}

/// Deterministic, read-only package dependency closure computed from selected roots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageDependencyClosure {
    /// Sorted, deduplicated roots that seeded the query.
    pub roots: BTreeSet<ClosureRoot>,
    /// All reachable nodes mapped to their phase flags and predecessor reason.
    pub nodes: BTreeMap<ClosureNode, NodeReachability>,
    /// Owners demanded during compile-time validation, signatures, or specialization.
    pub compile_time_owners: BTreeSet<ClosureOwnerKey>,
    /// Owners demanded for runtime execution, layouts, metadata, or initializers.
    pub runtime_owners: BTreeSet<ClosureOwnerKey>,
    /// Participating package modules containing at least one reachable owner.
    pub reachable_modules: BTreeSet<ModuleId>,
    /// Built-in leaf service families demanded by reachable routes.
    pub reachable_services: BTreeSet<String>,
    /// Canonical route strings demanded or served inside the closure.
    pub retained_routes: BTreeSet<String>,
    /// Local `answer` route handler owners retained in the closure.
    pub retained_local_handlers: BTreeSet<ClosureOwnerKey>,
    /// External targets whose owning module lacks a dependency table in this query.
    pub external_targets: BTreeSet<(DependencyModuleKey, Option<String>)>,
    /// Missing module keys encountered during cross-module translation.
    pub missing_modules: BTreeSet<DependencyModuleKey>,
    /// Fail-closed uncertainty records collected during closure computation.
    pub uncertainties: BTreeSet<UncertaintyRecord>,
    /// Set when `DynamicRoute` prevents ruling out arbitrary built-in routes.
    pub retain_arbitrary_builtins: bool,
    /// Set when dynamic lookup or `DynamicRoute` requires keeping all local handlers.
    pub retain_all_local_handlers: bool,
    /// Set when an unresolved import member prevents ruling out external imports.
    pub retain_unresolved_external_imports: bool,
}

impl PackageDependencyClosure {
    /// Return all reachable owner keys across both compile-time and runtime phases.
    #[must_use]
    pub fn all_reachable_owners(&self) -> BTreeSet<ClosureOwnerKey> {
        let mut all = self.compile_time_owners.clone();
        all.extend(self.runtime_owners.iter().cloned());
        all
    }

    /// Whether `owner` is reachable in either compile-time or runtime phase.
    #[must_use]
    pub fn is_owner_reachable(&self, module: &ModuleId, owner: &DependencyOwner) -> bool {
        let key = ClosureOwnerKey::new(module.clone(), owner.clone());
        self.compile_time_owners.contains(&key) || self.runtime_owners.contains(&key)
    }

    /// Whether `owner` is required at runtime.
    #[must_use]
    pub fn is_runtime_reachable(&self, owner: &ClosureOwnerKey) -> bool {
        self.runtime_owners.contains(owner)
    }

    /// Whether `owner` is required at compile time.
    #[must_use]
    pub fn is_compile_time_reachable(&self, owner: &ClosureOwnerKey) -> bool {
        self.compile_time_owners.contains(owner)
    }

    /// Whether `owner` is demanded ONLY at compile time (not at runtime).
    #[must_use]
    pub fn is_compile_time_only(&self, owner: &ClosureOwnerKey) -> bool {
        self.compile_time_owners.contains(owner) && !self.runtime_owners.contains(owner)
    }

    /// Whether any incomplete or missing dependency evidence was encountered.
    #[must_use]
    pub fn has_uncertainty(&self) -> bool {
        !self.uncertainties.is_empty()
    }

    /// Reconstruct the deterministic root-to-node predecessor reason chain for `node`.
    #[must_use]
    pub fn reason_chain_for(&self, node: &ClosureNode) -> Option<Vec<ReachabilityReason>> {
        let mut chain = Vec::new();
        let mut visited = BTreeSet::new();
        let mut current = node.clone();
        loop {
            if !visited.insert(current.clone()) {
                break;
            }
            let record = self.nodes.get(&current)?;
            let reason = record.first_reason.clone();
            let next = reason.predecessor();
            chain.push(reason);
            match next {
                Some(pred) => current = pred,
                None => break,
            }
        }
        chain.reverse();
        Some(chain)
    }
}
