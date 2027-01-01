//! Deterministic, read-only MIR reachability query and artifact root policies.
//!
//! [`program_reachability`] computes the set of [`MirFunctionId`]s reachable from
//! explicit [`ArtifactRoots`] (`Executable`, `SelectedTests`, `LibraryExports`, or
//! `ObservableEffects`) over a [`MirProgram`], recording a deterministic first-discovery
//! [`ReachabilityReason`] for every retained function.
//!
//! # Determinism and cycle handling
//!
//! Traversal uses [`BTreeSet`], [`BTreeMap`], and a FIFO work queue (`VecDeque`)
//! seeded in ascending [`MirFunctionId`] order. Within each visited body, edges
//! are collected in structural block/statement order via [`crate::visit::MirVisitor`]
//! plus `Switch` case constants and `ThreadReduce::term_body` statements.
//! `MirCallee::Definition` and `MirIntrinsic::CursorStream` targets are resolved
//! through a `DefId -> BTreeSet<MirFunctionId>` index and enqueued in ascending
//! [`MirFunctionId`] order.
//!
//! Results — retained IDs, `reasons`, `discovery_order`, and `reason_chain` — are
//! therefore independent of hash seeds, `MirProgram::functions` vector order, and
//! caller-supplied root ordering. Self-recursion and mutual cycles terminate on the
//! first insertion into `reasons` without revisiting already-discovered bodies.
//!
//! # Observable dependencies and compile-time facts
//!
//! Tree-shaking T04: retaining a function is not enough. A future pruner also needs to know
//! whether each reference in a retained body is code it must keep (`Effect`), data it must
//! materialize (`Data`), or a compile-time-only type fact that retains nothing ([`DependencyClass`]).
//! [`program_reachability`] therefore records a deterministic [`ReachabilityDependency`] for every
//! classified reference site of each retained body, in structural block/statement order, without
//! changing the retained identity set or the first-discovery [`ReachabilityReason`] of any edge
//! kind that predates this classification.
//!
//! Conservative defaults:
//!
//! - Observable initialization and cleanup are seeded through
//!   [`ArtifactRoots::observable_effects`] with [`ArtifactRootKind::ObservableEffect`], so a future
//!   pruner can keep a source-less initializer that no callable export names.
//! - Failure-only and cleanup references — `TryCall::error_place` projections, `ReturnError`
//!   operands, and `MirConversion::recovery` — are retained with the same identity as before and
//!   recorded as [`DependencySite::Failure`].
//! - Lowering-supplied implicit behavior — `MirConversion::struct_defaults` — is recorded as
//!   [`DependencySite::ImplicitDefault`]: a default naming a function constant keeps that function
//!   as an effect, while a literal default is data.
//! - An effect site whose target cannot be resolved statically
//!   ([`DependencySite::Unknown`], e.g. an indirect `MirCallee::Value` call through a temporary)
//!   is recorded rather than skipped, so unknown effects never disappear silently. Function
//!   identities a retained body materializes as constants are still retained separately, so an
//!   indirect call whose function was stored earlier in the same body keeps its target.
//! - Compile-time-only facts never retain anything: a semantic [`MirType`] reference
//!   ([`DependencyTarget::Type`]) and a `MirCallee::Definition` instantiation argument are
//!   `TypeOnly`, while a selected physical [`MirLayoutId`] on a live value
//!   ([`DependencyTarget::Layout`]) is `Data` because the layout must be materialized.
//! - Literal payloads ([`DependencyTarget::Payload`]) and shape-derived `ShapeSize` constants
//!   carried by live operands are `Data`; the same payload inside a body that the query does not
//!   retain produces no record.
//!
//! Every stored block of a retained body is classified regardless of CFG reachability, and
//! duplicate facts within one owner collapse to their first discovery, so the ledger is as
//! deterministic as the retained set itself.
//!
//! # Conservative differences vs. existing compiler traversals
//!
//! Existing target/phase passes still perform their own walks; this module does
//! not alter emission and documents the exact differences against each traversal:
//!
//! 1. **Package MIR pruning (`crates/radix-program-mir/src/lower_library_prune.rs`)**:
//!    Package pruning seeds cross-library fixpoints by `DefId` across unmerged
//!    libraries, scans extracted generic `templates`, and follows sidecar
//!    `MirCarriedRange::step` and `MirDeviceFunctionMetadataMap::prelaunch`
//!    edges. It also follows `Switch` case constants, conversion recovery and
//!    struct-default operands, `MirIntrinsic::CursorStream` producers,
//!    `MirIntrinsic::ThreadReduce::term_body` statements, and destination/error
//!    place index projections. On a single resolved `MirProgram`,
//!    [`program_reachability`] uses [`crate::visit::MirVisitor`] plus
//!    `ThreadReduce::term_body`, matching those body edges while omitting
//!    out-of-program template and sidecar metadata.
//! 2. **CLIF entry traversal (`crates/radix-mir-clif/src/capability.rs`)**:
//!    `reachable_from_entries_with_device` retains only the **last**
//!    `MirFunctionId` per `DefId` in `sources`, skips `MirCallee::Closure` and
//!    `MirValueKind::Closure` body IDs (discovered lazily during CLIF lowering),
//!    omits `MirEdgePolicy::Custom`, `Switch` case constants, and
//!    `MirIntrinsic::ThreadReduce::term_body` statements, and uses an optional
//!    `DeviceRoute` to add `prelaunch_checks` while skipping body walks of
//!    `dispatch_targets`. It does use [`crate::visit::MirVisitor`], so it
//!    visits `MirConversion` recovery/struct-default operands and
//!    destination-place index projections. [`program_reachability`]
//!    conservatively retains **all** functions sharing a `DefId`, follows
//!    closure bodies, custom edge-policy callbacks, `Switch` case constants,
//!    and `ThreadReduce::term_body` statements, and walks all reached bodies
//!    without device-route skipping or `prelaunch_checks`.
//! 3. **LIR pruning (`crates/radix-lir-lower/src/lib.rs`)**:
//!    `compute_reachable_functions` seeds only from an explicit `main` entry
//!    (plus `wasm32` `ad_routes` handler targets) and resolves `ChannelOpen`
//!    literal route strings against `ad_routes` using an `Interner`. It uses
//!    [`crate::visit::MirVisitor`], so it visits `MirConversion`
//!    recovery/struct-default operands and destination-place index projections,
//!    but omits `MirEdgePolicy::Custom` callbacks, `Switch` case constants, and
//!    `MirIntrinsic::ThreadReduce::term_body` statements. On a resolved
//!    `MirProgram`, [`program_reachability_with_routes`] additionally resolves
//!    `ChannelOpen` routes from plain-data `ad_routes` evidence (retaining the
//!    resolved handler for literal routes, all registered handlers fail-closed
//!    for dynamic routes, and recording unresolved/dynamic diagnostics on
//!    [`MirReachability::route_diagnostics`]), while [`program_reachability`]
//!    omits route dispatch when no evidence is supplied.

use crate::visit::{MirVisitor, walk_callee, walk_runtime_call, walk_terminator, walk_value};
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirCallee, MirConstant, MirEdgePolicy,
    MirFunction, MirFunctionId, MirIntrinsic, MirLayoutId, MirOperand, MirOptionChainLink,
    MirOptionOp, MirPlace, MirProgram, MirProjection, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueKind,
};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_lexer::string_literal::decode_textus_literal;
use radix_types::TypeId;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

/// Classification of an artifact root that seeded reachability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArtifactRootKind {
    /// Executable program entry (`ArtifactRoots::Executable`).
    ExecutableEntry,
    /// Selected test entry (`ArtifactRoots::SelectedTests`).
    SelectedTest,
    /// Externally visible library export (`ArtifactRoots::LibraryExports`).
    LibraryExport,
    /// Observable initialization or cleanup retained for its effects only
    /// (`ArtifactRoots::ObservableEffects`).
    ObservableEffect,
}

/// Artifact root policy selecting which MIR functions seed reachability.
///
/// Roots are deduplicated and ordered in a [`BTreeSet`] so traversal and
/// recorded retention reasons are independent of caller-supplied ordering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactRoots {
    /// Executable artifact seeded by program entry functions (e.g. `incipit` / `main`).
    Executable(BTreeSet<MirFunctionId>),
    /// Test-bundle artifact seeded by selected test entry functions.
    SelectedTests(BTreeSet<MirFunctionId>),
    /// Library artifact seeded by externally visible exported functions.
    LibraryExports(BTreeSet<MirFunctionId>),
    /// Artifact seeded by functions retained purely for observable initialization or cleanup
    /// effects, which carry no callable export obligation of their own.
    ObservableEffects(BTreeSet<MirFunctionId>),
}

impl ArtifactRoots {
    /// Seed an executable artifact from program entry functions.
    #[must_use]
    pub fn executable(entries: impl IntoIterator<Item = MirFunctionId>) -> Self {
        Self::Executable(entries.into_iter().collect())
    }

    /// Seed a test-bundle artifact from selected test entry functions.
    #[must_use]
    pub fn selected_tests(entries: impl IntoIterator<Item = MirFunctionId>) -> Self {
        Self::SelectedTests(entries.into_iter().collect())
    }

    /// Seed a library artifact from externally visible exported function IDs.
    #[must_use]
    pub fn library_exports(exports: impl IntoIterator<Item = MirFunctionId>) -> Self {
        Self::LibraryExports(exports.into_iter().collect())
    }

    /// Seed an artifact from functions retained only for observable initialization or cleanup.
    #[must_use]
    pub fn observable_effects(effects: impl IntoIterator<Item = MirFunctionId>) -> Self {
        Self::ObservableEffects(effects.into_iter().collect())
    }

    /// Seed a library artifact from all functions in `program` whose `source`
    /// belongs to `export_defs`.
    #[must_use]
    pub fn library_exports_for_defs(
        program: &MirProgram,
        export_defs: impl IntoIterator<Item = DefId>,
    ) -> Self {
        let defs: BTreeSet<u32> = export_defs.into_iter().map(|def| def.0).collect();
        let ids = program
            .functions
            .iter()
            .filter(|function| {
                function
                    .source
                    .is_some_and(|source| defs.contains(&source.0))
            })
            .map(|function| function.id)
            .collect();
        Self::LibraryExports(ids)
    }

    /// Root classification shared by every entry in this policy.
    #[must_use]
    pub const fn kind(&self) -> ArtifactRootKind {
        match self {
            Self::Executable(_) => ArtifactRootKind::ExecutableEntry,
            Self::SelectedTests(_) => ArtifactRootKind::SelectedTest,
            Self::LibraryExports(_) => ArtifactRootKind::LibraryExport,
            Self::ObservableEffects(_) => ArtifactRootKind::ObservableEffect,
        }
    }

    /// Canonical ascending set of root [`MirFunctionId`]s.
    #[must_use]
    pub const fn ids(&self) -> &BTreeSet<MirFunctionId> {
        match self {
            Self::Executable(ids)
            | Self::SelectedTests(ids)
            | Self::LibraryExports(ids)
            | Self::ObservableEffects(ids) => ids,
        }
    }
}

/// Deterministic first-discovery reason explaining why a function was retained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReachabilityReason {
    /// Retained directly as an artifact root.
    Root(ArtifactRootKind),
    /// Retained by a direct `MirCallee::Function` call from `caller`.
    DirectCall {
        /// Enclosing caller whose body referenced this callee.
        caller: MirFunctionId,
    },
    /// Retained by a `MirCallee::Definition` call from `caller` resolving `source`.
    DefinitionCall {
        /// Enclosing caller whose body contained the definition call.
        caller: MirFunctionId,
        /// Semantic definition resolved against the program's functions.
        source: DefId,
    },
    /// Retained as the body of a `MirCallee::Closure` or `MirValueKind::Closure` in `caller`.
    ClosureBody {
        /// Enclosing caller whose body constructed or invoked the closure.
        caller: MirFunctionId,
    },
    /// Retained because `caller` referenced `MirConstant::Function` (e.g. indirect value call or switch constant).
    FunctionConstant {
        /// Enclosing caller whose body embedded the function constant.
        caller: MirFunctionId,
    },
    /// Retained as the body of a `MirIntrinsic::HostLaneLaunch` in `caller`.
    HostLaneLaunch {
        /// Enclosing caller launching the host lane body.
        caller: MirFunctionId,
    },
    /// Retained as a `remap` or `transform` callback of `MirIntrinsic::TensorEdgePolicy` in `caller`.
    EdgePolicyCallback {
        /// Enclosing caller invoking the custom tensor edge policy.
        caller: MirFunctionId,
    },
    /// Retained as a generator producer for `MirIntrinsic::CursorStream` in `caller`.
    CursorStream {
        /// Enclosing caller streaming from the cursor producer.
        caller: MirFunctionId,
        /// Generator definition resolved against the program's functions.
        callee: DefId,
    },
    /// Retained as a `@ ad` handler for a `MirIntrinsic::ChannelOpen` in `caller`.
    ChannelOpenHandler {
        /// Enclosing caller opening the channel.
        caller: MirFunctionId,
        /// True when retained fail-closed for a dynamic (non-literal) route operand.
        dynamic: bool,
    },
}

impl ReachabilityReason {
    /// Return the predecessor caller if this function was retained by an edge
    /// from another function, or `None` if it is an artifact root.
    #[must_use]
    pub const fn caller(self) -> Option<MirFunctionId> {
        match self {
            Self::Root(_) => None,
            Self::DirectCall { caller }
            | Self::DefinitionCall { caller, .. }
            | Self::ClosureBody { caller }
            | Self::FunctionConstant { caller }
            | Self::HostLaneLaunch { caller }
            | Self::EdgePolicyCallback { caller }
            | Self::CursorStream { caller, .. }
            | Self::ChannelOpenHandler { caller, .. } => Some(caller),
        }
    }
}

/// Plain-data route-handler evidence supplied to [`program_reachability_with_routes`].
///
/// Mirrors `MirValidationContext::ad_routes` without borrowing a validation context.
pub struct ReachabilityRoutes<'a> {
    /// Exact `@ ad` route text to handler source definition.
    pub ad_routes: &'a FxHashMap<String, DefId>,
    /// Interner used to decode literal `MirConstant::String` route operands.
    pub interner: &'a Interner,
}

/// Diagnostic recorded when a `MirIntrinsic::ChannelOpen` route cannot be resolved uniquely.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ReachabilityRouteDiagnostic {
    /// A literal route had no matching entry in `ad_routes` or no matching handler body in `program`.
    UnresolvedRoute {
        /// Retained function containing the `ChannelOpen` site.
        caller: MirFunctionId,
        /// Decoded route text.
        route: String,
    },
    /// A non-literal (dynamic) route caused all registered handlers to be retained fail-closed.
    DynamicRoute {
        /// Retained function containing the `ChannelOpen` site.
        caller: MirFunctionId,
    },
}

/// How a reference observed in a retained function body constrains the artifact.
///
/// A future pruner keeps `Effect` code, materializes `Data`, and may discard `TypeOnly` facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DependencyClass {
    /// Observable effect: code the artifact must retain (calls, closures, handlers, intrinsics,
    /// failure and cleanup paths, and lowering-supplied implicit behavior).
    Effect,
    /// Data the artifact must materialize at runtime: literal payloads, shape-derived constants,
    /// and selected physical layouts.
    Data,
    /// Compile-time-only type or instantiation fact: retains no code and materializes no data.
    TypeOnly,
}

/// Structural site that produced a classified [`ReachabilityDependency`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DependencySite {
    /// Reference reached in ordinary flow: a call, closure, intrinsic payload, or function constant.
    Call,
    /// Failure-only or cleanup reference: a `TryCall` error place, a `ReturnError` operand, or a
    /// conversion recovery handler.
    Failure,
    /// Behavior lowering supplied implicitly rather than from source syntax, such as a conversion
    /// struct-default operand.
    ImplicitDefault,
    /// Literal payload carried by a live operand of a retained body.
    Literal,
    /// Shape-derived `ShapeSize` constant carried by a live operand of a retained body.
    ShapeSize,
    /// Type, layout, or instantiation fact observed at compile time.
    Type,
    /// Effect site whose target the query cannot resolve statically; recorded rather than dropped.
    Unknown,
}

/// What a classified [`ReachabilityDependency`] names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DependencyTarget {
    /// Same-program MIR function body.
    Function(MirFunctionId),
    /// Semantic callable definition, resolved by source against sibling bodies.
    Definition(DefId),
    /// Data fact carried inside the retained body: no separate runtime identity to keep.
    Payload,
    /// Physical layout record a live value requires.
    Layout(MirLayoutId),
    /// Semantic type identity used only as a compile-time fact.
    Type(TypeId),
}

/// One classified reference from a retained function body, in deterministic discovery order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReachabilityDependency {
    /// Retained function whose body carries the reference.
    pub owner: MirFunctionId,
    /// What the artifact must do for the reference.
    pub class: DependencyClass,
    /// Structural site that produced the reference.
    pub site: DependencySite,
    /// Identity the reference names, or the data/type fact it carries.
    pub target: DependencyTarget,
}

/// Deterministic reachability result over resolved MIR function identities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirReachability {
    roots: ArtifactRoots,
    reasons: BTreeMap<MirFunctionId, ReachabilityReason>,
    discovery_order: Vec<MirFunctionId>,
    dependencies: Vec<ReachabilityDependency>,
    route_diagnostics: Vec<ReachabilityRouteDiagnostic>,
}

impl MirReachability {
    /// Artifact root policy that seeded this reachability result.
    #[must_use]
    pub const fn roots(&self) -> &ArtifactRoots {
        &self.roots
    }

    /// True when `id` is retained by this query.
    #[must_use]
    pub fn is_reachable(&self, id: MirFunctionId) -> bool {
        self.reasons.contains_key(&id)
    }

    /// First deterministic retention reason for `id`, or `None` if unreachable.
    #[must_use]
    pub fn reason(&self, id: MirFunctionId) -> Option<ReachabilityReason> {
        self.reasons.get(&id).copied()
    }

    /// Map from every retained [`MirFunctionId`] (in ascending ID order) to its retention reason.
    #[must_use]
    pub const fn reasons(&self) -> &BTreeMap<MirFunctionId, ReachabilityReason> {
        &self.reasons
    }

    /// Retained function IDs in ascending [`MirFunctionId`] order.
    pub fn reachable_ids(&self) -> impl Iterator<Item = MirFunctionId> + '_ {
        self.reasons.keys().copied()
    }

    /// Retained function IDs in deterministic BFS discovery order.
    #[must_use]
    pub fn discovery_order(&self) -> &[MirFunctionId] {
        &self.discovery_order
    }

    /// Number of retained function IDs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.reasons.len()
    }

    /// True when no function IDs are retained.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reasons.is_empty()
    }

    /// Classified references from every retained body, in deterministic discovery order.
    ///
    /// Duplicate facts within one owner collapse to their first discovery; facts from dropped
    /// bodies are absent.
    #[must_use]
    pub fn dependencies(&self) -> &[ReachabilityDependency] {
        &self.dependencies
    }

    /// Classified references carried by one retained body, in deterministic discovery order.
    pub fn dependencies_of(
        &self,
        owner: MirFunctionId,
    ) -> impl Iterator<Item = &ReachabilityDependency> + '_ {
        self.dependencies
            .iter()
            .filter(move |dependency| dependency.owner == owner)
    }

    /// Data the retained artifact must materialize, in deterministic discovery order.
    pub fn materialized(&self) -> impl Iterator<Item = &ReachabilityDependency> + '_ {
        self.dependencies
            .iter()
            .filter(|dependency| dependency.class == DependencyClass::Data)
    }

    /// Compile-time-only facts observed in retained bodies; they retain nothing by themselves.
    pub fn type_only(&self) -> impl Iterator<Item = &ReachabilityDependency> + '_ {
        self.dependencies
            .iter()
            .filter(|dependency| dependency.class == DependencyClass::TypeOnly)
    }

    /// Effect sites whose target the query could not resolve statically.
    ///
    /// These are retained conservatively: an entry here proves the site was recorded, not dropped.
    pub fn unresolved_effects(&self) -> impl Iterator<Item = &ReachabilityDependency> + '_ {
        self.dependencies.iter().filter(|dependency| {
            dependency.class == DependencyClass::Effect
                && dependency.site == DependencySite::Unknown
        })
    }

    /// Diagnostics recorded for unresolved or dynamic `MirIntrinsic::ChannelOpen` routes.
    #[must_use]
    pub fn route_diagnostics(&self) -> &[ReachabilityRouteDiagnostic] {
        &self.route_diagnostics
    }

    /// Return the retention chain from an artifact root to `id`, ordered from root to `id`.
    /// Returns an empty vector when `id` is unreachable.
    #[must_use]
    pub fn reason_chain(&self, id: MirFunctionId) -> Vec<(MirFunctionId, ReachabilityReason)> {
        let mut chain = Vec::new();
        let mut cursor = Some(id);
        let mut seen = BTreeSet::new();
        while let Some(current) = cursor {
            if !seen.insert(current) {
                break;
            }
            let Some(reason) = self.reason(current) else {
                return Vec::new();
            };
            chain.push((current, reason));
            cursor = reason.caller();
        }
        chain.reverse();
        chain
    }
}

/// Compute deterministic reachability over `program` starting from `roots`.
///
/// Scans all blocks of each reached function in structural order without mutating
/// MIR or consulting target emission state. Does not dispatch `MirIntrinsic::ChannelOpen`
/// routes; use [`program_reachability_with_routes`] when `ad_routes` evidence is available.
#[must_use]
pub fn program_reachability(program: &MirProgram, roots: &ArtifactRoots) -> MirReachability {
    program_reachability_with_routes(program, roots, None)
}

/// Compute deterministic reachability over `program` starting from `roots`, optionally
/// resolving `MirIntrinsic::ChannelOpen` routes through plain-data `routes` evidence.
///
/// When `routes` is supplied, a literal route retains only its resolved handler (recording
/// [`ReachabilityRouteDiagnostic::UnresolvedRoute`] if missing from `ad_routes` or `program`),
/// and a dynamic/non-literal route retains all registered handlers fail-closed (recording
/// [`ReachabilityRouteDiagnostic::DynamicRoute`]).
#[must_use]
pub fn program_reachability_with_routes(
    program: &MirProgram,
    roots: &ArtifactRoots,
    routes: Option<&ReachabilityRoutes<'_>>,
) -> MirReachability {
    let function_index = program.function_index();
    let mut def_index: BTreeMap<u32, BTreeSet<MirFunctionId>> = BTreeMap::new();
    for function in &program.functions {
        if let Some(source) = function.source {
            def_index.entry(source.0).or_default().insert(function.id);
        }
    }

    let mut reasons: BTreeMap<MirFunctionId, ReachabilityReason> = BTreeMap::new();
    let mut discovery_order = Vec::new();
    let mut dependencies = Vec::new();
    let mut route_diagnostics = Vec::new();
    let mut queue = VecDeque::new();
    let root_kind = roots.kind();
    for &root in roots.ids() {
        if let Entry::Vacant(slot) = reasons.entry(root) {
            slot.insert(ReachabilityReason::Root(root_kind));
            discovery_order.push(root);
            queue.push_back(root);
        }
    }

    while let Some(caller_id) = queue.pop_front() {
        // EDGE: A missing function ID (external/dangling root or callee) stays
        // retained as an identity but contributes no outgoing body edges.
        let Some(caller) = program.indexed_function(&function_index, caller_id) else {
            continue;
        };
        let mut collector = EdgeCollector {
            caller: caller_id,
            def_index: &def_index,
            routes,
            edges: Vec::new(),
            route_diagnostics: &mut route_diagnostics,
        };
        collector.visit_function(caller);
        let mut dependency_collector = DependencyCollector {
            owner: caller_id,
            routes,
            seen: HashSet::new(),
            out: &mut dependencies,
        };
        dependency_collector.function_body(caller);
        for (target, reason) in collector.edges {
            if let Entry::Vacant(slot) = reasons.entry(target) {
                slot.insert(reason);
                discovery_order.push(target);
                queue.push_back(target);
            }
        }
    }

    MirReachability {
        roots: roots.clone(),
        reasons,
        discovery_order,
        dependencies,
        route_diagnostics,
    }
}

struct EdgeCollector<'a> {
    caller: MirFunctionId,
    def_index: &'a BTreeMap<u32, BTreeSet<MirFunctionId>>,
    routes: Option<&'a ReachabilityRoutes<'a>>,
    edges: Vec<(MirFunctionId, ReachabilityReason)>,
    route_diagnostics: &'a mut Vec<ReachabilityRouteDiagnostic>,
}

impl EdgeCollector<'_> {
    fn push_definition_edges(&mut self, source: DefId, reason: ReachabilityReason) -> bool {
        if let Some(targets) = self.def_index.get(&source.0) {
            for &target in targets {
                self.edges.push((target, reason));
            }
            !targets.is_empty()
        } else {
            false
        }
    }

    fn visit_channel_open(&mut self, call: &MirRuntimeCall) {
        let Some(routes) = self.routes else {
            return;
        };
        if let [MirOperand::Constant(MirConstant::String(sym))] = call.args.as_slice() {
            let route = decode_textus_literal(routes.interner.resolve(*sym));
            let resolved = routes
                .ad_routes
                .get(&route)
                .copied()
                .is_some_and(|handler| {
                    self.push_definition_edges(
                        handler,
                        ReachabilityReason::ChannelOpenHandler {
                            caller: self.caller,
                            dynamic: false,
                        },
                    )
                });
            if !resolved {
                self.route_diagnostics
                    .push(ReachabilityRouteDiagnostic::UnresolvedRoute {
                        caller: self.caller,
                        route,
                    });
            }
            return;
        }
        // Fail closed for dynamic/non-literal routes: retain every registered handler in
        // deterministic ascending DefId/MirFunctionId order.
        let handler_defs: BTreeSet<u32> = routes.ad_routes.values().map(|def| def.0).collect();
        for def_id in handler_defs {
            self.push_definition_edges(
                DefId(def_id),
                ReachabilityReason::ChannelOpenHandler {
                    caller: self.caller,
                    dynamic: true,
                },
            );
        }
        self.route_diagnostics
            .push(ReachabilityRouteDiagnostic::DynamicRoute {
                caller: self.caller,
            });
    }
}

impl MirVisitor for EdgeCollector<'_> {
    fn visit_callee(&mut self, callee: &MirCallee) {
        match callee {
            MirCallee::Function(id) => {
                self.edges.push((
                    *id,
                    ReachabilityReason::DirectCall {
                        caller: self.caller,
                    },
                ));
            }
            MirCallee::Definition { source, .. } => {
                self.push_definition_edges(
                    *source,
                    ReachabilityReason::DefinitionCall {
                        caller: self.caller,
                        source: *source,
                    },
                );
            }
            MirCallee::Closure(closure) => {
                self.edges.push((
                    closure.function,
                    ReachabilityReason::ClosureBody {
                        caller: self.caller,
                    },
                ));
            }
            MirCallee::Value(_) => {}
        }
        walk_callee(self, callee);
    }

    fn visit_value(&mut self, value: &MirValue) {
        if let MirValueKind::Closure(closure) = &value.kind {
            self.edges.push((
                closure.function,
                ReachabilityReason::ClosureBody {
                    caller: self.caller,
                },
            ));
        }
        walk_value(self, value);
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Constant(MirConstant::Function(id)) = operand {
            self.edges.push((
                *id,
                ReachabilityReason::FunctionConstant {
                    caller: self.caller,
                },
            ));
        }
        crate::visit::walk_operand(self, operand);
    }

    fn visit_runtime_call(&mut self, call: &MirRuntimeCall) {
        match &call.intrinsic {
            MirIntrinsic::HostLaneLaunch(launch) => {
                self.edges.push((
                    launch.body,
                    ReachabilityReason::HostLaneLaunch {
                        caller: self.caller,
                    },
                ));
            }
            MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom {
                remap, transform, ..
            }) => {
                self.edges.push((
                    *remap,
                    ReachabilityReason::EdgePolicyCallback {
                        caller: self.caller,
                    },
                ));
                if let Some(transform) = transform {
                    self.edges.push((
                        *transform,
                        ReachabilityReason::EdgePolicyCallback {
                            caller: self.caller,
                        },
                    ));
                }
            }
            MirIntrinsic::CursorStream(stream) => {
                self.push_definition_edges(
                    stream.callee,
                    ReachabilityReason::CursorStream {
                        caller: self.caller,
                        callee: stream.callee,
                    },
                );
            }
            MirIntrinsic::ChannelOpen => {
                self.visit_channel_open(call);
            }
            MirIntrinsic::ThreadReduce(reduce_op) => {
                for stmt in &reduce_op.term_body {
                    self.visit_stmt(stmt);
                }
            }
            _ => {}
        }
        walk_runtime_call(self, call);
    }

    fn visit_terminator(&mut self, terminator: &MirTerminator) {
        walk_terminator(self, terminator);
        if let MirTerminatorKind::Switch { cases, .. } = &terminator.kind {
            for case in cases {
                if let MirConstant::Function(id) = case.value {
                    self.edges.push((
                        id,
                        ReachabilityReason::FunctionConstant {
                            caller: self.caller,
                        },
                    ));
                }
            }
        }
    }
}

/// Classifies every reference of one retained body into effect, data, and type-only facts.
///
/// The traversal mirrors the structural order of [`crate::visit`] without resolving IDs or
/// consulting a type/layout table, so the ledger stays deterministic and read-only. Unlike the
/// visitor hooks, this walk carries its site, which is what distinguishes ordinary calls from
/// failure-only, implicit-default, literal, and compile-time-only references.
struct DependencyCollector<'a> {
    owner: MirFunctionId,
    routes: Option<&'a ReachabilityRoutes<'a>>,
    seen: HashSet<(DependencyClass, DependencySite, DependencyTarget)>,
    out: &'a mut Vec<ReachabilityDependency>,
}

impl DependencyCollector<'_> {
    /// Record one fact, collapsing a repeat within this owner onto its first discovery.
    fn push(&mut self, class: DependencyClass, site: DependencySite, target: DependencyTarget) {
        if !self.seen.insert((class, site, target)) {
            return;
        }
        self.out.push(ReachabilityDependency {
            owner: self.owner,
            class,
            site,
            target,
        });
    }

    /// Classify declarations and every stored block of one retained body.
    ///
    /// Declaration types and all blocks are classified regardless of CFG reachability, matching
    /// the conservative body scan that collected the retained edges.
    fn function_body(&mut self, function: &MirFunction) {
        for param in &function.params {
            self.ty(&param.ty);
        }
        for local in &function.locals {
            self.ty(&local.ty);
        }
        for temp in &function.temps {
            self.ty(&temp.ty);
        }
        self.ty(&function.return_ty);
        if let Some(error_ty) = &function.error_ty {
            self.ty(error_ty);
        }
        for block in &function.blocks {
            for statement in &block.statements {
                self.statement(statement, DependencySite::Call);
            }
            self.terminator(&block.terminator);
        }
    }

    /// A semantic type is compile-time only; a selected layout must be materialized.
    fn ty(&mut self, ty: &MirType) {
        self.push(
            DependencyClass::TypeOnly,
            DependencySite::Type,
            DependencyTarget::Type(ty.semantic_id()),
        );
        if let Some(layout) = ty.layout_id() {
            self.push(
                DependencyClass::Data,
                DependencySite::Type,
                DependencyTarget::Layout(layout),
            );
        }
    }

    fn statement(&mut self, statement: &MirStatement, site: DependencySite) {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                self.place(place, site);
                self.value(value, site);
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => {
                if let Some(destination) = destination {
                    self.place(destination, site);
                }
                self.callee(callee, site);
                for arg in args {
                    self.operand(arg, site);
                }
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                if let Some(destination) = destination {
                    self.place(destination, site);
                }
                self.runtime_call(call, site);
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                self.place(destination, site);
                self.aggregate(aggregate, site);
            }
        }
    }

    fn runtime_call(&mut self, call: &MirRuntimeCall, site: DependencySite) {
        for arg in &call.args {
            self.operand(arg, site);
        }
        match &call.intrinsic {
            // Conversion-owned fallbacks live outside `args`: a recovery handler runs only on the
            // failure path, and struct defaults are implicit lowering-supplied data.
            MirIntrinsic::Convert(conversion) => {
                self.ty(&conversion.source_ty);
                self.ty(&conversion.target_ty);
                if let Some(recovery) = &conversion.recovery {
                    self.operand(recovery, DependencySite::Failure);
                }
                for defaults in &conversion.struct_defaults {
                    for field in &defaults.fields {
                        self.operand(&field.value, DependencySite::ImplicitDefault);
                    }
                }
            }
            MirIntrinsic::HostLaneLaunch(launch) => {
                self.push(
                    DependencyClass::Effect,
                    site,
                    DependencyTarget::Function(launch.body),
                );
            }
            MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom {
                remap, transform, ..
            }) => {
                self.push(
                    DependencyClass::Effect,
                    site,
                    DependencyTarget::Function(*remap),
                );
                if let Some(transform) = transform {
                    self.push(
                        DependencyClass::Effect,
                        site,
                        DependencyTarget::Function(*transform),
                    );
                }
            }
            MirIntrinsic::CursorStream(stream) => {
                self.push(
                    DependencyClass::Effect,
                    site,
                    DependencyTarget::Definition(stream.callee),
                );
            }
            MirIntrinsic::ChannelOpen => {
                if let Some(routes) = self.routes {
                    if let [MirOperand::Constant(MirConstant::String(sym))] = call.args.as_slice() {
                        let route = decode_textus_literal(routes.interner.resolve(*sym));
                        if let Some(&handler) = routes.ad_routes.get(&route) {
                            self.push(
                                DependencyClass::Effect,
                                site,
                                DependencyTarget::Definition(handler),
                            );
                        } else {
                            self.push(
                                DependencyClass::Effect,
                                DependencySite::Unknown,
                                DependencyTarget::Payload,
                            );
                        }
                    } else {
                        self.push(
                            DependencyClass::Effect,
                            DependencySite::Unknown,
                            DependencyTarget::Payload,
                        );
                    }
                }
            }
            MirIntrinsic::ThreadReduce(reduce_op) => {
                for statement in &reduce_op.term_body {
                    self.statement(statement, site);
                }
            }
            // A tag check names a type to test; it retains no body and materializes no data.
            MirIntrinsic::TypeCheck(type_check) => {
                self.ty(&type_check.ty);
            }
            _ => {}
        }
        self.ty(&call.return_ty);
    }

    fn callee(&mut self, callee: &MirCallee, site: DependencySite) {
        match callee {
            MirCallee::Function(id) => {
                self.push(
                    DependencyClass::Effect,
                    site,
                    DependencyTarget::Function(*id),
                );
            }
            MirCallee::Definition { source, type_args } => {
                self.push(
                    DependencyClass::Effect,
                    site,
                    DependencyTarget::Definition(*source),
                );
                // Instantiation arguments are compile-time facts: they retain no body.
                for ty in type_args {
                    self.ty(ty);
                }
            }
            MirCallee::Closure(closure) => {
                self.push(
                    DependencyClass::Effect,
                    site,
                    DependencyTarget::Function(closure.function),
                );
                self.operand(&closure.environment, site);
            }
            MirCallee::Value(operand) => {
                // An indirect callee the query cannot resolve statically is recorded, never
                // dropped. A function constant operand still names its target precisely.
                match operand {
                    MirOperand::Constant(MirConstant::Function(id)) => self.push(
                        DependencyClass::Effect,
                        site,
                        DependencyTarget::Function(*id),
                    ),
                    _ => self.push(
                        DependencyClass::Effect,
                        DependencySite::Unknown,
                        DependencyTarget::Payload,
                    ),
                }
                self.operand(operand, site);
            }
        }
    }

    fn value(&mut self, value: &MirValue, site: DependencySite) {
        self.ty(&value.ty);
        match &value.kind {
            MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
                self.operand(operand, site);
            }
            MirValueKind::Closure(closure) => {
                self.push(
                    DependencyClass::Effect,
                    site,
                    DependencyTarget::Function(closure.function),
                );
                self.operand(&closure.environment, site);
            }
            MirValueKind::TensorExtent { tensor, .. } => self.operand(tensor, site),
            MirValueKind::Binary { lhs, rhs, .. } => {
                self.operand(lhs, site);
                self.operand(rhs, site);
            }
            MirValueKind::Option(op) => self.option(op, site),
        }
    }

    fn operand(&mut self, operand: &MirOperand, site: DependencySite) {
        match operand {
            MirOperand::Place(place) => self.place(place, site),
            MirOperand::Constant(constant) => self.constant(constant, site),
            MirOperand::Temp(_) | MirOperand::Value(_) => {}
        }
    }

    /// A function constant names code; every other constant is data the body materializes.
    fn constant(&mut self, constant: &MirConstant, site: DependencySite) {
        match constant {
            MirConstant::Function(id) => {
                self.push(
                    DependencyClass::Effect,
                    site,
                    DependencyTarget::Function(*id),
                );
            }
            MirConstant::ShapeSize { .. } => {
                self.push(
                    DependencyClass::Data,
                    DependencySite::ShapeSize,
                    DependencyTarget::Payload,
                );
            }
            _ => self.push(
                DependencyClass::Data,
                DependencySite::Literal,
                DependencyTarget::Payload,
            ),
        }
    }

    fn place(&mut self, place: &MirPlace, site: DependencySite) {
        for projection in &place.projections {
            if let MirProjection::Index(index) | MirProjection::ProvenIndex(index) = projection {
                self.operand(index, site);
            }
        }
    }

    fn aggregate(&mut self, aggregate: &MirAggregate, site: DependencySite) {
        self.ty(&aggregate.ty);
        match &aggregate.fields {
            MirAggregateFields::Ordered(items) => {
                for item in items {
                    match item {
                        MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                            self.operand(operand, site)
                        }
                    }
                }
            }
            MirAggregateFields::Named(items) => {
                for item in items {
                    self.operand(&item.value, site);
                }
            }
            MirAggregateFields::Keyed(items) => {
                for item in items {
                    self.operand(&item.key, site);
                    self.operand(&item.value, site);
                }
            }
        }
    }

    fn option(&mut self, op: &MirOptionOp, site: DependencySite) {
        match op {
            MirOptionOp::Some(operand)
            | MirOptionOp::IsNil(operand)
            | MirOptionOp::IsNotNil(operand)
            | MirOptionOp::Unwrap { value: operand, .. } => self.operand(operand, site),
            MirOptionOp::Coalesce { value, fallback } => {
                self.operand(value, site);
                self.operand(fallback, site);
            }
            MirOptionOp::Chain { base, link } => {
                self.operand(base, site);
                self.option_chain(link, site);
            }
            MirOptionOp::None => {}
        }
    }

    fn option_chain(&mut self, link: &MirOptionChainLink, site: DependencySite) {
        match link {
            MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
            MirOptionChainLink::Index(index) => self.operand(index, site),
            MirOptionChainLink::Call { callee, args } => {
                self.callee(callee, site);
                for arg in args {
                    self.operand(arg, site);
                }
            }
        }
    }

    fn terminator(&mut self, terminator: &MirTerminator) {
        match &terminator.kind {
            MirTerminatorKind::Return(Some(value)) => {
                self.operand(value, DependencySite::Call);
            }
            // An alternate-exit payload is materialized only when the failure path runs.
            MirTerminatorKind::ReturnError(value) => {
                self.operand(value, DependencySite::Failure);
            }
            MirTerminatorKind::Switch { value, cases, .. } => {
                self.operand(value, DependencySite::Call);
                for case in cases {
                    self.constant(&case.value, DependencySite::Call);
                }
            }
            MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                error_place,
                ..
            } => {
                if let Some(destination) = destination {
                    self.place(destination, DependencySite::Call);
                }
                self.callee(callee, DependencySite::Call);
                for arg in args {
                    self.operand(arg, DependencySite::Call);
                }
                // The error place is only written on the failure path; its index projections are
                // failure-only dependencies.
                self.place(error_place, DependencySite::Failure);
            }
            MirTerminatorKind::Branch { condition, .. } => {
                self.operand(condition, DependencySite::Call);
            }
            MirTerminatorKind::Return(None)
            | MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Unreachable => {}
        }
    }
}

#[cfg(test)]
#[path = "reachability_test.rs"]
mod tests;
