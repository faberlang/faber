//! Deterministic, read-only MIR reachability query and artifact root policies.
//!
//! [`program_reachability`] computes the set of [`MirFunctionId`]s reachable from
//! explicit [`ArtifactRoots`] (`Executable`, `SelectedTests`, or `LibraryExports`)
//! over a [`MirProgram`], recording a deterministic first-discovery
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
//! # Evidence, indirect calls, handlers and callbacks
//!
//! [`program_reachability`] delegates to [`program_reachability_with_evidence`]
//! with empty [`ReachabilityEvidence`]. The evidence entry points let a caller
//! (`radix-program` package closure, CLIF or LIR metadata) supply plain MIR
//! facts this crate cannot derive from `MirProgram` alone: resolved
//! `ChannelOpen` handler routes, unresolved handler routes with their
//! candidate bodies, externally callable callback-only exports, and open
//! candidates for indirect calls whose target slot cannot be closed locally.
//! This crate does not depend on the package-closure crate to consume them.
//!
//! A `MirCallee::Value` call is resolved flow-insensitively per caller:
//! assignments of function constants and closure bodies to a local/temp slot
//! (including copies between slots and function values stored in an
//! aggregate/dispatch table) close the slot, and the call retains exactly
//! those targets with [`ReachabilityReason::ValueCall`]. A slot that is a
//! parameter, is assigned from an unknown/call result, is copied from a slot
//! with no local assignment, or is otherwise open retains a sound superset
//! with [`ReachabilityReason::UnresolvedValueCall`]: the evidence
//! `open_candidates` when supplied, otherwise every function in the program.
//! Constructing a closure ([`ReachabilityReason::ClosureConstruction`]),
//! merely taking/storing a function address
//! ([`ReachabilityReason::FunctionConstant`]), and invoking a closure or a
//! value slot are distinct retention reasons. A literal `ChannelOpen` route
//! retains its resolved handler with [`ReachabilityReason::HandlerCall`]; a
//! dynamic, non-literal, undecoded or unresolved route retains every
//! resolved handler (plus any unresolved candidates for that route)
//! fail-closed with [`ReachabilityReason::DynamicHandlerCall`], mirroring
//! the package closure's dynamic-route rule, and preserves the unresolved
//! route in [`MirReachability::unresolved_handlers`]. Externally callable
//! evidence targets are seeded after the artifact roots with
//! [`ReachabilityReason::ExternallyCallable`] so callback-only exports are
//! retained even without a syntactic direct call.
//!
//! # Conservative differences vs. existing compiler traversals
//!
//! Existing target/phase passes still perform their own walks; this module does
//! not alter emission and documents the exact differences against each traversal:
//!
//! 1. **Package MIR pruning (`crates/radix-program/src/mir/lower_library_prune.rs`)**:
//!    Package pruning seeds cross-library fixpoints by `DefId` across unmerged
//!    libraries, scans extracted generic `templates`, and follows sidecar
//!    `MirCarriedRange::step` and `MirDeviceFunctionMetadataMap::prelaunch`
//!    edges. It also follows `Switch` case constants. Conversely, its custom
//!    statement and terminator scanner omits `MirIntrinsic::CursorStream`,
//!    `MirConversion` recovery/struct-default operands,
//!    `MirIntrinsic::ThreadReduce::term_body` statements, and statement/try-call
//!    destination-place (and `error_place`) index projections. On a single
//!    resolved `MirProgram`, [`program_reachability`] uses
//!    [`crate::visit::MirVisitor`] plus `ThreadReduce::term_body`, so it
//!    conservatively retains `CursorStream` producers, conversion
//!    recovery/default targets, `ThreadReduce::term_body` edges, and
//!    destination/error-place index projections, while omitting out-of-program
//!    template and sidecar metadata.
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
//!    `MirProgram` without `ChannelOpen` route dispatch,
//!    [`program_reachability`] matches LIR's `def_index` multi-specialization
//!    resolution (in deterministic `BTreeMap`/`BTreeSet` order) and
//!    additionally supports `SelectedTests` and `LibraryExports` roots,
//!    `MirEdgePolicy::Custom` callbacks, `Switch` case constants, and
//!    `ThreadReduce::term_body` statements. With handler evidence and the
//!    same `Interner`, [`program_reachability_with_evidence_and_interner`]
//!    also matches LIR's literal-route handler retention; without a literal
//!    route (or without an interner) it conservatively retains all handlers
//!    instead of LIR's literal-only set, and unresolved routes stay visible
//!    in [`MirReachability::unresolved_handlers`] for the caller's existing
//!    `wasm32-unresolved-answer`-style refusal — this query changes no
//!    handler admission or emission semantics.

use crate::visit::{
    MirVisitor, walk_block, walk_callee, walk_runtime_call, walk_stmt, walk_terminator, walk_value,
};
use crate::{
    MirBlock, MirBlockId, MirCallee, MirConstant, MirEdgePolicy, MirFunction, MirFunctionId,
    MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProgram, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTempId, MirTerminator, MirTerminatorKind, MirValue,
    MirValueId, MirValueKind,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Classification of an artifact root that seeded reachability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArtifactRootKind {
    /// Executable program entry (`ArtifactRoots::Executable`).
    ExecutableEntry,
    /// Selected test entry (`ArtifactRoots::SelectedTests`).
    SelectedTest,
    /// Externally visible library export (`ArtifactRoots::LibraryExports`).
    LibraryExport,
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
        }
    }

    /// Canonical ascending set of root [`MirFunctionId`]s.
    #[must_use]
    pub const fn ids(&self) -> &BTreeSet<MirFunctionId> {
        match self {
            Self::Executable(ids) | Self::SelectedTests(ids) | Self::LibraryExports(ids) => ids,
        }
    }
}

/// Resolved package/callable evidence supplied to the evidence-taking
/// reachability entry points.
///
/// All fields are plain `radix-mir` data in deterministic containers; a
/// caller holding package-closure (`radix-program`) or backend metadata
/// translates it into this shape. Empty evidence is the context-free query:
/// handlers are unknown, no callback-only targets are seeded, and open
/// indirect calls retain every program function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReachabilityEvidence {
    /// Resolved `ChannelOpen` route text to handler body IDs.
    ///
    /// A locally overriding handler is the single ID the caller resolved
    /// for the route (see [`Self::from_ad_routes`] for the unique-`DefId`
    /// rule CLIF and LIR apply). Multiple IDs per route are retained
    /// together, in ascending order.
    pub handlers: BTreeMap<String, BTreeSet<MirFunctionId>>,
    /// Routes with no unique resolved local handler (missing or ambiguous
    /// `DefId`), mapped to whatever candidate bodies are known (empty when
    /// none are). These routes are preserved as diagnostics in
    /// [`MirReachability::unresolved_handlers`] rather than silently
    /// guessed, matching the existing unresolved-answer refusals.
    pub unresolved_handlers: BTreeMap<String, BTreeSet<MirFunctionId>>,
    /// Callback-only or otherwise externally invoked targets (for example
    /// host-invoked exports) retained even without a syntactic call.
    pub externally_callable: BTreeSet<MirFunctionId>,
    /// Candidate targets for an open `MirCallee::Value` call. When this set
    /// is non-empty it is treated as the caller's complete candidate set;
    /// when empty, an open call retains every function in the program.
    pub open_candidates: BTreeSet<MirFunctionId>,
}

impl ReachabilityEvidence {
    /// Empty evidence: no handlers, no externally callable seeds, and no
    /// open-candidate restriction.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one resolved handler body for a `ChannelOpen` route.
    #[must_use]
    pub fn with_handler(mut self, route: impl Into<String>, handler: MirFunctionId) -> Self {
        self.handlers
            .entry(route.into())
            .or_default()
            .insert(handler);
        self
    }

    /// Record a route with no unique resolved local handler and no known
    /// candidate bodies.
    #[must_use]
    pub fn with_unresolved_handler(mut self, route: impl Into<String>) -> Self {
        self.unresolved_handlers.entry(route.into()).or_default();
        self
    }

    /// Record an unresolved route together with its candidate bodies.
    #[must_use]
    pub fn with_unresolved_handler_candidates(
        mut self,
        route: impl Into<String>,
        candidates: impl IntoIterator<Item = MirFunctionId>,
    ) -> Self {
        self.unresolved_handlers
            .entry(route.into())
            .or_default()
            .extend(candidates);
        self
    }

    /// Record one externally callable (callback-only) target.
    #[must_use]
    pub fn with_externally_callable(mut self, target: MirFunctionId) -> Self {
        self.externally_callable.insert(target);
        self
    }

    /// Record one open-candidate target for unresolved indirect calls.
    #[must_use]
    pub fn with_open_candidate(mut self, target: MirFunctionId) -> Self {
        self.open_candidates.insert(target);
        self
    }

    /// Build evidence from `ad_routes`-style route-to-definition pairs,
    /// applying the same unique-resolution rule as CLIF
    /// (`radix-mir-clif` metadata) and LIR (`resolve_ad_handler_targets`):
    /// a route resolves only when its `DefId` names exactly one function in
    /// `program`; missing or multi-specialization definitions become
    /// unresolved routes carrying every candidate body found.
    #[must_use]
    pub fn from_ad_routes<'a>(
        program: &MirProgram,
        routes: impl IntoIterator<Item = (&'a str, DefId)>,
    ) -> Self {
        let mut by_def: BTreeMap<u32, BTreeSet<MirFunctionId>> = BTreeMap::new();
        for function in &program.functions {
            if let Some(source) = function.source {
                by_def.entry(source.0).or_default().insert(function.id);
            }
        }
        let mut evidence = Self::new();
        for (route, source) in routes {
            let candidates = by_def.get(&source.0).cloned().unwrap_or_default();
            if candidates.len() == 1 {
                evidence
                    .handlers
                    .entry(route.to_owned())
                    .or_default()
                    .extend(candidates);
            } else {
                evidence
                    .unresolved_handlers
                    .entry(route.to_owned())
                    .or_default()
                    .extend(candidates);
            }
        }
        evidence
    }

    /// Every resolved handler body across all routes, in ascending order.
    #[must_use]
    pub fn all_handler_ids(&self) -> BTreeSet<MirFunctionId> {
        self.handlers.values().flatten().copied().collect()
    }

    /// True when no evidence of any kind was supplied.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.handlers.is_empty()
            && self.unresolved_handlers.is_empty()
            && self.externally_callable.is_empty()
            && self.open_candidates.is_empty()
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
    ///
    /// Retained for source compatibility; the query now emits the more
    /// precise [`Self::ClosureConstruction`] / [`Self::ClosureInvocation`]
    /// variants instead of this conflated reason.
    ClosureBody {
        /// Enclosing caller whose body constructed or invoked the closure.
        caller: MirFunctionId,
    },
    /// Retained because `caller` constructed a closure value
    /// (`MirValueKind::Closure`), retaining its environment and body
    /// whether or not the value is invoked in `caller`.
    ClosureConstruction {
        /// Enclosing caller constructing the closure value.
        caller: MirFunctionId,
    },
    /// Retained because `caller` invoked a statically known closure
    /// (`MirCallee::Closure`).
    ClosureInvocation {
        /// Enclosing caller invoking the closure.
        caller: MirFunctionId,
    },
    /// Retained by a closed indirect `MirCallee::Value` call in `caller`
    /// whose slot resolves (flow-insensitively, in `caller`) to this
    /// function constant or closure body.
    ValueCall {
        /// Enclosing caller whose body contained the indirect call.
        caller: MirFunctionId,
    },
    /// Retained as part of the sound-superset candidate set for an open
    /// indirect `MirCallee::Value` call in `caller` whose slot could not
    /// be closed locally.
    UnresolvedValueCall {
        /// Enclosing caller whose body contained the open indirect call.
        caller: MirFunctionId,
    },
    /// Retained as the resolved handler for a literal `ChannelOpen` route
    /// in `caller`.
    HandlerCall {
        /// Enclosing caller opening the route.
        caller: MirFunctionId,
        /// Interned literal route opened by `caller`.
        route: Symbol,
    },
    /// Retained fail-closed because `caller` opened a dynamic,
    /// non-literal, undecoded or unresolved `ChannelOpen` route.
    DynamicHandlerCall {
        /// Enclosing caller opening the route.
        caller: MirFunctionId,
    },
    /// Retained because the function is externally callable
    /// (callback-only/host-invoked evidence); no in-program caller is
    /// recorded, so this behaves like a root in reason chains.
    ExternallyCallable,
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
}

impl ReachabilityReason {
    /// Return the predecessor caller if this function was retained by an edge
    /// from another function, or `None` if it is an artifact root.
    #[must_use]
    pub const fn caller(self) -> Option<MirFunctionId> {
        match self {
            Self::Root(_) | Self::ExternallyCallable => None,
            Self::DirectCall { caller }
            | Self::DefinitionCall { caller, .. }
            | Self::ClosureBody { caller }
            | Self::ClosureConstruction { caller }
            | Self::ClosureInvocation { caller }
            | Self::ValueCall { caller }
            | Self::UnresolvedValueCall { caller }
            | Self::HandlerCall { caller, .. }
            | Self::DynamicHandlerCall { caller }
            | Self::FunctionConstant { caller }
            | Self::HostLaneLaunch { caller }
            | Self::EdgePolicyCallback { caller }
            | Self::CursorStream { caller, .. } => Some(caller),
        }
    }
}

/// Deterministic reachability result over resolved MIR function identities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirReachability {
    roots: ArtifactRoots,
    reasons: BTreeMap<MirFunctionId, ReachabilityReason>,
    discovery_order: Vec<MirFunctionId>,
    evidence: ReachabilityEvidence,
    unresolved_handlers: BTreeMap<String, BTreeSet<MirFunctionId>>,
    unresolved_value_callers: BTreeSet<MirFunctionId>,
    dynamic_handler_callers: BTreeSet<MirFunctionId>,
}

impl MirReachability {
    /// Artifact root policy that seeded this reachability result.
    #[must_use]
    pub const fn roots(&self) -> &ArtifactRoots {
        &self.roots
    }

    /// Evidence supplied to this query (empty for [`program_reachability`]).
    #[must_use]
    pub const fn evidence(&self) -> &ReachabilityEvidence {
        &self.evidence
    }

    /// Unresolved handler routes preserved as diagnostics: the evidence
    /// routes plus every literal route encountered in a reached body that
    /// had no resolved handler, mapped to known candidate bodies.
    #[must_use]
    pub const fn unresolved_handlers(&self) -> &BTreeMap<String, BTreeSet<MirFunctionId>> {
        &self.unresolved_handlers
    }

    /// Callers containing an open indirect call retained as a superset.
    #[must_use]
    pub const fn unresolved_value_callers(&self) -> &BTreeSet<MirFunctionId> {
        &self.unresolved_value_callers
    }

    /// Callers containing a dynamic/unresolved `ChannelOpen` retained
    /// fail-closed over every resolved handler.
    #[must_use]
    pub const fn dynamic_handler_callers(&self) -> &BTreeSet<MirFunctionId> {
        &self.dynamic_handler_callers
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
/// MIR or consulting target emission state. This context-free form delegates
/// to [`program_reachability_with_evidence`] with empty evidence: closed
/// indirect slots still resolve locally, open slots retain every program
/// function, and no handler or externally callable targets are seeded.
#[must_use]
pub fn program_reachability(program: &MirProgram, roots: &ArtifactRoots) -> MirReachability {
    program_reachability_with_evidence(program, roots, &ReachabilityEvidence::new())
}

/// Compute deterministic reachability with caller-supplied handler,
/// externally callable and open-candidate evidence.
///
/// Literal `ChannelOpen` routes cannot be decoded to route text without
/// the program's interner, so a literal route is treated like a dynamic
/// route here (every resolved handler is retained fail-closed); use
/// [`program_reachability_with_evidence_and_interner`] for literal-route
/// precision mirroring CLIF/LIR.
#[must_use]
pub fn program_reachability_with_evidence(
    program: &MirProgram,
    roots: &ArtifactRoots,
    evidence: &ReachabilityEvidence,
) -> MirReachability {
    reachability_with_evidence(program, roots, evidence, None)
}

/// Evidence-taking reachability with the program interner, decoding
/// literal `ChannelOpen` route symbols exactly as LIR pruning does
/// (`decode_textus_literal` over the interned raw payload).
#[must_use]
pub fn program_reachability_with_evidence_and_interner(
    program: &MirProgram,
    roots: &ArtifactRoots,
    evidence: &ReachabilityEvidence,
    interner: &Interner,
) -> MirReachability {
    reachability_with_evidence(program, roots, evidence, Some(interner))
}

fn reachability_with_evidence(
    program: &MirProgram,
    roots: &ArtifactRoots,
    evidence: &ReachabilityEvidence,
    interner: Option<&Interner>,
) -> MirReachability {
    let function_index = program.function_index();
    let mut def_index: BTreeMap<u32, BTreeSet<MirFunctionId>> = BTreeMap::new();
    let mut all_function_ids: BTreeSet<MirFunctionId> = BTreeSet::new();
    for function in &program.functions {
        all_function_ids.insert(function.id);
        if let Some(source) = function.source {
            def_index.entry(source.0).or_default().insert(function.id);
        }
    }
    let handler_ids = evidence.all_handler_ids();

    let mut reasons: BTreeMap<MirFunctionId, ReachabilityReason> = BTreeMap::new();
    let mut discovery_order = Vec::new();
    let mut queue = VecDeque::new();
    let root_kind = roots.kind();
    for &root in roots.ids() {
        if let Entry::Vacant(slot) = reasons.entry(root) {
            slot.insert(ReachabilityReason::Root(root_kind));
            discovery_order.push(root);
            queue.push_back(root);
        }
    }
    // Callback-only exports are observable from outside the program even
    // when no reached body references them syntactically.
    for &externally_callable in &evidence.externally_callable {
        if let Entry::Vacant(slot) = reasons.entry(externally_callable) {
            slot.insert(ReachabilityReason::ExternallyCallable);
            discovery_order.push(externally_callable);
            queue.push_back(externally_callable);
        }
    }

    let mut unresolved_handlers = evidence.unresolved_handlers.clone();
    let mut unresolved_value_callers: BTreeSet<MirFunctionId> = BTreeSet::new();
    let mut dynamic_handler_callers: BTreeSet<MirFunctionId> = BTreeSet::new();

    while let Some(caller_id) = queue.pop_front() {
        // EDGE: A missing function ID (external/dangling root or callee) stays
        // retained as an identity but contributes no outgoing body edges.
        let Some(caller) = program.indexed_function(&function_index, caller_id) else {
            continue;
        };
        let slots = SlotTable::build(caller);
        let mut collector = EdgeCollector {
            caller: caller_id,
            def_index: &def_index,
            evidence,
            interner,
            all_function_ids: &all_function_ids,
            handler_ids: &handler_ids,
            slots: &slots,
            current_block: MirBlockId(0),
            saw_unresolved_value_call: false,
            saw_dynamic_handler_call: false,
            encountered_unresolved_handlers: BTreeMap::new(),
            edges: Vec::new(),
        };
        collector.visit_function(caller);
        if collector.saw_unresolved_value_call {
            unresolved_value_callers.insert(caller_id);
        }
        if collector.saw_dynamic_handler_call {
            dynamic_handler_callers.insert(caller_id);
        }
        for (route, candidates) in collector.encountered_unresolved_handlers {
            unresolved_handlers
                .entry(route)
                .or_default()
                .extend(candidates);
        }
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
        evidence: evidence.clone(),
        unresolved_handlers,
        unresolved_value_callers,
        dynamic_handler_callers,
    }
}

/// Storage slot a callable value can flow through within one function.
///
/// Projection-insensitive by design: every projection of the same local/temp
/// base shares one entry, so storing a function into any field/element of a
/// dispatch-table slot and later calling through any projection of that
/// slot stays a sound union. Statement-value slots are keyed by defining
/// block because value IDs are only valid within their defining block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SlotRef {
    Base(SlotBaseRef),
    Value(MirBlockId, MirValueId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SlotBaseRef {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl SlotRef {
    fn base_of_place(place: &MirPlace) -> Self {
        match place.base {
            MirPlaceBase::Local(local) => Self::Base(SlotBaseRef::Local(local)),
            MirPlaceBase::Temp(temp) => Self::Base(SlotBaseRef::Temp(temp)),
        }
    }

    fn base_of_operand(operand: &MirOperand) -> Option<Self> {
        match operand {
            MirOperand::Place(place) => Some(Self::base_of_place(place)),
            MirOperand::Temp(temp) => Some(Self::Base(SlotBaseRef::Temp(*temp))),
            MirOperand::Value(_) | MirOperand::Constant(_) => None,
        }
    }
}

/// One flow-insensitive assignment feeding the slot fixpoint.
struct SlotAssignment {
    dest: SlotRef,
    targets: BTreeSet<MirFunctionId>,
    sources: Vec<SlotRef>,
    unknown: bool,
}

/// Flow-insensitive per-function resolution of callable slots.
struct SlotTable {
    targets: BTreeMap<SlotRef, BTreeSet<MirFunctionId>>,
    open: BTreeSet<SlotRef>,
    known: BTreeSet<SlotRef>,
}

impl SlotTable {
    fn build(function: &MirFunction) -> Self {
        let mut collector = SlotCollector {
            assignments: Vec::new(),
            param_slots: BTreeSet::new(),
            current_block: MirBlockId(0),
        };
        collector.visit_function(function);
        let mut known = collector.param_slots.clone();
        for assignment in &collector.assignments {
            known.insert(assignment.dest);
        }
        let mut targets: BTreeMap<SlotRef, BTreeSet<MirFunctionId>> = BTreeMap::new();
        let mut open = collector.param_slots.clone();
        // Fixpoint over copy chains: each pass grows the target/open sets
        // monotonically from the previous pass's snapshot, bounded by the
        // finite slot/target sets, so self-copies and cycles terminate.
        loop {
            let before_targets = targets.clone();
            let before_open = open.clone();
            for assignment in &collector.assignments {
                targets
                    .entry(assignment.dest)
                    .or_default()
                    .extend(assignment.targets.iter().copied());
                if assignment.unknown {
                    open.insert(assignment.dest);
                }
                for source in &assignment.sources {
                    if known.contains(source) {
                        if let Some(source_targets) = before_targets.get(source) {
                            targets
                                .entry(assignment.dest)
                                .or_default()
                                .extend(source_targets.iter().copied());
                        }
                        if before_open.contains(source) {
                            open.insert(assignment.dest);
                        }
                    } else {
                        // Copied from a slot with no assignment and no
                        // parameter binding in this function: its value
                        // originates outside the analysed assignments.
                        open.insert(assignment.dest);
                    }
                }
            }
            if targets == before_targets && open == before_open {
                break;
            }
        }
        Self {
            targets,
            open,
            known,
        }
    }

    /// Closed targets for `slot`, when the slot is locally assigned, never
    /// open, and has at least one known function/closure target.
    fn closed_targets(&self, slot: SlotRef) -> Option<&BTreeSet<MirFunctionId>> {
        if !self.known.contains(&slot) || self.open.contains(&slot) {
            return None;
        }
        match self.targets.get(&slot) {
            Some(targets) if !targets.is_empty() => Some(targets),
            _ => None,
        }
    }
}

struct SlotCollector {
    assignments: Vec<SlotAssignment>,
    param_slots: BTreeSet<SlotRef>,
    current_block: MirBlockId,
}

impl SlotCollector {
    fn record(
        &mut self,
        dest: SlotRef,
        targets: BTreeSet<MirFunctionId>,
        sources: Vec<SlotRef>,
        unknown: bool,
    ) {
        self.assignments.push(SlotAssignment {
            dest,
            targets,
            sources,
            unknown,
        });
    }

    fn classify_operand(
        &self,
        operand: &MirOperand,
    ) -> (BTreeSet<MirFunctionId>, Vec<SlotRef>, bool) {
        match operand {
            MirOperand::Constant(MirConstant::Function(id)) => {
                (BTreeSet::from([*id]), Vec::new(), false)
            }
            MirOperand::Constant(_) => (BTreeSet::new(), Vec::new(), true),
            MirOperand::Place(place) => {
                (BTreeSet::new(), vec![SlotRef::base_of_place(place)], false)
            }
            MirOperand::Temp(temp) => (
                BTreeSet::new(),
                vec![SlotRef::Base(SlotBaseRef::Temp(*temp))],
                false,
            ),
            MirOperand::Value(value) => (
                BTreeSet::new(),
                vec![SlotRef::Value(self.current_block, *value)],
                false,
            ),
        }
    }

    fn classify_value(&self, value: &MirValue) -> (BTreeSet<MirFunctionId>, Vec<SlotRef>, bool) {
        match &value.kind {
            MirValueKind::Operand(operand) => self.classify_operand(operand),
            MirValueKind::Closure(closure) => {
                (BTreeSet::from([closure.function]), Vec::new(), false)
            }
            // A function value does not flow through a computed operation
            // in the forms MIR uses to call it; treat any such result as
            // an unknown callable source rather than guessing.
            MirValueKind::Unary { .. }
            | MirValueKind::Binary { .. }
            | MirValueKind::Option(_)
            | MirValueKind::TensorExtent { .. } => (BTreeSet::new(), Vec::new(), true),
        }
    }
}

impl MirVisitor for SlotCollector {
    fn visit_function(&mut self, function: &MirFunction) {
        for param in &function.params {
            self.param_slots
                .insert(SlotRef::Base(SlotBaseRef::Local(param.local)));
        }
        crate::visit::walk_function(self, function);
    }

    fn visit_block(&mut self, block: &MirBlock) {
        self.current_block = block.id;
        walk_block(self, block);
    }

    fn visit_stmt(&mut self, stmt: &MirStatement) {
        match &stmt.kind {
            MirStatementKind::Assign { place, value } => {
                let (targets, sources, unknown) = self.classify_value(value);
                // The same computation is also readable through its
                // statement-value ID within this block.
                self.record(
                    SlotRef::Value(self.current_block, value.id),
                    targets.clone(),
                    sources.clone(),
                    unknown,
                );
                let dest = SlotRef::base_of_place(place);
                self.record(dest, targets, sources, unknown);
            }
            MirStatementKind::Call { destination, .. }
            | MirStatementKind::RuntimeCall { destination, .. } => {
                if let Some(destination) = destination {
                    // A call result flowing into a callable slot is only
                    // known dynamically; the slot stays open.
                    let dest = SlotRef::base_of_place(destination);
                    self.record(dest, BTreeSet::new(), Vec::new(), true);
                }
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                let mut targets = BTreeSet::new();
                let mut sources = Vec::new();
                let mut unknown = false;
                for operand in aggregate.fields.operands() {
                    // A dispatch-table element read back through the same
                    // base slot resolves through the union of its stored
                    // function constants and copied slots. Any other field
                    // keeps the slot open (sound, if imprecise).
                    if let MirOperand::Constant(MirConstant::Function(id)) = operand {
                        targets.insert(*id);
                    } else if let Some(source) = SlotRef::base_of_operand(operand) {
                        sources.push(source);
                    } else if let MirOperand::Value(value) = operand {
                        sources.push(SlotRef::Value(self.current_block, *value));
                    } else {
                        unknown = true;
                    }
                }
                let dest = SlotRef::base_of_place(destination);
                self.record(dest, targets, sources, unknown);
            }
        }
        walk_stmt(self, stmt);
    }

    fn visit_terminator(&mut self, terminator: &crate::MirTerminator) {
        if let MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = &terminator.kind
        {
            if let Some(destination) = destination {
                let dest = SlotRef::base_of_place(destination);
                self.record(dest, BTreeSet::new(), Vec::new(), true);
            }
            let dest = SlotRef::base_of_place(error_place);
            self.record(dest, BTreeSet::new(), Vec::new(), true);
        }
        walk_terminator(self, terminator);
    }

    fn visit_runtime_call(&mut self, call: &MirRuntimeCall) {
        if let MirIntrinsic::ThreadReduce(reduce) = &call.intrinsic {
            for stmt in &reduce.term_body {
                self.visit_stmt(stmt);
            }
        }
        walk_runtime_call(self, call);
    }
}

struct EdgeCollector<'a> {
    caller: MirFunctionId,
    def_index: &'a BTreeMap<u32, BTreeSet<MirFunctionId>>,
    evidence: &'a ReachabilityEvidence,
    interner: Option<&'a Interner>,
    all_function_ids: &'a BTreeSet<MirFunctionId>,
    handler_ids: &'a BTreeSet<MirFunctionId>,
    slots: &'a SlotTable,
    current_block: MirBlockId,
    saw_unresolved_value_call: bool,
    saw_dynamic_handler_call: bool,
    encountered_unresolved_handlers: BTreeMap<String, BTreeSet<MirFunctionId>>,
    edges: Vec<(MirFunctionId, ReachabilityReason)>,
}

impl EdgeCollector<'_> {
    fn push_definition_edges(&mut self, source: DefId, reason: ReachabilityReason) {
        if let Some(targets) = self.def_index.get(&source.0) {
            for &target in targets {
                self.edges.push((target, reason));
            }
        }
    }

    fn push_unresolved_value_edges(&mut self) {
        self.saw_unresolved_value_call = true;
        let reason = ReachabilityReason::UnresolvedValueCall {
            caller: self.caller,
        };
        if self.evidence.open_candidates.is_empty() {
            for &target in self.all_function_ids {
                self.edges.push((target, reason));
            }
        } else {
            for &target in &self.evidence.open_candidates {
                self.edges.push((target, reason));
            }
        }
    }

    fn push_value_call_edges(&mut self, slot: SlotRef) {
        match self.slots.closed_targets(slot) {
            Some(targets) => {
                let targets: Vec<MirFunctionId> = targets.iter().copied().collect();
                for target in targets {
                    self.edges.push((
                        target,
                        ReachabilityReason::ValueCall {
                            caller: self.caller,
                        },
                    ));
                }
            }
            None => self.push_unresolved_value_edges(),
        }
    }

    fn push_dynamic_handler_edges(&mut self) {
        self.saw_dynamic_handler_call = true;
        let reason = ReachabilityReason::DynamicHandlerCall {
            caller: self.caller,
        };
        for &target in self.handler_ids {
            self.edges.push((target, reason));
        }
    }

    fn push_channel_open_edges(&mut self, call: &MirRuntimeCall) {
        let literal_route = match call.args.first() {
            Some(MirOperand::Constant(MirConstant::String(symbol)))
            | Some(MirOperand::Constant(MirConstant::Ascii(symbol))) => Some(*symbol),
            _ => None,
        };
        let Some(symbol) = literal_route else {
            self.push_dynamic_handler_edges();
            return;
        };
        let decoded = self.interner.and_then(|interner| {
            // `resolve` panics on a foreign/out-of-range symbol; a stale
            // interner therefore degrades to the dynamic fail-closed path
            // instead of crashing the query.
            if (symbol.0 as usize) < interner.strings().len() {
                Some(radix_lexer::string_literal::decode_textus_literal(
                    interner.resolve(symbol),
                ))
            } else {
                None
            }
        });
        let Some(route) = decoded else {
            self.push_dynamic_handler_edges();
            return;
        };
        if let Some(handlers) = self.evidence.handlers.get(&route) {
            let handlers: Vec<MirFunctionId> = handlers.iter().copied().collect();
            for target in handlers {
                self.edges.push((
                    target,
                    ReachabilityReason::HandlerCall {
                        caller: self.caller,
                        route: symbol,
                    },
                ));
            }
            return;
        }
        // No resolved handler for this literal route (absent from the
        // evidence, or present only as unresolved): preserve the route as
        // a diagnostic and retain every resolved handler plus this
        // route's known candidates fail-closed. No handler is guessed.
        let mut candidates = self
            .evidence
            .unresolved_handlers
            .get(&route)
            .cloned()
            .unwrap_or_default();
        self.encountered_unresolved_handlers
            .entry(route)
            .or_default()
            .append(&mut candidates.clone());
        let targets: BTreeSet<MirFunctionId> =
            self.handler_ids.union(&candidates).copied().collect();
        self.saw_dynamic_handler_call = true;
        for target in targets {
            self.edges.push((
                target,
                ReachabilityReason::DynamicHandlerCall {
                    caller: self.caller,
                },
            ));
        }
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

#[cfg(test)]
#[path = "reachability_test.rs"]
mod tests;
