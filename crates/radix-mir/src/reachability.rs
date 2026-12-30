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
//!    `ThreadReduce::term_body` statements.

use crate::visit::{MirVisitor, walk_callee, walk_runtime_call, walk_terminator, walk_value};
use crate::{
    MirCallee, MirConstant, MirEdgePolicy, MirFunctionId, MirIntrinsic, MirOperand, MirProgram,
    MirRuntimeCall, MirTerminator, MirTerminatorKind, MirValue, MirValueKind,
};
use radix_hir::DefId;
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
/// MIR or consulting target emission state.
#[must_use]
pub fn program_reachability(program: &MirProgram, roots: &ArtifactRoots) -> MirReachability {
    let function_index = program.function_index();
    let mut def_index: BTreeMap<u32, BTreeSet<MirFunctionId>> = BTreeMap::new();
    for function in &program.functions {
        if let Some(source) = function.source {
            def_index.entry(source.0).or_default().insert(function.id);
        }
    }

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

    while let Some(caller_id) = queue.pop_front() {
        // EDGE: A missing function ID (external/dangling root or callee) stays
        // retained as an identity but contributes no outgoing body edges.
        let Some(caller) = program.indexed_function(&function_index, caller_id) else {
            continue;
        };
        let mut collector = EdgeCollector {
            caller: caller_id,
            def_index: &def_index,
            edges: Vec::new(),
        };
        collector.visit_function(caller);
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
    }
}

struct EdgeCollector<'a> {
    caller: MirFunctionId,
    def_index: &'a BTreeMap<u32, BTreeSet<MirFunctionId>>,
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
