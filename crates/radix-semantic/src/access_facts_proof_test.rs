//! Bounded BFS model checks and contract proofs for [`DeadSourceFlow`].
//!
//! Runs purely against [`DeadSourceFlow`] without HIR, [`TypeTable`], or I/O so
//! reachable combinations of scopes, branches, closures, guards, transfers,
//! revivals, and pending freshness candidates are verified against an
//! independent reference specification and safety/liveness invariants.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use radix_hir::{DefId, HirId};
use radix_lexer::Span;

use super::{
    BindingOrigin, ControlFrame, DeadSourceFact, DeadSourceFlow, DeadSourceReason, FlowFault,
    FlowSnapshot, Liveness, PendingDeadSource, TrackedBinding, TransferOutcome,
};

#[derive(Debug, Clone, Copy)]
struct ExploreBounds {
    max_frame_depth: usize,
    max_scope_depth: usize,
    max_scope_bindings: usize,
    max_branch_arms: usize,
    max_pending: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BindingOriginKey {
    Declared {
        span_start: u32,
        exclusive: bool,
        fresh: bool,
    },
    RevivedExternal,
}

impl From<BindingOrigin> for BindingOriginKey {
    fn from(origin: BindingOrigin) -> Self {
        match origin {
            BindingOrigin::Declared(site) => Self::Declared {
                span_start: site.span.start,
                exclusive: site.exclusive,
                fresh: site.fresh,
            },
            BindingOrigin::RevivedExternal => Self::RevivedExternal,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TrackedBindingKey {
    liveness: Liveness,
    origin: BindingOriginKey,
}

impl From<TrackedBinding> for TrackedBindingKey {
    fn from(entry: TrackedBinding) -> Self {
        Self {
            liveness: entry.liveness,
            origin: BindingOriginKey::from(entry.origin),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SnapshotKey {
    bindings: BTreeMap<u32, TrackedBindingKey>,
    used: BTreeSet<u32>,
}

impl SnapshotKey {
    fn from_snapshot(snapshot: &FlowSnapshot) -> Self {
        let bindings = snapshot
            .bindings
            .iter()
            .map(|(id, entry)| (id.0, TrackedBindingKey::from(*entry)))
            .collect();
        let used = snapshot.used.iter().map(|id| id.0).collect();
        Self { bindings, used }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum FrameKey {
    Guard,
    Closure {
        baseline: SnapshotKey,
    },
    Branch {
        baseline: SnapshotKey,
        arm_outcomes: Vec<SnapshotKey>,
    },
}

impl FrameKey {
    fn from_frame(frame: &ControlFrame) -> Self {
        match frame {
            ControlFrame::Guard => Self::Guard,
            ControlFrame::Closure { baseline } => Self::Closure {
                baseline: SnapshotKey::from_snapshot(baseline),
            },
            ControlFrame::Branch {
                baseline,
                arm_outcomes,
            } => Self::Branch {
                baseline: SnapshotKey::from_snapshot(baseline),
                arm_outcomes: arm_outcomes
                    .iter()
                    .map(SnapshotKey::from_snapshot)
                    .collect(),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct FlowStateKey {
    snapshot: SnapshotKey,
    pending: Vec<(u32, bool)>,
    scopes: Vec<Vec<u32>>,
    frames: Vec<FrameKey>,
}

impl FlowStateKey {
    fn of(flow: &DeadSourceFlow) -> Self {
        Self {
            snapshot: SnapshotKey::from_snapshot(&flow.snapshot),
            pending: flow
                .pending_dead_sources
                .iter()
                .map(|p| (p.fact.source.0, p.valid))
                .collect(),
            scopes: flow
                .scopes
                .iter()
                .map(|scope| scope.iter().map(|id| id.0).collect())
                .collect(),
            frames: flow
                .control_frames
                .iter()
                .map(FrameKey::from_frame)
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum FlowOp {
    DeclareExclusive(DefId),
    DeclareFresh(DefId),
    UsePath(DefId),
    Transfer(DefId),
    ReviveTarget(DefId),
    EnterScope,
    ExitScopeWithEnd,
    ExitScopeNoEnd,
    EnterGuard,
    ExitGuard,
    EnterClosure,
    ExitClosure,
    EnterBranch,
    FinishBranchArm,
    ExitBranch,
    FinalizePending,
}

fn ops_for(ids: &[DefId], include_exclusive: bool, include_fresh: bool) -> Vec<FlowOp> {
    let mut all = Vec::new();
    for &id in ids {
        if include_exclusive {
            all.push(FlowOp::DeclareExclusive(id));
        }
        if include_fresh {
            all.push(FlowOp::DeclareFresh(id));
        }
        all.push(FlowOp::UsePath(id));
        all.push(FlowOp::Transfer(id));
        all.push(FlowOp::ReviveTarget(id));
    }
    all.extend([
        FlowOp::EnterScope,
        FlowOp::ExitScopeWithEnd,
        FlowOp::ExitScopeNoEnd,
        FlowOp::EnterGuard,
        FlowOp::ExitGuard,
        FlowOp::EnterClosure,
        FlowOp::ExitClosure,
        FlowOp::EnterBranch,
        FlowOp::FinishBranchArm,
        FlowOp::ExitBranch,
        FlowOp::FinalizePending,
    ]);
    all
}

fn decl_span(id: DefId) -> Span {
    Span::new(id.0 * 10, id.0 * 10 + 4)
}

fn site_span(id: DefId) -> Span {
    Span::new(id.0 * 100, id.0 * 100 + 5)
}

fn end_span() -> Span {
    Span::new(900, 901)
}

/// Independent reference specification of `DeadSourceFlow` used for lockstep checking.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ReferenceModel {
    bindings: BTreeMap<u32, TrackedBinding>,
    used: BTreeSet<u32>,
    pending: Vec<PendingDeadSource>,
    scopes: Vec<Vec<u32>>,
    frames: Vec<ReferenceFrame>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReferenceFrame {
    Guard,
    Closure {
        bindings: BTreeMap<u32, TrackedBinding>,
        used: BTreeSet<u32>,
    },
    Branch {
        bindings: BTreeMap<u32, TrackedBinding>,
        used: BTreeSet<u32>,
        arms: Vec<(BTreeMap<u32, TrackedBinding>, BTreeSet<u32>)>,
    },
}

impl ReferenceModel {
    fn new() -> Self {
        Self {
            bindings: BTreeMap::new(),
            used: BTreeSet::new(),
            pending: Vec::new(),
            scopes: Vec::new(),
            frames: Vec::new(),
        }
    }

    fn is_top_level(&self) -> bool {
        self.frames.is_empty()
    }

    fn assert_matches(&self, flow: &DeadSourceFlow) {
        let flow_bindings: BTreeMap<u32, TrackedBinding> = flow
            .snapshot
            .bindings
            .iter()
            .map(|(id, &entry)| (id.0, entry))
            .collect();
        let flow_used: BTreeSet<u32> = flow.snapshot.used.iter().map(|id| id.0).collect();
        let flow_scopes: Vec<Vec<u32>> = flow
            .scopes
            .iter()
            .map(|scope| scope.iter().map(|id| id.0).collect())
            .collect();
        assert_eq!(flow_bindings, self.bindings);
        assert_eq!(flow_used, self.used);
        assert_eq!(flow.pending_dead_sources, self.pending);
        assert_eq!(flow_scopes, self.scopes);
        assert_eq!(flow.control_frames.len(), self.frames.len());
        assert_eq!(flow.is_top_level(), self.is_top_level());
    }
}

fn assert_safety_invariants(flow: &DeadSourceFlow) {
    // Any pending candidate still marked valid cannot have its source in the
    // active path's `used` set or in any enclosing closure/branch baseline or
    // already-recorded branch arm's `used` set.
    for pending in &flow.pending_dead_sources {
        if !pending.valid {
            continue;
        }
        let source = pending.fact.source;
        assert!(
            !flow.snapshot.used.contains(&source),
            "valid pending candidate for {source:?} despite active path use"
        );
        for frame in &flow.control_frames {
            match frame {
                ControlFrame::Guard => {}
                ControlFrame::Closure { baseline } => {
                    assert!(
                        !baseline.used.contains(&source),
                        "valid pending candidate for {source:?} despite pre-closure use"
                    );
                }
                ControlFrame::Branch {
                    baseline,
                    arm_outcomes,
                } => {
                    assert!(
                        !baseline.used.contains(&source),
                        "valid pending candidate for {source:?} despite pre-branch use"
                    );
                    for arm in arm_outcomes {
                        assert!(
                            !arm.used.contains(&source),
                            "valid pending candidate for {source:?} despite earlier arm use"
                        );
                    }
                }
            }
        }
    }
}

/// Apply one operation to both `DeadSourceFlow` and `ReferenceModel`, returning
/// `true` when the transition is legal and within `bounds`.
fn step_lockstep(
    flow: &mut DeadSourceFlow,
    model: &mut ReferenceModel,
    op: FlowOp,
    bounds: ExploreBounds,
) -> bool {
    let before_flow = flow.clone();
    let before_top_level = flow.is_top_level();

    match op {
        FlowOp::DeclareExclusive(id) => {
            if flow
                .scopes
                .last()
                .is_some_and(|scope| scope.len() >= bounds.max_scope_bindings)
            {
                return false;
            }
            flow.declare(id, decl_span(id), true, false);
            model
                .bindings
                .insert(id.0, TrackedBinding::declared(decl_span(id), true, false));
            if let Some(scope) = model.scopes.last_mut() {
                scope.push(id.0);
            }
        }
        FlowOp::DeclareFresh(id) => {
            if flow
                .scopes
                .last()
                .is_some_and(|scope| scope.len() >= bounds.max_scope_bindings)
            {
                return false;
            }
            flow.declare(id, decl_span(id), false, true);
            model
                .bindings
                .insert(id.0, TrackedBinding::declared(decl_span(id), false, true));
            if let Some(scope) = model.scopes.last_mut() {
                scope.push(id.0);
            }
        }
        FlowOp::UsePath(id) => {
            flow.mark_path_used(id);
            model.used.insert(id.0);
            for pending in &mut model.pending {
                if pending.fact.source == id {
                    pending.valid = false;
                }
            }
        }
        FlowOp::Transfer(id) => {
            let pending_before = flow.pending_dead_sources.len();
            if pending_before >= bounds.max_pending
                && before_top_level
                && model.bindings.get(&id.0).is_some_and(|entry| {
                    entry.liveness == Liveness::Live
                        && !entry.is_declared_exclusive()
                        && entry.is_declared_fresh()
                })
                && !model.used.contains(&id.0)
            {
                return false;
            }
            let got = flow.transfer(id, false, site_span(id), HirId(id.0), site_span(id));
            let expected = match model.bindings.get(&id.0).copied() {
                Some(entry)
                    if entry.liveness == Liveness::Live
                        && (entry.is_declared_exclusive() || entry.is_declared_fresh()) =>
                {
                    if model.used.contains(&id.0) {
                        TransferOutcome::SuppressedByPriorUse
                    } else {
                        model
                            .bindings
                            .get_mut(&id.0)
                            .expect("checked entry")
                            .liveness = Liveness::Dead;
                        if !model.is_top_level() {
                            TransferOutcome::Transferred(None)
                        } else {
                            let fact = DeadSourceFact {
                                source: id,
                                source_span: entry
                                    .binding_site()
                                    .map_or(site_span(id), |site| site.span),
                                site: Some(HirId(id.0)),
                                site_span: site_span(id),
                                reason: DeadSourceReason::OwnTransfer,
                            };
                            if entry.is_declared_exclusive() {
                                TransferOutcome::Transferred(Some(fact))
                            } else {
                                model.pending.push(PendingDeadSource { fact, valid: true });
                                TransferOutcome::Transferred(None)
                            }
                        }
                    }
                }
                _ => TransferOutcome::NotTransferable,
            };
            assert_eq!(got, expected);
            if !before_top_level {
                assert!(
                    !matches!(got, TransferOutcome::Transferred(Some(_))),
                    "nested control frame must never emit an immediate transfer fact"
                );
                assert_eq!(
                    flow.pending_dead_sources.len(),
                    pending_before,
                    "nested control frame must never queue a pending fact"
                );
            }
        }
        FlowOp::ReviveTarget(id) => {
            flow.revive_target(id);
            model
                .bindings
                .entry(id.0)
                .and_modify(|entry| entry.liveness = Liveness::Live)
                .or_insert_with(TrackedBinding::revived_external);
        }
        FlowOp::EnterScope => {
            if flow.scopes.len() >= bounds.max_scope_depth {
                return false;
            }
            flow.enter_scope();
            model.scopes.push(Vec::new());
        }
        FlowOp::ExitScopeWithEnd | FlowOp::ExitScopeNoEnd => {
            let anchor = matches!(op, FlowOp::ExitScopeWithEnd).then(end_span);
            let got = flow.exit_scope(anchor);
            let Some(scope) = model.scopes.pop() else {
                assert_eq!(got, Err(FlowFault::EmptyScopeStack));
                assert_eq!(
                    *flow, before_flow,
                    "refused ExitScope must not mutate state"
                );
                return false;
            };
            let mut expected = Vec::new();
            if let Some(span) = anchor
                && model.is_top_level()
            {
                for source in scope {
                    let Some(entry) = model.bindings.get(&source).copied() else {
                        continue;
                    };
                    let Some(site) = entry.binding_site() else {
                        continue;
                    };
                    if !(site.exclusive || site.fresh)
                        || model.used.contains(&source)
                        || entry.liveness != Liveness::Live
                    {
                        continue;
                    }
                    expected.push(DeadSourceFact {
                        source: DefId(source),
                        source_span: site.span,
                        site: None,
                        site_span: span,
                        reason: DeadSourceReason::ScopeEnd,
                    });
                    model
                        .bindings
                        .get_mut(&source)
                        .expect("checked binding")
                        .liveness = Liveness::Dead;
                }
            }
            assert_eq!(got, Ok(expected.clone()));
            if !before_top_level {
                assert!(
                    expected.is_empty(),
                    "nested control frame must never emit scope-end facts"
                );
            }
        }
        FlowOp::EnterGuard => {
            if flow.control_frames.len() >= bounds.max_frame_depth {
                return false;
            }
            flow.enter_guard();
            model.frames.push(ReferenceFrame::Guard);
        }
        FlowOp::ExitGuard => {
            let got = flow.exit_guard();
            if !matches!(model.frames.last(), Some(ReferenceFrame::Guard)) {
                assert_eq!(got, Err(FlowFault::MismatchedControlFrame));
                assert_eq!(
                    *flow, before_flow,
                    "refused ExitGuard must not mutate state"
                );
                return false;
            }
            assert_eq!(got, Ok(()));
            model.frames.pop();
        }
        FlowOp::EnterClosure => {
            if flow.control_frames.len() >= bounds.max_frame_depth {
                return false;
            }
            flow.enter_closure();
            model.frames.push(ReferenceFrame::Closure {
                bindings: model.bindings.clone(),
                used: model.used.clone(),
            });
        }
        FlowOp::ExitClosure => {
            let got = flow.exit_closure();
            if !matches!(model.frames.last(), Some(ReferenceFrame::Closure { .. })) {
                assert_eq!(got, Err(FlowFault::MismatchedControlFrame));
                assert_eq!(
                    *flow, before_flow,
                    "refused ExitClosure must not mutate state"
                );
                return false;
            }
            assert_eq!(got, Ok(()));
            if let Some(ReferenceFrame::Closure { bindings, mut used }) = model.frames.pop() {
                used.extend(model.used.iter().copied());
                model.bindings = bindings;
                model.used = used;
            }
        }
        FlowOp::EnterBranch => {
            if flow.control_frames.len() >= bounds.max_frame_depth {
                return false;
            }
            flow.enter_branch();
            model.frames.push(ReferenceFrame::Branch {
                bindings: model.bindings.clone(),
                used: model.used.clone(),
                arms: Vec::new(),
            });
        }
        FlowOp::FinishBranchArm => {
            if matches!(
                model.frames.last(),
                Some(ReferenceFrame::Branch { arms, .. }) if arms.len() >= bounds.max_branch_arms
            ) {
                return false;
            }
            let got = flow.finish_branch_arm();
            let Some(ReferenceFrame::Branch {
                bindings,
                used,
                arms,
            }) = model.frames.last_mut()
            else {
                assert_eq!(got, Err(FlowFault::MismatchedControlFrame));
                assert_eq!(
                    *flow, before_flow,
                    "refused FinishBranchArm must not mutate state"
                );
                return false;
            };
            assert_eq!(got, Ok(()));
            arms.push((model.bindings.clone(), model.used.clone()));
            model.bindings.clone_from(bindings);
            model.used.clone_from(used);
        }
        FlowOp::ExitBranch => {
            let got = flow.exit_branch();
            if !matches!(model.frames.last(), Some(ReferenceFrame::Branch { .. })) {
                assert_eq!(got, Err(FlowFault::MismatchedControlFrame));
                assert_eq!(
                    *flow, before_flow,
                    "refused ExitBranch must not mutate state"
                );
                return false;
            }
            assert_eq!(got, Ok(()));
            if let Some(ReferenceFrame::Branch {
                mut bindings,
                mut used,
                arms,
            }) = model.frames.pop()
            {
                if let Some((first, rest)) = arms.split_first() {
                    for (&id, entry) in &mut bindings {
                        let before = entry.liveness;
                        let mut joined = first.0.get(&id).map_or(before, |arm| arm.liveness);
                        for arm in rest {
                            let next = arm
                                .0
                                .get(&id)
                                .map_or(before, |arm_entry| arm_entry.liveness);
                            joined = joined.join(next);
                        }
                        entry.liveness = joined;
                    }
                    for (_, arm_used) in &arms {
                        used.extend(arm_used.iter().copied());
                    }
                }
                model.bindings = bindings;
                model.used = used;
            }
        }
        FlowOp::FinalizePending => {
            let got = flow.finalize_pending();
            let expected: Vec<DeadSourceFact> = std::mem::take(&mut model.pending)
                .into_iter()
                .filter(|pending| pending.valid)
                .map(|pending| pending.fact)
                .collect();
            assert_eq!(got, expected);
        }
    }

    model.assert_matches(flow);
    assert_safety_invariants(flow);
    true
}

fn assert_can_unwind_cleanly(mut flow: DeadSourceFlow) {
    while let Some(frame) = flow.control_frames.last() {
        let result = match frame {
            ControlFrame::Guard => flow.exit_guard(),
            ControlFrame::Closure { .. } => flow.exit_closure(),
            ControlFrame::Branch { .. } => flow.exit_branch(),
        };
        assert_eq!(result, Ok(()));
    }
    while !flow.scopes.is_empty() {
        assert!(flow.exit_scope(Some(end_span())).is_ok());
    }
    let finalized = flow.finalize_pending();
    for fact in finalized {
        assert!(
            !flow.snapshot.used.contains(&fact.source),
            "finalized pending fact must never belong to a used binding"
        );
    }
    assert!(flow.is_top_level());
    assert!(flow.scopes.is_empty());
    assert!(flow.pending_dead_sources.is_empty());
}

#[test]
fn liveness_join_satisfies_semilattice_laws() {
    let values = [Liveness::Live, Liveness::Dead, Liveness::MaybeDead];
    for &a in &values {
        assert_eq!(a.join(a), a, "idempotence failed for {a:?}");
        assert_eq!(
            Liveness::MaybeDead.join(a),
            Liveness::MaybeDead,
            "MaybeDead must absorb {a:?}"
        );
        for &b in &values {
            assert_eq!(
                a.join(b),
                b.join(a),
                "commutativity failed for ({a:?}, {b:?})"
            );
            assert_eq!(
                a.join(b) == Liveness::Dead,
                a == Liveness::Dead && b == Liveness::Dead,
                "Dead join soundness failed for ({a:?}, {b:?})"
            );
            assert_eq!(
                a.join(b) == Liveness::Live,
                a == Liveness::Live && b == Liveness::Live,
                "Live join soundness failed for ({a:?}, {b:?})"
            );
            for &c in &values {
                assert_eq!(
                    a.join(b).join(c),
                    a.join(b.join(c)),
                    "associativity failed for ({a:?}, {b:?}, {c:?})"
                );
            }
        }
    }
}

fn run_exhaustive_bfs(all_ops: &[FlowOp], bounds: ExploreBounds) -> usize {
    let initial_flow = DeadSourceFlow::default();
    let initial_model = ReferenceModel::new();
    let initial_key = FlowStateKey::of(&initial_flow);

    let mut seen: BTreeSet<FlowStateKey> = BTreeSet::new();
    seen.insert(initial_key.clone());
    let mut queue: VecDeque<(DeadSourceFlow, ReferenceModel, FlowStateKey)> =
        VecDeque::from([(initial_flow, initial_model, initial_key)]);
    let mut edges: Vec<(FlowStateKey, FlowStateKey)> = Vec::new();
    let mut transitions: usize = 0;

    while let Some((flow, model, from_key)) = queue.pop_front() {
        assert_safety_invariants(&flow);
        model.assert_matches(&flow);
        assert_can_unwind_cleanly(flow.clone());

        for &op in all_ops {
            let mut next_flow = flow.clone();
            let mut next_model = model.clone();
            let applied = step_lockstep(&mut next_flow, &mut next_model, op, bounds);
            transitions += 1;
            if !applied {
                continue;
            }
            let to_key = FlowStateKey::of(&next_flow);
            edges.push((from_key.clone(), to_key.clone()));
            if seen.insert(to_key.clone()) {
                queue.push_back((next_flow, next_model, to_key));
            }
        }
    }

    assert!(transitions > seen.len());

    // Graph-wide liveness proof: every reachable state has a backward path
    // from a quiescent state (no open frames, scopes, or pending candidates).
    let quiescent: BTreeSet<&FlowStateKey> = seen
        .iter()
        .filter(|key| key.frames.is_empty() && key.scopes.is_empty() && key.pending.is_empty())
        .collect();
    assert!(
        !quiescent.is_empty(),
        "quiescent terminal states must exist"
    );

    let mut reversed: BTreeMap<&FlowStateKey, Vec<&FlowStateKey>> = BTreeMap::new();
    for (from, to) in &edges {
        reversed.entry(to).or_default().push(from);
    }
    let mut can_reach_quiescent: BTreeSet<&FlowStateKey> = quiescent;
    let mut back: VecDeque<&FlowStateKey> = can_reach_quiescent.iter().copied().collect();
    while let Some(state) = back.pop_front() {
        for prev in reversed.get(state).into_iter().flatten() {
            if can_reach_quiescent.insert(prev) {
                back.push_back(prev);
            }
        }
    }
    assert_eq!(
        can_reach_quiescent.len(),
        seen.len(),
        "every reachable state must have a finite path to a quiescent state"
    );
    seen.len()
}

#[test]
fn dead_source_flow_exhaustive_exclusive_bfs() {
    // Uncapped exhaustive BFS over all reachable states of an exclusive binding
    // across uses, transfers, revivals, lexical scopes, guards, closures, and
    // two-arm branches.
    let bounds = ExploreBounds {
        max_frame_depth: 1,
        max_scope_depth: 1,
        max_scope_bindings: 1,
        max_branch_arms: 2,
        max_pending: 1,
    };
    let all_ops = ops_for(&[DefId(1)], true, false);
    let states = run_exhaustive_bfs(&all_ops, bounds);
    assert!(
        states >= 100,
        "exhaustive exclusive BFS should cover rich state graph, saw {states}"
    );
}

#[test]
fn dead_source_flow_exhaustive_fresh_pending_bfs() {
    // Uncapped exhaustive BFS over all reachable states of a fresh-only binding
    // (exercising pending-candidate queueing, cross-branch/closure invalidation,
    // finalization, revival, scopes, and two-arm joins).
    let bounds = ExploreBounds {
        max_frame_depth: 1,
        max_scope_depth: 1,
        max_scope_bindings: 1,
        max_branch_arms: 2,
        max_pending: 1,
    };
    let all_ops = ops_for(&[DefId(1)], false, true);
    let states = run_exhaustive_bfs(&all_ops, bounds);
    assert!(
        states >= 200,
        "exhaustive fresh-pending BFS should cover rich state graph, saw {states}"
    );
}

#[test]
fn dead_source_flow_coupled_nested_bfs_model_check() {
    // Bounded BFS exercising nested control frames (depth 2), nested scopes (depth 2),
    // and two interacting bindings (DefId(1) + DefId(2)) with both exclusive and fresh origins.
    const MAX_STATES: usize = 3_000;
    let bounds = ExploreBounds {
        max_frame_depth: 2,
        max_scope_depth: 2,
        max_scope_bindings: 2,
        max_branch_arms: 2,
        max_pending: 2,
    };
    let all_ops = ops_for(&[DefId(1), DefId(2)], true, true);

    let initial_flow = DeadSourceFlow::default();
    let initial_model = ReferenceModel::new();
    let initial_key = FlowStateKey::of(&initial_flow);

    let mut seen: BTreeSet<FlowStateKey> = BTreeSet::new();
    seen.insert(initial_key);
    let mut queue: VecDeque<(DeadSourceFlow, ReferenceModel)> =
        VecDeque::from([(initial_flow, initial_model)]);
    let mut visited_nested_frames = false;
    let mut visited_nested_scopes = false;

    while let Some((flow, model)) = queue.pop_front() {
        assert_safety_invariants(&flow);
        model.assert_matches(&flow);
        assert_can_unwind_cleanly(flow.clone());

        if flow.control_frames.len() == 2 {
            visited_nested_frames = true;
        }
        if flow.scopes.len() == 2 {
            visited_nested_scopes = true;
        }

        for &op in &all_ops {
            let mut next_flow = flow.clone();
            let mut next_model = model.clone();
            if !step_lockstep(&mut next_flow, &mut next_model, op, bounds) {
                continue;
            }
            let to_key = FlowStateKey::of(&next_flow);
            if seen.len() < MAX_STATES && seen.insert(to_key) {
                queue.push_back((next_flow, next_model));
            }
        }
    }

    assert!(seen.len() >= 1_000);
    assert!(
        visited_nested_frames,
        "BFS must reach nested control frames"
    );
    assert!(
        visited_nested_scopes,
        "BFS must reach nested lexical scopes"
    );
}

#[test]
fn zero_arm_branch_restores_baseline_unchanged() {
    let mut flow = DeadSourceFlow::default();
    flow.declare(DefId(1), decl_span(DefId(1)), true, false);
    let baseline = flow.snapshot.clone();

    flow.enter_branch();
    assert!(!flow.is_top_level());
    assert_eq!(flow.exit_branch(), Ok(()));

    assert!(flow.is_top_level());
    assert_eq!(flow.snapshot, baseline);
}

#[test]
fn pending_fresh_candidate_invalidated_by_branch_or_closure_use() {
    let mut flow = DeadSourceFlow::default();
    flow.declare(DefId(2), decl_span(DefId(2)), false, true);
    assert_eq!(
        flow.transfer(
            DefId(2),
            false,
            site_span(DefId(2)),
            HirId(20),
            site_span(DefId(2))
        ),
        TransferOutcome::Transferred(None)
    );
    assert_eq!(flow.pending_dead_sources.len(), 1);
    assert!(flow.pending_dead_sources[0].valid);

    // Using DefId(2) inside a closure must invalidate the pending candidate
    // while leaving bindings untouched after closure exit.
    flow.enter_closure();
    flow.mark_path_used(DefId(2));
    assert_eq!(flow.exit_closure(), Ok(()));

    assert!(flow.snapshot.used.contains(&DefId(2)));
    assert!(flow.finalize_pending().is_empty());
}

#[test]
fn branch_arm_use_does_not_poison_sibling_arm_transfer() {
    let mut flow = DeadSourceFlow::default();
    flow.declare(DefId(1), decl_span(DefId(1)), true, false);

    flow.enter_branch();
    // Arm 1: uses DefId(1) without transferring.
    flow.mark_path_used(DefId(1));
    assert_eq!(flow.finish_branch_arm(), Ok(()));

    // Arm 2: starts from baseline (where DefId(1) is unused and Live), so transfer succeeds.
    assert_eq!(
        flow.transfer(
            DefId(1),
            false,
            site_span(DefId(1)),
            HirId(11),
            site_span(DefId(1))
        ),
        TransferOutcome::Transferred(None)
    );
    assert_eq!(flow.finish_branch_arm(), Ok(()));
    assert_eq!(flow.exit_branch(), Ok(()));

    // Joined state: Live join Dead == MaybeDead, and DefId(1) is marked used.
    assert_eq!(
        flow.snapshot.bindings.get(&DefId(1)).map(|b| b.liveness),
        Some(Liveness::MaybeDead)
    );
    assert!(flow.snapshot.used.contains(&DefId(1)));
}

#[test]
fn revived_external_binding_uses_fallback_span_and_skips_scope_end() {
    let mut flow = DeadSourceFlow::default();
    flow.enter_scope();
    flow.revive_target(DefId(9));

    let fallback = Span::new(42, 50);
    let site = Span::new(40, 52);
    let outcome = flow.transfer(DefId(9), true, fallback, HirId(90), site);
    assert_eq!(
        outcome,
        TransferOutcome::Transferred(Some(DeadSourceFact {
            source: DefId(9),
            source_span: fallback,
            site: Some(HirId(90)),
            site_span: site,
            reason: DeadSourceReason::OwnTransfer,
        }))
    );

    // Reviving again and exiting scope emits no ScopeEnd because the external
    // binding has no lexical BindingSite in this scope.
    flow.revive_target(DefId(9));
    assert_eq!(flow.exit_scope(Some(end_span())), Ok(Vec::new()));
}

#[derive(Debug, Clone, Copy)]
enum LoopBodyStep {
    /// Models the HIR driver's transfer-or-use behavior: attempt `transfer`,
    /// falling back to `mark_path_used` when `NotTransferable`.
    TransferOrUse(DefId),
    /// Pure `transfer` without fallback use.
    TransferOnly(DefId),
    UsePath(DefId),
    ReviveTarget(DefId),
    /// Declare a loop-local binding inside a lexical block scope.
    DeclareScopedLocal(DefId),
    /// Nested unknown branch inside the loop body (one arm transfers, one uses).
    NestedBranch(DefId),
    /// Nested closure capturing `id` inside the loop body.
    NestedClosure(DefId),
}

fn apply_loop_step(flow: &mut DeadSourceFlow, step: LoopBodyStep) {
    match step {
        LoopBodyStep::TransferOrUse(id) => {
            let outcome = flow.transfer(id, false, site_span(id), HirId(id.0), site_span(id));
            assert!(
                !matches!(outcome, TransferOutcome::Transferred(Some(_))),
                "loop body must never emit an immediate transfer fact"
            );
            if matches!(outcome, TransferOutcome::NotTransferable) {
                flow.mark_path_used(id);
            }
        }
        LoopBodyStep::TransferOnly(id) => {
            let outcome = flow.transfer(id, false, site_span(id), HirId(id.0), site_span(id));
            assert!(
                !matches!(outcome, TransferOutcome::Transferred(Some(_))),
                "loop body must never emit an immediate transfer fact"
            );
        }
        LoopBodyStep::UsePath(id) => flow.mark_path_used(id),
        LoopBodyStep::ReviveTarget(id) => flow.revive_target(id),
        LoopBodyStep::DeclareScopedLocal(id) => {
            flow.enter_scope();
            flow.declare(id, decl_span(id), true, false);
            assert_eq!(flow.exit_scope(Some(end_span())), Ok(Vec::new()));
        }
        LoopBodyStep::NestedBranch(id) => {
            flow.enter_branch();
            let outcome = flow.transfer(id, false, site_span(id), HirId(id.0), site_span(id));
            assert!(!matches!(outcome, TransferOutcome::Transferred(Some(_))));
            assert_eq!(flow.finish_branch_arm(), Ok(()));
            flow.mark_path_used(id);
            assert_eq!(flow.finish_branch_arm(), Ok(()));
            assert_eq!(flow.exit_branch(), Ok(()));
        }
        LoopBodyStep::NestedClosure(id) => {
            flow.enter_closure();
            let outcome = flow.transfer(id, false, site_span(id), HirId(id.0), site_span(id));
            assert!(!matches!(outcome, TransferOutcome::Transferred(Some(_))));
            flow.mark_path_used(id);
            assert_eq!(flow.exit_closure(), Ok(()));
        }
    }
}

/// Apply one iteration of the conservative loop model (`join(S, body(S))`),
/// mirroring `DeadSourceAnalyzer::with_loop_body`.
fn step_loop_iteration(flow: &mut DeadSourceFlow, body: &[LoopBodyStep]) {
    let pending_len_before = flow.pending_dead_sources.len();
    flow.enter_branch();
    for &step in body {
        apply_loop_step(flow, step);
    }
    assert_eq!(flow.finish_branch_arm(), Ok(()));
    // Empty zero-trip alternative: snapshot is already reset to the loop baseline.
    assert_eq!(flow.finish_branch_arm(), Ok(()));
    assert_eq!(flow.exit_branch(), Ok(()));
    assert_eq!(
        flow.pending_dead_sources.len(),
        pending_len_before,
        "loop iteration must never enqueue new pending candidates"
    );
}

fn liveness_le(lhs: Liveness, rhs: Liveness) -> bool {
    lhs.join(rhs) == rhs
}

/// Assert `before <= after` in the flow lattice: identical baseline keys and
/// origins, ascending `Liveness` toward `MaybeDead`, monotonic `used` growth,
/// and one-way (`true -> false`) pending-candidate invalidation.
fn assert_flow_monotone_step(before: &DeadSourceFlow, after: &DeadSourceFlow) {
    assert_eq!(before.control_frames.len(), after.control_frames.len());
    assert_eq!(before.scopes, after.scopes);
    assert_eq!(
        before.snapshot.bindings.len(),
        after.snapshot.bindings.len(),
        "loop iteration must not leak or drop baseline bindings"
    );
    for (&id, &before_entry) in &before.snapshot.bindings {
        let after_entry = after
            .snapshot
            .bindings
            .get(&id)
            .copied()
            .expect("baseline binding must persist across loop iteration");
        assert_eq!(
            before_entry.origin, after_entry.origin,
            "loop iteration must preserve baseline binding origin"
        );
        assert!(
            liveness_le(before_entry.liveness, after_entry.liveness),
            "liveness must ascend monotonically across loop iteration: {:?} -> {:?}",
            before_entry.liveness,
            after_entry.liveness
        );
    }
    assert!(
        before.snapshot.used.is_subset(&after.snapshot.used),
        "observed uses must grow monotonically across loop iteration"
    );
    assert_eq!(
        before.pending_dead_sources.len(),
        after.pending_dead_sources.len()
    );
    for (prev, next) in before
        .pending_dead_sources
        .iter()
        .zip(&after.pending_dead_sources)
    {
        assert_eq!(prev.fact, next.fact);
        assert!(
            prev.valid || !next.valid,
            "invalidated pending candidate must never become valid again"
        );
    }
}

#[test]
fn liveness_lattice_order_is_a_finite_height_partial_order() {
    let values = [Liveness::Live, Liveness::Dead, Liveness::MaybeDead];
    for &a in &values {
        assert!(liveness_le(a, a), "reflexivity failed for {a:?}");
        assert!(
            liveness_le(a, Liveness::MaybeDead),
            "MaybeDead must be the top element for {a:?}"
        );
        for &b in &values {
            if liveness_le(a, b) && liveness_le(b, a) {
                assert_eq!(a, b, "antisymmetry failed for ({a:?}, {b:?})");
            }
            for &c in &values {
                if liveness_le(a, b) && liveness_le(b, c) {
                    assert!(
                        liveness_le(a, c),
                        "transitivity failed for ({a:?}, {b:?}, {c:?})"
                    );
                }
            }
        }
    }
    assert!(!liveness_le(Liveness::Live, Liveness::Dead));
    assert!(!liveness_le(Liveness::Dead, Liveness::Live));
}

#[test]
fn loop_fixpoint_monotonicity_and_termination_bfs() {
    // Explore reachable starting states for two bindings (DefId(1), DefId(2)),
    // including exclusive, fresh, pending, used, and revived states, and prove
    // that iterating the conservative loop model `F(S) = join(S, body(S))`
    // ascends monotonically in the finite-height lattice and terminates at an
    // exact fixpoint `F(S*) == S*` within `2 * N + 1` iterations.
    let ids = [DefId(1), DefId(2)];
    let local_id = DefId(3);
    let max_iterations = 2 * ids.len() + 1;

    // Build all reachable top-level starting states over 2 bindings via BFS.
    let seed_ops = [
        FlowOp::DeclareExclusive(DefId(1)),
        FlowOp::DeclareFresh(DefId(2)),
        FlowOp::UsePath(DefId(1)),
        FlowOp::UsePath(DefId(2)),
        FlowOp::Transfer(DefId(1)),
        FlowOp::Transfer(DefId(2)),
        FlowOp::ReviveTarget(DefId(1)),
        FlowOp::ReviveTarget(DefId(2)),
    ];
    let seed_bounds = ExploreBounds {
        max_frame_depth: 0,
        max_scope_depth: 0,
        max_scope_bindings: 0,
        max_branch_arms: 0,
        max_pending: 1,
    };

    let init = DeadSourceFlow::default();
    let mut seed_seen: BTreeSet<FlowStateKey> = BTreeSet::from([FlowStateKey::of(&init)]);
    let mut seed_queue: VecDeque<(DeadSourceFlow, ReferenceModel)> =
        VecDeque::from([(init.clone(), ReferenceModel::new())]);
    let mut starting_states: Vec<DeadSourceFlow> = vec![init];

    while let Some((flow, model)) = seed_queue.pop_front() {
        for &op in &seed_ops {
            let mut next_flow = flow.clone();
            let mut next_model = model.clone();
            if !step_lockstep(&mut next_flow, &mut next_model, op, seed_bounds) {
                continue;
            }
            if seed_seen.insert(FlowStateKey::of(&next_flow)) {
                starting_states.push(next_flow.clone());
                seed_queue.push_back((next_flow, next_model));
            }
        }
    }
    assert!(
        starting_states.len() >= 30,
        "seed BFS should span diverse starting states, saw {}",
        starting_states.len()
    );

    // Representative 1-step and 2-step loop bodies covering transfers, HIR
    // transfer-or-use fallback, revivals, loop-local scopes, nested branches,
    // and closures across both bindings.
    let bodies: Vec<Vec<LoopBodyStep>> = vec![
        vec![LoopBodyStep::TransferOrUse(DefId(1))],
        vec![LoopBodyStep::TransferOnly(DefId(1))],
        vec![LoopBodyStep::UsePath(DefId(2))],
        vec![LoopBodyStep::ReviveTarget(DefId(1))],
        vec![LoopBodyStep::DeclareScopedLocal(local_id)],
        vec![LoopBodyStep::NestedBranch(DefId(1))],
        vec![LoopBodyStep::NestedClosure(DefId(2))],
        vec![
            LoopBodyStep::TransferOrUse(DefId(1)),
            LoopBodyStep::ReviveTarget(DefId(1)),
        ],
        vec![
            LoopBodyStep::TransferOrUse(DefId(1)),
            LoopBodyStep::UsePath(DefId(2)),
        ],
        vec![
            LoopBodyStep::ReviveTarget(DefId(1)),
            LoopBodyStep::TransferOrUse(DefId(1)),
        ],
        vec![
            LoopBodyStep::DeclareScopedLocal(local_id),
            LoopBodyStep::NestedBranch(DefId(2)),
        ],
        vec![
            LoopBodyStep::NestedClosure(DefId(1)),
            LoopBodyStep::TransferOrUse(DefId(2)),
        ],
    ];

    let mut observed_multi_step_convergence = false;

    for start in &starting_states {
        for body in &bodies {
            let mut current = start.clone();
            let mut converged_at: Option<usize> = None;

            for iter in 1..=max_iterations {
                let mut next = current.clone();
                step_loop_iteration(&mut next, body);
                assert_flow_monotone_step(&current, &next);
                assert_safety_invariants(&next);

                if next == current {
                    converged_at = Some(iter);
                    break;
                }
                if iter >= 2 {
                    observed_multi_step_convergence = true;
                }
                current = next;
            }

            let iter = converged_at.expect(
                "loop iteration must reach an exact fixpoint within the finite lattice height",
            );
            assert!(iter <= max_iterations);

            // Idempotence at fixpoint: F(S*) == S*.
            let mut after_fixpoint = current.clone();
            step_loop_iteration(&mut after_fixpoint, body);
            assert_eq!(after_fixpoint, current);
        }
    }

    // Confirm that our proof domain exercised genuine multi-step fixpoint
    // ascent (e.g., Live -> MaybeDead on pass 1, then TransferOrUse fallback
    // adding to `used` on pass 2, reaching fixpoint on pass 3).
    assert!(
        observed_multi_step_convergence,
        "BFS should exercise genuine multi-step fixpoint convergence"
    );

    // Order preservation on the liveness lattice for fixed `used`:
    // for every pair S <=_live T with identical keys, origins, and `used`,
    // F(S) <=_live F(T) holds for every pure loop body.
    let pure_bodies: Vec<Vec<LoopBodyStep>> = vec![
        vec![LoopBodyStep::TransferOnly(DefId(1))],
        vec![LoopBodyStep::UsePath(DefId(1))],
        vec![LoopBodyStep::ReviveTarget(DefId(1))],
        vec![LoopBodyStep::NestedBranch(DefId(1))],
        vec![LoopBodyStep::NestedClosure(DefId(1))],
        vec![
            LoopBodyStep::TransferOnly(DefId(1)),
            LoopBodyStep::ReviveTarget(DefId(1)),
        ],
    ];
    let liveness_values = [Liveness::Live, Liveness::Dead, Liveness::MaybeDead];
    for &used_flag in &[false, true] {
        for &l1 in &liveness_values {
            for &l2 in &liveness_values {
                if !liveness_le(l1, l2) {
                    continue;
                }
                let mut s = DeadSourceFlow::default();
                s.declare(DefId(1), decl_span(DefId(1)), true, false);
                s.snapshot
                    .bindings
                    .get_mut(&DefId(1))
                    .expect("declared")
                    .liveness = l1;
                if used_flag {
                    s.mark_path_used(DefId(1));
                }

                let mut t = DeadSourceFlow::default();
                t.declare(DefId(1), decl_span(DefId(1)), true, false);
                t.snapshot
                    .bindings
                    .get_mut(&DefId(1))
                    .expect("declared")
                    .liveness = l2;
                if used_flag {
                    t.mark_path_used(DefId(1));
                }

                for body in &pure_bodies {
                    let mut fs = s.clone();
                    let mut ft = t.clone();
                    step_loop_iteration(&mut fs, body);
                    step_loop_iteration(&mut ft, body);
                    let fs_liveness = fs.snapshot.bindings[&DefId(1)].liveness;
                    let ft_liveness = ft.snapshot.bindings[&DefId(1)].liveness;
                    assert!(
                        liveness_le(fs_liveness, ft_liveness),
                        "liveness order not preserved for ({l1:?} <= {l2:?}, used={used_flag}) under {body:?}: {fs_liveness:?} vs {ft_liveness:?}"
                    );
                }
            }
        }
    }
}
