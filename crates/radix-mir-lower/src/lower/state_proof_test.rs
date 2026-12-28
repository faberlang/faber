//! Bounded BFS model checks and contract proofs for `FunctionBuilder`'s pure state machines in
//! `lower/state.rs`.
//!
//! Runs without `TypeTable`, `Interner`, HIR parsing, or I/O by instantiating the pure state
//! transitions with small bounded block/local/temp IDs and verifying lockstep refinement and
//! coupled safety/liveness invariants across all reachable states.

use std::collections::{BTreeSet, VecDeque};

use radix_mir::{MirBlockId, MirLocalId, MirPlace, MirTempId, MirType};
use radix_types::TypeId;

use super::{
    CfgFrontier, ControlScopeState, ElementWritebackState, PatternBindingMode, ReturnTarget, WitnessCallFrame,
    WitnessCallStack,
};
use crate::lower::{FilumCapture, ReductionFoldContext, TrapCarrier};

// ── 1. ControlScopeState bounded BFS model check ────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ReturnTargetTag {
    Function,
    ReductionFold,
    FilumCapture,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct HandlerModel {
    block: u8,
    depth: usize,
    locals: Vec<u8>,
    temps: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct TrapModel {
    block: u8,
    depth: usize,
    resource_depth: usize,
    error_paths: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ResourceScopeModel {
    locals: Vec<u8>,
    temps: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ScopeStateModel {
    breakables: Vec<usize>,
    handlers: Vec<HandlerModel>,
    traps: Vec<TrapModel>,
    capture_depth: usize,
    resource_scopes: Vec<ResourceScopeModel>,
    eligibility_scopes: Vec<(usize, usize)>,
    device_blocks: Vec<(usize, bool)>,
    return_target: ReturnTargetTag,
    writebacks: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Copy)]
enum ScopeOp {
    BeginResourceScope,
    RecordLocal(u8),
    RecordTemp(u8),
    PopResourceScopesTo(usize),
    DropResourceScopesTo(usize),
    PushBreakable,
    PopBreakable,
    PushHandler(u8),
    PopHandler,
    PushTrap(u8),
    PopTrap,
    TakeInnermostTrap,
    PushEligibility,
    PopEligibility,
    PushDeviceBlock { omnia: bool },
    PopDeviceBlock,
    SetReturnTarget(ReturnTargetTag),
}

const SCOPE_OPS: [ScopeOp; 21] = [
    ScopeOp::BeginResourceScope,
    ScopeOp::RecordLocal(0),
    ScopeOp::RecordTemp(0),
    ScopeOp::PopResourceScopesTo(0),
    ScopeOp::DropResourceScopesTo(0),
    ScopeOp::PushBreakable,
    ScopeOp::PopBreakable,
    ScopeOp::PushHandler(1),
    ScopeOp::PushHandler(2),
    ScopeOp::PopHandler,
    ScopeOp::PushTrap(3),
    ScopeOp::PopTrap,
    ScopeOp::TakeInnermostTrap,
    ScopeOp::PushEligibility,
    ScopeOp::PopEligibility,
    ScopeOp::PushDeviceBlock { omnia: false },
    ScopeOp::PushDeviceBlock { omnia: true },
    ScopeOp::PopDeviceBlock,
    ScopeOp::SetReturnTarget(ReturnTargetTag::Function),
    ScopeOp::SetReturnTarget(ReturnTargetTag::ReductionFold),
    ScopeOp::SetReturnTarget(ReturnTargetTag::FilumCapture),
];

fn dummy_fold() -> ReductionFoldContext {
    let ty = MirType::semantic(TypeId(0));
    ReductionFoldContext {
        ordered: None,
        op: radix_hir::HirReductionOp::Sum,
        term_ty: ty,
        accumulator_ty: ty,
        buckets: Vec::new(),
        coordinates: Vec::new(),
        coordinate_ty: ty,
        group: None,
        group_dims: Vec::new(),
        error_tensor: None,
        dynamic_output: None,
        element: None,
    }
}

fn dummy_capture() -> FilumCapture {
    FilumCapture { term_result: MirLocalId(0), ty: MirType::semantic(TypeId(0)) }
}

fn rebuild_scope_state(model: &ScopeStateModel) -> ControlScopeState {
    // Reconstruct exact coupled state by replaying capture pushes in chronological `depth` order
    // so the private `capture_depth` counter and every entry's depth match `model` exactly.
    let mut state = ControlScopeState::default();
    for scope in &model.resource_scopes {
        state.begin_resource_scope();
        for &l in &scope.locals {
            state.record_resource_local(MirLocalId(u32::from(l)));
        }
        for &t in &scope.temps {
            state.record_resource_temp(MirTempId(u32::from(t)));
        }
    }
    for &res_depth in &model.breakables {
        state.breakables.push(crate::lower::BreakableContext {
            lane_exit: None,
            perge_target: Some(MirBlockId(0)),
            rumpe_target: MirBlockId(0),
            rumpe_used: false,
            resource_depth: res_depth,
            hir_id: None,
            target_id: None,
        });
    }
    // Replay monotonic capture depth: advance `capture_depth` through 1..=model.capture_depth,
    // installing handlers and traps at their exact depth ticks (popped depths advance the counter
    // via a temporary push+pop).
    for d in 1..=model.capture_depth {
        if let Some(h) = model.handlers.iter().find(|h| h.depth == d) {
            let assigned = state.push_handler(
                MirPlace::local(MirLocalId(0)),
                MirType::semantic(TypeId(0)),
                MirBlockId(u32::from(h.block)),
            );
            assert_eq!(assigned, d);
            if let Some(pushed) = state.handlers.last_mut() {
                pushed.resource_locals = h.locals.iter().map(|&l| MirLocalId(u32::from(l))).collect();
                pushed.resource_temps = h.temps.iter().map(|&t| MirTempId(u32::from(t))).collect();
            }
        } else if let Some(t) = model.traps.iter().find(|t| t.depth == d) {
            let mut trap = state.next_trap_context(
                MirPlace::local(MirLocalId(0)),
                MirBlockId(u32::from(t.block)),
                TrapCarrier::RawError,
                t.resource_depth,
            );
            assert_eq!(trap.depth, d);
            trap.error_paths = t.error_paths;
            state.push_trap(trap);
        } else {
            let assigned =
                state.push_handler(MirPlace::local(MirLocalId(0)), MirType::semantic(TypeId(0)), MirBlockId(99));
            assert_eq!(assigned, d);
            state.pop_handler();
        }
    }
    for &(b_len, cap_d) in &model.eligibility_scopes {
        state
            .eligibility_scopes
            .push(crate::lower::EligibilityScopeContext { breakables_len: b_len, capture_depth: cap_d });
    }
    for &(b_len, omnia) in &model.device_blocks {
        state
            .device_blocks
            .push(crate::lower::DeviceBlockContext { breakables_len: b_len, omnia });
    }
    state.return_target = match model.return_target {
        ReturnTargetTag::Function => ReturnTarget::Function,
        ReturnTargetTag::ReductionFold => ReturnTarget::ReductionFold(Box::new(dummy_fold())),
        ReturnTargetTag::FilumCapture => ReturnTarget::ThreadCapture(dummy_capture()),
    };
    state
}

fn apply_scope_op(state: &mut ControlScopeState, model: &mut ScopeStateModel, op: ScopeOp) -> bool {
    match op {
        ScopeOp::BeginResourceScope => {
            if model.resource_scopes.len() >= 2 {
                return false;
            }
            state.begin_resource_scope();
            model
                .resource_scopes
                .push(ResourceScopeModel { locals: Vec::new(), temps: Vec::new() });
            true
        }
        ScopeOp::RecordLocal(local) => {
            state.record_resource_local(MirLocalId(u32::from(local)));
            if let Some(scope) = model.resource_scopes.last_mut()
                && !scope.locals.contains(&local)
            {
                scope.locals.push(local);
            }
            if let Some(handler) = model.handlers.last_mut()
                && !handler.locals.contains(&local)
            {
                handler.locals.push(local);
            }
            true
        }
        ScopeOp::RecordTemp(temp) => {
            state.record_resource_temp(MirTempId(u32::from(temp)));
            if let Some(scope) = model.resource_scopes.last_mut()
                && !scope.temps.contains(&temp)
            {
                scope.temps.push(temp);
            }
            if let Some(handler) = model.handlers.last_mut()
                && !handler.temps.contains(&temp)
            {
                handler.temps.push(temp);
            }
            true
        }
        ScopeOp::PopResourceScopesTo(depth) => {
            let popped = state.pop_inner_resource_scopes(depth);
            let mut expected = Vec::new();
            while model.resource_scopes.len() > depth {
                if let Some(scope) = model.resource_scopes.pop() {
                    expected.push(scope);
                }
            }
            assert_eq!(popped.len(), expected.len());
            for (got, exp) in popped.iter().zip(expected.iter()) {
                let got_l: Vec<u8> = got
                    .locals
                    .iter()
                    .map(|id| u8::try_from(id.0).expect("bounded test id"))
                    .collect();
                let got_t: Vec<u8> = got
                    .temps
                    .iter()
                    .map(|id| u8::try_from(id.0).expect("bounded test id"))
                    .collect();
                assert_eq!(got_l, exp.locals);
                assert_eq!(got_t, exp.temps);
            }
            true
        }
        ScopeOp::DropResourceScopesTo(depth) => {
            state.drop_inner_resource_scopes(depth);
            if model.resource_scopes.len() > depth {
                model.resource_scopes.truncate(depth);
            }
            true
        }
        ScopeOp::PushBreakable => {
            if model.breakables.len() >= 2 {
                return false;
            }
            state.push_breakable(Some(MirBlockId(0)), MirBlockId(0), None, None);
            model.breakables.push(model.resource_scopes.len());
            true
        }
        ScopeOp::PopBreakable => {
            let got = state.pop_breakable();
            let exp = model.breakables.pop();
            assert_eq!(got.map(|b| b.resource_depth), exp);
            true
        }
        ScopeOp::PushHandler(block) => {
            if model.handlers.len() >= 2 || model.capture_depth >= 4 {
                return false;
            }
            // Keep block IDs distinct across active handlers so `eligibility_capture_exits` maps
            // each block unambiguously.
            if model.handlers.iter().any(|h| h.block == block) {
                return false;
            }
            let d = state.push_handler(
                MirPlace::local(MirLocalId(0)),
                MirType::semantic(TypeId(0)),
                MirBlockId(u32::from(block)),
            );
            model.capture_depth += 1;
            assert_eq!(d, model.capture_depth);
            model.handlers.push(HandlerModel {
                block,
                depth: model.capture_depth,
                locals: Vec::new(),
                temps: Vec::new(),
            });
            true
        }
        ScopeOp::PopHandler => {
            let got = state.pop_handler();
            let exp = model.handlers.pop();
            assert_eq!(got.map(|h| h.depth), exp.map(|h| h.depth));
            true
        }
        ScopeOp::PushTrap(block) => {
            if model.traps.len() >= 2 || model.capture_depth >= 4 {
                return false;
            }
            if model.traps.iter().any(|t| t.block == block) {
                return false;
            }
            let res_depth = state.resource_scope_depth();
            let trap = state.next_trap_context(
                MirPlace::local(MirLocalId(0)),
                MirBlockId(u32::from(block)),
                TrapCarrier::RawError,
                res_depth,
            );
            model.capture_depth += 1;
            assert_eq!(trap.depth, model.capture_depth);
            state.push_trap(trap);
            model.traps.push(TrapModel {
                block,
                depth: model.capture_depth,
                resource_depth: res_depth,
                error_paths: false,
            });
            true
        }
        ScopeOp::PopTrap => {
            let Some(exp) = model.traps.pop() else {
                let got = state.pop_trap_checked(0, 999);
                assert!(got.is_none());
                return true;
            };
            let base_len = model.traps.len();
            let got = state.pop_trap_checked(base_len, exp.depth);
            let got = got.expect("matched trap pop must succeed");
            assert_eq!(got.depth, exp.depth);
            assert_eq!(got.error_paths, exp.error_paths);
            true
        }
        ScopeOp::TakeInnermostTrap => {
            let got = state.take_innermost_trap();
            let handler_depth = model.handlers.last().map_or(0, |h| h.depth);
            let expected = match model.traps.last_mut() {
                Some(trap) if trap.depth > handler_depth => {
                    let snapshot_depth = trap.depth;
                    trap.error_paths = true;
                    Some(snapshot_depth)
                }
                _ => None,
            };
            assert_eq!(got.map(|t| t.depth), expected);
            true
        }
        ScopeOp::PushEligibility => {
            if model.eligibility_scopes.len() >= 2 {
                return false;
            }
            state.push_eligibility_scope();
            model
                .eligibility_scopes
                .push((model.breakables.len(), model.capture_depth));
            true
        }
        ScopeOp::PopEligibility => {
            let got = state.pop_eligibility_scope();
            let exp = model.eligibility_scopes.pop();
            assert_eq!(got.map(|e| (e.breakables_len, e.capture_depth)), exp);
            true
        }
        ScopeOp::PushDeviceBlock { omnia } => {
            if model.device_blocks.len() >= 2 {
                return false;
            }
            state.push_device_block(omnia);
            model.device_blocks.push((model.breakables.len(), omnia));
            true
        }
        ScopeOp::PopDeviceBlock => {
            let got = state.pop_device_block();
            let exp = model.device_blocks.pop();
            assert_eq!(got.map(|d| (d.breakables_len, d.omnia)), exp);
            true
        }
        ScopeOp::SetReturnTarget(tag) => {
            let next = match tag {
                ReturnTargetTag::Function => ReturnTarget::Function,
                ReturnTargetTag::ReductionFold => ReturnTarget::ReductionFold(Box::new(dummy_fold())),
                ReturnTargetTag::FilumCapture => ReturnTarget::ThreadCapture(dummy_capture()),
            };
            let _prev = state.return_target.replace(next);
            model.return_target = tag;
            true
        }
    }
}

fn assert_scope_invariants(state: &ControlScopeState, model: &ScopeStateModel) {
    assert_eq!(state.capture_depth(), model.capture_depth);
    assert_eq!(
        state.has_active_capture(),
        !model.handlers.is_empty() || !model.traps.is_empty()
    );
    assert_eq!(state.resource_scope_depth(), model.resource_scopes.len());

    // Capture-depth strict monotonicity & handler/trap disjointness.
    let mut seen_depths = BTreeSet::new();
    for pair in state.handlers.windows(2) {
        assert!(pair[0].depth < pair[1].depth, "handler depths must strictly increase");
    }
    for h in &state.handlers {
        assert!(h.depth >= 1 && h.depth <= state.capture_depth());
        assert!(seen_depths.insert(h.depth), "duplicate capture depth");
    }
    for pair in state.traps.windows(2) {
        assert!(pair[0].depth < pair[1].depth, "trap depths must strictly increase");
    }
    for t in &state.traps {
        assert!(t.depth >= 1 && t.depth <= state.capture_depth());
        assert!(seen_depths.insert(t.depth), "handler and trap must never share a depth");
    }

    // Eligibility exit counts across breakable depths and capture targets.
    for depth in 0..=3 {
        let exp_elig = model
            .eligibility_scopes
            .iter()
            .rev()
            .take_while(|&&(b_len, _)| b_len >= depth)
            .count();
        assert_eq!(state.eligibility_exits_to(depth), exp_elig);

        let exp_dev = model
            .device_blocks
            .iter()
            .rev()
            .take_while(|&&(b_len, _)| b_len >= depth)
            .count();
        assert_eq!(state.device_exits_to(depth), exp_dev);
    }

    for target_block in [1u8, 2, 3, 99] {
        let target_depth = model
            .handlers
            .iter()
            .find(|h| h.block == target_block)
            .map(|h| h.depth)
            .or_else(|| {
                model
                    .traps
                    .iter()
                    .find(|t| t.block == target_block)
                    .map(|t| t.depth)
            });
        let exp_cap = target_depth.map_or(0, |d| {
            model
                .eligibility_scopes
                .iter()
                .rev()
                .take_while(|&&(_, cap_d)| cap_d >= d)
                .count()
        });
        assert_eq!(state.eligibility_capture_exits(MirBlockId(u32::from(target_block))), exp_cap);
    }

    assert_eq!(
        state.in_omnia_device_block(),
        model.device_blocks.last().is_some_and(|&(_, omnia)| omnia)
    );

    // Non-destructive peek of inner resource scopes must match LIFO order.
    for depth in 0..=2 {
        let peeked = state.peek_inner_resource_scopes(depth);
        let expected_count = model.resource_scopes.len().saturating_sub(depth);
        assert_eq!(peeked.len(), expected_count);
    }

    // Mutual exclusivity of ReturnTarget variants.
    assert!(
        !(state.return_target.reduction_fold().is_some() && state.return_target.filum_capture().is_some()),
        "ReductionFold and FilumCapture must never be active simultaneously"
    );
}

#[test]
fn control_scope_state_bfs_model_check() {
    let init = ScopeStateModel {
        breakables: Vec::new(),
        handlers: Vec::new(),
        traps: Vec::new(),
        capture_depth: 0,
        resource_scopes: Vec::new(),
        eligibility_scopes: Vec::new(),
        device_blocks: Vec::new(),
        return_target: ReturnTargetTag::Function,
        writebacks: None,
    };
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(init.clone());
    queue.push_back(init);

    let mut transitions = 0usize;
    while let Some(model) = queue.pop_front() {
        let base_state = rebuild_scope_state(&model);
        assert_scope_invariants(&base_state, &model);

        for &op in &SCOPE_OPS {
            let mut next_state = rebuild_scope_state(&model);
            let mut next_model = model.clone();
            if !apply_scope_op(&mut next_state, &mut next_model, op) {
                continue;
            }
            transitions += 1;
            assert_scope_invariants(&next_state, &next_model);
            if visited.len() < 4000 && visited.insert(next_model.clone()) {
                queue.push_back(next_model);
            }
        }
    }

    assert!(
        visited.len() >= 500,
        "BFS must explore rich coupled state space, got {}",
        visited.len()
    );
    assert!(transitions >= 5000);
}

#[test]
fn pop_trap_checked_recovers_from_unbalanced_stack() {
    let mut state = ControlScopeState::default();
    let outer = state.next_trap_context(MirPlace::local(MirLocalId(0)), MirBlockId(1), TrapCarrier::RawError, 0);
    let (base_len, outer_depth) = state.push_trap(outer);
    // Simulate a buggy nested lowering that left an extra trap on the stack.
    let leaked = state.next_trap_context(MirPlace::local(MirLocalId(1)), MirBlockId(2), TrapCarrier::RawError, 0);
    state.push_trap(leaked);

    assert!(state.pop_trap_checked(base_len, outer_depth).is_none());
    assert!(state.traps.is_empty(), "unbalanced pop must truncate back to base_len");
}

#[test]
fn return_target_and_writebacks_and_pattern_mode_transitions() {
    let mut wb: ElementWritebackState<u8> = ElementWritebackState::default();
    assert!(!wb.is_collecting());
    assert!(!wb.record(1));

    let outer = wb.begin_collection();
    assert!(wb.is_collecting());
    assert!(wb.record(10));
    let suspended = wb.suspend();
    assert!(!wb.is_collecting());
    assert!(!wb.record(99));
    wb.restore(suspended);
    assert!(wb.record(20));
    let collected = wb.finish_collection(outer);
    assert_eq!(collected, vec![10, 20]);
    assert!(!wb.is_collecting());

    assert!(!PatternBindingMode::from_shared(false).is_shared());
    assert!(PatternBindingMode::from_shared(true).is_shared());

    let mut rt: ReturnTarget<u8, u8> = ReturnTarget::default();
    assert!(rt.reduction_fold().is_none() && rt.filum_capture().is_none());
    let prev = rt.replace(ReturnTarget::ReductionFold(Box::new(7)));
    assert_eq!(rt.reduction_fold(), Some(&7));
    assert!(rt.filum_capture().is_none());
    let prev2 = rt.replace(ReturnTarget::ThreadCapture(9));
    assert!(rt.reduction_fold().is_none());
    assert_eq!(rt.filum_capture(), Some(&9));
    rt.replace(prev2);
    assert_eq!(rt.reduction_fold(), Some(&7));
    rt.replace(prev);
    assert!(rt.reduction_fold().is_none() && rt.filum_capture().is_none());
}

// ── 2. WitnessCallStack bounded BFS model check ─────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum WitnessFrameModel {
    InProgress { current: u32, pending: Vec<u8> },
    Completed { pending: Vec<u8> },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct WitnessStackModel {
    frames: Vec<WitnessFrameModel>,
}

#[derive(Debug, Clone, Copy)]
enum WitnessOp {
    BeginFrame,
    SetArgument(u32),
    PushPending(u8),
    EndFrame,
    DrainCompletedTop,
    DiscardFrom(usize),
}

const WITNESS_OPS: [WitnessOp; 8] = [
    WitnessOp::BeginFrame,
    WitnessOp::SetArgument(0),
    WitnessOp::SetArgument(1),
    WitnessOp::PushPending(7),
    WitnessOp::EndFrame,
    WitnessOp::DrainCompletedTop,
    WitnessOp::DiscardFrom(0),
    WitnessOp::DiscardFrom(1),
];

fn rebuild_witness_stack(model: &WitnessStackModel) -> WitnessCallStack<u8> {
    let mut built = WitnessCallStack::default();
    for frame in &model.frames {
        match frame {
            WitnessFrameModel::InProgress { current, pending } => {
                built.begin_frame();
                built.set_argument(*current);
                for &p in pending {
                    assert!(built.push_pending(p));
                }
            }
            WitnessFrameModel::Completed { pending } => {
                built.begin_frame();
                for &p in pending {
                    assert!(built.push_pending(p));
                }
                built.end_frame();
            }
        }
    }
    built
}

fn snapshot_witness_stack(stack: &WitnessCallStack<u8>) -> WitnessStackModel {
    WitnessStackModel {
        frames: stack
            .frames()
            .iter()
            .map(|f| match f {
                WitnessCallFrame::InProgress { current, pending } => {
                    WitnessFrameModel::InProgress { current: *current, pending: pending.clone() }
                }
                WitnessCallFrame::Completed { pending } => WitnessFrameModel::Completed { pending: pending.clone() },
            })
            .collect(),
    }
}

fn count_pending(stack: &WitnessCallStack<u8>) -> usize {
    stack
        .frames()
        .iter()
        .map(|f| match f {
            WitnessCallFrame::InProgress { pending, .. } | WitnessCallFrame::Completed { pending } => pending.len(),
        })
        .sum()
}

#[test]
fn witness_call_stack_bfs_model_check() {
    let init = WitnessCallStack::<u8>::default();
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(snapshot_witness_stack(&init));
    queue.push_back(init);

    let mut transitions = 0usize;
    while let Some(state) = queue.pop_front() {
        // Invariant: `has_active_frame` agrees with `active_frame_index` and `active_argument_ordinal`.
        assert_eq!(state.has_active_frame(), state.active_frame_index().is_some());
        assert_eq!(state.has_active_frame(), state.active_argument_ordinal().is_some());

        for &op in &WITNESS_OPS {
            let mut next = state.clone();
            let before_count = count_pending(&next);
            let mut added = 0usize;
            let mut accounted_out = 0usize;

            match op {
                WitnessOp::BeginFrame => {
                    if next.frames().len() >= 3 {
                        continue;
                    }
                    let undrained = next.begin_frame();
                    accounted_out += undrained.len();
                    // Invariant: after begin_frame, no Completed frames remain anywhere.
                    assert!(
                        next.frames()
                            .iter()
                            .all(|f| matches!(f, WitnessCallFrame::InProgress { .. })),
                        "begin_frame must discard all completed frames"
                    );
                    assert_eq!(next.active_argument_ordinal(), Some(0));
                }
                WitnessOp::SetArgument(ord) => {
                    next.set_argument(ord);
                    if next.has_active_frame() {
                        assert_eq!(next.active_argument_ordinal(), Some(ord));
                    }
                }
                WitnessOp::PushPending(val) => {
                    if let Some(idx) = next.active_frame_index()
                        && let WitnessCallFrame::InProgress { pending, .. } = &next.frames()[idx]
                        && pending.len() >= 2
                    {
                        continue;
                    }
                    let accepted = next.push_pending(val);
                    assert_eq!(accepted, state.has_active_frame());
                    if accepted {
                        added = 1;
                    }
                }
                WitnessOp::EndFrame => {
                    let active_before = next.active_frame_index();
                    let undrained = next.end_frame();
                    accounted_out += undrained.len();
                    if let Some(idx) = active_before {
                        assert!(matches!(next.frames()[idx], WitnessCallFrame::Completed { .. }));
                        // No completed frames may remain above the newly completed frame.
                        assert!(
                            next.frames()[idx + 1..]
                                .iter()
                                .all(|f| matches!(f, WitnessCallFrame::InProgress { .. }))
                        );
                    } else {
                        assert_eq!(undrained, Vec::<u8>::new());
                    }
                }
                WitnessOp::DrainCompletedTop => {
                    let peeked = next.peek_completed_top().map(<[u8]>::to_vec);
                    let popped = next.pop_completed_top();
                    assert_eq!(peeked, popped);
                    if let Some(entries) = popped {
                        accounted_out += entries.len();
                    }
                }
                WitnessOp::DiscardFrom(start) => {
                    let undrained = next.discard_completed_from(start);
                    accounted_out += undrained.len();
                    let clamped = start.min(next.frames().len());
                    assert!(
                        next.frames()[clamped..]
                            .iter()
                            .all(|f| matches!(f, WitnessCallFrame::InProgress { .. }))
                    );
                }
            }

            // Conservation invariant: no deferred witness store is ever silently dropped.
            assert_eq!(
                before_count + added,
                count_pending(&next) + accounted_out,
                "deferred witness entry conservation violated on {op:?}"
            );

            transitions += 1;
            let snap = snapshot_witness_stack(&next);
            if visited.insert(snap) {
                queue.push_back(next);
            }
        }
    }

    assert!(
        visited.len() >= 40,
        "expected nontrivial witness stack state space, got {}",
        visited.len()
    );
    assert!(transitions >= 300);
    // Silence helper unused warning if replay path is kept concise.
    let _ = rebuild_witness_stack(&WitnessStackModel { frames: Vec::new() });
}

// ── 3. CfgFrontier bounded BFS model check ──────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct FrontierWorld {
    terminated: [bool; 3],
    current: Option<u8>,
    last_terminated: Option<u8>,
}

#[derive(Debug, Clone, Copy)]
enum FrontierOp {
    SwitchTo(u8),
    TerminateCurrent,
    SealUnreachable(u8),
    FinishBlocks,
}

const FRONTIER_OPS: [FrontierOp; 8] = [
    FrontierOp::SwitchTo(0),
    FrontierOp::SwitchTo(1),
    FrontierOp::SwitchTo(2),
    FrontierOp::TerminateCurrent,
    FrontierOp::SealUnreachable(0),
    FrontierOp::SealUnreachable(1),
    FrontierOp::SealUnreachable(2),
    FrontierOp::FinishBlocks,
];

#[test]
fn cfg_frontier_bfs_model_check() {
    let init = (
        CfgFrontier::default(),
        FrontierWorld { terminated: [false; 3], current: None, last_terminated: None },
    );
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(init.1);
    queue.push_back(init);

    let mut transitions = 0usize;
    while let Some((frontier, world)) = queue.pop_front() {
        assert_eq!(
            frontier
                .current()
                .map(|b| u8::try_from(b.0).expect("bounded block id")),
            world.current
        );
        assert_eq!(
            frontier
                .last_terminated()
                .map(|b| u8::try_from(b.0).expect("bounded block id")),
            world.last_terminated
        );
        if let Some(cur) = world.current {
            assert!(
                !world.terminated[usize::from(cur)],
                "frontier must never point to a terminated block"
            );
        }
        if let Some(last) = world.last_terminated {
            assert!(
                world.terminated[usize::from(last)],
                "last_terminated must point to a terminated block"
            );
        }

        for &op in &FRONTIER_OPS {
            let mut next_frontier = frontier;
            let mut next_world = world;
            match op {
                FrontierOp::SwitchTo(b) => {
                    let is_term = next_world.terminated[usize::from(b)];
                    next_frontier.switch_to(MirBlockId(u32::from(b)), is_term);
                    next_world.current = if is_term { None } else { Some(b) };
                }
                FrontierOp::TerminateCurrent => {
                    if let Some(cur) = next_frontier.current() {
                        let idx = cur.0 as usize;
                        assert!(!next_world.terminated[idx]);
                        next_world.terminated[idx] = true;
                        next_frontier.on_terminated(cur);
                        next_world.current = None;
                        next_world.last_terminated = Some(u8::try_from(idx).expect("bounded block index"));
                    }
                }
                FrontierOp::SealUnreachable(b) => {
                    next_world.terminated[usize::from(b)] = true;
                    next_frontier.on_sealed(MirBlockId(u32::from(b)));
                    if next_world.current == Some(b) {
                        next_world.current = None;
                    }
                }
                FrontierOp::FinishBlocks => {
                    next_frontier.reset();
                    next_world.terminated = [false; 3];
                    next_world.current = None;
                    next_world.last_terminated = None;
                }
            }
            transitions += 1;
            if visited.insert(next_world) {
                queue.push_back((next_frontier, next_world));
            }
        }
    }

    assert!(visited.len() >= 30, "expected rich frontier state space, got {}", visited.len());
    assert!(transitions >= 200);
}
