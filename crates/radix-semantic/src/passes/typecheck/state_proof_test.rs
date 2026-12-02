//! Bounded BFS model checks and lockstep refinement proofs for `TypeChecker`'s
//! pure scoped state machines in `passes/typecheck/state.rs`.
//!
//! Runs with no HIR module, type arena, diagnostics, or I/O by instantiating the
//! generic state parameters with small integer IDs.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Symbol;

use super::state::{
    AssertRefinementStack, BodyFrame, BodyPosture, CallDefaultCheckpoint, CallableSuspension,
    ErrorSink, FailableCallTracker, IntervallumMode, ReturnChannel, ScopeStack, ShapeBoundaryKind,
    ShapeSiteState, SizeParamContext,
};

// ── Proof 1: BodyFrame + ErrorSink + FailableCallTracker lockstep BFS ──────

/// Independent flat reference model mirroring the legacy 12-field `BodyFrame`
/// plus `FailableCallTracker` counters.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct LegacyBodySnapshot {
    in_main_frame: bool,
    device: bool,
    air: bool,
    nucleum_entry: bool,
    generator: bool,
    await_ctx: bool,
    await_return_ctx: bool,
    current_return: Option<u8>,
    inferred_return: Option<u8>,
    allow_inferred_return: bool,
    error_kind: Option<(u8, u8)>, // (0=Fn, 1=Local, 2=Trap), payload
    trap_error_flow: bool,
}

impl LegacyBodySnapshot {
    fn root_host() -> Self {
        Self {
            in_main_frame: false,
            device: false,
            air: false,
            nucleum_entry: false,
            generator: false,
            await_ctx: false,
            await_return_ctx: false,
            current_return: None,
            inferred_return: None,
            allow_inferred_return: false,
            error_kind: None,
            trap_error_flow: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct BodyModel {
    current: LegacyBodySnapshot,
    body_stack: Vec<LegacyBodySnapshot>,
    /// Saved `(error_kind, trap_error_flow)` for nested `fac/cape` and `capta` blocks.
    sink_stack: Vec<(Option<(u8, u8)>, bool, bool)>, // (prev_err, prev_flow, is_trap)
    checked: u32,
    proven: u32,
    default_stack: Vec<(u32, u32)>,
    dead_defaults: Vec<u8>,
}

#[derive(Debug, Clone)]
struct BodyRuntime {
    current: BodyFrame<u8, u8>,
    body_stack: Vec<BodyFrame<u8, u8>>,
    sink_stack: Vec<(Option<ErrorSink<u8, u8>>, bool)>, // (prev_sink, is_trap)
    tracker: FailableCallTracker<u8>,
    default_stack: Vec<CallDefaultCheckpoint>,
}

#[derive(Debug, Clone, Copy)]
enum BodyOp {
    EnterMain {
        is_async: bool,
    },
    EnterFn {
        is_kernel: bool,
        air_lane: bool,
        is_async: bool,
        is_generator: bool,
        ret: Option<u8>,
        err: Option<u8>,
    },
    EnterNested {
        ret_mode: u8, // 0=Disallowed, 1=Expected(3), 2=Infer
        has_err: bool,
    },
    ExitBody,
    RecordReturn(u8),
    EnterLocalSink(u8),
    EnterTrap(u8),
    MarkTrapFlow(u8),
    ExitSink,
    BeginCallDefault,
    RecordFailable {
        proven: bool,
    },
    FinishCallDefault(u8),
}

const BODY_OPS: [BodyOp; 17] = [
    BodyOp::EnterMain { is_async: false },
    BodyOp::EnterMain { is_async: true },
    BodyOp::EnterFn {
        is_kernel: false,
        air_lane: false,
        is_async: true,
        is_generator: false,
        ret: Some(1),
        err: Some(2),
    },
    BodyOp::EnterFn {
        is_kernel: true,
        air_lane: true,
        is_async: false,
        is_generator: false,
        ret: None,
        err: None,
    },
    BodyOp::EnterFn {
        is_kernel: false,
        air_lane: false,
        is_async: true,
        is_generator: true,
        ret: Some(1),
        err: None,
    },
    BodyOp::EnterNested {
        ret_mode: 0,
        has_err: false,
    },
    BodyOp::EnterNested {
        ret_mode: 1,
        has_err: true,
    },
    BodyOp::EnterNested {
        ret_mode: 2,
        has_err: false,
    },
    BodyOp::ExitBody,
    BodyOp::RecordReturn(1),
    BodyOp::RecordReturn(2),
    BodyOp::EnterLocalSink(5),
    BodyOp::EnterTrap(0),
    BodyOp::EnterTrap(1),
    BodyOp::MarkTrapFlow(0),
    BodyOp::MarkTrapFlow(1),
    BodyOp::ExitSink,
];

fn assert_body_lockstep(rt: &BodyRuntime, model: &BodyModel) {
    let p = rt.current.posture;
    let m = &model.current;

    // 1. Structural safety invariants (impossible states remain unrepresentable).
    if p.in_main_frame() {
        assert!(!p.is_device_function());
        assert!(!p.is_air_function());
        assert!(!p.is_nucleum_entry());
        assert!(!p.is_generator());
        assert!(!p.allows_await_return());
    }
    if p.is_nucleum_entry() {
        assert!(p.is_device_function());
    }
    if p.allows_await_return() {
        assert!(p.allows_await());
        assert!(!p.is_generator());
    }
    if rt.current.return_channel.expected().is_some() {
        assert!(rt.current.return_channel.allows_return());
    }

    // 2. Exact refinement against the legacy 12-field model.
    assert_eq!(p.in_main_frame(), m.in_main_frame);
    assert_eq!(p.is_device_function(), m.device);
    assert_eq!(p.is_air_function(), m.air);
    assert_eq!(p.is_nucleum_entry(), m.nucleum_entry);
    assert_eq!(p.is_generator(), m.generator);
    assert_eq!(p.allows_await(), m.await_ctx);
    assert_eq!(p.allows_await_return(), m.await_return_ctx);
    assert_eq!(rt.current.return_channel.expected(), m.current_return);
    assert_eq!(
        rt.current.return_channel.allows_return(),
        m.current_return.is_some() || m.allow_inferred_return
    );
    match rt.current.return_channel {
        ReturnChannel::Infer(slot) => {
            assert!(m.current_return.is_none() && m.allow_inferred_return);
            assert_eq!(slot, m.inferred_return);
        }
        ReturnChannel::Expected(ty) => {
            assert_eq!(m.current_return, Some(ty));
            assert_eq!(m.inferred_return, None);
        }
        ReturnChannel::Disallowed => {
            assert_eq!(m.current_return, None);
            assert!(!m.allow_inferred_return);
            assert_eq!(m.inferred_return, None);
        }
    }

    let rt_sink = rt.current.error_sink.map(|sink| match sink {
        ErrorSink::Function(ty) => (0u8, ty, false),
        ErrorSink::Local(ty) => (1u8, ty, false),
        ErrorSink::Trap { hole, error_flowed } => (2u8, hole, error_flowed),
    });
    match (rt_sink, m.error_kind) {
        (None, None) => assert!(!m.trap_error_flow),
        (Some((kind, val, flowed)), Some((m_kind, m_val))) => {
            assert_eq!(kind, m_kind);
            assert_eq!(val, m_val);
            if kind == 2 {
                assert_eq!(flowed, m.trap_error_flow);
            } else {
                assert!(!flowed);
            }
        }
        _ => panic!(
            "error sink mismatch: rt={rt_sink:?}, model={:?}",
            m.error_kind
        ),
    }

    assert_eq!(rt.tracker.checked, model.checked);
    assert_eq!(rt.tracker.proven, model.proven);
    assert_eq!(rt.tracker.dead_defaults, model.dead_defaults);
}

fn apply_body_op(rt: &mut BodyRuntime, model: &mut BodyModel, op: BodyOp) {
    match op {
        BodyOp::EnterMain { is_async } => {
            if rt.body_stack.len() >= 2 || !rt.sink_stack.is_empty() {
                return;
            }
            let prev = std::mem::replace(&mut rt.current, BodyFrame::for_main_entry(is_async));
            rt.body_stack.push(prev);

            let prev_m = std::mem::replace(
                &mut model.current,
                LegacyBodySnapshot {
                    in_main_frame: true,
                    await_ctx: is_async,
                    ..LegacyBodySnapshot::root_host()
                },
            );
            model.body_stack.push(prev_m);
        }
        BodyOp::EnterFn {
            is_kernel,
            air_lane,
            is_async,
            is_generator,
            ret,
            err,
        } => {
            if rt.body_stack.len() >= 2 || !rt.sink_stack.is_empty() {
                return;
            }
            let frame = BodyFrame::for_function(
                is_kernel,
                air_lane,
                CallableSuspension::from_flags(is_async, is_generator),
                ret,
                err,
            );
            let prev = std::mem::replace(&mut rt.current, frame);
            rt.body_stack.push(prev);

            let prev_m = std::mem::replace(
                &mut model.current,
                LegacyBodySnapshot {
                    in_main_frame: false,
                    device: is_kernel,
                    air: air_lane,
                    nucleum_entry: is_kernel,
                    generator: is_generator,
                    await_ctx: is_async,
                    await_return_ctx: is_async && !is_generator,
                    current_return: ret,
                    inferred_return: None,
                    allow_inferred_return: false,
                    error_kind: err.map(|e| (0, e)),
                    trap_error_flow: false,
                },
            );
            model.body_stack.push(prev_m);
        }
        BodyOp::EnterNested { ret_mode, has_err } => {
            if rt.body_stack.len() >= 2 || !rt.sink_stack.is_empty() {
                return;
            }
            let ret_channel = match ret_mode {
                0 => ReturnChannel::Disallowed,
                1 => ReturnChannel::Expected(3),
                _ => ReturnChannel::Infer(None),
            };
            let err_sink = has_err.then_some(ErrorSink::Function(4));
            let frame = rt.current.nested(ret_channel, err_sink);
            let prev = std::mem::replace(&mut rt.current, frame);
            rt.body_stack.push(prev);

            let prev_m = model.current.clone();
            model.current = LegacyBodySnapshot {
                in_main_frame: false,
                device: prev_m.device,
                air: prev_m.air,
                nucleum_entry: prev_m.nucleum_entry,
                generator: false,
                await_ctx: false,
                await_return_ctx: false,
                current_return: (ret_mode == 1).then_some(3),
                inferred_return: None,
                allow_inferred_return: ret_mode == 2,
                error_kind: has_err.then_some((0, 4)),
                trap_error_flow: false,
            };
            model.body_stack.push(prev_m);
        }
        BodyOp::ExitBody => {
            if !rt.sink_stack.is_empty() {
                return;
            }
            if let Some(prev) = rt.body_stack.pop() {
                let rt_inf = rt.current.return_channel.take_inferred();
                rt.current = prev;
                let m_inf = model.current.inferred_return.take();
                model.current = model.body_stack.pop().expect("balanced body stack");
                assert_eq!(rt_inf, m_inf);
            }
        }
        BodyOp::RecordReturn(ty) => {
            if !rt.current.return_channel.allows_return() {
                return;
            }
            if rt.current.return_channel.expected().is_none() {
                let rt_join = rt.current.return_channel.record_inferred(ty);
                let m_join = match model.current.inferred_return {
                    None => {
                        model.current.inferred_return = Some(ty);
                        None
                    }
                    Some(existing) => Some(existing),
                };
                assert_eq!(rt_join, m_join);
            }
        }
        BodyOp::EnterLocalSink(err) => {
            if rt.sink_stack.len() >= 2 {
                return;
            }
            let prev = std::mem::replace(&mut rt.current.error_sink, Some(ErrorSink::Local(err)));
            rt.sink_stack.push((prev, false));

            let prev_err = std::mem::replace(&mut model.current.error_kind, Some((1, err)));
            model
                .sink_stack
                .push((prev_err, model.current.trap_error_flow, false));
        }
        BodyOp::EnterTrap(hole) => {
            if rt.sink_stack.len() >= 2 {
                return;
            }
            let prev = rt.current.enter_trap(hole);
            rt.sink_stack.push((prev, true));

            let prev_err = std::mem::replace(&mut model.current.error_kind, Some((2, hole)));
            let prev_flow = std::mem::replace(&mut model.current.trap_error_flow, false);
            model.sink_stack.push((prev_err, prev_flow, true));
        }
        BodyOp::MarkTrapFlow(hole) => {
            let rt_marked = rt.current.mark_trap_flow(hole);
            let m_matches = model.current.error_kind == Some((2, hole));
            if m_matches {
                model.current.trap_error_flow = true;
            }
            assert_eq!(rt_marked, m_matches);
        }
        BodyOp::ExitSink => {
            if let Some((prev, is_trap)) = rt.sink_stack.pop() {
                let (m_prev_err, m_prev_flow, m_is_trap) =
                    model.sink_stack.pop().expect("balanced sink stack");
                assert_eq!(is_trap, m_is_trap);
                if is_trap {
                    let rt_flowed = rt.current.exit_trap(prev);
                    model.current.error_kind = m_prev_err;
                    let m_flowed =
                        std::mem::replace(&mut model.current.trap_error_flow, m_prev_flow);
                    assert_eq!(rt_flowed, m_flowed);
                } else {
                    rt.current.error_sink = prev;
                    model.current.error_kind = m_prev_err;
                }
            }
        }
        BodyOp::BeginCallDefault => {
            if rt.default_stack.len() >= 2 {
                return;
            }
            rt.default_stack.push(rt.tracker.begin_call_default());
            model.default_stack.push((model.checked, model.proven));
        }
        BodyOp::RecordFailable { proven } => {
            if model.checked >= 3 {
                return;
            }
            rt.tracker.record_failable_call();
            model.checked += 1;
            if proven {
                rt.tracker.record_proven_call();
                model.proven += 1;
            }
        }
        BodyOp::FinishCallDefault(span) => {
            if let Some(cp) = rt.default_stack.pop() {
                let (c0, p0) = model.default_stack.pop().expect("balanced default stack");
                let rt_dead = rt.tracker.finish_call_default(cp, span);
                let f_delta = model.checked - c0;
                let p_delta = model.proven - p0;
                model.proven -= p_delta;
                let m_dead = f_delta > 0 && f_delta == p_delta;
                if m_dead {
                    model.dead_defaults.push(span);
                }
                assert_eq!(rt_dead, m_dead);
            }
        }
    }
}

fn rebuild_body_runtime(model: &BodyModel) -> BodyRuntime {
    fn from_legacy(s: &LegacyBodySnapshot) -> BodyFrame<u8, u8> {
        let suspension = CallableSuspension::from_flags(s.await_ctx, s.generator);
        let posture = if s.in_main_frame {
            BodyPosture::for_main_entry(s.await_ctx)
        } else if s.device {
            BodyPosture::Device {
                nucleum_entry: s.nucleum_entry,
                air_lane: s.air,
                suspension,
            }
        } else {
            BodyPosture::Host {
                air_lane: s.air,
                suspension,
            }
        };
        let return_channel = if let Some(ty) = s.current_return {
            ReturnChannel::Expected(ty)
        } else if s.allow_inferred_return {
            ReturnChannel::Infer(s.inferred_return)
        } else {
            ReturnChannel::Disallowed
        };
        let error_sink = s.error_kind.map(|(kind, val)| match kind {
            0 => ErrorSink::Function(val),
            1 => ErrorSink::Local(val),
            _ => ErrorSink::Trap {
                hole: val,
                error_flowed: s.trap_error_flow,
            },
        });
        BodyFrame {
            posture,
            return_channel,
            error_sink,
        }
    }

    let current = from_legacy(&model.current);
    let body_stack = model.body_stack.iter().map(from_legacy).collect();
    let sink_stack = model
        .sink_stack
        .iter()
        .map(|&(err_kind, prev_flow, is_trap)| {
            let sink = err_kind.map(|(kind, val)| match kind {
                0 => ErrorSink::Function(val),
                1 => ErrorSink::Local(val),
                _ => ErrorSink::Trap {
                    hole: val,
                    error_flowed: prev_flow,
                },
            });
            (sink, is_trap)
        })
        .collect();
    let mut tracker = FailableCallTracker::default();
    let mut default_stack = Vec::new();
    for &(c, p) in &model.default_stack {
        tracker.checked = c;
        tracker.proven = p;
        default_stack.push(tracker.begin_call_default());
    }
    tracker.checked = model.checked;
    tracker.proven = model.proven;
    tracker.dead_defaults.clone_from(&model.dead_defaults);

    BodyRuntime {
        current,
        body_stack,
        sink_stack,
        tracker,
        default_stack,
    }
}

#[test]
fn body_frame_and_trap_isolation_bfs_model_check() {
    let initial = BodyModel {
        current: LegacyBodySnapshot::root_host(),
        body_stack: Vec::new(),
        sink_stack: Vec::new(),
        checked: 0,
        proven: 0,
        default_stack: Vec::new(),
        dead_defaults: Vec::new(),
    };

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.clone());
    queue.push_back(initial);

    while let Some(model) = queue.pop_front() {
        let base_rt = rebuild_body_runtime(&model);
        assert_body_lockstep(&base_rt, &model);

        for op in BODY_OPS {
            let mut next_rt = rebuild_body_runtime(&model);
            let mut next_model = model.clone();
            apply_body_op(&mut next_rt, &mut next_model, op);
            assert_body_lockstep(&next_rt, &next_model);
            if visited.insert(next_model.clone()) {
                queue.push_back(next_model);
            }
        }
    }

    assert!(
        visited.len() > 500,
        "BFS should explore rich coupled body/trap state space, got {}",
        visited.len()
    );
}

#[test]
fn failable_call_tracker_nested_defaults_bfs_model_check() {
    let ops = [
        BodyOp::BeginCallDefault,
        BodyOp::RecordFailable { proven: false },
        BodyOp::RecordFailable { proven: true },
        BodyOp::FinishCallDefault(1),
    ];

    let initial = BodyModel {
        current: LegacyBodySnapshot::root_host(),
        body_stack: Vec::new(),
        sink_stack: Vec::new(),
        checked: 0,
        proven: 0,
        default_stack: Vec::new(),
        dead_defaults: Vec::new(),
    };

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.clone());
    queue.push_back(initial);

    while let Some(model) = queue.pop_front() {
        for op in ops {
            let mut next_rt = rebuild_body_runtime(&model);
            let mut next_model = model.clone();
            apply_body_op(&mut next_rt, &mut next_model, op);
            assert_body_lockstep(&next_rt, &next_model);
            // Proven counter must never exceed checked counter.
            assert!(next_rt.tracker.proven <= next_rt.tracker.checked);
            if visited.insert(next_model.clone()) {
                queue.push_back(next_model);
            }
        }
    }

    assert!(
        visited.len() > 50,
        "BFS should explore nested call-default combinations, got {}",
        visited.len()
    );

    // Concrete scenario: outer default has 1 unproven call + 1 nested proven default.
    // Inner default is dead, outer default is NOT dead.
    let mut tracker = FailableCallTracker::default();
    let outer = tracker.begin_call_default();
    tracker.record_failable_call(); // unproven
    let inner = tracker.begin_call_default();
    tracker.record_failable_call();
    tracker.record_proven_call();
    assert!(tracker.finish_call_default(inner, 10u8));
    assert!(!tracker.finish_call_default(outer, 20u8));
    assert_eq!(tracker.dead_defaults, vec![10u8]);
}

// ── Proof 2: ScopeStack + AssertRefinementStack shadow-coherence BFS ───────

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ScopeAssertModel {
    scopes: Vec<BTreeMap<u8, u8>>,
    assert_frames: Vec<Vec<(u8, Option<u8>)>>,
    eq_frames: Vec<Vec<(u8, u8)>>,
    count_frames: Vec<Vec<(u8, u8)>>,
}

#[derive(Debug, Clone, Copy)]
enum ScopeOp {
    PushScope,
    PopScope,
    Insert(u8, u8),
    PushAssert,
    PopAssert,
    OverrideAssert(u8, u8),
    RecordEq(u8, u8),
    RecordCount(u8, u8),
    Invalidate(u8, u8),
    SnapshotRoundTrip,
}

const SCOPE_OPS: [ScopeOp; 14] = [
    ScopeOp::PushScope,
    ScopeOp::PopScope,
    ScopeOp::Insert(0, 1),
    ScopeOp::Insert(1, 1),
    ScopeOp::PushAssert,
    ScopeOp::PopAssert,
    ScopeOp::OverrideAssert(0, 2),
    ScopeOp::OverrideAssert(1, 2),
    ScopeOp::RecordEq(0, 1),
    ScopeOp::RecordCount(0, 1),
    ScopeOp::RecordCount(1, 0),
    ScopeOp::Invalidate(0, 1),
    ScopeOp::Invalidate(1, 1),
    ScopeOp::SnapshotRoundTrip,
];

fn assert_scope_invariants(
    scopes: &ScopeStack<u8, u8>,
    asserts: &AssertRefinementStack<u8, u8, u8, (u8, u8), (u8, u8)>,
    model: &ScopeAssertModel,
) {
    assert_eq!(scopes.depth(), model.scopes.len());
    assert_eq!(asserts.depth(), model.assert_frames.len());
    assert_eq!(asserts.is_empty(), model.assert_frames.is_empty());

    // Shadow coherence: for every binding ID in {0, 1}, O(1) shadow MUST equal
    // the innermost lexical scope entry.
    for def_id in 0u8..2 {
        let expected = model
            .scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(&def_id).copied());
        assert_eq!(scopes.lookup(&def_id), expected);

        let expected_inner = model
            .scopes
            .last()
            .and_then(|scope| scope.get(&def_id).copied());
        assert_eq!(scopes.lookup_in_innermost(&def_id), expected_inner);

        let expected_saved = model
            .assert_frames
            .iter()
            .rev()
            .flat_map(|f| f.iter().rev())
            .find_map(|(d, saved)| (*d == def_id).then_some(*saved).flatten());
        assert_eq!(asserts.saved_binding(def_id), expected_saved);
    }

    // Raw scopes slice agrees exactly with the model.
    assert_eq!(scopes.raw_scopes().len(), model.scopes.len());
    for (raw, expected_map) in scopes.raw_scopes().iter().zip(&model.scopes) {
        let sorted: BTreeMap<u8, u8> = raw.iter().map(|(&k, &v)| (k, v)).collect();
        assert_eq!(&sorted, expected_map);
    }
}

fn rebuild_scope_state(
    model: &ScopeAssertModel,
) -> (
    ScopeStack<u8, u8>,
    AssertRefinementStack<u8, u8, u8, (u8, u8), (u8, u8)>,
) {
    let mut scopes = ScopeStack::default();
    for frame in &model.scopes {
        scopes.push_scope();
        for (&k, &v) in frame {
            scopes.insert(k, v);
        }
    }
    let mut asserts = AssertRefinementStack::default();
    for ((b_frame, eq_frame), count_frame) in model
        .assert_frames
        .iter()
        .zip(&model.eq_frames)
        .zip(&model.count_frames)
    {
        asserts.push_frame();
        for &(d, saved) in b_frame {
            asserts.record_binding_undo(d, saved);
        }
        for &pair in eq_frame {
            asserts.record_equal_length_undo(pair);
        }
        for &pair in count_frame {
            asserts.record_equal_counts_undo(pair);
        }
    }
    (scopes, asserts)
}

#[test]
fn scope_stack_and_assert_refinement_bfs_model_check() {
    let initial = ScopeAssertModel {
        scopes: Vec::new(),
        assert_frames: Vec::new(),
        eq_frames: Vec::new(),
        count_frames: Vec::new(),
    };

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.clone());
    queue.push_back(initial);

    while let Some(model) = queue.pop_front() {
        let (base_scopes, base_asserts) = rebuild_scope_state(&model);
        assert_scope_invariants(&base_scopes, &base_asserts, &model);

        for op in SCOPE_OPS {
            let (mut scopes, mut asserts) = rebuild_scope_state(&model);
            let mut next = model.clone();

            match op {
                ScopeOp::PushScope => {
                    if next.scopes.len() >= 2 {
                        continue;
                    }
                    scopes.push_scope();
                    next.scopes.push(BTreeMap::new());
                }
                ScopeOp::PopScope => {
                    // Only pop scope when no assertion frame depends on it, or test empty pop.
                    if !next.assert_frames.is_empty() {
                        continue;
                    }
                    scopes.pop_scope();
                    next.scopes.pop();
                }
                ScopeOp::Insert(d, v) => {
                    scopes.insert(d, v);
                    if let Some(top) = next.scopes.last_mut() {
                        top.insert(d, v);
                    }
                }
                ScopeOp::PushAssert => {
                    if next.assert_frames.len() >= 2 || next.scopes.is_empty() {
                        continue;
                    }
                    asserts.push_frame();
                    next.assert_frames.push(Vec::new());
                    next.eq_frames.push(Vec::new());
                    next.count_frames.push(Vec::new());
                }
                ScopeOp::PopAssert => {
                    if let Some(frame) = asserts.pop_frame() {
                        for (d, saved) in frame.bindings.into_iter().rev() {
                            if let Some(orig) = saved {
                                scopes.set_current(d, orig);
                            }
                        }
                        let m_frame = next.assert_frames.pop().expect("balanced assert frames");
                        let m_eq = next.eq_frames.pop().expect("balanced eq frames");
                        let m_count = next.count_frames.pop().expect("balanced count frames");
                        assert_eq!(frame.equal_lengths, m_eq);
                        assert_eq!(frame.equal_counts, m_count);
                        for (d, saved) in m_frame.into_iter().rev() {
                            if let Some(orig) = saved
                                && let Some(top) = next.scopes.last_mut()
                            {
                                top.insert(d, orig);
                            }
                        }
                    } else {
                        assert!(next.assert_frames.is_empty());
                    }
                }
                ScopeOp::OverrideAssert(d, v) => {
                    let total_undos: usize = next.assert_frames.iter().map(Vec::len).sum();
                    if next.assert_frames.is_empty() || total_undos >= 2 {
                        continue;
                    }
                    let saved = scopes.override_visible(d, |_| v);
                    asserts.record_binding_undo(d, saved);

                    let m_orig = next.scopes.iter().rev().find_map(|s| s.get(&d).copied());
                    assert_eq!(saved, m_orig);
                    if m_orig.is_some()
                        && let Some(top) = next.scopes.last_mut()
                    {
                        top.insert(d, v);
                    }
                    if let Some(top) = next.assert_frames.last_mut() {
                        top.push((d, m_orig));
                    }
                }
                ScopeOp::RecordEq(a, b) => {
                    if next.eq_frames.is_empty()
                        || next.eq_frames.last().is_some_and(|f| f.len() >= 1)
                    {
                        continue;
                    }
                    asserts.record_equal_length_undo((a, b));
                    if let Some(top) = next.eq_frames.last_mut() {
                        top.push((a, b));
                    }
                }
                ScopeOp::RecordCount(a, b) => {
                    // Count undos are immune to `Invalidate`: their factors are
                    // immutable size parameters, so the model never rewrites them.
                    if next.count_frames.is_empty()
                        || next.count_frames.last().is_some_and(|f| f.len() >= 1)
                    {
                        continue;
                    }
                    asserts.record_equal_counts_undo((a, b));
                    if let Some(top) = next.count_frames.last_mut() {
                        top.push((a, b));
                    }
                }
                ScopeOp::Invalidate(d, base_v) => {
                    asserts.retain_equal_lengths(|pair| pair.0 != d && pair.1 != d);
                    for frame in &mut next.eq_frames {
                        frame.retain(|pair| pair.0 != d && pair.1 != d);
                    }
                    if scopes.lookup(&d).is_some() {
                        scopes.rewrite_owning_scopes(d, base_v);
                        asserts.invalidate_binding(d);
                        for scope in &mut next.scopes {
                            if scope.contains_key(&d) {
                                scope.insert(d, base_v);
                            }
                        }
                        for frame in &mut next.assert_frames {
                            frame.retain(|(saved_d, _)| *saved_d != d);
                        }
                    }
                }
                ScopeOp::SnapshotRoundTrip => {
                    let snap: FxHashMap<u8, u8> = scopes.shadow().clone();
                    // Mirrors `control.rs`: snapshot -> branch scope with inner refinement -> pop -> restore.
                    scopes.push_scope();
                    if let Some(orig) = scopes.lookup(&0) {
                        scopes.set_current(0, orig.wrapping_add(1));
                    }
                    scopes.pop_scope();
                    // Also mutate the nearest owning scope in place (as `restore_snapshot` restores).
                    if let Some(orig) = scopes.lookup(&0)
                        && scopes.lookup_in_innermost(&0).is_some()
                    {
                        scopes.set_current(0, orig.wrapping_add(1));
                    }
                    scopes.restore_snapshot(&snap);
                    // Restoring the snapshot leaves visible bindings and owning scopes identical.
                }
            }

            assert_scope_invariants(&scopes, &asserts, &next);
            if visited.insert(next.clone()) {
                queue.push_back(next);
            }
        }
    }

    assert!(
        visited.len() > 200,
        "BFS should explore rich scope/assert refinement states, got {}",
        visited.len()
    );
}

// ── Proof 3: IntervallumMode + ShapeSiteState + SizeParamContext BFS ───────

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct IntervallumModel {
    mode: IntervallumMode,
    saved: Vec<IntervallumMode>,
}

#[test]
fn intervallum_mode_nested_consumption_bfs_model_check() {
    let initial = IntervallumModel {
        mode: IntervallumMode::Stored,
        saved: Vec::new(),
    };

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.clone());
    queue.push_back(initial);

    while let Some(model) = queue.pop_front() {
        // Safety invariant: unbounded admission always implies direct-step admission.
        if model.mode.allows_unbounded() {
            assert!(model.mode.allows_direct_step());
        }

        for op in 0u8..4 {
            let mut mode = model.mode;
            let mut saved = model.saved.clone();
            match op {
                0 => {
                    if saved.len() >= 3 {
                        continue;
                    }
                    let prev = mode.enter_direct_step();
                    assert!(mode.allows_direct_step());
                    // Preserves active root unbounded admission when already set.
                    assert_eq!(mode.allows_unbounded(), prev.allows_unbounded());
                    saved.push(prev);
                }
                1 => {
                    if saved.len() >= 3 {
                        continue;
                    }
                    let prev = mode.enter_unbounded_loop_head();
                    assert!(mode.allows_direct_step());
                    assert!(mode.allows_unbounded());
                    saved.push(prev);
                }
                2 => {
                    let was_unbounded = mode.allows_unbounded();
                    let was_step = mode.allows_direct_step();
                    let consumed = mode.consume_root_unbounded();
                    assert_eq!(consumed, was_unbounded);
                    assert!(!mode.allows_unbounded());
                    // Direct-step admission is preserved when root unbounded is consumed.
                    assert_eq!(mode.allows_direct_step(), was_step);
                }
                _ => {
                    if let Some(prev) = saved.pop() {
                        mode.restore(prev);
                        assert_eq!(mode, prev);
                    }
                }
            }
            let next = IntervallumModel { mode, saved };
            if visited.insert(next.clone()) {
                queue.push_back(next);
            }
        }
    }

    assert!(
        visited.len() >= 15,
        "BFS should explore all reachable nested IntervallumMode states, got {}",
        visited.len()
    );
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ShapeModel {
    call: Option<u8>,
    return_expr: Option<u8>,
    argument: Option<u32>,
    fields: Vec<u8>,
    element: bool,
    saved_calls: Vec<Option<u8>>,
    saved_args: Vec<Option<u32>>,
    saved_rets: Vec<Option<u8>>,
    saved_boundaries: Vec<(Option<u32>, Option<u8>)>,
    saved_elements: Vec<bool>,
}

#[test]
fn shape_site_boundary_precedence_bfs_model_check() {
    let initial = ShapeModel {
        call: None,
        return_expr: None,
        argument: None,
        fields: Vec::new(),
        element: false,
        saved_calls: Vec::new(),
        saved_args: Vec::new(),
        saved_rets: Vec::new(),
        saved_boundaries: Vec::new(),
        saved_elements: Vec::new(),
    };

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.clone());
    queue.push_back(initial);

    while let Some(model) = queue.pop_front() {
        let base = ShapeSiteState {
            call: model.call,
            return_expr: model.return_expr,
            argument: model.argument,
            fields: model.fields.clone(),
            element: model.element,
        };
        // Safety invariant: argument boundary ALWAYS takes precedence over return boundary.
        let expected_boundary = match (model.argument, model.return_expr) {
            (Some(arg), _) => ShapeBoundaryKind::Argument(arg),
            (None, Some(expr)) => ShapeBoundaryKind::ReturnExpr(expr),
            (None, None) => ShapeBoundaryKind::None,
        };
        assert_eq!(base.active_boundary(), expected_boundary);

        for op in 0u8..12 {
            let mut site = base.clone();
            let mut next = model.clone();
            match op {
                0 => {
                    if next.saved_calls.len() >= 1 {
                        continue;
                    }
                    let prev = site.enter_call(1);
                    next.saved_calls.push(prev);
                }
                1 => {
                    let Some(prev) = next.saved_calls.pop() else {
                        continue;
                    };
                    site.restore_call(prev);
                }
                2 => {
                    if next.saved_args.len() >= 1 {
                        continue;
                    }
                    let prev = site.enter_argument(0);
                    next.saved_args.push(prev);
                }
                3 => {
                    let Some(prev) = next.saved_args.pop() else {
                        continue;
                    };
                    site.restore_argument(prev);
                }
                4 => {
                    if next.saved_rets.len() >= 1 {
                        continue;
                    }
                    let prev = site.enter_return_expr(Some(9));
                    next.saved_rets.push(prev);
                }
                5 => {
                    let Some(prev) = next.saved_rets.pop() else {
                        continue;
                    };
                    site.restore_return_expr(prev);
                }
                6 => {
                    if next.saved_boundaries.len() >= 1 {
                        continue;
                    }
                    let saved = site.clear_boundary();
                    assert_eq!(site.active_boundary(), ShapeBoundaryKind::None);
                    next.saved_boundaries.push(saved);
                }
                7 => {
                    let Some(saved) = next.saved_boundaries.pop() else {
                        continue;
                    };
                    site.restore_boundary(saved);
                }
                8 => {
                    if site.fields.len() >= 1 {
                        continue;
                    }
                    site.fields.push(7);
                }
                9 => {
                    if site.fields.pop().is_none() {
                        continue;
                    }
                }
                10 => {
                    if next.saved_elements.len() >= 2 {
                        continue;
                    }
                    let was_element = site.element;
                    let fields_empty = site.fields.is_empty();
                    let outer = site.enter_element();
                    assert_eq!(outer, !was_element && fields_empty);
                    next.saved_elements.push(outer);
                }
                _ => {
                    let Some(outer) = next.saved_elements.pop() else {
                        continue;
                    };
                    site.exit_element(outer);
                }
            }
            next.call = site.call;
            next.return_expr = site.return_expr;
            next.argument = site.argument;
            next.fields = site.fields;
            next.element = site.element;
            if visited.insert(next.clone()) {
                queue.push_back(next);
            }
        }
    }

    assert!(
        visited.len() > 200,
        "BFS should explore coupled ShapeSiteState transitions, got {}",
        visited.len()
    );
}

#[test]
fn size_param_context_maintains_bijection() {
    let mut ctx = SizeParamContext::default();
    let n = Symbol(1);
    let m = Symbol(2);

    ctx.insert(n, DefId(10));
    ctx.insert(m, DefId(20));
    assert!(ctx.contains_def(DefId(10)));
    assert!(ctx.contains_def(DefId(20)));
    assert_eq!(ctx.def_for_name(n), Some(DefId(10)));
    assert_eq!(ctx.name_for_def(DefId(10)), Some(n));
    assert_eq!(ctx.defs().len(), 2);

    // Rebinding the same symbol removes the stale DefId from `defs`.
    ctx.insert(n, DefId(30));
    assert!(!ctx.contains_def(DefId(10)));
    assert!(ctx.contains_def(DefId(30)));
    assert_eq!(ctx.def_for_name(n), Some(DefId(30)));
    assert_eq!(ctx.name_for_def(DefId(30)), Some(n));
    assert_eq!(ctx.defs().len(), 2);
}

#[test]
fn width_parameter_scopes_restore_outer_identities() {
    use super::state::FunctionScopeFrame;
    use radix_syntax::NumericParamKind;

    let mut outer = FunctionScopeFrame::default();
    let root = FxHashMap::from_iter([(DefId(1), (Symbol(1), Some(NumericParamKind::Signed)))]);
    let genus = FxHashMap::from_iter([(DefId(2), (Symbol(1), Some(NumericParamKind::Float)))]);
    let empty = outer.enter_width_params(root.clone());
    let saved = outer.enter_width_params(genus.clone());
    assert_eq!(saved, root);
    let mut function = FunctionScopeFrame::default();
    function.generics.width_params = FxHashMap::from_iter([(DefId(3), (Symbol(1), None))]);
    outer.swap_with(&mut function);
    assert_eq!(
        outer.generics.width_params.get(&DefId(3)),
        Some(&(Symbol(1), None))
    );
    outer.swap_with(&mut function);
    assert_eq!(outer.generics.width_params, genus);
    outer.enter_width_params(saved);
    assert_eq!(outer.generics.width_params, root);
    outer.enter_width_params(empty);
    assert!(outer.generics.width_params.is_empty());
}
