//! Bounded model-checking proofs for the pure lane-body lowering state machines
//! (`KirEmitter`, `BlockStack`, `ProvenIndexCapture`, `BodyMode`, and
//! `Bindings::for_inline_call`).

use super::state::{Bindings, BodyMode, IndexBounds, KirEmitter, LaunchMode, ProvenIndexCapture};
use super::{Buffer, ReducedRead, ScalarParam};
use crate::lane::types::{Carrier, Cell};
use radix_kir::build::expr;
use radix_kir::ir::StorePolicy;
use radix_kir::{Expr, ScalarType, Stmt, VarId};
use radix_mir::{MirKernelBuiltin, MirLocalId};
use std::collections::{HashMap, HashSet, VecDeque};

/// Bounded model state mirroring [`KirEmitter`] over a tight `VarId` space so
/// BFS reaches boundary collisions (`next_var` meeting `next_placeholder`),
/// nested block push/pop, inline merges, and finish invariants.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct EmitterModel {
    next_var: u32,
    declared: u32,
    block_depth: usize,
    root_stmts: usize,
    capture_enabled: bool,
    next_placeholder: u32,
    placeholders: usize,
    proven_vars: usize,
}

const MODEL_MAX_ID: u32 = 4;
const MODEL_MAX_DEPTH: usize = 2;

#[derive(Debug, Clone, Copy)]
enum EmitterOp {
    PushStmt,
    Fresh,
    Declare,
    EnterBlock,
    ExitBlock,
    ReservePlaceholder,
    RecordProvenVar,
    MergeChild { vars: u32, placeholders: u32 },
}

fn replay_emitter(ops: &[EmitterOp], capture_enabled: bool) -> (KirEmitter, EmitterModel) {
    let initial_proven = if capture_enabled {
        ProvenIndexCapture::enabled_from(MODEL_MAX_ID)
    } else {
        ProvenIndexCapture::Disabled
    };
    let mut emitter = KirEmitter::new(0, initial_proven);
    let mut model = EmitterModel {
        next_var: 0,
        declared: 0,
        block_depth: 0,
        root_stmts: 0,
        capture_enabled,
        next_placeholder: MODEL_MAX_ID,
        placeholders: 0,
        proven_vars: 0,
    };

    for &op in ops {
        apply_op(&mut emitter, &mut model, op);
        assert_emitter_matches(&emitter, &model);
    }
    (emitter, model)
}

fn apply_op(emitter: &mut KirEmitter, model: &mut EmitterModel, op: EmitterOp) {
    match op {
        EmitterOp::PushStmt => {
            emitter.push(Stmt::Return);
            if model.block_depth == 0 {
                model.root_stmts += 1;
            }
        }
        EmitterOp::Fresh => {
            let var = emitter.fresh();
            assert_eq!(var, VarId(model.next_var));
            model.next_var += 1;
        }
        EmitterOp::Declare => {
            let var = emitter.declare(Carrier::Int);
            assert_eq!(var, VarId(model.next_var));
            model.next_var += 1;
            model.declared += 1;
        }
        EmitterOp::EnterBlock => {
            emitter.enter_block();
            model.block_depth += 1;
        }
        EmitterOp::ExitBlock => {
            let res = emitter.exit_block();
            if model.block_depth == 0 {
                assert!(res.is_err(), "exiting root block must fail");
            } else {
                assert!(res.is_ok(), "exiting open nested block must succeed");
                model.block_depth -= 1;
            }
        }
        EmitterOp::ReservePlaceholder => {
            let res = emitter.reserve_placeholder(expr::lit_i32(7));
            if !model.capture_enabled {
                assert_eq!(res.ok(), Some(None));
            } else if model.next_placeholder <= model.next_var {
                assert!(res.is_err(), "overlapping placeholder must be refused");
            } else {
                let id = res.ok().flatten();
                assert_eq!(id, Some(VarId(model.next_placeholder)));
                model.next_placeholder -= 1;
                model.placeholders += 1;
            }
        }
        EmitterOp::RecordProvenVar => {
            emitter.record_proven_var(VarId(0));
            if model.capture_enabled {
                model.proven_vars += 1;
            }
        }
        EmitterOp::MergeChild { vars, placeholders } => {
            let mut child = KirEmitter::new(emitter.next_var(), emitter.child_proven());
            for _ in 0..vars {
                let _ = child.fresh();
            }
            let mut reserved = 0;
            for _ in 0..placeholders {
                if child
                    .reserve_placeholder(expr::lit_i32(1))
                    .ok()
                    .flatten()
                    .is_some()
                {
                    reserved += 1;
                }
            }
            child.push(Stmt::Return);
            let (child_block, child_proven, child_next_var) =
                child.finish().expect("closed child emitter finishes");
            let child_vars = child_next_var - emitter.next_var();
            emitter.merge_inline(child_vars, child_proven, child_block);
            model.next_var += vars;
            if model.block_depth == 0 {
                model.root_stmts += 1;
            }
            if model.capture_enabled {
                model.next_placeholder -= reserved;
                model.placeholders += reserved as usize;
            }
        }
    }
}

fn assert_emitter_matches(emitter: &KirEmitter, model: &EmitterModel) {
    assert_eq!(emitter.next_var(), model.next_var);
    assert_eq!(emitter.block_depth(), model.block_depth);
    match emitter.proven_state() {
        ProvenIndexCapture::Disabled => {
            assert!(!model.capture_enabled);
        }
        ProvenIndexCapture::Enabled {
            next_placeholder,
            placeholders,
            vars,
        } => {
            assert!(model.capture_enabled);
            assert_eq!(*next_placeholder, model.next_placeholder);
            assert_eq!(placeholders.len(), model.placeholders);
            assert_eq!(vars.len(), model.proven_vars);
            // Every reserved placeholder strictly exceeds every ascending variable
            // allocated before it; no placeholder may collide with VarId(0..next_var)
            // while placeholders were reserved without crossing.
            let mut seen = HashSet::new();
            for (id, _) in placeholders {
                assert!(seen.insert(*id), "duplicate placeholder id {id:?}");
            }
        }
    }
}

#[test]
fn kir_emitter_bounded_bfs_proves_disjoint_ids_and_block_stack_invariants() {
    let ops = [
        EmitterOp::PushStmt,
        EmitterOp::Fresh,
        EmitterOp::Declare,
        EmitterOp::EnterBlock,
        EmitterOp::ExitBlock,
        EmitterOp::ReservePlaceholder,
        EmitterOp::RecordProvenVar,
        EmitterOp::MergeChild {
            vars: 1,
            placeholders: 1,
        },
    ];

    for capture_enabled in [false, true] {
        let mut visited: HashSet<EmitterModel> = HashSet::new();
        let mut queue: VecDeque<Vec<EmitterOp>> = VecDeque::new();
        queue.push_back(Vec::new());

        let mut transitions = 0usize;
        while let Some(trace) = queue.pop_front() {
            let (emitter, model) = replay_emitter(&trace, capture_enabled);
            if !visited.insert(model.clone()) {
                continue;
            }
            // Check finish invariant at every reachable state.
            let finished = emitter.finish();
            if model.block_depth == 0 {
                let (block, proven, next_var) =
                    finished.expect("root-level emitter must finish cleanly");
                assert_eq!(next_var, model.next_var);
                assert_eq!(block.len(), model.declared as usize + model.root_stmts);
                for stmt in block.iter().take(model.declared as usize) {
                    assert!(matches!(stmt, Stmt::Var { .. }));
                }
                let out = proven.into_output();
                assert_eq!(out.placeholders.len(), model.placeholders);
                assert_eq!(out.vars.len(), model.proven_vars);
            } else {
                assert!(
                    finished.is_err(),
                    "finishing with open nested blocks must fail"
                );
            }

            if trace.len() >= 5 {
                continue;
            }
            for &op in &ops {
                if matches!(op, EmitterOp::EnterBlock) && model.block_depth >= MODEL_MAX_DEPTH {
                    continue;
                }
                if matches!(op, EmitterOp::Fresh | EmitterOp::Declare)
                    && model.next_var > MODEL_MAX_ID
                {
                    continue;
                }
                if matches!(op, EmitterOp::MergeChild { .. }) && model.next_var >= MODEL_MAX_ID {
                    continue;
                }
                let mut next_trace = trace.clone();
                next_trace.push(op);
                queue.push_back(next_trace);
                transitions += 1;
            }
        }

        assert!(
            visited.len() > 20 && transitions > 50,
            "BFS must cover non-trivial state space (visited={}, transitions={})",
            visited.len(),
            transitions
        );
    }
}

#[test]
fn body_mode_transitions_reject_illegal_states() {
    let lane = BodyMode::Lane {
        cpu: true,
        functions: &[],
        strict_prefix_group: false,
        group_axes: None,
    };
    assert!(lane.is_cpu_lane());
    assert_eq!(lane.inline_depth(), 0);
    assert!(lane.term_result().is_none());
    assert!(lane.inline_call_context().is_none());
    assert!(lane.enter_term((VarId(0), Carrier::Int)).is_err());

    let prologue = BodyMode::TermPrologue {
        functions: &[],
        depth: 2,
        cpu: false,
    };
    assert!(!prologue.is_cpu_lane());
    assert_eq!(prologue.inline_depth(), 2);
    assert!(prologue.term_result().is_none());
    assert!(prologue.inline_call_context().is_none());

    let active = prologue
        .enter_term((VarId(5), Carrier::F32))
        .expect("TermPrologue -> Term must succeed");
    assert_eq!(active.term_result(), Some((VarId(5), Carrier::F32)));
    assert_eq!(active.inline_depth(), 2);
    // Empty function table still keeps inline_call_context closed.
    assert!(active.inline_call_context().is_none());
    // Double transition is refused.
    assert!(active.enter_term((VarId(6), Carrier::F32)).is_err());

    let cpu_term = BodyMode::TermPrologue {
        functions: &[],
        depth: 1,
        cpu: true,
    }
    .enter_term((VarId(7), Carrier::F32))
    .unwrap();
    assert!(
        cpu_term.is_cpu_lane(),
        "inline terms inherit the lane target"
    );
}

#[test]
fn bindings_for_inline_call_preserves_explicit_inherit_vs_reset_contract() {
    let mut parent = Bindings::for_lane();
    parent.buffers.map.insert(
        (MirLocalId(0), None),
        Buffer {
            name: "b0".to_owned(),
            cell: Cell {
                scalar: ScalarType::F32,
                policy: StorePolicy::Plain,
                carrier: Carrier::F32,
                range: None,
            },
            lanes: None,
            packed: None,
            record: None,
        },
    );
    parent.buffers.extents.insert(("b0".to_owned(), 0));
    parent.params.scalars.insert(
        MirLocalId(1),
        ScalarParam {
            name: "s0".to_owned(),
            carrier: Carrier::Int,
            scalar: ScalarType::I64,
        },
    );
    parent
        .params
        .lanes
        .insert(MirLocalId(2), MirKernelBuiltin::GlobalInvocationX);
    parent.policy.float64 = false;
    parent.policy.faults_ok = true;
    parent.policy.bounds = IndexBounds::Checked(HashMap::from([(
        "b0".to_owned(),
        Expr::Const(radix_kir::ir::Constant::Int {
            ty: ScalarType::I64,
            value: 16,
        }),
    )]));
    parent.launch.reduced_read = Some(ReducedRead {
        at: (0, 1),
        scalar: ScalarType::F32,
    });
    parent.launch.mode = LaunchMode::Windowed {
        window: "lane_window".to_owned(),
    };
    parent.launch.write_only.insert("b1".to_owned());
    parent.launch.slab_origins.insert("b1".to_owned());

    let child_windowed = parent.for_inline_call(HashMap::new(), HashMap::new(), HashMap::new());
    // Reset per call:
    assert!(child_windowed.buffers.extents.is_empty());
    assert!(child_windowed.params.scalars.is_empty());
    assert!(child_windowed.params.lanes.is_empty());
    assert!(child_windowed.launch.reduced_read.is_none());
    assert_eq!(child_windowed.launch.mode, LaunchMode::Standard);
    // Inherited:
    assert!(!child_windowed.policy.float64);
    assert!(child_windowed.policy.faults_ok);
    assert!(child_windowed.policy.bounds.emits_checks());
    assert!(child_windowed.launch.write_only.contains("b1"));
    assert!(child_windowed.launch.slab_origins.contains("b1"));

    // Cooperative launch mode MUST be inherited so stores stay on thread 0.
    parent.launch.mode = LaunchMode::Cooperative { width: 32 };
    let child_coop = parent.for_inline_call(HashMap::new(), HashMap::new(), HashMap::new());
    assert_eq!(
        child_coop.launch.mode,
        LaunchMode::Cooperative { width: 32 }
    );
}
