//! Bounded BFS model check for the pure entry-state machine in `kernel/state.rs`.
//!
//! The handles are small integer IDs, so the walk needs no Cranelift builder, JIT, or I/O.

use std::collections::{BTreeSet, VecDeque};

use super::{BlockScope, Carrier, EntryAbi, EntryBinding, GroupedScope, SlotTable};

const LANE_END: u8 = 1;
const ARGS: u8 = 2;
const STATUS: u8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Op {
    BindChunk,
    BindInternalWithArgs,
    BindInternalWithoutArgs,
}

const OPS: [Op; 3] = [
    Op::BindChunk,
    Op::BindInternalWithArgs,
    Op::BindInternalWithoutArgs,
];

fn apply(state: EntryBinding<u8>, op: Op) -> Result<EntryBinding<u8>, String> {
    match op {
        Op::BindChunk => state.bind_chunk(LANE_END, ARGS, STATUS),
        Op::BindInternalWithArgs => state.bind_internal(Some(ARGS), STATUS),
        Op::BindInternalWithoutArgs => state.bind_internal(None, STATUS),
    }
}

/// Every transition is legal from `Unbound`, rejected once bound, and yields a state whose
/// accessors agree with its variant.
#[test]
fn entry_binding_bfs_preserves_shape_invariants() {
    let mut seen = BTreeSet::from([EntryBinding::Unbound]);
    let mut queue = VecDeque::from([EntryBinding::Unbound]);
    let mut bound_kinds = BTreeSet::new();
    let mut rejected = 0;

    while let Some(state) = queue.pop_front() {
        match state {
            EntryBinding::Unbound => {
                assert_eq!(state.abi(), None);
            }
            EntryBinding::Bound(abi) => match abi {
                EntryAbi::Chunk {
                    lane_end,
                    args,
                    status,
                } => {
                    assert_eq!(lane_end, LANE_END);
                    assert_eq!(abi.args(), Some(args));
                    assert_eq!(abi.status(), status);
                    bound_kinds.insert("chunk");
                }
                EntryAbi::Internal { args, status } => {
                    assert_eq!(abi.args(), args);
                    assert_eq!(abi.status(), status);
                    if args.is_none() {
                        bound_kinds.insert("internal-without-args");
                    } else {
                        assert_eq!(args, Some(ARGS));
                        bound_kinds.insert("internal-with-args");
                    }
                }
            },
        }

        for op in OPS {
            match apply(state, op) {
                Ok(next) => {
                    assert_eq!(state, EntryBinding::Unbound, "only an unbound entry binds");
                    if seen.insert(next) {
                        queue.push_back(next);
                    }
                }
                Err(_) => {
                    assert_ne!(state, EntryBinding::Unbound, "an unbound entry must bind");
                    rejected += 1;
                }
            }
        }
    }

    assert_eq!(
        bound_kinds,
        BTreeSet::from(["chunk", "internal-with-args", "internal-without-args"])
    );
    assert_eq!(
        rejected, 9,
        "each bound shape rejects all three further binds"
    );
}

#[test]
fn internal_parameter_shapes_do_not_alias_status() {
    let bind =
        |params: &[u8], takes_args| EntryBinding::Unbound.bind_internal_params(params, takes_args);
    for params in [&[STATUS][..], &[42, STATUS][..]] {
        let abi = bind(params, false).unwrap().abi().unwrap();
        assert_eq!(abi.args(), None);
        assert_eq!(abi.status(), STATUS);
    }
    for params in [&[ARGS, STATUS][..], &[42, ARGS, STATUS][..]] {
        let abi = bind(params, true).unwrap().abi().unwrap();
        assert_eq!(abi.args(), Some(ARGS));
        assert_eq!(abi.status(), STATUS);
    }
    assert!(bind(&[], false).is_err());
    assert!(bind(&[STATUS], true).is_err());
}

const BODY_ENTRY: u8 = 10;
const LOOP_HEAD: u8 = 11;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockOp {
    Declare(u8, u8),
    Read(u8),
}

/// Every block scope reachable from the empty scope keeps each MIR id mapped to
/// exactly the handle it was declared with: a second declaration is refused, a
/// declared read returns the declared handle, and an undeclared read is refused.
#[test]
fn block_scope_bfs_preserves_declaration_invariants() {
    let mut seen = vec![BlockScope::<u8, u8>::new()];
    let mut queue = VecDeque::from([BlockScope::<u8, u8>::new()]);
    let mut refused = 0;
    let mut reads = 0;
    let ids = [BODY_ENTRY, LOOP_HEAD];

    while let Some(scope) = queue.pop_front() {
        for &id in &ids {
            let expected = scope.blocks.iter().find(|(key, _)| *key == id);
            match expected {
                Some((_, handle)) => assert_eq!(scope.declared(id), Ok(*handle)),
                None => assert_eq!(
                    scope.declared(id),
                    Err("MIR block target is not declared".to_owned())
                ),
            }
            reads += 1;
        }

        let mut ops = Vec::new();
        for &id in &ids {
            ops.push(BlockOp::Read(id));
            for &handle in &[BODY_ENTRY, LOOP_HEAD] {
                ops.push(BlockOp::Declare(id, handle));
            }
        }
        for op in ops {
            let mut next = scope.clone();
            match op {
                BlockOp::Declare(id, handle) => match next.declare(id, handle) {
                    Ok(()) => {
                        assert_eq!(
                            scope.declared(id).ok(),
                            None,
                            "only an undeclared id declares"
                        );
                        assert_eq!(next.declared(id).ok(), Some(handle));
                        if !seen.contains(&next) {
                            seen.push(next.clone());
                            queue.push_back(next);
                        }
                    }
                    Err(_) => {
                        assert!(
                            scope.declared(id).ok().is_some(),
                            "only a declared id refuses"
                        );
                        refused += 1;
                    }
                },
                BlockOp::Read(_) => {}
            }
        }
    }

    // Two ids, two handles: the walk covers the empty scope, every ordered
    // single declaration, and every ordered pair (13 states), and every
    // declared id refuses both handles (40 refusals).
    assert_eq!(seen.len(), 13);
    assert_eq!(refused, 40);
    assert!(reads > 0);
}

const SLOT_VAR: u8 = 20;

/// Every slot table reachable by declarations keeps the first binding: an
/// idempotent re-declaration is a no-op, and a lookup returns exactly the
/// first (variable, carrier) pair.
#[test]
fn slot_table_bfs_keeps_first_binding() {
    let mut seen = vec![SlotTable::<u8, u8>::new()];
    let mut queue = VecDeque::from([SlotTable::<u8, u8>::new()]);

    while let Some(table) = queue.pop_front() {
        assert_eq!(table.is_empty(), table.binding(SLOT_VAR).is_none());
        for carrier in [Carrier::Int, Carrier::Wide(3)] {
            let mut next = table.clone();
            next.ensure_declared(SLOT_VAR, SLOT_VAR, carrier);
            match table.binding(SLOT_VAR) {
                Some(first) => {
                    assert_eq!(next.binding(SLOT_VAR), Some(first), "first binding wins")
                }
                None => {
                    assert_eq!(
                        next.binding(SLOT_VAR),
                        Some((SLOT_VAR, carrier)),
                        "an undeclared slot takes the new carrier"
                    );
                }
            }
            if !seen.contains(&next) {
                seen.push(next.clone());
                queue.push_back(next);
            }
        }
    }

    assert_eq!(
        seen.len(),
        3,
        "empty, int-bound, and wide-bound — re-declaration adds no state"
    );
}

/// Every grouped scope reachable by enter/release obeys the bucket discipline:
/// entering a live scope is refused, releasing is total, and liveness only
/// turns on through enter.
#[test]
fn grouped_scope_bfs_preserves_bucket_discipline() {
    let mut live_enters = 0;
    let mut seen = BTreeSet::from([GroupedScope::Idle]);
    let mut queue = VecDeque::from([GroupedScope::Idle]);

    while let Some(scope) = queue.pop_front() {
        assert_eq!(scope.is_live(), scope == GroupedScope::Live);
        match scope.enter() {
            Ok(GroupedScope::Live) => {
                assert_eq!(scope, GroupedScope::Idle);
                live_enters += 1;
                if seen.insert(GroupedScope::Live) {
                    queue.push_back(GroupedScope::Live);
                }
            }
            Ok(GroupedScope::Idle) => unreachable!("enter never returns idle"),
            Err(_) => {
                assert_eq!(scope, GroupedScope::Live, "only a live scope refuses enter");
            }
        }
        let released = scope.release();
        assert_eq!(released, GroupedScope::Idle, "release is total");
        if seen.insert(released) {
            queue.push_back(released);
        }
    }

    assert_eq!(live_enters, 1, "exactly the idle scope enters");
    assert_eq!(
        seen,
        BTreeSet::from([GroupedScope::Idle, GroupedScope::Live])
    );
}
