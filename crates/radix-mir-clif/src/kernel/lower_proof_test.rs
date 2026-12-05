//! Bounded BFS model check for the pure entry-state machine in `kernel/state.rs`.
//!
//! The handles are small integer IDs, so the walk needs no Cranelift builder, JIT, or I/O.

use std::collections::{BTreeSet, VecDeque};

use super::{EntryAbi, EntryBinding};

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
