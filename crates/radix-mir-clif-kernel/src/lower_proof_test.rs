//! Bounded BFS model check for the pure entry-state machine in `kernel/state.rs`.
//!
//! The handles are small integer IDs, so the walk needs no Cranelift builder, JIT, or I/O.

use std::collections::{BTreeSet, VecDeque};

use super::{BlockScope, Carrier, EntryAbi, EntryBinding, GroupedScope, SlotTable, TensorBindings};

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

const PARAM_A: u8 = 1;
const PARAM_B: u8 = 2;
const ALIAS_LOCAL: u8 = 5;
const BULK_TEMP: u8 = 7;
const PAYLOAD_A: u8 = 10;
const PAYLOAD_B: u8 = 11;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BindingOp {
    BindParameter(u8, u8),
    Rebind(u8, u8),
    DeclareBulk(u8, u8),
    BindOutput(u8),
}

const BINDING_OPS: [BindingOp; 11] = [
    BindingOp::BindParameter(PARAM_A, PAYLOAD_A),
    BindingOp::BindParameter(PARAM_A, PAYLOAD_B),
    BindingOp::BindParameter(PARAM_B, PAYLOAD_A),
    BindingOp::BindParameter(PARAM_B, PAYLOAD_B),
    BindingOp::Rebind(ALIAS_LOCAL, PARAM_A),
    BindingOp::Rebind(ALIAS_LOCAL, PARAM_B),
    BindingOp::Rebind(PARAM_B, PARAM_A),
    BindingOp::DeclareBulk(BULK_TEMP, PAYLOAD_A),
    BindingOp::DeclareBulk(BULK_TEMP, PAYLOAD_B),
    BindingOp::BindOutput(PAYLOAD_A),
    BindingOp::BindOutput(PAYLOAD_B),
];

/// Every tensor-binding state reachable by bind/rebind/sink/output keeps its
/// lookups exact: a parameter lookup never follows rebinds, a binding lookup
/// always does, a parameter is bound once, aliasing a parameter or rebinding
/// one local to two parameters is refused, and the same rebind is a no-op.
#[test]
fn tensor_bindings_bfs_preserves_binding_discipline() {
    let locals = [PARAM_A, PARAM_B, ALIAS_LOCAL];
    let mut seen = vec![TensorBindings::<u8, u8, u8>::new()];
    let mut queue = VecDeque::from([TensorBindings::<u8, u8, u8>::new()]);
    let mut refused = 0;

    while let Some(bindings) = queue.pop_front() {
        // Lookups agree at every reachable state: `binding_of` resolves the
        // rebind, `parameter` does not, and both name the bound payload.
        for &local in &locals {
            let resolved = bindings.resolve(local);
            assert_eq!(bindings.binding_of(local), bindings.parameter(resolved));
            assert_eq!(
                bindings.binding_of(local).is_some(),
                bindings.parameter(local).is_some()
                    || (resolved != local && bindings.parameter(resolved).is_some()),
                "only a bound parameter or a rebind to one names a binding"
            );
        }
        assert_eq!(bindings.bulk_target(BULK_TEMP).copied(), {
            let declared: Vec<_> = bindings.bulk_targets().copied().collect();
            (declared.len() == 1).then(|| declared[0])
        });

        for op in BINDING_OPS {
            let mut next = bindings.clone();
            match op {
                BindingOp::BindParameter(local, payload) => {
                    match next.bind_parameter(local, payload) {
                        Ok(()) => {
                            assert!(
                                bindings.parameter(local).is_none()
                                    && bindings.aliases_of(local).is_none(),
                                "only an unbound local without a rebind binds"
                            );
                            assert_eq!(next.parameter(local), Some(&payload));
                            if !seen.contains(&next) {
                                seen.push(next.clone());
                                queue.push_back(next);
                            }
                        }
                        Err(_) => {
                            assert!(
                                bindings.parameter(local).is_some()
                                    || bindings.aliases_of(local).is_some(),
                                "only a bound local or a rebind name refuses"
                            );
                            refused += 1;
                        }
                    }
                }
                BindingOp::Rebind(destination, resolved) => {
                    match next.rebind(destination, resolved) {
                        Ok(()) => {
                            assert!(
                                bindings.parameter(destination).is_none(),
                                "a parameter never takes a rebind"
                            );
                            assert_eq!(next.resolve(destination), resolved);
                            assert_eq!(next.binding_of(destination), next.parameter(resolved));
                            if !seen.contains(&next) {
                                seen.push(next.clone());
                                queue.push_back(next);
                            }
                        }
                        Err(_) => {
                            assert!(
                                bindings.parameter(destination).is_some()
                                    || bindings
                                        .aliases_of(destination)
                                        .is_some_and(|previous| previous != resolved),
                                "only a bound parameter or a different rebind refuses"
                            );
                            refused += 1;
                        }
                    }
                }
                BindingOp::DeclareBulk(temp, payload) => {
                    next.declare_bulk_target(temp, payload);
                    assert_eq!(next.bulk_target(temp), Some(&payload));
                    if !seen.contains(&next) {
                        seen.push(next.clone());
                        queue.push_back(next);
                    }
                }
                BindingOp::BindOutput(payload) => {
                    next.bind_output(payload);
                    assert_eq!(next.output(), Some(&payload));
                    if !seen.contains(&next) {
                        seen.push(next.clone());
                        queue.push_back(next);
                    }
                }
            }
        }
    }

    // Two parameter locals with two payloads, alias records over the
    // two rebindable locals and two targets, one bulk temp and one output
    // slot over two payloads; the bounds are correlated (a bound local
    // never takes a rebind), so the walk's count is the reachable total.
    assert_eq!(seen.len(), 486);
    assert!(refused > 0);
}

/// The exact refusals the lowerer relies on keep their reasons: a parameter
/// bound twice, an assignment to a parameter, and a rebind to another
/// binding each refuse by name.
#[test]
fn tensor_bindings_refusals_are_named() {
    let mut bindings = TensorBindings::<u8, u8, u8>::new();
    bindings.bind_parameter(PARAM_A, PAYLOAD_A).unwrap();
    assert_eq!(
        bindings.bind_parameter(PARAM_A, PAYLOAD_B),
        Err("tensor parameter is bound twice".to_owned())
    );
    assert_eq!(
        bindings.rebind(PARAM_A, PARAM_B),
        Err("kernel tensor assignment to a parameter".to_owned())
    );
    bindings.rebind(ALIAS_LOCAL, PARAM_A).unwrap();
    assert_eq!(
        bindings.rebind(ALIAS_LOCAL, PARAM_B),
        Err("kernel tensor rebind to another binding".to_owned())
    );
    bindings.rebind(ALIAS_LOCAL, PARAM_A).unwrap();
    assert_eq!(bindings.binding_of(ALIAS_LOCAL), Some(&PAYLOAD_A));
    assert_eq!(bindings.parameter(ALIAS_LOCAL), None);
    assert_eq!(
        bindings.bind_parameter(ALIAS_LOCAL, PAYLOAD_B),
        Err("tensor rebind local is bound as a parameter".to_owned())
    );
}

/// Explore scratch policies with two bindings and every bounded stripe assignment.
#[test]
fn scratch_policy_bfs_preserves_read_scope() {
    use super::ScratchPolicy;
    use handroll::FxHashMap;

    // The tuple is the independently maintained model of policy inputs.
    let mut seen = BTreeSet::from([(false, 0u8)]);
    let mut queue = VecDeque::from([(false, 0u8)]);
    while let Some((whole_call, mask)) = queue.pop_front() {
        let stripes: FxHashMap<_, _> = (0..2)
            .filter(|binding| mask & (1 << binding) != 0)
            .map(|binding| (binding, (4, binding as i64)))
            .collect();
        let policy = ScratchPolicy::new(whole_call, stripes);
        assert_eq!(policy.reads_own_writes(), whole_call);
        for binding in 0..3 {
            let expected = if !whole_call && binding < 2 && mask & (1 << binding) != 0 {
                Some((4, binding as i64))
            } else {
                None
            };
            assert_eq!(policy.stripe(binding), expected);
        }
        for next in [
            (!whole_call, mask),
            (whole_call, mask ^ 1),
            (whole_call, mask ^ 2),
        ] {
            if seen.insert(next) {
                queue.push_back(next);
            }
        }
    }
    assert_eq!(seen.len(), 8);
}
