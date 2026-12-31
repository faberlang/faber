//! Bounded BFS model checks for the pure borrow-checker state machines.
//!
//! Verifies invariants across all reachable transitions of [`BorrowLedger`],
//! [`LexicalScope`], [`BodyControl`], and [`BindingTable`] without HIR, type
//! tables, or I/O.

use super::state::{
    BindingFlags, BindingTable, BodyControl, BodyKind, BorrowKind, BorrowLedger, ExprPosition,
    LexicalScope, NonMutAlias, Rebind, WholeBorrow,
};
use handroll::FxHashSet;
use radix_hir::DefId;
use radix_lexer::Symbol;
use std::collections::{BTreeSet, VecDeque};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum WholeModel {
    None,
    Shared(u8),
    Mutable,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum ScopeEntryModel {
    WholeShared,
    WholeMut,
    FieldShared,
    FieldMut,
    RegionShared,
    RegionMut,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct LedgerModel {
    moved: bool,
    whole: WholeModel,
    field_shared: u8,
    field_mut: u8,
    region_shared: u8,
    region_mut: u8,
    scopes: Vec<Vec<ScopeEntryModel>>,
}

#[derive(Clone, Copy)]
enum LedgerOp {
    PushScope,
    PopScope,
    AcquireWholeShared,
    AcquireWholeMut,
    AcquireFieldShared,
    AcquireFieldMut,
    AcquireRegionShared,
    AcquireRegionMut,
    MarkMoved,
    Revive,
    RestoreMovedFalse,
    RestoreMovedTrue,
}

const LEDGER_OPS: [LedgerOp; 12] = [
    LedgerOp::PushScope,
    LedgerOp::PopScope,
    LedgerOp::AcquireWholeShared,
    LedgerOp::AcquireWholeMut,
    LedgerOp::AcquireFieldShared,
    LedgerOp::AcquireFieldMut,
    LedgerOp::AcquireRegionShared,
    LedgerOp::AcquireRegionMut,
    LedgerOp::MarkMoved,
    LedgerOp::Revive,
    LedgerOp::RestoreMovedFalse,
    LedgerOp::RestoreMovedTrue,
];

fn build_concrete_ledger(
    model: &LedgerModel,
    root: DefId,
    field: Symbol,
    borrower_shared: DefId,
    borrower_mut: DefId,
) -> BorrowLedger {
    let mut ledger = BorrowLedger::default();
    ledger.ensure_state(root);
    // Reconstruct active borrows that outlive scopes (if any) plus scoped entries.
    // Because every reachable state in the BFS only registers inside scopes or at
    // depth 0, rebuild by replaying unscoped remainder then scopes.
    let mut scoped_ws = 0u8;
    let mut scoped_wm = 0u8;
    let mut scoped_fs = 0u8;
    let mut scoped_fm = 0u8;
    let mut scoped_rs = 0u8;
    let mut scoped_rm = 0u8;
    for scope in &model.scopes {
        for entry in scope {
            match entry {
                ScopeEntryModel::WholeShared => scoped_ws += 1,
                ScopeEntryModel::WholeMut => scoped_wm += 1,
                ScopeEntryModel::FieldShared => scoped_fs += 1,
                ScopeEntryModel::FieldMut => scoped_fm += 1,
                ScopeEntryModel::RegionShared => scoped_rs += 1,
                ScopeEntryModel::RegionMut => scoped_rm += 1,
            }
        }
    }
    let unscoped_ws = match model.whole {
        WholeModel::Shared(n) => n.saturating_sub(scoped_ws),
        _ => 0,
    };
    let unscoped_wm =
        u8::from(matches!(model.whole, WholeModel::Mutable)).saturating_sub(scoped_wm);
    for _ in 0..unscoped_ws {
        ledger.record_borrow(root, Vec::new(), None, BorrowKind::Shared);
    }
    for _ in 0..unscoped_wm {
        ledger.record_borrow(root, Vec::new(), None, BorrowKind::Mutable);
    }
    for _ in 0..model.field_shared.saturating_sub(scoped_fs) {
        ledger.record_borrow(root, vec![field], None, BorrowKind::Shared);
    }
    for _ in 0..model.field_mut.saturating_sub(scoped_fm) {
        ledger.record_borrow(root, vec![field], None, BorrowKind::Mutable);
    }
    for _ in 0..model.region_shared.saturating_sub(scoped_rs) {
        ledger.record_borrow(root, Vec::new(), Some(borrower_shared), BorrowKind::Shared);
    }
    for _ in 0..model.region_mut.saturating_sub(scoped_rm) {
        ledger.record_borrow(root, Vec::new(), Some(borrower_mut), BorrowKind::Mutable);
    }
    for scope in &model.scopes {
        ledger.push_scope();
        for entry in scope {
            match entry {
                ScopeEntryModel::WholeShared => {
                    ledger.record_borrow(root, Vec::new(), None, BorrowKind::Shared);
                }
                ScopeEntryModel::WholeMut => {
                    ledger.record_borrow(root, Vec::new(), None, BorrowKind::Mutable);
                }
                ScopeEntryModel::FieldShared => {
                    ledger.record_borrow(root, vec![field], None, BorrowKind::Shared);
                }
                ScopeEntryModel::FieldMut => {
                    ledger.record_borrow(root, vec![field], None, BorrowKind::Mutable);
                }
                ScopeEntryModel::RegionShared => {
                    ledger.record_borrow(
                        root,
                        Vec::new(),
                        Some(borrower_shared),
                        BorrowKind::Shared,
                    );
                }
                ScopeEntryModel::RegionMut => {
                    ledger.record_borrow(root, Vec::new(), Some(borrower_mut), BorrowKind::Mutable);
                }
            }
        }
    }
    if model.moved {
        ledger.mark_moved(root);
    }
    ledger
}

fn observe_ledger(
    ledger: &BorrowLedger,
    root: DefId,
    scopes: Vec<Vec<ScopeEntryModel>>,
) -> LedgerModel {
    let state = ledger.get(root).expect("root state exists");
    // Invariant: whole-root borrow is never simultaneously shared and mutable.
    assert!(!(state.whole.is_shared() && state.whole.is_mutable()));
    let whole = match state.whole {
        WholeBorrow::None => WholeModel::None,
        WholeBorrow::Shared(n) => WholeModel::Shared(u8::try_from(n.get()).expect("bounded")),
        WholeBorrow::Mutable => WholeModel::Mutable,
    };
    let field_shared = u8::try_from(
        state
            .field_borrows
            .iter()
            .filter(|(_, k)| matches!(k, BorrowKind::Shared))
            .count(),
    )
    .expect("bounded");
    let field_mut = u8::try_from(
        state
            .field_borrows
            .iter()
            .filter(|(_, k)| matches!(k, BorrowKind::Mutable))
            .count(),
    )
    .expect("bounded");
    let region_shared = u8::try_from(
        state
            .region_borrows
            .iter()
            .filter(|r| matches!(r.kind, BorrowKind::Shared))
            .count(),
    )
    .expect("bounded");
    let region_mut = u8::try_from(
        state
            .region_borrows
            .iter()
            .filter(|r| matches!(r.kind, BorrowKind::Mutable))
            .count(),
    )
    .expect("bounded");
    assert_eq!(ledger.scope_depth(), scopes.len());
    LedgerModel {
        moved: state.moved,
        whole,
        field_shared,
        field_mut,
        region_shared,
        region_mut,
        scopes,
    }
}

#[test]
fn borrow_ledger_bfs_proves_whole_exclusion_and_lifo_scope_release() {
    let root = DefId(1);
    let borrower_shared = DefId(2);
    let borrower_mut = DefId(3);
    let field = Symbol(7);

    let initial = LedgerModel {
        moved: false,
        whole: WholeModel::None,
        field_shared: 0,
        field_mut: 0,
        region_shared: 0,
        region_mut: 0,
        scopes: Vec::new(),
    };

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.clone());
    queue.push_back(initial);

    while let Some(model) = queue.pop_front() {
        for op in LEDGER_OPS {
            // Keep BFS finite: bound scope depth <= 2, scope entries <= 2, counts <= 2.
            let scope_entries_full = model.scopes.last().is_some_and(|s| s.len() >= 2);
            let mut ledger =
                build_concrete_ledger(&model, root, field, borrower_shared, borrower_mut);
            let mut expected = model.clone();

            match op {
                LedgerOp::PushScope => {
                    if model.scopes.len() >= 2 {
                        continue;
                    }
                    ledger.push_scope();
                    expected.scopes.push(Vec::new());
                }
                LedgerOp::PopScope => {
                    ledger.pop_scope();
                    if let Some(popped) = expected.scopes.pop() {
                        for entry in popped {
                            match entry {
                                ScopeEntryModel::WholeShared => {
                                    expected.whole = match expected.whole {
                                        WholeModel::Shared(1) => WholeModel::None,
                                        WholeModel::Shared(n) => WholeModel::Shared(n - 1),
                                        other => other,
                                    };
                                }
                                ScopeEntryModel::WholeMut => {
                                    if expected.whole == WholeModel::Mutable {
                                        expected.whole = WholeModel::None;
                                    }
                                }
                                ScopeEntryModel::FieldShared => {
                                    expected.field_shared = expected.field_shared.saturating_sub(1);
                                }
                                ScopeEntryModel::FieldMut => {
                                    expected.field_mut = expected.field_mut.saturating_sub(1);
                                }
                                ScopeEntryModel::RegionShared => {
                                    expected.region_shared = 0;
                                }
                                ScopeEntryModel::RegionMut => {
                                    expected.region_mut = 0;
                                }
                            }
                        }
                    }
                }
                LedgerOp::AcquireWholeShared => {
                    // Only conflict-free shared acquisitions (whole not Mutable) within bound.
                    if scope_entries_full
                        || matches!(model.whole, WholeModel::Mutable | WholeModel::Shared(2))
                    {
                        continue;
                    }
                    ledger.record_borrow(root, Vec::new(), None, BorrowKind::Shared);
                    expected.whole = match expected.whole {
                        WholeModel::None => WholeModel::Shared(1),
                        WholeModel::Shared(n) => WholeModel::Shared(n + 1),
                        WholeModel::Mutable => WholeModel::Mutable,
                    };
                    if let Some(scope) = expected.scopes.last_mut() {
                        scope.push(ScopeEntryModel::WholeShared);
                    }
                }
                LedgerOp::AcquireWholeMut => {
                    // Only conflict-free mutable acquisitions (whole == None).
                    if scope_entries_full || model.whole != WholeModel::None {
                        continue;
                    }
                    ledger.record_borrow(root, Vec::new(), None, BorrowKind::Mutable);
                    expected.whole = WholeModel::Mutable;
                    if let Some(scope) = expected.scopes.last_mut() {
                        scope.push(ScopeEntryModel::WholeMut);
                    }
                }
                LedgerOp::AcquireFieldShared => {
                    if scope_entries_full || model.field_shared >= 1 {
                        continue;
                    }
                    ledger.record_borrow(root, vec![field], None, BorrowKind::Shared);
                    expected.field_shared += 1;
                    if let Some(scope) = expected.scopes.last_mut() {
                        scope.push(ScopeEntryModel::FieldShared);
                    }
                }
                LedgerOp::AcquireFieldMut => {
                    if scope_entries_full || model.field_mut >= 1 {
                        continue;
                    }
                    ledger.record_borrow(root, vec![field], None, BorrowKind::Mutable);
                    expected.field_mut += 1;
                    if let Some(scope) = expected.scopes.last_mut() {
                        scope.push(ScopeEntryModel::FieldMut);
                    }
                }
                LedgerOp::AcquireRegionShared => {
                    if scope_entries_full || model.region_shared >= 1 {
                        continue;
                    }
                    ledger.record_borrow(
                        root,
                        Vec::new(),
                        Some(borrower_shared),
                        BorrowKind::Shared,
                    );
                    expected.region_shared += 1;
                    if let Some(scope) = expected.scopes.last_mut() {
                        scope.push(ScopeEntryModel::RegionShared);
                    }
                }
                LedgerOp::AcquireRegionMut => {
                    if scope_entries_full || model.region_mut >= 1 {
                        continue;
                    }
                    ledger.record_borrow(root, Vec::new(), Some(borrower_mut), BorrowKind::Mutable);
                    expected.region_mut += 1;
                    if let Some(scope) = expected.scopes.last_mut() {
                        scope.push(ScopeEntryModel::RegionMut);
                    }
                }
                LedgerOp::MarkMoved => {
                    ledger.mark_moved(root);
                    expected.moved = true;
                }
                LedgerOp::Revive => {
                    ledger.revive(root);
                    expected.moved = false;
                }
                LedgerOp::RestoreMovedFalse => {
                    let empty = FxHashSet::default();
                    ledger.restore_moved(&empty);
                    expected.moved = false;
                }
                LedgerOp::RestoreMovedTrue => {
                    let mut set = FxHashSet::default();
                    set.insert(root);
                    ledger.restore_moved(&set);
                    expected.moved = true;
                }
            }

            let observed = observe_ledger(&ledger, root, expected.scopes.clone());
            assert_eq!(observed, expected);

            // Verify `any_shared` / `any_mutable` agree with component state.
            let state = ledger.get(root).expect("root state exists");
            assert_eq!(
                state.any_shared(),
                matches!(observed.whole, WholeModel::Shared(_)) || observed.field_shared > 0
            );
            assert_eq!(
                state.any_mutable(),
                observed.whole == WholeModel::Mutable || observed.field_mut > 0
            );

            if visited.insert(observed.clone()) {
                queue.push_back(observed);
            }
        }
    }
    assert!(visited.len() > 200, "BFS explored {} states", visited.len());
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct LexicalModel {
    named: u8,
    bounded: u8,
    ret_params: u8,
}

#[test]
fn lexical_scope_bfs_proves_block_vs_closure_inherit_and_restore() {
    // 2 distinct DefIds (bit 0 = DefId(1), bit 1 = DefId(2)).
    let ids = [DefId(1), DefId(2)];
    let encode = |scope: &LexicalScope| -> LexicalModel {
        let mut named = 0u8;
        let mut bounded = 0u8;
        let mut ret_params = 0u8;
        for (bit, id) in ids.iter().enumerate() {
            let mask = 1u8 << bit;
            if scope.named_roots.contains(id) {
                named |= mask;
            }
            if scope.bounded_buffer_roots.contains(id) {
                bounded |= mask;
            }
            if scope.bounded_return_params.contains(id) {
                ret_params |= mask;
            }
        }
        LexicalModel {
            named,
            bounded,
            ret_params,
        }
    };
    let decode = |model: LexicalModel| -> LexicalScope {
        let mut scope = LexicalScope::default();
        for (bit, id) in ids.iter().enumerate() {
            let mask = 1u8 << bit;
            if model.named & mask != 0 {
                scope.named_roots.insert(*id);
            }
            if model.bounded & mask != 0 {
                scope.bounded_buffer_roots.insert(*id);
            }
            if model.ret_params & mask != 0 {
                scope.bounded_return_params.insert(*id);
            }
        }
        scope
    };

    let initial = LexicalModel {
        named: 0,
        bounded: 0,
        ret_params: 0,
    };
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial);
    queue.push_back(initial);

    while let Some(model) = queue.pop_front() {
        // 1. Direct bindings advance reachable lexical states.
        for (bit, id) in ids.iter().enumerate() {
            for is_bounded in [false, true] {
                let mut scope = decode(model);
                scope.bind_local(*id, is_bounded);
                let next = encode(&scope);
                let mask = 1u8 << bit;
                assert_eq!(next.named, model.named | mask);
                assert_eq!(
                    next.bounded,
                    if is_bounded {
                        model.bounded | mask
                    } else {
                        model.bounded
                    }
                );
                assert_eq!(next.ret_params, model.ret_params);
                if visited.insert(next) {
                    queue.push_back(next);
                }

                for borrowed_ret in [false, true] {
                    let mut scope = decode(model);
                    scope.bind_param(*id, is_bounded, borrowed_ret);
                    let next = encode(&scope);
                    assert_eq!(next.named, model.named | mask);
                    assert_eq!(
                        next.ret_params,
                        if borrowed_ret {
                            model.ret_params | mask
                        } else {
                            model.ret_params
                        }
                    );
                    if visited.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }

        // 2. Block frame: restores named & bounded, INHERITS ret_params.
        {
            let mut scope = decode(model);
            let frame = scope.enter_block();
            scope.bind_param(DefId(1), true, true);
            scope.bind_param(DefId(2), true, true);
            scope.exit_block(frame);
            let after = encode(&scope);
            assert_eq!(after.named, model.named);
            assert_eq!(after.bounded, model.bounded);
            assert_eq!(after.ret_params, 0b11);
        }

        // 3. Closure frame: restores ALL three (named, bounded, ret_params).
        {
            let mut scope = decode(model);
            let frame = scope.enter_closure();
            scope.bind_param(DefId(1), true, true);
            scope.bind_param(DefId(2), true, true);
            scope.exit_closure(frame);
            let after = encode(&scope);
            assert_eq!(after, model);
        }
    }
    assert!(
        visited.len() >= 16,
        "BFS explored {} lexical states",
        visited.len()
    );
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct ControlModel {
    flow_depth: u32,
    position: u8,
    kernel: bool,
}

#[test]
fn body_control_bfs_proves_flow_depth_and_oneshot_return_position() {
    let initial = ControlModel {
        flow_depth: 0,
        position: 0,
        kernel: false,
    };
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial);
    queue.push_back(initial);

    let decode = |m: ControlModel| -> BodyControl {
        let mut c = BodyControl::default();
        for _ in 0..m.flow_depth {
            c.enter_nested_flow();
        }
        if m.position == 1 {
            c.arm_return();
        }
        c.body_kind = if m.kernel {
            BodyKind::Kernel
        } else {
            BodyKind::Host
        };
        c
    };
    let encode = |c: &BodyControl| -> ControlModel {
        ControlModel {
            flow_depth: c.flow_depth(),
            position: u8::from(matches!(c.expr_position(), ExprPosition::Return)),
            kernel: c.body_kind.is_kernel(),
        }
    };

    while let Some(model) = queue.pop_front() {
        // Invariant: assign_rebind is Must iff flow_depth == 0.
        let base = decode(model);
        assert_eq!(
            base.assign_rebind(),
            if model.flow_depth == 0 {
                Rebind::Must
            } else {
                Rebind::May
            }
        );

        // Transition 1: enter_nested_flow (bounded to depth 3).
        if model.flow_depth < 3 {
            let mut c = decode(model);
            c.enter_nested_flow();
            let next = encode(&c);
            assert_eq!(next.flow_depth, model.flow_depth + 1);
            assert_eq!(next.position, model.position);
            if visited.insert(next) {
                queue.push_back(next);
            }
        }

        // Transition 2: exit_nested_flow (saturates at 0).
        {
            let mut c = decode(model);
            c.exit_nested_flow();
            let next = encode(&c);
            assert_eq!(next.flow_depth, model.flow_depth.saturating_sub(1));
            assert_eq!(next.position, model.position);
            if visited.insert(next) {
                queue.push_back(next);
            }
        }

        // Transition 3: arm_return.
        {
            let mut c = decode(model);
            c.arm_return();
            let next = encode(&c);
            assert_eq!(next.position, 1);
            if visited.insert(next) {
                queue.push_back(next);
            }
        }

        // Transition 4: take_return (strictly one-shot).
        {
            let mut c = decode(model);
            let first = c.take_return();
            assert_eq!(first, model.position == 1);
            let next = encode(&c);
            assert_eq!(next.position, 0);
            assert!(!c.take_return());
            if visited.insert(next) {
                queue.push_back(next);
            }
        }

        // Transition 5: toggle body kind.
        {
            let mut c = decode(model);
            c.body_kind = if c.body_kind.is_kernel() {
                BodyKind::Host
            } else {
                BodyKind::Kernel
            };
            let next = encode(&c);
            assert_eq!(next.kernel, !model.kernel);
            if visited.insert(next) {
                queue.push_back(next);
            }
        }
    }
    assert_eq!(visited.len(), 16);
}

#[test]
fn binding_table_nonmut_alias_and_const_flag_transitions() {
    let mut table = BindingTable::default();
    let tensor_param = DefId(10);
    let agg_param = DefId(11);
    let local = DefId(12);

    table.set_flag(tensor_param, BindingFlags::NONMUT_TENSOR_PARAM);
    table.set_flag(agg_param, BindingFlags::NONMUT_AGG_PARAM);
    assert_eq!(table.nonmut_tensor_origin(tensor_param), Some(tensor_param));
    assert_eq!(table.nonmut_agg_origin(agg_param), Some(agg_param));
    assert_eq!(table.nonmut_agg_alias_origin(agg_param), None);

    table.set_nonmut_alias(local, NonMutAlias::Tensor(tensor_param));
    assert_eq!(table.nonmut_tensor_origin(local), Some(tensor_param));
    assert_eq!(table.nonmut_agg_origin(local), None);

    // Replacing with an aggregate alias makes tensor origin disappear cleanly.
    table.set_nonmut_alias(local, NonMutAlias::Aggregate(agg_param));
    assert_eq!(table.nonmut_tensor_origin(local), None);
    assert_eq!(table.nonmut_agg_origin(local), Some(agg_param));
    assert_eq!(table.nonmut_agg_alias_origin(local), Some(agg_param));

    // Marking CONST_AGG_ALIAS suppresses alias-write reporting while preserving origin.
    table.set_flag(local, BindingFlags::CONST_AGG_ALIAS);
    assert_eq!(table.nonmut_agg_origin(local), Some(agg_param));
    assert_eq!(table.nonmut_agg_alias_origin(local), None);

    table.clear_nonmut_alias(local);
    assert_eq!(table.nonmut_agg_origin(local), None);
    assert!(!table.has_flag(local, BindingFlags::CONST_AGG_ALIAS));
}

#[test]
fn borrow_ledger_releases_repointed_region_borrow_at_borrower_declaring_scope() {
    let source_a = DefId(1);
    let source_b = DefId(2);
    let borrower = DefId(3);
    let mut ledger = BorrowLedger::default();

    ledger.push_scope(); // outer scope where `borrower` is declared
    ledger.ensure_state(source_a);
    ledger.ensure_state(source_b);
    ledger.ensure_state(borrower);
    ledger.record_borrow(source_a, Vec::new(), Some(borrower), BorrowKind::Shared);

    ledger.push_scope(); // inner branch scope that re-points `borrower` to `source_b`
    ledger.record_borrow(source_b, Vec::new(), Some(borrower), BorrowKind::Shared);
    ledger.pop_scope(); // exiting inner branch must keep `source_b` borrowed by `borrower`

    assert_eq!(
        ledger
            .get(source_b)
            .expect("source_b state")
            .region_borrows
            .len(),
        1
    );
    assert_eq!(
        ledger
            .get(source_a)
            .expect("source_a state")
            .region_borrows
            .len(),
        1
    );

    ledger.pop_scope(); // exiting outer declaring scope releases both region borrows
    assert!(
        ledger
            .get(source_a)
            .expect("source_a state")
            .region_borrows
            .is_empty()
    );
    assert!(
        ledger
            .get(source_b)
            .expect("source_b state")
            .region_borrows
            .is_empty()
    );
}
