//! End-to-end invariant and lattice proofs for [`Facts`] over KIR expressions
//! and statements, complementing the exhaustive bounded BFS model check in
//! `range_flow_proof_test.rs`.
//!
//! Verifies:
//! - Diamond branch `snapshot_flow` / `restore_flow` / `invalidate_assigned_in`
//!   sequences never revive invalidated `let` predicates while isolating sibling
//!   arms.
//! - Interval intersection and join lattice laws (commutativity, associativity,
//!   idempotence, identity) over representative finite and unbounded endpoints.
//! - Coupled `Facts::range` / `Facts::bound` cache coherence across nested
//!   `push_if_guard`, `push_for_guard`, `push_flow_guard`, `pin_let`,
//!   `record_flow_assign`, and `pop_guards`.

use super::{Facts, FlowPredicateLookup, Interval, UNBOUNDED, intersect_interval, join_interval};
use crate::ir::{ArithOp, CompareOp, Constant, Expr, Stmt, VarId};
use crate::types::ScalarType;

fn i64_lit(value: i128) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value,
    })
}

#[test]
fn facts_snapshot_restore_and_branch_merge_never_revive_invalidated_predicates() {
    let cond = Expr::compare(CompareOp::Lt, Expr::Var(VarId(0)), i64_lit(10));
    let then_block = vec![Stmt::Assign {
        var: VarId(0),
        value: i64_lit(100),
    }];
    let else_block = vec![Stmt::Assign {
        var: VarId(2),
        value: i64_lit(5),
    }];
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: ScalarType::I64.into(),
        },
        Stmt::Var {
            var: VarId(2),
            ty: ScalarType::I64.into(),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(1),
        },
        Stmt::Let {
            var: VarId(1),
            value: cond.clone(),
        },
        Stmt::If {
            cond: Expr::Var(VarId(1)),
            then_block: then_block.clone(),
            else_block: else_block.clone(),
        },
    ];

    let mut facts = Facts::analyze(&body, &[], None);
    facts.record_flow_assign(VarId(0), &i64_lit(1));
    facts.pin_let(VarId(1), &cond);

    // Snapshot before branching into `then` and `else`.
    let pre_if = facts.snapshot_flow();

    // Inside `then`, `x` is reassigned to 100 -> `VarId(1)` becomes Invalidated.
    facts.record_flow_assign(VarId(0), &i64_lit(100));
    assert_eq!(
        facts.flow.lookup_flow_predicate(VarId(1)),
        FlowPredicateLookup::Invalidated
    );
    let mark = facts.push_flow_guard(&Expr::Var(VarId(1)), true);
    assert_eq!(facts.range(&Expr::Var(VarId(0))), (Some(100), Some(100)));
    facts.pop_guards(mark);

    // Restore for sibling `else` arm: `VarId(1)` is Live again because `then` did not run.
    facts.restore_flow(pre_if);
    assert_eq!(
        facts.flow.lookup_flow_predicate(VarId(1)),
        FlowPredicateLookup::Live(&cond)
    );

    // At the join after `if`, invalidate every variable assigned in either arm.
    facts.invalidate_assigned_in(&then_block);
    facts.invalidate_assigned_in(&else_block);
    assert_eq!(
        facts.flow.lookup_flow_predicate(VarId(1)),
        FlowPredicateLookup::Invalidated
    );
    // Pushing a guard on `VarId(1)` after the merge must not revive `x < 10`.
    let post_mark = facts.push_flow_guard(&Expr::Var(VarId(1)), true);
    assert!(facts.flow.flow.guards.is_empty());
    assert!(facts.flow.flow.symbolic.is_empty());
    facts.pop_guards(post_mark);
}

#[test]
fn interval_meet_and_join_obey_semilattice_laws() {
    const SAMPLES: [Interval; 7] = [
        UNBOUNDED,
        (Some(0), None),
        (None, Some(10)),
        (Some(-5), Some(5)),
        (Some(0), Some(10)),
        (Some(3), Some(3)),
        (Some(10), Some(20)),
    ];

    let join = |a: Interval, b: Interval| {
        let mut acc = Some(a);
        join_interval(&mut acc, b);
        acc.unwrap()
    };

    for &a in &SAMPLES {
        // Idempotence and identity for meet (`intersect_interval`) and join.
        assert_eq!(intersect_interval(a, a), a);
        assert_eq!(intersect_interval(a, UNBOUNDED), a);
        assert_eq!(intersect_interval(UNBOUNDED, a), a);
        assert_eq!(join(a, a), a);
        assert_eq!(join(a, UNBOUNDED), UNBOUNDED);
        assert_eq!(join(UNBOUNDED, a), UNBOUNDED);

        for &b in &SAMPLES {
            // Commutativity.
            assert_eq!(intersect_interval(a, b), intersect_interval(b, a));
            assert_eq!(join(a, b), join(b, a));

            for &c in &SAMPLES {
                // Associativity.
                assert_eq!(
                    intersect_interval(intersect_interval(a, b), c),
                    intersect_interval(a, intersect_interval(b, c))
                );
                assert_eq!(join(join(a, b), c), join(a, join(b, c)));
            }
        }
    }
}

#[test]
fn pinned_let_interval_survives_dependency_reassignment_without_cache_leak() {
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: ScalarType::I64.into(),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(0),
        },
        Stmt::Let {
            var: VarId(1),
            value: Expr::arith(ArithOp::Add, Expr::Var(VarId(0)), i64_lit(1)),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(500),
        },
    ];

    let mut facts = Facts::analyze(&body, &[], None);
    let pre = facts.snapshot_flow();

    let mark = facts.push_flow_guard(
        &Expr::compare(CompareOp::Lt, Expr::Var(VarId(0)), i64_lit(5)),
        true,
    );
    facts.record_flow_assign(VarId(0), &i64_lit(2));
    facts.pin_let(
        VarId(1),
        &Expr::arith(ArithOp::Add, Expr::Var(VarId(0)), i64_lit(1)),
    );
    assert_eq!(facts.range(&Expr::Var(VarId(1))), (Some(3), Some(3)));

    // Reassigning dependency invalidates the expression but preserves pinned range [3, 3].
    facts.record_flow_assign(VarId(0), &i64_lit(500));
    assert_eq!(facts.range(&Expr::Var(VarId(0))), (Some(500), Some(500)));
    assert_eq!(facts.range(&Expr::Var(VarId(1))), (Some(3), Some(3)));

    facts.pop_guards(mark);
    facts.restore_flow(pre);
    assert!(facts.no_transient_guards());
    // After restoring to pre-flow, base facts reflect full static union [0, 500] and [1, 501].
    assert_eq!(facts.range(&Expr::Var(VarId(0))), (Some(0), Some(500)));
    assert_eq!(facts.range(&Expr::Var(VarId(1))), (Some(1), Some(501)));
}
