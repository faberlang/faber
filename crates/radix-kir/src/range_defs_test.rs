//! Unit tests for static body-definition collection and guarded-counter
//! recognition in `range_defs.rs`.

use super::{Defs, collect_assigned_vars};
use crate::ir::{
    ArithOp, AtomicOp, CompareOp, Constant, Expr, FAULT_FATAL_ARITHMETIC, FaultRecord, MemoryOrder,
    Place, Scope, Stmt, VarId,
};
use crate::types::ScalarType;
use std::collections::BTreeSet;

fn i64_lit(value: i128) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value,
    })
}

#[test]
fn checked_candidate_promotes_only_single_plain_definitions() {
    let fault = Stmt::Fault(FaultRecord {
        code: FAULT_FATAL_ARITHMETIC,
        detail: None,
    });
    let check_var = |v: VarId| Stmt::If {
        cond: Expr::arith(
            ArithOp::Or,
            Expr::compare(CompareOp::Lt, Expr::Var(v), i64_lit(0)),
            Expr::compare(CompareOp::Gt, Expr::Var(v), i64_lit(10)),
        ),
        then_block: vec![fault.clone()],
        else_block: Vec::new(),
    };
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: i64_lit(5),
        },
        check_var(VarId(0)),
        Stmt::Assign {
            var: VarId(1),
            value: i64_lit(5),
        },
        check_var(VarId(1)),
        Stmt::Assign {
            var: VarId(1),
            value: i64_lit(99),
        },
    ];

    let mut defs = Defs::default();
    let candidates = defs.collect(&body);
    defs.promote_checked_candidates(candidates);

    assert_eq!(defs.checked.get(&VarId(0)), Some(&(0, 10)));
    assert_eq!(defs.checked.get(&VarId(1)), None);
    assert_eq!(defs.single_plain_let(VarId(0)), Some(&i64_lit(5)));
    assert_eq!(defs.single_plain_let(VarId(1)), None);
}

#[test]
fn collect_assigned_vars_tracks_assign_atomic_and_nested_for_in_deterministic_order() {
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: i64_lit(1),
        },
        Stmt::Assign {
            var: VarId(3),
            value: i64_lit(2),
        },
        Stmt::For {
            var: VarId(2),
            from: i64_lit(0),
            to: i64_lit(4),
            step: crate::size::Size::lit(1),
            law: None,
            body: vec![Stmt::Atomic {
                op: AtomicOp::Add,
                target: Place::Buffer {
                    param: "buf".to_owned(),
                    index: Box::new(i64_lit(0)),
                },
                value: i64_lit(1),
                expected: None,
                scope: Scope::Device,
                order: MemoryOrder::Relaxed,
                result: Some(VarId(1)),
            }],
        },
    ];

    let mut assigned = BTreeSet::new();
    collect_assigned_vars(&body, &mut assigned);
    assert_eq!(
        assigned.into_iter().collect::<Vec<_>>(),
        vec![VarId(1), VarId(2), VarId(3)]
    );
}
