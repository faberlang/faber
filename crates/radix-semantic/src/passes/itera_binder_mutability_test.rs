//! IB-1: the authored iteration-binder mutability (`varia` / `sit`) is
//! carried on every HIR loop node that introduces a binder: `Itera`,
//! `IteraLockstep`, `IteraRange` and `Reduction`.

use crate::test_support::{self, AnalyzedFixture};
use radix_hir::{HirExpressionKind, HirItemKind, HirStatementKind};

/// The binder-mutability flag of the first statement of the first function,
/// paired with the node name so a wrong-node match fails loudly.
fn first_loop_flag(unit: &AnalyzedFixture) -> (&'static str, bool) {
    let body = unit
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => function.body.as_ref(),
            _ => None,
        })
        .expect("function body");
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!(
            "expected expression statement, got: {:?}",
            body.statements[0]
        );
    };
    match &expr.kind {
        HirExpressionKind::Itera { mutable, .. } => ("Itera", *mutable),
        HirExpressionKind::IteraLockstep { mutable, .. } => ("IteraLockstep", *mutable),
        HirExpressionKind::IteraRange { mutable, .. } => ("IteraRange", *mutable),
        HirExpressionKind::Reduction { mutable, .. } => ("Reduction", *mutable),
        other => panic!("expected a loop node, got: {other:?}"),
    }
}

fn assert_flag(source: &str, node: &'static str, mutable: bool) {
    let unit = test_support::analyze_ok_la(source);
    assert_eq!(first_loop_flag(&unit), (node, mutable));
}

#[test]
fn iteration_carries_binder_mutability() {
    for (modifier, mutable) in [("varia", true), ("sit", false)] {
        assert_flag(
            &format!(
                "functio f(lista<numerus> xs) → vacuum {{ itera ex xs {modifier} x {{ nota x }} }}"
            ),
            "Itera",
            mutable,
        );
    }
}

#[test]
fn iteration_lockstep_carries_binder_mutability() {
    for (modifier, mutable) in [("varia", true), ("sit", false)] {
        assert_flag(
            &format!(
                "functio f() → vacuum {{ \
                 itera ex [1, 2] cum [3, 4] {modifier} x cum y {{ nota x }} }}"
            ),
            "IteraLockstep",
            mutable,
        );
    }
}

#[test]
fn itera_nested_range_clauses_make_every_binder_mutable() {
    let unit = crate::test_support::analyze_ok_la(
        r"
functio f() {
    itera ab 0‥2, ab 0‥3 varia i, j { nota i, j }
}
",
    );
    let body = unit
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => function.body.as_ref(),
            _ => None,
        })
        .expect("function body");
    let HirStatementKind::Expr(outer) = &body.statements[0].kind else {
        panic!("expected outer loop expression");
    };
    let HirExpressionKind::Itera { mutable, body, .. } = &outer.kind else {
        panic!("expected outer Itera, got {:?}", outer.kind);
    };
    assert!(*mutable);
    let HirStatementKind::Expr(inner) = &body.statements[0].kind else {
        panic!("expected inner loop expression");
    };
    let HirExpressionKind::Itera { mutable, .. } = &inner.kind else {
        panic!("expected inner Itera, got {:?}", inner.kind);
    };
    assert!(*mutable);
}

#[test]
fn summa_carries_binder_mutability() {
    for (modifier, mutable) in [("varia", true), ("sit", false)] {
        assert_flag(
            &format!(
                "functio t(tensor<f32, [8]> a) → vacuum {{ \
                 reducta via summa ex a apud [i] {modifier} s {{ redde s }} }}"
            ),
            "Reduction",
            mutable,
        );
    }
}
