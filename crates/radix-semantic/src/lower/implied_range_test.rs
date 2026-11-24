//! Lowering retains authored zero-start range-head presentation facts.

use crate::test_support::analyze_ok_la;
use radix_hir::{HirExpressionKind, HirStatementKind};

#[test]
fn only_implied_range_starts_are_recorded_for_reemission() {
    let fixture = analyze_ok_la(
        "incipit {\n    itera ante 4 sit i { nota i }\n    itera ab 0 ‥ 4 sit j { nota j }\n}",
    );
    let hir = fixture.result.hir.as_ref().expect("analyzed HIR");
    let entry = hir.entry.as_ref().expect("entry block");
    let mut range_ids = Vec::new();
    for statement in &entry.statements {
        let HirStatementKind::Expr(expression) = &statement.kind else {
            panic!("expected loop expression");
        };
        let HirExpressionKind::Itera { iter, .. } = &expression.kind else {
            panic!("expected loop expression HIR");
        };
        assert!(matches!(&iter.kind, HirExpressionKind::Intervallum { .. }));
        range_ids.push(iter.id);
    }
    assert_eq!(range_ids.len(), 2);
    assert!(
        fixture
            .result
            .presentation
            .implied_range_starts
            .contains(&range_ids[0])
    );
    assert!(
        !fixture
            .result
            .presentation
            .implied_range_starts
            .contains(&range_ids[1])
    );
}
