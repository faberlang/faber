//! Retention of exact host integer intervals on `ShapeObligationTable` (#2605).

use super::super::test_support;
use handroll::Magnus;
use radix_hir::{
    DefId, HirBinOp, HirExpression, HirExpressionKind, HirId, HirItemKind, HirStatementKind,
};
use radix_target::Target;
use radix_types::numeric_range::ExactRange;

fn exact_range(lo: i128, hi: i128) -> ExactRange {
    ExactRange {
        lo: Magnus::from(lo),
        hi: Magnus::from(hi),
    }
}

fn find_local(
    fixture: &test_support::AnalyzedFixture,
    fn_name: Option<&str>,
    name: &str,
) -> (DefId, HirId) {
    let hir = fixture.result.hir.as_ref().expect("typed HIR");
    let body = match fn_name {
        None => hir.entry.as_ref().expect("entry"),
        Some(target) => hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(f) if fixture.interner.resolve(f.name) == target => {
                    f.body.as_ref()
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("function `{target}` not found")),
    };
    body.statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) if fixture.interner.resolve(local.name) == name => {
                let init = local.init.as_ref().expect("local initializer");
                Some((local.def_id, init.id))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("local `{name}` not found"))
}

fn find_return_expr<'a>(
    fixture: &'a test_support::AnalyzedFixture,
    fn_name: &str,
) -> &'a HirExpression {
    let hir = fixture.result.hir.as_ref().expect("typed HIR");
    let body = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == fn_name => {
                f.body.as_ref()
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("function `{fn_name}` not found"));
    let mut expr = body
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Return(Some(expr)) => Some(expr),
            _ => None,
        })
        .unwrap_or_else(|| panic!("return expression in `{fn_name}` not found"));
    // Implicit trapping store conversions wrap the widened arithmetic expression.
    while let HirExpressionKind::Conversion {
        source,
        implicit: Some(_),
        ..
    } = &expr.kind
    {
        expr = source;
    }
    expr
}

#[test]
fn exact_host_expr_and_local_intervals_survive_analysis() {
    let source = r#"
incipit {
    sit signatus a ← 1
    sit signatus b ← 2
    sit _ t ← a * 3
    sit _ s ← (a * 3) + (b * 5)
}
"#;
    let i64_min = i128::from(i64::MIN);
    let i64_max = i128::from(i64::MAX);
    let expected_mul3 = exact_range(i64_min * 3, i64_max * 3);
    let expected_sum = exact_range(i64_min * 8, i64_max * 8);

    for target in [Target::MirClif, Target::HirRust] {
        let fixture = test_support::analyze_source_for_target_la(source, target);
        assert!(
            fixture.result.is_ok(),
            "diagnostics: {:?}",
            fixture.result.diagnostics
        );

        let (t_def, t_init_id) = find_local(&fixture, None, "t");
        let (_, s_init_id) = find_local(&fixture, None, "s");
        let table = &fixture.result.shape_obligations;

        assert_eq!(
            table.exact_host_exprs.get(&t_init_id),
            Some(&expected_mul3),
            "target={target:?}"
        );
        assert_eq!(
            table.exact_host_locals.get(&t_def),
            Some(&expected_mul3),
            "target={target:?}"
        );
        assert_eq!(
            table.exact_host_exprs.get(&s_init_id),
            Some(&expected_sum),
            "target={target:?}"
        );
    }
}

#[test]
fn exact_host_intervals_retained_across_multiple_functions() {
    let source = r#"
functio first(signatus a) → signatus {
    sit _ t ← a * 3
    redde t
}

functio second(signatus a, signatus b) → signatus {
    redde (a * 3) + (b * 5)
}

incipit {
    sit signatus x ← 1
    sit _ y ← x * 7
}
"#;
    let i64_min = i128::from(i64::MIN);
    let i64_max = i128::from(i64::MAX);
    let expected_mul3 = exact_range(i64_min * 3, i64_max * 3);
    let expected_mul5 = exact_range(i64_min * 5, i64_max * 5);
    let expected_sum = exact_range(i64_min * 8, i64_max * 8);
    let expected_mul7 = exact_range(i64_min * 7, i64_max * 7);

    let fixture = test_support::analyze_source_for_target_la(source, Target::MirClif);
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );

    let table = &fixture.result.shape_obligations;
    let (first_t_def, first_t_init) = find_local(&fixture, Some("first"), "t");
    assert_eq!(
        table.exact_host_exprs.get(&first_t_init),
        Some(&expected_mul3)
    );
    assert_eq!(
        table.exact_host_locals.get(&first_t_def),
        Some(&expected_mul3)
    );

    let ret_expr = find_return_expr(&fixture, "second");
    assert_eq!(
        table.exact_host_exprs.get(&ret_expr.id),
        Some(&expected_sum)
    );
    if let HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) = &ret_expr.kind {
        assert_eq!(table.exact_host_exprs.get(&lhs.id), Some(&expected_mul3));
        assert_eq!(table.exact_host_exprs.get(&rhs.id), Some(&expected_mul5));
    } else {
        panic!(
            "expected addition return expression, got {:?}",
            ret_expr.kind
        );
    }

    let (entry_y_def, entry_y_init) = find_local(&fixture, None, "y");
    assert_eq!(
        table.exact_host_exprs.get(&entry_y_init),
        Some(&expected_mul7)
    );
    assert_eq!(
        table.exact_host_locals.get(&entry_y_def),
        Some(&expected_mul7)
    );
}
