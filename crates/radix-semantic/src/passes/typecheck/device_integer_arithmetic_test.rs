//! Device integer arithmetic uses declared value ranges for operations and stores.

use crate::NumericWidth;
use crate::test_support::{analyze_source_la, assert_analysis_rejects_with_issue_la};
use radix_hir::{HirExpression, HirExpressionKind, HirItemKind, HirStatementKind};
use radix_types::numeric_width::numerus_integer_width;

fn kernel_local_initializers(
    source: &str,
) -> (crate::test_support::AnalyzedFixture, Vec<HirExpression>) {
    let unit = analyze_source_la(source);
    let hir = unit
        .hir
        .as_ref()
        .expect("HIR retained for device requirements");
    let inits = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) if function.is_kernel => function.body.as_ref(),
            _ => None,
        })
        .expect("kernel body")
        .statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            HirStatementKind::Local(local) => local.init.clone(),
            _ => None,
        })
        .collect();
    (unit, inits)
}

fn integer_width(
    unit: &crate::test_support::AnalyzedFixture,
    expr: &HirExpression,
) -> NumericWidth {
    numerus_integer_width(&unit.types, expr.ty.expect("typed expression"))
        .expect("integer expression")
}

fn store_source(expr: &HirExpression) -> Option<&HirExpression> {
    match &expr.kind {
        HirExpressionKind::Conversio {
            source,
            implicit: Some(_),
            ..
        } => Some(source),
        _ => None,
    }
}

#[test]
fn device_addition_uses_value_ranges_in_both_operand_orders() {
    let (unit, inits) = kernel_local_initializers(
        "@ nucleum\nfunctio k(i32 a, i32 b, i64 wide) → vacuum {\n    sit i64 same_left ← a + b\n    sit i64 same_right ← b + a\n    sit i64 mixed_left ← a + wide\n    sit i64 mixed_right ← wide + a\n}\n",
    );
    assert_eq!(inits.len(), 4);

    for expr in &inits[..2] {
        assert!(!unit.diagnostics.iter().any(|diagnostic| {
            crate::test_support::issue(diagnostic) == Some("numeric_arithmetic_operands_identical")
        }));
        assert!(store_source(expr).is_none(), "i32 + i32 fits i64: {expr:?}");
        assert_eq!(integer_width(&unit, expr), NumericWidth::I64);
        assert!(matches!(expr.kind, HirExpressionKind::Binary(..)));
    }
    for expr in &inits[2..] {
        assert!(!unit.diagnostics.iter().any(|diagnostic| {
            crate::test_support::issue(diagnostic) == Some("numeric_arithmetic_operands_identical")
        }));
        let source = store_source(expr).expect("potentially overflowing sum needs a store trap");
        assert_eq!(integer_width(&unit, expr), NumericWidth::I64);
        assert_eq!(integer_width(&unit, source), NumericWidth::I64);
        assert!(matches!(source.kind, HirExpressionKind::Binary(..)));
    }
}

#[test]
fn device_integer_constants_join_by_value_on_either_side() {
    let (unit, inits) = kernel_local_initializers(
        "@ nucleum\nfunctio k(i32 a) → vacuum {\n    sit i64 small_left ← a + 1\n    sit i64 small_right ← 1 + a\n    sit i64 wide_left ← a + 2147483648\n    sit i64 wide_right ← 2147483648 + a\n}\n",
    );
    assert_eq!(inits.len(), 4);
    for expr in &inits {
        assert!(store_source(expr).is_none(), "i32 plus a constant fits i64");
    }
    assert_eq!(integer_width(&unit, &inits[0]), NumericWidth::I64);
    assert_eq!(integer_width(&unit, &inits[1]), NumericWidth::I64);
    for expr in &inits[2..] {
        assert_eq!(integer_width(&unit, expr), NumericWidth::I64);
        let HirExpressionKind::Binary(_, lhs, rhs) = &expr.kind else {
            panic!("expected binary value expression, found {:?}", expr.kind);
        };
        let literal = if matches!(lhs.kind, HirExpressionKind::Literal(_)) {
            lhs
        } else {
            rhs
        };
        assert_eq!(integer_width(&unit, literal), NumericWidth::I64);
        assert!(!unit.diagnostics.iter().any(|diagnostic| {
            crate::test_support::issue(diagnostic) == Some("numeric_arithmetic_operands_identical")
        }));
    }
}

#[test]
fn device_signed_unsigned_ranges_keep_their_structured_boundary() {
    for (params, expression) in [
        ("u32 unsigned, i32 signed", "unsigned + signed"),
        ("i32 signed, u32 unsigned", "signed + unsigned"),
    ] {
        let source = format!(
            "@ nucleum\nfunctio k({params}) → vacuum {{\n    sit i64 result ← {expression}\n}}\n"
        );
        let (unit, inits) = kernel_local_initializers(&source);
        let expr = inits.first().expect("result local");
        assert!(store_source(expr).is_none());
        assert_eq!(integer_width(&unit, expr), NumericWidth::I64);
    }

    for (params, expression) in [
        ("u64 unsigned, i32 signed", "unsigned + signed"),
        ("i32 signed, u64 unsigned", "signed + unsigned"),
    ] {
        let source = format!(
            "@ nucleum\nfunctio k({params}) → vacuum {{\n    sit _ result ← {expression}\n}}\n"
        );
        assert_analysis_rejects_with_issue_la(&source, "u64_signed_arithmetic_requires_conversion");
    }
}

#[test]
fn device_signed_underflow_also_traps_at_the_destination() {
    let (unit, inits) = kernel_local_initializers(
        "@ nucleum\nfunctio k(i64 value) → vacuum {\n    sit i64 result ← value + -1\n}\n",
    );
    let expr = inits.first().expect("result local");
    let source = store_source(expr).expect("i64 underflow may trap at the destination");
    assert_eq!(integer_width(&unit, expr), NumericWidth::I64);
    assert_eq!(integer_width(&unit, source), NumericWidth::I64);
}

#[test]
fn device_temporaries_keep_value_types_without_intermediate_store_nodes() {
    let (unit, inits) = kernel_local_initializers(
        "@ nucleum\nfunctio k(i32 a, i32 b) → vacuum {\n    sit i64 result ← a + b + a\n}\n",
    );
    let expr = inits.first().expect("result local");
    assert!(store_source(expr).is_none());
    let HirExpressionKind::Binary(_, lhs, _) = &expr.kind else {
        panic!("expected outer arithmetic, found {:?}", expr.kind);
    };
    assert!(matches!(lhs.kind, HirExpressionKind::Binary(..)));
    assert_eq!(integer_width(&unit, expr), NumericWidth::I64);
    assert_eq!(integer_width(&unit, lhs), NumericWidth::I64);
}

#[test]
fn device_unary_integer_arithmetic_uses_the_operand_value_range() {
    let (unit, inits) = kernel_local_initializers(
        "@ nucleum\nfunctio k(i32 value) → vacuum {\n    sit i64 result ← -value\n}\n",
    );
    let expr = inits.first().expect("result local");
    assert!(store_source(expr).is_none());
    assert_eq!(integer_width(&unit, expr), NumericWidth::I64);
    assert!(matches!(expr.kind, HirExpressionKind::Unary(..)));
}

#[test]
fn device_float_width_rules_are_unchanged() {
    assert_analysis_rejects_with_issue_la(
        "@ nucleum\nfunctio k(f32 a, f64 b) → vacuum {\n    sit _ result ← a + b\n}\n",
        "numeric_arithmetic_operands_identical",
    );
    assert_analysis_rejects_with_issue_la(
        "@ nucleum\nfunctio k(i32 a, i64 b) → vacuum {\n    sit _ result ← a ÷ b\n}\n",
        "numeric_arithmetic_operands_identical",
    );
}
