//! IL-1 semantic pins for contextual non-finite literal typing.

use crate::test_support;
use crate::{NumericWidth, Primitive, Type};

#[test]
fn infinity_and_nan_literals_follow_contextual_float_width() {
    let unit = test_support::analyze_ok_la(
        r"incipit {
    sit f32 narrow ← ∞
    sit f64 wide ← ∞
    sit fractus default_width ← ∞
    sit f32 nan_width ← NaN
    sit f32 negated ← -∞
    nota narrow
    nota wide
    nota default_width
    nota nan_width
    nota negated
}",
    );
    let tys = test_support::entry_local_tys(&unit);
    assert_eq!(tys.len(), 5);
    assert!(matches!(
        unit.types.get(tys[0]),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    ));
    assert!(matches!(
        unit.types.get(tys[1]),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
    ));
    assert!(matches!(
        unit.types.get(tys[2]),
        Type::Primitive(Primitive::Float)
    ));
    assert!(matches!(
        unit.types.get(tys[3]),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    ));
    assert!(matches!(
        unit.types.get(tys[4]),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    ));

    // Verify HIR preserves widthless Infinity and NaN literals rather than f64 payloads.
    let hir = unit.result.hir.as_ref().expect("hir");
    let entry = hir.entry.as_ref().expect("entry");
    let inits: Vec<_> = entry
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            radix_hir::HirStatementKind::Local(local) => local.init.as_ref(),
            _ => None,
        })
        .collect();
    assert!(matches!(
        inits[0].kind,
        radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Infinity)
    ));
    assert!(matches!(
        inits[3].kind,
        radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::NaN)
    ));
    assert!(matches!(
        &inits[4].kind,
        radix_hir::HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner)
            if matches!(
                inner.kind,
                radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Infinity)
            )
    ));
}

#[test]
fn non_finite_literals_fail_closed_in_integer_contexts() {
    for source in [
        "incipit { sit signatus bad ← ∞ }",
        "incipit { sit signatus bad ← NaN }",
        "incipit { sit fractus bad ← nan }",
        "incipit { sit fractus bad ← nonnumerus }",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            !result.success(),
            "signatus/wrong-locale source unexpectedly accepted: {source}"
        );
    }
}
