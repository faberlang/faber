//! Regression coverage for prior work: a `∷` ascription on a literal with
//! `nihil` elements types the literal against the optional slot exactly as a
//! declaration cell does, instead of failing SEM010.

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn rejects(result: &crate::SemanticResult) {
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn ascribed_list_with_wrong_element_still_rejects() {
    rejects(&compile(
        r#"incipit {
  sit lista<signatus ∪ nihil> xs ← [nulla, "x"] ∷ lista<signatus ∪ nihil>
  nota xs
}"#,
    ));
}

// prior work: an ascribed JSON-object literal is typed against the map the
// way a declaration cell types it.

#[test]
fn ascribed_list_of_json_maps_with_wrong_value_rejects() {
    rejects(&compile(
        r#"incipit {
  sit _ l ← [{"a": "x"}] ∷ lista<tabula<textus, signatus>>
  nota l
}"#,
    ));
}

#[test]
fn ascribed_float_list_context_and_range() {
    use crate::{NumericWidth, Primitive, Type};
    use radix_diagnostics::DiagnosticId;
    use radix_hir::{HirArrayElement, HirExpressionKind, HirStatementKind};

    let unit = crate::test_support::analyze_ok_la(
        "incipit { sit _ xs ← [-4.0, 4.0] ∷ lista<f32> nota xs }",
    );
    let entry = unit.result.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Local(local) = &entry.statements[0].kind else {
        panic!("local")
    };
    let HirExpressionKind::Ascribe { source, .. } = &local.init.as_ref().unwrap().kind else {
        panic!("ascription")
    };
    let HirExpressionKind::Array(elements) = &source.kind else {
        panic!("array")
    };
    for element in elements {
        let HirArrayElement::Expr(expr) = element else {
            panic!("element")
        };
        assert!(matches!(
            unit.types.get(expr.ty.unwrap()),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        ));
    }
    let rejected = compile(
        "incipit { sit _ xs ← [10000000000000000000000000000000000000000] ∷ lista<f32> nota xs }",
    );
    assert!(
        rejected
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FloatConstantOutOfRange)),
        "{:?}",
        rejected.diagnostics
    );
    let mixed = compile("incipit { sit f64 wide ← 1.0 sit _ xs ← [wide] ∷ lista<f32> nota xs }");
    assert!(mixed.success(), "{:?}", mixed.diagnostics);
    let entry = mixed.result.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Local(local) = &entry.statements[1].kind else {
        panic!("local")
    };
    let HirExpressionKind::Ascribe { source, .. } = &local.init.as_ref().unwrap().kind else {
        panic!("ascription")
    };
    let HirExpressionKind::Array(elements) = &source.kind else {
        panic!("array")
    };
    assert!(
        matches!(&elements[0], HirArrayElement::Expr(expr) if matches!(expr.kind, HirExpressionKind::Conversion { implicit: Some(_), .. }))
    );
    let bad_spread = compile(
        "incipit { sit lista<f64> wide ← [1.0] sit _ xs ← [sparge wide] ∷ lista<f32> nota xs }",
    );
    assert!(
        bad_spread
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArraySpreadElementTypeMismatch)),
        "{:?}",
        bad_spread.diagnostics
    );
}
