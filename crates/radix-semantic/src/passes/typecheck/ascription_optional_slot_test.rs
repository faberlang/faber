//! Regression coverage for need: a `∷` ascription on a literal with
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
  sit lista<numerus ∪ nihil> xs ← [nulla, "x"] ∷ lista<numerus ∪ nihil>
  nota xs
}"#,
    ));
}

// Need: an ascribed JSON-object literal is typed against the map the
// way a declaration cell types it.

#[test]
fn ascribed_list_of_json_maps_with_wrong_value_rejects() {
    rejects(&compile(
        r#"incipit {
  sit _ l ← [{"a": "x"}] ∷ lista<tabula<textus, numerus>>
  nota l
}"#,
    ));
}
