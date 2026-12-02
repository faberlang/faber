//! Loop shape rule (need, ruling O1): inside a loop over the local
//! `X`, a method call on `X` that changes its shape or order is rejected with
//! `loop_collection_shape_change`; a bracket store on `X` is accepted.
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use crate::test_support;

const ISSUE: &str = "loop_collection_shape_change";

// The sinking contract's method form is surfaced as `sink` in English and
// canonical `immerge` in Latin; both lower to the same registry row, so the
// loop shape rule must see the append no matter which word the source uses.
fn analyze_en(source: &str) -> test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    test_support::analyze_source_with_config(source, config)
}

fn rejects_en(source: &str) {
    let result = analyze_en(source);
    assert!(
        result.diagnostics.iter().any(|d| d.is_error()
            && (d).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LoopCollectionShapeChange)),
        "expected {ISSUE:?}, got: {:?}",
        result.diagnostics
    );
}

fn accepts_en(source: &str) {
    let result = analyze_en(source);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::error::SemanticError::is_error),
        "expected no error, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn sink_method_in_loop_over_same_list_is_rejected() {
    rejects_en(
        "main {\n    mut list<int> xs ← [1, 2, 3]\n    for from xs let x {\n        xs.sink(x)\n    }\n}",
    );
}

#[test]
fn sink_method_in_loop_over_same_set_is_rejected() {
    rejects_en(
        "main {\n    mut set<int> ys ← []\n    for from ys let x {\n        ys.sink(x)\n    }\n}",
    );
}

#[test]
fn sink_method_on_a_different_collection_in_loop_is_accepted() {
    accepts_en(
        "main {\n    mut list<int> xs ← [1, 2, 3]\n    mut list<int> ys ← []\n    for from xs let x {\n        ys.sink(x)\n    }\n}",
    );
}
