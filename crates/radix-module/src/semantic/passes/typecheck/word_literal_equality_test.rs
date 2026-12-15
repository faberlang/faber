#![cfg(feature = "private-tests")]
//! prior work (operator ruling 2026-10-02): under `≡` an untyped constant
//! adopts the type of a policy cell (`saturating`, `wrapping`, `trapping`),
//! exactly as it does beside the bare width. Integer operands compare by value
//! across widths and store policies.

use crate::driver::AnalyzeRequest;
use crate::{Config, Diagnostic};

fn english(source: &str) -> Vec<Diagnostic> {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load");
    let session = crate::driver::Session::new(Config::new().with_locale_pack(pack));
    match crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) {
        Ok(unit) => unit.diagnostics,
        Err(diagnostics) => diagnostics,
    }
}

fn errors(diagnostics: &[Diagnostic]) -> Vec<&Diagnostic> {
    diagnostics.iter().filter(|d| d.is_error()).collect()
}

fn assert_accepts(source: &str) {
    let diagnostics = english(source);
    assert!(
        errors(&diagnostics).is_empty(),
        "expected accept, got: {diagnostics:?}\n{source}"
    );
}

#[test]
fn integer_policy_cells_compare_against_a_literal_under_exact_equality() {
    for cell in [
        "u8",
        "saturating<u8>",
        "wrapping<u8>",
        "trapping<u8>",
        "saturating<i32>",
        "wrapping<i32>",
    ] {
        for body in ["x ≡ 250", "250 ≡ x", "x ≢ 250", "250 ≢ x"] {
            assert_accepts(&format!("fn probe({cell} x) → bool {{\n    return {body}\n}}\n"));
        }
    }
}

#[test]
fn float_policy_cells_compare_against_a_literal_under_exact_equality() {
    for cell in ["f64", "saturating<f64>", "trapping<f64>", "trapping<f32>"] {
        for body in ["x ≡ 2.5", "2.5 ≡ x", "x ≢ 2.5"] {
            assert_accepts(&format!("fn probe({cell} x) → bool {{\n    return {body}\n}}\n"));
        }
    }
}

#[test]
fn typed_integer_operands_compare_by_exact_value() {
    assert_accepts("fn probe(saturating<u8> x, u8 y) → bool {\n    return x ≡ y\n}\n");
    assert_accepts("fn probe(wrapping<u8> x, wrapping<u16> y) → bool {\n    return x ≡ y\n}\n");
    assert_accepts("fn probe(wrapping<u8> x, saturating<u8> y) → bool {\n    return x ≡ y\n}\n");
    assert_accepts("fn probe(trapping<u8, 0 ‥ 200> x, u8 y) → bool {\n    return x ≡ y\n}\n");
}

#[test]
fn integer_exact_equality_corpus_typechecks() {
    let corpus = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/store-policy/integer-exact-equality/main.fab"
    ));
    let source = corpus
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    assert_accepts(source);
}
