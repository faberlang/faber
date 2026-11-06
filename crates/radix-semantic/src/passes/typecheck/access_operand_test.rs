//! Regression coverage for structured diagnostic issue arguments on index/access operand type mismatches.
//!
//! These tests prove that text, list, tabula, and unsupported index receivers
//! each emit a targeted issue string rather than a generic type mismatch.

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

// --- tuple receivers through `!` and `?` index segments ---
//
// `t[0]` resolves the element by position. The non-null and optional-chain
// index segments must resolve it the same way, not fall to the error type.

#[test]
fn non_null_index_on_tuple_yields_the_element_type() {
    let result = compile(
        r"functio second(iuncta<numerus, textus> t) → textus {
    sit textus s ← t![1]
    redde s
}",
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn optional_chain_index_on_tuple_yields_the_element_type() {
    let accepted = compile(
        r"functio second(iuncta<numerus, textus> t) → textus ∪ nihil {
    sit textus ∪ nihil s ← t?[1]
    redde s
}",
    );
    assert!(accepted.is_ok(), "diagnostics: {:?}", accepted.diagnostics);
    // The element type is real: a mismatched slot is refused.
    let rejected = compile(
        r"functio wrong(iuncta<numerus, textus> t) → numerus ∪ nihil {
    sit numerus ∪ nihil s ← t?[1]
    redde s
}",
    );
    assert!(
        !rejected.is_ok(),
        "expected a type error, got success: {:?}",
        rejected.diagnostics
    );
}
