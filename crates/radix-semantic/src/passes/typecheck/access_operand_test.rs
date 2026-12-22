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
fn optional_chain_index_on_tuple_yields_the_element_type() {
    let accepted = compile(
        r"functio second(iuncta<signatus, textus> t) → textus ∪ nihil {
    sit textus ∪ nihil s ← t?[1]
    redde s
}",
    );
    assert!(accepted.is_ok(), "diagnostics: {:?}", accepted.diagnostics);
    // The element type is real: a mismatched slot is refused.
    let rejected = compile(
        r"functio wrong(iuncta<signatus, textus> t) → signatus ∪ nihil {
    sit signatus ∪ nihil s ← t?[1]
    redde s
}",
    );
    assert!(
        !rejected.is_ok(),
        "expected a type error, got success: {:?}",
        rejected.diagnostics
    );
}

#[test]
fn payload_variant_requires_constructor() {
    for source in [
        "discretio Porta { PortaNumerus { signatus signatus } } incipit { sit _ x ← Porta.PortaNumerus }",
        "discretio Porta { PortaNumerus { signatus signatus } } incipit { sit _ x ← PortaNumerus }",
        "discretio Porta { @ commune
 signatus n
 Prima } incipit { sit _ x ← Porta.Prima }",
    ] {
        let result = compile(source);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{source}: {errors:?}");
        assert_eq!(
            crate::semantic_spec(errors[0].kind).code,
            "SEM011",
            "{source}: {errors:?}"
        );
        assert_eq!(
            errors[0].issue(),
            Some("payload_variant_requires_constructor")
        );
    }
}
