//! Typecheck acceptance and rejection probes for scalar `textus`/`ascii` ordering (Seam B-lite).

use radix_diagnostics::DiagnosticId;

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn rejects_with_id(result: &crate::SemanticResult, id: DiagnosticId) {
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
        "expected diagnostic {id:?} ({}), got: {:?}",
        id.code(),
        result.diagnostics
    );
}

// D1.6: whole-string order on `textus` is code-point order.

#[test]
fn text_to_integer_relational_rejects() {
    rejects_with_id(
        &compile("incipit { si \"abc\" ≽ 1 { nota \"bad\" } }"),
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn slice_binding_mixed_ascii_order_rejects() {
    // WHY: `s.sectio(0, 1)` types as a whole `textus` cord, and the runner has
    // no `textus`/`ascii` comparison row; the mixed pair is refused here rather
    // than passing the checker and aborting at run.
    rejects_with_id(
        &compile(
            r#"
incipit {
    sit textus s ← "az"
    sit textus c ← s.sectio(0, 1) ⊥ ""
    si c ≽ 'a' { nota "ok" }
}
"#,
        ),
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn string_literal_vs_ascii_literal_order_rejects() {
    rejects_with_id(
        &compile("incipit { si \"a\" ≺ 'b' { nota \"bad\" } }"),
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn unary_text_predicate_closure_scalar_order_rejects_without_interval_context() {
    // WHY: scalar closure marking is limited to retenta/expurgata interval helpers
    // (DEFER-047), not every `(textus) → bivalens` parameter.
    rejects_with_id(
        &compile(
            r#"
functio keep(textus s, (textus) → bivalens pred) → textus {
    redde s
}

incipit {
    sit textus out ← keep("abc", textus c ∴ c ≽ 'a' aut c ≼ 'z')
}
"#,
        ),
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn interval_helper_rejects_multi_scalar_bounds() {
    let result = compile(
        r#"
functio retenta(textus s, textus infimum sponte, textus supremum sponte) → textus {
    redde s
}

incipit {
    nota retenta("hello", "ab", "z")
}
"#,
    );
    rejects_with_id(&result, DiagnosticId::IntervalBoundSingleScalar);
}

// English-canonical chorda names (keep_if/keep_between/drop_if/drop_between)
// must receive the same single-scalar text markings as the Latin names.

#[test]
fn en_interval_helper_rejects_multi_scalar_bounds() {
    rejects_with_id(
        &compile(
            r#"
functio keep_between(textus s, textus infimum sponte, textus supremum sponte) → textus {
    redde s
}

incipit {
    nota keep_between("hello", "ab", "z")
}
"#,
        ),
        DiagnosticId::IntervalBoundSingleScalar,
    );
}

#[test]
fn interval_helper_rejects_multi_char_bounded_ascii_bound() {
    let result = compile(
        r#"
functio retenta(textus s, textus infimum sponte, textus supremum sponte) → textus {
    redde s
}

functio go(ascii<magnitudo 8> bound) {
    nota retenta("hello", bound, 'z')
}
"#,
    );
    rejects_with_id(
        &result,
        DiagnosticId::BoundedAsciiRequiresExplicitTextConversion,
    );
    rejects_with_id(&result, DiagnosticId::IntervalBoundSingleScalar);
}

#[test]
fn en_predicate_helper_closure_mixed_ascii_order_rejects() {
    // WHY: the predicate parameter is marked single-scalar text for the checker,
    // but the helper passes it a one-scalar `textus` slice, and the runner has
    // no `textus`/`ascii` ordering row.
    rejects_with_id(
        &compile(
            r#"
functio keep_if(textus s, (textus) → bivalens pred) → textus {
    redde s
}

incipit {
    sit textus out ← keep_if("abc", textus c ∴ c ≽ 'a' aut c ≼ 'z')
}
"#,
        ),
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

// SEM011 / BB-2: char literals are BoundedAscii{1}. Relational compare is
// code-point order for char pairs; a `textus` cord never orders against a
// single `ascii` char, however short the cord is.

#[test]
fn char_to_multi_char_string_relational_rejects() {
    rejects_with_id(
        &compile("incipit { si 'a' ≽ \"hello\" { nota \"bad\" } }"),
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn char_to_single_char_string_order_rejects() {
    // FLIPPED (F9): `'a'` is `BoundedAscii{1}` and `"x"` is a whole `textus`
    // cord; the runner has no `textus`/`ascii` ordering row, so the mixed pair
    // is refused at check instead of aborting at run.
    rejects_with_id(
        &compile("incipit { si 'a' ≽ \"x\" { nota \"bad\" } }"),
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn integer_to_char_relational_rejects() {
    rejects_with_id(
        &compile("incipit { si 1 ≽ 'a' { nota \"bad\" } }"),
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn char_to_integer_relational_rejects() {
    rejects_with_id(
        &compile("incipit { si 'a' ≽ 1 { nota \"bad\" } }"),
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}
