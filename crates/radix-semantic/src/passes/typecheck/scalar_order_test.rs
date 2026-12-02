//! Typecheck acceptance and rejection probes for scalar `textus`/`ascii` ordering (Seam B-lite).

use radix_diagnostics::DiagnosticArg;

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn rejects_with_issue(result: &crate::SemanticResult, issue: &str) {
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.args == vec![DiagnosticArg::new("issue", issue)]),
        "expected diagnostic issue {issue:?}, got: {:?}",
        result.diagnostics
    );
}

// D1.6: whole-string order on `textus` is code-point order.

#[test]
fn text_to_integer_relational_rejects() {
    rejects_with_issue(
        &compile("incipit { si \"abc\" ≽ 1 { nota \"bad\" } }"),
        "numeric_operands_required",
    );
}

#[test]
fn slice_binding_mixed_ascii_order_rejects() {
    // WHY: `s.sectio(0, 1)` types as a whole `textus` cord, and the runner has
    // no `textus`/`ascii` comparison row; the mixed pair is refused here rather
    // than passing the checker and aborting at run.
    rejects_with_issue(
        &compile(
            r#"
incipit {
    sit textus s ← "az"
    sit textus c ← s.sectio(0, 1) ⊥ ""
    si c ≽ 'a' { nota "ok" }
}
"#,
        ),
        "numeric_operands_required",
    );
}

#[test]
fn string_literal_vs_ascii_literal_order_rejects() {
    rejects_with_issue(
        &compile("incipit { si \"a\" ≺ 'b' { nota \"bad\" } }"),
        "numeric_operands_required",
    );
}

#[test]
fn unary_text_predicate_closure_scalar_order_rejects_without_interval_context() {
    // WHY: scalar closure marking is limited to retenta/expurgata interval helpers
    // (DEFER-047), not every `(textus) → bivalens` parameter.
    rejects_with_issue(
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
        "numeric_operands_required",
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
    rejects_with_issue(&result, "interval_bound_single_scalar");
    assert!(result.diagnostics.iter().any(|diag| {
        diag.args == vec![DiagnosticArg::new("issue", "interval_bound_single_scalar")]
    }));
}

// English-canonical chorda names (keep_if/keep_between/drop_if/drop_between)
// must receive the same single-scalar text markings as the Latin names.

#[test]
fn en_interval_helper_rejects_multi_scalar_bounds() {
    rejects_with_issue(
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
        "interval_bound_single_scalar",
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
    rejects_with_issue(&result, "bounded_ascii_requires_explicit_text_conversion");
    assert!(result.diagnostics.iter().any(|diag| {
        diag.args == vec![DiagnosticArg::new("issue", "interval_bound_single_scalar")]
    }));
}

#[test]
fn en_predicate_helper_closure_mixed_ascii_order_rejects() {
    // WHY: the predicate parameter is marked single-scalar text for the checker,
    // but the helper passes it a one-scalar `textus` slice, and the runner has
    // no `textus`/`ascii` ordering row.
    rejects_with_issue(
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
        "numeric_operands_required",
    );
}

// SEM011 / BB-2: char literals are BoundedAscii{1}. Relational compare is
// code-point order for char pairs; a `textus` cord never orders against a
// single `ascii` char, however short the cord is.

#[test]
fn char_to_multi_char_string_relational_rejects() {
    rejects_with_issue(
        &compile("incipit { si 'a' ≽ \"hello\" { nota \"bad\" } }"),
        "numeric_operands_required",
    );
}

#[test]
fn char_to_single_char_string_order_rejects() {
    // FLIPPED (F9): `'a'` is `BoundedAscii{1}` and `"x"` is a whole `textus`
    // cord; the runner has no `textus`/`ascii` ordering row, so the mixed pair
    // is refused at check instead of aborting at run.
    rejects_with_issue(
        &compile("incipit { si 'a' ≽ \"x\" { nota \"bad\" } }"),
        "numeric_operands_required",
    );
}

#[test]
fn integer_to_char_relational_rejects() {
    rejects_with_issue(
        &compile("incipit { si 1 ≽ 'a' { nota \"bad\" } }"),
        "numeric_operands_required",
    );
}

#[test]
fn char_to_integer_relational_rejects() {
    rejects_with_issue(
        &compile("incipit { si 'a' ≽ 1 { nota \"bad\" } }"),
        "numeric_operands_required",
    );
}
