//! Tensor bracket access: a read yields `T` or traps (like a list index);
//! a write is `ponde` sugar.

fn accepts(source: &str) {
    let result = crate::test_support::analyze_source(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}",
        result.diagnostics
    );
}

fn rejects_with_issue(source: &str, issue: &str) {
    let result = crate::test_support::analyze_source(source);
    assert!(
        !result.is_ok(),
        "expected typecheck failure, but source was accepted"
    );
    let diagnostics = result.diagnostics.clone();
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.issue() == Some(issue)),
        "expected a diagnostic with issue `{issue}`, got: {diagnostics:?}"
    );
}

#[test]
fn tensor_bracket_range_rank1_accepts() {
    accepts(
        r"functio lega(tf32[4] t) → tf32[2] {
    sit tf32[2] s ← t[1 ‥ 3]
    redde s
}",
    );
    accepts(
        r"functio lega(tf32[4] t) → tf32[2] {
    sit tf32[2] s ← t[1 … 2]
    redde s
}",
    );
}

#[test]
fn tensor_bracket_slot_negative_range_bounds_rejects() {
    rejects_with_issue(
        r"functio bad(tf32[2, 3] g) → vacuum {
    sit _ slice ← g[[1, -1 ‥ 2]]
    nota slice
}",
        "index_provably_out_of_bounds",
    );
    rejects_with_issue(
        r"functio bad(tf32[2, 3] g) → vacuum {
    sit _ slice ← g[[1, 0 ‥ 3 per -1]]
    nota slice
}",
        "index_provably_out_of_bounds",
    );
}
