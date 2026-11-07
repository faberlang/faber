//! SGR-C1 → size-type Z1: a size parameter reads as a read-only int value.
//!
//! Per the size-type law (Z1 force, `docs/factory/size-type/goal.md`
//! §Proposal): a body-visible size parameter (`size`/`magnitudo`) names a
//! value — safe widening at use, so it reads as an `int` (la `numerus`)
//! anywhere in the body — and assignment to it is rejected. It stays legal
//! in the generic argument slot of `rope_norm<size d>(...)`; a type param `T`
//! still is not a value.

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source(source)
}

fn accepts(source: &str) {
    let result = compile(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

fn rejects_with_issue(source: &str, issue: &str) {
    let result = compile(source);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result.diagnostics.iter().any(|diag| diag
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == issue)),
        "expected diagnostic issue {issue:?}, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn size_param_reads_as_int_value() {
    // Force: `W` reads as an int in the body (safe widening at use).
    accepts(
        r"functio width<magnitudo H, magnitudo W>(tensor<tf32, [H, W]> t) → numerus {
    redde W
}",
    );
    // Read-only: assignment to a size name rejects.
    rejects_with_issue(
        r"functio bad<magnitudo H, magnitudo W>(tensor<tf32, [H, W]> t) → vacuum {
    H ← 1
}",
        "assignment_to_size_param",
    );
    // A type param in value position still gets name_not_value.
    rejects_with_issue(
        r"functio bad<T>(tensor<T, [2]> x) → numerus {
    redde T
}",
        "name_not_value",
    );
}
