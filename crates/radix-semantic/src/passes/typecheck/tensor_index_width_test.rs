//! DEFER-064: tensor index intrinsics accept integer-width index lists.
//!
//! `accipe` / `ponde` (and the other `NumerusArray` slots `forma` / `crea` /
//! `structa`) accept integer lists that fit the runtime `i64` boundary, so
//! GPU/KIR source can pass `lista<u32>` index vectors without a bare-`numerus`
//! detour. `u64` and non-integer lists are rejected with a deliberate
//! diagnostic.

fn accepts(source: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}",
        result.diagnostics
    );
}

fn rejects_with_issue(source: &str, issue: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected typecheck failure, but source was accepted"
    );
    let diagnostics = result.diagnostics.clone();
    assert!(
        diagnostics.iter().any(|diagnostic| diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == issue)),
        "expected a diagnostic issue `{issue}`, got: {diagnostics:?}"
    );
}

#[test]
fn forma_accepts_inline_shape_literal() {
    accepts(
        r"incipit {
    sit tf32 seed ← vacua
    sit tf32 reshaped ← seed.forma([2, 2])
    nota reshaped.longitudo()
}",
    );
}

// ── CCI-1: the three common-case intrinsics typecheck ───────────────────

/// The ids extent travels into the result: `[n, D]` with `n` read from the
/// ids tensor, so a mismatched declared row count is a shape error.
#[test]
fn gather_result_rows_are_the_ids_extent() {
    accepts(
        r"functio select(tf32[4, 3] table, tensor<u32, [2]> ids) → tf32[2, 3] {
    sit tensor<f32, [2, 3]> out ← table.gather(ids)
    redde out
}",
    );
    rejects_with_issue(
        r"functio select(tf32[4, 3] table, tensor<u32, [2]> ids) → tf32[3, 3] {
    redde table.gather(ids)
}",
        "incompatible_tensor_index",
    );
}

/// A `lista` of ids is no longer a gather operand (rule 12.3: an unbounded
/// collection is not a kernel buffer).
#[test]
fn gather_rejects_list_id_arguments() {
    rejects_with_issue(
        r"functio select(tf32[4, 3] table, lista<u32> ids) → tf32[4, 3] {
    redde table.gather(ids)
}",
        "argument_type_mismatch",
    );
    rejects_with_issue(
        r"functio select(tf32[4, 3] table) → tf32[4, 3] {
    redde table.gather([3, 0, 2, 0])
}",
        "argument_type_mismatch",
    );
}

#[test]
fn gather_rejects_wrong_element_or_rank_ids() {
    rejects_with_issue(
        r"functio select(tf32[4, 3] table, tensor<i32, [2]> ids) → tf32[2, 3] {
    redde table.gather(ids)
}",
        "argument_type_mismatch",
    );
    rejects_with_issue(
        r"functio select(tf32[4, 3] table, tensor<u32, [2, 1]> ids) → tf32[2, 3] {
    redde table.gather(ids)
}",
        "argument_type_mismatch",
    );
}
