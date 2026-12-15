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

#[test]
fn shape_accepts_inline_shape_literal() {
    accepts(
        r"incipit {
    sit tf32 seed ← vacua
    sit tf32 reshaped ← seed.reshape([2, 2])
    nota reshaped.longitudo()
}",
    );
}

// ── CCI-1: the three common-case intrinsics typecheck ───────────────────
