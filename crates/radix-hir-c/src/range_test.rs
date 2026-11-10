//! Range loops and the output kinds that share a statement position.

use crate::test_support::emitted;

#[test]
fn a_bounded_range_walks_an_int64_counter_from_the_bounds() {
    let code = emitted("main {\n    for range 0‥3 let i {\n        print i\n    }\n}");
    for part in [
        "const faber_i128 faber_a0 = INT64_C(0);",
        "const faber_i128 faber_e0 = INT64_C(3);",
        "for (int64_t faber_r0 = (int64_t)faber_a0; faber_r0 < (int64_t)faber_e0; faber_r0 += 1) {",
        "const int64_t l_i = faber_r0;",
    ] {
        assert!(code.contains(part), "{part:?} missing in {code}");
    }
}

#[test]
fn a_range_with_runtime_i64_bounds_uses_a_checked_native_counter() {
    let code = emitted(
        "main {\n    mut int top ← 3\n    for range 0‥top let i {\n        print i\n    }\n}",
    );
    assert!(
        code.contains("const bool faber_u0 = faber_a0 <= faber_e0;"),
        "{code}"
    );
    assert!(
        code.contains("for (int64_t faber_r0 = (int64_t)faber_a0; !faber_done0 && (faber_u0 ? faber_r0 < (int64_t)faber_e0 : faber_r0 > (int64_t)faber_e0); faber_r0 = faber_range_advance_i64(faber_r0, (int64_t)faber_e0, (int64_t)1, faber_u0, 0, &faber_done0)) {"),
        "{code}"
    );
    assert!(code.contains("const int64_t l_i = faber_r0;"), "{code}");
    assert!(!code.contains("for (faber_i128"), "{code}");
}

#[test]
fn a_dynamic_descending_range_keeps_runtime_direction_and_inclusive_end() {
    let code = emitted(
        "main {\n    mut int high ← 3\n    mut int low ← 0\n    for range high…low let i {\n        print i\n    }\n}",
    );
    assert!(
        code.contains("faber_u0 ? faber_r0 <= (int64_t)faber_e0 : faber_r0 >= (int64_t)faber_e0"),
        "{code}"
    );
    assert!(
        code.contains("faber_range_advance_i64(faber_r0, (int64_t)faber_e0, (int64_t)1, faber_u0, 1, &faber_done0)"),
        "{code}"
    );
}

#[test]
fn a_range_without_complete_i64_facts_keeps_the_exact_counter() {
    let wide = emitted(
        "main {\n    mut u64 top ← 3\n    for range 0‥top let i {\n        print i\n    }\n}",
    );
    assert!(wide.contains("for (faber_i128 faber_r0"), "{wide}");
    assert!(!wide.contains("faber_range_advance_i64"), "{wide}");

    let computed = emitted(
        "fn walk(int n) {\n    for range 1‥n - 1 let i {\n        print i\n    }\n}\nmain {\n    walk(3)\n}",
    );
    assert!(computed.contains("for (faber_i128 faber_r0"), "{computed}");
    assert!(!computed.contains("faber_range_advance_i64"), "{computed}");
}

#[test]
fn an_inclusive_range_compares_with_the_end_included() {
    let code = emitted("main {\n    for range 0…3 let i {\n        print i\n    }\n}");
    assert!(
        code.contains("faber_r0 <= (int64_t)faber_e0; faber_r0 += 1"),
        "{code}"
    );
}

#[test]
fn an_inclusive_walk_to_the_cap_uses_the_checked_native_counter() {
    // The checked update holds at the endpoint instead of overflowing after it.
    let code = emitted("main {\n    for range 0…9223372036854775807 let i {\n    }\n}");
    assert!(code.contains("for (int64_t faber_r0"), "{code}");
    assert!(
        code.contains("faber_range_advance_i64(faber_r0, (int64_t)faber_e0, (int64_t)1, faber_u0, 1, &faber_done0)"),
        "{code}"
    );
}

#[test]
fn a_written_step_aborts_unless_positive() {
    let code = emitted(
        "main {\n    mut int s ← 2\n    for range 0‥9 step s let i {\n        print i\n    }\n}",
    );
    assert!(code.contains("const faber_i128 faber_s0 = l_s;"), "{code}");
    assert!(
        code.contains(
            "if (!(faber_s0 > 0)) { faber_abort_class(\"range step must be positive\", 70); }"
        ),
        "{code}"
    );
    assert!(
        code.contains(
            "faber_range_advance_i64(faber_r0, (int64_t)faber_e0, (int64_t)faber_s0, faber_u0, 0, &faber_done0)"
        ),
        "{code}"
    );
}

#[test]
fn nested_range_clause_is_named_until_nested_lowering_is_added() {
    let source = "main {\n    for range 0‥2, range 0‥3 let i, j {\n        print i, j\n    }\n}";
    let result = crate::test_support::compile_c("case.fab", &crate::test_support::inline(source));
    assert!(
        result.output.is_none(),
        "nested clauses unexpectedly lowered"
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| { diagnostic.issue() == Some("itera_nested_clause_unsupported") }),
        "expected the named nested-clause refusal, got {:?}",
        result.diagnostics
    );
}

#[test]
fn a_list_position_binds_the_loop_index() {
    let code = emitted(
        "main {\n    let list<int> xs ← [5, 6]\n    for from xs at [i] let x {\n        print i, x\n    }\n}",
    );
    assert!(code.contains("const int64_t l_i = faber_i0;"), "{code}");
    assert!(
        code.contains("const int64_t l_x = faber_t0->items[faber_i0];"),
        "{code}"
    );
}

#[test]
fn debug_and_warn_write_to_standard_error() {
    let code = emitted("main {\n    debug \"d\"\n    warn \"w\"\n    print \"p\"\n}");
    assert_eq!(
        code.matches("fprintf(stderr, \"%s\\n\"").count(),
        2,
        "{code}"
    );
    assert!(code.contains("printf(\"%s\\n\", \"p\");"), "{code}");
}

#[test]
fn a_type_alias_is_resolved_not_emitted() {
    let code = emitted("type Count = int\nmain {\n    let Count n ← 3\n    print n\n}");
    assert!(code.contains("const int64_t l_n = INT64_C(3);"), "{code}");
}

#[test]
fn a_lockstep_walk_is_one_index_over_every_source() {
    let code = emitted(
        "main {\n    let list<string> labels ← [\"a\", \"b\"]\n    let list<int> values ← [1, 2]\n    for from labels and values at [i] let label and value {\n        print i, label, value\n    }\n}",
    );
    assert!(
        code.contains("faber_abort_class(\"itera lockstep sources must have equal length\", 70);"),
        "{code}"
    );
    assert!(
        code.contains("const char *const l_label = faber_t0->items[faber_i2];"),
        "{code}"
    );
    assert!(
        code.contains("const int64_t l_value = faber_t1->items[faber_i2];"),
        "{code}"
    );
    assert!(code.contains("const int64_t l_i = faber_i2;"), "{code}");
}
