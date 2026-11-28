//! Stored interval values: the by-value carrier, its loop walk, methods, and materialization.

use crate::test_support::{emitted, rejected, run_c};

#[test]
fn a_stored_range_local_lowers_to_the_by_value_carrier() {
    let code =
        emitted("main {\n    let range<int> r ← 2 ‥ 5\n    let range<int> closed ← 2 … 5\n}");
    assert!(
        code.contains(
            "const faber_range l_r = (faber_range){ INT64_C(2), INT64_C(5), INT64_C(1), false };"
        ),
        "{code}"
    );
    assert!(
        code.contains(
            "const faber_range l_closed = (faber_range){ INT64_C(2), INT64_C(5), INT64_C(1), true };"
        ),
        "{code}"
    );
}

#[test]
fn a_loop_over_a_stored_range_walks_its_members() {
    let source =
        "main {\n    let range<int> r ← 2 ‥ 5\n    for range r let i {\n        print i\n    }\n}";
    assert_eq!(run_c(source), "2\n3\n4\n");
    let code = emitted(source);
    assert!(code.contains("faber_range faber_v0 = l_r;"), "{code}");
    assert!(
        code.contains(
            "faber_range_advance_i64(faber_r0, (int64_t)faber_v0.end, (int64_t)faber_v0.step, faber_u0, faber_v0.inclusive, &faber_done0)"
        ),
        "{code}"
    );
    // The done flag starts at the start value's non-membership, so a nonempty
    // range enters the body: the exclusive far bound is the advance helper's.
    assert!(
        code.contains(
            "bool faber_done0 = faber_u0 ? (faber_v0.inclusive ? faber_v0.start > faber_v0.end : faber_v0.start >= faber_v0.end)"
        ),
        "{code}"
    );
}

#[test]
fn an_inclusive_stored_range_walks_the_far_bound() {
    let source =
        "main {\n    let range<int> r ← 2 … 5\n    for range r let i {\n        print i\n    }\n}";
    assert_eq!(run_c(source), "2\n3\n4\n5\n");
}

#[test]
fn range_methods_spell_one_helper_over_the_carrier() {
    let code = emitted(
        "main {\n    let range<int> r ← 2 ‥ 5\n    print r.length()\n    print r.contains(3)\n}",
    );
    assert!(code.contains("faber_range_length(l_r)"), "{code}");
    assert!(
        code.contains("faber_range_contains(l_r, INT64_C(3))"),
        "{code}"
    );
    assert_eq!(
        run_c(
            "main {\n    let range<int> r ← 2 ‥ 5\n    print r.length()\n    print r.contains(3)\n}"
        ),
        "3\ntrue\n"
    );
}

#[test]
fn range_algebra_returns_the_optional_carrier_and_coalesce_unwraps() {
    let source = "main {\n    let range<int> a ← 0 ‥ 10\n    let range<int> b ← 5 … 20\n    let range<int> ∪ none both ← a.intersect(b) coalesce 0 ‥ 0\n    print both!.length()\n}";
    let code = emitted(source);
    assert!(code.contains("faber_opt_range"), "{code}");
    assert!(code.contains("faber_range_inter(l_a, l_b)"), "{code}");
    assert_eq!(run_c(source), "5\n");
}

#[test]
fn disjoint_ranges_yield_none_and_coalesce_takes_the_fallback() {
    let source = "main {\n    let range<int> a ← 0 ‥ 10\n    let range<int> far ← 50 … 60\n    let range<int> ∪ none gap ← a.union(far) coalesce 0 ‥ 0\n    print gap!.length()\n}";
    let code = emitted(source);
    assert!(code.contains("faber_range_union(l_a, l_far)"), "{code}");
    assert_eq!(run_c(source), "0\n");
}

#[test]
fn a_range_to_range_clamp_takes_the_target_bounds_and_inclusivity() {
    let source = "main {\n    let range<int> wide ← 0 ‥ 100\n    let range<int> narrow ← wide ↦ 10 … 50\n    print narrow.length()\n}";
    let code = emitted(source);
    assert!(
        code.contains(
            "faber_range_clamp_range(l_wide, (faber_range){ INT64_C(10), INT64_C(50), INT64_C(1), true })"
        ),
        "{code}"
    );
    assert_eq!(run_c(source), "41\n");
}

#[test]
fn a_range_materializes_to_the_list_family_by_walking_the_carrier() {
    let source =
        "main {\n    let list<int> members ← 0 ‥ 5 ↦ list<int>\n    print members.length()\n}";
    assert_eq!(run_c(source), "5\n");
    let code = emitted(source);
    assert!(
        code.contains("faber_list_i64 *list = faber_list_i64_new(faber_a, 0);"),
        "{code}"
    );
    assert!(
        code.contains("faber_list_i64_push(faber_a, list, at);"),
        "{code}"
    );
    assert!(
        code.contains(
            "faber_range_advance_i64(at, faber_t0.end, faber_t0.step, up, faber_t0.inclusive, &done)"
        ),
        "{code}"
    );
}

#[test]
fn a_range_value_outside_the_stored_subset_still_refuses() {
    assert_eq!(
        rejected("main {\n    let range<int> r ← 2 ‥ 5\n    print r\n}"),
        "printing a range value"
    );
    assert_eq!(
        rejected("main {\n    let mut set<range<int>> seen ← empty\n}"),
        "set of ranges"
    );
}

#[test]
fn stored_range_evaluates_bounds_in_source_order_once() {
    let source = "fn first() → int { print 10\n return 3 }\nfn last() → int { print 20\n return 0 }\nmain {\n let range<int> r ← first() ‥ last()\n for range r let i { print i }\n}";
    assert_eq!(run_c(source), "10\n20\n3\n2\n1\n");
}
