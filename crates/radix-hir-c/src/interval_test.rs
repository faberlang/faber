//! Stored interval values: the by-value carrier, its loop walk, methods, and materialization.

use crate::test_support::{emitted, rejected, run_c, run_c_failure};

/// An implied zero-start head stores its ascending member set: a negative end
/// clamps to the empty window at zero and the inclusive flag folds away, so
/// the stored walk — which reads its direction from the stored bounds — never
/// descends. The surface parser refuses implied heads in value positions, so
/// the HIR surgery mirrors the imported-HIR paths that can carry the node.
#[test]
fn stored_implied_ranges_keep_their_ascending_member_set() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirRangeKind, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(
        "fn ending() → int { print \"end\"\n    return -1 }\nmain {\n    let range<int> neg ← 0 ‥ ending()\n    for range neg let i { print i }\n    let range<int> closed ← 0 ‥ ending()\n    for range closed let j { print j }\n}",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(&session, "stored.fab", &source, AnalyzeRequest::default())
        .expect("analyze stored ranges");
    let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
    let mut flip = |statement: &mut radix_hir::HirStatement, inclusive: bool| {
        let S::Local(local) = &mut statement.kind else {
            panic!("local binding")
        };
        let E::Intervallum {
            implied_start,
            kind,
            ..
        } = &mut local.init.as_mut().unwrap().kind
        else {
            panic!("range initializer")
        };
        *implied_start = true;
        *kind = if inclusive {
            HirRangeKind::Inclusive
        } else {
            HirRangeKind::Exclusive
        };
    };
    flip(&mut statements[0], false);
    flip(&mut statements[2], true);
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit stored implied ranges")
        .code;
    // Both ends evaluate once at construction and clamp to the empty window:
    // the walks print nothing, and each side-effecting bound prints once.
    assert_eq!(crate::test_support::run_c_code(&code), "end\nend\n");
    assert!(code.contains("? (int64_t)0 :"), "{code}");
    assert!(code.contains(" >= 0) }"), "{code}");
}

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
    let source = "main {\n    let range<int> wide ← 0 ‥ 100\n    let range<int> narrow ← wide.clamp(10 … 50)\n    print narrow.length()\n    let range<int> base ← 0 … 10\n    let range<int> right ← base.clamp(5 ‥ 15)\n    print right.length()\n    let int max_i64 ← 9223372036854775807\n    let range<int> top ← (0 … max_i64).clamp(max_i64 … max_i64)\n    print top.length()\n}";
    let code = emitted(source);
    assert!(
        code.contains(
            "faber_range_clamp_range(l_wide, (faber_range){ INT64_C(10), INT64_C(50), INT64_C(1), true })"
        ),
        "{code}"
    );
    assert_eq!(run_c(source), "41\n6\n1\n");

    let disjoint = "main {\n    let range<int> left ← 0 ‥ 5\n    let range<int> empty ← left.clamp(5 … 10)\n    print empty.length()\n}";
    let stderr = run_c_failure(disjoint);
    assert!(
        stderr.contains("interval clamp produced an empty interval"),
        "{stderr}"
    );
}

#[test]
fn a_range_scalar_clamp_honors_half_open_and_empty_bounds() {
    let source = "main {\n    let range<int> half ← 5 ‥ 10\n    let range<int> empty ← 5 ‥ 5\n    let int min_i64 ← -9223372036854775807 - 1\n    let range<int> empty_min ← min_i64 ‥ min_i64\n    print half.clamp(10)\n    print half.clamp(3)\n    print empty.clamp(3)\n    print empty_min.clamp(0)\n    print empty_min.clamp(42)\n}";
    assert_eq!(run_c(source), "9\n5\n3\n0\n42\n");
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
