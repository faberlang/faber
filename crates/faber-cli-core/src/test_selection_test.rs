//! Focused tests for shared test selection predicates and host/device adapter parity.

use crate::test_selection::{
    TestRunOptions, case_matches_options, case_query_matches, focused_cases, path_query_matches,
};
use proba::{ProbaModifierView, TestCase};
use radix::module::hir::DefId;
use radix::module::lexer::Span;
use std::path::Path;

fn case(name: &str, suite: &str, modifiers: Vec<ProbaModifierView>) -> TestCase {
    TestCase {
        def_id: DefId(0),
        name: name.to_owned(),
        suite_path: suite.to_owned(),
        span: Span::new(0, 1),
        modifiers,
    }
}

#[test]
fn path_query_matches_respects_boundaries_and_separators() {
    let path = Path::new("/workspace/pkg/src/nested/math.proba");
    assert!(path_query_matches(
        "/workspace/pkg/src/nested/math.proba",
        path
    ));
    assert!(path_query_matches("src/nested/math.proba", path));
    assert!(path_query_matches(r"src\nested\math.proba", path));
    assert!(path_query_matches("math.proba", path));
    assert!(!path_query_matches("ath.proba", path));
    assert!(!path_query_matches("other/math.proba", path));
    assert!(!path_query_matches("", path));
}

#[test]
fn case_query_matches_handles_exact_and_file_scoped_queries() {
    let target = case("adds", "math", vec![]);
    let unit = Path::new("/workspace/pkg/src/math.proba");

    // Unscoped substring vs exact matching.
    assert!(case_query_matches("add", unit, &target, false));
    assert!(case_query_matches("math/add", unit, &target, false));
    assert!(!case_query_matches("add", unit, &target, true));
    assert!(case_query_matches("adds", unit, &target, true));
    assert!(case_query_matches("math/adds", unit, &target, true));
    assert!(!case_query_matches("missing", unit, &target, false));

    // File-scoped queries require nonempty components and exact case/display equality.
    assert!(case_query_matches(
        "src/math.proba::math/adds",
        unit,
        &target,
        false
    ));
    assert!(case_query_matches("math.proba::adds", unit, &target, false));
    assert!(!case_query_matches("math.proba::add", unit, &target, false));
    assert!(!case_query_matches("::adds", unit, &target, false));
    assert!(!case_query_matches("math.proba::", unit, &target, false));
    assert!(!case_query_matches(
        "other.proba::math/adds",
        unit,
        &target,
        false
    ));
}

#[test]
fn case_matches_options_covers_exact_filters_skips_ignored_and_misses() {
    let regular = case("adds", "math", vec![ProbaModifierView::Tag("fast".into())]);
    let sibling = case("adds_more", "math", vec![]);
    let skipped = case(
        "deferred_add",
        "math",
        vec![ProbaModifierView::Skip("later".into())],
    );
    let unit = Path::new("src/math.proba");

    // Exact query selects only the exact title/display match, not prefix siblings.
    let exact_opts = TestRunOptions {
        filters: vec!["math/adds".to_owned()],
        exact: true,
        ..TestRunOptions::default()
    };
    assert!(case_matches_options(unit, &regular, &exact_opts));
    assert!(!case_matches_options(unit, &sibling, &exact_opts));

    // Source-skipped cases remain eligible for selection (proba handles skip reporting).
    let skip_filter = TestRunOptions {
        filters: vec!["deferred".to_owned()],
        ..TestRunOptions::default()
    };
    assert!(case_matches_options(unit, &skipped, &skip_filter));

    // Filter + skip negation + suites/tags/name AND/OR semantics.
    let combined = TestRunOptions {
        filters: vec!["add".to_owned(), "other".to_owned()],
        skips: vec!["more".to_owned()],
        suites: vec!["unit".to_owned(), "math".to_owned()],
        tags: vec!["slow".to_owned(), "fast".to_owned()],
        name: Some("adds".to_owned()),
        ..TestRunOptions::default()
    };
    assert!(case_matches_options(unit, &regular, &combined));
    assert!(!case_matches_options(unit, &sibling, &combined));
    assert!(!case_matches_options(unit, &skipped, &combined));

    // Complete filter miss rejects every case.
    let miss = TestRunOptions {
        filters: vec!["nonexistent".to_owned()],
        ..TestRunOptions::default()
    };
    assert!(!case_matches_options(unit, &regular, &miss));
    assert!(!case_matches_options(unit, &sibling, &miss));
    assert!(!case_matches_options(unit, &skipped, &miss));
}

#[test]
fn focused_cases_preserves_inventory_order_and_empties_when_unmarked() {
    let first = case("first", "", vec![]);
    let second = case("second", "s", vec![ProbaModifierView::Only]);
    let third = case("third", "s", vec![]);
    let fourth = case(
        "fourth",
        "",
        vec![ProbaModifierView::Tag("t".into()), ProbaModifierView::Only],
    );

    let focused = focused_cases(&[first.clone(), second, third.clone(), fourth]);
    let names: Vec<_> = focused.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["second", "fourth"]);

    assert!(focused_cases(&[first, third]).is_empty());
}
