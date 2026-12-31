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

#[cfg(feature = "device-runtime")]
mod adapter_parity {
    use crate::device_cli::test_cmd::DeviceSessionOptions;
    use crate::package;
    use crate::test_selection::TestRunOptions;
    use radix::program::test_source_filter::TestSourceFilter;
    use std::fs;
    use std::path::Path;

    fn write_manifest(root: &Path, name: &str) {
        fs::create_dir_all(root.join("src")).expect("mkdir src");
        fs::write(
            root.join("faber.toml"),
            format!(
                "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[library]\nprovider = \"{name}\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n"
            ),
        )
        .expect("write manifest");
    }

    fn package_config(root: &Path) -> radix::module::driver::Config {
        let target = package::executed_lane_analysis_target(&package::product_locale_base(), root)
            .expect("analysis target");
        let (config, _) = package::config_with_locale(target, root, None, None).expect("config");
        config
    }

    fn selected_keys(report: &proba::ProbaReport) -> Vec<String> {
        report
            .results
            .iter()
            .map(|r| format!("{}::{}", r.unit_path.display(), r.display_path()))
            .collect()
    }

    fn assert_adapters_agree(
        config: &radix::module::driver::Config,
        root: &Path,
        options: &TestRunOptions,
        filter: Option<&TestSourceFilter>,
        include_ignored: bool,
        focused: bool,
        expected_unmatched: bool,
    ) -> Vec<String> {
        let (host_report, host_unmatched, _) = crate::commands::test::run_package_with_options(
            config,
            root,
            options,
            filter,
            include_ignored,
            focused,
        )
        .expect("host adapter succeeds");
        let (device_report, device_unmatched, _) =
            crate::device_cli::test_cmd::run_package_with_options(
                config,
                root,
                options,
                DeviceSessionOptions::default(),
                filter,
                include_ignored,
                focused,
            )
            .expect("device adapter succeeds");

        assert_eq!(host_unmatched, expected_unmatched);
        assert_eq!(device_unmatched, expected_unmatched);
        let host_keys = selected_keys(&host_report);
        let device_keys = selected_keys(&device_report);
        assert_eq!(
            host_keys, device_keys,
            "adapters diverged for options={options:?} filter={filter:?} include_ignored={include_ignored} focused={focused}"
        );
        host_keys
    }

    #[test]
    fn host_and_device_adapters_select_identical_names_and_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        write_manifest(root, "selection_parity");

        fs::write(
            root.join("src/alpha.proba"),
            r#"+++ toml
locale = "en"
+++ faber
describe "math" {
    test "adds" tag "fast" { assert 1 + 1 ≡ 2 }
    test "adds_more" { assert 2 + 2 ≡ 4 }
    test "skipped_math" skip "later" { assert 1 ≡ 2 }
}
"#,
        )
        .expect("alpha.proba");
        fs::write(
            root.join("src/beta.proba"),
            r#"+++ toml
locale = "en"
+++ faber
test "beta_root" { assert true }
describe "io" {
    test "reads" { assert true }
}
"#,
        )
        .expect("beta.proba");
        fs::write(
            root.join("src/excluded.proba"),
            r#"+++ toml
locale = "en"
+++ faber
test "should_exclude" { assert true }
"#,
        )
        .expect("excluded.proba");

        let config = package_config(root);
        let rel = |keys: Vec<String>| -> Vec<String> {
            let prefix = format!("{}/", root.display());
            keys.into_iter()
                .map(|k| k.strip_prefix(&prefix).unwrap_or(&k).to_owned())
                .collect()
        };

        // 1. Unfiltered listing preserves full inventory order.
        let list_all = TestRunOptions {
            list: true,
            ..TestRunOptions::default()
        };
        assert_eq!(
            rel(assert_adapters_agree(
                &config, root, &list_all, None, false, false, false
            )),
            [
                "src/alpha.proba::math/adds",
                "src/alpha.proba::math/adds_more",
                "src/alpha.proba::math/skipped_math",
                "src/beta.proba::beta_root",
                "src/beta.proba::io/reads",
                "src/excluded.proba::should_exclude",
            ]
        );

        // 2. Include and exclude source path filters (relative to `src/`, plus unmatched include).
        let include_exclude = TestSourceFilter {
            include: vec!["*.proba".to_owned()],
            exclude: vec!["*excluded*".to_owned()],
        };
        assert_eq!(
            rel(assert_adapters_agree(
                &config,
                root,
                &list_all,
                Some(&include_exclude),
                false,
                false,
                false,
            )),
            [
                "src/alpha.proba::math/adds",
                "src/alpha.proba::math/adds_more",
                "src/alpha.proba::math/skipped_math",
                "src/beta.proba::beta_root",
                "src/beta.proba::io/reads",
            ]
        );
        let unmatched = TestSourceFilter {
            include: vec!["src/does_not_exist.proba".to_owned()],
            exclude: vec![],
        };
        assert!(
            assert_adapters_agree(
                &config,
                root,
                &list_all,
                Some(&unmatched),
                false,
                false,
                true,
            )
            .is_empty()
        );

        // 3. Exact query vs substring query and skip negation.
        let exact_match = TestRunOptions {
            list: true,
            filters: vec!["math/adds".to_owned()],
            exact: true,
            ..TestRunOptions::default()
        };
        assert_eq!(
            rel(assert_adapters_agree(
                &config,
                root,
                &exact_match,
                None,
                false,
                false,
                false,
            )),
            ["src/alpha.proba::math/adds"]
        );
        let file_scoped = TestRunOptions {
            list: true,
            filters: vec!["src/alpha.proba::adds_more".to_owned()],
            exact: false,
            ..TestRunOptions::default()
        };
        assert_eq!(
            rel(assert_adapters_agree(
                &config,
                root,
                &file_scoped,
                None,
                false,
                false,
                false,
            )),
            ["src/alpha.proba::math/adds_more"]
        );
        let with_skip = TestRunOptions {
            list: true,
            filters: vec!["add".to_owned()],
            skips: vec!["more".to_owned()],
            ..TestRunOptions::default()
        };
        assert_eq!(
            rel(assert_adapters_agree(
                &config, root, &with_skip, None, false, false, false,
            )),
            ["src/alpha.proba::math/adds"]
        );

        // 4. Ignored/skipped case retained identically with include_ignored false and true.
        let tag_filter = TestRunOptions {
            list: true,
            filters: vec!["skipped_math".to_owned()],
            ..TestRunOptions::default()
        };
        for include_ignored in [false, true] {
            assert_eq!(
                rel(assert_adapters_agree(
                    &config,
                    root,
                    &tag_filter,
                    None,
                    include_ignored,
                    false,
                    false,
                )),
                ["src/alpha.proba::math/skipped_math"]
            );
        }

        // 5. Explicit focused=true with no `only` marks selects nothing.
        assert!(
            assert_adapters_agree(&config, root, &list_all, None, false, true, false).is_empty()
        );

        // 6. Filter miss selects nothing.
        let miss = TestRunOptions {
            list: true,
            filters: vec!["no_such_case".to_owned()],
            ..TestRunOptions::default()
        };
        assert!(assert_adapters_agree(&config, root, &miss, None, false, false, false).is_empty());

        // 7. Auto-focus (`only`) across multiple units selects only focused cases in order.
        let focus_dir = tempfile::tempdir().expect("focus tempdir");
        let focus_root = focus_dir.path();
        write_manifest(focus_root, "focus_parity");
        fs::write(
            focus_root.join("src/a.proba"),
            "+++ toml\nlocale = \"en\"\n+++ faber\ntest \"unfocused_a\" { assert true }\ntest \"focused_a\" only { assert true }\n",
        )
        .expect("a.proba");
        fs::write(
            focus_root.join("src/b.proba"),
            "+++ toml\nlocale = \"en\"\n+++ faber\ntest \"unfocused_b\" { assert true }\n",
        )
        .expect("b.proba");
        let focus_config = package_config(focus_root);
        let focus_prefix = format!("{}/", focus_root.display());
        let focus_keys: Vec<String> = assert_adapters_agree(
            &focus_config,
            focus_root,
            &list_all,
            None,
            false,
            false,
            false,
        )
        .into_iter()
        .map(|k| k.strip_prefix(&focus_prefix).unwrap_or(&k).to_owned())
        .collect();
        assert_eq!(focus_keys, ["src/a.proba::focused_a"]);

        // 8. Non-list execution agrees on skipped + passing cases across include_ignored.
        let run_opts = TestRunOptions {
            jobs: 1,
            filters: vec!["adds".to_owned(), "skipped_math".to_owned()],
            ..TestRunOptions::default()
        };
        for include_ignored in [false, true] {
            assert_eq!(
                rel(assert_adapters_agree(
                    &config,
                    root,
                    &run_opts,
                    None,
                    include_ignored,
                    false,
                    false,
                )),
                [
                    "src/alpha.proba::math/adds",
                    "src/alpha.proba::math/adds_more",
                    "src/alpha.proba::math/skipped_math",
                ]
            );
        }
    }
}
