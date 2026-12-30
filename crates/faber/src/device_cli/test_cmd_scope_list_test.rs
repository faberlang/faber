//! Focused tests for single-file closure scoping and parse-only `--list` in `faber test`.

use super::*;
use radix::program::analyze::TestDiscoveryScope;
use std::fs;
use std::path::Path;

fn write_scoped_package_fixture(root: &Path) {
    fs::create_dir_all(root.join("src/nested")).expect("mkdir src/nested");
    fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "scope_list_probe"
version = "0.1.0"
edition = "balbus"

[library]
provider = "scope_list_probe"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["fhir"]
"#,
    )
    .expect("manifest");
    fs::write(
        root.join("src/helper.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
fn answer() → signed {
    return 42
}
+++ faber test
test "helper section failing test must stay isolated" {
    assert 1 ≡ 2
}
"#,
    )
    .expect("helper.fab");
    fs::write(
        root.join("src/a.fab"),
        r#"+++ toml
locale = "en"
+++ faber
import from "./helper" helper

@ public
fn compute() → signed {
    return helper.answer()
}
+++ faber test
describe "a_suite" {
    test "uses helper" {
        assert compute() ≡ 42
    }

    test "also passes" {
        assert 2 + 2 ≡ 4
    }
}
"#,
    )
    .expect("a.fab");
    fs::write(
        root.join("src/nested/a.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
fn nested() → signed { return 9 }
+++ faber test
test "nested same basename fails" {
    assert 1 ≡ 99
}
"#,
    )
    .expect("nested/a.fab");
    fs::write(
        root.join("src/b.fab"),
        r#"+++ toml
locale = "en"
+++ faber
fn broken_unimported() → signed {
    return missing_symbol_in_sibling
}
+++ faber test
test "b failing" {
    assert 1 ≡ 2
}
"#,
    )
    .expect("b.fab");
}

fn package_config(input: &Path) -> Config {
    let target =
        package::executed_lane_analysis_target(&package::product_locale_base(), input).unwrap();
    let (config, _) = package::config_with_locale(target, input, None, None).unwrap();
    config
}

#[test]
fn single_file_fab_scopes_to_closure_and_ignores_broken_or_failing_siblings() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_scoped_package_fixture(dir.path());
    let a_path = dir.path().join("src/a.fab");
    let config = package_config(&a_path);

    let options = TestRunOptions {
        jobs: 1,
        ..TestRunOptions::default()
    };
    let (report, unmatched, _) = run_package_with_options(
        &config,
        &a_path,
        &options,
        DeviceSessionOptions::default(),
        None,
        false,
        false,
    )
    .expect("single-file run must ignore broken unimported siblings");

    assert!(!unmatched);
    assert_eq!(report.passed(), 2, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
    assert_eq!(report.blocked(), 0, "{report:?}");
    let names: Vec<_> = report.results.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, ["uses helper", "also passes"]);
    assert!(
        report
            .results
            .iter()
            .all(|r| r.unit_path == dir.path().join("src/a.fab::test")),
        "{report:?}"
    );
}

#[test]
fn directory_and_explicit_package_flag_still_run_whole_package() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir_all(dir.path().join("src")).expect("mkdir src");
    fs::write(
        dir.path().join("faber.toml"),
        r#"[package]
name = "whole_pkg_probe"
version = "0.1.0"
edition = "balbus"

[library]
provider = "whole_pkg_probe"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["fhir"]
"#,
    )
    .expect("manifest");
    fs::write(
        dir.path().join("src/a.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn one() → signed { return 1 }\n+++ faber test\ntest \"a ok\" { assert one() ≡ 1 }\n",
    )
    .expect("a.fab");
    fs::write(
        dir.path().join("src/b.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn two() → signed { return 2 }\n+++ faber test\ntest \"b fail\" { assert two() ≡ 99 }\n",
    )
    .expect("b.fab");

    let a_path = dir.path().join("src/a.fab");
    let config = package_config(dir.path());

    // Directory input runs both a.fab and b.fab.
    let (dir_report, _, _) = run_package_with_options(
        &config,
        dir.path(),
        &TestRunOptions {
            jobs: 1,
            ..TestRunOptions::default()
        },
        DeviceSessionOptions::default(),
        None,
        false,
        false,
    )
    .expect("directory run succeeds");
    assert_eq!(dir_report.passed(), 1, "{dir_report:?}");
    assert_eq!(dir_report.failed(), 1, "{dir_report:?}");

    // `--package` (`package_wide: true`) on a file input also runs the whole package.
    let (pkg_flag_report, _, _) = run_package_with_options(
        &config,
        &a_path,
        &TestRunOptions {
            package_wide: true,
            jobs: 1,
            ..TestRunOptions::default()
        },
        DeviceSessionOptions::default(),
        None,
        false,
        false,
    )
    .expect("package-wide run on file succeeds");
    assert_eq!(pkg_flag_report.results, dir_report.results);
    assert_eq!(
        effective_test_scope(&a_path, false),
        TestDiscoveryScope::SingleFile
    );
    assert_eq!(
        effective_test_scope(&a_path, true),
        TestDiscoveryScope::PackageWide
    );
    assert_eq!(
        effective_test_scope(dir.path(), false),
        TestDiscoveryScope::PackageWide
    );
}

#[test]
fn list_mode_matches_full_analysis_output_with_filters_and_bypasses_semantics() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir_all(dir.path().join("src")).expect("mkdir src");
    fs::write(
        dir.path().join("faber.toml"),
        r#"[package]
name = "list_parity_probe"
version = "0.1.0"
edition = "balbus"

[library]
provider = "list_parity_probe"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["fhir"]
"#,
    )
    .expect("manifest");
    fs::write(
        dir.path().join("src/math.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
fn add(signed a, signed b) → signed { return a + b }
+++ faber test
describe "arith" {
    test "adds" { assert add(1, 2) ≡ 3 }
    test "adds negative" { assert add(-1, 2) ≡ 1 }
    describe "edge" {
        test "zero" { assert add(0, 0) ≡ 0 }
    }
}
test "standalone" { assert true }
"#,
    )
    .expect("math.fab");
    fs::write(
        dir.path().join("src/other.proba"),
        r#"+++ toml
locale = "en"
+++ faber
test "other ok" { assert 1 ≡ 1 }
"#,
    )
    .expect("other.proba");

    let config = package_config(dir.path());
    let analyzed = package::analyze_package_for_tests(&config, dir.path(), None)
        .expect("clean fixture analyzes");

    for options in [
        TestRunOptions {
            list: true,
            ..TestRunOptions::default()
        },
        TestRunOptions {
            list: true,
            filters: vec!["adds".to_owned()],
            ..TestRunOptions::default()
        },
        TestRunOptions {
            list: true,
            filters: vec!["arith/adds".to_owned()],
            exact: true,
            ..TestRunOptions::default()
        },
        TestRunOptions {
            list: true,
            filters: vec!["arith".to_owned()],
            skips: vec!["negative".to_owned()],
            ..TestRunOptions::default()
        },
        TestRunOptions {
            list: true,
            suites: vec!["arith/edge".to_owned()],
            ..TestRunOptions::default()
        },
    ] {
        let (list_report_out, _, _) = run_package_with_options(
            &config,
            dir.path(),
            &options,
            DeviceSessionOptions::default(),
            None,
            false,
            false,
        )
        .expect("parse-only list");
        let list_keys: Vec<_> = list_report_out.results.iter().map(result_key).collect();

        let mut expected_keys = Vec::new();
        for unit in analyzed.nodes.values() {
            let all_cases = inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
            for case in all_cases {
                if case_matches_options(&unit.path, &case, &options) {
                    let row = CaseResult::reported(
                        unit.path.clone(),
                        case.name,
                        case.suite_path,
                        CaseOutcome::Skipped {
                            reason: "listed; not executed".to_owned(),
                        },
                    );
                    expected_keys.push(result_key(&row));
                }
            }
        }
        assert_eq!(list_keys, expected_keys, "options={options:?}");
    }

    // Now inject a semantic/type error into `math.fab`'s test section: `--list` must still
    // succeed and enumerate the exact same keys without running typechecking.
    fs::write(
        dir.path().join("src/math.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
fn add(signed a, signed b) → signed { return a + b }
+++ faber test
describe "arith" {
    test "adds" { assert nonexistent_symbol ≡ 3 }
    test "adds negative" { assert add(-1, "bad") ≡ 1 }
    describe "edge" {
        test "zero" { assert add(0, 0) ≡ 0 }
    }
}
test "standalone" { assert true }
"#,
    )
    .expect("math.fab with type errors");

    let (sem_bypassed, _, _) = run_package_with_options(
        &config,
        dir.path(),
        &TestRunOptions {
            list: true,
            ..TestRunOptions::default()
        },
        DeviceSessionOptions::default(),
        None,
        false,
        false,
    )
    .expect("parse-only --list must bypass semantic type errors");
    let keys: Vec<_> = sem_bypassed.results.iter().map(result_key).collect();
    assert_eq!(
        keys,
        vec![
            format!(
                "{}::arith/adds",
                dir.path().join("src/math.fab::test").display()
            ),
            format!(
                "{}::arith/adds negative",
                dir.path().join("src/math.fab::test").display()
            ),
            format!(
                "{}::arith/edge/zero",
                dir.path().join("src/math.fab::test").display()
            ),
            format!(
                "{}::standalone",
                dir.path().join("src/math.fab::test").display()
            ),
            format!("{}::other ok", dir.path().join("src/other.proba").display()),
        ]
    );
}

#[test]
fn list_mode_fails_closed_on_syntax_errors_and_bypasses_semantics_in_no_package_mode() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir_all(dir.path().join("src")).expect("mkdir src");
    fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"list_syntax_err\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[library]\nprovider = \"list_syntax_err\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n",
    )
    .expect("manifest");
    fs::write(
        dir.path().join("src/broken.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber test\ntest \"broken\" {\n    let signed x ←\n}\n",
    )
    .expect("broken.fab");

    let config = package_config(dir.path());
    let err = run_package_with_options(
        &config,
        dir.path(),
        &TestRunOptions {
            list: true,
            ..TestRunOptions::default()
        },
        DeviceSessionOptions::default(),
        None,
        false,
        false,
    )
    .expect_err("syntax error in test section must fail closed in --list");
    assert!(err.status != 0);

    // `--no-package --list` (`run_source_with_options` with `list: true`) also bypasses semantics
    // and fails closed on syntax errors.
    let session = Session::new(Config::default().with_latin_locale());
    let (report, _) = run_source_with_options(
        &session,
        "single.fab",
        r#"proba "ok" { adfirma missing_ident ≡ 1 }"#,
        &TestRunOptions {
            list: true,
            ..TestRunOptions::default()
        },
        DeviceSessionOptions::default(),
        false,
        false,
    )
    .expect("single-source --list bypasses semantic errors");
    assert_eq!(report.results.len(), 1);
    assert_eq!(report.results[0].name, "ok");

    let syntax_err = run_source_with_options(
        &session,
        "bad.fab",
        r#"proba "bad" { sit x ← }"#,
        &TestRunOptions {
            list: true,
            ..TestRunOptions::default()
        },
        DeviceSessionOptions::default(),
        false,
        false,
    );
    assert!(matches!(syntax_err, Err(SourceRunError::Frontend(_))));
}

#[test]
fn no_package_file_route_discovers_co_located_test_section_without_manifest() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::write(dir.path().join("faber.toml"), "invalid = [[[\n").expect("broken manifest");
    fs::write(dir.path().join("sibling_broken.fab"), "fn broken( {\n").expect("broken sibling");

    let smoke = dir.path().join("smoke.fab");
    fs::write(
        &smoke,
        r#"+++ toml
locale = "en"

+++ faber
@ public
fn twice(i32 n) → i32 {
    return n + n
}

+++ faber test
test "doubled" {
    assert twice(3) ≡ 6
}
"#,
    )
    .expect("smoke.fab");

    let (config, _) =
        package::no_package_config_with_locale(radix::module::codegen::Target::MirClif, None, None)
            .expect("no-package config");
    let (listed, _) = run_no_package_file_with_options(
        &config,
        &smoke,
        &TestRunOptions {
            list: true,
            jobs: 1,
            ..TestRunOptions::default()
        },
        DeviceSessionOptions::default(),
        false,
        false,
    )
    .expect("no-package --list succeeds");
    assert_eq!(listed.results.len(), 1, "{listed:?}");
    assert_eq!(listed.results[0].name, "doubled");
    assert_eq!(
        listed.results[0].unit_path,
        dir.path().join("smoke.fab::test")
    );

    let (passed, _) = run_no_package_file_with_options(
        &config,
        &smoke,
        &TestRunOptions {
            jobs: 1,
            ..TestRunOptions::default()
        },
        DeviceSessionOptions::default(),
        false,
        false,
    )
    .expect("no-package execute succeeds");
    assert_eq!(passed.passed(), 1, "{passed:?}");
    assert_eq!(passed.failed(), 0, "{passed:?}");

    let testless = dir.path().join("testless.fab");
    fs::write(
        &testless,
        "+++ toml\nlocale = \"en\"\n+++ faber\nfn f() → i32 { return 1 }\n",
    )
    .expect("testless.fab");
    let (empty, _) = run_no_package_file_with_options(
        &config,
        &testless,
        &TestRunOptions {
            jobs: 1,
            ..TestRunOptions::default()
        },
        DeviceSessionOptions::default(),
        false,
        false,
    )
    .expect("testless returns empty");
    assert!(empty.results.is_empty(), "{empty:?}");
}
