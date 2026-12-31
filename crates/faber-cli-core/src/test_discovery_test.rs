//! Focused tests for shared test discovery, scoping, parse-only listing, and `#3166` control.

use crate::package;
use crate::test_discovery::{
    collect_listed_inventory_report, effective_test_scope, list_package_with_options,
    merge_in_memory_test_section, run_no_package_file_with_options, unmatched_include_filter,
};
use crate::test_report::result_key;
use crate::test_selection::TestRunOptions;
use proba::ProbaReport;
use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix::program::analyze::TestDiscoveryScope;
use radix::program::test_source_filter::TestSourceFilter;
use std::cell::Cell;
use std::fs;
use std::path::{Path, PathBuf};

fn no_package_config() -> Config {
    let (config, _) =
        package::no_package_config_with_locale(Target::MirClif, None, None).expect("config");
    config
}

fn package_config(input: &Path) -> Config {
    let target =
        package::executed_lane_analysis_target(&package::product_locale_base(), input).unwrap();
    let (config, _) = package::config_with_locale(target, input, None, None).unwrap();
    config
}

#[test]
fn effective_test_scope_distinguishes_file_flag_directory_and_manifest() {
    let dir = tempfile::tempdir().expect("tempdir");
    let manifest = dir.path().join("faber.toml");
    let file = dir.path().join("unit.fab");
    fs::write(&manifest, "").expect("manifest");
    fs::write(&file, "").expect("file");

    assert_eq!(
        effective_test_scope(&file, false),
        TestDiscoveryScope::SingleFile
    );
    assert_eq!(
        effective_test_scope(&file, true),
        TestDiscoveryScope::PackageWide
    );
    assert_eq!(
        effective_test_scope(dir.path(), false),
        TestDiscoveryScope::PackageWide
    );
    assert_eq!(
        effective_test_scope(&manifest, false),
        TestDiscoveryScope::PackageWide
    );
}

#[test]
fn merge_in_memory_test_section_merges_only_when_test_section_present() {
    let without_section = "+++ toml\nlocale = \"en\"\n+++ faber\nfn f() → i32 { return 1 }\n";
    assert!(merge_in_memory_test_section(without_section).is_none());

    let with_frontmatter = "+++ toml\nlocale = \"en\"\n+++ faber\nfn twice(i32 n) → i32 { return n + n }\n+++ faber test\ntest \"t\" { assert twice(2) ≡ 4 }";
    let merged = merge_in_memory_test_section(with_frontmatter).expect("merged source");
    assert!(merged.starts_with("+++ toml\nlocale = \"en\"\n\n+++ faber\n"));
    assert!(merged.contains("fn twice(i32 n) → i32 { return n + n }\n\n"));
    assert!(merged.ends_with("test \"t\" { assert twice(2) ≡ 4 }\n"));
}

#[test]
fn no_package_list_uses_3166_control_without_analyzing_or_starting_session() {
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
    assert missing_symbol_ignored_by_list ≡ 6
}
"#,
    )
    .expect("smoke.fab");

    let config = no_package_config();
    let analyze_called = Cell::new(false);
    let (listed, _) = run_no_package_file_with_options(
        &config,
        &smoke,
        &TestRunOptions {
            list: true,
            jobs: 1,
            ..TestRunOptions::default()
        },
        false,
        |diags| format!("diags: {}", diags.len()),
        |_pkg, _scope| {
            analyze_called.set(true);
            Err("listing must not analyze or start a device session".to_owned())
        },
    )
    .expect("parse-only --no-package --list succeeds on #3166 control");

    assert!(
        !analyze_called.get(),
        "listing must never invoke run_analyzed / device session setup"
    );
    assert_eq!(listed.results.len(), 1, "{listed:?}");
    assert_eq!(listed.results[0].name, "doubled");
    assert_eq!(
        listed.results[0].unit_path,
        dir.path().join("smoke.fab::test")
    );

    // Non-list mode delegates with TestDiscoveryScope::SingleFile.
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
    .expect("valid smoke.fab");

    let observed_scope = Cell::new(None);
    let _ = run_no_package_file_with_options(
        &config,
        &smoke,
        &TestRunOptions {
            jobs: 1,
            ..TestRunOptions::default()
        },
        false,
        |diags| format!("diags: {}", diags.len()),
        |_pkg, scope| {
            observed_scope.set(Some(scope));
            Ok((
                ProbaReport::default(),
                false,
                crate::test_report::RunMetadata::default(),
            ))
        },
    )
    .expect("non-list delegates analyzed program");
    assert_eq!(observed_scope.get(), Some(TestDiscoveryScope::SingleFile));
}

#[test]
fn package_list_scopes_closure_ignores_broken_sibling_and_honors_package_flag() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir_all(dir.path().join("src")).expect("mkdir src");
    fs::write(
        dir.path().join("faber.toml"),
        r#"[package]
name = "discovery_pkg_probe"
version = "0.1.0"
edition = "balbus"

[library]
provider = "discovery_pkg_probe"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["fhir"]
"#,
    )
    .expect("manifest");
    fs::write(
        dir.path().join("src/helper.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn value() → signed { return 42 }\n",
    )
    .expect("helper.fab");
    let a_path = dir.path().join("src/a.fab");
    fs::write(
        &a_path,
        r#"+++ toml
locale = "en"
+++ faber
import from "./helper" helper

@ public
fn compute() → signed { return helper.value() }
+++ faber test
test "uses helper" {
    assert nonexistent_in_list ≡ 42
}
"#,
    )
    .expect("a.fab");
    fs::write(
        dir.path().join("src/sibling_broken.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\nfn broken( {\n",
    )
    .expect("sibling_broken.fab");

    let config = package_config(&a_path);
    let (single_listed, unmatched, _) = list_package_with_options(
        &config,
        &a_path,
        &TestRunOptions {
            list: true,
            ..TestRunOptions::default()
        },
        None,
        false,
    )
    .expect("single-file --list must ignore broken unimported sibling");
    assert!(!unmatched);
    assert_eq!(single_listed.results.len(), 1);
    assert_eq!(
        result_key(&single_listed.results[0]),
        format!(
            "{}::uses helper",
            dir.path().join("src/a.fab::test").display()
        )
    );

    // Fix the sibling with a co-located test section so package-wide listing sees both units.
    fs::write(
        dir.path().join("src/sibling_broken.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\nfn ok() → signed { return 1 }\n+++ faber test\ntest \"sibling case\" { assert ok() ≡ 1 }\n",
    )
    .expect("sibling fixed");
    let (pkg_listed, unmatched, _) = list_package_with_options(
        &config,
        &a_path,
        &TestRunOptions {
            list: true,
            package_wide: true,
            ..TestRunOptions::default()
        },
        None,
        false,
    )
    .expect("package-wide --list succeeds");
    assert!(!unmatched);
    let names: Vec<_> = pkg_listed.results.iter().map(|r| r.name.as_str()).collect();
    assert!(names.contains(&"uses helper"), "{names:?}");
    assert!(names.contains(&"sibling case"), "{names:?}");

    // Unmatched --include against a package directory must not widen to inline .fab tests.
    let filter = TestSourceFilter {
        include: vec!["zzz-no-match".to_owned()],
        exclude: Vec::new(),
    };
    let (empty, unmatched, _) = list_package_with_options(
        &config,
        dir.path(),
        &TestRunOptions {
            list: true,
            ..TestRunOptions::default()
        },
        Some(&filter),
        false,
    )
    .expect("unmatched include returns empty");
    assert!(unmatched);
    assert!(empty.results.is_empty());

    // Direct helper check for unmatched_include_filter and collect_listed_inventory_report.
    assert!(unmatched_include_filter(
        &["nope".to_owned()],
        [PathBuf::from("src/a.fab")]
    ));
    let inventory = package::discover_package_tests_parse_only(
        &config,
        dir.path(),
        Some(&filter),
        TestDiscoveryScope::PackageWide,
    )
    .expect("parse-only inventory");
    let (direct_empty, direct_unmatched, _) = collect_listed_inventory_report(
        &inventory,
        &TestRunOptions::default(),
        Some(&filter),
        false,
    );
    assert!(direct_unmatched);
    assert!(direct_empty.results.is_empty());
}
