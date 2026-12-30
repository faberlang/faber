use std::fs;

use radix_module::driver::Config;

use super::{
    ParsedTestInventory, discover_package_tests_parse_only, parse_single_source_for_test_list,
};
use crate::analyze::{TestDiscoveryScope, analyze_package_for_tests_with_scope};
use crate::test_source_filter::TestSourceFilter;
use crate::test_support::{test_analysis_seams, test_temp_dir};

fn write_test_package_fixture(root: &std::path::Path) {
    fs::create_dir_all(root.join("src")).expect("mkdir src");
    fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "list_probe"
version = "0.1.0"
edition = "balbus"

[library]
provider = "list_probe"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["fhir"]
"#,
    )
    .expect("manifest");
}

#[test]
fn parse_only_list_matches_analyzed_unit_order_and_bypasses_type_errors() {
    let dir = test_temp_dir("parse-list-order");
    write_test_package_fixture(dir.path());
    fs::write(
        dir.join("src/alpha.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
fn helper() → signed {
    return 1
}
+++ faber test
describe "suite" {
    test "first" {
        assert undefined_symbol ≡ 1
    }
    describe "nested" {
        test "second" {
            assert helper() ≡ "wrong type"
        }
    }
}
"#,
    )
    .expect("alpha.fab");
    fs::write(
        dir.join("src/beta.proba"),
        r#"+++ toml
locale = "en"
+++ faber
test "proba case" {
    assert missing_value ≡ 2
}
"#,
    )
    .expect("beta.proba");
    fs::write(
        dir.join("src/inline.fab"),
        r#"+++ toml
locale = "en"
+++ faber
test "inline case" {
    assert unknown_inline ≡ 3
}
"#,
    )
    .expect("inline.fab");

    let inventory = discover_package_tests_parse_only(
        &Config::default(),
        dir.path(),
        None,
        TestDiscoveryScope::PackageWide,
        &test_analysis_seams(),
    )
    .expect("parse-only list must bypass semantic type errors");
    let listed: Vec<_> = inventory
        .units
        .iter()
        .map(|unit| {
            (
                unit.module_segments.clone(),
                unit.path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_owned(),
            )
        })
        .collect();
    assert_eq!(
        listed,
        vec![
            (vec!["alpha_test".to_owned()], "alpha.fab::test".to_owned()),
            (vec!["beta_proba".to_owned()], "beta.proba".to_owned()),
            (vec!["inline".to_owned()], "inline.fab".to_owned()),
        ]
    );
}

#[test]
fn parse_only_list_fails_closed_on_syntax_error_in_test_section() {
    let dir = test_temp_dir("parse-list-syntax-err");
    write_test_package_fixture(dir.path());
    fs::write(
        dir.join("src/broken.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
fn ok() → signed { return 1 }
+++ faber test
test "broken syntax" {
    let signed x ←
}
"#,
    )
    .expect("broken.fab");

    let err = discover_package_tests_parse_only(
        &Config::default(),
        dir.path(),
        None,
        TestDiscoveryScope::PackageWide,
        &test_analysis_seams(),
    )
    .err()
    .expect("syntax error in test section must fail closed");
    assert!(err.iter().any(|d| d.is_error()), "{err:?}");
}

#[test]
fn single_file_scope_ignores_broken_unimported_sibling_and_imported_test_section() {
    let dir = test_temp_dir("single-file-scope");
    write_test_package_fixture(dir.path());
    fs::write(
        dir.join("src/helper.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
fn seven() → signed { return 7 }
+++ faber test
test "helper test must not load" {
    assert 1 ≡ 2
}
"#,
    )
    .expect("helper.fab");
    fs::write(
        dir.join("src/a.fab"),
        r#"+++ toml
locale = "en"
+++ faber
import from "./helper" helper
@ public
fn value() → signed { return helper.seven() }
+++ faber test
test "a ok" {
    assert value() ≡ 7
}
"#,
    )
    .expect("a.fab");
    fs::write(
        dir.join("src/b_broken.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\nfn broken( { \n+++ faber test\ntest \"b\" { assert 1 ≡ 2 }\n",
    )
    .expect("b_broken.fab");

    let analyzed = analyze_package_for_tests_with_scope(
        &Config::default(),
        &dir.path().join("src/a.fab"),
        None,
        TestDiscoveryScope::SingleFile,
        &test_analysis_seams(),
    )
    .expect("single-file scope must ignore unimported broken sibling");
    let mut paths: Vec<_> = analyzed
        .nodes
        .values()
        .filter_map(|u| u.path.file_name()?.to_str().map(str::to_owned))
        .collect();
    paths.sort();
    assert_eq!(
        paths,
        vec![
            "a.fab".to_owned(),
            "a.fab::test".to_owned(),
            "helper.fab".to_owned()
        ]
    );

    let list_inv = discover_package_tests_parse_only(
        &Config::default(),
        &dir.path().join("src/a.fab"),
        None,
        TestDiscoveryScope::SingleFile,
        &test_analysis_seams(),
    )
    .expect("single-file parse-only list");
    assert_eq!(list_inv.units.len(), 2);
}

#[test]
fn parse_single_source_for_test_list_skips_typecheck_and_rejects_syntax_error() {
    let ok = parse_single_source_for_test_list(
        &Config::default().with_latin_locale(),
        "inline.fab",
        r#"proba "t" { adfirma missing_ident ≡ 1 }"#,
        crate::test_support::test_analysis_seams().locale_loader,
    )
    .expect("syntax-valid source must parse even with unknown identifier");
    assert_eq!(ok.program.statements.len(), 1);

    let err = parse_single_source_for_test_list(
        &Config::default().with_latin_locale(),
        "bad.fab",
        r#"proba "t" { sit x ← }"#,
        crate::test_support::test_analysis_seams().locale_loader,
    );
    assert!(err.is_err());
}

#[test]
fn standalone_spec_parse_only_list_ignores_nearby_manifest_and_preserves_physical_line() {
    let dir = test_temp_dir("standalone-no-manifest");
    fs::write(dir.path().join("faber.toml"), "not valid toml = [[[\n").expect("broken manifest");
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
    let seams = crate::analyze::AnalysisSeams {
        locale_loader: test_analysis_seams().locale_loader,
        manifest_validator: |_| Ok(()),
        resolver_for_package: test_analysis_seams().resolver_for_package,
    };
    let spec = crate::discovery::standalone_spec_for_file(&smoke);
    assert!(!spec.manifest_backed);
    assert!(spec.explicit_file_input);
    let inventory = super::discover_package_tests_parse_only_for_spec(
        &Config::default(),
        spec,
        None,
        TestDiscoveryScope::SingleFile,
        &seams,
    )
    .expect("standalone spec must not read nearby faber.toml");
    assert!(
        inventory
            .units
            .iter()
            .any(|unit| unit.path.file_name().and_then(|n| n.to_str()) == Some("smoke.fab::test"))
    );

    let broken = dir.path().join("broken.fab");
    fs::write(
        &broken,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn ok() → i32 { return 1 }\n\n+++ faber test\ntest \"bad\" {\n    let i32 x ←\n}\n",
    )
    .expect("broken.fab");
    let err = super::discover_package_tests_parse_only_for_spec(
        &Config::default(),
        crate::discovery::standalone_spec_for_file(&broken),
        None,
        TestDiscoveryScope::SingleFile,
        &seams,
    )
    .err()
    .expect("syntax error in test section must fail closed");
    assert!(
        err.iter().any(|d| d.is_error() && d.line == Some(11)),
        "expected physical line 11 in broken.fab: {err:?}"
    );
}

fn listed_file_names(inventory: &ParsedTestInventory) -> Vec<String> {
    inventory
        .units
        .iter()
        .map(|unit| {
            unit.path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("")
                .to_owned()
        })
        .collect()
}

fn observed_file_names(
    records: &[(crate::read_observer::Kind, std::path::PathBuf)],
    kind: crate::read_observer::Kind,
) -> std::collections::BTreeSet<String> {
    records
        .iter()
        .filter(|(recorded, _)| *recorded == kind)
        .filter_map(|(_, path)| {
            path.file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
        })
        .collect()
}

fn focused_filter(includes: &[&str]) -> TestSourceFilter {
    TestSourceFilter {
        include: includes
            .iter()
            .map(|include| (*include).to_owned())
            .collect(),
        exclude: Vec::new(),
    }
}

#[test]
fn focused_parse_only_list_skips_excluded_malformed_candidates_in_directory_entry() {
    use crate::read_observer::{Kind, Observer};

    let dir = test_temp_dir("parse-list-focused-dir");
    write_test_package_fixture(dir.path());
    fs::write(
        dir.join("src/focus.proba"),
        "+++ toml\nlocale = \"en\"\n+++ faber\ntest \"focus case\" {\n    assert 1 ≡ 1\n}\n",
    )
    .expect("focus.proba");
    fs::write(
        dir.join("src/other.proba"),
        "+++ toml\nlocale = \"en\"\n+++ faber\ntest \"other case\" {\n    let signed x ←\n}\n",
    )
    .expect("other.proba");
    fs::write(
        dir.join("src/archive.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn archived() → signed { return 1 }\n+++ faber test\ntest \"archived case\" {\n    let signed x ←\n}\n",
    )
    .expect("archive.fab");
    fs::write(
        dir.join("src/colocated.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn colocated_value() → signed { return 2 }\n+++ faber test\ntest \"colocated case\" {\n    assert colocated_value() ≡ 2\n}\n",
    )
    .expect("colocated.fab");
    fs::write(
        dir.join("src/helper.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn helper_value() → signed { return 3 }\n",
    )
    .expect("helper.fab");

    let observer = Observer::install();
    let inventory = discover_package_tests_parse_only(
        &Config::default(),
        dir.path(),
        Some(&focused_filter(&["focus.proba"])),
        TestDiscoveryScope::PackageWide,
        &test_analysis_seams(),
    )
    .expect("focused list must skip excluded malformed candidates");
    let records = observer.collect();
    assert_eq!(listed_file_names(&inventory), vec!["focus.proba"]);
    assert_eq!(
        observed_file_names(&records, Kind::Body),
        std::collections::BTreeSet::from(["focus.proba".to_owned()]),
        "excluded candidates must get zero content reads: {records:?}"
    );
    assert_eq!(
        observed_file_names(&records, Kind::Discovery),
        std::collections::BTreeSet::new(),
        "directory-entry path must not probe contents during enumeration"
    );
    assert_eq!(
        observed_file_names(&records, Kind::Fingerprint),
        std::collections::BTreeSet::new(),
        "parse-only listing must not fingerprint"
    );

    let colocated_only = discover_package_tests_parse_only(
        &Config::default(),
        dir.path(),
        Some(&focused_filter(&["colocated.fab"])),
        TestDiscoveryScope::PackageWide,
        &test_analysis_seams(),
    )
    .expect("selected colocated section must list");
    assert_eq!(
        listed_file_names(&colocated_only),
        vec!["colocated.fab::test"]
    );

    let both = discover_package_tests_parse_only(
        &Config::default(),
        dir.path(),
        Some(&focused_filter(&["focus.proba", "colocated.fab"])),
        TestDiscoveryScope::PackageWide,
        &test_analysis_seams(),
    )
    .expect("selected standalone and colocated roots must list");
    assert_eq!(
        listed_file_names(&both),
        vec!["colocated.fab::test", "focus.proba"]
    );

    for selected in ["other.proba", "archive.fab"] {
        let err = discover_package_tests_parse_only(
            &Config::default(),
            dir.path(),
            Some(&focused_filter(&[selected])),
            TestDiscoveryScope::PackageWide,
            &test_analysis_seams(),
        )
        .err()
        .unwrap_or_else(|| panic!("selected malformed {selected} must fail closed"));
        assert!(err.iter().any(|d| d.is_error()), "{selected}: {err:?}");
    }
}

#[test]
fn focused_parse_only_list_probes_only_selected_fab_in_package_wide_non_directory_entry() {
    use crate::read_observer::{Kind, Observer};

    let dir = test_temp_dir("parse-list-focused-nondir");
    fs::create_dir_all(dir.join("src")).expect("mkdir src");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"list_probe\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("manifest");
    fs::write(
        dir.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn value() → signed { return 1 }\n",
    )
    .expect("main.fab");
    fs::write(
        dir.join("src/colocated.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn colocated_value() → signed { return 2 }\n+++ faber test\ntest \"colocated case\" {\n    assert colocated_value() ≡ 2\n}\n",
    )
    .expect("colocated.fab");
    fs::write(
        dir.join("src/archive.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn archived() → signed { return 1 }\n+++ faber test\ntest \"archived case\" {\n    let signed x ←\n}\n",
    )
    .expect("archive.fab");
    fs::write(
        dir.join("src/other.proba"),
        "+++ toml\nlocale = \"en\"\n+++ faber\ntest \"other case\" {\n    let signed x ←\n}\n",
    )
    .expect("other.proba");

    let observer = Observer::install();
    let inventory = discover_package_tests_parse_only(
        &Config::default(),
        dir.path(),
        Some(&focused_filter(&["colocated.fab"])),
        TestDiscoveryScope::PackageWide,
        &test_analysis_seams(),
    )
    .expect("focused non-directory list must skip excluded malformed candidates");
    let records = observer.collect();
    assert_eq!(listed_file_names(&inventory), vec!["colocated.fab::test"]);
    assert_eq!(
        observed_file_names(&records, Kind::Discovery),
        std::collections::BTreeSet::from(["colocated.fab".to_owned()]),
        "only the selected .fab may be probed for a test section: {records:?}"
    );
    assert_eq!(
        observed_file_names(&records, Kind::Body),
        std::collections::BTreeSet::from(["colocated.fab".to_owned(), "main.fab".to_owned()]),
        "entry root plus selected candidate, never excluded bodies: {records:?}"
    );

    let err = discover_package_tests_parse_only(
        &Config::default(),
        dir.path(),
        Some(&focused_filter(&["archive.fab"])),
        TestDiscoveryScope::PackageWide,
        &test_analysis_seams(),
    )
    .err()
    .expect("selected malformed archive must fail closed");
    assert!(err.iter().any(|d| d.is_error()), "{err:?}");
}
