use std::fs;

use radix_module::driver::Config;

use super::{discover_package_tests_parse_only, parse_single_source_for_test_list};
use crate::analyze::{TestDiscoveryScope, analyze_package_for_tests_with_scope};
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
