//! A `+++ faber test` section links its program section as a sibling. When that
//! sibling carries deprecated I/O (`print`), the reserved Norma console joins
//! the link as a library, and its enum metadata must survive the package MIR
//! link exactly as it does when the program section is the entry.

use std::fs;

use radix_module::driver::Config;
use radix_module::hir::HirItemKind;

use super::{TestPackageScope, with_linked_test_package_mir};

const PROGRAM: &str = r#"+++ faber
@ public
fn double(f32 x) → f32 {
    return x * 2.0
}

main {
    print double(1.0)
}

+++ faber test
test "doubles" {
    assert double(1.0) ≡ 2.0
}
"#;

fn write_package(dir: &std::path::Path, main: &str) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "deprecated-console-test-link"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("main.fab"), main).expect("write main.fab");
    dir.to_path_buf()
}

fn link_test_section(package_root: &std::path::Path, config: &Config) -> Result<(), Vec<String>> {
    let mut package = crate::analyze::analyze_package_for_tests(
        config,
        package_root,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .unwrap_or_else(|diagnostics| panic!("analyze package: {diagnostics:?}"));
    let root_path = package_root.join("src").join("main.fab::test");
    let (root_id, _) = package
        .node_by_path(&root_path)
        .expect("main.fab::test is an analyzed node");
    let root_id = root_id.clone();
    let included = package.imports.local_closure(std::iter::once(&root_id));
    package.nodes.retain(|id, _| included.contains(id));
    package.entry = Some(root_id.clone());
    package.roots = vec![root_id];
    let mut functions = Vec::new();
    for unit in package.nodes.values() {
        if !unit.path.to_string_lossy().ends_with("::test") {
            continue;
        }
        for item in &unit.analysis.hir.items {
            if let HirItemKind::Function(function) = &item.kind
                && function.test.is_some()
            {
                functions.push((unit.path.clone(), item.def_id));
            }
        }
    }
    assert!(!functions.is_empty(), "expected one test-section case");
    let scope = TestPackageScope::for_program(&package, functions);
    with_linked_test_package_mir(
        package,
        &scope,
        config,
        &crate::test_support::test_mir_seams(),
        |_validated, function_ids| {
            assert_eq!(function_ids.len(), 1);
        },
    )
    .map_err(|diagnostics| {
        diagnostics
            .iter()
            .map(|diag| format!("{:?}: {:?}", diag.diagnostic_id, diag.issue()))
            .collect()
    })
}

#[test]
fn test_section_links_sibling_program_with_deprecated_print() {
    let dir = crate::test_support::test_temp_dir("deprecated-console-test-link");
    let package_root = write_package(dir.as_ref(), PROGRAM);
    let config = Config::default().with_library_home(package_root.clone());
    link_test_section(&package_root, &config)
        .unwrap_or_else(|diagnostics| panic!("test link failed: {diagnostics:?}"));
}

/// Control: with the program section as the entry, the same deprecated `print`
/// links, because the entry's own analysis knows the console's `IoFault` enum.
#[test]
fn program_entry_with_deprecated_print_links() {
    let dir = crate::test_support::test_temp_dir("deprecated-console-run-path");
    let package_root = write_package(dir.as_ref(), PROGRAM);
    let config = Config::default().with_library_home(package_root.clone());
    let entry = package_root.join("src").join("main.fab");
    super::with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .unwrap_or_else(|diagnostics| panic!("program link failed: {diagnostics:?}"));
}

#[test]
fn selected_test_link_omits_other_test_bodies() {
    let dir = crate::test_support::test_temp_dir("selected-test-link");
    let package_root = write_package(
        dir.as_ref(),
        r#"+++ faber
main {}

+++ faber test
test "first" { assert 1 ≡ 1 }
test "second" { assert 2 ≡ 2 }
test "unselected" { assert 3 ≡ 3 }
"#,
    );
    let config = Config::default().with_library_home(package_root.clone());
    let mut package = crate::analyze::analyze_package_for_tests(
        &config,
        &package_root,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze all test bodies");
    let root_path = package_root.join("src").join("main.fab::test");
    let (root_id, _) = package.node_by_path(&root_path).expect("test section");
    let root_id = root_id.clone();
    package = package.scoped_to_closure(&root_id);
    let unit = package.nodes.get(&root_id).unwrap();
    let tests: Vec<_> = unit
        .analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            function.test.as_ref().map(|test| {
                (
                    unit.analysis.interner.resolve(test.name).to_owned(),
                    item.def_id,
                )
            })
        })
        .collect();
    assert_eq!(tests.len(), 3);
    let selected = tests
        .iter()
        .filter(|(name, _)| name == "first" || name == "second")
        .map(|(_, id)| (root_path.clone(), *id))
        .collect();
    let scope = TestPackageScope::for_program(&package, selected);
    let all_scope = TestPackageScope::for_program(
        &package,
        tests
            .iter()
            .map(|(_, id)| (root_path.clone(), *id))
            .collect(),
    );
    let count = |package, scope: &TestPackageScope| {
        with_linked_test_package_mir(
            package,
            scope,
            &config,
            &crate::test_support::test_mir_seams(),
            |validated, ids| (validated.program().functions.len(), ids.len()),
        )
        .expect("link test bodies")
    };
    let all = count(package.scoped_to_closure(&root_id), &all_scope);
    let selected = count(package, &scope);
    assert_eq!(selected.1, 2);
    assert_eq!(all.1, 3);
    assert_eq!(all.0, selected.0 + 1, "unselected body must not be lowered");
}

#[test]
fn unselected_invalid_test_is_still_type_checked() {
    let dir = crate::test_support::test_temp_dir("invalid-unselected-test");
    let package_root = write_package(
        dir.as_ref(),
        r#"+++ faber
main {}

+++ faber test
test "selected" { assert 1 ≡ 1 }
test "unselected" { assert unknown_value ≡ 3 }
"#,
    );
    let config = Config::default().with_library_home(package_root.clone());
    let errors = crate::analyze::analyze_package_for_tests(
        &config,
        &package_root,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .err()
    .expect("all test bodies must be checked");
    assert!(
        errors.iter().any(|error| error.diagnostic_id
            == Some(radix_module::diagnostics::DiagnosticId::UnknownIdentifier)),
        "{errors:?}"
    );
}

#[test]
fn unselected_unsupported_test_body_is_not_lowered() {
    let dir = crate::test_support::test_temp_dir("unsupported-unselected-test");
    let package_root = write_package(
        dir.as_ref(),
        r#"+++ faber
main {}
+++ faber test
test "first" { assert 1 ≡ 1 }
test "second" { assert 2 ≡ 2 }
test "unselected" {
    let matrix<f32, [2, 3]> m ← [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] ↦ matrix<f32, [2, 3]>
    let any x ← m.invert()
}
"#,
    );
    let config = Config::default().with_library_home(package_root.clone());
    let package = crate::analyze::analyze_package_for_tests(
        &config,
        &package_root,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .unwrap_or_else(|errors| panic!("{errors:?}"));
    let path = package_root.join("src").join("main.fab::test");
    let (root, unit) = package.node_by_path(&path).expect("test section");
    let root = root.clone();
    let tests: Vec<_> = unit
        .analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            function.test.as_ref().map(|test| {
                (
                    unit.analysis.interner.resolve(test.name).to_owned(),
                    item.def_id,
                )
            })
        })
        .collect();
    let package = package.scoped_to_closure(&root);
    let selected = TestPackageScope::for_program(
        &package,
        tests
            .iter()
            .filter(|(name, _)| name != "unselected")
            .map(|(_, id)| (path.clone(), *id))
            .collect(),
    );
    let all = TestPackageScope::for_program(
        &package,
        tests.iter().map(|(_, id)| (path.clone(), *id)).collect(),
    );
    let link = |package, scope: &TestPackageScope| {
        with_linked_test_package_mir(
            package,
            scope,
            &config,
            &crate::test_support::test_mir_seams(),
            |_, ids| ids.len(),
        )
    };
    assert_eq!(
        link(package.scoped_to_closure(&root), &selected).expect("selected tests lower"),
        2
    );
    assert!(
        link(package, &all).is_err(),
        "the unselected body must actually exercise an unsupported lowering"
    );
}
