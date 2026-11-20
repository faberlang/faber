//! Regression tests for common checking and explicitly selected backend checks.
//!
//! Import trust and common semantic errors survive backend deferral; only an
//! explicit backend may supply target binding, availability, and borrow policy.

use super::{
    CheckDiagnosticsResult, check_diagnostics_for_source, check_diagnostics_for_source_with_backend,
    check_diagnostics_for_source_with_config,
};
use crate::codegen::Target;
use crate::driver::Config;

fn la(source: &str) -> String {
    format!("+++\nlocale = \"la\"\n+++\n{source}")
}

fn check_backend(source: &str, backend: Target) -> CheckDiagnosticsResult {
    check_diagnostics_for_source_with_backend(
        "backend-check.fab",
        source,
        false,
        None,
        None,
        &Config::default(),
        Some(backend),
    )
}

#[test]
fn check_does_not_infer_backend_from_native_import() {
    let python = "importa python \"math\" m";
    let typescript = "importa typescript \"node:fs\" fs";
    for imports in [format!("{python}\n{typescript}"), format!("{typescript}\n{python}")] {
        let source = la(&format!(
            "{imports}\nincipit {{ scribe m.pi\nscribe fs.readFileSync(\"x\", \"utf8\") }}"
        ));
        for target in [Target::HirRust, Target::HirPython, Target::HirTypeScript] {
            let config = Config { target, ..Config::default() };
            let result =
                check_diagnostics_for_source_with_config("common-check.fab", &source, false, None, None, &config);
            assert!(result.success, "{target}: {:?}", result.diagnostics);
            assert!(
                !result
                    .diagnostics
                    .iter()
                    .any(|d| d.issue() == Some("import_target_bound"))
            );
        }
    }
}

#[test]
fn backend_check_preserves_native_import_refusals() {
    let source = la("importa python \"math\" m\nincipit { scribe m.sqrt(2.0) }");
    let python = check_backend(&source, Target::HirPython);
    assert!(python.success, "{:?}", python.diagnostics);
    for (backend, build) in [(Target::HirRust, "rust"), (Target::MirStepper, "interpreter")] {
        let result = check_backend(&source, backend);
        assert!(!result.success, "{:?}", result.diagnostics);
        let refusals: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.code == Some("SEM017") && d.issue() == Some("import_target_bound"))
            .collect();
        assert_eq!(refusals.len(), 1, "{:?}", result.diagnostics);
        for (name, value) in [("target", "python"), ("specifier", "math"), ("build", build)] {
            assert!(
                refusals[0]
                    .args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value)
            );
        }
    }
}

#[test]
fn backend_check_defers_only_target_qualified_availability() {
    for (target, backend) in [
        ("rs", Target::HirRust),
        ("faber", Target::HirFaber),
        ("python", Target::HirPython),
    ] {
        let source = la(&format!(
            "@ nondum {target} \"pending\"\nfunctio later(textus s) → textus {{ redde s }}\nincipit {{ nota later(\"x\") }}"
        ));
        let common = check_diagnostics_for_source("common-check.fab", &source, false);
        assert!(common.success, "{target}: {:?}", common.diagnostics);
        let qualified = check_backend(&source, backend);
        assert!(!qualified.success, "{target}: {:?}", qualified.diagnostics);
        assert!(
            qualified
                .diagnostics
                .iter()
                .any(|d| { d.code == Some("SEM017") && d.issue() == Some("nondum_function_for_target") })
        );
    }
    let source = la("@ nondum \"pending\"\nfunctio later(textus s) → textus\nincipit { nota later(\"x\") }");
    let common = check_diagnostics_for_source("common-check.fab", &source, false);
    assert!(!common.success, "{:?}", common.diagnostics);
    assert!(
        common
            .diagnostics
            .iter()
            .any(|d| { d.code == Some("SEM017") && d.issue() == Some("nondum_function_for_target") })
    );
}

#[test]
fn backend_check_selects_legacy_rust_borrow_policy_explicitly() {
    // A typed function-value call retains its argument borrow only under the
    // legacy Rust policy; common mode checks release it at the call boundary.
    let source = r"fn bl(mut list<int> xs) → void { xs[0] ← 9 }
main {
    mut list<int> a ← [1, 2]
    let _ f ← bl
    f(mut a)
    print a
}";
    for result in [
        check_diagnostics_for_source("common-check.fab", source, false),
        check_backend(source, Target::HirPython),
    ] {
        assert!(result.success, "{:?}", result.diagnostics);
    }
    let rust = check_backend(source, Target::HirRust);
    assert!(!rust.success, "{:?}", rust.diagnostics);
    assert!(
        rust.diagnostics
            .iter()
            .any(|d| { d.code == Some("SEM052") && d.issue() == Some("use_while_mutably_borrowed") })
    );
}

#[test]
fn backend_check_keeps_common_access_errors() {
    let source = r"fn bl(mut list<int> xs) → void { xs[0] ← 9 }
main {
    let list<int> a ← [1, 2]
    bl(mut a)
}";
    let common = check_diagnostics_for_source("common-check.fab", source, false);
    assert!(!common.success, "{:?}", common.diagnostics);
    assert!(
        common
            .diagnostics
            .iter()
            .any(|d| { d.code == Some("SEM020") && d.issue() == Some("mut_argument_not_writable") })
    );

    let aliased = r"fn pair(mut list<int> a, mut list<int> b) → void {
    a[0] ← 1
    b[0] ← 2
}
main {
    mut list<int> xs ← [1, 2]
    pair(mut xs, mut xs)
}";
    let common = check_diagnostics_for_source("common-check.fab", aliased, false);
    assert!(!common.success, "{:?}", common.diagnostics);
    assert!(
        common
            .diagnostics
            .iter()
            .any(|d| { d.code == Some("SEM052") && d.issue() == Some("mutable_borrow_conflict") })
    );
}

#[test]
fn backend_check_defers_resource_capabilities_until_backend_selection() {
    let source = la("incipit { sit sermo s ← ad 'runtime:echo' (1)\nnota s.resource_id(\"Connection\") ⊥ -1\n}");
    let common = check_diagnostics_for_source("common-check.fab", &source, false);
    assert!(common.success, "{:?}", common.diagnostics);
    let python = check_backend(&source, Target::HirPython);
    assert!(!python.success, "{:?}", python.diagnostics);
    assert!(
        python
            .diagnostics
            .iter()
            .any(|d| d.code == Some("SEM011") && d.issue() == Some("sermo_resource_target_unsupported"))
    );
}
