//! Regression tests for common checking and explicitly selected backend checks.
//!
//! Import trust and common semantic errors survive backend deferral; only an
//! explicit backend may supply target binding, availability, and borrow policy.

use super::{
    CheckDiagnosticsResult, check_diagnostics_for_source,
    check_diagnostics_for_source_with_backend, check_diagnostics_for_source_with_config,
};
use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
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
fn backend_check_checks_test_only_bodies_and_preserves_target() {
    let bad = "+++ faber test\ntest \"bad\" { missing_name() }\n";
    for backend in [None, Some(Target::HirPython)] {
        let result = check_diagnostics_for_source_with_backend(
            "test-only.fab",
            bad,
            false,
            None,
            None,
            &Config::default(),
            backend,
        );
        assert!(!result.success, "{backend:?}: {:?}", result.diagnostics);
        assert!(
            result.diagnostics.iter().any(|d| matches!(
                d.diagnostic_id,
                Some(DiagnosticId::UnknownIdentifier | DiagnosticId::Unresolved)
            )),
            "{:?}",
            result.diagnostics
        );
    }

    let source = "+++ toml\nlocale = \"la\"\n\n+++ faber test\nimporta python \"math\" m\nproba \"target\" {}\n";
    let python = check_backend(source, Target::HirPython);
    assert!(python.success, "{:?}", python.diagnostics);
    let rust = check_backend(source, Target::HirRust);
    assert!(!rust.success, "{:?}", rust.diagnostics);
    assert!(
        rust.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ImportTargetBound)),
        "{:?}",
        rust.diagnostics
    );
}

#[test]
fn check_does_not_infer_backend_from_native_import() {
    let python = "importa python \"math\" m";
    let typescript = "importa typescript \"node:fs\" fs";
    for imports in [
        format!("{python}\n{typescript}"),
        format!("{typescript}\n{python}"),
    ] {
        let source = la(&format!(
            "{imports}\nincipit {{ scribe m.pi\nscribe fs.readFileSync(\"x\", \"utf8\") }}"
        ));
        for target in [Target::HirRust, Target::HirPython, Target::HirTypeScript] {
            let config = Config {
                target,
                ..Config::default()
            };
            let result = check_diagnostics_for_source_with_config(
                "common-check.fab",
                &source,
                false,
                None,
                None,
                &config,
            );
            assert!(result.success, "{target}: {:?}", result.diagnostics);
            assert!(
                !result
                    .diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(DiagnosticId::ImportTargetBound))
            );
        }
    }
}

#[test]
fn backend_check_preserves_native_import_refusals() {
    let source = la("importa python \"math\" m\nincipit { scribe m.sqrt(2.0) }");
    let python = check_backend(&source, Target::HirPython);
    assert!(python.success, "{:?}", python.diagnostics);
    for (backend, build) in [
        (Target::HirRust, "rust"),
        (Target::MirStepper, "interpreter"),
    ] {
        let result = check_backend(&source, backend);
        assert!(!result.success, "{:?}", result.diagnostics);
        let refusals: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::ImportTargetBound))
            .collect();
        assert_eq!(refusals.len(), 1, "{:?}", result.diagnostics);
        for (name, value) in [
            ("target", "python"),
            ("specifier", "math"),
            ("build", build),
        ] {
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
                .any(|d| d.diagnostic_id == Some(DiagnosticId::NondumFunctionForTarget))
        );
    }
    let source =
        la("@ nondum \"pending\"\nfunctio later(textus s) → textus\nincipit { nota later(\"x\") }");
    let common = check_diagnostics_for_source("common-check.fab", &source, false);
    assert!(!common.success, "{:?}", common.diagnostics);
    assert!(
        common
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::NondumFunctionForTarget))
    );
}

#[test]
fn backend_check_selects_legacy_rust_borrow_policy_explicitly() {
    // A typed function-value call retains its argument borrow only under the
    // legacy Rust policy; common mode checks release it at the call boundary.
    let source = r"fn bl(mut list<signed> xs) → void { xs[0] ← 9 }
main {
    mut list<signed> a ← [1, 2]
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
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UseWhileMutablyBorrowed))
    );
}

#[test]
fn backend_check_keeps_common_access_errors() {
    let source = r"fn bl(mut list<signed> xs) → void { xs[0] ← 9 }
main {
    let list<signed> a ← [1, 2]
    bl(mut a)
}";
    let common = check_diagnostics_for_source("common-check.fab", source, false);
    assert!(!common.success, "{:?}", common.diagnostics);
    assert!(
        common
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::MutArgumentNotWritable))
    );

    let aliased = r"fn pair(mut list<signed> a, mut list<signed> b) → void {
    a[0] ← 1
    b[0] ← 2
}
main {
    mut list<signed> xs ← [1, 2]
    pair(mut xs, mut xs)
}";
    let common = check_diagnostics_for_source("common-check.fab", aliased, false);
    assert!(!common.success, "{:?}", common.diagnostics);
    assert!(
        common
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::MutableBorrowConflict))
    );
}

#[test]
fn backend_check_defers_resource_capabilities_until_backend_selection() {
    let source = la(
        "incipit { sit sermo s ← ad 'runtime:echo' (1)\nnota s.resource_id(\"Connection\") ⊥ -1\n}",
    );
    let common = check_diagnostics_for_source("common-check.fab", &source, false);
    assert!(common.success, "{:?}", common.diagnostics);
    let python = check_backend(&source, Target::HirPython);
    assert!(!python.success, "{:?}", python.diagnostics);
    assert!(
        python
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::StreamResourceTargetUnsupported))
    );
}

#[test]
fn explicit_target_bindings_without_target_explicit_do_not_inherit_inactive_stage_roles() {
    let dir = crate::test_support::test_temp_dir("explicit-target-bindings-check");
    let lib = dir.path().join("triga");
    std::fs::create_dir_all(lib.join("src")).expect("create library src");
    std::fs::write(
        lib.join("faber.toml"),
        "[package]\nname = \"triga\"\n[library]\nprovider = \"triga\"\n\
         [paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"wgsl-text\", \"rust\"]\n\
         [target.wgsl-text]\nbindings = \"wgsl-bindings.toml\"\n\
         [target.rust]\nbindings = \"rust-bindings.toml\"\n",
    )
    .expect("write manifest");
    std::fs::write(
        lib.join("wgsl-bindings.toml"),
        "[annotations.\"triga:shader.Vertex\"]\nsymbol = \"vertex\"\n",
    )
    .expect("write wgsl bindings");
    std::fs::write(
        lib.join("rust-bindings.toml"),
        "[annotations.\"triga:shader.Note\"]\nsymbol = \"marker\"\n",
    )
    .expect("write rust bindings");
    std::fs::write(
        lib.join("src/shader.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\n@ annotation { target = fn }\nclass Vertex {\n}\n\n\
         @ public\n@ annotation { target = fn }\nclass Note {\n}\n",
    )
    .expect("write shader contracts");

    let app_path = dir.path().join("app.fab");
    let app_source = "+++\nlocale = \"en\"\n+++\n\nimport from \"triga:shader\"\n\n\
                      @ Vertex\nfn unlit_vertex(signed x) → signed {\n    return x\n}\n";
    std::fs::write(&app_path, app_source).expect("write app");

    struct LibraryHomeGuard(Option<std::path::PathBuf>);
    impl Drop for LibraryHomeGuard {
        fn drop(&mut self) {
            crate::test_support::library_home_test_support::set_thread_library_home(self.0.take());
        }
    }
    let _guard = LibraryHomeGuard(
        crate::test_support::library_home_test_support::set_thread_library_home(Some(
            dir.path().to_path_buf(),
        )),
    );

    // 1. Default config (no explicit target or bindings): target-agnostic check
    //    discovers wgsl-text's `vertex` stage binding and suppresses WARN003.
    let agnostic_config = Config::default();
    let agnostic = check_diagnostics_for_source_with_config(
        &app_path.display().to_string(),
        app_source,
        false,
        None,
        None,
        &agnostic_config,
    );
    assert!(agnostic.success, "{:?}", agnostic.diagnostics);
    assert!(
        !agnostic
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnusedFunction003)),
        "target-agnostic check should recognize wgsl-text stage role: {:?}",
        agnostic.diagnostics
    );

    // 2. Explicit `Config::target_bindings` WITHOUT setting `target_explicit` or
    //    a backend argument: routes absent from explicit `target_bindings` must
    //    NOT inherit wgsl-text's `vertex` stage role and MUST emit WARN003.
    let mut explicit_bindings = crate::driver::TargetBindings::default();
    explicit_bindings
        .annotations
        .insert("triga:shader.Note".to_owned(), "marker".to_owned());
    let explicit_config = Config::default().with_target_bindings(explicit_bindings);
    assert!(!explicit_config.target_explicit);
    let explicit = check_diagnostics_for_source_with_config(
        &app_path.display().to_string(),
        app_source,
        false,
        None,
        None,
        &explicit_config,
    );
    assert!(explicit.success, "{:?}", explicit.diagnostics);
    assert!(
        explicit
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnusedFunction003)),
        "explicit target_bindings omitting Vertex must not inherit wgsl-text stage role: {:?}",
        explicit.diagnostics
    );

    // 3. Direct field mutation on `target_bindings` (without `with_target_bindings`
    //    or `target_explicit`) must behave identically.
    let mut mutated_config = Config::default();
    mutated_config
        .target_bindings
        .functions
        .insert("triga:shader.noop".to_owned(), "noop".to_owned());
    let mutated = check_diagnostics_for_source_with_config(
        &app_path.display().to_string(),
        app_source,
        false,
        None,
        None,
        &mutated_config,
    );
    assert!(mutated.success, "{:?}", mutated.diagnostics);
    assert!(
        mutated
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnusedFunction003)),
        "populated target_bindings omitting Vertex must not inherit wgsl-text stage role: {:?}",
        mutated.diagnostics
    );
}
