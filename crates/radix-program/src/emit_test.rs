//! Emission assembly tests (RP4, moved from faber's `compile_test.rs` Rust
//! cases). Each test drives the full package emission path through explicit
//! test seams — no ambient locale, manifest, or library-home reads.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::Config;

use super::*;
use crate::test_support::test_analysis_seams;

/// Minimal emission seams for the package emission tests.
fn test_seams() -> EmissionSeams {
    EmissionSeams {
        analysis: test_analysis_seams(),
    }
}

#[test]
fn package_emission_cannot_ignore_an_evm_contract_requirement() {
    let dir = crate::test_support::test_temp_dir("package-contract-environment");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ contract { target = "evm" }
class Arithmetic {
    @ public
    fn add(signed a, signed b) → signed { return a + b }
}
main { print 7 }
"#,
    )
    .expect("write source");
    let result = compile_package(
        &Config::default().with_target(Target::HirRust),
        &entry,
        &test_seams(),
    );
    assert!(result.output.is_none());
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::ContractTargetMismatch)
        }),
        "{:?}",
        result.diagnostics
    );
}

/// Dispatch-completing stand-ins for the plan-gate sweep: product emitters are
/// faber-side seams, so the sweep replaces them with trivial successes to prove
/// each target dispatches to assembly (and never reports the removed pending
/// issue) without linking product codegen.
fn dispatch_probe_seams() -> EmissionSeams {
    EmissionSeams {
        analysis: test_analysis_seams(),
    }
}

fn temp_dir(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = std::env::temp_dir().join(format!("radix-program-emit-{label}-{nonce}"));
    fs::create_dir_all(&path).expect("create temp dir");
    path
}

#[test]
fn compile_package_swift_without_feature_reports_unavailable() {
    let dir = temp_dir("swift-disabled");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"swift-disabled\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");
    let config = Config::default().with_target(Target::HirSwift);
    let result = compile_package(&config, &dir, &test_seams());
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|d| {
        d.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
            && d.issue() == Some("package_target_unavailable")
    }));
}

#[test]
fn compile_package_deny_warnings_suppresses_output_after_promotion() {
    let dir = temp_dir("package-deny-warnings");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "package-deny-warnings"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { let signed unused ← 1 }\n").expect("write entry");

    let config = Config::default()
        .with_diagnostic_policy(radix_module::driver::DiagnosticPolicy::deny_warnings());
    let result = compile_package(&config, &dir, &test_seams());

    assert!(
        result.output.is_none(),
        "promoted package warnings must stop generated output"
    );
    assert!(
        result.diagnostics.iter().any(Diagnostic::is_error),
        "expected at least one promoted warning diagnostic"
    );
}

#[test]
fn compile_package_honors_manifest_diagnostics_and_cli_override() {
    let dir = temp_dir("package-manifest-diagnostics");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "package-manifest-diagnostics"

[paths]
source = "src"
entry = "main.fab"

[diagnostics]
W0010 = "deny"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { let signed unused ← 1 }\n").expect("write entry");

    // Without CLI overrides, manifest `[diagnostics] W0010 = "deny"` promotes W0010 to error.
    let denied = compile_package(&Config::default(), &dir, &test_seams());
    assert!(
        denied.output.is_none(),
        "manifest deny rule must stop generated output: {:?}",
        denied.diagnostics
    );
    assert!(
        denied.diagnostics.iter().any(|diag| {
            diag.diagnostic_id == Some(DiagnosticId::WarnUnusedVariable001) && diag.is_error()
        }),
        "expected promoted W0010 from manifest [diagnostics]: {:?}",
        denied.diagnostics
    );

    // CLI `--allow W0010` overrides manifest `[diagnostics] W0010 = "deny"`.
    let allowed = compile_package(
        &Config::default().with_diagnostic_policy(
            radix_module::driver::DiagnosticPolicy::default().with_allow("W0010"),
        ),
        &dir,
        &test_seams(),
    );
    assert!(
        !allowed
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::WarnUnusedVariable001)),
        "CLI --allow W0010 must override manifest deny rule: {:?}",
        allowed.diagnostics
    );
    assert!(
        !allowed.diagnostics.iter().any(Diagnostic::is_error),
        "CLI override should leave no errors: {:?}",
        allowed.diagnostics
    );
}

#[test]
fn compile_package_rust_targets_plan_go_and_python() {
    // Target-neutral planning parity: the Rust emission entry must reject
    // non-HIR package targets through the same plan gates the dispatcher
    // applies (unsupported targets are rejected; Go and TypeScript dispatch to
    // product seams, python assembles compiler-side, and haskell declines by
    // name through the plan gate, proven by its own test below).
    let dir = temp_dir("plan-gates");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "plan-gates"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");

    let unsupported = compile_package(
        &Config::default().with_target(Target::HirFaber),
        &dir,
        &test_seams(),
    );
    assert!(
        unsupported
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::PackageTargetUnsupported)),
        "expected PackageTargetUnsupported, got {:?}",
        unsupported
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn no_target_reports_package_target_assembly_pending() {
    // The pending branch is gone: every non-Rust target either dispatches to
    // its assembly or declines through the plan gate.
    let dir = temp_dir("pending-gone");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "pending-gone"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");
    let targets = [
        Target::HirGo,
        Target::HirTypeScript,
        Target::HirC,
        Target::HirSwift,
        Target::HirPython,
    ];
    for target in targets {
        let result = compile_package(
            &Config::default().with_target(target),
            &dir,
            &dispatch_probe_seams(),
        );
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|diag| diag.issue() == Some("package_target_assembly_pending")),
            "{target} must not report package_target_assembly_pending, got {:?}",
            result
                .diagnostics
                .iter()
                .map(|diag| (diag.diagnostic_id, diag.issue()))
                .collect::<Vec<_>>()
        );
    }
}

/// A package-shaped clif compile retains analysis warnings in the accepted
/// `CompileResult`: a lone entry importing `norma:console` routes
/// through the package-MIR emitter, and `faber run --target clif-jit` renders
/// these diagnostics on stderr after a clean exit. The corpus case
/// `behavior/deprecated-io/console-out-discarded` pins the rendered W0066.
#[cfg(feature = "mir-clif")]
#[test]
fn clif_package_compile_retains_discarded_pure_expression_warnings() {
    let dir = temp_dir("clif-package-discarded-warning");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out \"hi\"\n    console.out ⇇ \"sink\\n\"\n    console.print(\"print\")\n}\n",
    )
    .expect("write entry");
    let library_home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let seams = crate::test_support::test_mir_seams();
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_library_home(library_home);
    let result = compile_package_clif_with_arguments(&config, &entry, &seams, &[]);

    assert!(
        result.output.is_some(),
        "accepted compile: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(Diagnostic::is_error),
        "warnings must stay non-error: {:?}",
        result.diagnostics
    );
    let discarded: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::DiscardedPureExpression))
        .collect();
    assert_eq!(
        discarded.len(),
        2,
        "the bare `console.out` and the bare `\"hi\"` statement must both warn: {:?}",
        result.diagnostics
    );

    // The forms W0066 recommends check clean, so an accepted compile without
    // discarded statements carries no retained diagnostics.
    let clean = dir.join("clean.fab");
    fs::write(
        &clean,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"sink\\n\"\n    console.print(\"print\")\n}\n",
    )
    .expect("write clean entry");
    let clean_result = compile_package_clif_with_arguments(&config, &clean, &seams, &[]);
    assert!(
        clean_result.output.is_some(),
        "accepted clean compile: {:?}",
        clean_result.diagnostics
    );
    assert!(
        clean_result.diagnostics.is_empty(),
        "no discarded statements means no retained diagnostics: {:?}",
        clean_result.diagnostics
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn compile_package_wasm_reports_external_plugin_unavailable() {
    let dir = temp_dir("wasm-external-plugin");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"wasm-external-plugin\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { let signed x ← 1 }\n").expect("write entry");

    let config = Config::default().with_target(Target::MirWasm);
    let result = compile_package(&config, &dir, &test_seams());
    assert!(result.output.is_none());
    let unavailable = result
        .diagnostics
        .iter()
        .find(|d| {
            d.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
                && d.issue() == Some("package_target_unavailable")
        })
        .unwrap_or_else(|| {
            panic!(
                "expected package_target_unavailable for MirWasm: {:?}",
                result.diagnostics
            )
        });
    assert!(
        unavailable
            .args
            .iter()
            .any(|arg| arg.name == "plugin" && arg.value == "faber-emit-wasm"),
        "expected faber-emit-wasm plugin arg in refusal: {:?}",
        unavailable.args
    );
    assert!(
        unavailable
            .args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "wasm-text"),
        "expected wasm-text target arg in refusal: {:?}",
        unavailable.args
    );
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "mir-clif")]
#[test]
fn clif_retention_fixtures_compile() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_library_home(root.join("../../native"));
    let seams = crate::test_support::test_mir_seams();
    for name in ["empty", "arithmetic", "console", "unused", "live"] {
        let path = root
            .join("src/retention_fixtures")
            .join(format!("{name}.fab"));
        let result = compile_package_clif(&config, &path, &seams);
        assert!(
            !result.diagnostics.iter().any(Diagnostic::is_error),
            "{name}: {:?}",
            result.diagnostics
        );
        assert!(
            matches!(result.output, Some(radix_module::Output::ClifObject(_))),
            "{name}: {:?}",
            result.diagnostics
        );
    }
}
