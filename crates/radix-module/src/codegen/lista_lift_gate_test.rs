//! Elementwise list forms have target-specific HIR emitters: Go, Python, and
//! TypeScript lower the runner-only rows per element; other HIR-backed targets
//! retain the named `lista_lift_unsupported_on_target_not_yet` refusal. The
//! shared gate leaves the forms available only to targets that own lowering.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::test_support::diagnostic_arg_eq;

const PRELUDE: &str = "sit lista<numerus> a ← [7, 8, 9]
sit lista<numerus> b ← [2, 3, 4]
sit lista<u8> bytes ← [1, 2, 3]
";

/// The shared gate builds through `CodegenError::not_yet`, so the emitted
/// issue carries the gap suffix.
const LISTA_ISSUE: &str = "lista_lift_unsupported_on_target_not_yet";

fn diagnostics(target: Target, body: &str) -> Vec<crate::Diagnostic> {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
    crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default()).diagnostics
}

fn has_lista_lift_gap(found: &[crate::Diagnostic]) -> bool {
    found.iter().any(|diagnostic| {
        diagnostic.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
            && diagnostic_arg_eq(diagnostic, "issue", LISTA_ISSUE)
    })
}

fn rejected_with(target: Target, body: &str) -> bool {
    has_lista_lift_gap(&diagnostics(target, body))
}

const RUNNER_ONLY: &[&str] = &[
    "sit lista<numerus> r ← a % 2",
    "sit lista<numerus> r ← 9 % a",
    "sit lista<fractus> r ← a ÷ 2",
    "sit lista<fractus> r ← a ÷ b",
    "sit lista<numerus> r ← a ⊙ b",
    "sit lista<numerus> r ← a ⊘ b",
    "sit lista<numerus> r ← -a",
    "sit lista<u16> r ← bytes + 300",
    "sit lista<bivalens> r ← a ≺ b",
    "sit lista<bivalens> r ← a ≽ 8",
    "sit lista<bivalens> r ← 3 ≼ a",
];

const KEPT: &[&str] = &[
    "sit lista<numerus> r ← a + b",
    "sit lista<numerus> r ← a - b",
    "sit lista<numerus> r ← a * 2",
    "sit lista<numerus> r ← 2 - a",
    "sit lista<u8> r ← bytes + 1",
];

/// The TypeScript emitter lifts these forms per element on the Array carrier
/// (the gate exempts it alongside Faber and Python), so no form reaches the
/// lift issue. `÷` over integer elements goes through the exact true-division
/// entry rather than the raw `/` operator.
#[cfg(feature = "hir-ts")]
#[test]
fn typescript_lowers_the_runner_only_list_forms() {
    for body in RUNNER_ONLY {
        assert!(!rejected_with(Target::HirTypeScript, body), "`{body}`");
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(Target::HirTypeScript)
                .with_dev_locale_root(),
        );
        let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
        let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
        match result.output {
            Some(crate::Output::TypeScript(output)) => {
                if body.contains('÷') {
                    assert!(output.code.contains("exact.trueDiv"), "`{body}`: {}", output.code);
                }
            }
            _ => panic!("`{body}` refused: {:?}", result.diagnostics),
        }
    }
}

#[cfg(feature = "hir-go")]
#[test]
fn go_lowers_the_runner_only_list_forms() {
    for body in RUNNER_ONLY {
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(Target::HirGo)
                .with_dev_locale_root(),
        );
        let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
        let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
        assert!(result.output.is_some(), "`{body}` refused: {:?}", result.diagnostics);
        assert!(!rejected_with(Target::HirGo, body), "`{body}` reached the list gate");
    }
}

/// The Rust emitter lifts these forms itself (iterator `zip`/`map` over the
/// lanes), so none of them reaches the lift issue.
#[cfg(feature = "hir-rust")]
#[test]
fn rust_emits_the_runner_only_list_forms() {
    for body in RUNNER_ONLY {
        assert!(!rejected_with(Target::HirRust, body), "`{body}`");
    }
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_and_haskell_never_emit_the_runner_only_list_forms() {
    for target in [Target::HirSwift, Target::HirHaskell] {
        for body in RUNNER_ONLY {
            let session = Session::new(
                Config::default()
                    .with_latin_locale()
                    .with_target(target)
                    .with_dev_locale_root(),
            );
            let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
            let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
            assert!(result.output.is_none(), "{target:?} `{body}` emitted code");
        }
    }
}

#[cfg(feature = "hir-python")]
#[test]
fn python_lowers_the_runner_only_list_forms() {
    // The Python emitter owns the elementwise lowering (comprehensions with
    // the runner's equal-length trap), so every gated form emits instead of
    // failing closed; the corpus files list/lift-scalar and
    // list/elementwise-comparison pin the outputs end to end.
    for body in RUNNER_ONLY {
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(Target::HirPython)
                .with_dev_locale_root(),
        );
        let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
        let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
        assert!(result.output.is_some(), "{body} refused: {:?}", result.diagnostics);
    }
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_reemission_keeps_the_runner_only_list_forms() {
    for body in RUNNER_ONLY {
        let found = diagnostics(Target::HirFaber, body);
        assert!(!has_lista_lift_gap(&found), "`{body}`: {found:?}");
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn list_forms_with_their_own_emitters_are_never_gated() {
    for body in KEPT {
        let found = diagnostics(Target::HirRust, body);
        assert!(!has_lista_lift_gap(&found), "`{body}`: {found:?}");
    }
}
