//! Elementwise list forms have target-specific HIR emitters: Go, Python, and
//! TypeScript lower the runner-only rows per element; other HIR-backed targets
//! retain the named `lista_lift_unsupported_on_target_not_yet` refusal. The
//! shared gate leaves the forms available only to targets that own lowering.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::test_support::diagnostic_arg_eq;

const PRELUDE: &str = "sit lista<signatus> a ← [7, 8, 9]
sit lista<signatus> b ← [2, 3, 4]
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
    "sit lista<signatus> r ← a % 2",
    "sit lista<signatus> r ← 9 % a",
    "sit lista<fractus> r ← a ÷ 2",
    "sit lista<fractus> r ← a ÷ b",
    "sit lista<signatus> r ← a ⊙ b",
    "sit lista<signatus> r ← a ⊘ b",
    "sit lista<signatus> r ← -a",
    "sit lista<u16> r ← bytes + 300",
    "sit lista<bivalens> r ← a ≺ b",
    "sit lista<bivalens> r ← a ≽ 8",
    "sit lista<bivalens> r ← 3 ≼ a",
];

const KEPT: &[&str] = &[
    "sit lista<signatus> r ← a + b",
    "sit lista<signatus> r ← a - b",
    "sit lista<signatus> r ← a * 2",
    "sit lista<signatus> r ← 2 - a",
    "sit lista<u8> r ← bytes + 1",
];

#[cfg(feature = "hir-faber")]
#[test]
fn faber_reemission_keeps_the_runner_only_list_forms() {
    for body in RUNNER_ONLY {
        let found = diagnostics(Target::HirFaber, body);
        assert!(!has_lista_lift_gap(&found), "`{body}`: {found:?}");
    }
}
