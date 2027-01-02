//! Right-operand rule of collection membership (`∈` / `∉`).
//!
//! Tests assert diagnostic code, issue and args only, never prose.

use crate::diagnostics::DiagnosticId;
use crate::{Compiler, Config, Target};

fn compile(source: &str) -> crate::CompileResult {
    Compiler::new(
        Config::default()
            .with_target(Target::HirRust)
            .with_latin_locale(),
    )
    .compile_str("test.fab", source)
}

/// Assert exactly one error with `id` and, when given, the
/// right-operand type name in arg `found`.
fn rejects(source: &str, id: DiagnosticId, found: Option<&str>) {
    let result = compile(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .collect();
    assert_eq!(errors.len(), 1, "diagnostics: {:?}", result.diagnostics);
    let diag = errors[0];
    assert_eq!(diag.diagnostic_id, Some(id), "diagnostics: {:?}", result.diagnostics);
    if let Some(found) = found {
        let arg = diag
            .args
            .iter()
            .find(|arg| arg.name == "found")
            .map(|arg| arg.value.as_str());
        assert_eq!(arg, Some(found), "diagnostics: {:?}", result.diagnostics);
    }
}

#[test]
fn text_right_operand_accepts_text_left() {
    let result = compile("incipit { sit textus c ← \"7\"\n nota c ∈ \"0123456789\" }");
    assert!(
        result.diagnostics.iter().all(|diag| !diag.is_error()),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn text_right_operand_rejects_non_text_left() {
    rejects(
        "incipit { sit signatus n ← 5\n sit textus t ← \"abc\"\n nota n ∈ t }",
        DiagnosticId::MembershipOperandTypeMismatch,
        None,
    );
}

#[test]
fn negated_text_right_operand_accepts_text_left() {
    let result = compile("incipit { sit textus t ← \"abc\"\n nota \"a\" ∉ t }");
    assert!(
        result.diagnostics.iter().all(|diag| !diag.is_error()),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn ascii_right_operand_accepts_ascii_left() {
    let result = compile("incipit { sit ascii t ← 'abc'\n nota 'a' ∈ t }");
    assert!(
        result.diagnostics.iter().all(|diag| !diag.is_error()),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn list_element_mismatch_keeps_its_issue() {
    rejects(
        "incipit { sit lista<signatus> xs ← [1, 2]\n nota \"a\" ∈ xs }",
        DiagnosticId::MembershipOperandTypeMismatch,
        None,
    );
}

#[test]
fn integer_right_operand_rejects() {
    rejects(
        "incipit { sit signatus x ← 5\n nota x ∈ 5 }",
        DiagnosticId::MembershipRequiresCollection,
        Some("numerus"),
    );
}

#[test]
fn bool_right_operand_rejects() {
    rejects(
        "incipit { sit bivalens b ← verum\n nota verum ∈ b }",
        DiagnosticId::MembershipRequiresCollection,
        Some("bivalens"),
    );
}

#[test]
fn nullable_list_right_operand_rejects() {
    rejects(
        "incipit { sit lista<signatus> ∪ nihil m ← [1]\n nota 1 ∈ m }",
        DiagnosticId::MembershipRequiresCollection,
        None,
    );
}

#[test]
fn nullable_list_with_wrong_element_rejects_as_nullable() {
    rejects(
        "incipit { sit lista<textus> ∪ nihil m ← [\"a\"]\n nota 3 ∈ m }",
        DiagnosticId::MembershipRequiresCollection,
        None,
    );
}

#[test]
fn tuple_right_operand_rejects() {
    rejects(
        "functio probe(iuncta<signatus, numerus> t) → bivalens { redde 1 ∈ t }",
        DiagnosticId::MembershipRequiresCollection,
        None,
    );
}

#[test]
fn generic_parameter_right_operand_rejects() {
    rejects(
        "functio probe<T>(T x) → bivalens { redde 1 ∈ x }",
        DiagnosticId::MembershipRequiresCollection,
        None,
    );
}
