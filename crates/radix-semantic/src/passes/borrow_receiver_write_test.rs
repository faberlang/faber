//! audit1-a: a method call writes its receiver when the intrinsic registry
//! says so (`is_mutating_receiver`), not only when the call returns vacuum.
//!
//! Value-returning in-place mutators (`detrahe`/`decapita` return the removed
//! element, `dele` returns a bool) must count as receiver writes for the
//! `de` (ref) alias gate and for the `in` (mut) parameter lint (WARN008).
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use crate::{SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;

struct Findings {
    errors: Vec<Option<DiagnosticId>>,
    unused_mut_params: usize,
}

fn analyze(body: &str) -> Findings {
    let source = format!("{body}\nincipit {{ }}\n");
    let lex = crate::test_support::lex_latin(&source);
    let mut parsed = radix_parser::parse(lex);
    assert!(parsed.success(), "parse: {:?}", parsed.errors);
    let program = parsed.program.take().expect("program");
    let config = crate::PassConfig::base();
    let result = crate::analyze(&program, &config, &mut parsed.interner);
    let errors = result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .map(|err| err.diagnostic_id)
        .collect();
    let unused_mut_params = result
        .diagnostics
        .iter()
        .filter(|err| {
            matches!(
                err.kind,
                SemanticErrorKind::Warning(WarningKind::UnusedMutRefParam)
            )
        })
        .count();
    Findings {
        errors,
        unused_mut_params,
    }
}

fn assert_alias_write_rejected(body: &str) {
    let found = analyze(body);
    assert!(
        found
            .errors
            .contains(&Some(DiagnosticId::AssignToFromParameter)),
        "{:?}",
        found.errors
    );
}

#[test]
fn alias_of_reference_list_rejects_remove() {
    assert_alias_write_rejected(
        "functio f(de lista<signatus> xs) → vacuum { sit lista<signatus> ys ← xs\n ys.detrahe() }",
    );
}

#[test]
fn alias_of_reference_list_rejects_pop() {
    assert_alias_write_rejected(
        "functio f(de lista<signatus> xs) → vacuum { sit lista<signatus> ys ← xs\n ys.decapita() }",
    );
}

#[test]
fn alias_of_reference_map_rejects_bool_returning_delete() {
    assert_alias_write_rejected(
        "functio f(de tabula<textus, signatus> m) → vacuum { sit tabula<textus, signatus> n ← m\n n.dele(\"k\") }",
    );
}

#[test]
fn alias_of_reference_list_unit_mutator_still_rejected() {
    assert_alias_write_rejected(
        "functio f(de lista<signatus> xs) → vacuum { sit lista<signatus> ys ← xs\n ys.appende(1) }",
    );
}

#[test]
fn alias_of_reference_list_read_methods_stay_legal() {
    let found = analyze(
        "functio f(de lista<signatus> xs) → signatus { sit lista<signatus> ys ← xs\n redde ys.longitudo() }",
    );
    assert!(found.errors.is_empty(), "{:?}", found.errors);
}

#[test]
fn in_param_only_remove_does_not_suggest_ref() {
    let found = analyze("functio f(varia lista<signatus> xs) → vacuum { xs.detrahe() }");
    assert!(found.errors.is_empty(), "{:?}", found.errors);
    assert_eq!(found.unused_mut_params, 0, "pop-only `in` param is a write");
}

#[test]
fn in_param_only_pop_does_not_suggest_ref() {
    let found = analyze("functio f(varia lista<signatus> xs) → vacuum { xs.decapita() }");
    assert!(found.errors.is_empty(), "{:?}", found.errors);
    assert_eq!(found.unused_mut_params, 0, "pop-only `in` param is a write");
}

#[test]
fn in_param_only_delete_does_not_suggest_ref() {
    let found = analyze("functio f(varia tabula<textus, signatus> m) → vacuum { m.dele(\"k\") }");
    assert!(found.errors.is_empty(), "{:?}", found.errors);
    assert_eq!(
        found.unused_mut_params, 0,
        "dele-only `in` param is a write"
    );
}

#[test]
fn in_param_only_read_still_suggests_ref() {
    let found = analyze("functio f(varia lista<signatus> xs) → signatus { redde xs.longitudo() }");
    assert_eq!(found.unused_mut_params, 1, "{:?}", found.errors);
}
