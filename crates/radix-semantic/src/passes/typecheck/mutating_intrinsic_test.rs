//! In-place mutating intrinsics against the binding modifier (tcs1).
//!
//! A mutating intrinsic (`is_mutating_receiver` in the registry) rewrites its
//! receiver's contents in place. On a direct path to an immutable (`fixum`)
//! binding it is rejected like a reassignment (SEM020,
//! `imperativus_operator_method_requires_varia_receiver`); WARN013 agrees, so
//! a `varia` that only feeds mutating intrinsics stays necessary. A field or
//! element reached through a `fixum` local is rejected too (`const` is deep,
//! prior work: SEM020 `mutating_receiver_through_const`); a `varia`
//! object's field contents stay mutable.
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use crate::test_support;
use crate::{SemanticErrorKind, WarningKind};

const ISSUE: &str = "imperativus_operator_method_requires_varia_receiver";

fn rejects_with_mutating_receiver_issue(source: &str) {
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ImmutableAssignment)
            && (err).diagnostic_id
                == Some(
                    radix_diagnostics::DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver
                )),
        "expected SEM020 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

fn warns_unnecessary_mutable(source: &str) -> bool {
    let result = test_support::analyze_source_la(source);
    result.diagnostics.iter().any(|diag| {
        matches!(
            diag.kind,
            SemanticErrorKind::Warning(WarningKind::UnnecessaryVaria)
        )
    })
}

#[test]
fn constant_list_sort_is_rejected() {
    rejects_with_mutating_receiver_issue(
        "incipit {\n    sit lista<signatus> xs ← [3, 1, 2]\n    xs.ordina()\n}",
    );
}

#[test]
fn constant_list_append_is_rejected() {
    rejects_with_mutating_receiver_issue(
        "incipit {\n    sit lista<signatus> xs ← [3, 1, 2]\n    xs.appende(4)\n}",
    );
}

#[test]
fn constant_list_insert_is_rejected() {
    rejects_with_mutating_receiver_issue(
        "incipit {\n    sit lista<signatus> xs ← [3, 1, 2]\n    xs.insere(1, 9)\n}",
    );
}

#[test]
fn constant_list_swap_is_rejected() {
    rejects_with_mutating_receiver_issue(
        "incipit {\n    sit lista<signatus> xs ← [3, 1, 2]\n    xs.commuta(0, 2)\n}",
    );
}

#[test]
fn mutable_list_insert_and_swap_are_accepted() {
    let source = "incipit {\n    varia lista<signatus> ys ← [3, 1, 2]\n    ys.insere(1, 9)\n    ys.commuta(0, 2)\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        result.diagnostics
    );
    assert!(
        !warns_unnecessary_mutable(source),
        "in-place insere/commuta are mutations; WARN013 must stay silent: {:?}",
        result.diagnostics
    );
}

#[test]
fn list_mutation_argument_types_are_checked() {
    for call in [
        "insere(\"x\", 1)",
        "insere(0, \"x\")",
        "commuta(\"x\", 0)",
        "commuta(0, \"x\")",
    ] {
        let source = format!("incipit {{\n    varia lista<signatus> xs ← [1]\n    xs.{call}\n}}");
        let result = test_support::analyze_source_la(&source);
        assert!(
            result.diagnostics.iter().any(|diag| diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch)),
            "{call}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn constant_integer_add_still_rejected() {
    rejects_with_mutating_receiver_issue(
        "incipit {\n    sit signatus n ← 1\n    n.adde(2)\n    nota n\n}",
    );
}

#[test]
fn mutable_list_only_sorted_still_needs_mutable() {
    let source =
        "incipit {\n    varia lista<signatus> ys ← [3, 1, 2]\n    ys.ordina()\n    nota ys\n}";
    let result = test_support::analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    assert!(
        !warns_unnecessary_mutable(source),
        "in-place ordina is a mutation; WARN013 must stay silent: {:?}",
        result.diagnostics
    );
}

#[test]
fn mutable_list_only_appended_still_needs_mutable() {
    let source =
        "incipit {\n    varia lista<signatus> ys ← [3, 1, 2]\n    ys.appende(4)\n    nota ys\n}";
    let result = test_support::analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    assert!(
        !warns_unnecessary_mutable(source),
        "in-place appende is a mutation; WARN013 must stay silent: {:?}",
        result.diagnostics
    );
}

#[test]
fn mutable_list_never_mutated_still_warns() {
    let source = "incipit {\n    varia lista<signatus> zs ← [3, 1, 2]\n    nota zs\n}";
    assert!(warns_unnecessary_mutable(source));
}

const CONST_ISSUE: &str = "mutating_receiver_through_const";

fn rejects_through_const(source: &str) {
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ImmutableAssignment)
            && (err).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::MutatingReceiverThroughConst)),
        "expected SEM020 {CONST_ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn const_object_field_list_append_is_rejected() {
    // `const` is deep: a field of a const object is not
    // reachable for in-place mutation.
    rejects_through_const(
        "genus Punctum {\n    sit lista<signatus> xs\n}\n\n\
         incipit {\n    sit Punctum p ← Punctum { xs = [] }\n    p.xs.appende(3)\n}",
    );
}

#[test]
fn const_object_nested_field_list_append_is_rejected() {
    rejects_through_const(
        "genus Punctum {\n    sit lista<signatus> xs\n}\n\n\
         genus Cista {\n    sit Punctum p\n}\n\n\
         incipit {\n    sit Cista c ← Cista { p = Punctum { xs = [] } }\n    c.p.xs.appende(3)\n}",
    );
}

#[test]
fn const_list_direct_append_keeps_its_own_issue() {
    rejects_with_mutating_receiver_issue(
        "incipit {\n    sit lista<signatus> xs ← [3, 1, 2]\n    xs.appende(4)\n}",
    );
}

#[test]
fn ref_parameter_mutating_receiver_reports_only_the_ref_issue() {
    // A-200: the ref-view gate used to fall through to the binding-modifier
    // gate and report one fault twice (SEM056 then SEM020).
    let result = test_support::analyze_source_la(
        "functio f(de lista<signatus> xs) → vacuum {\n    xs.appende(1)\n}\nincipit { }",
    );
    let ids: Vec<radix_diagnostics::DiagnosticId> = result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .filter_map(|err| err.diagnostic_id)
        .collect();
    assert_eq!(
        ids.iter()
            .filter(|id| **id == radix_diagnostics::DiagnosticId::MutatingReceiverThroughRef)
            .count(),
        1,
        "expected one MutatingReceiverThroughRef, got {ids:?}"
    );
    assert!(
        !ids.contains(
            &radix_diagnostics::DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver
        ),
        "ref gate must not fall through to ImperativusOperatorMethodRequiresMutReceiver, got {ids:?}"
    );
}
