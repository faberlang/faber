//! A normal-value join with a bottom operand: `join(never, T) = join(T, never)
//! = T`, and a join of two bottoms is itself bottom.

use super::test_support::{analyze_ok_la, analyze_source_la};
use crate::passes::typecheck::test_support::AnalyzedFixture;
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirExpression, HirItemKind, HirStatementKind};

use crate::{Primitive, Type};

const FAIL: &str = "functio fail() → numquam ⇥ textus { iace \"stop\" }\n";

fn returned_type(result: &AnalyzedFixture, function: &str) -> Type {
    let hir = result.hir.as_ref().expect("checked module");
    let declared = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if result.interner.resolve(f.name) == function => Some(f),
            _ => None,
        })
        .unwrap_or_else(|| panic!("function {function}"));
    let body = declared.body.as_ref().expect("body");
    let HirStatementKind::Return(Some(HirExpression { ty: Some(ty), .. })) =
        &body.statements.first().expect("statement").kind
    else {
        panic!("expected `redde <expression>` in {function}");
    };
    result.types.get(*ty).clone()
}

fn is_bottom(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(Primitive::Never))
}

#[test]
fn conditional_join_takes_the_inhabited_branch_whichever_side_it_is_on() {
    for (name, expression) in [
        ("right_peer", "(v ✓ fail() ✗ 1)"),
        ("left_peer", "(v ✓ 1 ✗ fail())"),
    ] {
        let result = analyze_ok_la(&format!(
            "{FAIL}functio {name}(bivalens v) → signatus ⇥ textus {{ redde {expression} }}\n"
        ));
        assert_eq!(
            returned_type(&result, name),
            Type::Primitive(Primitive::Signed),
            "{expression}"
        );
    }
}

#[test]
fn conditional_join_of_two_bottoms_is_bottom_and_still_satisfies_the_return() {
    let result = analyze_ok_la(&format!(
        "{FAIL}functio both(bivalens v) → signatus ⇥ textus {{ redde (v ✓ fail() ✗ fail()) }}\n"
    ));
    assert!(is_bottom(&returned_type(&result, "both")));
}

#[test]
fn conditional_join_keeps_a_peer_type_mismatch() {
    let result = analyze_source_la(&format!(
        "{FAIL}functio wrong(bivalens v) → signatus ⇥ textus {{ redde (v ✓ fail() ✗ \"a\") }}\n"
    ));
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ExpressionTypeMismatch)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn coalesce_with_a_bottom_fallback_has_the_success_type() {
    let result = analyze_ok_la(&format!(
        "{FAIL}functio coalesced(signatus ∪ nihil v) → signatus ⇥ textus {{ redde v vel fail() }}\n"
    ));
    assert_eq!(
        returned_type(&result, "coalesced"),
        Type::Primitive(Primitive::Signed)
    );
    // The same join inside a recovering value context.
    let _ = analyze_ok_la(&format!(
        "{FAIL}functio caught(signatus ∪ nihil v) → signatus {{ fac {{ redde v vel fail() }} cape err {{ redde 7 }} }}\n"
    ));
}

#[test]
fn coalesce_fallback_mismatch_is_not_hidden_by_bottom_rules() {
    let result = analyze_source_la(&format!(
        "{FAIL}functio wrong(signatus ∪ nihil v) → signatus ⇥ textus {{ redde v vel \"a\" }}\n"
    ));
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::CoalesceFallbackTypeMismatch)),
        "{:?}",
        result.diagnostics
    );
}
