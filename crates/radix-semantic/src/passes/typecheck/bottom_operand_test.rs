//! An eager operator with a bottom operand has no normal value: its result is
//! bottom, not the peer operand's type.

use super::test_support::{analyze_ok_la, analyze_source_la};
use crate::passes::typecheck::test_support::AnalyzedFixture;
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirItemKind, HirStatementKind};

use crate::{Primitive, Type};

const CALLEES: &str = "functio fail() → numquam ⇥ textus { iace \"stop\" }\nfunctio stop() → numquam { mori \"stop\" }\n";

fn returned_expression<'a>(result: &'a AnalyzedFixture, function: &str) -> &'a HirExpression {
    let hir = result.hir.as_ref().expect("checked module");
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if result.interner.resolve(f.name) == function => Some(f),
            _ => None,
        })
        .unwrap_or_else(|| panic!("function {function}"));
    let body = function.body.as_ref().expect("body");
    match &body.statements.first().expect("statement").kind {
        HirStatementKind::Return(Some(expr)) => expr,
        other => panic!("expected a return statement, found {other:?}"),
    }
}

fn returned_type(result: &AnalyzedFixture, function: &str) -> Type {
    let ty = returned_expression(result, function)
        .ty
        .expect("typed expression");
    result.types.get(ty).clone()
}

#[test]
fn eager_operators_with_a_bottom_operand_typecheck_in_a_failable_body() {
    for (name, body) in [
        (
            "left_throw",
            "functio left_throw() → signatus ⇥ textus { redde 1 + fail() }",
        ),
        (
            "right_throw",
            "functio right_throw() → signatus ⇥ textus { redde fail() + 1 }",
        ),
        ("neg", "functio neg() → signatus ⇥ textus { redde -fail() }"),
        (
            "bit_not",
            "functio bit_not() → signatus ⇥ textus { redde ∼stop() }",
        ),
        ("not", "functio not() → signatus ⇥ textus { redde ¬stop() }"),
        (
            "order",
            "functio order() → signatus ⇥ textus { redde fail() ≺ 2 }",
        ),
        (
            "right_hard",
            "functio right_hard() → signatus ⇥ textus { redde 3 * stop() }",
        ),
        (
            "bitwise",
            "functio bitwise() → signatus ⇥ textus { redde 1 ∨ fail() }",
        ),
        (
            "text",
            "functio text() → textus ⇥ textus { redde \"a\" + fail() }",
        ),
    ] {
        analyze_ok_la(&format!("{CALLEES}{body}"));
        let result = analyze_source_la(&format!("{CALLEES}{body}"));
        assert!(
            matches!(
                returned_type(&result, name),
                Type::Primitive(Primitive::Never)
            ),
            "{name}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn eager_bottom_result_is_bottom_rather_than_the_peer_type() {
    let result = analyze_source_la(&format!(
        "{CALLEES}functio f() → signatus ⇥ textus {{ redde 1 + fail() }}"
    ));
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    assert!(matches!(
        returned_type(&result, "f"),
        Type::Primitive(Primitive::Never)
    ));
    // Like a bare bottom initializer, it does not initialize its local.
    let result = analyze_source_la(&format!(
        "{CALLEES}functio f() → signatus ⇥ textus {{ sit signatus x ← 1 + stop() redde x }}"
    ));
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::PossiblyUninitialized)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn short_circuit_operators_complete_only_through_their_left_operand() {
    for body in [
        "functio left() → signatus ⇥ textus { redde fail() et verum }",
        "functio right() → bivalens ⇥ textus { redde verum aut fail() }",
        "functio right_hard() → bivalens ⇥ textus { redde falsum et stop() }",
    ] {
        let result = analyze_source_la(&format!("{CALLEES}{body}"));
        assert!(result.is_ok(), "{body}: {:?}", result.diagnostics);
    }
    let source = format!(
        "{CALLEES}functio right() → signatus ⇥ textus {{ sit bivalens seen ← verum aut fail() redde 1 }}"
    );
    analyze_ok_la(&source);
}

#[test]
fn a_bottom_operand_does_not_hide_errors_in_the_other_operand() {
    let result = analyze_source_la(&format!(
        "{CALLEES}functio f() → signatus ⇥ textus {{ redde 1 + stop(1) }}"
    ));
    assert!(
        result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
    let result = analyze_source_la(&format!(
        "{CALLEES}functio f() → signatus ⇥ textus {{ redde 1 + fail() }}"
    ));
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn a_bottom_operand_keeps_the_failable_call_handler_requirement() {
    let result = analyze_source_la(&format!(
        "{CALLEES}functio f() → signatus {{ redde 1 + fail() }}"
    ));
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
        "{:?}",
        result.diagnostics
    );
    // Without a handler the call is still failable from an operand position.
    let result = analyze_source_la(&format!(
        "{CALLEES}functio f() → signatus {{ sit signatus x ← 1 + fail() redde x }}"
    ));
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn a_bottom_generic_argument_does_not_pin_the_type_parameter() {
    // The bottom argument supplies no witness; the other argument decides `T`.
    let result = analyze_source_la(&format!(
        "{CALLEES}functio pick<T>(T a, T b) → T {{ redde b }}
         functio f() → textus ⇥ textus {{ redde pick(fail(), \"kept\") }}"
    ));
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let witness: Vec<_> = result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|call| {
            call.bindings
                .iter()
                .filter_map(|binding| match binding.witness {
                    crate::GenericWitness::Type(ty) => Some(result.types.get(ty).clone()),
                    _ => None,
                })
        })
        .collect();
    assert_eq!(
        witness,
        [Type::Primitive(Primitive::String)],
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn the_returned_bottom_expression_is_the_binary_operator_itself() {
    let result = analyze_source_la(&format!(
        "{CALLEES}functio f() → signatus ⇥ textus {{ redde 1 + fail() }}"
    ));
    assert!(matches!(
        returned_expression(&result, "f").kind,
        HirExpressionKind::Binary(_, _, _)
    ));
}

#[test]
fn mask_logic_with_bottom_right_operand_is_bottom() {
    for body in [
        "functio f(lista<bivalens> mask) → signatus ⇥ textus { redde mask et fail() }",
        "functio f(lista<bivalens> mask) → signatus ⇥ textus { redde mask aut fail() }",
    ] {
        let result = analyze_source_la(&format!("{CALLEES}{body}"));
        assert!(result.is_ok(), "{body}: {:?}", result.diagnostics);
        assert_eq!(
            result
                .types
                .get(returned_expression(&result, "f").ty.expect("typed")),
            &Type::Primitive(Primitive::Never),
            "{body}"
        );
    }
}

#[test]
fn product_glyph_operators_with_bottom_operands_are_bottom() {
    for body in [
        "functio f(vector<signatus, [3]> v) → signatus ⇥ textus { redde v ⋅ fail() }",
        "functio f(vector<signatus, [3]> v) → signatus ⇥ textus { redde fail() ⊙ v }",
        "functio f(vector<signatus, [3]> v) → signatus ⇥ textus { redde v × fail() }",
        "functio f(vector<signatus, [3]> v) → signatus ⇥ textus { redde fail() ⊗ v }",
    ] {
        let result = analyze_source_la(&format!("{CALLEES}{body}"));
        assert!(result.is_ok(), "{body}: {:?}", result.diagnostics);
        assert_eq!(
            result
                .types
                .get(returned_expression(&result, "f").ty.expect("typed")),
            &Type::Primitive(Primitive::Never),
            "{body}"
        );
    }
}

#[test]
fn membership_operators_with_bottom_operands_are_bottom() {
    for (name, body) in [
        (
            "left_set",
            "functio left_set(copia<signatus> xs) → signatus ⇥ textus { redde fail() ∈ xs }",
        ),
        (
            "right_set",
            "functio right_set() → signatus ⇥ textus { redde 1 ∈ fail() }",
        ),
        (
            "left_not",
            "functio left_not(copia<signatus> xs) → signatus ⇥ textus { redde stop() ∉ xs }",
        ),
        (
            "left_range",
            "functio left_range() → signatus ⇥ textus { redde fail() ∈ 1 … 10 }",
        ),
    ] {
        let _ = analyze_ok_la(&format!("{CALLEES}{body}"));
        let result = analyze_source_la(&format!("{CALLEES}{body}"));
        assert!(
            matches!(
                returned_type(&result, name),
                Type::Primitive(Primitive::Never)
            ),
            "{name}: {:?}",
            result.diagnostics
        );
        assert!(
            matches!(
                returned_expression(&result, name).kind,
                HirExpressionKind::Binary(
                    HirBinOp::Between
                        | HirBinOp::NotBetween
                        | HirBinOp::InRange
                        | HirBinOp::NotInRange,
                    _,
                    _
                )
            ),
            "{name}: membership op must stay rewritten"
        );
    }
}
