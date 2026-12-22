//! Companion unit tests for operator routing, unary dispatch, coalesce, and list operator labels.

use super::list_operator_spelling;
use crate::passes::typecheck::test_support::{assert_accepts_la, assert_rejects_with_id_la};
use radix_hir::HirBinOp;

#[test]
fn list_operator_spelling_covers_every_collection_operator() {
    let expected = [
        (HirBinOp::Add, "+"),
        (HirBinOp::Sub, "-"),
        (HirBinOp::Mul, "*"),
        (HirBinOp::Div, "/"),
        (HirBinOp::Mod, "%"),
        (HirBinOp::TrueDiv, "÷"),
        (HirBinOp::Hadamard, "⊙"),
        (HirBinOp::HadamardDiv, "⊘"),
        (HirBinOp::Lt, "≺"),
        (HirBinOp::Gt, "≻"),
        (HirBinOp::LtEq, "≼"),
        (HirBinOp::GtEq, "≽"),
        (HirBinOp::ApproxEq, "≅"),
        (HirBinOp::ApproxNotEq, "≇"),
        (HirBinOp::And, "and"),
        (HirBinOp::Or, "or"),
    ];
    for (op, spelling) in expected {
        assert_eq!(list_operator_spelling(op), spelling);
    }
}

#[test]
fn unary_negation_accepts_i64_min_literal_and_rejects_non_numeric() {
    assert_accepts_la("incipit { sit i64 x ← -9223372036854775808 }");
    assert_rejects_with_id_la(
        "incipit { sit _ x ← -\"salve\" }",
        radix_diagnostics::DiagnosticId::SemanticNumericOperandRequired011,
    );
}

#[test]
fn unary_operators_into_an_optional_slot_use_the_bare_numeric_operand() {
    assert_accepts_la("functio pick() → signatus ∪ nihil { redde -3 }");
    assert_accepts_la(
        "functio pick() → signatus ∪ nihil { redde -3 }\nincipit { nota pick()!abs() }",
    );
    assert_accepts_la("functio pick(signatus x) → signatus ∪ nihil { redde -x }");
    assert_accepts_la("functio pick() → fractus ∪ nihil { redde -1.5 }");
    assert_accepts_la("functio pick(i32 x) → i32 ∪ nihil { redde ∼x }");
    assert_rejects_with_id_la(
        "incipit { sit signatus ∪ nihil x ← nulla\n nota -x }",
        radix_diagnostics::DiagnosticId::SemanticNumericOperandRequired011,
    );
    assert_rejects_with_id_la(
        "functio pick(signatus ∪ nihil x) → signatus ∪ nihil { redde -x }",
        radix_diagnostics::DiagnosticId::SemanticNumericOperandRequired011,
    );
}

#[test]
fn unary_not_and_bit_not_enforce_operand_categories() {
    assert_accepts_la("incipit { sit bivalens b ← ¬verum }");
    assert_accepts_la("incipit { sit bivalens b ← ¬(1 ≡ 2) }");
    assert_accepts_la(
        "functio narrowed(signatus ∪ nihil x) → signatus {\n  si ¬(x ≡ nulla) {\n    redde x + 1\n  }\n  redde 0\n}",
    );
    assert_accepts_la(
        "functio loop_until(lista<signatus> xs) → signatus {\n  varia signatus acc ← 0\n  itera ex xs sit x donec ¬(x ≺ 3) {\n    acc ← acc + x\n  }\n  redde acc\n}",
    );
    assert_rejects_with_id_la(
        "incipit { sit _ b ← non 1 }",
        radix_diagnostics::DiagnosticId::PrefixNotRetired,
    );
    assert_rejects_with_id_la(
        "incipit { sit bivalens flag ← verum\n sit _ b ← non(flag) }",
        radix_diagnostics::DiagnosticId::PrefixNotRetired,
    );
    assert_rejects_with_id_la(
        "functio f() → signatus { redde non }",
        radix_diagnostics::DiagnosticId::UnknownIdentifier,
    );
    assert_rejects_with_id_la(
        "incipit { sit _ x ← non + 1 }",
        radix_diagnostics::DiagnosticId::UnknownIdentifier,
    );
    assert_accepts_la(
        "functio non(signatus x) → signatus ∴ x\nincipit { sit signatus non_val ← non(1)\n sit signatus non ← 2\n sit signatus y ← non + non_val\n sit signatus ? ← y }",
    );
    assert_rejects_with_id_la(
        "incipit { sit _ b ← ¬1 }",
        radix_diagnostics::DiagnosticId::LogicalNotOnBitwiseOperand,
    );
    assert_rejects_with_id_la(
        "incipit { sit b8 mask ← 0x0f\n sit _ b ← ¬mask }",
        radix_diagnostics::DiagnosticId::LogicalNotOnBitwiseOperand,
    );
    assert_rejects_with_id_la(
        "incipit { sit _ b ← ¬\"hello\" }",
        radix_diagnostics::DiagnosticId::SemanticBooleanOperandRequired011,
    );
    assert_rejects_with_id_la(
        "incipit { sit _ b ← ¬1.5 }",
        radix_diagnostics::DiagnosticId::SemanticBooleanOperandRequired011,
    );
    assert_accepts_la("incipit { sit i32 n ← 1\n sit _ m ← ∼n }");
    assert_rejects_with_id_la(
        "incipit { sit _ m ← ∼1.5 }",
        radix_diagnostics::DiagnosticId::SemanticIntegerOperandRequired011,
    );
}

#[test]
fn binary_text_concatenation_rejects_mixed_non_text_operand() {
    assert_accepts_la("incipit { sit textus s ← \"a\" + \"b\" }");
    assert_rejects_with_id_la(
        "incipit { sit _ s ← \"a\" + 1 }",
        radix_diagnostics::DiagnosticId::SemanticStringOperandsRequired011,
    );
}

#[test]
fn coalesce_checks_optional_fallback_type_contract() {
    assert_accepts_la("functio pick(signatus ∪ nihil x) → signatus { redde x vel 0 }");
    assert_rejects_with_id_la(
        "functio pick(signatus ∪ nihil x) → signatus { redde x vel \"bad\" }",
        radix_diagnostics::DiagnosticId::CoalesceFallbackTypeMismatch,
    );
}

#[test]
fn coalesce_widens_same_family_bounded_text_and_rejects_cross_family() {
    assert_accepts_la("functio f(textus s) → textus { redde s.accipe(0) ⁇ \"\" }");
    assert_accepts_la("functio f(textus s) → textus { redde s.accipe(0) ⁇ \"none\" }");
    assert_accepts_la("functio f(textus s) → textus[1] { redde s.accipe(0) ⁇ \"?\" }");
    assert_accepts_la("functio f(ascii a) → ascii { redde a.accipe(0) ⁇ '' }");
    assert_accepts_la("functio f(ascii a) → ascii[1] { redde a.accipe(0) ⁇ '?' }");
    assert_accepts_la(
        "functio f(textus s, textus t) → textus { redde s.accipe(0) ⁇ (t.accipe(0) ⁇ \"\") }",
    );
    assert_accepts_la(
        "functio f(textus s, textus ∪ nihil u) → textus ∪ nihil { redde s.accipe(0) ⁇ u }",
    );
    assert_accepts_la(
        "functio f(textus s, textus t) → textus[1] ∪ nihil { redde s.accipe(0) ⁇ t.accipe(0) }",
    );
    assert_rejects_with_id_la(
        "functio f(ascii a) → ascii { redde a.accipe(0) ⁇ \"\" }",
        radix_diagnostics::DiagnosticId::CoalesceFallbackTypeMismatch,
    );
    assert_rejects_with_id_la(
        "functio f(textus s) → textus { redde s.accipe(0) ⁇ '?' }",
        radix_diagnostics::DiagnosticId::CoalesceFallbackTypeMismatch,
    );
    assert_rejects_with_id_la(
        "functio f(textus s) → textus[1] { redde s.accipe(0) ⁇ \"\" }",
        radix_diagnostics::DiagnosticId::ReturnTypeMismatch,
    );
}

#[test]
fn unary_open_data_slot_preserves_numeric_operand_checks() {
    assert_accepts_la(
        "incipit { varia lista<valor> xs ← []\n xs.insere(0, -7)\n sit i32 n ← 4\n xs.insere(0, -n) }",
    );
    assert_rejects_with_id_la(
        "incipit { varia lista<valor> xs ← []\n xs.insere(0, -\"salve\") }",
        radix_diagnostics::DiagnosticId::SemanticNumericOperandRequired011,
    );
}
