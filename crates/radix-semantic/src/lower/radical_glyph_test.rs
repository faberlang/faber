//! Semantic lowering of the radical glyphs.
//!
//! Contract: `√ x` is sugar for `x.sqrt()` exactly where `.sqrt()` is legal,
//! `∛ x` for `x.cbrt()`, and `∜ x` for `x.sqrt().sqrt()`. Lowering emits the
//! ordinary method twin, so the intrinsic checker (not the glyph) owns
//! legality: an integer operand inherits the `.sqrt()` receiver error. The
//! glyph node ids are recorded for Faber re-emission; `∜` gets its own set
//! because its nested twin is otherwise indistinguishable from authored
//! `√ x.sqrt()`.

use crate::test_support::{AnalyzedFixture, analyze_ok_la, analyze_source_la, assert_accepts_la};
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirExpression, HirExpressionKind, HirItemKind, HirStatementKind};

/// The return expression of the first function item.
fn returned_expr(fixture: &AnalyzedFixture) -> HirExpression {
    let hir = fixture.result.hir.as_ref().expect("hir");
    let item = hir.items.first().expect("function item");
    let HirItemKind::Function(function) = &item.kind else {
        panic!("expected a function item, got {:?}", item.kind);
    };
    let body = function.body.as_ref().expect("function body");
    body.statements
        .iter()
        .rev()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Return(Some(expr)) => Some(expr.clone()),
            _ => None,
        })
        .expect("return expression")
}

/// Assert `expr` is the canonical zero-argument method twin `canonical` and
/// return its receiver.
fn assert_method_twin<'a>(
    fixture: &AnalyzedFixture,
    expr: &'a HirExpression,
    canonical: &str,
) -> &'a HirExpression {
    let HirExpressionKind::MethodCall(receiver, name, type_args, args, _) = &expr.kind else {
        panic!("expected a method call, got {:?}", expr.kind);
    };
    assert_eq!(fixture.interner.resolve(*name), canonical);
    assert!(type_args.is_empty(), "the twin takes no type arguments");
    assert!(args.is_empty(), "the twin takes no arguments");
    receiver
}

/// First error diagnostic's [`DiagnosticId`].
fn first_diagnostic_id(source: &str) -> Option<DiagnosticId> {
    analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .find_map(|diagnostic| diagnostic.diagnostic_id)
}

#[test]
fn radical_sqrt_lowers_to_method_twin() {
    let fixture = analyze_ok_la("functio radix_sqrt(f32 x) → f32 {\n    redde √ x\n}");
    let expr = returned_expr(&fixture);
    assert_method_twin(&fixture, &expr, "sqrt");
    let presentation = &fixture.result.presentation;
    assert!(
        presentation
            .exprs
            .has_mark(expr.id, radix_hir::HirExprMarkKind::Glyph),
        "√ node id is recorded as a glyph"
    );
    assert!(
        !presentation
            .exprs
            .has_mark(expr.id, radix_hir::HirExprMarkKind::FourthRoot),
        "√ is not the fourth-root glyph"
    );
}

#[test]
fn radical_cbrt_lowers_to_cubica_twin() {
    let fixture = analyze_ok_la("functio radix_cbrt(f32 x) → f32 {\n    redde ∛ x\n}");
    let expr = returned_expr(&fixture);
    assert_method_twin(&fixture, &expr, "cbrt");
    let presentation = &fixture.result.presentation;
    assert!(
        presentation
            .exprs
            .has_mark(expr.id, radix_hir::HirExprMarkKind::Glyph),
        "∛ node id is recorded as a glyph"
    );
    assert!(
        !presentation
            .exprs
            .has_mark(expr.id, radix_hir::HirExprMarkKind::FourthRoot),
        "∛ is not the fourth-root glyph"
    );
}

#[test]
fn radical_fourth_lowers_to_nested_sqrt() {
    let fixture = analyze_ok_la("functio radix_quarta(f32 x) → f32 {\n    redde ∜ x\n}");
    let outer = returned_expr(&fixture);
    let inner = assert_method_twin(&fixture, &outer, "sqrt");
    assert_method_twin(&fixture, inner, "sqrt");
    let presentation = &fixture.result.presentation;
    assert!(
        presentation
            .exprs
            .has_mark(outer.id, radix_hir::HirExprMarkKind::FourthRoot),
        "the outer ∜ id is recorded"
    );
    assert!(
        !presentation
            .exprs
            .has_mark(inner.id, radix_hir::HirExprMarkKind::FourthRoot),
        "the synthesized inner twin is not the authored glyph"
    );
    assert!(
        !presentation
            .exprs
            .has_mark(inner.id, radix_hir::HirExprMarkKind::Glyph),
        "the synthesized inner twin carries no glyph id"
    );
}

#[test]
fn radical_int_operand_inherits_sqrt_error() {
    let glyph = first_diagnostic_id("functio radix_int(signatus x) → f64 {\n    redde √ x\n}");
    let method =
        first_diagnostic_id("functio radix_int(signatus x) → f64 {\n    redde x.sqrt()\n}");
    assert_eq!(
        glyph, method,
        "the glyph inherits the authored method's receiver error"
    );
    assert_eq!(
        glyph,
        Some(DiagnosticId::UnknownMethod),
        "an integer receiver has no sqrt method"
    );
}

#[test]
fn math_word_lowers_to_its_method_twin() {
    for key in radix_lexer::MATH_PREFIX_KEYS {
        let fixture = analyze_ok_la(&format!("functio f(f64 x) → f64 {{\n    redde {key} x\n}}"));
        let expr = returned_expr(&fixture);
        assert_method_twin(&fixture, &expr, key);
        assert!(
            fixture
                .result
                .presentation
                .exprs
                .has_mark(expr.id, radix_hir::HirExprMarkKind::Glyph),
            "the authored `{key} x` id is recorded for re-emission"
        );
    }
}

#[test]
fn absolute_word_on_an_integer_keeps_the_integer_method() {
    // The word is sugar for the same method, so an integer receiver keeps the
    // integer `abs` (unlike `exp`/`ln`, which are float-only methods). The
    // declared return slot normalizes the method result, as it does for
    // `x.abs()`.
    let fixture = analyze_ok_la("functio f(i32 x) → i32 {\n    redde abs x\n}");
    let expr = returned_expr(&fixture);
    let call = match &expr.kind {
        HirExpressionKind::Conversion { source, .. } => source.as_ref(),
        _ => &expr,
    };
    assert_method_twin(&fixture, call, "abs");
    assert!(
        fixture
            .result
            .presentation
            .exprs
            .has_mark(call.id, radix_hir::HirExprMarkKind::Glyph),
        "the authored `abs x` id is recorded for re-emission"
    );
}

#[test]
fn math_word_int_operand_inherits_the_method_error() {
    let word = first_diagnostic_id("functio f(signatus x) → f64 {\n    redde sin x\n}");
    let method = first_diagnostic_id("functio f(signatus x) → f64 {\n    redde x.sin()\n}");
    assert_eq!(
        word, method,
        "the word inherits the authored method's receiver error"
    );
}

#[test]
fn math_atom_lowers_to_its_digits_with_a_glyph_id() {
    let fixture = analyze_ok_la("functio f() → f64 {\n    redde π\n}");
    let expr = returned_expr(&fixture);
    let HirExpressionKind::Literal(radix_hir::HirLiteral::FloatText { value, text, .. }) =
        &expr.kind
    else {
        panic!("expected a decimal literal, got {:?}", expr.kind);
    };
    assert_eq!(value.to_bits(), std::f64::consts::PI.to_bits());
    assert_eq!(
        fixture.interner.resolve(*text),
        radix_lexer::MathAtom::Pi.digits()
    );
    assert!(
        fixture
            .result
            .presentation
            .exprs
            .has_mark(expr.id, radix_hir::HirExprMarkKind::Glyph)
    );
}

#[test]
fn math_atom_rounds_into_a_decimal_slot_where_a_long_literal_cannot() {
    assert_accepts_la("functio f() → d64 {\n    redde π\n}");
    let written =
        first_diagnostic_id("functio f() → d64 {\n    redde 3.14159265358979323846264338328\n}");
    assert_eq!(written, Some(DiagnosticId::DecimalLiteralOutOfRange));
}

#[test]
fn extrema_glyph_witness_distinguishes_explicit_method() {
    for (source, expected, witnessed) in [
        (
            "functio f(f32 x, f32 y) → f32 { redde x ⊔ y }",
            "maximus",
            true,
        ),
        (
            "functio f(f32 x, f32 y) → f32 { redde x ⊓ y }",
            "minimus",
            true,
        ),
        (
            "functio f(f32 x, f32 y) → f32 { redde x.maximus(y) }",
            "maximus",
            false,
        ),
        (
            "functio f(tensor<f32, [2]> x, tensor<f32, [2]> y) → tensor<f32, [2]> { redde x ⊓ y }",
            "minimus",
            true,
        ),
    ] {
        let fixture = analyze_ok_la(source);
        let expr = returned_expr(&fixture);
        let HirExpressionKind::MethodCall(_, name, _, args, _) = &expr.kind else {
            panic!("expected method twin: {:?}", expr.kind);
        };
        assert_eq!(fixture.interner.resolve(*name), expected);
        assert_eq!(args.len(), 1);
        assert_eq!(
            fixture
                .result
                .presentation
                .exprs
                .has_mark(expr.id, radix_hir::HirExprMarkKind::Glyph),
            witnessed
        );
    }
}
