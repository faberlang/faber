//! Shaped-arrow ledger, assignment tails, and deliberately excluded syntax.

use crate::test_support::{lex_source_la, parse_ok_la, parse_program_la, span_for};
use crate::{ParseOptions, Parser};
use radix_diagnostics::{DiagnosticId, Span};
use radix_syntax::{AssignOp, ExprKind, StmtKind};

#[test]
fn shaped_conversion_assignment_is_right_associated_and_owns_nearest_tails() {
    let source = "a ↞ b ↞ x via trunc ⊥ d";
    let result = parse_ok_la(source);
    let program = result.program.unwrap();
    let StmtKind::Expr(stmt) = &program.statements[0].kind else {
        panic!("expected expression statement");
    };
    let ExprKind::Assign(outer) = &stmt.expr.kind else {
        panic!("expected outer assignment");
    };
    let ExprKind::Assign(inner) = &outer.value.kind else {
        panic!("expected right association");
    };
    let spans: Vec<_> = source
        .match_indices('↞')
        .map(|(start, _)| Span::new(start as u32, start as u32 + 3))
        .collect();
    assert_eq!(program.shaped_operator_spans, spans);
    assert!(matches!(outer.op, AssignOp::ShapedConversionAssign(span) if span == spans[0]));
    assert!(matches!(inner.op, AssignOp::ShapedConversionAssign(span) if span == spans[1]));
    assert_eq!(
        inner.via.as_ref().unwrap().word.span,
        span_for(source, "trunc")
    );
    assert_eq!(inner.recovery.as_ref().unwrap().span, span_for(source, "d"));
    assert!(outer.via.is_none() && outer.recovery.is_none());
}

#[test]
fn shaped_conversion_assignment_requires_typed_identifier_binders() {
    for keyword in ["sit", "varia"] {
        let source = format!("{keyword} vector<f32, magnitudo 4> x ↞ value");
        let program = parse_ok_la(&source).program.unwrap();
        let StmtKind::Var(decl) = &program.statements[0].kind else {
            panic!("expected declaration");
        };
        let ExprKind::Assign(init) = &decl.init.as_ref().unwrap().kind else {
            panic!("expected initializer assignment");
        };
        assert!(
            matches!(init.op, AssignOp::ShapedConversionAssign(span) if span == span_for(&source, "↞"))
        );
        assert_eq!(init.target.span, span_for(&source, "x"));
    }
    for source in ["sit _ x ↞ value", "varia _ x ↞ value", "sit [a, b] ↞ value"] {
        let result = parse_program_la(source);
        assert!(
            result.errors.iter().any(
                |e| e.diagnostic_id == Some(DiagnosticId::ConversionAssignRequiresConcreteType)
            ),
            "{source}: {:?}",
            result.errors
        );
    }
}

#[test]
fn shaped_conversion_excludes_intervals_fixum_and_field_initializers() {
    for source in [
        "sit _ x ← value ↠ 0‥10",
        "fixum f32 x ↞ value",
        "sit _ x ← Box { field ↞ value }",
        "sit _ x ← finge Ok { field ↞ value }",
        "genus Box { varia f32 field ↞ value }",
    ] {
        assert!(
            !parse_program_la(source).success(),
            "unexpectedly admitted {source}"
        );
    }
}

#[test]
fn shaped_conversion_checkpoint_rolls_back_both_glyphs() {
    let source = "a ↞ f<signatus>(x) ↠ f32";
    let lexed = lex_source_la(source);
    let mut parser = Parser::new(lexed.tokens, lexed.interner, ParseOptions::default());
    let before = parser.checkpoint();
    parser.parse_expression().expect("speculative expression");
    let expected = [span_for(source, "↞"), span_for(source, "↠")];
    assert_eq!(parser.shaped_operator_spans, expected);
    parser.restore(before);
    assert!(parser.shaped_operator_spans.is_empty());
    parser.parse_expression().expect("committed expression");
    assert_eq!(parser.shaped_operator_spans, expected);
}

#[test]
fn shaped_conversion_speculative_binder_tail_leaves_no_duplicate_spans() {
    // The retired `et` lookahead speculatively parses the scalar binder tail
    // before the real reduction parser commits it. Keep the earlier ledger entry.
    let source = "sit _ before ← 1 ↠ f32\nreducta via summa ex a cum b sit x ↦ f32 ⊥ (place ↞ (v ↠ f32)) cum y ∴ x";
    let program = parse_ok_la(source).program.unwrap();
    let expected: Vec<_> = source
        .char_indices()
        .filter(|(_, ch)| matches!(ch, '↠' | '↞'))
        .map(|(start, ch)| Span::new(start as u32, (start + ch.len_utf8()) as u32))
        .collect();
    assert_eq!(program.shaped_operator_spans, expected);
}
