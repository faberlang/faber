//! Tests for the `⁇` (`U+2047`) coalescing glyph: tier placement, `each` modifier,
//! range tails, `⊥` composition, ASCII `??` recovery, and the coalesce guard refusals.
//!
//! The glyph shares the `vel` tier and lowering; the AST keeps the authored
//! spelling (`CoalesceGlyph` / `CoalesceEachGlyph`) so the Faber emitter can
//! preserve it against the word form.

use crate::ParseResult;
use crate::parse;
use crate::test_support::parse_program_la;
use radix_diagnostics::DiagnosticId;
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{BinOp, ExprKind, Literal, RangeKind, StmtKind};

struct CoalesceGlyphEnPack;

impl KeywordPack for CoalesceGlyphEnPack {
    fn pack_id(&self) -> &'static str {
        "en-coalesce-glyph-test"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "main" => Some("incipit"),
            "let" => Some("sit"),
            "each" => Some("singula"),
            "coalesce" => Some("vel"),
            "reduce" => Some("reducta"),
            "from" => Some("ex"),
            "carry" => Some("fer"),
            "as" => Some("ut"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&'static str> {
        match latin_key {
            "incipit" => Some("main"),
            "sit" => Some("let"),
            "singula" => Some("each"),
            "vel" => Some("coalesce"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &CoalesceGlyphEnPack))
}

fn parse_ok_en(source: &str) -> ParseResult {
    let result = parse_en(source);
    assert!(
        result.success(),
        "expected parse success, got {:?}",
        result.errors
    );
    result
}

fn parse_ok_la(source: &str) -> ParseResult {
    let result = parse_program_la(source);
    assert!(
        result.success(),
        "expected parse success, got {:?}",
        result.errors
    );
    result
}

fn first_statement_init(result: &ParseResult) -> &ExprKind {
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!(
            "expected variable declaration, got {:?}",
            program.statements[0].kind
        );
    };
    &var.init.as_deref().expect("initializer").kind
}

#[test]
fn glyph_coalesce_parses_to_glyph_variant() {
    let result = parse_ok_la("sit _ value ← a ⁇ b");
    assert!(
        matches!(first_statement_init(&result), ExprKind::Binary(bin) if bin.op == BinOp::CoalesceGlyph)
    );
}

#[test]
fn word_coalesce_stays_word_variant() {
    let result = parse_ok_la("sit _ value ← a vel b");
    assert!(
        matches!(first_statement_init(&result), ExprKind::Binary(bin) if bin.op == BinOp::Coalesce)
    );
}

#[test]
fn glyph_coalesce_each_variant_parses() {
    let result = parse_ok_en("let _ value ← xs ⁇ each 0");
    assert!(
        matches!(first_statement_init(&result), ExprKind::Binary(bin) if bin.op == BinOp::CoalesceEachGlyph)
    );
}

#[test]
fn glyph_coalesce_singula_variant_parses_in_latin() {
    let result = parse_ok_la("sit _ value ← xs ⁇ singula 0");
    assert!(
        matches!(first_statement_init(&result), ExprKind::Binary(bin) if bin.op == BinOp::CoalesceEachGlyph)
    );
}

#[test]
fn word_coalesce_each_stays_word_variant() {
    let result = parse_ok_en("let _ value ← xs coalesce each 0");
    assert!(
        matches!(first_statement_init(&result), ExprKind::Binary(bin) if bin.op == BinOp::CoalesceEach)
    );
}

/// `n ⁇ 2 * 3` is `(n ⁇ 2) * 3`: the glyph binds tighter than `*`.
#[test]
fn glyph_coalesce_binds_tighter_than_multiplicative() {
    let result = parse_ok_la("sit _ value ← n ⁇ 2 * 3");
    let ExprKind::Binary(mul) = first_statement_init(&result) else {
        panic!("expected multiplicative root");
    };
    assert_eq!(mul.op, BinOp::Mul);
    let ExprKind::Binary(coalesce) = &mul.lhs.kind else {
        panic!(
            "expected coalesce on multiplicative LHS, got {:?}",
            mul.lhs.kind
        );
    };
    assert_eq!(coalesce.op, BinOp::CoalesceGlyph);
    assert!(matches!(
        coalesce.rhs.kind,
        ExprKind::Literal(Literal::Int(2))
    ));
}

/// `prefix + item ⁇ ""` is `prefix + (item ⁇ "")`: the glyph binds tighter than `+`.
#[test]
fn glyph_coalesce_binds_tighter_than_additive_on_rhs() {
    let result = parse_ok_la(r#"sit _ value ← prefix + item ⁇ """#);
    let ExprKind::Binary(add) = first_statement_init(&result) else {
        panic!("expected additive root");
    };
    assert_eq!(add.op, BinOp::Add);
    let ExprKind::Binary(coalesce) = &add.rhs.kind else {
        panic!("expected coalesce on additive RHS, got {:?}", add.rhs.kind);
    };
    assert_eq!(coalesce.op, BinOp::CoalesceGlyph);
}

/// The coalesce `RHS` may complete an interval constructor: `a ⁇ 1 ‥ 5`.
#[test]
fn glyph_coalesce_range_tail() {
    let result = parse_ok_la("sit _ value ← a ⁇ 1 ‥ 5");
    let ExprKind::Binary(coalesce) = first_statement_init(&result) else {
        panic!("expected coalesce root");
    };
    assert_eq!(coalesce.op, BinOp::CoalesceGlyph);
    assert!(
        matches!(&coalesce.rhs.kind, ExprKind::Range(range) if matches!(range.kind, RangeKind::Exclusive)),
        "expected a range right operand, got {:?}",
        coalesce.rhs.kind
    );
}

/// `⊥` binds tighter than the glyph: `f() ⊥ null ⁇ 0` is `(f() ⊥ null) ⁇ 0`.
#[test]
fn up_tack_binds_tighter_than_glyph_on_left() {
    let result = parse_ok_la("sit _ value ← f() ⊥ nulla ⁇ 0");
    let ExprKind::Binary(coalesce) = first_statement_init(&result) else {
        panic!("expected coalesce root");
    };
    assert_eq!(coalesce.op, BinOp::CoalesceGlyph);
    let nil_default = |kind: &ExprKind| match kind {
        ExprKind::Literal(Literal::Nil) => true,
        // A localized null word parses as a keyword literal over the nil payload.
        ExprKind::KeywordLiteral(keyword) => matches!(keyword.literal, Literal::Nil),
        _ => false,
    };
    assert!(
        matches!(&coalesce.lhs.kind, ExprKind::CallDefault(default) if nil_default(&default.default.kind)),
        "expected call-default left operand, got {:?}",
        coalesce.lhs.kind
    );
}

/// `a ⁇ g() ⊥ 0` is `a ⁇ (g() ⊥ 0)`: the glyph `RHS` keeps its own `⊥` default.
#[test]
fn up_tack_binds_tighter_than_glyph_on_right() {
    let result = parse_ok_la("sit _ value ← a ⁇ g() ⊥ 0");
    let ExprKind::Binary(coalesce) = first_statement_init(&result) else {
        panic!("expected coalesce root");
    };
    assert_eq!(coalesce.op, BinOp::CoalesceGlyph);
    assert!(
        matches!(&coalesce.rhs.kind, ExprKind::CallDefault(default) if matches!(default.default.kind, ExprKind::Literal(Literal::Int(0)))),
        "expected call-default right operand, got {:?}",
        coalesce.rhs.kind
    );
}

/// ASCII `??` fails closed with `E1851`: a lex error surfaces alone and no tree
/// is produced (the lexer already recovers to the `Coalesce` token, so nothing
/// downstream cascades).
#[test]
fn ascii_question_pair_fails_closed_with_e1851() {
    let result = parse_en("let _ value ← a ?? b");
    assert_eq!(result.errors.len(), 1, "got {:?}", result.errors);
    assert_eq!(
        result.errors[0].diagnostic_id,
        Some(DiagnosticId::AsciiOperatorRetired)
    );
    assert!(result.program.is_none(), "a lex error yields no tree");
}

/// `s ↦ signed ⁇ 0` is refused: a conversion default is `⊥`, not the coalesce tier.
#[test]
fn conversion_tail_refuses_glyph_coalesce() {
    let result = parse_program_la("sit _ n ← s ↦ signatus ⁇ 0");
    assert!(
        result
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::ConversionRecoveryUsesCoalesce)),
        "expected ConversionRecoveryUsesCoalesce, got {:?}",
        result.errors
    );
}

/// A carried reduction refuses a trailing `⁇` like the word form.
#[test]
fn carried_reduce_refuses_trailing_glyph_coalesce() {
    let result = parse_en("main { let _ n ← reduce from xs carry 0 as total let x {} ⁇ 1 }");
    assert!(
        result
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::ReductionCarryCoalesceRefused)),
        "expected ReductionCarryCoalesceRefused, got {:?}",
        result.errors
    );
}
