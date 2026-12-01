//! D11.9 `via` convert-hint clause on a `↦` conversion.
//!
//! Contract: `conversion_expr ::= '↦' type via_clause? inline_default?` with
//! `via_clause ::= 'via' IDENTIFIER`. The clause binds tighter than the `⊥`
//! default, chains left to right, and `via` stays an ordinary identifier
//! everywhere the clause cannot start (it is contextual, never reserved).

use crate::test_support::{
    assert_parse_error_issue_la, assert_parse_error_kind_and_issue_la, parse_ok_la,
};
use crate::{ParseErrorKind, ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ConversionExpr, ConversionPolicy, Expr, ExprKind, Literal, StmtKind};

fn initializer(result: &ParseResult, index: usize) -> &Expr {
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[index].kind else {
        panic!("expected variable declaration at statement {index}");
    };
    var.init.as_deref().expect("initializer")
}

fn conversion(expr: &Expr) -> &ConversionExpr {
    let ExprKind::Conversion(conversion) = &expr.kind else {
        panic!("expected conversio expression, got {:?}", expr.kind);
    };
    conversion
}

fn via_name(result: &ParseResult, conversion: &ConversionExpr) -> Option<String> {
    conversion
        .via
        .as_ref()
        .map(|via| result.interner.resolve(via.word.name).to_owned())
}

fn via_policy(conversion: &ConversionExpr) -> Option<ConversionPolicy> {
    conversion.via.as_ref().and_then(|via| via.policy)
}

#[test]
fn via_clause_carries_its_hint_and_policy_claim_on_the_conversion() {
    for (hint, expected_policy) in [
        ("le", Some(ConversionPolicy::Le)),
        ("be", Some(ConversionPolicy::Be)),
        ("hex", Some(ConversionPolicy::Hex)),
        ("bin", Some(ConversionPolicy::Bin)),
        ("oct", Some(ConversionPolicy::Oct)),
        ("code", Some(ConversionPolicy::Code)),
        ("floor", Some(ConversionPolicy::Floor)),
        ("ceil", Some(ConversionPolicy::Ceil)),
        ("trunc", Some(ConversionPolicy::Trunc)),
        ("half_even", Some(ConversionPolicy::HalfEven)),
        ("Bits", None),
        ("Floor", None),
        ("unknown_hint", None),
    ] {
        let result = parse_ok_la(&format!("sit _ n ← s ↦ u32 via {hint}"));
        let conversion = conversion(initializer(&result, 0));
        assert_eq!(via_name(&result, conversion).as_deref(), Some(hint));
        assert_eq!(via_policy(conversion), expected_policy, "hint `{hint}`");
        assert!(conversion.recovery.is_none());
    }
}

#[test]
fn conversion_without_via_has_no_hint() {
    let result = parse_ok_la("sit _ n ← s ↦ u32");
    let conversion = conversion(initializer(&result, 0));
    assert!(conversion.via.is_none());
}

#[test]
fn a_hint_as_a_further_type_argument_is_rejected() {
    for source in [
        "sit _ n ← s ↦ ascii<8, hex>",
        "sit _ n ← s ↦ ascii<_, bin>",
        "sit _ n ← s ↦ littera<code>",
        "sit _ n ← s ↦ ascii<8, hex> ⊥ 0",
    ] {
        assert_parse_error_issue_la(source, "conversio_hint_type_argument");
    }
}

#[test]
fn a_wrapped_numeric_target_with_a_hint_is_rejected_as_the_wrapper() {
    // N7d: the wrapped numeric spelling is retired whole, so the wrapper
    // diagnostic fires first; no hint diagnostic follows on the recovered type.
    for source in [
        "sit _ n ← s ↦ numerus<u32, hex>",
        "sit _ n ← s ↦ numerus<u32, Bits>",
        "sit _ n ← s ↦ fractus<f64, Bits>",
        "sit _ n ← s ↦ numerus<u32, hex> ⊥ 0",
        "sit _ n ← s ↦ numerus<u32, _>",
    ] {
        assert_parse_error_issue_la(source, "numeric_wrapper_retired");
        let result = crate::test_support::parse_program_la(source);
        assert!(
            !result.errors.iter().any(|err| crate::test_support::has_arg(
                err,
                "issue",
                "conversio_hint_type_argument"
            )),
            "{source}: wrapper rejection must not cascade into a hint error"
        );
    }
}

#[test]
fn a_bracketed_hint_tail_after_the_target_is_rejected() {
    for source in [
        "sit _ n ← s ↦ lista<b8, magnitudo 16><le>",
        "sit _ n ← s ↦ vector<u32, magnitudo 4><be>",
        "sit _ n ← s ↦ ascii<8><le>",
    ] {
        assert_parse_error_issue_la(source, "conversio_hint_tail_argument");
    }
}

#[test]
fn a_hole_and_a_via_clause_stay_accepted() {
    for source in [
        "sit _ n ← s ↦ ascii<magnitudo _> via hex",
        "sit _ n ← s ↦ ascii<8> via hex",
        "sit _ n ← s ↦ lista<b8, magnitudo 16> via le",
        "sit _ n ← s ↦ vector<u32, magnitudo 4> via be",
    ] {
        let _ = parse_ok_la(source);
    }
}

#[test]
fn a_user_type_named_like_a_hint_is_still_a_type_argument() {
    // The retired-form check reads scalar heads only: `Code` and `Bits` are
    // ordinary nominal types as arguments of a collection target.
    let _ = parse_ok_la("sit _ n ← s ↦ lista<Code>");
    let _ = parse_ok_la("sit _ n ← s ↦ tabula<textus, Bits>");
}

#[test]
fn via_binds_tighter_than_the_up_tack_default() {
    // `x ↦ u32 via hex ⊥ 0` is `(x ↦ u32 via hex) ⊥ 0`: one conversion whose
    // clause is finished before the default fills the recovery slot.
    let result = parse_ok_la(r#"sit _ n ← "ff" ↦ u32 via hex ⊥ 0"#);
    let conversion = conversion(initializer(&result, 0));
    assert_eq!(via_name(&result, conversion).as_deref(), Some("hex"));
    let recovery = conversion.recovery.as_deref().expect("recovery expression");
    assert!(matches!(recovery.kind, ExprKind::Literal(Literal::Int(0))));
}

#[test]
fn chained_conversions_each_carry_their_own_via() {
    let result = parse_ok_la("sit _ x ← buf[0‥2] ↦ u16 via le ↦ f16 via Bits ↦ f32");
    let outer = conversion(initializer(&result, 0));
    assert!(outer.via.is_none(), "the last hop has no clause");
    let middle = conversion(&outer.expr);
    assert_eq!(via_name(&result, middle).as_deref(), Some("Bits"));
    let inner = conversion(&middle.expr);
    assert_eq!(via_name(&result, inner).as_deref(), Some("le"));
    assert!(matches!(inner.expr.kind, ExprKind::Index(_)));
}

#[test]
fn via_after_a_type_argument_target_keeps_the_type_arguments() {
    let result = parse_ok_la("sit _ n ← b ↦ ascii<8> via hex");
    let conversion = conversion(initializer(&result, 0));
    assert_eq!(via_name(&result, conversion).as_deref(), Some("hex"));
}

#[test]
fn via_stays_an_identifier_outside_the_clause() {
    let result = parse_ok_la(
        "sit _ via ← 4\nsit _ next ← via + 1\nfunctio f(numerus via) → numerus {\n    redde via\n}\n",
    );
    let next = initializer(&result, 1);
    let ExprKind::Binary(binary) = &next.kind else {
        panic!("expected binary, got {:?}", next.kind);
    };
    assert!(matches!(binary.lhs.kind, ExprKind::Ident(_)));
}

#[test]
fn a_statement_starting_with_via_after_a_conversion_is_a_new_statement() {
    // The clause is claimed only on the conversion's own line, so a following
    // line that begins with the identifier `via` does not join the conversion.
    let result = parse_ok_la("sit _ k ← s ↦ numerus\nsit _ via ← k\n");
    let conversion = conversion(initializer(&result, 0));
    assert!(conversion.via.is_none());
    let program = result.program.as_ref().expect("program");
    assert_eq!(program.statements.len(), 2);
}

#[test]
fn a_via_call_after_a_conversion_line_is_a_new_statement() {
    let result = parse_ok_la("sit _ k ← s ↦ numerus\nvia(k)\n");
    let conversion = conversion(initializer(&result, 0));
    assert!(conversion.via.is_none());
    let program = result.program.as_ref().expect("program");
    assert_eq!(program.statements.len(), 2);
}

#[test]
fn a_second_via_clause_is_not_part_of_the_conversion() {
    // One clause per conversion: the second `via` cannot continue it, so it
    // is left over as ordinary identifier statements (semantic analysis then
    // reports the unknown names).
    let result = parse_ok_la("sit _ n ← s ↦ u32 via hex via bin");
    let conversion = conversion(initializer(&result, 0));
    assert_eq!(via_name(&result, conversion).as_deref(), Some("hex"));
    let program = result.program.as_ref().expect("program");
    assert_eq!(program.statements.len(), 3);
}

/// Stub of a translated pack that spells the clause word `عبر` and leaves
/// every other keyword unclaimed (only the clause word is under test).
struct ArabicClausePack;

impl KeywordPack for ArabicClausePack {
    fn pack_id(&self) -> &'static str {
        "ar-stub"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "عبر" => Some("via"),
            "ثابت" => Some("fixum"),
            "ليكن" => Some("sit"),
            "ست_عشري" => Some("hex"),
            "تقريب_لأسفل" => Some("floor"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "via" => Some("عبر"),
            "fixum" => Some("ثابت"),
            "sit" => Some("ليكن"),
            "hex" => Some("ست_عشري"),
            "floor" => Some("تقريب_لأسفل"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

#[test]
fn a_translated_pack_chooses_its_own_clause_and_policy_words() {
    let pack = ArabicClausePack;
    let result = parse(lex_with_locale_pack(
        "ليكن _ n ← s ↦ u32 عبر ست_عشري ⊥ 0",
        &pack,
    ));
    assert!(result.success(), "errors: {:?}", result.errors);
    let conv = conversion(initializer(&result, 0));
    assert_eq!(via_name(&result, conv).as_deref(), Some("ست_عشري"));
    assert_eq!(via_policy(conv), Some(ConversionPolicy::Hex));
    assert!(conv.recovery.is_some());

    let rounded = parse(lex_with_locale_pack(
        "ليكن _ k ← x ↦ i32 عبر تقريب_لأسفل",
        &pack,
    ));
    assert!(rounded.success(), "errors: {:?}", rounded.errors);
    let rounded_conv = conversion(initializer(&rounded, 0));
    assert_eq!(
        via_name(&rounded, rounded_conv).as_deref(),
        Some("تقريب_لأسفل")
    );
    assert_eq!(via_policy(rounded_conv), Some(ConversionPolicy::Floor));

    // An English policy word that the translated pack does not declare stays
    // unclaimed (`policy: None`), preserving the authored word for diagnostics.
    let foreign = parse(lex_with_locale_pack("ليكن _ m ← x ↦ i32 عبر floor", &pack));
    assert!(foreign.success(), "errors: {:?}", foreign.errors);
    let foreign_conv = conversion(initializer(&foreign, 0));
    assert_eq!(via_name(&foreign, foreign_conv).as_deref(), Some("floor"));
    assert_eq!(via_policy(foreign_conv), None);
}

#[test]
fn a_translated_pack_does_not_claim_the_latin_spelling() {
    // Under a pack that spells the clause `عبر`, the Latin `via` is not the
    // clause word: the conversion ends at its target and `via hex` is left
    // over as ordinary identifier statements.
    let pack = ArabicClausePack;
    let result = parse(lex_with_locale_pack("ليكن _ n ← s ↦ u32 via hex", &pack));
    let conversion = conversion(initializer(&result, 0));
    assert!(
        conversion.via.is_none(),
        "Latin via is not the clause word here"
    );
}

#[test]
fn conversion_via_stays_attached_around_generic_calls() {
    for (source, outer_hint, inner_hint) in [
        (
            "sit _ n ← id<u32>(s ↦ u32 via hex) ↦ u32 via bin",
            Some("bin"),
            Some("hex"),
        ),
        (
            "sit _ n ← id<u32>(s ↦ u32) ↦ u32 via hex",
            Some("hex"),
            None,
        ),
        (
            "sit _ n ← id<u32>(s ↦ u32 via hex) ↦ u32",
            None,
            Some("hex"),
        ),
        (
            "sit _ n ← receiver.method<u32>(s ↦ u32 via hex) ↦ u32 via bin",
            Some("bin"),
            Some("hex"),
        ),
    ] {
        let result = parse_ok_la(source);
        let outer = conversion(initializer(&result, 0));
        assert_eq!(via_name(&result, outer).as_deref(), outer_hint);
        let ExprKind::Call(call) = &outer.expr.kind else {
            panic!("expected generic call");
        };
        assert_eq!(call.type_args.len(), 1);
        assert_eq!(call.args.len(), 1);
        let inner = conversion(&call.args[0].value);
        assert_eq!(via_name(&result, inner).as_deref(), inner_hint);
    }
}

#[test]
fn scalar_conversion_via_rejects_operator_glyph() {
    for source in ["sit _ x ← value ↦ i32 via ∑", "x ↤ value via ∑"] {
        assert_parse_error_kind_and_issue_la(
            source,
            ParseErrorKind::ExpressionInvalid,
            "conversio_via_missing_hint",
        );
    }
}

#[test]
fn via_glyph_reference_rejections_keep_named_diagnostics() {
    for fixture in [
        include_str!("../../../corpus/reference/reject/conversion-via-glyph-value-en/main.fab"),
        include_str!("../../../corpus/reference/reject/conversion-via-glyph-assign-en/main.fab"),
    ] {
        let (header, _) = fixture.split_once("+++ faber").expect("faber body");
        let code = "PARSE030";
        let issue = "conversio_via_missing_hint";
        assert!(
            header.contains(&format!("diagnostics = [\"{code}:{issue}\"]")),
            "fixture header must declare {code}:{issue}"
        );
    }

    for (fixture, code, kind, issue) in [
        (
            include_str!("../../../corpus/reference/reject/reduce-via-glyph-la/main.fab"),
            "PARSE001",
            ParseErrorKind::Expected,
            "reducta_unknown_operator",
        ),
        (
            include_str!("../../../corpus/reference/reject/sort-via-glyph-la/main.fab"),
            "PARSE001",
            ParseErrorKind::Expected,
            "sort_unknown_direction",
        ),
        (
            include_str!("../../../corpus/reference/reject/conversion-via-glyph-value-la/main.fab"),
            "PARSE030",
            ParseErrorKind::ExpressionInvalid,
            "conversio_via_missing_hint",
        ),
        (
            include_str!(
                "../../../corpus/reference/reject/conversion-via-glyph-assign-la/main.fab"
            ),
            "PARSE030",
            ParseErrorKind::ExpressionInvalid,
            "conversio_via_missing_hint",
        ),
    ] {
        let (header, source) = fixture.split_once("+++ faber").expect("faber body");
        assert!(
            header.contains(&format!("diagnostics = [\"{code}:{issue}\"]")),
            "fixture header must declare {code}:{issue}"
        );
        assert_parse_error_kind_and_issue_la(source, kind, issue);
    }
}
