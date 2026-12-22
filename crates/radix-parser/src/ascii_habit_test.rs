//! ASCII and foreign-language habits named at the token that caused them.
//!
//! Each case previously fell through to a generic recovery error (`expected
//! expression`, a missing block, a leaked registry key). The tests assert the
//! diagnostic identity and its named arguments, never prose, and pair every
//! mistake with a valid spelling that still parses.

use super::ParseResult;
use crate::test_support::parse_program_la;
use radix_diagnostics::DiagnosticId;

fn errors(source: &str) -> ParseResult {
    parse_program_la(source)
}

fn assert_habit(source: &str, id: DiagnosticId, args: &[(&str, &str)]) {
    let result = errors(source);
    let err = result
        .errors
        .iter()
        .find(|err| err.diagnostic_id == Some(id))
        .unwrap_or_else(|| panic!("{source}: expected {id:?}, got {:?}", result.errors));
    for (name, value) in args {
        let found = err
            .args
            .iter()
            .find(|arg| arg.name == *name)
            .map(|arg| arg.value.as_str());
        assert_eq!(found, Some(*value), "{source}: arg {name}");
    }
}

fn assert_clean(source: &str) {
    let result = errors(source);
    assert!(
        result.success(),
        "{source}: expected a clean parse, got {:?}",
        result.errors
    );
}

#[test]
fn ascii_left_arrow_names_the_store_arrow_at_the_operator() {
    assert_habit(
        "incipit { sit signatus x <- 5 }",
        DiagnosticId::AsciiOperatorRetired,
        &[("operator", "<-"), ("glyph", "←")],
    );
    assert_clean("incipit { sit signatus x ← 5 }");
}

#[test]
fn ascii_right_arrow_names_the_result_arrow_at_the_operator() {
    assert_habit(
        "incipit { sit signatus x -> 5 }",
        DiagnosticId::AsciiOperatorRetired,
        &[("operator", "->"), ("glyph", "→")],
    );
    // A spaced minus-then-generic-bracket stays negation, not an arrow.
    let spaced = errors("incipit { sit signatus x ← -(1) aut 2 }");
    assert!(
        spaced
            .errors
            .iter()
            .all(|err| err.diagnostic_id != Some(DiagnosticId::AsciiOperatorRetired)),
        "a non-adjacent `- >` must not be read as an arrow: {:?}",
        spaced.errors
    );
}

#[test]
fn ascii_equality_names_the_glyph_instead_of_displacing_the_block() {
    assert_habit(
        "incipit { si x == 5 { nulla } }",
        DiagnosticId::ComparisonAsciiRetired,
        &[("operator", "=="), ("glyph", "≡")],
    );
    assert_habit(
        "incipit { si x != 5 { nulla } }",
        DiagnosticId::ComparisonAsciiRetired,
        &[("operator", "!="), ("glyph", "≢")],
    );
    assert_clean("incipit { si x ≡ 5 { nulla } }");
    assert_clean("incipit { si x ≢ 5 { nulla } }");
}

#[test]
fn ascii_bang_names_logical_negation() {
    assert_habit(
        "incipit { si !b { nulla } }",
        DiagnosticId::AsciiOperatorRetired,
        &[("operator", "!"), ("glyph", "¬")],
    );
    assert_clean("incipit { si ¬b { nulla } }");
    assert_clean("incipit { si ¬(a ≡ b) { nulla } }");
    assert_clean("incipit { si ¬ b { nulla } }");
    // Required member access uses `!`, not a prefix negation mistake.
    assert_clean("incipit { sit _ x ← thing!field }");
}

#[test]
fn ascii_tilde_names_bitwise_not_and_recovers_without_cascading() {
    let result = errors("incipit { sit signatus x ← ~5 }");
    assert_eq!(
        result.errors.len(),
        1,
        "expected a single E1851 without cascading parse errors: {:?}",
        result.errors
    );
    assert_habit(
        "incipit { sit signatus x ← ~5 }",
        DiagnosticId::AsciiOperatorRetired,
        &[("operator", "~"), ("glyph", "∼")],
    );
    assert_clean("incipit { sit signatus x ← ∼5 }");
    assert_clean("incipit { sit signatus x ← ∼∼5 }");
    let logical_not = errors("incipit { sit bivalens b ← ¬verum }");
    assert!(
        logical_not.success(),
        "¬ must parse cleanly as logical NOT: {:?}",
        logical_not.errors
    );
}

#[test]
fn type_satisfaction_glyphs_parse_type_rhs_at_equality_precedence() {
    assert_clean("incipit { si x ⊨ signatus { nulla } }");
    assert_clean("incipit { si x ⊭ nihil { nulla } }");
    assert_clean("incipit { si x ⊨ signatus ∪ textus { nulla } }");
    assert_clean("incipit { si x ⊭ signatus ∪ textus et y ≡ 1 { nulla } }");
    // Legacy word forms fail closed with E1886 pointing to ⊨ / ⊭.
    assert_habit(
        "incipit { si x est signatus ∪ textus { nulla } }",
        DiagnosticId::TypeTestWordRetired,
        &[("operator", "est"), ("glyph", "⊨")],
    );
    assert_habit(
        "incipit { si x non est signatus ∪ textus { nulla } }",
        DiagnosticId::TypeTestWordRetired,
        &[("operator", "non est"), ("glyph", "⊭")],
    );
    assert_habit(
        "incipit { si x est non signatus { nulla } }",
        DiagnosticId::TypeTestWordRetired,
        &[("operator", "est non"), ("glyph", "⊭")],
    );
}

#[test]
fn type_after_name_names_the_type_before_name_form() {
    assert_habit(
        "incipit { sit x: signatus = 5 }",
        DiagnosticId::ForeignDeclarationHabit,
        &[],
    );
    assert_clean("incipit { sit signatus x ← 5 }");
}

#[test]
fn foreign_function_declaration_names_the_faber_function_form() {
    assert_habit(
        "incipit { def add(a: signatus, b: signatus) -> signatus: nulla }",
        DiagnosticId::ForeignDeclarationHabit,
        &[],
    );
    assert_clean("functio add(signatus a, signatus b) → signatus { redde a + b }");
}

#[test]
fn for_loop_mode_names_every_expected_keyword_without_a_short_key_arg() {
    let result = errors("incipit { itera x in xs { nulla } }");
    let err = result
        .errors
        .iter()
        .find(|err| err.diagnostic_id == Some(DiagnosticId::ForLoopMode))
        .unwrap_or_else(|| panic!("expected ForLoopMode, got {:?}", result.errors));
    assert!(
        err.args.iter().all(|arg| arg.name != "expected"),
        "E0181 must not carry a Latin-key `expected` argument: {:?}",
        err.args
    );
}

#[test]
fn pipe_used_as_a_union_names_the_union_glyph() {
    assert_habit(
        "incipit { sit signatus | nihil x ← 5 }",
        DiagnosticId::AsciiOperatorRetired,
        &[("operator", "|"), ("glyph", "∪")],
    );
    assert_habit(
        "incipit { sit signatus | nihil x ← 5; sit b8 y ← |de ad| }",
        DiagnosticId::AsciiOperatorRetired,
        &[("operator", "|"), ("glyph", "∪")],
    );
    assert_habit(
        "incipit { varia signatus | nihil x ← 5; sit b8 y ← |de ad| }",
        DiagnosticId::AsciiOperatorRetired,
        &[("operator", "|"), ("glyph", "∪")],
    );
    assert_clean("incipit { sit signatus ∪ nihil x ← 5 }");
}

#[test]
fn byte_literals_keep_their_own_diagnostics() {
    // A hex payload with no closing pipe is still a broken byte literal.
    let unterminated = errors("incipit { sit b8 x ← |deadbeef }");
    assert!(
        unterminated
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::UnterminatedBytesLiteral)),
        "hex payload must stay UnterminatedBytesLiteral: {:?}",
        unterminated.errors
    );
    let malformed = errors("incipit { sit b8 x ← |oops");
    assert!(
        malformed
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::UnterminatedBytesLiteral)),
        "{:?}",
        malformed.errors
    );
    assert!(
        malformed
            .errors
            .iter()
            .all(|err| err.diagnostic_id != Some(DiagnosticId::AsciiOperatorRetired)),
        "{:?}",
        malformed.errors
    );
    assert_clean("incipit { sit b8 x ← |de ad| }");
}

#[test]
fn english_reader_projects_negation_and_recognizes_union_context() {
    struct English;
    impl radix_lexer::KeywordPack for English {
        fn pack_id(&self) -> &str {
            "en"
        }
        fn keyword_suggestion(&self, _: &str) -> Option<String> {
            None
        }
        fn keyword_token_kind(&self, _: &str) -> Option<radix_lexer::TokenKind> {
            None
        }
        fn keyword_latin_key(&self, text: &str) -> Option<&str> {
            match text {
                "main" => Some("incipit"),
                "let" => Some("sit"),
                "if" => Some("si"),
                "null" => Some("nulla"),
                "not" => Some("non"),
                _ => None,
            }
        }
        fn keyword_spelling(&self, key: &str) -> Option<&str> {
            match key {
                "non" => Some("not"),
                _ => None,
            }
        }
    }
    let parse = |source| super::parse(radix_lexer::lex_with_locale_pack(source, &English));
    let result = parse("main { if !b { null } }");
    let err = result
        .errors
        .iter()
        .find(|e| e.diagnostic_id == Some(DiagnosticId::AsciiOperatorRetired))
        .unwrap();
    assert!(err.args.iter().any(|a| a.name == "glyph" && a.value == "¬"));
    let result = parse("main { let signed | nihil x ← 5; let b8 y ← |de ad| }");
    assert!(result.errors.iter().any(|e| e.diagnostic_id
        == Some(DiagnosticId::AsciiOperatorRetired)
        && e.args.iter().any(|a| a.name == "glyph" && a.value == "∪")));
    let result = parse("main { let b8 y ← |de ad| }");
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn union_pipe_does_not_consume_following_byte_literal() {
    let source = "incipit { sit signatus | nihil x ← 5; sit b8 y ← |de ad| }";
    let result = crate::test_support::lex_source_la(source);
    let error = result
        .errors
        .iter()
        .find(|e| e.diagnostic_id == Some(DiagnosticId::AsciiOperatorRetired))
        .expect("union diagnostic");
    let pipe = source.find('|').unwrap() as u32;
    assert_eq!(error.span.start, pipe);
    assert_eq!(error.span.end, pipe + 1);
    assert!(
        result
            .tokens
            .iter()
            .any(|token| matches!(token.kind, radix_lexer::TokenKind::BytesString(_))),
        "{:?}",
        result.tokens
    );
    assert_eq!(result.errors.len(), 1, "{:?}", result.errors);
}

#[test]
fn postfix_bang_unwrap_rejected_and_recovers_without_call_error() {
    let call_result = errors("incipit { xs.append(entry!) }");
    assert_eq!(call_result.errors.len(), 1, "{:?}", call_result.errors);
    assert_eq!(
        call_result.errors[0].diagnostic_id,
        Some(DiagnosticId::PostfixBangUnwrapRejected)
    );

    assert_habit(
        "incipit { sit signatus x ← entry! }",
        DiagnosticId::PostfixBangUnwrapRejected,
        &[],
    );

    let neq = errors("incipit { si a != b { nulla } }");
    assert!(
        neq.errors
            .iter()
            .all(|e| e.diagnostic_id != Some(DiagnosticId::PostfixBangUnwrapRejected)),
        "!= must stay a comparison diagnostic: {:?}",
        neq.errors
    );
    assert_clean("incipit { sit signatus x ← entry!val }");
    assert_habit(
        "incipit {\n    sit signatus x ← entry!\n    redde x\n}",
        DiagnosticId::PostfixBangUnwrapRejected,
        &[],
    );
}

#[test]
fn retired_dotted_member_operators_emit_e1888_and_recover() {
    for (source, op, repl) in [
        ("incipit { sit _ x ← thing?.field }", "?.", "?"),
        ("incipit { sit _ x ← thing!.field }", "!.", "!"),
        ("incipit { sit _ x ← thing?.foo() }", "?.", "?"),
        ("incipit { sit _ x ← thing!.foo() }", "!.", "!"),
    ] {
        let result = errors(source);
        assert_eq!(
            result.errors.len(),
            1,
            "expected one E1888 without cascading errors for {source}: {:?}",
            result.errors
        );
        let err = &result.errors[0];
        assert_eq!(
            err.diagnostic_id,
            Some(DiagnosticId::DottedAccessOperatorRetired),
            "source={source}"
        );
        assert!(
            err.args
                .iter()
                .any(|a| a.name == "operator" && a.value == op),
            "{err:?}"
        );
        assert!(
            err.args
                .iter()
                .any(|a| a.name == "replacement" && a.value == repl),
            "{err:?}"
        );
    }
    assert_clean("incipit { sit _ x ← thing?field }");
    assert_clean("incipit { sit _ x ← thing ? field }");
    assert_clean("incipit { sit _ x ← thing\n    ?field }");
    assert_clean("incipit { sit _ x ← thing!field }");
    assert_clean("incipit { sit _ x ← thing ! field }");
    assert_clean("incipit { sit _ x ← thing\n    !field }");
}

#[test]
fn record_and_struct_type_declarations_suggest_class() {
    for source in [
        "record LogEntry { level: string }",
        "struct LogEntry { level: string }",
        "typus LogEntry = record { level: string }",
    ] {
        assert_habit(source, DiagnosticId::RecordDeclKeywordUseClass, &[]);
    }
    assert_clean("genus LogEntry { sit textus level }");
}

#[test]
fn prefix_not_retired_while_identifier_uses_and_infix_not_is_parse_cleanly() {
    assert_habit(
        "incipit { si non b { nulla } }",
        DiagnosticId::PrefixNotRetired,
        &[("operator", "non")],
    );
    assert_habit(
        "incipit { sit bivalens x ← non verum }",
        DiagnosticId::PrefixNotRetired,
        &[("operator", "non")],
    );
    assert_habit(
        "genus Flag { sit bivalens paratus\n functio check() → bivalens { si non ego.paratus { redde verum }\n redde falsum } }",
        DiagnosticId::PrefixNotRetired,
        &[("operator", "non")],
    );
    // `non` and `est` are completely free as ordinary identifiers, calls, and next-line statements.
    assert_clean(
        "incipit {\n sit signatus non ← 1\n sit signatus est ← 2\n sit signatus y ← est + non\n redde y\n}",
    );
    assert_clean(
        "functio non(signatus x) → signatus ∴ x\nfunctio est(signatus x) → signatus ∴ x\nincipit {\n sit signatus a ← non(1)\n sit signatus b ← est(2)\n est(a)\n non(b)\n}",
    );
    assert_clean("incipit {\n sit signatus ∪ textus non ← 1\n sit bivalens ok ← non ⊭ textus\n}");
}

#[test]
fn english_retired_type_test_words_name_satisfaction_glyphs_while_identifiers_stay_free() {
    struct English;
    impl radix_lexer::KeywordPack for English {
        fn pack_id(&self) -> &str {
            "en"
        }
        fn keyword_suggestion(&self, _: &str) -> Option<String> {
            None
        }
        fn keyword_token_kind(&self, _: &str) -> Option<radix_lexer::TokenKind> {
            None
        }
        fn keyword_latin_key(&self, text: &str) -> Option<&str> {
            match text {
                "main" => Some("incipit"),
                "let" => Some("sit"),
                "if" => Some("si"),
                "return" => Some("redde"),
                "then" => Some("ergo"),
                "fn" => Some("functio"),
                "not" => Some("non"),
                "is" => Some("est"),
                _ => None,
            }
        }
        fn type_latin_key(&self, text: &str) -> Option<&str> {
            (text == "signed").then_some("signatus")
        }
    }
    let parse = |source| super::parse(radix_lexer::lex_with_locale_pack(source, &English));
    for (source, op, glyph) in [
        ("main { if x is signed { } }", "is", "⊨"),
        ("main { if x not is signed { } }", "not is", "⊭"),
        ("main { if x is not signed { } }", "is not", "⊭"),
        ("main { if (x\n is signed) { } }", "is", "⊨"),
        ("main { if (x is\n signed) { } }", "is", "⊨"),
        ("main { if (x\n not is signed) { } }", "not is", "⊭"),
        ("main { if (x not\n is signed) { } }", "not is", "⊭"),
        ("main { if (x\n is not signed) { } }", "is not", "⊭"),
        ("main { if (x is\n not signed) { } }", "is not", "⊭"),
        ("main { if x is (signed) → signed { } }", "is", "⊨"),
        ("main { if x not is (signed) → signed { } }", "not is", "⊭"),
        ("main { if (x\n is (signed) → signed) { } }", "is", "⊨"),
        (
            "main { let _ f ← (fn() then return x\n is signed) }",
            "is",
            "⊨",
        ),
    ] {
        let result = parse(source);
        let err = result
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::TypeTestWordRetired))
            .unwrap_or_else(|| {
                panic!(
                    "expected TypeTestWordRetired for {source}: {:?}",
                    result.errors
                )
            });
        assert!(
            err.args
                .iter()
                .any(|a| a.name == "operator" && a.value == op),
            "{err:?}"
        );
        assert!(
            err.args
                .iter()
                .any(|a| a.name == "glyph" && a.value == glyph),
            "{err:?}"
        );
    }
    let ok = parse("main {\n let signed is ← 1\n let signed not ← 2\n return is + not\n}");
    assert!(ok.success(), "{:?}", ok.errors);
    // Same-line or next-line ordinary call `is(2)` after an expression must never be
    // claimed as a retired `is` type test.
    let same_line_call = parse("main { foo() is(2) }");
    assert!(
        same_line_call
            .errors
            .iter()
            .all(|e| e.diagnostic_id != Some(DiagnosticId::TypeTestWordRetired)),
        "ordinary call `is(2)` must not be claimed as TypeTestWordRetired: {:?}",
        same_line_call.errors
    );
    let spaced_multi_arg_call = parse("main { foo() is (a, b) }");
    assert!(
        spaced_multi_arg_call
            .errors
            .iter()
            .all(|e| e.diagnostic_id != Some(DiagnosticId::TypeTestWordRetired)),
        "spaced multi-arg call `is (a, b)` must not be claimed as TypeTestWordRetired: {:?}",
        spaced_multi_arg_call.errors
    );
    let next_line_call = parse("main {\n foo()\n is(2)\n not(3)\n}");
    assert!(next_line_call.success(), "{:?}", next_line_call.errors);
    let standalone_ident_stmt = parse("main {\n foo()\n is\n bar()\n}");
    assert!(
        standalone_ident_stmt.success(),
        "standalone `is` statement across line breaks must stay clean: {:?}",
        standalone_ident_stmt.errors
    );
    let nested_closure_block = parse("main {\n let _ f ← (fn() {\n foo()\n is\n bar\n })\n}");
    assert!(
        nested_closure_block.success(),
        "statement boundaries inside blocks nested in parens must stay clean: {:?}",
        nested_closure_block.errors
    );
    let nested_closure_then_outer_is =
        parse("main {\n if ((fn() {\n foo()\n is\n bar\n })\n is signed) { }\n}");
    let outer_is_errors: Vec<_> = nested_closure_then_outer_is
        .errors
        .iter()
        .filter(|e| e.diagnostic_id == Some(DiagnosticId::TypeTestWordRetired))
        .collect();
    assert_eq!(
        outer_is_errors.len(),
        1,
        "only outer parenthesized `is signed` should emit TypeTestWordRetired: {:?}",
        nested_closure_then_outer_is.errors
    );
}

#[test]
fn ascii_equals_assignment_suggests_store_arrow_without_cascading() {
    for source in [
        "incipit {\n    varia signatus x ← 1\n    x = 2\n}",
        "incipit { sit signatus x = 5 }",
        "incipit { a.b = 3 }",
        "incipit { xs[0] = 4 }",
    ] {
        let result = errors(source);
        assert_eq!(
            result.errors.len(),
            1,
            "{source}: expected single AssignmentAsciiEq, got {:?}",
            result.errors
        );
        assert_eq!(
            result.errors[0].diagnostic_id,
            Some(DiagnosticId::AssignmentAsciiEq),
            "{source}: {:?}",
            result.errors
        );
    }
    assert_clean("incipit {\n    varia signatus x ← 1\n    x ← 2\n}");
    assert_clean("incipit { fixum signatus LIMIT = 5 }");
    assert_clean("genus Point { varia signatus x = 1 }");
}

#[test]
fn compound_assignment_operators_suggest_expanded_store_without_cascading() {
    for (source, operator, op) in [
        (
            "incipit {\n    varia signatus x ← 1\n    x += 1\n}",
            "+=",
            "+",
        ),
        (
            "incipit {\n    varia signatus x ← 1\n    x -= 1\n}",
            "-=",
            "-",
        ),
        (
            "incipit {\n    varia signatus x ← 1\n    x *= 2\n}",
            "*=",
            "*",
        ),
        (
            "incipit {\n    varia signatus x ← 4\n    x /= 2\n}",
            "/=",
            "/",
        ),
        (
            "incipit {\n    varia signatus x ← 5\n    x %= 2\n}",
            "%=",
            "%",
        ),
        ("incipit { a.b += 1 }", "+=", "+"),
        ("incipit { xs[0] += 1 }", "+=", "+"),
    ] {
        let result = errors(source);
        assert_eq!(
            result.errors.len(),
            1,
            "{source}: expected single CompoundAssignUnsupported, got {:?}",
            result.errors
        );
        assert_habit(
            source,
            DiagnosticId::CompoundAssignUnsupported,
            &[("operator", operator), ("op", op)],
        );
    }
    assert_clean("incipit {\n    varia signatus x ← 1\n    x ← x + 1\n}");
}

#[test]
fn ascii_range_dots_suggest_range_glyphs_without_cascading() {
    for (source, operator, glyph) in [
        ("incipit { sit _ r ← 0..5 }", "..", "‥"),
        ("incipit { sit _ r ← a..b }", "..", "‥"),
        ("incipit { sit _ s ← xs[0..5] }", "..", "‥"),
        ("incipit { itera ab 0..5 sit i { tacet } }", "..", "‥"),
        ("incipit { sit _ r ← 0...5 }", "...", "…"),
        ("incipit { sit _ r ← 0..=5 }", "..=", "…"),
    ] {
        let result = errors(source);
        assert_eq!(
            result.errors.len(),
            1,
            "{source}: expected single RangeAsciiRetired, got {:?}",
            result.errors
        );
        assert_habit(
            source,
            DiagnosticId::RangeAsciiRetired,
            &[("operator", operator), ("glyph", glyph)],
        );
    }
    assert_clean("incipit { sit _ r ← 0‥5 }");
    assert_clean("incipit { sit _ r ← 0…5 }");
    assert_clean("incipit { sit _ v ← thing.field }");
}

#[test]
fn question_mark_in_value_position_names_discard_placeholder() {
    for source in [
        "incipit { sit signatus y ← ? }",
        "functio f() → signatus { redde ? }",
        "incipit { f(?) }",
    ] {
        let result = errors(source);
        assert_eq!(
            result.errors.len(),
            1,
            "{source}: expected single NameHoleInValuePosition, got {:?}",
            result.errors
        );
        assert_eq!(
            result.errors[0].diagnostic_id,
            Some(DiagnosticId::NameHoleInValuePosition),
            "{source}: {:?}",
            result.errors
        );
    }
    // Discard bindings and optional chaining remain valid.
    assert_clean("incipit { sit signatus ? ← 3 }");
    assert_clean("incipit { sit _ x ← thing?field }");
    assert_clean("incipit { sit _ x ← thing?[0] }");
    assert_clean("incipit { sit _ x ← thing?(1) }");
    // Ternary `c ? a : b` keeps its dedicated diagnostic.
    assert_habit(
        "incipit { sit signatus x ← c ? 1 : 2 }",
        DiagnosticId::ConditionalQuestionColonRemoved,
        &[],
    );
}
