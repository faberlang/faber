//! `fac omnia` (en `do all`) marker on the `fac` construct.
//!
//! The marker is surface-only: host semantics stay those of plain `fac`. It
//! parses between `fac` and the body block and combines with `cape`, including
//! inside guarded iteration.

use crate::parse;
use crate::test_support::parse_ok_la;
use radix_lexer::KeywordPack;
use radix_syntax::{DoModifier, StmtKind};

fn guarded_body_statement(stmt: &radix_syntax::Stmt) -> &StmtKind {
    let StmtKind::For(iter) = &stmt.kind else {
        panic!("expected iteration")
    };
    assert_eq!(
        iter.guard.as_ref().map(|guard| guard.polarity),
        Some(radix_syntax::ForGuardPolarity::While)
    );
    let radix_syntax::IfBody::Block(body) = &iter.body else {
        panic!("expected iteration block")
    };
    &body.statements[0].kind
}

#[test]
fn parses_fac_omnia_with_cape() {
    let result = parse_ok_la("fac omnia { tacet } cape err { tacet }");
    let program = result
        .program
        .as_ref()
        .expect("parser should produce a program");
    assert_eq!(program.statements.len(), 1);

    let StmtKind::Do(fac_stmt) = &program.statements[0].kind else {
        panic!("expected fac statement");
    };
    assert_eq!(fac_stmt.modifier, DoModifier::All);
    assert!(fac_stmt.catch.is_some());
}

#[test]
fn parses_plain_fac_without_omnia() {
    let result = parse_ok_la("fac { tacet }");
    let program = result
        .program
        .as_ref()
        .expect("parser should produce a program");
    let StmtKind::Do(fac_stmt) = &program.statements[0].kind else {
        panic!("expected fac statement");
    };
    assert_eq!(fac_stmt.modifier, DoModifier::None);
}

#[test]
fn fac_omnia_inside_guarded_iteration_preserves_marker_and_catch() {
    let result = parse_ok_la("itera ∞ dum verum { fac omnia { tacet } cape err { tacet } }");
    let program = result
        .program
        .as_ref()
        .expect("parser should produce a program");
    let StmtKind::Do(fac_stmt) = guarded_body_statement(&program.statements[0]) else {
        panic!("expected fac statement");
    };
    assert_eq!(fac_stmt.modifier, DoModifier::All);
    assert!(fac_stmt.catch.is_some(), "handler must be recorded");
}

/// Minimal en surface carrying the `do all` spellings (`fac`/`omnia`/`cape`).
struct EnFacOmniaPack;

impl KeywordPack for EnFacOmniaPack {
    fn pack_id(&self) -> &'static str {
        "en-fac-omnia"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<radix_lexer::TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "main" => Some("incipit"),
            "pure" => Some("purus"),
            "readonly" => Some("immutata"),
            "static" => Some("generis"),
            "do" => Some("fac"),
            "all" => Some("omnia"),
            "batch" => Some("gregatim"),
            "device" => Some("machina"),
            "eligible" => Some("idonea"),
            "catch" => Some("cape"),
            "while" => Some("dum"),
            "for" => Some("itera"),
            "pass" => Some("tacet"),
            "true" => Some("verum"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

#[test]
fn english_do_all_parses_through_the_same_flag() {
    let source = "do all { pass } catch err { pass }";
    let lexed = radix_lexer::lex_with_locale_pack(source, &EnFacOmniaPack);
    let result = parse(lexed);
    assert!(
        result.success(),
        "en `do all … catch` must parse, got: {:?}",
        result.errors
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Do(fac_stmt) = &program.statements[0].kind else {
        panic!("expected fac statement");
    };
    assert_eq!(fac_stmt.modifier, DoModifier::All);
    assert!(fac_stmt.catch.is_some());
}

#[test]
fn english_do_all_inside_guarded_iteration() {
    let source = "for ∞ while true { do all { pass } catch err { pass } }";
    let lexed = radix_lexer::lex_with_locale_pack(source, &EnFacOmniaPack);
    let result = parse(lexed);
    assert!(
        result.success(),
        "en guarded iteration containing `do all … catch` must parse, got: {:?}",
        result.errors
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Do(fac_stmt) = guarded_body_statement(&program.statements[0]) else {
        panic!("expected fac statement");
    };
    assert_eq!(fac_stmt.modifier, DoModifier::All);
    assert!(fac_stmt.catch.is_some());
}

#[test]
fn parses_batch_as_distinct_english_and_latin_fac_modifiers() {
    let english = parse(radix_lexer::lex_with_locale_pack(
        "do batch { pass } catch err { pass }",
        &EnFacOmniaPack,
    ));
    assert!(english.success(), "{:?}", english.errors);
    let program = english.program.as_ref().expect("English program");
    let StmtKind::Do(fac) = &program.statements[0].kind else {
        panic!("expected fac statement");
    };
    assert_eq!(fac.modifier, DoModifier::Batch);
    assert!(fac.catch.is_some());

    let latin = parse_ok_la("fac gregatim { tacet } cape err { tacet }");
    let program = latin.program.as_ref().expect("Latin program");
    let StmtKind::Do(fac) = &program.statements[0].kind else {
        panic!("expected fac statement");
    };
    assert_eq!(fac.modifier, DoModifier::Batch);

    let legacy = parse(radix_lexer::lex_with_locale_pack(
        "do all { pass } catch err { pass }",
        &EnFacOmniaPack,
    ));
    assert!(legacy.success(), "{:?}", legacy.errors);
    let program = legacy.program.as_ref().expect("legacy program");
    let StmtKind::Do(fac) = &program.statements[0].kind else {
        panic!("expected fac statement");
    };
    assert_eq!(fac.modifier, DoModifier::All);
}

#[test]
fn batch_is_an_ordinary_identifier_outside_the_fac_modifier_slot() {
    let english = parse(radix_lexer::lex_with_locale_pack(
        "sit signatus batch ← 1",
        &EnFacOmniaPack,
    ));
    assert!(english.success(), "{:?}", english.errors);
    assert!(parse_ok_la("sit signatus gregatim ← 1").program.is_some());
}

#[test]
fn english_batch_modifier_pairs_and_repetitions_are_parse020() {
    for source in [
        "do batch device { pass }",
        "do device batch { pass }",
        "do all batch { pass }",
        "do batch batch { pass }",
    ] {
        let result = parse(radix_lexer::lex_with_locale_pack(source, &EnFacOmniaPack));
        assert!(
            result
                .errors
                .iter()
                .any(|error| crate::test_support::has_id(
                    error,
                    radix_diagnostics::DiagnosticId::DoModifierRedundant
                )),
            "{source}: expected PARSE020 fac_modifier_redundant, got {:?}",
            result.errors
        );
    }
}

#[test]
fn closure_fac_body_accepts_batch_modifier() {
    let result = parse_ok_la(
        "sit _ result ← texts.mappata(functio (textus s) → signatus { fac gregatim { tacet } })",
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected closure variable");
    };
    let radix_syntax::ExprKind::Call(call) = &var.init.as_ref().expect("initializer").kind else {
        panic!("expected closure call");
    };
    let radix_syntax::ExprKind::Closure(closure) = &call.args[0].value.kind else {
        panic!("expected closure");
    };
    let radix_syntax::ClosureBody::Block(body) = &closure.body else {
        panic!("expected lexical closure body");
    };
    let StmtKind::Do(fac) = &body.statements[0].kind else {
        panic!("expected fac statement");
    };
    assert_eq!(fac.modifier, DoModifier::Batch);
}

#[test]
fn parses_fac_machina_with_cape_inside_guarded_iteration() {
    let result = parse_ok_la("itera ∞ dum verum { fac machina { tacet } cape err { tacet } }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Do(fac_stmt) = guarded_body_statement(&program.statements[0]) else {
        panic!("expected fac statement");
    };
    assert_eq!(fac_stmt.modifier, DoModifier::Device);
    assert!(fac_stmt.catch.is_some());
}

#[test]
fn machina_stays_an_ordinary_identifier_outside_the_fac_slot() {
    let result = parse_ok_la("sit signatus machina ← 1");
    assert!(result.program.is_some());
}

#[test]
fn two_fac_modifiers_are_refused_by_name_in_either_order() {
    for source in [
        "fac omnia machina { tacet }",
        "fac machina omnia { tacet }",
        "fac machina machina { tacet }",
    ] {
        crate::test_support::assert_parse_error_id_la(
            source,
            radix_diagnostics::DiagnosticId::DoModifierRedundant,
        );
    }
}

#[test]
fn english_do_device_parses_as_machina() {
    let source = "for ∞ while true { do device { pass } catch err { pass } }";
    let lexed = radix_lexer::lex_with_locale_pack(source, &EnFacOmniaPack);
    let result = parse(lexed);
    assert!(result.success(), "{:?}", result.errors);
    let program = result.program.as_ref().expect("program");
    let StmtKind::Do(fac_stmt) = guarded_body_statement(&program.statements[0]) else {
        panic!("expected fac statement");
    };
    assert_eq!(fac_stmt.modifier, DoModifier::Device);
    assert!(fac_stmt.catch.is_some());
}

#[test]
fn fac_idonea_preserves_handler_inside_guarded_iteration() {
    let result = parse_ok_la("itera ∞ dum verum { fac idonea { tacet } cape err { tacet } }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Do(fac) = guarded_body_statement(&program.statements[0]) else {
        panic!("expected fac statement");
    };
    assert_eq!(fac.modifier, DoModifier::Eligible);
    assert!(fac.catch.is_some());
}

#[test]
fn english_do_eligible_uses_the_canonical_modifier() {
    let source = "for ∞ while true { do eligible { pass } catch err { pass } }";
    let result = parse(radix_lexer::lex_with_locale_pack(source, &EnFacOmniaPack));
    assert!(result.success(), "{:?}", result.errors);
    let program = result.program.as_ref().expect("program");
    let StmtKind::Do(fac) = guarded_body_statement(&program.statements[0]) else {
        panic!("expected fac statement");
    };
    assert_eq!(fac.modifier, DoModifier::Eligible);
    assert!(fac.catch.is_some());
}

#[test]
fn every_combined_or_repeated_fac_modifier_is_refused() {
    for first in ["omnia", "gregatim", "machina", "idonea"] {
        for second in ["omnia", "gregatim", "machina", "idonea"] {
            let source = format!("fac {first} {second} {{ tacet }}");
            crate::test_support::assert_parse_error_id_la(
                &source,
                radix_diagnostics::DiagnosticId::DoModifierRedundant,
            );
        }
    }
}

#[test]
fn idonea_is_an_identifier_outside_the_modifier_slot() {
    let result = parse_ok_la("sit signatus idonea ← 1");
    assert!(result.program.is_some());
}

#[test]
fn nested_modifiers_compose_without_stacking() {
    let result = parse_ok_la("fac idonea { fac omnia { tacet } }");
    assert!(result.program.is_some());
}

#[test]
fn fac_discipline_reference_rejects_duplicate_and_second_runtime() {
    for case in [
        include_str!("../../../corpus/reference/reject/fac/fac-discipline-reject.fab"),
        include_str!("../../../corpus/reference/reject/fac/fac-discipline-runtime-reject.fab"),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let result = parse(radix_lexer::lex_with_locale_pack(source, &EnFacOmniaPack));
        assert!(
            result
                .errors
                .iter()
                .any(|error| crate::test_support::has_id(
                    error,
                    radix_diagnostics::DiagnosticId::DoModifierRedundant
                )),
            "{source}: {:?}",
            result.errors
        );
    }
}

#[test]
fn retired_while_forms_are_parse_errors_and_guards_remain() {
    for source in ["dum verum { tacet }", "fac { tacet } dum verum"] {
        let result = crate::test_support::parse_program_la(source);
        assert!(!result.success(), "retired Latin form parsed: {source}");
    }
    for source in ["while true { pass }", "do { pass } while true"] {
        let result = parse(radix_lexer::lex_with_locale_pack(source, &EnFacOmniaPack));
        assert!(!result.success(), "retired English form parsed: {source}");
    }
    for (source, english) in [
        ("itera ∞ dum verum { tacet }", false),
        ("for ∞ while true { pass }", true),
    ] {
        let result = if english {
            parse(radix_lexer::lex_with_locale_pack(source, &EnFacOmniaPack))
        } else {
            crate::test_support::parse_program_la(source)
        };
        assert!(result.success(), "{source}: {:?}", result.errors);
        let StmtKind::For(iter) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expected iteration")
        };
        assert_eq!(
            iter.guard.as_ref().map(|g| g.polarity),
            Some(radix_syntax::ForGuardPolarity::While)
        );
    }
}

#[test]
fn parses_single_statement_fac_body() {
    let result = parse_ok_la("fac ergo tacet");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Do(fac) = &program.statements[0].kind else {
        panic!("expected fac statement");
    };
    assert_eq!(fac.body.statements.len(), 1);
}
