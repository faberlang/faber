//! Parser tests for the `discerne` header and arm separators (M1-1).
//!
//! Contract: `cum` is the only separator between subjects and between arm
//! patterns; a comma in either position is a named migration diagnostic
//! (`discerne_subject_comma_retired`, `discerne_pattern_comma_retired`), a
//! subject is a name or member path (`discerne_subject_not_path` otherwise),
//! and the exhaustive marker is a keyword only where a subject path follows
//! it, so a binding named like the marker can be matched on. Latin sources
//! use `cum`/`omnia`; the English cases map the same identities to
//! `with`/`all`. Assertions pin `issue` and structure, never prose.

use crate::test_support::{parse_ok_la, parse_program_la, symbol_name};
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{Expr, ExprKind, Pattern, PatternBind, StmtKind};

/// English surface for the words these tests use.
struct EnDiscernePack;

impl KeywordPack for EnDiscernePack {
    fn pack_id(&self) -> &'static str {
        "en-discerne-test"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "match" => Some("discerne"),
            "all" => Some("omnia"),
            "case" => Some("casu"),
            "and" => Some("et"),
            "or" => Some("aut"),
            "with" => Some("cum"),
            "const" => Some("fixum"),
            "let" => Some("sit"),
            _ => None,
        }
    }

    fn type_latin_key(&self, _text: &str) -> Option<&str> {
        None
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnDiscernePack))
}

fn issues(result: &ParseResult) -> Vec<radix_diagnostics::DiagnosticId> {
    result
        .errors
        .iter()
        .filter_map(|err| err.diagnostic_id)
        .collect()
}

fn only_issue(result: &ParseResult, id: radix_diagnostics::DiagnosticId) {
    assert_eq!(
        result.errors.len(),
        1,
        "expected exactly one error ({id:?}), got {:?}",
        result.errors
    );
    assert_eq!(result.errors[0].diagnostic_id, Some(id));
}

fn discerne_of(result: &ParseResult) -> &radix_syntax::MatchStmt {
    let program = result.program.as_ref().expect("program");
    let StmtKind::Match(stmt) = &program.statements[0].kind else {
        panic!("expected discerne statement");
    };
    stmt
}

fn subject_names<'a>(result: &'a ParseResult, subjects: &[Expr]) -> Vec<&'a str> {
    subjects
        .iter()
        .map(|subject| match &subject.kind {
            ExprKind::Ident(ident) => symbol_name(result, ident.name),
            other => panic!("expected an identifier subject, got {other:?}"),
        })
        .collect()
}

#[test]
fn cum_separates_header_subjects_and_arm_patterns() {
    let result = parse_ok_la("discerne a cum b { casu x cum y { } casu _ cum _ { } }");
    let stmt = discerne_of(&result);
    assert!(!stmt.exhaustive);
    assert_eq!(subject_names(&result, &stmt.subjects), ["a", "b"]);
    assert_eq!(stmt.arms.len(), 2);
    assert!(stmt.arms.iter().all(|arm| arm.patterns.len() == 2));
}

#[test]
fn header_comma_is_one_named_diagnostic_and_recovers_as_cum() {
    let result = parse_program_la("discerne a, b { casu x cum y { } }");
    only_issue(
        &result,
        radix_diagnostics::DiagnosticId::MatchSubjectCommaRetired,
    );
    let stmt = discerne_of(&result);
    assert_eq!(subject_names(&result, &stmt.subjects), ["a", "b"]);
    assert_eq!(stmt.arms[0].patterns.len(), 2);
}

#[test]
fn arm_comma_is_one_named_diagnostic_and_recovers_as_cum() {
    let result = parse_program_la("discerne a cum b { casu x, y { } }");
    only_issue(
        &result,
        radix_diagnostics::DiagnosticId::MatchPatternCommaRetired,
    );
    assert_eq!(discerne_of(&result).arms[0].patterns.len(), 2);
}

#[test]
fn each_comma_diagnostic_is_reported_once_per_position() {
    let result = parse_program_la("discerne a, b, c { casu x, y, z { } }");
    assert_eq!(
        issues(&result),
        [
            radix_diagnostics::DiagnosticId::MatchSubjectCommaRetired,
            radix_diagnostics::DiagnosticId::MatchPatternCommaRetired
        ]
    );
    let stmt = discerne_of(&result);
    assert_eq!(stmt.subjects.len(), 3);
    assert_eq!(stmt.arms[0].patterns.len(), 3);
}

#[test]
fn comma_after_a_binding_list_stays_a_binding_comma() {
    let result = parse_ok_la("discerne a { casu Circulus sit r, Quadratum { } }");
    let patterns = &discerne_of(&result).arms[0].patterns;
    assert_eq!(patterns.len(), 1);
    let Pattern::Ident(_, Some(PatternBind::Bindings { bindings, .. })) = &patterns[0] else {
        panic!("expected a binding-list pattern, got {:?}", patterns[0]);
    };
    assert_eq!(bindings.len(), 2);
}

#[test]
fn comma_before_a_name_and_binding_introducer_is_the_retired_pattern_comma() {
    let result = parse_program_la("discerne a { casu Circulus sit r, Quadratum sit latus { } }");
    only_issue(
        &result,
        radix_diagnostics::DiagnosticId::MatchPatternCommaRetired,
    );
    let patterns = &discerne_of(&result).arms[0].patterns;
    assert_eq!(patterns.len(), 2);
    for pattern in patterns {
        let Pattern::Ident(_, Some(PatternBind::Bindings { bindings, .. })) = pattern else {
            panic!("expected a binding-list pattern, got {pattern:?}");
        };
        assert_eq!(bindings.len(), 1);
    }
}

#[test]
fn subjects_are_names_and_member_paths() {
    let result = parse_ok_la("discerne ego.status { casu _ { } }");
    let subjects = &discerne_of(&result).subjects;
    let ExprKind::Member(member) = &subjects[0].kind else {
        panic!("expected member subject");
    };
    assert!(matches!(member.object.kind, ExprKind::Self_(_)));

    let result = parse_ok_la("discerne a.b.c { casu _ { } }");
    let subjects = &discerne_of(&result).subjects;
    let ExprKind::Member(outer) = &subjects[0].kind else {
        panic!("expected member subject");
    };
    assert!(matches!(outer.object.kind, ExprKind::Member(_)));
    assert_eq!(symbol_name(&result, outer.member.name), "c");
}

#[test]
fn a_subject_that_is_not_a_path_is_one_named_diagnostic() {
    for header in ["f(x)", "5", "(a)", "a + b", "verum"] {
        let result = parse_program_la(&format!("discerne {header} {{ casu _ {{ }} }}"));
        only_issue(
            &result,
            radix_diagnostics::DiagnosticId::MatchSubjectNotPath,
        );
        assert_eq!(discerne_of(&result).subjects.len(), 1, "{header}");
    }
}

#[test]
fn a_non_path_subject_before_et_still_reports_once_without_a_cascade() {
    // Recovery reads the whole header as one expression (`et` is the
    // logical operator there), so the report stays a single named error.
    let result = parse_program_la("discerne f(x) et b { casu _ cum _ { } }");
    only_issue(
        &result,
        radix_diagnostics::DiagnosticId::MatchSubjectNotPath,
    );
}

#[test]
fn omnia_is_the_exhaustive_marker_only_before_a_subject_path() {
    let result = parse_ok_la("discerne omnia a cum b { casu x cum y { } }");
    let stmt = discerne_of(&result);
    assert!(stmt.exhaustive);
    assert_eq!(subject_names(&result, &stmt.subjects), ["a", "b"]);
}

#[test]
fn omnia_before_a_brace_or_separator_is_the_first_subject() {
    let result = parse_ok_la("discerne omnia { casu _ { } }");
    let stmt = discerne_of(&result);
    assert!(!stmt.exhaustive);
    assert_eq!(subject_names(&result, &stmt.subjects), ["omnia"]);

    let result = parse_ok_la("discerne omnia cum b { casu x cum y { } }");
    let stmt = discerne_of(&result);
    assert!(!stmt.exhaustive);
    assert_eq!(subject_names(&result, &stmt.subjects), ["omnia", "b"]);

    let result = parse_ok_la("discerne omnia.estado { casu _ { } }");
    let stmt = discerne_of(&result);
    assert!(!stmt.exhaustive);
    assert!(matches!(stmt.subjects[0].kind, ExprKind::Member(_)));
}

#[test]
fn english_all_binding_is_the_subject_and_the_keyword_is_kept_before_paths() {
    let result = parse_en("match all { case _ { } }");
    assert!(result.success(), "{:?}", result.errors);
    let stmt = discerne_of(&result);
    assert!(!stmt.exhaustive);
    assert_eq!(subject_names(&result, &stmt.subjects), ["all"]);

    let result = parse_en("match all all { case _ { } }");
    assert!(result.success(), "{:?}", result.errors);
    let stmt = discerne_of(&result);
    assert!(stmt.exhaustive);
    assert_eq!(subject_names(&result, &stmt.subjects), ["all"]);

    let result = parse_en("match all a with b { case x with y { } }");
    assert!(result.success(), "{:?}", result.errors);
    let stmt = discerne_of(&result);
    assert!(stmt.exhaustive);
    assert_eq!(subject_names(&result, &stmt.subjects), ["a", "b"]);

    let result = parse_en("match all with b { case x with y { } }");
    assert!(result.success(), "{:?}", result.errors);
    let stmt = discerne_of(&result);
    assert!(!stmt.exhaustive);
    assert_eq!(subject_names(&result, &stmt.subjects), ["all", "b"]);
}

#[test]
fn english_comma_is_the_named_migration_diagnostic() {
    let result = parse_en("match a, b { case x, y { } }");
    assert_eq!(
        issues(&result),
        [
            radix_diagnostics::DiagnosticId::MatchSubjectCommaRetired,
            radix_diagnostics::DiagnosticId::MatchPatternCommaRetired
        ]
    );
}

#[test]
fn omnia_stays_a_legal_binding_name_elsewhere() {
    let result = parse_ok_la("sit _ omnia ← 1");
    assert_eq!(
        result.program.as_ref().expect("program").statements.len(),
        1
    );
}

#[test]
fn localized_alternatives_use_with_and_and_remains_boolean() {
    let result = parse_en("match left with right { case A or B with C or D { } }");
    assert!(result.success(), "{:?}", result.errors);
    let stmt = discerne_of(&result);
    assert_eq!(stmt.subjects.len(), 2);
    assert!(
        stmt.arms[0]
            .patterns
            .iter()
            .all(|p| matches!(p, Pattern::Or(items) if items.len() == 2))
    );

    let rejected = parse_en("match left and right { case _ with _ { } }");
    assert!(!rejected.success());
    let boolean = parse_en("left and right");
    assert!(boolean.success(), "{:?}", boolean.errors);
    let program = boolean.program.as_ref().expect("program");
    let StmtKind::Expr(statement) = &program.statements[0].kind else {
        panic!("expected expression statement");
    };
    assert!(
        matches!(&statement.expr.kind, ExprKind::Binary(binary) if binary.op == radix_syntax::BinOp::And)
    );
}

#[test]
fn contextual_separator_can_also_be_a_subject_name() {
    let result = parse_ok_la("discerne cum cum other { casu _ cum _ { } }");
    assert_eq!(
        subject_names(&result, &discerne_of(&result).subjects),
        ["cum", "other"]
    );
}

#[test]
fn contextual_separator_works_as_exhaustive_match_subject() {
    let single = parse_ok_la("discerne omnia cum { casu _ { } }");
    let stmt = discerne_of(&single);
    assert!(stmt.exhaustive);
    assert_eq!(subject_names(&single, &stmt.subjects), ["cum"]);

    let member = parse_ok_la("discerne omnia cum.x { casu _ { } }");
    let stmt = discerne_of(&member);
    assert!(stmt.exhaustive);
    assert_eq!(stmt.subjects.len(), 1);

    let multi = parse_ok_la("discerne omnia cum cum other { casu _ cum _ { } }");
    let stmt = discerne_of(&multi);
    assert!(stmt.exhaustive);
    assert_eq!(subject_names(&multi, &stmt.subjects), ["cum", "other"]);

    let two_subjects_ending_in_cum = parse_ok_la("discerne omnia cum cum { casu _ cum _ { } }");
    let stmt = discerne_of(&two_subjects_ending_in_cum);
    assert!(!stmt.exhaustive);
    assert_eq!(
        subject_names(&two_subjects_ending_in_cum, &stmt.subjects),
        ["omnia", "cum"]
    );

    let english = parse_en("match all with { case _ { } }");
    assert!(english.success(), "{:?}", english.errors);
    let stmt = discerne_of(&english);
    assert!(stmt.exhaustive);
    assert_eq!(subject_names(&english, &stmt.subjects), ["with"]);
}

#[test]
fn non_path_before_contextual_separator_recovers_both_subjects() {
    let result = parse_program_la("discerne f(x) cum b { casu _ cum _ { } }");
    only_issue(
        &result,
        radix_diagnostics::DiagnosticId::MatchSubjectNotPath,
    );
    assert_eq!(discerne_of(&result).subjects.len(), 2);
}
