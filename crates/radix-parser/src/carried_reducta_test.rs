//! Parser boundary tests for the carried-reduction keyword rows.

use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};

struct CarriedReductionEnPack;

impl KeywordPack for CarriedReductionEnPack {
    fn pack_id(&self) -> &'static str {
        "en-carried-reduction-test"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "main" => Some("incipit"),
            "reduce" => Some("reducta"),
            "via" => Some("via"),
            "sum" => Some("summa"),
            "from" => Some("ex"),
            "and" => Some("et"),
            "at" => Some("apud"),
            "let" => Some("sit"),
            "with" => Some("cum"),
            "carry" => Some("fer"),
            "as" => Some("ut"),
            "per" => Some("pro"),
            "thread" => Some("filum"),
            "ref" => Some("de"),
            "range" => Some("ab"),
            "exclusive" => Some("ante"),
            "inclusive" => Some("usque"),
            "if" => Some("si"),
            "then" => Some("ergo"),
            "or" => Some("aut"),
            "coalesce" => Some("vel"),
            "stop" => Some("siste"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        (text == "signed").then_some("signatus")
    }

    fn type_surfaces(&self) -> Vec<(String, String)> {
        vec![("signatus".to_owned(), "signed".to_owned())]
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "incipit" => Some("main"),
            "reducta" => Some("reduce"),
            "via" => Some("via"),
            "summa" => Some("sum"),
            "ex" => Some("from"),
            "et" => Some("and"),
            "apud" => Some("at"),
            "sit" => Some("let"),
            "cum" => Some("with"),
            "fer" => Some("carry"),
            "ut" => Some("as"),
            "pro" => Some("per"),
            "filum" => Some("thread"),
            "de" => Some("ref"),
            "ab" => Some("range"),
            "ante" => Some("exclusive"),
            "usque" => Some("inclusive"),
            "si" => Some("if"),
            "ergo" => Some("then"),
            "aut" => Some("or"),
            "vel" => Some("coalesce"),
            "siste" => Some("stop"),
            _ => None,
        }
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &CarriedReductionEnPack))
}

#[test]
fn carried_reduction_head_shapes_and_stop_statement_parse() {
    use radix_syntax::{ExprKind, IfBody, StmtKind};

    for source in [
        "reduce from a with b carry 0 as total let x with y { stop }",
        "reduce from a, from b carry 0 as total let x, y { stop }",
        "reduce range 4 carry 0 as total let i { stop }",
        "reduce ref map carry 0 as total let key { stop }",
        "reduce exclusive 4 carry 0 as total let i { stop }",
        "reduce exclusive 4 with inclusive 3 carry 0 as total let i with j { stop }",
        "reduce range 0 ‥ 3 with 0 … 2 carry 0 as total let i with j { stop }",
        "reduce from xs at [i] carry 0 as total let ? { if condition then stop }",
        "reduce from xs carry 0 as total { stop }",
        "reduce from xs carry 0 as total if condition { stop }",
    ] {
        let result = parse_en(source);
        assert!(result.success(), "{source}: {:?}", result.errors);
        let program = result.program.as_ref().expect("program");
        let StmtKind::Expr(stmt) = &program.statements[0].kind else {
            panic!(
                "expected expression statement for {source}: {:?}",
                result.errors
            );
        };
        let ExprKind::CarriedReduce(reduction) = &stmt.expr.kind else {
            panic!(
                "expected carried reduction for {source}: {:?}",
                stmt.expr.kind
            );
        };
        assert_eq!(
            reduction.clauses.len(),
            if source.contains(", from") { 2 } else { 1 }
        );
        if source.contains("with inclusive") || source.contains("with 0 … 2") {
            assert_eq!(reduction.clauses[0].sources.len(), 2);
            assert_eq!(reduction.bindings[0].len(), 2);
            assert!(
                reduction.clauses[0]
                    .sources
                    .iter()
                    .all(|source| matches!(source.kind, ExprKind::Range(_)))
            );
        }
        assert_eq!(reduction.bindings.len(), reduction.clauses.len());
        if source.contains("if condition then stop") {
            let StmtKind::If(if_stmt) = &reduction.body.statements[0].kind else {
                panic!("expected conditional carrying stop");
            };
            assert!(
                matches!(if_stmt.then, IfBody::Then(ref nested) if matches!(nested.kind, StmtKind::Stop))
            );
        } else {
            assert!(matches!(reduction.body.statements[0].kind, StmtKind::Stop));
        }
    }
}

#[test]
fn carried_reduction_parser_refusals_have_named_issues() {
    for (source, expected) in [
        (
            "reduce from xs",
            radix_diagnostics::DiagnosticId::ReductionRequiresVia,
        ),
        (
            "reduce range 0 ‥ 3 with range 0 … 2 carry 0 as total let i with j { stop }",
            radix_diagnostics::DiagnosticId::ReductionRequiresVia,
        ),
        (
            "reduce from xs per key carry 0 as total {}",
            radix_diagnostics::DiagnosticId::ReductionCarryGroupRefused,
        ),
        (
            "reduce from xs thread lane carry 0 as total {}",
            radix_diagnostics::DiagnosticId::ReductionCarryLaneRefused,
        ),
        (
            "reduce from xs carry 0 let x {}",
            radix_diagnostics::DiagnosticId::ReductionCarryRequiresAs,
        ),
        (
            "reduce from xs carry 0 as {}",
            radix_diagnostics::DiagnosticId::ReductionCarryRequiresAs,
        ),
        (
            "reduce from xs with ys carry 0 as total let x {}",
            radix_diagnostics::DiagnosticId::ReductionCarryBinderArity,
        ),
        (
            "reduce from xs carry 0 as total x {}",
            radix_diagnostics::DiagnosticId::ForLoopBinderIntroducerRequired,
        ),
        (
            "reduce from xs carry 0 as total let x {} coalesce 1",
            radix_diagnostics::DiagnosticId::ReductionCarryCoalesceRefused,
        ),
        (
            "reduce via sum from xs carry 0 as total",
            radix_diagnostics::DiagnosticId::ReductionCarryViaExclusive,
        ),
        (
            "reduce via sum from xs with ys carry 0 as total",
            radix_diagnostics::DiagnosticId::ReductionCarryViaExclusive,
        ),
    ] {
        let result = parse_en(source);
        assert!(
            result.errors.iter().any(|error| {
                error.kind == crate::ParseErrorKind::Expected
                    && error.diagnostic_id == Some(expected)
            }),
            "expected {expected:?} for {source}, got {:?}",
            result.errors
        );
    }
}

#[test]
fn stop_call_on_its_own_line_stays_an_expression_in_carried_body() {
    use radix_syntax::{ExprKind, StmtKind};

    let result =
        parse_en("reduce from xs carry 0 as total {\n    stop()\n    let signed after ← 1\n}");
    assert!(
        result.success(),
        "ordinary stop call must parse: {:?}",
        result.errors
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Expr(stmt) = &program.statements[0].kind else {
        panic!("expected carried-reduction expression");
    };
    let ExprKind::CarriedReduce(reduction) = &stmt.expr.kind else {
        panic!("expected carried reduction");
    };
    assert_eq!(reduction.body.statements.len(), 2);
    assert!(matches!(
        reduction.body.statements[0].kind,
        StmtKind::Expr(_)
    ));
    assert!(matches!(
        reduction.body.statements[1].kind,
        StmtKind::Var(_)
    ));
}

#[test]
fn translated_carried_reduction_words_remain_ordinary_names_outside_their_slots() {
    let result = parse_en(
        "main {\n    let signed with ← 1\n    let signed carry ← with\n    let signed stop ← carry\n    stop()\n    server.stop()\n}",
    );
    assert!(
        result.success(),
        "ordinary with/carry/stop identifier uses must parse: {:?}",
        result.errors
    );
}
