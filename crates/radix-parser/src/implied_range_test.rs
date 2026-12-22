//! Parser identity and refusal proofs for zero-start loop-head range words.

use crate::test_support::parse_program_la;
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ExprKind, ForMode, ReduceOp, StmtKind};

struct EnglishRangePack;

impl KeywordPack for EnglishRangePack {
    fn pack_id(&self) -> &'static str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "for" => Some("itera"),
            "reduce" => Some("reducta"),
            "via" => Some("via"),
            "sum" => Some("summa"),
            "from" => Some("ex"),
            "fn" => Some("functio"),
            "main" => Some("incipit"),
            "return" => Some("redde"),
            "range" => Some("ab"),
            "reverse" => Some("retro"),
            "exclusive" => Some("ante"),
            "desc" => Some("descendens"),
            "inclusive" => Some("usque"),
            "let" => Some("sit"),
            "print" => Some("nota"),
            "and" => Some("et"),
            "with" => Some("cum"),
            "step" => Some("per"),
            "carry" => Some("fer"),
            "as" => Some("ut"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnglishRangePack))
}

fn issue(result: &ParseResult, name: &str, value: &str) -> bool {
    result.errors.iter().any(|error| {
        error
            .args
            .iter()
            .any(|arg| arg.name == name && arg.value == value)
    })
}

#[test]
fn implied_exclusive_and_inclusive_ranges_preserve_the_zero_start_marker() {
    for (word, exclusive) in [("exclusive", true), ("inclusive", false)] {
        let source = format!("for {word} n step 2 let i {{ print i }}");
        let result = parse_en(&source);
        assert!(result.success(), "{word}: {:?}", result.errors);
        let program = result.program.as_ref().expect("parsed program");
        let StmtKind::For(loop_stmt) = &program.statements[0].kind else {
            panic!("expected loop statement");
        };
        assert!(matches!(loop_stmt.clauses[0].mode, ForMode::Range));
        let ExprKind::Range(range) = &loop_stmt.clauses[0].sources[0].kind else {
            panic!("expected range source");
        };
        assert!(range.implied_start);
        assert!(matches!(
            range.step.as_deref().map(|step| &step.kind),
            Some(ExprKind::Literal(radix_syntax::Literal::Int(2)))
        ));
        assert!(matches!(
            &range.start.kind,
            ExprKind::Literal(radix_syntax::Literal::Int(0))
        ));
        assert_eq!(
            matches!(range.kind, radix_syntax::RangeKind::Exclusive),
            exclusive
        );
    }
}

#[test]
fn reduction_implied_range_preserves_its_identity_on_the_english_surface() {
    let result = parse_en("reduce via sum inclusive 4 let k { return k }");
    assert!(result.success(), "{:?}", result.errors);
    let program = result.program.as_ref().expect("parsed program");
    let StmtKind::Expr(statement) = &program.statements[0].kind else {
        panic!("expected expression statement");
    };
    let ExprKind::Reduce(reduction) = &statement.expr.kind else {
        panic!("expected reduction expression");
    };
    assert!(
        matches!(&reduction.op, radix_syntax::ReductionOperator::Word(op) if *op == ReduceOp::Sum)
    );
    let ExprKind::Range(range) = &reduction.source.kind else {
        panic!("expected implied range source");
    };
    assert!(range.implied_start);
    assert!(matches!(
        range.start.kind,
        ExprKind::Literal(radix_syntax::Literal::Int(0))
    ));
    assert!(matches!(range.kind, radix_syntax::RangeKind::Inclusive));
}

#[test]
fn bodyless_reduction_implied_ranges_keep_the_zero_start_marker() {
    for (source, exclusive) in [
        ("reduce via sum exclusive 4", true),
        ("reduce via sum inclusive 4", false),
    ] {
        let result = parse_en(source);
        assert!(result.success(), "{source}: {:?}", result.errors);
        let program = result.program.as_ref().expect("parsed program");
        let StmtKind::Expr(statement) = &program.statements[0].kind else {
            panic!("expected expression statement");
        };
        let ExprKind::Reduce(reduction) = &statement.expr.kind else {
            panic!("expected reduction expression");
        };
        assert!(reduction.body.is_none());
        let ExprKind::Range(range) = &reduction.source.kind else {
            panic!("expected implied range source");
        };
        assert!(range.implied_start);
        assert!(matches!(
            range.start.kind,
            ExprKind::Literal(radix_syntax::Literal::Int(0))
        ));
        assert_eq!(
            matches!(range.kind, radix_syntax::RangeKind::Exclusive),
            exclusive
        );
    }
}

#[test]
fn lockstep_sources_accept_implied_ranges_and_explicit_expressions() {
    for source in [
        "for exclusive n with inclusive m let i with j { print i, j }",
        "for exclusive n with values let i with value { print i, value }",
    ] {
        let result = parse_en(source);
        assert!(result.success(), "{source}: {:?}", result.errors);
        let program = result.program.as_ref().expect("parsed program");
        let StmtKind::For(loop_stmt) = &program.statements[0].kind else {
            panic!("expected loop statement");
        };
        assert!(matches!(loop_stmt.clauses[0].mode, ForMode::Range));
        assert_eq!(loop_stmt.clauses[0].sources.len(), 2);
    }
}

#[test]
fn implied_ranges_open_nested_comma_clauses() {
    for (source, first_implied) in [
        ("for exclusive m, exclusive n let i, j { print i, j }", true),
        ("for range 0‥m, exclusive n let i, j { print i, j }", false),
    ] {
        let result = parse_en(source);
        assert!(result.success(), "{source}: {:?}", result.errors);
        let program = result.program.as_ref().expect("parsed program");
        let StmtKind::For(loop_stmt) = &program.statements[0].kind else {
            panic!("expected loop statement");
        };
        assert_eq!(loop_stmt.clauses.len(), 2, "{source}");
        assert!(
            loop_stmt
                .clauses
                .iter()
                .all(|clause| matches!(clause.mode, ForMode::Range))
        );
        for (index, implied) in [first_implied, true].into_iter().enumerate() {
            let ExprKind::Range(range) = &loop_stmt.clauses[index].sources[0].kind else {
                panic!("expected range source in clause {index}: {source}");
            };
            assert_eq!(range.implied_start, implied, "clause {index}: {source}");
        }
    }
}

#[test]
fn range_words_refuse_expression_primary_but_remain_identifiers_across_lines() {
    for (source, keyword) in [
        ("hh ∈ inclusive 1024", "inclusive"),
        ("let _ r ← exclusive n", "exclusive"),
        ("let _ r ← exclusive (n)", "exclusive"),
    ] {
        let result = parse_en(source);
        assert!(
            result.errors.iter().any(|err| err.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::RangeStartRequired)),
            "{source}: {:?}",
            result.errors
        );
        assert!(
            issue(&result, "keyword", keyword),
            "{source}: {:?}",
            result.errors
        );
    }

    let result = parse_en("print exclusive\nprint inclusive");
    assert!(result.success(), "{:?}", result.errors);
    let program = result.program.as_ref().expect("parsed program");
    assert_eq!(program.statements.len(), 2);

    let result = parse_en("let _ r ← exclusive print");
    assert!(
        !result
            .errors
            .iter()
            .any(|err| err.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::RangeStartRequired))
    );

    let result = parse_program_la("nota x ∈ usque 1024");
    assert!(
        result
            .errors
            .iter()
            .any(|err| err.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::RangeStartRequired)),
        "{:?}",
        result.errors
    );
    assert!(issue(&result, "keyword", "usque"), "{:?}", result.errors);
}

#[test]
fn range_words_remain_identifiers_before_calls_indexes_and_binary_operators() {
    let result = parse_en(
        r#"
fn exclusive(list<signed> xs) → signed { return xs[0] }
fn subtract(signed inclusive) → signed {
    let signed d ← exclusive - 1
    let signed tight ← exclusive -1
    let signed e ← inclusive + 1
    return inclusive - 1
}
main {
    let list<signed> xs ← [7]
    print exclusive(xs)
    let list<signed> inclusive ← [11]
    print inclusive[0]
    print subtract(4)
}
"#,
    );
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn unbounded_loop_heads_parse_and_implied_infinity_is_refused() {
    for source in [
        "for ∞ { }",
        "for ∞ let i { }",
        "for ∞ step 2 let i { }",
        "for range 5 ‥ ∞ let i { }",
        "for range 10 ‥ -∞ step 3 let i { }",
    ] {
        let result = parse_en(source);
        assert!(result.success(), "{source}: {:?}", result.errors);
        let program = result.program.as_ref().expect("program");
        let StmtKind::For(loop_stmt) = &program.statements[0].kind else {
            panic!("expected loop statement for `{source}`");
        };
        let ExprKind::Range(range) = &loop_stmt.clauses[0].sources[0].kind else {
            panic!("expected interval source for `{source}`");
        };
        let expect_implied = !source.contains("range ");
        assert_eq!(range.implied_start, expect_implied, "{source}");
    }

    for source in [
        "for exclusive ∞ let i { }",
        "for inclusive ∞ let i { }",
        "for exclusive -∞ let i { }",
    ] {
        let result = parse_en(source);
        assert!(
            result.errors.iter().any(|err| {
                err.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ImpliedRangeInfinityRefused)
            }),
            "{source}: {:?}",
            result.errors
        );
    }
}

#[test]
fn unsupported_infix_range_identifiers_require_binder_introducer() {
    for word in ["before", "until", "exclusive", "inclusive"] {
        let source = format!("main {{ for range 0 {word} 3 let i {{ print i }} }}");
        let result = parse_en(&source);
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.kind == crate::ParseErrorKind::Expected
                    && error.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::ForLoopBinderIntroducerRequired)),
            "{word}: {:?}",
            result.errors
        );
    }
}

#[test]
fn reverse_range_heads_and_contextual_bound() {
    for (source, descending, implied_start) in [
        ("for reverse 0 ‥ 5 let i { print i }", true, false),
        ("for reverse 1 … 7 let i { print i }", true, false),
        ("for reverse reverse ‥ 5 let i { print i }", true, false),
        ("itera retro retro ‥ 5 sit i { nota i }", true, false),
        ("for inclusive reverse let i { print i }", false, true),
        ("for reverse -3 ‥ 5 let i { print i }", true, false),
        (
            "for reverse (1 + 1) … (5 + 1) let i { print i }",
            true,
            false,
        ),
        (
            "for reverse 0 ‥ 5 with reverse 0 … 4 let i with j { print i }",
            true,
            false,
        ),
        ("itera retro 0 ‥ 5 sit i { nota i }", true, false),
        ("itera usque retro sit i { nota i }", false, true),
    ] {
        let result = if source.starts_with("for") {
            parse_en(source)
        } else {
            parse_program_la(source)
        };
        assert!(result.success(), "{source}: {:?}", result.errors);
        let program = result.program.as_ref().unwrap();
        let StmtKind::For(loop_stmt) = &program.statements[0].kind else {
            panic!("loop")
        };
        let ExprKind::Range(range) = &loop_stmt.clauses[0].sources[0].kind else {
            panic!("range")
        };
        assert_eq!(range.descending, descending, "{source}");
        assert_eq!(range.implied_start, implied_start, "{source}");
    }
    for source in [
        "reduce via sum reverse 0 ‥ 5",
        "reduce via sum reverse reverse … 5",
        "reducta via summa retro 0 ‥ 5",
        "reducta via summa retro retro … 5",
    ] {
        let result = if source.starts_with("reduce") {
            parse_en(source)
        } else {
            parse_program_la(source)
        };
        assert!(result.success(), "{source}: {:?}", result.errors);
        let StmtKind::Expr(statement) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expression")
        };
        let ExprKind::Reduce(reduction) = &statement.expr.kind else {
            panic!("reduction")
        };
        let ExprKind::Range(range) = &reduction.source.kind else {
            panic!("range")
        };
        assert!(range.descending);
        assert!(!range.implied_start);
    }
    for source in [
        "reduce reverse 1 … 3 carry 0 as acc let i { return acc + i }",
        "reducta retro 1 … 3 fer 0 ut acc sit i { redde acc + i }",
    ] {
        let result = if source.starts_with("reduce") {
            parse_en(source)
        } else {
            parse_program_la(source)
        };
        assert!(result.success(), "{source}: {:?}", result.errors);
        let StmtKind::Expr(statement) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expression")
        };
        let ExprKind::CarriedReduce(reduction) = &statement.expr.kind else {
            panic!("carried reduction")
        };
        let ExprKind::Range(range) = &reduction.clauses[0].sources[0].kind else {
            panic!("range")
        };
        assert!(range.descending);
        assert!(!range.implied_start);
    }
    // `exclusive desc N` / `inclusive desc N` are retired.
    let retired = parse_en("for exclusive desc 5 let i { print i }");
    assert!(!retired.success(), "exclusive desc must be rejected");
}
