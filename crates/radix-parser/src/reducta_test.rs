#![allow(clippy::float_cmp)]

//! Parser pins for the contextual `reduce via Op` expression.

use crate::test_support::{
    ParseExpectation, assert_parse_error_id_la, assert_parse_error_matches_la, parse_ok_la,
    parse_program_la,
};
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ExprKind, ForGuardPolarity, ReduceOp, StmtKind};

/// The English reader surface for a reduction head, so the joined-source shape
/// is pinned in both locales.
struct ReductionEnPack;

impl KeywordPack for ReductionEnPack {
    fn pack_id(&self) -> &'static str {
        "en-reduction-test"
    }
    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "reduce" => Some("reducta"),
            "via" => Some("via"),
            "sum" => Some("summa"),
            "max" => Some("maxima"),
            "coalesce" => Some("vel"),
            "all" => Some("omnia"),
            "from" => Some("ex"),
            "and" => Some("et"),
            "with" => Some("cum"),
            "let" => Some("sit"),
            "mut" => Some("varia"),
            "per" => Some("pro"),
            "thread" => Some("filum"),
            "range" => Some("ab"),
            "exclusive" => Some("ante"),
            "inclusive" => Some("usque"),
            "return" => Some("redde"),
            "for" => Some("itera"),
            "if" => Some("si"),
            "until" => Some("donec"),
            "while" => Some("dum"),
            "print" => Some("scribe"),
            _ => None,
        }
    }
    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "reducta" => Some("reduce"),
            "via" => Some("via"),
            "summa" => Some("sum"),
            "omnia" => Some("all"),
            "ex" => Some("from"),
            "et" => Some("and"),
            "cum" => Some("with"),
            "sit" => Some("let"),
            "varia" => Some("mut"),
            "pro" => Some("per"),
            "filum" => Some("thread"),
            "ab" => Some("range"),
            "ante" => Some("exclusive"),
            "usque" => Some("inclusive"),
            "redde" => Some("return"),
            "donec" => Some("until"),
            "dum" => Some("while"),
            "si" => Some("if"),
            _ => None,
        }
    }
}

fn parse_ok_en(source: &str) -> ParseResult {
    let result = parse(lex_with_locale_pack(source, &ReductionEnPack));
    assert!(
        result.success(),
        "expected English reduction parse for {source}, got {:?}",
        result.errors
    );
    result
}

/// Return the first expression statement of a one-expression program.
fn expression_statement(result: &ParseResult) -> &radix_syntax::Expr {
    let program = result.program.as_ref().expect("program");
    let StmtKind::Expr(statement) = &program.statements[0].kind else {
        panic!("expected an expression statement");
    };
    &statement.expr
}

#[test]
fn reduction_point_pattern_is_retained_in_both_locales() {
    for result in [
        parse_ok_en("∑ from Grid let [edge, ?] ∴ edge"),
        parse_ok_en("reduce via sum from Grid let [edge, channel] ∴ edge"),
        parse_ok_la("∑ ex Grid sit [edge, ?] ∴ edge"),
        parse_ok_la("reducta via summa ex Grid sit [edge, channel] ∴ edge"),
    ] {
        let ExprKind::Reduce(reduction) = &expression_statement(&result).kind else {
            panic!("reduction")
        };
        assert!(reduction.binding.is_none());
        assert!(
            matches!(&reduction.binding_pattern, Some(radix_syntax::BindingPattern::Array { elements, .. }) if elements.len() == 2)
        );
    }
}

#[test]
fn bodyless_reduction_does_not_claim_following_destructure() {
    let result = parse_ok_en("∑ from xs\nlet [a, b] ← pair");
    let statements = &result.program.as_ref().expect("program").statements;
    assert_eq!(statements.len(), 2);
    let ExprKind::Reduce(reduction) = &expression_statement(&result).kind else {
        panic!("reduction")
    };
    assert!(reduction.body.is_none());
    assert!(reduction.binding_pattern.is_none());
}

#[test]
fn reduction_head_requires_via_and_parses_unknown_word_as_param() {
    let missing_via = "functio t(tensor<signatus, [4]> xs) → signatus { reducta ex xs }";
    crate::test_support::assert_parse_error_id_la(
        missing_via,
        radix_diagnostics::DiagnosticId::ReductionRequiresVia,
    );
    assert_parse_error_matches_la(
        missing_via,
        ParseExpectation::Arg {
            name: "operators",
            value: "summa, factum, maxima, minima, argmaxima, argminima, omnia, quilibet, numeratio, prima",
        },
    );

    let result = parse_ok_la(
        "functio t(tensor<signatus, [4]> xs) → signatus { reducta via incognitum ex xs }",
    );
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::Expr(statement) = &function.body.as_ref().expect("body").statements[0].kind
    else {
        panic!("expected expression statement");
    };
    let ExprKind::Reduce(reduction) = &statement.expr.kind else {
        panic!("expected Reduction node");
    };
    assert!(matches!(
        &reduction.op,
        radix_syntax::ReductionOperator::Param(ident)
            if result.interner.resolve(ident.name) == "incognitum"
    ));
}

#[test]
fn reduction_via_rejects_claimed_non_operator_keyword() {
    let source = "functio t(tensor<signatus, [4]> xs) → signatus { reducta via ex ex xs }";
    crate::test_support::assert_parse_error_id_la(
        source,
        radix_diagnostics::DiagnosticId::ParseReductionUnknownOperator,
    );
    assert_parse_error_matches_la(
        source,
        ParseExpectation::Arg {
            name: "operators",
            value: "summa, factum, maxima, minima, argmaxima, argminima, omnia, quilibet, numeratio, prima",
        },
    );
}

#[test]
fn reduction_node_owns_optional_clauses_and_body() {
    let result = parse_ok_la(
        "functio t(tensor<signatus, [8]> xs) → signatus { reducta via summa ex xs apud [i] pro i sit x { redde x } }",
    );
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let statement = &function.body.as_ref().expect("function body").statements[0];
    let StmtKind::Expr(statement) = &statement.kind else {
        panic!("expected expression statement");
    };
    let ExprKind::Reduce(reduction) = &statement.expr.kind else {
        panic!("expected Reduction node");
    };
    assert!(
        matches!(&reduction.op, radix_syntax::ReductionOperator::Word(op) if *op == ReduceOp::Sum)
    );
    assert_eq!(reduction.apud.len(), 1);
    assert!(reduction.group.is_some());
    assert_eq!(
        result
            .interner
            .resolve(reduction.binding.as_ref().unwrap().name),
        "x"
    );
    assert!(reduction.body.is_some());
}

#[test]
fn a_vel_after_any_reduction_is_the_operator() {
    // Rulings 2026-11-12 item 5 and 2026-11-16: the source is tight, so `vel` after a bare
    // source, a group or a body is the general operator on the reduction's result.
    for source in [
        "functio t(tensor<fractus, [4]> xs) → fractus { redde reducta via maxima ex xs vel 0.5 }",
        "functio grouped(tensor<fractus, [4]> w, tensor<signatus, [4]> k) → tensor<fractus, [3]> { redde reducta via maxima ex w apud [i] pro [k[i]] vel 0.5 }",
        "functio with_body(tensor<fractus, [4]> xs) → fractus { redde reducta via maxima ex xs sit s { redde s } vel 0.5 }",
    ] {
        let result = parse_program_la(source);
        assert!(result.errors.is_empty(), "{source:?}: {:?}", result.errors);
    }
}

#[test]
fn the_source_is_one_operand_a_parenthesized_expression_or_a_range() {
    // Ruling 2026-11-16: a following operator applies to the reduction's result.
    let result = parse_ok_la("reducta via summa ex xs + 1");
    let program = result.program.expect("program");
    let StmtKind::Expr(statement) = &program.statements[0].kind else {
        panic!("expected an expression statement");
    };
    let ExprKind::Binary(sum) = &statement.expr.kind else {
        panic!(
            "expected `(reducta via summa ex xs) + 1`, got {:?}",
            statement.expr.kind
        );
    };
    let ExprKind::Reduce(reduction) = &sum.lhs.kind else {
        panic!("expected the reduction on the left of `+`");
    };
    assert!(
        matches!(reduction.source.kind, ExprKind::Ident(_)),
        "{:?}",
        reduction.source.kind
    );

    let result = parse_ok_la("reducta via summa ex (xs + 1)");
    let program = result.program.expect("program");
    let StmtKind::Expr(statement) = &program.statements[0].kind else {
        panic!("expected an expression statement");
    };
    let ExprKind::Reduce(reduction) = &statement.expr.kind else {
        panic!("expected one reduction over a parenthesized source");
    };
    assert!(
        matches!(reduction.source.kind, ExprKind::Paren(_)),
        "{:?}",
        reduction.source.kind
    );

    let result = parse_ok_la("reducta via summa ex 0 ‥ 4 sit k { redde k }");
    let program = result.program.expect("program");
    let StmtKind::Expr(statement) = &program.statements[0].kind else {
        panic!("expected an expression statement");
    };
    let ExprKind::Reduce(reduction) = &statement.expr.kind else {
        panic!("expected a range reduction");
    };
    assert!(
        matches!(reduction.source.kind, ExprKind::Range(_)),
        "{:?}",
        reduction.source.kind
    );
}

#[test]
fn implied_range_sources_preserve_their_zero_start_identity() {
    for (source, exclusive) in [
        ("reducta via summa ante 4 sit k { redde k }", true),
        ("reducta via summa usque 4 sit k { redde k }", false),
    ] {
        let result = parse_ok_la(source);
        let program = result.program.expect("program");
        let StmtKind::Expr(statement) = &program.statements[0].kind else {
            panic!("expected an expression statement");
        };
        let ExprKind::Reduce(reduction) = &statement.expr.kind else {
            panic!("expected a Reduction node");
        };
        let ExprKind::Range(range) = &reduction.source.kind else {
            panic!("expected a range source");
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

    let result = parse_ok_la("reducta via summa usque 4");
    let program = result.program.expect("program");
    let StmtKind::Expr(statement) = &program.statements[0].kind else {
        panic!("expected an expression statement");
    };
    let ExprKind::Reduce(reduction) = &statement.expr.kind else {
        panic!("expected a Reduction node");
    };
    assert!(reduction.body.is_none());
    assert!(matches!(reduction.source.kind, ExprKind::Range(_)));
}

#[test]
fn body_lookahead_does_not_claim_a_following_call() {
    let result =
        parse_ok_la("functio t(tensor<signatus, [4]> xs) → signatus { reducta via summa ex xs }");
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::Expr(statement) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected expression statement");
    };
    let ExprKind::Reduce(reduction) = &statement.expr.kind else {
        panic!("expected Reduction node");
    };
    assert!(reduction.binding.is_none());
    assert!(reduction.body.is_none());

    let declaration = parse_ok_la(
        "functio t(tensor<signatus, [4]> xs) → signatus { sit signatus total ← reducta via summa ex xs redde total }",
    );
    let program = declaration.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let body = function.body.as_ref().unwrap();
    let StmtKind::Var(local) = &body.statements[0].kind else {
        panic!("expected a following local declaration");
    };
    let ExprKind::Reduce(reduction) = &local.init.as_ref().unwrap().kind else {
        panic!("expected a bodiless reduction initializer");
    };
    assert!(reduction.body.is_none());
    assert_eq!(body.statements.len(), 2);
}

#[test]
fn operator_word_and_head_remain_contextual_identifiers() {
    for source in [
        "functio t() → signatus { summa(2, 3) }",
        "functio t(signatus summa) → signatus { redde summa }",
        "functio t(signatus reducta) → signatus { redde reducta }",
        "functio t(lista<signatus> xs) → vacuum { xs.reducta() }",
    ] {
        assert!(
            parse_program_la(source).success(),
            "source did not parse: {source}"
        );
    }
}

#[test]
fn prima_parses_as_the_first_reduction_operator_after_via() {
    let result = parse_ok_la(
        "functio t(tensor<fractus, [4]> xs) → fractus ∪ nihil { reducta via prima ex xs sit v { redde v ≻ 0.0 } }",
    );
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::Expr(statement) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected expression statement");
    };
    let ExprKind::Reduce(reduction) = &statement.expr.kind else {
        panic!("expected Reduction node");
    };
    assert!(
        matches!(&reduction.op, radix_syntax::ReductionOperator::Word(op) if *op == ReduceOp::First)
    );
    assert!(reduction.body.is_some());
}

#[test]
fn prima_remains_an_ordinary_identifier_outside_the_via_slot() {
    for source in [
        "functio t(signatus prima) → signatus { redde prima }",
        "functio t(lista<signatus> xs) → signatus ∪ nihil { redde xs.prima(2) }",
    ] {
        assert!(
            parse_program_la(source).success(),
            "source did not parse: {source}"
        );
    }
}

#[test]
fn scan_parses_the_first_operator_for_semantic_checking() {
    let result = parse_program_la(
        "functio t(tensor<fractus, [4]> xs) → tensor<fractus, [4]> { scan via prima ex xs apud [i] filum lane sit v { redde v } }",
    );
    assert!(
        result.success(),
        "scan operator should reach semantic checking"
    );
}

#[test]
fn no_reduction_operator_owns_a_fallback_clause() {
    for op in [
        "summa",
        "factum",
        "maxima",
        "minima",
        "argmaxima",
        "argminima",
        "omnia",
        "quilibet",
        "numeratio",
        "prima",
    ] {
        for tail in [
            "vel 0",
            "apud [i] vel 0",
            "sit x { redde x } vel 0",
            "apud [i] filum lane sit x { redde x } vel 0",
        ] {
            let source = format!("reducta via {op} ex xs {tail}");
            let result = parse_program_la(&source);
            let program = result
                .program
                .as_ref()
                .unwrap_or_else(|| panic!("{source}: {:?}", result.errors));
            assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
            let StmtKind::Expr(statement) = &program.statements[0].kind else {
                panic!("{source}: expected an expression statement");
            };
            let ExprKind::Binary(coalesce) = &statement.expr.kind else {
                panic!(
                    "{source}: expected the general coalesce, got {:?}",
                    statement.expr.kind
                );
            };
            let ExprKind::Reduce(reduction) = &coalesce.lhs.kind else {
                panic!("{source}: expected the reduction on the left");
            };
            assert!(
                reduction.identity.is_none(),
                "{source}: the reduction owns no fallback"
            );
        }
    }
}

#[test]
fn lockstep_sources_and_binders_parse_in_latin() {
    let result = parse_ok_la("reducta via summa ex a cum b sit x cum y { redde x * y }");
    let ExprKind::Reduce(reduction) = &expression_statement(&result).kind else {
        panic!("expected a Reduction node");
    };
    assert_eq!(reduction.lockstep.len(), 1);
    assert!(matches!(reduction.source.kind, ExprKind::Ident(_)));
    assert!(matches!(reduction.lockstep[0].kind, ExprKind::Ident(_)));
    assert_eq!(
        result
            .interner
            .resolve(reduction.binding.as_ref().unwrap().name),
        "x"
    );
    assert_eq!(reduction.lockstep_bindings.len(), 1);
    assert_eq!(
        result.interner.resolve(reduction.lockstep_bindings[0].name),
        "y"
    );
    assert!(reduction.body.is_some());
}

#[test]
fn lockstep_sources_and_binders_parse_in_english() {
    let result = parse_ok_en("reduce via sum from a with b let x with y { return x * y }");
    let ExprKind::Reduce(reduction) = &expression_statement(&result).kind else {
        panic!("expected a Reduction node");
    };
    assert_eq!(reduction.lockstep.len(), 1);
    assert!(matches!(reduction.source.kind, ExprKind::Ident(_)));
    assert!(matches!(reduction.lockstep[0].kind, ExprKind::Ident(_)));
    assert_eq!(
        result
            .interner
            .resolve(reduction.binding.as_ref().unwrap().name),
        "x"
    );
    assert_eq!(
        result.interner.resolve(reduction.lockstep_bindings[0].name),
        "y"
    );
    assert!(reduction.body.is_some());
}

#[test]
fn a_logical_and_on_a_reduction_result_stays_a_binary_operator() {
    let unparenthesized = parse(lex_with_locale_pack(
        "reduce via all from flags and ready",
        &ReductionEnPack,
    ));
    assert!(unparenthesized.errors.iter().any(|error| {
        error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::LockstepAndRetired)
    }));

    let result = parse_ok_en("(reduce via all from f) and r");
    let ExprKind::Binary(and) = &expression_statement(&result).kind else {
        panic!("expected the logical AND on the reduction result");
    };
    assert_eq!(and.op, radix_syntax::BinOp::And);
    assert!(matches!(and.rhs.kind, ExprKind::Ident(_)));
    let ExprKind::Paren(inner) = &and.lhs.kind else {
        panic!("expected the parenthesized reduction on the left");
    };
    let ExprKind::Reduce(reduction) = &inner.kind else {
        panic!("expected a Reduction node inside the parentheses");
    };
    assert!(reduction.lockstep.is_empty());
}

#[test]
fn three_lockstep_sources_end_before_the_next_operator() {
    let result = parse_ok_en(
        "reduce via sum from a with b with c let x with y with z { return x + y + z } + 1",
    );
    let ExprKind::Binary(sum) = &expression_statement(&result).kind else {
        panic!("expected addition after reduction");
    };
    assert_eq!(sum.op, radix_syntax::BinOp::Add);
    let ExprKind::Reduce(reduction) = &sum.lhs.kind else {
        panic!("expected reduction");
    };
    assert_eq!(reduction.lockstep.len(), 2);
    assert_eq!(reduction.lockstep_bindings.len(), 2);
}

#[test]
fn parenthesized_additive_range_bounds_bind_the_reduction_body() {
    let result = parse_ok_en("reduce via sum from (a + 1) ‥ (b + 1) let k { return k }");
    let ExprKind::Reduce(reduction) = &expression_statement(&result).kind else {
        panic!("expected a reduction");
    };
    assert!(reduction.body.is_some());
    let ExprKind::Range(range) = &reduction.source.kind else {
        panic!("expected a range source");
    };
    assert!(matches!(range.kind, radix_syntax::RangeKind::Exclusive));
    assert!(range.step.is_none());
    for bound in [&range.start, &range.end] {
        let ExprKind::Paren(inner) = &bound.kind else {
            panic!("expected a parenthesized bound");
        };
        let ExprKind::Binary(sum) = &inner.kind else {
            panic!("expected an additive bound");
        };
        assert_eq!(sum.op, radix_syntax::BinOp::Add);
    }
}

#[test]
fn a_tight_reduction_source_still_leaves_the_following_operator() {
    let result = parse_ok_en("reduce via sum from xs + 1");
    let ExprKind::Binary(sum) = &expression_statement(&result).kind else {
        panic!("expected `(reduce via sum from xs) + 1`");
    };
    assert_eq!(sum.op, radix_syntax::BinOp::Add);
    assert!(matches!(sum.lhs.kind, ExprKind::Reduce(_)));
}

#[test]
fn a_for_head_still_owns_the_cum_between_its_sources() {
    // A bare reduce source stays refused by the loop-source rule, but its `cum`
    // must reach the enclosing clause rather than the reduction's lockstep head.
    let result = parse_program_la("itera ex reducta via summa ex xs cum ys sit x cum y { tacet }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::For(stmt) = &program.statements[0].kind else {
        panic!("expected itera");
    };
    assert_eq!(stmt.clauses[0].sources.len(), 2);
    let ExprKind::Reduce(reduction) = &stmt.clauses[0].sources[0].kind else {
        panic!("expected the first loop source to be a reduction");
    };
    assert!(reduction.lockstep.is_empty());
    assert!(
        result.errors.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopSourceSortReduceUnbound)),
        "expected the existing loop-source refusal, got {:?}",
        result.errors
    );
}

#[test]
fn a_for_head_owns_the_join_after_a_range_reduction_source() {
    for source in [
        "itera ex reducta via summa ante 4 cum ys sit x cum y { tacet }",
        "itera ex reducta via summa ex 0 ‥ 4 cum ys sit x cum y { tacet }",
    ] {
        let result = parse_program_la(source);
        let program = result.program.as_ref().expect("program");
        let StmtKind::For(stmt) = &program.statements[0].kind else {
            panic!("expected itera: {source}");
        };
        assert_eq!(stmt.clauses[0].sources.len(), 2, "{source}");
        let ExprKind::Reduce(reduction) = &stmt.clauses[0].sources[0].kind else {
            panic!("expected reduction: {source}");
        };
        assert!(
            matches!(reduction.source.kind, ExprKind::Range(_)),
            "{source}"
        );
        assert!(reduction.lockstep.is_empty(), "{source}");
        assert!(
            result.errors.iter().any(|error| error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ForLoopSourceSortReduceUnbound)),
            "{source}: {:?}",
            result.errors
        );
    }
}

#[test]
fn a_call_argument_after_a_reduction_source_is_not_a_comma_clause() {
    let result = parse_ok_en("f(reduce via sum from xs, y)");
    let ExprKind::Call(call) = &expression_statement(&result).kind else {
        panic!("expected a call");
    };
    assert_eq!(call.args.len(), 2);
    assert!(matches!(call.args[0].value.kind, ExprKind::Reduce(_)));
}

#[test]
fn lockstep_refusals_carry_their_named_issue() {
    for (source, id) in [
        (
            "reducta via summa ex a cum b",
            radix_diagnostics::DiagnosticId::ReductionLockstepRequiresBody,
        ),
        (
            "reducta via summa ex a cum b sit x { redde x }",
            radix_diagnostics::DiagnosticId::ReductionLockstepBinderArity,
        ),
        (
            "reducta via summa ex a sit x cum y { redde x }",
            radix_diagnostics::DiagnosticId::ReductionLockstepBinderArity,
        ),
        (
            "reducta via summa ex a cum b pro k sit x cum y { redde x }",
            radix_diagnostics::DiagnosticId::ReductionLockstepGroupRefused,
        ),
        (
            "reducta via summa ex a, ex b sit x { redde x }",
            radix_diagnostics::DiagnosticId::ReductionCommaClause,
        ),
    ] {
        assert_parse_error_id_la(source, id);
    }
}

#[test]
fn written_ranges_parse_in_lockstep_heads() {
    for (source, latin, first_range) in [
        (
            "reducta via summa ex 0 ‥ 4 cum b sit x cum y { redde x }",
            true,
            true,
        ),
        (
            "reducta via summa ex a cum 0 ‥ 4 sit x cum y { redde x }",
            true,
            false,
        ),
        (
            "reduce via sum from 0 ‥ 4 with b let x with y { return x }",
            false,
            true,
        ),
        (
            "reduce via sum from a with 0 ‥ 4 let x with y { return x }",
            false,
            false,
        ),
    ] {
        let result = if latin {
            parse_ok_la(source)
        } else {
            parse_ok_en(source)
        };
        let ExprKind::Reduce(reduction) = &expression_statement(&result).kind else {
            panic!("expected reduction: {source}");
        };
        assert_eq!(reduction.lockstep.len(), 1);
        assert_eq!(
            matches!(reduction.source.kind, ExprKind::Range(_)),
            first_range
        );
        assert_eq!(
            matches!(reduction.lockstep[0].kind, ExprKind::Range(_)),
            !first_range
        );
    }
}

#[test]
fn binder_arity_names_the_expected_and_actual_counts() {
    assert_parse_error_matches_la(
        "reducta via summa ex a cum b sit [x, y] ∴ x",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::ReductionLockstepBinderArity,
            &[("expected", "2"), ("actual", "1")],
        ),
    );
    assert_parse_error_matches_la(
        "reducta via summa ex a cum b sit x { redde x }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::ReductionLockstepBinderArity,
            &[("expected", "2"), ("actual", "1")],
        ),
    );
    assert_parse_error_matches_la(
        "reducta via summa ex a sit x cum y { redde x }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::ReductionLockstepBinderArity,
            &[("expected", "1"), ("actual", "2")],
        ),
    );
}

#[test]
fn reduction_binder_conversion_tails_survive_filters_and_compact_bodies() {
    let result = parse_ok_la(
        "reducta via summa ex xs cum ys sit x ↦ f32 via hex ⊥ 0 cum y ↦ i32 si x ≻ 0 ∴ x + y",
    );
    let ExprKind::Reduce(reduction) = &expression_statement(&result).kind else {
        panic!("expected Reducta expression");
    };
    let first = reduction.binding_conversion.as_ref().expect("primary tail");
    assert!(matches!(
        &first.target,
        radix_syntax::ConversionTarget::Explicit(_)
    ));
    assert!(first.via.is_some());
    assert!(first.recovery.is_some());
    assert_eq!(reduction.lockstep_binding_conversions.len(), 1);
    assert!(matches!(
        &reduction.lockstep_binding_conversions[0]
            .as_ref()
            .expect("lockstep tail")
            .target,
        radix_syntax::ConversionTarget::Explicit(_)
    ));
    assert_eq!(reduction.filters.len(), 1);
    let body = reduction.body.as_ref().expect("compact body");
    assert_eq!(body.statements.len(), 1);
    assert!(matches!(body.statements[0].kind, StmtKind::Return(_)));

    let retired = parse_program_la("reducta via summa ex xs cum ys sit x cum y ↦ 0‥10 ∴ x + y");
    assert!(
        !retired.success(),
        "lockstep binder conversion tail must reject retired numeric interval target"
    );
}

#[test]
fn reduction_conversion_recovery_comparisons_preserve_body_and_diagnostic() {
    for body in ["∴ x", "{ redde x }"] {
        let source = format!("reducta via summa ex xs sit x ↦ lista<lista<i32>> ⊥ (a < b) {body}");
        let result = parse_program_la(&source);
        assert_eq!(result.errors.len(), 1, "{source}: {:?}", result.errors);
        assert!(
            result.errors[0].diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ComparisonAsciiRetired)
        );
        let ExprKind::Reduce(reduction) = &expression_statement(&result).kind else {
            panic!("expected reduction: {source}");
        };
        assert!(
            reduction
                .binding_conversion
                .as_ref()
                .unwrap()
                .recovery
                .is_some()
        );
        assert!(reduction.body.is_some());
    }
    let result =
        parse_ok_la("reducta via summa ex xs sit x ↦ lista<lista<i32>> ⊥ (a ≺ b) si x ≻ 0 ∴ x");
    let ExprKind::Reduce(reduction) = &expression_statement(&result).kind else {
        panic!("expected reduction");
    };
    assert!(
        reduction
            .binding_conversion
            .as_ref()
            .unwrap()
            .recovery
            .is_some()
    );
    assert_eq!(reduction.filters.len(), 1);
    assert!(reduction.body.is_some());
}

#[test]
fn for_and_reduce_heads_accept_filter_guards() {
    let for_en = parse_ok_en("for from xs let x if x ≻ 0 and x ≺ 10 { print x }");
    let StmtKind::For(itera) = &for_en.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera statement");
    };
    assert!(itera.guard.is_none());
    assert!(itera.filter.is_some());

    let for_la = parse_ok_la("itera ex xs sit x si x ≻ 0 { scribe x }");
    let StmtKind::For(itera_la) = &for_la.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera statement");
    };
    assert!(itera_la.guard.is_none());
    assert!(itera_la.filter.is_some());

    let for_both = parse_ok_en("for from xs let x until x ≡ 0 if x ≻ 0 { print x }");
    let StmtKind::For(itera_both) = &for_both.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera statement");
    };
    assert_eq!(
        itera_both.guard.as_ref().map(|g| g.polarity),
        Some(ForGuardPolarity::Until)
    );
    assert!(itera_both.filter.is_some());

    let for_while_both = parse_ok_en("for from xs let x while x ≢ 0 if x ≻ 0 { print x }");
    let StmtKind::For(itera_while_both) =
        &for_while_both.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected itera statement");
    };
    assert_eq!(
        itera_while_both.guard.as_ref().map(|g| g.polarity),
        Some(ForGuardPolarity::While)
    );
    assert!(itera_while_both.filter.is_some());

    let for_no_binder = parse_ok_en("for ∞ until done { print 1 }");
    let StmtKind::For(itera_nb) = &for_no_binder.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected itera statement");
    };
    assert_eq!(
        itera_nb.guard.as_ref().map(|g| g.polarity),
        Some(ForGuardPolarity::Until)
    );
    assert!(itera_nb.filter.is_none());

    let for_while_no_binder = parse_ok_en("for ∞ while keep_going { print 1 }");
    let StmtKind::For(itera_wnb) =
        &for_while_no_binder.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected itera statement");
    };
    assert_eq!(
        itera_wnb.guard.as_ref().map(|g| g.polarity),
        Some(ForGuardPolarity::While)
    );
    assert!(itera_wnb.filter.is_none());

    let red_en = parse_ok_en("reduce via sum from xs let x if x ≻ 0 if x ≺ 10 { return 2 * x }");
    let ExprKind::Reduce(red) = &expression_statement(&red_en).kind else {
        panic!("expected reducta expression");
    };
    assert_eq!(red.filters.len(), 2);
    assert!(red.body.is_some());

    let red_la = parse_ok_la("reducta via summa ex xs sit x si x ≻ 0 { redde 2 * x }");
    let ExprKind::Reduce(red_la) = &expression_statement(&red_la).kind else {
        panic!("expected reducta expression");
    };
    assert_eq!(red_la.filters.len(), 1);
    assert!(red_la.body.is_some());

    // Inside a `for` loop source, `sit x si cond { ... }` still belongs to the enclosing `for` loop.
    let nested = parse_program_la("itera ex reducta via summa ex xs sit x si x ≻ 0 { scribe x }");
    let StmtKind::For(outer) = &nested.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected outer itera statement");
    };
    assert!(outer.filter.is_some());
    let ExprKind::Reduce(inner) = &outer.clauses[0].sources[0].kind else {
        panic!("expected inner reducta source");
    };
    assert!(inner.filters.is_empty());
    assert!(inner.body.is_none());
}

#[test]
fn parses_glyph_heads_and_compact_therefore_bodies() {
    for (source, expected_op) in [
        ("∑ ex xs sit x ∴ 2 * x", ReduceOp::Sum),
        ("∏ ex xs sit x ∴ x + 1", ReduceOp::Product),
        ("∀ ex xs sit x ∴ x ≻ 0", ReduceOp::All),
        ("∃ ex xs sit x ∴ x ≡ 0", ReduceOp::Any),
    ] {
        let result = parse_ok_la(source);
        let ExprKind::Reduce(reduction) = &expression_statement(&result).kind else {
            panic!("expected Reducta for {source}");
        };
        assert!(
            matches!(&reduction.op, radix_syntax::ReductionOperator::Word(op) if *op == expected_op)
        );
        let body = reduction.body.as_ref().expect("compact body");
        assert_eq!(body.statements.len(), 1);
        assert!(matches!(body.statements[0].kind, StmtKind::Return(_)));
    }

    let en = parse_ok_en("∑ from s with t let x with y ∴ x * y");
    let ExprKind::Reduce(lockstep) = &expression_statement(&en).kind else {
        panic!("expected lockstep Reducta");
    };
    assert!(
        matches!(&lockstep.op, radix_syntax::ReductionOperator::Word(op) if *op == ReduceOp::Sum)
    );
    assert_eq!(lockstep.lockstep.len(), 1);
    assert_eq!(lockstep.lockstep_bindings.len(), 1);
    let body = lockstep.body.as_ref().expect("compact body");
    assert_eq!(body.statements.len(), 1);
    assert!(matches!(body.statements[0].kind, StmtKind::Return(_)));
}

#[test]
fn parses_glyph_head_without_body_and_with_implied_range() {
    let bare = parse_ok_en("∀ from flags");
    let ExprKind::Reduce(reduction) = &expression_statement(&bare).kind else {
        panic!("expected Reducta");
    };
    assert!(
        matches!(&reduction.op, radix_syntax::ReductionOperator::Word(op) if *op == ReduceOp::All)
    );
    assert!(reduction.body.is_none());

    let ranged = parse_ok_en("∑ exclusive n let k ∴ k * k");
    let ExprKind::Reduce(reduction) = &expression_statement(&ranged).kind else {
        panic!("expected Reducta");
    };
    assert!(
        matches!(&reduction.op, radix_syntax::ReductionOperator::Word(op) if *op == ReduceOp::Sum)
    );
    assert!(matches!(reduction.source.kind, ExprKind::Range(_)));
    assert!(reduction.body.is_some());
}

#[test]
fn reduction_binder_type_before_name_is_refused() {
    for body in ["{ redde j }", "∴ j"] {
        assert_parse_error_matches_la(
            &format!("reducta via summa ante 16 sit f32 j {body}"),
            ParseExpectation::IdAndArgs(
                radix_diagnostics::DiagnosticId::ReductionBinderTypeBeforeName,
                &[("type", "f32"), ("binder", "j")],
            ),
        );
    }
}

#[test]
fn retired_lockstep_and_reduction() {
    for source in [
        "reduce via sum from a and b",
        "reduce via sum exclusive 4 and xs",
        "reduce via sum exclusive -4 and xs",
    ] {
        let result = parse(lex_with_locale_pack(source, &ReductionEnPack));
        assert!(
            result.errors.iter().any(|error| error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LockstepAndRetired)),
            "{source}: {:?}",
            result.errors
        );
    }
    assert_parse_error_id_la(
        "reducta via summa ex a et b",
        radix_diagnostics::DiagnosticId::LockstepAndRetired,
    );
    assert_parse_error_id_la(
        "reducta via summa ex a cum b varia x et y { redde x }",
        radix_diagnostics::DiagnosticId::LockstepAndRetired,
    );
    for source in [
        "reduce via sum from xs + 1 and ready",
        "reduce via max from xs coalesce 0 and ready",
        "reduce via sum from xs ≡ 1 and ready",
    ] {
        let parsed = parse_ok_en(source);
        let ExprKind::Binary(and) = &expression_statement(&parsed).kind else {
            panic!("expected result-AND: {source}");
        };
        assert_eq!(and.op, radix_syntax::BinOp::And);
    }
    for source in [
        "reduce via sum from a and b let x and y { return x }",
        "reduce via sum from a and b and c let x and y and z { return x }",
        "reduce via sum from a.items() and b.items() let x and y { return x }",
    ] {
        let result = parse(lex_with_locale_pack(source, &ReductionEnPack));
        assert!(
            result.errors.iter().any(|error| error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LockstepAndRetired)),
            "{source}: {:?}",
            result.errors
        );
    }
    assert_parse_error_id_la(
        "reducta via summa ex a et b sit x et y { redde x }",
        radix_diagnostics::DiagnosticId::LockstepAndRetired,
    );
    // The retired join is diagnosed in either position: sources joined by
    // `and` over `with` binders, and `with` sources over `and` binders.
    for source in [
        "reduce via sum from a and b let x with y { return x }",
        "reduce via sum from a with b let x and y { return x }",
        "reduce via sum from a with b let x with y and z { return x }",
    ] {
        let result = parse(lex_with_locale_pack(source, &ReductionEnPack));
        assert!(
            result.errors.iter().any(|error| error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LockstepAndRetired)),
            "{source}: {:?}",
            result.errors
        );
    }
    assert_parse_error_id_la(
        "reducta via summa ex a et b sit x cum y { redde x }",
        radix_diagnostics::DiagnosticId::LockstepAndRetired,
    );
    assert_parse_error_id_la(
        "reducta via summa ex a cum b sit x et y { redde x }",
        radix_diagnostics::DiagnosticId::LockstepAndRetired,
    );
    assert_parse_error_id_la(
        "reducta via summa ex a cum b sit x cum y et z { redde x }",
        radix_diagnostics::DiagnosticId::LockstepAndRetired,
    );
    for source in [
        "reducta via summa ex a cum b sit x ↦ f32 et y ∴ x",
        "reducta via summa ex a et b sit x ↦ f32 cum y ∴ x",
        "reducta via summa ex a cum b cum c sit x cum y ↦ f32 via hex ⊥ 0 et z ∴ x",
    ] {
        crate::test_support::assert_parse_error_id_la(
            source,
            radix_diagnostics::DiagnosticId::LockstepAndRetired,
        );
    }
    let _ = parse_ok_la("reducta via summa ex a cum b sit x ↦ f32 via hex ⊥ 0 cum y ∴ x");
    parse_ok_en("reduce via sum from (a and b) let x { return x }");
    let joined = parse_ok_en("reduce via sum from a with b let x with y { return x }");
    let ExprKind::Reduce(reduction) = &expression_statement(&joined).kind else {
        panic!("expected a Reduction node");
    };
    assert_eq!(reduction.lockstep.len(), 1);
    assert_eq!(reduction.lockstep_bindings.len(), 1);
}

#[test]
fn reduction_via_rejects_operator_glyph() {
    assert_parse_error_id_la(
        "functio t(tensor<signatus, [4]> xs) → signatus { reducta via ∑ ex xs }",
        radix_diagnostics::DiagnosticId::ParseReductionUnknownOperator,
    );
}

#[test]
fn for_until_guards_order_cardinality_and_reduction_refusals() {
    // Valid lockstep + until + if in both locales.
    let en = parse_ok_en("for from a with b let x with y until x ≡ 0 if y ≻ 0 { print x }");
    let StmtKind::For(itera) = &en.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected for statement");
    };
    assert_eq!(
        itera.guard.as_ref().map(|g| g.polarity),
        Some(ForGuardPolarity::Until)
    );
    assert!(itera.filter.is_some());

    let la = parse_ok_la("itera ex a cum b sit x cum y donec x ≡ 0 si y ≻ 0 { scribe x }");
    let StmtKind::For(itera_la) = &la.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera statement");
    };
    assert_eq!(
        itera_la.guard.as_ref().map(|g| g.polarity),
        Some(ForGuardPolarity::Until)
    );
    assert!(itera_la.filter.is_some());

    // Valid lockstep + while + if in both locales.
    let en_while = parse_ok_en("for from a with b let x with y while x ≢ 0 if y ≻ 0 { print x }");
    let StmtKind::For(itera_while) = &en_while.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected for statement");
    };
    assert_eq!(
        itera_while.guard.as_ref().map(|g| g.polarity),
        Some(ForGuardPolarity::While)
    );
    assert!(itera_while.filter.is_some());

    let la_while = parse_ok_la("itera ex a cum b sit x cum y dum x ≢ 0 si y ≻ 0 { scribe x }");
    let StmtKind::For(itera_la_while) = &la_while.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected itera statement");
    };
    assert_eq!(
        itera_la_while.guard.as_ref().map(|g| g.polarity),
        Some(ForGuardPolarity::While)
    );
    assert!(itera_la_while.filter.is_some());

    // `until` / `donec` stays contextual outside loop heads.
    parse_ok_en("let signed until ← 1\nprint until");
    let _ = parse_ok_la("sit signatus donec ← 1\nscribe donec");

    // Refused order, cardinality, mutual exclusivity, and reductions on `for` heads.
    for (source, expected_issue) in [
        (
            "itera ex xs sit x si x ≻ 0 donec x ≡ 5 { scribe x }",
            radix_diagnostics::DiagnosticId::ForLoopUntilAfterFilter,
        ),
        (
            "itera ex xs sit x si x ≻ 0 dum x ≺ 5 { scribe x }",
            radix_diagnostics::DiagnosticId::ForLoopWhileAfterFilter,
        ),
        (
            "itera ex xs sit x donec x ≡ 0 donec x ≡ 5 { scribe x }",
            radix_diagnostics::DiagnosticId::ForLoopDuplicateUntil,
        ),
        (
            "itera ex xs sit x dum x ≻ 0 dum x ≺ 5 { scribe x }",
            radix_diagnostics::DiagnosticId::ForLoopDuplicateWhile,
        ),
        (
            "itera ex xs sit x dum x ≻ 0 donec x ≡ 5 { scribe x }",
            radix_diagnostics::DiagnosticId::ForLoopMixedTerminationGuards,
        ),
        (
            "itera ex xs sit x donec x ≡ 0 dum x ≺ 5 { scribe x }",
            radix_diagnostics::DiagnosticId::ForLoopMixedTerminationGuards,
        ),
        (
            "itera ex xs sit x si x ≻ 0 si x ≺ 10 { scribe x }",
            radix_diagnostics::DiagnosticId::ForLoopDuplicateFilter,
        ),
        (
            "reducta via summa ex xs sit x donec x ≡ 0 { redde x }",
            radix_diagnostics::DiagnosticId::ReduceUntilRefused,
        ),
        (
            "∑ ex xs sit x donec x ≡ 0 ∴ x",
            radix_diagnostics::DiagnosticId::ReduceUntilRefused,
        ),
        (
            "reducta via summa ex xs donec flag",
            radix_diagnostics::DiagnosticId::ReduceUntilRefused,
        ),
        (
            "reducta via summa ex xs sit x dum x ≻ 0 { redde x }",
            radix_diagnostics::DiagnosticId::ReduceWhileRefused,
        ),
        (
            "∑ ex xs sit x dum x ≻ 0 ∴ x",
            radix_diagnostics::DiagnosticId::ReduceWhileRefused,
        ),
        (
            "reducta via summa ex xs dum flag",
            radix_diagnostics::DiagnosticId::ReduceWhileRefused,
        ),
    ] {
        crate::test_support::assert_parse_error_id_la(source, expected_issue);
    }

    // English surface produces the same structured issues.
    for (source, expected_issue) in [
        (
            "for from xs let x if x ≻ 0 until x ≡ 5 { print x }",
            radix_diagnostics::DiagnosticId::ForLoopUntilAfterFilter,
        ),
        (
            "for from xs let x if x ≻ 0 while x ≺ 5 { print x }",
            radix_diagnostics::DiagnosticId::ForLoopWhileAfterFilter,
        ),
        (
            "for from xs let x until x ≡ 0 until x ≡ 5 { print x }",
            radix_diagnostics::DiagnosticId::ForLoopDuplicateUntil,
        ),
        (
            "for from xs let x while x ≻ 0 while x ≺ 5 { print x }",
            radix_diagnostics::DiagnosticId::ForLoopDuplicateWhile,
        ),
        (
            "for from xs let x while x ≻ 0 until x ≡ 5 { print x }",
            radix_diagnostics::DiagnosticId::ForLoopMixedTerminationGuards,
        ),
        (
            "for from xs let x until x ≡ 0 while x ≺ 5 { print x }",
            radix_diagnostics::DiagnosticId::ForLoopMixedTerminationGuards,
        ),
        (
            "for from xs let x if x ≻ 0 if x ≺ 10 { print x }",
            radix_diagnostics::DiagnosticId::ForLoopDuplicateFilter,
        ),
        (
            "reduce via sum from xs let x until x ≡ 0 { return x }",
            radix_diagnostics::DiagnosticId::ReduceUntilRefused,
        ),
        (
            "∑ from xs let x until x ≡ 0 ∴ x",
            radix_diagnostics::DiagnosticId::ReduceUntilRefused,
        ),
        (
            "reduce via sum from xs let x while x ≻ 0 { return x }",
            radix_diagnostics::DiagnosticId::ReduceWhileRefused,
        ),
        (
            "∑ from xs let x while x ≻ 0 ∴ x",
            radix_diagnostics::DiagnosticId::ReduceWhileRefused,
        ),
    ] {
        let result = parse(lex_with_locale_pack(source, &ReductionEnPack));
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.diagnostic_id == Some(expected_issue)),
            "{source}: expected {expected_issue:?}, got {:?}",
            result.errors
        );
    }
}
