#![allow(clippy::float_cmp)]

//! Parser pins for the contextual `reduce via Op` expression.

use crate::test_support::{
    ParseExpectation, assert_parse_error_issue_la, assert_parse_error_matches_la, parse_ok_la,
    parse_program_la,
};
use radix_syntax::{ExprKind, ReductaOp, StmtKind};

#[test]
fn reduction_head_requires_via_and_known_operator() {
    assert_parse_error_issue_la(
        "functio t(tensor<numerus, [4]> xs) → numerus { reducta ex xs }",
        "reducta_requires_via",
    );
    assert_parse_error_issue_la(
        "functio t(tensor<numerus, [4]> xs) → numerus { reducta via incognitum ex xs }",
        "reducta_unknown_operator",
    );
    for (source, issue) in [
        (
            "functio t(tensor<numerus, [4]> xs) → numerus { reducta ex xs }",
            "reducta_requires_via",
        ),
        (
            "functio t(tensor<numerus, [4]> xs) → numerus { reducta via incognitum ex xs }",
            "reducta_unknown_operator",
        ),
    ] {
        assert_parse_error_matches_la(source, ParseExpectation::Issue(issue));
        assert_parse_error_matches_la(
            source,
            ParseExpectation::Arg {
                name: "operators",
                value: "summa, factum, maxima, minima, argmaxima, argminima, omnia, quilibet, numeratio, prima",
            },
        );
    }
}

#[test]
fn reduction_node_owns_optional_clauses_and_body() {
    let result = parse_ok_la(
        "functio t(tensor<numerus, [8]> xs) → numerus { reducta via summa ex xs apud [i] pro i sit x { redde x } }",
    );
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let statement = &function.body.as_ref().expect("function body").statements[0];
    let StmtKind::Expr(statement) = &statement.kind else {
        panic!("expected expression statement");
    };
    let ExprKind::Reducta(reduction) = &statement.expr.kind else {
        panic!("expected Reduction node");
    };
    assert_eq!(reduction.op, ReductaOp::Sum);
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
        "functio grouped(tensor<fractus, [4]> w, tensor<numerus, [4]> k) → tensor<fractus, [3]> { redde reducta via maxima ex w apud [i] pro [k[i]] vel 0.5 }",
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
    let ExprKind::Reducta(reduction) = &sum.lhs.kind else {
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
    let ExprKind::Reducta(reduction) = &statement.expr.kind else {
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
    let ExprKind::Reducta(reduction) = &statement.expr.kind else {
        panic!("expected a range reduction");
    };
    assert!(
        matches!(reduction.source.kind, ExprKind::Intervallum(_)),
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
        let ExprKind::Reducta(reduction) = &statement.expr.kind else {
            panic!("expected a Reduction node");
        };
        let ExprKind::Intervallum(range) = &reduction.source.kind else {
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
    let ExprKind::Reducta(reduction) = &statement.expr.kind else {
        panic!("expected a Reduction node");
    };
    assert!(reduction.body.is_none());
    assert!(matches!(reduction.source.kind, ExprKind::Intervallum(_)));
}

#[test]
fn body_lookahead_does_not_claim_a_following_call() {
    let result =
        parse_ok_la("functio t(tensor<numerus, [4]> xs) → numerus { reducta via summa ex xs }");
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::Expr(statement) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected expression statement");
    };
    let ExprKind::Reducta(reduction) = &statement.expr.kind else {
        panic!("expected Reduction node");
    };
    assert!(reduction.binding.is_none());
    assert!(reduction.body.is_none());

    let declaration = parse_ok_la(
        "functio t(tensor<numerus, [4]> xs) → numerus { sit numerus total ← reducta via summa ex xs redde total }",
    );
    let program = declaration.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let body = function.body.as_ref().unwrap();
    let StmtKind::Var(local) = &body.statements[0].kind else {
        panic!("expected a following local declaration");
    };
    let ExprKind::Reducta(reduction) = &local.init.as_ref().unwrap().kind else {
        panic!("expected a bodiless reduction initializer");
    };
    assert!(reduction.body.is_none());
    assert_eq!(body.statements.len(), 2);
}

#[test]
fn operator_word_and_head_remain_contextual_identifiers() {
    for source in [
        "functio t() → numerus { summa(2, 3) }",
        "functio t(numerus summa) → numerus { redde summa }",
        "functio t(numerus reducta) → numerus { redde reducta }",
        "functio t(lista<numerus> xs) → vacuum { xs.reducta() }",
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
    let ExprKind::Reducta(reduction) = &statement.expr.kind else {
        panic!("expected Reduction node");
    };
    assert_eq!(reduction.op, ReductaOp::First);
    assert!(reduction.body.is_some());
}

#[test]
fn prima_remains_an_ordinary_identifier_outside_the_via_slot() {
    for source in [
        "functio t(numerus prima) → numerus { redde prima }",
        "functio t(lista<numerus> xs) → numerus ∪ nihil { redde xs.prima(2) }",
    ] {
        assert!(
            parse_program_la(source).success(),
            "source did not parse: {source}"
        );
    }
}

#[test]
fn scan_refuses_the_first_operator() {
    let result = parse_program_la(
        "functio t(tensor<fractus, [4]> xs) → tensor<fractus, [4]> { scan via prima ex xs apud [i] filum f sit v { redde v } }",
    );
    assert!(!result.success(), "scan admits only value-prefix operators");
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
            "apud [i] filum f sit x { redde x } vel 0",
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
            let ExprKind::Reducta(reduction) = &coalesce.lhs.kind else {
                panic!("{source}: expected the reduction on the left");
            };
            assert!(
                reduction.identity.is_none(),
                "{source}: the reduction owns no fallback"
            );
        }
    }
}
