//! Parser pins for the source-shaped ordered prefix expression.

use crate::test_support::{parse_ok_la, parse_program_la};
use radix_syntax::{BinOp, ExprKind, ReduceOp, ScanTotal, SortDirection, StmtKind};

#[test]
fn scan_binder_conversion_tail_is_retained_and_type_before_name_is_refused() {
    let source = "functio t(tensor<numerus, [4]> xs) → tensor<f32, [4]> { redde scan via summa ex xs apud [i] filum lane sit j ↦ f32 { redde j } }";
    let result = parse_ok_la(source);
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::Return(statement) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected return");
    };
    let ExprKind::Scan(scan) = &statement.value.as_ref().expect("return value").kind else {
        panic!("expected Scan node");
    };
    let tail = scan
        .binding_conversion
        .as_ref()
        .expect("head conversion tail");
    assert!(matches!(
        tail.target,
        radix_syntax::ConversionTarget::Explicit(_)
    ));

    let bad = parse_program_la(
        "functio t(tensor<numerus, [4]> xs) → tensor<numerus, [4]> { redde scan via summa ex xs apud [i] filum lane sit f32 j { redde j } }",
    );
    let error = bad
        .errors
        .iter()
        .find(|error| error.kind == crate::ParseErrorKind::BlockAbsent)
        .expect("PARSE022");
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "issue")
            .map(|arg| arg.value.as_str()),
        Some("scan_binder_type_before_name")
    );
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "type")
            .map(|arg| arg.value.as_str()),
        Some("f32")
    );
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "binder")
            .map(|arg| arg.value.as_str()),
        Some("j")
    );
}

#[test]
fn scan_node_keeps_default_inclusive_row_major_order() {
    let source = "functio t(tensor<numerus, [4]> xs) → tensor<numerus, [4]> { redde scan via summa ex xs apud [i] filum lane sit value { redde value } }";
    let result = parse_ok_la(source);
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::Return(statement) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected return");
    };
    let ExprKind::Scan(scan) = &statement.value.as_ref().expect("return value").kind else {
        panic!("expected Scan node");
    };
    assert!(matches!(&scan.op, radix_syntax::ReductionOperator::Word(op) if *op == ReduceOp::Sum));
    assert_eq!(scan.total, ScanTotal::Inclusive);
    assert_eq!(scan.order, SortDirection::Ascending);
    assert_eq!(scan.apud.len(), 1);
    assert!(scan.group.is_none());
    assert_eq!(result.interner.resolve(scan.filum.name), "lane");
    assert_eq!(result.interner.resolve(scan.binding.name), "value");
}

#[test]
fn scan_node_keeps_explicit_total_order_and_group_clauses() {
    let source = "functio t(tensor<numerus, [4]> xs, tensor<numerus, [4]> keys) → tensor<numerus, [4]> { redde scan via summa total exclusive ex xs apud [i] pro keys[i] order descendens filum lane sit value { redde value } }";
    let result = parse_ok_la(source);
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::Return(statement) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected return");
    };
    let ExprKind::Scan(scan) = &statement.value.as_ref().expect("return value").kind else {
        panic!("expected Scan node");
    };
    assert_eq!(scan.total, ScanTotal::Exclusive);
    assert_eq!(scan.order, SortDirection::Descending);
    assert!(scan.group.is_some());
}

#[test]
fn trailing_coalesce_wraps_the_whole_scan_expression() {
    let source = "functio t(tensor<numerus, [4]> xs) → tensor<numerus, [4]> { redde scan via summa ex xs apud [i] filum lane sit value { redde value } vel xs }";
    let result = parse_ok_la(source);
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::Return(statement) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected return");
    };
    let ExprKind::Binary(coalesce) = &statement.value.as_ref().expect("return value").kind else {
        panic!("expected outer coalesce");
    };
    assert_eq!(coalesce.op, BinOp::Coalesce);
    assert!(matches!(&coalesce.lhs.kind, ExprKind::Scan(_)));
}

#[test]
fn scan_retains_positional_operators_for_semantic_refusal() {
    for (word, expected) in [
        ("prima", ReduceOp::First),
        ("argmaxima", ReduceOp::ArgMax),
        ("argminima", ReduceOp::ArgMin),
    ] {
        let source = format!(
            "functio t(tensor<numerus, [4]> xs) → tensor<numerus, [4]> {{ redde scan via {word} ex xs apud [i] filum lane sit value {{ redde value }} }}"
        );
        let result = parse_ok_la(&source);
        let program = result.program.expect("program");
        let StmtKind::Func(function) = &program.statements[0].kind else {
            panic!("expected function")
        };
        let StmtKind::Return(statement) = &function.body.as_ref().unwrap().statements[0].kind
        else {
            panic!("expected return")
        };
        let ExprKind::Scan(scan) = &statement.value.as_ref().unwrap().kind else {
            panic!("expected scan")
        };
        assert!(matches!(&scan.op, radix_syntax::ReductionOperator::Word(op) if *op == expected));
    }
}

#[test]
fn scan_order_rejects_a_declared_policy_parameter_and_glyph() {
    for order in ["V", "unknown", "∑"] {
        let source = format!(
            "functio t<via V>(tensor<numerus, [4]> xs) → tensor<numerus, [4]> {{ redde scan via summa ex xs apud [i] order {order} filum lane sit value {{ redde value }} }}"
        );
        let result = parse_program_la(&source);
        let error = result
            .errors
            .iter()
            .find(|error| {
                error.kind == crate::ParseErrorKind::Expected
                    && error
                        .args
                        .iter()
                        .any(|arg| arg.name == "issue" && arg.value == "expected_keyword")
                    && error
                        .args
                        .iter()
                        .any(|arg| arg.name == "keyword" && arg.value == "ascendens aut descendens")
            })
            .unwrap_or_else(|| panic!("{order}: {:?}", result.errors));
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            order
        );
    }
}

#[test]
fn scan_via_rejects_claimed_non_operator_keyword() {
    let source = "functio t(tensor<numerus, [4]> xs) → tensor<numerus, [4]> { redde scan via ex ex xs apud [i] filum lane sit value { redde value } }";
    let result = parse_program_la(source);
    assert!(
        result.errors.iter().any(|error| {
            error.kind == crate::ParseErrorKind::Expected
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "expected_keyword")
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "keyword" && arg.value.contains("summa"))
        }),
        "{:?}",
        result.errors
    );
}

#[test]
fn scan_via_parses_unclaimed_word_as_param() {
    let source = "functio t<via V>(tensor<numerus, [4]> xs) → tensor<numerus, [4]> { redde scan via V ex xs apud [i] filum lane sit value { redde value } }";
    let result = parse_ok_la(source);
    let program = result.program.expect("program");
    let StmtKind::Func(function) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let StmtKind::Return(statement) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected return");
    };
    let ExprKind::Scan(scan) = &statement.value.as_ref().expect("return value").kind else {
        panic!("expected Scan node");
    };
    assert!(matches!(
        &scan.op,
        radix_syntax::ReductionOperator::Param(ident) if result.interner.resolve(ident.name) == "V"
    ));
}

#[test]
fn scan_via_rejects_operator_glyph() {
    let source = "functio t(tensor<numerus, [4]> xs) → tensor<numerus, [4]> { redde scan via ∑ ex xs apud [i] filum lane sit value { redde value } }";
    let result = parse_program_la(source);
    assert!(
        result
            .errors
            .iter()
            .any(|error| error.kind == crate::ParseErrorKind::Expected
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "expected_keyword")),
        "{:?}",
        result.errors
    );
}
