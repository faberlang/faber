//! Retired middle-dot recovery and canonical dot-operator parsing.

use crate::ParseResult;
use crate::test_support::parse_program_la;
use radix_syntax::{BinOp, ExprKind, StmtKind};

const ISSUE: &str = "dot_glyph_retired";

fn retired_errors(result: &ParseResult) -> Vec<&crate::ParseError> {
    result
        .errors
        .iter()
        .filter(|error| {
            error
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == ISSUE)
        })
        .collect()
}

#[test]
fn dot_glyph_retired_reports_and_recovers_spaced_and_unspaced() {
    for source in ["sit _ value ← a · b", "sit _ value ← a·b"] {
        let result = parse_program_la(source);
        let errors = retired_errors(&result);
        assert_eq!(errors.len(), 1, "{source}: {:?}", result.errors);
        let error = errors[0];
        let arg = |name: &str| {
            error
                .args
                .iter()
                .find(|arg| arg.name == name)
                .map(|arg| arg.value.as_str())
        };
        assert_eq!(arg("glyph"), Some("·"));
        assert_eq!(arg("replacement"), Some("⋅"));
        let start = source.find('·').unwrap() as u32;
        assert_eq!(error.span, radix_diagnostics::Span::new(start, start + 2));

        let program = result.program.as_ref().expect("recovered program");
        let StmtKind::Var(binding) = &program.statements[0].kind else {
            panic!("expected variable declaration");
        };
        let ExprKind::Binary(binary) = &binding.init.as_deref().expect("initializer").kind else {
            panic!("expected recovered binary expression");
        };
        assert_eq!(binary.op, BinOp::Dot);
    }
}

#[test]
fn canonical_dot_operator_is_left_associative_at_multiplicative_precedence() {
    let result = parse_program_la("sit _ value ← a ⋅ b × c");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(binding) = &program.statements[0].kind else {
        panic!("expected variable declaration");
    };
    let ExprKind::Binary(root) = &binding.init.as_deref().expect("initializer").kind else {
        panic!("expected binary expression");
    };
    assert_eq!(root.op, BinOp::Cross);
    let ExprKind::Binary(left) = &root.lhs.kind else {
        panic!("expected left-associated dot");
    };
    assert_eq!(left.op, BinOp::Dot);
}

#[test]
fn canonical_dot_operator_is_locale_invariant() {
    let result = parse_program_la("sit _ value ← a ⋅ b");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
}

#[test]
fn retired_dot_diagnostic_is_deduplicated_when_reparsed() {
    let result = parse_program_la("sit _ value ← a · b");
    assert_eq!(retired_errors(&result).len(), 1);
}

#[test]
fn product_chain_with_retired_dot_still_consumes_following_operator() {
    let result = parse_program_la("sit _ value ← a · b ⋅ c");
    assert_eq!(retired_errors(&result).len(), 1);
    let program = result.program.as_ref().expect("recovered program");
    let StmtKind::Var(binding) = &program.statements[0].kind else {
        panic!()
    };
    let ExprKind::Binary(root) = &binding.init.as_deref().unwrap().kind else {
        panic!()
    };
    assert_eq!(root.op, BinOp::Dot);
    let ExprKind::Binary(left) = &root.lhs.kind else {
        panic!()
    };
    assert_eq!(left.op, BinOp::Dot);
}
