//! The value conditional `c ✓ a ✗ b` (DECISIONS design note, design note).
//!
//! `✓ ✗` sits on the conditional tier (looser than `aut`, tighter than `←`)
//! and reuses the `Ternary` node, so backends need no change. One level only:
//! a `✓ ✗` anywhere inside another — condition or either branch — is
//! rejected with `conditional_nested`, spanned at the inner conditional.

use crate::test_support::{parse_ok_la, parse_program_la};
use radix_syntax::{BinOp, Expr, ExprKind, StmtKind};

fn initializer(source: &str) -> ExprKind {
    let program = parse_ok_la(source).program.expect("program");
    let StmtKind::Var(decl) = program.statements.into_iter().next().expect("stmt").kind else {
        panic!("expected a binding");
    };
    let init: Expr = *decl.init.expect("initializer");
    init.kind
}

fn nested_error_span(source: &str, inner: &str) {
    let result = parse_program_la(source);
    let err = result
        .errors
        .iter()
        .find(|err| {
            crate::test_support::has_id(err, radix_diagnostics::DiagnosticId::ConditionalNested)
        })
        .unwrap_or_else(|| panic!("expected conditional_nested, got {:?}", result.errors));
    let start = u32::try_from(source.find(inner).expect("inner in source")).expect("fits");
    assert_eq!(
        err.span.start, start,
        "span must point at the inner conditional"
    );
}

#[test]
fn check_ballot_parses_as_the_conditional_node() {
    let ExprKind::Ternary(ternary) = initializer("sit _ v ← c ✓ 1 ✗ 2") else {
        panic!("expected a conditional");
    };
    assert!(matches!(ternary.cond.kind, ExprKind::Ident(_)));
    assert!(matches!(ternary.then.kind, ExprKind::Literal(_)));
    assert!(matches!(ternary.else_.kind, ExprKind::Literal(_)));
}

#[test]
fn check_ballot_condition_binds_looser_than_aut() {
    let ExprKind::Ternary(ternary) = initializer("sit _ v ← a aut b ✓ 1 ✗ 2") else {
        panic!("expected a conditional");
    };
    assert!(matches!(
        ternary.cond.kind,
        ExprKind::Binary(ref bin) if matches!(bin.op, BinOp::Or)
    ));
}

#[test]
fn check_without_ballot_is_rejected() {
    assert!(!parse_program_la("sit _ v ← c ✓ 1").success());
}

#[test]
fn sibling_conditionals_are_not_nested() {
    let _ = parse_ok_la("sit _ v ← f(c ✓ 1 ✗ 2, d ✓ 3 ✗ 4)");
    let _ = parse_ok_la("sit _ v ← c ✓ 1 ✗ 2\nsit _ w ← d ✓ 3 ✗ 4");
}

#[test]
fn nested_diagnostic_points_at_the_inner_conditional() {
    nested_error_span("sit _ v ← c ✓ 1 ✗ d ✓ 2 ✗ 3", "d ✓");
    nested_error_span("sit _ v ← c ✓ f(d ✓ 1 ✗ 2) ✗ 3", "d ✓");
}

#[test]
fn conditional_history_lookup_scales() {
    use crate::{ParseOptions, Parser, test_support::lex_source_la};
    fn inspections(n: usize) -> usize {
        let source = (0..n)
            .map(|i| format!("sit _ v{i} ← c ✓ 1 ✗ 2\n"))
            .collect::<String>();
        let lexed = lex_source_la(&source);
        let mut parser = Parser::new(lexed.tokens, lexed.interner, ParseOptions::default());
        let result = parser.parse_program();
        assert!(result.success(), "{:?}", result.errors);
        assert_eq!(parser.conditionals.len(), n);
        parser.conditional_lookup_inspections
    }
    let n = 128;
    let small = inspections(n);
    let large = inspections(2 * n);
    // A full-history scan examines n*(n-1)/2 and quadruples at 2N.
    assert!(small < n * 10, "{small}");
    assert!(large < small * 3, "{small} -> {large}");
}

#[test]
fn conditional_history_survives_recovery_and_speculation() {
    use crate::{ParseOptions, Parser, test_support::lex_source_la};
    // A discarded real expression must remove its conditional before IDs are reused.
    let lexed = lex_source_la("c ✓ 1 ✗ 2");
    let mut parser = Parser::new(lexed.tokens, lexed.interner, ParseOptions::default());
    let discarded: Option<()> = parser.speculate(|p| {
        p.parse_expression()?;
        Ok(None)
    });
    assert!(discarded.is_none());
    assert!(parser.conditionals.is_empty());
    parser.parse_expression().expect("reparse after discard");
    assert_eq!(parser.conditionals.len(), 1);

    nested_error_span("sit _ v ← f(a ✓ 1 ✗ 2) ✓ 3 ✗ 4", "a ✓");
    nested_error_span("sit _ v ← c ✓ f(a ✓ 1 ✗ 2, b ✓ 3 ✗ 4) ✗ 5", "a ✓");
    let source = "sit _ bad ← c ✓ 1\nsit _ good ← d ✓ 2 ✗ 3";
    let result = parse_program_la(source);
    assert!(!result.success());
    assert!(
        !result.errors.iter().any(|e| crate::test_support::has_id(
            e,
            radix_diagnostics::DiagnosticId::ConditionalNested
        )),
        "{:?}",
        result.errors
    );
}
