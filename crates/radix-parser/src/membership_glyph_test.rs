//! Membership glyphs `∈` / `∉` (membership-glyph unit 1b).
//!
//! Both sit in the comparison tier, left-associative with `≺ ≻ ≼ ≽`. The
//! parser only builds `BinOp::Member` / `BinOp::NotMember`; the checker picks
//! range or collection semantics from the right operand. The retired keyword
//! forms `intra` / `inter` are pinned in `membership_retired_test.rs`.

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

fn binary(source: &str) -> radix_syntax::BinaryExpr {
    let ExprKind::Binary(bin) = initializer(source) else {
        panic!("expected a binary expression for {source:?}");
    };
    bin
}

#[test]
fn element_of_parses_as_member() {
    let bin = binary("sit _ v ← x ∈ xs");
    assert!(matches!(bin.op, BinOp::Member));
    assert!(matches!(bin.lhs.kind, ExprKind::Ident(_)));
    assert!(matches!(bin.rhs.kind, ExprKind::Ident(_)));
}

#[test]
fn not_element_of_parses_as_not_member() {
    let bin = binary("sit _ v ← x ∉ xs");
    assert!(matches!(bin.op, BinOp::NotMember));
}

#[test]
fn element_of_accepts_a_range_right_operand() {
    let bin = binary("sit _ v ← n ∈ 0‥10");
    assert!(matches!(bin.op, BinOp::Member));
    assert!(matches!(bin.rhs.kind, ExprKind::Range(_)));
}

#[test]
fn element_of_binds_looser_than_arithmetic() {
    let bin = binary("sit _ v ← a + 1 ∈ xs");
    assert!(matches!(bin.op, BinOp::Member));
    assert!(matches!(bin.lhs.kind, ExprKind::Binary(ref lhs) if matches!(lhs.op, BinOp::Add)));
}

#[test]
fn membership_chains_left_associative_with_comparison() {
    let bin = binary("sit _ v ← a ∈ xs ∉ ys");
    assert!(matches!(bin.op, BinOp::NotMember));
    assert!(matches!(bin.lhs.kind, ExprKind::Binary(ref lhs) if matches!(lhs.op, BinOp::Member)));
}

#[test]
fn membership_binds_tighter_than_logical_and() {
    let bin = binary("sit _ v ← a ∈ xs et b ∉ ys");
    assert!(matches!(bin.op, BinOp::And));
    assert!(matches!(bin.lhs.kind, ExprKind::Binary(ref lhs) if matches!(lhs.op, BinOp::Member)));
    assert!(
        matches!(bin.rhs.kind, ExprKind::Binary(ref rhs) if matches!(rhs.op, BinOp::NotMember))
    );
}

#[test]
fn element_of_without_a_right_operand_is_a_parse_error() {
    let result = parse_program_la("sit _ v ← x ∈");
    assert!(!result.errors.is_empty());
}

#[test]
fn contains_and_not_contains_preserve_order_and_spans() {
    let src_pos = "sit _ v ← xs ∋ x";
    let bin = binary(src_pos);
    assert_eq!(bin.op, BinOp::Contains);
    assert_eq!(
        &src_pos[bin.lhs.span.start as usize..bin.lhs.span.end as usize],
        "xs"
    );
    assert_eq!(
        &src_pos[bin.rhs.span.start as usize..bin.rhs.span.end as usize],
        "x"
    );

    let src_neg = "sit _ v ← xs ∌ x";
    let bin_neg = binary(src_neg);
    assert_eq!(bin_neg.op, BinOp::NotContains);
    assert_eq!(
        &src_neg[bin_neg.lhs.span.start as usize..bin_neg.lhs.span.end as usize],
        "xs"
    );
    assert_eq!(
        &src_neg[bin_neg.rhs.span.start as usize..bin_neg.rhs.span.end as usize],
        "x"
    );
}

#[test]
fn reverse_membership_shares_comparison_precedence_and_nests_in_booleans() {
    let arith = binary("sit _ v ← xs ∋ a + 1");
    assert_eq!(arith.op, BinOp::Contains);
    assert!(matches!(arith.rhs.kind, ExprKind::Binary(ref rhs) if rhs.op == BinOp::Add));

    let range_rhs = binary("sit _ v ← (2 ‥ 5) ∌ 5");
    assert_eq!(range_rhs.op, BinOp::NotContains);

    let chained = binary("sit _ v ← a ∈ xs ∋ b ∌ c");
    assert_eq!(chained.op, BinOp::NotContains);
    assert!(matches!(
        chained.lhs.kind,
        ExprKind::Binary(ref mid) if mid.op == BinOp::Contains
            && matches!(mid.lhs.kind, ExprKind::Binary(ref first) if first.op == BinOp::Member)
    ));

    let logic = binary("sit _ v ← xs ∋ a et ys ∌ b");
    assert_eq!(logic.op, BinOp::And);
    assert!(matches!(logic.lhs.kind, ExprKind::Binary(ref lhs) if lhs.op == BinOp::Contains));
    assert!(matches!(logic.rhs.kind, ExprKind::Binary(ref rhs) if rhs.op == BinOp::NotContains));
}

#[test]
fn reverse_membership_malformed_rhs_recovers_with_parse_error() {
    for source in ["sit _ v ← xs ∋", "sit _ v ← xs ∌"] {
        let result = parse_program_la(source);
        assert!(!result.errors.is_empty(), "{source:?}");
    }
    let recovered = parse_program_la("incipit { sit _ v ← xs ∋ }\nsit _ w ← 1");
    assert!(!recovered.errors.is_empty());
    let program = recovered.program.expect("recovery produces a program");
    assert!(
        program.statements.iter().any(|stmt| matches!(
            &stmt.kind,
            StmtKind::Var(decl)
                if matches!(
                    &decl.binding,
                    radix_syntax::BindingPattern::Ident(ident)
                        if recovered.interner.resolve(ident.name) == "w"
                )
        )),
        "following statement must recover: {:?}",
        program.statements
    );
}
