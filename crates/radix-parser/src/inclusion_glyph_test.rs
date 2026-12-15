//! Set inclusion glyphs `⊂`, `⊆`, `⊃`, `⊇` at the comparison tier.
//!
//! All four sit at comparison precedence alongside `≺ ≻ ≼ ≽ ∈ ∉` and parse to
//! `BinOp::{Subset, SubsetEq, Supset, SupsetEq}` with no ASCII alias.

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
fn inclusion_glyphs_parse_to_dedicated_binops() {
    let cases = [
        ("sit _ v ← a ⊂ b", BinOp::Subset),
        ("sit _ v ← a ⊆ b", BinOp::SubsetEq),
        ("sit _ v ← a ⊃ b", BinOp::Supset),
        ("sit _ v ← a ⊇ b", BinOp::SupsetEq),
    ];
    for (source, expected) in cases {
        let bin = binary(source);
        assert_eq!(bin.op, expected, "source: {source}");
        assert!(matches!(bin.lhs.kind, ExprKind::Ident(_)));
        assert!(matches!(bin.rhs.kind, ExprKind::Ident(_)));
    }
}

#[test]
fn inclusion_binds_looser_than_arithmetic_and_bitwise() {
    let arith = binary("sit _ v ← a + 1 ⊂ b + 2");
    assert_eq!(arith.op, BinOp::Subset);
    assert!(matches!(arith.lhs.kind, ExprKind::Binary(ref lhs) if lhs.op == BinOp::Add));
    assert!(matches!(arith.rhs.kind, ExprKind::Binary(ref rhs) if rhs.op == BinOp::Add));

    let bitwise = binary("sit _ v ← a ∨ b ⊆ c");
    assert_eq!(bitwise.op, BinOp::SubsetEq);
    assert!(matches!(bitwise.lhs.kind, ExprKind::Binary(ref lhs) if lhs.op == BinOp::BitOr));
}

#[test]
fn inclusion_binds_tighter_than_equality_and_logical_and() {
    let eq = binary("sit _ v ← a ⊆ b ≡ verum");
    assert_eq!(eq.op, BinOp::Eq);
    assert!(matches!(eq.lhs.kind, ExprKind::Binary(ref lhs) if lhs.op == BinOp::SubsetEq));

    let logic = binary("sit _ v ← a ⊂ b et c ⊇ d");
    assert_eq!(logic.op, BinOp::And);
    assert!(matches!(logic.lhs.kind, ExprKind::Binary(ref lhs) if lhs.op == BinOp::Subset));
    assert!(matches!(logic.rhs.kind, ExprKind::Binary(ref rhs) if rhs.op == BinOp::SupsetEq));
}

#[test]
fn inclusion_shares_comparison_tier_with_membership_and_ordering() {
    let chain = binary("sit _ v ← a ⊂ b ⊇ c");
    assert_eq!(chain.op, BinOp::SupsetEq);
    assert!(matches!(chain.lhs.kind, ExprKind::Binary(ref lhs) if lhs.op == BinOp::Subset));

    let mixed = binary("sit _ v ← x ∈ a ⊆ b");
    assert_eq!(mixed.op, BinOp::SubsetEq);
    assert!(matches!(mixed.lhs.kind, ExprKind::Binary(ref lhs) if lhs.op == BinOp::Member));
}

#[test]
fn inclusion_without_right_operand_is_a_parse_error() {
    for source in [
        "sit _ v ← a ⊂",
        "sit _ v ← a ⊆",
        "sit _ v ← a ⊃",
        "sit _ v ← a ⊇",
    ] {
        let result = parse_program_la(source);
        assert!(
            !result.errors.is_empty(),
            "expected parse error for {source:?}"
        );
    }
}
