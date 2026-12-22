//! Parser pins for the `π` math atom literal and the Euler spellings that
//! returned to identifier space.
//!
//! `π` is the sole math atom: parsing keeps the authored constant and its
//! exact decimal digits, so semantic lowering can round it once into each
//! receiving width. The Euler spellings `ℯ`, `ⅇ` and `𝑒` are ordinary
//! identifiers normalized to `e`: they reference, combine and bind like any
//! name, so an unbound use is a semantic unknown identifier, never a parse
//! failure and never a reserved glyph.

use super::ParseResult;
use crate::test_support::parse_ok_la;
use radix_lexer::MathAtom;
use radix_syntax::{BinOp, BindingPattern, ExprKind, Literal, StmtKind, UnOp};

/// Every Euler-lookalike spelling, plus the plain name they normalize to.
const EULER_SPELLINGS: [&str; 4] = ["ℯ", "ⅇ", "𝑒", "e"];

fn nth_expr(result: &ParseResult, index: usize) -> &ExprKind {
    let statement = &result.program.as_ref().expect("program").statements[index];
    let StmtKind::Expr(statement) = &statement.kind else {
        panic!("expected expression statement: {:?}", statement.kind);
    };
    &statement.expr.kind
}

/// The interned name an expression references, or `None` for a non-identifier.
fn ident_name<'a>(result: &'a ParseResult, kind: &ExprKind) -> Option<&'a str> {
    let ExprKind::Ident(name) = kind else {
        return None;
    };
    Some(result.interner.resolve(name.name))
}

#[test]
fn math_atom_pi_keeps_its_authored_constant_and_exact_digits() {
    let result = parse_ok_la("π");
    let ExprKind::Literal(Literal::MathAtom { atom, text }) = nth_expr(&result, 0) else {
        panic!(
            "π must parse as a math atom, got {:?}",
            nth_expr(&result, 0)
        );
    };
    assert!(matches!(atom, MathAtom::Pi), "sole authored atom: {atom:?}");
    // Pinned as a literal string, not `MathAtom::Pi::digits()`: the parser
    // interns that constant, so comparing against it would still pass if the
    // digit table itself drifted. These are π's thirty significant digits.
    assert_eq!(
        result.interner.resolve(*text),
        "3.14159265358979323846264338328"
    );

    let negated = parse_ok_la("-π");
    assert!(
        matches!(nth_expr(&negated, 0), ExprKind::Unary(unary)
        if unary.op == UnOp::Neg
            && matches!(
                unary.operand.kind,
                ExprKind::Literal(Literal::MathAtom { atom: MathAtom::Pi, .. })
            )),
        "-π must be negation over the atom, got {:?}",
        nth_expr(&negated, 0)
    );
}

#[test]
fn euler_spellings_parse_as_ordinary_identifier_references() {
    for spelling in EULER_SPELLINGS {
        let result = parse_ok_la(spelling);
        assert_eq!(
            ident_name(&result, nth_expr(&result, 0)),
            Some("e"),
            "{spelling} must parse as an identifier normalized to e"
        );
    }

    // Mixed spellings combine as ordinary operands: no retired glyph and no
    // reserved-word refusal may survive at the parse phase.
    let sum = parse_ok_la("ℯ + ⅇ");
    let ExprKind::Binary(binary) = nth_expr(&sum, 0) else {
        panic!("expected a binary expression, got {:?}", nth_expr(&sum, 0));
    };
    assert_eq!(binary.op, BinOp::Add);
    assert_eq!(ident_name(&sum, &binary.lhs.kind), Some("e"));
    assert_eq!(ident_name(&sum, &binary.rhs.kind), Some("e"));
}

#[test]
fn euler_spellings_bind_like_the_ordinary_name() {
    for spelling in EULER_SPELLINGS {
        let source = format!("sit signatus {spelling} ← 1.0\n{spelling}");
        let result = parse_ok_la(&source);
        let statements = &result.program.as_ref().expect("program").statements;
        assert_eq!(statements.len(), 2, "{spelling}: binding then reference");
        let StmtKind::Var(decl) = &statements[0].kind else {
            panic!(
                "{spelling}: expected a local binding, got {:?}",
                statements[0].kind
            );
        };
        let BindingPattern::Ident(binding) = &decl.binding else {
            panic!(
                "{spelling}: expected an identifier binding, got {:?}",
                decl.binding
            );
        };
        assert_eq!(
            result.interner.resolve(binding.name),
            "e",
            "{spelling} must bind as the ordinary name"
        );
        assert_eq!(
            ident_name(&result, nth_expr(&result, 1)),
            Some("e"),
            "{spelling} must reference the binding: the name is not reserved"
        );
    }
}
