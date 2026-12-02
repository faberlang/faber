//! Parser tests for `p1`–`p32` short sugar, `paginae[N]` / `pages[N]` brackets, and retired angle syntax.

use crate::test_support::{parse_ok_la, parse_program_la};
use radix_diagnostics::DiagnosticId;
use radix_syntax::{ShapeExpr, StmtKind, TypeExprKind, TypeFormLevel};

#[test]
fn parses_pages_short_sugar_and_keeps_value_identifiers_unreserved() {
    let result = parse_ok_la(
        r"
functio f(p1 a, p32 b) → p4 {
    sit i32 p1 ← 1
    sit i32 p2 ← p1 + 2
    sit lista<i32> xs ← [p1, p2]
    sit i32 elem ← xs[0]
    redde b ↦ p4
}
",
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected functio");
    };
    assert_eq!(func.params[0].ty.form, TypeFormLevel::SHORT);
    assert!(matches!(
        &func.params[0].ty.kind,
        TypeExprKind::Named(_, args) if args.is_empty()
    ));
    assert_eq!(func.params[1].ty.form, TypeFormLevel::SHORT);
    let ret = func.ret.as_ref().expect("return type");
    assert_eq!(ret.form, TypeFormLevel::SHORT);
}

#[test]
fn parses_paginae_bracket_long_form() {
    let result = parse_ok_la("functio f(paginae[8] x) → paginae[64] { redde x }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected functio");
    };
    assert_eq!(func.params[0].ty.form, TypeFormLevel::LONG);
    assert!(matches!(
        &func.params[0].ty.kind,
        TypeExprKind::ParamPages { count } if matches!(count.as_ref(), ShapeExpr::Literal(8))
    ));
    let ret = func.ret.as_ref().expect("return type");
    assert_eq!(ret.form, TypeFormLevel::LONG);
    assert!(matches!(
        &ret.kind,
        TypeExprKind::ParamPages { count } if matches!(count.as_ref(), ShapeExpr::Literal(64))
    ));
}

#[test]
fn rejects_retired_paginae_angle_syntax() {
    let result =
        parse_program_la("functio f(paginae<magnitudo 8> x) → paginae<magnitudo 8> { redde x }");
    assert!(
        result
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::WordsPagesAngleSyntaxRetired)),
        "expected WordsPagesAngleSyntaxRetired, got {:?}",
        result.errors
    );
}
