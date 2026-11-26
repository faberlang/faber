//! Parser tests for `p1`–`p32` short sugar and `paginae<magnitudo N>` / `pages<size N>`.

use crate::test_support::parse_ok_la;
use radix_syntax::{GenericArgExpr, StmtKind, TypeExprKind, TypeFormLevel};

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
fn parses_paginae_magnitudo_long_form() {
    let result =
        parse_ok_la("functio f(paginae<magnitudo 8> x) → paginae<magnitudo 8> { redde x }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected functio");
    };
    assert_eq!(func.params[0].ty.form, TypeFormLevel::LONG);
    let TypeExprKind::Named(_, args) = &func.params[0].ty.kind else {
        panic!("expected named paginae type");
    };
    assert_eq!(args.len(), 1);
    assert!(matches!(args[0], GenericArgExpr::Size(_)));
}
