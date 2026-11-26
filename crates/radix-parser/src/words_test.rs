//! Parser tests for `w1`–`w32` short sugar and `verba<magnitudo N>` / `words<size N>`.

use crate::test_support::parse_ok_la;
use radix_syntax::{GenericArgExpr, StmtKind, TypeExprKind, TypeFormLevel};

#[test]
fn parses_words_short_sugar_and_keeps_value_identifiers_unreserved() {
    let result = parse_ok_la(
        r"
functio f(w1 a, w32 b) → w4 {
    sit i32 w1 ← 1
    sit i32 w2 ← w1 + 2
    sit lista<i32> xs ← [w1, w2]
    sit i32 elem ← xs[0]
    redde b ↦ w4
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
fn parses_verba_magnitudo_long_form() {
    let result = parse_ok_la("functio f(verba<magnitudo 8> x) → verba<magnitudo 8> { redde x }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected functio");
    };
    assert_eq!(func.params[0].ty.form, TypeFormLevel::LONG);
    let TypeExprKind::Named(_, args) = &func.params[0].ty.kind else {
        panic!("expected named verba type");
    };
    assert_eq!(args.len(), 1);
    assert!(matches!(args[0], GenericArgExpr::Size(_)));
}
