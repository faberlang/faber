//! Parser tests for `w1`–`w32` short sugar, `verba[N]` / `words[N]` brackets, and retired angle syntax.

use crate::test_support::{parse_ok_la, parse_program_la};
use radix_diagnostics::DiagnosticId;
use radix_syntax::{ShapeExpr, StmtKind, TypeExprKind, TypeFormLevel};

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
    assert_eq!(func.params[0].ty.form, TypeFormLevel::WORDS_SHORT);
    assert!(matches!(
        &func.params[0].ty.kind,
        TypeExprKind::Named(_, args) if args.is_empty()
    ));
    assert_eq!(func.params[1].ty.form, TypeFormLevel::WORDS_SHORT);
    let ret = func.ret.as_ref().expect("return type");
    assert_eq!(ret.form, TypeFormLevel::WORDS_SHORT);
}

#[test]
fn parses_verba_bracket_long_form() {
    let result = parse_ok_la("functio f(verba[8] x) → verba[64] { redde x }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected functio");
    };
    assert_eq!(func.params[0].ty.form, TypeFormLevel::WORDS_LONG);
    assert!(matches!(
        &func.params[0].ty.kind,
        TypeExprKind::ParamWords { count } if matches!(count.as_ref(), ShapeExpr::Literal(8))
    ));
    let ret = func.ret.as_ref().expect("return type");
    assert_eq!(ret.form, TypeFormLevel::WORDS_LONG);
    assert!(matches!(
        &ret.kind,
        TypeExprKind::ParamWords { count } if matches!(count.as_ref(), ShapeExpr::Literal(64))
    ));
}

#[test]
fn rejects_retired_verba_angle_syntax() {
    let result =
        parse_program_la("functio f(verba<magnitudo 8> x) → verba<magnitudo 8> { redde x }");
    assert!(
        result
            .errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::WordsPagesAngleSyntaxRetired)),
        "expected WordsPagesAngleSyntaxRetired, got {:?}",
        result.errors
    );
}
