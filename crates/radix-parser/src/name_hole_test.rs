//! Parser tests for the `?` name hole: where it is refused and what it is not.
//!
//! Contract (operator ruling 2026-11-02): `?` binds nothing, so a writable
//! (`mut`), compile-time (`const`) or reference (`ref`) binding of it is refused
//! by name; it is never an expression; and the retired type suffix `T?` keeps
//! its own refusal without rejecting `T ?` in a name slot. Tests identify
//! diagnostics by issue and args, never by message text.

use crate::test_support::{ParseExpectation, assert_parse_error_matches_la, parse_ok_la};
use radix_syntax::{AwaitBindingForm, BindingPattern, StmtKind};

#[test]
fn await_directed_name_hole_is_accepted_and_keeps_its_surface_form() {
    let result = parse_ok_la("functio f() fiet → vacuum { sit numerus ? ↢ fut }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let body = func.body.as_ref().expect("body");
    let StmtKind::Var(decl) = &body.statements[0].kind else {
        panic!("expected var decl");
    };
    assert!(decl.is_await());
    assert_eq!(decl.await_form, Some(AwaitBindingForm::Assignment));
    assert!(matches!(decl.binding, BindingPattern::NameHole(_)));
}

#[test]
fn destructuring_before_await_assign_still_requires_a_name() {
    assert_parse_error_matches_la(
        "functio f() fiet { fixum [x] ↢ future }",
        ParseExpectation::Issue("await_binding_requires_name"),
    );
}

#[test]
fn writable_awaited_name_hole_is_refused_by_name() {
    assert_parse_error_matches_la(
        "functio f() fiet { varia numerus ? ↢ future }",
        ParseExpectation::Issue("name_hole_writable_refused"),
    );
}

#[test]
fn writable_local_name_hole_is_refused_by_name() {
    assert_parse_error_matches_la(
        "varia numerus ? ← 3",
        ParseExpectation::Args(&[("issue", "name_hole_writable_refused")]),
    );
}

#[test]
fn compile_time_local_name_hole_is_refused_by_name() {
    assert_parse_error_matches_la(
        "fixum numerus ? = 3",
        ParseExpectation::Args(&[("issue", "name_hole_writable_refused")]),
    );
}

#[test]
fn compile_time_awaited_name_hole_is_refused_by_name() {
    assert_parse_error_matches_la(
        "functio f() fiet { fixum numerus ? ↢ future }",
        ParseExpectation::Issue("name_hole_writable_refused"),
    );
}

#[test]
fn reference_local_name_hole_is_refused_by_name() {
    assert_parse_error_matches_la(
        "de numerus ? ← x",
        ParseExpectation::Args(&[("issue", "ref_local_requires_name")]),
    );
}

#[test]
fn writable_loop_binder_name_hole_is_refused_by_name() {
    assert_parse_error_matches_la(
        "itera ex [1, 2] varia ? { tacet }",
        ParseExpectation::Args(&[("issue", "name_hole_writable_refused")]),
    );
}

#[test]
fn name_hole_is_not_an_expression() {
    let result = crate::test_support::parse_program_la("sit numerus x ← ?");
    assert!(
        !result.success(),
        "`?` cannot be read, but parsed: {:?}",
        result.program
    );
}

#[test]
fn name_hole_may_repeat_in_one_scope() {
    parse_ok_la("sit numerus ? ← 1\nsit numerus ? ← 2\nsit [?, ?] ← [3, 4]");
}

#[test]
fn nullable_suffix_is_refused_naming_the_replacement() {
    assert_parse_error_matches_la(
        "sit numerus? x ← 3",
        ParseExpectation::Args(&[
            ("issue", "nullable_type_suffix_retired"),
            ("replacement", "T ∪ nihil"),
        ]),
    );
}

#[test]
fn separated_name_hole_after_a_type_is_not_the_nullable_suffix() {
    parse_ok_la("sit numerus ? ← 3");
    parse_ok_la("functio f(numerus ?) → vacuum { tacet }");
}

fn variant_arm(binders: &str) -> String {
    format!("discerne s {{ casu Rect sit {binders} {{ tacet }} }}")
}

#[test]
fn name_hole_is_accepted_in_every_variant_payload_position() {
    for binders in ["?", "?, h", "w, ?", "?, ?", "?, h, ?", "w, ?, ?"] {
        let result = parse_ok_la(&variant_arm(binders));
        assert!(
            result.errors.is_empty(),
            "`{binders}` must parse: {:?}",
            result.errors
        );
    }
}

#[test]
fn underscore_is_refused_by_name_in_every_variant_payload_position() {
    for binders in ["_", "_, h", "w, _", "?, _"] {
        assert_parse_error_matches_la(
            &variant_arm(binders),
            ParseExpectation::Args(&[("issue", "underscore_name_refused")]),
        );
    }
}

#[test]
fn name_hole_takes_no_alias_in_a_variant_payload() {
    let result = crate::test_support::parse_program_la(&variant_arm("? ut x"));
    assert!(
        !result.success(),
        "`? ut x` binds a name to nothing and must be refused"
    );
}
