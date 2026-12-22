#![cfg(feature = "private-tests")]
//! Parser tests for the `?` name hole: where it is refused and what it is not.
//!
//! Contract (operator ruling 2026-11-02): `?` binds nothing, so a writable
//! (`mut`), compile-time (`const`) or reference (`ref`) binding of it is refused
//! by name; it is never an expression; and the retired type suffix `T?` keeps
//! its own refusal without rejecting `T ?` in a name slot. Tests identify
//! diagnostics by issue and args, never by message text.

use crate::test_support::{
    ParseExpectation, assert_parse_error_matches_la, parse_ok_la, parse_program_la,
};
use radix_syntax::{AwaitBindingForm, BindingPattern, StmtKind};

#[test]
fn await_directed_name_hole_is_accepted_and_keeps_its_surface_form() {
    let result = parse_ok_la("functio f() fiet → vacuum { sit signatus ? ↢ fut }");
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
fn writable_local_name_hole_is_refused_by_name() {
    assert_parse_error_matches_la(
        "varia signatus ? ← 3",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::NameHoleWritableRefused),
    );
    assert_parse_error_matches_la(
        "functio f() fiet → vacuum { varia signatus ? ↢ fut }",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::NameHoleWritableRefused),
    );
}

#[test]
fn compile_time_local_name_hole_is_refused_by_name() {
    assert_parse_error_matches_la(
        "fixum signatus ? = 3",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::NameHoleWritableRefused),
    );
}

/// The corpus fixtures `name-hole-with-explicit-access-or-constant-mode-is-refused-by-name-{fixum-constant,local-varia}`
/// carry the dedicated refusal, not the identifier expectation their unmodified heads once raised.
#[test]
fn writable_and_constant_name_hole_fixtures_report_the_dedicated_refusal() {
    for fixture in [
        include_str!(
            "../../../corpus/behavior/binding-name/name-hole-with-explicit-access-or-constant-mode-is-refused-by-name-fixum-constant/main.fab"
        ),
        include_str!(
            "../../../corpus/behavior/binding-name/name-hole-with-explicit-access-or-constant-mode-is-refused-by-name-local-varia/main.fab"
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let result = parse_program_la(source);
        let ids: Vec<_> = result
            .errors
            .iter()
            .filter_map(|err| err.diagnostic_id)
            .collect();
        assert_eq!(
            ids,
            vec![radix_diagnostics::DiagnosticId::NameHoleWritableRefused],
            "{source}"
        );
    }
}

#[test]
fn reference_local_name_hole_is_refused_by_name() {
    assert_parse_error_matches_la(
        "de signatus ? ← x",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::RefLocalRequiresName),
    );
}

#[test]
fn writable_loop_binder_name_hole_is_refused_by_name() {
    assert_parse_error_matches_la(
        "itera ex [1, 2] varia ? { tacet }",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::NameHoleWritableRefused),
    );
}

#[test]
fn name_hole_is_not_an_expression() {
    let result = crate::test_support::parse_program_la("sit signatus x ← ?");
    assert!(
        !result.success(),
        "`?` cannot be read, but parsed: {:?}",
        result.program
    );
}

#[test]
fn name_hole_may_repeat_in_one_scope() {
    let _ = parse_ok_la("sit signatus ? ← 1\nsit signatus ? ← 2\nsit [?, ?] ← [3, 4]");
}

#[test]
fn nullable_suffix_is_refused_naming_the_replacement() {
    assert_parse_error_matches_la(
        "sit signatus? x ← 3",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::NullableTypeSuffixRetired,
            &[("replacement", "T ∪ nihil")],
        ),
    );
}

#[test]
fn separated_name_hole_after_a_type_is_not_the_nullable_suffix() {
    let _ = parse_ok_la("sit signatus ? ← 3");
    let _ = parse_ok_la("functio f(signatus ?) → vacuum { tacet }");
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
            ParseExpectation::Id(radix_diagnostics::DiagnosticId::UnderscoreNameRefused),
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
