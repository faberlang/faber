//! Tests for target-policy traversal and target-specific driver behavior.
//!
//! Contract: target policy refuses only syntax it cannot represent; supported syntax reaches its
//! owning semantic or emitter checks without target diagnostics.

use super::*;
use crate::lexer::lex_with_locale_pack;
use crate::parser::parse;

/// Parse a source string into a program, or panic.

/// The built-in Latin (`la`) reader pack: the canonical surface the parser
/// tests below are written in.
fn la_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("installed la pack should load")
}

fn parse_program(source: &str) -> (Program, crate::lexer::Interner) {
    let result = parse(lex_with_locale_pack(source, &la_pack()));
    assert!(result.success(), "parse errors: {:?}", result.errors);
    (result.program.expect("program"), result.interner)
}

// ── Rust unsupported construct detection ────────────────────────────────────

#[test]
fn rust_empty_program_has_no_unsupported_errors() {
    let (program, _) = parse_program("");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(errors.is_empty(), "empty program should have no Rust unsupported errors");
}

#[test]
fn rust_policy_retains_future_syntax_traversal_surface() {
    // Rust currently emits no target-policy diagnostics, so runtime output alone cannot catch
    // accidental deletion of the traversal documented for future syntax refusals.
    let source = include_str!("target_policy.rs");
    for traversal in [
        "fn scan_rust_stmt(",
        "fn scan_rust_probandum(",
        "fn scan_rust_block(",
        "fn scan_rust_if_body(",
        "fn scan_rust_else(",
        "fn scan_rust_expr(",
        "scan_rust_stmt(stmt, file, &mut diagnostics);",
    ] {
        assert!(source.contains(traversal), "missing retained Rust traversal: {traversal}");
    }
}

#[test]
fn rust_simple_function_has_no_unsupported_errors() {
    let (program, _) = parse_program("functio f() → vacuum { tacet }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(errors.is_empty(), "simple function should have no Rust unsupported errors");
}

#[test]
fn rust_variable_declaration_has_no_unsupported_errors() {
    let (program, _) = parse_program("functio f() → vacuum { sit numerus x ← 1 }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(errors.is_empty(), "variable declaration should have no Rust unsupported errors");
}

#[test]
fn rust_if_without_catch_has_no_unsupported_errors() {
    let (program, _) = parse_program("functio f() → vacuum { si verum { tacet } }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(errors.is_empty(), "if without cape should have no Rust unsupported errors");
}

#[test]
fn rust_do_catch_does_not_emit_unsupported_error() {
    let (program, _) = parse_program("functio f() → vacuum { fac { tacet } cape err { tacet } }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(errors.is_empty(), "fac/cape should not produce Rust unsupported errors");
}

#[test]
fn rust_if_with_catch_has_no_unsupported_error() {
    let (program, _) = parse_program("functio f() → vacuum { si verum { } cape err { tacet } }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(
        errors
            .iter()
            .all(|e| e.issue() != Some("rust_target_cape_unsupported")),
        "si cape should emit; got: {errors:?}"
    );
}

#[test]
fn rust_while_with_catch_has_no_unsupported_error() {
    let (program, _) = parse_program("functio f() → vacuum { dum verum { perge } cape err { tacet } }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(
        errors
            .iter()
            .all(|e| e.issue() != Some("rust_target_cape_unsupported")),
        "dum cape should emit; got: {errors:?}"
    );
}

#[test]
fn rust_for_with_catch_has_no_unsupported_error() {
    let (program, _) = parse_program("functio f() → vacuum { itera ex items sit n { tacet } cape err { tacet } }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(
        errors
            .iter()
            .all(|e| e.issue() != Some("rust_target_cape_unsupported")),
        "itera cape should emit; got: {errors:?}"
    );
}

#[test]
fn rust_switch_with_catch_has_no_unsupported_error() {
    let (program, _) = parse_program("functio f() → vacuum { elige 1 { casu 1 { tacet } } cape err { tacet } }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(
        errors
            .iter()
            .all(|e| e.issue() != Some("rust_target_cape_unsupported")),
        "elige cape should emit; got: {errors:?}"
    );
}

#[test]
fn rust_mixed_catch_forms_have_no_unsupported_error() {
    let (program, _) =
        parse_program("functio f() → vacuum { si verum { tacet } elige 1 { casu 1 { tacet } } cape err { tacet } }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(
        errors
            .iter()
            .all(|e| e.issue() != Some("rust_target_cape_unsupported")),
        "si+elige cape should emit; got: {errors:?}"
    );
}

#[test]
fn rust_async_generator_declarations_pass_target_policy() {
    let (program, _) = parse_program(
        r"functio stream() fiet fiunt → numerus { cede 1 }

genus Source {
  functio stream() fiet fiunt → numerus { cede 1 }
}

implendum SourceContract {
  functio stream() fiet fiunt → numerus
}
",
    );
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(errors.is_empty(), "Rust fient declarations should pass: {errors:?}");
}

#[test]
fn go_async_streams_are_not_refused_by_syntax_target_policy() {
    let (program, _) = parse_program("functio stream() fiet fiunt → numerus { cede 1 }\n");
    let mut diagnostics = Vec::new();
    super::super::collect_target_policy_diagnostics(
        super::super::Target::HirGo,
        &program,
        "test.fab",
        &mut diagnostics,
    );
    assert!(diagnostics.is_empty(), "Go fient must reach its emitter: {diagnostics:?}");
}

#[test]
fn rust_main_only_has_no_unsupported_errors() {
    let (program, _) = parse_program("incipit { tacet }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(errors.is_empty(), "bare incipit should have no Rust unsupported errors");
}

#[test]
fn rust_unsupported_errors_are_empty_on_empty_entry_program() {
    let (program, _) = parse_program("functio f() → vacuum { }\nincipit { }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    assert!(errors.is_empty(), "trivial entry should have no Rust unsupported errors");
}

#[test]
fn rust_multiple_catch_constructs_are_not_reported() {
    let (program, _) = parse_program("functio f() → vacuum { elige 1 { casu 1 { tacet } } cape err { tacet } }\n");
    let errors = collect_rust_unsupported_errors(&program, "test.fab");
    let cape_count = errors
        .iter()
        .filter(|e| e.issue() == Some("rust_target_cape_unsupported"))
        .count();
    assert_eq!(cape_count, 0, "elige cape should emit; got {cape_count}: {errors:?}");
}

#[test]
fn rust_target_catch_unsupported_has_no_remaining_sites() {
    let source = include_str!("target_policy.rs");
    let count = source.matches("rust_target_cape_unsupported").count();
    assert_eq!(
        count, 0,
        "TARGET001 rust_target_cape_unsupported must be fully retired; {count} site(s) remain"
    );
}
