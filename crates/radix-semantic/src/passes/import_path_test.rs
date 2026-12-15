//! Coverage for import-path validation.
//!
//! These tests prove that the pass accepts valid provider, relative, and
//! template-based import paths, and rejects parent-traversal (`..`) and
//! absolute paths.

use super::import_path::validate_import_paths;
use crate::test_support::args_have_no_legacy_message;
use crate::{SemanticError, SemanticErrorKind};
use radix_diagnostics::DiagnosticId;
use radix_parser;
use radix_parser::ParseErrorKind;
use std::collections::BTreeMap;

fn parse_program(source: &str) -> (radix_syntax::Program, radix_lexer::Interner) {
    let lex = crate::test_support::lex_latin(source);
    let parse = radix_parser::parse(lex);
    let interner = parse.interner;
    let program = parse.program.expect("parse");
    (program, interner)
}

fn analyze(source: &str, templates: Option<&BTreeMap<String, String>>) -> Vec<SemanticError> {
    let (program, interner) = parse_program(source);
    validate_import_paths(&program, &interner, templates)
        .err()
        .unwrap_or_default()
}

fn make_templates() -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    m.insert("src".to_owned(), "src".to_owned());
    m.insert("gnu".to_owned(), "../common/gnu".to_owned());
    m
}

fn expect_structured_error<'a>(
    errors: &'a [SemanticError],
    kind: SemanticErrorKind,
    expected: DiagnosticId,
) -> &'a SemanticError {
    let err = errors
        .iter()
        .find(|err| err.kind == kind && err.diagnostic_id == Some(expected))
        .expect("structured semantic diagnostic");
    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
    err
}

// ──── Valid forms ────

#[test]
fn valid_provider_import_passes() {
    let errors = analyze(r#"importa ex "norma:chorda" chorda"#, None);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
}

#[test]
fn valid_scoped_provider_imports_pass() {
    for source in [
        r#"importa ex "@faberlang/gradus:tensor" tensor"#,
        r#"importa ex "@santiagorodruigez/faber-custom-code:utils" utils"#,
        r#"importa ex "@acme/math_v1.2:sub/linear" linear"#,
        r#"importa ex "my_code:utils" utils"#,
        r#"importa ex "my-code:utils" utils"#,
    ] {
        let errors = analyze(source, None);
        assert!(
            errors.is_empty(),
            "unexpected errors for {source}: {errors:?}"
        );
    }
}

#[test]
fn malformed_scoped_provider_imports_rejected() {
    for path in [
        "@owner:mod",
        "@/pkg:mod",
        "@owner/:mod",
        "@a/b/c:mod",
        "@../pkg:mod",
        "@./pkg:mod",
        "@owner/..:mod",
        "@owner/.:mod",
        "@owner/pkg:",
        "@owner/pkg:a:b",
        "@owner/pkg:a//b",
        "@owner/pkg:../mod",
        "@owner/pkg:mod name",
        "@:mod",
        "@owner/pkg",
    ] {
        let source = format!(r#"importa {{ ex = "{path}", nomen = m }}"#);
        let errors = analyze(&source, None);
        assert_eq!(
            errors.len(),
            1,
            "expected exactly one error for malformed scoped path `{path}`, got {errors:?}"
        );
        expect_structured_error(
            &errors,
            SemanticErrorKind::ImportAbsent,
            DiagnosticId::ImportUnknownScheme,
        );
    }
}

#[test]
fn valid_relative_import_passes() {
    let errors = analyze(r#"importa ex "./sibling" sibling"#, None);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
}

#[test]
fn valid_template_import_with_config_passes() {
    let templates = make_templates();
    let errors = analyze(r#"importa ex "§src/types" types"#, Some(&templates));
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
}

#[test]
fn valid_default_src_template_passes() {
    // §src is a default even when templates map is present
    let templates = make_templates();
    let errors = analyze(r#"importa ex "§src/voxel" voxel"#, Some(&templates));
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
}

// ──── Parent traversal (`..`) ────

#[test]
fn reject_starting_dot_dot() {
    let errors = analyze(r#"importa ex "../src/voxel" voxel"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportParentTraversal,
    );
}

#[test]
fn reject_mid_dot_dot() {
    let errors = analyze(r#"importa ex "a/../b" b"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportParentTraversal,
    );
}

#[test]
fn reject_ending_dot_dot() {
    let errors = analyze(r#"importa { ex = "a/b/..", nomen = b }"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportParentTraversal,
    );
}

#[test]
fn reject_bare_dot_dot() {
    let errors = analyze(r#"importa { ex = "..", nomen = parent }"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportParentTraversal,
    );
}

// ──── Absolute paths ────

#[test]
fn reject_unix_absolute_path() {
    let errors = analyze(r#"importa ex "/usr/lib/foo" foo"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportAbsolutePath,
    );
}

#[test]
fn reject_windows_absolute_path() {
    let errors = analyze(r#"importa { ex = "C:\\Users\\foo", nomen = foo }"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportAbsolutePath,
    );
}

// ──── Unknown scheme ────

#[test]
fn reject_https_scheme() {
    let errors = analyze(r#"importa ex "https://example.com/lib" lib"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportUnknownScheme,
    );
}

#[test]
fn reject_unknown_scheme() {
    let errors = analyze(r#"importa ex "ftp://files/pkg" pkg"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportUnknownScheme,
    );
}

#[test]
fn reject_bare_name_without_prefix() {
    let errors = analyze(r#"importa ex "justaname" name"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportUnknownScheme,
    );
}

// ──── Script mode (no templates) rejects all § forms ────

#[test]
fn reject_ssrc_in_script_mode() {
    // Script/bare mode has no templates map; §src must be rejected.
    let errors = analyze(r#"importa ex "§src/types" types"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportUnknownTemplate,
    );
}

#[test]
fn reject_section_in_script_mode() {
    // Any § form (not just §src) is rejected when templates is None.
    let errors = analyze(r#"importa ex "§gnu/common" common"#, None);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportUnknownTemplate,
    );
}

// ──── Template validation ────

#[test]
fn reject_unknown_template_name() {
    let templates = make_templates();
    let errors = analyze(r#"importa ex "§unknown/types" types"#, Some(&templates));
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportUnknownTemplate,
    );
}

#[test]
fn reject_bare_glyph() {
    let templates = make_templates();
    let errors = analyze(r#"importa ex "§/rest" rest"#, Some(&templates));
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportBareGlyph,
    );
}

#[test]
fn reject_bare_glyph_no_slash() {
    let templates = make_templates();
    let errors = analyze(r#"importa { ex = "§", nomen = bare }"#, Some(&templates));
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportBareGlyph,
    );
}

#[test]
fn reject_multiple_holes() {
    let templates = make_templates();
    let errors = analyze(r#"importa ex "§a/§b/rest" rest"#, Some(&templates));
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportMultipleHoles,
    );
}

#[test]
fn reject_positional_hole() {
    let templates = make_templates();
    let errors = analyze(r#"importa ex "§0/something" something"#, Some(&templates));
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportPositionalHole,
    );
}

#[test]
fn reject_positional_hole_1() {
    let templates = make_templates();
    let errors = analyze(r#"importa ex "§1/something" something"#, Some(&templates));
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportPositionalHole,
    );
}

// ──── Multiple errors ────

#[test]
fn multiple_errors_in_one_pass() {
    let source = r#"
importa ex "../src/bad" a
importa ex "/absolute/path" b
importa ex "https://evil.com/pkg" c
"#;
    let errors = analyze(source, None);
    // Three errors: parent traversal, absolute path, unknown scheme
    assert_eq!(errors.len(), 3);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportParentTraversal,
    );
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportAbsolutePath,
    );
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::ImportUnknownScheme,
    );
}

// ──── Mixed valid and invalid ────

#[test]
fn valid_imports_alongside_invalid() {
    let source = r#"
importa ex "norma:chorda" chorda
importa ex "./sibling" sibling
importa ex "../parent" parent
importa ex "https://cdn/pkg" pkg
"#;
    let errors = analyze(source, None);
    assert_eq!(errors.len(), 2);
}

// ──── Edge cases ────

#[test]
fn reject_empty_import_path() {
    let parse = radix_parser::parse(crate::test_support::lex_latin(r#"importa ex "" empty"#));
    assert!(
        parse
            .errors
            .iter()
            .any(|error| error.kind == ParseErrorKind::ImportInvalid
                && error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ImportNameInferenceFailed)),
        "empty import path should be rejected before semantic import-path validation: {:?}",
        parse.errors
    );
}

#[test]
fn reject_whitespace_only_import_path() {
    let errors = analyze(r#"importa { ex = "   ", nomen = spaces }"#, None);
    assert_eq!(errors.len(), 1);
}

#[test]
fn reject_tab_in_import_path() {
    let errors = analyze(r#"importa { ex = "\t", nomen = tab }"#, None);
    assert_eq!(errors.len(), 1);
}
