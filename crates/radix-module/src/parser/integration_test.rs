//! Integration tests for parser → diagnostic conversion.
//!
//! These tests cover invalid-form rejection and structured-diagnostic conversion
//! paths that depend on `DiagnosticConvert` (defined in `radix_module::diagnostics`)
//! and the driver. They stayed in the radix crate when the parser core moved
//! to the `radix-parser` sibling crate because the diagnostic-conversion trait
//! is a radix-owned integration surface, not a parser-leaf concern.

use crate::diagnostics::{Diagnostic, DiagnosticConvert, DiagnosticId};
use crate::driver::AnalyzeRequest;
use crate::lexer::lex_with_locale_pack;
use crate::parser::{ParseErrorKind, ParseResult, parse};
use crate::test_support::args_have_no_legacy_message;

/// The built-in Latin (`la`) reader pack: the canonical surface the parser
/// tests below are written in.
fn la_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("installed la pack should load")
}

/// Convenience wrapper: parse source that is expected to succeed.
#[allow(dead_code)]
fn parse_ok(source: &str) -> ParseResult {
    let result = parse(lex_with_locale_pack(source, &la_pack()));
    assert!(result.success(), "expected clean parse, got errors: {:?}", result.errors);
    result
}

// =============================================================================
// Conversion vel migration diagnostic
// =============================================================================

#[test]
fn conversion_coalesce_fallback_reports_migration_diagnostic() {
    let source = r#"sit _ n ← "bad" ↦ signatus vel 0"#;
    let result = parse(lex_with_locale_pack(source, &la_pack()));
    let err = result
        .errors
        .iter()
        .find(|err| err.diagnostic_id == Some(DiagnosticId::ConversionRecoveryUsesCoalesce))
        .expect("structured conversio vel migration diagnostic");
    let diagnostic = Diagnostic::from_parse_error("test.fab", source, err);
    assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::ConversionRecoveryUsesCoalesce));
    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
}

// =============================================================================
// Prefix predicate diagnostics (literal-prefix guard)
// =============================================================================

fn assert_retired_prefix_predicate(source: &str, predicate: &str, replacement: &str) {
    let result = parse(lex_with_locale_pack(source, &la_pack()));
    let err = result
        .errors
        .iter()
        .find(|err| {
            err.kind == ParseErrorKind::Expected && err.diagnostic_id == Some(DiagnosticId::RetiredPrefixPredicate)
        })
        .expect("retired prefix predicate diagnostic");
    let diagnostic = Diagnostic::from_parse_error("test.fab", source, err);
    assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::RetiredPrefixPredicate));
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "predicate" && arg.value == predicate)
    );
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "replacement" && arg.value == replacement)
    );
}

fn assert_semantic_rejection(source: &str) {
    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let result = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default());
    let Some(diags) = result.err() else {
        panic!("expected semantic rejection, got ok for: {source}")
    };
    assert!(
        diags.iter().any(|d| matches!(
            d.semantic_kind(),
            Some(
                crate::semantic::SemanticErrorKind::VariableUndefined
                    | crate::semantic::SemanticErrorKind::TypeUndefined
            )
        )),
        "expected name-resolution rejection for: {source}, got: {diags:?}"
    );
}

fn assert_call_form_constructor_rejected(source: &str) {
    // The type-expression head is claimed by the parser as a typed-zero
    // constructor, so the retired call form is refused at parse time: a
    // constructor is not callable.
    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let result = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default());
    let Some(diags) = result.err() else {
        panic!("expected rejection, got ok for: {source}")
    };
    assert!(
        diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ConstructorStorePositionOnly)),
        "expected ConstructorStorePositionOnly for: {source}, got: {diags:?}"
    );
}

#[test]
fn retired_prefix_predicates_emit_rewrite_diagnostics() {
    assert_retired_prefix_predicate("sit _ x ← falsum disabled", "falsum", "value ≡ falsum");
    assert_retired_prefix_predicate("sit _ x ← verum enabled", "verum", "value ≡ verum");
    // design note/design note: `nulla` is the null value literal, so it is a
    // literal-prefix form. `nihil` is no longer a value spelling.
    assert_retired_prefix_predicate("sit _ x ← nulla maybe", "nulla", "value ⊨ nihil");
}

#[test]
fn required_prefix_predicates_stay_rejected() {
    assert_semantic_rejection("incipit { sit _ x ← nonnihil maybe }");
    assert_semantic_rejection("incipit { sit _ x ← nonnulla maybe }");
    assert_semantic_rejection("incipit { sit _ x ← negativum count }");
    assert_semantic_rejection("incipit { sit _ x ← positivum count }");
}

#[test]
fn postfix_array_variable_type_is_rejected() {
    assert_semantic_rejection("incipit { sit textus[] words ← vacua }");
}

// =============================================================================
// Expression ad block rejection
// =============================================================================

#[test]
fn expression_call_rejects_block_form() {
    let source = r"sit _ s ← ad 'runtime:echo' { }";
    let result = parse(lex_with_locale_pack(source, &la_pack()));
    let err = result
        .errors
        .iter()
        .find(|err| err.diagnostic_id == Some(DiagnosticId::ExpressionAdBlock))
        .expect("structured expression ad block diagnostic");
    let diagnostic = Diagnostic::from_parse_error("test.fab", source, err);
    assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::ExpressionAdBlock));
    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
}

// =============================================================================
// JSON literal rejection diagnostics
// =============================================================================

#[test]
fn json_literal_rejects_bare_identifier_key() {
    let source = r"sit _ v ← { name: 1 }";
    let result = parse(lex_with_locale_pack(source, &la_pack()));
    let err = result
        .errors
        .iter()
        .find(|err| err.diagnostic_id == Some(DiagnosticId::JsonQuotedKey))
        .expect("structured quoted-key diagnostic");
    let diagnostic = Diagnostic::from_parse_error("test.fab", source, err);
    assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::JsonQuotedKey));
    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
}

#[test]
fn json_literal_rejects_faber_keywords_as_values() {
    // verum/falsum/nihil are Faber keywords; JSON wants true/false/null.
    let source = r#"sit _ v ← { "x": verum }"#;
    let result = parse(lex_with_locale_pack(source, &la_pack()));
    let err = result
        .errors
        .iter()
        .find(|err| err.diagnostic_id == Some(DiagnosticId::JsonFaberKeywordValue))
        .expect("structured JSON keyword diagnostic");
    let diagnostic = Diagnostic::from_parse_error("test.fab", source, err);
    assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::JsonFaberKeywordValue));
    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
}

// =============================================================================
// Type-call constructor rejection (semantic name resolution)
// =============================================================================

#[test]
fn scalar_type_call_constructor_is_rejected() {
    assert_semantic_rejection(r#"incipit { sit _ n ← numerus("42") }"#);
}

#[test]
fn list_type_call_constructor_is_rejected() {
    assert_semantic_rejection("incipit { sit _ xs ← lista<signatus>([1, 2]) }");
}

#[test]
fn tensor_long_constructor_is_rejected() {
    assert_call_form_constructor_rejected("incipit { sit _ t ← tensor<f32, [2]>([1.0, 2.0]) }");
}

#[test]
fn vector_long_constructor_is_rejected() {
    assert_call_form_constructor_rejected("incipit { sit _ v ← vector<f32, magnitudo 4>(1.0, 2.0, 3.0, 4.0) }");
}

#[test]
fn matrix_long_constructor_is_rejected() {
    assert_call_form_constructor_rejected("incipit { sit _ m ← matrix<f32, [2, 2]>(1.0, 0.0, 0.0, 1.0) }");
}

fn assert_list_bracket_constructor_accepted(source: &str) {
    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let analyzed = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .unwrap_or_else(|diags| panic!("expected the stated bracket constructor to be accepted, got: {diags:?}"));
    // `nota` is a ruled deprecation (W0064); these cases assert the stated
    // bracket constructor is accepted, so they ignore that warning.
    let unexpected: Vec<_> = analyzed
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.diagnostic_id != Some(DiagnosticId::IoFormDeprecated))
        .collect();
    assert!(
        unexpected.is_empty(),
        "expected no diagnostics for the stated bracket constructor, got: {unexpected:?}"
    );
}

#[test]
fn list_bracket_constructor_as_call_argument_is_accepted() {
    // The stated bracket constructor is a value expression at any depth: a
    // call argument builds the `verte` over the array like an initializer.
    assert_list_bracket_constructor_accepted(
        "functio f(lista<signatus> xs) → vacuum { nota xs }\nincipit { f(lista<signatus>[1, 2]) }",
    );
}

#[test]
fn list_bracket_constructor_parenthesized_is_accepted() {
    assert_list_bracket_constructor_accepted("incipit { sit lista<signatus> xs ← (lista<signatus>[1, 2])\n nota xs }");
}

#[test]
fn list_bracket_constructor_bound_to_a_name_is_accepted() {
    assert_list_bracket_constructor_accepted("incipit { sit lista<signatus> xs ← lista<signatus>[1, 2]\n nota xs }");
}

// =============================================================================
// Vector width issue diagnostic
// =============================================================================

#[test]
fn vector_long_constructor_without_width_is_rejected() {
    assert_semantic_rejection("incipit { sit _ v ← vector<f32>(1.0) }");
}

// =============================================================================
// Retired sugar constructors
// =============================================================================

#[test]
fn tensor_sugar_constructor_is_rejected() {
    assert_call_form_constructor_rejected("incipit { sit _ t ← tf32[2]([1.0, 2.0]) }");
}

#[test]
fn vector_sugar_constructor_is_rejected() {
    assert_call_form_constructor_rejected("incipit { sit _ v ← vf32[4](1.0, 2.0, 3.0, 4.0) }");
}

#[test]
fn matrix_sugar_constructor_is_rejected() {
    assert_call_form_constructor_rejected("incipit { sit _ m ← mf32[2, 2](1.0, 0.0, 0.0, 1.0) }");
}

// =============================================================================
// Inline comment lex diagnostic bridge
// =============================================================================

const BRACE_INLINE_FIXTURE: &str = "functio f() → vacuum { sit signatus x ← 1 + # inline\n  2 }\n";

#[test]
fn parser_bridge_normalizes_inline_comment_as_lex_diagnostic() {
    let parse_result = parse(lex_with_locale_pack(BRACE_INLINE_FIXTURE, &la_pack()));
    assert!(!parse_result.success());

    let error = parse_result
        .errors
        .iter()
        .find(|error| {
            matches!(
                error.error_kind,
                Some(radix_diagnostics::PhaseErrorKind::Lex(
                    crate::lexer::LexErrorKind::InlineComment
                ))
            )
        })
        .expect("unclaimed inline comment error");
    let diagnostic = Diagnostic::from_parse_error("inline.fab", BRACE_INLINE_FIXTURE, error);

    assert_eq!(diagnostic.phase, crate::diagnostics::DiagnosticPhase::Lex);
    assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::InlineHashAfterCode));
}

// =============================================================================
// Semantic-level sparsa rejection (driver integration)
// =============================================================================

#[test]
fn rejects_bare_sparse() {
    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let result = crate::driver::analyze_source(
        &session,
        "bare-sparsa.fab",
        "incipit { sit sparsa x ← vacua }",
        AnalyzeRequest::default(),
    );
    let Some(diags) = result.err() else {
        panic!("expected sparsa type error, got ok");
    };
    assert!(
        diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::SemanticSparsaIncomplete010)),
        "expected sparsa incomplete diagnostic fact, got: {diags:?}"
    );
}

// =============================================================================
// Retired `sic` conditional: migration diagnostic keyed on structure
// =============================================================================

#[test]
fn retired_sic_conditional_reports_conditional_sic_removed() {
    let source = "sit _ v ← c sic 1 secus 2";
    let result = parse(lex_with_locale_pack(source, &la_pack()));
    let err = result
        .errors
        .iter()
        .find(|err| err.diagnostic_id == Some(DiagnosticId::ConditionalSicRemoved))
        .expect("conditional_sic_removed diagnostic");
    let diagnostic = Diagnostic::from_parse_error("test.fab", source, err);
    assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::ConditionalSicRemoved));
    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
}
