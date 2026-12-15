//! Clean-break contract for the removed ternary spellings (DECISIONS design note).
//!
//! `c ? a : b` and `c sic a secus b` (en `yields … else`) report migration
//! diagnostics recommending the localized prefix form, not generic parse
//! errors. The retired `sic` is an identifier outside the old conditional
//! shape, and `?` keeps its optional-chain forms.

use crate::test_support::parse_ok_la;

/// Pins the migration diagnostic by structure: kind, typed identity, span
/// and exact interpolation arguments, never prose.
fn assert_sic_migration(source: &str) {
    let result = crate::test_support::parse_program_la(source);
    let error = result
        .errors
        .iter()
        .find(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConditionalSicRemoved)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected conditional_sic_removed for {source:?}: {:?}",
                result.errors
            )
        });
    assert_eq!(error.kind, crate::ParseErrorKind::ExpressionInvalid);
    assert_eq!(
        &source[error.span.start as usize..error.span.end as usize],
        "sic"
    );
    // The typed ID selects the localized row without a legacy `issue` arg.
    assert!(error.args.is_empty(), "unexpected args: {:?}", error.args);
}

#[test]
fn sic_migration_diagnostic_keeps_kind_identity_and_span() {
    assert_sic_migration("sit _ v ← c sic 1 secus 2");
    assert_sic_migration("sit _ v ← a ∧ b sic 1 secus 2");
}

#[test]
fn retired_words_are_ordinary_identifiers() {
    // KW-1: `sic` and the retired predicate words left the registry. Only the
    // exact `c sic <value>` shape on one line reports the migration; a binding
    // or reference by that name parses.
    let _ = parse_ok_la("sit _ sic ← 1\nsit _ v ← sic");
    let _ =
        parse_ok_la("sit _ v ← c\nsit _ w ← 2\nsit _ positivum ← 3\nsit _ nonnulla ← positivum");
    let _ = parse_ok_la("sit _ v ← a\nsic ← 2");
}

#[test]
fn optional_chain_forms_survive_the_removal() {
    let _ = parse_ok_la("sit _ v ← a?b\nsit _ w ← a?[0]\nsit _ x ← a?(1)");
    // A depth-0 comma ends the retired-ternary probe, so a later keyed entry
    // colon in the same list cannot claim `a?b` as `? :`.
    let _ = parse_ok_la("sit _ v ← [a?b, { \"k\": 1 }]");
    // A later statement's labeled type argument must not reach back across a
    // depth-0 newline and claim a finished `a?b` as a retired ternary.
    let _ = parse_ok_la("sit _ v ← a?b\nsit ratio<g: f32> w ← { g = 1.0 }");
}

/// Pins E0383 by structure for retired `? :`, including complex then-branches
/// that must not be claimed as optional members.
fn assert_question_colon_migration(source: &str) {
    let result = crate::test_support::parse_program_la(source);
    let error = result
        .errors
        .iter()
        .find(|error| {
            error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ConditionalQuestionColonRemoved)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected conditional_question_colon_removed for {source:?}: {:?}",
                result.errors
            )
        });
    assert_eq!(error.kind, crate::ParseErrorKind::ExpressionInvalid);
    assert!(
        source[error.span.start as usize..error.span.end as usize].contains('?'),
        "expected diagnostic span to cover the retired `?`, got {:?}",
        &source[error.span.start as usize..error.span.end as usize]
    );
}

#[test]
fn question_colon_migration_keeps_complex_then_branches() {
    assert_question_colon_migration("sit _ v ← c ? a : b");
    assert_question_colon_migration("sit _ v ← c ? a.b : d");
    assert_question_colon_migration("sit _ v ← c ? a() : b");
    // Nested colons stay inside the then-branch; the depth-0 `:` still wins.
    assert_question_colon_migration("sit _ v ← c ? a.b(x: y) : d");
    // Depth > 0 newlines stay inside the then-branch; the trailing `:` still wins.
    assert_question_colon_migration("sit _ v ← c ? a.b(\n x\n) : d");
    // A depth-0 newline before `:` still continues the retired ternary.
    assert_question_colon_migration("sit _ v ← c ? a.b\n: d");
}
