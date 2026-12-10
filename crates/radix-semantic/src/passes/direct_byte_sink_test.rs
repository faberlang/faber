//! The ruled direct encode `buf ⇇ (val ↦ list<b8, [K]> via le|be)`.
//!
//! Only an authored endian conversion of a sized numeric into a dynamic
//! `list<b8>` sink writes its bytes bytewise. The conversion keeps its own
//! refusals, the sink must be `mut`, and every neighbouring shape (a bounded
//! byte value that is not the conversion, a non-byte or non-dynamic sink, a
//! missing or wrong endian or width) keeps its ordinary diagnostic.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn assert_accepts(source: &str) {
    let result = analyze_en(source);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(super::super::error::SemanticError::is_error),
        "expected no error, got: {:?}",
        result.diagnostics
    );
}

fn assert_rejects(source: &str, kind: SemanticErrorKind, expected: DiagnosticId) {
    let result = analyze_en(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.kind == kind && d.diagnostic_id == Some(expected)),
        "expected {kind:?} {expected:?}, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn direct_byte_sink_accepts_both_endian_orders_and_widths() {
    assert_accepts(
        r#"main {
    let u16 a ← 1
    let i32 b ← 2
    let i64 c ← 3
    let f32 d ← 1.5
    let f64 e ← 0.5
    mut list<b8> buf ← []
    buf ⇇ (a ↦ list<b8, [2]> via le)
    buf ⇇ (b ↦ list<b8, [4]> via be)
    buf ⇇ (c ↦ list<b8, [8]> via le)
    buf ⇇ (d ↦ list<b8, [4]> via be)
    buf ⇇ (e ↦ list<b8, [8]> via le)
}"#,
    );
}

#[test]
fn direct_byte_sink_rejects_a_non_mut_sink() {
    assert_rejects(
        r#"main {
    let u32 n ← 1
    let list<b8> buf ← []
    buf ⇇ (n ↦ list<b8, [4]> via le)
}"#,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver,
    );
}

#[test]
fn direct_byte_sink_keeps_the_conversion_refusals() {
    assert_rejects(
        r#"main {
    let u32 n ← 1
    mut list<b8> buf ← []
    buf ⇇ (n ↦ list<b8, [4]>)
}"#,
        SemanticErrorKind::ConversionInvalid,
        DiagnosticId::NumericToBytesUnspecified,
    );
    assert_rejects(
        r#"main {
    let u32 n ← 1
    mut list<b8> buf ← []
    buf ⇇ (n ↦ list<b8, [2]> via le)
}"#,
        SemanticErrorKind::ConversionInvalid,
        DiagnosticId::BytesEndianWidthMismatch,
    );
}

#[test]
fn direct_byte_sink_rejects_a_non_byte_sink() {
    assert_rejects(
        r#"main {
    let u32 n ← 1
    mut list<u32> buf ← []
    buf ⇇ (n ↦ list<b8, [4]> via le)
}"#,
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
}

#[test]
fn direct_byte_sink_rejects_a_bounded_byte_value_that_is_not_the_conversion() {
    assert_rejects(
        r#"main {
    mut list<b8> buf ← []
    let u32 n ← 1
    let list<b8, [4]> encoded ← n ↦ list<b8, [4]> via le
    buf ⇇ encoded
}"#,
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
}

#[test]
fn direct_byte_sink_keeps_the_ordinary_single_item_sink() {
    assert_accepts(
        r#"main {
    mut list<b8> buf ← []
    let u8 n ← 7
    buf ⇇ (n ↦ b8)
}"#,
    );
}

#[test]
fn direct_byte_sink_rejects_vector_source_conversion() {
    assert_rejects(
        r#"main {
    mut list<b8> buf ← []
    let vector<u32, size 4> v ← [1, 2, 3, 4]
    buf ⇇ (v ↦ list<b8, size 16> via le)
}"#,
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
}
