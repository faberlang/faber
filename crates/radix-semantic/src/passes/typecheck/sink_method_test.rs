//! `immerge` — the contract's `sink` method form on the collection receivers.
//!
//! `xs.sink(v)` is the method twin of the `⇇` sink-into operator: the
//! canonical Latin `immerge` is registered once on `lista` and once on
//! `copia`, both lowering to the `collection Append` MIR op that `appende` /
//! `adde` already use. The English surface is `sink`; the item must be exactly
//! the receiver's `T`.
//!
//! Fixtures are written in the English surface.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

/// The fixtures are written in the English surface.
fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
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

// =============================================================================
// Accepted shapes
// =============================================================================

// =============================================================================
// Rejected shapes
// =============================================================================

#[test]
fn sink_method_rejects_a_wider_item() {
    assert_rejects(
        "main {\n    mut list<string> xs ← []\n    xs.sink(1)\n}",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::SemanticArgumentTypeMismatch,
    );
}
