//! Tests for the temporary Phase 4–5 legacy transition bridge.

use std::collections::HashSet;

use crate::{DIAGNOSTIC_CODES, Diagnostic, DiagnosticId, Severity, lookup_by_legacy};

#[test]
fn every_registered_diagnostic_id_round_trips_through_legacy_bridge() {
    let mut seen = HashSet::with_capacity(DIAGNOSTIC_CODES.len());
    for entry in DIAGNOSTIC_CODES {
        let legacy = entry.id.legacy_identity();
        assert!(
            !legacy.code.is_empty(),
            "empty legacy code for {:?}",
            entry.id
        );
        if let Some(issue) = legacy.issue {
            assert!(!issue.is_empty(), "empty legacy issue for {:?}", entry.id);
        }
        assert!(
            seen.insert((legacy.code, legacy.issue)),
            "duplicate legacy identity ({}, {:?}) for {:?}",
            legacy.code,
            legacy.issue,
            entry.id
        );
        assert_eq!(
            lookup_by_legacy(legacy.code, legacy.issue),
            Some(entry.id),
            "reverse lookup mismatch for {:?}",
            entry.id
        );
    }
    assert_eq!(seen.len(), DIAGNOSTIC_CODES.len());
}

#[test]
fn lookup_by_legacy_returns_none_for_unknown_pairs() {
    assert_eq!(lookup_by_legacy("NOPE999", None), None);
    assert_eq!(
        lookup_by_legacy("SEM001", Some("definitely_not_an_issue")),
        None
    );
}

#[test]
fn bridged_constructors_populate_typed_id_and_legacy_wire_identity() {
    let diag = Diagnostic::from_id_bridged(DiagnosticId::UnknownIdentifier);
    assert_eq!(diag.diagnostic_id(), Some(DiagnosticId::UnknownIdentifier));
    assert_eq!(diag.severity, Severity::Error);
    assert_eq!(diag.code, Some("SEM001"));
    assert_eq!(diag.issue(), Some("unknown_identifier"));
    assert_eq!(
        diag.display_label().as_deref(),
        Some("SEM001:unknown_identifier")
    );

    let advisory = Diagnostic::from_id_bridged(DiagnosticId::LocaleKeywordSuggestion);
    assert_eq!(
        advisory.diagnostic_id(),
        Some(DiagnosticId::LocaleKeywordSuggestion)
    );
    assert_eq!(advisory.severity, Severity::Warning);
    assert_eq!(advisory.code, Some("LOCALE002"));
    assert_eq!(advisory.issue(), None);
    assert_eq!(advisory.display_label().as_deref(), Some("LOCALE002"));

    let prose = Diagnostic::from_id_bridged_with_message(
        DiagnosticId::CodegenSourceReemissionFailed,
        "code generation failed: unsupported construct",
    );
    assert_eq!(
        prose.diagnostic_id(),
        Some(DiagnosticId::CodegenSourceReemissionFailed)
    );
    assert_eq!(prose.code, Some("CODEGEN001"));
    assert_eq!(prose.issue(), None);
    assert_eq!(prose.display_label().as_deref(), Some("CODEGEN001"));
}

#[test]
fn envelope_diagnostics_refine_id_when_issue_arg_attached() {
    let exact = Diagnostic::codegen_error("go bare conversion")
        .with_arg("issue", "go_bare_conversio_in_failable_context");
    assert_eq!(
        exact.diagnostic_id(),
        Some(DiagnosticId::GoBareConversionInFailableContext)
    );
    assert_eq!(exact.code, Some("CODEGEN001"));

    let not_yet = Diagnostic::codegen_error("python gap").with_arg("issue", "ad_not_yet");
    assert_eq!(
        not_yet.diagnostic_id(),
        Some(DiagnosticId::CodegenUnsupportedNotYet)
    );
    assert_eq!(not_yet.issue(), Some("ad_not_yet"));

    let pkg = Diagnostic::from_id_bridged_with_message(
        DiagnosticId::PackageBuildFailed,
        "device out of memory",
    )
    .with_arg("issue", "E_DEVICE_OUT_OF_MEMORY");
    assert_eq!(pkg.diagnostic_id(), Some(DiagnosticId::DeviceOutOfMemory));
    assert_eq!(pkg.code, Some("PKG001"));

    let info = Diagnostic::from_id_bridged_with_message(
        DiagnosticId::KernelSerializedOnDevice,
        "kernel serialized",
    )
    .with_arg("issue", "single_lane");
    assert_eq!(info.diagnostic_id(), Some(DiagnosticId::SingleLane));
    assert_eq!(info.code, Some("INFO001"));

    let io = Diagnostic::error("read failed").with_bridged_id(DiagnosticId::SourceReadFailed);
    assert_eq!(io.diagnostic_id(), Some(DiagnosticId::SourceReadFailed));
    assert_eq!(io.code, Some("IO001"));
    assert_eq!(io.issue(), Some("source_read_failed"));
}

#[test]
fn verte_source_not_constructor_identity_round_trips() {
    let id = DiagnosticId::VerteSourceNotConstructor;
    assert_eq!(
        crate::lookup_by_code("E1772").map(|entry| entry.id),
        Some(id)
    );
    assert_eq!(
        lookup_by_legacy("SEM011", Some("verte_source_not_constructor")),
        Some(id)
    );
    assert_eq!(id.legacy_identity().code, "SEM011");
    assert_eq!(
        id.legacy_identity().issue,
        Some("verte_source_not_constructor")
    );
}
