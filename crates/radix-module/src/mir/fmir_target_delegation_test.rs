//! FMIR package images are no longer single-file target identities.
//!
//! The retired spellings must not select a target or appear in discovery; package
//! image codecs do not imply a radix source-emission route.

use crate::codegen::{OutputMode, Target};
use crate::diagnostics::DiagnosticId;
use crate::program::compile_cli_source_with_locale_pack;
use crate::test_support::diagnostic_arg_eq;

#[test]
fn fmir_targets_are_not_single_file_targets() {
    for spelling in ["fmir", "fmir-text"] {
        assert_eq!(Target::from_spelling(spelling), None, "{spelling} must not select a target");
        assert!(
            crate::services::discoverable_targets()
                .iter()
                .all(|target| target.as_str() != spelling),
            "{spelling} must not be advertised as a source-emission target"
        );
    }
}

#[test]
fn neighboring_package_artifact_targets_refuse_single_file_codegen() {
    for (target, issue) in [
        (Target::MirScena, "package_artifact_route_required"),
        (Target::HirFhir, "fhir_serialization_dispatch_only"),
    ] {
        let result = compile_cli_source_with_locale_pack(
            "smoke.fab",
            "functio septem() → signatus { redde 7 }",
            target,
            Some(&crate::locale::latin_locale_pack()),
            OutputMode::Application,
            None,
        );
        assert!(!result.success(), "{target:?} must not emit via single-file codegen");
        assert!(
            result.diagnostics.iter().any(|d| {
                d.diagnostic_id == Some(DiagnosticId::CodegenSourceReemissionFailed)
                    && diagnostic_arg_eq(d, "issue", issue)
            }),
            "{target:?} must report {issue}: {:?}",
            result.diagnostics
        );
    }
}
