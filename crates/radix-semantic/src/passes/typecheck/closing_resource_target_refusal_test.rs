//! Target-dependent refusal identity for the conversation `resource_id` call.
//!
//! The corpus reject case
//! `behavior/closing/retained-channel-resource-identity-requires-a-text-kind-and-error-sink-2`
//! pins the same identities: the Cranelift target refuses resource identity by name
//! (`E1248`) before any handler requirement is considered, while the Faber
//! re-emission target admits the operation and instead requires an error
//! handler (`E1137`) because the enclosing function has no error sink.

use crate::test_support::analyze_source_for_target_la;
use radix_target::Target;

const PLAIN_FUNCTION_RESOURCE_ID: &str = r#"
functio f(sermo s) → signatus {
    redde s.resource_id("Connection")
}
"#;

fn error_codes(target: Target) -> Vec<radix_diagnostics::DiagnosticId> {
    analyze_source_for_target_la(PLAIN_FUNCTION_RESOURCE_ID, target)
        .diagnostics
        .iter()
        .filter(|error| error.is_error())
        .filter_map(|error| error.diagnostic_id)
        .collect()
}

#[test]
fn clif_jit_refuses_resource_identity_by_name() {
    let codes = error_codes(Target::MirClif);
    assert!(
        codes.contains(&radix_diagnostics::DiagnosticId::StreamResourceTargetUnsupported),
        "clif must refuse resource identity by name: {codes:?}"
    );
    assert!(
        !codes.contains(&radix_diagnostics::DiagnosticId::FailableCallRequiresHandler),
        "the target refusal must precede the handler requirement: {codes:?}"
    );
}

#[test]
fn faber_reemission_requires_a_handler_for_the_same_call() {
    let codes = error_codes(Target::HirFaber);
    assert!(
        codes.contains(&radix_diagnostics::DiagnosticId::FailableCallRequiresHandler),
        "faber re-emission admits resource identity and requires a handler: {codes:?}"
    );
    assert!(
        !codes.contains(&radix_diagnostics::DiagnosticId::StreamResourceTargetUnsupported),
        "faber re-emission must not refuse resource identity: {codes:?}"
    );
}
