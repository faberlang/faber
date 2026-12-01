//! Table guard: the EVM profile's not-yet refusal names its gap through the
//! `_not_yet` suffix, while the unsupported-profile refusal keeps its own issue.

use radix_lexer::Span;

use super::{error, not_yet};

#[test]
fn evm_profile_not_yet_issue_carries_the_not_yet_suffix() {
    let span = Span::default();
    for (refusal, suffixed) in [
        (not_yet(span, "fields"), true),
        (
            error(
                span,
                radix_diagnostics::DiagnosticId::EvmContractUnsupported,
                "multiple_contracts",
            ),
            false,
        ),
        (
            error(
                span,
                radix_diagnostics::DiagnosticId::ContractAnnotationInvalid,
                "class_required",
            ),
            false,
        ),
    ] {
        let issue = refusal
            .issue()
            .expect("every profile refusal names its issue");
        assert_eq!(issue.ends_with("_not_yet"), suffixed, "{issue}");
    }
    assert_eq!(
        not_yet(span, "fields").issue(),
        Some("evm_contract_unsupported_not_yet")
    );
}
