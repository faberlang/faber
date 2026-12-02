//! Table guard: the EVM profile's not-yet refusal carries a `NotYet`
//! diagnostic identity, while unsupported-profile refusals keep their own IDs.

use radix_diagnostics::DiagnosticId;
use radix_lexer::Span;

use super::{error, not_yet};

#[test]
fn evm_profile_not_yet_diagnostic_carries_the_not_yet_suffix() {
    let span = Span::default();
    for (refusal, suffixed) in [
        (not_yet(span, "fields"), true),
        (
            error(
                span,
                DiagnosticId::EvmContractUnsupported,
                "multiple_contracts",
            ),
            false,
        ),
        (
            error(
                span,
                DiagnosticId::ContractAnnotationInvalid,
                "class_required",
            ),
            false,
        ),
    ] {
        let id = refusal
            .diagnostic_id
            .expect("every profile refusal carries a diagnostic id");
        assert_eq!(id.name().ends_with("NotYet"), suffixed, "{id:?}");
    }
    assert_eq!(
        not_yet(span, "fields").diagnostic_id,
        Some(DiagnosticId::EvmContractUnsupportedNotYet)
    );
}
