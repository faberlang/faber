//! Diagnostics for generic parameter ordering.

use super::*;

impl Parser {
    /// Diagnose a type parameter after the list has entered its size-parameter suffix.
    pub(super) fn type_param_after_size_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::TypeParamAfterSize,
            ParseErrorKind::TypeParameterInvalid,
            self.current_span(),
        )
        .with_arg("size_param", "magnitudo")
    }

    /// Diagnose a type or size parameter after the list has entered its policy-parameter suffix.
    pub(super) fn generic_param_after_via_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::GenericParamAfterVia,
            ParseErrorKind::TypeParameterInvalid,
            self.current_span(),
        )
        .with_arg("policy_param", "via")
    }
}
