//! Resolve typecheck `(SemanticErrorKind, issue)` pairs through the central legacy bridge.
//!
//! Typecheck helpers still accept `&'static str` issue keys. Unregistered pairs trip a
//! debug assertion and retain their original `(kind, issue)` identity in release builds.
//! Tests use two synthetic SEM010 issues that map to the generic type mismatch ID.

use crate::{SemanticError, SemanticErrorKind};
use radix_lexer::Span;

pub(super) fn typecheck_error(
    kind: SemanticErrorKind,
    issue: &'static str,
    span: Span,
) -> SemanticError {
    let code = crate::semantic_spec(kind).code;
    if let Some(id) = radix_diagnostics::lookup_by_legacy(code, Some(issue)) {
        return SemanticError::from_id(id, kind, span);
    }
    #[cfg(test)]
    if code == "SEM010" && matches!(issue, "test" | "recursive") {
        return SemanticError::from_id(radix_diagnostics::DiagnosticId::TypeMismatch, kind, span);
    }
    debug_assert!(
        false,
        "unregistered typecheck diagnostic pair: ({code}, {issue:?})"
    );
    SemanticError::structured(kind, span).with_arg("issue", issue)
}
