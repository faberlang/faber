//! Diagnostic builders for `@ faber deprecated` API use and deprecated `@ radix` root.

use std::str::FromStr;

use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition, FixApplicability};
use radix_lexer::Span;

use crate::file_interface::InterfaceDeprecation;
use crate::{SemanticError, SemanticErrorKind, WarningKind};

/// Build `DeprecatedApiUse` (`I0009` / `WARN043`) for a consumer use of a deprecated declaration.
///
/// When `dep.retired` parses to an [`Edition`] `r` with `edition >= r`, marks the diagnostic as
/// an unsuppressible hard error (`hard_error = true`); otherwise emits a soft `Info` advisory.
#[must_use]
pub fn deprecated_api_use_error(
    edition: Edition,
    kind: &'static str,
    name: &str,
    dep: &InterfaceDeprecation,
    span: Span,
) -> SemanticError {
    let retired_edition = dep
        .retired
        .as_deref()
        .and_then(|text| Edition::from_str(text).ok());
    let is_retired = retired_edition.is_some_and(|r| edition >= r);

    let mut err = SemanticError::from_id(
        DiagnosticId::DeprecatedApiUse,
        SemanticErrorKind::Warning(WarningKind::DeprecatedApiUse),
        span,
    )
    .with_hard_error(is_retired)
    .with_arg("kind", kind)
    .with_arg("name", name);

    if let Some(since) = &dep.since {
        err = err.with_arg("deprecation_since", since.as_str());
    }
    if let Some(note) = &dep.note {
        err = err.with_arg("deprecation_note", note.as_str());
    }
    if let Some(replace) = &dep.replace {
        err = err.with_arg("deprecation_replacement", replace.as_str());
    }
    if let Some(retired) = &dep.retired {
        err = err.with_arg("deprecation_retired", retired.as_str());
    }
    err
}

/// Build `RadixAnnotationDeprecated` (`I0010` / `WARN044`) for `@ radix` usage.
///
/// Soft `Info` in `balbus` with a `MachineApplicable` `TextEdit` replacing `radix` -> `faber`;
/// unsuppressible `Error` in `hyginus` (`edition >= Edition::Hyginus`).
#[must_use]
pub fn radix_annotation_deprecated_error(edition: Edition, span: Span) -> SemanticError {
    let is_retired = edition >= Edition::Hyginus;
    SemanticError::from_id(
        DiagnosticId::RadixAnnotationDeprecated,
        SemanticErrorKind::Warning(WarningKind::DeprecatedRadixAnnotation),
        span,
    )
    .with_hard_error(is_retired)
    .with_arg("replacement", "faber")
    .with_arg("retired", Edition::Hyginus.name())
    .with_fix(DiagnosticFix::single(
        FixApplicability::MachineApplicable,
        span,
        "faber".to_owned(),
    ))
}
