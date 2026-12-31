//! Re-export of [`radix_locale`] plus the semantic-error helper for deprecated spellings.

pub use radix_locale::*;

use radix_diagnostics::{
    DiagnosticFix, DiagnosticId, Edition, FixApplicability, SemanticErrorKind, WarningKind,
};

/// Build the shared `LOCALE005` / `I0008` semantic diagnostic and `MachineApplicable` `TextEdit`
/// for a deprecated or retired intrinsic or library-member spelling.
#[must_use]
pub fn deprecated_spelling_semantic_error(
    edition: Edition,
    kind: DeprecatedSpellingKind,
    alias: &str,
    replacement: &str,
    retired: Option<Edition>,
    span: radix_lexer::Span,
) -> crate::SemanticError {
    let is_retired = retired.is_some_and(|r| edition >= r);
    let mut err = crate::SemanticError::from_id(
        DiagnosticId::LocaleSpellingDeprecated,
        SemanticErrorKind::Warning(WarningKind::DeprecatedSpelling),
        span,
    )
    .with_hard_error(is_retired)
    .with_arg("kind", kind.as_str())
    .with_arg("alias", alias)
    .with_arg("replacement", replacement)
    .with_fix(DiagnosticFix::single(
        FixApplicability::MachineApplicable,
        span,
        replacement.to_owned(),
    ));
    if let Some(retired_edition) = retired {
        err = err.with_arg("retired", retired_edition.name());
    }
    err
}

#[cfg(test)]
#[path = "locale_schema_test.rs"]
pub(crate) mod schema_tests;

#[cfg(test)]
#[path = "locale_rational_test.rs"]
mod rational_tests;
