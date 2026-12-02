//! Module-facing diagnostic API: transport, catalog lookup, phase conversion, and rendering.
//!
//! `radix-diagnostics` owns transport values and source-coordinate helpers; `radix-semantic`
//! owns the phase catalogs and code/argument lookup. This module joins those public APIs with
//! adapters in `convert` and terminal/plain-text presentation in `render`. Re-exports retain
//! their owners' contracts; this facade adds no new diagnostic representation or catalog.
//!
//! Producers must keep typed kinds, codes, named arguments, display filenames, and source-byte
//! spans coherent. Conversion owns captured line context but does not validate spans or template
//! completeness. Rendering may use an explicit diagnostic locale pack without changing the source
//! reader's locale; missing source context is allowed. Only the terminal renderers write to
//! stderr. Catalog queries and conversions construct data without reading source files. Driver
//! code owns warning promotion and deciding whether diagnostics prevent output.

mod convert;
mod render;

#[cfg(test)]
mod catalog_test;

/// Phase adapters implemented in `convert`; each attaches source context without rendering.
pub use convert::{
    convert_from_lex_error as from_lex_error, convert_from_locale_suggestion as from_locale_suggestion,
    convert_from_parse_error as from_parse_error, convert_from_semantic_error as from_semantic_error,
};
/// Shared diagnostic data and source helpers owned by `radix-diagnostics`.
pub use radix_diagnostics::{
    DEPRECATION_SPECS, DIAGNOSTIC_CODES, DeprecationCategory, DeprecationLifecycle, DeprecationOutcome,
    DeprecationSpec, Diagnostic, DiagnosticArg, DiagnosticEntry, DiagnosticFix, DiagnosticGroups, DiagnosticId,
    DiagnosticPhase, DiagnosticSpec, Edition, EditionParseError, FixApplicability, FixValidationError,
    LegacyDiagnosticIdentity, LexErrorKind, MIGRATION_DEPRECATED_SPELLINGS, MIGRATION_DIAGNOSTIC_FIXES,
    MIGRATION_NORMALIZE_KERNEL_HEADS, MIGRATION_RADIX_TO_FABER, MIGRATION_RETIRED_GLYPHS, MigrationId, ParseErrorKind,
    PhaseErrorKind, RETIRED_DIAGNOSTIC_CODES, SemanticErrorKind, Severity, Span, TextEdit, WarningKind, apply_edits,
    deprecation_lifecycle, deprecation_outcome, diagnostic_identity, diagnostics_in_group,
    generic_air_specialization_spec, get_line_at_offset, is_flat_diagnostic_code, is_retired_code,
    locale_suggestion_spec, locale_unknown_spec, lookup_by_code, lookup_by_legacy, nearest_char_boundary,
    offset_to_line, parse_arg_value, validate_edits,
};
/// Catalog and named-argument queries owned by `radix-semantic`.
pub use radix_semantic::{
    all_diagnostic_specs, arg_value, lex_spec, parse_message, parse_spec, quote_arg, semantic_spec,
};
/// Terminal and deterministic text renderers implemented in `render`.
pub use render::{
    render_diagnostics, render_diagnostics_with_pack, render_expanded, render_expanded_diagnostics,
    render_expanded_diagnostics_with_pack, render_expanded_with_pack, render_plain, render_plain_with_pack,
};

/// Trait enabling `Diagnostic::from_*` conversions and shared locale-suggestion filtering.
///
/// Import this trait to use the associated functions on the re-exported `Diagnostic`; the
/// implementation belongs to `convert`, not the lower-level diagnostic transport crate.
pub use convert::DiagnosticConvert;

/// Return whether `code` is a known diagnostic catalog code.
///
/// Recognizes both registered flat `[EWI]nnnn` codes (via [`lookup_by_code`]) and legacy
/// catalog codes (via [`all_diagnostic_specs`]) to validate `--deny <CODE>` names during
/// command setup. Matching is exact and case-sensitive; no trimming, prefix match, or
/// `CODE:issue` parsing occurs. An empty string or an unknown spelling returns `false`.
///
/// Membership does not imply warning severity, that deny policy can promote the code, or that
/// this compilation can produce it. This query performs no I/O and does not validate issue names
/// or template argument completeness.
#[must_use]
pub fn is_known_diagnostic_code(code: &str) -> bool {
    lookup_by_code(code).is_some() || all_diagnostic_specs().iter().any(|spec| spec.code == code)
}
