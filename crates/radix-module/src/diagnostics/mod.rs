//! Module-facing diagnostic API: transport, catalog lookup, phase conversion, and rendering.
//!
//! `radix-diagnostics` owns transport values and source-coordinate helpers; `radix-semantic`
//! owns the phase catalogs and code/argument lookup. This module joins those public APIs with
//! adapters in `convert` and terminal/plain-text presentation in `render`.
//!
//! Producers carry typed kinds, codes, named arguments, and byte spans from the same source;
//! conversion does not turn them into localized prose. Rendering may use an explicit locale
//! pack and tolerates absent source context. Only the terminal renderers write to stderr;
//! catalog queries and conversions construct data. Driver code owns warning promotion and
//! deciding whether diagnostics prevent output.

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
    Diagnostic, DiagnosticArg, DiagnosticPhase, DiagnosticSpec, LexErrorKind, ParseErrorKind, PhaseErrorKind,
    SemanticErrorKind, Severity, Span, WarningKind, diagnostic_identity, get_line_at_offset, locale_suggestion_spec,
    locale_unknown_spec, nearest_char_boundary, offset_to_line, parse_arg_value,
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

/// Trait providing historical `Diagnostic::from_*` associated functions.
///
/// Import this trait (or `crate::diagnostics::DiagnosticConvert`) in modules
/// that call `Diagnostic::from_lex_error` and siblings.
pub use convert::DiagnosticConvert;

/// Return whether `code` is a known diagnostic catalog code.
///
/// Backed by [`all_diagnostic_specs`], this is the validation source for
/// `--deny <CODE>` CLI flags: an unknown code is rejected at parse time rather
/// than silently failing to match any diagnostic. Matching is exact and case-sensitive;
/// an empty string or an unknown spelling returns `false`. This checks catalog membership,
/// not whether the current compilation can produce that code, and performs no I/O.
#[must_use]
pub fn is_known_diagnostic_code(code: &str) -> bool {
    all_diagnostic_specs().iter().any(|spec| spec.code == code)
}
