//! Shared diagnostic transport and source locations across the compiler pipeline.
//!
//! Lexer, parser, semantic analysis, MIR, and tooling producers exchange findings
//! through these types without making this crate depend on their implementations.
//! This crate owns error taxonomies, named arguments, byte spans, and a few shared
//! catalog entries. The phase-specific catalogs live in `radix-semantic`;
//! normalization and terminal rendering live in `radix-module::diagnostics`.
//! Locale packs own translated message templates, not the meaning of a
//! diagnostic's kind or span.
//!
//! Producers supply a severity and message, then optionally a catalog code,
//! typed kind, named facts, and source context. No arena or interner is needed
//! to read a [`Diagnostic`]: argument values and captured source lines are owned
//! strings. A [`Span`] still needs its original source buffer and external file
//! identity to be interpreted. Producers must keep those coordinates coherent;
//! builders do not validate catalog membership or reconcile phase and kind.
//!
//! Missing codes, spans, lines, and help are supported; an empty filename means
//! no file context. Construction and source-text helpers perform no filesystem,
//! process, or terminal I/O. They do not decide whether a compiler phase may
//! continue: callers apply severity policy and pass diagnostics to the renderer.

mod deprecation;
mod diagnostic;
mod edition;
mod fix;
mod registry;
mod render_plain;
mod span;
mod spec;

/// Diagnostic warning groups, deprecation schedules, and edition-lifecycle helpers.
pub use deprecation::{
    DeprecationCategory, DeprecationLifecycle, DeprecationOutcome, DeprecationSpec,
    DiagnosticGroups, MIGRATION_DEPRECATED_SPELLINGS, MIGRATION_DIAGNOSTIC_FIXES,
    MIGRATION_INT_TO_SIGNED, MIGRATION_NORMA_TO_FABER, MIGRATION_NORMALIZE_KERNEL_HEADS,
    MIGRATION_RADIX_TO_FABER, MIGRATION_RETIRED_GLYPHS, MigrationId, deprecation_lifecycle,
    deprecation_outcome,
};
/// Diagnostic records, phase taxonomies, argument lookup, and source-context helpers.
pub use diagnostic::{
    Diagnostic, DiagnosticArg, DiagnosticPhase, LexErrorKind, ParseErrorKind, PhaseErrorKind,
    SemanticErrorKind, Severity, WarningKind, diagnostic_identity, get_line_at_offset,
    nearest_char_boundary, offset_to_line, parse_arg_value,
};
/// Named, chronologically ordered Faber language editions.
pub use edition::{Edition, EditionParseError};
/// Structured source edits, applicability tiers, and pure edit validation/splicing helpers.
pub use fix::{
    DiagnosticFix, FixApplicability, FixValidationError, TextEdit, apply_edits, validate_edits,
};
/// Central flat `[EWI]nnnn` compiler diagnostic code registry and lookup helpers.
pub use registry::{
    DEPRECATION_SPECS, DIAGNOSTIC_CODES, DiagnosticEntry, DiagnosticId, RETIRED_DIAGNOSTIC_CODES,
    diagnostics_in_group, is_flat_diagnostic_code, is_retired_code, lookup_by_code,
};
/// Packless plain-text diagnostic renderer shared with protocol and leaf crates.
pub use render_plain::{render_plain, render_plain_with_interactive, retains_packless_prose};
/// Source-buffer byte ranges; see `Span` for caller-maintained bounds and identity.
pub use span::Span;
/// Shared catalog metadata; phase-specific code mappings live in `radix-semantic`.
pub use spec::{
    DiagnosticSpec, deprecated_api_use_spec, generic_air_specialization_spec,
    host_interpreter_spec, lane_interpreter_spec, locale_spelling_deprecated_spec,
    locale_suggestion_spec, locale_unknown_spec, mixed_script_identifier_spec,
    package_diagnostic_spec, radix_annotation_deprecated_spec, serialized_by_backend_spec,
};

/// Whether a lane refusal is Swift's not-yet AIR backend capability gap.
///
/// This preserves the shared E1667 identity while allowing corpus consumers to
/// distinguish this target/lane pair from other HIR-direct refusals.
#[must_use]
pub fn swift_air_lane_not_yet(diagnostic: &Diagnostic) -> bool {
    diagnostic.diagnostic_id == Some(DiagnosticId::LaneRequiresMirBackedTarget)
        && parse_arg_value(&diagnostic.args, "lane").as_deref() == Some("air")
        && parse_arg_value(&diagnostic.args, "target").as_deref() == Some("swift")
}

#[cfg(test)]
#[path = "deprecation_test.rs"]
mod deprecation_tests;

#[cfg(test)]
#[path = "diagnostic_test.rs"]
mod diagnostic_tests;

#[cfg(test)]
#[path = "edition_test.rs"]
mod edition_tests;

#[cfg(test)]
#[path = "fix_test.rs"]
mod fix_tests;

#[cfg(test)]
#[path = "registry_test.rs"]
mod registry_tests;

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
