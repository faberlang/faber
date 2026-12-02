//! Structured failures at the lexer-to-syntax boundary.
//!
//! This module owns error records and builders, not grammar recovery or diagnostic prose.
//! `crate::parse_with_options` collects these records in `crate::ParseResult`: lexer failures
//! retain their original typed identity and prevent syntax-tree construction, while grammar
//! failures can accompany a recovered tree. Recovery itself lives in `crate::Parser`.
//!
//! Producers supply a broad category, owned named facts, and a source-buffer byte span.
//! Builders preserve those inputs without checking ranges or catalog keys; producers must
//! keep the facts and source coordinates coherent. Inspecting an error needs no interner or
//! syntax arena, but source-aware reporting requires the matching file identity and buffer.
//!
//! `radix-diagnostics` owns the shared taxonomy. The syntax catalog in `radix-semantic` and
//! locale renderers own message text; `radix_module::diagnostics::from_parse_error`
//! attaches catalog codes, typed phase identity, and source context for reporting. Operations
//! here only construct or format data: they do not print diagnostics, read files, launch
//! processes, or decide whether parsing continues.

use radix_diagnostics::{DiagnosticArg, DiagnosticFix, DiagnosticId, PhaseErrorKind};
use radix_lexer::Span;

// =============================================================================
// ERROR TYPES
// =============================================================================

/// Owned syntax-failure record, also used to transport lexer failures.
///
/// The category and named facts describe a failure without embedding a localized message.
/// This record contains neither source text nor recovery state: an error can accompany a
/// partial syntax tree. Use [`crate::ParseResult::success`] to check the whole parse outcome.
/// Public fields and builders do not enforce agreement between category, facts, and span.
#[derive(Debug, Clone)]
pub struct ParseError {
    /// Broad category used for parser catalog selection and machine-readable matching.
    ///
    /// This does not identify the specific grammar issue or say whether recovery succeeded.
    /// A retained lexer identity in [`ParseError::error_kind`] takes precedence during conversion.
    pub kind: ParseErrorKind,

    /// Ordered, owned facts for catalog templates, such as an `issue` key and source spellings.
    ///
    /// An empty vector means no facts were supplied, not that the error has no message.
    /// Keys and values are not validated here; supply the facts required by the selected issue.
    pub args: Vec<DiagnosticArg>,

    /// Half-open byte range in the source buffer that produced the tokens.
    ///
    /// May identify the current token, an earlier token, or a whole construct. An empty range
    /// can mark missing syntax or EOF; `0..0` is not an absence sentinel. The producer must
    /// supply ordered, in-bounds offsets and pair them with the same buffer when reporting.
    pub span: Span,

    /// Optional upstream identity, retained when a lexer failure crosses the parser API.
    ///
    /// `None` means no upstream identity was retained; conversion uses `kind` instead. The
    /// lexer bridge sets `Some(PhaseErrorKind::Lex(...))` together with `kind = LexError` and
    /// preserves the lexer's span and arguments. `from_parse_error` in
    /// `radix_module::diagnostics` honors that lexer identity before the parser category,
    /// preserving the lexer catalog code and phase. Other `Some` variants are representable
    /// but are not used as overrides by that converter.
    pub error_kind: Option<PhaseErrorKind>,

    /// Central-registry diagnostic identity attached by the parser or bridged lexer producer.
    pub diagnostic_id: Option<DiagnosticId>,

    /// Structured source-edit fixes attached to this diagnostic, if any.
    pub fixes: Vec<DiagnosticFix>,
}

impl ParseError {
    /// Construct an error with the supplied category and span, but no facts or upstream identity.
    ///
    /// Both inputs are stored unchanged; the caller must supply a well-formed source-relative
    /// range and attach any arguments required by the catalog issue. Even `kind = LexError`
    /// leaves `error_kind` as `None`: a lexer bridge must populate that field separately.
    /// Construction performs no catalog lookup, validation, or diagnostic reporting.
    #[must_use]
    pub fn structured(kind: ParseErrorKind, span: Span) -> Self {
        Self {
            kind,
            args: Vec::new(),
            span,
            error_kind: None,
            diagnostic_id: None,
            fixes: Vec::new(),
        }
    }

    /// Construct a parser error identified by a central-registry [`DiagnosticId`].
    ///
    /// During the Phase 4–5 migration window, attaches the bridged legacy `"issue"`
    /// argument when present so existing consumers and unit tests observe unchanged
    /// facts while carrying the typed `diagnostic_id`.
    #[must_use]
    pub fn from_id(id: DiagnosticId, kind: ParseErrorKind, span: Span) -> Self {
        let mut args = Vec::new();
        if let Some(issue) = id.legacy_identity().issue {
            args.push(DiagnosticArg::new("issue", issue));
        }
        Self {
            kind,
            args,
            span,
            error_kind: None,
            diagnostic_id: Some(id),
            fixes: Vec::new(),
        }
    }

    /// Append a named template fact and return the updated error for builder chaining.
    ///
    /// `name` is a static catalog key; `value` becomes owned text without escaping or schema
    /// validation. Existing arguments keep their order. Empty keys, empty values, and duplicate
    /// names are accepted rather than replaced; supply each key once because catalog lookup
    /// uses the first match. The category, span, and upstream identity remain unchanged.
    #[must_use]
    pub fn with_arg(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.args.push(DiagnosticArg::new(name, value));
        self
    }

    /// Attach a structured [`DiagnosticFix`] to this diagnostic for automated migration or hints.
    #[must_use]
    pub fn with_fix(mut self, fix: DiagnosticFix) -> Self {
        self.fixes.push(fix);
        self
    }
}

/// Shared syntax-failure taxonomy, re-exported for parser callers.
///
/// This is [`radix_diagnostics::ParseErrorKind`], not a parser-local copy: diagnostic records
/// can carry the same typed category without depending on the parser and creating a crate
/// cycle. Named arguments distinguish issues within a category; catalog codes and message
/// rendering live outside this enum.
pub use radix_diagnostics::ParseErrorKind;

// =============================================================================
// STANDARD TRAIT IMPLEMENTATIONS
// =============================================================================

/// Format only the category's debug name, not a source-aware or localized diagnostic.
///
/// Arguments, span, and upstream identity are omitted. Formatter failures propagate to the caller.
impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Keep this fallback independent of the source context and locale catalogs used for prose.
        write!(f, "{:?}", self.kind)
    }
}

/// Expose a leaf error with the default `source()` of `None`.
///
/// A lexer bridge retains typed identity and facts, not the original lexer error object.
impl std::error::Error for ParseError {}
