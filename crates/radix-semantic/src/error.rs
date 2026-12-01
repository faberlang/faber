//! Structured diagnostics shared by semantic passes.
//!
//! Passes construct a kind, named string arguments, and a byte span in the analyzed source.
//! This module stores those facts without choosing localized prose or reporting anything.
//! Category definitions live in `radix-diagnostics`; re-exporting that shared vocabulary keeps
//! the diagnostic transport independent of semantic analysis. `catalog_semantic` maps kinds to
//! catalog identities, and the module driver's `diagnostics::convert_from_semantic_error` attaches
//! source context before rendering. This carrier has no filename, catalog code, or phase field;
//! those must be supplied or derived at that boundary. Construction performs no I/O.
//!
//! Only `SemanticErrorKind::Warning` is nonfatal according to `SemanticError::is_error`.
//! `SemanticResult::success` uses that distinction; permissive-check downgrades and warning
//! promotion are caller policies, not mutations performed by this carrier. `Display` prints the
//! debug form of the kind only, not a complete user-facing diagnostic.

use radix_diagnostics::{DiagnosticArg, DiagnosticFix, DiagnosticId};
use radix_lexer::Span;

/// One semantic error or warning before localization and driver-level policy.
///
/// The kind selects the diagnostic category; named arguments carry facts for catalog templates.
/// This carrier has no corrective-help field and does not validate argument completeness or
/// uniqueness. Public fields permit passes to amend these facts; construction is not proof that
/// they match a catalog template. Call [`Self::is_error`] rather than assuming the type's name
/// implies fatality. The standard `Error` implementation exposes no chained cause.
#[derive(Debug, Clone)]
pub struct SemanticError {
    /// Category, including the warning subtype when the diagnostic is nonfatal by default.
    pub kind: SemanticErrorKind,
    /// Ordered template facts; empty means no arguments have been attached, not no error.
    pub args: Vec<DiagnosticArg>,
    /// Half-open UTF-8 byte range in the source body that produced the diagnostic, not a file ID.
    ///
    /// The default is the empty range `0..0`, not an absent-location sentinel; conversion still
    /// interprets it against the supplied source. Bounds and character boundaries are not checked.
    pub span: Span,
    /// Central-registry diagnostic identity attached by the semantic producer.
    pub diagnostic_id: Option<DiagnosticId>,
    /// Optional structured source edits attached to this semantic diagnostic.
    pub fixes: Vec<DiagnosticFix>,
    /// Whether this diagnostic is an unsuppressible hard error even when its category is a warning
    /// kind (for example, a deprecation whose `retired` edition has been reached).
    pub hard_error: bool,
}

impl SemanticError {
    /// Construct a diagnostic with the supplied category and source span, initially without args.
    ///
    /// No catalog lookup or validation occurs; the producing pass must attach the facts required
    /// by the selected diagnostic template before handing it to driver-level rendering. The
    /// span is stored verbatim, including empty or out-of-bounds ranges; pass construction must
    /// preserve its relationship to the source body used during diagnostic conversion.
    #[must_use]
    pub fn structured(kind: SemanticErrorKind, span: Span) -> Self {
        Self {
            kind,
            args: Vec::new(),
            span,
            diagnostic_id: None,
            fixes: Vec::new(),
            hard_error: false,
        }
    }

    /// Construct a semantic diagnostic identified by a central-registry [`DiagnosticId`].
    ///
    /// During the Phase 4–5 migration window, attaches the bridged legacy `"issue"`
    /// argument when present so existing consumers and unit tests observe unchanged
    /// facts while carrying the typed `diagnostic_id`.
    #[must_use]
    pub fn from_id(id: DiagnosticId, kind: SemanticErrorKind, span: Span) -> Self {
        debug_assert_eq!(
            crate::semantic_spec(kind).code,
            id.legacy_identity().code,
            "DiagnosticId::{id:?} legacy code does not match SemanticErrorKind::{kind:?}",
        );
        let mut args = Vec::new();
        if let Some(issue) = id.legacy_identity().issue {
            args.push(DiagnosticArg::new("issue", issue));
        }
        Self {
            kind,
            args,
            span,
            diagnostic_id: Some(id),
            fixes: Vec::new(),
            hard_error: false,
        }
    }

    /// Append a named template argument and return the updated diagnostic.
    ///
    /// The value is converted to an owned string. Existing arguments with the same name are not
    /// replaced or deduplicated; producers should avoid ambiguous duplicate facts. No formatting
    /// or escaping is applied, so arguments should carry raw semantic facts rather than localized
    /// sentences. An empty value remains a present argument.
    #[must_use]
    pub fn with_arg(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.args.push(DiagnosticArg::new(name, value));
        self
    }

    /// Attach a structured [`DiagnosticFix`] to this diagnostic and return it.
    #[must_use]
    pub fn with_fix(mut self, fix: DiagnosticFix) -> Self {
        self.fixes.push(fix);
        self
    }

    /// Mark whether this diagnostic must be treated as an unsuppressible hard error.
    #[must_use]
    pub fn with_hard_error(mut self, hard_error: bool) -> Self {
        self.hard_error = hard_error;
        self
    }

    /// Return `false` only for a non-retired warning kind, before any caller-specific severity policy.
    ///
    /// This does not apply permissive-check downgrades or warnings-as-errors settings, inspect
    /// argument values, or determine whether the surrounding analysis has enough state to succeed.
    #[must_use]
    pub fn is_error(&self) -> bool {
        self.hard_error || !matches!(self.kind, SemanticErrorKind::Warning(_))
    }

    /// Borrow the first argument named `issue`, or `None` when no such argument was attached.
    ///
    /// An attached empty value is returned as `Some("")`; later duplicates are ignored. No
    /// category-derived issue is synthesized when the argument is missing.
    #[must_use]
    pub fn issue(&self) -> Option<&str> {
        self.args
            .iter()
            .find(|arg| arg.name == "issue")
            .map(|arg| arg.value.as_str())
    }
}

/// Semantic categories and warning subtypes owned by `radix-diagnostics`.
///
/// Re-exporting the shared taxonomy lets semantic passes and driver diagnostics carry the same
/// typed category without making the diagnostic transport depend on semantic analysis.
pub use radix_diagnostics::{SemanticErrorKind, WarningKind};

impl std::fmt::Display for SemanticError {
    /// Print only the debug category; named facts and localization belong to diagnostic conversion.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.kind)
    }
}

impl std::error::Error for SemanticError {}
