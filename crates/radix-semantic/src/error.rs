//! Structured diagnostics shared by semantic passes.
//!
//! Passes construct a kind, named string arguments, and a byte span in the analyzed source.
//! This module stores those facts without choosing localized prose or reporting anything.
//! Category definitions live in `radix-diagnostics` and are re-exported here to avoid a dependency
//! cycle; the module driver's diagnostic conversion and rendering own presentation and policy.
//!
//! Only `SemanticErrorKind::Warning` is nonfatal according to `SemanticError::is_error`.
//! `SemanticResult::success` uses that distinction; permissive-check downgrades and warning
//! promotion are caller policies, not mutations performed by this carrier. `Display` prints the
//! debug form of the kind only, not a complete user-facing diagnostic.

use radix_diagnostics::DiagnosticArg;
use radix_lexer::Span;

/// One semantic error or warning before localization and driver-level policy.
///
/// The kind selects the diagnostic category; named arguments carry facts for catalog templates.
/// This carrier has no corrective-help field and does not validate argument completeness or
/// uniqueness. Call [`Self::is_error`] rather than assuming the type's name implies fatality.
#[derive(Debug, Clone)]
pub struct SemanticError {
    /// Category, including the warning subtype when the diagnostic is nonfatal by default.
    pub kind: SemanticErrorKind,
    /// Ordered template facts; empty means no arguments have been attached, not no error.
    pub args: Vec<DiagnosticArg>,
    /// Byte span in the originating source; a default span carries no precise source location.
    pub span: Span,
}

impl SemanticError {
    /// Construct a diagnostic with the supplied category and source span, initially without args.
    ///
    /// No catalog lookup or validation occurs; the producing pass must attach the facts required
    /// by the selected diagnostic template before handing it to driver-level rendering.
    #[must_use]
    pub fn structured(kind: SemanticErrorKind, span: Span) -> Self {
        Self {
            kind,
            args: Vec::new(),
            span,
        }
    }

    /// Append a named template argument and return the updated diagnostic.
    ///
    /// The value is converted to an owned string. Existing arguments with the same name are not
    /// replaced or deduplicated; producers should avoid ambiguous duplicate facts.
    #[must_use]
    pub fn with_arg(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.args.push(DiagnosticArg::new(name, value));
        self
    }

    /// Return `false` only for a warning kind, before any caller-specific severity policy.
    ///
    /// This does not apply permissive-check downgrades or warnings-as-errors settings.
    #[must_use]
    pub fn is_error(&self) -> bool {
        !matches!(self.kind, SemanticErrorKind::Warning(_))
    }

    /// Borrow the first argument named `issue`, or `None` when no such argument was attached.
    ///
    /// An attached empty value is returned as `Some("")`; later duplicates are ignored.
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
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.kind)
    }
}

impl std::error::Error for SemanticError {}
