//! Standardized edition-aware deprecation and tombstone handling for `radix-parser`.
//!
//! Parser-level syntax deprecations evaluate `(self.options.edition, spec)` uniformly:
//! - `edition < retired` (or no `retired` edition): [`SyntaxLifecycleOutcome::SoftDeprecated`] —
//!   accept the syntax, lower to canonical AST/HIR (preserving authored discriminants in
//!   `HirPresentation`), and record a non-fatal advisory carrying its `MachineApplicable` fix-it.
//! - `retired <= edition < purged` (or no `purged` edition): [`SyntaxLifecycleOutcome::RetiredTombstone`] —
//!   emit an `Error` tombstone with `id` and its fix-it while recovering cleanly.
//! - `edition >= purged`: [`SyntaxLifecycleOutcome::Purged`] — tombstone has passed its purge
//!   horizon and must be removed from the parser.

use radix_diagnostics::{DeprecationSpec, DiagnosticFix, DiagnosticId, Edition, FixApplicability};
use radix_lexer::{CanonicalGlyphToken, Span, lookup_retired_glyph_spec};

use crate::{ParseError, ParseErrorKind, Parser};

/// Edition-gated lifecycle outcome for a parser-level syntax deprecation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntaxLifecycleOutcome {
    /// Before `retired`: parse succeeds, lowers to canonical HIR, and records a soft advisory.
    SoftDeprecated,
    /// Between `retired` (inclusive) and `purged` (exclusive): record an `Error` tombstone and recover.
    RetiredTombstone,
    /// At or after `purged`: the tombstone has expired and is enforced for deletion.
    Purged,
}

/// Evaluate a diagnostic's [`DeprecationSpec`] against the active parser [`Edition`].
#[must_use]
pub fn evaluate_deprecation_spec(
    edition: Edition,
    spec: &DeprecationSpec,
) -> SyntaxLifecycleOutcome {
    if spec.purged.is_some_and(|purged| edition >= purged) {
        return SyntaxLifecycleOutcome::Purged;
    }
    if spec.retired.is_some_and(|retired| edition >= retired) {
        return SyntaxLifecycleOutcome::RetiredTombstone;
    }
    SyntaxLifecycleOutcome::SoftDeprecated
}

impl Parser {
    /// Record an edition-gated syntax deprecation or tombstone against `self.options.edition`.
    ///
    /// Uses `spec_override` when explicitly supplied, otherwise reads `id.entry().deprecation`.
    /// Diagnostics without a `DeprecationSpec` default to [`SyntaxLifecycleOutcome::RetiredTombstone`].
    /// Speculative re-parses are deduplicated by `(span, id)` on both `syntax_deprecations` and
    /// `errors`.
    pub(crate) fn evaluate_syntax_deprecation(
        &mut self,
        id: DiagnosticId,
        kind: ParseErrorKind,
        span: Span,
        args: &[(&'static str, &str)],
        fix: Option<DiagnosticFix>,
        spec_override: Option<&DeprecationSpec>,
    ) -> SyntaxLifecycleOutcome {
        let spec = spec_override.copied().or_else(|| {
            #[cfg(test)]
            if let Some(override_spec) = self.test_deprecation_override
                && override_spec.diagnostic == id
            {
                return Some(override_spec);
            }
            id.entry().deprecation
        });
        let outcome = match spec {
            Some(spec) => evaluate_deprecation_spec(self.options.edition, &spec),
            None => SyntaxLifecycleOutcome::RetiredTombstone,
        };

        let make_error = || {
            let mut err = ParseError::from_id(id, kind, span);
            for &(name, value) in args {
                err = err.with_arg(name, value);
            }
            if let Some(fix) = fix {
                err = err.with_fix(fix);
            }
            err
        };

        match outcome {
            SyntaxLifecycleOutcome::SoftDeprecated => {
                if !self
                    .syntax_deprecations
                    .iter()
                    .any(|existing| existing.span == span && existing.diagnostic_id == Some(id))
                {
                    self.syntax_deprecations.push(make_error());
                }
            }
            SyntaxLifecycleOutcome::RetiredTombstone => {
                if !self
                    .errors
                    .iter()
                    .any(|existing| existing.span == span && existing.diagnostic_id == Some(id))
                {
                    self.errors.push(make_error());
                }
            }
            SyntaxLifecycleOutcome::Purged => {
                // Tombstone has passed its purge horizon: refuse to recognize or recover it so
                // the parser falls through to ordinary syntax rejection.
            }
        }

        outcome
    }

    /// Record the structured `Error` tombstone and `MachineApplicable` fix-it for a generic
    /// [`radix_lexer::TokenKind::RetiredGlyph`] token while allowing clean canonical recovery.
    ///
    /// Returns `true` when the tombstone is active (soft-deprecated or retired) and the caller
    /// should recover in the canonical operator slot, or `false` when [`SyntaxLifecycleOutcome::Purged`]
    /// refuses the tombstone and the caller must leave the token unconsumed for ordinary syntax
    /// rejection.
    pub(crate) fn record_retired_glyph(
        &mut self,
        canonical: CanonicalGlyphToken,
        id: DiagnosticId,
    ) -> bool {
        let span = self.current_span();
        let outcome = if let Some(spec) = lookup_retired_glyph_spec(canonical, id) {
            let glyph_text = spec.glyph.to_string();
            let fix = DiagnosticFix::single(
                FixApplicability::MachineApplicable,
                span,
                spec.replacement.to_owned(),
            );
            let spec_override = spec.purged.map(|purged| DeprecationSpec {
                diagnostic: id,
                category: radix_diagnostics::DeprecationCategory::Glyph,
                since: id.entry().deprecation.map_or("1.0", |entry| entry.since),
                retired: spec.retired,
                purged: Some(purged),
                migration: id.entry().deprecation.and_then(|entry| entry.migration),
            });
            self.evaluate_syntax_deprecation(
                id,
                ParseErrorKind::ExpressionInvalid,
                span,
                &[("glyph", &glyph_text), ("replacement", spec.replacement)],
                Some(fix),
                spec_override.as_ref(),
            )
        } else {
            self.evaluate_syntax_deprecation(
                id,
                ParseErrorKind::ExpressionInvalid,
                span,
                &[],
                None,
                None,
            )
        };
        !matches!(outcome, SyntaxLifecycleOutcome::Purged)
    }
}

#[cfg(test)]
#[path = "deprecation_test.rs"]
mod tests;
