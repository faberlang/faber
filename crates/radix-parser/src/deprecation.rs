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

use std::collections::HashMap;

use radix_diagnostics::{DeprecationSpec, DiagnosticFix, DiagnosticId, Edition, FixApplicability};
use radix_lexer::{CanonicalGlyphToken, Span, lookup_retired_glyph_spec};

use crate::{Checkpoint, ParseError, ParseErrorKind, Parser};

fn has_diagnostic(
    entries: &[ParseError],
    index: &mut HashMap<(u32, u32, DiagnosticId), usize>,
    indexed_len: &mut usize,
    span: Span,
    id: DiagnosticId,
) -> bool {
    for (entry_index, error) in entries.iter().enumerate().skip(*indexed_len) {
        if let Some(id) = error.diagnostic_id {
            index
                .entry((error.span.start, error.span.end, id))
                .or_insert(entry_index);
        }
    }
    *indexed_len = entries.len();
    index.contains_key(&(span.start, span.end, id))
}

fn truncate_diagnostics(
    entries: &mut Vec<ParseError>,
    index: &mut HashMap<(u32, u32, DiagnosticId), usize>,
    indexed_len: &mut usize,
    len: usize,
) {
    for (entry_index, error) in entries.iter().enumerate().take(*indexed_len).skip(len) {
        if let Some(id) = error.diagnostic_id {
            let key = (error.span.start, error.span.end, id);
            if index.get(&key) == Some(&entry_index) {
                index.remove(&key);
            }
        }
    }
    *indexed_len = (*indexed_len).min(len);
    entries.truncate(len);
}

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
    /// Save raw position, the next syntax ID, and diagnostic length for local rollback.
    ///
    /// This is not a full state snapshot: interning, resource charges, and context flags are
    /// not saved. A speculative caller must manage any context changes it introduces.
    pub(crate) fn checkpoint(&self) -> Checkpoint {
        (
            self.pos,
            self.next_node_id,
            self.errors.len(),
            self.deprecated_spellings.len(),
            self.deprecated_radix_annotations.len(),
            self.syntax_deprecations.len(),
            self.shaped_operator_spans.len(),
        )
    }

    /// Restore the saved cursor, syntax-ID frontier, and diagnostic buffer length.
    ///
    /// Diagnostics and shaped glyph spans from an abandoned alternative must not leak.
    /// Conditional records at or beyond the saved ID are dropped, and the trivia cursor is
    /// resynchronized. Interned strings, budget charges/exhaustion, and other context flags
    /// deliberately remain outside this rollback.
    pub(crate) fn restore(&mut self, checkpoint: Checkpoint) {
        self.pos = checkpoint.0;
        self.next_node_id = checkpoint.1;
        self.truncate_errors(checkpoint.2);
        for spelling in self.deprecated_spellings.drain(checkpoint.3..) {
            self.deprecated_spelling_index.remove(&(
                spelling.span.start,
                spelling.span.end,
                spelling.kind.as_str(),
            ));
        }
        self.deprecated_radix_annotations.truncate(checkpoint.4);
        self.truncate_syntax_deprecations(checkpoint.5);
        self.shaped_operator_spans.truncate(checkpoint.6);
        self.conditionals.retain(|&(id, _)| id < checkpoint.1);
        // pos may have moved backward; re-sync the non-trivia cursor.
        self.sync_non_trivia_cursor();
    }

    pub(crate) fn take_deprecated_spellings(&mut self) -> Vec<radix_lexer::DeprecatedSpellingUse> {
        self.deprecated_spelling_index.clear();
        std::mem::take(&mut self.deprecated_spellings)
    }

    pub(crate) fn take_syntax_deprecations(&mut self) -> Vec<ParseError> {
        self.syntax_deprecation_index.clear();
        self.syntax_deprecation_indexed_len = 0;
        std::mem::take(&mut self.syntax_deprecations)
    }

    /// Index newly appended errors, including diagnostics recorded by other parser paths.
    pub(crate) fn has_error(&mut self, span: Span, id: DiagnosticId) -> bool {
        has_diagnostic(
            &self.errors,
            &mut self.error_index,
            &mut self.error_indexed_len,
            span,
            id,
        )
    }

    pub(crate) fn truncate_errors(&mut self, len: usize) {
        truncate_diagnostics(
            &mut self.errors,
            &mut self.error_index,
            &mut self.error_indexed_len,
            len,
        );
    }

    /// Index newly appended syntax deprecations, including direct pushes from other parser paths.
    pub(crate) fn has_syntax_deprecation(&mut self, span: Span, id: DiagnosticId) -> bool {
        has_diagnostic(
            &self.syntax_deprecations,
            &mut self.syntax_deprecation_index,
            &mut self.syntax_deprecation_indexed_len,
            span,
            id,
        )
    }

    pub(crate) fn truncate_syntax_deprecations(&mut self, len: usize) {
        truncate_diagnostics(
            &mut self.syntax_deprecations,
            &mut self.syntax_deprecation_index,
            &mut self.syntax_deprecation_indexed_len,
            len,
        );
    }

    pub(crate) fn record_words_pages_retired(
        &mut self,
        span: Span,
        form: String,
        replacement: String,
    ) {
        if !self.has_error(span, DiagnosticId::WordsPagesAngleSyntaxRetired) {
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::WordsPagesAngleSyntaxRetired,
                    ParseErrorKind::TypeInvalid,
                    span,
                )
                .with_arg("form", form)
                .with_arg("replacement", replacement),
            );
        }
    }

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
                if !self.has_syntax_deprecation(span, id) {
                    self.syntax_deprecations.push(make_error());
                }
            }
            SyntaxLifecycleOutcome::RetiredTombstone => {
                if !self.has_error(span, id) {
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
