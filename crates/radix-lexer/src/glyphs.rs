//! Unified deprecated and retired operator glyph table for `radix-lexer`.
//!
//! Replaces per-glyph `TokenKind::*Retired` proliferation with one data table
//! ([`DEPRECATED_GLYPHS`]) and one edition-aware decision routine
//! ([`classify_deprecated_glyph`]):
//!
//! - When `edition < retired` (or `retired.is_none()`): emit the canonical
//!   [`TokenKind`] (zero parser duplication) plus a [`LexAdvisory::DeprecatedGlyph`]
//!   carrying a `MachineApplicable` `TextEdit`.
//! - When `edition >= retired`: emit [`TokenKind::RetiredGlyph`] so the parser
//!   recovers cleanly in the canonical grammar slot and reports `id` at `Error`
//!   severity with its fix-it.

use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition, FixApplicability, Span};
use serde::{Deserialize, Serialize};

use crate::TokenKind;

/// Canonical operator token slot for a [`DEPRECATED_GLYPHS`] entry.
///
/// Kept as a flat `Copy` enum rather than nesting [`TokenKind`] so [`TokenKind`]
/// stays flat, compact, and wire-serializable without indirection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CanonicalGlyphToken {
    /// Canonical inner-product glyph `⋅` (`TokenKind::MiddleDot`).
    MiddleDot,
    /// Canonical infix maximum glyph `⊔` (`TokenKind::Maximum`).
    Maximum,
    /// Canonical infix minimum glyph `⊓` (`TokenKind::Minimum`).
    Minimum,
    /// Canonical postfix transpose glyph `⊺` (`TokenKind::Transpose`).
    Transpose,
    /// Canonical exact-inequality glyph `≢` (`TokenKind::BangEq`).
    BangEq,
    /// Canonical less-than-or-equal glyph `≼` (`TokenKind::LtEq`).
    LtEq,
    /// Canonical greater-than-or-equal glyph `≽` (`TokenKind::GtEq`).
    GtEq,
}

impl CanonicalGlyphToken {
    /// Convert this canonical slot to the live [`TokenKind`] emitted before retirement.
    #[must_use]
    pub const fn to_token_kind(self) -> TokenKind {
        match self {
            Self::MiddleDot => TokenKind::MiddleDot,
            Self::Maximum => TokenKind::Maximum,
            Self::Minimum => TokenKind::Minimum,
            Self::Transpose => TokenKind::Transpose,
            Self::BangEq => TokenKind::BangEq,
            Self::LtEq => TokenKind::LtEq,
            Self::GtEq => TokenKind::GtEq,
        }
    }
}

/// Static table entry describing one deprecated or retired single-character glyph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeprecatedGlyphSpec {
    /// Source character written in older code.
    pub glyph: char,
    /// Canonical operator slot used for parsing and recovery.
    pub canonical: CanonicalGlyphToken,
    /// Canonical replacement glyph text for diagnostics and `MachineApplicable` fixes.
    pub replacement: &'static str,
    /// Registered diagnostic identity emitted for this glyph.
    pub id: DiagnosticId,
    /// Edition at which this glyph becomes a hard error (`TokenKind::RetiredGlyph`),
    /// or `None` if it remains a soft advisory across all editions.
    pub retired: Option<Edition>,
    /// Edition at which this glyph's tombstone expires and must be deleted from the lexer.
    pub purged: Option<Edition>,
}

/// Non-fatal lexical advisory recorded during tokenization without failing [`crate::LexResult::success`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LexAdvisory {
    /// A deprecated operator glyph encountered before its retirement edition.
    DeprecatedGlyph {
        /// Registered diagnostic identity.
        id: DiagnosticId,
        /// Deprecated character written in source.
        glyph: char,
        /// Canonical replacement spelling for diagnostic args and `TextEdit`.
        replacement: &'static str,
        /// Exact source byte span of the deprecated glyph.
        span: Span,
    },
}

impl LexAdvisory {
    /// Construct the `MachineApplicable` [`DiagnosticFix`] replacing this glyph with its canonical form.
    #[must_use]
    pub fn fix(&self) -> DiagnosticFix {
        match self {
            Self::DeprecatedGlyph {
                replacement, span, ..
            } => DiagnosticFix::single(
                FixApplicability::MachineApplicable,
                *span,
                (*replacement).to_owned(),
            ),
        }
    }
}

/// Outcome of classifying a [`DeprecatedGlyphSpec`] under an active [`Edition`].
#[derive(Debug, Clone, PartialEq)]
pub enum GlyphLexAction {
    /// Before retirement (`edition < retired`): emit the canonical token and a soft advisory.
    Canonical {
        /// Canonical live token kind.
        kind: TokenKind,
        /// Soft advisory carrying the `MachineApplicable` fix-it.
        advisory: LexAdvisory,
    },
    /// At or after retirement (`edition >= retired`) and before purge: emit a generic recovery tombstone token.
    Retired {
        /// Generic [`TokenKind::RetiredGlyph`] token for parser recovery and error reporting.
        kind: TokenKind,
    },
    /// At or after the purge horizon (`edition >= purged`): stop recognizing the tombstone so the
    /// scanner falls through to an ordinary unexpected-character lex error.
    Purged,
}

/// Unified table of deprecated/retired operator glyphs recognized by the lexer.
pub const DEPRECATED_GLYPHS: &[DeprecatedGlyphSpec] = &[
    DeprecatedGlyphSpec {
        glyph: '·',
        canonical: CanonicalGlyphToken::MiddleDot,
        replacement: "⋅",
        id: DiagnosticId::DotGlyphRetired,
        retired: Some(Edition::Balbus),
        purged: None,
    },
    DeprecatedGlyphSpec {
        glyph: '⤒',
        canonical: CanonicalGlyphToken::Maximum,
        replacement: "⊔",
        id: DiagnosticId::ExtremaGlyphRetired,
        retired: Some(Edition::Balbus),
        purged: None,
    },
    DeprecatedGlyphSpec {
        glyph: '⤓',
        canonical: CanonicalGlyphToken::Minimum,
        replacement: "⊓",
        id: DiagnosticId::ExtremaGlyphRetired,
        retired: Some(Edition::Balbus),
        purged: None,
    },
    DeprecatedGlyphSpec {
        glyph: 'ᵀ',
        canonical: CanonicalGlyphToken::Transpose,
        replacement: "⊺",
        id: DiagnosticId::TransposeGlyphRetired,
        retired: Some(Edition::Balbus),
        purged: None,
    },
    DeprecatedGlyphSpec {
        glyph: '≠',
        canonical: CanonicalGlyphToken::BangEq,
        replacement: "≢",
        id: DiagnosticId::NeqGlyphRetired,
        retired: Some(Edition::Balbus),
        purged: None,
    },
    DeprecatedGlyphSpec {
        glyph: '≤',
        canonical: CanonicalGlyphToken::LtEq,
        replacement: "≼",
        id: DiagnosticId::OrderingGlyphRetired,
        retired: Some(Edition::Balbus),
        purged: None,
    },
    DeprecatedGlyphSpec {
        glyph: '≥',
        canonical: CanonicalGlyphToken::GtEq,
        replacement: "≽",
        id: DiagnosticId::OrderingGlyphRetired,
        retired: Some(Edition::Balbus),
        purged: None,
    },
];

/// Look up a single character in [`DEPRECATED_GLYPHS`].
#[must_use]
pub fn lookup_deprecated_glyph(ch: char) -> Option<&'static DeprecatedGlyphSpec> {
    DEPRECATED_GLYPHS.iter().find(|spec| spec.glyph == ch)
}

/// Recover the [`DeprecatedGlyphSpec`] for a [`TokenKind::RetiredGlyph`] payload.
#[must_use]
pub fn lookup_retired_glyph_spec(
    canonical: CanonicalGlyphToken,
    id: DiagnosticId,
) -> Option<&'static DeprecatedGlyphSpec> {
    DEPRECATED_GLYPHS
        .iter()
        .find(|spec| spec.canonical == canonical && spec.id == id)
}

/// Decide whether a deprecated glyph emits its canonical token + advisory or a retired tombstone.
#[must_use]
pub fn classify_deprecated_glyph(
    spec: &DeprecatedGlyphSpec,
    edition: Edition,
    span: Span,
) -> GlyphLexAction {
    if spec.purged.is_some_and(|purged| edition >= purged) {
        return GlyphLexAction::Purged;
    }
    if spec.retired.is_some_and(|retired| edition >= retired) {
        GlyphLexAction::Retired {
            kind: TokenKind::RetiredGlyph {
                canonical: spec.canonical,
                id: spec.id,
            },
        }
    } else {
        GlyphLexAction::Canonical {
            kind: spec.canonical.to_token_kind(),
            advisory: LexAdvisory::DeprecatedGlyph {
                id: spec.id,
                glyph: spec.glyph,
                replacement: spec.replacement,
                span,
            },
        }
    }
}

/// Active single-codepoint non-ASCII operator and constant glyphs recognized by the scanner.
///
/// Mirrors the non-ASCII arms of `Lexer::scan_operator` plus `'⊺'`, `'ⅈ'`, and `'π'` in
/// `Lexer::scan_token`. Excludes deprecated/retired glyphs in [`DEPRECATED_GLYPHS`].
pub const OPERATOR_GLYPHS: &[char] = &[
    '‥', '…', '∧', '∨', '⊻', '∼', '¬', '⇐', '⇒', '⇇', '⇜', '↦', '↤', '↠', '↞', '↢', '↑', '⌊', '⌋',
    '⌈', '⌉', '↓', '▲', '▼', '△', '▽', '∷', '⋅', '×', '⊗', '⊙', '⊘', '÷', '√', '∛', '∜', '⊔', '⊓',
    '∞', '∇', '∑', '∏', '∀', '∃', '∴', '∪', '∩', '∖', '∈', '∉', '⊂', '⊆', '⊃', '⊇', '≺', '≻', '←',
    '≡', '≢', '⊨', '⊭', '≅', '≇', '≈', '≉', '≼', '≽', '⊏', '⊑', '⊐', '⊒', '→', '↔', '⇥', '⊥', '✓',
    '✗', '⁇', '¶', '⊺', 'ⅈ', 'π',
];

#[cfg(test)]
#[path = "glyphs_test.rs"]
mod tests;
