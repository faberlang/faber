//! Output surface style for Faber source re-emission (`faber format`).
//!
//! Three mutually exclusive policies govern how aggressively `radix-hir-faber`
//! reshapes authored syntax while preserving semantic meaning:
//!
//! - [`FormatStyle::Preserve`] (the default): keep authored keywords, glyphs,
//!   type spellings, annotations, inline comments, and block shapes, normalizing
//!   only layout, indentation, and vertical rhythm.
//! - [`FormatStyle::Canonical`]: emit completely whitespace-irrelevant, explicit,
//!   idiomatic Faber (braced annotations, promoted trailing comments, always-braced
//!   bodies with explicit `pass`/`tacet` in empty blocks, method-form math,
//!   whitespace-invariant glyphs, expanded container types).
//! - [`FormatStyle::Compact`]: emit maximum shorthand sugar (bare annotations,
//!   compact `∴`/`ergo` bodies, empty and `pass`/`tacet`-only blocks collapsed to
//!   same-line `{}`, fused type sugar, prefix math words, shorthand arrows).

/// Surface-reshaping policy for `faber format` / `radix-hir-faber`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormatStyle {
    /// Layout-only formatting: retain authored surface choices.
    #[default]
    Preserve,
    /// Completely whitespace-irrelevant, explicit, idiomatic Faber.
    Canonical,
    /// Maximum shorthand sugar.
    Compact,
}

impl FormatStyle {
    /// Parse a manifest/CLI style spelling (`preserve`, `canonical`, `compact`).
    #[must_use]
    pub fn from_spelling(spelling: &str) -> Option<Self> {
        match spelling.trim() {
            "preserve" => Some(Self::Preserve),
            "canonical" => Some(Self::Canonical),
            "compact" => Some(Self::Compact),
            _ => None,
        }
    }

    /// Canonical lowercase spelling used in manifests and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preserve => "preserve",
            Self::Canonical => "canonical",
            Self::Compact => "compact",
        }
    }

    /// Whether this style keeps authored surface distinctions intact.
    #[must_use]
    pub const fn is_preserve(self) -> bool {
        matches!(self, Self::Preserve)
    }

    /// Whether this style targets whitespace-irrelevant canonical Faber.
    #[must_use]
    pub const fn is_canonical(self) -> bool {
        matches!(self, Self::Canonical)
    }

    /// Whether this style targets maximum shorthand sugar.
    #[must_use]
    pub const fn is_compact(self) -> bool {
        matches!(self, Self::Compact)
    }
}
