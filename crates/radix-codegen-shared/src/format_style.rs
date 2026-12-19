//! Output surface style for Faber source re-emission (`faber format`).
//!
//! Four mutually exclusive policies govern how aggressively `radix-hir-faber`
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
//! - [`FormatStyle::Common`]: idiomatic middle-ground style for standard libraries
//!   and ordinary packages (expanded container types with bare scalar widths, bare
//!   valueless marker annotations with braced value annotations, same-line `{}`
//!   empty blocks, inline comments kept inline, `then`/`ergo` on standalone `if`
//!   guards and `guard` clauses only for simple-condition
//!   `return`/`throw`/`break`/`continue` exits that fit the wrap width,
//!   `then`/`ergo` on `case` arms, braced
//!   functions/methods and multi-branch `if`/`elif`/`else` chains, `∴` on
//!   expression closures and single-return reductions, `↑`/`↓` integer updates,
//!   `"…"(x)` template sugar, and author-preserved await and math-prefix
//!   spellings).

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
    /// Idiomatic middle-ground style for standard libraries and packages.
    Common,
}

impl FormatStyle {
    /// Parse a manifest/CLI style spelling (`preserve`, `canonical`, `compact`, `common`).
    #[must_use]
    pub fn from_spelling(spelling: &str) -> Option<Self> {
        match spelling.trim() {
            "preserve" => Some(Self::Preserve),
            "canonical" => Some(Self::Canonical),
            "compact" => Some(Self::Compact),
            "common" => Some(Self::Common),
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
            Self::Common => "common",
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

    /// Whether this style targets the idiomatic middle-ground style.
    #[must_use]
    pub const fn is_common(self) -> bool {
        matches!(self, Self::Common)
    }
}
