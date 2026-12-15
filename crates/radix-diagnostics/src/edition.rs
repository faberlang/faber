//! Named, explicitly ordered Faber language editions.
//!
//! Editions are lowercase, locale-invariant identifiers named after Roman surveyors
//! and planners (`balbus` for the 1.x discovery era, `hyginus` for the 2.0 stabilized era).
//! Because edition names are not numerically ordered, [`Edition`] owns the canonical total
//! order (`Ord`, [`Edition::ALL`], [`Edition::ordinal`], [`Edition::next`]).
//!
//! Editions gate frontend surface and semantic behavior (lexer, parser, semantic analysis)
//! only; MIR and target codegen backends remain edition-agnostic so packages on different
//! editions interoperate cleanly at the canonical HIR boundary.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Named, chronologically ordered Faber language edition.
///
/// Variant order defines the canonical progression (`Balbus < Hyginus`). Appending a new
/// edition requires adding it to [`Edition::ALL`], [`Edition::name`], [`Edition::parse`],
/// [`Edition::next`], and [`Edition::ordinal`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum Edition {
    /// Faber 1.x discovery edition (named after Balbus, Roman military surveyor).
    #[default]
    Balbus,

    /// Faber 2.0 stabilized edition (named after Hyginus Gromaticus, Roman city-grid codifier).
    Hyginus,
}

impl Edition {
    /// Every supported edition in strict chronological order.
    pub const ALL: &'static [Self] = &[Self::Balbus, Self::Hyginus];

    /// Default edition used when a manifest, frontmatter, or CLI flag omits one.
    pub const DEFAULT: Self = Self::Balbus;

    /// Most recent edition known to this compiler build.
    pub const LATEST: Self = Self::Hyginus;

    /// Lowercase, locale-invariant canonical spelling of this edition.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Balbus => "balbus",
            Self::Hyginus => "hyginus",
        }
    }

    /// Parse an exact lowercase canonical edition spelling without trimming.
    #[must_use]
    pub fn parse(spelling: &str) -> Option<Self> {
        match spelling {
            "balbus" => Some(Self::Balbus),
            "hyginus" => Some(Self::Hyginus),
            _ => None,
        }
    }

    /// Return the immediately following edition, or `None` for [`Edition::LATEST`].
    #[must_use]
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::Balbus => Some(Self::Hyginus),
            Self::Hyginus => None,
        }
    }

    /// Zero-based chronological index of this edition within [`Edition::ALL`].
    #[must_use]
    pub const fn ordinal(self) -> usize {
        match self {
            Self::Balbus => 0,
            Self::Hyginus => 1,
        }
    }

    /// Comma-separated canonical edition names in chronological order, for diagnostics.
    #[must_use]
    pub fn accepted_names() -> String {
        Self::ALL
            .iter()
            .map(|edition| edition.name())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

impl fmt::Display for Edition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Error returned when parsing an unrecognized [`Edition`] spelling via [`FromStr`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditionParseError {
    /// The rejected input spelling as supplied.
    pub spelling: String,
}

impl fmt::Display for EditionParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unknown Faber edition '{}'; supported editions are: {}",
            self.spelling,
            Edition::accepted_names()
        )
    }
}

impl std::error::Error for EditionParseError {}

impl FromStr for Edition {
    type Err = EditionParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| EditionParseError {
            spelling: s.to_owned(),
        })
    }
}
